#!/usr/bin/env python3
"""Hash-bound two-budget collection compatibility, never acceptance or sufficiency."""
import json
from datetime import datetime
from pathlib import Path
import re

import adr066_reference_matrix as matrix
from adr066_reference_wire import digest
from verify_adr066_reference_lock import require

CONTRACT_SCHEMA = "hf2q.adr066-reference-collection-compatibility.v1"
SIMULATION_CONTRACT_SCHEMA = "hf2q.adr066-reference-collection-compatibility-simulation.v1"
MATRIX_SCHEMA = "hf2q.adr066-reference-compatible-matrix.v1"
SIMULATION_SCHEMA = "hf2q.adr066-reference-compatible-matrix-simulation.v1"
BUDGETS = ("request_timeout_s", "server_stall_timeout_s")
COLLECTORS = {"capture_adr066_reference_baseline.py", "adr066_reference_wire.py",
              "capture_adr066_reference_runtime.py", "verify_adr066_reference_lock.py",
              "verify_adr066_release_binary.py"}
APPROVAL_SCOPE = ("compatibility design; numerical caps are selected resource policy, "
                  "not sufficiency approval")
IDENTITY_OMISSIONS = ["binding.inputs.plan", "command[--timeout value]"]


def canonical(value):
    """Typed JSON comparison: true, 1 and 1.0 are not interchangeable."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError(f"non-finite JSON number: {value}")
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def fields(value, names, label):
    require(type(value) is dict and value.keys() == set(names.split()),
            f"malformed {label} fields")


def text(value, label):
    require(type(value) is str and bool(value.strip()), f"invalid {label}")


def positive(value, label):
    require(type(value) is int and value > 0, f"invalid {label}")


def sha(value):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            "invalid SHA-256")


def timestamp(value):
    text(value, "timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.tzinfo is not None and parsed.utcoffset() is not None,
            "timestamp must be timezone-aware")
    return parsed


def mode(purpose, plan_validator, unit_validator):
    matrix._mode(purpose, plan_validator, unit_validator)
    return ((CONTRACT_SCHEMA, MATRIX_SCHEMA) if purpose == matrix.REAL_PURPOSE else
            (SIMULATION_CONTRACT_SCHEMA, SIMULATION_SCHEMA))


def asset_path(root, name):
    require(type(name) is str and name not in ("", ".", "contract.json", "receipt.json"),
            "invalid contract asset path")
    path = Path(name)
    require(not path.is_absolute() and all(p not in ("..", ".") for p in name.split("/"))
            and "\\" not in name and all(name.split("/")), "unsafe contract asset path")
    current = root
    for part in path.parts:
        current = current / part
        require(not current.is_symlink(), "symlinked contract asset path")
    require(current.is_file() and current.resolve().is_relative_to(root.resolve()),
            "contract asset must be an owned regular file")
    return current


class Collection:
    """Contract adapter for the legacy matrix's single raw-unit completeness engine."""
    load_json = staticmethod(load_json)

    def __init__(self, contract_path, *, purpose, plan_validator, unit_validator):
        contract_schema, self.schema = mode(purpose, plan_validator, unit_validator)
        self.path = Path(contract_path)
        require(not self.path.is_symlink(), "symlinked contract")
        self.root = self.path.parent.resolve()
        self.contract = contract = load_json(self.path.read_bytes())
        fields(contract, "schema purpose source_commit collector_sha256 allowed_plan_differences "
               "plans approval freeze guardian", "compatibility contract")
        require(contract["schema"] == contract_schema and contract["purpose"] == purpose,
                "wrong-purpose compatibility contract")
        source = contract["source_commit"]
        text(source, "source commit")
        if purpose == matrix.REAL_PURPOSE:
            require(re.fullmatch(r"[0-9a-f]{40}", source) is not None, "invalid source commit")
        collectors = contract["collector_sha256"]
        require(type(collectors) is dict and bool(collectors), "missing collector identities")
        if purpose == matrix.REAL_PURPOSE:
            require(collectors.keys() == COLLECTORS, "exact five collector hashes required")
        for name, value in collectors.items():
            text(name, "collector name")
            sha(value)
        require(contract["allowed_plan_differences"] == list(BUDGETS),
                "only the two timeout budgets may differ")
        self.assets = {"contract.json": digest(self.path)}
        self.paths, self.plans, self.groups = {}, {}, {}
        rows = contract["plans"]
        require(type(rows) is list and len(rows) == 2, "exactly two explicit plans required")
        for row in rows:
            fields(row, "id path sha256 request_timeout_s server_stall_timeout_s cells", "plan")
            name = row["id"]
            require(type(name) is str and name in ("initial", "near1M") and name not in self.plans,
                    "duplicate or unknown plan id")
            path = self.asset(row)
            plan = load_json(path.read_bytes())
            plan_validator(plan)
            if purpose == matrix.SIMULATION_PURPOSE:
                require(plan["schema"] == matrix.SIMULATION_PLAN_SCHEMA
                        and plan["purpose"] == purpose, "explicit simulation plan required")
            else:
                require(plan["purpose"] == "reference-only; no candidate/freeze"
                        and plan["required_not_collected"] == matrix.baseline.REQUIRED,
                        "production plan boundary differs")
            require(len(plan["cells"]) == 18 and plan["generation_requests"] == 540,
                    "exact 18-cell / 540-request workload required")
            for key in BUDGETS:
                positive(row[key], key)
                require(type(plan[key]) is int and row[key] == plan[key], "plan budget differs")
            assigned = row["cells"]
            require(type(assigned) is list and all(type(c) is str for c in assigned),
                    "cell assignments must be strings")
            expected = {c["id"] for c in plan["cells"]
                        if (c["label"] == "near1M") == (name == "near1M")}
            require(len(assigned) == len(set(assigned)) == (6 if name == "near1M" else 12)
                    and set(assigned) == expected, "wrong cell-plan assignment")
            self.paths[name], self.plans[name] = path, plan
            self.groups[name] = {"plan_sha256": row["sha256"], "cells": assigned,
                                 **{key: row[key] for key in BUDGETS}}
        initial, near = self.plans["initial"], self.plans["near1M"]
        require(canonical({k: v for k, v in initial.items() if k not in BUDGETS}) ==
                canonical({k: v for k, v in near.items() if k not in BUDGETS}),
                "unauthorized typed plan difference")
        require(all(near[k] >= initial[k] for k in BUDGETS)
                and any(near[k] > initial[k] for k in BUDGETS),
                "new budgets must only increase and at least one must change")
        self.provenance(purpose)
        self.invariant = None

    def asset(self, record):
        require(type(record) is dict and {"path", "sha256"} <= record.keys(),
                "missing asset reference")
        sha(record["sha256"])
        name = record["path"]
        path = asset_path(self.root, name)
        require(name not in self.assets, "duplicate contract asset path")
        require(digest(path) == record["sha256"], "contract asset digest differs")
        self.assets[name] = record["sha256"]
        return path

    def provenance(self, purpose):
        records = {}
        for name in ("approval", "freeze", "guardian"):
            fields(self.contract[name], "path sha256", name + " reference")
            path = self.asset(self.contract[name])
            if name != "guardian":
                records[name] = load_json(path.read_bytes())
        approval, freeze = records["approval"], records["freeze"]
        common = "schema purpose source_commit plan_sha256 "
        fields(approval, common + "approved_utc actor ref design_reviewer approval_scope resource_policy",
               "approval")
        fields(freeze, common + "approval_sha256 guardian_sha256 frozen_utc whole_cell_timeout_s "
               "residual_timeout_risk completeness_guarantee", "freeze")
        plan_hashes = {name: group["plan_sha256"] for name, group in self.groups.items()}
        for name, record in records.items():
            require(record["schema"] == f"hf2q.adr066-reference-collection-{name}.v1"
                    and record["purpose"] == purpose
                    and record["source_commit"] == self.contract["source_commit"]
                    and record["plan_sha256"] == plan_hashes, "provenance identity/link differs")
        for key in ("actor", "ref", "design_reviewer"):
            text(approval[key], key)
        require(approval["approval_scope"] == APPROVAL_SCOPE, "approval scope differs")
        policy = approval["resource_policy"]
        fields(policy, "request_timeout_s server_stall_timeout_s whole_cell_timeout_s "
               "residual_timeout_risk completeness_guarantee", "resource policy")
        for key in (*BUDGETS, "whole_cell_timeout_s"):
            positive(policy[key], key)
        for key in BUDGETS:
            require(policy[key] == self.plans["near1M"][key], "resource policy budget differs")
        positive(freeze["whole_cell_timeout_s"], "freeze cell cap")
        require(freeze["whole_cell_timeout_s"] == policy["whole_cell_timeout_s"],
                "whole-cell resource cap differs")
        for record in (policy, freeze):
            require(record["residual_timeout_risk"] is True
                    and record["completeness_guarantee"] is False, "resource risk boundary differs")
        require(freeze["approval_sha256"] == self.contract["approval"]["sha256"]
                and freeze["guardian_sha256"] == self.contract["guardian"]["sha256"],
                "freeze asset links differ")
        self.frozen = timestamp(freeze["frozen_utc"])
        require(timestamp(approval["approved_utc"]) <= self.frozen, "approval after freeze")
        self.records = records

    def select(self, entry):
        matches = [name for name, group in self.groups.items()
                   if group["plan_sha256"] == entry["plan_sha256"]]
        require(len(matches) == 1, "unit plan is not authorized by contract")
        name = matches[0]
        entry["plan_id"] = entry["identity_ref"] = name
        return self.paths[name], self.plans[name]

    def identity(self, receipt, entry, original):
        name = entry["plan_id"]
        group = self.groups[name]
        require(receipt["unit"]["cell_id"] in group["cells"], "wrong cell-plan assignment")
        binding = receipt["binding"]
        require(binding["hf2q_source_commit"] == self.contract["source_commit"]
                and canonical(binding["collector_sha256"]) == canonical(self.contract["collector_sha256"]),
                "unit source/collector contract identity differs")
        if name == "near1M":
            require(self.frozen <= timestamp(receipt["started_utc"]), "freeze after new-plan observation")
        command = receipt["command"]
        require(type(command) is list and all(type(arg) is str for arg in command)
                and command.count("--timeout") == 1
                and not any(arg.startswith("--timeout=") for arg in command),
                "exactly one separate --timeout argument required")
        index = command.index("--timeout") + 1
        require(index < len(command) and command[index] == str(group["server_stall_timeout_s"]),
                "command timeout must match its own plan")
        if "identity" not in group:
            group.update(identity=original, command=command)
        else:
            require(canonical(group["identity"]) == canonical(original),
                    "original per-plan identities differ")
        # Preserve original receipts/identities. Only this explicitly named comparison
        # projection omits the plan binding and the one authorized argv value.
        invariant = dict(original)
        invariant["binding"] = dict(original["binding"])
        invariant["binding"]["inputs"] = {k: v for k, v in binding["inputs"].items() if k != "plan"}
        invariant["command"] = command[:index] + command[index + 1:]
        encoded = canonical(invariant)
        require(self.invariant is None or self.invariant == encoded,
                "unit identity differs beyond the two authorized omissions")
        self.invariant = encoded
        return invariant

    def result(self, invariant):
        require(all("identity" in group for group in self.groups.values()), "missing plan group")
        return {"identity_invariant": invariant, "identity_omissions": IDENTITY_OMISSIONS,
                "plan_groups": self.groups, "provenance": self.records}


def _collect(collection, entries, output_dir, *, purpose, plan_validator, unit_validator):
    return matrix._collect(collection.paths["initial"], entries, output_dir, purpose=purpose,
                           plan_validator=plan_validator, unit_validator=unit_validator,
                           _compatibility=collection)


def _aggregate_compatible(contract_path, unit_dirs, output_dir, *, purpose, plan_validator,
                          unit_validator):
    """Shared contract; private simulation callbacks NEVER produce production evidence."""
    _, schema = mode(purpose, plan_validator, unit_validator)
    output_dir = Path(output_dir)
    output_dir.mkdir()
    receipt = {"schema": schema, "purpose": purpose, "verified": False,
               "meaning": matrix.MEANING, "scheduling_boundary": matrix.SCHEDULING_BOUNDARY,
               "started_utc": matrix.baseline.now(), "units": [], "files": {}}
    try:
        receipt["units"] = matrix._inventory(unit_dirs, output_dir)
        collection = Collection(contract_path, purpose=purpose, plan_validator=plan_validator,
                                unit_validator=unit_validator)
        for name, expected in collection.assets.items():
            source = collection.path if name == "contract.json" else asset_path(collection.root, name)
            target = output_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as destination:
                destination.write(source.read_bytes())
            require(digest(target) == expected, "asset changed during copy")
            receipt["files"][name] = expected
        saved = Collection(output_dir / "contract.json", purpose=purpose,
                           plan_validator=plan_validator, unit_validator=unit_validator)
        receipt.update(_collect(saved, receipt["units"], output_dir, purpose=purpose,
                                plan_validator=plan_validator, unit_validator=unit_validator))
        receipt["verified"] = True
    except BaseException as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt["finished_utc"] = matrix.baseline.now()
        matrix.baseline.put_json(output_dir / "receipt.json", receipt)
    return receipt


def _validate_compatible(output_dir, *, purpose, plan_validator, unit_validator):
    """Offline relocatable replay with fixed REAL validators at the production boundary."""
    _, schema = mode(purpose, plan_validator, unit_validator)
    output_dir = Path(output_dir)
    receipt = load_json((output_dir / "receipt.json").read_bytes())
    require(receipt["schema"] == schema and receipt["purpose"] == purpose
            and receipt["verified"] is True, "incomplete or wrong-purpose compatible matrix")
    require(receipt["meaning"] == matrix.MEANING
            and receipt["scheduling_boundary"] == matrix.SCHEDULING_BOUNDARY,
            "compatible evidence boundary differs")
    collection = Collection(output_dir / "contract.json", purpose=purpose,
                            plan_validator=plan_validator, unit_validator=unit_validator)
    require(receipt["files"] == collection.assets, "saved compatibility asset inventory differs")
    entries = [dict(entry) for entry in receipt["units"]]
    for entry in entries:
        require(type(entry["path"]) is str and not Path(entry["path"]).is_absolute(),
                "portable unit paths must be relative")
    actual = _collect(collection, entries, output_dir, purpose=purpose,
                      plan_validator=plan_validator, unit_validator=unit_validator)
    require(canonical(entries) == canonical(receipt["units"]), "saved unit identity references differ")
    for key, value in actual.items():
        require(canonical(receipt[key]) == canonical(value), f"compatible replay differs: {key}")
    return receipt
