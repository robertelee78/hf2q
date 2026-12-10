#!/usr/bin/env python3
"""Full 18-cell/540-request SOCKET/SSE SIMULATION; no model/B2/performance evidence."""
import argparse
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

import adr066_reference_matrix as matrix
import capture_adr066_reference_baseline as baseline
import test_adr066_reference_compatible_fixture as simulation
import test_adr066_reference_matrix as fixture
from adr066_reference_wire import digest, encode
from verify_adr066_reference_lock import require

PURPOSE = matrix.SIMULATION_PURPOSE
CONTRACT_SCHEMA = "hf2q.adr066-reference-collection-compatibility-simulation.v1"
RESULT_SCHEMA = "hf2q.adr066-reference-compatible-matrix-simulation.v1"
REAL_CONTRACT_SCHEMA = "hf2q.adr066-reference-collection-compatibility.v1"
REAL_RESULT_SCHEMA = "hf2q.adr066-reference-compatible-matrix.v1"
BUDGETS = ("request_timeout_s", "server_stall_timeout_s")
APPROVAL_SCOPE = "compatibility design; numerical caps are selected resource policy, not sufficiency approval"
ERRORS = (ValueError, KeyError, OSError, TypeError)


def load(path):
    return json.loads(path.read_bytes())


def seal(directory, contract, approval, freeze):
    """Rebind deliberate semantic mutations, rather than merely testing stale hashes."""
    hashes = {entry["id"]: digest(directory / entry["path"]) for entry in contract["plans"]}
    for entry in contract["plans"]:
        entry["sha256"] = hashes[entry["id"]]
    approval["plan_sha256"] = hashes
    fixture.write_json(directory / "approval.json", approval)
    freeze.update(plan_sha256=hashes, approval_sha256=digest(directory / "approval.json"),
                  guardian_sha256=digest(directory / "guardian.py"))
    fixture.write_json(directory / "pre-observation-freeze.json", freeze)
    for key in ("approval", "freeze", "guardian"):
        contract[key]["sha256"] = digest(directory / contract[key]["path"])
    fixture.write_json(directory / "contract.json", contract)


class CompatibleMatrixSocketConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        retained = os.environ.get("ADR066_MATRIX_PROOF_ROOT")
        if retained:
            Path(retained).mkdir(parents=True, exist_ok=True)
            cls.root = Path(tempfile.mkdtemp(prefix="compatible-SIMULATION-", dir=retained))
        else:
            temporary = tempfile.TemporaryDirectory(prefix="adr066-compatible-SIMULATION-")
            cls.addClassCleanup(temporary.cleanup)
            cls.root = Path(temporary.name)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        corpus = cls.root / "corpus.txt"
        corpus.write_text("Explicit scripted service simulation; no model or timing evidence.\n")
        original_path = cls.root / "immutable-real-topology.json"
        with redirect_stdout(io.StringIO()):
            baseline.make_plan(argparse.Namespace(corpus=corpus, output=original_path, output_tokens=16,
                suffix_tokens=32, repeats=5, warmups=1, port=port, ready_timeout=5,
                request_timeout=8, stall_timeout=5, wire_bytes=1024 * 1024))
        cls.initial = fixture.scaled_plan(load(original_path))
        cls.near = copy.deepcopy(cls.initial)
        cls.near.update(request_timeout_s=12, server_stall_timeout_s=9)
        cls.assets = cls.root / "contract-assets"
        (cls.assets / "plans").mkdir(parents=True)
        fixture.write_json(cls.assets / "plans/initial.json", cls.initial)
        fixture.write_json(cls.assets / "plans/near1M.json", cls.near)
        (cls.assets / "guardian.py").write_text(
            '# Explicit SIMULATION provenance asset; never a production guardian.\nSIMULATION = True\n')
        cls.initial_units, cls.units = [], []
        # A complete initial-plan matrix also exercises the untouched legacy API.
        # Compatibility selects exactly 12 initial + 6 newly collected near1M cells.
        for cell in cls.initial["cells"]:
            unit = cls.root / ("initial-" + cell["id"])
            receipt = simulation.collect_unit(unit, cls.initial, cell)
            require(receipt["verified"], f"initial simulation failed: {receipt.get('error')}; {unit}")
            simulation.validate_unit(unit)
            cls.initial_units.append(unit)
            if cell["label"] == "near1M":
                unit = cls.root / ("near1M-" + cell["id"])
                receipt = simulation.collect_unit(unit, cls.near, cell)
                require(receipt["verified"], f"near1M simulation failed: {receipt.get('error')}; {unit}")
                simulation.validate_unit(unit)
            cls.units.append(unit)
        identity = load(cls.units[0] / "receipt.json")["binding"]
        cls.source = identity["hf2q_source_commit"]
        contract = {"schema": CONTRACT_SCHEMA, "purpose": PURPOSE, "source_commit": cls.source,
            "collector_sha256": identity["collector_sha256"], "allowed_plan_differences": list(BUDGETS),
            "plans": [{"id": plan_id, "path": f"plans/{plan_id}.json", "sha256": "",
                       **{key: plan[key] for key in BUDGETS},
                       "cells": [cell["id"] for cell in plan["cells"]
                                 if (cell["label"] == "near1M") == (plan_id == "near1M")]}
                      for plan_id, plan in (("initial", cls.initial), ("near1M", cls.near))],
            "approval": {"path": "approval.json", "sha256": ""},
            "freeze": {"path": "pre-observation-freeze.json", "sha256": ""},
            "guardian": {"path": "guardian.py", "sha256": ""}}
        policy = {**{key: cls.near[key] for key in BUDGETS}, "whole_cell_timeout_s": 30,
                  "residual_timeout_risk": True, "completeness_guarantee": False}
        approval = {"schema": "hf2q.adr066-reference-collection-approval.v1", "purpose": PURPOSE,
            "source_commit": cls.source, "plan_sha256": {}, "approved_utc": "2000-01-01T00:00:00+00:00",
            "actor": "SIMULATION operator", "ref": "SIMULATION-local-only", "design_reviewer": "SIMULATION reviewer",
            "approval_scope": APPROVAL_SCOPE, "resource_policy": policy}
        freeze = {"schema": "hf2q.adr066-reference-collection-freeze.v1", "purpose": PURPOSE,
            "source_commit": cls.source, "plan_sha256": {}, "approval_sha256": "", "guardian_sha256": "",
            "frozen_utc": "2000-01-01T00:00:01+00:00", "whole_cell_timeout_s": 30,
            "residual_timeout_risk": True, "completeness_guarantee": False}
        seal(cls.assets, contract, approval, freeze)

    def setUp(self):
        self.case = Path(tempfile.mkdtemp(prefix=self._testMethodName + "-", dir=self.root))
        self.output_number = 0

    def output(self):
        self.output_number += 1
        return self.case / f"aggregate-{self.output_number}"

    def aggregate(self, units=None, contract=None, output=None):
        return matrix._aggregate_compatible(contract or self.assets / "contract.json",
            self.units if units is None else units, output or self.output(), purpose=PURPOSE,
            plan_validator=simulation.validate_plan, unit_validator=simulation.validate_unit)

    def validate(self, output):
        return matrix._validate_compatible(output, purpose=PURPOSE,
            plan_validator=simulation.validate_plan, unit_validator=simulation.validate_unit)

    def reject(self, units=None, contract=None):
        units = self.units if units is None else units
        output = self.output()
        with self.assertRaises(ERRORS):
            self.aggregate(units, contract, output)
        failed = load(output / "receipt.json")
        self.assertIs(failed["verified"], False)
        self.assertTrue(failed.get("error") or failed.get("reason"))
        self.assertEqual([entry["supplied_path"] for entry in failed["units"]], [str(path) for path in units])
        for entry, path in zip(failed["units"], units):
            for key, name in (("receipt_sha256", "receipt.json"), ("plan_sha256", "plan.json")):
                if (path / name).is_file():
                    self.assertEqual(entry[key], digest(path / name))
                else:
                    self.assertIn("inventory_error", entry)
        return failed

    def altered_unit(self, mutate, index=0):
        target = self.case / f"unit-{len(list(self.case.glob('unit-*')))}"
        shutil.copytree(self.units[index], target)
        receipt = load(target / "receipt.json")
        mutate(receipt, target)
        receipt["files"] = fixture.inventory(target)
        fixture.write_json(target / "receipt.json", receipt)
        units = list(self.units)
        units[index] = target
        return units

    def altered_contract(self, mutate):
        target = self.case / f"assets-{len(list(self.case.glob('assets-*')))}"
        shutil.copytree(self.assets, target)
        contract = load(target / "contract.json")
        approval = load(target / "approval.json")
        freeze = load(target / "pre-observation-freeze.json")
        mutate(contract, approval, freeze, target)
        seal(target, contract, approval, freeze)
        return target / "contract.json"

    def test_full_matrix_preserves_exact_plan_identities_and_negative_observations(self):
        output = self.output()
        result = self.aggregate(output=output)
        self.assertEqual(result["schema"], RESULT_SCHEMA)
        self.assertEqual(result["purpose"], PURPOSE)
        self.assertIs(result["verified"], True)
        self.assertEqual(result["meaning"], matrix.MEANING)
        self.assertEqual((result["unit_count"], result["runtime_starts"], result["generation_requests"]), (18, 18, 540))
        self.assertNotIn("shared_identity", result)
        self.assertEqual(result["identity_omissions"], ["binding.inputs.plan", "command[--timeout value]"])
        originals = [load(path / "receipt.json") for path in self.units]
        self.assertEqual(result["observed_outcomes"], [row for receipt in originals for row in matrix._outcomes(receipt)])
        self.assertEqual(len(result["observed_outcomes"]), 540)
        self.assertTrue(any(row["identity"]["warmup"] for row in result["observed_outcomes"]))
        self.assertTrue(any(row["isolation"] == "not-demonstrated" for row in result["observed_outcomes"]))
        self.assertTrue(any(row["completion_tokens"] == 1 for row in result["observed_outcomes"]))
        self.assertTrue(any(row["cache_observation"]["cold_zero_reuse"] is False for row in result["observed_outcomes"]))
        expected_spread = {}
        for unit, original, entry in zip(self.units, originals, result["units"]):
            expected_spread.update(simulation.validate_unit(unit)["observed_spread"])
            plan_id = "near1M" if "near1M" in unit.name else "initial"
            self.assertEqual(entry["plan_id"], plan_id)
            self.assertEqual(entry["identity_ref"], plan_id)
            plan = self.near if plan_id == "near1M" else self.initial
            group = result["plan_groups"][plan_id]
            self.assertEqual(group["identity"], matrix._shared_identity(original))
            self.assertEqual(group["command"], original["command"])
            self.assertEqual(group["plan_sha256"], digest(unit / "plan.json"))
            self.assertEqual({key: group[key] for key in BUDGETS}, {key: plan[key] for key in BUDGETS})
            self.assertEqual(original["command"].count("--timeout"), 1)
            self.assertEqual(original["command"][original["command"].index("--timeout") + 1], str(plan["server_stall_timeout_s"]))
            self.assertEqual(original["simulation_metrics"]["max_active"],
                             next(cell["clients"] for cell in plan["cells"] if cell["id"] == original["unit"]["cell_id"]))
        self.assertEqual(result["observed_spread"], expected_spread)
        self.assertEqual(result["required_not_collected"], originals[0]["required_not_collected"])
        self.assertEqual({key: len(value["cells"]) for key, value in result["plan_groups"].items()},
                         {"initial": 12, "near1M": 6})
        self.assertEqual(self.validate(output), result)
        # Every small provenance asset is retained byte-for-byte, not regenerated.
        for path in self.assets.rglob("*"):
            if path.is_file():
                copies = [candidate for candidate in output.rglob(path.name)
                          if candidate.is_file() and candidate.read_bytes() == path.read_bytes()]
                self.assertTrue(copies, f"exact asset bytes not preserved: {path.name}")
        with self.assertRaises(FileExistsError):
            self.aggregate(output=output)

    def test_relocated_package_replays_without_original_unit_or_contract_paths(self):
        source = self.case / "original-package"
        source.mkdir()
        units = []
        for unit in self.units:
            copied = source / unit.name
            shutil.copytree(unit, copied, copy_function=os.link)
            units.append(copied)
        shutil.copytree(self.assets, source / "assets")
        original = self.aggregate(units, source / "assets/contract.json", source / "result")
        relocated = self.case / "relocated-package"
        shutil.move(str(source), relocated)
        self.assertFalse(source.exists())
        moved = relocated / "result"
        self.assertTrue(all(not Path(entry["path"]).is_absolute() for entry in load(moved / "receipt.json")["units"]))
        self.assertEqual(self.validate(moved), original)


    def test_legacy_same_plan_matrix_still_succeeds_and_mixed_without_contract_fails(self):
        path = self.assets / "plans/initial.json"
        output = self.output()
        legacy = matrix._aggregate(path, self.initial_units, output, purpose=PURPOSE,
            plan_validator=fixture.validate_simulation_plan, unit_validator=fixture.validate_simulation_unit)
        self.assertEqual(legacy["schema"], matrix.SIMULATION_SCHEMA)
        self.assertEqual(legacy["generation_requests"], 540)
        self.assertEqual(matrix._validate_aggregate(output, purpose=PURPOSE,
            plan_validator=fixture.validate_simulation_plan, unit_validator=fixture.validate_simulation_unit), legacy)
        failed_output = self.output()
        with self.assertRaises(ERRORS):
            matrix._aggregate(path, self.units, failed_output, purpose=PURPOSE,
                plan_validator=simulation.validate_plan, unit_validator=simulation.validate_unit)
        self.assertIs(load(failed_output / "receipt.json")["verified"], False)

    def test_missing_duplicate_extra_failed_and_unreadable_inputs_retain_inventory(self):
        self.reject(self.units[:-1])
        self.reject([self.units[0], self.units[0]] + self.units[2:])
        duplicate = self.case / "duplicate-cell"
        shutil.copytree(self.units[0], duplicate)
        self.reject([self.units[0], duplicate] + self.units[2:])
        self.reject(self.units + [duplicate])
        self.reject([self.case / "missing-input"] + self.units[1:])
        self.reject(self.altered_unit(lambda receipt, _: receipt.update(verified=False)))
        failed = self.case / "actual-failed-socket-unit"
        receipt = simulation.collect_unit(failed, self.initial, self.initial["cells"][0], fault="malformed")
        self.assertIs(receipt["verified"], False)
        self.assertTrue(receipt["error"])
        self.reject([failed] + self.units[1:])

    def test_wrong_cell_plan_and_unknown_plan(self):
        near_index = next(i for i, unit in enumerate(self.units) if unit.name.startswith("near1M-"))
        wrong = list(self.units)
        wrong[near_index] = self.initial_units[near_index]
        self.reject(wrong)
        def unknown(receipt, root):
            plan = load(root / "plan.json")
            plan["request_timeout_s"] += 1
            fixture.write_json(root / "plan.json", plan)
            receipt["binding"]["inputs"]["plan"] = digest(root / "plan.json")
            receipt["unit"]["full_plan_sha256"] = digest(root / "plan.json")
        self.reject(self.altered_unit(unknown))

    def test_all_command_tokens_except_single_matching_timeout_are_strict(self):
        def mutate(mode):
            def apply(receipt, _):
                command = receipt["command"]
                index = command.index("--timeout")
                if mode == "missing":
                    del command[index:index + 2]
                elif mode == "duplicate":
                    command.extend(command[index:index + 2])
                elif mode == "wrong":
                    command[index + 1] = "999"
                elif mode == "dangling":
                    command.pop(index + 1)
                elif mode == "joined":
                    command[index:index + 2] = ["--timeout=" + command[index + 1]]
                elif mode == "extra":
                    command.extend(["--unapproved", "value"])
                elif mode == "reordered":
                    command[index:index + 2], command[2:4] = command[2:4], command[index:index + 2]
                else:
                    command[0] = "SIMULATION-other-interpreter"
            return apply
        for mode in ("missing", "duplicate", "wrong", "dangling", "joined", "extra", "reordered", "executable"):
            with self.subTest(mode=mode):
                self.reject(self.altered_unit(mutate(mode)))

    def test_bound_identity_differences_are_not_discarded(self):
        def change(case):
            def apply(receipt, root):
                binding = receipt["binding"]
                if case in ("source", "collector_sha256", "binary_sha256", "lock_sha256", "hf2q_source_commit"):
                    binding[case] = {"different": "SIMULATION"} if isinstance(binding[case], dict) else "SIMULATION-other"
                elif case == "host":
                    binding["current_host"]["model"] = "SIMULATION-other-host"
                elif case == "extra_binding":
                    binding["unapproved_identity"] = "SIMULATION"
                elif case == "extra_input":
                    binding["inputs"]["unapproved_input"] = "SIMULATION"
                elif case == "payload":
                    fixture.write_json(root / "payload-receipt.json", {"simulation": PURPOSE, "different": True})
                    binding["inputs"]["payload_receipt"] = digest(root / "payload-receipt.json")
                elif case == "model":
                    receipt["model_id"] = "SIMULATION-other-model"
                elif case == "profile":
                    receipt["props_ready"]["settings"] = {"simulation": "other"}
                elif case == "context":
                    receipt["props_ready"]["default_generation_settings"]["n_ctx"] -= 1
                else:
                    receipt["environment"]["HOME"] = "SIMULATION-other-home"
            return apply
        for case in ("source", "collector_sha256", "binary_sha256", "lock_sha256", "hf2q_source_commit", "host",
                     "extra_binding", "extra_input", "payload", "model", "profile", "context", "environment"):
            with self.subTest(case=case):
                self.reject(self.altered_unit(change(case)))

    def test_raw_wire_and_observation_identity_tampering_cannot_hide_behind_rehashed_inventory(self):
        def corrupt(receipt, root):
            wire = root / receipt["observations"][0]["wire_directory"] / "response.http"
            wire.write_bytes(wire.read_bytes().replace(b"[DONE]", b"[FAIL]"))
        self.reject(self.altered_unit(corrupt))
        for field, value in (("cell", "unknown"), ("repeat", 99), ("client", 99), ("phase", "warm"), ("warmup", False)):
            with self.subTest(field=field):
                self.reject(self.altered_unit(lambda receipt, _, key=field, replacement=value:
                    receipt["observations"][0]["metadata"].__setitem__(key, replacement)))
        self.reject(self.altered_unit(lambda receipt, _: receipt["observations"].pop()))
        self.reject(self.altered_unit(lambda receipt, _: receipt["observations"].__setitem__(1,
            copy.deepcopy(receipt["observations"][0]))))

    def test_unauthorized_budget_and_plan_changes(self):
        for field, value in (("request_timeout_s", 7), ("server_stall_timeout_s", 4),
                             ("request_timeout_s", True), ("server_stall_timeout_s", "9"),
                             ("ready_timeout_s", 6), ("max_response_bytes", 2097152), ("output_tokens", 17)):
            def mutate(contract, approval, freeze, root, key=field, replacement=value):
                plan = load(root / "plans/near1M.json")
                plan[key] = replacement
                fixture.write_json(root / "plans/near1M.json", plan)
                if key in BUDGETS:
                    contract["plans"][1][key] = replacement
                    approval["resource_policy"][key] = replacement
            with self.subTest(field=field, value=value):
                self.reject(contract=self.altered_contract(mutate))
        def unchanged(contract, approval, freeze, root):
            fixture.write_json(root / "plans/near1M.json", self.initial)
            for key in BUDGETS:
                contract["plans"][1][key] = approval["resource_policy"][key] = self.initial[key]
        self.reject(contract=self.altered_contract(unchanged))
        for differences in ([], list(BUDGETS) + ["port"], [BUDGETS[0], BUDGETS[0]], list(reversed(BUDGETS))):
            self.reject(contract=self.altered_contract(lambda contract, *_, value=differences:
                contract.update(allowed_plan_differences=value)))

    def test_assignment_missing_duplicate_extra_and_swapped_cells(self):
        def mutate(mode):
            def apply(contract, *_):
                initial, near = contract["plans"]
                if mode == "missing":
                    near["cells"].pop()
                elif mode == "duplicate":
                    near["cells"][1] = near["cells"][0]
                elif mode == "extra":
                    near["cells"].append("unknown-cell")
                else:
                    initial["cells"][0], near["cells"][0] = near["cells"][0], initial["cells"][0]
            return apply
        for mode in ("missing", "duplicate", "extra", "swapped"):
            with self.subTest(mode=mode):
                self.reject(contract=self.altered_contract(mutate(mode)))

    def test_contract_source_collectors_asset_links_and_policy_are_bound(self):
        cases = (
            ("source", lambda c, a, f, _: c.update(source_commit="SIMULATION-unapproved-source")),
            ("collectors", lambda c, a, f, _: c["collector_sha256"].update(unapproved="0" * 64)),
            ("approval_source", lambda c, a, f, _: a.update(source_commit="SIMULATION-other")),
            ("freeze_source", lambda c, a, f, _: f.update(source_commit="SIMULATION-other")),
            ("empty_actor", lambda c, a, f, _: a.update(actor="")),
            ("scope", lambda c, a, f, _: a.update(approval_scope="numerical sufficiency approved")),
            ("approval_schema", lambda c, a, f, _: a.update(schema="unknown")),
            ("freeze_schema", lambda c, a, f, _: f.update(schema="unknown")),
            ("policy_budget", lambda c, a, f, _: a["resource_policy"].update(request_timeout_s=999)),
            ("policy_cap", lambda c, a, f, _: a["resource_policy"].update(whole_cell_timeout_s=31)),
            ("policy_cap_bool", lambda c, a, f, _: a["resource_policy"].update(whole_cell_timeout_s=True)),
            ("risk", lambda c, a, f, _: a["resource_policy"].update(residual_timeout_risk=False)),
            ("guarantee", lambda c, a, f, _: f.update(completeness_guarantee=True)),
        )
        for name, mutate in cases:
            with self.subTest(case=name):
                self.reject(contract=self.altered_contract(mutate))

    def test_missing_unknown_malformed_fields_and_provenance_links_are_rejected(self):
        for field in ("schema", "purpose", "source_commit", "collector_sha256", "plans",
                      "allowed_plan_differences", "approval", "freeze", "guardian"):
            target = self.case / ("missing-" + field)
            shutil.copytree(self.assets, target)
            contract = load(target / "contract.json")
            del contract[field]
            fixture.write_json(target / "contract.json", contract)
            self.reject(contract=target / "contract.json")
        for field, value in (("unexpected", True), ("source_commit", ""), ("collector_sha256", {}),
                             ("purpose", matrix.REAL_PURPOSE)):
            self.reject(contract=self.altered_contract(lambda contract, *_, key=field, replacement=value:
                contract.__setitem__(key, replacement)))
        for asset, field, value in (
            ("approval", "plan_sha256", {"initial": "0" * 64, "near1M": "1" * 64}),
            ("freeze", "plan_sha256", {"initial": "0" * 64, "near1M": "1" * 64}),
            ("freeze", "approval_sha256", "0" * 64),
            ("freeze", "guardian_sha256", "0" * 64),
            ("approval", "actor", None)):
            target = self.case / (asset + "-" + field)
            shutil.copytree(self.assets, target)
            contract = load(target / "contract.json")
            path = target / contract[asset]["path"]
            record = load(path)
            if value is None:
                del record[field]
            else:
                record[field] = value
            fixture.write_json(path, record)
            contract[asset]["sha256"] = digest(path)
            fixture.write_json(target / "contract.json", contract)
            self.reject(contract=target / "contract.json")

    def test_approval_and_freeze_are_aware_ordered_and_pre_observation(self):
        for field, value, asset in (
            ("approved_utc", "2000-01-02T00:00:00+00:00", "approval"),
            ("approved_utc", "2000-01-01T00:00:00", "approval"),
            ("frozen_utc", "not-a-date", "freeze"),
            ("frozen_utc", "2000-01-01T00:00:01", "freeze"),
            ("frozen_utc", "2999-01-01T00:00:00+00:00", "freeze")):
            with self.subTest(field=field, value=value):
                self.reject(contract=self.altered_contract(lambda c, a, f, _, key=field, replacement=value, owner=asset:
                    (a if owner == "approval" else f).__setitem__(key, replacement)))
        near_index = next(i for i, unit in enumerate(self.units) if unit.name.startswith("near1M-"))
        self.reject(self.altered_unit(lambda receipt, _: receipt.update(started_utc="1999-01-01T00:00:00+00:00"), near_index))
        self.reject(self.altered_unit(lambda receipt, _: receipt.update(started_utc="2026-01-01T00:00:00"), near_index))
        # Initial-plan units are permitted to predate the new-plan approval/freeze.
        units = self.altered_unit(lambda receipt, _: receipt.update(started_utc="1999-01-01T00:00:00+00:00"))
        self.assertIs(self.aggregate(units)["verified"], True)

    def test_hash_tampering_duplicate_json_keys_and_unsafe_asset_paths(self):
        for name in ("plans/initial.json", "plans/near1M.json", "approval.json", "pre-observation-freeze.json", "guardian.py"):
            with self.subTest(asset=name):
                target = self.case / ("tampered-" + name.replace("/", "-"))
                shutil.copytree(self.assets, target)
                with (target / name).open("ab") as stream:
                    stream.write(b"\n ")
                self.reject(contract=target / "contract.json")
        for name in ("contract.json", "plans/initial.json", "approval.json", "pre-observation-freeze.json"):
            target = self.case / ("duplicate-" + name.replace("/", "-"))
            shutil.copytree(self.assets, target)
            document = load(target / name)
            payload = encode(document)
            key = next(iter(document))
            (target / name).write_bytes(b"{" + encode(key) + b":" + encode(document[key]) + b"," + payload[1:])
            # Retain outer hash links so duplicate detection, not stale hashing, rejects it.
            contract = load(target / "contract.json")
            if name != "contract.json":
                for entry in contract["plans"]:
                    entry["sha256"] = digest(target / entry["path"])
                for asset in ("approval", "freeze", "guardian"):
                    contract[asset]["sha256"] = digest(target / contract[asset]["path"])
                fixture.write_json(target / "contract.json", contract)
            self.reject(contract=target / "contract.json")
        for mode in ("absolute", "parent", "symlink", "symlink_parent"):
            target = self.case / mode
            shutil.copytree(self.assets, target)
            contract = load(target / "contract.json")
            if mode == "absolute":
                contract["guardian"]["path"] = str((target / "guardian.py").resolve())
            elif mode == "parent":
                contract["guardian"]["path"] = "../contract-assets/guardian.py"
            elif mode == "symlink":
                (target / "guardian.py").unlink()
                (target / "guardian.py").symlink_to(self.assets / "guardian.py")
            else:
                shutil.rmtree(target / "plans")
                (target / "plans").symlink_to(self.assets / "plans", target_is_directory=True)
            fixture.write_json(target / "contract.json", contract)
            self.reject(contract=target / "contract.json")

    def test_saved_output_and_raw_assets_are_revalidated(self):
        for mode in ("receipt", "guardian", "raw", "unit_receipt"):
            with self.subTest(mode=mode):
                units = self.altered_unit(lambda *_: None)
                output = self.output()
                self.aggregate(units, output=output)
                if mode == "receipt":
                    receipt = load(output / "receipt.json")
                    receipt["plan_groups"]["near1M"]["command"].append("--unapproved")
                    fixture.write_json(output / "receipt.json", receipt)
                elif mode == "guardian":
                    guardian = next(output.rglob("guardian.py"))
                    guardian.write_bytes(guardian.read_bytes() + b"# changed\n")
                elif mode == "raw":
                    (units[0] / "runtime.log").write_text("changed raw bytes")
                else:
                    receipt = load(units[0] / "receipt.json")
                    receipt["environment"]["HOME"] = "changed after aggregate"
                    fixture.write_json(units[0] / "receipt.json", receipt)
                with self.assertRaises(ERRORS):
                    self.validate(output)

    def test_production_api_and_cli_refuse_simulation_and_crosspromotion(self):
        output = self.output()
        self.aggregate(output=output)
        with self.assertRaises(ERRORS):
            matrix.aggregate_compatible(self.assets / "contract.json", self.units, self.output())
        with self.assertRaises(ERRORS):
            matrix.validate_compatible(output)
        for function, arguments in ((matrix._aggregate_compatible,
                                     (self.assets / "contract.json", self.units, self.output())),
                                    (matrix._validate_compatible, (output,))):
            with self.assertRaises(ERRORS):
                function(*arguments, purpose=matrix.REAL_PURPOSE,
                         plan_validator=simulation.validate_plan, unit_validator=simulation.validate_unit)
        real_contract = self.altered_contract(lambda c, *_: c.update(schema=REAL_CONTRACT_SCHEMA, purpose=matrix.REAL_PURPOSE))
        self.reject(contract=real_contract)
        with self.assertRaises(ERRORS):
            matrix.aggregate_compatible(real_contract, self.units, self.output())
        real_output = self.case / "promoted-output"
        shutil.copytree(output, real_output)
        promoted = load(real_output / "receipt.json")
        promoted.update(schema=REAL_RESULT_SCHEMA, purpose=matrix.REAL_PURPOSE)
        fixture.write_json(real_output / "receipt.json", promoted)
        with self.assertRaises(ERRORS):
            matrix.validate_compatible(real_output)
        with self.assertRaises(ERRORS):
            self.validate(real_output)
        self.reject(self.altered_unit(lambda receipt, _: receipt.update(schema=matrix.CELL_SCHEMA)))
        for args in (("aggregate-compatible", "--contract", str(self.assets / "contract.json"),
                      "--unit", str(self.units[0]), "--output", str(self.output())),
                     ("validate-compatible", "--input", str(output))):
            completed = subprocess.run([sys.executable, matrix.__file__, *args], capture_output=True, text=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertNotIn("invalid choice", completed.stderr)
            self.assertNotIn("unrecognized arguments", completed.stderr)


if __name__ == "__main__":
    unittest.main()
