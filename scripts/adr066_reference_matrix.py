#!/usr/bin/env python3
"""Explicit independent-cell reference aggregation; never acceptance or a noise proof."""
import json
import os
from pathlib import Path

import capture_adr066_reference_baseline as baseline
from adr066_reference_wire import digest, usage_counts
from verify_adr066_reference_lock import require

REAL_PURPOSE = "reference-observation-only"
SIMULATION_PURPOSE = "simulated-external-service"
MATRIX_SCHEMA = "hf2q.adr066-reference-matrix.v1"
SIMULATION_SCHEMA = "hf2q.adr066-reference-matrix-simulation.v1"
CELL_SCHEMA = "hf2q.adr066-reference-baseline-cell.v1"
SIMULATION_CELL_SCHEMA = "hf2q.adr066-reference-baseline-cell-simulation.v1"
SIMULATION_PLAN_SCHEMA = "hf2q.adr066-reference-plan-simulation.v1"
MEANING = "wire/receipt consistency only; NOT B6 acceptance or freeze"
SCHEDULING_BOUNDARY = (
    "18 independently scheduled fresh owned runtimes, not the monolithic three-load window; "
    "NOT same-window A/A, noise, matched clock/thermal, fairness or performance proof"
)


def _mode(purpose, plan_validator, unit_validator):
    require(purpose in (REAL_PURPOSE, SIMULATION_PURPOSE), "unsupported aggregate purpose")
    if purpose == REAL_PURPOSE:
        require(plan_validator is baseline.validate_plan and unit_validator is baseline.validate_bundle,
                "production aggregation requires fixed real validators")
        return MATRIX_SCHEMA, CELL_SCHEMA
    return SIMULATION_SCHEMA, SIMULATION_CELL_SCHEMA


def _inventory(unit_dirs, output_dir):
    """Retain every supplied attempt, even if an earlier one is unreadable."""
    entries = []
    for supplied in unit_dirs:
        directory = Path(supplied).resolve()
        entry = {"supplied_path": str(supplied),
                 "path": os.path.relpath(directory, output_dir.resolve())}
        errors = []
        for key, name in (("receipt_sha256", "receipt.json"), ("plan_sha256", "plan.json")):
            try:
                entry[key] = digest(directory / name)
            except OSError as error:
                errors.append(f"{name}: {type(error).__name__}: {error}")
        if errors:
            entry["inventory_error"] = "; ".join(errors)
        entries.append(entry)
    return entries


def _shared_identity(receipt):
    binding = receipt["binding"]
    require({"source", "current_host", "lock_sha256", "binary_sha256", "hf2q_source_commit",
             "collector_sha256", "inputs"} <= binding.keys(), "unit identity bindings missing")
    require({"payload_receipt", "release_receipt", "host_receipt", "plan"} <= binding["inputs"].keys(),
            "unit input receipt bindings missing")
    require(bool(binding["collector_sha256"]), "unit collector code identities missing")
    host = binding["current_host"]
    return {
        # All source, collector, binary, lock and input-receipt identities must match.
        # Only live host facts are window-specific, not the fixed host identity.
        "binding": {key: value for key, value in binding.items() if key != "current_host"},
        "fixed_host": {key: host[key] for key in
                       ("macos_version", "macos_build", "memory_bytes", "model")},
        "model_id": receipt["model_id"],
        "server_profile": receipt["props_ready"]["settings"],
        "effective_context": receipt["props_ready"]["default_generation_settings"]["n_ctx"],
        "command": receipt["command"],
        "environment": receipt["environment"],
    }


def _outcomes(receipt):
    """Keep failures and non-demonstrations, including warmups, without inventing gates."""
    return [{"identity": {key: row["metadata"][key] for key in
                          ("cell", "repeat", "phase", "client", "warmup")},
             "isolation": row["isolation"], "own_sentinel_seen": row["own_sentinel_seen"],
             "foreign_sentinels": row["foreign_sentinels"],
             "cache_observation": row["cache_observation"],
             "completion_tokens": usage_counts(row["usage"])[2],
             "finish_reason": row["finish_reason"]}
            for row in receipt["observations"]]


def _collect(plan_path, entries, output_dir, *, purpose, plan_validator, unit_validator,
             _compatibility=None):
    _, cell_schema = _mode(purpose, plan_validator, unit_validator)
    plan_bytes = plan_path.read_bytes()
    load_json = json.loads if _compatibility is None else _compatibility.load_json
    plan = load_json(plan_bytes)
    plan_validator(plan)
    if purpose == SIMULATION_PURPOSE:
        require(plan["schema"] == SIMULATION_PLAN_SCHEMA, "explicit simulation plan required")
        require(plan["purpose"] == SIMULATION_PURPOSE, "simulation plan purpose must be explicit")
    else:
        require(plan["purpose"] == "reference-only; no candidate/freeze",
                "production plan purpose differs")
        require(plan["required_not_collected"] == baseline.REQUIRED, "changed required evidence gaps")
    cells = {cell["id"]: cell for cell in plan["cells"]}
    require(len(plan["cells"]) == len(cells) == 18, "exact full 18-cell plan required")
    require(len(entries) == len(cells), "exactly one explicit bundle per full-plan cell required")
    plan_hash = digest(plan_path)
    gaps = {key: {"status": "required-not-collected", "reason": reason}
            for key, reason in plan["required_not_collected"].items()}
    seen_cells, seen_directories = set(), set()
    shared = None
    spread, windows, outcomes = {}, [], []
    generation_requests = 0
    for entry in entries:
        require("inventory_error" not in entry, f"unreadable supplied unit: {entry['path']}")
        directory = (output_dir / entry["path"]).resolve()
        require(directory not in seen_directories, "duplicate supplied bundle path")
        seen_directories.add(directory)
        if _compatibility is not None:
            plan_path, plan = _compatibility.select(entry)
            plan_bytes, plan_hash = plan_path.read_bytes(), digest(plan_path)
        require(digest(directory / "receipt.json") == entry["receipt_sha256"],
                "supplied unit receipt digest differs")
        require(entry["plan_sha256"] == plan_hash and digest(directory / "plan.json") == plan_hash,
                "supplied unit full-plan digest differs")
        require((directory / "plan.json").read_bytes() == plan_bytes, "supplied unit plan bytes differ")
        receipt = load_json((directory / "receipt.json").read_bytes())
        require(receipt["schema"] == cell_schema and receipt["verified"] is True,
                "incomplete, monolithic or wrong-purpose unit receipt")
        expected_purpose = (SIMULATION_PURPOSE if purpose == SIMULATION_PURPOSE else
                            "reference measurement only; NOT B6 freeze/quality qualification")
        require(receipt["purpose"] == expected_purpose, "unit receipt purpose differs")
        unit = receipt["unit"]
        cell_id = unit["cell_id"]
        require(cell_id in cells, "extra cell identity")
        require(cell_id not in seen_cells, "duplicate cell identity")
        require(type(unit["runtime_starts"]) is int and unit == {
            "cell_id": cell_id, "full_plan_sha256": plan_hash,
            "runtime_starts": 1, "prefix_state": "fresh-owned-runtime"},
            "unit must have one clean, fresh owned runtime start")
        # The callback is the sole raw token/request/SSE replay authority. Production
        # can never substitute a simulation callback here or in portable validation.
        checked = unit_validator(directory)
        require(checked["verified"] is True and checked["scope"] == "cell"
                and checked["unit"] == unit, "unit replay did not verify the selected cell")
        require(receipt["required_not_collected"] == checked["required_not_collected"] == gaps,
                "required evidence gaps differ")
        require(receipt["binding"]["inputs"]["plan"] == plan_hash, "unit input plan binding differs")
        identity = _shared_identity(receipt)
        require(identity["server_profile"] == plan["server_profile"]
                and identity["effective_context"] == plan["context"], "unit effective profile differs")
        if _compatibility is not None:
            identity = _compatibility.identity(receipt, entry, identity)
        if shared is None:
            shared = identity
        else:
            require(identity == shared, "unit source/collector/input/model/profile/fixed-host identities differ")
        cell = cells[cell_id]
        expected_spread = {f"{cell_id}/{phase}/client{client}" for phase in ("cold", "warm")
                           for client in range(cell["clients"])}
        scoped = checked["observed_spread"]
        require(scoped.keys() == expected_spread, "missing or extra scoped summary identities")
        require(not spread.keys() & scoped.keys(), "duplicate summary identity")
        require(all(value["observations"] == plan["repeats"] for value in scoped.values()),
                "summary repeat count differs")
        require(not any(row["foreign_sentinels"] for row in receipt["observations"]),
                "foreign sentinel in independent cell")
        expected_requests = cell["clients"] * 2 * (plan["warmups"] + plan["repeats"])
        require(len(receipt["observations"]) == expected_requests, "unit generation budget differs")
        generation_requests += expected_requests
        spread.update(scoped)
        outcomes.extend(_outcomes(receipt))
        windows.append({"cell_id": cell_id, "started_utc": receipt["started_utc"],
                        "finished_utc": receipt["finished_utc"],
                        "current_host": receipt["binding"]["current_host"],
                        "pid": receipt.get("pid")})
        entry["cell_id"] = cell_id
        seen_cells.add(cell_id)
    require(seen_cells == cells.keys(), "missing full-plan cell identity")
    expected_spread = {f"{cell['id']}/{phase}/client{client}" for cell in cells.values()
                       for phase in ("cold", "warm") for client in range(cell["clients"])}
    require(spread.keys() == expected_spread, "incomplete matrix summary identity set")
    require(generation_requests == plan["generation_requests"], "matrix generation budget differs")
    result = {"scope": "matrix", "unit": None, "full_plan_sha256": plan_hash,
              "shared_identity": shared, "unit_count": len(entries), "runtime_starts": len(entries),
              "monolithic_model_loads": plan["model_loads"],
              "generation_requests": generation_requests,
              "max_generated_tokens": plan["max_generated_tokens"],
              "observed_spread": spread, "observed_outcomes": outcomes,
              "unit_windows": windows, "required_not_collected": gaps}
    if _compatibility is not None:
        del result["full_plan_sha256"], result["shared_identity"]
        result.update(_compatibility.result(shared))
    return result


def _aggregate(plan_path, unit_dirs, output_dir, *, purpose, plan_validator, unit_validator):
    """Shared completeness engine; simulation requires explicitly labelled local inputs."""
    plan_path, output_dir = Path(plan_path), Path(output_dir)
    schema, _ = _mode(purpose, plan_validator, unit_validator)
    output_dir.mkdir()  # Existing output is never touched, successful or failed.
    receipt = {"schema": schema, "purpose": purpose, "verified": False,
               "meaning": MEANING, "scheduling_boundary": SCHEDULING_BOUNDARY,
               "started_utc": baseline.now(), "units": [], "files": {}}
    try:
        receipt["units"] = _inventory(unit_dirs, output_dir)
        with (output_dir / "plan.json").open("xb") as output:
            output.write(plan_path.read_bytes())
        receipt["files"]["plan.json"] = digest(output_dir / "plan.json")
        receipt.update(_collect(output_dir / "plan.json", receipt["units"], output_dir,
                                purpose=purpose, plan_validator=plan_validator,
                                unit_validator=unit_validator))
        receipt["verified"] = True
    except BaseException as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt["finished_utc"] = baseline.now()
        baseline.put_json(output_dir / "receipt.json", receipt)
    return receipt


def aggregate(plan_path, unit_dirs, output_dir):
    """Aggregate only real production cell bundles, replaying every explicitly supplied unit."""
    return _aggregate(plan_path, unit_dirs, output_dir, purpose=REAL_PURPOSE,
                      plan_validator=baseline.validate_plan, unit_validator=baseline.validate_bundle)


def _validate_aggregate(output_dir, *, purpose, plan_validator, unit_validator):
    """Portable replay; relative unit paths are resolved only from this saved aggregate."""
    output_dir = Path(output_dir)
    schema, _ = _mode(purpose, plan_validator, unit_validator)
    receipt = json.loads((output_dir / "receipt.json").read_bytes())
    require(receipt["schema"] == schema and receipt["purpose"] == purpose
            and receipt["verified"] is True, "incomplete or wrong-purpose aggregate receipt")
    require(receipt["meaning"] == MEANING and receipt["scheduling_boundary"] == SCHEDULING_BOUNDARY,
            "aggregate evidence boundary differs")
    require(receipt["files"] == {"plan.json": digest(output_dir / "plan.json")},
            "saved aggregate plan digest differs")
    entries = [dict(entry) for entry in receipt["units"]]
    for entry in entries:
        require(isinstance(entry["path"], str) and not Path(entry["path"]).is_absolute(),
                "portable unit paths must be relative")
    actual = _collect(output_dir / "plan.json", entries, output_dir, purpose=purpose,
                      plan_validator=plan_validator, unit_validator=unit_validator)
    require(entries == receipt["units"], "saved unit inventory identities differ")
    for key, value in actual.items():
        require(receipt[key] == value, f"aggregate replay differs: {key}")
    return receipt


def validate_aggregate(output_dir):
    """Production-only portable replay; a simulation receipt is never promotable."""
    return _validate_aggregate(output_dir, purpose=REAL_PURPOSE,
                               plan_validator=baseline.validate_plan,
                               unit_validator=baseline.validate_bundle)


def _aggregate_compatible(contract_path, unit_dirs, output_dir, *, purpose, plan_validator,
                          unit_validator):
    """Private shared contract: simulation callbacks require explicit simulation labelling."""
    from adr066_reference_compatible_matrix import _aggregate_compatible as collect
    return collect(contract_path, unit_dirs, output_dir, purpose=purpose,
                   plan_validator=plan_validator, unit_validator=unit_validator)


def _validate_compatible(output_dir, *, purpose, plan_validator, unit_validator):
    """Private shared contract for deterministic, explicitly labelled consumer simulations."""
    from adr066_reference_compatible_matrix import _validate_compatible as replay
    return replay(output_dir, purpose=purpose, plan_validator=plan_validator,
                  unit_validator=unit_validator)


def aggregate_compatible(contract_path, unit_dirs, output_dir):
    """Production-only explicit two-plan compatibility aggregation."""
    return _aggregate_compatible(contract_path, unit_dirs, output_dir, purpose=REAL_PURPOSE,
                                 plan_validator=baseline.validate_plan,
                                 unit_validator=baseline.validate_bundle)


def validate_compatible(output_dir):
    """Production-only portable replay; never promote simulation evidence."""
    return _validate_compatible(output_dir, purpose=REAL_PURPOSE,
                                plan_validator=baseline.validate_plan,
                                unit_validator=baseline.validate_bundle)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("aggregate-compatible", help="offline explicit two-plan collection")
    collect.add_argument("--contract", type=Path, required=True)
    collect.add_argument("--unit", type=Path, action="append", required=True)
    collect.add_argument("--output", type=Path, required=True)
    replay = commands.add_parser("validate-compatible", help="portable raw-unit and provenance replay")
    replay.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    result = (aggregate_compatible(args.contract, args.unit, args.output)
              if args.command == "aggregate-compatible" else validate_compatible(args.input))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
