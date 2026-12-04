#!/usr/bin/env python3
"""Run once beneath Native9; exercise finite claims without loading a model.

All authority packets below are synthetic CPU fixtures, never CASE, Q5, Native
state, numerical or release evidence. Keep the fixture claims after completion.
The independent outer receipt, not this program, attests process-tree cleanup.
"""

import argparse
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys

from test_c2_controller_state_evidence import make_authority_fixture


CASES = [
    "duplicate_claim_refused_before_exec",
    "preflight_refusal_spends_claim",
    "exec_matches_outer_argv",
    "cleanup_and_no_namespace_reset",
]
DRIVER_SOURCE = r'''#!/usr/bin/env python3
"""CPU-only driver fixture: no model, native runtime or subprocess imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import cpu_driver_dependency
p = argparse.ArgumentParser()
p.add_argument("command", choices=("lease",))
p.add_argument("--prepared", required=True)
p.add_argument("--sha256", required=True)
p.add_argument("--lease-name", required=True)
a = p.parse_args()
root = Path(a.prepared).parent
# Record EVERY driver entry, including one that would subsequently refuse.
fd = os.open(root / "cpu-driver-entries.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
try:
    os.write(fd, b"entered\n")
    os.fsync(fd)
finally:
    os.close(fd)
c = json.loads((root / "cpu-driver-contract.json").read_text())
def require(ok, message):
    if not ok:
        raise ValueError(message)
require(not (Path(__file__).parent / "__pycache__").exists(),
        "driver import changed the frozen source namespace")
raw = Path(c["claim_path"]).read_bytes()
claim = json.loads(raw)
require(claim["schema"] == "hf2q.c2.controller-state-start-claim.v1", "claim absent before driver preflight")
require(claim["argv"] == c["controller_argv"], "actual controller argv differs")
require(list(sys.orig_argv) == c["driver_argv"], "actual fixed exec argv differs")
require(claim["prepared"] == {"path": a.prepared, "sha256": a.sha256}, "prepared claim differs")
require(hashlib.sha256(Path(a.prepared).read_bytes()).hexdigest() == a.sha256, "prepared bytes differ")
require(a.lease_name == c["lease_name"], "fixed lease differs")
with (root / "cpu-driver-observation.json").open("x") as f:
    json.dump({"claim_sha256_before_preflight": hashlib.sha256(raw).hexdigest(),
               "actual_driver_argv": list(sys.orig_argv),
               "synthetic_cpu_only": True, "model_starts": 0}, f)
raise SystemExit(c["exit_code"])
'''


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binding(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def exercise(root, native_outer_ref, inventory_ref, driver_ref, controller_ref, exit_code):
    plan_ref, owner_ref, prepared_refs = make_authority_fixture(
        root,
        native_outer_ref=native_outer_ref,
        inventory_ref=inventory_ref,
        native_driver_ref=driver_ref,
        claim_controller_ref=controller_ref,
    )
    plan = json.loads(Path(plan_ref["path"]).read_text())
    role = plan["roles"][0]
    prepared_ref = prepared_refs[0]
    # Use the actual physical interpreter, not macOS's re-executing launcher.
    interpreter = str(Path(sys.orig_argv[0]).resolve(strict=True))
    argv = [
        interpreter, "-E", "-s", "-B", controller_ref["path"],
        "--plan", plan_ref["path"], "--plan-sha256", plan_ref["sha256"],
        "--owner", owner_ref["path"], "--owner-sha256", owner_ref["sha256"],
        "--ordinal", "0", "--prepared", prepared_ref["path"],
        "--prepared-sha256", prepared_ref["sha256"],
    ]
    driver_argv = [
        interpreter, "-E", "-s", "-B", driver_ref["path"], "lease", "--prepared",
        role["prepared_path"], "--sha256", prepared_ref["sha256"],
        "--lease-name", role["lease_name"],
    ]
    # Synthetic role metadata only; the enclosing REAL Native9 owns this proof.
    save(Path(role["outer_manifest_path"]), {
        "schema": "hf2q.private.native-owned-outer-manifest.v4",
        "runner_sha256": native_outer_ref["sha256"],
        "units": {"outer": {"argv": argv}}, "synthetic_cpu_only": True,
    })
    work = Path(role["prepared_path"]).parent
    save(work / "cpu-driver-contract.json", {
        "claim_path": role["claim_path"], "controller_argv": argv,
        "driver_argv": driver_argv, "lease_name": role["lease_name"],
        "exit_code": exit_code, "synthetic_cpu_only": True,
    })
    claim_path = Path(role["claim_path"])
    require(not claim_path.exists(), "fixture begins with a spent ordinal")
    first = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    require(first.returncode == exit_code,
            "first actual controller/driver exit differs: " + repr((first.returncode, first.stderr)))
    raw_claim = claim_path.read_bytes()
    claim = json.loads(raw_claim)
    require(claim["argv"] == argv, "claim did not retain the complete actual invocation")
    require(claim["role"] == role["role"] and claim["ordinal"] == 0
            and claim["output"] == role["output"], "claim did not spend the reserved role")
    require(stat.S_IMODE(claim_path.stat().st_mode) == 0o600, "claim mode is not0600")
    observed_path = work / "cpu-driver-observation.json"
    observed = json.loads(observed_path.read_text())
    require(observed["claim_sha256_before_preflight"] == hashlib.sha256(raw_claim).hexdigest(),
            "driver did not observe the final claim before its preflight")
    require(observed["actual_driver_argv"] == driver_argv, "fixed exec arguments differ")
    entries = work / "cpu-driver-entries.log"
    require(entries.read_bytes() == b"entered\n", "first invocation did not execute exactly once")
    namespace = {str(p.relative_to(root)) for p in root.rglob("*")}
    duplicate = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    require(duplicate.returncode == 2, "spent ordinal was not refused")
    require(claim_path.read_bytes() == raw_claim, "duplicate invocation changed the original claim")
    require(entries.read_bytes() == b"entered\n", "duplicate invocation entered a second driver")
    require({str(p.relative_to(root)) for p in root.rglob("*")} == namespace,
            "duplicate/refusal created or reset a namespace")
    require(not Path(plan["roles"][1]["claim_path"]).exists(), "unused ordinal was allocated")
    # subprocess.run reaped both exact children; Native9 independently checks all descendants.
    return {
        "synthetic_cpu_only": True, "model_starts": 0,
        "plan": plan_ref, "owner": owner_ref, "prepared": prepared_ref,
        "claim": binding(claim_path), "driver_observation": binding(observed_path),
        "actual_controller_argv": argv, "first_exit_code": first.returncode,
        "duplicate_exit_code": duplicate.returncode, "driver_entries": 1,
    }


def missing_lane_control(root, native_outer_ref, inventory_ref, driver_ref, controller_ref):
    plan_ref, owner_ref, prepared_refs = make_authority_fixture(
        root, native_outer_ref=native_outer_ref, inventory_ref=inventory_ref,
        native_driver_ref=driver_ref, claim_controller_ref=controller_ref,
        reference_lane_count=3, selected_lane=3,
    )
    prepared_ref = prepared_refs[0]
    argv = [
        str(Path(sys.orig_argv[0]).resolve(strict=True)), "-E", "-s", "-B", controller_ref["path"],
        "--plan", plan_ref["path"], "--plan-sha256", plan_ref["sha256"],
        "--owner", owner_ref["path"], "--owner-sha256", owner_ref["sha256"],
        "--ordinal", "0", "--prepared", prepared_ref["path"],
        "--prepared-sha256", prepared_ref["sha256"],
    ]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    require(result.returncode == 2, "truncated reference escaped structured authority refusal")
    refusal = json.loads(result.stderr)
    require(refusal == {
        "status": "Refused", "error": "complete original four-lane reference inventory required",
    }, "truncated reference reached another boundary or raised a traceback")
    plan = json.loads(Path(plan_ref["path"]).read_text())
    require(all(not Path(role["claim_path"]).exists() for role in plan["roles"]),
            "invalid reference spent an otherwise authorized role")
    require(not list(root.rglob("cpu-driver-entries.log")), "invalid reference entered the driver")
    return {
        "case": "truncated_selected_reference_lane_refused", "exit_code": result.returncode,
        "refusal": refusal, "plan": plan_ref, "owner": owner_ref, "prepared": prepared_ref,
        "synthetic_cpu_only": True, "model_starts": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-outer", required=True)
    parser.add_argument("--native-outer-sha256", required=True)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.output)
    require(root.is_absolute() and root.resolve() == root, "absolute canonical output required")
    root.mkdir(mode=0o700)  # Existing output is spent, never retried or reset.
    with (root / "cpu_driver_dependency.py").open("x", encoding="utf-8") as stream:
        stream.write('"""Import must leave this retained source directory unchanged."""\n')
    driver = root / "cpu_driver.py"
    with driver.open("x", encoding="utf-8") as stream:
        stream.write(DRIVER_SOURCE)
    native_ref = {"path": args.native_outer, "sha256": args.native_outer_sha256}
    inventory_ref = {"path": args.inventory, "sha256": args.inventory_sha256}
    controller_ref = binding(Path(__file__).with_name("c2_controller_state_claim.py"))
    driver_ref = binding(driver)
    results = [
        exercise(root / "successful-role", native_ref, inventory_ref, driver_ref, controller_ref, 0),
        exercise(root / "preflight-refused-role", native_ref, inventory_ref, driver_ref, controller_ref, 37),
    ]
    missing_lane = missing_lane_control(
        root / "truncated-reference", native_ref, inventory_ref, driver_ref, controller_ref,
    )
    result = {
        "schema": "hf2q.c2.controller-state-launch-cpu-observations.v1",
        "synthetic_cpu_only": True, "cases": CASES, "model_starts": 0,
        "controller": controller_ref, "cpu_driver_fixture": driver_ref, "observations": results,
        "additional_controls": [missing_lane],
        "whole_C2_qualified": False, "release_qualified": False,
    }
    path = root / "observations.json"
    save(path, result)
    print(json.dumps({"observations": binding(path), "cases": CASES, "model_starts": 0}))


if __name__ == "__main__":
    main()
