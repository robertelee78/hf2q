#!/usr/bin/env python3
"""Explicit SOCKET/SSE simulation only; NEVER model, B2, or performance evidence."""
import argparse
import copy
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import threading

import capture_adr066_reference_baseline as baseline
import test_adr066_reference_matrix as fixture
from adr066_reference_wire import digest
from verify_adr066_reference_lock import require

PURPOSE = fixture.PURPOSE


def validate_plan(plan):
    # Keep the immutable full-sized topology metadata, while permitting the two
    # explicitly declared, scaled simulation runtime budgets at the root only.
    normalized = copy.deepcopy(plan)
    for key in ("request_timeout_s", "server_stall_timeout_s"):
        require(type(plan[key]) is int and plan[key] > 0, "invalid simulation timeout")
        normalized[key] = plan["original_full_plan"][key]
    fixture.validate_simulation_plan(normalized)


def validate_unit(directory):
    # Reuse the existing raw socket/SSE replay, with the same strict simulation
    # plan check except for the two compatibility-budget fields above.
    directory = Path(directory)
    receipt = json.loads((directory / "receipt.json").read_bytes())
    require(receipt["schema"] == fixture.UNIT_SCHEMA and receipt["purpose"] == PURPOSE,
            "not an explicit simulation unit")
    require(receipt["verified"] is True and receipt["collection_complete"] is True,
            "failed simulation unit")
    require(all(receipt["cleanup"][key] for key in
                ("process_stopped", "listener_gone", "scratch_home_removed")), "incomplete simulation cleanup")
    plan = json.loads((directory / "plan.json").read_bytes())
    validate_plan(plan)
    require(receipt["files"] == fixture.inventory(directory), "simulation inventory differs")
    require(receipt["binding"]["inputs"]["plan"] == digest(directory / "plan.json"), "plan binding differs")
    for key, name in (("payload_receipt", "payload-receipt.json"),
                      ("release_receipt", "release-receipt.json"), ("host_receipt", "host-receipt.json")):
        require(receipt["binding"]["inputs"][key] == digest(directory / name), "input binding differs")
    unit = receipt["unit"]
    require(unit["full_plan_sha256"] == digest(directory / "plan.json") and unit["runtime_starts"] == 1
            and unit["prefix_state"] == "fresh-owned-runtime", "simulation unit identity differs")
    cells = [cell for cell in plan["cells"] if cell["id"] == unit["cell_id"]]
    require(len(cells) == 1, "unknown simulation cell")
    spread = baseline.replay_observations(directory, plan, receipt, cells)
    require(not any(row["foreign_sentinels"] for row in receipt["observations"]), "foreign sentinel")
    return {"verified": True, "scope": "cell", "unit": unit,
            "meaning": "simulation wire/receipt consistency ONLY", "observed_spread": spread,
            "required_not_collected": receipt["required_not_collected"]}


def collect_unit(root, plan, cell, fault="none"):
    root.mkdir()
    fixture.write_json(root / "plan.json", plan)
    receipt = {
        "schema": fixture.UNIT_SCHEMA, "purpose": PURPOSE, "verified": False,
        "model_id": fixture.MODEL, "observations": [], "collection_complete": False,
        "started_utc": baseline.now(),
        "command": [sys.executable, str(Path(__file__).resolve()), "--serve", "--port", str(plan["port"]),
                    "--clients", "4", "--fault", fault, "--foreign",
                    baseline.sentinel_for(plan["cells"][-1], 0, 0),
                    "--timeout", str(plan["server_stall_timeout_s"])],
        "environment": {"HOME": "simulation:fresh-temporary-home", "TMPDIR": "simulation:fresh-temporary-home"},
        "required_not_collected": {key: {"status": "required-not-collected", "reason": reason}
                                   for key, reason in baseline.REQUIRED.items()},
        "unit": {"cell_id": cell["id"], "full_plan_sha256": digest(root / "plan.json"),
                 "runtime_starts": 1, "prefix_state": "fresh-owned-runtime"},
        "binding": {
            "source": {"simulation": PURPOSE, "script_sha256": digest(Path(__file__))},
            "binary_sha256": "SIMULATION-NO-PRODUCTION-BINARY",
            "lock_sha256": "SIMULATION-NO-PRODUCTION-LOCK",
            "hf2q_source_commit": "SIMULATION-NO-SOURCE-ATTESTATION",
            "collector_sha256": {path.name: digest(path) for path in
                                 (Path(baseline.__file__), Path(fixture.__file__), Path(__file__))},
            "current_host": {"macos_version": "SIMULATION", "macos_build": "SIMULATION", "memory_bytes": 0,
                             "model": "SIMULATION-loopback-subprocess"},
            "inputs": {"plan": digest(root / "plan.json")}},
        "payload_unchanged_after": True, "binary_unchanged_after": True, "abort_calls": 0}
    for key, name in (("payload_receipt", "payload-receipt.json"),
                      ("release_receipt", "release-receipt.json"), ("host_receipt", "host-receipt.json")):
        fixture.write_json(root / name, {"simulation": PURPOSE, "identity": key, "no_production_attestation": True})
        receipt["binding"]["inputs"][key] = digest(root / name)
    process = None
    with tempfile.TemporaryDirectory(prefix="adr066-compatible-SIMULATION-home-") as home:
        try:
            with (root / "runtime.log").open("xb") as log:
                process = subprocess.Popen(receipt["command"], stdout=subprocess.PIPE, stderr=log,
                                           env=dict(os.environ, HOME=home, TMPDIR=home))
                require(select.select([process.stdout], [], [], 5)[0], "simulator readiness deadline exceeded")
                require(json.loads(process.stdout.readline()) == {"port": plan["port"], "purpose": PURPOSE},
                        "not our simulated service")
                capture = baseline.Capture(plan, root)
                receipt["models_ready"] = capture.json("/v1/models", None, "simulation-models")
                receipt["props_ready"] = capture.json("/props", None, "simulation-props")
                def abort():
                    receipt["abort_calls"] += 1
                    baseline.stop(process, plan["port"])
                baseline.collect_cells(plan, capture, fixture.MODEL, fixture.SETTINGS, [cell],
                                       receipt["observations"], abort)
                receipt["simulation_metrics"] = capture.json("/metrics.json", None, "simulation-final-metrics")
                receipt["collection_complete"] = True
        except BaseException as error:
            receipt["error"] = f"{type(error).__name__}: {error}"
        finally:
            receipt["cleanup"] = baseline.stop(process, plan["port"])
            if process is not None and process.stdout is not None:
                process.stdout.close()
    receipt["finished_utc"] = baseline.now()
    receipt["cleanup"]["scratch_home_removed"] = not Path(home).exists()
    receipt["verified"] = receipt["collection_complete"] and all(receipt["cleanup"].values())
    receipt["files"] = fixture.inventory(root)
    fixture.write_json(root / "receipt.json", receipt)
    return receipt


def serve(args):
    class TimeoutServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(args.timeout)
            return connection, address

    with TimeoutServer(("127.0.0.1", args.port), fixture.SimulationHandler) as server:
        server.lock = threading.Lock()
        server.requests = server.active = server.max_active = server.models_requests = 0
        server.readiness = "immediate"
        server.prefixes = {}
        server.cohorts = {n: threading.Barrier(n) for n in (1, args.clients)}
        server.fault, server.foreign = args.fault, args.foreign
        print(json.dumps({"port": server.server_port, "purpose": PURPOSE}), flush=True)
        server.serve_forever(poll_interval=.05)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--clients", type=int, choices=(1, 4), required=True)
    parser.add_argument("--fault", choices=("none", "malformed", "generation503"), default="none")
    parser.add_argument("--foreign", default="")
    parser.add_argument("--timeout", type=int, required=True)
    arguments = parser.parse_args()
    parser.error("--timeout must be positive") if arguments.timeout <= 0 else serve(arguments)
