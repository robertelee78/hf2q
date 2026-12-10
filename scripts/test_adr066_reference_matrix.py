#!/usr/bin/env python3
"""Scaled SOCKET/SSE consumer simulation, NEVER B2/model/performance evidence.

Run: python3 -m unittest discover -s scripts -p test_adr066_reference_matrix.py
Set ADR066_MATRIX_PROOF_ROOT to retain raw successful and failed attempts.
The --serve mode is an owned, loopback-only scripted service, not inference.
"""
import argparse
from contextlib import redirect_stdout
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

import capture_adr066_reference_baseline as baseline
import adr066_reference_matrix as matrix
from adr066_reference_wire import digest, encode, usage_counts
from verify_adr066_reference_lock import require

PURPOSE = matrix.SIMULATION_PURPOSE
PLAN_SCHEMA = matrix.SIMULATION_PLAN_SCHEMA
UNIT_SCHEMA = matrix.SIMULATION_CELL_SCHEMA
MODEL = "SIMULATION-character-ids-NO-B2-NO-model"
SETTINGS = {"simulation": PURPOSE, "tokenizer": "unicode-character-ids", "max_concurrent": 4}


def write_json(path, value):
    path.write_bytes(encode(value) + b"\n")


def inventory(directory):
    return {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p != directory / "receipt.json"}


def scaled_plan(original):
    plan = copy.deepcopy(original)
    plan.update(schema=PLAN_SCHEMA, purpose=PURPOSE, server_profile=SETTINGS,
                original_full_plan=copy.deepcopy(original),
                original_full_plan_sha256=hashlib.sha256(encode(original) + b"\n").hexdigest())
    for cell in plan["cells"]:
        cell["cold_prompt_tokens"] = {"8K": 512, "128K": 640, "near1M": 768}[cell["label"]]
        cell["warm_prompt_tokens"] = cell["cold_prompt_tokens"] + plan["suffix_tokens"]
    return plan


def validate_simulation_plan(plan):
    require(plan["schema"] == PLAN_SCHEMA and plan["purpose"] == PURPOSE, "not an explicit simulation plan")
    original = plan["original_full_plan"]
    baseline.validate_plan(original)
    require(plan == scaled_plan(original), "simulation topology or immutable original metadata differs")
    require(plan["generation_requests"] == 540 and plan["repeats"] == 5 and plan["warmups"] == 1,
            "simulation must retain all 18 cells and 540 requests")


def validate_simulation_unit(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "receipt.json").read_bytes())
    require(receipt["schema"] == UNIT_SCHEMA and receipt["purpose"] == PURPOSE, "not a simulation unit")
    require(receipt["verified"] and receipt["collection_complete"], "failed simulation unit")
    require(all(receipt["cleanup"][k] for k in ("process_stopped", "listener_gone", "scratch_home_removed")),
            "simulation cleanup incomplete")
    plan = json.loads((directory / "plan.json").read_bytes())
    validate_simulation_plan(plan)
    require(receipt["files"] == inventory(directory), "simulation bundle membership/digest differs")
    require(receipt["binding"]["inputs"]["plan"] == digest(directory / "plan.json"), "plan binding differs")
    for key, name in (("payload_receipt", "payload-receipt.json"), ("release_receipt", "release-receipt.json"),
                      ("host_receipt", "host-receipt.json")):
        require(receipt["binding"]["inputs"][key] == digest(directory / name), "simulation input binding differs")
    require(receipt["unit"]["full_plan_sha256"] == digest(directory / "plan.json"), "unit plan differs")
    require(receipt["unit"]["runtime_starts"] == 1 and receipt["unit"]["prefix_state"] == "fresh-owned-runtime",
            "simulation is not a fresh owned unit")
    cells = [c for c in plan["cells"] if c["id"] == receipt["unit"]["cell_id"]]
    require(len(cells) == 1, "unknown simulation cell")
    spread = baseline.replay_observations(directory, plan, receipt, cells)
    require(not any(o["foreign_sentinels"] for o in receipt["observations"]), "foreign sentinel isolation failure")
    return {"verified": True, "meaning": "simulation wire/receipt consistency ONLY", "scope": "cell",
            "unit": receipt["unit"], "observed_spread": spread,
            "required_not_collected": receipt["required_not_collected"]}


def event(model, delta=None, finish=None, usage=None, timings=None):
    return b"data: " + encode({"id": "chatcmpl-SIMULATION", "model": model,
        "choices": [] if usage is not None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
        "usage": usage, "timings": timings}) + b"\n\n"


class SimulationHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.handle_request(None)

    def do_POST(self):
        self.handle_request(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

    def handle_request(self, body):
        server = self.server
        route = self.path
        if route == "/props":
            value = {"settings": SETTINGS, "default_generation_settings": {"n_ctx": baseline.CONTEXT}}
        elif route == "/v1/models":
            value = {"data": [{"id": MODEL, "loaded": True, "state": "ready",
                               "meta": {"architecture": "SIMULATION-NOT-deepseek"}}]}
        elif route == "/tokenize":
            value = {"tokens": [ord(c) for c in body["content"]]}
        elif route == "/detokenize":
            value = {"content": "".join(chr(c) for c in body["tokens"])}
        elif route == "/metrics.json":
            with server.lock:
                value = {"simulation": PURPOSE, "generation_requests": server.requests,
                         "max_active": server.max_active, "pid": os.getpid()}
        elif route == "/v1/chat/completions":
            self.chat(body)
            return
        else:
            self.send_error(404)
            return
        self.send_payload(encode(value), "application/json")

    def send_payload(self, payload, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()
        self.close_connection = True

    def chat(self, body):
        server = self.server
        content = body["messages"][0]["content"]
        rendered = baseline.render(content)
        key = body["prompt_cache_key"]
        with server.lock:
            server.requests += 1
            server.active += 1
            server.max_active = max(server.max_active, server.active)
            previous = server.prefixes.get(key, "")
            server.prefixes[key] = rendered
        try:
            # This barrier proves actual simultaneous handlers, not client wiring.
            server.cohorts[int(key.split("-")[1])].wait(timeout=4)
            if server.fault == "malformed":
                self.send_payload(b"data: {invalid}\n\n", "text/event-stream")
                return
            common = next((i for i, (a, b) in enumerate(zip(previous, rendered)) if a != b),
                          min(len(previous), len(rendered)))
            sentinel = re.search(r"Session (B6_\S+)\. Begin", content)[1]
            observed_failure = server.fault == "observed-failures" or (
                server.fault == "none" and sentinel == "B6_8K_1_R2_CLIENT0_END")
            cached = (0 if previous else 1) if observed_failure else common
            generated = 1 if observed_failure else body["max_tokens"]
            text = "SIMULATION response without sentinel" if observed_failure else sentinel + " SIMULATION only"
            if server.fault == "foreign":
                text += " " + server.foreign
            usage = {"prompt_tokens": len(rendered), "completion_tokens": generated,
                     "total_tokens": len(rendered) + generated,
                     "prompt_tokens_details": {"cached_tokens": cached}}
            timings = {"prompt_n": len(rendered), "cached_n": cached, "predicted_n": generated,
                       "prompt_ms": 10, "predicted_ms": 10, "tokenize_ms": 1,
                       "prompt_per_second": (len(rendered) - cached) * 100,
                       "predicted_per_second": generated * 100}
            payload = event(MODEL, {"role": "assistant", "content": ""})
            payload += event(MODEL, {"content": text}) + event(MODEL, finish="stop")
            payload += event(MODEL, usage=usage, timings=timings) + b"data: [DONE]\n\n"
            self.send_payload(payload, "text/event-stream")
        except (BrokenPipeError, ConnectionResetError):
            pass  # Parent deliberately kills only this owned simulator on a reader failure.
        finally:
            with server.lock:
                server.active -= 1


def serve(args):
    ThreadingHTTPServer.allow_reuse_address = True
    with ThreadingHTTPServer(("127.0.0.1", args.port), SimulationHandler) as server:
        server.daemon_threads = True
        server.lock = threading.Lock()
        server.requests = server.active = server.max_active = 0
        server.prefixes = {}
        server.cohorts = {n: threading.Barrier(n) for n in (1, args.clients)}
        server.fault = args.fault
        server.foreign = args.foreign
        print(json.dumps({"port": server.server_port, "purpose": PURPOSE}), flush=True)
        server.serve_forever(poll_interval=.05)


def collect_unit(root, plan, cell, fault="none"):
    root.mkdir()
    write_json(root / "plan.json", plan)
    receipt = {"schema": UNIT_SCHEMA, "purpose": PURPOSE, "verified": False,
               "model_id": MODEL, "observations": [], "collection_complete": False,
               "started_utc": baseline.now(),
               "command": [sys.executable, str(Path(__file__).resolve()), "--serve", "--port", str(plan["port"]),
                           "--clients", "4", "--fault", fault, "--foreign",
                           baseline.sentinel_for(plan["cells"][-1], 0, 0)],
               "environment": {"HOME": "simulation:fresh-temporary-home", "TMPDIR": "simulation:fresh-temporary-home"},
               "required_not_collected": {k: {"status": "required-not-collected", "reason": v}
                                          for k, v in baseline.REQUIRED.items()},
               "unit": {"cell_id": cell["id"], "full_plan_sha256": digest(root / "plan.json"),
                        "runtime_starts": 1, "prefix_state": "fresh-owned-runtime"},
               "binding": {"source": {"simulation": PURPOSE, "script_sha256": digest(Path(__file__))},
                           "binary_sha256": "SIMULATION-NO-PRODUCTION-BINARY",
                           "lock_sha256": "SIMULATION-NO-PRODUCTION-LOCK",
                           "hf2q_source_commit": "SIMULATION-NO-SOURCE-ATTESTATION",
                           "collector_sha256": {p.name: digest(p) for p in
                               (Path(baseline.__file__), Path(__file__))},
                           "current_host": {"macos_version": "SIMULATION", "macos_build": "SIMULATION",
                                            "memory_bytes": 0, "model": "SIMULATION-loopback-subprocess"},
                           "inputs": {"plan": digest(root / "plan.json")}},
               "payload_unchanged_after": True, "binary_unchanged_after": True}
    for key, name in (("payload_receipt", "payload-receipt.json"),
                      ("release_receipt", "release-receipt.json"), ("host_receipt", "host-receipt.json")):
        write_json(root / name, {"simulation": PURPOSE, "identity": key, "no_production_attestation": True})
        receipt["binding"]["inputs"][key] = digest(root / name)
    process = None
    receipt["abort_calls"] = 0
    with tempfile.TemporaryDirectory(prefix="adr066-matrix-simulation-home-") as home:
        try:
            with (root / "runtime.log").open("xb") as log:
                process = subprocess.Popen(receipt["command"], stdout=subprocess.PIPE, stderr=log,
                    env=dict(os.environ, HOME=home, TMPDIR=home))
                require(select.select([process.stdout], [], [], 5)[0], "simulator readiness deadline exceeded")
                ready = json.loads(process.stdout.readline())
                require(ready == {"port": plan["port"], "purpose": PURPOSE}, "not our simulated service")
                capture = baseline.Capture(plan, root)
                receipt["models_ready"] = capture.json("/v1/models", None, "simulation-models")
                receipt["props_ready"] = capture.json("/props", None, "simulation-props")
                def abort():
                    receipt["abort_calls"] += 1
                    baseline.stop(process, plan["port"])
                baseline.collect_cells(plan, capture, MODEL, SETTINGS, [cell], receipt["observations"], abort)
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
    receipt["verified"] = receipt["collection_complete"] and all(receipt["cleanup"][k] for k in
        ("process_stopped", "listener_gone", "scratch_home_removed"))
    receipt["files"] = inventory(root)
    write_json(root / "receipt.json", receipt)
    return receipt


class MatrixSocketConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        retained = os.environ.get("ADR066_MATRIX_PROOF_ROOT")
        if retained:
            Path(retained).mkdir(parents=True, exist_ok=True)
            cls.root = Path(tempfile.mkdtemp(prefix="matrix-simulation-", dir=retained))
        else:
            temporary = tempfile.TemporaryDirectory(prefix="adr066-matrix-simulation-")
            cls.addClassCleanup(temporary.cleanup)
            cls.root = Path(temporary.name)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        corpus = cls.root / "corpus.txt"
        corpus.write_text("Explicit scripted service simulation, no model or timing evidence.\n")
        original_path = cls.root / "immutable-real-full-plan.json"
        with redirect_stdout(io.StringIO()):
            baseline.make_plan(argparse.Namespace(corpus=corpus, output=original_path, output_tokens=16,
                suffix_tokens=32, repeats=5, warmups=1, port=port, ready_timeout=5,
                request_timeout=8, stall_timeout=5, wire_bytes=1024 * 1024))
        cls.plan = scaled_plan(json.loads(original_path.read_bytes()))
        validate_simulation_plan(cls.plan)
        cls.plan_path = cls.root / "simulation-plan.json"
        write_json(cls.plan_path, cls.plan)
        cls.units = []
        for cell in cls.plan["cells"]:
            unit = cls.root / cell["id"]
            receipt = collect_unit(unit, cls.plan, cell)
            require(receipt["verified"], f"simulation fixture collection failed: {receipt.get('error')}; {unit}")
            validate_simulation_unit(unit)
            cls.units.append(unit)

    def aggregate(self, units, output=None, plan_path=None):
        return matrix._aggregate(plan_path or self.plan_path, units, output or self.case / "aggregate",
            purpose=PURPOSE, plan_validator=validate_simulation_plan, unit_validator=validate_simulation_unit)

    def setUp(self):
        self.case = Path(tempfile.mkdtemp(prefix=self._testMethodName + "-", dir=self.root))

    def altered(self, mutate, index=0):
        target = self.case / "altered-unit"
        shutil.copytree(self.units[index], target)
        receipt = json.loads((target / "receipt.json").read_bytes())
        mutate(receipt, target)
        receipt["files"] = inventory(target)
        write_json(target / "receipt.json", receipt)
        units = list(self.units)
        units[index] = target
        return units

    def reject(self, units, plan_path=None):
        with self.assertRaises((ValueError, KeyError, OSError)):
            self.aggregate(units, plan_path=plan_path)
        failed = json.loads((self.case / "aggregate/receipt.json").read_bytes())
        self.assertFalse(failed["verified"])
        self.assertTrue(failed.get("error") or failed.get("reason"))
        self.assertEqual([entry["supplied_path"] for entry in failed["units"]], [str(p) for p in units])
        self.assertTrue(all("receipt_sha256" in entry and "plan_sha256" in entry for entry in failed["units"]))

    def test_whole_matrix_serial_four_client_and_portable_replay(self):
        receipt = self.aggregate(self.units)
        self.assertTrue(receipt["verified"])
        receipts = [json.loads((p / "receipt.json").read_bytes()) for p in self.units]
        self.assertEqual(sum(len(r["observations"]) for r in receipts), 540)
        self.assertEqual(sum(r["unit"]["runtime_starts"] for r in receipts), 18)
        for cell, unit in zip(self.plan["cells"], receipts):
            self.assertEqual(unit["simulation_metrics"]["max_active"], cell["clients"])
            self.assertEqual(unit["simulation_metrics"]["generation_requests"], cell["clients"] * 12)
        self.assertEqual(self.plan["original_full_plan"]["model_loads"], 3)
        self.assertEqual(receipt["runtime_starts"], 18)
        self.assertTrue(any(row["isolation"] == "not-demonstrated" for row in receipt["observed_outcomes"]))
        self.assertTrue(any(row["completion_tokens"] == 1 for row in receipt["observed_outcomes"]))
        self.assertTrue(any(row["cache_observation"]["cold_zero_reuse"] is False for row in receipt["observed_outcomes"]))
        with self.assertRaises(FileExistsError):
            self.aggregate(self.units)
        self.assertEqual(receipt["monolithic_model_loads"], 3)
        checked = matrix._validate_aggregate(self.case / "aggregate", purpose=PURPOSE,
            plan_validator=validate_simulation_plan, unit_validator=validate_simulation_unit)
        self.assertEqual(checked["observed_spread"], receipt["observed_spread"])
        portable = self.case / "portable"
        portable.mkdir()
        # Hard links preserve immutable raw bytes without copying the matrix's many artifacts.
        for unit in self.units:
            destination = portable / unit.name
            shutil.copytree(unit, destination, copy_function=os.link)
        # Preserve relative sibling layout when moving the aggregate and all its explicit inputs.
        moved_aggregate = portable / self.case.name / "aggregate"
        moved_aggregate.parent.mkdir()
        shutil.copytree(self.case / "aggregate", moved_aggregate)
        saved = json.loads((moved_aggregate / "receipt.json").read_bytes())
        self.assertTrue(all(not Path(entry["path"]).is_absolute() for entry in saved["units"]))
        again = matrix._validate_aggregate(moved_aggregate, purpose=PURPOSE,
            plan_validator=validate_simulation_plan, unit_validator=validate_simulation_unit)
        self.assertEqual(again["observed_spread"], receipt["observed_spread"])
        self.assertEqual(again["required_not_collected"], receipt["required_not_collected"])
        with self.assertRaises((ValueError, KeyError)):
            matrix.validate_aggregate(self.case / "aggregate")

    def test_production_consumers_refuse_simulation(self):
        with self.assertRaises(ValueError):
            baseline.validate_plan(self.plan)
        with self.assertRaises(ValueError):
            baseline.validate_bundle(self.units[0])
        with self.assertRaises(ValueError):
            matrix.aggregate(self.plan_path, self.units, self.case / "production-refusal")

    def test_missing_cell(self):
        self.reject(self.units[:-1])

    def test_duplicate_cell(self):
        duplicate = self.case / "duplicate-cell"
        shutil.copytree(self.units[0], duplicate)
        self.reject([self.units[0], duplicate] + self.units[2:])

    def test_extra_cell(self):
        self.reject(self.altered(lambda r, _: r["unit"].update(cell_id="extra-simulation-cell")))

    def test_supplied_plan_mismatch(self):
        plan = copy.deepcopy(self.plan)
        plan["original_full_plan"]["corpus"] += " changed"
        path = self.case / "changed-plan.json"
        write_json(path, plan)
        self.reject(self.units, path)

    def test_failed_unit(self):
        self.reject(self.altered(lambda r, _: r.update(verified=False)))

    def test_file_digest_and_membership_are_authoritative(self):
        for mode in ("changed", "extra", "missing"):
            with self.subTest(mode=mode):
                target = self.case / mode
                shutil.copytree(self.units[0], target)
                if mode == "changed":
                    (target / "runtime.log").write_text("changed after receipt")
                elif mode == "extra":
                    (target / "unlisted.txt").write_text("unlisted")
                else:
                    (target / "runtime.log").unlink()
                with self.assertRaises((ValueError, OSError)):
                    validate_simulation_unit(target)

    def test_raw_sse_failure_is_not_hidden_by_refreshed_inventory(self):
        def corrupt(receipt, root):
            wire = root / receipt["observations"][0]["wire_directory"] / "response.http"
            wire.write_bytes(wire.read_bytes().replace(b"[DONE]", b"[FAIL]"))
        self.reject(self.altered(corrupt))

    def test_replay_cannot_borrow_unbound_wire_from_another_bundle(self):
        def borrow(receipt, _):
            wire = receipt["observations"][0]["wire_directory"]
            receipt["observations"][0]["wire_directory"] = str(self.units[0] / wire)
        self.reject(self.altered(borrow))

    def test_observed_failures_remain_observations_not_acceptance(self):
        root = self.case / "observed-failures"
        receipt = collect_unit(root, self.plan, self.plan["cells"][0], "observed-failures")
        self.assertTrue(receipt["verified"], receipt.get("error"))
        result = validate_simulation_unit(root)
        self.assertTrue(result["required_not_collected"])
        for row in receipt["observations"]:
            self.assertEqual(row["isolation"], "not-demonstrated")
            self.assertEqual(usage_counts(row["usage"])[2], 1)
            if row["metadata"]["phase"] == "cold":
                self.assertFalse(row["cache_observation"]["cold_zero_reuse"])
            else:
                self.assertGreater(row["cache_observation"]["warm_reuse_slack_tokens"], 0)

    def test_foreign_sentinel_fails_isolation(self):
        root = self.case / "foreign"
        receipt = collect_unit(root, self.plan, self.plan["cells"][0], "foreign")
        with self.assertRaises(ValueError):
            validate_simulation_unit(root)
        self.assertTrue(receipt["observations"])
        self.assertEqual(receipt["observations"][0]["isolation"], "failed")

    def test_malformed_live_stream_aborts_only_owned_runtime(self):
        root = self.case / "malformed"
        cell = next(c for c in self.plan["cells"] if c["clients"] == 4)
        receipt = collect_unit(root, self.plan, cell, "malformed")
        self.assertFalse(receipt["verified"])
        self.assertEqual(receipt["abort_calls"], 1)
        self.assertTrue(all(receipt["cleanup"][k] for k in
                            ("process_stopped", "listener_gone", "scratch_home_removed")))
        captures = list(root.glob("stream-*/transport.json"))
        self.assertEqual(len(captures), 4)
        self.assertTrue(any("error" in json.loads(p.read_bytes()) for p in captures))


def binding_rejection(field):
    def test(self):
        def mutate(receipt, _):
            if field == "current_host":
                receipt["binding"][field]["model"] = "SIMULATION-other-host"
            else:
                receipt["binding"][field] = {"different": "SIMULATION"}
        self.reject(self.altered(mutate))
    return test


def identity_rejection(field, value):
    def test(self):
        self.reject(self.altered(lambda r, _: r["observations"][0]["metadata"].__setitem__(field, value)))
    return test


def receipt_rejection(case):
    def test(self):
        def mutate(receipt, root):
            if case == "model":
                receipt["model_id"] = "SIMULATION-other-model"
            elif case == "profile":
                receipt["props_ready"]["settings"] = {"simulation": "changed-profile"}
            elif case == "payload":
                write_json(root / "payload-receipt.json", {"simulation": PURPOSE, "identity": "other-scripted-payload"})
                receipt["binding"]["inputs"]["payload_receipt"] = digest(root / "payload-receipt.json")
            elif case == "unit_plan":
                original = copy.deepcopy(self.plan["original_full_plan"])
                original["port"] = 1024 if original["port"] != 1024 else 1025
                write_json(root / "plan.json", scaled_plan(original))
                receipt["binding"]["inputs"]["plan"] = digest(root / "plan.json")
                receipt["unit"]["full_plan_sha256"] = digest(root / "plan.json")
            elif case == "missing_row":
                receipt["observations"].pop()
            else:
                receipt["observations"][1] = copy.deepcopy(receipt["observations"][0])
        self.reject(self.altered(mutate))
    return test


for _case in ("model", "profile", "payload", "unit_plan", "missing_row", "duplicate_row"):
    setattr(MatrixSocketConsumerTests, "test_rejects_" + _case, receipt_rejection(_case))
for _field in ("source", "binary_sha256", "current_host", "collector_sha256", "lock_sha256", "hf2q_source_commit"):
    setattr(MatrixSocketConsumerTests, "test_rejects_binding_" + _field, binding_rejection(_field))
for _field, _value in (("phase", "warm"), ("repeat", 99), ("client", 99), ("warmup", False),
                       ("cell", "wrong-cell")):
    setattr(MatrixSocketConsumerTests, "test_rejects_identity_" + _field, identity_rejection(_field, _value))


if __name__ == "__main__":
    if "--serve" in sys.argv:
        parser = argparse.ArgumentParser(description="Explicit loopback simulation; no B2/model identity")
        parser.add_argument("--serve", action="store_true")
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--clients", type=int, choices=(1, 4), required=True)
        parser.add_argument("--fault", choices=("none", "malformed", "foreign", "observed-failures"), default="none")
        parser.add_argument("--foreign", default="")
        serve(parser.parse_args())
    else:
        unittest.main()
