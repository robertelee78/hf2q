#!/usr/bin/env python3
"""Isolated HTTP consumers; no model or fabricated transaction qualification."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import gemma_joint_tool_cohort as cohort


SCRIPTS = Path(__file__).resolve().parent
RUST_SOURCE = "fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result"
SOURCE_SYSTEM = "You are a coding agent. Use the provided tool exactly once and preserve source code byte for byte."


def tool_response(name="emit_source", arguments=None, cached=0):
    if arguments is None:
        arguments = {"content": RUST_SOURCE}
    return {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": "", "tool_calls": [{
            "id": "fixture-call", "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments)}}]}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                  "prompt_tokens_details": {"cached_tokens": cached}},
        "x_hf2q_timing": {"time_to_first_token_ms": 1}}


@contextmanager
def fixture_server(clients, log, mode="valid", legacy=False):
    requests = []
    lock = threading.Lock()
    all_arrived = threading.Barrier(clients)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            request = json.loads(body)
            with lock:
                requests.append(request)
                sequence = len(requests)
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            if not legacy:
                try:
                    # A serial client cannot obtain even its first response.
                    all_arrived.wait(timeout=2)
                except threading.BrokenBarrierError:
                    self.send_error(503)
                    return
                with lock:
                    if sequence == 1:
                        if mode == "rewrite":
                            log.write_bytes(b"X" * log.stat().st_size)
                        elif mode == "truncate-log":
                            log.write_bytes(b"")
                        elif mode == "rotate":
                            old = log.read_bytes()
                            log.rename(log.with_suffix(".old"))
                            log.write_bytes(old)
                        elif mode == "symlink-log":
                            old = log.with_suffix(".old")
                            log.rename(old)
                            log.symlink_to(old)
                    with log.open("ab") as output:
                        output.write(b"source HTTP request completed\n")
            response = tool_response()
            if legacy and request["tools"][0]["function"]["name"] == "read_file":
                response = tool_response("read_file", {"path": "/fixture/Cargo.toml"},
                                         cached=0 if sequence == 1 else 100)
                if request["messages"][-1]["role"] == "tool":
                    response["choices"][0] = {"index": 0, "finish_reason": "stop", "message": {
                        "role": "assistant", "content": "FIXTURE_OK"}}
                elif request.get("stream"):
                    choice = response["choices"][0]
                    call = choice["message"]["tool_calls"][0]
                    call["index"] = 0
                    event = {"choices": [{"index": 0, "delta": {"tool_calls": [call]},
                                          "finish_reason": "tool_calls"}], "usage": response["usage"]}
                    raw = ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode()
                    self.send_body(raw, content_type="text/event-stream")
                    return
            else:
                if mode == "wrong-tool":
                    response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "read_file"
                elif mode in ("wrong-args", "missing-args", "broken-args"):
                    function = response["choices"][0]["message"]["tool_calls"][0]["function"]
                    function["arguments"] = {"wrong-args": json.dumps({"content": RUST_SOURCE.replace("<'_>", "")}),
                                             "missing-args": "{}", "broken-args": "{"}[mode]
                elif mode == "length":
                    response["choices"][0]["finish_reason"] = "length"
                elif mode == "two-tools":
                    calls = response["choices"][0]["message"]["tool_calls"]
                    calls.append(copy.deepcopy(calls[0]))
                elif mode == "api-error":
                    response = {"error": {"message": "fixture refusal"}}
            raw = json.dumps(response).encode()
            if mode == "invalid-json":
                raw = b'{"choices":'
            elif mode == "multiple-json":
                raw += b"\n" + raw
            elif mode == "timeout":
                time.sleep(0.4)
            try:
                self.send_body(raw, status=500 if mode == "http-error" else 200,
                               truncated=mode == "truncated")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_body(self, raw, status=200, content_type="application/json", truncated=False):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw) + (50 if truncated else 0)))
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.log = self.root / "server.log"
        self.initial = b"earlier unrelated joint event requests=8 advanced_tokens=2048\n"
        self.log.write_bytes(self.initial)
        self.output = self.root / "cohort"

    def invoke(self, url, clients=4, phase=None, output=None):
        return subprocess.run([
            sys.executable, str(SCRIPTS / "gemma_joint_tool_cohort.py"),
            "--base-url", url, "--model", "fixture-gemma", "--clients", str(clients),
            "--phase", phase or ("four-slots" if clients == 4 else "eight-slots"),
            "--server-log", str(self.log), "--output", str(output or self.output)],
            capture_output=True, text=True, timeout=8)

    def summary(self):
        return json.loads((self.output / "summary.json").read_text())

    def test_both_phases_concurrent_byte_exact_retained_and_bound(self):
        identities = set()
        for clients in (4, 8):
            self.output = self.root / str(clients)
            before = self.log.read_bytes()
            with fixture_server(clients, self.log) as (url, requests):
                result = self.invoke(url, clients)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = self.summary()
            self.assertEqual(summary["status"], "pass")
            self.assertEqual(summary["phase"], "four-slots" if clients == 4 else "eight-slots")
            self.assertEqual(summary["clients"], clients)
            self.assertEqual(len(requests), clients)
            self.assertNotIn("multi_slot_transactions", summary)
            expected_names = {f"{kind}-{i}.json" for i in range(clients) for kind in ("request", "response")}
            self.assertEqual(set(summary["files_sha256"]), expected_names)
            self.assertEqual({p.name for p in self.output.iterdir()}, expected_names | {
                "summary.json", "server-log-baseline.json", "server-log-delta.log"})
            for name, sha in summary["files_sha256"].items():
                path = self.output / name
                self.assertFalse(path.is_symlink())
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha)
            baseline = json.loads((self.output / "server-log-baseline.json").read_text())
            self.assertEqual(baseline["bytes"], len(before))
            self.assertEqual(baseline["sha256"], hashlib.sha256(before).hexdigest())
            self.assertEqual(baseline["inode"], self.log.stat().st_ino)
            self.assertEqual(summary["server_log_baseline_sha256"],
                             hashlib.sha256((self.output / "server-log-baseline.json").read_bytes()).hexdigest())
            delta = (self.output / "server-log-delta.log").read_bytes()
            self.assertEqual(delta, b"source HTTP request completed\n" * clients)
            self.assertNotIn(b"earlier unrelated", delta)
            self.assertEqual(summary["server_log_delta_sha256"], hashlib.sha256(delta).hexdigest())
            for index in range(clients):
                request = json.loads((self.output / f"request-{index}.json").read_text())
                self.assertIn(request, requests)
                self.assertEqual(request["model"], "fixture-gemma")
                self.assertEqual(request["max_tokens"], 256)
                self.assertEqual(request["temperature"], 0)
                self.assertEqual(request["tool_choice"], "required")
                self.assertIs(request["stream"], False)
                identity, system = request["messages"][0]["content"].split("\n", 1)
                self.assertEqual(system, SOURCE_SYSTEM)
                self.assertTrue(identity.startswith(f"cold-source phase={summary['phase']} run="))
                self.assertTrue(identity.endswith(f" client={index}"))
                self.assertNotIn(identity, identities)
                identities.add(identity)
                self.assertEqual(request["messages"][1]["content"],
                                 "Call emit_source exactly once with content equal to the following line. Do not explain.\n" + RUST_SOURCE)
                function = request["tools"][0]["function"]
                self.assertEqual(function, {"name": "emit_source", "description": "Emit source code without changing it",
                    "parameters": {"type": "object", "properties": {"content": {"type": "string"}},
                                   "required": ["content"], "additionalProperties": False}})
                response = json.loads((self.output / f"response-{index}.json").read_text())
                arguments = json.loads(response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
                self.assertEqual(arguments["content"].encode(), RUST_SOURCE.encode())

    def test_new_run_identity_even_in_same_phase(self):
        runs = []
        for attempt in range(2):
            self.output = self.root / str(attempt)
            with fixture_server(4, self.log) as (url, requests):
                result = self.invoke(url)
            self.assertEqual(result.returncode, 0, result.stderr)
            runs.append({r["messages"][0]["content"].split("\n")[0] for r in requests})
        self.assertFalse(runs[0] & runs[1])

    def test_failed_http_and_semantics_retained_without_retry(self):
        for mode in ("http-error", "truncated", "invalid-json", "multiple-json", "api-error", "length",
                     "wrong-tool", "wrong-args", "missing-args", "broken-args", "two-tools"):
            with self.subTest(mode=mode):
                self.output = self.root / mode
                with fixture_server(4, self.log, mode) as (url, requests):
                    result = self.invoke(url)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(len(requests), 4)
                summary = self.summary()
                self.assertEqual(summary["status"], "fail")
                self.assertEqual(len(summary["files_sha256"]), 8)
                for index in range(4):
                    self.assertTrue((self.output / f"response-{index}.json").read_bytes())
                self.assertTrue(summary["errors"])

    def test_append_only_refusals(self):
        for mode in ("rewrite", "truncate-log", "rotate", "symlink-log"):
            with self.subTest(mode=mode):
                self.log = self.root / f"{mode}.log"
                self.log.write_bytes(self.initial * 10)
                self.output = self.root / mode
                with fixture_server(4, self.log, mode) as (url, requests):
                    result = self.invoke(url)
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(requests), 4)
                summary = self.summary()
                self.assertEqual(summary["status"], "fail")
                self.assertNotIn("server_log_delta_sha256", summary)
                self.assertEqual(len(summary["files_sha256"]), 8)

    def test_existing_output_phase_mismatch_and_symlinks_refuse_before_http(self):
        with fixture_server(4, self.log) as (url, requests):
            self.output.mkdir()
            marker = self.output / "response-0.json"
            marker.write_text("preserve me")
            self.assertNotEqual(self.invoke(url).returncode, 0)
            self.assertEqual(marker.read_text(), "preserve me")
            self.assertNotEqual(self.invoke(url, phase="eight-slots").returncode, 0)
            target = self.root / "target"
            target.mkdir()
            link = self.root / "link"
            link.symlink_to(target, target_is_directory=True)
            self.assertNotEqual(self.invoke(url, output=link).returncode, 0)
            self.assertEqual(list(target.iterdir()), [])
            self.assertEqual(requests, [])

    def test_symlink_server_log_refuses_before_http(self):
        actual = self.root / "actual.log"
        self.log.rename(actual)
        self.log.symlink_to(actual)
        with fixture_server(4, self.log) as (url, requests):
            result = self.invoke(url)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(requests, [])
        self.assertEqual(self.summary()["status"], "fail")

    def test_whole_cohort_deadline_bounds_all_concurrent_requests(self):
        with fixture_server(4, self.log, "timeout") as (url, requests):
            args = argparse.Namespace(base_url=url, model="fixture-gemma", clients=4,
                                      phase="four-slots", server_log=self.log, output=self.output)
            started = time.monotonic()
            with mock.patch.object(cohort, "COHORT_TIMEOUT_SECONDS", 0.25):
                summary = cohort.run(args)
            elapsed = time.monotonic() - started
            self.assertEqual(len(requests), 4)
        self.assertEqual(summary["status"], "fail")
        self.assertLess(elapsed, 0.8)
        self.assertTrue(any("timed out" in error.lower() or "deadline" in error.lower()
                            for error in summary["errors"]))

    def test_existing_agentic_gate_uses_shared_consumer_without_control_changes(self):
        for mode in ("valid", "wrong-tool", "wrong-args", "length"):
            with self.subTest(mode=mode):
                with fixture_server(1, self.log, mode, legacy=True) as (url, requests):
                    env = {**os.environ, "BASE_URL": url, "MODEL": "fixture-deepseek",
                           "EXPECTED_PATH": "/fixture/Cargo.toml", "SENTINEL": "FIXTURE_OK",
                           "TOOL_RESULT_PATH": str(SCRIPTS.parent / "Cargo.toml"),
                           "CURL_MAX_TIME_SECONDS": "3", "RUN_ID": "fixture-caller"}
                    result = subprocess.run(["bash", str(SCRIPTS / "test_deepseek4_agentic.sh")],
                                            env=env, capture_output=True, text=True, timeout=8)
                self.assertEqual(len(requests), 6, result.stderr)
                request = requests[-1]
                self.assertEqual(request["messages"][0]["content"], SOURCE_SYSTEM)
                self.assertEqual(request["max_tokens"], 256)
                self.assertEqual(request["tool_choice"], "required")
                self.assertEqual(requests[0]["tools"][0]["function"]["name"], "read_file")
                self.assertEqual(requests[2]["tool_choice"], "auto")
                self.assertIs(requests[3]["stream"], True)
                self.assertEqual(requests[4]["messages"][-1]["role"], "tool")
                if mode == "valid":
                    self.assertEqual(result.returncode, 0, result.stderr)
                    receipt = json.loads(result.stdout)
                    self.assertTrue(receipt["source_tool_syntax_pass"])
                    self.assertTrue(receipt["cached_replay_equal"])
                    self.assertTrue(receipt["sse_tool_call_pass"])
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("source tool argument lost or changed", result.stderr)


if __name__ == "__main__":
    unittest.main()
