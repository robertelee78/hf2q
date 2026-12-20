#!/usr/bin/env python3
"""Offline parser/stream/error/cleanup edge checks ONLY; no model/performance evidence.

The integration owner runs these after the source/measurement design freezes.
The bounded loopback simulator speaks the inspected release's HTTP framing;
it does not simulate inference, cache success, quality, or hardware timing.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

from adr066_context_capture import reference_command
from adr066_context_wire import check_settings
from adr066_reference_wire import HTTP, SSE, encode, exchange, replay, timing_rates
from capture_adr066_reference_baseline import CONTEXT, make_plan, stop, validate_plan


def event(delta=None, finish=None, usage=None, timings=None, model="lossless", details=None):
    choices = [] if usage is not None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    if details is not None:
        choices[0]["finish_details"] = details
    return b"data: " + encode({"id": "chatcmpl-edge", "model": model, "choices": choices,
                               "usage": usage, "timings": timings}) + b"\n\n"


USAGE = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
         "prompt_tokens_details": {"cached_tokens": 8}}
TIMINGS = {"prompt_n": 10, "cached_n": 8, "predicted_n": 2, "prompt_ms": 20,
           "predicted_ms": 40, "tokenize_ms": 1, "prompt_per_second": 100, "predicted_per_second": 50}


class WireParserEdges(unittest.TestCase):
    def test_metadata_empty_role_whitespace_and_keepalive_are_not_ttft(self):
        parser = SSE()
        parser.feed(b": keepalive\r\n\r\n" + event({"role": "assistant", "content": ""}), 10)
        parser.feed(event({"content": "  "}) + event({"tool_calls": [{"index": 0, "id": "call-1"}]}), 20)
        self.assertEqual(parser.first, {})
        parser.feed(event({"reasoning_content": "reason"}), 30)
        parser.feed(event({"content": "answer"}), 40)
        parser.feed(event(finish="stop", details="loop_detected"), 50)
        parser.feed(event(usage=USAGE, timings=TIMINGS) + b"data: [DONE]\n\n", 60)
        result = parser.finish_stream(10, 2, "lossless")
        self.assertEqual(result["first_ns"], {"semantic": 30, "reasoning": 30, "content": 40})
        self.assertEqual(result["finish_details"], "loop_detected")
        self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], 8)
        self.assertEqual(result["rates"]["prefill_compute_tokens"], 2)

    def test_utf8_and_event_delimiters_can_cross_reads(self):
        parser = SSE()
        data = event({"content": "café"})
        cut = data.index("é".encode()) + 1
        parser.feed(data[:cut], 10)
        self.assertEqual(parser.first, {})
        parser.feed(data[cut:-1], 20)
        self.assertEqual(parser.first, {})
        parser.feed(data[-1:], 30)
        self.assertEqual(parser.first["semantic"], 30)
        self.assertEqual("".join(parser.text), "café")

    def test_tool_name_or_nonempty_arguments_are_semantic_but_id_is_not(self):
        parser = SSE()
        parser.feed(event({"tool_calls": [{"index": 0, "id": "call-1", "function": {"arguments": " "}}]}), 10)
        self.assertEqual(parser.first, {})
        parser.feed(event({"tool_calls": [{"index": 0, "function": {"name": "read"}}]}), 20)
        self.assertEqual(parser.first, {"tool": 20, "semantic": 20})

    def test_duplicate_done_changed_identity_and_stream_error_fail(self):
        parser = SSE()
        parser.feed(b"data: [DONE]\n\n", 1)
        with self.assertRaisesRegex(ValueError, "after DONE"):
            parser.feed(b"data: [DONE]\n\n", 2)
        parser = SSE()
        parser.feed(event({"role": "assistant"}), 1)
        with self.assertRaisesRegex(ValueError, "identity changed"):
            parser.feed(event({"content": "wrong"}, model="other-model"), 2)
        with self.assertRaisesRegex(ValueError, "SSE error"):
            SSE().feed(b'event: error\ndata: {"error":{"message":"failed"}}\n\n', 2)

    def test_truncation_missing_usage_and_no_semantic_token_never_pass(self):
        for wire, reason in ((event({"content": "answer"})[:-1], "truncated"),
                             (event({"content": "answer"}) + event(finish="stop") + b"data: [DONE]\n\n", "missing exact usage"),
                             (event({"role": "assistant"}) + event(finish="stop") + event(usage=USAGE) + b"data: [DONE]\n\n", "no semantic")):
            with self.subTest(reason=reason):
                parser = SSE()
                parser.feed(wire, 1)
                with self.assertRaisesRegex(ValueError, reason):
                    parser.finish_stream(10, 2, "lossless")

    def test_missing_timing_is_not_derived_from_latency_and_bad_counts_fail(self):
        self.assertEqual(timing_rates(USAGE, None)["status"], "required-not-collected")
        with self.assertRaisesRegex(ValueError, "counts disagree"):
            timing_rates(USAGE, dict(TIMINGS, cached_n=9))
        with self.assertRaisesRegex(ValueError, "rounded counter"):
            timing_rates(USAGE, dict(TIMINGS, prompt_per_second=500))

    def test_http_truncation_and_uninspected_chunk_encoding_fail_closed(self):
        parser = HTTP()
        parser.feed(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n{}", 1)
        with self.assertRaisesRegex(ValueError, "truncated HTTP"):
            parser.finish()
        with self.assertRaisesRegex(ValueError, "uninspected transfer encoding"):
            HTTP().feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 1)


class BoundedHTTPStreamAndCleanupEdges(unittest.TestCase):
    def serve_once(self, pieces):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(2)
        port = listener.getsockname()[1]
        errors = []

        def serve():
            try:
                with listener:
                    connection, _ = listener.accept()
                    with connection:
                        connection.settimeout(2)
                        request = bytearray()
                        while b"\r\n\r\n" not in request:
                            block = connection.recv(4096)
                            if not block:
                                raise ValueError("simulator received truncated request")
                            request.extend(block)
                        head, body = request.split(b"\r\n\r\n", 1)
                        size = int(next(line.split(b":", 1)[1] for line in head.split(b"\r\n") if line.lower().startswith(b"content-length:")))
                        while len(body) < size:
                            block = connection.recv(4096)
                            if not block:
                                raise ValueError("simulator received truncated body")
                            body.extend(block)
                        for piece in pieces:
                            connection.sendall(piece)
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        self.addCleanup(listener.close)
        self.addCleanup(thread.join, 3)
        return port, thread, errors

    def test_real_socket_capture_replays_exact_wire_and_read_boundaries(self):
        wire = (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                + b": keepalive\n\n" + event({"role": "assistant", "content": ""})
                + event({"content": "answer"}) + event(finish="length")
                + event(usage=USAGE, timings=TIMINGS) + b"data: [DONE]\n\n")
        port, thread, errors = self.serve_once([wire[:51], wire[51:83], wire[83:]])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "stream"
            parser, record = exchange(port, "/v1/chat/completions", {"stream": True}, directory, 2, 65536, True)
            observed = parser.finish_stream(10, 2, "lossless")
            reconstructed, ledger = replay(directory, True)
            self.assertEqual(reconstructed.finish_stream(10, 2, "lossless"), observed)
            self.assertEqual((directory / "response.http").read_bytes(), wire)
            self.assertEqual(record, ledger)
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_http_error_is_fully_retained_and_never_a_completion(self):
        body = b'{"error":{"message":"unavailable"}}'
        head = f"HTTP/1.1 503 Unavailable\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
        port, thread, errors = self.serve_once([head, body[:4], body[4:]])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "error"
            with self.assertRaisesRegex(ValueError, "HTTP status 503"):
                exchange(port, "/v1/chat/completions", {"stream": True}, directory, 2, 65536, True)
            self.assertEqual((directory / "response.http").read_bytes(), head + body)
            self.assertFalse(json.loads((directory / "transport.json").read_bytes())["complete"])
        thread.join(3)
        self.assertEqual(errors, [])

    def test_cleanup_reaps_owned_non_model_process(self):
        # This is only process lifecycle; no executable is presented as a model service.
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
        self.addCleanup(lambda: process.poll() is None and process.kill())
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        result = stop(process, port)
        self.assertTrue(result["process_stopped"])
        self.assertTrue(result["listener_gone"])
        self.assertIsNotNone(process.poll())


class ContextReservationEdges(unittest.TestCase):
    def context_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text("A bounded ASCII context workload.\n")
            args = argparse.Namespace(corpus=corpus, output=root / "plan.json", output_tokens=256,
                                      suffix_tokens=512, repeats=5, warmups=1, port=18091,
                                      ready_timeout=300, request_timeout=900, stall_timeout=300,
                                      wire_bytes=64 * 1024 * 1024)
            with contextlib.redirect_stdout(io.StringIO()):
                make_plan(args)
            plan = json.loads(args.output.read_bytes())
            validate_plan(plan)
            return plan

    def test_paired_context_cache_is_bound_to_the_process(self):
        plan = self.context_plan()
        args = argparse.Namespace(binary=Path("peer"), model=Path("model"))
        transport = {"route": "/props", "http_status": 200}
        for arm in plan["arms"]:
            small = [c for c in plan["cells"] if c["arm"] == arm and c["label"] != "near1M"]
            long = [c for c in plan["cells"] if c["arm"] == arm and c["label"] == "near1M"]
            with self.subTest(arm=arm):
                before = reference_command(args, plan, small)
                self.assertNotIn("--prefix-cache-mem", before)
                self.assertEqual(reference_command(args, plan, long), before + ["--prefix-cache-mem", "34359738368"])
                self.assertEqual(reference_command(args, plan, small), before)
                with self.assertRaisesRegex(ValueError, "separate reference launches"):
                    reference_command(args, plan, small + long)
                for cell in long:
                    props = {"settings": plan["server_profile"], "default_generation_settings": {"n_ctx": CONTEXT}}
                    with self.assertRaisesRegex(ValueError, "wrong paired reference profile"):
                        check_settings(cell, props, transport)
                    cache = {"ram_enabled": True, "mem_bytes": 32 << 30, "disk_bytes": 0}
                    props["settings"] = {**plan["server_profile"], "prefix_cache": cache}
                    check_settings(cell, props, transport)
                    cache["disk_bytes"] = 1
                    with self.assertRaisesRegex(ValueError, "wrong paired reference profile"):
                        check_settings(cell, props, transport)
        with self.assertRaisesRegex(ValueError, "separate reference launches"):
            reference_command(args, plan, [c for c in plan["cells"] if c["label"] == "near1M"])

    def test_near_million_prompt_reserves_suffix_and_full_output_before_execution(self):
        plan = self.context_plan()
        for cell in plan["cells"]:
            if cell["label"] == "near1M":
                self.assertEqual(cell["cold_prompt_tokens"] + 512 + 256, CONTEXT)
                self.assertEqual(cell["warm_prompt_tokens"] + 256, CONTEXT)
        # A superficially named 1M prompt that actually consumes the output
        # reserve must fail, rather than relying on server-side clamping.
        cell = next(c for c in plan["cells"] if c["label"] == "near1M")
        cell["cold_prompt_tokens"] = CONTEXT
        with self.assertRaisesRegex(ValueError, "cold count differs"):
            validate_plan(plan)

if __name__ == "__main__":
    unittest.main()
