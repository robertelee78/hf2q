#!/usr/bin/env python3
"""CPU-only wire/protocol edges; synthetic responses are not model evidence."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest

from adr066_reference_task_proxy import RecordingProxy
from adr066_reference_task_validate import (assemble_calls, complete_history, encode, loads,
    request_body, schema_valid, validate_call, validate_stream, validate_unary)
from adr066_reference_wire import replay
from capture_adr066_reference_tasks import PLAN_SCHEMA, SAMPLING, validate_plan

USAGE = {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10,
         "prompt_tokens_details": {"cached_tokens": 4}}


def event(delta=None, finish=None, usage=None):
    return b"data: " + encode({"id": "capture", "model": "fixture", "choices": [] if usage else [
        {"index": 0, "delta": delta or {}, "finish_reason": finish}], "usage": usage}) + b"\n\n"


def stream(content="ok", finish="stop", reasoning=None):
    first = event({"role": "assistant", "content": ""})
    if reasoning:
        first += event({"reasoning_content": reasoning})
    return first + event({"content": content}) + event(finish=finish) + event(usage=USAGE) + b"data: [DONE]\n\n"


def request(body):
    raw = encode(body)
    return b"POST /v1/chat/completions HTTP/1.1\r\nHost: original-host\r\nContent-Type: application/json\r\nContent-Length: " + str(len(raw)).encode() + b"\r\nConnection: close\r\n\r\n" + raw


def response(body, status=200, length=None):
    return (f"HTTP/1.1 {status} Observed\r\nContent-Type: text/event-stream\r\nContent-Length: {len(body) if length is None else length}\r\nConnection: close\r\n\r\n".encode() + body)


@contextmanager
def upstream(raw_response):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(2)
    state = {"request": b"", "error": None}
    def serve():
        try:
            with listener.accept()[0] as connection:
                connection.settimeout(2)
                data = bytearray()
                while b"\r\n\r\n" not in data:
                    data.extend(connection.recv(65536))
                header, body = bytes(data).split(b"\r\n\r\n", 1)
                length = int(next(line.split(b":", 1)[1] for line in header.split(b"\r\n") if line.lower().startswith(b"content-length:")))
                while len(body) < length:
                    body += connection.recv(length - len(body))
                state["request"] = header + b"\r\n\r\n" + body
                connection.sendall(raw_response)
        except BaseException as error:
            state["error"] = error
        finally:
            listener.close()
    thread = threading.Thread(target=serve)
    thread.start()
    try:
        yield listener.getsockname()[1], state
    finally:
        thread.join(3)
        listener.close()
        if thread.is_alive():
            raise AssertionError("loopback server leaked")
        if state["error"]:
            raise state["error"]


class ToolProtocolEdges(unittest.TestCase):
    def test_pinned_startup_context_is_not_inherited_user_configuration(self):
        from adr066_reference_task_validate import validate_prompt
        reminder = "<system-reminder>\nToday: 2026-12-10; current working directory: '/fixture'. Do not repeat this information in your reply.\n</system-reminder>"
        message = {"content": [{"type": "text", "text": reminder}, {"type": "text", "text": "task"}]}
        validate_prompt(message, "task", "/fixture", 0)
        validate_prompt({"content": "next task"}, "next task", "/fixture", 1)
        with self.assertRaisesRegex(ValueError, "startup context"):
            validate_prompt(message, "task", "/other-client", 0)
        with self.assertRaisesRegex(ValueError, "context injection"):
            validate_prompt(message, "task", "/fixture", 1)

    def test_fragmented_tool_call_and_duplicate_json_are_not_equivalent(self):
        calls = assemble_calls([{"index": 0, "id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":'}},
                                {"index": 0, "function": {"arguments": '"src/lib.rs"}'}}])
        self.assertEqual(calls[0]["arguments"], {"path": "src/lib.rs"})
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            loads('{"path":"safe","path":"other"}')
        for fragments in ([{"index": 1, "id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
                          [{"index": 0, "id": "c1", "type": "function", "function": {"name": "read", "arguments": "{"}}]):
            with self.assertRaises((ValueError, json.JSONDecodeError)):
                assemble_calls(fragments)

    def test_schema_valid_wrong_path_is_semantic_failure(self):
        parameters = {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}, "additionalProperties": False}
        body = {"tools": [{"type": "function", "function": {"name": "read", "parameters": parameters}}]}
        expected = {"name": "read", "arguments": {"path": "src/lib.rs"}}
        call = {"id": "c1", "name": "read", "arguments": {"path": "credentials.txt"}}
        schema_valid(call["arguments"], parameters)
        with self.assertRaisesRegex(ValueError, "semantically wrong tool arguments"):
            validate_call([call], body, expected)
        with self.assertRaisesRegex(ValueError, "required"):
            schema_valid({}, parameters)
        with self.assertRaisesRegex(ValueError, "type"):
            schema_valid({"path": 5}, parameters)

    def test_each_tool_result_has_one_preceding_call(self):
        call = {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": "{}"}}]}
        result = {"role": "tool", "tool_call_id": "c1", "content": "actual output"}
        complete_history([call, result])
        for history in ([result], [call], [call, result, result], [call, call, result]):
            with self.assertRaisesRegex(ValueError, "tool"):
                complete_history(history)


class OriginalWireAndSSEEdges(unittest.TestCase):
    def wire(self, root, payload):
        root.mkdir()
        outgoing = request({"model": "fixture", "stream": True, "max_tokens": 2})
        incoming = response(payload)
        (root / "request.http").write_bytes(outgoing)
        (root / "response.http").write_bytes(incoming)
        (root / "transport.json").write_bytes(encode({"route": "/v1/chat/completions", "started_ns": 10,
            "reads": [[len(incoming), 20]], "finished_ns": 30, "complete": True,
            "request_sha256": hashlib.sha256(outgoing).hexdigest(), "response_sha256": hashlib.sha256(incoming).hexdigest()}))
        return request_body(root)

    def test_empty_role_is_not_semantic_and_thinking_requires_reasoning(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "capture"
            body = self.wire(path, stream(reasoning="Check arithmetic."))
            observed, _ = validate_stream(path, body, True)
            self.assertEqual(observed["first_ns"]["semantic"], 20)
            self.assertEqual(observed["done_count"], 1)
            path2 = Path(temp) / "missing-reasoning"
            body2 = self.wire(path2, stream())
            with self.assertRaisesRegex(ValueError, "reasoning"):
                validate_stream(path2, body2, True)

    def test_duplicate_missing_done_markers_and_real_truncation_fail(self):
        payloads = [stream() + b"data: [DONE]\n\n", stream().removesuffix(b"data: [DONE]\n\n"),
                    stream("<think>leak</think>"), stream("cut", finish="length"),
                    event({"role": "assistant"}) + event(finish="stop") + event(usage=USAGE) + b"data: [DONE]\n\n"]
        with tempfile.TemporaryDirectory() as temp:
            for index, payload in enumerate(payloads):
                with self.subTest(index=index):
                    path = Path(temp) / str(index)
                    body = self.wire(path, payload)
                    with self.assertRaises(ValueError):
                        validate_stream(path, body, False)

    def test_proxy_preserves_original_wire_and_replay_timestamps(self):
        payload = stream()
        incoming = response(payload)
        outgoing = request({"model": "fixture", "stream": True, "max_tokens": 2})
        with tempfile.TemporaryDirectory() as temp, upstream(incoming) as (port, state):
            with RecordingProxy(Path(temp) / "proxy", port, "client-sentinel", timeout=2) as proxy:
                proxy.associate("session-1", 0, 123)
                with socket.create_connection(("127.0.0.1", proxy.port), timeout=2) as connection:
                    connection.sendall(outgoing)
                    received = bytearray()
                    while block := connection.recv(65536):
                        received.extend(block)
            self.assertEqual(bytes(received), incoming)
            self.assertEqual(state["request"], outgoing)
            wire = proxy.records[0]
            self.assertEqual((wire / "request.http").read_bytes(), outgoing)
            self.assertEqual((wire / "response.http").read_bytes(), incoming)
            parsed, transport = replay(wire, True)
            self.assertEqual(transport["session_id"], "session-1")
            self.assertEqual(transport["pid"], 123)
            self.assertGreaterEqual(parsed.first["semantic"], transport["started_ns"])
            self.assertTrue(proxy.cleanup["complete"])

    def test_http_error_and_partial_body_are_retained_not_repaired(self):
        for incoming in (response(b'{"error":"refused"}', status=503), response(b"partial", length=99)):
            with self.subTest(incoming=incoming), tempfile.TemporaryDirectory() as temp, upstream(incoming) as (port, _):
                with RecordingProxy(Path(temp) / "proxy", port, "sentinel", timeout=2) as proxy:
                    proxy.associate("session", 0)
                    with socket.create_connection(("127.0.0.1", proxy.port), timeout=2) as connection:
                        connection.sendall(request({"model": "fixture"}))
                        received = bytearray()
                        while block := connection.recv(65536):
                            received.extend(block)
                self.assertEqual(bytes(received), incoming)
                metadata = json.loads((proxy.records[0] / "transport.json").read_bytes())
                self.assertFalse(metadata["complete"])
                self.assertIn("error", metadata)
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    replay(proxy.records[0], True)
                self.assertTrue(proxy.cleanup["complete"])


class PlanEdges(unittest.TestCase):
    def test_unfrozen_budgets_do_not_change_reference_sampling(self):
        plan = {"schema": PLAN_SCHEMA, "clients": 4, "thinking": "off", "arm": "automatic", "sampling": SAMPLING,
                "model": "fixture", "sentinel_prefix": "B6_TEST", "request_timeout_s": 2,
                "client_timeout_s": 10, "max_response_bytes": 65536, "output_tokens": 2048}
        validate_plan(plan)
        for change in ({"clients": 2}, {"output_tokens": 0}, {"sampling": {"temperature": 1}}, {"thinking": "auto"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_plan({**plan, **change})


if __name__ == "__main__":
    unittest.main()
