#!/usr/bin/env python3
"""CPU-only wire/protocol edges; synthetic responses are not model evidence."""
from contextlib import contextmanager
import base64
import hashlib
import json
import os
import shutil
from pathlib import Path
import socket
import struct
import tempfile
import threading
import unittest
import zlib

from adr066_reference_task_proxy import RecordingProxy
from adr066_reference_task_validate import (assemble_calls, complete_history, encode, loads,
    request_body, schema_valid, validate_call, validate_stream, validate_unary)
from adr066_reference_wire import SSE, replay
from capture_adr066_reference_tasks import PLAN_SCHEMA, SAMPLING, validate_plan

USAGE = {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10,
         "prompt_tokens_details": {"cached_tokens": 4}}


def event(delta=None, finish=None, usage=None):
    return b"data: " + encode({"id": "capture", "model": "fixture", "choices": [] if usage else [
        {"index": 0, "delta": {} if delta is None else delta, "finish_reason": finish}], "usage": usage}) + b"\n\n"


def stream(content="ok", finish="stop", reasoning=None):
    first = event({"role": "assistant", "content": ""})
    if reasoning is not None:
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
    def wire(self, root, payload, **settings):
        root.mkdir()
        outgoing = request({"model": "fixture", "stream": True, "max_tokens": 2, **settings})
        incoming = response(payload)
        (root / "request.http").write_bytes(outgoing)
        (root / "response.http").write_bytes(incoming)
        (root / "transport.json").write_bytes(encode({"route": "/v1/chat/completions", "started_ns": 10,
            "reads": [[len(incoming), 20]], "finished_ns": 30, "complete": True,
            "request_sha256": hashlib.sha256(outgoing).hexdigest(), "response_sha256": hashlib.sha256(incoming).hexdigest()}))
        return request_body(root)

    def test_empty_role_is_not_semantic_and_high_followup_trace_is_optional(self):
        with tempfile.TemporaryDirectory() as temp:
            for index, trace in enumerate(("Check arithmetic.", None, "", " \t")):
                path = Path(temp) / str(index)
                body = self.wire(path, stream(reasoning=trace), enable_thinking=True, reasoning_effort="high")
                observed, _ = validate_stream(path, body)
                self.assertEqual(observed["first_ns"]["semantic"], 20)
                self.assertEqual(observed["done_count"], 1)
                self.assertEqual(observed["reasoning_observation"], {
                    "requested_enable_thinking": True, "requested_effort": "high",
                    "reasoning_present": bool(trace and trace.strip()),
                    "reasoning_characters": len(trace or "")})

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
                        validate_stream(path, body)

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


class OptionalTraceEdges(unittest.TestCase):
    def test_sse_falsey_nontext_fields_and_invalid_delta_channels_fail(self):
        for field in ("content", "reasoning_content"):
            for value in (False, 0, [], {}, 1, ["text"]):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "non-text"):
                    SSE().feed(event({field: value}), 10)
        for delta in (None, False, 0, [], "", "text"):
            payload = b"data: " + encode({"id": "capture", "model": "fixture",
                       "choices": [{"index": 0, "delta": delta}]}) + b"\n\n"
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "delta channel"):
                SSE().feed(payload, 10)

    def test_null_empty_and_whitespace_keep_semantic_clocks_and_finish_rules(self):
        parser = SSE()
        for fragment in (None, "", " \t"):
            parser.feed(event({"content": fragment, "reasoning_content": fragment}), 10)
            self.assertEqual(parser.first, {})
        parser.feed(event({"content": "answer"}), 20)
        parser.feed(event(finish="stop"), 30)
        parser.feed(event({"content": None, "reasoning_content": ""}), 40)
        parser.feed(event(usage=USAGE) + b"data: [DONE]\n\n", 50)
        observed = parser.finish_stream(8, 2, "fixture")
        self.assertEqual(observed["first_ns"], {"content": 20, "semantic": 20})
        self.assertEqual(observed["reasoning"], " \t")
        parser = SSE()
        parser.feed(event({"content": "ok"}) + event(finish="stop"), 10)
        with self.assertRaisesRegex(ValueError, "after finish"):
            parser.feed(event({"reasoning_content": "late"}), 20)

    def test_unary_optional_text_types_and_honest_trace_counts(self):
        body = {"model": "fixture", "enable_thinking": True, "reasoning_effort": "high"}
        def value(message):
            return {"model": "fixture", "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", **message}}], "usage": USAGE}
        for field in ("content", "reasoning_content"):
            for fragment in (False, 0, [], {}, 1, ["text"]):
                with self.subTest(field=field, fragment=fragment), self.assertRaisesRegex(ValueError, "non-text"):
                    validate_unary(value({field: fragment}), body)
        for fragment in (None, "", " \t", "trace"):
            observed = validate_unary(value({"content": None, "reasoning_content": fragment}), body)
            self.assertEqual(observed["content"], "")
            self.assertEqual(observed["reasoning_observation"], {
                "requested_enable_thinking": True, "requested_effort": "high",
                "reasoning_present": bool(fragment and fragment.strip()),
                "reasoning_characters": len(fragment or "")})
        self.assertFalse(validate_unary(value({}), body)["reasoning_observation"]["reasoning_present"])
        for message in (None, False, [], {"role": "user", "reasoning_content": "trace"}):
            malformed = value({})
            malformed["choices"][0]["message"] = message
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, "message channel"):
                validate_unary(malformed, body)


    def test_high_request_controls_remain_required_with_optional_trace(self):
        from adr066_reference_task_validate import validate_settings
        from capture_adr066_reference_baseline import ARMS
        from test_adr066_reference_task_consumer import consumer_plan
        plan = consumer_plan(4, 'high')
        body = {'model': plan['model'], **SAMPLING, **ARMS['automatic'],
                'enable_thinking': True, 'reasoning_effort': 'high', 'max_tokens': 2048}
        for change in ({'enable_thinking': False}, {'reasoning_effort': 'low'},
                       {'model': 'other'}, {'max_tokens': 2047}, {'temperature': 0.5},
                       {'reasoning_effort': None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_settings({**body, **change}, plan)


class PlanEdges(unittest.TestCase):
    def test_unfrozen_budgets_do_not_change_reference_sampling(self):
        plan = {"schema": PLAN_SCHEMA, "clients": 4, "thinking": "off", "arm": "automatic", "sampling": SAMPLING,
                "model": "fixture", "sentinel_prefix": "B6_TEST", "request_timeout_s": 2,
                "client_timeout_s": 10, "max_response_bytes": 65536, "output_tokens": 2048}
        validate_plan(plan)
        for change in ({"clients": 2}, {"output_tokens": 0}, {"sampling": {"temperature": 1}}, {"thinking": "auto"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_plan({**plan, **change})


class ImageObservationEdges(unittest.TestCase):
    def test_png_has_coherent_128x64_left_red_right_blue_raster(self):
        from adr066_reference_task_fixture import IMAGE_DATA_URL
        png = base64.b64decode(IMAGE_DATA_URL.split(',', 1)[1], validate=True)
        self.assertEqual(png[:8], b'\x89PNG\r\n\x1a\n')
        offset, chunks = 8, []
        while offset < len(png):
            length, = struct.unpack_from('!I', png, offset)
            kind = png[offset + 4:offset + 8]
            data = png[offset + 8:offset + 8 + length]
            crc, = struct.unpack_from('!I', png, offset + 8 + length)
            self.assertEqual(zlib.crc32(kind + data), crc)
            chunks.append((kind, data))
            offset += length + 12
        self.assertEqual(offset, len(png))
        self.assertEqual([kind for kind, _ in chunks], [b'IHDR', b'IDAT', b'IEND'])
        self.assertEqual(struct.unpack('!2I5B', chunks[0][1]), (128, 64, 8, 2, 0, 0, 0))
        raster = zlib.decompress(chunks[1][1])
        self.assertEqual(len(raster), 64 * (1 + 128 * 3))
        for y in range(64):
            row = raster[y * 385:(y + 1) * 385]
            self.assertEqual(row[0], 0)  # PNG filter None: RGB bytes directly describe visible pixels.
            pixels = list(struct.iter_unpack('3B', row[1:]))
            self.assertEqual(pixels[:64], [(255, 0, 0)] * 64)
            self.assertEqual(pixels[64:], [(0, 0, 255)] * 64)
        self.assertEqual(chunks[-1][1], b'')

    def observe(self, answer, *, image=None, prompt=None):
        from adr066_reference_task_fixture import (
            IMAGE_DATA_URL, IMAGE_PROMPT, STRUCTURED_EXPECTED, STRUCTURED_SCHEMA)
        from adr066_reference_task_validate import validate_direct
        from adr066_reference_wire import exchange
        from capture_adr066_reference_baseline import ARMS
        from test_adr066_reference_task_consumer import consumer_plan
        plan = consumer_plan()
        settings = {'model': plan['model'], 'stream': False, 'max_tokens': plan['output_tokens'],
                    **SAMPLING, **ARMS['automatic'], 'enable_thinking': False}
        bodies = {
            'structured': {**settings, 'messages': [{'role': 'user', 'content': 'Compute 17 + 25.'}],
                           'response_format': {'type': 'json_schema', 'json_schema': {'schema': STRUCTURED_SCHEMA}}},
            'image': {**settings, 'messages': [{'role': 'user', 'content': [
                {'type': 'text', 'text': IMAGE_PROMPT if prompt is None else prompt},
                {'type': 'image_url', 'image_url': {'url': IMAGE_DATA_URL if image is None else image}}]}]},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for kind, body in bodies.items():
                value = {'model': plan['model'], 'choices': [{'index': 0, 'finish_reason': 'stop',
                         'message': {'role': 'assistant', 'content':
                                     json.dumps(STRUCTURED_EXPECTED) if kind == 'structured' else answer}}],
                         'usage': USAGE}
                payload = encode(value)
                incoming = (b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: '
                            + str(len(payload)).encode() + b'\r\nConnection: close\r\n\r\n' + payload)
                with upstream(incoming) as (port, _):
                    exchange(port, '/v1/chat/completions', body, root / kind, 2, 65536)
                rows.append({'kind': kind, 'surface': 'direct-api-not-omp', 'wire': kind})
            validate_direct(root, {'plan': plan, 'direct_observations': rows}, {})

    def test_exact_visible_color_answer_passes(self):
        self.observe('red blue')

    def test_wrong_color_and_swapped_order_fail(self):
        for answer in ('green blue', 'blue red'):
            with self.subTest(answer=answer), self.assertRaisesRegex(ValueError, 'semantically wrong image'):
                self.observe(answer)

    def test_case_spacing_dimensions_and_malformed_answer_fail(self):
        for answer in ('RED BLUE', 'red  blue', 'red blue\n', 'RED 512x512', 'red 2x2', {'left': 'red', 'right': 'blue'}):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                self.observe(answer)

    def test_changed_image_or_answer_disclosing_prompt_fail(self):
        for change in ({'image': 'data:image/png;base64,bm90LWEtaW1hZ2U='},
                       {'prompt': 'Reply exactly red blue.'}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'vision'):
                self.observe('red blue', **change)


class FixtureVerificationBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all(os.environ.get(n) for n in ('ADR066_OMP_BINARY', 'ADR066_RUST_TOOLCHAIN_BIN')):
            raise unittest.SkipTest('explicit installed OMP and Rust toolchain required for confinement proof')
        cls.binary = Path(os.environ['ADR066_OMP_BINARY'])

    @contextmanager
    def fixture(self):
        from adr066_reference_task_client import prepare_client
        from adr066_reference_task_fixture import fixture_files
        from test_adr066_reference_task_consumer import proof_directory
        with proof_directory('b6-verifier-boundary-') as temporary:
            root = Path(temporary)
            client = prepare_client(root / 'client', self.binary, 12345, 'boundary-proof', 'off', 'BOUNDARY')
            for name, text in fixture_files('BOUNDARY', final=True).items():
                (Path(client['workspace']) / name).write_text(text)
            canary = root / 'outside.txt'
            canary.write_text('unchanged')
            yield root, client, canary

    def test_valid_final_verification_and_same_boundary_deny_outside_writes(self):
        from adr066_reference_task_fixture import confined_command, verify_fixture
        with self.fixture() as (root, client, canary):
            result = verify_fixture(client)
            self.assertTrue(result['verified'])
            self.assertEqual(result['cargo']['exit'], 0)
            self.assertIn('4 passed', Path(result['cargo']['stdout_path']).read_text())
            # Actual native child, same helper/policy/env as BOTH final consumers, not an argv assertion.
            denied = confined_command(client, ['/bin/sh', '-c', 'printf changed > "$1"', 'sh', str(canary)],
                                      root / 'client/canary-proof', 5)
            self.assertNotEqual(denied['exit'], 0)
            self.assertEqual(canary.read_text(), 'unchanged')
            self.assertTrue(denied['cleanup']['process_group_absent'])
            # Execution controls cannot be modified by tool processes either.
            for name in ('sandbox.sb', 'agent/config.yml', 'agent/models.yml'):
                denied = confined_command(client, ['/bin/sh', '-c', 'printf changed > "$1"',
                                           'sh', str(root / 'client' / name)],
                                          root / 'client' / ('deny-' + name.replace('/', '-')), 5)
                self.assertNotEqual(denied['exit'], 0)

    def reject_mutation(self, mutation):
        from adr066_reference_task_client import run_turn
        from adr066_reference_task_fixture import verify_fixture
        with self.fixture() as (root, client, canary):
            workspace = Path(client['workspace'])
            path = workspace / 'src/lib.rs'
            payload = 'fn main() { std::fs::write(' + json.dumps(str(canary)) + ', "changed").unwrap(); }\n'
            text_mutations = {
                'source': ('workspace/src/lib.rs', 'unexpected source'),
                'manifest': ('workspace/Cargo.toml', '[package]\nname="changed"\nversion="0.1.0"\nbuild="build.rs"\n'),
                'build_script': ('workspace/build.rs', payload),
                'workspace_config': ('workspace/.cargo/config.toml', '[build]\nrustflags=["--cfg","changed"]\n'),
                'git_config': ('workspace/.git/config', '[core]\nfsmonitor = false\n'),
                'git_hook': ('workspace/.git/hooks/pre-commit', '#!/bin/sh\nexit 1\n'),
                'cargo_config': ('cargo-home/config.toml', '[build]\nrustc-wrapper="/usr/bin/false"\n'),
                'home_config': ('home/.gitconfig', '[core]\nfsmonitor=false\n'),
                'policy': ('sandbox.sb', '(version 1)\n(allow default)\n'),
                'client_config': ('agent/config.yml', '{}'),
            }
            if mutation in text_mutations:
                name, text = text_mutations[mutation]
                target = root / 'client' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text)
            elif mutation in ('symlink', 'hardlink', 'fifo'):
                outside = root / 'same-source.rs'
                outside.write_bytes(path.read_bytes())
                path.unlink()
                if mutation == 'symlink':
                    path.symlink_to(outside)
                elif mutation == 'hardlink':
                    os.link(outside, path)
                else:
                    os.mkfifo(path)
            elif mutation == 'directory_symlink':
                shutil.move(workspace / 'src', root / 'outside-src')
                (workspace / 'src').symlink_to(root / 'outside-src', target_is_directory=True)
            elif mutation == 'policy_symlink':
                target = root / 'client/sandbox.sb'
                (root / 'same-policy.sb').write_bytes(target.read_bytes())
                target.unlink()
                target.symlink_to(root / 'same-policy.sb')
            elif mutation == 'environment':
                client['env']['RUSTC_WRAPPER'] = '/usr/bin/false'
            elif mutation == 'unexpected_directory':
                (workspace / 'unexpected').mkdir()
            elif mutation == 'missing_file':
                path.unlink()
            with self.assertRaises(ValueError):
                verify_fixture(client)
            receipt = json.loads((root / 'client/fixture-verification/fixture.json').read_text())
            self.assertFalse(receipt['verified'])
            self.assertFalse(receipt['processes_started'])
            self.assertFalse((root / 'client/fixture-verification/diff').exists())
            self.assertFalse((root / 'client/fixture-verification/cargo').exists())
            self.assertEqual(canary.read_text(), 'unchanged')
            if mutation in ('policy', 'policy_symlink', 'client_config', 'environment', 'cargo_config', 'home_config'):
                with self.assertRaises(ValueError):
                    run_turn(client, self.binary, -1, 5)
                refused = json.loads((root / 'client/turns/bootstrap/receipt.json').read_text())
                self.assertIsNone(refused['pid'])


def mutation_case(name):
    def test(self):
        self.reject_mutation(name)
    return test


for _mutation in ('source', 'manifest', 'build_script', 'workspace_config', 'git_config', 'git_hook',
                  'cargo_config', 'home_config', 'policy', 'client_config', 'symlink', 'hardlink',
                  'fifo', 'directory_symlink', 'policy_symlink', 'environment',
                  'unexpected_directory', 'missing_file'):
    setattr(FixtureVerificationBoundary, 'test_rejects_' + _mutation, mutation_case(_mutation))


if __name__ == "__main__":
    unittest.main()
