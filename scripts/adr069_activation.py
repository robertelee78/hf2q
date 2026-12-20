"""Owned ADR-069 E3 activation proof. Run each mode separately on an idle host.

Emit append-only JSONL to stdout, keeping server diagnostics on stderr. A run
passes only with exit 0 and a final complete record. Never downloads a model.
"""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import adr069_protocol as protocol
from adr069_protocol import check, message

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/serve_qwen4_opencode.sh"


def emit(stage, **fields):
    print(json.dumps(dict(stage=stage, utc_ns=time.time_ns(), **fields), allow_nan=False), flush=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def connection(args):
    return http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout)


def request(args, path, payload=None, expected=200):
    conn = connection(args)
    try:
        method = "GET" if payload is None else "POST"
        conn.request(method, path, None if payload is None else json.dumps(payload),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        emit("http", method=method, path=path, request=payload, status=response.status,
             body=raw.decode("utf-8", errors="backslashreplace"))
        check(response.status == expected, (path, response.status))
        return json.loads(raw)
    finally:
        conn.close()


def expect_stream_error(args):
    body = {"model": args.model, "messages": [message("Call read_file now.")],
            "tools": protocol.TOOLS, "tool_choice": "required", "stream": True,
            "reasoning_effort": "off", "temperature": 0, "max_tokens": 1}
    conn = connection(args)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        lines = [line.decode().strip() for line in response if line.strip() and not line.startswith(b":")]
        emit("sse_failure", request=body, status=response.status, lines=lines)
        check(response.status == 200 and lines and lines[-1] == "data: [DONE]", lines)
        terminal = []
        for line in lines[:-1]:
            check(line.startswith("data:"), line)
            choice = json.loads(line[5:])["choices"][0]
            check(not terminal and not choice["delta"].get("tool_calls"), choice)
            if choice.get("finish_reason"):
                terminal.append(choice["finish_reason"])
        check(terminal == ["error"], terminal)
    finally:
        conn.close()


def activation(api, model):
    args = api.args
    pool = "/hf2q/v1/runtime"
    action = "/hf2q/v1/models/activate"
    messages = [message("Compute 24 times 37. Return the number in the value field.")]
    response_format = {"type": "json_schema", "json_schema": {
        "name": "answer", "strict": True, "schema": {"type": "object", "additionalProperties": False,
        "required": ["value"], "properties": {"value": {"type": "integer"}}}}}
    check(request(args, pool)["residents"] == [], "startup was not deferred")
    probe = request(args, action, {"model": args.model, "action": "probe"})
    check(probe["candidate"] == model and not probe["pool"]["residents"], probe)
    api.ask(messages, reject=True, grammar="root ::= missing-rule", stream=True)
    request(args, action, {"model": "other/model"}, expected=404)
    check(not request(args, pool)["residents"], "invalid request activated a worker")

    def ask(user, stream, hit, effort="off"):
        fields = {"thinking_token_budget": 128} if effort != "off" else {}
        answer, finish, usage = api.ask(messages, stream=stream, user=user, response_format=response_format,
                                        reasoning_effort=effort, **fields)
        check(finish == "stop" and json.loads(answer["content"]) == {"value": 888}, answer)
        check((usage["prompt_tokens_details"]["cached_tokens"] > 0) == hit, usage)
        if effort != "off":
            check(usage["completion_tokens_details"]["reasoning_tokens"] > 0, usage)

    ask("alpha", False, False)
    first = request(args, pool)
    [resident] = first["residents"]
    check(resident["ready"] and resident["bytes_resident"] == model["peak_bytes"]
          and resident["pool_key"] == args.model, first)
    ask("alpha", True, True)
    ask("beta", False, False)
    expect_stream_error(args)
    ask("beta", True, False, "low")
    before = request(args, pool)
    evict = "/hf2q/v1/models/evict"
    request(args, evict, {"model": args.model, "expected_revision": before["revision"] + 1}, expected=503)
    check(request(args, pool) == before, "stale eviction changed pool")
    empty = request(args, evict, {"model": args.model, "expected_revision": before["revision"]})
    check(not empty["residents"] and empty["committed_bytes"] == 0, empty)
    after = request(args, action, {"model": args.model, "candidate_id": model["candidate_id"],
                                  "expected_revision": empty["revision"]})["pool"]
    check(after["residents"][0]["generation"] > resident["generation"], after)
    ask("beta", False, False, "low")


def prose_policy(api):
    # Neither the anchor nor the fixed answer below is in the prompt.
    messages = [message("Output only the word WRONG.")]
    answer, finish, usage = api.ask(messages, stream=True, max_tokens=32)
    check(finish == "length" and usage["completion_tokens_details"]["reasoning_tokens"] == 0
          and answer["content"].startswith("Here is the technical breakdown.\n\nThe mechanism is "), answer)

    # Qwen4 raw tokens 32 and 33 are A and B. Bias both above natural
    # continuations. Only a repeat penalty should flip the second choice.
    for override, expected in [({}, "AB"), ({"repetition_penalty": 1}, "AA"),
                               ({"repetition_penalty": 16}, "AB")]:
        answer, finish, usage = api.ask(messages, reasoning_effort="off", max_tokens=8,
                                        grammar="root ::= [AB] [AB]", logit_bias={"32": 100, "33": 55},
                                        **override)
        check(finish == "stop" and usage["completion_tokens"] == 2 and answer["content"] == expected,
              (override, answer, usage))


def schema_policy(api):
    messages = [message("Output only the word WRONG.")]
    if api.args.mode == "locked":
        named = {"type": "function", "function": {"name": "read_file"}}
        for param, extra in [
            ("grammar", {"grammar": 'root ::= "caller"'}),
            ("response_format", {"response_format": {"type": "json_object"}}),
            ("json_schema", {"json_schema": {"type": "object"}}),
            ("structured_outputs", {"structured_outputs": {"choice": ["caller"]}}),
            ("grammar_lazy", {"grammar_lazy": True}),
            ("preserved_tokens", {"preserved_tokens": []}),
            ("grammar_triggers", {"grammar_triggers": []}),
            ("tools", {"tools": protocol.TOOLS, "tool_choice": "auto"}),
            ("tool_choice", {"tools": protocol.TOOLS, "tool_choice": "required"}),
            ("tool_choice", {"tools": protocol.TOOLS, "tool_choice": named}),
        ]:
            body = {"model": api.args.model, "messages": messages, "stream": True, **extra}
            error = request(api.args, "/v1/chat/completions", body, 400)["error"]
            check(error["param"] == param and "--gcd-schema-locked" in error["message"], error)
        check(not request(api.args, "/hf2q/v1/runtime")["residents"], "rejected policy override loaded model")
    for stream, fields in [(False, {}), (True, {"tools": protocol.TOOLS, "tool_choice": "none"})]:
        answer, finish, usage = api.ask(messages, stream=stream, max_tokens=64, **fields)
        check(finish == "stop" and not answer.get("tool_calls")
              and usage["completion_tokens_details"]["reasoning_tokens"] == 0
              and json.loads(answer["content"]) == {"stamp": "SAPPHIRE"}, answer)
    if api.args.mode == "schema":
        answer, finish, _ = api.ask(messages, grammar='root ::= "caller"', reasoning_effort="off", max_tokens=16)
        check(finish == "stop" and answer["content"] == "caller", answer)


@contextmanager
def owned_server(args, env, options=()):
    # Refuse an occupied listener and verify the exec'd process owns the
    # bound socket before sending requests. Never signal another server.
    check(not env.get("HF2Q_AUTH_TOKEN"), "run this loopback proof without HF2Q_AUTH_TOKEN")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))

    def check_owner():
        result = subprocess.run(["lsof", "-nP", "-a", "-p", str(child.pid),
                                 f"-iTCP:{args.port}", "-sTCP:LISTEN", "-t"],
                                capture_output=True, text=True, timeout=5)
        check(result.returncode == 0 and result.stdout.strip() == str(child.pid),
              "proof process does not own the listener")

    command = [str(LAUNCH), "--kv-cache-budget", "0", *options]
    emit("launch", command=command)
    child = subprocess.Popen(command, env=env, stdout=sys.stderr)
    try:
        deadline = time.monotonic() + args.timeout
        while True:
            check(child.poll() is None and time.monotonic() < deadline, "server startup failed")
            try:
                ready = request(args, "/readyz")
                break
            except ConnectionRefusedError:
                time.sleep(0.2)
        check(ready["ready"], ready)
        check_owner()
        [model] = request(args, "/v1/models")["data"]
        check(not model["loaded"] and model["profile"] == "qwen4exp-bf16" and model["id"] == args.model, model)
        check(child.poll() is None, "owned server exited")
        yield child.pid, model
        check_owner()
        result = request(args, "/shutdown", {}, 202)
        check(result["pid"] == child.pid, "shutdown PID mismatch")
        check(child.wait(timeout=args.timeout) == 0, "unclean server exit")
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        with socket.socket() as sock:
            sock.settimeout(1)
            check(sock.connect_ex(("127.0.0.1", args.port)) != 0, "listener leaked")
        emit("shutdown", pid=child.pid, exit_code=child.returncode)


def run_owned(args, env, options=()):
    with owned_server(args, env, options) as (_, model):
        api = protocol.Endpoint(args)
        if args.mode == "http":
            activation(api, model)
        elif args.mode == "prose":
            prose_policy(api)
        elif args.mode in ("schema", "locked"):
            schema_policy(api)
        elif args.mode == "schedule":
            subprocess.run([sys.executable, "-B", ROOT / "scripts/adr069_schedule.py",
                            "--schedule", args.schedule, "--model", args.model,
                            "--port", str(args.port), "--timeout", str(args.timeout)], check=True)
        elif args.mode == "delimiter":
            protocol.paired_stop(api)
        else:
            protocol.coding(api)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["static", "hub", "generate", "http", "coding",
                                         "unconstrained", "delimiter", "schedule", "prose", "schema", "locked"])
    parser.add_argument("--schedule", type=Path, help="new worker trace path for schedule mode only")
    parser.add_argument("--descriptor", required=True, type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/hf2q")
    parser.add_argument("--port", type=int, default=18469)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--nonce")
    args = parser.parse_args()
    check(os.environ.get("HF2Q_UNSAFE_EXPERIMENTS") == "1", "requires explicit HF2Q_UNSAFE_EXPERIMENTS=1")
    check(1 <= args.port <= 65535 and args.timeout > 0 and args.ctx > 0, "invalid port, timeout or context")
    check(args.descriptor.is_file() and args.descriptor.name.endswith(".hf2q.json")
          and not args.descriptor.is_symlink(), "expected local descriptor")
    args.model = args.descriptor.name.removesuffix(".hf2q.json")
    args.line_contract = args.mode == "coding"
    env = dict(os.environ, MODEL=str(args.descriptor.absolute()), HF2Q_BIN=str(args.binary.absolute()),
               HOST="127.0.0.1", PORT=str(args.port), CTX=str(args.ctx), HF_HUB_OFFLINE="1", QWEN4_PLE="ssd-prefetch")
    check((args.mode == "schedule") == (args.schedule is not None), "schedule requires --schedule")
    if args.schedule is not None:
        check(args.schedule.parent.is_dir() and not args.schedule.exists(), "need a fresh worker trace")
        env.update(MAX_SLOTS="4", SCHEDULER="inflight-batched", HF2Q_QWEN4_SCHEDULE=str(args.schedule.absolute()))
    else:
        env.update(MAX_SLOTS="1", SCHEDULER="fifo-serial")
    emit("start", mode=args.mode, model=args.model, ctx=args.ctx, binary_sha256=sha(args.binary),
         descriptor_sha256=sha(args.descriptor), launcher_sha256=sha(LAUNCH), proof_sha256=sha(Path(__file__)))
    if args.mode in ("static", "hub", "generate"):
        if args.mode == "static":
            cmd = [LAUNCH, "--preflight", "--kv-cache-budget", "0"]
        elif args.mode == "hub":
            # Resolve the pinned repository operand to an existing C2 publication.
            # Offline plus preflight independently forbid the materialization path.
            cmd = [args.binary.absolute(), "serve", "Qwen/Qwen4-35B-A3B:BF16",
                   "--output", args.descriptor.absolute(), "--host", "127.0.0.1", "--port", str(args.port),
                   "--experimental-qwen4-ple", "ssd-prefetch", "--experimental-qwen4-preflight",
                   "--scheduler", "fifo-serial", "--max-slots", "1", "--ctx", str(args.ctx),
                   "--slot-spill-budget", "0", "--lcp-resume-budget", "16MiB", "--kv-cache-budget", "0",
                   "--overflow-policy", "reject"]
        else:
            cmd = [args.binary.absolute(), "generate", "--model", args.descriptor.absolute(), "--no-thinking",
                   "--experimental-qwen4-ple", "ssd-prefetch", "--ctx", str(args.ctx), "--temperature", "0",
                   "--max-tokens", "16", "--prompt", "Compute 24 times 37. Reply only with the number."]
        result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True, timeout=args.timeout)
        emit("result", command=list(map(str, cmd)), exit_code=result.returncode, stdout=result.stdout)
        check(result.returncode == 0, result.stdout)
        if args.mode in ("static", "hub"):
            record = json.loads(result.stdout)
            decision = record["admission"]["decision"]
            expected_id = "Qwen/Qwen4-35B-A3B" if args.mode == "hub" else args.model
            check(record["model"] == expected_id and record["admission"]["admitted"] is True
                  and record["admission"]["qualified"] is False and decision["profile"] == "qwen4exp-bf16"
                  and decision["slots"] == 1 and decision["context_per_slot"] == args.ctx
                  and decision["bytes"]["peak"] <= decision["limits"]["effective_peak_limit"], record)
        else:
            check(result.stdout.strip() == "888", result.stdout)
    elif args.mode == "prose":
        run_owned(args, env, ["--gcd", "--default-repetition-penalty", "16"])
    elif args.mode in ("schema", "locked"):
        schema = {"type": "object", "properties": {"stamp": {"type": "string", "enum": ["SAPPHIRE"]}},
                  "required": ["stamp"], "additionalProperties": False}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schema.json"
            path.write_text(json.dumps(schema), encoding="utf-8")
            emit("schema", schema=schema, sha256=sha(path))
            options = ["--gcd-schema", str(path)]
            if args.mode == "locked":
                options.append("--gcd-schema-locked")
            run_owned(args, env, options)
    else:
        run_owned(args, env)
    emit("complete", mode=args.mode)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        emit("failed", error=type(error).__name__, detail=str(error))
        raise
