#!/usr/bin/env python3
"""Developer-only B6 task observations. Never loads a model or freezes thresholds.

plan: declare budgets; preflight/run: explicitly reserved parent-owned endpoint;
validate: offline original-wire replay. Unary/schema/image are direct API, not omp.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess

from adr066_reference_task_client import PIN, prepare_client, run_turn, verify_client
from adr066_reference_task_fixture import verify_fixture, STRUCTURED_SCHEMA, IMAGE_DATA_URL
from adr066_reference_task_proxy import RecordingProxy
from adr066_reference_task_validate import SCHEMA, request_body, validate_run
from adr066_reference_wire import digest, encode, exchange
from capture_adr066_reference_baseline import (ARMS, CONTEXT, REQUIRED, SAMPLING,
    SERVER_PROFILE, TAG_COMMIT, verify_sources)
from capture_adr066_reference_runtime import LEVERS, now
from verify_adr066_reference_lock import DEFAULT_LOCK, file_identity, require
from verify_adr066_release_binary import BINARY_SHA256, BINARY_SIZE, hash_stream

PLAN_SCHEMA = "hf2q.adr066-reference-task-plan.v1"
EXTRA_GAPS = {
    "task_reference_quality": "Simulated-service consumer proof is not reference model coding/tool/vision quality. Real collection remains parent-owned.",
    "task_cache_slack_noise": "Cached tokens and semantic timing are observations only; B6 numeric slack/noise unfrozen.",
    "task_token_prefix": "General omp/tool-template exact token common-prefix ledger not exposed by this collector. Message/JSON prefix is not tokenizer/KV proof.",
    "direct_surface": "Unary replay/schema/image are separately labeled direct API observations, not omp structured/image surface qualification.",
    "sdk_retry_control": "Pinned client SDK may internally retry empty/provider-error responses; all attempts retained and extra/causally inconsistent requests invalidate the observation.",
    "E6_cancellation_0731": "Production E6 cancellation/recovery, 0731 rehearsal and hosted gate delivery remain separate.",
}


def put(path, value):
    with Path(path).open("xb") as stream:
        stream.write(encode(value) + b"\n")


def validate_plan(plan):
    require(plan["schema"] == PLAN_SCHEMA, "wrong task plan schema")
    require(plan.get("pin", PIN) == PIN, "changed reproducible client pin")
    require(plan["clients"] in (1, 4) and plan["thinking"] in ("off", "low", "high", "max"), "unsupported client/effort mode")
    require(plan["arm"] in ARMS and plan["sampling"] == SAMPLING, "changed sampling/reference arm")
    require(isinstance(plan["model"], str) and bool(plan["model"].strip()), "missing exact model id")
    require(re.fullmatch(r"[A-Za-z0-9_]+", plan["sentinel_prefix"]) is not None, "unsafe sentinel prefix")
    for key in ("request_timeout_s", "client_timeout_s", "max_response_bytes", "output_tokens"):
        require(type(plan[key]) in (int, float) and plan[key] > 0, "positive declared budgets required")
    require(type(plan["output_tokens"]) is int and type(plan["max_response_bytes"]) is int, "integral token/wire budgets required")


def ready_preflight(plan, authorization, output):
    """Inspect, never adopt/kill/reconfigure, an explicitly parent-owned endpoint."""
    validate_plan(plan)
    root = Path(output)
    root.mkdir()
    receipt_path = Path(authorization)
    owner = json.loads(receipt_path.read_bytes())
    put(root / "endpoint-authorization.json", owner)
    require(owner["schema"] == "hf2q.adr066-reference-endpoint.v1" and owner["reserved_host"] is True,
            "explicit reserved parent-owned endpoint authorization required")
    require(owner["owner"] and owner["reservation"] and owner["model"] == plan["model"], "endpoint owner/model missing")
    require(datetime.fromisoformat(owner["expires_utc"]) > datetime.now(timezone.utc), "endpoint reservation expired")
    require(owner["explicit_levers"] == LEVERS, "changed B2 numerical profile")
    port, pid = owner["port"], owner["pid"]
    require(type(port) is int and 1024 <= port <= 65535 and type(pid) is int and pid > 0, "invalid endpoint ownership")
    started = subprocess.check_output(["/bin/ps", "-p", str(pid), "-o", "lstart="], text=True).strip()
    require(started and started == owner["process_started"], "reference PID lifetime differs")
    listener = subprocess.run(["/usr/sbin/lsof", "-nP", "-a", "-p", str(pid), "-iTCP:" + str(port), "-sTCP:LISTEN", "-Fp"], capture_output=True, text=True, timeout=5)
    require(listener.returncode == 0 and "p" + str(pid) in listener.stdout.splitlines(), "ready listener is not parent-owned PID")
    executable = Path(owner["binary"]).resolve()
    text_files = subprocess.run(["/usr/sbin/lsof", "-nP", "-a", "-p", str(pid), "-d", "txt", "-Fn"],
                                capture_output=True, text=True, timeout=5)
    require(text_files.returncode == 0 and str(executable) in [line[1:] for line in text_files.stdout.splitlines() if line.startswith("n")],
            "parent PID does not execute pinned reference binary")
    lock = json.loads(DEFAULT_LOCK.read_bytes())
    lock_hash = digest(DEFAULT_LOCK)
    inputs = {}
    for key in ("payload_receipt", "release_receipt", "host_receipt"):
        path = Path(owner[key])
        raw = path.read_bytes()
        (root / (key + ".json")).write_bytes(raw)
        inputs[key] = {"sha256": hashlib.sha256(raw).hexdigest(), "value": json.loads(raw)}
    payload, release, host = (inputs[k]["value"] for k in ("payload_receipt", "release_receipt", "host_receipt"))
    require(payload["verified"] and payload["lock_sha256"] == lock_hash and payload["payload"]["proof"] == "fresh-local-payload-hashes", "unbound fresh B2 payload receipt")
    require(payload["payload"]["revision"] == lock["hub"]["lossless"]["revision"] and payload["payload"]["files"].keys() == lock["hub"]["lossless"]["files"].keys(), "wrong pack revision/membership")
    model = Path(owner["model_dir"]).resolve()
    for name, identity in payload["payload"]["files"].items():
        path = (model / name).resolve()
        require(path.is_relative_to(model) and list(file_identity(path.stat())) == identity["file_identity"], "pack changed since fresh receipt")
        expected = lock["hub"]["lossless"]["files"][name]
        require(identity["size"] == expected["size"] and identity["git_blob_sha1"] == expected["git_blob_sha1"], "pack metadata differs")
        if "lfs_sha256" in expected:
            require(identity["sha256"] == expected["lfs_sha256"], "pack payload digest differs")
    with Path(owner["binary"]).open("rb") as stream:
        require(hash_stream(stream) == (BINARY_SIZE, BINARY_SHA256), "wrong reference executable")
    require(release["verified"] and release["tag_commit"] == TAG_COMMIT and release["executable"]["sha256"] == BINARY_SHA256
            and release["proof"] == "installed-executable-equals-official-release-asset", "unbound release identity")
    require(host["schema"] == "hf2q.adr066.reference-host.v1" and host["device"]["device_name"] == "Apple M5 Ultra", "wrong full-quality reference host")
    require(subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip() == host["host"]["macos_version"]
            and subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip() == host["host"]["macos_build"]
            and int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) == host["device"]["memory_size"], "reference host identity changed")
    source = verify_sources(Path(owner["sources"]))
    captured = {}
    for route, label in (("/props", "props"), ("/v1/models", "models")):
        captured[label], _ = exchange(port, route, None, root / label, plan["request_timeout_s"], plan["max_response_bytes"])
    props, models = captured["props"], captured["models"]
    require(props["settings"] == SERVER_PROFILE and props["default_generation_settings"]["n_ctx"] == CONTEXT, "live B2 effective settings differ")
    ready = [m for m in models.get("data", []) if m.get("loaded") and m.get("state") == "ready"]
    require(len(ready) == 1 and ready[0]["id"] == plan["model"] and ready[0]["meta"]["architecture"] == "deepseek_v41"
            and ready[0]["meta"]["spec_exact"] is False, "wrong ready model/numerical mode")
    result = {"verified": True, "owner": owner, "source": source, "lock_sha256": lock_hash,
              "binary_sha256": BINARY_SHA256, "inputs": {k: v["sha256"] for k, v in inputs.items()},
              "models": models, "props": props, "runtime_ownership": "borrowed parent endpoint; never loaded/adopted/signaled"}
    put(root / "preflight.json", result)
    return result


def direct_observations(plan, upstream, output, records, clients):
    rows = []
    (output / "direct").mkdir()
    for index, name in enumerate(records):
        source = output / name
        body = request_body(source)
        unary = {**body, "stream": False}
        unary.pop("stream_options", None)
        relative = "direct/replay-" + str(index)
        exchange(upstream, "/v1/chat/completions", unary, output / relative,
                 plan["request_timeout_s"], plan["max_response_bytes"])
        rows.append({"kind": "unary-replay", "surface": "direct-api-not-omp", "source": name,
                     "source_body_sha256": hashlib.sha256(encode(body)).hexdigest(), "wire": relative})
    settings = {"model": plan["model"], "stream": False, "max_tokens": plan["output_tokens"],
                **plan["sampling"], **ARMS[plan["arm"]], "enable_thinking": plan["thinking"] != "off"}
    if plan["thinking"] != "off":
        settings["reasoning_effort"] = plan["thinking"]
    requests = {
        "structured": {**settings, "messages": [{"role": "user", "content": "Compute the sum of 17 and 25 and identify its parity. Return the required schema."}],
                       "response_format": {"type": "json_schema", "json_schema": {"name": "arithmetic", "strict": True, "schema": STRUCTURED_SCHEMA}}},
        "image": {**settings, "messages": [{"role": "user", "content": [{"type": "text", "text": "Inspect the supplied image. Reply exactly COLOR WIDTHxHEIGHT, using its actual dominant color and dimensions; no prose."},
                                                                          {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}}]}]},
    }
    for kind, body in requests.items():
        relative = "direct/" + kind
        exchange(upstream, "/v1/chat/completions", body, output / relative, plan["request_timeout_s"], plan["max_response_bytes"])
        rows.append({"kind": kind, "surface": "direct-api-not-omp", "wire": relative})
    return rows


def evidence_files(root):
    files = {}
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ("target", "cargo-target", "cargo-home", ".git", "registry", "__pycache__", "tmp", "home", "xdg-cache", "xdg-data", "xdg-state")]
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if relative not in ("manifest.json", "validation.json") and path.is_file():
                require(not path.is_symlink(), "evidence symlink")
                files[relative] = digest(path)
    return files


def collect(plan, binary, upstream_port, output, purpose="simulated-external-service", reference_identity=None):
    validate_plan(plan)
    require(purpose in ("reference-observation-only", "simulated-external-service"), "service boundary required")
    require(purpose != "reference-observation-only" or reference_identity and reference_identity.get("verified"), "real endpoint not preflighted")
    output = Path(output)
    if not output.exists():
        output.mkdir()
    require({p.name for p in output.iterdir()} <= {"preflight"}, "output already contains observations")
    (output / "identity").mkdir()
    manifest = {"schema": SCHEMA, "purpose": purpose, "collected": False, "started_utc": now(), "plan": plan,
                "reference_identity": reference_identity or {"boundary": "scripted simulated external service; no inference/quality/performance"},
                "clients": [], "proxy_records": [], "direct_observations": [], "cleanup": {"verified": False},
                "required_not_collected": {**REQUIRED, **EXTRA_GAPS}}
    manifest["collector_sources"] = {name: digest(Path(__file__).parent / name) for name in (
        "capture_adr066_reference_tasks.py", "adr066_reference_task_client.py",
        "adr066_reference_task_fixture.py", "adr066_reference_task_proxy.py",
        "adr066_reference_task_validate.py", "adr066_reference_wire.py",
        "capture_adr066_reference_baseline.py", "capture_adr066_reference_runtime.py",
        "verify_adr066_reference_lock.py", "verify_adr066_release_binary.py")}
    proxies, clients = [], []
    try:
        manifest["client_identity"] = verify_client(Path(binary), output / "identity")
        with ExitStack() as stack:
            settings = {**SAMPLING, **ARMS[plan["arm"]], "enable_thinking": plan["thinking"] != "off", "max_tokens": plan["output_tokens"]}
            for index in range(plan["clients"]):
                sentinel = f"{plan['sentinel_prefix']}_CLIENT_{index}"
                proxy = stack.enter_context(RecordingProxy(output / f"proxy-{index}", upstream_port, sentinel,
                    timeout=plan["request_timeout_s"], max_bytes=plan["max_response_bytes"]))
                proxies.append(proxy)
                client = prepare_client(output / f"client-{index}", Path(binary), proxy.port, plan["model"], plan["thinking"], sentinel, request_settings=settings)
                client["turns"] = []
                clients.append(client)
            # Fixed cohorts and barriers at user-turn boundaries; no repair/retry.
            for turn in range(-1, 6):
                for proxy, client in zip(proxies, clients):
                    proxy.associate(client["session_id"], turn + 1)
                with ThreadPoolExecutor(max_workers=plan["clients"]) as pool:
                    futures = [pool.submit(run_turn, client, Path(binary), turn, plan["client_timeout_s"]) for client in clients]
                    failures = []
                    for client, future in zip(clients, futures):
                        try:
                            receipt = future.result()
                            if turn == -1:
                                client["bootstrap"] = receipt
                            else:
                                client["turns"].append(receipt)
                        except BaseException as error:
                            failures.append(error)
                    if failures:
                        raise failures[0]
            for client in clients:
                client["fixture"] = verify_fixture(Path(client["workspace"]), client["sentinel"])
        manifest["clients"] = clients
        manifest["proxy_records"] = [str(Path(record).relative_to(output)) for proxy in proxies for record in proxy.records]
        manifest["direct_observations"] = direct_observations(plan, upstream_port, output, manifest["proxy_records"], clients)
        if purpose == "reference-observation-only":
            manifest["postflight"] = ready_preflight(plan, output / "preflight/endpoint-authorization.json", output / "postflight")
        require(digest(Path(binary)) == manifest["client_identity"]["sha256"], "client artifact changed during collection")
        manifest["collected"] = True
    except BaseException as error:
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        manifest["clients"] = clients
        manifest["proxy_records"] = [str(Path(record).relative_to(output)) for proxy in proxies for record in proxy.records]
        manifest["cleanup"] = {"proxies": [p.cleanup for p in proxies], "verified": bool(proxies) and all(bool(p.cleanup.get("complete")) for p in proxies),
                               "reference_runtime": "not owned, not signaled; parent remains responsible"}
        manifest["finished_utc"] = now()
        manifest["files"] = evidence_files(output)
        put(output / "manifest.json", manifest)
    try:
        result = validate_run(output)
    except BaseException as error:
        put(output / "validation-error.json", {"verified": False, "error": f"{type(error).__name__}: {error}"})
        raise
    put(output / "validation.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--model", required=True)
    plan.add_argument("--clients", type=int, choices=(1, 4), required=True)
    plan.add_argument("--thinking", choices=("off", "low", "high", "max"), required=True)
    plan.add_argument("--arm", choices=tuple(ARMS), required=True)
    for flag in ("request-timeout-s", "client-timeout-s", "max-response-bytes", "output-tokens"):
        plan.add_argument("--" + flag, type=int, required=True)
    plan.add_argument("--sentinel-prefix", default="B6_REFERENCE")
    for command in ("preflight", "run"):
        action = sub.add_parser(command, description="Borrow a ready loopback endpoint; never load/restart its model. Endpoint authorization schema hf2q.adr066-reference-endpoint.v1 binds owner/reservation/expiry, pid/start/port/model, B2 levers, binary/model_dir/sources and payload/release/host receipt paths.")
        action.add_argument("--plan", type=Path, required=True)
        action.add_argument("--endpoint-receipt", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True)
        action.add_argument("--reserved-host", action="store_true", required=True)
        if command == "run":
            action.add_argument("--omp-binary", type=Path, required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        value = {k: v for k, v in vars(args).items() if k not in ("command", "output")}
        value.update(schema=PLAN_SCHEMA, sampling=SAMPLING, pin=PIN)
        validate_plan(value)
        put(args.output, value)
    elif args.command == "validate":
        print(json.dumps(validate_run(args.input), indent=2))
    else:
        value = json.loads(args.plan.read_bytes())
        args.output.mkdir()
        binding = ready_preflight(value, args.endpoint_receipt, args.output / "preflight")
        if args.command == "run":
            previous = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("terminated")))
            try:
                print(json.dumps(collect(value, args.omp_binary, binding["owner"]["port"], args.output,
                    purpose="reference-observation-only", reference_identity=binding), indent=2))
            finally:
                signal.signal(signal.SIGTERM, previous)
        else:
            print(json.dumps(binding, indent=2))


if __name__ == "__main__":
    main()
