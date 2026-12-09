#!/usr/bin/env python3
"""Reserved-host-only reference identity capture; one process, at most one completion."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

from verify_adr066_reference_lock import DEFAULT_LOCK, file_identity, require

LEVERS = {"MLX_SERVE_DSV41_CED": "1", "MLX_SERVE_DSV41_ATTN_F16": "1",
          "MLX_SERVE_DSV41_HEAD8": "1", "MLX_SERVE_DSV41_FLASH_ATTN": "1",
          "MLX_SERVE_DSV41_EXACT": "0"}


def now():
    return datetime.now(timezone.utc).isoformat()


def listening(port):
    with socket.socket() as connection:
        connection.settimeout(0.2)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def request(port, path, data=None, timeout=10):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--payload-receipt", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18091)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--raw-log", type=Path, required=True)
    parser.add_argument("--one-completion", action="store_true")
    parser.add_argument("--reserved-host", action="store_true", required=True)
    args = parser.parse_args()
    require(not args.receipt.exists() and not args.raw_log.exists(), "capture output already exists")
    require(1024 <= args.port <= 65535 and not listening(args.port), "private port is unavailable")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    processes = subprocess.check_output(["ps", "-axo", "pid=,comm="], text=True)
    conflicts = [line for line in processes.splitlines()
                 if Path(line.strip().split(maxsplit=1)[-1]).name in
                 {"mlx-serve", "hf2q", "llama-server", "cargo", "rustc", "zig"}]
    require(not conflicts, "contending runtime/build process exists")
    memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    vm = subprocess.check_output(["vm_stat"], text=True)
    import re
    page_size = int(re.search(r"page size of (\d+) bytes", vm)[1])
    counts = {name: int(re.search(rf"{name}:\s+(\d+)", vm)[1])
              for name in ("Pages free", "Pages inactive", "Pages speculative")}
    reclaimable = sum(counts.values()) * page_size
    require(reclaimable > 360 * 1024**3, "less than 360 GiB free/reclaimable for reference load")
    lock_bytes = DEFAULT_LOCK.read_bytes()
    lock = json.loads(lock_bytes)
    payload = json.loads(args.payload_receipt.read_bytes())
    require(payload["verified"] and payload["lock_sha256"] == hashlib.sha256(lock_bytes).hexdigest()
            and payload["payload"]["revision"] == lock["hub"]["lossless"]["revision"],
            "fresh payload receipt is not bound to this lock")
    require(payload["payload"]["files"].keys() == lock["hub"]["lossless"]["files"].keys(),
            "payload receipt membership differs")
    for name, identity in payload["payload"]["files"].items():
        require(list(file_identity((args.model / name).stat())) == identity["file_identity"],
                f"payload changed since streaming verification: {name}")
    from verify_adr066_release_binary import BINARY_SIZE, BINARY_SHA256, hash_stream
    with args.binary.open("rb") as binary:
        require(hash_stream(binary) == (BINARY_SIZE, BINARY_SHA256), "executable identity differs")
    result = {"schema": "hf2q.adr066-runtime-capture.v1", "started_utc": now(), "verified": False,
              "purpose": "identity-and-effective-settings-only; no quality/performance claim",
              "executable_sha256": BINARY_SHA256, "lock_sha256": payload["lock_sha256"],
              "pack_revision": payload["payload"]["revision"], "explicit_levers": LEVERS,
              "host_preflight": {"memory_bytes": memory, "free_reclaimable_bytes": reclaimable,
                                 "contending_processes": False, "port_was_free": True},
              "process_stopped": False, "listener_gone": False}
    process = None
    with tempfile.TemporaryDirectory(prefix="hf2q-adr066-reference-home-") as home:
        # Deliberately do not inherit operator MLX levers, plugins, settings, caches or credentials.
        env = {"HOME": home, "TMPDIR": home, "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
               "LANG": "en_US.UTF-8", **LEVERS}
        command = [str(args.binary.resolve()), "--model", str(args.model.resolve()), "--serve",
                   "--host", "127.0.0.1", "--port", str(args.port), "--max-resident-models", "1",
                   "--max-concurrent", "4", "--ctx-size", "1048576", "--no-plugins",
                   "--no-warmup-eager", "--metrics", "--log-level", "debug", "--log-file", "off"]
        result["command"] = ["mlx-serve" if i == 0 else "artifact:lossless" if value == str(args.model.resolve())
                             else value for i, value in enumerate(command)]
        result["profile"] = "fresh temporary HOME/TMPDIR; no operator settings or outside plugins"
        try:
            with args.raw_log.open("x") as output:
                process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
                result["observed_pid"] = process.pid
                deadline = time.monotonic() + 300
                while time.monotonic() < deadline:
                    require(process.poll() is None, "reference exited before becoming ready")
                    try:
                        models = request(args.port, "/v1/models", timeout=3)
                        if any(m.get("loaded") and m.get("state") == "ready" for m in models.get("data", [])):
                            break
                    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                        pass
                    time.sleep(1)
                else:
                    raise ValueError("reference ready deadline exceeded")
                result["models"] = models
                result["props"] = request(args.port, "/props")
                if args.one_completion:
                    model_id = next(m["id"] for m in models["data"] if m.get("loaded"))
                    completion = {"model": model_id, "messages": [{"role": "user", "content": " hello" * 512}],
                                  "temperature": 0, "seed": 0, "max_tokens": 1, "stream": False}
                    result["completion_request"] = completion
                    result["completion_response"] = request(args.port, "/v1/chat/completions", completion, timeout=180)
                    result["props_after_completion"] = request(args.port, "/props")
                result["verified"] = True
        except Exception as error:
            result["error"] = str(error)
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            result["process_stopped"] = process is None or process.poll() is not None
            result["listener_gone"] = not listening(args.port)
            result["finished_utc"] = now()
            # Raw diagnostic logs remain local; product receipt retains portable, sanitized evidence.
            raw = args.raw_log.read_text(errors="replace") if args.raw_log.exists() else ""
            result["runtime_log"] = raw
            encoded = json.dumps(result, indent=2, sort_keys=True)
            encoded = encoded.replace(str(args.model.resolve()), "artifact:lossless")
            encoded = encoded.replace(str(args.binary.resolve()), "executable:mlx-serve-v26.12.2")
            encoded = encoded.replace(home, "profile:fresh-temporary-home")
            with args.receipt.open("x") as output:
                output.write(encoded + "\n")
    require(result["process_stopped"] and result["listener_gone"], "reference cleanup failed")
    require(result["verified"], "runtime capture incomplete; inspect receipt and raw log")


if __name__ == "__main__":
    main()
