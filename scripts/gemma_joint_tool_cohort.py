#!/usr/bin/env python3
"""One cold source-tool cohort; transaction evidence is judged separately.

No retries, server lifecycle operations, or batching-success assertions. Retained
HTTP bodies and an append-only log delta are inputs to the transaction consumer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading
import time
import uuid


COHORT_TIMEOUT_SECONDS = 90
SOURCE_MAX_TOKENS = 256
EXPECTED_SOURCE = "fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result"
SCRIPTS = Path(__file__).resolve().parent


def remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("90-second whole-cohort deadline exceeded")
    return seconds


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def open_log(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    source = os.fdopen(fd, "rb")
    if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
        source.close()
        raise ValueError("server log must be a regular, non-symlink file")
    return source


def baseline(path: Path, deadline: float) -> dict:
    with open_log(path) as source:
        identity = os.fstat(source.fileno())
        left = identity.st_size
        prefix = hashlib.sha256()
        while left:
            remaining(deadline)
            block = source.read(min(left, 1024 * 1024))
            if not block:
                raise ValueError("server log truncated during baseline")
            prefix.update(block)
            left -= len(block)
        return {"device": identity.st_dev, "inode": identity.st_ino,
                "bytes": identity.st_size, "sha256": prefix.hexdigest()}


def extract_delta(path: Path, before: dict, output: Path, deadline: float) -> str:
    with open_log(path) as source:
        identity = os.fstat(source.fileno())
        if (identity.st_dev, identity.st_ino) != (before["device"], before["inode"]):
            raise ValueError("server log replaced; append-only identity failed")
        if identity.st_size < before["bytes"]:
            raise ValueError("server log truncated; append-only identity failed")
        prefix = hashlib.sha256()
        left = before["bytes"]
        while left:
            remaining(deadline)
            block = source.read(min(left, 1024 * 1024))
            if not block:
                raise ValueError("server log truncated while checking prefix")
            prefix.update(block)
            left -= len(block)
        if prefix.hexdigest() != before["sha256"]:
            raise ValueError("server log prefix changed; append-only identity failed")
        # Snapshot the end, not an unbounded tail of a still-running server.
        left = identity.st_size - before["bytes"]
        result = hashlib.sha256()
        with output.open("xb") as target:
            while left:
                remaining(deadline)
                block = source.read(min(left, 1024 * 1024))
                if not block:
                    raise ValueError("server log truncated while extracting delta")
                target.write(block)
                result.update(block)
                left -= len(block)
        current = path.lstat()
        if (current.st_dev, current.st_ino) != (identity.st_dev, identity.st_ino):
            raise ValueError("server log replaced during delta extraction")
        return result.hexdigest()


def jq(arguments: list[str], deadline: float, **kwargs) -> subprocess.CompletedProcess:
    result = subprocess.run(["jq", "-L", str(SCRIPTS), *arguments],
                            stderr=subprocess.PIPE, timeout=remaining(deadline), **kwargs)
    if result.returncode:
        raise ValueError("source-tool consumer failed: " + result.stderr.decode(errors="replace").strip())
    return result


def request_one(index: int, args: argparse.Namespace, barrier: threading.Barrier,
                deadline: float) -> None:
    request = args.output / f"request-{index}.json"
    response = args.output / f"response-{index}.json"
    barrier.wait(timeout=remaining(deadline))
    # curl's wall timer also bounds slow/trickling bodies; socket idle timeouts
    # alone would not bound the whole cohort. subprocess has the same deadline.
    with response.open("xb") as body:
        result = subprocess.run([
            "curl", "--fail-with-body", "--silent", "--show-error", "--retry", "0",
            "--connect-timeout", "5", "--max-time", str(remaining(deadline)),
            "-H", "Content-Type: application/json", "--data-binary", "@" + str(request),
            args.base_url.rstrip("/") + "/v1/chat/completions",
        ], stdout=body, stderr=subprocess.PIPE, timeout=remaining(deadline))
    if result.returncode:
        raise ValueError(f"client {index}: HTTP request failed: " +
                         result.stderr.decode(errors="replace").strip())
    jq(["-e", "-s", "--arg", "expected", EXPECTED_SOURCE,
        'include "agentic_source_tool"; length == 1 and (.[0] | (.error? == null) and source_response_valid($expected))',
        str(response)], deadline, stdout=subprocess.DEVNULL)


def run(args: argparse.Namespace) -> dict:
    if args.clients != {"four-slots": 4, "eight-slots": 8}[args.phase]:
        raise ValueError("clients must match phase")
    if args.output.is_symlink():
        raise ValueError("output directory must not be a symlink")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("output directory must be empty")
    deadline = time.monotonic() + COHORT_TIMEOUT_SECONDS
    summary = {"status": "fail", "phase": args.phase, "clients": args.clients,
               "run_id": uuid.uuid4().hex, "files_sha256": {}}
    errors = []
    before = None
    try:
        for index in range(args.clients):
            identity = f"cold-source phase={args.phase} run={summary['run_id']} client={index}\n"
            with (args.output / f"request-{index}.json").open("xb") as request:
                jq(["-n", "--arg", "model", args.model, "--arg", "expected_source", EXPECTED_SOURCE,
                    "--argjson", "max_tokens", str(SOURCE_MAX_TOKENS), "--arg", "identity", identity,
                    'include "agentic_source_tool"; source_request($model; $expected_source; $max_tokens)'
                    ' | .messages[0].content = ($identity + .messages[0].content)'],
                   deadline, stdout=request)
        before = baseline(args.server_log, deadline)
        write_json(args.output / "server-log-baseline.json", before)
        summary["server_log_baseline_sha256"] = digest(args.output / "server-log-baseline.json")
        barrier = threading.Barrier(args.clients)
        with ThreadPoolExecutor(max_workers=args.clients) as pool:
            futures = [pool.submit(request_one, index, args, barrier, deadline)
                       for index in range(args.clients)]
            for index, future in enumerate(futures):
                try:
                    future.result()
                except (OSError, ValueError, TimeoutError, threading.BrokenBarrierError,
                        subprocess.SubprocessError) as error:
                    errors.append(f"client {index}: {error}")
    except (OSError, ValueError, TimeoutError, subprocess.SubprocessError) as error:
        errors.append(str(error))
    if before is not None:
        try:
            summary["server_log_delta_sha256"] = extract_delta(
                args.server_log, before, args.output / "server-log-delta.log", deadline)
        except (OSError, ValueError, TimeoutError) as error:
            errors.append(str(error))
    for index in range(args.clients):
        for kind in ("request", "response"):
            name = f"{kind}-{index}.json"
            path = args.output / name
            if path.exists() and stat.S_ISREG(path.lstat().st_mode):
                summary["files_sha256"][name] = digest(path)
            else:
                errors.append(f"missing regular evidence file: {name}")
    if errors:
        summary["errors"] = errors
    else:
        summary["status"] = "pass"
    write_json(args.output / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--clients", type=int, choices=(4, 8), required=True)
    parser.add_argument("--phase", choices=("four-slots", "eight-slots"), required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = run(args)
    except (OSError, ValueError) as error:
        print(f"cold source cohort refused: {error}", file=sys.stderr)
        return 1
    if summary["status"] != "pass":
        print("cold source cohort failed: " + "; ".join(summary["errors"]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
