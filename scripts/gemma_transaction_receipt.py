#!/usr/bin/env python3
"""Bind typed Gemma completion evidence to one designated tool cohort.

Cold-stable boundary + cue rows are a conservative source-admission bound,
not an independently measured GPU-forward transaction size.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys


CAP = 4096
CLIENTS = {"four-slots": 4, "eight-slots": 8}
MARKERS = {
    "per_slot": "Gemma4 bounded prefill transaction complete",
    "installed_aggregate": "Gemma4 installed prefills advanced in one aggregate-bounded transaction",
    "cold_stable": "Gemma4 cold stable cohort prefilled in one joint transaction",
}
NUMERIC_FIELDS = ("advanced_tokens", "requests", "boundary_rows", "cue_rows")
FIELD = re.compile(r"(?<![\w])(" + "|".join(NUMERIC_FIELDS) + r")\s*=\s*([^\s]*)")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def regular_path(path: Path, *, missing: bool = False) -> None:
    """Do not follow symlinks, including a symlinked parent directory."""
    absolute = path.absolute()
    for component in reversed((absolute, *absolute.parents)):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            if missing and component == absolute:
                return
            raise ValueError(f"missing path: {component}") from None
        if stat.S_ISLNK(mode):
            raise ValueError(f"symlink is not evidence: {component}")
        if component == absolute:
            if not stat.S_ISREG(mode):
                raise ValueError(f"not a regular file: {component}")
        elif not stat.S_ISDIR(mode):
            raise ValueError(f"not a directory: {component}")


def read_regular(path: Path) -> bytes:
    regular_path(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError(f"not a regular file: {path}")
        return source.read()


def write_regular(path: Path, raw: bytes) -> None:
    regular_path(path, missing=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
    with os.fdopen(descriptor, "wb") as destination:
        if not stat.S_ISREG(os.fstat(destination.fileno()).st_mode):
            raise ValueError(f"not a regular file: {path}")
        destination.truncate(0)
        destination.write(raw)


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def selected_rows(raw: bytes) -> bytes:
    # Keep the original bytes and terminators, not a normalized rendering.
    markers = tuple(marker.encode() for marker in MARKERS.values())
    return b"".join(line for line in raw.splitlines(keepends=True)
                    if any(marker in line for marker in markers))


@dataclass(frozen=True)
class Transaction:
    kind: str
    rows: int
    requests: int


def parse_rows(raw: bytes) -> list[Transaction]:
    result = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        kinds = [kind for kind, marker in MARKERS.items() if marker in line]
        if len(kinds) != 1 or line.count(MARKERS[kinds[0]]) != 1:
            raise ValueError(f"completion row {number}: ambiguous completion type")
        kind = kinds[0]
        fields = {}
        for match in FIELD.finditer(line):
            name, value = match.groups()
            if name in fields:
                raise ValueError(f"completion row {number}: duplicate {name}")
            if not re.fullmatch(r"[0-9]+", value):
                raise ValueError(f"completion row {number}: malformed {name}")
            fields[name] = int(value)
            if fields[name] <= 0:
                raise ValueError(f"completion row {number}: {name} must be positive")
        required = {"boundary_rows", "cue_rows", "requests"} if kind == "cold_stable" else {"advanced_tokens"}
        if kind == "installed_aggregate":
            required.add("requests")
        if not required <= fields.keys():
            raise ValueError(f"completion row {number}: missing {', '.join(sorted(required - fields.keys()))}")
        rows = (fields["boundary_rows"] + fields["cue_rows"]
                if kind == "cold_stable" else fields["advanced_tokens"])
        if rows > CAP:
            raise ValueError(f"completion row {number}: row bound {rows} exceeds {CAP}")
        # A scalar row cannot acquire joint semantics from an unrelated requests field.
        requests = 1 if kind == "per_slot" else fields["requests"]
        if kind != "per_slot" and requests < 2:
            raise ValueError(f"completion row {number}: joint completion needs requests >= 2")
        result.append(Transaction(kind, rows, requests))
    return result


def validate_witness(path: Path, raw: bytes, phase: str, delta: bytes,
                     log: bytes) -> tuple[dict, list[Path], str, int]:
    summary = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(summary, dict) or summary.get("status") != "pass":
        raise ValueError("witness status is not pass")
    if summary.get("phase") != phase:
        raise ValueError("witness phase does not match")
    clients = CLIENTS[phase]
    if type(summary.get("clients")) is not int or summary["clients"] != clients:
        raise ValueError("witness client count does not match phase")
    if summary.get("server_log_delta_sha256") != sha256(delta):
        raise ValueError("witness log delta hash does not match")
    baseline_path = path.parent / "server-log-baseline.json"
    baseline_raw = read_regular(baseline_path)
    baseline_sha = sha256(baseline_raw)
    if summary.get("server_log_baseline_sha256") != baseline_sha:
        raise ValueError("witness baseline hash does not match")
    baseline = json.loads(baseline_raw, object_pairs_hook=unique_object)
    if not isinstance(baseline, dict):
        raise ValueError("witness baseline must be an object")
    offset = baseline.get("bytes")
    if type(offset) is not int or offset < 0 or offset > len(log):
        raise ValueError("witness baseline byte offset is invalid")
    if baseline.get("sha256") != sha256(memoryview(log)[:offset]):
        raise ValueError("witness baseline prefix differs from full server log")
    if not delta or memoryview(log)[offset:offset + len(delta)] != delta:
        raise ValueError("witness log delta is not retained in the full server log at its baseline offset")
    files = summary.get("files_sha256")
    expected = {f"{kind}-{client}.json" for client in range(clients)
                for kind in ("request", "response")}
    if not isinstance(files, dict) or set(files) != expected:
        raise ValueError("witness files_sha256 must contain exactly every request/response filename")
    paths = [baseline_path]
    for name in sorted(expected):
        digest = files[name]
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError(f"invalid witness file hash: {name}")
        retained = path.parent / name
        if sha256(read_regular(retained)) != digest:
            raise ValueError(f"witness file hash does not match: {name}")
        paths.append(retained)
    return files, paths, baseline_sha, offset


def ensure_distinct(outputs: list[Path], inputs: list[Path]) -> None:
    for index, output in enumerate(outputs):
        regular_path(output, missing=True)
        for other in inputs + outputs[:index]:
            if output.absolute() == other.absolute() or (output.exists() and other.exists() and os.path.samefile(output, other)):
                raise ValueError("receipt outputs must not overwrite input evidence or each other")


def receipt(args: argparse.Namespace) -> dict:
    log = read_regular(args.log)
    delta = read_regular(args.witness_log)
    witness = read_regular(args.witness_receipt)
    files, retained, baseline_sha, offset = validate_witness(
        args.witness_receipt, witness, args.phase, delta, log)
    ensure_distinct([args.rows, args.output],
                    [args.log, args.witness_log, args.witness_receipt, *retained])
    rows = selected_rows(log)
    write_regular(args.rows, rows)
    transactions = parse_rows(rows)
    if not transactions:
        raise ValueError("no typed completion rows")
    witness_rows = selected_rows(delta)
    witness_transactions = parse_rows(witness_rows)
    joint = [transaction for transaction in transactions if transaction.requests >= 2]
    witness_joint = [transaction for transaction in witness_transactions if transaction.requests >= 2]
    if not joint or not witness_joint:
        raise ValueError("designated cohort delta has no joint completion")
    nonaligned = sum(0 < transaction.rows < CAP for transaction in transactions)
    if not nonaligned:
        raise ValueError("no positive non-cap-sized transaction")
    counts = {kind: sum(transaction.kind == kind for transaction in transactions) for kind in MARKERS}
    witness_counts = {kind: sum(transaction.kind == kind for transaction in witness_transactions) for kind in MARKERS}
    return {
        "status": "pass",
        "phase": args.phase,
        "transaction_cap_rows": CAP,
        "max_transaction_rows": max(transaction.rows for transaction in transactions),
        "multi_slot_transactions": len(joint),
        "nonaligned_transactions": nonaligned,
        "rows_sha256": sha256(rows),
        "typed_transactions": counts,
        "transaction_row_semantics": {
            "per_slot": "advanced_tokens; never multi-slot evidence",
            "installed_aggregate": "aggregate advanced_tokens",
            "cold_stable": "boundary_rows + cue_rows; conservative source-admission bound",
        },
        "conditional_bound": {
            "cold_stable_is_conservative_source_admission_bound": True,
            "cold_stable_is_independently_measured_gpu_forward_size": False,
            "cold_stable_transactions": counts["cold_stable"],
        },
        "server_log_sha256": sha256(log),
        "witness_log_sha256": sha256(delta),
        "witness_receipt_sha256": sha256(witness),
        "witness_baseline_sha256": baseline_sha,
        "witness_log_start_bytes": offset,
        "witness_rows_sha256": sha256(witness_rows),
        "witness_clients": CLIENTS[args.phase],
        "witness_typed_transactions": witness_counts,
        "witness_multi_slot_transactions": len(witness_joint),
        "witness_files_sha256": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=CLIENTS, required=True)
    for name in ("log", "rows", "witness-log", "witness-receipt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = receipt(args)
        write_regular(args.output, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    except (OSError, ValueError) as error:
        print(f"Gemma transaction receipt rejected: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
