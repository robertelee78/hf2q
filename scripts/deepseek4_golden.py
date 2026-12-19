#!/usr/bin/env python3
"""Capture and independently consume ADR-066 B1 real production-route artifacts.

Only capture/invariance execute a prebuilt ignored Rust test. Compare requires all
local raw bytes; a compact hash ledger is deliberately not model proof.
"""
import argparse
from contextlib import contextmanager
from decimal import Decimal
import fcntl
import hashlib
import heapq
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import plistlib
import re
import signal
import statistics
import struct
import subprocess
import sys
import time

MODEL_SHA = "90c9954d671535eda2a4cd4cf138a52f7491593beea5eab3e47fa277c9871147"
MODEL_BYTES = 107431343264
AGENTIC_SHA = "daaada048f48d613f7e98181eae6c3849253147fed0181c3831a4cfba3de9a86"
NATIVE_VERSION = "0.29.39"
NATIVE_CHECKSUM = "79e3ed6fa33ec89ce897b0c2bc1cd0396f98fbbdca49c2f91238618e646751f8"
CURRENT_NATIVE = (NATIVE_VERSION, NATIVE_CHECKSUM)
# Offline replay must still verify B1's original raw captures. Live launches
# and recovery use only the current pin; a window never mixes native builds.
B1_NATIVE = ("0.27.2", "1fbdcdfaa713fe5d96d74bb58762a012c461843c2ec94dac75b95d0c0eb904c4")
LENGTHS = {"agentic": 6684, "prompt128": 128, "prompt2048": 2048, "prompt9000": 9000}
ROUTES = ("serial", "one_shot", "sequential", "cooperative2", "cooperative4", "joint4", "mixed", "diagnostic")
INVENTORY = tuple((corpus, route) for corpus in LENGTHS for route in ROUTES)
TEST = "inference::models::deepseek4::golden_capture::official_artifact_capture_b1_golden"
VOCAB = 129280
LAYERS = 43
CORPUS_SCHEMA = "hf2q-deepseek4-golden-corpus-v1"
REPORT_SCHEMA = "hf2q-deepseek4-golden-capture-v1"
WINDOW_SCHEMA = "hf2q-deepseek4-golden-window-v1"
BUILD_SCHEMA = "hf2q-deepseek4-golden-build-v1"
RESERVATION_SCHEMA = "hf2q-deepseek4-golden-reservation-v1"
MODEL_PROOF_SCHEMA = "hf2q-deepseek4-golden-model-proof-v1"
GOLDEN_SCHEMA = "hf2q-deepseek4-frozen-golden-v1"
RECOVERY_SCHEMA = "hf2q-deepseek4-golden-recovered-window-v1"


class Refusal(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Refusal(message)


def keys(value, expected, label):
    require(type(value) is dict and set(value) == set(expected), f"{label}: missing/extra fields")


def integer(value, low=0, high=2**32 - 1):
    require(type(value) is int and low <= value <= high, "invalid integer")
    return value


def digest(value):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "invalid SHA-256")
    return value


def text(value):
    require(type(value) is str, "invalid text")
    value.encode("utf-8", errors="strict")
    return value


def positive(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, "nonpositive/nonfinite time")
    return value


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def decode_json(raw):
    def bad_constant(value):
        raise Refusal(f"nonfinite JSON number: {value}")
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=bad_constant)


def physical(path, *, directory=False):
    """Refuse symlinks in every component, including the supplied root itself."""
    require(".." not in Path(path).parts, "noncanonical physical path")
    path = Path(os.path.abspath(path))
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        require(not current.is_symlink(), f"symlink refused: {current}")
    require(path.is_dir() if directory else path.is_file(), f"missing physical {'directory' if directory else 'file'}: {path}")
    return path


def relative(root, name):
    require(type(name) is str and name and "\\" not in name, "invalid relative path")
    parts = PurePosixPath(name).parts
    require(not name.startswith("/") and all(p not in (".", "..") for p in parts)
            and str(PurePosixPath(name)) == name, "noncanonical/path-escaping artifact")
    return physical(Path(root).joinpath(*parts))


def sha_file(path):
    with physical(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return decode_json(physical(path).read_bytes())


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def all_files(root):
    root = physical(root, directory=True)
    found, directories = set(), set()
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            require(not path.is_symlink(), f"symlink refused: {path}")
            require(path.is_dir() or path.is_file(), f"nonregular artifact: {path}")
            if path.is_dir():
                directories.add(path.relative_to(root).as_posix())
        found.update((Path(directory) / name).relative_to(root).as_posix() for name in files)
    allowed_directories = {parent.as_posix() for name in found for parent in PurePosixPath(name).parents
                           if parent.as_posix() != "."}
    require(directories == allowed_directories, "extra empty artifact directories")
    return found


def token_digest(tokens):
    require(type(tokens) is list, "token vector must be an array")
    sha = hashlib.sha256(b"hf2q-u32le-v1\0")
    for token in tokens:
        sha.update(struct.pack("<I", integer(token, high=VOCAB - 1)))
    return sha.hexdigest()


def validate_corpus(value):
    require(type(value) is dict and value.get("schema") == CORPUS_SCHEMA, "wrong corpus schema")
    require(value.get("model_sha256") == MODEL_SHA and value.get("model_bytes") == MODEL_BYTES,
            "wrong corpus model")
    require(type(value.get("context_capacity")) is int and value["context_capacity"] == 9216
            and type(value.get("generation_steps")) is int and value["generation_steps"] == 8,
            "changed corpus numerical settings")
    entries = value.get("corpora")
    require(type(entries) is list and len(entries) == 4, "incomplete corpus inventory")
    indexed = {}
    for entry in entries:
        require(type(entry) is dict and entry.get("id") in LENGTHS, "unknown corpus")
        name = entry["id"]
        require(name not in indexed, "duplicate corpus")
        tokens = entry.get("token_ids")
        actual = token_digest(tokens)
        require(len(tokens) == LENGTHS[name] and digest(entry.get("token_ids_sha256")) == actual,
                "changed corpus token length/digest")
        digest(entry.get("source_sha256"))
        if name == "agentic":
            require(actual == AGENTIC_SHA, "changed fixed agent1 prompt")
        indexed[name] = entry
    require(set(indexed) == set(LENGTHS), "missing corpus")
    return indexed


def chunk_plan(length, cap):
    chunks = []
    while length:
        rows = min(length, cap)
        remainder = length - rows
        if 0 < remainder < 33:
            rows -= 33 - remainder
        chunks.append(rows)
        length -= rows
    return chunks


def top_k(raw):
    require(len(raw) == VOCAB * 4, "wrong logits vector extent")
    best = []
    for token, (value,) in enumerate(struct.iter_unpack("<f", raw)):
        require(math.isfinite(value), "nonfinite F32 logits")
        if len(best) < 5:
            heapq.heappush(best, (value, -token))
        elif value > best[0][0]:
            heapq.heapreplace(best, (value, -token))
    return [{"token_id": -neg_token, "f32_bits": struct.unpack_from("<I", raw, -neg_token * 4)[0]}
            for _, neg_token in sorted(best, reverse=True)]


def validate_top_k(reported, raw):
    require(type(reported) is list and len(reported) == 5, "wrong top-k extent")
    for item in reported:
        keys(item, ("token_id", "f32_bits"), "top-k")
        integer(item["token_id"], high=VOCAB - 1)
        integer(item["f32_bits"])
    require(reported == top_k(raw), "top-k does not match actual F32 bits/order")


def validate_anchor(raw, tokens, position):
    require(len(raw) >= 72 and raw[:8] == b"DSK4AIM1", "wrong production anchor codec")
    version, cursor, count, layers, capacity, graft = struct.unpack_from("<6I", raw, 8)
    require((version, cursor, count, layers, capacity, graft) == (1, position, position, LAYERS, 9216, 0),
            "wrong anchor position/model/plan")
    require(struct.unpack_from("<Q", raw, 32)[0] == len(raw), "wrong anchor length header")
    require(hashlib.sha256(memoryview(raw)[:-32]).digest() == raw[-32:], "anchor body checksum mismatch")
    require(len(raw) >= 72 + 4 * position and raw[40:40 + 4 * position]
            == b"".join(struct.pack("<I", token) for token in tokens[:position]), "wrong anchor token ledger")
    offset = 40 + 4 * position
    for layer in range(LAYERS):
        require(offset + 64 <= len(raw) - 32, "truncated anchor layer table")
        index, ratio = struct.unpack_from("<2I", raw, offset)
        require(index == layer and ratio in (0, 4, 128), "wrong anchor layer identity")
        sizes = struct.unpack_from("<7Q", raw, offset + 8)
        offset += 64 + sum(sizes)
        require(offset <= len(raw) - 32, "anchor section overrun")
    require(offset == len(raw) - 32, "extra anchor sections")


def timing_gate(a1, a2, candidate):
    require(len(a1) == len(a2) == len(candidate) == 5, "five observations per invariance arm required")
    for value in a1 + a2 + candidate:
        positive(value)
    # Decimal preserves the inclusive 2% boundary, without a permissive epsilon.
    convert = lambda values: [Decimal(str(v)) for v in values]
    aa, ab, bb = convert(a1), convert(a2), convert(candidate)
    m1, m2, mb = statistics.median(aa), statistics.median(ab), statistics.median(bb)
    base = statistics.median(aa + ab)
    noise = abs(m2 / m1 - 1)
    slowdown = mb / base - 1
    limit = max(Decimal("0.02"), noise)
    return {"a1": a1, "a2": a2, "candidate": candidate,
            "median_a1": str(m1), "median_a2": str(m2), "median_baseline": str(base),
            "median_candidate": str(mb), "noise": str(noise), "slowdown": str(slowdown),
            "limit": str(limit), "passed": slowdown <= limit}


def event(kind, lanes, positions, rows, *, wrapper_cap=2048):
    result = {"kind": kind, "lanes": lanes, "positions": positions, "rows": rows}
    if kind in ("prompt", "recovery_tail"):
        cursor, remaining = positions[0], rows[0]
        plan = []
        while remaining:
            matrix = cursor == 0 or remaining >= 33
            count = min(remaining, wrapper_cap if matrix else 8)
            plan.append({"kind": "prefill" if matrix else ("rows_step" if count > 1 else "decode"),
                         "position": cursor, "rows": count})
            cursor += count
            remaining -= count
        result.update(wrapper_dispatch_plan=plan, plan_evidence="source-derived-production-wrapper")
    return result


def prefill_events(lane, length, cap, kind="prefill"):
    result, cursor = [], 0
    for rows in chunk_plan(length, cap):
        result.append(event(kind, [lane], [cursor], [rows]))
        cursor += rows
    return result


def scalar_events(lane, start, count, kind="decode"):
    return [event(kind, [lane], [start + step], [1]) for step in range(count)]


def expected_schedule(corpus_id, route, *, twin=False, wrapper_cap=2048):
    n = LENGTHS[corpus_id]
    lanes = list(range(2 if route == "cooperative2" else 4)) if route in (
        "cooperative2", "cooperative4", "joint4", "mixed") else [0]
    if twin:
        if route not in ("cooperative2", "cooperative4", "joint4", "mixed"):
            return []
        cap = {"cooperative2": 1024, "cooperative4": 512}.get(route, 2048)
        result = []
        for lane in lanes:
            lane_cap = 256 if route == "mixed" and lane >= 2 else cap
            lead = lane if route == "joint4" else int(route == "mixed" and lane == 1)
            count = len(chunk_plan(n, 256)) if route == "mixed" and lane < 2 else 8
            result += prefill_events(lane, n, lane_cap)
            result += scalar_events(lane, n, lead, "lead_in")
            result += scalar_events(lane, n + lead, count)
        return result
    result = []
    if route in ("serial", "one_shot"):
        result = [event("prompt" if route == "serial" else "prefill", [0], [0], [n], wrapper_cap=wrapper_cap)]
    elif route in ("sequential", "diagnostic"):
        result = prefill_events(0, n, 2048)
    elif route in ("cooperative2", "cooperative4"):
        cap = 1024 if route == "cooperative2" else 512
        cursor = 0
        for rows in chunk_plan(n, cap):
            result.append(event("cooperative_prefill", lanes, [cursor] * len(lanes), [rows] * len(lanes)))
            cursor += rows
    elif route in ("joint4", "mixed"):
        for lane in (lanes if route == "joint4" else [0, 1]):
            result += prefill_events(lane, n, 2048)
            result += scalar_events(lane, n, lane if route == "joint4" else lane, "lead_in")
        if route == "joint4":
            result += [event("joint_decode", lanes, [n + lane + step for lane in lanes], [1] * 4)
                       for step in range(8)]
        else:
            cursor = 0
            for step, rows in enumerate(chunk_plan(n, 256)):
                result.append(event("joint_decode", [0, 1], [n + step, n + 1 + step], [1, 1]))
                result.append(event("cooperative_prefill", [2, 3], [cursor, cursor], [rows, rows]))
                cursor += rows
            for lane in (2, 3):
                result += scalar_events(lane, n, 8)
    if route not in ("joint4", "mixed"):
        for lane in lanes:
            result += scalar_events(lane, n, 8)
    if route == "sequential" and corpus_id == "agentic":
        result += prefill_events(0, 6676, 2048, "recovery_prefill")
        result += [event("recovery_tail", [0], [6676], [8], wrapper_cap=wrapper_cap)]
    return result


LANE_FIELDS = ("lane", "prompt_tokens", "lead_in_token_ids", "lead_in_text", "generated_token_ids",
               "generated_text", "prefill_logits_sha256", "final_logits_sha256", "prefill_top_k",
               "final_top_k", "anchor_sha256", "anchor_bytes", "anchor_position", "final_position")


def validate_events(events, expected):
    require(type(events) is list and len(events) == len(expected), "missing/extra route schedule events")
    for observed in events:
        require(type(observed) is dict, "invalid schedule event")
        expected_keys = ("kind", "lanes", "positions", "rows")
        if observed.get("kind") in ("prompt", "recovery_tail"):
            expected_keys += ("wrapper_dispatch_plan", "plan_evidence")
        keys(observed, expected_keys, "schedule event")
        if "wrapper_dispatch_plan" in observed:
            require(type(observed["wrapper_dispatch_plan"]) is list, "invalid source-derived wrapper plan")
            for part in observed["wrapper_dispatch_plan"]:
                keys(part, ("kind", "position", "rows"), "wrapper plan entry")
                integer(part["position"])
                integer(part["rows"], low=1)
        for name in ("lanes", "positions", "rows"):
            require(type(observed[name]) is list, "invalid event vector")
            for value in observed[name]:
                integer(value)
    require(events == expected, "wrong production route/lane/position/chunk schedule")


def bytes_equal(a, b):
    if a.stat().st_size != b.stat().st_size:
        return False
    with a.open("rb") as left, b.open("rb") as right:
        while chunk := left.read(1024 * 1024):
            if chunk != right.read(len(chunk)):
                return False
        return not right.read(1)


def validate_payload(payload, root, corpus, corpus_id, route, wrapper_cap):
    import mmap
    keys(payload, ("schedule", "twin_schedule", "lanes", "files", "twins", "recovery", "diagnostic"), "payload")
    validate_events(payload["schedule"], expected_schedule(corpus_id, route, wrapper_cap=wrapper_cap))
    validate_events(payload["twin_schedule"], expected_schedule(corpus_id, route, twin=True))
    n = LENGTHS[corpus_id]
    lane_count = {"cooperative2": 2, "cooperative4": 4, "joint4": 4, "mixed": 4}.get(route, 1)
    has_twins = route in ("cooperative2", "cooperative4", "joint4", "mixed")
    require(type(payload["lanes"]) is list and len(payload["lanes"]) == lane_count, "missing/extra lanes")
    require(type(payload["twins"]) is list and len(payload["twins"]) == (lane_count if has_twins else 0),
            "missing/extra solo twins")
    require(type(payload["files"]) is list, "invalid artifact ledger")
    files = {}
    for item in payload["files"]:
        keys(item, ("path", "bytes", "sha256", "kind", "lane", "endpoint"), "file")
        path = relative(root, item["path"])
        require(item["path"] not in files, "duplicate artifact path")
        require(path.stat().st_size == integer(item["bytes"], high=2**63 - 1), "wrong artifact byte count")
        require(sha_file(path) == digest(item["sha256"]), "altered raw artifact")
        files[item["path"]] = item
    require(all_files(root) == set(files), "missing/extra raw artifacts")
    expected_files = set()

    def bind(name, kind, lane, endpoint, sha=None, size=None):
        require(name in files, f"missing endpoint: {name}")
        item = files[name]
        require(item["kind"] == kind and item["lane"] == lane and item["endpoint"] == endpoint,
                "wrong file/lane/endpoint association")
        if lane is not None:
            integer(item["lane"], high=lane_count - 1)
        if sha is not None:
            require(item["sha256"] == digest(sha), "endpoint hash not bound to raw file")
        if size is not None:
            require(item["bytes"] == size, "endpoint size not bound to raw file")
        expected_files.add(name)
        return relative(root, name)

    for twin, lane_list in ((False, payload["lanes"]), (True, payload["twins"])):
        for lane, item in enumerate(lane_list):
            keys(item, (*LANE_FIELDS, "reference_lane") if twin else LANE_FIELDS, "lane")
            require(integer(item["lane"]) == lane, "missing/reordered lane")
            if twin:
                require(integer(item["reference_lane"]) == lane, "wrong twin lane association")
            lead = lane if route == "joint4" else int(route == "mixed" and lane == 1)
            count = len(chunk_plan(n, 256)) if route == "mixed" and lane < 2 else 8
            require(integer(item["prompt_tokens"]) == n and integer(item["anchor_position"]) == n
                    and integer(item["final_position"]) == n + lead + count, "wrong lane endpoint positions")
            for field, length in (("lead_in_token_ids", lead), ("generated_token_ids", count)):
                require(type(item[field]) is list and len(item[field]) == length, "wrong greedy transcript length")
                for token in item[field]:
                    integer(token, high=VOCAB - 1)
            text(item["lead_in_text"])
            transcript = text(item["generated_text"]).encode("utf-8")
            prefix = f"{'twin-lane' if twin else 'lane'}-{lane}"
            endpoint_prefix = "twin-" if twin else ""
            for endpoint in ("prefill", "final"):
                name = f"{prefix}/{endpoint}-logits.f32le"
                path = bind(name, "logits", lane, f"{endpoint_prefix}{endpoint}",
                            item[f"{endpoint}_logits_sha256"], VOCAB * 4)
                with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
                    validate_top_k(item[f"{endpoint}_top_k"], raw)
            first = item["lead_in_token_ids"][0] if lead else item["generated_token_ids"][0]
            require(first == item["prefill_top_k"][0]["token_id"], "first greedy token does not match prefill head")
            path = bind(f"{prefix}/anchor.dsimg", "anchor", lane, f"{endpoint_prefix}prompt",
                        item["anchor_sha256"], integer(item["anchor_bytes"], high=2**63 - 1))
            with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
                validate_anchor(raw, corpus["token_ids"], n)
            path = bind(f"{prefix}/transcript.utf8", "transcript", lane, f"{endpoint_prefix}generated",
                        hashlib.sha256(transcript).hexdigest(), len(transcript))
            require(path.read_bytes() == transcript, "decoded UTF8 transcript differs from raw file")
            if twin:
                primary = payload["lanes"][lane]
                require({key: item[key] for key in LANE_FIELDS} == primary, "solo twin differs from production lane")
                for filename in ("prefill-logits.f32le", "final-logits.f32le", "anchor.dsimg", "transcript.utf8"):
                    require(bytes_equal(relative(root, f"lane-{lane}/{filename}"),
                                        relative(root, f"{prefix}/{filename}")), "solo twin raw bytes differ")

    recovery = payload["recovery"]
    require(type(recovery) is list, "invalid recovery inventory")
    positions = [6676, 6684] if route == "sequential" and corpus_id == "agentic" else []
    require(len(recovery) == len(positions), "missing/extra recovery anchors")
    for item, position in zip(recovery, positions):
        keys(item, ("position", "anchor_sha256", "anchor_bytes"), "recovery anchor")
        require(integer(item["position"]) == position, "wrong recovery endpoint position")
        path = bind(f"recovery/anchor-{position}.dsimg", "anchor", None,
                    "recovery-6676" if position == 6676 else "full-6684",
                    item["anchor_sha256"], integer(item["anchor_bytes"], high=2**63 - 1))
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            validate_anchor(raw, corpus["token_ids"], position)
    diagnostics = payload["diagnostic"]
    require(type(diagnostics) is list, "invalid diagnostic inventory")
    endpoints = [e["positions"][0] + e["rows"][0] for e in expected_schedule(corpus_id, route)] if route == "diagnostic" else []
    expected_coordinates = {(layer, position) for position in endpoints for layer in range(LAYERS)}
    actual_coordinates = set()
    for item in diagnostics:
        keys(item, ("path", "layer", "position", "bytes", "sha256"), "diagnostic endpoint")
        layer, position = integer(item["layer"], high=LAYERS - 1), integer(item["position"])
        coordinate = (layer, position)
        require(coordinate not in actual_coordinates, "duplicate diagnostic endpoint")
        actual_coordinates.add(coordinate)
        name = f"diagnostics/hf2q_deepseek_layer_state_layer{layer:02}_pos{position}.bin"
        require(item["path"] == name, "wrong diagnostic layer/path association")
        bind(name, "diagnostic", 0, f"layer-{layer:02}-pos-{position}", item["sha256"], 65536)
        require(integer(item["bytes"]) == 65536, "wrong layer dump extent")
        # Layer outputs are F32 too; a digest alone must not hide NaN/Inf.
        with relative(root, name).open("rb") as stream:
            for (value,) in struct.iter_unpack("<f", stream.read()):
                require(math.isfinite(value), "nonfinite diagnostic F32")
    require(actual_coordinates == expected_coordinates, "missing/extra diagnostic layers/positions")
    require(set(files) == expected_files, "extra/unbound endpoint artifacts")


RESOLVED_FIELDS = ("row_exact_matvec", "batched_attention_cores", "tail_rows_step",
                   "prefill_max_rows", "graph_reorder", "prefill_layers_per_cb", "decode_layers_per_cb",
                   "pipeline_identities", "wrapper_prefill_max_rows")


def validate_pipelines(identities, metallib_hashes):
    require(type(identities) is list and identities, "missing actual cached pipeline identities")
    labels = []
    for identity in identities:
        keys(identity, ("schema_version", "pipeline_label", "kernel_name", "origin",
                        "runtime_source_sha256", "embedded_metallib_sha256",
                        "precise_fp32_math", "threadgroup_size_multiple_hint"), "native pipeline identity")
        require(type(identity["schema_version"]) is int and identity["schema_version"] == 1,
                "unknown pipeline identity schema")
        for key in ("pipeline_label", "kernel_name"):
            require(text(identity[key]).strip(), "empty native pipeline identity")
        for key in ("precise_fp32_math", "threadgroup_size_multiple_hint"):
            require(type(identity[key]) is bool, "invalid native pipeline math/options")
        labels.append(identity["pipeline_label"])
        if identity["origin"] == "precompiled_metallib":
            require(identity["runtime_source_sha256"] is None
                    and digest(identity["embedded_metallib_sha256"]) in metallib_hashes,
                    "actual embedded metallib is not bound to build proof")
        else:
            require(identity["origin"] == "runtime_source" and identity["embedded_metallib_sha256"] is None,
                    "wrong native pipeline origin")
            digest(identity["runtime_source_sha256"])
    require(labels == sorted(set(labels)), "duplicate/unsorted actual cached pipeline identities")


def validate_report(root, corpus_value, corpus_sha, corpus_id, route, runs, metallib_hashes, *, native_version=NATIVE_VERSION):
    root = physical(root, directory=True)
    report = load_json(root / "report.json")
    keys(report, ("schema", "corpus_id", "route", "mode", "corpus_sha256", "native_version", "resolved_routes", "runs", "medians_ms"), "report")
    require(report["schema"] == REPORT_SCHEMA and report["corpus_id"] == corpus_id and report["route"] == route
            and report["mode"] == ("diagnostic" if route == "diagnostic" else "production"), "wrong report route/corpus/mode")
    require(report["corpus_sha256"] == corpus_sha and report["native_version"] == native_version, "changed report inputs/native")
    resolved = report["resolved_routes"]
    keys(resolved, RESOLVED_FIELDS, "resolved routes")
    validate_pipelines(resolved["pipeline_identities"], metallib_hashes)
    for key in ("row_exact_matvec", "batched_attention_cores", "tail_rows_step", "graph_reorder"):
        require(type(resolved[key]) is bool and resolved[key], "noncanonical resolved numerical route")
    for key, value in (("prefill_max_rows", 2048), ("prefill_layers_per_cb", 1 if route == "diagnostic" else 4),
                       ("decode_layers_per_cb", 1 if route == "diagnostic" else 2)):
        require(type(resolved[key]) is int and resolved[key] == value, "changed resolved graph/chunk route")
    wrapper_cap = integer(resolved["wrapper_prefill_max_rows"])
    require(wrapper_cap in (2048, 4096), "unknown actual production wrapper prefill cap")
    require(runs in (1, 5) and type(report["runs"]) is list and len(report["runs"]) == runs, "wrong measured run count")
    expected = {"report.json"}
    for index, run in enumerate(report["runs"]):
        keys(run, ("payload", "timings_ms"), "run")
        phases = ("prefill", "decode", "mixed_decode", "mixed_prefill") if route == "mixed" else ("prefill", "decode")
        keys(run["timings_ms"], phases, "endpoint timings")
        for value in run["timings_ms"].values():
            positive(value)
        validate_payload(run["payload"], root / f"run-{index}", corpus_value, corpus_id, route, wrapper_cap)
        expected.update(f"run-{index}/{item['path']}" for item in run["payload"]["files"])
        if index:
            compare_runs(root / "run-0", report["runs"][0], root / f"run-{index}", run)
    keys(report["medians_ms"], phases, "medians")
    for value in report["medians_ms"].values():
        positive(value)
    require(report["medians_ms"] == {
        phase: statistics.median(run["timings_ms"][phase] for run in report["runs"])
        for phase in report["runs"][0]["timings_ms"]}, "reported medians do not replay")
    require(all_files(root) == expected, "extra invocation outputs")
    return report


def compare_runs(root_a, a, root_b, b):
    require(a["payload"] == b["payload"], "nondeterministic model payload")
    for item in a["payload"]["files"]:
        require(bytes_equal(relative(root_a, item["path"]), relative(root_b, item["path"])),
                "different actual raw bytes")


def file_identity(path):
    path = physical(path)
    info = path.stat()
    return {"path": str(path), "device": info.st_dev, "inode": info.st_ino,
            "size": info.st_size, "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}


def validate_file_identity(value):
    keys(value, ("path", "device", "inode", "size", "mtime_ns", "ctime_ns"), "file identity")
    text(value["path"])
    require(Path(value["path"]).is_absolute(), "nonabsolute retained file identity")
    for key in ("device", "inode", "size", "mtime_ns", "ctime_ns"):
        integer(value[key], high=2**64 - 1)


def validate_build(proof, binary_sha, source, *, native=CURRENT_NATIVE):
    keys(proof, ("schema", "binary_sha256", "source", "native_version", "native_checksum", "build", "metallibs"), "build proof")
    require(proof["schema"] == BUILD_SCHEMA and proof["binary_sha256"] == digest(binary_sha)
            and proof["source"] == source and re.fullmatch(r"[0-9a-f]{40}", source), "binary/source proof mismatch")
    require((proof["native_version"], proof["native_checksum"]) == native, "wrong native dependency")
    build = proof["build"]
    keys(build, ("profile", "target", "features", "rustc", "cargo", "metal"), "build identity")
    for key in ("profile", "target", "rustc", "cargo", "metal"):
        require(text(build[key]).strip(), "empty build/toolchain identity")
    require(build["profile"] == "release" and build["target"] == "aarch64-apple-darwin", "noncanonical build profile/target")
    require(type(build["features"]) is list and all(type(v) is str and v for v in build["features"])
            and len(set(build["features"])) == len(build["features"]), "invalid build feature inventory")
    require(type(proof["metallibs"]) is list and proof["metallibs"], "missing actual metallib identities")
    paths = set()
    for item in proof["metallibs"]:
        keys(item, ("path", "sha256"), "metallib identity")
        require(text(item["path"]) not in paths and Path(item["path"]).is_absolute(), "duplicate/nonabsolute metallib")
        paths.add(item["path"])
        digest(item["sha256"])


def validate_reservation(receipt, session, at_ns, until_ns=None):
    if type(receipt) is dict and receipt.get("schema") == RESERVATION_SCHEMA:
        keys(receipt, ("schema", "claim", "renewals"), "reservation renewal chain")
        claim = receipt["claim"]
        state = claim["state"]
        since = integer(state["since_millis"], high=2**63 - 1) * 1_000_000
        validate_reservation(claim, session, since)
        require(type(state.get("owner_fp")) is str and state["owner_fp"], "missing original claim owner identity")
        integer(state.get("ttl_secs"), low=1)
        covered = integer(state["expires_millis"], high=2**63 - 1)
        require(type(receipt["renewals"]) is list, "missing authentic renewal chain")
        for renewal in receipt["renewals"]:
            require(type(renewal) is dict and renewal.get("schema") == "vox.room.op/1"
                    and renewal.get("type") == "renew" and renewal.get("status") in ("posted", "already-posted")
                    and renewal.get("outcome") == "applied" and renewal.get("ok") is True
                    and renewal.get("room") == claim["room"] and renewal.get("resource") == claim["resource"]
                    and renewal.get("session") == session, "invalid authentic reservation renewal")
            renewed = renewal.get("state")
            require(type(renewed) is dict and all(renewed.get(key) == state.get(key)
                    for key in ("resource", "state", "mine", "owner_fp", "owner_session", "acquisition", "since_millis", "ttl_secs")),
                    "renewal changes reservation ownership/acquisition")
            expiry = integer(renewed.get("expires_millis"), high=2**63 - 1)
            renewed_at = expiry - integer(renewed.get("ttl_secs"), low=1) * 1000
            require(state["since_millis"] <= renewed_at < covered <= expiry, "gapped or unordered reservation renewals")
            covered = expiry
        require(since <= at_ns < covered * 1_000_000
                and (until_ns is None or until_ns < covered * 1_000_000), "reservation outside observation window")
        return
    require(type(receipt) is dict and receipt.get("schema") == "vox.room.op/1"
            and receipt.get("type") == "claim" and receipt.get("status") in ("posted", "already-posted")
            and receipt.get("outcome") == "applied" and receipt.get("ok") is True
            and receipt.get("resource") == "Studio-B1-golden-window"
            and receipt.get("session") == session and receipt.get("unagreed") == [],
            "not an agreed Vox Studio-B1 reservation")
    require(type(receipt.get("room")) is str and receipt["room"], "missing reservation room")
    state = receipt.get("state")
    require(type(state) is dict and state.get("resource") == "Studio-B1-golden-window"
            and state.get("state") == "held" and state.get("mine") is True
            and state.get("owner_session") == session, "reservation not held by requested session")
    require(type(state.get("acquisition")) is str and state["acquisition"]
            and receipt.get("entry_hash") == state["acquisition"], "receipt is not the winning claim")
    since = integer(state.get("since_millis"), high=2**63 - 1) * 1_000_000
    expires = integer(state.get("expires_millis"), high=2**63 - 1) * 1_000_000
    require(since <= at_ns < expires and (until_ns is None or until_ns < expires), "reservation outside observation window")


def host_command(*command):
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=30, env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL": "C"})
    return result.stdout


def collect_host():
    require(sys.platform == "darwin" and platform.machine() == "arm64", "canonical capture requires Apple arm64 macOS")
    devices = plistlib.loads(host_command("/usr/sbin/ioreg", "-a", "-rd1", "-c", "IOPlatformExpertDevice"))
    require(len(devices) == 1 and devices[0].get("IOPlatformUUID"), "missing physical host UUID")
    display = plistlib.loads(host_command("/usr/sbin/system_profiler", "SPDisplaysDataType", "-xml"))
    gpu_keys = ("_name", "sppci_vendor", "spdisplays_vendor", "spdisplays_device-id",
                "spdisplays_revision-id", "spdisplays_metal", "spdisplays_metal_family",
                "spdisplays_mtlgpufamilysupport", "spdisplays_cores", "spdisplays_vram")
    gpus = [{key: item[key] for key in gpu_keys if key in item}
            for group in display for item in group.get("_items", [])]
    require(gpus and all(any("metal" in key or "mtl" in key for key in gpu) for gpu in gpus),
            "missing actual Metal runtime identity")
    return {"host_uuid": devices[0]["IOPlatformUUID"], "machine": platform.machine(),
            "macos": host_command("/usr/bin/sw_vers").decode("utf-8").strip(),
            "kernel": platform.release(),
            "hardware": host_command("/usr/sbin/sysctl", "hw.model", "hw.memsize", "hw.physicalcpu").decode("utf-8").strip(),
            "metal_devices": gpus}


def require_quiet_host():
    rows = host_command("/bin/ps", "-axo", "pid=,comm=").decode("utf-8").splitlines()
    contenders = []
    for row in rows:
        pid, _, command = row.strip().partition(" ")
        name = Path(command.strip()).name.lower()
        if int(pid) != os.getpid() and re.search(r"^(hf2q(?:[-_].*)?|mlx[-_].*|llama[-_].*|ollama|cargo|rustc|rust-analyzer|runner\.worker|metal|metallib)$", name):
            contenders.append(row.strip())
    require(not contenders, "reserved host has competing inference/build/indexer processes: " + "; ".join(contenders))


def cleanup_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    # The leader may have exited while a descendant survived. Kill the group,
    # not just the leader, on both normal exit and failure.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=3)


def run_ignored(binary, model, corpus, output, corpus_id, route, runs, timeout, log, scratch):
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL": "C", "HOME": str(scratch / "home"),
           "TMPDIR": str(scratch / "tmp"), "HF2Q_DEEPSEEK4_GGUF": str(model),
           "HF2Q_B1_CORPUS": str(corpus), "HF2Q_B1_OUTPUT": str(output),
           "HF2Q_B1_MODE": "diagnostic" if route == "diagnostic" else "production",
           "HF2Q_B1_ROUTE": route, "HF2Q_B1_CORPUS_ID": corpus_id, "HF2Q_B1_RUNS": str(runs)}
    require(not output.exists() and output.parent.is_dir(), "invocation output must be fresh")
    command = [str(binary), TEST, "--exact", "--ignored", "--test-threads=1", "--nocapture"]
    with log.open("xb") as stream:
        process = subprocess.Popen(command, env=env, cwd=scratch, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            status = process.wait(timeout=timeout)
            require(status == 0, f"ignored capture failed ({status}); see {log}")
        except subprocess.TimeoutExpired as error:
            raise Refusal(f"ignored capture timed out; see {log}") from error
        finally:
            cleanup_process_group(process)


@contextmanager
def capture_lock(reservation):
    # This is only a local concurrency guard, never a replacement claim ledger.
    with physical(reservation).open("rb") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Refusal("another operator is using this reservation receipt") from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def observation_order(kind):
    if kind == "capture":
        return [(arm, corpus, route, 5) for arm in ("A", "B") for corpus, route in INVENTORY]
    require(kind == "invariance", "unknown window kind")
    return [(f"{rep}-{arm}", corpus, route, 1)
            for corpus, route in INVENTORY for rep in range(1, 6)
            for arm in (("A1", "A2", "B") if rep % 2 else ("B", "A2", "A1"))]


def validate_inventory(kind, observations, recovered_count=0, partial=False):
    order = observation_order(kind)
    require(type(observations) is list, "missing observation inventory")
    if partial:
        require(0 < len(observations) < len(order), "recovery requires an incomplete nonempty prefix")
        order = order[:len(observations)]
    require(len(observations) == len(order), "missing/extra route/corpus observations")
    for index, (entry, (arm, corpus_id, route, runs)) in enumerate(zip(observations, order)):
        interval = ("sealed_interval",) if index < recovered_count else ("started_unix_ns", "finished_unix_ns")
        keys(entry, ("arm", "corpus_id", "route", "runs", "binary", "report_dir", "report_sha256",
                     "log", "log_sha256", "reservation", *interval), "observation")
        binary = "candidate" if kind == "invariance" and arm.endswith("-B") else "baseline"
        require((entry["arm"], entry["corpus_id"], entry["route"], integer(entry["runs"], low=1, high=5),
                 entry["binary"], entry["report_dir"], entry["log"])
                == (arm, corpus_id, route, runs, binary, f"{arm}/{corpus_id}/{route}", f"logs/{arm}-{corpus_id}-{route}.log"),
                "wrong interleaved/full observation inventory")
    return order


def numerical_identity(envelope):
    return {**{key: envelope[key] for key in ("corpus_sha256", "host", "native_version", "native_checksum")},
            "model": {key: envelope["model"][key] for key in ("sha256", "bytes")}}


def build_numerical_identity(build):
    # Source and executable digest intentionally change only for invariance.
    # Compiler options and the actual runtime metallib bytes may not.
    return {**{key: build[key] for key in ("native_version", "native_checksum", "build")},
            "metallib_sha256": sorted(item["sha256"] for item in build["metallibs"])}


def validate_window(root):
    root = physical(root, directory=True)
    manifest = load_json(root / "manifest.json")
    recovered = manifest.get("schema") == RECOVERY_SCHEMA
    keys(manifest, ("schema", "kind", "envelope", "observations", "result", *(("recovery",) if recovered else ())), "window manifest")
    require(manifest["schema"] in (WINDOW_SCHEMA, RECOVERY_SCHEMA), "wrong window schema")
    if recovered:
        keys(manifest["recovery"], ("receipt", "count", "controller"), "recovery association")
        keys(manifest["recovery"]["controller"], ("script_sha256", "recovery_sha256"), "recovery controller identity")
        for sha in manifest["recovery"]["controller"].values():
            digest(sha)
    recovered_count = integer(manifest["recovery"]["count"], low=1, high=63) if recovered else 0
    kind = manifest["kind"]
    require(not recovered or kind == "capture", "invariance cannot reuse old measurements")
    order = validate_inventory(kind, manifest["observations"], recovered_count)
    envelope = manifest["envelope"]
    keys(envelope, ("host", "native_version", "native_checksum", "model", "corpus_sha256",
                    "binaries", "reservation_session", "receipts", "started_unix_ns", "finished_unix_ns"), "envelope")
    native = (envelope["native_version"], envelope["native_checksum"])
    require(native in (CURRENT_NATIVE, B1_NATIVE), "wrong window native")
    host = envelope["host"]
    keys(host, ("host_uuid", "machine", "macos", "kernel", "hardware", "metal_devices"), "host identity")
    require(host["machine"] == "arm64" and type(host["metal_devices"]) is list and host["metal_devices"], "incomplete host identity")
    for key in ("host_uuid", "macos", "kernel", "hardware"):
        require(text(host[key]).strip(), "missing actual host identity")
    start = integer(envelope["started_unix_ns"], high=2**63 - 1)
    end = integer(envelope["finished_unix_ns"], high=2**63 - 1)
    require(0 < start < end, "invalid capture window")
    corpus_raw = relative(root, "corpus.json").read_bytes()
    corpus_sha = hashlib.sha256(corpus_raw).hexdigest()
    require(digest(envelope["corpus_sha256"]) == corpus_sha, "changed retained corpus bytes")
    corpus = validate_corpus(decode_json(corpus_raw))
    model = envelope["model"]
    keys(model, ("sha256", "bytes", "file_identity", "proof"), "model identity")
    require(model["sha256"] == MODEL_SHA and type(model["bytes"]) is int and model["bytes"] == MODEL_BYTES,
            "wrong window model")
    validate_file_identity(model["file_identity"])
    require(model["file_identity"]["size"] == MODEL_BYTES, "wrong model file identity size")
    require(type(model["proof"]) is dict and model["proof"].get("method") in ("full-hash", "stat-bound-receipt"), "missing model verification")
    binaries = envelope["binaries"]
    keys(binaries, ("baseline",) if kind == "capture" else ("baseline", "candidate"), "binary inventory")
    for binary in binaries.values():
        keys(binary, ("sha256", "file_identity", "build", "dynamic_dependencies"), "binary identity")
        validate_file_identity(binary["file_identity"])
        validate_build(binary["build"], digest(binary["sha256"]), binary["build"].get("source"), native=native)
        require(text(binary["dynamic_dependencies"]).strip(), "missing runtime dependency identities")
    if kind == "invariance":
        require(build_numerical_identity(binaries["baseline"]["build"])
                == build_numerical_identity(binaries["candidate"]["build"]), "invariance changed dependency/build numerical identity")
        # otool's heading contains the executable path; dependencies themselves must agree.
        require(binaries["baseline"]["dynamic_dependencies"].splitlines()[1:]
                == binaries["candidate"]["dynamic_dependencies"].splitlines()[1:], "invariance changed runtime dependencies")
    require(type(envelope["receipts"]) is dict, "missing retained receipt inventory")
    receipts = {}
    expected_files = {"manifest.json", "corpus.json"}
    for name, sha in envelope["receipts"].items():
        path = relative(root, name)
        require(name.startswith("receipts/") and sha_file(path) == digest(sha), "changed retained receipt")
        receipts[name] = load_json(path)
        expected_files.add(name)
    for name, binary in binaries.items():
        require(receipts.get(f"receipts/{name}-build.json") == binary["build"], "build proof not retained/bound")
    if model["proof"]["method"] == "stat-bound-receipt":
        retained = receipts.get("receipts/model-proof.json")
        validate_model_proof(retained, model["file_identity"])
        require(model["proof"] == {"method": "stat-bound-receipt", "receipt_sha256": envelope["receipts"]["receipts/model-proof.json"]},
                "wrong model receipt association")
        require(receipts.get("receipts/model-origin.json") == retained["origin"]["receipt"]
                and envelope["receipts"].get("receipts/model-origin.json") == retained["origin"]["receipt_sha256"],
                "original content-hash receipt not retained/bound")
    else:
        keys(model["proof"], ("method",), "full model hash proof")
    if recovered:
        import deepseek4_golden_recovery as recovery
        seal_name = manifest["recovery"]["receipt"]
        require(seal_name == recovery.SEAL_PATH and seal_name in receipts, "missing recovery seal receipt")
        seal = receipts[seal_name]
        lower, upper = recovery.validate_bounds(sys.modules[__name__], seal, envelope, recovered_count)
        require(lower == start and upper < end, "recovery interval outside window")
        recovery.validate_sealed_inventory(sys.modules[__name__], root, seal, manifest["observations"], receipts)
    observations = manifest["observations"]
    reports = []
    previous_end = start
    for index, (entry, (arm, corpus_id, route, runs)) in enumerate(zip(observations, order)):
        expected_dir = f"{arm}/{corpus_id}/{route}"
        expected_binary = "candidate" if kind == "invariance" and arm.endswith("-B") else "baseline"
        if index < recovered_count:
            observed_start, observed_end = lower, upper
            previous_end = upper
        else:
            observed_start = integer(entry["started_unix_ns"], high=2**63 - 1)
            observed_end = integer(entry["finished_unix_ns"], high=2**63 - 1)
            require(previous_end <= observed_start < observed_end <= end, "unordered/out-of-window observation")
            previous_end = observed_end
        reservation = entry["reservation"]
        require(reservation in receipts, "observation lacks retained reservation receipt")
        validate_reservation(receipts[reservation], envelope["reservation_session"], observed_start, observed_end)
        report_path = relative(root, f"{expected_dir}/report.json")
        require(sha_file(report_path) == digest(entry["report_sha256"]), "changed invocation report receipt")
        require(sha_file(relative(root, entry["log"])) == digest(entry["log_sha256"]), "changed process log receipt")
        report = validate_report(root / expected_dir, corpus[corpus_id], corpus_sha, corpus_id, route, runs,
                                 {item["sha256"] for item in binaries[expected_binary]["build"]["metallibs"]},
                                 native_version=envelope["native_version"])
        reports.append(report)
        expected_files.add(entry["log"])
        expected_files.add(f"{expected_dir}/report.json")
        for index, run in enumerate(report["runs"]):
            expected_files.update(f"{expected_dir}/run-{index}/{item['path']}" for item in run["payload"]["files"])
    used_receipts = {f"receipts/{name}-build.json" for name in binaries}
    used_receipts.update(entry["reservation"] for entry in observations)
    if recovered:
        used_receipts.add(seal_name)
    if model["proof"]["method"] == "stat-bound-receipt":
        used_receipts.update(("receipts/model-proof.json", "receipts/model-origin.json"))
    require(set(receipts) == used_receipts, "extra/unassociated input receipts")
    require(all_files(root) == expected_files, "missing/extra capture-window outputs")
    computed = compare_observations(root, manifest, reports)
    require(manifest["result"] == computed, "window verdict/calculations do not replay")
    return manifest, reports


def compare_observations(root, manifest, reports):
    entries = manifest["observations"]
    first = {}
    timings = {}
    for entry, report in zip(entries, reports):
        key = (entry["corpus_id"], entry["route"])
        if key in first:
            old_entry, old_report = first[key]
            require(report["resolved_routes"] == old_report["resolved_routes"], "resolved numerical route changed")
            compare_runs(root / old_entry["report_dir"] / "run-0", old_report["runs"][0],
                         root / entry["report_dir"] / "run-0", report["runs"][0])
        else:
            first[key] = entry, report
        phases = timings.setdefault(key, {})
        for phase in report["runs"][0]["timings_ms"]:
            phases.setdefault(phase, {}).setdefault(entry["arm"].split("-")[-1], []).extend(
                run["timings_ms"][phase] for run in report["runs"])
    if manifest["kind"] == "capture":
        return {"raw_files": "required-and-verified", "same_binary_payloads": True,
                "medians_ms": {f"{corpus}/{route}": {phase: {arm: statistics.median(values) for arm, values in arms.items()}
                                                        for phase, arms in phases.items()}
                               for (corpus, route), phases in timings.items()}}
    calculations = {f"{corpus}/{route}": {phase: timing_gate(arms["A1"], arms["A2"], arms["B"])
                                         for phase, arms in phases.items()}
                    for (corpus, route), phases in timings.items()}
    return {"raw_files": "required-and-verified", "all_observation_payloads": True,
            "phases": calculations, "passed": all(item["passed"] for phases in calculations.values() for item in phases.values())}


def require_same_binary(left, right):
    require(numerical_identity(left) == numerical_identity(right), "same-binary numerical/host/model inputs changed")
    require(set(left["binaries"]) == set(right["binaries"]), "same-binary inventory changed")
    for name in left["binaries"]:
        x, y = left["binaries"][name], right["binaries"][name]
        require(x["sha256"] == y["sha256"] and x["build"]["source"] == y["build"]["source"]
                and build_numerical_identity(x["build"]) == build_numerical_identity(y["build"])
                and x["dynamic_dependencies"].splitlines()[1:] == y["dynamic_dependencies"].splitlines()[1:],
                "same-binary executable/build identity mismatch")


def compare_windows(a, b):
    left, left_reports = validate_window(a)
    right, right_reports = validate_window(b)
    require(left["kind"] == right["kind"], "different window modes")
    require_same_binary(left["envelope"], right["envelope"])
    for old, new, old_report, new_report in zip(left["observations"], right["observations"], left_reports, right_reports):
        require(old_report["resolved_routes"] == new_report["resolved_routes"], "different resolved production defaults")
        for index, (old_run, new_run) in enumerate(zip(old_report["runs"], new_report["runs"])):
            compare_runs(Path(a) / old["report_dir"] / f"run-{index}", old_run,
                         Path(b) / new["report_dir"] / f"run-{index}", new_run)
    return {"compared": len(left_reports), "raw_files": "required-and-verified", "equal": True}


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def frozen_build_identity(build):
    public_build = dict(build["build"])
    public_build["metal"] = "\n".join(line for line in public_build["metal"].splitlines()
                                      if not line.startswith("InstalledDir:"))
    numerical = build_numerical_identity(build)
    numerical["build"] = public_build
    return public_build, canonical_digest(numerical)


def frozen_window(root):
    """Export small evidence, only after replaying the complete retained bytes."""
    manifest, reports = validate_window(root)
    require(manifest["kind"] == "capture", "freeze requires a complete same-binary capture")
    envelope = manifest["envelope"]
    binary = envelope["binaries"]["baseline"]
    build = binary["build"]
    host = envelope["host"]
    public_build, build_digest = frozen_build_identity(build)
    identity = {
        "source": build["source"], "binary_sha256": binary["sha256"],
        "model_sha256": envelope["model"]["sha256"], "model_bytes": envelope["model"]["bytes"],
        "corpus_sha256": envelope["corpus_sha256"], "native_version": envelope["native_version"],
        "native_checksum": envelope["native_checksum"], "build": public_build,
        "metallib_sha256": sorted(item["sha256"] for item in build["metallibs"]),
        "build_identity_sha256": build_digest,
        "host": {key: host[key] for key in ("machine", "macos", "kernel", "hardware", "metal_devices")},
        "host_identity_sha256": canonical_digest(host),
    }
    entries = []
    for observation, report in zip(manifest["observations"], reports):
        if observation["arm"] != "A":
            continue
        corpus, route = observation["corpus_id"], observation["route"]
        entries.append({
            "corpus_id": corpus, "route": route, "mode": report["mode"],
            "resolved_routes": report["resolved_routes"], "payload": report["runs"][0]["payload"],
            "medians_ms": manifest["result"]["medians_ms"][f"{corpus}/{route}"],
        })
    return {"schema": GOLDEN_SCHEMA, "identity": identity, "entries": entries,
            "capture_manifest_sha256": sha_file(Path(root) / "manifest.json"),
            "scope": "Frozen numerical drift detector; not same-window performance acceptance."}


def frozen_signature(snapshot):
    keys(snapshot, ("schema", "identity", "entries", "capture_manifest_sha256", "scope"), "frozen golden")
    require(snapshot["schema"] == GOLDEN_SCHEMA, "unknown frozen golden schema")
    digest(snapshot["capture_manifest_sha256"])
    require(snapshot["scope"] == "Frozen numerical drift detector; not same-window performance acceptance.",
            "wrong frozen golden acceptance scope")
    identity = snapshot["identity"]
    keys(identity, ("source", "binary_sha256", "model_sha256", "model_bytes", "corpus_sha256",
                    "native_version", "native_checksum", "build", "metallib_sha256",
                    "build_identity_sha256", "host", "host_identity_sha256"), "frozen identity")
    require(type(identity["source"]) is str and re.fullmatch("[0-9a-f]{40}", identity["source"]),
            "invalid frozen source")
    for key in ("binary_sha256", "model_sha256", "corpus_sha256", "native_checksum",
                "build_identity_sha256", "host_identity_sha256"):
        digest(identity[key])
    require(identity["model_sha256"] == MODEL_SHA and type(identity["model_bytes"]) is int
            and identity["model_bytes"] == MODEL_BYTES, "wrong frozen model")
    require(type(identity["metallib_sha256"]) is list and identity["metallib_sha256"],
            "missing frozen metallib")
    for value in identity["metallib_sha256"]:
        digest(value)
    require(type(snapshot["entries"]) is list and len(snapshot["entries"]) == len(INVENTORY),
            "missing/extra frozen route/corpus")
    entries = []
    for item, (corpus, route) in zip(snapshot["entries"], INVENTORY):
        keys(item, ("corpus_id", "route", "mode", "resolved_routes", "payload", "medians_ms"), "frozen endpoint")
        require(item["corpus_id"] == corpus and item["route"] == route
                and item["mode"] == ("diagnostic" if route == "diagnostic" else "production"),
                "wrong frozen route/corpus order or mode")
        require(type(item["resolved_routes"]) is dict and type(item["payload"]) is dict,
                "invalid frozen numerical endpoint")
        phases = ("prefill", "decode", "mixed_decode", "mixed_prefill") if route == "mixed" else ("prefill", "decode")
        keys(item["medians_ms"], phases, "frozen medians")
        for arms in item["medians_ms"].values():
            keys(arms, ("A", "B"), "frozen median arms")
            for value in arms.values():
                positive(value)
        entries.append({key: item[key] for key in ("corpus_id", "route", "mode", "resolved_routes", "payload")})
    # Source and executable change during development; numerical/host identity
    # and every endpoint must not. Timings require the separate live A/A/B gate.
    return {key: value for key, value in identity.items() if key not in ("source", "binary_sha256")}, entries


def compare_frozen(expected, actual):
    old_identity, old_entries = frozen_signature(expected)
    new_identity, new_entries = frozen_signature(actual)
    require(old_identity == new_identity, "frozen numerical/OS/Metal/host identity changed; recapture the pre-change binary")
    require(old_entries == new_entries, "frozen logits/transcript/anchor/diagnostic or route drift")
    return {"checked_routes": len(INVENTORY), "payload_equal": True,
            "scope": "Frozen numerical drift only; paired same-window performance remains required."}


def freeze_window(root, output):
    output = physical(Path(output).absolute().parent, directory=True) / Path(output).name
    require(not output.exists() and not output.is_symlink(), "frozen output already exists")
    root = physical(root, directory=True)
    require(not output.is_relative_to(root), "frozen output must be outside the capture tree")
    snapshot = frozen_window(root)
    # Exclusive creation prevents replacing an already-reviewed golden.
    write_json(output, snapshot)
    return {"output": str(output), "sha256": sha_file(output), "routes": len(INVENTORY),
            "raw_files": "required-and-verified"}


def check_golden(root, golden):
    return compare_frozen(load_json(golden), frozen_window(root))


def validate_model_proof(proof, identity):
    keys(proof, ("schema", "sha256", "bytes", "file_identity", "origin"), "model proof")
    require(proof["schema"] == MODEL_PROOF_SCHEMA and proof["sha256"] == MODEL_SHA
            and type(proof["bytes"]) is int and proof["bytes"] == MODEL_BYTES
            and proof["file_identity"] == identity, "model proof does not bind exact current stat metadata")
    validate_file_identity(proof["file_identity"])
    origin = proof["origin"]
    keys(origin, ("receipt_path", "receipt_sha256", "receipt", "canonical_run",
                  "canonical_manifest_sha256", "admission"), "model proof origin")
    require(Path(text(origin["receipt_path"])).is_absolute(), "missing original model receipt path")
    digest(origin["receipt_sha256"])
    digest(origin["canonical_manifest_sha256"])
    integer(origin["canonical_run"], low=1, high=2**63 - 1)
    require(text(origin["admission"]).strip(), "missing model receipt admission")
    receipt = origin["receipt"]
    keys(receipt, ("schema_version", "path", "sha256", "file_snapshot",
                   "content_hash_verified", "run_verification"), "original model receipt")
    require(type(receipt["schema_version"]) is int and receipt["schema_version"] == 1
            and receipt["path"] == identity["path"] and receipt["sha256"] == MODEL_SHA
            and receipt["content_hash_verified"] is True and text(receipt["run_verification"]).strip(),
            "original receipt is not canonical content-hash proof")
    snapshot = ":".join(str(value) for value in (
        identity["device"], identity["inode"], identity["size"],
        identity["mtime_ns"] // 1_000_000_000, identity["ctime_ns"] // 1_000_000_000))
    require(receipt["file_snapshot"] == snapshot, "original model receipt stat identity changed")


def retain_input(root, name, source, envelope):
    raw = physical(source).read_bytes()
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(raw)
    envelope["receipts"][name] = hashlib.sha256(raw).hexdigest()
    return decode_json(raw)


def admit_binary(binary, source, build_path, root, name, envelope):
    binary = physical(binary)
    require(os.access(binary, os.X_OK), "prebuilt test binary is not executable")
    identity = file_identity(binary)
    sha = sha_file(binary)
    proof = retain_input(root, f"receipts/{name}-build.json", build_path, envelope)
    validate_build(proof, sha, source)
    for item in proof["metallibs"]:
        require(sha_file(item["path"]) == item["sha256"], "actual metallib differs from build proof")
    require(file_identity(binary) == identity, "binary changed during admission")
    return {"sha256": sha, "file_identity": identity, "build": proof,
            "dynamic_dependencies": host_command("/usr/bin/otool", "-L", str(binary)).decode("utf-8")}


def admit_model(args, root, envelope):
    model = physical(args.model)
    identity = file_identity(model)
    require(identity["size"] == MODEL_BYTES, "wrong canonical model byte count")
    if args.model_proof:
        proof = retain_input(root, "receipts/model-proof.json", args.model_proof, envelope)
        validate_model_proof(proof, identity)
        require(sha_file(proof["origin"]["receipt_path"]) == proof["origin"]["receipt_sha256"], "original model receipt bytes changed")
        original = retain_input(root, "receipts/model-origin.json", proof["origin"]["receipt_path"], envelope)
        require(original == proof["origin"]["receipt"], "original model receipt contents not bound")
        method = {"method": "stat-bound-receipt", "receipt_sha256": envelope["receipts"]["receipts/model-proof.json"]}
    else:
        require(sha_file(model) == MODEL_SHA, "wrong canonical model SHA-256")
        method = {"method": "full-hash"}
    require(file_identity(model) == identity, "model changed during identity verification")
    return {"sha256": MODEL_SHA, "bytes": MODEL_BYTES, "file_identity": identity, "proof": method}


def retain_reservation(args, root, envelope):
    raw = physical(args.reservation).read_bytes()
    receipt = decode_json(raw)
    now = time.time_ns()
    validate_reservation(receipt, args.reservation_session, now, now + int(args.timeout * 1_000_000_000))
    sha = hashlib.sha256(raw).hexdigest()
    name = f"receipts/reservation-{sha}.json"
    if name not in envelope["receipts"]:
        with (root / name).open("xb") as stream:
            stream.write(raw)
        envelope["receipts"][name] = sha
    return name


def run_window(args):
    require(type(args.timeout) is float and math.isfinite(args.timeout) and args.timeout > 0, "timeout must be positive finite seconds")
    require(text(args.reservation_session).strip(), "reservation session required")
    parent = physical(Path(args.output).absolute().parent, directory=True)
    root = parent / Path(args.output).name
    require(not root.exists() and not root.is_symlink(), "capture output must not exist")
    corpus_path = physical(args.corpus)
    corpus_raw = corpus_path.read_bytes()
    corpus = validate_corpus(decode_json(corpus_raw))
    corpus_sha = hashlib.sha256(corpus_raw).hexdigest()
    # Check the authentic claim before creating a capture tree or hashing a model.
    validate_reservation(load_json(args.reservation), args.reservation_session, time.time_ns())
    host = collect_host()
    require_quiet_host()
    root.mkdir()
    (root / "receipts").mkdir()
    (root / "logs").mkdir()
    scratch = root / ".scratch"
    (scratch / "home").mkdir(parents=True)
    (scratch / "tmp").mkdir()
    with (root / "corpus.json").open("xb") as stream:
        stream.write(corpus_raw)
    envelope = {"host": host, "native_version": NATIVE_VERSION, "native_checksum": NATIVE_CHECKSUM,
                "corpus_sha256": corpus_sha, "binaries": {}, "receipts": {},
                "reservation_session": args.reservation_session, "started_unix_ns": time.time_ns()}
    kind = args.command
    manifest = {"schema": WINDOW_SCHEMA, "kind": kind, "envelope": envelope, "observations": [], "result": None}
    envelope["model"] = admit_model(args, root, envelope)
    if kind == "capture":
        envelope["binaries"]["baseline"] = admit_binary(args.binary, args.source, args.build_proof, root, "baseline", envelope)
    else:
        for name in ("baseline", "candidate"):
            envelope["binaries"][name] = admit_binary(getattr(args, f"{name}_binary"), getattr(args, f"{name}_source"),
                                                      getattr(args, f"{name}_build_proof"), root, name, envelope)
        require(build_numerical_identity(envelope["binaries"]["baseline"]["build"])
                == build_numerical_identity(envelope["binaries"]["candidate"]["build"]), "candidate changes build/dependency numerical identities")
        require(envelope["binaries"]["baseline"]["dynamic_dependencies"].splitlines()[1:]
                == envelope["binaries"]["candidate"]["dynamic_dependencies"].splitlines()[1:], "candidate changes dynamic dependencies")
    import deepseek4_golden_recovery as recovery
    reports = []
    if getattr(args, "recover_seal", None):
        require(kind == "capture", "invariance cannot reuse old measurements")
        seal, _ = recovery.recover_prefix(sys.modules[__name__], args, root, envelope)
        manifest["schema"] = RECOVERY_SCHEMA
        manifest["recovery"] = {"receipt": recovery.SEAL_PATH, "count": len(seal["observations"]),
                                "controller": {"script_sha256": sha_file(Path(__file__)),
                                               "recovery_sha256": sha_file(Path(recovery.__file__))}}
        for entry in seal["observations"]:
            reports.append(validate_report(root / entry["report_dir"], corpus[entry["corpus_id"]], corpus_sha,
                                           entry["corpus_id"], entry["route"], entry["runs"],
                                           {item["sha256"] for item in envelope["binaries"]["baseline"]["build"]["metallibs"]}))
            manifest["observations"].append(entry)
            compare_observations_partial(manifest, reports)
    recovery.checkpoint(sys.modules[__name__], root, manifest)
    model = physical(args.model)
    for arm, corpus_id, route, runs in observation_order(kind)[len(reports):]:
        reservation = retain_reservation(args, root, envelope)
        require_quiet_host()
        require(file_identity(model) == envelope["model"]["file_identity"], "canonical model changed during window")
        binary_name = "candidate" if kind == "invariance" and arm.endswith("-B") else "baseline"
        identity = envelope["binaries"][binary_name]
        binary = physical(identity["file_identity"]["path"])
        require(file_identity(binary) == identity["file_identity"], "prebuilt binary changed during window")
        report_dir = f"{arm}/{corpus_id}/{route}"
        output = root / report_dir
        output.parent.mkdir(parents=True, exist_ok=True)
        log_name = f"logs/{arm}-{corpus_id}-{route}.log"
        started = time.time_ns()
        run_ignored(binary, model, root / "corpus.json", output, corpus_id, route, runs,
                    args.timeout, root / log_name, scratch)
        finished = time.time_ns()
        validate_reservation(load_json(root / reservation), args.reservation_session, started, finished)
        report = validate_report(output, corpus[corpus_id], corpus_sha, corpus_id, route, runs,
                                 {item["sha256"] for item in identity["build"]["metallibs"]})
        reports.append(report)
        entry = {"arm": arm, "corpus_id": corpus_id, "route": route, "runs": runs, "binary": binary_name,
                 "report_dir": report_dir, "report_sha256": sha_file(output / "report.json"),
                 "log": log_name, "log_sha256": sha_file(root / log_name), "started_unix_ns": started,
                 "finished_unix_ns": finished, "reservation": reservation}
        manifest["observations"].append(entry)
        # Refuse nondeterminism immediately, rather than spend the remaining
        # reserved window collecting a known-bad corpus.
        compare_observations_partial(manifest, reports)
        recovery.checkpoint(sys.modules[__name__], root, manifest)
    for identity in envelope["binaries"].values():
        require(file_identity(identity["file_identity"]["path"]) == identity["file_identity"]
                and sha_file(identity["file_identity"]["path"]) == identity["sha256"], "binary mutated in capture window")
        for item in identity["build"]["metallibs"]:
            require(sha_file(item["path"]) == item["sha256"], "metallib changed in capture window")
    require(file_identity(model) == envelope["model"]["file_identity"], "model changed in capture window")
    # No scratch artifact is part of the deterministic/raw capture inventory.
    import shutil
    shutil.rmtree(scratch)
    envelope["finished_unix_ns"] = time.time_ns()
    manifest["result"] = compare_observations(root, manifest, reports)
    write_json(root / "manifest.json", manifest)
    (root / "checkpoint.json").unlink()
    expected_files = {"manifest.json", "corpus.json", *envelope["receipts"]}
    expected_files.update(entry["log"] for entry in manifest["observations"])
    for entry, report in zip(manifest["observations"], reports):
        expected_files.add(f"{entry['report_dir']}/report.json")
        for index, run in enumerate(report["runs"]):
            expected_files.update(f"{entry['report_dir']}/run-{index}/{item['path']}" for item in run["payload"]["files"])
    require(all_files(root) == expected_files, "extra capture window outputs")
    require(kind != "invariance" or manifest["result"]["passed"], f"candidate timing invariance failed; retained {root / 'manifest.json'}")
    return {"output": str(root), "observations": len(reports), "result": manifest["result"]}


def compare_observations_partial(manifest, reports):
    entry = manifest["observations"][-1]
    current = reports[-1]
    for previous, report in zip(manifest["observations"][:-1], reports[:-1]):
        if (previous["corpus_id"], previous["route"]) == (entry["corpus_id"], entry["route"]):
            require(report["resolved_routes"] == current["resolved_routes"], "resolved defaults changed in window")
            require(report["runs"][0]["payload"] == current["runs"][0]["payload"], "nondeterministic model payload")
            break


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    comparison = sub.add_parser("compare", help="rehash/validate every retained raw file in two complete windows")
    comparison.add_argument("a", type=Path)
    comparison.add_argument("b", type=Path)
    freeze = sub.add_parser("freeze", help="export compact goldens after replaying a complete raw capture")
    freeze.add_argument("capture", type=Path)
    freeze.add_argument("output", type=Path)
    check = sub.add_parser("check-golden", help="check complete raw capture against the frozen numerical drift detector")
    check.add_argument("capture", type=Path)
    check.add_argument("golden", type=Path)
    seal = sub.add_parser("seal-partial", help="seal successful original invocations using a retained live-controller witness")
    seal.add_argument("partial", type=Path)
    seal.add_argument("witness", type=Path)
    seal.add_argument("output", type=Path)
    for command in ("capture", "invariance"):
        child = sub.add_parser(command, help="two complete same-binary sweeps" if command == "capture" else "five interleaved A1/A2/B single-observation blocks per corpus/route")
        for argument in ("model", "corpus", "output", "reservation"):
            child.add_argument(f"--{argument}", type=Path, required=True)
        child.add_argument("--reservation-session", required=True, help="actual Vox claim owner_session")
        child.add_argument("--model-proof", type=Path, help=f"{MODEL_PROOF_SCHEMA}: sha256,bytes,file_identity,origin(receipt_path,receipt_sha256,receipt,canonical_run,canonical_manifest_sha256,admission)")
        child.add_argument("--timeout", type=float, required=True, help="per-invocation timeout seconds, including load/warmup/all measured runs")
        if command == "capture":
            child.add_argument("--recover-seal", type=Path, help="explicit sealed prefix; execute every missing A/B case")
        prefixes = ("",) if command == "capture" else ("baseline-", "candidate-")
        for prefix in prefixes:
            child.add_argument(f"--{prefix}binary", type=Path, required=True)
            child.add_argument(f"--{prefix}source", required=True, help="exact 40-hex source commit bound by build proof")
            child.add_argument(f"--{prefix}build-proof", type=Path, required=True,
                               help=f"{BUILD_SCHEMA}: binary_sha256,source,native_version,native_checksum,build(profile,target,features,rustc,cargo,metal),metallibs(path,sha256)")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "compare":
            value = compare_windows(args.a, args.b)
        elif args.command == "seal-partial":
            import deepseek4_golden_recovery as recovery
            value = recovery.seal_partial(sys.modules[__name__], args)
        elif args.command == "freeze":
            value = freeze_window(args.capture, args.output)
        elif args.command == "check-golden":
            value = check_golden(args.capture, args.golden)
        else:
            require(not getattr(args, "recover_seal", None) or args.model_proof is not None,
                    "sealed recovery requires the original --model-proof receipt")
            def interrupted(signum, frame):
                raise KeyboardInterrupt
            previous = signal.signal(signal.SIGTERM, interrupted)
            try:
                with capture_lock(args.reservation):
                    value = run_window(args)
            finally:
                signal.signal(signal.SIGTERM, previous)
        print(json.dumps(value, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError, UnicodeError,
            struct.error, subprocess.SubprocessError, OverflowError) as error:
        print(f"deepseek4 golden refused: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("deepseek4 golden interrupted; child process group cleaned up", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
