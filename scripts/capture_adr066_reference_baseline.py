#!/usr/bin/env python3
"""Developer-only B6 reference observations; NEVER a threshold freeze/acceptance.

Usage has four deliberately separate phases: sources, plan, run, validate.
Only `run --reserved-host` launches the installed official reference. The parent
owns that host window. `plan` makes all budgets/matrix explicit without a load.
No production import, converter, candidate result or threshold is consumed.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request

from adr066_reference_wire import HTTPStatusError, digest, encode, exchange, replay, usage_counts
from capture_adr066_reference_runtime import LEVERS, listening, now
from verify_adr066_reference_lock import DEFAULT_LOCK, file_identity, require
from verify_adr066_release_binary import BINARY_SHA256, BINARY_SIZE, hash_stream

ROOT = Path(__file__).resolve().parents[1]
TAG_COMMIT = "c05df81c58d671a718e067b63ebba7e2d2f86f6d"
COMPARISON_COMMIT = "1932fe6be7bd002c77173ef3dd3729f78ae0acbe"
CONTEXT = 1048576
# Git-blob identities from the exact installed-release tag's recursive Git tree.
# These bind the inspected API, template and counter meanings, not a build attestation.
SOURCE_BLOBS = {
    "src/fixtures/dsv41_chat_template.jinja": "12f15c3aa6e6c44dace51afde17dd1e5323b0f47",
    "src/host/api/chat_completions.zig": "19541ad7eb2a38a22ad936a715d30f10da93ded4",
    "src/host/api/chat_stream.zig": "894906e6c63b5f1ce19633de9021fe3f9972159a",
    "src/host/api/format.zig": "46e4a31f5e3d60636d455ddec57f92b1b444379c",
    "src/host/api/props.zig": "212e85aad50efe2163c076067b2119932e04985e",
    "src/host/api/request_text.zig": "b7a7b7d984cb855fce238d8fb17a2496092f710c",
    "src/host/api/sampling.zig": "c886c19943c507c36f0556414a2a2c66479be552",
    "src/host/api/tokenize.zig": "7af0268f562454e17212122ff7851d0e25146fd4",
    "src/host/chat/render.zig": "ff36d03fd375a39fcef79dc5a144ac38a7e5a106",
    "src/host/chat/template_load.zig": "66c26c02f6473aa46df8c170284c74e878a1d847",
    "src/host/http/router.zig": "39b44f922281dd1e6068be600560eda32de0d0aa",
    "src/host/http/sse.zig": "3b898189dd4f1b3364ff1ee8cc24a4a73120aeb9",
    "src/host/http/respond.zig": "cf856d0badfecaeeac5b4b10336ee71e348f6a97",
    "src/engines/mlx/slot.zig": "3c3d8aa2f7b89c41d62096a03ed38dc8240de590",
    "src/engines/mlx/finish.zig": "d0be00df4a5593a8a157e244919f4635077a0668",
    "src/engines/mlx/prefill.zig": "270342a137065ea0b1d75fba9321071cfc92c1df",
    "src/engines/mlx/decode.zig": "c5d40856822c4df5cdb8da202e2a59d47e400151",
    "src/plugins/deepseek_v41/plugin.zig": "55c61287503de17af5e1110c91749245cc198d1e",
    "src/plugins/deepseek_v41/numerics.zig": "5b59fc4a0c2d3b49eaa18b724be1c141a084614c",
    "src/plugins/deepseek_v41/deepseek_v41.zig": "85479563d5edc0158583c95b936980b3beec9db2",
    "src/host/api/models.zig": "78ec171f4fa3e0bab59aa2888b32858b4cde0fbe",
    "src/host/api/completions.zig": "09aa899b8be18e4b75520ee6cfdb76c51e892eb2",
    "src/host/registry/model_settings.zig": "bb0c947f3586734dd1c697277a92bf9a807201f7",
    "src/host/chat/reasoning/think_tags.zig": "94fd35eaeb6e47c6f2a6de8ca23afeeb3509f4e8",
    "src/sdk/tokenizer/tokenizer.zig": "704eb1e208454cae98fc4047688d4316e234d69d",
    "src/host/http/server.zig": "ed90fed91c0906195b9624c53e942e07f75a038d",
    "src/engines/mlx/generate.zig": "d382e1153cfae76b40c3162f166a0b21626e3847",
    "src/engines/mlx/generate/prefill_chunk.zig": "c52681b71750124ccab4f2abdcccd859b17ecb50",
    "src/engines/mlx/spec/stats_log.zig": "c6860f0470a84dda0bf9b439fca3ac8f09df5aab",
}
ARMS = {"automatic": {}, "dspark": {"enable_mtp": True},
        "spec-off": {"enable_mtp": False, "enable_pld": False, "enable_drafter": False}}
SAMPLING = {"temperature": 0, "seed": 0, "top_p": 1, "top_k": 0,
            "min_p": 0, "repeat_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0}
# Adopt the recorded B2 properties without changing CLI explicitness: notably
# --prefill-chunk's presence changes the automatic chunk policy even at 8192.
SERVER_PROFILE = {
    "version": "26.12.2", "engine": "mlx", "kv_quant": "off", "kv_attn_mode": "auto",
    "decode_attn_quant": False, "prefill_chunk": 8192, "max_concurrent": 4,
    "prefill_decode_share": .25, "drafter": "none",
    "prefix_cache": {"ram_enabled": True, "mem_bytes": 2147483648, "disk_bytes": 0},
    "pld": {"default_on": True, "draft_len": 5, "key_len": 3},
    "mtp": {"loaded": True, "default_on": True, "acceptance": "exact", "acceptance_param": None,
            "greedy_tail": False, "depth": 6, "adaptive": True, "max_ctx": 0},
}
BOS_USER = "<｜begin▁of▁sentence｜><｜User｜>"
TAIL = "<｜Assistant｜></think>"
REQUIRED = {
    "omp_coding_tools_structured_vision": "Required E6/Q3 real pinned omp six-turn fixture task, unary replay, cancellation/recovery, structured and image turns; context filler is not a task outcome.",
    "teacher_forced_logits": "Required Q2a/G7 independent real-dimension layer/logit receipts; the installed module rejects echo+prompt-logprobs (completions.zig). API top-logprobs disables speculation and is not a full-vocabulary teacher-forced oracle.",
    "dspark_transactions": "Required D3/D4 same-mode exact spec-off controls, tie/grammar/stopping and target RNG/rollback proofs; cross-engine sampled text equality is not the criterion.",
    "dspark_stage_costs_histograms": "Raw logs/metrics retained. Installed spec/stats_log.zig emits untagged DSpark attempts/accepts/stage/copy/group counts and optional acc_pos/rows_hist; these are not automatically per-client proposed totals or accepted-length histograms. Four-client attribution, delivered-cycle counts and draft/verify/commit/rollback costs require source-bound extraction/instrumentation and independent acceptance.",
    "kernel_execution": "Explicit process inputs and load logs are not per-kernel attention/flash traces or an exposed Engram descriptor/capacity dump.",
    "M1_M2_M3": "Separate M5 Max UD-IQ1_S/peer host/context/speed/quality arm; never inferred from this full-quality M5 Ultra reference.",
    "full_forward_tolerances": "B3 reverse-reduction inputs are not Metal tolerances. Preserve DSpark and vision top1 disagreements; parent plus independent acceptance owns calibration/freeze.",
    "thermal_clock_fairness": "Host snapshots and per-client makespan retained; matched clock/thermal conditions and ADR-065 fairness limits require parent-reviewed host evidence, not an automatic pass.",
}


def put_json(path, value):
    with Path(path).open("xb") as output:
        output.write(encode(value) + b"\n")


def source_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def sources(directory):
    directory.mkdir()
    for name, expected in SOURCE_BLOBS.items():
        url = f"https://raw.githubusercontent.com/ddalcu/mlx-serve/{TAG_COMMIT}/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(4 * 1024 * 1024 + 1)
        require(source_id(data) == expected, f"pinned source differs: {name}")
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    put_json(directory / "source-receipt.json", {"tag_commit": TAG_COMMIT, "files": SOURCE_BLOBS,
                                                "verified": True, "collected_utc": now()})


def verify_sources(directory):
    for name, expected in SOURCE_BLOBS.items():
        require(source_id((directory / name).read_bytes()) == expected, f"source identity differs: {name}")
    return {"tag_commit": TAG_COMMIT, "files": SOURCE_BLOBS,
            "comparison_source_commit_distinct": COMPARISON_COMMIT,
            "boundary": "official release-tag association; NOT reproducible/signed source build attestation"}


def make_plan(args):
    corpus = args.corpus.read_text()
    require(corpus.isascii() and corpus.strip() and all(ord(c) >= 32 or c in "\n\t" for c in corpus), "corpus must be printable ASCII text for exact token-cut round trips")
    require(not any(x in corpus for x in ("<｜", "<think", "</think", "<|")), "corpus contains control markers")
    require(args.output_tokens > 0 and args.suffix_tokens > 0, "positive output/suffix budgets required")
    require(args.output_tokens + args.suffix_tokens < CONTEXT - 131072, "near-1M reserve consumes context")
    require(args.repeats >= 5 and args.warmups >= 1, "at least five observations and one warm-up per cell")
    require(all(x > 0 for x in (args.ready_timeout, args.request_timeout, args.stall_timeout, args.wire_bytes)),
            "timeouts/wire budgets must be explicit and positive")
    require(1024 <= args.port <= 65535, "private port required")
    cells = []
    for label, count in (("8K", 8192), ("128K", 131072),
                         ("near1M", CONTEXT - args.output_tokens - args.suffix_tokens)):
        require(count + args.suffix_tokens + args.output_tokens <= CONTEXT, "prompt/output overflow")
        for clients in (1, 4):
            for arm in ARMS:
                cells.append({"id": f"{label}-{clients}-{arm}", "label": label, "clients": clients, "arm": arm,
                              "cold_prompt_tokens": count, "warm_prompt_tokens": count + args.suffix_tokens})
    # Same prompts across arms; two explicit unload/load cycles clear cross-arm
    # prefix state without spawning another runtime or weakening any fast path.
    cells.sort(key=lambda cell: list(ARMS).index(cell["arm"]))
    plan = {"schema": "hf2q.adr066-reference-plan.v1", "purpose": "reference-only; no candidate/freeze",
            "context": CONTEXT, "profile": LEVERS, "sampling": SAMPLING, "thinking": False,
            "server_profile": SERVER_PROFILE,
            "output_tokens": args.output_tokens, "suffix_tokens": args.suffix_tokens,
            "repeats": args.repeats, "warmups": args.warmups, "port": args.port,
            "ready_timeout_s": args.ready_timeout, "request_timeout_s": args.request_timeout,
            "server_stall_timeout_s": args.stall_timeout, "max_response_bytes": args.wire_bytes,
            "corpus": corpus, "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest(),
            "model_loads": 3, "between_arm_unload_load_cycles": 2,
            "cells": cells, "arms": ARMS, "required_not_collected": REQUIRED,
            "cache_cold_definition": "KV-prefix cold, engine/OS warmed; distinct prompt-head sentinel every repetition/client. cached_tokens MUST be zero; cache key alone is NOT isolation.",
            "warm_suffix_definition": "Exact text suffix of same user message, not an omp conversation. Exact common-prefix token ledger recorded; not an agentic gate.",
            "preparation": "Two shared tokenizer probes, then three explicit tokenization/detokenization calls per prompt. Exact chat count is checked before any generation. No repair/retry; a cut that does not round-trip fails closed.",
            "sentinel_definition": "own sentinel in content is recorded; foreign sentinel is an isolation failure. Missing own sentinel is not demonstrated, never automatic pass.",
            "rate_definition": "server prompt-minus-cached / prefill counter; completion / decode counter; no rates inferred from client TTFT or SSE-event counts",
            "noise_proposal": "per-cell/per-client-rank median and full range of all observations after explicit warmups; retain failures/zero reuse/short outputs. No thresholds automatically adopted."}
    plan["generation_requests"] = sum(c["clients"] * 2 * (args.repeats + args.warmups) for c in cells)
    plan["max_generated_tokens"] = plan["generation_requests"] * args.output_tokens
    put_json(args.output, plan)
    print(json.dumps({k: plan[k] for k in ("cells", "generation_requests", "max_generated_tokens", "output_tokens")}, indent=2))


def validate_plan(plan):
    require(plan["schema"] == "hf2q.adr066-reference-plan.v1", "unsupported plan")
    require(plan["context"] == CONTEXT and plan["profile"] == LEVERS and plan["sampling"] == SAMPLING,
            "changed reference profile")
    require(plan["arms"] == ARMS and plan["thinking"] is False, "changed request mode")
    require(plan["server_profile"] == SERVER_PROFILE, "changed adopted B2 server profile")
    require(plan["repeats"] >= 5 and plan["warmups"] >= 1, "insufficient observations")
    require(plan["output_tokens"] > 0 and plan["suffix_tokens"] > 0, "invalid budgets")
    require(hashlib.sha256(plan["corpus"].encode()).hexdigest() == plan["corpus_sha256"], "corpus differs")
    require(plan["corpus"].isascii() and plan["corpus"].strip(), "ASCII source corpus required")
    require(all(ord(c) >= 32 or c in "\n\t" for c in plan["corpus"]), "invalid corpus character")
    require(not any(x in plan["corpus"] for x in ("<think", "</think", "<|")), "corpus contains controls")
    require(1024 <= plan["port"] <= 65535 and all(type(plan[k]) is int and plan[k] > 0 for k in
            ("ready_timeout_s", "request_timeout_s", "server_stall_timeout_s", "max_response_bytes")), "invalid runtime budgets")
    require(plan["model_loads"] == 3 and plan["between_arm_unload_load_cycles"] == 2, "model load budget differs")
    expected = {(label, clients, arm) for label in ("8K", "128K", "near1M") for clients in (1, 4) for arm in ARMS}
    require(len(plan["cells"]) == len(expected), "incomplete matrix")
    require({(c["label"], c["clients"], c["arm"]) for c in plan["cells"]} == expected, "matrix differs")
    require(len({c["id"] for c in plan["cells"]}) == len(expected), "duplicate cell identity")
    require([c["arm"] for c in plan["cells"]] == [arm for arm in ARMS for _ in range(6)], "arms must be contiguous in declared order")
    requests = sum(c["clients"] * 2 * (plan["repeats"] + plan["warmups"]) for c in plan["cells"])
    require(plan["generation_requests"] == requests and plan["max_generated_tokens"] == requests * plan["output_tokens"], "generation budget differs")
    for cell in plan["cells"]:
        expected_cold = {"8K": 8192, "128K": 131072,
                         "near1M": CONTEXT - plan["output_tokens"] - plan["suffix_tokens"]}[cell["label"]]
        require(cell["cold_prompt_tokens"] == expected_cold, "cold count differs")
        require(cell["label"] != "near1M" or expected_cold > 131072, "near1M reserve consumes context")
        require(cell["warm_prompt_tokens"] == expected_cold + plan["suffix_tokens"], "suffix count differs")
        require(cell["warm_prompt_tokens"] + plan["output_tokens"] <= CONTEXT, "context/output overflow")
        require(re.fullmatch(r"[A-Za-z0-9_-]+", cell["id"]) is not None, "unsafe cell id")


def render(content):
    # Exact deliberately small adapter: one text user turn, chat mode, no tools,
    # no kwargs/effort overrides; installed embedded template + finishRendered.
    # General omp/tool/vision formatting is NOT claimed by this adapter.
    return BOS_USER + content + TAIL


class Capture:
    def __init__(self, plan, root):
        self.plan = plan
        self.root = root
        self.sequence = 0
        self.tail = None
        self.corpus_tokens = None

    def json(self, route, body, label, *, deadline=None):
        self.sequence += 1
        result, _ = exchange(self.plan["port"], route, body,
                             self.root / f"{self.sequence:05d}-{label}", self.plan["request_timeout_s"],
                             self.plan["max_response_bytes"], deadline=deadline)
        return result

    def prepare_tokenizer(self, model):
        self.tail = self.json("/tokenize", {"model": model, "content": TAIL}, "tokenizer-tail")["tokens"]
        self.corpus_tokens = len(self.json("/tokenize", {"model": model, "content": "\n" + self.plan["corpus"]}, "tokenizer-corpus")["tokens"])
        require(self.corpus_tokens > 0 and self.tail, "empty tokenizer probes")

    def exact_content(self, prefix, target, model, label, prefix_tokens=0):
        # Three explicit, recorded calls per prompt. Oversupply is based on an
        # observed corpus token count, never a guessed bytes/token ratio.
        # Repetition can merge differently: the full count and round trip must
        # still succeed, or the run fails without a generation retry.
        needed = max(1, target - prefix_tokens + len(self.tail))
        copies = 2 * math.ceil(needed / self.corpus_tokens)
        text = prefix + ("\n" + self.plan["corpus"]) * copies
        ids = self.json("/tokenize", {"model": model, "content": render(text)}, label + "-oversize")["tokens"]
        require(len(ids) >= target and len(self.tail) < target, "corpus did not supply enough tokens; revise plan, not a hidden retry")
        cut = ids[:target - len(self.tail)]
        decoded = self.json("/detokenize", {"model": model, "tokens": cut}, label + "-cut")["content"]
        require(decoded.startswith(BOS_USER + prefix), "token cut changed required prompt prefix")
        content = decoded[len(BOS_USER):]
        exact = self.json("/tokenize", {"model": model, "content": render(content)}, label + "-verify")["tokens"]
        require(len(exact) == target and exact == cut + self.tail, "prompt cut did not round-trip exactly")
        tokenization = f"{self.sequence:05d}-{label}-verify"
        return content, exact, tokenization


def preflight(args, plan):
    require(not listening(plan["port"]), "reference port is occupied")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", plan["port"]))
    processes = subprocess.check_output(["ps", "-axo", "pid=,comm="], text=True)
    conflicts = [line for line in processes.splitlines() if Path(line.strip().split(maxsplit=1)[-1]).name
                 in {"mlx-serve", "hf2q", "llama-server", "cargo", "rustc", "zig"}]
    require(not conflicts, "contending runtime/build process exists")
    vm = subprocess.check_output(["vm_stat"], text=True)
    page_size = int(re.search(r"page size of (\d+) bytes", vm)[1])
    reclaimable = sum(int(re.search(rf"{name}:\s+(\d+)", vm)[1]) for name in
                      ("Pages free", "Pages inactive", "Pages speculative")) * page_size
    require(reclaimable > 360 * 1024**3, "less than 360 GiB free/reclaimable")
    lock_bytes = DEFAULT_LOCK.read_bytes()
    lock = json.loads(lock_bytes)
    payload = json.loads(args.payload_receipt.read_bytes())
    require(payload["verified"] and payload["lock_sha256"] == hashlib.sha256(lock_bytes).hexdigest(), "unbound payload receipt")
    require(payload["payload"]["proof"] == "fresh-local-payload-hashes", "payload metadata is not hash proof")
    require(payload["payload"]["revision"] == lock["hub"]["lossless"]["revision"], "wrong pack revision")
    require(payload["payload"]["files"].keys() == lock["hub"]["lossless"]["files"].keys(), "pack membership differs")
    root = args.model.resolve()
    for name, identity in payload["payload"]["files"].items():
        target = (root / name).resolve()
        require(target.is_relative_to(root), "pack member escapes model directory")
        require(list(file_identity(target.stat())) == identity["file_identity"], f"payload changed: {name}")
        expected = lock["hub"]["lossless"]["files"][name]
        require(identity["size"] == expected["size"], f"payload size differs: {name}")
        if "lfs_sha256" in expected:
            require(identity["sha256"] == expected["lfs_sha256"], f"payload hash differs: {name}")
        require(identity["git_blob_sha1"] == expected["git_blob_sha1"], f"payload blob identity differs: {name}")
    with args.binary.open("rb") as binary:
        require(hash_stream(binary) == (BINARY_SIZE, BINARY_SHA256), "installed binary differs")
    release = json.loads(args.release_receipt.read_bytes())
    require(release["verified"] and release["tag_commit"] == TAG_COMMIT and release["tag"] == "v26.12.2"
            and release["executable"]["sha256"] == BINARY_SHA256
            and release["proof"] == "installed-executable-equals-official-release-asset", "unbound official release")
    host = json.loads(args.host_receipt.read_bytes())
    require(host["schema"] == "hf2q.adr066.reference-host.v1" and host["device"]["device_name"] == "Apple M5 Ultra", "Q1 receipt required; M host is separate")
    current_host = {"macos_version": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
                    "macos_build": subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip(),
                    "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
                    "model": subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip(),
                    "free_reclaimable_bytes": reclaimable, "vm_stat": vm,
                    "swap": subprocess.check_output(["sysctl", "vm.swapusage"], text=True).strip()}
    require(current_host["macos_version"] == host["host"]["macos_version"]
            and current_host["macos_build"] == host["host"]["macos_build"]
            and current_host["memory_bytes"] == host["device"]["memory_size"], "host changed since Q1; parent must renew host receipt")
    return {"source": verify_sources(args.sources), "current_host": current_host,
            "lock_sha256": hashlib.sha256(lock_bytes).hexdigest(), "binary_sha256": BINARY_SHA256,
            "hf2q_source_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "collector_sha256": {p.name: digest(p) for p in
                (Path(__file__), ROOT / "scripts/adr066_reference_wire.py",
                 ROOT / "scripts/capture_adr066_reference_runtime.py",
                 ROOT / "scripts/verify_adr066_reference_lock.py", ROOT / "scripts/verify_adr066_release_binary.py")},
            "inputs": {name: digest(path) for name, path in
                       (("payload_receipt", args.payload_receipt), ("release_receipt", args.release_receipt),
                        ("host_receipt", args.host_receipt), ("plan", args.plan))}}


def launch_command(args, plan):
    return [str(args.binary.resolve()), "--model", str(args.model.resolve()), "--serve", "--host", "127.0.0.1",
            "--port", str(plan["port"]), "--max-resident-models", "1", "--max-concurrent", "4",
            "--ctx-size", str(CONTEXT), "--no-plugins", "--no-warmup-eager", "--metrics",
            "--log-level", "debug", "--log-file", "off", "--timeout", str(plan["server_stall_timeout_s"])]


def sentinel_for(cell, repeat, client):
    return f"B6_{cell['label']}_{cell['clients']}_R{repeat}_CLIENT{client}_END"


def read_body(directory):
    raw = (directory / "request.http").read_bytes()
    return json.loads(raw.split(b"\r\n\r\n", 1)[1])


def reset_model(capture, model):
    unloaded = capture.json("/v1/unload-model", {"model": model}, "arm-reset-unload")
    require(unloaded["model"]["id"] == model and unloaded["model"]["loaded"] is False
            and unloaded["model"]["state"] == "unloaded", "reference did not unload")
    models = capture.json("/v1/models", None, "arm-reset-models")
    require(not any(m.get("loaded") for m in models["data"]), "model residency survived unload")
    loaded = capture.json("/v1/load-model", {"model": model}, "arm-reset-load")
    require(loaded["model"]["id"] == model and loaded["model"]["loaded"] is True
            and loaded["model"]["state"] == "ready", "reference did not reload")
    return capture.json("/props", None, "arm-reset-props")


def stop(process, port):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
    return {"process_stopped": process is None or process.poll() is not None,
            "listener_gone": not listening(port), "returncode": None if process is None else process.returncode}


def request_body(content, model, arm, key, plan):
    return {"model": model, "messages": [{"role": "user", "content": content}],
            **SAMPLING, **ARMS[arm], "enable_thinking": False, "stream": True,
            "max_tokens": plan["output_tokens"], "stream_options": {"include_usage": True},
            "prompt_cache_key": key}


def observe(plan, output, metadata, barrier, all_sentinels):
    stream, transport = exchange(plan["port"], "/v1/chat/completions", metadata["body"], output,
                                 plan["request_timeout_s"], plan["max_response_bytes"], True, barrier)
    result = stream.finish_stream(metadata["prompt_tokens"], plan["output_tokens"], metadata["body"]["model"])
    result["ttft_semantic_ms"] = (result["first_ns"]["semantic"] - transport["started_ns"]) / 1e6
    result["client_e2e_ms"] = (transport["finished_ns"] - transport["started_ns"]) / 1e6
    result["own_sentinel_seen"] = metadata["sentinel"] in result["content"]
    result["foreign_sentinels"] = [s for s in all_sentinels if s != metadata["sentinel"] and s in result["content"]]
    result["isolation"] = "failed" if result["foreign_sentinels"] else "observed" if result["own_sentinel_seen"] else "not-demonstrated"
    result["metadata"] = {k: v for k, v in metadata.items() if k != "body"}
    result["wire_directory"] = output.name
    put_json(output / "observation.json", result)
    return result


def collect_cells(plan, capture, model, expected_settings, cells, observations, abort):
    """Shared network executor; real callers validate the full plan and runtime first."""
    capture.prepare_tokenizer(model)
    all_sentinels = sorted({sentinel_for(cell, repeat, client) for cell in plan["cells"]
                            for repeat in range(plan["warmups"] + plan["repeats"])
                            for client in range(cell["clients"])})
    last_arm = cells[0]["arm"]
    for cell in cells:
        if cell["arm"] != last_arm:
            reset_props = reset_model(capture, model)
            require(reset_props["settings"] == expected_settings
                    and reset_props["default_generation_settings"]["n_ctx"] == CONTEXT,
                    "effective reference settings changed on reload")
            last_arm = cell["arm"]
        for repeat in range(plan["warmups"] + plan["repeats"]):
            prepared = []
            sentinels = [sentinel_for(cell, repeat, client) for client in range(cell["clients"])]
            for client, sentinel in enumerate(sentinels):
                key = f"{cell['id']}-r{repeat}-c{client}"
                prefix = f"Session {sentinel}. Begin your answer with exactly {sentinel}; then summarize the following data.\n"
                cold, cold_ids, cold_probe = capture.exact_content(prefix, cell["cold_prompt_tokens"], model, key + "-cold")
                warm, warm_ids, warm_probe = capture.exact_content(cold, cell["warm_prompt_tokens"], model, key + "-warm", cell["cold_prompt_tokens"])
                common = next((i for i, (a, b) in enumerate(zip(cold_ids, warm_ids)) if a != b),
                              min(len(cold_ids), len(warm_ids)))
                prepared.append((cold, warm, common, cold_probe, warm_probe))
            manifest = []
            for phase in ("cold", "warm"):
                for client, (cold, warm, common, cold_probe, warm_probe) in enumerate(prepared):
                    key = f"{cell['label']}-{cell['clients']}-r{repeat}-c{client}"
                    manifest.append({"cell": cell["id"], "phase": phase, "repeat": repeat,
                                     "warmup": repeat < plan["warmups"], "client": client,
                                     "sentinel": sentinels[client], "common_prefix_tokens": common,
                                     "previous_prompt_tokens": cell["cold_prompt_tokens"],
                                     "prompt_tokens": cell[phase + "_prompt_tokens"],
                                     "tokenization_directory": cold_probe if phase == "cold" else warm_probe,
                                     "body": request_body(cold if phase == "cold" else warm, model, cell["arm"], key, plan)})
            # Freeze every cohort body before any generation; failures never retry.
            put_json(capture.root / f"{cell['id']}-r{repeat}-requests.json", manifest)
            for phase in ("cold", "warm"):
                props = capture.json("/props", None, cell["id"] + f"-r{repeat}-{phase}-props-before")
                require(props["settings"] == expected_settings
                        and props["default_generation_settings"]["n_ctx"] == CONTEXT,
                        "effective reference settings changed before cohort")
                capture.json("/metrics.json", None, cell["id"] + f"-r{repeat}-{phase}-metrics-before")
                cohort = [m for m in manifest if m["phase"] == phase]
                barrier = threading.Barrier(len(cohort))
                with ThreadPoolExecutor(max_workers=len(cohort)) as pool:
                    futures = [pool.submit(observe, plan, capture.root / f"stream-{cell['id']}-r{repeat}-{phase}-c{m['client']}", m, barrier, all_sentinels) for m in cohort]
                    try:
                        rows = [future.result() for future in as_completed(futures)]
                    except BaseException:
                        abort()  # Stop the owned runtime BEFORE waiting for sibling readers.
                        raise
                rows.sort(key=lambda o: o["metadata"]["client"])
                for row in rows:
                    cached = usage_counts(row["usage"])[1]
                    row["cache_observation"] = {"cached_tokens": cached,
                        "cold_zero_reuse": cached == 0 if phase == "cold" else None,
                        "warm_reuse_slack_tokens": max(0, row["metadata"]["common_prefix_tokens"] - cached) if phase == "warm" else None}
                observations.extend(rows)
                props = capture.json("/props", None, cell["id"] + f"-r{repeat}-{phase}-props-after")
                require(props["settings"] == expected_settings
                        and props["default_generation_settings"]["n_ctx"] == CONTEXT,
                        "effective reference settings changed after cohort")
                capture.json("/metrics.json", None, cell["id"] + f"-r{repeat}-{phase}-metrics-after")


def _readiness_fields(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate readiness JSON field")
        result[key] = value
    return result


def await_models_ready(process, capture):
    """Only the freshly owned runtime's discovery endpoint may report loading."""
    plan = capture.plan
    deadline = time.monotonic() + plan["ready_timeout_s"]
    while True:
        require(process.poll() is None, "reference exited before ready")
        remaining = deadline - time.monotonic()
        require(remaining > 0, "reference ready deadline exceeded")
        with socket.socket() as probe:
            probe.settimeout(min(.2, remaining))
            available = probe.connect_ex(("127.0.0.1", plan["port"])) == 0
        if available:
            ready = []
            try:
                models = capture.json("/v1/models", None, "ready-models", deadline=deadline)
            except HTTPStatusError as error:
                # Pinned listen.zig:90-137, models/router.zig, errors.zig:437-460.
                # This is not a generation retry or a general 503 exemption.
                if error.status != 503 or error.headers.get("content-type", "").split(";")[0] != "application/json":
                    raise
                body = json.loads(error.body, object_pairs_hook=_readiness_fields)
                details = body.get("error") if isinstance(body, dict) else None
                if not (isinstance(body, dict) and body.keys() == {"error"}
                        and isinstance(details, dict) and details.keys() == {"message", "type", "param", "code"}
                        and (details["type"], details["message"]) in (
                            ("internal_error", "Registry not ready"),
                            ("internal_error", "Server not ready"),
                            ("loading", "The model is still loading"))
                        and details["param"] is None
                        and type(details["code"]) is int and details["code"] == 503):
                    raise
            else:
                require(isinstance(models, dict) and isinstance(models.get("data"), list), "malformed readiness models body")
                for model in models["data"]:
                    require(isinstance(model, dict) and isinstance(model.get("id"), str) and model["id"]
                            and type(model.get("loaded")) is bool and isinstance(model.get("state"), str),
                            "malformed readiness model entry")
                    if model["loaded"] and model["state"] == "ready":
                        ready.append(model)
                require(len(ready) <= 1, "more than one loaded model")
            require(process.poll() is None, "reference exited before ready")
            if ready:
                require(time.monotonic() < deadline, "reference ready deadline exceeded")
                return models, ready
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(1, remaining))


def run(args):
    plan = json.loads(args.plan.read_bytes())
    validate_plan(plan)
    require(getattr(args, "reserved_host", False), "explicit reserved-host authorization required")
    cell_id = getattr(args, "cell", None)
    cells = plan["cells"] if cell_id is None else [c for c in plan["cells"] if c["id"] == cell_id]
    require(cell_id is None or len(cells) == 1, "unknown declared matrix cell")
    binding = preflight(args, plan)
    args.output.mkdir()
    # These input receipts are small. Copy no shard/model content.
    for name, path in (("plan.json", args.plan), ("payload-receipt.json", args.payload_receipt),
                       ("release-receipt.json", args.release_receipt), ("host-receipt.json", args.host_receipt)):
        (args.output / name).write_bytes(path.read_bytes())
    result = {"schema": "hf2q.adr066-reference-baseline.v1", "verified": False, "started_utc": now(),
              "purpose": "reference measurement only; NOT B6 freeze/quality qualification", "binding": binding,
              "required_not_collected": {k: {"status": "required-not-collected", "reason": v} for k, v in REQUIRED.items()},
              "observations": [], "cleanup": {"process_stopped": False, "listener_gone": False}}
    if cell_id is not None:
        result["schema"] = "hf2q.adr066-reference-baseline-cell.v1"
        result["unit"] = {"cell_id": cell_id, "full_plan_sha256": digest(args.plan),
                          "runtime_starts": 0, "prefix_state": "fresh-owned-runtime"}
    process = None
    home = None
    capture = Capture(plan, args.output)
    try:
        with tempfile.TemporaryDirectory(prefix="hf2q-adr066-baseline-home-") as home:
            try:
                env = {"HOME": home, "TMPDIR": home, "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "en_US.UTF-8", **LEVERS}
                command = launch_command(args, plan)
                result["command"] = ["executable:official-v26.12.2" if i == 0 else "artifact:lossless" if x == str(args.model.resolve()) else x for i, x in enumerate(command)]
                result["environment"] = dict(env, HOME="profile:fresh-temporary-home", TMPDIR="profile:fresh-temporary-home")
                with (args.output / "runtime.log").open("xb") as log:
                    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                    result["pid"] = process.pid
                    if cell_id is not None:
                        result["unit"]["runtime_starts"] = 1
                    models, ready = await_models_ready(process, capture)
                    model = ready[0]["id"]
                    result["model_id"] = model
                    props = capture.json("/props", None, "props-ready")
                    require(props["default_generation_settings"]["n_ctx"] == CONTEXT, "effective context differs")
                    require(props["settings"]["max_concurrent"] == 4 and props["settings"]["engine"] == "mlx", "wrong engine/concurrency")
                    require(props["settings"]["version"] == "26.12.2", "wrong installed release")
                    result["models_ready"] = models
                    result["props_ready"] = props
                    expected_settings = props["settings"]
                    require(expected_settings == plan["server_profile"], "effective reference fast settings differ")
                    require(ready[0]["meta"]["architecture"] == "deepseek_v41"
                            and ready[0]["meta"]["spec_exact"] is False, "wrong loaded model/exact-row mode")
                    collect_cells(plan, capture, model, expected_settings, cells,
                                  result["observations"], lambda: stop(process, plan["port"]))
                    if cell_id is not None:
                        require(not any(o["foreign_sentinels"] for o in result["observations"]),
                                "foreign sentinel in independent cell")
                    result["collection_complete"] = True
            finally:
                result["cleanup"] = stop(process, plan["port"])
        result["cleanup"]["scratch_home_removed"] = not Path(home).exists()
        result["verified"] = result.get("collection_complete", False) and all(result["cleanup"][key] for key in ("process_stopped", "listener_gone", "scratch_home_removed"))
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if home is not None:
            result["cleanup"]["scratch_home_removed"] = not Path(home).exists()
        retained = json.loads((args.output / "payload-receipt.json").read_bytes())["payload"]["files"]
        try:
            result["payload_unchanged_after"] = all(
                list(file_identity((args.model / name).stat())) == identity["file_identity"]
                for name, identity in retained.items())
            result["binary_unchanged_after"] = digest(args.binary) == BINARY_SHA256
        except OSError as error:
            result["payload_unchanged_after"] = False
            result["binary_unchanged_after"] = False
            result["identity_recheck_error"] = str(error)
        result["verified"] = result["verified"] and result["payload_unchanged_after"] and result["binary_unchanged_after"]
        result["finished_utc"] = now()
        result["files"] = {str(p.relative_to(args.output)): digest(p) for p in sorted(args.output.rglob("*")) if p.is_file()}
        put_json(args.output / "receipt.json", result)
    require(result["verified"], "reference collection/cleanup incomplete")


def validate_bundle(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "receipt.json").read_bytes())
    require(receipt["schema"] in ("hf2q.adr066-reference-baseline.v1", "hf2q.adr066-reference-baseline-cell.v1")
            and receipt["verified"], "incomplete measurement receipt")
    require(all(receipt["cleanup"][k] for k in ("process_stopped", "listener_gone", "scratch_home_removed")), "cleanup not proven")
    require(receipt.get("collection_complete") is True, "declared collection incomplete")
    plan = json.loads((directory / "plan.json").read_bytes())
    validate_plan(plan)
    for name, expected in receipt["files"].items():
        path = (directory / name).resolve()
        require(path.is_relative_to(directory.resolve()), "receipt path escapes bundle")
        require(digest(path) == expected, f"captured artifact differs: {name}")
    actual_files = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file() and p != directory / "receipt.json"}
    require(actual_files == receipt["files"].keys(), "bundle membership differs")
    require(receipt["binding"]["source"]["tag_commit"] == TAG_COMMIT
            and receipt["binding"]["source"]["files"] == SOURCE_BLOBS
            and receipt["binding"]["binary_sha256"] == BINARY_SHA256, "source/binary binding differs")
    require(receipt["payload_unchanged_after"] and receipt["binary_unchanged_after"], "runtime identities changed during collection")
    for key, name in (("payload_receipt", "payload-receipt.json"), ("release_receipt", "release-receipt.json"), ("host_receipt", "host-receipt.json")):
        require(receipt["binding"]["inputs"][key] == digest(directory / name), "input receipt binding differs")
    require(receipt["binding"]["inputs"]["plan"] == digest(directory / "plan.json"), "plan binding differs")
    unit = receipt.get("unit")
    cells = plan["cells"]
    if receipt["schema"] == "hf2q.adr066-reference-baseline-cell.v1":
        require(isinstance(unit, dict), "independent cell identity missing")
        cells = [c for c in plan["cells"] if c["id"] == unit.get("cell_id")]
        require(type(unit.get("runtime_starts")) is int, "independent runtime start count must be an integer")
        require(len(cells) == 1 and unit == {
            "cell_id": cells[0]["id"], "full_plan_sha256": digest(directory / "plan.json"),
            "runtime_starts": 1, "prefix_state": "fresh-owned-runtime"}, "independent cell/full-plan binding differs")
        require(type(receipt.get("pid")) is int and receipt["pid"] > 0, "owned cell process identity missing")
        require(receipt["props_ready"]["settings"] == plan["server_profile"]
                and receipt["props_ready"]["default_generation_settings"]["n_ctx"] == CONTEXT,
                "independent cell effective profile differs")
    else:
        require(unit is None, "monolithic receipt relabelled as cell")
    summaries = replay_observations(directory, plan, receipt, cells)
    if unit is not None:
        require(not any(o["foreign_sentinels"] for o in receipt["observations"]), "foreign sentinel in independent cell")
    return {"verified": True, "scope": "cell" if unit else "matrix", "unit": unit,
            "meaning": "wire/receipt consistency only; NOT B6 acceptance or freeze",
            "observed_spread": summaries, "required_not_collected": receipt["required_not_collected"]}


def replay_observations(directory, plan, receipt, cells):
    """One raw-wire authority for full, selected-cell and explicitly simulated observations."""
    root = directory.resolve()
    def captured_wire(name):
        require(isinstance(name, str) and name not in ("", ".", "..")
                and Path(name).name == name, "wire reference must name an owned capture directory")
        path = directory / name
        require(path.resolve().is_relative_to(root), "wire reference escapes captured bundle")
        require(all(f"{name}/{part}" in receipt["files"]
                    for part in ("request.http", "response.http", "transport.json")),
                "wire reference lacks retained digest coverage")
        return path
    snapshots = {}
    for name in receipt["files"]:
        directory_name = Path(name).parent.name
        if name.endswith("/response.http") and re.fullmatch(r"\d{5}-.+-props-(before|after)", directory_name):
            label = directory_name.split("-", 1)[1]
            require(label not in snapshots, "duplicate cohort profile snapshot")
            snapshots[label] = directory_name
    expected_snapshots = {f"{c['id']}-r{r}-{phase}-props-{point}" for c in cells
                          for r in range(plan["warmups"] + plan["repeats"])
                          for phase in ("cold", "warm") for point in ("before", "after")}
    require(snapshots.keys() == expected_snapshots, "missing/extra cohort profile snapshots")
    for name in snapshots.values():
        props, transport = replay(captured_wire(name))
        require(transport["route"] == "/props" and props["settings"] == plan["server_profile"]
                and props["default_generation_settings"]["n_ctx"] == CONTEXT,
                "captured cohort profile differs")
    expected_identities = {(c["id"], r, phase, client) for c in cells
                           for r in range(plan["warmups"] + plan["repeats"])
                           for phase in ("cold", "warm") for client in range(c["clients"])}
    require(len(receipt["observations"]) == len(expected_identities), "missing matrix observations")
    sentinels = {sentinel_for(c, r, client) for c in plan["cells"]
                 for r in range(plan["warmups"] + plan["repeats"]) for client in range(c["clients"])}
    seen = set()
    for observation in receipt["observations"]:
        m = observation["metadata"]
        identity = (m["cell"], m["repeat"], m["phase"], m["client"])
        require(type(m["repeat"]) is int and type(m["client"]) is int
                and identity in expected_identities, "invalid selected cohort identity")
        require(identity not in seen, "duplicate observation")
        seen.add(identity)
        cell = next(c for c in cells if c["id"] == m["cell"])
        require(0 <= m["repeat"] < plan["repeats"] + plan["warmups"] and 0 <= m["client"] < cell["clients"], "invalid cohort identity")
        require(type(m["warmup"]) is bool and m["warmup"] == (m["repeat"] < plan["warmups"]), "warmup relabelled")
        require(m["previous_prompt_tokens"] == cell["cold_prompt_tokens"], "previous prompt count differs")
        require(m["phase"] in ("cold", "warm") and m["prompt_tokens"] == cell[m["phase"] + "_prompt_tokens"], "wrong phase/token budget")
        expected_sentinel = sentinel_for(cell, m["repeat"], m["client"])
        require(m["sentinel"] == expected_sentinel, "client sentinel differs")
        manifest = json.loads((directory / f"{cell['id']}-r{m['repeat']}-requests.json").read_bytes())
        entry = next(e for e in manifest if e["phase"] == m["phase"] and e["client"] == m["client"])
        require({k: v for k, v in entry.items() if k != "body"} == m, "cohort manifest differs")
        wire = captured_wire(observation["wire_directory"])
        require(read_body(wire) == entry["body"], "request wire differs from frozen cohort")
        content = entry["body"]["messages"][0]["content"]
        expected_request = request_body(content, receipt["model_id"], cell["arm"], f"{cell['label']}-{cell['clients']}-r{m['repeat']}-c{m['client']}", plan)
        require(entry["body"] == expected_request, "request settings differ from plan")
        tokenization = captured_wire(m["tokenization_directory"])
        tokens, _ = replay(tokenization)
        require(len(tokens["tokens"]) == m["prompt_tokens"], "token ledger count differs")
        require(read_body(tokenization) == {"model": receipt["model_id"], "content": render(content)}, "token ledger is not the measured prompt")
        cold_entry = next(e for e in manifest if e["phase"] == "cold" and e["client"] == m["client"])
        warm_entry = next(e for e in manifest if e["phase"] == "warm" and e["client"] == m["client"])
        require(warm_entry["body"]["messages"][0]["content"].startswith(cold_entry["body"]["messages"][0]["content"]), "warm request is not a suffix extension")
        cold_ids = replay(captured_wire(cold_entry["tokenization_directory"]))[0]["tokens"]
        warm_ids = replay(captured_wire(warm_entry["tokenization_directory"]))[0]["tokens"]
        common = next((i for i, (a, b) in enumerate(zip(cold_ids, warm_ids)) if a != b), min(len(cold_ids), len(warm_ids)))
        require(m["common_prefix_tokens"] == common, "warm prefix ledger differs")
        stream, transport = replay(wire, True)
        actual = stream.finish_stream(m["prompt_tokens"], plan["output_tokens"], receipt["model_id"])
        for key in ("usage", "timings", "rates", "first_ns", "content", "reasoning", "tool_fragments", "response_id", "finish_reason", "finish_details", "done_count"):
            require(actual[key] == observation[key], f"receipt does not match raw wire: {key}")
        require((actual["first_ns"]["semantic"] - transport["started_ns"]) / 1e6 == observation["ttft_semantic_ms"], "TTFT is not bound to wire reads")
        foreign = sorted(s for s in sentinels if s != expected_sentinel and s in actual["content"])
        own = expected_sentinel in actual["content"]
        require(observation["foreign_sentinels"] == foreign and observation["own_sentinel_seen"] == own, "isolation receipt differs")
        require(observation["isolation"] == ("failed" if foreign else "observed" if own else "not-demonstrated"), "isolation outcome relabelled")
        cached = usage_counts(actual["usage"])[1]
        require(observation["cache_observation"] == {"cached_tokens": cached,
                "cold_zero_reuse": cached == 0 if m["phase"] == "cold" else None,
                "warm_reuse_slack_tokens": max(0, common - cached) if m["phase"] == "warm" else None}, "cache observation differs")
    require(seen == expected_identities, "incomplete cohort identity set")
    # Observed spread only: never choose Metal/quality tolerances or certify a task.
    summaries = {}
    for cell in cells:
        for phase in ("cold", "warm"):
            for client in range(cell["clients"]):
                rows = [o for o in receipt["observations"] if o["metadata"]["cell"] == cell["id"]
                        and o["metadata"]["phase"] == phase and o["metadata"]["client"] == client and not o["metadata"]["warmup"]]
                metrics = {"semantic_ttft_ms": [o["ttft_semantic_ms"] for o in rows],
                           "cached_tokens": [usage_counts(o["usage"])[1] for o in rows]}
                for name in ("prefill_tokens_per_second", "decode_tokens_per_second"):
                    metrics[name] = [o["rates"].get(name) for o in rows]
                if phase == "warm":
                    metrics["warm_reuse_slack_tokens"] = [o["cache_observation"]["warm_reuse_slack_tokens"] for o in rows]
                summaries[f"{cell['id']}/{phase}/client{client}"] = {
                    "observations": len(rows), "isolation": [o["isolation"] for o in rows],
                    "cold_zero_reuse": [o["cache_observation"]["cold_zero_reuse"] for o in rows],
                    "metrics": {name: {"values": values, "median": statistics.median(values), "min": min(values), "max": max(values)}
                                if all(v is not None and math.isfinite(v) for v in values)
                                else {"values": values, "status": "required-not-collected"} for name, values in metrics.items()}}
    return summaries


def validate(directory):
    print(json.dumps(validate_bundle(directory), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("sources", help="download only authenticated, exact installed-release source files; no binary/model execution")
    source.add_argument("--output", type=Path, required=True)
    plan = commands.add_parser("plan", help="declare matrix and all budgets, without any server/model execution")
    plan.add_argument("--corpus", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    for name in ("output-tokens", "suffix-tokens", "repeats", "warmups", "port", "ready-timeout", "request-timeout", "stall-timeout", "wire-bytes"):
        plan.add_argument("--" + name, type=int, required=True)
    for command in ("run", "run-cell"):
        execute = commands.add_parser(command, help="parent-reserved owned model window ONLY; no generation retry")
        for name in ("plan", "binary", "model", "payload-receipt", "release-receipt", "host-receipt", "sources", "output"):
            execute.add_argument("--" + name, type=Path, required=True)
        execute.add_argument("--reserved-host", action="store_true", required=True)
        if command == "run-cell":
            execute.add_argument("--cell", required=True, help="exact declared full-plan cell id")
    aggregate = commands.add_parser("aggregate", help="strict offline aggregation of exactly all declared independent cells")
    aggregate.add_argument("--plan", type=Path, required=True)
    aggregate.add_argument("--unit", type=Path, action="append", required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate_check = commands.add_parser("validate-aggregate", help="replay explicit aggregate unit inputs; never select attempts")
    aggregate_check.add_argument("--input", type=Path, required=True)
    check = commands.add_parser("validate", help="offline raw-wire/receipt validation, NOT acceptance")
    check.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sources":
        sources(args.output)
    elif args.command == "plan":
        make_plan(args)
    elif args.command == "validate":
        validate(args.input)
    elif args.command == "aggregate":
        from adr066_reference_matrix import aggregate
        print(json.dumps(aggregate(args.plan, args.unit, args.output), indent=2))
    elif args.command == "validate-aggregate":
        from adr066_reference_matrix import validate_aggregate
        print(json.dumps(validate_aggregate(args.input), indent=2))
    else:
        def interrupted(signum, frame):
            raise InterruptedError(f"capture interrupted by signal {signum}")
        previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            run(args)
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
