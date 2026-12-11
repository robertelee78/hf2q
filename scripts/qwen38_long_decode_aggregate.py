#!/usr/bin/env python3
"""Assemble the complete ABBA benchmark from this attempt's sealed raw arms."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

import cache_release_orchestrator as evidence

MODES = ("off", "auto", "auto", "off")
INPUTS = ("prompt.txt", "request.json", "short-prompt.txt", "short-request.json")
DESCRIPTORS = {
    "prompt": "prompt.txt", "request": "request.json",
    "short_prompt": "short-prompt.txt", "short_request": "short-request.json",
    "phase_log": "phase.log",
}


def sealed_arm(root: Path, index: int) -> Path:
    mode = MODES[index - 1]
    return evidence.below(
        root, f".cache-release/raw/qwen38-long-decode-trial-{index}/"
        f"qwen38/long-decode/arms/trial-{index}-{mode}/benchmark",
    )


def load_arm(root: Path, index: int) -> tuple[Path, dict]:
    arm_root = sealed_arm(root, index)
    path = arm_root / "arm.json"
    digest = evidence.sha256(path)
    evidence.regular(arm_root / "arm.json.sha256")
    evidence.require(
        (arm_root / "arm.json.sha256").read_text() == f"{digest}  arm.json\n",
        "arm checksum mismatch",
    )
    arm = evidence.load(path)
    evidence.require(
        arm["schema_version"] == 1 and arm["status"] == "pass"
        and arm["kind"] == "qwen38-long-decode-arm"
        and arm["index"] == index and arm["mode"] == MODES[index - 1],
        "arm ordinal/mode mismatch",
    )
    identity = arm["identity"]
    evidence.require(
        identity["source_sha"] == os.environ["SOURCE_SHA"]
        and identity["crate_sha256"] == os.environ["CRATE_SHA256"]
        and identity["binary"]["sha256"] == os.environ["BINARY_SHA256"]
        and identity["binary"]["path"] == os.environ["BINARY_PATH"]
        and identity["model"]["sha256"] == os.environ["MODEL_SHA256"]
        and identity["model"]["path"] == os.environ["MODEL_PATH"],
        "foreign arm identity",
    )
    evidence.require(
        isinstance(identity["model"]["id"], str) and bool(identity["model"]["id"]),
        "missing sealed model ID",
    )
    for key, name in DESCRIPTORS.items():
        descriptor = identity[key]
        file = evidence.below(arm_root, name)
        evidence.require(
            descriptor["path"] == name
            and descriptor["sha256"] == evidence.sha256(file),
            f"arm {key} binding mismatch",
        )
        if "bytes" in descriptor:
            evidence.require(descriptor["bytes"] == file.stat().st_size,
                             f"arm {key} size mismatch")
    trial = evidence.load(arm_root / f"trial-{index}-{MODES[index - 1]}" / "trial.json")
    evidence.require(arm["trial"] == trial, "arm trial differs from raw trial")
    return arm_root, arm


def rounded(value: float) -> float:
    return float(f"{value:.6f}")


def mean_spread(values: list[float]) -> tuple[float, float]:
    mean = rounded(sum(values) / len(values))
    evidence.require(mean > 0, "nonpositive decode mean")
    return mean, rounded((max(values) - min(values)) / mean * 100)


def main() -> None:
    operation, root_text = sys.argv[1:]
    root = Path(root_text)
    if operation == "first-model":
        _, arm = load_arm(root, 1)
        print(arm["identity"]["model"]["id"])
        return
    evidence.require(operation == "aggregate", "unknown arm operation")
    out = Path(os.environ["OUT_DIR"])
    evidence.require(out == root / "qwen38/long-decode/final/benchmark",
                     "unexpected aggregate output")
    loaded = [load_arm(root, index) for index in range(1, 5)]
    first_root, first = loaded[0]
    first_identity = first["identity"]
    evidence.require(first["limits"] == {
        "minimum_improvement_percent": 15, "maximum_short_regression_percent": 2,
    }, "comparison limits changed")
    for arm_root, arm in loaded:
        for key in ("source_sha", "crate_sha256", "binary", "model", "hardware"):
            evidence.require(arm["identity"][key] == first_identity[key],
                             f"cross-arm {key} drift")
        evidence.require(arm["settings"] == first["settings"]
                         and arm["limits"] == first["limits"], "cross-arm policy drift")
        for name in INPUTS:
            evidence.require(evidence.sha256(arm_root / name)
                             == evidence.sha256(first_root / name),
                             f"cross-arm canonical input drift: {name}")
        evidence.require(not any(p.is_symlink() for p in arm_root.rglob("*")),
                         "linked raw arm artifact")
    for name in INPUTS:
        shutil.copyfile(first_root / name, out / name)
    with (out / "phase.log").open("xb") as phases:
        for index, (arm_root, _) in enumerate(loaded, 1):
            name = f"trial-{index}-{MODES[index - 1]}"
            shutil.copytree(arm_root / name, out / name)
            with (arm_root / "phase.log").open("rb") as source:
                shutil.copyfileobj(source, phases)

    rates, short_rates, walls = [], [], []
    semantic_hashes, short_semantic_hashes = [], []
    for index, (arm_root, _) in enumerate(loaded, 1):
        trial = arm_root / f"trial-{index}-{MODES[index - 1]}"
        response = evidence.load(trial / "response.json")
        short_response = evidence.load(trial / "short-response.json")
        rates.append(response["x_hf2q_timing"]["decode_tokens_per_sec"])
        short_rates.append(short_response["x_hf2q_timing"]["decode_tokens_per_sec"])
        metrics = dict(line.split("=", 1) for line in
                       (trial / "curl.metrics").read_text().splitlines())
        walls.append(float(metrics["total_seconds"]))
        semantic_hashes.append(evidence.sha256(trial / "semantic.json"))
        short_semantic_hashes.append(evidence.sha256(trial / "short-semantic.json"))
    evidence.require(len(set(semantic_hashes)) == 1
                     and len(set(short_semantic_hashes)) == 1, "ABBA output mismatch")
    off_mean, off_spread = mean_spread([rates[0], rates[3]])
    auto_mean, auto_spread = mean_spread([rates[1], rates[2]])
    short_off_mean, short_off_spread = mean_spread([short_rates[0], short_rates[3]])
    short_auto_mean, short_auto_spread = mean_spread([short_rates[1], short_rates[2]])
    improvement = rounded((auto_mean / off_mean - 1) * 100)
    short_regression = rounded((1 - short_auto_mean / short_off_mean) * 100)
    off_wall = rounded((walls[0] + walls[3]) / 2)
    auto_wall = rounded((walls[1] + walls[2]) / 2)
    evidence.require(max(off_spread, auto_spread, short_off_spread, short_auto_spread) <= 5,
                     "excessive within-arm spread")
    evidence.require(improvement >= 15 and short_regression <= 2 and auto_wall < off_wall,
                     "ABBA improvement/regression/wall bound failed")
    first_identity["phase_log"] = {"path": "phase.log", **evidence.descriptor(out / "phase.log")}
    summary = {
        "schema_version": 2, "status": "pass", "benchmark": "qwen38-long-decode-gqa-q2",
        "identity": first_identity, "settings": first["settings"],
        "trial_order": list(MODES), "trials": [arm["trial"] for _, arm in loaded],
        "aggregate": {
            "off_mean_decode_tokens_per_second": off_mean,
            "auto_mean_decode_tokens_per_second": auto_mean,
            "off_within_arm_spread_percent": off_spread,
            "auto_within_arm_spread_percent": auto_spread,
            "off_mean_wall_seconds": off_wall, "auto_mean_wall_seconds": auto_wall,
            "improvement_percent": improvement, "minimum_improvement_percent": 15,
            "exact_output_sha256": semantic_hashes[0],
            "short_off_mean_decode_tokens_per_second": short_off_mean,
            "short_auto_mean_decode_tokens_per_second": short_auto_mean,
            "short_off_within_arm_spread_percent": short_off_spread,
            "short_auto_within_arm_spread_percent": short_auto_spread,
            "short_regression_percent": short_regression,
            "maximum_short_regression_percent": 2,
            "short_exact_output_sha256": short_semantic_hashes[0],
        },
    }
    evidence.exclusive(out / "summary.json", summary)
    with (out / "summary.json.sha256").open("x") as sidecar:
        sidecar.write(f"{evidence.sha256(out / 'summary.json')}  summary.json\n")


if __name__ == "__main__":
    try:
        main()
    except (evidence.Refusal, OSError, ValueError, KeyError, TypeError) as error:
        print(f"Qwen3.8 sealed-arm aggregation refused: {error}", file=sys.stderr)
        sys.exit(1)
