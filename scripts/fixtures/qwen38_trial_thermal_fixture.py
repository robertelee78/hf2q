#!/usr/bin/env python3
"""Populate retained arm evidence for model-free release-receipt fixtures."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import sys

MODES = ("off", "auto", "auto", "off")


def load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(lines: list[str], scope: str) -> dict:
    rows = []
    for line in lines:
        fields = line.rstrip("\n").split("\t")
        if (len(fields) != 3 or not fields[0].isdigit()
                or fields[1] not in ("nominal", "fair", "serious", "critical")):
            continue
        rows.append((int(fields[0]), fields[1]))
    since = None
    for epoch, state in rows:
        if state in ("serious", "critical"):
            since = None
        elif since is None:
            since = epoch
    if scope == "measurement":
        duration = rows[-1][0] - rows[0][0] if rows else 0
    else:
        duration = rows[-1][0] - since if rows and since is not None else -1
    maximum_gap = 8 if scope == "settle" else 5
    return {
        f"{scope}_samples": len(rows), f"{scope}_duration_seconds": duration,
        f"non_nominal_{scope}_samples": sum(state != "nominal" for _, state in rows),
        f"fair_{scope}_samples": sum(state == "fair" for _, state in rows),
        f"over_limit_{scope}_samples": sum(state not in ("nominal", "fair") for _, state in rows),
        "settle_telemetry_gaps" if scope == "settle" else "telemetry_gaps":
            sum(b[0] < a[0] or b[0] - a[0] > maximum_gap for a, b in zip(rows, rows[1:])),
    }


def main() -> None:
    root = Path(sys.argv[1])
    benchmark = load(root / "benchmark/summary.json")
    thermal = load(root / "thermal/summary.json")
    all_rows = (root / "thermal/measurement.log").read_text().splitlines(keepends=True)
    groups = {index: [] for index in range(1, 5)}
    active = 1
    for line in all_rows:
        fields = line.rstrip("\n").split("\t")
        match = re.fullmatch(r"qwen38-trial-([1-4])-(?:off|auto)-measurement(?:-start|-end)?",
                             fields[2]) if len(fields) == 3 else None
        if match:
            active = int(match[1])
        groups[active].append(line)
    sources = []
    phase_rows = (root / "benchmark/phase.log").read_text().splitlines(keepends=True)
    settle_bytes = (root / "thermal/settle.log").read_bytes()
    for index, mode in enumerate(MODES, 1):
        retained = root / f"thermal/arms/trial-{index}-{mode}"
        retained.mkdir(parents=True, exist_ok=True)
        (retained / "measurement.log").write_text("".join(groups[index]))
        identity = copy.deepcopy(benchmark["identity"])
        arm_phases = "".join(line for line in phase_rows if line.split("\t")[1] == str(index)).encode()
        identity["phase_log"] = {"path": "phase.log", "sha256": hashlib.sha256(arm_phases).hexdigest(),
                                 "bytes": len(arm_phases)}
        arm = {
            "schema_version": 1, "status": "pass", "kind": "qwen38-long-decode-arm",
            "index": index, "mode": mode, "identity": identity,
            "settings": benchmark["settings"],
            "limits": {"minimum_improvement_percent": 15, "maximum_short_regression_percent": 2},
            "trial": load(root / f"benchmark/trial-{index}-{mode}/trial.json"),
        }
        save(retained / "arm.json", arm)
        arm_thermal = {
            "status": "pass", "phase": f"qwen38-long-decode-trial-{index}",
            "trial_index": index, "mode": mode, "arm_sha256": sha(retained / "arm.json"),
            "thermal_status": "fair_or_better", "required_start_state": "nominal_or_fair",
            "maximum_measurement_state": "fair", "runtime_preflight": "pass",
            "measurement_scope": "single-trial-benchmark", "sample_interval_seconds": 2,
            "maximum_sample_gap_seconds": 5, "settle_sample_interval_seconds": 5,
            "maximum_settle_sample_gap_seconds": 8,
            "measurement_log_sha256": sha(retained / "measurement.log"),
            **metrics(groups[index], "measurement"),
        }
        if index == 1:
            (retained / "settle.log").write_bytes(settle_bytes)
            arm_thermal.update(settle_seconds=60, settle_log_sha256=sha(retained / "settle.log"))
            arm_thermal.update(metrics(settle_bytes.decode().splitlines(), "settle"))
        else:
            (retained / "settle.log").unlink(missing_ok=True)
            arm_thermal.update({"settle_seconds": 0, "settle_log_sha256": None,
                                "settle_samples": 0, "settle_duration_seconds": 0,
                                "settle_telemetry_gaps": 0, "non_nominal_settle_samples": 0,
                                "fair_settle_samples": 0, "over_limit_settle_samples": 0})
        save(retained / "summary.json", arm_thermal)
        save(retained / "receipt.json", {"schema_version": 1, "status": "pass",
                                        "benchmark": arm, "thermal": arm_thermal})
        sources.append({
            "trial_index": index, "mode": mode,
            "source_root": f".cache-release/raw/qwen38-long-decode-trial-{index}/"
                           f"qwen38/long-decode/arms/trial-{index}-{mode}",
            "thermal_root": f"arms/trial-{index}-{mode}",
            "arm_sha256": sha(retained / "arm.json"),
            "receipt_sha256": sha(retained / "receipt.json"),
            "thermal_summary_sha256": sha(retained / "summary.json"),
            "measurement_log_sha256": sha(retained / "measurement.log"),
        })
    thermal["arm_sources"] = sources
    settle_metrics = metrics(settle_bytes.decode().splitlines(), "settle")
    for key in ("non_nominal_settle_samples", "fair_settle_samples", "over_limit_settle_samples"):
        thermal[key] = settle_metrics[key]
    save(root / "thermal/summary.json", thermal)
    save(root / "receipt.json", {"schema_version": 1, "status": "pass",
                               "benchmark": benchmark, "thermal": thermal})


if __name__ == "__main__":
    main()
