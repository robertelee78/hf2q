#!/usr/bin/env python3
"""Developer-only pinned V4.1 oracle. Never invoked by hf2q serving code."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from adr066_oracle import checkpoint, evidence, kernels, runner
from adr066_oracle.reference import ROOT

RECIPE = ROOT / "scripts/fixtures/adr066-synthetic-oracle.json"


def outside_checkout(path):
    path = Path(path).resolve()
    kernels.require(not path.is_relative_to(ROOT), "generated oracle artifacts must stay outside the checkout")
    return path


def file_inventory(directory):
    result = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file():
            with path.open("rb") as source:
                result[str(path.relative_to(directory))] = {
                    "bytes": path.stat().st_size, "sha256": hashlib.file_digest(source, "sha256").hexdigest()}
    return result


def proof(options, recipe):
    output = outside_checkout(options.output)
    output.mkdir()
    results, compact = {}, {}
    for variant in options.variants:
        runs = []
        for name, order in (("seeded-a", "forward"), ("seeded-b", "forward"), ("perturbed", "reverse")):
            directory = output / variant / name
            directory.parent.mkdir(exist_ok=True)
            command = [sys.executable, str(Path(__file__).resolve()), "run", "--source", str(Path(options.source).resolve()),
                       "--output", str(directory), "--variant", variant, "--tokens", str(options.tokens),
                       "--seed", str(options.seed), "--threads", str(options.threads), "--order", order,
                       "--recipe", str(Path(options.recipe).resolve())]
            if options.download:
                command.append("--download")
            subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
            runs.append(directory)
        # Compare every generated file and every tensor, not only logits.
        first, second = file_inventory(runs[0]), file_inventory(runs[1])
        evidence.compare_inventories(first, second)
        left, right = json.loads((runs[0] / "tensor-inventory.json").read_text()), json.loads((runs[1] / "tensor-inventory.json").read_text())
        evidence.compare_inventories(left, right)
        baseline_checkpoint = {name.removeprefix("checkpoint/"): identity for name, identity in first.items()
                               if name.startswith("checkpoint/")}
        evidence.compare_inventories(baseline_checkpoint, file_inventory(runs[2] / "checkpoint"))
        from safetensors.torch import load_file
        calibration = evidence.calibrate(load_file(runs[0] / "oracle.safetensors"), load_file(runs[2] / "oracle.safetensors"))
        manifest = json.loads((runs[0] / "manifest.json").read_text())
        perturbed_manifest = json.loads((runs[2] / "manifest.json").read_text())
        for field in ("source", "implementation", "environment", "model_args", "recipe", "seed", "token_count"):
            kernels.require(manifest[field] == perturbed_manifest[field], f"calibration input identity differs: {field}")
        calibration["source"] = manifest["source"]
        calibration["seed"] = options.seed
        calibration["variant"] = variant
        calibration["recipe_sha256"] = hashlib.sha256(Path(options.recipe).read_bytes()).hexdigest()
        (output / variant / "calibration.json").write_text(json.dumps(calibration, sort_keys=True, indent=2) + "\n")
        kernels.require(calibration["required_semantic_complete"],
                        "calibration unverified: required semantic gaps; see calibration.json")
        results[variant] = {"two_isolated_runs_bit_identical": True, "file_inventory": first,
                            "tensor_count": len(left), "observed_envelope": calibration["observed_envelope"],
                            "independent_standin_review": "required; not implied by execution"}
        compact[variant] = {
            "source": manifest["source"], "environment": manifest["environment"],
            "implementation": manifest["implementation"],
            "recipe_sha256": calibration["recipe_sha256"], "two_isolated_runs_bit_identical": True,
            "tensor_count": len(left), "candidate_excluded_reachable_positions": manifest["candidate_excluded_reachable_positions"],
            "rounding_boundaries": manifest["rounding_boundaries"], "f32_for_bf16_deviations": [],
            "observed_envelope": calibration["observed_envelope"], "per_position": calibration["per_position"],
            "changed_decision_elements": sum(item["different_elements"] for item in calibration["decisions"].values()),
            "required_semantic_complete": calibration["required_semantic_complete"],
            "topology_accounting": calibration["accounting"],
            "changed_discrete_tensors": {name: value for name, value in calibration["decisions"].items()
                                         if not value["equal"]},
            "changed_encoded_bytes": sum(item["different_bytes"] for item in calibration["encoded"].values()),
            "calibration_sha256": hashlib.sha256((output / variant / "calibration.json").read_bytes()).hexdigest(),
            "artifacts": first,
        }
    receipt = {"schema": "hf2q.adr066-oracle-proof.v1", "seed": options.seed, "token_count": options.tokens,
               "variants": results, "environment": runner.environment(), "production_fallback": False}
    (output / "proof.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    summary = {"schema": "hf2q.adr066-oracle-calibration-summary.v1", "seed": options.seed,
               "token_count": options.tokens, "bf16_unit": 2.**-8, "variants": compact,
               "authority": "executed oracle-only perturbation evidence for B6; not a freeze or Metal acceptance",
               "independent_standin_review": "separate source review required", "production_fallback": False}
    (output / "calibration-summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    return receipt


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("command", choices=("plan", "run", "proof", "real-layer"))
    command.add_argument("--source", required=True, help="directory of locked inference sources")
    command.add_argument("--download", action="store_true", help="fetch missing immutable source members only")
    command.add_argument("--recipe", default=str(RECIPE))
    command.add_argument("--output")
    command.add_argument("--variant", choices=("main", "dspark", "vision"), default="main")
    command.add_argument("--variants", nargs="+", choices=("main", "dspark", "vision"), default=("main", "dspark", "vision"))
    command.add_argument("--seed", type=int, default=660576)
    command.add_argument("--tokens", type=int, default=8)
    command.add_argument("--threads", type=int, default=1)
    command.add_argument("--order", choices=("forward", "reverse"), default="forward")
    command.add_argument("--real-layer", type=int, help="real model layer id for plan/real-layer")
    command.add_argument("--checkpoint", help="external official-encoding HF checkpoint for real-layer")
    command.add_argument("--state", help="external safetensors: residual/pre_mix and required producer states")
    return command


def main():
    options = parser().parse_args()
    try:
        runner.configure(options.threads)
        recipe = json.loads(Path(options.recipe).read_text())
        kernels.require(recipe["schema"] == "hf2q.adr066-oracle-recipe.v1", "unsupported recipe schema")
        kernels.require(len(recipe["token_map"]) == 64 and min(recipe["tokens"]) >= 0 and max(recipe["tokens"]) < 63,
                        "invalid recipe token ids")
        kernels.require(options.tokens >= 4 and options.tokens <= len(recipe["tokens"]), "token count outside recipe")
        kernels.require(len(set(options.variants)) == len(options.variants), "duplicate proof variant")
        kernels.require(options.real_layer is None or options.command in ("plan", "real-layer"),
                        "--real-layer is only valid for plan/real-layer")
        kernels.require(not options.checkpoint or options.command == "real-layer", "--checkpoint requires real-layer")
        kernels.require(not options.state or options.command == "real-layer", "--state requires real-layer")
        if options.command == "plan":
            result = runner.plan(options, recipe)
        else:
            kernels.require(options.output is not None, "--output is required for generated artifacts")
            options.output = str(outside_checkout(options.output))
            kernels.require(not Path(options.output).exists(), "refusing to overwrite existing output")
            if options.command == "proof":
                result = proof(options, recipe)
            elif options.command == "real-layer":
                result = runner.single_layer(options, recipe)
            else:
                result = runner.run_synthetic(options, recipe)
        print(json.dumps(result, sort_keys=True, indent=2))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        print(f"ADR-066 oracle failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
