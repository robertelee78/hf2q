#!/usr/bin/env python3
"""Model-free consumer regressions for sealed ABBA assembly and thermal replay."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
MODES = ("off", "auto", "auto", "off")
SPEC = importlib.util.spec_from_file_location(
    "thermal_fixture", SCRIPTS / "fixtures/qwen38_trial_thermal_fixture.py")
THERMAL_FIXTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(THERMAL_FIXTURE)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class BoundedTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory(prefix="hf2q-qwen38-fixture-")
        cls.base = Path(cls.shared.name) / "base"
        command = ('root_dir=$1; source "$root_dir/scripts/fixtures/'
                   'qwen38_long_decode_receipt_fixture.sh"; build_fixture "$2"')
        subprocess.run(["/bin/bash", "-euo", "pipefail", "-c", command,
                        "fixture", str(REPO), str(cls.base)], check=True,
                       capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.shared.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory(prefix="hf2q-qwen38-case-")
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.fixture = self.root / "fixture"
        shutil.copytree(self.base, self.fixture)
        identity = load(self.fixture / "benchmark/summary.json")["identity"]
        self.env = dict(os.environ, SOURCE_SHA=identity["source_sha"],
                        CRATE_SHA256=identity["crate_sha256"],
                        BINARY_PATH=identity["binary"]["path"],
                        BINARY_SHA256=identity["binary"]["sha256"],
                        MODEL_PATH=identity["model"]["path"],
                        MODEL_SHA256=identity["model"]["sha256"])
        self.artifact = self.root / "artifact"
        self.out = self.artifact / "qwen38/long-decode/final/benchmark"

    def install_raw(self):
        phase_rows = (self.fixture / "benchmark/phase.log").read_text().splitlines(keepends=True)
        for index, mode in enumerate(MODES, 1):
            raw = self.arm_root(index)
            raw.mkdir(parents=True)
            for name in ("prompt.txt", "request.json", "short-prompt.txt", "short-request.json"):
                shutil.copyfile(self.fixture / "benchmark" / name, raw / name)
            (raw / "phase.log").write_text("".join(
                line for line in phase_rows if line.split("\t")[1] == str(index)))
            name = f"trial-{index}-{mode}"
            shutil.copytree(self.fixture / "benchmark" / name, raw / name)
            shutil.copyfile(self.fixture / "thermal/arms" / name / "arm.json", raw / "arm.json")
            self.rehash_arm(index)
        self.out.mkdir(parents=True)
        self.env["OUT_DIR"] = str(self.out)

    def arm_root(self, index):
        mode = MODES[index - 1]
        return (self.artifact / f".cache-release/raw/qwen38-long-decode-trial-{index}/"
                f"qwen38/long-decode/arms/trial-{index}-{mode}/benchmark")

    def rehash_arm(self, index):
        raw = self.arm_root(index)
        (raw / "arm.json.sha256").write_text(f"{sha(raw / 'arm.json')}  arm.json\n")

    def aggregate(self, operation="aggregate"):
        return subprocess.run(["python3", str(SCRIPTS / "qwen38_long_decode_aggregate.py"),
                               operation, str(self.artifact)], env=self.env,
                              capture_output=True, text=True)

    def verify(self, scope="release", path=None):
        return subprocess.run(["/bin/bash", str(SCRIPTS / "verify_qwen38_long_decode_receipt.sh"),
                               scope, str(path or self.fixture), self.env["SOURCE_SHA"],
                               self.env["CRATE_SHA256"], self.env["BINARY_SHA256"],
                               self.env["MODEL_SHA256"]], capture_output=True, text=True)

    def refresh_envelope(self):
        save(self.fixture / "receipt.json", {
            "schema_version": 1, "status": "pass",
            "benchmark": load(self.fixture / "benchmark/summary.json"),
            "thermal": load(self.fixture / "thermal/summary.json"),
        })

    def refresh_thermal(self):
        thermal = load(self.fixture / "thermal/summary.json")
        rows = (self.fixture / "thermal/measurement.log").read_text().splitlines(keepends=True)
        thermal.update(THERMAL_FIXTURE.metrics(rows, "measurement"))
        thermal["measurement_log_sha256"] = sha(self.fixture / "thermal/measurement.log")
        save(self.fixture / "thermal/summary.json", thermal)
        subprocess.run(["python3", str(SCRIPTS / "fixtures/qwen38_trial_thermal_fixture.py"),
                        str(self.fixture)], check=True, capture_output=True, text=True)

    def assert_refused(self, result):
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_four_sealed_arms_reconstruct_independently_verifiable_benchmark(self):
        self.install_raw()
        result = self.aggregate()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.verify("benchmark", self.out)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_first_model_is_read_from_sealed_complete_arm(self):
        self.install_raw()
        result = self.aggregate("first-model")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "Qwen3.8 27B")

    def test_corrupt_first_binding_refuses_before_request_identity(self):
        self.install_raw()
        (self.arm_root(1) / "arm.json.sha256").write_text("0" * 64 + "  arm.json\n")
        self.assert_refused(self.aggregate("first-model"))

    def test_rehashed_foreign_first_binding_refuses(self):
        self.install_raw()
        path = self.arm_root(1) / "arm.json"
        arm = load(path)
        arm["identity"]["source_sha"] = "f" * 40
        save(path, arm)
        self.rehash_arm(1)
        self.assert_refused(self.aggregate("first-model"))

    def test_missing_arm_cannot_form_partial_benchmark(self):
        self.install_raw()
        shutil.rmtree(self.arm_root(3))
        self.assert_refused(self.aggregate())

    def test_rehashed_wrong_ordinal_mode_refuses(self):
        self.install_raw()
        path = self.arm_root(3) / "arm.json"
        arm = load(path)
        arm["mode"] = "off"
        save(path, arm)
        self.rehash_arm(3)
        self.assert_refused(self.aggregate())

    def test_byte_drift_refuses_even_with_honest_new_digest(self):
        self.install_raw()
        raw = self.arm_root(2)
        with (raw / "request.json").open("a") as request:
            request.write("\n")
        arm = load(raw / "arm.json")
        arm["identity"]["request"]["sha256"] = sha(raw / "request.json")
        save(raw / "arm.json", arm)
        self.rehash_arm(2)
        self.assert_refused(self.aggregate())

    def test_aggregate_recomputes_gain_from_raw_responses(self):
        self.install_raw()
        for index in (2, 3):
            path = self.arm_root(index) / f"trial-{index}-auto/response.json"
            response = load(path)
            response["x_hf2q_timing"]["decode_tokens_per_sec"] = 9
            save(path, response)
        self.assert_refused(self.aggregate())

    def test_replayed_trial_json_records_refuse(self):
        path = self.fixture / "benchmark/trial-1-off/trial.json"
        payload = path.read_bytes()
        path.write_bytes(payload + payload)
        self.assert_refused(self.verify("benchmark", self.fixture / "benchmark"))

    def test_complete_retained_thermal_release_passes(self):
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_contradictory_retained_json_records_refuse_with_coherent_digests(self):
        for filename in ("arm.json", "summary.json", "receipt.json"):
            with self.subTest(filename=filename):
                shutil.rmtree(self.fixture)
                shutil.copytree(self.base, self.fixture)
                retained = self.fixture / "thermal/arms/trial-2-auto"
                records = {}
                for name in ("arm.json", "summary.json", "receipt.json"):
                    records[name] = load(retained / name)
                def write_records(name):
                    passing = records[name]
                    if name == filename:
                        failing = dict(passing, status="failed")
                        (retained / name).write_text(
                            json.dumps(failing) + "\n" + json.dumps(passing) + "\n")
                        return failing
                    save(retained / name, passing)
                    return passing
                first_arm = write_records("arm.json")
                records["summary.json"]["arm_sha256"] = sha(retained / "arm.json")
                first_thermal = write_records("summary.json")
                records["receipt.json"].update(benchmark=first_arm, thermal=first_thermal)
                write_records("receipt.json")
                final_path = self.fixture / "thermal/summary.json"
                final = load(final_path)
                binding = final["arm_sources"][1]
                for name, key in (("arm.json", "arm_sha256"),
                                  ("summary.json", "thermal_summary_sha256"),
                                  ("receipt.json", "receipt_sha256")):
                    binding[key] = sha(retained / name)
                save(final_path, final)
                self.refresh_envelope()
                self.assert_refused(self.verify())

    def test_missing_retained_measurement_refuses(self):
        (self.fixture / "thermal/arms/trial-2-auto/measurement.log").unlink()
        self.assert_refused(self.verify())

    def test_reordered_source_inventory_refuses(self):
        path = self.fixture / "thermal/summary.json"
        thermal = load(path)
        thermal["arm_sources"][1:3] = reversed(thermal["arm_sources"][1:3])
        save(path, thermal)
        self.refresh_envelope()
        self.assert_refused(self.verify())

    def test_serious_measurement_refuses_with_coherent_receipts(self):
        path = self.fixture / "thermal/measurement.log"
        path.write_text(path.read_text().replace("2096\tfair\t", "2096\tserious\t"))
        self.refresh_thermal()
        self.assert_refused(self.verify())

    def test_admissible_but_unmatched_decode_ranks_refuse(self):
        path = self.fixture / "thermal/measurement.log"
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(line.replace("\tfair\t", "\tnominal\t")
                                if not line.startswith("2120\t") else line for line in lines))
        self.refresh_thermal()
        self.assert_refused(self.verify())

    def test_six_second_bridge_refuses_even_when_declared_gap_free(self):
        path = self.fixture / "thermal/measurement.log"
        shifted = []
        for line in path.read_text().splitlines():
            epoch, state, marker = line.split("\t")
            if "qwen38-trial-1-off-" not in marker:
                epoch = str(int(epoch) + 6)
            shifted.append(f"{epoch}\t{state}\t{marker}\n")
        path.write_text("".join(shifted))
        phase_path = self.fixture / "benchmark/phase.log"
        shifted = []
        for line in phase_path.read_text().splitlines():
            fields = line.split("\t")
            if fields[1] != "1":
                fields[0] = str(int(fields[0]) + 6)
            shifted.append("\t".join(fields) + "\n")
        phase_path.write_text("".join(shifted))
        summary_path = self.fixture / "benchmark/summary.json"
        summary = load(summary_path)
        summary["identity"]["phase_log"].update(sha256=sha(phase_path), bytes=phase_path.stat().st_size)
        save(summary_path, summary)
        (summary_path.parent / "summary.json.sha256").write_text(f"{sha(summary_path)}  summary.json\n")
        self.refresh_thermal()
        thermal_path = self.fixture / "thermal/summary.json"
        thermal = load(thermal_path)
        thermal["telemetry_gaps"] = 0
        save(thermal_path, thermal)
        self.refresh_envelope()
        self.assert_refused(self.verify())


if __name__ == "__main__":
    unittest.main()
