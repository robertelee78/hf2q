#!/usr/bin/env python3
"""Isolated CLI consumers of typed, hash-bound Gemma transaction evidence."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CLI = Path(__file__).with_name("gemma_transaction_receipt.py")
SCALAR = "Gemma4 bounded prefill transaction complete"
INSTALLED = "Gemma4 installed prefills advanced in one aggregate-bounded transaction"
COLD = "Gemma4 cold stable cohort prefilled in one joint transaction"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def installed(rows=127, requests=4) -> bytes:
    return f' INFO engine: {INSTALLED} transaction="joint warm" requests={requests} advanced_tokens={rows} elapsed_ms=1\n'.encode()


def cold(boundary=336, cue=21, requests=3) -> bytes:
    return f" INFO engine::gemma_cold_stable_batch: {COLD} requests={requests} boundary_rows={boundary} cue_rows={cue} boundary_ms=194.355042 anchor_ms=6.432290999999999 cue_ms=73.738 elapsed_ms=274.525333\n".encode()


def scalar(rows=89, extra="") -> bytes:
    return f" INFO engine: {SCALAR} slot=0 advanced_tokens={rows} prompt_tokens=119 {extra}\n".encode()


class ReceiptCLI(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="gemma-transaction-")
        self.addCleanup(self.temporary.cleanup)
        # macOS's default temporary directory may itself use the /var symlink.
        self.root = Path(self.temporary.name).resolve()
        self.cohort = self.root / "cohort"
        self.cohort.mkdir()
        self.log = self.root / "server.log"
        self.delta = self.cohort / "server-log-delta.log"
        self.summary_path = self.cohort / "summary.json"
        self.rows = self.root / "transactions.rows"
        self.output = self.root / "transactions.json"
        self.phase = "four-slots"
        self.summary = {}
        self.prepare()

    def prepare(self, delta=None, before=b"server startup\n", after=b"", phase="four-slots"):
        self.phase = phase
        delta = installed() if delta is None else delta
        self.delta.write_bytes(delta)
        self.log.write_bytes(before + delta + after)
        baseline_raw = json.dumps({"bytes": len(before), "sha256": digest(before)}).encode()
        (self.cohort / "server-log-baseline.json").write_bytes(baseline_raw)
        files = {}
        for client in range(4 if phase == "four-slots" else 8):
            for kind in ("request", "response"):
                name = f"{kind}-{client}.json"
                raw = json.dumps({"fixture": kind, "client": client}).encode()
                (self.cohort / name).write_bytes(raw)
                files[name] = digest(raw)
        self.summary = {
            "status": "pass", "phase": phase,
            "clients": 4 if phase == "four-slots" else 8,
            "server_log_delta_sha256": digest(delta), "files_sha256": files,
            "server_log_baseline_sha256": digest(baseline_raw),
        }
        self.save_summary()

    def save_summary(self):
        self.summary_path.write_text(json.dumps(self.summary) + "\n")

    def invoke(self, **overrides):
        values = {"phase": self.phase, "log": self.log, "rows": self.rows,
                  "witness-log": self.delta, "witness-receipt": self.summary_path,
                  "output": self.output}
        values.update(overrides)
        args = [sys.executable, str(CLI)]
        for key, value in values.items():
            if value is not None:
                args.extend((f"--{key}", str(value)))
        return subprocess.run(args, capture_output=True, text=True, timeout=5)

    def rejected(self, diagnostic=None, **overrides):
        if self.output.is_file() and not self.output.is_symlink():
            self.output.unlink()
        result = self.invoke(**overrides)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        if diagnostic:
            self.assertIn(diagnostic, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(self.output.exists())

    def accepted(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.output.read_bytes())

    def test_installed_preserves_raw_rows_and_all_bindings(self):
        # CRLF, field order, and a final row without a newline remain unchanged.
        selected = scalar(4096).replace(b"\n", b"\r\n")
        delta = installed(127)
        tail = scalar(11).rstrip(b"\n")
        self.prepare(delta, before=b"unrelated requests=99 advanced_tokens=99999\n" + selected,
                     after=b"unrelated line\n" + tail)
        receipt = self.accepted()
        self.assertEqual(self.rows.read_bytes(), selected + delta + tail)
        self.assertEqual(receipt["rows_sha256"], digest(selected + delta + tail))
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["phase"], "four-slots")
        self.assertEqual(receipt["transaction_cap_rows"], 4096)
        self.assertEqual(receipt["max_transaction_rows"], 4096)
        self.assertEqual(receipt["multi_slot_transactions"], 1)
        self.assertEqual(receipt["nonaligned_transactions"], 2)
        self.assertEqual(receipt["typed_transactions"],
                         {"per_slot": 2, "installed_aggregate": 1, "cold_stable": 0})
        self.assertEqual(receipt["witness_typed_transactions"],
                         {"per_slot": 0, "installed_aggregate": 1, "cold_stable": 0})
        self.assertEqual(receipt["witness_multi_slot_transactions"], 1)
        self.assertEqual(receipt["witness_clients"], 4)
        for field, raw in (("server_log_sha256", self.log.read_bytes()),
                           ("witness_log_sha256", delta),
                           ("witness_receipt_sha256", self.summary_path.read_bytes()),
                           ("witness_rows_sha256", delta)):
            self.assertEqual(receipt[field], digest(raw))
        self.assertEqual(receipt["witness_files_sha256"], self.summary["files_sha256"])

    def test_cold_stable_reports_conservative_combined_bound(self):
        # Source-realistic failed-run line shape, but entirely synthetic witness.
        self.prepare(cold(), phase="eight-slots")
        receipt = self.accepted()
        self.assertEqual(receipt["max_transaction_rows"], 357)
        self.assertEqual(receipt["multi_slot_transactions"], 1)
        self.assertEqual(receipt["witness_clients"], 8)
        self.assertEqual(receipt["conditional_bound"], {
            "cold_stable_is_conservative_source_admission_bound": True,
            "cold_stable_is_independently_measured_gpu_forward_size": False,
            "cold_stable_transactions": 1,
        })
        self.assertIn("conservative source-admission bound",
                      receipt["transaction_row_semantics"]["cold_stable"])

    def test_numeric_fields_before_message_are_supported(self):
        self.prepare(f" INFO engine: requests=2 advanced_tokens=32 {INSTALLED}\n".encode())
        self.assertEqual(self.accepted()["max_transaction_rows"], 32)

    def test_scalar_only_never_satisfies_joint_even_with_requests(self):
        for extra in ("", "requests=4"):
            with self.subTest(extra=extra):
                self.prepare(scalar(extra=extra))
                self.rejected("no joint completion")

    def test_stale_earlier_joint_cannot_replace_designated_witness(self):
        self.prepare(scalar(), before=installed())
        self.rejected("designated cohort delta has no joint completion")

    def test_earlier_joint_copied_into_rebound_delta_fails_baseline_offset(self):
        earlier = installed()
        self.prepare(scalar(), before=earlier)
        self.delta.write_bytes(earlier)
        self.summary["server_log_delta_sha256"] = digest(earlier)
        self.save_summary()
        self.rejected("at its baseline offset")

    def test_changed_baseline_is_not_trusted_after_delta_hash_matches(self):
        self.prepare(cold())
        (self.cohort / "server-log-baseline.json").write_bytes(b"changed baseline")
        self.rejected("witness baseline hash")

    def test_witness_must_occur_in_full_log(self):
        self.prepare(cold())
        self.log.write_bytes(installed())
        self.rejected("witness baseline prefix")

    def test_empty_witness_cannot_pass(self):
        self.prepare(b"", before=installed())
        self.rejected("not retained in the full server log")

    def test_no_selected_completions(self):
        self.prepare(b"unrelated requests=4 advanced_tokens=100\n")
        self.rejected("no typed completion rows")

    def test_cap_inclusive_for_every_type_with_noncap_evidence(self):
        for maximum in (scalar(4096), installed(4096), cold(4095, 1)):
            with self.subTest(maximum=maximum):
                self.prepare(installed(1), before=maximum)
                self.assertEqual(self.accepted()["max_transaction_rows"], 4096)

    def test_4097_and_combined_overcap_rejected_for_every_type(self):
        for overcap in (scalar(4097), installed(4097), cold(4096, 1), cold(2048, 2049)):
            with self.subTest(overcap=overcap):
                self.prepare(installed(), before=overcap)
                self.rejected("exceeds 4096")
                self.assertIn(overcap, self.rows.read_bytes())

    def test_cap_only_requires_positive_noncap_transaction(self):
        for delta in (installed(4096), cold(4095, 1)):
            with self.subTest(delta=delta):
                self.prepare(delta)
                self.rejected("no positive non-cap-sized transaction")

    def test_joint_forms_reject_zero_or_one_requests_distinct_from_scalar(self):
        for builder in (installed, cold):
            for requests in (0, 1):
                with self.subTest(kind=builder.__name__, requests=requests):
                    self.prepare(builder(requests=requests))
                    self.rejected("must be positive" if requests == 0 else "joint completion needs requests >= 2")

    def test_all_row_components_must_be_positive(self):
        for delta in (scalar(0), installed(0), cold(0, 1), cold(1, 0)):
            with self.subTest(delta=delta):
                self.prepare(delta, before=installed())
                self.rejected("must be positive")

    def test_missing_malformed_and_duplicate_fields_by_type(self):
        forms = ((scalar(), ("advanced_tokens",)),
                 (installed(), ("requests", "advanced_tokens")),
                 (cold(), ("requests", "boundary_rows", "cue_rows")))
        for valid, names in forms:
            for name in names:
                token = next(token for token in valid.split() if token.startswith(name.encode() + b"="))
                for failure in ("missing", "duplicate", "negative", "fraction", "suffix", "empty", "quoted", "sign", "exponent"):
                    replacements = {
                        "missing": b"", "duplicate": token + b" " + token,
                        "negative": name.encode() + b"=-1", "fraction": name.encode() + b"=1.5",
                        "suffix": name.encode() + b"=2x", "empty": name.encode() + b"=",
                        "quoted": name.encode() + b'=\"2\"', "sign": name.encode() + b"=+2",
                        "exponent": name.encode() + b"=2e0",
                    }
                    with self.subTest(kind=valid, field=name, failure=failure):
                        self.prepare(valid.replace(token, replacements[failure]), before=installed())
                        self.rejected("missing" if failure == "missing" else
                                      "duplicate" if failure == "duplicate" else "malformed")

    def test_ambiguous_completion_row_fails(self):
        for delta in (installed().rstrip() + b" " + SCALAR.encode() + b"\n",
                      installed().rstrip() + b" " + INSTALLED.encode() + b"\n"):
            with self.subTest(delta=delta):
                self.prepare(delta)
                self.rejected("ambiguous completion type")

    def test_witness_summary_binding_rejects_wrong_values(self):
        for field, values in (("status", ("fail", None, True)),
                              ("phase", ("eight-slots", None)),
                              ("clients", (0, 1, 8, 4.0, True, "4", None)),
                              ("server_log_delta_sha256", ("0" * 64, None)),
                              ("server_log_baseline_sha256", ("0" * 64, None))):
            for value in values:
                with self.subTest(field=field, value=value):
                    self.prepare()
                    self.summary[field] = value
                    self.save_summary()
                    self.rejected("witness")

    def test_missing_required_witness_fields(self):
        for field in ("status", "phase", "clients", "server_log_delta_sha256",
                      "server_log_baseline_sha256", "files_sha256"):
            with self.subTest(field=field):
                self.prepare()
                del self.summary[field]
                self.save_summary()
                self.rejected("witness")

    def test_invalid_summary_json_or_shape(self):
        for raw in (b"{", b"[]", b"null", b"true", b'"pass"',
                    b'{"status":"fail","status":"pass"}',
                    b'{"files_sha256":{"request-0.json":"x","request-0.json":"y"}}'):
            with self.subTest(raw=raw):
                self.summary_path.write_bytes(raw)
                self.rejected()

    def test_retained_file_hash_checks_every_request_and_response(self):
        for name in sorted(self.summary["files_sha256"]):
            with self.subTest(name=name):
                self.prepare()
                (self.cohort / name).write_bytes(b"changed raw HTTP bytes")
                self.rejected("witness file hash does not match")

    def test_retained_mapping_is_complete_exact_and_relative(self):
        original = dict(self.summary["files_sha256"])
        variants = [None, [], {name: value for name, value in original.items() if name != "request-0.json"},
                    {name: value for name, value in original.items() if name != "response-3.json"}]
        for name in ("extra.json", "../request-0.json", "/request-0.json", "sub/request-0.json"):
            variants.append({**original, name: "0" * 64})
        for mapping in variants:
            with self.subTest(mapping=mapping):
                self.prepare()
                self.summary["files_sha256"] = mapping
                self.save_summary()
                self.rejected("exactly every request/response filename")

    def test_invalid_retained_hash_encoding(self):
        for value in (None, True, 123, "x" * 64, "a" * 63, "A" * 64):
            with self.subTest(value=value):
                self.prepare()
                self.summary["files_sha256"]["request-0.json"] = value
                self.save_summary()
                self.rejected("invalid witness file hash")

    def test_missing_and_nonregular_retained_files(self):
        for kind in ("missing", "directory", "fifo"):
            for name in ("request-0.json", "response-3.json"):
                with self.subTest(kind=kind, name=name):
                    path = self.cohort / name
                    raw = path.read_bytes()
                    path.unlink()
                    try:
                        if kind == "directory":
                            path.mkdir()
                        elif kind == "fifo":
                            os.mkfifo(path)
                        self.rejected("missing path" if kind == "missing" else "not a regular file")
                    finally:
                        if path.is_dir():
                            path.rmdir()
                        elif path.exists():
                            path.unlink()
                        path.write_bytes(raw)

    def test_symlinked_inputs_and_retained_files_rejected(self):
        for path in (self.log, self.delta, self.summary_path,
                     self.cohort / "request-0.json", self.cohort / "response-3.json"):
            with self.subTest(path=path.name):
                target = self.root / "symlink-target"
                path.rename(target)
                path.symlink_to(target)
                try:
                    self.rejected("symlink is not evidence")
                finally:
                    path.unlink()
                    target.rename(path)

    def test_symlinked_parent_directory_rejected(self):
        target = self.root / "real-cohort"
        self.cohort.rename(target)
        self.cohort.symlink_to(target, target_is_directory=True)
        self.rejected("symlink is not evidence")

    def test_output_paths_cannot_overwrite_inputs_or_each_other(self):
        raw = self.log.read_bytes()
        self.rejected("must not overwrite", rows=self.log)
        self.assertEqual(self.log.read_bytes(), raw)
        self.rejected("must not overwrite", output=self.log)
        self.assertEqual(self.log.read_bytes(), raw)
        self.rejected("must not overwrite", output=self.rows)
        os.link(self.log, self.rows)
        self.rejected("must not overwrite")
        self.assertEqual(self.log.read_bytes(), raw)

    def test_symlinked_or_directory_outputs_cannot_modify_targets(self):
        target = self.root / "unmodified"
        target.write_bytes(b"keep")
        for option in ("rows", "output"):
            for kind in ("symlink", "directory"):
                with self.subTest(option=option, kind=kind):
                    destination = self.root / f"bad-{option}-{kind}"
                    if kind == "symlink":
                        destination.symlink_to(target)
                    else:
                        destination.mkdir()
                    result = self.invoke(**{option: destination})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(target.read_bytes(), b"keep")

    def test_existing_receipt_with_missing_rows_can_be_regenerated(self):
        self.output.write_bytes(b"previous receipt")
        self.assertEqual(self.accepted()["multi_slot_transactions"], 1)

    def test_cli_requires_every_binding_and_valid_phase(self):
        for option in ("phase", "log", "rows", "witness-log", "witness-receipt", "output"):
            with self.subTest(option=option):
                self.rejected("required", **{option: None})
        self.rejected("invalid choice", phase="six-slots")


if __name__ == "__main__":
    unittest.main()
