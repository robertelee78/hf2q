#!/usr/bin/env python3
"""CPU-only consumer adversarial fixtures, never real-model acceptance evidence."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

import deepseek4_golden as golden


SHA = "a" * 64


def pipeline(origin="runtime_source"):
    return {"schema_version": 1, "pipeline_label": "consumer-fixture", "kernel_name": "fixture",
            "origin": origin, "runtime_source_sha256": SHA if origin == "runtime_source" else None,
            "embedded_metallib_sha256": SHA if origin == "precompiled_metallib" else None,
            "precise_fp32_math": True, "threadgroup_size_multiple_hint": False}


def anchor(tokens):
    # Structurally valid codec packet, not model/cache output. No test claims it is.
    data = bytearray(b"DSK4AIM1" + struct.pack("<6IQ", 1, len(tokens), len(tokens), 43, 9216, 0, 0))
    data.extend(struct.pack(f"<{len(tokens)}I", *tokens))
    for layer in range(43):
        data.extend(struct.pack("<2I7Q", layer, 0, *([0] * 7)))
    struct.pack_into("<Q", data, 32, len(data) + 32)
    data.extend(hashlib.sha256(data).digest())
    return bytes(data)


def fixture(root, route="one_shot", runs=1):
    root.mkdir(parents=True)
    tokens = [0] * 128
    logits = b"\0" * (golden.VOCAB * 4)
    logits_sha = hashlib.sha256(logits).hexdigest()
    top = [{"token_id": token, "f32_bits": 0} for token in range(5)]
    image = anchor(tokens)
    image_sha = hashlib.sha256(image).hexdigest()
    transcript = b"consumer unit fixture, not model proof\n"
    count = {"cooperative2": 2, "cooperative4": 4, "joint4": 4, "mixed": 4}.get(route, 1)
    payload = {"schedule": golden.expected_schedule("prompt128", route),
               "twin_schedule": golden.expected_schedule("prompt128", route, twin=True),
               "lanes": [], "twins": [], "files": [], "recovery": [], "diagnostic": []}
    run_root = root / "run-0"
    run_root.mkdir()
    for twin in (False, True):
        if twin and route not in ("cooperative2", "cooperative4", "joint4", "mixed"):
            continue
        for lane in range(count):
            lead = lane if route == "joint4" else int(route == "mixed" and lane == 1)
            steps = 1 if route == "mixed" and lane < 2 else 8
            entry = {"lane": lane, "prompt_tokens": 128, "lead_in_token_ids": [0] * lead,
                     "lead_in_text": "", "generated_token_ids": [0] * steps,
                     "generated_text": transcript.decode(), "prefill_logits_sha256": logits_sha,
                     "final_logits_sha256": logits_sha, "prefill_top_k": copy.deepcopy(top),
                     "final_top_k": copy.deepcopy(top), "anchor_sha256": image_sha,
                     "anchor_bytes": len(image), "anchor_position": 128, "final_position": 128 + lead + steps}
            if twin:
                entry["reference_lane"] = lane
            payload["twins" if twin else "lanes"].append(entry)
            prefix = f"{'twin-lane' if twin else 'lane'}-{lane}"
            endpoint_prefix = "twin-" if twin else ""
            for name, raw, kind, endpoint in (
                ("prefill-logits.f32le", logits, "logits", "prefill"),
                ("final-logits.f32le", logits, "logits", "final"),
                ("anchor.dsimg", image, "anchor", "prompt"),
                ("transcript.utf8", transcript, "transcript", "generated"),
            ):
                path = f"{prefix}/{name}"
                target = run_root / path
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(raw)
                payload["files"].append({"path": path, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                                         "kind": kind, "lane": lane, "endpoint": endpoint_prefix + endpoint})
    phases = {"prefill": 100.0, "decode": 50.0}
    if route == "mixed":
        phases.update(mixed_decode=25.0, mixed_prefill=90.0)
    report = {"schema": golden.REPORT_SCHEMA, "corpus_id": "prompt128", "route": route,
              "mode": "diagnostic" if route == "diagnostic" else "production", "corpus_sha256": SHA,
              "native_version": golden.NATIVE_VERSION,
              "resolved_routes": {"row_exact_matvec": True, "batched_attention_cores": True,
                                  "tail_rows_step": True, "prefill_max_rows": 2048, "graph_reorder": True,
                                  "prefill_layers_per_cb": 1 if route == "diagnostic" else 4,
                                  "decode_layers_per_cb": 1 if route == "diagnostic" else 2,
                                  "pipeline_identities": [pipeline()], "wrapper_prefill_max_rows": 2048},
              "runs": [{"payload": payload, "timings_ms": phases}], "medians_ms": phases.copy()}
    for index in range(1, runs):
        shutil.copytree(run_root, root / f"run-{index}")
        report["runs"].append(copy.deepcopy(report["runs"][0]))
    save(root, report)
    return report, {"token_ids": tokens}


def save(root, report):
    (root / "report.json").write_text(json.dumps(report, allow_nan=False))


def inventory(kind):
    return [{"arm": arm, "corpus_id": corpus, "route": route, "runs": runs,
             "binary": "candidate" if kind == "invariance" and arm.endswith("-B") else "baseline",
             "report_dir": f"{arm}/{corpus}/{route}", "report_sha256": SHA,
             "log": f"logs/{arm}-{corpus}-{route}.log", "log_sha256": SHA,
             "started_unix_ns": 1, "finished_unix_ns": 2, "reservation": "receipts/reservation.json"}
            for arm, corpus, route, runs in golden.observation_order(kind)]


class ConsumerEdges(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()

    def tearDown(self):
        self.temporary.cleanup()

    def consume(self, root, report, corpus, runs=1):
        save(root, report)
        return golden.validate_report(root, corpus, SHA, "prompt128", report["route"], runs, {SHA})

    def test_old_native_report_only_replays_against_its_original_build(self):
        root = self.root / "capture"
        report, corpus = fixture(root)
        old = golden.B1_NATIVE
        report["native_version"] = old[0]
        with self.assertRaisesRegex(golden.Refusal, "inputs/native"):
            self.consume(root, report, corpus)
        replay = golden.validate_report(root, corpus, SHA, "prompt128", "one_shot", 1, {SHA},
                                        native_version=old[0])
        self.assertEqual(replay["runs"][0]["payload"], report["runs"][0]["payload"])
        proof = {"schema": golden.BUILD_SCHEMA, "source": "a" * 40, "binary_sha256": SHA,
                 "native_version": old[0], "native_checksum": old[1],
                 "build": {"profile": "release", "target": "aarch64-apple-darwin", "features": ["default"],
                           "rustc": "rustc", "cargo": "cargo", "metal": "metal"},
                 "metallibs": [{"path": "/default.metallib", "sha256": SHA}]}
        with self.assertRaisesRegex(golden.Refusal, "wrong native dependency"):
            golden.validate_build(proof, SHA, proof["source"])
        proof["native_checksum"] = golden.NATIVE_CHECKSUM
        with self.assertRaisesRegex(golden.Refusal, "wrong native dependency"):
            golden.validate_build(proof, SHA, proof["source"], native=old)

    def test_actual_raw_mutation_is_not_hidden_by_reported_hash(self):
        root = self.root / "capture"
        report, corpus = fixture(root)
        path = root / "run-0/lane-0/final-logits.f32le"
        with path.open("r+b") as stream:
            stream.write(struct.pack("<f", 1.0))
        with self.assertRaisesRegex(golden.Refusal, "altered raw"):
            self.consume(root, report, corpus)

    def test_missing_and_extra_raw_outputs_are_refused(self):
        for case in ("missing", "extra", "empty-directory"):
            with self.subTest(case=case):
                root = self.root / case
                report, corpus = fixture(root)
                if case == "missing":
                    (root / "run-0/lane-0/anchor.dsimg").unlink()
                elif case == "extra":
                    (root / "run-0/unreported.bin").write_bytes(b"unreported")
                else:
                    (root / "run-0/unreported").mkdir()
                with self.assertRaises(golden.Refusal):
                    self.consume(root, report, corpus)

    def test_declared_extra_file_cannot_be_smuggled_into_inventory(self):
        root = self.root / "capture"
        report, corpus = fixture(root)
        raw = b"unbound"
        (root / "run-0/unbound.bin").write_bytes(raw)
        report["runs"][0]["payload"]["files"].append({"path": "unbound.bin", "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(), "kind": "logits", "lane": 0, "endpoint": "final"})
        with self.assertRaisesRegex(golden.Refusal, "extra/unbound"):
            self.consume(root, report, corpus)

    def test_path_escape_and_symlink_are_refused(self):
        for case in ("../outside.bin", "/outside.bin", "lane-0/../outside.bin", "lane-0//anchor.dsimg", "symlink"):
            with self.subTest(case=case):
                root = self.root / str(len(list(self.root.iterdir())))
                report, corpus = fixture(root)
                if case == "symlink":
                    path = root / "run-0/lane-0/anchor.dsimg"
                    destination = self.root / "outside.bin"
                    destination.write_bytes(path.read_bytes())
                    path.unlink()
                    path.symlink_to(destination)
                else:
                    report["runs"][0]["payload"]["files"][0]["path"] = case
                with self.assertRaises(golden.Refusal):
                    self.consume(root, report, corpus)

    def test_hash_and_topk_integer_bits_are_strict(self):
        for case in ("hash", "bits-float", "nan", "tie-order"):
            with self.subTest(case=case):
                root = self.root / case
                report, corpus = fixture(root)
                lane = report["runs"][0]["payload"]["lanes"][0]
                if case == "hash":
                    lane["anchor_sha256"] = "A" * 64
                elif case == "bits-float":
                    lane["final_top_k"][0]["f32_bits"] = 0.0
                elif case == "tie-order":
                    lane["final_top_k"][0], lane["final_top_k"][1] = lane["final_top_k"][1], lane["final_top_k"][0]
                else:
                    path = root / "run-0/lane-0/final-logits.f32le"
                    raw = struct.pack("<I", 0x7fc00000) + path.read_bytes()[4:]
                    path.write_bytes(raw)
                    lane["final_logits_sha256"] = hashlib.sha256(raw).hexdigest()
                    report["runs"][0]["payload"]["files"][1]["sha256"] = lane["final_logits_sha256"]
                with self.assertRaises(golden.Refusal):
                    self.consume(root, report, corpus)

    def test_endpoint_label_swap_is_refused_even_for_equal_vectors(self):
        root = self.root / "capture"
        report, corpus = fixture(root)
        report["runs"][0]["payload"]["files"][0]["endpoint"] = "final"
        with self.assertRaisesRegex(golden.Refusal, "association"):
            self.consume(root, report, corpus)

    def test_missing_lane_and_wrong_position_are_refused(self):
        for case in ("missing-lane", "position", "missing-twin"):
            with self.subTest(case=case):
                root = self.root / case
                report, corpus = fixture(root, "cooperative2")
                payload = report["runs"][0]["payload"]
                if case == "missing-lane":
                    payload["lanes"].pop()
                elif case == "missing-twin":
                    payload["twins"].pop()
                else:
                    payload["lanes"][1]["final_position"] += 1
                with self.assertRaises(golden.Refusal):
                    self.consume(root, report, corpus)

    def test_wrong_route_or_diagnostic_mode_is_refused(self):
        for case in ("wrong-route", "diagnostic-production"):
            with self.subTest(case=case):
                root = self.root / case
                report, corpus = fixture(root)
                if case == "wrong-route":
                    report["runs"][0]["payload"]["schedule"][0]["kind"] = "prompt"
                else:
                    report["mode"] = "diagnostic"
                with self.assertRaises(golden.Refusal):
                    self.consume(root, report, corpus)

    def test_diagnostic_requires_all_declared_layers_and_positions(self):
        root = self.root / "capture"
        report, corpus = fixture(root, "diagnostic")
        with self.assertRaisesRegex(golden.Refusal, "diagnostic layers/positions"):
            self.consume(root, report, corpus)

    def test_changed_corpus_digest_is_refused(self):
        root = self.root / "capture"
        report, corpus = fixture(root)
        report["corpus_sha256"] = "b" * 64
        with self.assertRaisesRegex(golden.Refusal, "changed report inputs"):
            self.consume(root, report, corpus)

    def test_production_anchor_checksum_and_token_ledger_are_checked(self):
        for case in ("checksum", "token-ledger"):
            with self.subTest(case=case):
                root = self.root / case
                report, corpus = fixture(root)
                path = root / "run-0/lane-0/anchor.dsimg"
                raw = bytearray(path.read_bytes())
                raw[40] ^= 1
                if case == "token-ledger":
                    raw[-32:] = hashlib.sha256(raw[:-32]).digest()
                path.write_bytes(raw)
                sha = hashlib.sha256(raw).hexdigest()
                payload = report["runs"][0]["payload"]
                payload["lanes"][0]["anchor_sha256"] = sha
                payload["files"][2]["sha256"] = sha
                with self.assertRaises(golden.Refusal):
                    self.consume(root, report, corpus)

    def test_five_run_payload_nondeterminism_is_refused(self):
        root = self.root / "capture"
        report, corpus = fixture(root, runs=5)
        payload = report["runs"][4]["payload"]
        # A valid UTF8 file and matching hash still cannot vary between runs.
        transcript = b"different consumer fixture\n"
        (root / "run-4/lane-0/transcript.utf8").write_bytes(transcript)
        payload["lanes"][0]["generated_text"] = transcript.decode()
        payload["files"][3].update(bytes=len(transcript), sha256=hashlib.sha256(transcript).hexdigest())
        with self.assertRaisesRegex(golden.Refusal, "nondeterministic"):
            self.consume(root, report, corpus, 5)

    def test_changed_timings_with_identical_raw_payloads_are_accepted(self):
        a, b = self.root / "a", self.root / "b"
        report_a, corpus = fixture(a)
        report_b, _ = fixture(b)
        report_b["runs"][0]["timings_ms"] = {"prefill": 143.0, "decode": 70.0}
        report_b["medians_ms"] = {"prefill": 143.0, "decode": 70.0}
        self.consume(a, report_a, corpus)
        self.consume(b, report_b, corpus)
        golden.compare_runs(a / "run-0", report_a["runs"][0], b / "run-0", report_b["runs"][0])

    def test_bad_or_nonfinite_timings_and_forged_medians_are_refused(self):
        for bad in (0, -1, True, float("inf"), float("nan")):
            with self.subTest(bad=bad), self.assertRaises(golden.Refusal):
                golden.timing_gate([100] * 5, [100] * 5, [bad] * 5)
        root = self.root / "capture"
        report, corpus = fixture(root)
        report["medians_ms"]["decode"] = 99.0
        with self.assertRaisesRegex(golden.Refusal, "medians"):
            self.consume(root, report, corpus)

    def test_native_pipeline_origin_is_bound_not_guessed(self):
        golden.validate_pipelines([pipeline("precompiled_metallib")], {SHA})
        golden.validate_pipelines([pipeline()], {SHA})
        for identity, hashes in ((pipeline("precompiled_metallib"), {"b" * 64}),
                                 ({**pipeline(), "embedded_metallib_sha256": SHA}, {SHA}),
                                 ({**pipeline(), "runtime_source_sha256": None}, {SHA})):
            with self.subTest(identity=identity), self.assertRaises(golden.Refusal):
                golden.validate_pipelines([identity], hashes)

    def test_inventory_omission_duplication_and_interleaving_are_refused(self):
        for case in ("omission", "extra", "wrong-corpus", "consecutive-baselines"):
            with self.subTest(case=case):
                kind = "invariance" if case == "consecutive-baselines" else "capture"
                entries = inventory(kind)
                if case == "omission":
                    entries.pop()
                elif case == "extra":
                    entries.append(copy.deepcopy(entries[0]))
                elif case == "wrong-corpus":
                    entries[0]["corpus_id"] = "prompt9000"
                else:
                    entries[2], entries[3] = entries[3], entries[2]
                with self.assertRaises(golden.Refusal):
                    golden.validate_inventory(kind, entries)

    def test_compare_cli_does_not_accept_a_partial_or_compact_capture(self):
        a, b = self.root / "a", self.root / "b"
        for root in (a, b):
            root.mkdir()
            (root / "manifest.json").write_text(json.dumps({"schema": golden.WINDOW_SCHEMA, "kind": "capture",
                "envelope": {}, "observations": inventory("capture")[:-1], "result": {"equal": True}}))
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = golden.main(["compare", str(a), str(b)])
        self.assertEqual(status, 1)
        self.assertIn("missing/extra route/corpus", stderr.getvalue())

    def test_same_binary_identity_mismatch_and_receipt_noise(self):
        left = {"model": {"sha256": golden.MODEL_SHA, "bytes": golden.MODEL_BYTES, "proof": {"method": "full-hash"}},
                "corpus_sha256": SHA, "host": {"host_uuid": "fixture"}, "native_version": golden.NATIVE_VERSION,
                "native_checksum": golden.NATIVE_CHECKSUM, "started_unix_ns": 1,
                "binaries": {"baseline": {"sha256": SHA, "build": {"source": "a" * 40,
                    "native_version": golden.NATIVE_VERSION, "native_checksum": golden.NATIVE_CHECKSUM,
                    "build": {"profile": "release"}, "metallibs": [{"path": "/a.metallib", "sha256": SHA}]},
                                          "dynamic_dependencies": "a:\n\t/usr/lib/libSystem.B.dylib\n"}}}
        right = copy.deepcopy(left)
        right["started_unix_ns"] = 999
        right["model"]["proof"] = {"method": "stat-bound-receipt", "receipt_sha256": "b" * 64}
        right["binaries"]["baseline"]["dynamic_dependencies"] = "b:\n\t/usr/lib/libSystem.B.dylib\n"
        right["binaries"]["baseline"]["build"]["metallibs"][0]["path"] = "/b.metallib"
        golden.require_same_binary(left, right)
        right["binaries"]["baseline"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(golden.Refusal, "same-binary"):
            golden.require_same_binary(left, right)

    def test_one_sided_timing_boundaries_and_speedups(self):
        self.assertTrue(golden.timing_gate([100] * 5, [100] * 5, [102] * 5)["passed"])
        self.assertFalse(golden.timing_gate([100] * 5, [100] * 5, [102.000001] * 5)["passed"])
        # A/A noise=10%; pooled baseline median=105; 115.5 is exactly +10%.
        self.assertTrue(golden.timing_gate([100] * 5, [110] * 5, [115.5] * 5)["passed"])
        self.assertFalse(golden.timing_gate([100] * 5, [110] * 5, [115.500001] * 5)["passed"])
        self.assertTrue(golden.timing_gate([100] * 5, [100] * 5, [1] * 5)["passed"])

    def test_mixed_decode_before_prefill_and_joint_unequal_positions(self):
        for route, change in (("mixed", "order"), ("joint4", "positions"), ("serial", "wrapper-plan")):
            with self.subTest(route=route):
                events = golden.expected_schedule("prompt128", route)
                bad = copy.deepcopy(events)
                if change == "order":
                    index = next(i for i, e in enumerate(bad) if e["kind"] == "joint_decode")
                    bad[index], bad[index + 1] = bad[index + 1], bad[index]
                elif change == "positions":
                    index = next(i for i, e in enumerate(bad) if e["kind"] == "joint_decode")
                    bad[index]["positions"] = [128] * 4
                else:
                    bad[0]["wrapper_dispatch_plan"][0]["rows"] -= 1
                with self.assertRaises(golden.Refusal):
                    golden.validate_events(bad, events)

    def test_duplicate_json_keys_and_nonfinite_literals_are_refused(self):
        for raw in ('{"sha256":"a","sha256":"b"}', '{"time":NaN}', '{"time":Infinity}'):
            with self.subTest(raw=raw), self.assertRaises(golden.Refusal):
                golden.decode_json(raw)

    def test_model_receipt_cannot_hide_changed_file_or_unverified_origin(self):
        identity = {"path": "/model.gguf", "device": 1, "inode": 2, "size": golden.MODEL_BYTES,
                    "mtime_ns": 3_123_456_789, "ctime_ns": 4_987_654_321}
        receipt = {"schema_version": 1, "path": "/model.gguf", "sha256": golden.MODEL_SHA,
                   "file_snapshot": f"1:2:{golden.MODEL_BYTES}:3:4", "content_hash_verified": True,
                   "run_verification": "cached_unchanged_file"}
        proof = {"schema": golden.MODEL_PROOF_SCHEMA, "sha256": golden.MODEL_SHA, "bytes": golden.MODEL_BYTES,
                 "file_identity": identity, "origin": {"receipt_path": "/receipt.json", "receipt_sha256": SHA,
                 "receipt": receipt, "canonical_run": 1, "canonical_manifest_sha256": SHA, "admission": "fixture"}}
        for case in ("changed-nanoseconds", "original-snapshot", "unverified"):
            with self.subTest(case=case):
                bad = copy.deepcopy(proof)
                if case == "changed-nanoseconds":
                    bad["file_identity"]["mtime_ns"] += 1
                elif case == "original-snapshot":
                    bad["origin"]["receipt"]["file_snapshot"] = f"1:99:{golden.MODEL_BYTES}:3:4"
                else:
                    bad["origin"]["receipt"]["content_hash_verified"] = False
                with self.assertRaises(golden.Refusal):
                    golden.validate_model_proof(bad, identity)

    def test_expired_or_unagreed_reservation_cannot_authorize_a_window(self):
        receipt = {"schema": "vox.room.op/1", "type": "claim", "status": "posted", "outcome": "applied",
                   "ok": True, "entry_hash": "fixture-acquisition",
                   "resource": "Studio-B1-golden-window", "session": "fixture-session", "room": "fixture-room",
                   "unagreed": [], "state": {"resource": "Studio-B1-golden-window", "state": "held", "mine": True,
                   "owner_session": "fixture-session", "acquisition": "fixture-acquisition", "since_millis": 1, "expires_millis": 5}}
        for case in ("expired", "unagreed", "wrong-owner"):
            with self.subTest(case=case):
                bad = copy.deepcopy(receipt)
                if case == "unagreed":
                    bad["unagreed"] = ["fixture-peer"]
                elif case == "wrong-owner":
                    bad["state"]["owner_session"] = "other-session"
                with self.assertRaises(golden.Refusal):
                    golden.validate_reservation(bad, "fixture-session", 5_000_000 if case == "expired" else 2_000_000)

    def test_retried_winning_claim_uses_authentic_renewed_lease(self):
        receipt = {"schema": "vox.room.op/1", "type": "claim", "status": "already-posted", "outcome": "applied",
                   "ok": True, "entry_hash": "fixture-acquisition", "resource": "Studio-B1-golden-window",
                   "session": "fixture-session", "room": "fixture-room", "unagreed": [],
                   "state": {"resource": "Studio-B1-golden-window", "state": "held", "mine": True,
                             "owner_session": "fixture-session", "acquisition": "fixture-acquisition",
                             "since_millis": 1, "expires_millis": 10}}
        golden.validate_reservation(receipt, "fixture-session", 6_000_000, 9_000_000)
        for case in ("expired", "different-claim", "lost", "renew-only", "unagreed", "wrong-owner"):
            with self.subTest(case=case):
                bad = copy.deepcopy(receipt)
                if case == "expired":
                    bad["state"]["expires_millis"] = 8
                elif case == "different-claim":
                    bad["entry_hash"] = "another-claim"
                elif case == "lost":
                    bad["outcome"] = "lost"
                elif case == "renew-only":
                    bad["type"] = "renew"
                elif case == "unagreed":
                    bad["unagreed"] = ["fixture-peer"]
                else:
                    bad["state"]["owner_session"] = "another-session"
                with self.assertRaises(golden.Refusal):
                    golden.validate_reservation(bad, "fixture-session", 6_000_000, 9_000_000)

    def test_changed_token_digest_and_floating_token_id_are_refused(self):
        for case in ("digest", "float"):
            with self.subTest(case=case):
                tokens = [0] * 128
                entry = {"id": "prompt128", "token_ids": tokens,
                         "token_ids_sha256": golden.token_digest(tokens), "source_sha256": SHA}
                if case == "digest":
                    entry["token_ids"][0] = 1
                else:
                    entry["token_ids"][0] = 0.0
                corpus = {"schema": golden.CORPUS_SCHEMA, "model_sha256": golden.MODEL_SHA,
                          "model_bytes": golden.MODEL_BYTES, "context_capacity": 9216, "generation_steps": 8,
                          "corpora": [entry, {}, {}, {}]}
                with self.assertRaises(golden.Refusal):
                    golden.validate_corpus(corpus)

    def test_actual_4096_wrapper_cap_is_not_confused_with_explicit_matrix_cap(self):
        expected = golden.expected_schedule("prompt9000", "serial", wrapper_cap=4096)
        observed = copy.deepcopy(expected)
        observed[0]["wrapper_dispatch_plan"] = [
            {"kind": "prefill", "position": 0, "rows": 4096},
            {"kind": "prefill", "position": 4096, "rows": 4096},
            {"kind": "prefill", "position": 8192, "rows": 808}]
        golden.validate_events(observed, expected)

    def test_recovery_eight_token_tail_requires_one_actual_rows_step(self):
        expected = golden.expected_schedule("agentic", "sequential")
        observed = copy.deepcopy(expected)
        observed[-1]["wrapper_dispatch_plan"] = [
            {"kind": "rows_step", "position": 6676, "rows": 8}]
        golden.validate_events(observed, expected)
        observed[-1]["wrapper_dispatch_plan"] = [
            {"kind": "rows_step", "position": 6676, "rows": 4},
            {"kind": "rows_step", "position": 6680, "rows": 4}]
        with self.assertRaisesRegex(golden.Refusal, "schedule"):
            golden.validate_events(observed, expected)


class RecoveryEdges(unittest.TestCase):
    def test_recovery_without_original_model_receipt_refuses_before_hash_or_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "output"
            argv = ["capture", "--recover-seal", str(root / "seal.json"), "--model", str(root / "missing-model"),
                    "--corpus", str(root / "corpus.json"), "--output", str(output),
                    "--reservation", str(root / "claim.json"), "--reservation-session", "fixture-session",
                    "--timeout", "1800", "--binary", str(root / "binary"), "--source", "a" * 40,
                    "--build-proof", str(root / "build.json")]
            error = io.StringIO()
            with contextlib.redirect_stderr(error):
                self.assertEqual(golden.main(argv), 1)
            self.assertIn("requires the original --model-proof", error.getvalue())
            self.assertFalse(output.exists())

    def test_original_claim_and_linked_renewals_cover_only_continuous_ownership(self):
        claim = {"schema": "vox.room.op/1", "type": "claim", "status": "posted", "outcome": "applied",
                 "ok": True, "entry_hash": "fixture-acquisition", "room": "fixture-room",
                 "resource": "Studio-B1-golden-window", "session": "fixture-session", "unagreed": [],
                 "state": {"resource": "Studio-B1-golden-window", "state": "held", "mine": True,
                           "owner_fp": "fixture-owner", "owner_session": "fixture-session",
                           "acquisition": "fixture-acquisition", "since_millis": 1000,
                           "expires_millis": 11000, "ttl_secs": 10}}
        first = copy.deepcopy(claim)
        first.update(type="renew", entry_hash="renewal-one")
        del first["unagreed"]
        first["state"]["expires_millis"] = 15000
        second = copy.deepcopy(first)
        second.update(entry_hash="renewal-two")
        second["state"]["expires_millis"] = 23000
        bundle = {"schema": golden.RESERVATION_SCHEMA, "claim": claim, "renewals": [first, second]}
        golden.validate_reservation(bundle, "fixture-session", 20_000_000_000, 22_000_000_000)
        for case in ("gap", "acquisition", "room", "owner", "unagreed-original", "expired", "reordered"):
            with self.subTest(case=case):
                bad = copy.deepcopy(bundle)
                if case == "gap":
                    bad["renewals"][0]["state"]["expires_millis"] = 25000
                elif case == "acquisition":
                    bad["renewals"][1]["state"]["acquisition"] = "reacquired"
                elif case == "room":
                    bad["renewals"][1]["room"] = "other-room"
                elif case == "owner":
                    bad["renewals"][1]["state"]["owner_fp"] = "other-owner"
                elif case == "unagreed-original":
                    bad["claim"]["unagreed"] = ["fixture-peer"]
                elif case == "expired":
                    bad["renewals"] = [first]
                else:
                    bad["renewals"].reverse()
                with self.assertRaises(golden.Refusal):
                    golden.validate_reservation(bad, "fixture-session", 20_000_000_000, 22_000_000_000)

    def test_sealed_bounds_cannot_masquerade_as_precise_legacy_observations(self):
        entries = []
        for arm, corpus, route, runs in golden.observation_order("capture"):
            entries.append({"arm": arm, "corpus_id": corpus, "route": route, "runs": runs, "binary": "baseline",
                            "report_dir": f"{arm}/{corpus}/{route}", "report_sha256": SHA,
                            "log": f"logs/{arm}-{corpus}-{route}.log", "log_sha256": SHA,
                            "reservation": "receipts/claim.json", "started_unix_ns": 1, "finished_unix_ns": 2})
        del entries[0]["started_unix_ns"], entries[0]["finished_unix_ns"]
        entries[0]["sealed_interval"] = "receipts/recovery-seal.json"
        with self.assertRaises(golden.Refusal):
            golden.validate_inventory("capture", entries)
        golden.validate_inventory("capture", entries, recovered_count=1)
        golden.validate_inventory("capture", entries[:1], recovered_count=1, partial=True)
        entries[0]["arm"] = "B"
        with self.assertRaises(golden.Refusal):
            golden.validate_inventory("capture", entries[:1], recovered_count=1, partial=True)

    def test_recovery_requires_actual_successful_execution_log_not_report_presence(self):
        import deepseek4_golden_recovery as recovery
        good = (f"test {golden.TEST} ... ok\n"
                "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 5 filtered out; finished in 1.25s\n").encode()
        recovery.successful_log(golden, good)
        recovery.successful_log(golden, good.replace(b"... ok", b"... [DUMP] layer state\nok"))
        for raw in (b"", f"test {golden.TEST} ... ".encode(), good.replace(b"1 passed", b"0 passed"),
                    good.replace(golden.TEST.encode(), b"another_test")):
            with self.subTest(raw=raw):
                with self.assertRaises(golden.Refusal):
                    recovery.successful_log(golden, raw)

    def test_checkpoint_retains_last_completed_observation_before_next_launch(self):
        import deepseek4_golden_recovery as recovery
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = {"observations": [{"arm": "A", "route": "serial"}], "result": None}
            recovery.checkpoint(golden, root, manifest)
            self.assertEqual(golden.load_json(root / "checkpoint.json"), manifest)
            manifest["observations"].append({"arm": "A", "route": "one_shot"})
            recovery.checkpoint(golden, root, manifest)
            self.assertEqual(golden.load_json(root / "checkpoint.json"), manifest)
            self.assertFalse((root / "checkpoint.json.tmp").exists())


class FrozenGoldenEdges(unittest.TestCase):
    """Small metadata consumers only; actual CLI replay still requires raw captures."""

    def snapshot(self):
        identity = {
            "source": "a" * 40, "binary_sha256": SHA, "model_sha256": golden.MODEL_SHA,
            "model_bytes": golden.MODEL_BYTES, "corpus_sha256": SHA,
            "native_version": golden.NATIVE_VERSION, "native_checksum": golden.NATIVE_CHECKSUM,
            "build": {"profile": "release"}, "metallib_sha256": [SHA],
            "build_identity_sha256": SHA, "host": {"macos": "consumer fixture"},
            "host_identity_sha256": SHA,
        }
        entries = []
        for corpus, route in golden.INVENTORY:
            phases = ("prefill", "decode", "mixed_decode", "mixed_prefill") if route == "mixed" else ("prefill", "decode")
            entries.append({
                "corpus_id": corpus, "route": route,
                "mode": "diagnostic" if route == "diagnostic" else "production",
                "resolved_routes": {"wrapper_prefill_max_rows": 2048},
                "payload": {
                    "lanes": [{"final_logits_sha256": SHA, "anchor_sha256": SHA,
                               "generated_token_ids": [3, 7]}],
                    "diagnostic": [{"sha256": SHA}] if route == "diagnostic" else [],
                },
                "medians_ms": {phase: {"A": 100.0, "B": 110.0} for phase in phases},
            })
        return {"schema": golden.GOLDEN_SCHEMA, "identity": identity, "entries": entries,
                "capture_manifest_sha256": SHA,
                "scope": "Frozen numerical drift detector; not same-window performance acceptance."}

    def test_new_binary_and_timings_do_not_replace_the_live_performance_gate(self):
        expected = self.snapshot()
        actual = copy.deepcopy(expected)
        actual["identity"].update(source="b" * 40, binary_sha256="b" * 64)
        actual["capture_manifest_sha256"] = "b" * 64
        for entry in actual["entries"]:
            for phase in entry["medians_ms"]:
                entry["medians_ms"][phase] = {"A": 200.0, "B": 300.0}
        result = golden.compare_frozen(expected, actual)
        self.assertTrue(result["payload_equal"])
        self.assertIn("performance remains required", result["scope"])

    def test_each_frozen_numerical_payload_remains_binding(self):
        for kind in ("logits", "transcript", "anchor", "diagnostic"):
            with self.subTest(kind=kind):
                expected = self.snapshot()
                actual = copy.deepcopy(expected)
                index = next(i for i, item in enumerate(actual["entries"]) if item["route"] == "diagnostic") if kind == "diagnostic" else 0
                payload = actual["entries"][index]["payload"]
                if kind == "diagnostic":
                    payload["diagnostic"][0]["sha256"] = "b" * 64
                elif kind == "transcript":
                    payload["lanes"][0]["generated_token_ids"][1] = 8
                else:
                    payload["lanes"][0]["final_logits_sha256" if kind == "logits" else "anchor_sha256"] = "b" * 64
                with self.assertRaisesRegex(golden.Refusal, "drift"):
                    golden.compare_frozen(expected, actual)

    def test_missing_extra_duplicate_and_reordered_frozen_cases_are_refused(self):
        for kind in ("missing", "extra", "duplicate", "reordered"):
            with self.subTest(kind=kind):
                expected = self.snapshot()
                actual = copy.deepcopy(expected)
                if kind == "missing":
                    actual["entries"].pop()
                elif kind == "extra":
                    actual["entries"].append(copy.deepcopy(actual["entries"][0]))
                elif kind == "duplicate":
                    actual["entries"][1] = copy.deepcopy(actual["entries"][0])
                else:
                    actual["entries"][0], actual["entries"][1] = actual["entries"][1], actual["entries"][0]
                with self.assertRaises(golden.Refusal):
                    golden.compare_frozen(expected, actual)

    def test_frozen_host_native_corpus_and_metallib_changes_require_recapture(self):
        for field in ("host_identity_sha256", "native_checksum", "corpus_sha256", "build_identity_sha256", "metallib_sha256"):
            with self.subTest(field=field):
                expected = self.snapshot()
                actual = copy.deepcopy(expected)
                actual["identity"][field] = ["b" * 64] if field == "metallib_sha256" else "b" * 64
                with self.assertRaisesRegex(golden.Refusal, "recapture"):
                    golden.compare_frozen(expected, actual)

    def test_freeze_cli_preserves_existing_reviewed_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "golden.json"
            original = b"reviewed bytes\n"
            output.write_bytes(original)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                result = golden.main(["freeze", str(root / "missing-capture"), str(output)])
            self.assertEqual(result, 1)
            self.assertIn("already exists", stderr.getvalue())
            self.assertEqual(output.read_bytes(), original)

    def test_freeze_and_check_cli_never_accept_partial_raw_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            capture = root / "capture"
            capture.mkdir()
            (capture / "manifest.json").write_text(json.dumps({
                "schema": golden.WINDOW_SCHEMA, "kind": "capture", "envelope": {},
                "observations": inventory("capture")[:-1], "result": {"equal": True},
            }))
            expected = root / "expected.json"
            expected.write_text(json.dumps(self.snapshot()))
            for command, target in (("freeze", root / "new.json"), ("check-golden", expected)):
                with self.subTest(command=command), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(golden.main([command, str(capture), str(target)]), 1)
            self.assertFalse((root / "new.json").exists())


    def test_export_inside_capture_is_refused_without_modifying_input(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory).resolve()
            output = capture / "golden.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                result = golden.main(["freeze", str(capture), str(output)])
            self.assertEqual(result, 1)
            self.assertIn("outside the capture tree", stderr.getvalue())
            self.assertEqual(list(capture.iterdir()), [])

    def test_frozen_build_identity_ignores_paths_but_not_compiler_or_metallib(self):
        first = {
            "native_version": golden.NATIVE_VERSION, "native_checksum": golden.NATIVE_CHECKSUM,
            "build": {"profile": "release", "metal": "Apple metal fixture\nTarget: air64\nInstalledDir: /first"},
            "metallibs": [{"path": "/first/default.metallib", "sha256": SHA}],
        }
        relocated = copy.deepcopy(first)
        relocated["build"]["metal"] = "Apple metal fixture\nTarget: air64\nInstalledDir: /second"
        relocated["metallibs"][0]["path"] = "/second/default.metallib"
        public, expected = golden.frozen_build_identity(first)
        other_public, actual = golden.frozen_build_identity(relocated)
        self.assertEqual((public, expected), (other_public, actual))
        self.assertNotIn("InstalledDir", public["metal"])
        for kind in ("compiler", "metallib"):
            with self.subTest(kind=kind):
                changed = copy.deepcopy(relocated)
                if kind == "compiler":
                    changed["build"]["metal"] = "Different compiler\nTarget: air64\nInstalledDir: /second"
                else:
                    changed["metallibs"][0]["sha256"] = "b" * 64
                self.assertNotEqual(golden.frozen_build_identity(changed)[1], expected)


if __name__ == "__main__":
    unittest.main()
