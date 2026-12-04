"""Deterministic ordinary CPU strictQ1 integrity cases, NOT Native qualification.

All evidence is private to TemporaryDirectory. These tests exercise real reader
and comparison paths, not source text, wiring, mocks, or qualification booleans.
"""
import copy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from c2_controller_state_core import (ControllerStores, KINDS, PREFIX,
    controller_core, debug_mixed, expected_inventory, saved_restore)
from c2_matrix_plans import state


class LauncherSourceClosure(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="hf2q-launch-source-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        compiled, runtime = self.root / "compiled", self.root / "external-runtime"
        compiled.mkdir()
        runtime.mkdir()
        def source(path):
            path.write_bytes(b"# CPU-only source closure fixture; never executed\n")
            return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        self.controller = source(compiled / "claim.py")
        self.outer = source(runtime / "native_outer.py")
        self.compiled_sources = {
            "schema": "hf2q.private.c2-diagnostic-source-manifest.v1",
            "source_commit": "a" * 40, "root": str(compiled),
            "file_sha256": {self.controller["path"]: self.controller["sha256"]},
        }
        path = self.root / "source-manifest.json"
        path.write_text(json.dumps(self.compiled_sources))
        self.review = {
            "source_manifest": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            "claim_controller": self.controller, "native_outer": self.outer,
        }
        files = {self.controller["path"]: self.controller["sha256"],
                 self.outer["path"]: self.outer["sha256"]}
        self.prepared_pairs = [({}, {"file_sha256": dict(files)}, {}, {}) for _ in range(2)]

    def test_external_outer_joins_both_prepared_closures_without_entering_compiled_manifest(self):
        from c2_controller_state_launch import reviewed_launcher_sources_checked
        sources = reviewed_launcher_sources_checked(self.review, self.prepared_pairs)
        self.assertEqual(sources, self.compiled_sources)
        self.assertNotIn(self.outer["path"], sources["file_sha256"])
        self.assertTrue(all(Path(path).is_relative_to(sources["root"]) for path in sources["file_sha256"]))

    def test_either_actual_role_missing_or_mismatching_outer_is_refused(self):
        from c2_controller_state_launch import reviewed_launcher_sources_checked
        for role in range(2):
            for mismatch in (False, True):
                with self.subTest(role=role, mismatch=mismatch):
                    pairs = copy.deepcopy(self.prepared_pairs)
                    if mismatch:
                        pairs[role][1]["file_sha256"][self.outer["path"]] = "0" * 64
                    else:
                        del pairs[role][1]["file_sha256"][self.outer["path"]]
                    with self.assertRaisesRegex(ValueError, "complete prepared runtime closure"):
                        reviewed_launcher_sources_checked(self.review, pairs)

    def test_prepared_runtime_cannot_replace_compiled_claim_controller(self):
        from c2_controller_state_launch import reviewed_launcher_sources_checked
        changed = copy.deepcopy(self.review)
        changed["claim_controller"] = self.outer
        with self.assertRaisesRegex(ValueError, "compiled source closure"):
            reviewed_launcher_sources_checked(changed, self.prepared_pairs)


class ControllerEvidenceFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="hf2q-controller-reader-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.identity = {"family": "Qwen38", "binary_sha256": "1" * 64}
        self.actual = dict(packet_sha256="2" * 64, nonce="3" * 64, output_root=str(self.root),
            actual_binary_sha256="1" * 64, composition_sha256="4" * 64,
            independent_review_sha256="5" * 64,
            opened_model=dict(device=1, inode=2, bytes=3, mtime=4, mtime_ns=5, ctime=6, ctime_ns=7),
            observed_model_opens=1, required_model_opens=1, device_registry_id=8,
            queue_identity=9, model_instance=10, provenance="IndependentRootReviewedComposition")
        self.registration = self.put("registration.json", {"test_only": "ordinary CPU fixture"})
        self.owner = self.put("owner.json", {"test_only": "not hardware authority"})
        self.prefix = self.put("prefix.json", [10, 11])
        self.observations = {}
        for turn in range(2):
            for lane in range(4):
                ticket = f"fixture-{lane}-{turn}"
                prompt = [10 + lane, 11 + lane]
                self.observations[ticket] = dict(cell=[lane, turn], ticket=ticket,
                    generation=turn * 4 + lane + 1,
                    prepared=dict(prompt=prompt, transactions=[]),
                    terminal=dict(request_sha256="a" * 64, slot=lane, decisions=[12 + lane],
                                  generated=[12 + lane], finish_reason="length", native_step=1),
                    published_completion_tokens=1, raw_decisions=[12 + lane],
                    actual_routes=["ordinary"], actual_gpu_argmax=[], gpu_frozen_selector_used=False)
        self.config = dict(schema=PREFIX + "config.v1", execution_approved=True,
            owner_decision=self.owner, registration=self.registration, identity=self.identity,
            creation_cell=[0, 0], restore_cell=[0, 1], checkpoint_prefix=self.prefix,
            limits=dict(events=32, readback_bytes=100_000_000, live_bytes=100_000_000,
                        disk_bytes=100_000_000))
        self.config_binding = self.put("config.json", self.config)
        self.packet = dict(identity=self.identity, owner_decision=self.owner, registration=self.registration,
            selected_cell=[0, 1], output=str(self.root), mode="replay", arm="resumed",
            keep=4, payload_limit=100_000_000, controller_state=self.config_binding)
        self.events = []
        for kind, call in [("AnchorImage", None), ("RestoreBefore", None), ("RestoreAfter", None),
                           ("MixedBefore", None), ("DecodeService", 1), ("SettlementBefore", None),
                           ("SettlementAfter", None), ("DecodeService", 2), ("PrefillAfter", None)]:
            self.events.append(self.event(kind, call))
        self.mixed = dict(sequence_ordinal=2, prefill=dict(slot=1, scheduler_generation=23),
            decode=[dict(slot=0, scheduler_generation=22)], prefill_first=False, actual_calls=2,
            succeeded=True, completed_services=[1, 2], progress_log_required=True,
            before_prefill=dict(event_ordinal=7, shared_cut=True, no_intervening_native_or_ledger_work=True))
        joins = []
        for ticket, observed in self.observations.items():
            joins.append(dict(ticket=ticket, lane=observed["cell"][0], turn=observed["cell"][1],
                              slot=observed["terminal"]["slot"], native_generation=observed["generation"]))
        self.index = dict(schema=PREFIX + "index.v1", config=self.config_binding,
            identity=self.identity, scope_acquisition=self.actual, registration=self.registration,
            checkpoint_prefix=self.prefix, creation_cell=[0, 0], restore_cell=[0, 1], events=self.events,
            mixed=self.mixed, admission_joins=joins,
            required_obligations=dict(creation_cell=[0, 0], restore_cell=[0, 1], kinds=list(KINDS),
                                     min_calls=2, max_calls=4, all_physical_slots=[0, 1, 2, 3]),
            complete=True, peak_live_bytes=1_000_000, readback_bytes=1_000_000,
            disk_bytes=1_000_000, whole_c2_pass=False)
        publications = []
        for ticket, observed in self.observations.items():
            lane, turn = observed["cell"]
            selected = lane == 0
            cursor = 3 if selected and turn == 0 else 2
            committed = (copy.deepcopy(self.events[6]["anchor_publication"]) if selected and turn == 1 else
                         dict(origin=7 + lane, epoch=1 + turn, poisoned=False, committed=[], pending=None))
            if selected and turn == 0:
                committed["committed"] = [copy.deepcopy(self.events[5]["anchor_publication"]["committed"][0])]
            publications.append(dict(ordinal=len(publications), event_ordinal_before=1 if turn == 0 else 6 if selected else 9,
                ticket=ticket, lane=lane, turn=turn, slot=lane, native_generation=observed["generation"],
                scheduler_generation=(0 if turn == 0 else 22) + lane, success=True,
                prepared_prompt=observed["prepared"]["prompt"], terminal=observed["terminal"],
                actual_retained_tokens=(observed["prepared"]["prompt"] + observed["terminal"]["generated"])[:cursor],
                target_cursors=[cursor], mtp_cursor=None, graft_len=0, anchor_publication=committed))
        self.index["publications"] = publications
        self.log = (b"DEBUG hf2q::serve::api::engine_qwen35::progress: Qwen mixed decode service prefill_slot=3 prefill_generation=4 "
                    b"prefill_first=true decode_service_calls=1\n"
                    b"DEBUG hf2q::serve::api::engine_qwen35::progress: Qwen mixed decode service prefill_slot=1 prefill_generation=23 "
                    b"prefill_first=false decode_service_calls=2\n")

    def put(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(value, sort_keys=True).encode()
        path.write_bytes(raw)
        return {"path": str(path.relative_to(self.root)), "sha256": hashlib.sha256(raw).hexdigest()}

    def load(self, binding):
        return json.loads((self.root / binding["path"]).read_bytes())

    def replace(self, binding, value):
        return self.put(binding["path"], value)

    def event(self, kind, call):
        ordinal = len(self.events)
        turn = 0 if kind == "AnchorImage" else 1
        settled = kind in ("SettlementBefore", "SettlementAfter") or (kind == "DecodeService" and call == 2) or kind == "PrefillAfter"
        retired = kind == "SettlementAfter" or (kind == "DecodeService" and call == 2) or kind == "PrefillAfter"
        workers = [dict(slot=slot, scheduler_generation=(slot if turn == 0 else 22 + slot),
                        phase=("Prefill" if slot == 1 else "Decode")) for slot in range(4)]
        if settled:
            workers[0] = dict(slot=0, scheduler_generation=None, phase="Empty")
        selected = dict(ticket=f"fixture-0-{turn}", lane=0, turn=turn, slot=0,
            native_generation=1 if turn == 0 else 5, scheduler_generation=0 if turn == 0 else 22,
            phase="Pending" if settled else "Decode")
        owners, routes = [], []
        for lane in range(4):
            observed = self.observations[f"fixture-{lane}-{turn}"]
            owners.append(dict(ticket=observed["ticket"], lane=lane, turn=turn, slot=lane,
                native_generation=observed["generation"],
                terminal=observed["terminal"] if retired and lane == 0 else None,
                published=1 if retired and lane == 0 else None, prepared_prompt=observed["prepared"]["prompt"],
                decisions=observed["terminal"]["decisions"], raw_decisions=observed["raw_decisions"]))
            routes.append(dict(ticket=observed["ticket"], routes=["ordinary"], forward_boundaries=[],
                decisions=observed["terminal"]["decisions"], raw_decisions=observed["raw_decisions"],
                gpu_selector=False, gpu_argmax=[]))
        event = dict(ordinal=ordinal, kind=kind, service_ordinal=call, selected_owner=selected,
            worker_slots=workers, native_owners=owners, children=[], anchor_publication=None,
            route_observation=routes, selected_anchor=None)
        if kind == "AnchorImage":
            event["saved_anchor"] = dict(length=2, state_generation=9, graft_len=0, prefix=[10, 11])
        if kind in ("RestoreBefore", "RestoreAfter"):
            event["selected_anchor"] = dict(id=1, request=0, prompt_tokens=[10, 11],
                length=2, state_generation=9, graft_len=0)
        if kind in ("SettlementBefore", "SettlementAfter"):
            old = dict(id=1, request=0, prompt_tokens=[10, 11])
            pending = dict(id=2, request=22 << 32, prompt_tokens=[10, 11, 12])
            event["anchor_publication"] = dict(origin=7, epoch=5 if kind == "SettlementBefore" else 6,
                poisoned=False, committed=[old] if kind == "SettlementBefore" else [old, pending],
                pending=pending if kind == "SettlementBefore" else None)
        slots = range(4) if kind in ("RestoreBefore", "RestoreAfter", "MixedBefore", "DecodeService", "PrefillAfter") else [0]
        for slot in slots:
            saved = kind == "AnchorImage"
            ledger = ([10, 11] if saved or (slot == 0 and settled) else
                      [10, 11, 12] if slot == 0 else [10 + slot, 11 + slot])
            actual = [] if saved else ledger
            event["children"].append(self.child(event, slot, ledger, actual, saved))
        return event

    def child(self, event, slot, ledger, actual, saved):
        name = f"event-{event['ordinal']}/slot-{slot}"
        root = self.root / name
        layout = dict(cursors=1, parity=1, regions=[4], ledger=len(ledger))
        expected = state(layout, f"controller/slot{slot}")
        cursor = 3 if event["kind"] == "RestoreBefore" and slot == 0 else 2
        data = [struct.pack("<I", cursor), bytes([0 if saved else 1]), bytes([slot, 2, 3, 4])]
        if ledger:
            data.append(struct.pack("<" + "I" * len(ledger), *ledger))
        captured = []
        for i, (descriptor, raw) in enumerate(zip(expected, data)):
            path = root / f"tensor-{i}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            captured.append({**descriptor, "file": path.name, "sha256": hashlib.sha256(raw).hexdigest(),
                             "logical_bytes": len(raw), "checked_drain": True})
        scope_acquisition = {**self.actual, "output_root": str(root)}
        trace = dict(schema="hf2q.adr063.invariance.v2", identity=self.identity,
            comparison_key=self.identity, acquisition=scope_acquisition,
            coverage=dict(expected=expected, captured=captured, errors=[], missing_native_capabilities=[]))
        plan = dict(schema=PREFIX + "plan.v1", identity=self.identity, scope_acquisition=scope_acquisition,
            registration=self.registration, event_ordinal=event["ordinal"], kind=event["kind"],
            service_ordinal=event["service_ordinal"], slot=slot,
            role="SavedAnchorExpected" if saved else "ActualCache", store_root=str(root), layout=layout,
            expected=expected, derived_before_state_read=True,
            ledger_source="saved_anchor_prefix" if saved else "engine.retained_tokens",
            actual_ledger_at_capture=actual)
        return dict(slot=slot, role=plan["role"], plan=self.put(name + "/controller-plan.json", plan),
                    trace=self.put(name + "/trace.json", trace), logical_bytes=sum(len(raw) for raw in data))

    def consume(self):
        binding = self.put("controller-state-index.json", self.index)
        return controller_core(self.root, self.packet, self.config_binding, binding,
                               self.actual, self.observations, self.log)


class CompleteControllerIntegrity(ControllerEvidenceFixture):
    def test_complete_cpu_stores_keep_inflight_ledger_distinct_and_allow_nested_settlement(self):
        result = self.consume()
        self.assertEqual(result["actual_calls"], 2)
        self.assertEqual(len(result["peer_comparisons"]), 3)
        self.assertEqual(len(result["pending_prefill_comparisons"]), 2)
        self.assertTrue(result["restored_cache"]["actual_ledger_checked_separately"])
        self.assertFalse(result["native_qualification"])
        self.assertFalse(result["whole_c2_pass"])

    def test_omitted_whole_peer_never_passes_on_common_rows(self):
        self.events[1]["children"].pop()
        with self.assertRaisesRegex(ValueError, "whole peer"):
            self.consume()

    def test_omitted_cut_and_both_settlement_cuts_fail_independently(self):
        for removed in (["RestoreAfter"], ["SettlementBefore", "SettlementAfter"]):
            with self.subTest(removed=removed):
                changed = [copy.deepcopy(event) for event in self.events if event["kind"] not in removed]
                for ordinal, event in enumerate(changed):
                    event["ordinal"] = ordinal
                with self.assertRaises(ValueError):
                    expected_inventory(changed, self.mixed, [0, 0], [0, 1])

    def test_callback_inventory_cannot_reduce_actual_dispatcher_calls(self):
        self.mixed["actual_calls"] = 3
        with self.assertRaises(ValueError):
            self.consume()

    def test_complete_callback_pair_cannot_hide_third_logged_dispatcher_call(self):
        self.log = self.log.replace(b"prefill_first=false decode_service_calls=2", b"prefill_first=false decode_service_calls=3")
        with self.assertRaisesRegex(ValueError, "production log"):
            self.consume()

    def test_unselected_prefill_first_mixed_still_counts_toward_actual_sequence(self):
        self.mixed["sequence_ordinal"] = 1
        with self.assertRaisesRegex(ValueError, "production log"):
            self.consume()

    def test_stale_native_and_scheduler_generations_are_distinct_failures(self):
        for field in ("native_generation", "scheduler_generation"):
            with self.subTest(field=field):
                old = self.events[2]["selected_owner"][field]
                self.events[2]["selected_owner"][field] = 99
                with self.assertRaisesRegex(ValueError, "generation"):
                    self.consume()
                self.events[2]["selected_owner"][field] = old

    def test_pending_admission_must_join_the_actual_later_native_generation(self):
        self.events[1]["selected_owner"]["native_generation"] = None
        self.events[1]["selected_owner"]["phase"] = "Pending"
        self.events[1]["worker_slots"][0] = dict(slot=0, scheduler_generation=None, phase="Empty")
        self.index["admission_joins"][-4]["native_generation"] = 999
        with self.assertRaisesRegex(ValueError, "join differs"):
            self.consume()

    def test_actual_ledger_cannot_be_replaced_by_the_saved_prefix(self):
        child = self.events[2]["children"][0]
        plan = self.load(child["plan"])
        plan["actual_ledger_at_capture"] = [10, 11]
        child["plan"] = self.replace(child["plan"], plan)
        with self.assertRaisesRegex(ValueError, "verbatim actual"):
            self.consume()

    def test_coherently_rehashed_wrong_actual_ledger_is_not_an_original_native_tape(self):
        for event in self.events[1:3]:
            event["children"][0] = self.child(event, 0, [999], [999], False)
        with self.assertRaisesRegex(ValueError, "last physical-slot publication"):
            self.consume()

    def test_changed_peer_boolean_is_literal_not_named_reset_normalized(self):
        child = self.events[2]["children"][3]
        trace = self.load(child["trace"])
        row = trace["coverage"]["captured"][1]
        path = (self.root / child["trace"]["path"]).parent / row["file"]
        path.write_bytes(b"\x00")
        row["sha256"] = hashlib.sha256(b"\x00").hexdigest()
        child["trace"] = self.replace(child["trace"], trace)
        with self.assertRaisesRegex(ValueError, "ExactEqual"):
            self.consume()

    def test_incomplete_active_extent_in_one_strict_store_fails_before_comparison(self):
        child = self.events[2]["children"][2]
        trace = self.load(child["trace"])
        trace["coverage"]["captured"].pop(2)
        trace["coverage"]["expected"].pop(2)
        child["trace"] = self.replace(child["trace"], trace)
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.consume()

    def test_altered_child_acquisition_is_not_accepted_even_with_rehashed_trace(self):
        child = self.events[4]["children"][2]
        trace = self.load(child["trace"])
        trace["acquisition"]["queue_identity"] = 999
        child["trace"] = self.replace(child["trace"], trace)
        with self.assertRaisesRegex(ValueError, "acquisition"):
            self.consume()

    def test_live_readback_and_disk_admitted_grants_fail_independently(self):
        for key, grant in (("peak_live_bytes", "live_bytes"), ("readback_bytes", "readback_bytes"),
                           ("disk_bytes", "disk_bytes")):
            with self.subTest(grant=grant):
                old = self.index[key]
                self.index[key] = self.config["limits"][grant] + 1
                with self.assertRaisesRegex(ValueError, "cap/accounting"):
                    self.consume()
                self.index[key] = old

    def test_settlement_must_actually_publish_pending_anchor_and_advance_epoch(self):
        self.events[6]["anchor_publication"]["pending"] = copy.deepcopy(self.events[5]["anchor_publication"]["pending"])
        self.events[6]["anchor_publication"]["committed"].pop()
        with self.assertRaisesRegex(ValueError, "publication/cut/owner"):
            self.consume()

    def test_pending_prefill_must_not_change_across_other_lane_decode(self):
        event = self.events[4]
        event["children"][1] = self.child(event, 1, [11], [11], False)
        with self.assertRaisesRegex(ValueError, "last physical-slot publication"):
            self.consume()

    def test_coherent_ledger_truncation_at_both_restore_cuts_cannot_replace_prior_publication(self):
        for event in self.events[1:3]:
            event["children"][0] = self.child(event, 0, [], [], False)
        with self.assertRaisesRegex(ValueError, "last physical-slot publication"):
            self.consume()

    def test_omitted_prerequisite_publication_is_not_prefix_plausibility(self):
        self.index["publications"].pop(0)
        with self.assertRaisesRegex(ValueError, "whole actual prerequisite publication"):
            self.consume()

    def test_initial_scheduler_generation_zero_does_not_mean_missing_native_admission(self):
        self.assertEqual(self.events[0]["selected_owner"]["scheduler_generation"], 0)
        self.assertEqual(self.events[0]["selected_owner"]["native_generation"], 1)
        self.assertEqual(self.consume()["actual_calls"], 2)
        raw = (b"DEBUG hf2q::serve::api::engine_qwen35::progress: Qwen mixed decode service "
               b"prefill_slot=0 prefill_generation=0 prefill_first=false decode_service_calls=2\n")
        self.assertEqual(debug_mixed(raw)[0]["prefill_generation"], 0)

    def test_same_prefix_and_saved_geometry_cannot_relabel_another_original_anchor_request(self):
        for event in self.events[1:3]:
            event["selected_anchor"]["request"] = 1 << 32
        with self.assertRaisesRegex(ValueError, "another original scheduler request"):
            self.consume()


def make_authority_fixture(root, *, native_outer_ref, inventory_ref, native_driver_ref, claim_controller_ref,
                           reference_lane_count=4, selected_lane=0):
    """Return (plan_ref, owner_ref, [cal_prepared_ref, matched_prepared_ref]).

    SYNTHETIC CPU CONTROL METADATA ONLY. The binary files are deliberately
    non-executable text, not Native/libtest/model images. Nothing here attests
    Native, Q5, runtime, state CASE, original148, or release qualification.
    Actual immutable outer/inventory bindings come from the proof caller, never
    private paths embedded in this permanent fixture. No claim is created.
    """
    import c2_controller_state_authority as auth
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    def raw_file(relative, raw):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())
    def put(relative, value):
        return raw_file(relative, json.dumps(value, sort_keys=True).encode())
    def existing(path):
        path = Path(path).resolve(strict=True)
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    test_binary = raw_file("synthetic-test-image.bin", b"SYNTHETIC CPU CONTROL; NOT A NATIVE IMAGE\n")
    production_binary = raw_file("synthetic-production-image.bin", b"SYNTHETIC CPU CONTROL; NOT A PRODUCTION IMAGE\n")
    identity = dict(family="Qwen38", source_commit="0" * 40, binary_sha256=test_binary["sha256"],
        native_version="0.24.0", native_checksum=auth.NATIVE_CHECKSUM, model_sha256=auth.MODELS["Qwen38"],
        tokenizer_sha256="1" * 64, template_sha256="2" * 64, config_sha256="3" * 64,
        token_vectors_sha256="4" * 64)
    rust = raw_file("synthetic-source/src/control.rs", b"// Synthetic CPU metadata; never compiled or qualified.\n")
    cargo = raw_file("synthetic-source/Cargo.toml", b"# Synthetic CPU metadata only\n")
    lock = raw_file("synthetic-source/Cargo.lock",
        ('[[package]]\nname = "mlx-native"\nversion = "0.24.0"\nchecksum = "' + auth.NATIVE_CHECKSUM + '"\n').encode())
    source_files = {value["path"]: value["sha256"] for value in
                    (rust, cargo, lock, native_outer_ref, native_driver_ref, claim_controller_ref,
                     existing(auth.__file__), existing(__file__))}
    source_manifest = put("synthetic-source-manifest.json", dict(
        schema="hf2q.private.c2-diagnostic-source-manifest.v1", source_commit=identity["source_commit"],
        root=str(root / "synthetic-source"), file_sha256=source_files, synthetic_cpu_only=True))
    endpoint = "synthetic_cpu_control_not_inference"
    build = put("synthetic-build-metadata.json", dict(schema="hf2q.private.c2-diagnostic-build.v1",
        kind="cfg(test)-libtest", binary=test_binary, source_manifest=source_manifest,
        source_commit=identity["source_commit"], exact_tests=[endpoint], synthetic_cpu_only=True,
        models_loaded=0, qualification_claimed=False))
    instruction = raw_file("synthetic-instruction.txt",
        b"SYNTHETIC CPU-ONLY CONTROL FIXTURE. NO MODELS OR HARDWARE CASE AUTHORIZED.\n")
    opaque = put("synthetic-opaque-metadata.json", {"synthetic_cpu_only": True, "models_authorized": 0})
    retained_payload = raw_file("synthetic-retained/data.bin", b"Retained CPU evidence, never a model.\n")
    retained_bytes = Path(retained_payload["path"]).stat().st_size
    retained_root = put("synthetic-retained-root.json",
        dict(schema="hf2q.private.c2-retained-root-inventory.v1", root=retained_payload["path"], bytes=retained_bytes,
             file_sha256={retained_payload["path"]: retained_payload["sha256"]}))
    retained = put("synthetic-retained-manifest.json",
        dict(schema="hf2q.private.c2-retained-diagnostic-outputs.v3",
             roots={retained_payload["path"]: dict(bytes=retained_bytes, inventory=retained_root)}))
    retained_bytes += sum(Path(ref["path"]).stat().st_size for ref in (retained_root, retained))
    inputs = put("synthetic-inputs.json", dict(schema="hf2q.c2.fresh-fixed-inputs.v1",
        family="Qwen38", case=opaque, workload_kind="append", variant_fixture=None,
        lanes=[dict(lane=lane, summary=opaque, turns=[]) for lane in range(4)],
        origin_inventory=inventory_ref, origin="synthetic-cpu-control-not-original-qualification"))
    lanes = []
    for lane in range(reference_lane_count):
        observations = [put(f"synthetic-original/lane-{lane}-turn-{turn}.json",
                            {"prepared": {"prompt": [7, 8, 9]}, "synthetic_cpu_only": True})
                        for turn in range(2)]
        lanes.append(dict(lane=lane, observations=observations))
    capture = put("synthetic-original-capture.json", dict(
        schema="hf2q.c2.fresh-fixed-input-capture.v1", inputs=inputs, complete=True,
        unforced=True, whole_c2_pass=False, lanes=lanes, synthetic_cpu_only=True))
    registration = put("synthetic-registration.json", dict(
        schema="hf2q.c2.fresh-fixed-input-registration.v1", capture=capture,
        independent_audit=opaque, run_receipt=opaque, reference_id=capture["sha256"]))
    prefix = put("synthetic-prefix.json", [7, 8])
    limits = dict(events=32, live_bytes=1_000_000, readback_bytes=1_000_000, disk_bytes=1_000_000)
    preserved = [dict(scope=scope, receipt=put("preserved-" + str(i) + ".json",
                     {"synthetic_cpu_only": True, "scope": scope, "no_budget_authorized": True}))
                 for i, scope in enumerate(("original-c23-seven-total", "original3449-append20",
                                            "current332-first-append-invalid10", "original148-roster"))]
    roles = []
    for ordinal, mode in enumerate(("footprint-calibration", "matched-cap")):
        name = "synthetic-cpu-" + str(ordinal)
        base = root / name
        roles.append(dict(ordinal=ordinal, role=mode, id="c2-diagnostic-" + name,
            output=str(base / "attempt"), prepared_path=str(base / "prepared.json"),
            claim_path=str(base / "immutable-start-claim.json"), native_driver=native_driver_ref,
            lease_name="c2-diagnostic-" + name, claim_controller=claim_controller_ref,
            native_outer=native_outer_ref, outer_manifest_path=str(base / "outer-manifest.json"),
            outer_receipt_path=str(base / "runs" / "outer" / "receipt.json")))
    plan = dict(schema=PREFIX + "one-case-plan.v1", source_commit=identity["source_commit"],
        identity=identity, test_binary=test_binary, production_binary=production_binary,
        source_manifest=source_manifest, registration=registration, inputs=inputs,
        creation_cell=[selected_lane, 0], restore_cell=[selected_lane, 1], checkpoint_prefix=prefix, limits=limits,
        roles=roles, max_model_starts=2, retries=0, preserved_spent_budgets=preserved)
    plan_ref = put("synthetic-plan.json", plan)
    owner_ref = put("synthetic-owner.json", dict(schema=PREFIX + "owner-decision.v1", approved=True,
        work_key="robertelee78/hf2q:ADR-063:C2", purpose="production-mixed-state-composition",
        authorization_reference=instruction, prospective_plan=plan_ref, identity=identity,
        registration=registration, inputs=inputs, creation_cell=[selected_lane, 0], restore_cell=[selected_lane, 1],
        max_model_starts=2, retries=0, roles=["footprint-calibration", "matched-cap"]))
    controller_config = put("synthetic-controller-config.json", dict(schema=PREFIX + "config.v1",
        execution_approved=True, owner_decision=owner_ref, registration=registration, identity=identity,
        creation_cell=[selected_lane, 0], restore_cell=[selected_lane, 1], checkpoint_prefix=prefix, limits=limits))
    prepared_refs = []
    for role in roles:
        base = Path(role["prepared_path"]).parent
        packet = dict(schema="hf2q.c2.fresh-fixed-input-http-packet.v1", execution_approved=True,
            mode="replay", owner_decision=owner_ref, family="Qwen38", identity=identity,
            acquisition=dict(composition=opaque, independent_review=opaque),
            model=str(root / "NO-MODEL-WEIGHTS" / "not-present.gguf"), output=str(Path(role["output"]) / "output"),
            port=12345, server_argv=[], inputs=inputs, registration=registration, selected_cell=[selected_lane, 1],
            arm="resumed", keep=4, route="Off", expected=None, payload_limit=1_000_000,
            ready_timeout_seconds=1, localization=None, controller_state=controller_config)
        packet_ref = put(str((base / "packet.json").relative_to(root)), packet)
        cfg = dict(schema="hf2q.private.c2-diagnostic-config.v1", name=base.name, mode=role["role"],
            endpoint="qwen38-fresh-http", test_binary=test_binary, production_binary=production_binary,
            source_manifest=source_manifest, build_receipt=build, packet=packet_ref, env={},
            allocation=opaque, resource_policy=opaque, observers={}, production_predecessor=opaque,
            previous_cleanup=opaque, footprint_record=None, root_identity="synthetic-cpu-control",
            operating_review=opaque, retained_outputs=retained, resource_compatibility=None)
        cfg_ref = put(str((base / "config.json").relative_to(root)), cfg)
        prepared = dict(schema="hf2q.private.c2-diagnostic-prepared.v1", config=cfg, config_binding=cfg_ref,
            file_sha256=source_files, plan=dict(test=endpoint, kind="fresh-http", packet_env="HF2Q_C2_FRESH_HTTP_PACKET",
                                               transitive={opaque["path"]: opaque["sha256"]}),
            retained_outputs=dict(record=retained, bytes=retained_bytes),
            policy=dict(paired_disk_working_limit_bytes=2_000_000), allocation=dict(disk_upper_bytes=1_000_000),
            output=role["output"], whole_C2_qualified=False, executed=False,
            synthetic_cpu_only=True, models_authorized=0)
        prepared_refs.append(put(str(Path(role["prepared_path"]).relative_to(root)), prepared))
    return plan_ref, owner_ref, prepared_refs


if __name__ == "__main__":
    unittest.main()
