"""Isolated CPU metadata controls of the real formal diagnostic consumer.

Synthetic recorded observations are not Native/model/CASE qualification evidence.
No producer code, engine, subprocess, Darwin probe or mount operation is executed.
"""
import copy
import hashlib
import json
from pathlib import Path
import plistlib
import tempfile
import unittest

from c2_controller_state_disk import SCHEMA, encoded, working_disk
from c2_controller_state_runtime import diagnostic_attempt, strict_production_predecessor
from q5_policy import effective_floor


class FormalMountedAttempt(unittest.TestCase):
    def put_raw(self, name, raw):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}

    def put(self, name, value):
        return self.put_raw(name, (json.dumps(value, sort_keys=True) + "\n").encode())

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="hf2q-formal-mounted-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output = self.root / "case" / "attempt"
        self.output.mkdir(parents=True)
        native = self.put_raw("sources/native_owned.py", b"Synthetic CPU source identity; never executed.\n")
        identity = self.put_raw("sources/cache_release_orchestrator.py", b"Synthetic CPU identity source; never executed.\n")
        proc = self.put_raw("sources/proc", b"Synthetic recorded observer identity; never executed.\n")
        files = {ref["path"]: ref["sha256"] for ref in (native, identity, proc)}
        observers = {"proc": proc}
        manifest = self.put("control-inputs.json", dict(boot_time="synthetic-boot", model_loads_authorized=0,
            ceiling_bytes=8 << 30, footprint_stop_bytes=4 << 30, files=files))
        control = self.put("stop-control.json", dict(schema="hf2q.private.native9-bounded-stop-probe.v1",
            passed=True, retain_lease=False, models_loaded=0, model_admission=False, signals=[], error=None, exit=-15,
            accepted_manifest_sha256=manifest["sha256"], boot_time="synthetic-boot", observer=observers,
            native_source_sha256=native["sha256"], identity_source_sha256=identity["sha256"],
            cleanup=dict(proven=True, direct_child_reaped=True, remaining=[], errors=[], refused_pgids=[], empty_ns=11),
            stop=dict(sample_start_ns=10, footprint_bytes=(4 << 30) + 1), sample_to_empty_ns=1,
            ceiling_bytes=8 << 30, footprint_stop_bytes=4 << 30))
        archive = self.put_raw("seed-archive.bin", b"Synthetic depletion source, not model data.\n")
        seed = self.put("depletion-seed.json", dict(schema="hf2q.private.c2-depletion-seed.v1",
            scope="whole-child-lifetime-including-load", family="qwen38", physical_fit_claim=False,
            footprint_cap_claim=False, archive=archive,
            series=[dict(drop_bytes=1, interval_ns=1_000_000_000, max_rate_bytes_per_second=1)],
            max_rate_bytes_per_second=1))
        floor = effective_floor(4 << 30, 1, 1.0, 1)
        self.policy = dict(family="qwen38", runtime_available_floor_bytes=floor, preload_available_floor_bytes=floor,
            paired_disk_working_limit_bytes=2 << 30, max_compressor_growth_bytes=0,
            measured_admission=dict(schema="hf2q.private.c2-measured-admission.v1", stop_control=control,
                control_inputs=manifest, depletion_seed=seed, max_sample_gap_ns=1_000_000_000, base_floor_bytes=4 << 30))
        allocation = dict(disk_upper_bytes=1 << 20, internal_free_floor_bytes=12 << 30,
                          output_free_floor_bytes=12 << 30, peak_known_payload_bytes=1)
        retained_ref = self.put_raw("retained/output.bin", b"retained, never refunded\n")
        payload_size = Path(retained_ref["path"]).stat().st_size
        self.retained_root_ref = self.put("retained-root.json",
            dict(schema="hf2q.private.c2-retained-root-inventory.v1", root=retained_ref["path"], bytes=payload_size,
                 file_sha256={retained_ref["path"]: retained_ref["sha256"]}))
        retained = self.put("retained.json", dict(schema="hf2q.private.c2-retained-diagnostic-outputs.v3",
            roots={retained_ref["path"]: dict(bytes=payload_size, inventory=self.retained_root_ref)}))
        retained_size = payload_size + sum(Path(ref["path"]).stat().st_size for ref in (self.retained_root_ref, retained))
        self.original_ref = self.put_raw("original/request.bin", b"original registered input\n")
        binding, custody = self.make_producer()
        predecessor = self.put("predecessor.json", dict(schema="hf2q.private.c2-diagnostic-production-predecessor.v1",
                                                       producer_request=binding["producer_request"]))
        cfg = {key: None for key in ("schema name mode endpoint test_binary production_binary source_manifest build_receipt packet env allocation resource_policy observers production_predecessor previous_cleanup footprint_record root_identity operating_review retained_outputs resource_compatibility").split()}
        cfg.update(schema="hf2q.private.c2-diagnostic-config.v1", name="synthetic", mode="matched-diagnostic",
            test_binary=proc, packet={}, env={}, allocation=allocation, observers=observers,
            production_predecessor=predecessor, retained_outputs=retained)
        self.prepared = dict(schema="hf2q.private.c2-diagnostic-prepared.v1", config=cfg,
            config_binding=self.put("control/config.json", cfg), output=str(self.output), policy=self.policy,
            allocation=allocation, retained_outputs=dict(record=retained, bytes=retained_size),
            file_sha256=files, diagnostic_key_sha256="a" * 64, disk_binding=binding,
            matched_cap=dict(max_drop_rate_bytes_per_second=1),
            plan=dict(kind="fresh-http", packet_env="HF2Q_C2_FRESH_HTTP_PACKET", test="synthetic_endpoint",
                      transitive={self.original_ref["path"]: self.original_ref["sha256"]}))
        physical = dict(free=100 << 30, cached_files=0, compressor=0)
        def sample(at):
            return dict(start_ns=at, physical=dict(physical), pressure_raw="1", swap_bytes=0)
        baseline = [dict(sample=sample(100 * (index + 1)), owned_output_bytes=1000 + index)
                    for index in range(12)]
        process = dict(available=True, pid=100, phys_footprint=123, resident_size=234, flavor=4,
            scope="raw_Darwin_process_ledger_not_unique_host_partition", uuid="1" * 32,
            begin_abstime=2, end_abstime=3, start_abstime=1, wired_size=0,
            lifetime_max_phys_footprint=123, interval_max_phys_footprint=123)
        self.put("case/attempt/process-0.json", dict(argv=[proc["path"], "100"], begin_ns=2201,
            end_ns=2202, exit=0, stdout=json.dumps(process)))
        series = [dict(t_ns=100, owned_output_bytes=2000, pressure_raw="1", available=100 << 30,
            free_plus_cached=100 << 30, swap=0, compressor=0, disk_bytes=retained_size + 2000,
            footprint=123, resident=234)]
        memory_series = self.put("case/attempt/memory-series.json",
            dict(schema="hf2q.q1.endpoint-memory-series.v1", series=series))
        stdout = self.put_raw("case/attempt/stdout.log",
            b"test synthetic_endpoint ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored;\n")
        stderr = self.put_raw("case/attempt/stderr.log", b"")
        self.receipt = dict(schema="hf2q.private.c2-diagnostic-attempt.v1", mode=cfg["mode"],
            diagnostic_key_sha256="a" * 64, packet={}, env={}, file_sha256=files, allocation=allocation,
            matched_cap=self.prepared["matched_cap"], diagnostic_pass=True, model_launch_attempted=True,
            acquisition_complete=True, physical_admission=False, calibration_kind="Q1FootprintRecordNotQ5CalibrationPass",
            cleanup=dict(schema="hf2q.private.native-owned-lifetime.v1", proven=True, direct_child_reaped=True,
                exit_codes=[0], remaining=[], errors=[], refused_pgids=[], native_observations=1, empty_ns=4000, pgids=[100]),
            retain_lease=False, errors=[], exit=0, interruption_signals=[], sampler_error=None, sampler_alive=False,
            spawn_ns=2100, completed_monotonic_ns=6000, pid=100,
            known_owned_lifetimes=[dict(pid=100, pgid=100, lifetime_id="darwin-unique:synthetic", pid_version=1)],
            stdout=stdout, stderr=stderr,
            argv=[proc["path"], "--ignored", "--exact", "synthetic_endpoint", "--nocapture", "--test-threads=1"],
            memory_series=memory_series, memory=dict(runtime_samples=1,
                baseline=dict(min_free_plus_cached_bytes=100 << 30), peak_phys_footprint_bytes=123,
                peak_resident_bytes=234, charged_bytes=0), baseline_observations=baseline,
            other_listed_out_bytes=retained_size,
            reaction=dict(schema="hf2q.private.c2-measured-reaction.v1", seed_scope="whole-child-lifetime-including-load",
                seed_rate_bytes_per_second=1, observed_max_rate_bytes_per_second=0, max_drop_rate_bytes_per_second=1,
                max_sample_gap_ns=1_000_000_000, sample_to_empty_latency_ns=1, effective_floor_bytes=floor),
            prelaunch_observation=sample(2000),
            admission_reservation=dict(live_output_bytes=1500, retained_output_bytes=retained_size,
                source_known_payload_bytes=1, available_bytes=100 << 30, charged_bytes=1),
            terminal_observation=sample(5000), terminal_owned_output_bytes=3000)
        phases = [("baseline", entry["sample"]["start_ns"], entry["owned_output_bytes"]) for entry in baseline]
        phases += [("prelaunch", 2000, 1500), ("runtime", 2200, 2000), ("memory-series", None, 2500),
                   ("terminal", 5000, 2600), ("receipt-reservation", None, 2700),
                   ("receipt-staged", None, 4000), ("receipt-published", None, 5000)]
        self.rows = self.make_rows(phases, binding, custody)
        self.publish_main()
        post = self.make_rows([("postreceipt-reservation", None, 6000), ("postreceipt-published", None, 7000)],
                              binding, custody, begin=8000)
        self.post_path = self.output / "postreceipt-disk-observations.jsonl"
        self.post_path.write_bytes(self.chain(post))

    def make_producer(self):
        topology = dict(evidence_mount=str(self.root), evidence_device=7, volume_uuid="00000000-0000-0000-0000-000000000001",
            volume_node="/dev/disk92s1", container="disk92", physical_store="disk91s2",
            backing_mount=str(self.root.parent), backing_device=8, image_path=str(self.root.parent / "synthetic.sparseimage"))
        volume = dict(MountPoint=topology["evidence_mount"], DeviceNode=topology["volume_node"], VolumeUUID=topology["volume_uuid"],
            FilesystemType="apfs", BusProtocol="Disk Image", ParentWholeDisk="disk92", APFSContainerReference="disk92",
            APFSPhysicalStores=[dict(APFSPhysicalStore="disk91s2")])
        image = {"image-path": topology["image_path"], "writeable": True, "image-type": "sparse disk image",
            "system-entities": [{"dev-entry": node} for node in ("/dev/disk91", "/dev/disk91s2", "/dev/disk92")]
                + [{"dev-entry": "/dev/disk92s1", "mount-point": str(self.root)}]}
        capture = self.put_raw("producer/captured.log", plistlib.dumps(volume) + plistlib.dumps({"images": [image]}))
        helper = self.put_raw("producer/disk_binding.py", b"Synthetic helper identity; MUST NOT execute.\n")
        sources = dict(explicit_namespace_binding=helper, captured_kernel_topology=capture)
        contract = self.put("producer/contract.json", dict(schema="hf2q.private.c2-runtime-disk-contract.v1",
            sources=sources, mounted_image_topology=topology, required_volume=str(self.root),
            external_root=str(self.root / "producer"), prepared_image_identity=dict(device=8, inode=9)))
        request = self.put("producer/disk-request.json", dict(schema="hf2q.private.c2-runtime-disk-request.v1", contract=contract))
        files = {ref["path"]: ref["sha256"] for ref in (request, contract, *sources.values())}
        producer = self.put("producer/request.json", dict(disk_request=request, file_sha256=files))
        binding = dict(producer_request=producer, disk_request=request, contract=contract, helper=helper)
        snapshot = dict(symlinks=[], evidence_device=7, evidence_inode=10, backing_device=8, backing_inode=11,
            image_device=8, image_inode=9, image_regular=True, evidence_ismount=True, backing_ismount=True,
            evidence_uuid=topology["volume_uuid"],
            evidence_mount=dict(mount_on=str(self.root), mount_from="/dev/disk92s1", filesystem="apfs", fsid=[1, 2]),
            backing_mount=dict(mount_on=str(self.root.parent), mount_from="/dev/disk90s1", filesystem="exfat", fsid=[3, 4]))
        custody = dict(snapshot=snapshot, live_volume=volume, live_image=image,
            live_backing=dict(MountPoint=str(self.root.parent), DeviceNode="/dev/disk90s1", Internal=False,
                              BusProtocol="USB", SolidState=True, WritableVolume=True),
            captured_metadata=dict(volume=volume, image=image), captured_metadata_source=capture)
        return binding, custody

    def make_rows(self, phases, binding, custody, begin=0):
        rows = []
        for phase, sample_ns, owned in phases:
            begin = max(begin + 10, (sample_ns or 0) + 1)
            rows.append(dict(schema=SCHEMA, index=0, previous_sha256=None, phase=phase, sample_ns=sample_ns,
                begin_ns=begin, end_ns=begin + 1, snapshot_before=copy.deepcopy(custody["snapshot"]),
                snapshot_after=copy.deepcopy(custody["snapshot"]), output=str(self.output), output_device=7,
                owned_output_bytes=owned, pending_bytes=0, log_bytes=0,
                initial_custody=copy.deepcopy(custody) if not rows else None, binding=binding if not rows else None,
                internal_free_bytes=100 << 30, external_free_bytes=100 << 30, physical_backing_free_bytes=100 << 30))
        return rows

    def chain(self, rows):
        previous = None
        for index, row in enumerate(rows):
            row.update(index=index, previous_sha256=previous)
            while row["log_bytes"] != len(encoded(row)):
                row["log_bytes"] = len(encoded(row))
            previous = hashlib.sha256(encoded(row)).hexdigest()
        return b"".join(encoded(row) for row in rows)

    def publish_main(self):
        raw = self.chain(self.rows)
        path = self.output / "mounted-disk-observations.jsonl"
        path.write_bytes(raw)
        prefix = b"".join(encoded(row) for row in self.rows[:-3])
        self.receipt["disk_monitor"] = dict(binding=self.prepared["disk_binding"], custody=self.rows[0]["initial_custody"],
            raw_path=str(path), prefix_bytes=len(prefix), prefix_sha256=hashlib.sha256(prefix).hexdigest(),
            prefix_observations=len(self.rows) - 3)
        self.prepared_ref = self.put("case/prepared.json", self.prepared)
        self.receipt_ref = self.put("case/attempt/receipt.json", self.receipt)

    def consume(self):
        return diagnostic_attempt(self.prepared_ref, self.receipt_ref, "matched-diagnostic")

    def assert_accepted(self):
        prepared, receipt, peaks, stderr = self.consume()
        self.assertEqual(prepared, self.prepared)
        self.assertEqual(receipt, self.receipt)
        self.assertEqual(peaks, (123, 234, 0))
        self.assertEqual(stderr, b"")

    def test_valid_formal_attempt_then_missing_matched_mounted_journal_is_refused(self):
        self.assert_accepted()
        (self.output / "mounted-disk-observations.jsonl").unlink()
        with self.assertRaises(FileNotFoundError):
            self.consume()

    def test_native_unsupported_predecessor_schema_is_refused(self):
        predecessor = self.put("unsupported-predecessor.json",
            dict(schema="hf2q.private.c2-native9-production-predecessor.v1",
                 producer_request=self.prepared["disk_binding"]["producer_request"]))
        self.prepared["config"]["production_predecessor"] = predecessor
        self.prepared["config_binding"] = self.put("control/config.json", self.prepared["config"])
        self.publish_main()
        with self.assertRaisesRegex(ValueError, "predecessor"):
            self.consume()
        with self.assertRaisesRegex(ValueError, "production predecessor"):
            strict_production_predecessor(predecessor, {}, {})

    def test_reauthenticated_physical_ssd_floor_violation_is_refused(self):
        self.assert_accepted()
        self.rows[13]["physical_backing_free_bytes"] = 0
        self.publish_main()
        with self.assertRaisesRegex(ValueError, "physical backing SSD"):
            self.consume()

    def test_reauthenticated_incomplete_memory_sample_coverage_is_refused(self):
        self.assert_accepted()
        del self.rows[13]
        self.publish_main()
        with self.assertRaisesRegex(ValueError, "complete exact mounted disk sample"):
            self.consume()

    def test_missing_or_incomplete_postreceipt_pair_is_refused(self):
        self.assert_accepted()
        raw = self.post_path.read_bytes()
        self.post_path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.consume()
        self.post_path.write_bytes(raw.splitlines(keepends=True)[0])
        with self.assertRaisesRegex(ValueError, "complete exact mounted disk sample"):
            self.consume()

    def test_changed_snapshot_is_refused_even_with_reauthenticated_chain(self):
        self.assert_accepted()
        self.rows[13]["snapshot_after"]["image_inode"] += 1
        self.publish_main()
        with self.assertRaisesRegex(ValueError, "custody"):
            self.consume()

    def test_stale_runtime_observation_is_refused_even_with_reauthenticated_chain(self):
        self.assert_accepted()
        self.rows[13]["end_ns"] = 2_000_000_000
        self.publish_main()
        with self.assertRaisesRegex(ValueError, "stale mounted disk observation"):
            self.consume()

    def test_actual_final_filesystem_bytes_are_not_exempt_from_grant(self):
        self.assert_accepted()
        # A real extra payload is charged by the consumer's filesystem inventory.
        self.put_raw("case/attempt/later-evidence.bin", b"x" * ((1 << 20) + 1))
        self.publish_main()
        with self.assertRaisesRegex(ValueError, "disk ceiling/grant"):
            self.consume()

    def test_late_control_or_outer_parent_growth_exceeds_unchanged_grant(self):
        for name in ("control/late-claim-metadata.bin", "case/late-outer-metadata.bin"):
            with self.subTest(name=name):
                self.assert_accepted()
                path = Path(self.put_raw(name, b"x" * ((1 << 20) + 1))["path"])
                try:
                    with self.assertRaisesRegex(ValueError, "disk ceiling/grant"):
                        self.consume()
                finally:
                    path.unlink()

    def test_metadata_symlink_cannot_hide_late_bytes(self):
        self.assert_accepted()
        (self.root / "control" / "alias").symlink_to(self.root / "retained", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink/alias"):
            self.consume()

    def test_nested_control_parent_charges_both_acquisitions_once(self):
        self.prepared["config_binding"] = self.put("case/control/config.json", self.prepared["config"])
        self.publish_main()
        before = working_disk(self.prepared)
        self.put_raw("case/control/late-metadata.bin", b"x" * 101)
        self.assertEqual(working_disk(self.prepared) - before, 101)
        remaining = self.prepared["allocation"]["disk_upper_bytes"] - working_disk(self.prepared)
        self.put_raw("case/calibration/retained-capture.bin", b"x" * (remaining - 128))
        self.assert_accepted()
        self.put_raw("case/attempt/matched-capture.bin", b"x" * 256)
        with self.assertRaisesRegex(ValueError, "disk ceiling/grant"):
            self.consume()

    def test_shared_metadata_parent_is_charged_once(self):
        self.prepared["config_binding"] = self.put("case/config.json", self.prepared["config"])
        self.publish_main()
        remaining = self.prepared["allocation"]["disk_upper_bytes"] - working_disk(self.prepared)
        self.put_raw("case/full-grant-evidence.bin", b"x" * (remaining - 128))
        self.assert_accepted()

    def test_changed_plan_owned_input_is_refused_without_flat_source_entry(self):
        self.assert_accepted()
        path = Path(self.original_ref["path"])
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaises(ValueError):
            self.consume()

    def test_changed_retained_owned_input_is_refused_without_embedded_roots(self):
        self.assert_accepted()
        path = self.root / "retained/output.bin"
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaises(ValueError):
            self.consume()

    def test_missing_bound_root_inventory_is_refused(self):
        self.assert_accepted()
        Path(self.retained_root_ref["path"]).unlink()
        with self.assertRaises((OSError, ValueError)):
            self.consume()

    def test_root_inventory_metadata_is_charged_against_the_paired_cap(self):
        self.assert_accepted()
        payload_only = (self.root / "retained/output.bin").stat().st_size
        self.policy["paired_disk_working_limit_bytes"] = self.prepared["allocation"]["disk_upper_bytes"] + payload_only
        self.publish_main()
        with self.assertRaises(ValueError):
            self.consume()


if __name__ == "__main__":
    unittest.main()
