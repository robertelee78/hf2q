import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from adr066_m2_oracle import resume
from adr066_m2_oracle.resume import StateCheckpoint


BINDING = {"source": {"sha256": "synthetic-official"}, "input": [9, 2, 7],
           "artifact": "synthetic-ista", "policy": {"causal": True, "ratio": 2}}


def state(value=1):
    return {"residual": torch.full((1, 3, 2), value, dtype=torch.bfloat16, device="cpu"),
            "pre_mix": torch.arange(6, dtype=torch.float32, device="cpu").reshape(1, 3, 2),
            "index": torch.tensor([[[128, -1, 3]]], dtype=torch.int32, device="cpu")}


class _AllocatedInode:
    """Expose allocation-time inode reassignment without altering real bytes."""
    def __init__(self, info):
        self.info = info
        self.st_ino = info.st_ino + 1

    def __getattr__(self, name):
        return getattr(self.info, name)


class StateCheckpointTests(unittest.TestCase):
    def assert_tensors(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for key in actual:
            self.assertEqual(actual[key].device.type, "cpu")
            self.assertEqual(actual[key].dtype, expected[key].dtype)
            self.assertEqual(actual[key].shape, expected[key].shape)
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def make_checkpoint(self, root, layer=1):
        path = Path(root) / "checkpoint"
        checkpoint = StateCheckpoint(path, binding=BINDING)
        manifest = checkpoint.save(layer, state(), {"owner": 2}, [{"completed": layer - 1}])
        return path, checkpoint, manifest

    def test_empty_directory_and_actual_reopened_completed_layer(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "checkpoint"
            binding = json.loads(json.dumps(BINDING))
            checkpoint = StateCheckpoint(path, binding=binding)
            self.assertIsNone(checkpoint.load())
            binding["policy"]["ratio"] = 999
            runtime, trace = {"kv": {"owner": 2, "offset": 128}, "flag": False}, [{"actual": [1, None, 2.5]}]
            manifest = checkpoint.save(3, state(), runtime, trace)
            self.assertEqual(manifest["binding"], BINDING)
            self.assertEqual(manifest["source_sha256"], hashlib.sha256(Path(resume.__file__).read_bytes()).hexdigest())
            data = (path / manifest["state"]["file"]).read_bytes()
            self.assertEqual(manifest["state"]["bytes"], len(data))
            self.assertEqual(manifest["state"]["sha256"], hashlib.sha256(data).hexdigest())
            runtime["kv"]["owner"] = 20
            trace.append({"not_saved": True})
            manifest["runtime"]["kv"]["owner"] = 99
            loaded = StateCheckpoint(path, binding=BINDING).load()
            self.assertEqual(set(loaded), {"next_layer", "tensors", "runtime", "trace"})
            self.assertEqual(loaded["next_layer"], 3)
            self.assertEqual(loaded["runtime"], {"kv": {"owner": 2, "offset": 128}, "flag": False})
            self.assertEqual(loaded["trace"], [{"actual": [1, None, 2.5]}])
            self.assert_tensors(loaded["tensors"], state())

    def test_owned_file_allocation_inode_change_roundtrips_across_publication(self):
        real_fstat, real_stat = os.fstat, os.stat

        def allocated(info):
            return _AllocatedInode(info) if stat.S_ISREG(info.st_mode) and info.st_size else info

        with tempfile.TemporaryDirectory() as root, \
             patch.object(resume.os, "fstat", side_effect=lambda fd: allocated(real_fstat(fd))), \
             patch.object(resume.os, "stat", side_effect=lambda *a, **kw: allocated(real_stat(*a, **kw))):
            path, checkpoint, _ = self.make_checkpoint(root)
            self.assert_tensors(StateCheckpoint(path, binding=BINDING).load()["tensors"], state())
            checkpoint.save(2, state(2), {"complete": 2}, [1, 2])
            loaded = StateCheckpoint(path, binding=BINDING).load()
            self.assertEqual(loaded["next_layer"], 2)
            self.assert_tensors(loaded["tensors"], state(2))

    def test_published_inode_change_during_load_still_fails_closed(self):
        real_fstat, real_stat, real_load = os.fstat, os.stat, resume.load_file
        changed = False

        def observed(info):
            return _AllocatedInode(info) if changed and stat.S_ISREG(info.st_mode) else info

        def load_and_change(*args, **kwargs):
            nonlocal changed
            value = real_load(*args, **kwargs)
            changed = True
            return value

        with tempfile.TemporaryDirectory() as root:
            _, checkpoint, _ = self.make_checkpoint(root)
            with patch.object(resume, "load_file", side_effect=load_and_change), \
                 patch.object(resume.os, "fstat", side_effect=lambda fd: observed(real_fstat(fd))), \
                 patch.object(resume.os, "stat", side_effect=lambda *a, **kw: observed(real_stat(*a, **kw))):
                with self.assertRaisesRegex(ValueError, "checkpoint file changed"):
                    checkpoint.load()

    def test_dtype_shape_scalar_empty_noncontiguous_and_overlapping_values_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            base = torch.arange(12, dtype=torch.float32, device="cpu").reshape(3, 4)
            tensors = {"full": base, "overlap": base, "transposed": base.T,
                       "bool": torch.tensor([[True, False]], dtype=torch.bool, device="cpu"),
                       "scalar": torch.tensor(3.25, dtype=torch.float32, device="cpu"),
                       "empty": torch.empty((0, 3), dtype=torch.int64, device="cpu"),
                       "narrow": base[:, 1:3], "bf16": base.to(torch.bfloat16)}
            checkpoint = StateCheckpoint(Path(root) / "checkpoint", binding=BINDING)
            checkpoint.save(1, tensors, {}, [])
            loaded = checkpoint.load()
            self.assert_tensors(loaded["tensors"], tensors)
            loaded["tensors"]["full"].fill_(100)
            self.assert_tensors(checkpoint.load()["tensors"], tensors)

    def test_five_state_dtypes_interoperate_with_public_serializer_and_pread_reader(self):
        dtypes = (torch.bfloat16, torch.float32, torch.int64, torch.int32, torch.bool)
        with tempfile.TemporaryDirectory() as root:
            for index, dtype in enumerate(dtypes):
                with self.subTest(dtype=dtype):
                    directory = Path(root) / str(index)
                    checkpoint = StateCheckpoint(directory, binding=BINDING)
                    value = torch.empty((2, 3), dtype=dtype, device="cpu")
                    raw = value.reshape(-1).view(torch.uint8)
                    raw.copy_(torch.arange(raw.numel(), dtype=torch.uint8).remainder(2))
                    reference_path = Path(root) / "reference.safetensors"
                    save_file({"value": value}, reference_path)
                    reference = load_file(reference_path, device="cpu", backend="pread")["value"]
                    manifest = checkpoint.save(1, {"value": value}, {}, [])
                    public = load_file(directory / manifest["state"]["file"], device="cpu", backend="pread")["value"]
                    resumed = checkpoint.load()["tensors"]["value"]
                    for actual in (reference, public, resumed):
                        self.assertEqual(actual.dtype, dtype)
                        self.assertEqual(actual.shape, value.shape)
                        self.assertTrue(torch.equal(actual.reshape(-1).view(torch.uint8), raw))

    def test_unsupported_dtypes_including_packed_fp4_fail_before_writing(self):
        dtypes = [torch.float64, torch.float16, torch.int16, torch.uint8]
        if hasattr(torch, "float4_e2m1fn_x2"):
            dtypes.append(torch.float4_e2m1fn_x2)
        with tempfile.TemporaryDirectory() as root:
            path, checkpoint, _ = self.make_checkpoint(root)
            previous = {file.name: file.read_bytes() for file in path.iterdir()}
            for dtype in dtypes:
                with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "unsupported checkpoint dtype"):
                    checkpoint.save(2, {"value": torch.empty((2, 3), dtype=dtype, device="cpu")}, {}, [])
                self.assertEqual({file.name: file.read_bytes() for file in path.iterdir()}, previous)
                self.assertEqual(checkpoint.load()["next_layer"], 1)

    def test_tensor_identity_digest_binds_dtype_and_shape_not_only_payload(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = StateCheckpoint(Path(root) / "checkpoint", binding=BINDING)
            floating = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cpu")
            integer = floating.view(torch.int32)
            first = checkpoint.save(1, {"value": floating}, {}, [])
            second = checkpoint.save(2, {"value": integer}, {}, [])
            third = checkpoint.save(3, {"value": integer.reshape(1, 2)}, {}, [])
            hashes = {manifest["tensors"]["value"]["sha256"] for manifest in (first, second, third)}
            self.assertEqual(len(hashes), 3)
            self.assert_tensors(checkpoint.load()["tensors"], {"value": integer.reshape(1, 2)})

    def test_alternating_slots_and_loaded_storage_survive_later_slot_reuse(self):
        with tempfile.TemporaryDirectory() as root:
            path, checkpoint, first = self.make_checkpoint(root)
            loaded = checkpoint.load()
            second = checkpoint.save(2, state(2), {"layer": 2}, [2])
            third = checkpoint.save(3, state(3), {"layer": 3}, [3])
            self.assertNotEqual(first["state"]["file"], second["state"]["file"])
            self.assertEqual(first["state"]["file"], third["state"]["file"])
            self.assertEqual({p.name for p in path.iterdir()},
                             {"state-0.safetensors", "state-1.safetensors", "manifest.json"})
            self.assert_tensors(loaded["tensors"], state(1))
            self.assert_tensors(checkpoint.load()["tensors"], state(3))
            loaded["tensors"]["residual"].fill_(99)
            self.assert_tensors(checkpoint.load()["tensors"], state(3))

    def test_layers_advance_across_instances_and_only_completed_range_is_allowed(self):
        with tempfile.TemporaryDirectory() as root:
            path, checkpoint, _ = self.make_checkpoint(root, layer=3)
            checkpoint = StateCheckpoint(path, binding=BINDING)
            for layer in (0, -1, 1, 2, 3, 41, True, 4.0):
                with self.subTest(layer=layer), self.assertRaises(ValueError):
                    checkpoint.save(layer, state(), {}, [])
            checkpoint.save(40, state(40), {"complete": True}, [])
            self.assertEqual(checkpoint.load()["next_layer"], 40)
            self.assert_tensors(checkpoint.load()["tensors"], state(40))

    def test_binding_requires_type_exact_complete_json_identity(self):
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = self.make_checkpoint(root)
            for key in BINDING:
                binding = json.loads(json.dumps(BINDING))
                del binding[key]
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "binding mismatch"):
                    StateCheckpoint(path, binding=binding).load()
            binding = json.loads(json.dumps(BINDING))
            binding["policy"]["ratio"] = 2.0
            wrong = StateCheckpoint(path, binding=binding)
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                wrong.load()
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                wrong.save(2, state(), {}, [])
        for binding in ({1: "coercion"}, {"x": (1, 2)}, {"x": float("nan")}, {"x": float("inf")}, []):
            with self.subTest(binding=binding), tempfile.TemporaryDirectory() as root:
                with self.assertRaises(ValueError):
                    StateCheckpoint(Path(root) / "checkpoint", binding=binding)

    def test_runtime_and_trace_reject_nonfinite_and_coercion_without_advancing_state(self):
        with tempfile.TemporaryDirectory() as root:
            _, checkpoint, _ = self.make_checkpoint(root)
            invalid = [([], []), ({}, {}), ({"nan": float("nan")}, []),
                       ({}, [{"inf": float("inf")}]), ({1: "coerced"}, []), ({}, [(1, 2)])]
            for runtime, trace in invalid:
                with self.subTest(runtime=runtime, trace=trace), self.assertRaises(ValueError):
                    checkpoint.save(2, state(2), runtime, trace)
                self.assertEqual(checkpoint.load()["next_layer"], 1)

    def test_missing_truncated_extended_or_changed_active_state_never_falls_back(self):
        for damage in ("missing", "truncated", "extended", "changed"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as root:
                path, checkpoint, _ = self.make_checkpoint(root)
                manifest = checkpoint.save(2, state(2), {}, [])
                file = path / manifest["state"]["file"]
                if damage == "missing":
                    file.unlink()
                elif damage == "truncated":
                    with file.open("r+b") as target:
                        target.truncate(file.stat().st_size - 1)
                elif damage == "extended":
                    with file.open("ab") as target:
                        target.write(b"extra")
                else:
                    with file.open("r+b") as target:
                        target.seek(-1, os.SEEK_END)
                        target.write(b"\xff")
                for operation in (checkpoint.load, lambda: checkpoint.save(3, state(3), {}, [])):
                    with self.assertRaises((ValueError, OSError)):
                        operation()

    def test_invalid_manifest_and_untrusted_state_paths_fail_closed(self):
        changes = [dict(next_layer=0), dict(next_layer=41), dict(next_layer=True),
                   dict(source_sha256="changed"), dict(schema="other"), dict(extra=1),
                   dict(runtime=[]), dict(trace={}), dict(tensors={})]
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as root:
                path, checkpoint, manifest = self.make_checkpoint(root)
                (path / "manifest.json").write_text(json.dumps(manifest | change))
                with self.assertRaises(ValueError):
                    checkpoint.load()
        for filename in ("../outside", "/tmp/outside", "state-0.safetensors/other"):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as root:
                path, checkpoint, manifest = self.make_checkpoint(root)
                manifest["state"]["file"] = filename
                (path / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "path"):
                    checkpoint.load()
        with tempfile.TemporaryDirectory() as root:
            path, checkpoint, _ = self.make_checkpoint(root)
            (path / "manifest.json").write_bytes(b'{"schema":')
            with self.assertRaises(ValueError):
                checkpoint.load()

    def test_failed_atomic_manifest_replace_preserves_previous_completed_layer(self):
        with tempfile.TemporaryDirectory() as root:
            path, checkpoint, _ = self.make_checkpoint(root)
            previous = (path / "manifest.json").read_bytes()
            with patch.object(resume.os, "replace", side_effect=OSError("simulated publication interruption")):
                with self.assertRaisesRegex(OSError, "interruption"):
                    checkpoint.save(2, state(2), {"new": True}, [2])
            self.assertEqual((path / "manifest.json").read_bytes(), previous)
            self.assertEqual(StateCheckpoint(path, binding=BINDING).load()["next_layer"], 1)
            self.assert_tensors(checkpoint.load()["tensors"], state(1))
            checkpoint.save(2, state(2), {"new": True}, [2])
            self.assert_tensors(checkpoint.load()["tensors"], state(2))

    def test_interrupted_first_publication_is_not_mistaken_for_completed_state(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "checkpoint"
            checkpoint = StateCheckpoint(path, binding=BINDING)
            with patch.object(resume.os, "replace", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    checkpoint.save(1, state(), {}, [])
            self.assertTrue((path / "state-0.safetensors").exists())
            self.assertTrue((path / "manifest.tmp").exists())
            self.assertIsNone(StateCheckpoint(path, binding=BINDING).load())
            checkpoint.save(1, state(), {}, [])
            self.assertEqual(checkpoint.load()["next_layer"], 1)

    def test_partial_state_or_manifest_write_preserves_previous_checkpoint(self):
        for failure in ("state", "manifest"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as root:
                path, checkpoint, _ = self.make_checkpoint(root)
                if failure == "state":
                    def interrupted_save(tensors, held, records, metadata):
                        os.pwrite(held.fd, b"partial", 0)
                        raise OSError("state write interrupted")
                    context = patch.object(resume, "_write_state", interrupted_save)
                else:
                    original_write = resume.os.pwrite
                    def interrupted_write(fd, data, offset):
                        temporary = path / "manifest.tmp"
                        if temporary.exists() and os.fstat(fd).st_ino == temporary.stat().st_ino:
                            original_write(fd, data[:5], offset)
                            raise OSError("manifest write interrupted")
                        return original_write(fd, data, offset)
                    context = patch.object(resume.os, "pwrite", interrupted_write)
                with context, self.assertRaisesRegex(OSError, "interrupted"):
                    checkpoint.save(2, state(2), {}, [])
                self.assertEqual(checkpoint.load()["next_layer"], 1)
                self.assert_tensors(checkpoint.load()["tensors"], state(1))
                checkpoint.save(2, state(2), {}, [])
                self.assert_tensors(checkpoint.load()["tensors"], state(2))

    def test_serialized_corruption_or_source_tensor_mutation_is_not_blessed(self):
        original_save = resume._write_state
        for damage in ("payload", "dtype", "input"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as root:
                _, checkpoint, _ = self.make_checkpoint(root)
                incoming = state(2)
                def corrupted_save(tensors, held, records, metadata):
                    original_save(tensors, held, records, metadata)
                    if damage == "input":
                        incoming["pre_mix"].add_(1)
                    else:
                        with open(held.fdpath, "r+b") as target:
                            if damage == "payload":
                                target.seek(-1, os.SEEK_END)
                                target.write(b"\xff")
                            else:
                                header_size = struct.unpack("<Q", target.read(8))[0]
                                header = target.read(header_size)
                                self.assertIn(b'"F32"', header)
                                target.seek(8)
                                target.write(header.replace(b'"F32"', b'"I32"'))
                with patch.object(resume, "_write_state", corrupted_save), self.assertRaises(ValueError):
                    checkpoint.save(2, incoming, {}, [])
                self.assertEqual(checkpoint.load()["next_layer"], 1)
                self.assert_tensors(checkpoint.load()["tensors"], state(1))

    def test_state_changed_during_load_is_not_returned_as_valid(self):
        original_load = resume.load_file
        with tempfile.TemporaryDirectory() as root:
            path, checkpoint, manifest = self.make_checkpoint(root)
            def corrupted_load(filename, **kwargs):
                result = original_load(filename, **kwargs)
                with (path / manifest["state"]["file"]).open("r+b") as target:
                    target.seek(-1, os.SEEK_END)
                    target.write(b"\xff")
                return result
            with patch.object(resume, "load_file", corrupted_load), self.assertRaises(ValueError):
                checkpoint.load()

    def test_unsafe_directory_symlinks_file_symlinks_and_hardlinks_are_rejected(self):
        for filename in ("manifest.json", "state-0.safetensors", "state-1.safetensors", "manifest.tmp"):
            for hardlink in (False, True):
                with self.subTest(filename=filename, hardlink=hardlink), tempfile.TemporaryDirectory() as root:
                    path, checkpoint, _ = self.make_checkpoint(root)
                    outside = Path(root) / "outside"
                    if (path / filename).exists():
                        (path / filename).rename(outside)
                    else:
                        outside.write_bytes(b"do not change")
                    original = outside.read_bytes()
                    if hardlink:
                        os.link(outside, path / filename)
                    else:
                        (path / filename).symlink_to(outside)
                    for action in (checkpoint.load, lambda: checkpoint.save(2, state(2), {}, [])):
                        with self.assertRaises((ValueError, OSError)):
                            action()
                    self.assertEqual(outside.read_bytes(), original)
        with tempfile.TemporaryDirectory() as root:
            path, _, _ = self.make_checkpoint(root)
            alias = Path(root) / "alias"
            alias.symlink_to(path, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                StateCheckpoint(alias, binding=BINDING)

    def test_valid_owned_appledouble_metadata_does_not_hide_checkpoint_state(self):
        with tempfile.TemporaryDirectory() as root:
            path, checkpoint, manifest = self.make_checkpoint(root)
            for partner in (manifest["state"]["file"], "manifest.json"):
                (path / ("._" + partner)).write_bytes(b"\x00\x05\x16\x07" + b"\0" * 28)
            self.assert_tensors(checkpoint.load()["tensors"], state())
            checkpoint.save(2, state(2), {"complete": 2}, [0, 1])
            self.assert_tensors(StateCheckpoint(path, binding=BINDING).load()["tensors"], state(2))

    def test_sidecar_prefix_cannot_exempt_orphans_invalid_bytes_or_unsafe_links(self):
        for damage in ("orphan", "magic", "oversize", "symlink", "hardlink", "unknown-partner"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as root:
                path, checkpoint, manifest = self.make_checkpoint(root)
                partner = manifest["state"]["file"]
                if damage == "orphan":
                    partner = "state-1.safetensors"
                elif damage == "unknown-partner":
                    partner = "unrelated"
                    (path / partner).write_bytes(b"keep")
                metadata = path / ("._" + partner)
                outside = Path(root) / "outside"
                outside.write_bytes(b"\x00\x05\x16\x07" + b"keep")
                if damage == "symlink":
                    metadata.symlink_to(outside)
                elif damage == "hardlink":
                    os.link(outside, metadata)
                else:
                    data = b"not AppleDouble" if damage == "magic" else b"\x00\x05\x16\x07"
                    if damage == "oversize":
                        data += b"\0" * (1 << 20)
                    metadata.write_bytes(data)
                before = outside.read_bytes()
                for operation in (checkpoint.load, lambda: checkpoint.save(2, state(2), {}, [])):
                    with self.assertRaises((ValueError, OSError)):
                        operation()
                self.assertEqual(outside.read_bytes(), before)

    def test_directory_replacement_and_unowned_files_do_not_get_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            path, checkpoint, _ = self.make_checkpoint(root)
            path.rename(Path(root) / "moved")
            path.mkdir()
            with self.assertRaisesRegex(ValueError, "directory changed"):
                checkpoint.load()
            sentinel = path / "unrelated"
            sentinel.write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "unrecognized"):
                StateCheckpoint(path, binding=BINDING).save(1, state(), {}, [])
            self.assertEqual(sentinel.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
