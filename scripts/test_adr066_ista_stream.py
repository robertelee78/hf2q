import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from adr066_m2_oracle.stream import SelectionStream


BINDING = {
    "input": {"sha256": "synthetic-ledger", "length": 39},
    "artifact": {"sha256": "synthetic-weights"},
    "policy": {"ratio": 2, "topk": 3, "causal": True},
    "producer": {"source": "synthetic-source", "layer": 20},
}


def rows(position, *, topk=3, ratio=2):
    visible = (position + 1) // ratio
    width = min(topk, visible)
    # Offset IDs, descending order and -1 are actual supplied values, not a
    # semantic reachability rule for this storage component to reconstruct.
    ids = np.array([128 + position, -1, 3][:width], dtype=np.int32).reshape(1, 1, width)
    candidates = ((np.arange(visible) + position) % 3 == 0).reshape(1, 1, visible)
    return ids, candidates


class SelectionStreamTests(unittest.TestCase):
    def make_stream(self, root, *, length=39, topk=3, ratio=2, has_candidates=True):
        directory = Path(root) / "stream"
        with SelectionStream.create(directory, length=length, topk=topk, ratio=ratio,
                                    has_candidates=has_candidates, binding=BINDING) as stream:
            for position in range(length):
                ids, candidates = rows(position, topk=topk, ratio=ratio)
                stream.write(position, ids, candidates if has_candidates else None)
            manifest = stream.finalize()
        return directory, manifest

    def test_causal_widths_exact_ids_and_candidate_bits_survive_reopen(self):
        with tempfile.TemporaryDirectory() as root:
            directory, manifest = self.make_stream(root)
            self.assertEqual(manifest["binding"], BINDING)
            self.assertEqual(manifest["candidate_width"], "visible")
            self.assertEqual(manifest["files"]["topk.i32"]["bytes"], 39 * 3 * 4)
            self.assertEqual(manifest["files"]["candidates.u8"]["bytes"], 39 * 3)
            for name, record in manifest["files"].items():
                data = (directory / name).read_bytes()
                self.assertEqual(record, {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            with SelectionStream.open(directory, binding=BINDING) as stream:
                for position in range(39):
                    expected_ids, expected_candidates = rows(position)
                    actual_ids = stream.read_topk(position)
                    actual_candidates = stream.read_candidates(position)
                    self.assertEqual(actual_ids.dtype, np.dtype(np.int32))
                    self.assertEqual(actual_candidates.dtype, np.dtype(np.bool_))
                    np.testing.assert_array_equal(actual_ids, expected_ids)
                    np.testing.assert_array_equal(actual_candidates, expected_candidates)
                    # Full physical rows have zero unused storage bits/bytes;
                    # logical length is causal, not byte-rounded or max-width.
                    packed = (directory / "candidates.u8").read_bytes()[position * 3:(position + 1) * 3]
                    visible = (position + 1) // 2
                    expected = np.packbits(expected_candidates.reshape(-1), bitorder="little").tobytes()
                    self.assertEqual(packed, expected + bytes(3 - (visible + 7) // 8))
                actual_ids[0, 0, 0] = 99
                actual_candidates[:] = False
                np.testing.assert_array_equal(stream.read_topk(38), rows(38)[0])
                np.testing.assert_array_equal(stream.read_candidates(38), rows(38)[1])
                self.assertTrue(stream.unchanged())
                retained = stream.read_topk(37), stream.read_candidates(37)
            np.testing.assert_array_equal(retained[0], rows(37)[0])
            np.testing.assert_array_equal(retained[1], rows(37)[1])

    def test_full_source_candidate_rows_preserve_pinned_partial_block_future_bits(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "full"
            expected = []
            with SelectionStream.create(directory, length=7, topk=3, ratio=1, has_candidates=True,
                                        binding=BINDING, candidate_width="full") as stream:
                for position in range(7):
                    mask = np.zeros((1, 1, 7), dtype=np.bool_)
                    first = position // 2 * 2
                    mask[..., first:min(first + 2, 7)] = True
                    expected.append(mask.copy())
                    stream.write(position, rows(position, ratio=1)[0], mask)
                manifest = stream.finalize()
            self.assertEqual(manifest["candidate_width"], "full")
            with SelectionStream.open(directory, binding=BINDING) as stream:
                for position, mask in enumerate(expected):
                    np.testing.assert_array_equal(stream.read_candidates(position), mask)
                # Future key1 belongs to the producer's pinned partial block.
                # This is not the same physical mask as a visible-only row.
                self.assertEqual(stream.read_candidates(0).tolist(), [[[True, True, False, False, False, False, False]]])
                returned = stream.read_candidates(0)
                returned.fill(False)
                np.testing.assert_array_equal(stream.read_candidates(0), expected[0])
            raw = (directory / "candidates.u8").read_bytes()
            self.assertEqual(raw, b"".join(np.packbits(mask.reshape(-1), bitorder="little").tobytes()
                                            for mask in expected))
        with tempfile.TemporaryDirectory() as root:
            for mode in ("other", True):
                with self.assertRaisesRegex(ValueError, "candidate width"):
                    SelectionStream.create(Path(root) / "bad", length=3, topk=3, ratio=1,
                                           has_candidates=True, binding=BINDING, candidate_width=mode)
            with self.assertRaisesRegex(ValueError, "candidate width"):
                SelectionStream.create(Path(root) / "bad", length=3, topk=3, ratio=1,
                                       has_candidates=False, binding=BINDING, candidate_width="full")

    def test_noncontiguous_and_big_endian_i32_preserve_exact_values(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "stream"
            with SelectionStream.create(directory, length=3, topk=3, ratio=1,
                                        has_candidates=True, binding=BINDING) as stream:
                for position in range(3):
                    width = position + 1
                    ids = np.array([2**31 - 1, 5, -1], dtype=">i4")[:width]
                    expanded = np.empty((1, 1, width * 2), dtype=">i4")
                    expanded[..., ::2] = ids
                    candidates = np.array([True, False, True])[:width][::-1].reshape(1, 1, width)
                    stream.write(position, expanded[..., ::2], candidates)
                    np.testing.assert_array_equal(stream.read_topk(position), ids.reshape(1, 1, width))
                    np.testing.assert_array_equal(stream.read_candidates(position), candidates)
                stream.finalize()
            with SelectionStream.open(directory, binding=BINDING) as stream:
                np.testing.assert_array_equal(stream.read_topk(2), np.array([[[2**31 - 1, 5, -1]]], dtype=np.int32))

    def test_no_candidates_and_all_zero_visible_rows_are_real_written_rows(self):
        with tempfile.TemporaryDirectory() as root:
            directory, manifest = self.make_stream(root, length=3, ratio=8, has_candidates=False)
            self.assertEqual(set(manifest["files"]), {"topk.i32"})
            self.assertFalse((directory / "candidates.u8").exists())
            with SelectionStream.open(directory, binding=BINDING) as stream:
                for position in range(3):
                    self.assertEqual(stream.read_topk(position).shape, (1, 1, 0))
                with self.assertRaisesRegex(ValueError, "disabled"):
                    stream.read_candidates(0)
        with tempfile.TemporaryDirectory() as root:
            directory, manifest = self.make_stream(root, length=3, ratio=8)
            self.assertEqual(manifest["files"]["candidates.u8"]["bytes"], 0)
            with SelectionStream.open(directory, binding=BINDING) as stream:
                self.assertEqual(stream.read_candidates(2).shape, (1, 1, 0))

    def test_incomplete_and_holey_streams_cannot_be_finalized_or_reopened(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "stream"
            with SelectionStream.create(directory, length=3, topk=3, ratio=2,
                                        has_candidates=True, binding=BINDING) as stream:
                with self.assertRaisesRegex(ValueError, "holes"):
                    stream.write(1, *rows(1))
                with self.assertRaisesRegex(ValueError, "not been written"):
                    stream.read_topk(0)
                stream.write(0, *rows(0))
                with self.assertRaisesRegex(ValueError, "duplicates"):
                    stream.write(0, *rows(0))
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    stream.finalize()
                with self.assertRaises(FileNotFoundError):
                    SelectionStream.open(directory, binding=BINDING)
            self.assertFalse((directory / "manifest.json").exists())
            with self.assertRaises(FileNotFoundError):
                SelectionStream.open(directory, binding=BINDING)
            with self.assertRaisesRegex(ValueError, "empty"):
                SelectionStream.create(directory, length=3, topk=3, ratio=2,
                                       has_candidates=True, binding=BINDING)

    def test_extra_rows_invalid_positions_and_closed_streams_fail(self):
        with tempfile.TemporaryDirectory() as root:
            directory, _ = self.make_stream(root, length=3)
            with SelectionStream.open(directory, binding=BINDING) as stream:
                for position in (-1, 3, True, 1.0):
                    with self.subTest(position=position), self.assertRaises(ValueError):
                        stream.read_topk(position)
                    with self.assertRaises(ValueError):
                        stream.read_candidates(position)
                with self.assertRaisesRegex(ValueError, "not writable"):
                    stream.write(0, *rows(0))
                with self.assertRaisesRegex(ValueError, "finalized"):
                    stream.finalize()
            stream.close()
            for action in (lambda: stream.read_topk(0), lambda: stream.read_candidates(0),
                           stream.unchanged, stream.finalize):
                with self.assertRaisesRegex(ValueError, "closed"):
                    action()
        with tempfile.TemporaryDirectory() as root:
            with SelectionStream.create(Path(root) / "stream", length=1, topk=3, ratio=2,
                                        has_candidates=True, binding=BINDING) as stream:
                stream.write(0, *rows(0))
                with self.assertRaisesRegex(ValueError, "outside"):
                    stream.write(1, *rows(1))
                stream.finalize()
                with self.assertRaisesRegex(ValueError, "not writable"):
                    stream.write(0, *rows(0))

    def test_wrong_shapes_dtypes_ids_and_missing_or_extra_candidates_fail(self):
        with tempfile.TemporaryDirectory() as root:
            with SelectionStream.create(Path(root) / "stream", length=1, topk=3, ratio=1,
                                        has_candidates=True, binding=BINDING) as stream:
                ids, candidates = rows(0, ratio=1)
                invalid = [
                    (ids.reshape(1), candidates), (ids.astype(np.int64), candidates),
                    (np.array([[[2**31]]], dtype=np.int64), candidates),
                    (np.array([[[-2]]], dtype=np.int32), candidates),
                    (ids, candidates.reshape(1)), (ids, candidates.astype(np.uint8)),
                    (ids, None), (ids.tolist(), candidates),
                ]
                for bad_ids, bad_candidates in invalid:
                    with self.subTest(ids=bad_ids, candidates=bad_candidates), self.assertRaises(ValueError):
                        stream.write(0, bad_ids, bad_candidates)
                stream.write(0, ids, candidates)
                stream.finalize()
        with tempfile.TemporaryDirectory() as root:
            with SelectionStream.create(Path(root) / "stream", length=1, topk=3, ratio=1,
                                        has_candidates=False, binding=BINDING) as stream:
                with self.assertRaisesRegex(ValueError, "disabled"):
                    stream.write(0, *rows(0, ratio=1))

    def test_geometry_and_binding_reject_coercions_and_file_extent_overflow(self):
        with tempfile.TemporaryDirectory() as root:
            arguments = dict(length=3, topk=3, ratio=2, has_candidates=True, binding=BINDING)
            for change in (dict(length=0), dict(length=True), dict(topk=-1), dict(ratio=0),
                           dict(ratio=2.0), dict(has_candidates=1), dict(length=sys.maxsize),
                           dict(topk=sys.maxsize), dict(binding={1: "key"}),
                           dict(binding={"tuple": (1, 2)}), dict(binding={"nan": float("nan")})):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    SelectionStream.create(Path(root) / "stream", **(arguments | change))

    def test_binding_is_snapshotted_and_requires_exact_complete_identity(self):
        with tempfile.TemporaryDirectory() as root:
            binding = json.loads(json.dumps(BINDING))
            directory = Path(root) / "stream"
            with SelectionStream.create(directory, length=1, topk=3, ratio=2,
                                        has_candidates=True, binding=binding) as stream:
                binding["producer"]["layer"] = 21
                stream.write(0, *rows(0))
                manifest = stream.finalize()
                manifest["binding"]["producer"]["layer"] = 22
                self.assertTrue(stream.unchanged())
            for key in BINDING:
                wrong = json.loads(json.dumps(BINDING))
                del wrong[key]
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "binding mismatch"):
                    SelectionStream.open(directory, binding=wrong)
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                SelectionStream.open(directory, binding=binding)
            wrong = json.loads(json.dumps(BINDING))
            wrong["producer"]["layer"] = 20.0
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                SelectionStream.open(directory, binding=wrong)
            with SelectionStream.open(directory, binding=BINDING) as stream:
                self.assertTrue(stream.unchanged())

    def test_missing_truncated_extended_and_same_size_corrupt_files_fail_open(self):
        for name in ("topk.i32", "candidates.u8"):
            for damage in ("missing", "truncate", "extend", "corrupt"):
                with self.subTest(name=name, damage=damage), tempfile.TemporaryDirectory() as root:
                    directory, _ = self.make_stream(root, length=5)
                    path = directory / name
                    if damage == "missing":
                        path.unlink()
                    elif damage == "truncate":
                        with path.open("r+b") as target:
                            target.truncate(path.stat().st_size - 1)
                    elif damage == "extend":
                        with path.open("ab") as target:
                            target.write(b"x")
                    else:
                        with path.open("r+b") as target:
                            target.write(b"\xff")
                    with self.assertRaises((ValueError, OSError)):
                        SelectionStream.open(directory, binding=BINDING)

    def test_changed_held_data_manifest_replacement_and_directory_replacement_fail_boundaries(self):
        for damage in ("data", "manifest", "replace", "directory", "touch"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as root:
                directory, _ = self.make_stream(root, length=5)
                stream = SelectionStream.open(directory, binding=BINDING)
                if damage == "data":
                    with (directory / "topk.i32").open("r+b") as target:
                        target.write(b"\xff")
                elif damage == "manifest":
                    with (directory / "manifest.json").open("r+b") as target:
                        target.write(b" ")
                elif damage == "replace":
                    path = directory / "topk.i32"
                    replacement = directory / "replacement"
                    replacement.write_bytes(path.read_bytes())
                    replacement.replace(path)
                    # Reads use the held file, not a silently reopened replacement.
                    np.testing.assert_array_equal(stream.read_topk(4), rows(4)[0])
                elif damage == "directory":
                    directory.rename(Path(root) / "moved")
                    directory.mkdir()
                else:
                    path = directory / "topk.i32"
                    info = path.stat()
                    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
                with self.assertRaises((ValueError, OSError)):
                    stream.unchanged()
                with self.assertRaises((ValueError, OSError)):
                    stream.close()
                stream.close()

    def test_mutation_of_written_data_or_sparse_padding_before_finalize_is_not_blessed(self):
        for name in ("topk.i32", "candidates.u8"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                directory = Path(root) / "stream"
                stream = SelectionStream.create(directory, length=3, topk=3, ratio=2,
                                                has_candidates=True, binding=BINDING)
                for position in range(3):
                    stream.write(position, *rows(position))
                # Position zero has no logical values. Corrupting its physical
                # padding must still fail rather than become a recorded hash.
                with (directory / name).open("r+b") as target:
                    target.write(b"\xff")
                with self.assertRaisesRegex(ValueError, "hash changed"):
                    stream.finalize()
                self.assertFalse((directory / "manifest.json").exists())
                with self.assertRaises(ValueError):
                    stream.close()

    def test_invalid_manifest_completion_geometry_encoding_and_inventory_fail(self):
        changes = [dict(rows_written=1), dict(rows_written=True), dict(length=0), dict(ratio=0),
                   dict(topk_dtype=">i4"), dict(candidate_bitorder="big"), dict(files={}),
                   dict(schema="other"), dict(candidate_width="other"), dict(extra="unrecognized")]
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as root:
                directory, manifest = self.make_stream(root, length=3)
                (directory / "manifest.json").write_text(json.dumps(manifest | change))
                with self.assertRaises(ValueError):
                    SelectionStream.open(directory, binding=BINDING)

    def test_symlinked_data_files_and_directory_cannot_substitute_for_held_objects(self):
        with tempfile.TemporaryDirectory() as root:
            directory, _ = self.make_stream(root, length=3)
            path = directory / "topk.i32"
            saved = Path(root) / "saved"
            path.rename(saved)
            path.symlink_to(saved)
            with self.assertRaises(OSError):
                SelectionStream.open(directory, binding=BINDING)
        with tempfile.TemporaryDirectory() as root:
            directory, _ = self.make_stream(root, length=3)
            alias = Path(root) / "alias"
            alias.symlink_to(directory, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                SelectionStream.open(alias, binding=BINDING)


if __name__ == "__main__":
    unittest.main()
