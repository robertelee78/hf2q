#!/usr/bin/env python3
"""Malformed source catalogs and pinned source admission failures."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from family_reference_catalog import catalog, verify_index
from verify_family_hub import SOURCES, local


class ReferenceCatalogTests(unittest.TestCase):
    @staticmethod
    def header(start, end):
        return json.dumps({"x": {"shape": [2], "dtype": "BF16", "data_offsets": [start, end]}}).encode()

    def test_rejects_duplicate_key_before_json_overwrites_it(self):
        raw = self.header(0, 4)
        duplicate = raw[:-1] + b"," + raw[1:]
        with self.assertRaisesRegex(ValueError, "duplicate JSON member: x"):
            catalog(duplicate, len(duplicate) + 12)

    def test_rejects_bad_extents(self):
        for start, end, available in [(0, 4, 3), (0, 4, 5), (1, 5, 5), (0, 2, 2), (False, 4, 4)]:
            with self.subTest(start=start, end=end, available=available):
                raw = self.header(start, end)
                with self.assertRaises(ValueError):
                    catalog(raw, len(raw) + 8 + available)

    def test_rejects_missing_misplaced_and_duplicate_tensors(self):
        raw = self.header(0, 4)
        shard = catalog(raw, len(raw) + 12)
        index = {"metadata": {"total_size": 4}, "weight_map": {"x": "first"}}
        for shards in [{}, {"other": shard}, {"first": shard, "other": shard}]:
            with self.subTest(shards=shards), self.assertRaises(ValueError):
                verify_index(index, shards)

    def test_whole_file_extents_are_not_valid_official_tensor_extents(self):
        raw = self.header(0, 4)
        size = len(raw) + 12
        shards = {"first": catalog(raw, size)}
        index = {"metadata": {"total_size": size}, "weight_map": {"x": "first"}}
        with self.assertRaisesRegex(ValueError, "index byte count"):
            verify_index(index, shards)
        self.assertEqual(verify_index(index, shards, includes_headers=True), {"x": "first"})
        index["metadata"]["total_size"] -= 1
        with self.assertRaisesRegex(ValueError, "index byte count"):
            verify_index(index, shards, includes_headers=True)

    def test_local_admission_rejects_wrong_revision_license_and_same_size_mutation(self):
        repo, revision = SOURCES["069"]["target"]
        original = b"abc"
        identity = {"size": 3, "git_blob_sha1": hashlib.sha1(b"blob 3\0" + original).hexdigest(),
                    "sha256": hashlib.sha256(original).hexdigest()}
        entry = {"repo": repo, "revision": revision, "license": "apache-2.0",
                 "files": {"config.json": identity}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / repo / revision
            path.mkdir(parents=True)
            for change, cause in [({"revision": "0" * 40}, "revision"),
                                  ({"license": None}, "license"), ({}, "inventory")]:
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, cause):
                    local("069", {"target": dict(entry, **change)}, "target", root, False)
            (path / "config.json").write_bytes(b"abd")
            with self.assertRaisesRegex(ValueError, "Git blob differs"):
                local("069", {"target": entry}, "target", root, False)


if __name__ == "__main__":
    unittest.main()
