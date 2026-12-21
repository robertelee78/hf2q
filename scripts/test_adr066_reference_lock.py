#!/usr/bin/env python3
"""Small, offline failure-path tests for the developer reference verifier."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import verify_adr066_reference_lock as verifier
import verify_adr066_release_binary as release


class ReferenceVerificationTests(unittest.TestCase):
    def setUp(self):
        self.data = b"a small shard\0with payload"
        self.identity = {"size": len(self.data), "git_blob_sha1": "a" * 40,
                         "lfs_size": len(self.data), "lfs_sha256": hashlib.sha256(self.data).hexdigest()}
        self.entry = {"repo": "owner/model", "revision": "b" * 40, "files": {"shard.bin": self.identity}}

    def metadata(self):
        return {"sha": self.entry["revision"], "siblings": [
            {"rfilename": "shard.bin", "size": len(self.data), "blobId": "a" * 40,
             "lfs": {"size": len(self.data), "sha256": self.identity["lfs_sha256"]}}]}

    def test_stream_receipt_matches_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "shard.bin").write_bytes(self.data)
            receipt = verifier.verify_local(self.entry, tmp)
            self.assertEqual(receipt["files"]["shard.bin"]["sha256"], self.identity["lfs_sha256"])
            self.assertEqual(receipt["proof"], "fresh-local-payload-hashes")

    def test_same_size_corruption_is_not_metadata_proof(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "shard.bin").write_bytes(b"X" + self.data[1:])
            with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                verifier.verify_local(self.entry, tmp)

    def test_missing_member_fails_before_hashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "missing member"):
                verifier.verify_local(self.entry, tmp)

    def test_non_lfs_member_uses_git_blob_not_plain_sha1(self):
        identity = {"size": len(self.data), "git_blob_sha1": hashlib.sha1(
            b"blob " + str(len(self.data)).encode() + b"\0" + self.data).hexdigest()}
        verifier.verify_bytes(self.data, identity, "tokenizer.json")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "tokenizer.json").write_bytes(self.data)
            entry = dict(self.entry, files={"tokenizer.json": identity})
            verifier.verify_local(entry, tmp)
            (Path(tmp) / "tokenizer.json").write_bytes(b"X" + self.data[1:])
            with self.assertRaisesRegex(ValueError, "Git blob differs"):
                verifier.verify_local(entry, tmp)

    def test_wrong_revision_is_rejected(self):
        info = self.metadata()
        info["sha"] = "c" * 40
        with self.assertRaisesRegex(ValueError, "different revision"):
            verifier.verify_hub(self.entry, lambda _: json.dumps(info).encode())

    def test_hub_missing_extra_and_corrupt_identity_fail(self):
        for change in ("missing", "extra", "hash", "size", "duplicate"):
            with self.subTest(change=change):
                info = self.metadata()
                if change == "missing":
                    info["siblings"] = []
                elif change == "extra":
                    info["siblings"].append(dict(info["siblings"][0], rfilename="extra.bin"))
                elif change == "duplicate":
                    info["siblings"].append(info["siblings"][0])
                elif change == "hash":
                    info["siblings"][0]["lfs"]["sha256"] = "0" * 64
                else:
                    info["siblings"][0]["size"] += 1
                with self.assertRaises(ValueError):
                    verifier.verify_hub(self.entry, lambda _: json.dumps(info).encode())

    def test_unsafe_member_and_escaping_symlink_fail(self):
        for name in ("../outside", "/absolute", "nested/../outside", "a\\b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                verifier.member_path(name)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "pack"
            root.mkdir()
            outside = Path(tmp) / "outside"
            outside.write_bytes(self.data)
            (root / "shard.bin").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "escapes local root"):
                verifier.verify_local(self.entry, root)

    def test_large_hash_needs_explicit_reservation_flag(self):
        entry = dict(self.entry, files={"big": dict(self.identity, size=65 * 1024 * 1024)})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "reserved host window"):
                verifier.verify_local(entry, tmp)

    def test_reject_mixed_checkpoint_members(self):
        raw = verifier.DEFAULT_LOCK.read_bytes()
        verifier.validate_lock(json.loads(raw))
        for section, name, error in [
            ("official", "config.json", "geometry"),
            ("official", "model-00004-of-00048.safetensors", "reused from 1017"),
            ("lossless", "chat_template.jinja", "prompt member"),
            ("lossless", "engram/model-00048-of-00048.safetensors", "Engram"),
        ]:
            with self.subTest(name=name):
                lock = json.loads(raw)
                old = lock["hub"]["official_previous"]["files"][Path(name).name]
                lock["hub"][section]["files"][name] = dict(old)
                if name == "config.json":
                    lock["hub"][section]["files"][name]["size"] += 1
                with self.assertRaisesRegex(ValueError, error):
                    verifier.validate_lock(lock)


class ReleaseStreamSafetyTests(unittest.TestCase):
    def test_release_reader_refuses_unbounded_read(self):
        reader = release.HashingReader(io.BytesIO(b"archive"))
        with self.assertRaisesRegex(ValueError, "unbounded release read"):
            reader.read()

    def test_release_reader_refuses_more_than_pinned_asset_size(self):
        reader = release.HashingReader(io.BytesIO(b"X"))
        reader.count = release.ASSET_SIZE
        with self.assertRaisesRegex(ValueError, "exceeds pinned size"):
            reader.read(1)


if __name__ == "__main__":
    unittest.main()
