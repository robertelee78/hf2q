"""Adversarial file-boundary cases for the offline C9a audit."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import verify_adr066_lossless as audit


def string(s):
    return struct.pack('<Q', len(s)) + s


def member(offset=0, count=32):
    meta = string(b'general.architecture') + struct.pack('<I', 8) + string(b'deepseek41')
    meta += string(b'tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, 2) + string(b'a') + string(b'bc')
    header = struct.pack('<4sIQQ', b'GGUF', 3, 1, 2) + meta
    header += string(b'weight') + struct.pack('<IQQIQ', 2, count, 2, 39, offset)
    return header.ljust((len(header) + 31) // 32 * 32, b'\0') + bytes(range(34))


class FilesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / 'shard'

    def test_split_id_binds_order_and_size(self):
        a, b = ({'bytes': 200 + n, 'sha256': bytes([n] * 32).hex()} for n in range(2))
        identity = audit.text_identity([a, b])
        self.assertNotEqual(identity, audit.text_identity([b, a]))
        self.assertNotEqual(identity, audit.text_identity([a, dict(b, bytes=202)]))

    def test_descriptor_binds_generation_to_logical_leaf(self):
        leaf = 'DeepSeek-V4.1-Flash-1017-deepseek41-mxfp4-lossless.hf2q.json'
        key = 'ad9d5f9cfa75502284d2121ac81eeac5201365c869c7f672171e680ae5fe0d78'
        gen = '102a2411-a917-462d-becb-11a2c7aa3815'
        directory = self.root / '.hf2q-split-generations' / key / gen
        directory.mkdir(parents=True)
        (directory / audit.MANIFEST).write_bytes(b'{}')
        descriptor = self.root / leaf
        descriptor.write_text(json.dumps({
            'schema_version': 1, 'kind': 'hf2q.split-gguf.publication', 'generation': gen,
            'manifest': {'name': audit.MANIFEST, 'bytes': 2, 'sha256': '0' * 64},
        }))
        with audit.Files() as files, self.assertRaisesRegex(ValueError, 'digest mismatch'):
            audit.publication(files, descriptor)
        descriptor.rename(self.path)
        with audit.Files() as files, self.assertRaises(FileNotFoundError):
            audit.publication(files, self.path)

    def test_names_do_not_escape_generation(self):
        self.path.write_bytes(b'abc')
        (self.root / 'link').symlink_to(self.path)
        with audit.Files() as files:
            for name in ('link', '../shard', str(self.path)):
                with self.assertRaises(ValueError):
                    files.member(self.root, name)

    def test_digest_mismatch_and_file_replacement(self):
        self.path.write_bytes(b'abd')
        with audit.Files() as files:
            f = files.member(self.root, 'shard', 3)
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                audit.verify_hash((f, hashlib.sha256(b'abc').hexdigest(), False))
            self.path.rename(self.root / 'old')
            self.path.write_bytes(b'abd')
            with self.assertRaisesRegex(ValueError, 'changed'):
                files.unchanged()

    def test_gguf_exposes_logical_rows_not_padding(self):
        self.path.write_bytes(member())
        with self.path.open('rb') as f:
            outputs = {}
            meta = audit.gguf(f, 'text', outputs)
            self.assertEqual(meta['general.architecture'], 'deepseek41')
            t = outputs['text', 'weight']
            self.assertEqual((t.shape, t.dtype), ((2, 32), 'MXFP4'))
            self.assertEqual(t.read(17, 17), bytes(range(17, 34)))
            with self.assertRaises(ValueError):
                t.read(17, 18)
            f.seek(0)
            with self.assertRaisesRegex(ValueError, 'layout'):
                audit.gguf(f, 'text', outputs)

    def test_only_first_text_shard_can_be_metadata_only(self):
        for ordinal in [0, 1]:
            header = struct.pack('<4sIQQ', b'GGUF', 3, 0, 1)
            header += string(b'split.no') + struct.pack('<IH', 2, ordinal)
            self.path.write_bytes(header.ljust(64, b'\0'))
            with self.path.open('rb') as f:
                if ordinal == 0:
                    self.assertEqual(audit.gguf(f, 'text', {}), {'split.no': 0})
                else:
                    with self.assertRaisesRegex(ValueError, 'metadata-only'):
                        audit.gguf(f, 'text', {})

    def test_gguf_invalid_extent_block_and_offset(self):
        for data in (member()[:-1], member(count=31), member(offset=32), member() + bytes(64)):
            self.path.write_bytes(data)
            with self.path.open('rb') as f, self.assertRaises(ValueError):
                audit.gguf(f, 'text', {})

    def test_safetensors_rejects_aliases_gaps_and_wrong_index(self):
        def entry(offset):
            return {'dtype': 'F32', 'shape': [1], 'data_offsets': [offset, offset + 4]}
        for offset, shard in [(0, 'shard'), (5, 'shard'), (4, 'foreign')]:
            raw = json.dumps({'a': entry(0), 'b': entry(offset)}).encode()
            self.path.write_bytes(struct.pack('<Q', len(raw)) + raw + bytes(8))
            with self.path.open('rb') as f, self.assertRaises(ValueError):
                audit.safe_tensors(f, {'a': 'shard', 'b': shard}, {})
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            audit.load(b'{"a":"shard","a":"foreign"}')
