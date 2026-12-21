"""CPU-only synthetic checks for the F3 developer exporter; no upstream checkpoint required."""
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from adr066_oracle import graft, graft_donor, kernels
from verify_adr066_reference_lock import file_identity


def decode(data):
    """Read the wire without calling the producer's metadata or geometry helpers."""
    stream = io.BytesIO(data)

    def take(fmt):
        return struct.unpack('<' + fmt, stream.read(struct.calcsize('<' + fmt)))

    def string():
        return stream.read(take('Q')[0]).decode()

    magic, version, tensors, count = take('4sIQQ')
    if (magic, version, tensors, count) != (b'GGUF', 3, 8, 66):
        raise ValueError('unexpected envelope')
    fields = {}
    for _ in range(count):
        key, kind = string(), take('I')[0]
        if key in fields:
            raise ValueError('duplicate key')
        if kind == 8:
            value = string()
        elif kind == 4:
            value, = take('I')
        elif kind == 9:
            element, n = take('IQ')
            if element != (5 if key.endswith('.positions') else 4):
                raise ValueError('wrong signedness')
            value = list(take(f'{n}' + ('i' if element == 5 else 'I')))
        else:
            raise ValueError('unexpected metadata type')
        fields[key] = value
    catalog = [(string(), take('IQQQIQ')) for _ in range(tensors)]
    padding = -stream.tell() % 32
    if stream.read(padding) != bytes(padding):
        raise ValueError('nonzero padding')
    return fields, catalog, stream.read()


class GraftBoundary(unittest.TestCase):
    def test_fixture_wire_visibility_and_owner_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'boundary'
            graft.main(['fixture', '--output', str(out)])
            data = (out / 'bank.gguf').read_bytes()
            manifest = json.loads((out / 'manifest.json').read_bytes())
            self.assertEqual(manifest['mode'], 'fixture')
            self.assertEqual(manifest['bank']['sha256'], hashlib.sha256(data).hexdigest())
            fields, catalog, body = decode(data)
            self.assertEqual(fields['graft.kind'], 'prefill_kv')
            self.assertEqual(fields['graft.spec_version'], 2)
            self.assertEqual(fields['graft.family'], 'deepseek41_flash1214')
            self.assertEqual(fields['graft.content_sha256'], hashlib.sha256(body).hexdigest())
            proof = manifest['evidence']
            aliases = {}
            offset = 0
            for index, (owner, ratio, real, positions) in enumerate(((2, 2, 2, [0, 1]), (8, 2, 2, [0, 1]),
                                                                   (14, 2, 2, [0, 1]), (20, 1, 5, [0, 1, 2, 3]))):
                prefix = f'graft.region.{index}.'
                desc = {k[len(prefix):]: v for k, v in fields.items() if k.startswith(prefix)}
                self.assertEqual(desc['positions'], positions)
                self.assertEqual(desc['coordinates'], f'compressed_ratio_{ratio}')
                self.assertEqual(desc['owner'], [owner, 0])
                self.assertEqual(desc['site'], 'shared_compressed_kv')
                self.assertEqual(desc['role'], 'always_visible')
                self.assertEqual((desc['heads'], desc['head_dim']), (1, 512))
                self.assertEqual((desc['real_position_base'], desc['real_start'], desc['real_rows'],
                                  desc['bank_start'], desc['capacity']), (0, 0, real, real, real + len(positions)))
                self.assertEqual(desc['consumers'][::2], proof['aliases'][str(owner)])
                for layer, visit in zip(desc['consumers'][::2], desc['consumers'][1::2], strict=True):
                    self.assertEqual(visit, 0)
                    self.assertNotIn(layer, aliases)
                    aliases[layer] = owner
                size = len(positions) * 512 * 4
                key = body[offset:offset + size]
                for side in ('k', 'v'):
                    self.assertEqual(catalog.pop(0), (prefix + side, (3, len(positions), 1, 512, 0, offset)))
                    self.assertEqual(body[offset:offset + size], key)
                    offset += size
                self.assertEqual(struct.unpack_from('<f', key, 4)[0], [-.0625, -.125, -.25, -.5][index])
                self.assertEqual(struct.unpack_from('<f', key, 2048)[0], [-.75, -1.5, -3., -6.][index])
                self.assertTrue(all(word & 65535 == 0 for word, in struct.iter_unpack('<I', key)))
            self.assertEqual(len(body), offset)
            self.assertEqual(aliases, {i: (2 if i < 8 else 8 if i < 14 else 14 if i < 20 else 20) for i in range(2, 40)})
            rows = {(r['ratio'], r['real_tokens']): r for r in proof['selections']}
            self.assertEqual(rows[2, 1]['visible_physical_rows'], [2, 3])
            self.assertEqual(rows[2, 3]['visible_physical_rows'], [0, 2, 3])
            self.assertEqual(rows[2, 5]['visible_physical_rows'], [0, 1, 2, 3])
            self.assertEqual(rows[2, 5]['pending'], 1)
            self.assertEqual(rows[1, 5]['real_selected'], [0, 3])
            self.assertEqual(rows[1, 5]['visible_physical_rows'], [0, 3, 5, 6, 7, 8])
            with self.assertRaisesRegex(ValueError, 'new output'):
                graft.main(['fixture', '--output', str(out)])

    def test_bounds_determinism_and_rejection_before_publication(self):
        for context, length in ((0, 2), (1048577, 2), (3, 1), (3, 0), (3, 3), (3, 130)):
            with self.assertRaises(ValueError):
                list(graft.geometry(context, length))
        self.assertEqual([r['capacity'] for r in graft.geometry(1048576, 128)], [524352] * 3 + [1048704])
        values, _ = graft.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            a, b, bad = (Path(tmp) / name for name in ('a', 'b', 'bad'))
            graft.write_bank(a, 5, 4, values)
            graft.write_bank(b, 5, 4, dict(reversed(values.items())))
            self.assertEqual(a.read_bytes(), b.read_bytes())
            for change in ({24: values[20]}, {2: values[2].float()}, {8: values[8][:1]},
                           {20: torch.full_like(values[20], float('inf'))},
                           {14: torch.full_like(values[14], 65536.)}):
                with self.assertRaises(ValueError):
                    graft.write_bank(bad, 5, 4, values | change)
                self.assertFalse(bad.exists())

    def test_independent_shard_pin_and_stale_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            shard = root / 'weights.safetensors'
            shard.write_bytes(b'first')
            pin = {'size': 5, 'git_blob_sha1': 'b' * 40, 'lfs_sha256': hashlib.sha256(b'first').hexdigest()}
            entry = {'repo': 'tiny', 'revision': 'r', 'files': {shard.name: pin}}
            record = {'size': 5, 'git_blob_sha1': pin['git_blob_sha1'], 'sha256': pin['lfs_sha256'],
                      'file_identity': list(file_identity(shard.stat()))}
            receipt = {**entry, 'bytes': 5, 'proof': 'fresh-local-payload-hashes', 'files': {shard.name: record}}
            graft_donor.verify_snapshot(root, entry, receipt, initial=True)
            record['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                graft_donor.verify_snapshot(root, entry, receipt, initial=True)
            record['sha256'] = pin['lfs_sha256']
            replacement = root / 'replacement'
            replacement.write_bytes(b'other')
            replacement.replace(shard)
            with self.assertRaisesRegex(ValueError, 'changed checkpoint member'):
                graft_donor.verify_snapshot(root, entry, receipt, initial=False)

    def test_mapped_fp4_expert_uses_trained_scale_and_checks_coverage(self):
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            root = Path(tmp)
            part = 'tiny.safetensors'
            prefix = 'layers.1.ffn.experts.'
            state = {'layers.0.attn.wq_a.weight': torch.ones(1),
                     prefix + '0.weight': torch.full((1, 16), 0x22, dtype=torch.int8),
                     prefix + '0.scale': torch.tensor([[.5]]).to(torch.float8_e8m0fnu)}
            save_file(state, str(root / part))
            (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': dict.fromkeys(state, part)}))
            reader = graft_donor.LayerReader(root)
            with torch.device('meta'), graft_donor.checkpoint.parameter_allocation():
                linear = torch.nn.Module()
                linear.weight = torch.nn.Parameter(torch.empty(1, 16, dtype=torch.float4_e2m1fn_x2))
                linear.scale = torch.nn.Parameter(torch.empty(1, 1, dtype=torch.float8_e8m0fnu))
                linear.weight.scale = linear.scale
            with reader.scope('layers.1.'):
                graft_donor.bind_mapped(torch.nn.ModuleList([linear]), reader, prefix)
                x = torch.ones((1, 32)).to(torch.float8_e4m3fn)
                y = kernels.fp4_gemm(x, torch.ones(1, 1), linear.weight, linear.weight.scale, act_block_size=32)
                self.assertEqual(y.item(), 16.)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                with reader.scope('layers.1.'):
                    reader.parameter(prefix + '0.weight')


if __name__ == '__main__':
    unittest.main()
