"""Tiny wire fixtures and metadata-only C10 receipt checks; no model data."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import adr066_iq_publication as iq
import verify_adr066_lossless as audit


IQ2, IQ3 = 'deepseek41-iq2', 'deepseek41-iq3'


def string(value):
    data = value.encode()
    return struct.pack('<Q', len(data)) + data


def read_member(profile, tag, size, *, dataset=None, scope='text'):
    data = struct.pack('<4sIQQ', b'GGUF', 3, 1, int(dataset is not None))
    if dataset is not None:
        data += string('hf2q.imatrix.datasets') + dataset
    data += string('tensor') + struct.pack('<IQQIQ', 2, 256, 1, tag, 0)
    with tempfile.TemporaryFile() as f:
        f.write(data.ljust(audit.aligned(len(data), 32), b'\0') + bytes(size))
        f.seek(0)
        outputs = {}
        meta = audit.gguf(f, scope, outputs, profile=profile)
        return meta, outputs[scope, 'tensor']


def sample_counts(layer, total):
    # Satisfy the audited summary, not a reconstruction of the private counts.
    zeros = set(layer['zero'])
    remaining = 384 - len(zeros) - 2
    mean, extra = divmod(total - layer['max'] - max(1, layer['min']), remaining)
    values = iter([layer['max'], max(1, layer['min'])] + [mean + (i < extra) for i in range(remaining)])
    return [0 if i in zeros else next(values) for i in range(384)]


def example(profile):
    raw = iq.C7B.read_bytes()
    lock = json.loads(raw)
    report = lock['report']
    bindings, outputs = [], {}
    code = 'iq2' if profile == IQ2 else 'iq3'
    for layer in lock['audit']['layers']:
        counts = sample_counts(layer, report['assignments_per_bank'])
        for role in ('gate', 'up', 'down'):
            name = f'blk.{layer["layer"]}.ffn_{role}_exps.weight'
            rows, width, suffix = (5120, 2304, '_s') if role == 'down' else (2304, 5120, '_xxs')
            bindings.append(dict(source_tensor=name, target_tensor=name, start_row=0, rows=384 * rows,
                                 n_per_row=width, n_mat=384, codec=code + suffix, counts=counts,
                                 disposition='applied_tensor'))
            outputs['text', name] = audit.Tensor(-1, 0, 0, (code + suffix).upper(), (384, rows, width))
    table = 'Q5_K' if profile == IQ2 else 'Q6_K'
    outputs['text', 'per_layer_token_embd.weight'] = audit.Tensor(-1, 0, 0, table, (768022850, 256))
    imatrix = dict(sha256=report['imatrix_sha256'], bytes=lock['imatrix_bytes'], datasets=['cdv3'],
                   origin_url=iq.ORIGIN, reference_lock_sha256=hashlib.sha256(raw).hexdigest(), bindings=bindings)
    return imatrix, outputs


class NativeIQTest(unittest.TestCase):
    def setUp(self):
        self.official = audit.load(audit.INVENTORY.read_bytes())['hub']['official']['files']
        files = [dict(path=k, size=v['size'], sha256=v['lfs_sha256']) for k, v in sorted(self.official.items())
                 if k.endswith('.safetensors')]
        h = hashlib.sha256(b'hf2q.local-source.v1\0')
        for item in files:
            name = string(item['path'])
            h.update(name + struct.pack('<Q', item['size']) + item['sha256'].encode())
        self.source = dict(kind='local_directory', root='/fixture', snapshot_sha256=h.hexdigest(), files=files)
        self.path = Path('/fixture/generation/manifest.hf2q.json')
        self.manifest = dict(sha256='a' * 64, bytes=100)

    def receipt(self, profile, calibration):
        return dict(schema_version=3, quant_selector=profile, source=self.source, imatrix=calibration,
                    converter=dict(package='hf2q', version='0.1.37', git_commit='1' * 40),
                    output=dict(path=str(self.path), size=100, sha256='a' * 64),
                    excluded_dspark=dict(tensor_count=1, status='excluded_from_base_gguf'),
                    excluded_vision=dict(tensor_count=1, status='excluded_from_base_gguf'),
                    peak_chunk_bound=dict(strategy='row_aligned_tensor_chunks', scope='all_streamed_tensors',
                                          max_chunk_elements=256, max_input_f32_bytes=1024,
                                          max_f16_roundtrip_f32_bytes=0, max_quantized_payload_bytes=210,
                                          max_working_vec_bytes=1234))

    def check(self, receipt, profile=IQ2):
        return iq.check_receipt(receipt, self.manifest, self.path, profile, self.official)

    def test_publication_rejects_substituted_profile_or_aliased_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).resolve() / 'iq.hf2q.json'
            generation = 'd18d4ec0-acc0-42de-85b7-af823b766d51'
            key = hashlib.sha256(b'hf2q\0split-gguf-publication\0v1\0' + string(path.name)).hexdigest()
            root = path.parent / '.hf2q-split-generations' / key / generation
            root.mkdir(parents=True)
            data = json.dumps(dict(schema_version=1, kind='hf2q.split-gguf.manifest',
                                   generation=generation, profile=IQ3)).encode()
            (root / audit.MANIFEST).write_bytes(data)
            seal = dict(name=audit.MANIFEST, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            path.write_text(json.dumps(dict(schema_version=1, kind='hf2q.split-gguf.publication',
                                            generation=generation, manifest=seal)))
            with audit.Files() as files, self.assertRaisesRegex(ValueError, 'generation/profile'):
                audit.publication(files, path, profile=IQ2)
            (root / 'alias').hardlink_to(root / audit.MANIFEST)
            with audit.Files() as files, self.assertRaisesRegex(ValueError, 'aliased IQ member'):
                audit.publication(files, path, profile=IQ3)

    def test_wire_block_extents_and_profile_scope(self):
        for profile, tag, dtype, size in [(IQ2, 16, 'IQ2_XXS', 66), (IQ2, 22, 'IQ2_S', 82),
                                          (IQ2, 13, 'Q5_K', 176), (IQ3, 18, 'IQ3_XXS', 98),
                                          (IQ3, 21, 'IQ3_S', 110), (IQ3, 14, 'Q6_K', 210),
                                          (IQ3, 8, 'Q8_0', 272)]:
            with self.subTest(dtype=dtype):
                _, tensor = read_member(profile, tag, size)
                self.assertEqual((tensor.dtype, tensor.nbytes, tensor.shape), (dtype, size, (1, 256)))
                with self.assertRaisesRegex(ValueError, 'payload length'):
                    read_member(profile, tag, size - 1)
                with self.assertRaisesRegex(ValueError, 'unexpected GGUF type'):
                    read_member(profile, tag, size, scope='drafter')
                with self.assertRaisesRegex(ValueError, 'unexpected GGUF type'):
                    read_member(audit.PROFILE, tag, size)
        with self.assertRaisesRegex(ValueError, 'unexpected GGUF type'):
            read_member(audit.REDUCED, 16, 66)

    def test_datasets_must_be_single_string_array(self):
        array = struct.pack('<IIQ', 9, 8, 1) + string('cdv3')
        meta, _ = read_member(IQ2, 16, 66, dataset=array)
        self.assertEqual(meta['hf2q.imatrix.datasets'], ['cdv3'])
        for invalid in (struct.pack('<I', 8) + string('cdv3'), struct.pack('<IIQ', 9, 8, 2),
                        struct.pack('<IIQ', 9, 4, 1)):
            with self.assertRaisesRegex(ValueError, 'array type or size'):
                read_member(IQ2, 16, 66, dataset=invalid)

    def test_native_metadata_binds_every_projection(self):
        for profile in (IQ2, IQ3):
            calibration, outputs = example(profile)
            summary = self.check(self.receipt(profile, calibration), profile)
            self.assertEqual((summary['binding_count'], summary['zero_count_gate_experts']), (120, 70))
            iq.check_tensors(outputs, profile)
            meta = {f'hf2q.imatrix.{k}': calibration[k] for k in
                    ('sha256', 'origin_url', 'datasets', 'reference_lock_sha256')}
            encoded = json.dumps(calibration['bindings'], separators=(',', ':'))
            meta.update({'hf2q.imatrix.bindings': encoded, 'deepseek41.block_count': 40,
                         'deepseek41.embedding_length': 5120, 'deepseek41.expert_count': 384,
                         'deepseek41.expert_used_count': 6, 'deepseek41.expert_feed_forward_length': 2304,
                         'deepseek41.ple.layers': [1, 14], 'deepseek41.embedding_length_per_layer_input': 256})
            self.assertEqual(iq.check_metadata(meta, calibration), hashlib.sha256(encoded.encode()).hexdigest())
            for key, value in [('hf2q.imatrix.datasets', ['third-party']), ('hf2q.imatrix.bindings', '[]'),
                               ('hf2q.imatrix.sha256', '0' * 64), ('hf2q.quantization.interim', True),
                               ('deepseek41.expert_count', 128), ('deepseek41.ple.layers', [14, 1])]:
                with self.subTest(profile=profile, key=key), self.assertRaises(ValueError):
                    iq.check_metadata({**meta, key: value}, calibration)

    def test_rejects_misbound_manifest_source_or_calibration(self):
        calibration, _ = example(IQ2)
        receipt = self.receipt(IQ2, calibration)
        for update in (dict(quant_selector=IQ3), dict(schema_version=1), dict(imatrix=None),
                       dict(peak_chunk_bound={}), dict(excluded_dspark=dict(tensor_count=1, status='none_detected')),
                       dict(output=dict(receipt['output'], path='foreign/manifest.hf2q.json')),
                       dict(output=dict(receipt['output'], sha256='b' * 64)),
                       dict(source=dict(self.source, snapshot_sha256='b' * 64)),
                       dict(source=dict(self.source, files=self.source['files'][:-1]))):
            with self.assertRaises(ValueError):
                self.check({**receipt, **update})
        for update in (dict(interim=True), dict(bytes=1), dict(datasets=['other']), dict(origin_url='fixture://'),
                       dict(sha256='0' * 64), dict(reference_lock_sha256='0' * 64)):
            with self.assertRaisesRegex(ValueError, 'native C7b'):
                self.check(dict(receipt, imatrix={**calibration, **update}))
        self.source['files'][0]['sha256'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'wrong Flash-1214 source shard'):
            self.check(receipt)

    def test_rejects_wrong_counts_span_alias_and_codec(self):
        calibration, _ = example(IQ2)
        bindings = calibration['bindings']
        receipt = self.receipt(IQ2, calibration)
        gate, up = bindings[:2]
        for update in (dict(rows=2304), dict(start_row=False), dict(n_per_row=2304), dict(n_mat=1),
                       dict(disposition='not_applied_codec_does_not_consume_importance'),
                       dict(codec='iq3_xxs'), dict(target_tensor=gate['target_tensor']),
                       dict(source_tensor=gate['source_tensor']), dict(counts=up['counts'][::-1])):
            bindings[1] = {**up, **update}
            with self.assertRaises(ValueError):
                self.check(receipt)
        bindings[1] = up
        gate['counts'][0] += 1
        with self.assertRaisesRegex(ValueError, 'counts differ from C7b'):
            self.check(receipt)

    def test_rejects_wrong_expert_and_table_storage(self):
        _, outputs = example(IQ3)
        for name in ('blk.0.ffn_down_exps.weight', 'blk.38.ffn_gate_exps.weight', 'per_layer_token_embd.weight'):
            key = 'text', name
            for changed in (replace(outputs[key], dtype='Q8_0'), replace(outputs[key], shape=outputs[key].shape[::-1])):
                with self.assertRaisesRegex(ValueError, 'wrong IQ codec or shape'):
                    iq.check_tensors({**outputs, key: changed}, IQ3)
        del outputs['text', 'blk.39.ffn_up_exps.weight']
        with self.assertRaisesRegex(ValueError, 'missing IQ tensor'):
            iq.check_tensors(outputs, IQ3)


if __name__ == '__main__':
    unittest.main()
