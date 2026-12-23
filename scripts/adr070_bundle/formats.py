"""Read the H checkpoint and portable C2 bundle; no hf2q or model libraries."""
from collections import Counter
from hashlib import sha256
import math
import os
from pathlib import Path
import struct
import uuid

# Reuse the independent C9a auditor's bounded file handles and GGUF primitives.
from verify_adr066_lossless import (Header, Tensor, aligned, digest, document, load,
                                   require, text_identity, unique)

H = load((Path(__file__).resolve().parents[2] / 'docs/research/adr070-hub-lock.json').read_bytes())['target']
PROFILE = 'inkling2-source-preserved'
MAIN, DRAFT = 'model-00001-of-00001.safetensors', 'mtp.safetensors'
TEXT, VISION, MTP = 'inkling2.gguf', 'mmproj.gguf', 'dspark.gguf'
ARCH = {TEXT: 'inkling2_loop', VISION: 'inkling2_vision', MTP: 'inkling2_mtp'}
RECEIPT = 'conversion.tensor-receipt.json'
TYPES = {0: ('F32', 1, 4), 30: ('BF16', 1, 2), 40: ('NVFP4', 64, 36), 43: ('MXFP8', 32, 33)}


def fields(actual, expected, context):
    for key, value in expected.items():
        require(type(actual.get(key)) is type(value) and actual[key] == value, f'{context}: wrong {key}')


def coverage(actual, expected, context):
    missing, extra = expected - actual, actual - expected
    require(not missing and not extra,
            f'{context}: missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}')


def source_hash(name):
    item = H['files'][name]
    return item['lfs_sha256'] if 'lfs_sha256' in item else item['sha256']


def checkpoint(files, root, summary):
    assets, weights, source = {}, {}, {}
    for name in ('config.json', 'processor_config.json', 'hf_quant_config.json',
                 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json',
                 'tiktoken/tokenizer.model', 'chat_template.jinja', 'special_tokens_map.json',
                 'generation_config.json'):
        path = root / name
        data = files.member(path.parent, path.name, H['files'][name]['size']).read()
        observed = sha256(data).hexdigest()
        summary['source_sha256'][name] = observed
        require(observed == source_hash(name), f'{name}: not pinned H')
        assets[name] = data
    index = load(assets['model.safetensors.index.json'])['weight_map']
    for name in (MAIN, DRAFT):
        pin = H['headers'][name]
        f = weights[name] = files.member(root, name, H['files'][name]['size'])
        size = int.from_bytes(f.read(8), 'little')
        require(size == pin['header_bytes'], f'{name}: header extent')
        raw = f.read(size)
        require(sha256(raw).hexdigest() == pin['header_sha256'], f'{name}: H header identity')
        entries = load(raw)
        entries.pop('__metadata__', None)
        if name == MAIN:
            require(index == dict.fromkeys(entries, name), 'main index/header disagreement')
        require(Counter(t['dtype'] for t in entries.values()) == pin['dtypes'], f'{name}: inventory')
        end = 0
        for key, desc in sorted(entries.items(), key=lambda kv: kv[1]['data_offsets'][0]):
            start, stop = desc['data_offsets']
            dtype, shape = desc['dtype'], tuple(desc['shape'])
            width = {'BF16': 2, 'F32': 4, 'U8': 1, 'F8_E4M3': 1}[dtype]
            require(key not in source and start == end and stop - start == math.prod(shape) * width,
                    f'{key}: H extent')
            source[key] = Tensor(f.fileno(), size + 8 + start, stop - start, dtype, shape)
            end = stop
        require(end == pin['tensor_bytes'] == os.fstat(f.fileno()).st_size - size - 8, f'{name}: length')
    summary['physical_tensors'] = len(source)
    return assets, weights, source


class InklingHeader(Header):
    """Retain tokenizer and C1 arrays instead of skipping them."""
    elements_left = 1_000_000

    def value(self):
        tag = self.number('I')
        if tag == 8:
            return self.string()
        if tag != 9:
            return self.number(self.codes[tag])
        element, count = self.number('I'), self.number()
        self.elements_left -= count
        require(self.elements_left >= 0, 'oversize metadata arrays')
        if element == 8:
            return [self.string() for _ in range(count)]
        fmt = f'<{count}{self.codes[element]}'
        return list(struct.unpack(fmt, self.take(struct.calcsize(fmt))))


def gguf(f, member, outputs):
    h = InklingHeader(f)
    require(h.take(8) == b'GGUF\x03\0\0\0', f'{member}: expected GGUF v3')
    n, kv = h.number(), h.number()
    require(0 < n <= 1298 and 0 < kv <= 256, f'{member}: inventory')
    meta = unique((h.string(), h.value()) for _ in range(kv))
    require(meta.get('general.alignment', 32) == 32, f'{member}: alignment')
    rows = []
    for _ in range(n):
        name, rank = h.string(), h.number('I')
        require(1 <= rank <= 3, f'{name}: rank')
        dims = tuple(h.number() for _ in range(rank))
        tag = h.number('I')
        require(tag in TYPES, f'{name}: forbidden wire type {tag}')
        dtype, block, width = TYPES[tag]
        require(all(dims) and dims[0] % block == 0, f'{name}: block geometry')
        rows.append((h.number(), (member, name), math.prod(dims) // block * width, dtype, dims[::-1]))
    base, end = aligned(f.tell(), 32), 0
    for start, key, size, dtype, shape in sorted(rows):
        require(start == aligned(end, 32) and key not in outputs, f'{key}: overlapping or missing extent')
        outputs[key] = Tensor(f.fileno(), base + start, size, dtype, shape)
        end = start + size
    require(os.fstat(f.fileno()).st_size == base + aligned(end, 32), f'{member}: payload length')
    return meta


def bundle(files, path, summary):
    f = files.member(path.parent, path.name)
    manifest = document(f)
    summary['manifest_sha256'] = digest(f)
    gen = manifest['generation']
    require(str(uuid.UUID(gen)) == gen, 'invalid generation')
    fields(manifest, dict(kind='hf2q.split-gguf.manifest', schema_version=1, profile=PROFILE), 'manifest')
    text = manifest['text']
    shard, = text['shards']
    target = text_identity([shard])
    fields(text, dict(architecture=ARCH[TEXT], embedding_length=2304, identity_sha256=target), TEXT)
    summary.update(generation=gen, text_identity_sha256=target)
    records = {TEXT: shard}
    companions = unique((row['role'], row) for row in manifest['companions'])
    require(len(companions) == 2, 'expected exactly two companions')
    for role, name in [('vision-projector', VISION), ('dspark-drafter', MTP)]:
        entry = companions[role]
        fields(entry, dict(architecture=ARCH[name], embedding_length=2304,
                           target_identity_sha256=target), role)
        records[name] = entry['file']
    records[RECEIPT], = manifest['evidence']
    handles, outputs, metadata = {}, {}, {}
    for name, rec in records.items():
        require(rec['name'] == name, f'expected member {name}')
        f = handles[name] = files.member(path.parent, name, rec['bytes'])
        if name != RECEIPT:
            meta = metadata[name] = gguf(f, name, outputs)
            fields(meta, {
                'general.architecture': ARCH[name], 'hf2q.pair_schema_version': '1',
                'hf2q.pair_generation': gen, 'hf2q.inkling2.profile': PROFILE,
                'hf2q.catalog.source_repo': H['repo'], 'hf2q.catalog.source_revision': H['revision'],
            }, name)
            if name != TEXT:
                fields(meta, {
                    'hf2q.inkling2.target_architecture': ARCH[TEXT],
                    'hf2q.inkling2.target_embedding_length': 2304,
                    'hf2q.inkling2.source_sha256': source_hash(DRAFT if name == MTP else MAIN),
                }, name)
    receipt = document(handles[RECEIPT])
    inputs = summary['source_sha256'].keys() | {MAIN, DRAFT}
    fields(receipt, dict(schema='hf2q.inkling2.tensors.v1', generation=gen, profile=PROFILE,
                         source_repo=H['repo'], source_revision=H['revision'], text=text,
                         inputs={k: H['files'][k] for k in inputs}, companions=manifest['companions']), RECEIPT)
    for name, meta in metadata.items():
        fields(meta, {'hf2q.producer_version': receipt['producer'],
                      'hf2q.inkling2.compatibility': receipt['compatibility']}, name)
    summary.update(producer=receipt['producer'], compatibility=receipt['compatibility'])
    rows = unique(((r['member'], r['name']), r) for r in receipt['tensors'])
    coverage(rows.keys(), outputs.keys(), 'receipt vs GGUF')
    meta = metadata[TEXT]
    fields(meta, {
        'hf2q.mmproj_sha256': records[VISION]['sha256'],
        'hf2q.inkling2.mtp_sha256': records[MTP]['sha256'],
        'hf2q.catalog.config_sha256': source_hash('config.json'),
        'hf2q.catalog.processor_sha256': source_hash('processor_config.json'),
        'hf2q.catalog.index_sha256': source_hash('model.safetensors.index.json'),
        'hf2q.catalog.quant_sha256': source_hash('hf_quant_config.json'),
        'hf2q.catalog.main.expected_lfs_sha256': source_hash(MAIN),
        'hf2q.catalog.mtp.expected_lfs_sha256': source_hash(DRAFT),
        'hf2q.catalog.main.header_sha256': H['headers'][MAIN]['header_sha256'],
        'hf2q.catalog.mtp.header_sha256': H['headers'][DRAFT]['header_sha256'],
        'inkling2_loop.expert_encoding': 'nvfp4_64_amax_divisor_mxfp8_32_v1',
        'inkling2_loop.expert_gate_up_rows': 'alternating_to_split_values_and_scales',
        'inkling2_loop.nvfp4.scale_rule': 'f32[128]=amax[128]/outer_scale_denominator[1]',
        'inkling2_loop.mxfp8.declared_block_shape': [32, 32],
        'inkling2_loop.mxfp8.stored_block_shape': [1, 32],
    }, TEXT)
    summary['output_tensors'] = len(outputs)
    return handles, records, outputs, rows, meta


def tokenizer(meta, assets):
    data = load(assets['tokenizer.json'])
    model = data['model']
    tokens = meta['tokenizer.ggml.tokens']
    merges = meta['tokenizer.ggml.merges']
    require(len(tokens) == 200058 and len(merges) == len(model['merges']), 'tokenizer inventory')
    for token, i in model['vocab'].items():
        require(tokens[i] == token, f'token {i}')
    for control in data['added_tokens']:
        require(tokens[control['id']] == control['content'], f"control {control['id']}")
    for i, pair in enumerate(model['merges']):
        require(merges[i] == ' '.join(pair), f'merge {i}')
    fields(meta, {
        'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'inkling2',
        'tokenizer.ggml.token_type': [1] * len(model['vocab']) + [3] * len(data['added_tokens']),
        'tokenizer.ggml.add_bos_token': False, 'tokenizer.ggml.add_space_prefix': False,
        'tokenizer.ggml.eos_token_id': 200006, 'tokenizer.ggml.eot_token_id': 200006,
        'tokenizer.ggml.padding_token_id': 199999,
        'tokenizer.chat_template': assets['chat_template.jinja'].decode(),
        'tokenizer.inkling2.ranks': assets['tiktoken/tokenizer.model'].decode(),
        'tokenizer.inkling2.config': assets['tokenizer_config.json'].decode(),
        'tokenizer.inkling2.special_tokens': assets['special_tokens_map.json'].decode(),
        'inkling2_loop.generation_config': assets['generation_config.json'].decode(),
        'tokenizer.inkling2.pattern': data['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex'],
    }, 'S1')
    return dict(tokens=len(tokens), controls=len(data['added_tokens']), merges=len(merges))
