#!/usr/bin/env python3
"""Extract isolated BF16 post-Engram witnesses without running a model or GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

REV = '08c8657f02291e11b6f6b63e0e16014f8e748518'
PROOF = '283b371f35d6b7bc7be4768c0e8fd091288ba7a2f44548104a1139233da57894'
TYPES = {'BF16': ('torch.bfloat16', 2), 'F32': ('torch.float32', 4), 'I64': ('torch.int64', 8), 'BOOL': ('torch.bool', 1), 'U8': ('torch.uint8', 1)}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Source:
    def __init__(self, directory, identities):
        self.directory = directory
        self.identities = identities
        self.checked = set()
        self.headers = {}

    def file(self, name):
        path = self.directory / name
        if name not in self.checked:
            entry = self.identities[name]
            require(path.stat().st_size == entry['bytes'], name)
            digest = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    digest.update(chunk)
            require(digest.hexdigest() == entry['sha256'], name)
            self.checked.add(name)
        return path

    def json(self, name):
        return json.loads(self.file(name).read_bytes())

    def tensor(self, file, name, dtype, shape):
        with self.file(file).open('rb') as f:
            if file not in self.headers:
                size, = struct.unpack('<Q', f.read(8))
                self.headers[file] = size + 8, json.loads(f.read(size))
            base, header = self.headers[file]
            info = header[name]
            require(info['shape'] == shape and info['dtype'] == dtype, (name, info))
            lo, hi = info['data_offsets']
            require(0 <= lo and hi - lo == math.prod(shape) * TYPES[dtype][1], name)
            f.seek(base + lo)
            raw = f.read(hi - lo)
            require(len(raw) == hi - lo, name)
            return raw


def floats(raw):
    for (bits,) in struct.iter_unpack('<H', raw):
        yield struct.unpack('<f', struct.pack('<I', bits << 16))[0]


def extract(source, variant, add):
    manifest = source.json('manifest.json')
    args = source.json('checkpoint/oracle_model_args.json')
    require(manifest['source']['revision'] == REV and manifest['variant'] == variant, variant)
    require(manifest['reduction_order'] == 'forward' and manifest['seed'] == 660576 and manifest['token_count'] == 8, variant)
    for key, expected in {'engram_layer_ids': [1, 5], 'hc_mult': 4, 'dim': 1024, 'norm_eps': 1e-20}.items():
        require(manifest['model_args'][key] == args[key] == expected, key)
    inv = source.json('tensor-inventory.json')
    shards = source.json('checkpoint/model.safetensors.index.json')['weight_map']

    def trace(key, dtype, shape):
        data = source.tensor('oracle.safetensors', key, dtype, shape)
        require(inv[key] == {'dtype': TYPES[dtype][0], 'shape': shape, 'sha256': sha(data)}, key)
        return data

    def factor(layer, suffix):
        name = f'model.layers.{layer}.engram.{suffix}_weight'
        return source.tensor('checkpoint/' + shards[name], name, 'BF16', [4, 1024])

    types = ()
    if variant == 'vision':
        types = struct.unpack('<4q', trace('position.00000.vision.types', 'I64', [4]))
    for layer in (1, 5):
        name = f'{variant}.{layer}'
        q, k = factor(layer, 'q'), factor(layer, 'k')
        # A product of two BF16 significands fits exactly in binary64. Round
        # straight to F32, never back to BF16, as in the fused converter.
        weights = b''.join(struct.pack('<f', a * b) for a, b in zip(floats(q), floats(k)))
        mask = bytearray()
        hidden, projected, expected = [], [], []
        for pos in range(8):
            prefix = f'position.{pos:05d}.'
            before = prefix + f'module.layers.{layer - 1}.call.0000.outputs.'
            after = prefix + f'module.layers.{layer}.call.0000.inputs.'
            # The carried mix is a separate value, not part of the incoming residual.
            require(trace(before + '1', 'F32', [1, 1, 4]) == trace(after + '2', 'F32', [1, 1, 4]), (name, pos, 'pre-mix'))
            h = trace(before + '0', 'BF16', [1, 1, 4, 1024])
            y = trace(after + '0', 'BF16', [1, 1, 4, 1024])
            site = f'site.layers.{layer}.engram.wkv.weight.call.0000.'
            trace(prefix + 'module.engram_hash.call.0000.outputs', 'I64', [1, 1, 2, 4])
            trace(prefix + 'kernel.act_quant.' + site + 'input.0', 'BF16', [1, 1, 128])
            kv = trace(prefix + 'kernel.fp8_gemm.' + site + 'output', 'BF16', [1, 1, 5120])
            mask_key = prefix + 'module.engram_hash.call.0000.inputs.2'
            if pos < len(types):
                enabled = trace(mask_key, 'BOOL', [1, 1])[0]
                image = trace(after + '3', 'BOOL', [1, 1])[0]
                require(enabled == int(types[pos] < 0) == 1 - image, mask_key)
            else:
                require(mask_key not in inv and after + '3' not in inv, mask_key)
                enabled = 1  # The pinned serial text-only call supplies None.
            if not enabled:
                require(h == y, (name, pos, 'masked residual'))
            mask.append(enabled)
            hidden.append(h)
            expected.append(y)
            projected.append(kv)
        add(name + '.stream', 'BF16', [1, 8, 4, 1024], b''.join(hidden))
        add(name + '.kv', 'BF16', [1, 8, 5120], b''.join(projected))
        add(name + '.weight', 'F32', [4, 1024], weights)
        add(name + '.mask', 'U8', [1, 8], bytes(mask))
        add(name + '.expected', 'BF16', [1, 8, 4, 1024], b''.join(expected))
        print(name, 'mask', list(mask), 'expected sha256', sha(b''.join(expected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('proof_root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    proof_bytes = (args.proof_root / 'proof.json').read_bytes()
    require(sha(proof_bytes) == PROOF, 'wrong proof')
    proof = json.loads(proof_bytes)
    header = {'__metadata__': {'source_revision': REV, 'proof_sha256': PROOF, 'norm_eps': '1e-20'}}
    payload = bytearray()

    def add(key, dtype, shape, data):
        require(key not in header and len(data) == math.prod(shape) * TYPES[dtype][1], key)
        header[key] = {'dtype': dtype, 'shape': shape, 'data_offsets': [len(payload), len(payload) + len(data)]}
        payload.extend(data)

    for variant in ('main', 'vision', 'dspark'):
        extract(Source(args.proof_root / variant / 'seeded-a', proof['variants'][variant]['file_inventory']), variant, add)
    body = json.dumps(header, sort_keys=True, separators=(',', ':')).encode()
    body += b' ' * (-len(body) % 8)
    result = struct.pack('<Q', len(body)) + body + payload
    with args.output.open('xb') as out:
        out.write(result)
    print(args.output, 'bytes', len(result), 'sha256', sha(result))


if __name__ == '__main__':
    main()
