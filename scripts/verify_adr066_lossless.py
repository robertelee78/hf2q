"""Audit a local C9a split publication against the B2-locked official source.

Run with Python 3.13 and numpy. Read-only; no converter, network or model load.
The report binds a local conversion to the inventory, not a Hub API receipt.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
import uuid

import adr066_iq_publication as iq
import adr066_lossless_dense as dense
import adr066_lossless_packed as packed


INVENTORY = Path(__file__).resolve().parents[1] / 'docs/research/adr066-reference-inventory.json'
PROFILE = 'deepseek41-mxfp4-lossless'
REDUCED = 'deepseek41-mxfp4'
MANIFEST = 'manifest.hf2q.json'
MIB = 1 << 20
TYPES = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 30: ('BF16', 1, 2),
         39: ('MXFP4', 32, 17), 43: ('MXFP8', 32, 33)}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'duplicate key: {key}')
        result[key] = value
    return result


def load(data):
    return json.loads(data, object_pairs_hook=unique)


def identity(fd):
    s = os.fstat(fd)
    require(stat.S_ISREG(s.st_mode), 'not a regular file')
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@dataclass(frozen=True)
class Tensor:
    fd: int
    start: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]

    def read(self, offset, length):
        require(0 <= offset and 0 <= length <= self.nbytes - offset, 'outside tensor')
        data = os.pread(self.fd, length, self.start + offset)
        require(len(data) == length, 'short tensor read')
        return data


class Files(ExitStack):
    def __init__(self):
        super().__init__()
        self.opened = {}

    def member(self, base, name, size=None):
        path = base / name
        require(name and name == Path(name).name and path.resolve() == path, f'unsafe member: {name}')
        require(path not in self.opened, f'repeated member: {name}')
        f = self.enter_context(path.open('rb'))
        stamp = identity(f.fileno())
        require(size is None or stamp[2] == size, f'wrong size: {name}')
        self.opened[path] = f, stamp
        return f

    def unchanged(self):
        for path, (f, stamp) in self.opened.items():
            require(identity(f.fileno()) == stamp and path.resolve() == path and
                    os.path.samestat(path.stat(), os.fstat(f.fileno())), f'changed: {path.name}')


def digest(f, git=False):
    f.seek(0)
    if git:
        h = hashlib.sha1(f'blob {os.fstat(f.fileno()).st_size}\0'.encode())
    else:
        h = hashlib.sha256()
    buf = memoryview(bytearray(4 * MIB))
    while n := f.readinto(buf):
        h.update(buf[:n])
    f.seek(0)
    return h.hexdigest()


def verify_hash(job):
    f, expected, git = job
    require(digest(f, git) == expected, f'digest mismatch: {f.name}')


def document(f, limit=32 * MIB):
    require(os.fstat(f.fileno()).st_size <= limit, 'oversized document')
    return load(f.read())


def safe_tensors(f, index, tensors):
    size = int.from_bytes(f.read(8), 'little')
    require(0 < size <= 64 * MIB, 'safetensors header size')
    header = load(f.read(size))
    header.pop('__metadata__', None)
    end = 0
    for key, desc in sorted(header.items(), key=lambda pair: pair[1]['data_offsets'][0]):
        start, stop = desc['data_offsets']
        shape = tuple(desc['shape'])
        require(index.get(key) == Path(f.name).name and key not in tensors, f'wrong source shard: {key}')
        require(start == end and start < stop and shape and all(x > 0 for x in shape), key)
        tensors[key] = Tensor(f.fileno(), size + 8 + start, stop - start, desc['dtype'], shape)
        end = stop
    require(size + 8 + end == os.fstat(f.fileno()).st_size, 'unmapped safetensors data')


def source_tensors(files, root, official):
    entries = {}
    checks = []
    for name, record in official['files'].items():
        base = root / Path(name).parent
        f = files.member(base, Path(name).name, record['size'])
        entries[name] = f
        checks.append((f, record.get('lfs_sha256', record['git_blob_sha1']), 'lfs_sha256' not in record))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(verify_hash, checks))
    index = document(entries['model.safetensors.index.json'])['weight_map']
    shards = {n for n in entries if n.endswith('.safetensors')}
    require(shards == set(index.values()), 'checkpoint index does not cover official shards')
    tensors = {}
    for shard in sorted(shards):
        safe_tensors(entries[shard], index, tensors)
    require(index.keys() == tensors.keys(), 'incomplete source tensor inventory')
    return tensors


class Header:
    """Read GGUF v3 independently; skip tokenizer arrays without materializing them."""
    codes = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?',
             10: 'Q', 11: 'q', 12: 'd'}

    def __init__(self, f):
        self.f = f
        self.bound = min(128 * MIB, os.fstat(f.fileno()).st_size)

    def take(self, size):
        require(0 <= size <= self.bound - self.f.tell(), 'GGUF header overflow')
        data = self.f.read(size)
        require(len(data) == size, 'short GGUF header')
        return data

    def number(self, fmt='Q'):
        return struct.unpack('<' + fmt, self.take(struct.calcsize('<' + fmt)))[0]

    def string(self):
        return self.take(self.number()).decode('utf-8')

    def value(self, array=None):
        tag = self.number('I')
        if array is not None:
            element, count = array
            require(tag == 9 and self.number('I') == element and self.number() == count,
                    'wrong IQ metadata array type or size')
            return [self.string() if element == 8 else self.number(self.codes[element]) for _ in range(count)]
        if tag == 8:
            return self.string()
        if tag != 9:
            return self.number(self.codes[tag])
        element, count = self.number('I'), self.number()
        require(count <= 8 * MIB, 'oversized GGUF array')
        if element == 8:
            for _ in range(count):
                self.take(self.number())
        else:
            self.take(count * struct.calcsize('<' + self.codes[element]))
        return None


def aligned(size, alignment):
    return (size + alignment - 1) // alignment * alignment


def gguf(f, scope, outputs, *, profile=PROFILE):
    h = Header(f)
    require(h.take(8) == b'GGUF\x03\0\0\0', 'expected GGUF v3')
    n, kv = h.number(), h.number()
    require(n <= 100_000 and kv <= 100_000, 'unexpected GGUF inventory')
    iq_text = scope == 'text' and profile in iq.PROFILES
    keys = (h.string() for _ in range(kv))
    meta = unique((key, h.value(iq.ARRAYS.get(key) if iq_text else None)) for key in keys)
    require((n == 0) == (scope == 'text' and meta.get('split.no') == 0),
            'only the first text member must be metadata-only')
    alignment = meta.get('general.alignment', 32)
    require(alignment in (32, 64, 128, 256, 4096), 'invalid GGUF alignment')
    types = iq.TYPES if iq_text else TYPES
    rows = []
    for _ in range(n):
        name, rank = h.string(), h.number('I')
        require(1 <= rank <= 4, 'invalid tensor rank')
        dims = tuple(h.number() for _ in range(rank))
        tag = h.number('I')
        if tag == 8 and profile == REDUCED and scope == 'text':
            dtype, width, size = 'Q8_0', 32, 34
        else:
            require(tag in types, f'unexpected GGUF type {tag}: {scope}/{name}')
            dtype, width, size = types[tag]
        require(all(dims) and dims[0] % width == 0, f'invalid dimensions: {name}')
        rows.append((h.number(), (scope, name), math.prod(dims) // width * size, dtype, dims[::-1]))
    base, end = aligned(f.tell(), alignment), 0
    for offset, key, length, dtype, shape in sorted(rows):
        require(offset == aligned(end, alignment) and key not in outputs, f'GGUF layout: {key}')
        outputs[key] = Tensor(f.fileno(), base + offset, length, dtype, shape)
        end = offset + length
    require(os.fstat(f.fileno()).st_size - base in (end, aligned(end, alignment)), 'GGUF payload length')
    return meta


def text_identity(shards):
    h = hashlib.sha256(b'hf2q\0split-gguf-set\0v1\0')
    h.update(struct.pack('<Q', len(shards)))
    for i, r in enumerate(shards):
        h.update(struct.pack('<QQ', i, r['bytes']))
        h.update(bytes.fromhex(r['sha256']))
    return h.hexdigest()


def check_reduced_receipt(conversion, manifest):
    # The conversion receipt is v3; the split manifest and tensor evidence are v1.
    require(conversion['schema_version'] == 3 and conversion['quant_selector'] == REDUCED
            and conversion['output']['sha256'] == manifest['sha256']
            and conversion['output']['size'] == manifest['bytes'],
            'wrong reduced conversion receipt')


def publication(files, path, *, profile=PROFILE):
    is_iq = profile in iq.PROFILES
    require(is_iq or profile in (PROFILE, REDUCED), 'unsupported publication profile')
    descriptor = files.member(path.parent, path.name)
    if is_iq:
        require(path.name.endswith('.hf2q.json') and os.fstat(descriptor.fileno()).st_nlink == 1,
                'noncanonical IQ descriptor')
    descriptor_hash = digest(descriptor)
    pub = document(descriptor, 65536)
    gen = pub['generation']
    require(pub['schema_version'] == 1 and pub['kind'] == 'hf2q.split-gguf.publication'
            and str(uuid.UUID(gen)) == gen, 'invalid split publication')
    leaf = path.name.encode()
    key = hashlib.sha256(b'hf2q\0split-gguf-publication\0v1\0' +
                         struct.pack('<Q', len(leaf)) + leaf).hexdigest()
    root = path.parent / '.hf2q-split-generations' / key / gen
    records = {}

    def member(row, name=None):
        require(name is None or row['name'] == name, f'expected {name}')
        f = files.member(root, row['name'], row['bytes'])
        if is_iq:
            require(os.fstat(f.fileno()).st_nlink == 1, f'aliased IQ member: {row["name"]}')
        records[row['name']] = row
        return f, row['sha256'], False

    manifest = member(pub['manifest'], MANIFEST)
    verify_hash(manifest)
    doc = document(manifest[0])
    require(doc['schema_version'] == 1 and doc['kind'] == 'hf2q.split-gguf.manifest'
            and doc['generation'] == gen and doc['profile'] == profile, 'wrong generation/profile')
    text = doc['text']
    shards = text['shards']
    target = text_identity(shards)
    require(text['architecture'] == 'deepseek41' and text['embedding_length'] == 5120
            and target == text['identity_sha256'] and 0 < len(shards) <= 65535, 'text identity')
    stem = shards[0]['name'].removesuffix(f'-00001-of-{len(shards):05}.gguf')
    payloads = [('text', member(r, f'{stem}-{i:05}-of-{len(shards):05}.gguf'))
                for i, r in enumerate(shards, 1)]
    companions = unique((c['role'], c) for c in doc['companions'])
    require(len(companions) == 2, 'missing or unexpected companion')
    for role, scope, arch, name in [('vision-projector', 'projector', 'deepseek41v', 'mmproj.gguf'),
                                    ('dspark-drafter', 'drafter', 'dflash', 'dspark.gguf')]:
        c = companions[role]
        require(c['architecture'] == arch and c['target_identity_sha256'] == target
                and c['embedding_length'] == 5120, f'wrong companion binding: {scope}')
        payloads.append((scope, member(c['file'], name)))
    evidence = unique((r['name'], member(r)) for r in doc['evidence'])
    require(evidence.keys() == {'conversion.tensor-receipt.json', 'dspark.source-receipt.json',
                                'dspark.gguf.tensor-conversion.json'}, 'tensor evidence inventory')
    if pub['conversion_receipt'] is not None:
        receipt = member(pub['conversion_receipt'], MANIFEST + '.receipt.json')
        verify_hash(receipt)
    if profile == REDUCED:
        require(pub['conversion_receipt'] is not None, 'missing reduced conversion receipt')
        conversion = document(receipt[0])
        check_reduced_receipt(conversion, pub['manifest'])
        require(conversion['source']['kind'] == 'local_directory', 'expected local reduced conversion')
    elif is_iq:
        require(pub['conversion_receipt'] is not None, 'missing IQ conversion receipt')
        conversion = document(receipt[0])
        official = load(INVENTORY.read_bytes())['hub']['official']['files']
        imatrix = iq.check_receipt(conversion, pub['manifest'], root / MANIFEST, profile, official)
    for job in evidence.values():
        verify_hash(job)
    stored = document(evidence['conversion.tensor-receipt.json'][0], 256 * MIB)
    # The receipt lists experts copied as raw FP4. An IQ profile encodes them anew: check_receipt
    # covers their 120 calibration bindings, and the audit compares every value with C9a.
    require(stored['schema_version'] == 1 and stored['kind'] == 'hf2q.split-gguf.stored-evidence'
            and stored['quant_selector'] == profile and stored['shards'] == shards
            and len(stored['experts']) == (0 if is_iq else 40 * 384 * 3) and len(stored['engram']) == 2,
            'text tensor receipt does not cover this publication')
    del stored
    draft = document(evidence['dspark.gguf.tensor-conversion.json'][0])
    require(draft['schema_version'] == 1 and len(draft['experts']) == 3 * 128 * 3
            and draft['output_sha256'] == records['dspark.gguf']['sha256']
            and draft['output_bytes'] == records['dspark.gguf']['bytes'],
            'drafter tensor receipt does not cover this publication')
    del draft
    lineage = document(evidence['dspark.source-receipt.json'][0])
    require(lineage['target_text_identity_sha256'] == target
            and lineage['drafter_sha256'] == records['dspark.gguf']['sha256']
            and lineage['drafter_bytes'] == records['dspark.gguf']['bytes']
            and lineage['expert_receipt_sha256'] == evidence['dspark.gguf.tensor-conversion.json'][1],
            'drafter lineage')
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(verify_hash, (job for _, job in payloads)))
    expected_counts = set()
    outputs = {}
    for i, (scope, (f, _, _)) in enumerate(payloads):
        meta = gguf(f, scope, outputs, profile=profile)
        if is_iq and scope != 'text':
            require('hf2q.quantization.interim' not in meta and
                    not any(key.startswith('hf2q.imatrix.') for key in meta),
                    f'unexpected IQ calibration on {scope}')
        if scope == 'text':
            require(meta['split.no'] == i and meta['split.count'] == len(shards), 'shard order')
            expected_counts.add(meta['split.tensors.count'])
            if i:
                if is_iq:
                    require(meta.keys() == {'split.no', 'split.count', 'split.tensors.count'},
                            'unexpected metadata outside IQ shard zero')
                continue
        expected = {'text': 'deepseek41', 'projector': 'clip', 'drafter': 'dflash'}[scope]
        require(meta['general.architecture'] == expected, f'wrong architecture: {scope}')
        require(meta['hf2q.pair_generation'] == gen, f'wrong pair generation: {scope}')
        if scope == 'text':
            if is_iq:
                encoding = iq.PROFILES[profile][2]
                imatrix['bindings_sha256'] = iq.check_metadata(meta, conversion['imatrix'])
            else:
                encoding = 'mxfp8_e4m3_e8m0_32' if profile == PROFILE else 'q8_0'
            require(meta['hf2q.quantization.profile'] == profile
                    and meta['deepseek41.engram.encoding'] == encoding
                    and meta['hf2q.mmproj_sha256'] == records['mmproj.gguf']['sha256'],
                    'wrong text profile, Engram encoding or projector binding')
        elif scope == 'projector':
            require(meta['general.type'] == 'mmproj' and meta['clip.projector_type'] == 'deepseek41v',
                    'wrong projector type')
        else:
            require(meta['hf2q.quantization.profile'] == lineage['profile'] == 'dspark-bf16-mxfp4-lossless',
                    'wrong DSpark profile')
    require(expected_counts == {sum(scope == 'text' for scope, _ in outputs)}, 'split tensor count')
    result = dict(descriptor_sha256=descriptor_hash, generation=gen, profile=profile,
                  text_identity_sha256=target, members=list(records.values()),
                  conversion_receipt_present=pub['conversion_receipt'] is not None,
                  bytes=sum(r['bytes'] for r in records.values()) + path.stat().st_size)
    if profile == REDUCED or is_iq:
        result.update(snapshot_sha256=conversion['source']['snapshot_sha256'],
                      converter=conversion['converter'])
        if is_iq:
            iq.check_tensors(outputs, profile)
            result['imatrix'] = imatrix
    else:
        result['source_verification'] = 'offline B2 inventory: LFS SHA-256 and Git blob SHA-1'
    return outputs, result


def compare(source, outputs):
    src, dst, evidence = set(), set(), {}
    for name, module in [('dense', dense), ('packed', packed)]:
        used, checked, report = module.verify(source, outputs)
        require(src.isdisjoint(used) and dst.isdisjoint(checked), 'overlapping proof scopes')
        src.update(used)
        dst.update(checked)
        evidence[name] = report
    for actual, expected in [(src, source.keys()), (dst, outputs.keys())]:
        if actual != expected:
            raise ValueError(f'unaccounted tensor inventory: {sorted(actual ^ expected)[:10]}')
    return evidence


def audit(root, path):
    inventory = INVENTORY.read_bytes()
    official = load(inventory)['hub']['official']
    with Files() as files:
        src = source_tensors(files, root.resolve(), official)
        outputs, result = publication(files, path.absolute())
        proof = compare(src, outputs)
        files.unchanged()
        return dict(schema='hf2q.adr066.c9a.v1', inventory_sha256=hashlib.sha256(inventory).hexdigest(),
                    repo=official['repo'], revision=official['revision'], files=len(official['files']),
                    source_bytes=sum(r['size'] for r in official['files'].values()),
                    source_tensors=len(src), output_tensors=len(outputs), publication=result, proof=proof)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('descriptor', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.descriptor), sort_keys=True, indent=2, allow_nan=False))
