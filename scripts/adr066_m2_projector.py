"""Qualification-only Flash-1214 projector operands, without conversion/inference.

The caller supplies its prior download identity. This reader does NOT rehash the
whole artifact: provenance labels that digest as expected, and observes only the
header and requested packed/decoded ranges. No dependency on projector filenames,
publication descriptors, Torch, MLX, or a candidate decoding implementation.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np

import verify_adr066_lossless as wire

MAX_HEADER_BYTES = 1 << 20
MAX_DECODE_BYTES = 64 << 20
_TYPES = {0: ('F32', 4), 1: ('F16', 2), 30: ('BF16', 2)}
_ROLE_AUTHORITY = {
    'repository': 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
    'revision': '1589ebaad349c28fa53ee02584ff0b48c1728522',
    'git_blob_sha1': {
        'inference/vision.py': '77af0bdef9f4649edebac2876cd1df50a147ce98',
        'inference/model.py': '46cc8310bb64852f3c36c9cc5dd13d47acabf6ee',
        'inference/convert.py': '61bd2943648920ce599c4c86dc9bf6316e152fe8',
        'inference/config.json': '7a915cc69e21abbc6d7fb939cef5d09c72aa0d24',
    },
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class _Role:
    shape: tuple[int, ...]
    role: str
    official_name: str
    official_shape: tuple[int, ...]
    official_element_offset: int = 0
    transform: str = 'identity'


def _roles():
    # Independently matched to the authenticated 1214 vision.py/model.py modules
    # and actual 298-tensor publisher header, not another checkpoint's adapter.
    roles = {}

    def add(name, shape, role, official, official_shape=None, offset=0, transform='identity'):
        roles[name] = _Role(shape, role, official, official_shape or shape, offset, transform)

    for layer, width in ((1, 1024 * 3 * 3), (2, 5120)):
        add(f'mm.{layer}.weight', (5120, width), 'aligner_linear', f'aligner.w{layer}.weight')
        add(f'mm.{layer}.bias', (5120,), 'aligner_bias', f'aligner.w{layer}.bias')
    add('v.patch_embd.weight', (1024, 3, 14, 14), 'patch_projection',
        'vision.patch_embed.proj.weight', (1024, 588), transform='reshape')
    add('v.patch_embd.bias', (1024,), 'patch_bias', 'vision.patch_embed.proj.bias')
    add('v.post_ln.weight', (1024,), 'vision_rms_norm', 'vision.norm.weight')
    for name, official in (('v.token_embd.img_start', 'image_start'),
                           ('v.token_embd.img_end', 'image_end'), ('v.image_newline', 'image_newline')):
        add(name, (5120,), 'learned_' + official, official)
    for layer in range(32):
        stored, official = f'v.blk.{layer}.', f'vision.blocks.{layer}.'
        for suffix, source, shape, role in (
            ('attn_qkv.weight', 'attn.wqkv.weight', (3072, 1024), 'vision_attention_qkv'),
            ('attn_qkv.bias', 'attn.wqkv.bias', (3072,), 'vision_attention_qkv_bias'),
            ('attn_out.weight', 'attn.wo.weight', (1024, 1024), 'vision_attention_output'),
            ('attn_out.bias', 'attn.wo.bias', (1024,), 'vision_attention_output_bias'),
            ('ffn_down.weight', 'mlp.w2.weight', (1024, 2816), 'vision_swiglu_down'),
            ('ln1.weight', 'norm1.weight', (1024,), 'vision_rms_norm'),
            ('ln2.weight', 'norm2.weight', (1024,), 'vision_rms_norm'),
        ):
            add(stored + suffix, shape, role, official + source)
        for half, offset in (('gate', 0), ('up', 2816 * 1024)):
            add(stored + f'ffn_{half}.weight', (2816, 1024), 'vision_swiglu_' + half,
                official + 'mlp.w1.weight', (5632, 1024), offset, 'row_slice')
    return roles


_ROLES = _roles()


@dataclass(frozen=True)
class ProjectorEntry:
    name: str
    shape: tuple[int, ...]  # Actual GGUF dimensions reversed to logical C order.
    codec: str
    tag: int
    start: int  # Absolute byte offset in the held artifact.
    nbytes: int
    role: str
    official_name: str
    official_shape: tuple[int, ...]
    official_element_offset: int
    transform: str  # identity, reshape (no permutation), or contiguous row_slice.


class _Header(wire.Header):
    def __init__(self, f):
        super().__init__(f)
        self.bound = min(self.bound, MAX_HEADER_BYTES)
        self.hash = hashlib.sha256()

    def take(self, size):
        data = super().take(size)
        self.hash.update(data)
        return data

    def string(self):
        size = self.number()
        wire.require(size <= 16384, 'oversized GGUF header string')
        return self.take(size).decode('utf-8')

    def value(self, array=None):
        try:
            return super().value(array)
        except (KeyError, UnicodeError) as error:
            raise ValueError('invalid GGUF metadata') from error


class ProjectorReader:
    """All 298 stored pieces exactly cover 266 official parameter domains.

    catalog() -> read-only mapping GGUF name -> frozen ProjectorEntry.
    decode_rows() -> owned writable C-contiguous little-endian F32 [count,width].
    Rank-one tensors are one row; all other ranks flatten their leading axes,
    width=shape[-1]. Thus patch rows have width 14: decoding all 43008 rows then
    reshaping to [1024,588] preserves official RGB/patch order, with NO transpose.
    Gate/up map to contiguous halves of official mlp.w1, not separate parameters.
    No full artifact hash is computed; supplied full-hash provenance remains an
    expected identity until the caller binds its independent download receipt.
    """
    def __init__(self, path, *, expected_sha256, expected_bytes):
        wire.require(isinstance(expected_sha256, str) and re.fullmatch('[0-9a-f]{64}', expected_sha256),
                     'expected lowercase full SHA-256 identity')
        wire.require(type(expected_bytes) is int and expected_bytes > 0, 'expected positive artifact size')
        self.path = Path(path).absolute()
        self.expected_sha256, self.expected_bytes = expected_sha256, expected_bytes
        self._files = None

    def __enter__(self):
        wire.require(self._files is None, 'projector reader already open')
        self._files = wire.Files()
        self._files.__enter__()
        self._accesses, self._catalog, self._tensors = [], {}, {}
        try:
            self._file = self._files.member(self.path.parent, self.path.name, self.expected_bytes)
            self._parse()
            self._code = dict(reader_sha256=_sha(Path(__file__).read_bytes()),
                              bounded_wire_sha256=_sha(Path(wire.__file__).read_bytes()),
                              numpy_version=np.__version__,
                              decoder='IEEE F32/F16 conversion; BF16 bits lifted to binary32')
            self.unchanged()
            return self
        except BaseException:
            self._files.close()
            self._files = None
            raise

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.unchanged()
        finally:
            self._files.close()
            self._files = None

    def unchanged(self):
        wire.require(self._files is not None, 'projector reader is not open')
        self._files.unchanged()

    def _parse(self):
        f, roles = self._file, _ROLES
        h = _Header(f)
        wire.require(h.take(8) == b'GGUF\x03\0\0\0', 'expected GGUF v3')
        n, kv = h.number(), h.number()
        wire.require(n == len(roles), 'expected all 298 Flash-1214 projector tensor pieces')
        wire.require(kv <= 4096, 'oversized GGUF metadata inventory')
        metadata = {}
        for _ in range(kv):
            key = h.string()
            wire.require(key not in metadata, f'duplicate GGUF metadata: {key}')
            metadata[key] = h.value()
        alignment = metadata.get('general.alignment', 32)
        wire.require(type(alignment) is int and alignment in (32, 64, 128, 256, 4096),
                     'invalid GGUF alignment')
        rows, names = [], set()
        for _ in range(n):
            name, rank = h.string(), h.number('I')
            wire.require(name in roles and name not in names, f'unknown/duplicate projector tensor: {name}')
            names.add(name)
            wire.require(1 <= rank <= 4, f'invalid tensor rank: {name}')
            shape = tuple(h.number() for _ in range(rank))[::-1]
            tag, offset = h.number('I'), h.number()
            wire.require(tag in _TYPES, f'unsupported projector storage tag {tag}: {name}')
            role, (codec, itemsize) = roles[name], _TYPES[tag]
            wire.require(shape == role.shape, f'wrong Flash-1214 projector shape: {name}: {shape}')
            rows.append((offset, name, shape, tag, codec, math.prod(shape) * itemsize, role))
        wire.require(names == roles.keys(), 'incomplete Flash-1214 projector parameter mapping')
        header_end, end = f.tell(), 0
        base = wire.aligned(header_end, alignment)
        for offset, name, shape, tag, codec, size, role in sorted(rows):
            wire.require(offset == wire.aligned(end, alignment), f'overlap/gap/alignment: {name}')
            self._catalog[name] = ProjectorEntry(name, shape, codec, tag, base + offset, size,
                                               role.role, role.official_name, role.official_shape,
                                               role.official_element_offset, role.transform)
            self._tensors[name] = wire.Tensor(f.fileno(), base + offset, size, codec, shape)
            end = offset + size
        wire.require(self.expected_bytes - base in (end, wire.aligned(end, alignment)),
                     'GGUF projector payload length')
        domains = defaultdict(list)
        for entry in self._catalog.values():
            domains[entry.official_name].append(entry)
        for name, entries in domains.items():
            first, total = 0, math.prod(entries[0].official_shape)
            for entry in sorted(entries, key=lambda e: e.official_element_offset):
                wire.require(entry.official_shape == entries[0].official_shape
                             and entry.official_element_offset == first,
                             f'overlap/gap in official parameter mapping: {name}')
                first += math.prod(entry.shape)
            wire.require(first == total, f'incomplete official parameter mapping: {name}')
        self._coverage = dict(stored_tensor_pieces=len(self._catalog), official_parameters=len(domains),
                              complete=True, transforms='reshape only and disjoint gate/up row slices; no permutation')
        self._header = dict(header_bytes=header_end, header_sha256=h.hash.hexdigest(),
                            data_start=base, metadata=metadata, held_stat=wire.identity(f.fileno()))

    def catalog(self):
        self.unchanged()
        return MappingProxyType(self._catalog)

    def decode_rows(self, name, first, count):
        self.unchanged()
        wire.require(name in self._catalog, f'unknown projector tensor: {name}')
        wire.require(type(first) is int and type(count) is int and first >= 0 and count > 0,
                     'expected nonnegative first and positive count')
        entry, tensor = self._catalog[name], self._tensors[name]
        width, rows = entry.shape[-1], math.prod(entry.shape[:-1])
        wire.require(count <= rows - first, 'row range outside projector tensor')
        elements = count * width
        wire.require(elements * 4 <= MAX_DECODE_BYTES, 'row range exceeds 64 MiB decoded bound')
        itemsize = _TYPES[entry.tag][1]
        offset, length = first * width * itemsize, elements * itemsize
        packed = tensor.read(offset, length)
        values = np.empty((count, width), dtype='<f4')
        if entry.tag == 30:
            bits = values.view('<u4')
            np.copyto(bits, np.frombuffer(packed, dtype='<u2').reshape(count, width), casting='safe')
            np.left_shift(bits, 16, out=bits)
        else:
            dtype = '<f4' if entry.tag == 0 else '<f2'
            np.copyto(values, np.frombuffer(packed, dtype=dtype).reshape(count, width), casting='safe')
        self.unchanged()
        self._accesses.append(dict(name=name, first=first, count=count, codec=entry.codec,
                                   packed_offset=entry.start + offset, packed_bytes=length,
                                   packed_sha256=_sha(packed), decoded_shape=[count, width],
                                   decoded_f32le_bytes=values.nbytes, decoded_f32le_sha256=_sha(values),
                                   official_name=entry.official_name,
                                   official_element_offset=entry.official_element_offset + first * width))
        return values

    def provenance(self):
        self.unchanged()
        return json.loads(json.dumps(dict(
            schema='hf2q.adr066-m2-projector-reader.v1', path=str(self.path),
            expected_full_payload_sha256=self.expected_sha256, expected_bytes=self.expected_bytes,
            full_payload_sha256_verified=False,
            payload_identity_status='expected caller download identity only; full payload NOT hashed by this reader',
            header=self._header, role_authority=_ROLE_AUTHORITY, mapping=self._coverage,
            catalog=[asdict(entry) for entry in self._catalog.values()],
            code=self._code, accesses=self._accesses)))
