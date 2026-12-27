"""Qualification-only bounded ISTA operands, independently decoded by pinned GGML.

No publication descriptor or conversion receipt is required. The six-member M1
inventory binds names/sizes and EXPECTED payload hashes; opening does not verify
those full payload hashes. Only accessed packed ranges receive observed hashes.
Build the helper with scripts/adr066_ista_peer/CMakeLists.txt after host handoff.
"""
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import subprocess
from types import MappingProxyType

import numpy as np

from adr066_lossless_dense import _catalog
from adr066_lossless_packed import _PROJECTIONS, _TABLES, _TABLE_WIDTH
from verify_adr066_lossless import Files, Header, Tensor, aligned, identity, load, require

INVENTORY = Path(__file__).resolve().parents[1] / 'docs/research/adr066-m1-ista-inventory.json'
INVENTORY_SHA256 = 'f9f5892f01f2b8190ce3083996b3fc0a3e02aa0c965d04f70057fe0439cba049'
DECODER_COMMIT = '237d04487aef89b40e1b564bda5843308ac71b48'
DECODER_ARCHIVE_SHA256 = 'e3133402a11bb34ea4a80804a6211a710b029cd5037f71cffe29e90cb6517d4f'
MAX_DECODE_BYTES = 64 << 20
_ROLES = {gguf: (role, official) for scope, role, _, official, gguf in _catalog() if scope == 'text'}
_EXPERT = re.compile(r'blk\.([0-9]+)\.ffn_(gate|up|down)_exps\.weight\Z')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class CatalogEntry:
    name: str
    member: str
    role: str
    official_name: str | None
    shape: tuple[int, ...]
    codec: str
    tag: int
    start: int
    nbytes: int
    block_elements: int
    block_bytes: int
    # (official layer, global first row, row count) for the combined Engram.
    partitions: tuple[tuple[int, int, int], ...] = ()


class _Header(Header):
    def __init__(self, f):
        super().__init__(f)
        self.hash = hashlib.sha256()

    def take(self, size):
        data = super().take(size)
        self.hash.update(data)
        return data

    def value(self, array=None):
        try:
            return super().value(array)
        except (KeyError, struct.error, UnicodeError) as error:
            raise ValueError('invalid GGUF metadata value') from error


def _role(name, shape):
    match = _EXPERT.fullmatch(name)
    if match:
        layer, projection = int(match[1]), match[2]
        source_role, _, rows, width = next(p for p in _PROJECTIONS if p[1] == projection)
        require(layer < 40 and shape == (384, rows, width), f'expert geometry: {name}')
        return 'expert_' + projection, f'layers.{layer}.ffn.experts.{{expert}}.{source_role}.weight', ()
    if name == 'per_layer_token_embd.weight':
        require(shape == (sum(rows for _, rows in _TABLES), _TABLE_WIDTH), 'combined Engram geometry')
        first, partitions = 0, []
        for layer, count in _TABLES:
            partitions.append((layer, first, count))
            first += count
        return 'engram_embedding', None, tuple(partitions)
    if name in ('token_embd.weight', 'output.weight'):
        require(shape == (129280, 5120), f'vocabulary geometry: {name}')
    role, official = _ROLES.get(name, ('unmapped', None))
    # The product is irreversible: it is not the official q_weight alone.
    if role == 'engram_gate':
        official = official.removesuffix('q_weight') + '(q_weight*k_weight)'
        role = 'engram_gate_product'
    return role, official, ()


class IstaReader:
    """Held-file, context-managed reader of exactly the locked six M1 members.

    catalog() returns immutable CatalogEntry objects keyed by GGUF tensor name.
    decode_rows() returns caller-owned writable C-contiguous F32 [count,width].
    A rank-one tensor is one row; higher dense ranks flatten leading dimensions.
    Expert banks MUST specify expert=0..383 and first/count address that expert's
    projection rows. Engram row indices are global; catalog partitions preserve
    official layer offsets. Calls are limited to 64 MiB of decoded F32, never a
    whole expert bank or Engram table. provenance() is a detached JSON-able value.
    """
    def __init__(self, members: dict[str, Path], *, decoder: Path, inventory: Path = INVENTORY):
        self.members = dict(members)
        self.decoder = Path(decoder).absolute()
        self.inventory = Path(inventory)
        self._stack = None
        self._catalog = {}
        self._tensors = {}
        self._accesses = []

    def __enter__(self):
        require(self._stack is None, 'reader already open')
        raw = self.inventory.read_bytes()
        require(_sha(raw) == INVENTORY_SHA256, 'not the locked M1 six-member inventory')
        self._pack = load(raw)
        require(self.members.keys() == self._pack['files'].keys(), 'expected exactly six M1 members')
        self._catalog, self._tensors, self._accesses, self._headers = {}, {}, [], {}
        self._stack = ExitStack()
        try:
            self._files = self._stack.enter_context(Files())
            self._binary = self._stack.enter_context(self.decoder.open('rb'))
            self._binary_stamp = identity(self._binary.fileno())
            require(self.decoder.resolve() == self.decoder, 'symlink decoder')
            binary_hash = hashlib.file_digest(self._binary, 'sha256').hexdigest()
            description = load(self._run('--describe'))
            require(description['schema'] == 'hf2q.adr066-ista-decoder.v1'
                    and description['commit'] == DECODER_COMMIT
                    and description['archive_sha256'] == DECODER_ARCHIVE_SHA256
                    and description['repository'] == 'https://github.com/ggml-org/llama.cpp'
                    and description['configuration']['linkage'] == 'static-ggml-base'
                    and description['configuration']['backends'] == 'none', 'wrong independent decoder')
            require(all(key in description for key in ('sources_sha256', 'compiler', 'configuration')),
                    'incomplete decoder build provenance')
            harness = Path(__file__).resolve().parent / 'adr066_ista_peer'
            for name in ('rows.cpp', 'CMakeLists.txt'):
                require(description['sources_sha256'].get('harness/' + name) == _sha((harness / name).read_bytes()),
                        f'stale decoder harness: {name}')
            self._decoder_proof = dict(description, binary_sha256=binary_hash, path=str(self.decoder),
                                       reader_sha256=_sha(Path(__file__).read_bytes()))
            self._types = {int(tag): record for tag, record in description['types'].items()}
            require(all(tag in self._types for tag in (0, 1, 19, 20, 30)), 'missing required GGML codecs')
            seen = set()
            for index, member in enumerate(self._pack['body'] + [self._pack['engram']]):
                path = Path(self.members[member]).absolute()
                require(path.name == member, f'wrong member basename: {member}')
                f = self._files.member(path.parent, path.name, self._pack['files'][member]['size'])
                stamp = identity(f.fileno())
                require(stamp[:2] not in seen, f'aliased member: {member}')
                seen.add(stamp[:2])
                self._parse(f, member, index)
            self.unchanged()
            return self
        except BaseException:
            self._stack.close()
            self._stack = None
            raise

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.unchanged()
        finally:
            self._stack.close()
            self._stack = None

    def _open(self):
        require(self._stack is not None, 'reader is not open')

    def _run(self, *args, payload=None):
        result = subprocess.run([str(self.decoder), *map(str, args)], input=payload,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120, check=False)
        require(result.returncode == 0, f'decoder failed ({result.returncode}): '
                + result.stderr.decode('utf-8', errors='replace')[:4096])
        return result.stdout

    def unchanged(self):
        self._open()
        self._files.unchanged()
        require(identity(self._binary.fileno()) == self._binary_stamp
                and self.decoder.resolve() == self.decoder
                and os.path.samestat(self.decoder.stat(), os.fstat(self._binary.fileno())), 'changed decoder')

    def _parse(self, f, member, index):
        h = _Header(f)
        require(h.take(8) == b'GGUF\x03\0\0\0', 'expected GGUF v3')
        n, kv = h.number(), h.number()
        require(n <= 100000 and kv <= 100000, 'oversized GGUF inventory')
        metadata = {}
        for _ in range(kv):
            key = h.string()
            require(key not in metadata, f'duplicate metadata: {key}')
            metadata[key] = h.value()
        # ISTA's first split is metadata-only, and is NOT padded to alignment.
        require((n == 0) == (index == 0), 'first M1 member alone must be metadata-only')
        alignment = metadata.get('general.alignment', 32)
        require(type(alignment) is int and alignment in (32, 64, 128, 256, 4096), 'invalid GGUF alignment')
        if index < 5:
            require(metadata.get('split.no', index) == index
                    and metadata.get('split.count', 5) == 5, 'wrong GGUF split metadata')
        rows = []
        for _ in range(n):
            name, rank = h.string(), h.number('I')
            require(name and 1 <= rank <= 4, 'invalid tensor name/rank')
            dims = tuple(h.number() for _ in range(rank))
            tag, offset = h.number('I'), h.number()
            require(tag in self._types, f'unsupported GGML storage tag {tag}: {name}')
            codec = self._types[tag]
            block, size = codec['block_elements'], codec['block_bytes']
            require(all(dims) and block > 0 and size > 0 and dims[0] % block == 0,
                    f'invalid storage dimensions: {name}')
            shape, nbytes = dims[::-1], math.prod(dims) // block * size
            require(name not in self._catalog, f'duplicate tensor: {name}')
            role, official, partitions = _role(name, shape)
            entry = CatalogEntry(name, member, role, official, shape, codec['name'].upper(), tag,
                                 offset, nbytes, block, size, partitions)
            self._catalog[name] = entry
            rows.append((offset, entry))
        header_end = f.tell()
        base, end = aligned(header_end, alignment), 0
        for offset, entry in sorted(rows, key=lambda row: row[0]):
            require(offset == aligned(end, alignment), f'overlap/gap/alignment: {entry.name}')
            entry = CatalogEntry(**(asdict(entry) | {'start': base + offset}))
            self._catalog[entry.name] = entry
            self._tensors[entry.name] = Tensor(f.fileno(), entry.start, entry.nbytes, entry.codec, entry.shape)
            end = offset + entry.nbytes
        size = os.fstat(f.fileno()).st_size
        require((not n and size in (header_end, base)) or
                (n and size - base in (end, aligned(end, alignment))), f'GGUF payload length: {member}')
        self._headers[member] = dict(header_bytes=header_end, header_sha256=h.hash.hexdigest(),
                                     data_start=base, metadata=metadata, held_stat=identity(f.fileno()))

    def catalog(self):
        self.unchanged()
        return MappingProxyType(self._catalog)

    def _row_geometry(self, name, expert):
        require(name in self._catalog, f'unknown tensor: {name}')
        entry, tensor = self._catalog[name], self._tensors[name]
        width = entry.shape[-1]
        rows, row_base = math.prod(entry.shape[:-1]), 0
        if entry.role.startswith('expert_'):
            require(type(expert) is int and 0 <= expert < entry.shape[0], 'expert selection required')
            rows = entry.shape[1]
            row_base = expert * rows
        else:
            require(expert is None, 'expert selection on non-expert tensor')
        return entry, tensor, width, rows, row_base

    def decode_rows(self, name, first, count, *, expert=None):
        self.unchanged()
        require(type(first) is int and type(count) is int and first >= 0 and count > 0,
                'expected nonnegative first and positive count')
        entry, tensor, width, rows, row_base = self._row_geometry(name, expert)
        require(count <= rows - first, 'row range outside tensor/projection')
        elements = count * width
        require(elements * 4 <= MAX_DECODE_BYTES, 'row range exceeds 64 MiB decoded bound')
        offset = (row_base + first) * width // entry.block_elements * entry.block_bytes
        length = elements // entry.block_elements * entry.block_bytes
        packed = tensor.read(offset, length)
        decoded = self._run('--decode', entry.tag, elements, payload=packed)
        self.unchanged()
        require(len(decoded) == elements * 4, 'wrong decoder result length')
        # subprocess transports immutable bytes. One explicit copy gives torch
        # callers owned writable storage, never an alias of canonical operands.
        values = np.frombuffer(decoded, dtype='<f4').reshape(count, width).copy()
        self._accesses.append(dict(name=name, member=entry.member, expert=expert, first=first, count=count,
                                   global_first=row_base + first, shape=[count, width], codec=entry.codec,
                                   packed_offset=entry.start + offset, packed_bytes=length,
                                   packed_sha256=_sha(packed), decoded_f32le_bytes=len(decoded),
                                   decoded_f32le_sha256=_sha(decoded)))
        return values

    def decode_selected_rows(self, name, indices, *, expert=None):
        """Decode only explicitly ordered rows, including duplicates, in one transport."""
        self.unchanged()
        entry, tensor, width, rows, row_base = self._row_geometry(name, expert)
        if isinstance(indices, np.ndarray):
            require(indices.ndim == 1 and indices.dtype.kind in 'iu', 'expected integer row indices')
        else:
            require(type(indices) in (list, tuple), 'expected integer row indices')
        count = len(indices)
        elements = count * width
        require(count > 0 and elements * 4 <= MAX_DECODE_BYTES, 'selected rows exceed 64 MiB decoded bound or are empty')
        if isinstance(indices, np.ndarray):
            require((indices >= 0).all() and (indices < rows).all(), 'row index outside tensor/projection')
        else:
            require(all(type(i) is int for i in indices), 'expected integer row indices')
            require(all(0 <= i < rows for i in indices), 'row index outside tensor/projection')
        # Snapshot caller-owned IDs before any reads; provenance must describe
        # the exact ordered operands, even if the caller later reuses its array.
        ordered = np.array(indices, dtype='<u8', copy=True)
        row_bytes = width // entry.block_elements * entry.block_bytes
        packed = bytearray(count * row_bytes)
        first = 0
        while first < count:
            index = int(ordered[first])
            run = 1
            while first + run < count and int(ordered[first + run]) == index + run:
                run += 1
            offset = (row_base + index) * row_bytes
            packed[first * row_bytes:(first + run) * row_bytes] = tensor.read(offset, run * row_bytes)
            first += run
        decoded = self._run('--decode', entry.tag, elements, payload=packed)
        self.unchanged()
        require(len(decoded) == elements * 4, 'wrong selected-row decoder result length')
        values = np.frombuffer(decoded, dtype='<f4').reshape(count, width).copy()
        self._accesses.append(dict(name=name, member=entry.member, expert=expert,
                                   selection='explicit-row-order', row_indices=ordered.tolist(),
                                   row_indices_u64le_sha256=_sha(ordered),
                                   shape=[count, width], codec=entry.codec, packed_bytes=len(packed),
                                   packed_sha256=_sha(packed), decoded_f32le_bytes=len(decoded),
                                   decoded_f32le_sha256=_sha(decoded)))
        return values

    def provenance(self):
        self.unchanged()
        # JSON round-trip produces a detached, JSON-able report without copying operands.
        import json
        return json.loads(json.dumps(dict(
            schema='hf2q.adr066-ista-reader.v1', inventory_sha256=INVENTORY_SHA256,
            repository=self._pack['repo'], revision=self._pack['revision'],
            payload_identity_status='expected inventory hashes only; full payloads NOT hashed by this reader',
            expected_members=self._pack['files'], headers=self._headers,
            decoder=self._decoder_proof, accesses=self._accesses)))
