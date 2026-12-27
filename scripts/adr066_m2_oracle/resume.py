"""Two-slot, completed-layer CPU state checkpoints; no inferred model state."""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys

import torch
from safetensors.torch import load_file


_SCHEMA = "hf2q/adr066-m2-state-checkpoint-v1"
_STATES = ("state-0.safetensors", "state-1.safetensors")
_MANIFEST = "manifest.json"
_TEMP = "manifest.tmp"
_NAMES = {*_STATES, _MANIFEST, _TEMP}
_CHUNK = 1 << 20
_DTYPES = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int64: "I64",
           torch.int32: "I32", torch.bool: "BOOL"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    def check(item):
        if type(item) is dict:
            _require(all(type(key) is str for key in item), "JSON object keys must be strings")
            for child in item.values():
                check(child)
        elif type(item) is list:
            for child in item:
                check(child)
        else:
            _require(type(item) in (str, int, float, bool, type(None)), "state metadata must be JSON-compatible")
            _require(type(item) is not float or math.isfinite(item), "state metadata must be finite")
    check(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _decode(data):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    value = json.loads(data, object_pairs_hook=pairs)
    _canonical(value)
    return value


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


def _read(fd, count, offset):
    data = os.pread(fd, count, offset)
    _require(len(data) == count, "truncated checkpoint file")
    return data


def _hash_range(fd, offset, count, prefix=b""):
    digest = hashlib.sha256(prefix)
    while count:
        data = _read(fd, min(count, _CHUNK), offset)
        digest.update(data)
        offset += len(data)
        count -= len(data)
    return digest.hexdigest()


def _tensor_prefix(dtype, shape):
    return _canonical({"dtype": dtype, "shape": shape}) + b"\0"


def _tensor_hash(value):
    view = memoryview(value.reshape(-1).view(torch.uint8).numpy()).cast("B")
    digest = hashlib.sha256(_tensor_prefix(_dtype_code(value.dtype), list(value.shape)))
    digest.update(view)
    return digest.hexdigest()


def _dtype_code(dtype):
    _require(dtype in _DTYPES, f"unsupported checkpoint dtype {dtype}")
    return _DTYPES[dtype]


def _prepare(tensors):
    _require(type(tensors) is dict and all(type(name) is str and name != "__metadata__" for name in tensors),
             "tensors must be a string-keyed dictionary")
    _require(sys.byteorder == "little", "checkpoint tensor hashing requires a little-endian CPU")
    result, records = {}, {}
    for name, original in tensors.items():
        _require(isinstance(original, torch.Tensor) and original.device.type == "cpu"
                 and original.layout == torch.strided, "checkpoint requires dense CPU tensors")
        code = _dtype_code(original.dtype)
        value = original.detach().resolve_conj().resolve_neg().contiguous()
        size = value.numel() * value.element_size()
        result[name] = value
        records[name] = {"dtype": code, "shape": list(value.shape),
                         "bytes": size, "sha256": _tensor_hash(value)}
    return result, records


def _write_at(fd, data, offset):
    view = memoryview(data).cast("B")
    while view:
        count = os.pwrite(fd, view[:_CHUNK], offset)
        _require(count > 0, "short checkpoint state write")
        offset += count
        view = view[count:]


def _write_state(values, held, records, metadata):
    # save_file uses its own sibling temporary file and cannot target a held
    # descriptor. Stream the standard safetensors header/payload directly, using
    # the five standard state dtype codes and no full-state bytes object.
    header, offset = {"__metadata__": metadata}, 0
    names = sorted(values, key=lambda name: (-values[name].element_size(), name))
    for name in names:
        record = records[name]
        header[name] = {"dtype": record["dtype"], "shape": record["shape"],
                        "data_offsets": [offset, offset + record["bytes"]]}
        offset += record["bytes"]
    encoded = _canonical(header)
    encoded += b" " * (-len(encoded) % 8)
    _require(offset + 8 + len(encoded) <= sys.maxsize, "checkpoint file extent overflow")
    _write_at(held.fd, struct.pack("<Q", len(encoded)) + encoded, 0)
    offset = 8 + len(encoded)
    for name in names:
        view = memoryview(values[name].reshape(-1).view(torch.uint8).numpy()).cast("B")
        _write_at(held.fd, view, offset)
        offset += len(view)


class _Held:
    def __init__(self, directory, name, *, create=False):
        self.directory, self.name = directory, name
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL if create else os.O_RDONLY
        self.fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory.fd)
        try:
            self.info = os.fstat(self.fd)
            self.frozen = None if create else _identity(self.info)
            self.check()
        except BaseException:
            os.close(self.fd)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        os.close(self.fd)

    @property
    def fdpath(self):
        # The reader must open the held inode, not resolve a mutable checkpoint
        # pathname for a second time. Both Darwin and Linux expose it.
        return f"/dev/fd/{self.fd}"

    def check(self):
        info = os.fstat(self.fd)
        named = os.stat(self.name, dir_fd=self.directory.fd, follow_symlinks=False)
        _require(stat.S_ISREG(info.st_mode) and stat.S_ISREG(named.st_mode) and info.st_nlink == 1,
                 "checkpoint files must be regular, singly linked files")
        _require(_identity(info) == _identity(named), f"held checkpoint file replaced: {self.name}")
        _require(info.st_dev == self.info.st_dev, "checkpoint device changed")
        if self.frozen is not None:
            _require(_identity(info) == self.frozen, f"checkpoint file changed: {self.name}")
        self.directory.check()
        return info

    def freeze(self):
        # ExFAT can assign a different inode when a newly created empty file
        # first gains a data cluster. The owned FD and its no-follow pathname
        # must still agree throughout writing; pin the final identity only
        # after the caller has finished and fsynced the unpublished payload.
        self.info = self.check()
        self.frozen = _identity(self.info)

    def digest(self):
        before = _identity(self.check())
        digest = _hash_range(self.fd, 0, before[2])
        _require(_identity(self.check()) == before, "checkpoint changed while hashing")
        return digest

    def json(self):
        before = _identity(self.check())
        value = _decode(_read(self.fd, before[2], 0))
        _require(_identity(self.check()) == before, "checkpoint manifest changed while reading")
        return value


class _Directory:
    def __init__(self, path, expected):
        self.path, self.expected = path, expected
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            self.check()
            present = set(os.listdir(self.fd))
            companions = set()
            for name in present:
                info = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
                _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                         "unsafe checkpoint link or file")
                # Match the repository's split-artifact filesystem policy:
                # same-directory owned partner, small regular file and magic;
                # a filename prefix alone never exempts an unknown file.
                if name.startswith("._") and name[2:] in present & _NAMES:
                    with _Held(self, name) as held:
                        before = _identity(held.check())
                        if 4 <= before[2] <= 1 << 20 and os.pread(held.fd, 4, 0) == b"\x00\x05\x16\x07":
                            _require(_identity(held.check()) == before, "checkpoint companion changed while reading")
                            companions.add(name)
            self.names = present - companions
            _require(self.names <= _NAMES, "unrecognized files in checkpoint directory")
        except BaseException:
            os.close(self.fd)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        os.close(self.fd)

    def check(self):
        held, named = os.fstat(self.fd), self.path.lstat()
        _require(stat.S_ISDIR(named.st_mode)
                 and (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino) == self.expected,
                 "checkpoint directory changed or is a symlink")

    def discard(self, name):
        _require(name in {*_STATES, _TEMP}, "cannot discard published checkpoint manifest")
        try:
            initial = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        with _Held(self, name) as held:
            _require(_identity(held.check()) == _identity(initial), "checkpoint cleanup path changed")
            os.unlink(name, dir_fd=self.fd)


def _verify_payload(held, records, metadata):
    """Validate serializer output against supplied values without loading a copy."""
    size = held.check().st_size
    _require(size >= 8, "truncated safetensors header")
    header_size = struct.unpack("<Q", _read(held.fd, 8, 0))[0]
    _require(header_size <= size - 8, "invalid safetensors header extent")
    header = _decode(_read(held.fd, header_size, 8))
    _require(type(header) is dict and header.pop("__metadata__", None) == metadata,
             "checkpoint safetensors metadata mismatch")
    _require(header.keys() == records.keys(), "checkpoint tensor inventory mismatch")
    spans = []
    for name, record in records.items():
        item = header[name]
        _require(type(item) is dict and set(item) == {"dtype", "shape", "data_offsets"},
                 "invalid checkpoint tensor header")
        _require(item["dtype"] == record["dtype"] and _canonical(item["shape"]) == _canonical(record["shape"]),
                 "checkpoint tensor dtype/shape mismatch")
        offsets = item["data_offsets"]
        _require(type(offsets) is list and len(offsets) == 2 and all(type(i) is int for i in offsets),
                 "invalid checkpoint tensor offsets")
        first, end = offsets
        _require(0 <= first <= end <= size - 8 - header_size and end - first == record["bytes"],
                 "checkpoint tensor extent mismatch")
        _require(_hash_range(held.fd, 8 + header_size + first, end - first,
                             _tensor_prefix(record["dtype"], record["shape"])) == record["sha256"],
                 "checkpoint tensor data changed")
        spans.append((first, end))
    cursor = 0
    for first, end in sorted(spans):
        _require(first == cursor, "checkpoint tensor data has gaps or overlaps")
        cursor = end
    _require(cursor == size - 8 - header_size, "checkpoint has unaccounted trailing bytes")
    held.check()


class StateCheckpoint:
    """Publish strictly advancing, complete layers 1..40; caller owns semantics.

    ``load`` returns independent CPU storage via safetensors' pread backend.
    A missing manifest means no published checkpoint, even if a crashed save
    left an inactive state file or manifest.tmp. A corrupt published manifest
    or active state always fails; older slots are never a successful fallback.
    """

    def __init__(self, directory, *, binding):
        _require(type(binding) is dict, "binding must be a JSON object")
        self._binding = _canonical(binding)
        self._path = Path(directory).absolute()
        self._path.mkdir(parents=True, exist_ok=True)
        info = self._path.lstat()
        _require(stat.S_ISDIR(info.st_mode), "checkpoint directory must not be a symlink")
        self._directory_identity = (info.st_dev, info.st_ino)
        self._source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def _source_check(self):
        _require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == self._source,
                 "checkpoint implementation source changed")

    @staticmethod
    def _metadata(manifest):
        return {"schema": _SCHEMA, "next_layer": str(manifest["next_layer"]),
                "binding_sha256": hashlib.sha256(_canonical(manifest["binding"])).hexdigest(),
                "source_sha256": manifest["source_sha256"]}

    @contextmanager
    def _current(self, directory):
        with ExitStack() as stack:
            try:
                manifest_file = stack.enter_context(_Held(directory, _MANIFEST))
            except FileNotFoundError:
                _require(_MANIFEST not in directory.names, "checkpoint manifest disappeared")
                yield None, None, None
                return
            manifest = manifest_file.json()
            _require(type(manifest) is dict and set(manifest) == {
                "schema", "binding", "source_sha256", "next_layer", "state", "tensors", "runtime", "trace"},
                "invalid checkpoint manifest")
            _require(manifest["schema"] == _SCHEMA and manifest["source_sha256"] == self._source,
                     "checkpoint schema/source mismatch")
            _require(type(manifest["binding"]) is dict and _canonical(manifest["binding"]) == self._binding,
                     "checkpoint binding mismatch")
            _require(type(manifest["next_layer"]) is int and 1 <= manifest["next_layer"] <= 40,
                     "invalid completed checkpoint layer")
            _require(type(manifest["runtime"]) is dict and type(manifest["trace"]) is list,
                     "invalid checkpoint runtime/trace")
            record = manifest["state"]
            _require(type(record) is dict and set(record) == {"file", "bytes", "sha256"}
                     and record["file"] in _STATES and type(record["bytes"]) is int and record["bytes"] >= 8,
                     "invalid checkpoint state identity/path")
            _require(type(manifest["tensors"]) is dict, "invalid checkpoint tensor records")
            for name, tensor in manifest["tensors"].items():
                _require(name != "__metadata__" and type(tensor) is dict
                         and set(tensor) == {"dtype", "shape", "bytes", "sha256"}
                         and type(tensor["dtype"]) is str and tensor["dtype"] in _DTYPES.values()
                         and type(tensor["shape"]) is list
                         and all(type(i) is int and i >= 0 for i in tensor["shape"])
                         and type(tensor["bytes"]) is int and tensor["bytes"] >= 0
                         and type(tensor["sha256"]) is str and len(tensor["sha256"]) == 64,
                         "invalid checkpoint tensor identity")
            state = stack.enter_context(_Held(directory, record["file"]))
            _require(state.check().st_size == record["bytes"] and state.digest() == record["sha256"],
                     "checkpoint state extent/hash mismatch")
            _verify_payload(state, manifest["tensors"], self._metadata(manifest))
            manifest_file.check()
            yield manifest, manifest_file, state

    def load(self):
        self._source_check()
        with _Directory(self._path, self._directory_identity) as directory:
            with self._current(directory) as (manifest, manifest_file, state):
                if manifest is None:
                    directory.check()
                    return None
                tensors = load_file(state.fdpath, device="cpu", backend="pread")
                _require(tensors.keys() == manifest["tensors"].keys(), "loaded tensor inventory mismatch")
                for name, tensor in tensors.items():
                    record = manifest["tensors"][name]
                    _require(tensor.device.type == "cpu" and _dtype_code(tensor.dtype) == record["dtype"]
                             and list(tensor.shape) == record["shape"] and _tensor_hash(tensor) == record["sha256"],
                             "loaded checkpoint tensor mismatch")
                _require(state.digest() == manifest["state"]["sha256"], "checkpoint changed during load")
                manifest_file.check()
                self._source_check()
                return {"next_layer": manifest["next_layer"], "tensors": tensors,
                        "runtime": manifest["runtime"], "trace": manifest["trace"]}

    def save(self, next_layer, tensors, runtime, trace):
        _require(type(next_layer) is int and 1 <= next_layer <= 40, "completed layer must be in 1..40")
        _require(type(runtime) is dict and type(trace) is list, "runtime must be an object and trace a list")
        runtime_json, trace_json = _canonical(runtime), _canonical(trace)
        self._source_check()
        with _Directory(self._path, self._directory_identity) as directory:
            with self._current(directory) as (current, current_file, current_state):
                _require(current is None or next_layer > current["next_layer"], "checkpoint layer must advance")
                values, records = _prepare(tensors)
                slot = _STATES[0] if current is None or current["state"]["file"] == _STATES[1] else _STATES[1]
                directory.discard(slot)
                with _Held(directory, slot, create=True) as state:
                    manifest = {"schema": _SCHEMA, "binding": _decode(self._binding), "source_sha256": self._source,
                                "next_layer": next_layer, "tensors": records,
                                "runtime": _decode(runtime_json), "trace": _decode(trace_json)}
                    _write_state(values, state, records, self._metadata(manifest))
                    os.fsync(state.fd)
                    state.freeze()
                    _verify_payload(state, records, self._metadata(manifest))
                    for name, value in values.items():
                        _require(list(value.shape) == records[name]["shape"]
                                 and _dtype_code(value.dtype) == records[name]["dtype"]
                                 and _tensor_hash(value) == records[name]["sha256"],
                                 "input tensor changed during checkpoint save")
                    manifest["state"] = {"file": slot, "bytes": state.check().st_size, "sha256": state.digest()}
                    directory.discard(_TEMP)
                    with _Held(directory, _TEMP, create=True) as temporary:
                        data = memoryview(_canonical(manifest) + b"\n")
                        offset = 0
                        while data:
                            count = os.pwrite(temporary.fd, data, offset)
                            _require(count > 0, "short checkpoint manifest write")
                            data, offset = data[count:], offset + count
                        os.fsync(temporary.fd)
                        temporary.freeze()
                        _require(_canonical(temporary.json()) == _canonical(manifest),
                                 "checkpoint manifest publication changed")
                        if current_file is not None:
                            current_file.check()
                            current_state.check()
                        else:
                            _require(not os.path.lexists(self._path / _MANIFEST), "checkpoint appeared during save")
                        state.check()
                        self._source_check()
                        temporary.check()
                        os.replace(_TEMP, _MANIFEST, src_dir_fd=directory.fd, dst_dir_fd=directory.fd)
                        os.fsync(directory.fd)
                        with _Held(directory, _MANIFEST) as published:
                            _require(_identity(os.fstat(published.fd)) == _identity(os.fstat(temporary.fd))
                                     and _canonical(published.json()) == _canonical(manifest),
                                     "published checkpoint manifest changed")
                        state.check()
                        directory.check()
                    return manifest
