"""Disk-backed actual producer selections, with bounded, owned row reads."""
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys

import numpy as np


_SCHEMA = "hf2q/adr066-ista-selection-stream-v2"
_TOPK = "topk.i32"
_CANDIDATES = "candidates.u8"
_MANIFEST = "manifest.json"
_CHUNK = 1 << 20
_ZEROS = bytes(_CHUNK)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    # Reject coercions (notably integer dictionary keys and tuples) that would
    # silently change the identity supplied by the execution driver.
    def validate(item):
        if isinstance(item, dict):
            _require(all(type(key) is str for key in item), "binding keys must be strings")
            for child in item.values():
                validate(child)
        elif isinstance(item, list):
            for child in item:
                validate(child)
        else:
            _require(type(item) in (str, int, float, bool, type(None)), "binding must be JSON-compatible")
            _require(type(item) is not float or math.isfinite(item), "binding must contain finite numbers")
    _require(type(value) is dict, "binding must be a JSON object")
    validate(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _geometry(length, topk, ratio, has_candidates):
    for name, value in (("length", length), ("topk", topk), ("ratio", ratio)):
        _require(type(value) is int and value > 0, f"{name} must be a positive integer")
    _require(type(has_candidates) is bool, "has_candidates must be bool")
    strides = {_TOPK: topk * 4}
    if has_candidates:
        strides[_CANDIDATES] = (length // ratio + 7) // 8
    _require(all(stride * length <= sys.maxsize for stride in strides.values()), "file extent overflow")
    return strides


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


def _write_at(fd, data, offset):
    view = memoryview(data).cast("B")
    while view:
        written = os.pwrite(fd, view, offset)
        _require(written > 0, "short selection write")
        offset += written
        view = view[written:]


def _zero_hash(digest, count):
    while count:
        size = min(count, _CHUNK)
        digest.update(memoryview(_ZEROS)[:size])
        count -= size


def _array(value, dtype, width, name):
    if not isinstance(value, np.ndarray):
        # Invalid inputs must not pull Torch into NumPy-only data checks.
        _require(type(value).__module__.split(".")[0] == "torch",
                 f"{name} must be a NumPy or Torch tensor")
        import torch
        _require(isinstance(value, torch.Tensor), f"{name} must be a NumPy or Torch tensor")
        _require(value.dtype == (torch.int32 if dtype == np.int32 else torch.bool), f"{name} dtype mismatch")
        _require(tuple(value.shape) == (1, 1, width), f"{name} shape mismatch")
        value = value.detach().cpu().numpy()
    _require(value.dtype.type == np.dtype(dtype).type, f"{name} dtype mismatch")
    _require(value.shape == (1, 1, width), f"{name} shape mismatch")
    if dtype == np.int32:
        _require(not np.any(value < -1), "top-k IDs must be -1 or nonnegative I32 values")
    return value


class _HeldFile:
    def __init__(self, path, *, create=False, size=None):
        self.path = path
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL if create else os.O_RDONLY
        self.fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            _require(stat.S_ISREG(os.fstat(self.fd).st_mode), f"not a regular file: {path.name}")
            if create:
                os.ftruncate(self.fd, size)
            self.initial = os.fstat(self.fd)
            self.expected = None
            self.check_path()
        except BaseException:
            os.close(self.fd)
            raise

    def check_path(self):
        held = os.fstat(self.fd)
        named = self.path.lstat()
        _require(stat.S_ISREG(named.st_mode) and _identity(held) == _identity(named),
                 f"held file changed or replaced: {self.path.name}")
        _require((held.st_dev, held.st_ino, held.st_size, held.st_nlink) ==
                 (self.initial.st_dev, self.initial.st_ino, self.initial.st_size, self.initial.st_nlink),
                 f"file identity/extent changed: {self.path.name}")
        if self.expected is not None:
            _require(_identity(held) == self.expected, f"file changed: {self.path.name}")
        return held

    def read(self, offset, count):
        data = os.pread(self.fd, count, offset)
        _require(len(data) == count, f"truncated file: {self.path.name}")
        return data

    def digest(self):
        before = _identity(self.check_path())
        digest = hashlib.sha256()
        offset = 0
        while offset < self.initial.st_size:
            data = self.read(offset, min(_CHUNK, self.initial.st_size - offset))
            digest.update(data)
            offset += len(data)
        _require(_identity(self.check_path()) == before, f"file changed while hashing: {self.path.name}")
        return digest.hexdigest()

    def close(self):
        os.close(self.fd)


class SelectionStream:
    """One producer's complete causal rows; finalize explicitly before reuse.

    IDs are never sorted, rebased, padded logically, or inferred from scores.
    The driver owns the directory lifecycle. Closing an incomplete writer leaves
    an intentionally unopenable directory, never a resumable selection state.
    """

    @classmethod
    def create(cls, directory, *, length, topk, ratio, has_candidates, binding, candidate_width="visible"):
        _require(candidate_width in ("visible", "full") and
                 (has_candidates or candidate_width == "visible"), "invalid candidate width mode")
        strides = _geometry(length, topk, ratio, has_candidates)
        binding_json = _json(binding)
        directory = Path(directory).absolute()
        directory.mkdir(parents=True, exist_ok=True)
        _require(not any(directory.iterdir()), "selection directory must be empty")
        stream = cls(directory, length, topk, ratio, has_candidates, binding_json, strides, True,
                     candidate_width)
        try:
            for name, stride in strides.items():
                stream._files[name] = _HeldFile(directory / name, create=True, size=length * stride)
                stream._digests[name] = hashlib.sha256()
            return stream
        except BaseException:
            stream._release()
            raise

    @classmethod
    def open(cls, directory, *, binding):
        binding_json = _json(binding)
        directory = Path(directory).absolute()
        manifest_file = _HeldFile(directory / _MANIFEST)
        stream = None
        try:
            manifest_bytes = manifest_file.read(0, manifest_file.initial.st_size)
            manifest = json.loads(manifest_bytes)
            _require(type(manifest) is dict and set(manifest) == {
                "schema", "length", "topk", "ratio", "has_candidates", "rows_written", "binding", "files",
                "topk_dtype", "candidate_bitorder", "candidate_width"}, "invalid selection manifest")
            _require(manifest["schema"] == _SCHEMA, "unknown selection schema")
            _require(_json(manifest["binding"]) == binding_json, "selection binding mismatch")
            strides = _geometry(manifest["length"], manifest["topk"], manifest["ratio"], manifest["has_candidates"])
            _require(type(manifest["rows_written"]) is int and manifest["rows_written"] == manifest["length"],
                     "incomplete selection stream")
            _require(manifest["topk_dtype"] == "<i4" and manifest["candidate_bitorder"] == "little" and
                     manifest["candidate_width"] in ("visible", "full") and
                     (manifest["has_candidates"] or manifest["candidate_width"] == "visible"),
                     "selection encoding mismatch")
            _require(type(manifest["files"]) is dict and manifest["files"].keys() == strides.keys(),
                     "selection file inventory mismatch")
            stream = cls(directory, manifest["length"], manifest["topk"], manifest["ratio"],
                         manifest["has_candidates"], binding_json, strides, False, manifest["candidate_width"])
            stream._manifest_file = manifest_file
            stream._manifest_bytes = manifest_bytes
            for name, stride in strides.items():
                record = manifest["files"][name]
                _require(type(record) is dict and set(record) == {"bytes", "sha256"}, "invalid file identity")
                _require(type(record["bytes"]) is int and record["bytes"] == stride * stream._length,
                         "manifest file extent mismatch")
                held = _HeldFile(directory / name)
                stream._files[name] = held
                _require(held.initial.st_size == record["bytes"], f"file extent mismatch: {name}")
                held.expected = _identity(held.initial)
            manifest_file.expected = _identity(manifest_file.initial)
            stream._manifest = manifest
            stream._written = stream._length
            stream.unchanged()
            return stream
        except BaseException:
            if stream is None:
                manifest_file.close()
            else:
                stream._release()
            raise

    def __init__(self, directory, length, topk, ratio, has_candidates, binding_json, strides, writable, candidate_width):
        self._directory = directory
        info = directory.lstat()
        _require(stat.S_ISDIR(info.st_mode), "selection directory must not be a symlink")
        self._directory_identity = (info.st_dev, info.st_ino)
        self._length = length
        self._topk = topk
        self._ratio = ratio
        self._has_candidates = has_candidates
        self._candidate_width = candidate_width
        self._binding_json = binding_json
        self._strides = strides
        self._writable = writable
        self._written = 0
        self._files = {}
        self._digests = {}
        self._manifest = None
        self._manifest_file = None
        self._manifest_bytes = None
        self._closed = False

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _active(self):
        _require(not self._closed, "selection stream is closed")

    def _position(self, position, *, reading=False):
        self._active()
        _require(type(position) is int and 0 <= position < self._length, "position outside selection stream")
        if reading:
            _require(position < self._written, "selection row has not been written")
        return (position + 1) // self._ratio

    def write(self, position, topk_tensor, candidates=None):
        visible = self._position(position)
        _require(self._writable and self._manifest is None, "selection stream is not writable")
        _require(position == self._written, "selection writes must be ascending without holes or duplicates")
        topk = _array(topk_tensor, np.int32, min(self._topk, visible), "top-k")
        if self._has_candidates:
            width = self._length // self._ratio if self._candidate_width == "full" else visible
            candidate_row = _array(candidates, np.bool_, width, "candidates")
        else:
            _require(candidates is None, "candidate rows are disabled")
        # Canonical little endian on disk, preserving the supplied ID order.
        rows = {_TOPK: topk.astype("<i4", copy=False).tobytes()}
        if self._has_candidates:
            rows[_CANDIDATES] = np.packbits(candidate_row.reshape(-1), bitorder="little").tobytes()
        for name, data in rows.items():
            _write_at(self._files[name].fd, data, position * self._strides[name])
            self._digests[name].update(data)
            _zero_hash(self._digests[name], self._strides[name] - len(data))
        self._written += 1

    def read_topk(self, position):
        visible = self._position(position, reading=True)
        width = min(self._topk, visible)
        data = self._files[_TOPK].read(position * self._strides[_TOPK], width * 4)
        return np.frombuffer(data, dtype="<i4").astype(np.int32, copy=True).reshape(1, 1, width)

    def read_candidates(self, position):
        visible = self._position(position, reading=True)
        _require(self._has_candidates, "candidate rows are disabled")
        width = self._length // self._ratio if self._candidate_width == "full" else visible
        data = self._files[_CANDIDATES].read(position * self._strides[_CANDIDATES], (width + 7) // 8)
        return np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=width,
                             bitorder="little").view(np.bool_).reshape(1, 1, width)

    def _check_directory(self):
        info = self._directory.lstat()
        _require(stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == self._directory_identity,
                 "selection directory changed or replaced")

    def _verify_data(self):
        self._check_directory()
        for name, held in self._files.items():
            if self._manifest is None:
                expected = self._digests[name].copy()
                _zero_hash(expected, (self._length - self._written) * self._strides[name])
                expected_hash = expected.hexdigest()
            else:
                expected_hash = self._manifest["files"][name]["sha256"]
            _require(held.digest() == expected_hash, f"selection file hash changed: {name}")

    def finalize(self):
        self._active()
        _require(self._writable and self._manifest is None, "selection stream cannot be finalized again")
        _require(self._written == self._length, "cannot finalize incomplete selection stream")
        for held in self._files.values():
            os.fsync(held.fd)
            held.expected = _identity(held.check_path())
        self._verify_data()
        manifest = dict(schema=_SCHEMA, length=self._length, topk=self._topk, ratio=self._ratio,
                        has_candidates=self._has_candidates, candidate_width=self._candidate_width,
                        rows_written=self._written,
                        binding=json.loads(self._binding_json), topk_dtype="<i4", candidate_bitorder="little",
                        files={name: {"bytes": self._length * stride, "sha256": self._digests[name].hexdigest()}
                               for name, stride in self._strides.items()})
        manifest_bytes = _json(manifest) + b"\n"
        path = self._directory / _MANIFEST
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            _write_at(fd, manifest_bytes, 0)
            os.fsync(fd)
        finally:
            os.close(fd)
        self._manifest_file = _HeldFile(path)
        self._manifest_bytes = manifest_bytes
        self._manifest_file.expected = _identity(self._manifest_file.initial)
        for held in self._files.values():
            held.check_path()
        self._manifest = manifest
        return json.loads(manifest_bytes)

    def manifest(self):
        """Return the detached published identity, never mutable internal state."""
        self._active()
        _require(self._manifest_bytes is not None, "selection stream is not finalized")
        return json.loads(self._manifest_bytes)

    def unchanged(self):
        """Check held/path identities, exact extents and hashes at a boundary."""
        self._active()
        self._verify_data()
        if self._manifest_file is not None:
            held = self._manifest_file
            held.check_path()
            _require(held.read(0, held.initial.st_size) == self._manifest_bytes, "selection manifest changed")
            held.check_path()
        return True

    def _release(self):
        for held in self._files.values():
            held.close()
        if self._manifest_file is not None:
            self._manifest_file.close()
        self._closed = True

    def close(self):
        if not self._closed:
            try:
                self.unchanged()
            finally:
                self._release()
