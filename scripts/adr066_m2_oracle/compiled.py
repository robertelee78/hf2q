"""Explicitly built, evidence-only fixed-order CPU projection candidate.

No BLAS, weight conversion, automatic build, or model-runtime dependency. This
convention is not an assertion of NVIDIA T.gemm's unspecified inner-lane order.
"""
import argparse
from contextlib import contextmanager
import copy
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading

import torch


_SOURCE = Path(__file__).with_name('deterministic.c')
_FLAGS = ('-O3', '-std=c11', '-fno-fast-math', '-ffp-contract=off', '-pthread')
_POLICY = 'ordered-f64-products-sum/f32-dot/f32-scale/f32-add/bf16-rne-v1'
_SCHEMA = 'adr066-m2-compiled-v2'
_OUTER_POLICY = 'reverse-group32-and-sparse64-v1'
_OUTER_POLICY_SHA256 = '684d248c27b1c002497886ecfd229b818187c19e9f6050bb933c33518620f5eb'
_SIZE_MAX = ctypes.c_size_t(-1).value
_MAX_THREADS = max(12, os.cpu_count() or 1)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def _signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _manifest(library):
    return library.with_name(library.name + '.json')


def build(directory, compiler=None):
    """Build once into an explicit directory outside this checkout; return Path.

    The adjacent JSON binds source, binary, compiler binary/version and exact
    command/flags. Compiler and source hashes are also bound into the library.
    An existing artifact is never silently rebuilt or overwritten.
    """
    directory = Path(directory).expanduser().resolve()
    checkout = _SOURCE.resolve().parents[2]
    if directory == checkout or checkout in directory.parents:
        raise ValueError('build directory must be outside the checkout')
    system = platform.system()
    if system not in ('Darwin', 'Linux'):
        raise ValueError('only Darwin and Linux builds are supported')
    executable = shutil.which(str(compiler) if compiler is not None else 'cc')
    if executable is None:
        raise FileNotFoundError(f'compiler not found: {compiler or "cc"}')
    executable = str(Path(executable).resolve())
    source_sha = _sha(_SOURCE)
    version = subprocess.run([executable, '--version'], check=True, capture_output=True,
                             text=True).stdout.strip()
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / ('libadr066_m2.dylib' if system == 'Darwin' else 'libadr066_m2.so')
    metadata_path = _manifest(library)
    if library.exists() or metadata_path.exists():
        raise FileExistsError(f'artifact already exists: {library}')
    link_flags = ['-dynamiclib'] if system == 'Darwin' else ['-shared', '-fPIC', '-lm']
    binding = {
        'schema': _SCHEMA, 'policy': _POLICY, 'source_sha256': source_sha,
        'compiler': executable, 'compiler_sha256': _sha(executable),
        'compiler_version': version, 'flags': list(_FLAGS), 'link_flags': link_flags,
        'source': str(_SOURCE.resolve()), 'library': str(library),
        'platform': system, 'machine': platform.machine(),
    }
    build_sha = hashlib.sha256(_canonical(binding)).hexdigest()
    command = [executable, *_FLAGS,
               f'-DADR066_SOURCE_SHA256="{source_sha}"',
               f'-DADR066_BUILD_SHA256="{build_sha}"',
               str(_SOURCE.resolve()), *link_flags, '-o', str(library)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        if _sha(_SOURCE) != source_sha or _sha(executable) != binding['compiler_sha256']:
            raise RuntimeError('source/compiler changed during explicit build')
        metadata = {'binding': binding, 'build_sha256': build_sha,
                    'command': command, 'library_sha256': _sha(library)}
        with metadata_path.open('x') as stream:
            json.dump(metadata, stream, sort_keys=True, indent=2)
            stream.write('\n')
    except BaseException:
        library.unlink(missing_ok=True)
        raise
    return library


class Kernel:
    """Own a persistent pool supporting 8, 12 and all host cores.

    Operands are borrowed. Native workspace caches bounded F64 row tiles per
    worker and a small-row pack, never a dense converted weight/output matrix.
    Only the final Python output tensor is allocated.
    Calls, close and provenance on one instance cannot overlap (fail, not block).
    Separate instances are independent. Inputs must not be mutated concurrently.
    """

    def __init__(self, library: Path, *, threads: int, reduction_order='forward'):
        if type(threads) is not int or not 1 <= threads <= _MAX_THREADS:
            raise ValueError(f'threads must be an integer in 1..{_MAX_THREADS}')
        if reduction_order not in ('forward', 'reverse'):
            raise ValueError('reduction_order must be forward or reverse')
        self._reduction_order = reduction_order
        self._lock = threading.Lock()
        self._handle = None
        self._threads = threads
        self._library = Path(library).expanduser().resolve(strict=True)
        metadata_path = _manifest(self._library)
        metadata = json.loads(metadata_path.read_text())
        binding = metadata['binding']
        build_sha = hashlib.sha256(_canonical(binding)).hexdigest()
        expected_command = [binding['compiler'], *binding['flags'],
                            f'-DADR066_SOURCE_SHA256="{binding["source_sha256"]}"',
                            f'-DADR066_BUILD_SHA256="{build_sha}"',
                            binding['source'], *binding['link_flags'], '-o', binding['library']]
        if (metadata['command'] != expected_command or
                binding['schema'] != _SCHEMA or binding['policy'] != _POLICY or
                binding['flags'] != list(_FLAGS) or metadata['build_sha256'] != build_sha):
            raise RuntimeError('unsupported or changed build metadata')
        self._bound_files = {
            _SOURCE: binding['source_sha256'],
            self._library: metadata['library_sha256'],
            metadata_path: _sha(metadata_path),
        }
        self._signatures = {}
        self._verify_files(force=True)
        self._metadata = metadata
        native = ctypes.CDLL(str(self._library))
        native.adr066_abi.argtypes = []
        native.adr066_abi.restype = ctypes.c_int
        for name in ('adr066_source_sha256', 'adr066_build_sha256'):
            function = getattr(native, name)
            function.argtypes = []
            function.restype = ctypes.c_char_p
        if (native.adr066_abi() != 2 or
                native.adr066_source_sha256().decode() != binding['source_sha256'] or
                native.adr066_build_sha256().decode() != build_sha):
            raise RuntimeError('native ABI/source/build metadata binding differs')
        native.adr066_create.argtypes = [ctypes.c_size_t]
        native.adr066_create.restype = ctypes.c_void_p
        native.adr066_destroy.argtypes = [ctypes.c_void_p]
        native.adr066_destroy.restype = None
        native.adr066_workspace.argtypes = [ctypes.c_void_p, ctypes.c_int]
        native.adr066_workspace.restype = ctypes.c_size_t
        native.adr066_project.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t] * 6 + [ctypes.c_int] * 3
        native.adr066_project.restype = ctypes.c_int
        self._native = native
        self._handle = native.adr066_create(threads)
        if not self._handle:
            raise RuntimeError('native thread pool/environment initialization failed')

    def _verify_files(self, *, force=False):
        for path, expected in self._bound_files.items():
            signature = _signature(path)
            if force or signature != self._signatures.get(path):
                if _sha(path) != expected:
                    raise RuntimeError(f'bound source/library/metadata changed: {path}')
                self._signatures[path] = signature

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('concurrent use of one Kernel is unsupported')
        try:
            if self._handle is None:
                raise RuntimeError('Kernel is closed')
            self._verify_files()
            yield
        finally:
            self._lock.release()

    def __enter__(self):
        with self._exclusive():
            return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('cannot close Kernel during another operation')
        try:
            if self._handle is not None:
                self._native.adr066_destroy(self._handle)
                self._handle = None
        finally:
            self._lock.release()

    def __del__(self):
        # An executing bound method retains self, so destruction cannot race it.
        handle = getattr(self, '_handle', None)
        if handle is not None:
            self._native.adr066_destroy(handle)
            self._handle = None

    @property
    def reduction_order(self):
        """One immutable run policy selects quantized groups and sparse tiles."""
        return self._reduction_order

    def provenance(self):
        """Return detached, verified build evidence and the execution convention."""
        with self._exclusive():
            return {**copy.deepcopy(self._metadata), 'threads': self._threads,
                    'loaded_library': str(self._library), 'policy': _POLICY,
                    'reduction_order': self._reduction_order, 'outer_order_policy': _OUTER_POLICY,
                    'outer_order_policy_sha256': _OUTER_POLICY_SHA256,
                    'inner_product_status': 'candidate; NVIDIA T.gemm inner order unspecified',
                    'plain_policy': 'ordered-f64-products-sum/f32-dot/optional-f32-bias/input-dtype-or-explicit-output'}

    def workspace(self):
        """Measured cached heap workspace, separate from stable provenance.

        Excludes worker stacks, stack-resident weight tiles and allocator
        overhead. Keeping dynamic counters out of provenance preserves stable
        execution/checkpoint identities while the pool warms up.
        """
        with self._exclusive():
            return {'current_heap_bytes': self._native.adr066_workspace(self._handle, 0),
                    'peak_heap_bytes': self._native.adr066_workspace(self._handle, 1)}

    @staticmethod
    def _tensor(value, name, dtypes, *, transpose=False):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'{name} must be a torch Tensor')
        if (value.device.type != 'cpu' or value.layout != torch.strided or
                value.dtype not in dtypes or value.is_conj() or value.is_neg()):
            raise ValueError(f'{name} requires CPU storage of dtype {dtypes}')
        if not (value.is_contiguous() or
                (transpose and value.ndim == 2 and value.stride() == (1, value.shape[0]))):
            raise ValueError(f'{name} requires contiguous storage or an explicitly supported 2D transpose')
        if not value.ndim or any(size <= 0 for size in value.shape):
            raise ValueError(f'{name} requires nonempty dimensions')
        if value.numel() > _SIZE_MAX // value.element_size():
            raise ValueError(f'{name} storage geometry overflows size_t')

    @staticmethod
    def _geometry(x, weight, *, grouped=False):
        dimensions = 3 if grouped else 2
        if weight.ndim != dimensions or x.ndim < dimensions - 1 or x.shape[-1] != weight.shape[-1]:
            raise ValueError('projection input/weight geometry differs')
        if grouped and x.shape[-2] != weight.shape[0]:
            raise ValueError('grouped input/weight groups differ')
        n, k = weight.shape[-2:]
        rows = math.prod(x.shape[:-1])
        return rows, n, k

    def _run(self, x, weight, scales, bias, shape, dtype, rows, n, k, groups, mode):
        # All operands stay strongly referenced until ctypes returns. data_ptr
        # borrows their existing storage, including a contiguous storage offset.
        if rows > _SIZE_MAX // n // (2 if dtype == torch.bfloat16 else 4):
            raise ValueError('projection output geometry overflows size_t')
        out = torch.empty(shape, dtype=dtype, device='cpu')
        weight_row_stride, weight_k_stride = ((k, 1) if weight.is_contiguous()
                                              else weight.stride())
        status = self._native.adr066_project(
            self._handle, x.data_ptr(), weight.data_ptr(),
            None if scales is None else scales.data_ptr(),
            None if bias is None else bias.data_ptr(), out.data_ptr(),
            rows, n, k, groups,
            weight_row_stride, weight_k_stride, mode, int(dtype == torch.bfloat16),
            int(mode == 0 and self._reduction_order == 'reverse'))
        if status:
            raise RuntimeError(f'native projection failed (status {status})')
        return out

    def linear(self, codes, weights, scales):
        """F32 codes[...,K], decoded weights[N,K], F32 scales[...,K/32] -> BF16."""
        with self._exclusive():
            for value, name in ((codes, 'codes'), (weights, 'weights'), (scales, 'scales')):
                self._tensor(value, name, (torch.float32,))
            rows, n, k = self._geometry(codes, weights)
            if k % 32 or scales.shape != (*codes.shape[:-1], k // 32):
                raise ValueError('linear requires group32 and matching per-row scales')
            return self._run(codes, weights, scales, None, (*codes.shape[:-1], n),
                             torch.bfloat16, rows, n, k, 1, 0)

    def plain(self, x, weight, bias=None, *, out_dtype=None):
        """BF16/F32 x[...,K], same-dtype weight[N,K], optional bias[N].

        Weight may be contiguous or a dense 2D transpose view (no copy).
        Output defaults to input dtype; BF16/F32 override is explicit, e.g.
        BF16 attention operands retaining their F32 accumulator output.
        """
        with self._exclusive():
            self._tensor(x, 'x', (torch.bfloat16, torch.float32))
            self._tensor(weight, 'weight', (x.dtype,), transpose=True)
            rows, n, k = self._geometry(x, weight)
            dtype = x.dtype if out_dtype is None else out_dtype
            if dtype not in (torch.bfloat16, torch.float32):
                raise ValueError('plain out_dtype must be BF16 or F32')
            if bias is not None:
                self._tensor(bias, 'bias', (x.dtype,))
                if bias.shape != (n,):
                    raise ValueError('plain bias must have shape [N]')
            return self._run(x, weight, None, bias, (*x.shape[:-1], n), dtype,
                             rows, n, k, 1, 2 if x.dtype == torch.bfloat16 else 1)

    def grouped(self, x, weight):
        """BF16/F32 x[...,G,K], same-dtype weight[G,N,K] -> [...,G,N]."""
        with self._exclusive():
            self._tensor(x, 'x', (torch.bfloat16, torch.float32))
            self._tensor(weight, 'weight', (x.dtype,))
            rows, n, k = self._geometry(x, weight, grouped=True)
            return self._run(x, weight, None, None, (*x.shape[:-1], n), x.dtype,
                             rows, n, k, weight.shape[0], 2 if x.dtype == torch.bfloat16 else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--compiler')
    args = parser.parse_args()
    print(build(args.directory, args.compiler))


if __name__ == '__main__':
    main()
