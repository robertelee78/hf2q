"""Shared synthetic inputs and named, lossless CPU diagnostic dumps."""
from collections import defaultdict
from collections.abc import Mapping
import hashlib
import zlib

import numpy as np
import torch

MODE = 'inkling2-a566b244-pdecode-t-eager-cpu-v1'


def bf(x):
    # Carry exact, widened BF16 values so the *next* reduction is always F32.
    return x.bfloat16().float()


def rms(x, gamma=1):
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)) * gamma


def cap(x, threshold=30):
    return torch.tanh(x / threshold) * threshold


def seeded(name):
    return np.random.default_rng(zlib.crc32(name.encode()))


class Weights:
    """Synthetic checkpoint keyed by physical name, independent of execution order."""
    def __init__(self, prefix):
        self.prefix = prefix
        self.tensors = {}

    def __call__(self, key, *shape, base=0., scale=None, f32=False):
        if key not in self.tensors:
            values = seeded(self.prefix + '/' + key).standard_normal(shape, dtype=np.float32)
            values *= shape[-1] ** -.5 if scale is None else scale
            if base:
                values += base
            tensor = torch.from_numpy(values)
            self.tensors[key] = tensor if f32 else bf(tensor)
        if self.tensors[key].shape != shape:
            raise ValueError(f'{key}: inconsistent physical shape')
        return self.tensors[key]

    def norm(self, key, x):
        return bf(rms(x, self(key, x.shape[-1], base=1, scale=.1)))

    def linear(self, key, x, output, *, bias=False, rounded=True):
        y = x @ self(key, output, x.shape[-1]).T
        if bias:
            y = y + self(key + '.bias', output, scale=.05)
        return bf(y) if rounded else y


def record(tape, path, **fields):
    for key, value in fields.items():
        name = f'{path}/{key}'
        if name in tape:
            raise ValueError(f'duplicate diagnostic site {name}')
        tape[name] = np.asarray(value)


def compare(expected, actual, path=''):
    """Bitwise diagnostics: signed zero counts. Bounds for other routes belong to B3."""
    if isinstance(expected, dict):
        if not isinstance(actual, Mapping):
            raise ValueError(f'{path}: expected object')
        if expected.keys() != actual.keys():
            raise ValueError(f'{path}: different fields {expected.keys() ^ actual.keys()}')
        for key, value in expected.items():
            compare(value, actual[key], f'{path}/{key}')
    elif isinstance(expected, np.ndarray):
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            raise ValueError(f'{path}: expected {expected.dtype}{expected.shape}, got {actual.dtype}{actual.shape}')
        left, right = (np.ascontiguousarray(v).view(np.uint8).reshape(-1) for v in (expected, actual))
        if not np.array_equal(left, right):
            index = int(np.argmax(left != right)) // expected.itemsize
            coord = tuple(map(int, np.unravel_index(index, expected.shape)))
            raise ValueError(f'{path}{coord}: expected {expected[coord]}, got {actual[coord]}')
    elif isinstance(expected, list):
        if not isinstance(actual, list):
            raise ValueError(f'{path}: expected list')
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f'{path}[{index}]')
        if len(expected) != len(actual):
            raise ValueError(f'{path}: expected length {len(expected)}, got {len(actual)}')
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError(f'{path}: expected {expected!r}, got {actual!r}')


def summary(tape):
    """Seal all values, shapes, coordinates and dtypes. Only small witnesses enter Git."""
    groups = defaultdict(hashlib.sha256)
    for path, value in sorted(tape.items()):
        digest = groups[path.partition('/')[0]]
        digest.update(f'{path}:{value.dtype.str}:{value.shape}\0'.encode())
        digest.update(np.ascontiguousarray(value))
    return {key: digest.hexdigest() for key, digest in groups.items()}
