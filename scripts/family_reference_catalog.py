"""Metadata-only safetensors reads for the ADR-069/070 reference locks."""

from collections import Counter
import hashlib
import json
import math
import urllib.error
import urllib.request

from verify_adr066_reference_lock import require

MAX_HEADER = 2 * 1024 * 1024
MAX_METADATA = 32 * 1024 * 1024
WIDTH = {"F32": 4, "BF16": 2, "F16": 2, "I64": 8, "I32": 4, "U32": 4,
         "U8": 1, "I8": 1, "F8_E4M3": 1, "I16": 2, "U16": 2}


def unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON member: {key}")
        obj[key] = value
    return obj


def decode(data):
    return json.loads(data, object_pairs_hook=unique)


def fetch(url, limit=MAX_METADATA, *, extent=None):
    # One new GET for a dropped connection only. Never retry a publisher
    # refusal, malformed range, truncated response or identity discrepancy.
    try:
        return _read(url, limit, extent)
    except (ConnectionResetError, TimeoutError):
        return _read(url, limit, extent)
    except urllib.error.URLError as error:
        if not isinstance(error.reason, (ConnectionResetError, TimeoutError)):
            raise
        return _read(url, limit, extent)


def _read(url, limit, extent):
    headers = {"User-Agent": "hf2q-family-reference/1", "Accept-Encoding": "identity"}
    if extent:
        start, end, total = extent
        limit = end - start + 1
        headers["Range"] = f"bytes={start}-{end}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
        if extent:
            require(response.status == 206 and
                    response.headers.get("Content-Range") == f"bytes {start}-{end}/{total}",
                    f"incorrect partial response for {url}")
        else:
            require(response.status == 200, f"incomplete metadata: {url}")
        length = response.headers.get("Content-Length")
        if length is not None:
            require(int(length) == limit if extent else int(length) <= limit,
                    f"invalid content length for {url}")
        # Never read a byte beyond the requested header, even on a malformed response.
        data = response.read(limit if extent else limit + 1)
        require(len(data) == limit if extent else len(data) <= limit, f"invalid length: {url}")
        return data


def catalog(raw, size):
    tensors = decode(raw)
    require(isinstance(tensors, dict), "not a safetensors object")
    tensors.pop("__metadata__", None)
    require(tensors, "empty tensor catalog")
    spans = []
    counts = Counter()
    for name, tensor in tensors.items():
        dtype, shape, offsets = tensor["dtype"], tensor["shape"], tensor["data_offsets"]
        require(name and dtype in WIDTH and isinstance(shape, list) and len(shape) <= 8 and
                all(type(dim) is int and 0 < dim <= size for dim in shape),
                f"invalid shape or type: {name} {dtype}")
        require(isinstance(offsets, list) and len(offsets) == 2 and
                all(type(i) is int for i in offsets), f"invalid offsets: {name}")
        start, end = offsets
        require(end - start == math.prod(shape) * WIDTH[dtype], f"invalid tensor extent: {name}")
        spans.append((start, end, name))
        counts[dtype] += 1
    cursor = 0
    for start, end, name in sorted(spans):
        require(start == cursor and end <= size - len(raw) - 8, f"gap, overlap or overrun: {name}")
        cursor = end
    require(cursor == size - len(raw) - 8, "unclaimed tensor bytes")
    return {"header_bytes": len(raw), "header_sha256": hashlib.sha256(raw).hexdigest(),
            "tensor_bytes": cursor, "dtypes": dict(counts)}, tensors


def read_header(url, size):
    prefix = fetch(url, extent=(0, 7, size))
    length = int.from_bytes(prefix, "little")
    require(0 < length <= min(MAX_HEADER, size - 8), f"invalid header length: {length}")
    raw = fetch(url, extent=(8, length + 7, size))
    summary, tensors = catalog(raw, size)
    summary["http_206"] = [f"bytes 0-7/{size}", f"bytes 8-{length + 7}/{size}"]
    return summary, tensors


def verify_index(index, shards, *, includes_headers=False):
    owners = {}
    extent = 0
    for filename, (summary, tensors) in shards.items():
        extent += summary["tensor_bytes"]
        if includes_headers:
            extent += 8 + summary["header_bytes"]
        for name in tensors:
            require(name not in owners, f"duplicate tensor across shards: {name}")
            owners[name] = filename
    require(owners == index["weight_map"], "missing, unexpected or misplaced indexed tensor")
    require(extent == index["metadata"]["total_size"], "index byte count mismatch")
    return owners
