"""Map original start-zero top-k rows onto the token-serial slot schedule.

Only addresses change: invalid slots, duplicates, and 64-slot tile boundaries
remain in their original scalar-cache order. Candidate membership is not
recomputed. For example, with a four-slot window and no compression::

    row = torch.tensor([[[0, 1, -1, -1]]], dtype=torch.int32)
    slots = pack(row, query_position=1, prefix_tokens=4, window_size=4,
                 compress_ratio=0, index_topk=0)
    # slots.physical == [[[-1, -1, 0, 1]]]
    # slots.canonical == [[[-1, -1, 0, 1]]]

The two result tensors own separate buffers. Frozen metadata does not make
PyTorch tensor contents immutable.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PackedSlots:
    physical: torch.Tensor
    canonical: torch.Tensor
    window_width: int
    visible_compressed: int


def pack(native_indices: torch.Tensor, *, query_position: int, prefix_tokens: int,
         window_size: int, compress_ratio: int, index_topk: int) -> PackedSlots:
    """Pack one original whole-prefix row without changing its selected keys.

    The compressed segment must be nondecreasing before its trailing -1s, as
    emitted by the source's sorted top-k followed by its reachability mask.
    Duplicates are retained, not deduplicated. Reachable IDs selected from
    candidate-masked -inf scores are retained too; future IDs are rejected, not
    silently masked. The global top-k padding beyond the scalar top-k width
    must already be -1. No output buffers are allocated until validation ends.
    """
    for name, value in (("query_position", query_position), ("prefix_tokens", prefix_tokens),
                        ("window_size", window_size), ("compress_ratio", compress_ratio),
                        ("index_topk", index_topk)):
        if type(value) is not int:
            raise TypeError(f"{name} must be an int, without coercion")
    if prefix_tokens <= 0 or not 0 <= query_position < prefix_tokens:
        raise ValueError("query_position must lie inside a nonempty prefix")
    if window_size <= 0 or compress_ratio < 0 or index_topk < 0:
        raise ValueError("window_size must be positive; compress_ratio and index_topk nonnegative")
    if not isinstance(native_indices, torch.Tensor):
        raise TypeError("native_indices must be a CPU int32 tensor")
    if (native_indices.device.type != "cpu" or native_indices.dtype != torch.int32
            or native_indices.layout != torch.strided):
        raise TypeError("native_indices must be a strided CPU int32 tensor")
    if native_indices.ndim != 3 or native_indices.shape[:2] != (1, 1):
        raise ValueError("native_indices must have shape [1, 1, N]")

    p = query_position
    native_window = min(prefix_tokens, window_size)
    compressed = prefix_tokens // compress_ratio if compress_ratio else 0
    global_width = min(index_topk, compressed)
    visible = (p + 1) // compress_ratio if compress_ratio else 0
    scalar_count = min(index_topk, visible)
    window_width = 1 if p == 0 else window_size
    # All actual joined-cache addresses must be representable by the API's I32.
    if (prefix_tokens + compressed > 2**31
            or window_width + visible > 2**31):
        raise ValueError("joined-cache addresses exceed int32")
    if native_indices.shape[-1] != native_window + global_width:
        raise ValueError("native_indices width differs from original whole-prefix geometry")

    row = native_indices[0, 0]
    first = max(0, p - window_size + 1)
    for column in range(native_window):
        expected = first + column
        if expected > p:
            expected = -1
        if row[column].item() != expected:
            raise ValueError("window segment differs from original start-zero source order")

    previous = prefix_tokens
    invalid_seen = False
    for column in range(global_width):
        address = row[native_window + column].item()
        if column >= scalar_count and address != -1:
            raise ValueError("compressed global-width suffix must be -1")
        if address == -1:
            invalid_seen = True
        elif address < prefix_tokens or address >= prefix_tokens + visible:
            raise ValueError("compressed address is outside the visible source cache")
        elif invalid_seen or address < previous:
            raise ValueError("compressed segment differs from ascending source order")
        else:
            previous = address

    physical = torch.empty((1, 1, window_width + scalar_count), dtype=torch.int32)
    canonical = torch.empty_like(physical)
    physical_row, canonical_row = physical[0, 0], canonical[0, 0]
    if p == 0:
        physical_row[0] = canonical_row[0] = 0
    else:
        # Cursor after the current write: scalar source lists oldest ring slot
        # first, including unfilled slots before the chronological valid keys.
        oldest = p % window_size + 1
        for column in range(window_size):
            slot = (oldest + column) % window_size
            if slot > p:
                physical_row[column] = canonical_row[column] = -1
            else:
                canonical_row[column] = slot
                physical_row[column] = p - (p - slot) % window_size
    if scalar_count:
        physical_row[window_width:].copy_(row[native_window:native_window + scalar_count])
        canonical_row[window_width:].copy_(physical_row[window_width:])
        tail = canonical_row[window_width:]
        # Preserve -1 rather than offsetting it into a different invalid value.
        for column in range(scalar_count):
            if tail[column].item() != -1:
                tail[column] -= prefix_tokens - window_width
    return PackedSlots(physical, canonical, window_width, visible)
