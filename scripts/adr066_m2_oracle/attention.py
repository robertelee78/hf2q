"""Declared CPU products, preserving original ordered 64-slot sparse tiles.

This does not make the source's scalar and whole-prefix slot schedules equal.
The caller must supply the canonical token-serial ordered logical slots.
"""
import torch

from adr066_oracle import kernels


@torch.inference_mode()
def sparse(q, kv, sink, indices, scale, *, kernel):
    kernels.require(q.device.type == kv.device.type == indices.device.type == sink.device.type == 'cpu'
                    and q.dtype == kv.dtype == torch.bfloat16 and indices.dtype == torch.int32
                    and sink.dtype == torch.float32, 'sparse source operand dtype/device differs')
    kernels.require(q.ndim == 4 and kv.ndim == indices.ndim == 3 and q.shape[:2] == indices.shape[:2]
                    and q.shape[0] == kv.shape[0] and q.shape[-1] == kv.shape[-1]
                    and kv.shape[1] > 0 and indices.shape[-1] > 0 and sink.shape == (q.shape[2],),
                    'sparse source operand geometry differs')
    kernels.require(((indices >= -1) & (indices < kv.shape[1])).all().item(),
                    'sparse source index outside cache')
    order = kernel.reduction_order
    kernels.require(order in ('forward', 'reverse'), 'unknown sparse tile order')
    output = torch.empty_like(q)
    # The native TileLang kernel always stages 64 keys, including its short
    # final tile. Pad invalid slots here, never reorder the actual supplied IDs.
    ids = torch.empty(64, dtype=torch.int32)
    keys = torch.empty((64, q.shape[-1]), dtype=torch.bfloat16)
    for batch in range(q.shape[0]):
        for position in range(q.shape[1]):
            query = q[batch, position]
            kernels.require(query.is_contiguous(), 'sparse query heads must be contiguous')
            maximum = torch.full((q.shape[2],), -1e30, dtype=torch.float32)
            denominator = torch.zeros_like(maximum)
            numerator = torch.zeros((q.shape[2], q.shape[-1]), dtype=torch.float32)
            row = indices[batch, position]
            count = (row.numel() + 63) // 64
            tiles = range(count) if order == 'forward' else range(count - 1, -1, -1)
            for tile in tiles:
                selected = row[tile * 64:(tile + 1) * 64]
                ids.fill_(-1)
                ids[:selected.numel()].copy_(selected)
                valid = ids >= 0
                torch.index_select(kv[batch], 0, ids.clamp_min(0).long(), out=keys)
                keys.masked_fill_(~valid.unsqueeze(-1), 0)
                # BF16 inputs, F32 GEMM accumulator outputs at both products.
                scores = kernel.plain(query, keys, out_dtype=torch.float32)
                scores.mul_(scale)
                scores.masked_fill_(~valid.unsqueeze(0), -torch.inf)
                next_maximum = torch.maximum(maximum, scores.amax(-1))
                correction = (maximum - next_maximum).exp()
                probabilities = (scores - next_maximum.unsqueeze(-1)).exp()
                denominator = denominator * correction + probabilities.sum(-1)
                # The source casts UNNORMALIZED probabilities, before the
                # weighted sum and final division. Moving this cast is wrong.
                term = kernel.plain(probabilities.to(torch.bfloat16), keys.T, out_dtype=torch.float32)
                numerator = numerator * correction.unsqueeze(-1) + term
                maximum = next_maximum
            denominator += (sink - maximum).exp()
            output[batch, position] = (numerator / denominator.unsqueeze(-1)).to(torch.bfloat16)
    return output
