"""Developer-only CPU definitions of the six pinned TileLang entry points.

Reduction order is deliberately explicit: scales apply AFTER each K-block dot
product; sparse attention rounds unnormalised probabilities to BF16 per tile.
This module is not imported by hf2q's runtime and is never a serving fallback.
"""
from contextlib import contextmanager
import torch

_ORDER = "forward"
FP4_VALUES = (0., .5, 1., 1.5, 2., 3., 4., 6.)
_FP8_MAX_INV = 1.0 / 448.0
_FP4_MAX_INV = 1.0 / 6.0


def require(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
def reduction_order(order):
    global _ORDER
    require(order in ("forward", "reverse"), "unknown reduction order")
    previous, _ORDER = _ORDER, order
    try:
        yield
    finally:
        _ORDER = previous


def ordered(count):
    return range(count) if _ORDER == "forward" else range(count - 1, -1, -1)


def stable_topk(x, k, dim=-1, largest=True, sorted=True, *, out=None):
    """Exact ties choose lower original index, including when sorted=False."""
    require(0 <= k <= x.size(dim), "top-k outside dimension")
    indices = torch.argsort(x, dim=dim, descending=largest, stable=True).narrow(dim, 0, k)
    result = torch.return_types.topk((x.gather(dim, indices), indices))
    if out is not None:
        out[0].copy_(result.values)
        out[1].copy_(result.indices)
        return torch.return_types.topk(out)
    return result


@contextmanager
def stable_selections():
    original_method, original_function = torch.Tensor.topk, torch.topk
    torch.Tensor.topk, torch.topk = stable_topk, stable_topk
    try:
        yield
    finally:
        torch.Tensor.topk, torch.topk = original_method, original_function


def groups(x, block_size):
    require(x.device.type == "cpu", "oracle accepts CPU tensors only")
    require(x.size(-1) % block_size == 0, "quantization block does not divide width")
    require(torch.isfinite(x.float()).all().item(), "nonfinite quantization input")
    return x.float().unflatten(-1, (-1, block_size))


def pow2_ceil(x):
    # frexp avoids a transcendental log2 at exact powers of two.
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - (mantissa == .5).int())


def fp4_codes(x):
    """E2M1 round-to-nearest, ties-to-even significand; preserve negative zero."""
    values = torch.tensor(FP4_VALUES, dtype=torch.float32)
    boundaries = (values[:-1] + values[1:]) * .5
    code = torch.bucketize(x.abs().contiguous(), boundaries)
    # At a halfway boundary, the code with an even low bit wins.
    for index in range(7):
        code = torch.where(x.abs() == boundaries[index], index + (index & 1), code)
    return (code | (torch.signbit(x).long() << 3)).to(torch.uint8)


def pack_fp4(codes):
    require(codes.size(-1) % 2 == 0, "FP4 packing requires even width")
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.contiguous().view(torch.float4_e2m1fn_x2)


def unpack_fp4(x):
    raw = x.view(torch.uint8).contiguous()
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2).long()
    table = torch.tensor((*FP4_VALUES, *(-v for v in FP4_VALUES)), dtype=torch.float32)
    return table[codes]


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    z = groups(x, block_size)
    scale = z.abs().amax(-1).clamp_min(1e-4) * _FP8_MAX_INV
    if scale_fmt is not None:
        scale = pow2_ceil(scale)
    quant = (z / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((quant.float() * scale.unsqueeze(-1)).flatten(-2).to(x.dtype))
        return x
    return quant.flatten(-2), scale.to(scale_dtype)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    require(scale_dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn), "unsupported FP4 scale")
    z = groups(x, block_size)
    if scale_dtype == torch.float8_e4m3fn:
        scale = (z.abs().amax(-1).clamp_min(6 * 2.**-9) / 6.).to(scale_dtype).float()
    else:
        scale = pow2_ceil(z.abs().amax(-1).clamp_min(6 * 2.**-126) * _FP4_MAX_INV)
    quant = pack_fp4(fp4_codes((z / scale.unsqueeze(-1)).clamp(-6, 6)).flatten(-2))
    if inplace:
        x.copy_((unpack_fp4(quant).unflatten(-1, (-1, block_size)) * scale.unsqueeze(-1)).flatten(-2).to(x.dtype))
        return x
    return quant, scale.to(scale_dtype)


def gemm(a, a_s, b, b_s, act_block_size, weight_block_size, fp4):
    require(all(t.device.type == "cpu" and t.is_contiguous() for t in (a, a_s, b, b_s)),
            "GEMM requires contiguous CPU tensors")
    require(act_block_size in (32, 128), "unsupported activation block")
    width, rows = a.size(-1), b.size(0)
    require(width % act_block_size == 0, "activation block does not divide GEMM K")
    require(b.size(1) * (2 if fp4 else 1) == width, "GEMM K mismatch")
    require(a_s.shape == (*a.shape[:-1], width // act_block_size), "activation scale shape mismatch")
    expected = (rows if fp4 else (rows + weight_block_size - 1) // weight_block_size, width // weight_block_size)
    require(tuple(b_s.shape) == expected, "weight scale shape mismatch")
    result = torch.zeros((*a.shape[:-1], rows), dtype=torch.float32)
    for index in ordered(width // weight_block_size):
        start = index * weight_block_size
        aa = a[..., start:start + weight_block_size].float()
        bb = unpack_fp4(b[:, start // 2:(start + weight_block_size) // 2]) if fp4 else b[:, start:start + weight_block_size].float()
        scale_b = b_s[:, index].float()
        if not fp4:
            scale_b = scale_b.repeat_interleave(weight_block_size)[:rows]
        dot = aa @ bb.T
        result.add_(dot * a_s[..., start // act_block_size].float().unsqueeze(-1) * scale_b)
    # The pinned TileLang kernel's out_dtype is BF16, independent of the
    # wrapper's use of torch.get_default_dtype() to allocate its destination.
    return result.to(torch.bfloat16)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    return gemm(a, a_s, b, b_s, block_size, block_size, False)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    return gemm(a, a_s, b, b_s, act_block_size, 32, True)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    require(q.device.type == kv.device.type == "cpu", "attention accepts CPU tensors only")
    require(q.dtype == kv.dtype == torch.bfloat16, "attention input must be BF16")
    require(topk_idxs.shape[:2] == q.shape[:2], "attention index query shape mismatch")
    require(((topk_idxs >= -1) & (topk_idxs < kv.size(1))).all().item(), "attention index outside cache")
    output = torch.empty_like(q)
    for batch in range(q.size(0)):
        for position in range(q.size(1)):
            query = q[batch, position].float()
            maximum = torch.full((q.size(2),), -1e30, dtype=torch.float32)
            denominator = torch.zeros_like(maximum)
            numerator = torch.zeros_like(query)
            indices = topk_idxs[batch, position]
            for tile in ordered((indices.numel() + 63) // 64):
                ids = indices[tile * 64:(tile + 1) * 64]
                valid = ids >= 0
                keys = kv[batch, ids.clamp_min(0)].float()
                keys = keys.masked_fill(~valid.unsqueeze(-1), 0)
                scores = (query @ keys.T) * softmax_scale
                scores.masked_fill_(~valid.unsqueeze(0), -torch.inf)
                next_maximum = torch.maximum(maximum, scores.amax(-1))
                correction = (maximum - next_maximum).exp()
                probabilities = (scores - next_maximum.unsqueeze(-1)).exp()
                denominator = denominator * correction + probabilities.sum(-1)
                numerator = numerator * correction.unsqueeze(-1) + probabilities.to(torch.bfloat16).float() @ keys
                maximum = next_maximum
            denominator += (attn_sink.float() - maximum).exp()
            output[batch, position] = (numerator / denominator.unsqueeze(-1)).to(q.dtype)
    return output


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    require(mixes.size(-1) == (2 + hc_mult) * hc_mult, "HC mix shape mismatch")
    require(sinkhorn_iters >= 1, "HC needs at least one iteration")
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc_mult:2 * hc_mult] * hc_scale[1] + hc_base[hc_mult:2 * hc_mult])
    comb = (mixes[..., 2 * hc_mult:] * hc_scale[2] + hc_base[2 * hc_mult:]).unflatten(-1, (hc_mult, hc_mult))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
