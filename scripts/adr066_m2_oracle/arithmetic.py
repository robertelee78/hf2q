"""P-5 arithmetic for independently decoded GGUF operands, without requantizing weights."""
import ast
from contextlib import contextmanager
import inspect
import textwrap
import types

import torch
from adr066_oracle import kernels
from .attention import sparse


_QUANTIZED = (torch.float8_e4m3fn, torch.float4_e2m1fn_x2)
_PLAIN = (torch.bfloat16, torch.float32)
_POLICY = '_adr066_source_dtype'


def parameter(values, source_dtype):
    """Retain the official source class separately from decoded storage precision."""
    kernels.require(source_dtype in (*_QUANTIZED, *_PLAIN), 'unsupported decoded source class')
    kernels.require(values.device.type == 'cpu' and values.dtype == torch.float32,
                    'decoded operands must be CPU F32')
    dtype = torch.float32 if source_dtype in _QUANTIZED else source_dtype
    weight = torch.nn.Parameter(values.to(dtype), requires_grad=False)
    setattr(weight, _POLICY, source_dtype)
    return weight


def linear(x, weight, bias, *, kernel, source_dtype, block_size, scale_fmt, scale_dtype):
    """Keep source quantization sites; use the declared deterministic CPU dot.

    Independently decoded weights are never reencoded to FP4/FP8. Inner sums
    follow the compiled library's separately bound convention, not BLAS or a
    claim about NVIDIA T.gemm's unspecified lane order.
    """
    kernels.require(bias is None, 'official decoded linear does not accept bias')
    kernels.require(x.device.type == weight.device.type == 'cpu', 'decoded linear requires CPU operands')
    kernels.require(weight.ndim == 2 and x.shape[-1] == weight.shape[1], 'decoded linear shape mismatch')
    if source_dtype in _PLAIN:
        kernels.require(weight.dtype == source_dtype, 'decoded plain-weight load boundary differs')
        return kernel.plain(x, weight)
    kernels.require(source_dtype in _QUANTIZED and weight.dtype == torch.float32,
                    'unbound decoded weight arithmetic class')
    kernels.require(block_size == 32 and weight.shape[1] % block_size == 0,
                    'decoded 1214 GEMM requires group32 activation/reduction')
    codes, scales = kernels.act_quant(x, block_size, scale_fmt, scale_dtype)
    return kernel.linear(codes.float(), weight, scales.float())


class _Proxy:
    """Private function-global view; never mutate Torch's global modules."""
    def __init__(self, base, **overrides):
        self.base, self.overrides = base, overrides

    def __getattr__(self, name):
        return self.overrides[name] if name in self.overrides else getattr(self.base, name)


def _softplus_rows(x):
    # Torch's scalar-tail and vectorized softplus can differ by one F32 ULP.
    # Preserve the token-serial source's [1, experts] invocation, rather than
    # letting a physical query bundle choose a different unary approximation.
    kernels.require(x.ndim == 2 and x.dtype == torch.float32 and x.device.type == 'cpu',
                    'gate softplus requires CPU F32 logical rows')
    if x.shape[0] == 1:
        return torch.nn.functional.softplus(x)
    result = torch.empty_like(x)
    for row in range(x.shape[0]):
        torch.ops.aten.softplus.out(x[row:row + 1], 1., 20., out=result[row:row + 1])
    return result


def _sigmoid_tokens(x):
    # Engram's four F32 gates choose a different sigmoid SIMD/tail path
    # when tokens are physically bundled. Preserve each source token call.
    kernels.require(x.ndim == 3 and x.shape[0] == 1 and x.dtype == torch.float32
                    and x.device.type == 'cpu', 'Engram sigmoid requires CPU F32 token rows')
    if x.shape[1] == 1:
        return torch.sigmoid(x)
    result = torch.empty_like(x)
    for row in range(x.shape[1]):
        result[:, row:row + 1].copy_(torch.sigmoid(x[:, row:row + 1]))
    return result


def _clone(function, **overrides):
    bound = types.FunctionType(function.__code__, dict(function.__globals__, **overrides),
                               function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


@contextmanager
def arithmetic(model, kernel, *, sparse_observer=None):
    """Privately bind source products, preserving the caller's slot schedule."""
    original_linear, original_sparse = model.linear, model.sparse_attn
    sites = ((model.Gate, 'forward'), (model.Block, 'hc_mixes'),
             (model.ParallelHead, 'forward'), (model.Attention, 'forward'), (model.Indexer, 'forward'))
    original = {(owner, name): getattr(owner, name) for owner, name in sites}

    def decoded(x, weight, bias=None):
        kernels.require(hasattr(weight, _POLICY), 'official Linear used an unbound decoded operand')
        return linear(x, weight, bias, kernel=kernel, source_dtype=getattr(weight, _POLICY),
                      block_size=model.fp8_block_size, scale_fmt=model.scale_fmt,
                      scale_dtype=model.scale_dtype)

    def einsum(expression, left, right):
        if expression == 'bsgd,grd->bsgr':
            return kernel.grouped(left, right)
        kernels.require(expression == 'bshd,btd->bsht' and left.shape[0] == right.shape[0] == 1,
                        'unbound source einsum or unsupported batch')
        b, s, heads, width = left.shape
        result = kernel.plain(left.reshape(-1, width), right[0])
        return result.reshape(b, s, heads, right.shape[1])

    torch_view = _Proxy(torch, einsum=einsum)
    functional = _Proxy(model.F, linear=kernel.plain)
    def attention(q, kv, sink, ids, scale):
        if sparse_observer is not None:
            sparse_observer(q, kv, sink, ids, scale)
        return sparse(q, kv, sink, ids, scale, kernel=kernel)

    model.linear = decoded
    model.sparse_attn = attention
    # Gate's explicit .float() can discard a Parameter policy attribute.
    # Its authenticated projection is plain F32, never a quantized fallback.
    model.Gate.forward = _clone(original[(model.Gate, 'forward')], linear=kernel.plain,
                               F=_Proxy(model.F, softplus=_softplus_rows))
    def hc_rows(mixes, *args):
        # HC's strided pre/post slices can choose a different sigmoid SIMD
        # tail when physically bundled. Preserve the complete token-serial
        # split/Sinkhorn invocation, without changing the frozen B3 helper.
        kernels.require(mixes.ndim == 3 and mixes.shape[0] == 1,
                        'HC split requires one batch of logical token rows')
        if mixes.shape[1] == 1:
            return model.hc_split_sinkhorn(mixes, *args)
        first = model.hc_split_sinkhorn(mixes[:, :1], *args)
        result = tuple(torch.empty((1, mixes.shape[1], *value.shape[2:]), dtype=value.dtype,
                                   device=value.device) for value in first)
        for target, value in zip(result, first):
            target[:, :1].copy_(value)
        for row in range(1, mixes.shape[1]):
            values = model.hc_split_sinkhorn(mixes[:, row:row + 1], *args)
            for target, value in zip(result, values):
                target[:, row:row + 1].copy_(value)
        return result

    model.Block.hc_mixes = _clone(original[(model.Block, 'hc_mixes')], F=functional,
                                  hc_split_sinkhorn=hc_rows)
    model.ParallelHead.forward = _clone(original[(model.ParallelHead, 'forward')], F=functional)
    model.Attention.forward = _clone(original[(model.Attention, 'forward')],
                                     torch=torch_view, sparse_attn=model.sparse_attn)
    model.Indexer.forward = _clone(original[(model.Indexer, 'forward')], torch=torch_view)
    try:
        yield
    finally:
        model.linear, model.sparse_attn = original_linear, original_sparse
        for (owner, name), function in original.items():
            setattr(owner, name, function)


def bind_gate_product(engram, product):
    """Replace only the official q*k expression with the artifact's fused product.

    The authenticated official function otherwise executes unchanged. There are
    no recoverable individual q/k factors in this GGUF: do not invent them.
    """
    kernels.require(product.device.type == 'cpu' and product.dtype == torch.float32
                    and tuple(product.shape) == (engram.hc_mult, engram.dim),
                    'decoded Engram gate product shape/dtype differs')
    original = engram.forward.__func__
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    expected = ast.parse('weight = self.q_weight.float() * self.k_weight.float()').body[0]
    matches = [node for node in ast.walk(tree)
               if isinstance(node, ast.Assign)
               and ast.dump(node, include_attributes=False) == ast.dump(expected, include_attributes=False)]
    kernels.require(len(matches) == 1, 'official Engram product boundary changed')
    matches[0].value = ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                                     attr='_adr066_gate_product', ctx=ast.Load())
    ast.fix_missing_locations(tree)
    namespace = {}
    scope = dict(original.__globals__, torch=_Proxy(torch, sigmoid=_sigmoid_tokens))
    exec(compile(tree, '<adr066-ista-fused-gate>', 'exec'), scope, namespace)
    engram.register_parameter('_adr066_gate_product', torch.nn.Parameter(product, requires_grad=False))
    del engram.q_weight
    del engram.k_weight
    engram.forward = types.MethodType(namespace[original.__name__], engram)
