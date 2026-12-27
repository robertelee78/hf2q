"""Expert-outer CPU reference scheduling; original per-pass arithmetic is unchanged."""
import ast
from dataclasses import dataclass
import inspect
import textwrap

import torch

from adr066_oracle import kernels
from . import prefix, text
from .weights import RoutedExpert


def _split_block(model):
    """Split the authenticated source only at its single MoE invocation."""
    original = model.Block.forward
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    function = tree.body[0]
    call = ast.parse('x = self.ffn(x, image_mask)').body[0]
    suffix = ast.parse('x = self.hc_post(x, residual, ffn_post, ffn_comb)\nreturn x, ffn_pre').body
    equal = lambda a, b: ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    cuts = [index for index, node in enumerate(function.body) if equal(node, call)]
    kernels.require(len(cuts) == 1 and len(function.body[cuts[0] + 1:]) == len(suffix) and
                    all(equal(a, b) for a, b in zip(function.body[cuts[0] + 1:], suffix)),
                    'source Block.forward no longer has the authenticated MoE split')
    finish = ast.parse('def finish(self, x, residual, ffn_pre, ffn_post, ffn_comb):\n    pass').body[0]
    finish.body = function.body[cuts[0] + 1:]
    function.name = 'prepare'
    function.decorator_list = []
    function.body = function.body[:cuts[0]] + ast.parse(
        'return x, residual, ffn_pre, ffn_post, ffn_comb').body
    tree.body = [function, finish]
    namespace = {}
    exec(compile(ast.fix_missing_locations(tree), inspect.getsourcefile(original), 'exec'),
         original.__globals__, namespace)
    return namespace['prepare'], namespace['finish']


@dataclass
class _Prepared:
    current: object
    x: torch.Tensor
    shape: object
    weights: torch.Tensor
    indices: torch.Tensor
    counts: list
    y: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


def _accumulate(expert, prepared, index):
    # Keep exactly the original pass's selected rows, top-k weights, and +=.
    idx, top = torch.where(prepared.indices == index)
    prepared.y[idx] += expert(prepared.x[idx], prepared.weights[idx, top, None])


def advance(weights, active, block, layer, kernel, query_byte_budget, *, stop=None, on_layer=None):
    """Prepare attention pass-wise, then add ascending experts across all passes.

    Only the complete original HC finish is published. An interrupted preparation
    is discarded; the preceding completed archives remain the resume boundary.
    """
    model, ffn = weights.model, block.ffn
    kernels.require(model.world_size == 1 and model.rank == 0,
                    'expert cohort requires a single original-source rank')
    kernels.require(not getattr(weights, '_expert_cache', {}),
                    'expert cohort must start without a resident expert LRU')
    prepare, finish = _split_block(model)
    pending = []
    for offset, (index, current) in enumerate(active):
        text._poll(stop)

        def forward(hidden, start, pre_mix, image_mask):
            x, residual, next_mix, post, comb = prepare(block, hidden, start, pre_mix, image_mask)
            shape = x.size()
            x = x.view(-1, ffn.dim)
            routing_weights, indices = ffn.gate(x, None if image_mask is None else image_mask.flatten())
            pending.append(_Prepared(current, x, shape, routing_weights, indices,
                torch.bincount(indices.flatten(), minlength=ffn.n_routed_experts).tolist(),
                torch.zeros_like(x, dtype=torch.float32), post, comb))
            # Replace, rather than retain both generations of the HC residual.
            return residual, next_mix

        prefix._advance(weights, current, block, layer, kernel, query_byte_budget,
                        reused=offset + 1 < len(active), forward=forward, publish=False)
    for expert_id in range(ffn.experts_start_idx, ffn.experts_end_idx):
        if not any(item.counts[expert_id] for item in pending):
            continue
        routed = ffn.experts[expert_id]
        expert = routed.materialize() if isinstance(routed, RoutedExpert) else routed
        try:
            for item in pending:
                if item.counts[expert_id]:
                    _accumulate(expert, item, expert_id)
        finally:
            # No LRU and no closure may keep the previous decoded expert alive.
            del expert
    for offset, (index, current) in enumerate(active):
        item = pending[offset]
        item.y += ffn.shared_experts(item.x)
        output = item.y.type_as(item.x).view(item.shape)
        current.hidden, current.pre_mix = finish(
            block, output, current.hidden, current.pre_mix, item.post, item.comb)
        pending[offset] = None
        del item, output
        prefix._publish(current, layer)
        if on_layer is not None:
            on_layer(index, current.next_layer)
        text._poll(stop)
