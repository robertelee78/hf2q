"""Query-only index scoring; all slices retain the complete compressed key domain.

This is a fixed-order CPU candidate, not a claim of NVIDIA GEMM equivalence.
The caller owns selection persistence and the active stable_selections context.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RowBlock:
    first: int
    stop: int
    topk: torch.Tensor
    candidates: torch.Tensor | None


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer')


def query_rows_for_budget(key_length, heads, byte_budget, max_queries, *, candidate_block_size=1):
    """Reserve floor(budget / ((4*H+48)*K + 8*P + 32*N + 64)) rows.

    B is candidate_block_size, P=ceil(K/B)*B and N=P/B. Pass the actual
    source block size for a candidate stage (8 for M2); default B=1 is for
    no candidate stage. The reservation conservatively includes two BF16
    head-score matrices (4*H*K); full-key reduced scores, masks, stable
    argsort/position-sort indices and top-k workspace (48*K); padded BF16
    selector scores and repeat-interleave backing (8*P); block-selector
    scores, values, indices and masks (32*N); and row scalars (64 bytes).
    Resident operands, pthread state, allocator/internal operator workspace
    are excluded. This logical tensor reservation is NOT a measured process
    peak bound: acceptance still requires a real memory guard measurement.
    """
    for value, name in ((key_length, 'key_length'), (heads, 'heads'),
                        (byte_budget, 'byte_budget'), (max_queries, 'max_queries'),
                        (candidate_block_size, 'candidate_block_size')):
        _positive(value, name)
    padded = ((key_length + candidate_block_size - 1) // candidate_block_size) * candidate_block_size
    blocks = padded // candidate_block_size
    per_query = (4 * heads + 48) * key_length + 8 * padded + 32 * blocks + 64
    count = byte_budget // per_query
    if not count:
        raise ValueError('one query exceeds byte_budget')
    return min(count, max_queries)


def _operand(value, name, ndim):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f'{name} must be a tensor')
    if (value.device.type != 'cpu' or value.dtype != torch.bfloat16 or
            value.layout != torch.strided or value.ndim != ndim or
            not value.is_contiguous() or value.is_conj() or value.is_neg() or
            any(size <= 0 for size in value.shape)):
        raise ValueError(f'{name} requires nonempty contiguous CPU BF16 rank {ndim}')


def _mask(value, shape):
    if not isinstance(value, torch.Tensor):
        raise TypeError('candidates must be a tensor or a callback returning a tensor')
    if (value.device.type != 'cpu' or value.dtype != torch.bool or
            value.layout != torch.strided or tuple(value.shape) != shape):
        raise ValueError(f'candidates require CPU bool shape {shape}')
    return value


def iter_rows(indexer, model, q, index_k, weights, *, start_pos, offset,
              kernel, query_rows, candidates=None, observer=None):
    """Yield source-ordered top-k rows without mutating model/shared state.

    Observer tensors are synchronous borrowed views: clone in the observer if
    retaining them. RowBlock indices are relative to this call's query operand;
    selected positions include the source offset, while unreachable ids stay -1.
    No slicing/pruning of keys, nor membership filtering after top-k, is allowed.
    """
    for value, name, ndim in ((q, 'q', 4), (index_k, 'index_k', 3),
                               (weights, 'weights', 3)):
        _operand(value, name, ndim)
    _positive(query_rows, 'query_rows')
    _positive(indexer.compress_ratio, 'compress_ratio')
    _positive(indexer.index_topk, 'index_topk')
    if type(start_pos) is not int or start_pos < 0 or type(offset) is not int:
        raise ValueError('start_pos must be nonnegative and offset must be an integer')
    _, length, heads, dim = q.shape
    width = index_k.shape[1]
    if (q.shape[0] != 1 or index_k.shape != (1, width, dim) or
            weights.shape != (1, length, heads) or
            width != (start_pos + length) // indexer.compress_ratio or
            (start_pos != 0 and length != 1)):
        raise ValueError('index geometry requires B=1, full key width and prefix or scalar decode')
    producer = indexer.is_candidate_source
    consumer = indexer.uses_candidates and not producer
    if consumer:
        if candidates is None:
            raise ValueError('candidate consumer requires candidates')
        if not callable(candidates):
            _mask(candidates, (1, length, width))
    if producer:
        _positive(indexer.candidate_topk_blocks, 'candidate_topk_blocks')
        _positive(indexer.candidate_block_size, 'candidate_block_size')
    topk = min(indexer.index_topk, width)

    def observe(stage, first, stop, tensor):
        if observer is not None:
            observer(stage, first, stop, tensor)

    for first in range(0, length, query_rows):
        stop = min(first + query_rows, length)
        count = stop - first
        dots = kernel.plain(q[:, first:stop].view(-1, dim), index_k[0],
                            out_dtype=torch.bfloat16).view(1, count, heads, width)
        dots.relu_()
        weighted = dots * weights[:, first:stop, :, None]
        scores = weighted.sum(dim=2)
        del weighted, dots
        observe('weighted_pre_mask', first, stop, scores)
        if start_pos == 0:
            compress_lens = (torch.arange(first + 1, stop + 1) // indexer.compress_ratio).unsqueeze(-1)
            scores.masked_fill_(torch.arange(width) >= compress_lens, -torch.inf)
        else:
            compress_lens = (start_pos + length) // indexer.compress_ratio
        observe('causal_scores', first, stop, scores)
        selected = None
        if producer:
            selected = model.select_candidate_blocks(
                scores, compress_lens, indexer.candidate_topk_blocks, indexer.candidate_block_size)
            observe('candidates', first, stop, selected)
        elif consumer:
            selected_mask = _mask(candidates(first, stop, width) if callable(candidates)
                                  else candidates[:, first:stop], (1, count, width))
            observe('candidates', first, stop, selected_mask)
            scores = scores.masked_fill(~selected_mask, -torch.inf)
            observe('masked_scores', first, stop, scores)
        idxs = scores.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        result = torch.where(idxs < compress_lens, idxs + offset, -1).int()
        observe('topk', first, stop, result)
        yield RowBlock(first, stop, result, selected)
