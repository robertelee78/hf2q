"""Canonical whole-prefix O, retaining immutable completed-layer state archives.

Original source blocks execute once per layer. Only the independently declared
products, canonical scalar-slot attention and full-key index slices are bound.
This is not NVIDIA arithmetic, serving, or an independent acceptance verdict.
"""
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import stat
import sys
import tempfile

import torch

from adr066_oracle import kernels
from adr066_oracle.graft_donor import tensor_sha
from . import arithmetic, batch, text
from .resume import StateCheckpoint


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _archive(directory, layer):
    return directory / 'layers' / f'{layer:02}'


def _restore(directory, binding, layers):
    # Only the newest published state needs tensor loading. Earlier immutable
    # archives remain independently verifiable through StateCheckpoint when
    # the fixed-input layer comparison consumes them.
    for layer in reversed(range(layers)):
        path = _archive(directory, layer)
        if not path.exists():
            continue
        checkpoint = StateCheckpoint(path, binding=binding)
        restored = checkpoint.load()
        if restored is None:
            continue
        kernels.require(restored['next_layer'] == layer + 1 and
                        [row['layer'] for row in restored['trace']] == list(range(layer + 1)),
                        'canonical archive is not a completed layer prefix')
        for previous in range(layer):
            older = _archive(directory, previous)
            kernels.require(stat.S_ISDIR(older.lstat().st_mode), 'missing or linked earlier layer archive')
            info = (older / 'manifest.json').lstat()
            kernels.require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                            'missing or linked earlier completed layer manifest')
        return restored
    return None


def _candidates(record, directory, execution, args, length, resources):
    kernels.require(type(record) is dict and set(record) == {'producer', 'record'} and
                    record['producer'] == args.candidate_source_layer,
                    'canonical candidate producer differs')
    row = record['record']
    path = Path(row['directory'])
    kernels.require(path.parent == directory and not path.is_symlink() and
                    row['length'] == length and
                    _canonical(row['binding']) == _canonical(text._stream_binding(execution, record['producer'])),
                    'canonical candidate path, length or execution differs')
    return batch.CandidateRows.open(row, resources)


def _owners(runtime, args, next_layer):
    kernels.require(type(runtime) is dict and
                    set(runtime) == {'kv_owner', 'topk_owner', 'candidates', 'initial'},
                    'invalid canonical runtime inventory')
    for field, sources in (('kv_owner', args.kv_source_layers), ('topk_owner', args.index_source_layers)):
        completed = [layer for layer in sources if layer < next_layer]
        expected = max(completed) if completed else None
        value = runtime[field]
        kernels.require(value is None if expected is None else type(value) is int and value == expected,
                        'canonical checkpoint owner does not match completed layers')
    published = 0 <= args.candidate_source_layer < next_layer
    kernels.require((runtime['candidates'] is not None) == published,
                    'canonical candidate publication does not match completed layers')


def _shared(tensors, runtime, args, length, shared):
    owner = runtime['kv_owner']
    if owner is not None:
        kernels.require(owner in args.kv_source_layers, 'invalid canonical KV owner')
        width = length // args.compress_ratios[owner]
        for name, dim in (('compress_kv', args.head_dim), ('index_k', args.index_head_dim)):
            value = tensors[name]
            kernels.require(value.dtype == torch.bfloat16 and tuple(value.shape) == (1, width, dim),
                            'canonical producer cache geometry differs')
            setattr(shared, name, value)
    owner = runtime['topk_owner']
    if owner is not None:
        kernels.require(owner in args.index_source_layers, 'invalid canonical index owner')
        width = length // args.compress_ratios[owner]
        value = tensors['topk_idxs']
        kernels.require(value.dtype == torch.int32 and
                        tuple(value.shape) == (1, length, min(args.index_topk, width)) and
                        ((value == -1) | ((value >= length) & (value < length + width))).all().item(),
                        'canonical full-prefix top-k geometry or physical ids differ')
        shared.topk_idxs = value


@torch.inference_mode()
def prefill(weights, ids, positions, directory, *, binding, kernel, query_byte_budget,
            stop=None, capture_positions=(), initial_hidden=None, token_types=None):
    """Write selected full-vocabulary rows, checkpointing only complete layers.

    No trie branch state or approximation to cached suffix execution. A STOP
    request is observed between layers, after the previous state is published.
    Every completed layer remains archived for later same-input comparisons;
    source/checkpoint identities prevent mixing old and new implementations.
    """
    model, args = weights.model, weights.args
    text._input(ids, positions, args)
    kernels.require(type(query_byte_budget) is int and query_byte_budget > 0,
                    'canonical query byte budget must be a positive integer')
    length = len(ids)
    captures = set(capture_positions)
    kernels.require(all(type(p) is int and 1 <= p <= length for p in captures),
                    'invalid diagnostic capture position')
    kernels.require(token_types is None or (token_types.device.type == 'cpu' and
                    token_types.dtype == torch.int64 and tuple(token_types.shape) == (1, length)),
                    'invalid image token types')
    directory = Path(directory).absolute()
    directory.mkdir(parents=True, exist_ok=True)
    streams = directory / 'selections'
    streams.mkdir(exist_ok=True)
    capture_dir = Path(tempfile.mkdtemp(prefix='captures-', dir=directory)) if captures else None
    execution = dict(schedule='canonical-whole-prefix/serial-attention-slots-v1', binding=binding,
                     compiled_arithmetic=kernel.provenance(), query_byte_budget=query_byte_budget,
                     ids_i64_sha256=tensor_sha(torch.tensor(ids, dtype=torch.int64)),
                     positions=positions, model_args=asdict(args),
                     initial_hidden_sha256=None if initial_hidden is None else tensor_sha(initial_hidden),
                     token_types_sha256=None if token_types is None else tensor_sha(token_types),
                     implementation_sha256=text._implementation())
    execution = json.loads(_canonical(execution))
    restored = _restore(directory, execution, args.n_layers)
    shared = model.shared_attn
    for name in text._SHARED:
        setattr(shared, name, None)
    try:
        layout = model.EngramLayout.from_args(args)
        token_ids = torch.tensor([ids], dtype=torch.int64)
        image_mask = None if token_types is None else token_types >= 0
        state = model.NgramHashState(args, layout, None)
        state.cache.zero_()
        hashes = state(token_ids, 0, None if image_mask is None else ~image_mask)
        if restored is None:
            embedded = weights.embedding()(token_ids) if initial_hidden is None else initial_hidden
            kernels.require(embedded.dtype == torch.bfloat16 and embedded.device.type == 'cpu' and
                            tuple(embedded.shape) == (1, length, args.dim), 'invalid initial embeddings')
            hidden = embedded.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
            del embedded
            pre_mix = model.make_identity_pre_mix(hidden, args.hc_mult)
            runtime = dict(kv_owner=None, topk_owner=None, candidates=None,
                           initial=dict(embedding_bf16_sha256=tensor_sha(hidden),
                                        hash_ids_i64_sha256=tensor_sha(hashes),
                                        token_map_i64_sha256=tensor_sha(state.token_map)))
            layer0, trace, producer_tensors = 0, [], {}
        else:
            layer0, trace, runtime = restored['next_layer'], restored['trace'], restored['runtime']
            tensors = restored['tensors']
            hidden, pre_mix = tensors['residual'], tensors['pre_mix']
            producer_tensors = {key: value for key, value in tensors.items()
                                if key in ('compress_kv', 'index_k', 'topk_idxs')}
            del tensors, restored
        del state
        _owners(runtime, args, layer0)
        kernels.require(tuple(hidden.shape) == (1, length, args.hc_mult, args.dim) and
                        hidden.dtype == torch.bfloat16 and
                        tuple(pre_mix.shape) == (1, length, args.hc_mult) and pre_mix.dtype == torch.float32,
                        'canonical checkpoint residual geometry differs')
        with arithmetic.arithmetic(model, kernel):
            for layer in range(layer0, args.n_layers):
                text._poll(stop)
                with ExitStack() as resources:
                    _shared(producer_tensors, runtime, args, length, shared)
                    shared.candidates = (None if runtime['candidates'] is None else
                        _candidates(runtime['candidates'], streams, execution, args, length, resources))
                    block = weights.block(layer, layout)
                    ratio = args.compress_ratios[layer]
                    if ratio and not block.attn.is_kv_source:
                        kernels.require(runtime['kv_owner'] is not None,
                                        'canonical consumer has no completed KV producer')
                    if ratio and not block.attn.is_index_source:
                        kernels.require(runtime['topk_owner'] is not None,
                                        'canonical consumer has no completed index producer')
                    batch.bind_attention(block.attn, model, args)
                    if block.attn.indexer is not None:
                        candidate_path = None
                        if block.attn.indexer.is_candidate_source:
                            candidate_path = Path(tempfile.mkdtemp(prefix=f'layer-{layer:02}-', dir=streams))
                        batch.bind_indexer(block.attn.indexer, model, kernel=kernel,
                            query_byte_budget=query_byte_budget, resources=resources,
                            candidate_directory=candidate_path, binding=text._stream_binding(execution, layer))
                    for p in captures:
                        text._capture(capture_dir, layer, p - 1, 'input',
                                      dict(residual=hidden[:, p - 1:p], pre_mix=pre_mix[:, p - 1:p],
                                           hash_ids=hashes[:, p - 1:p]))
                    if block.engram is not None:
                        hidden = block.engram(hidden, hashes[:, :, block.engram.layer_hash_index],
                                              None if image_mask is None else ~image_mask)
                    hidden, pre_mix = block(hidden, 0, pre_mix, image_mask)
                    for p in captures:
                        text._capture(capture_dir, layer, p - 1, 'output',
                                      dict(residual=hidden[:, p - 1:p], pre_mix=pre_mix[:, p - 1:p]))
                    if block.attn.is_kv_source:
                        runtime['kv_owner'] = layer
                        producer_tensors['compress_kv'] = block.attn.compress_kv_cache[:, :length // ratio]
                        producer_tensors['index_k'] = block.attn.indexer.k_cache[:, :length // ratio]
                    if block.attn.is_index_source:
                        runtime['topk_owner'] = layer
                        producer_tensors['topk_idxs'] = shared.topk_idxs
                    if layer == args.candidate_source_layer:
                        kernels.require(isinstance(shared.candidates, batch.CandidateRows),
                                        'canonical producer did not publish full candidate rows')
                        runtime['candidates'] = dict(producer=layer, record=shared.candidates.record())
                    tensors = dict(residual=hidden, pre_mix=pre_mix, **producer_tensors)
                    trace.append(dict(layer=layer, outputs={key: tensor_sha(value) for key, value in tensors.items()},
                                      kv_owner=runtime['kv_owner'], topk_owner=runtime['topk_owner'],
                                      archive=str(_archive(directory, layer))))
                    # Preserve completed cross-layer source state and close the
                    # candidate stream only after its record is committed.
                    StateCheckpoint(_archive(directory, layer), binding=execution).save(
                        layer + 1, tensors, runtime, trace)
                    del tensors, block
                    weights.release_block()
                    shared.candidates = None
                    print(f'completed ISTA canonical block {layer}', file=sys.stderr, flush=True)
            text._poll(stop)
            norm, head = weights.head()
            digest = hashlib.sha256()
            with tempfile.NamedTemporaryFile(mode='wb', prefix='main-', suffix='.f32',
                                             dir=directory, delete=False) as output:
                path = Path(output.name)
                for position in positions:
                    row = model.Block.hc_pre(None, hidden[:, position - 1:position],
                                            pre_mix[:, position - 1:position])
                    logits = head(norm(row), full_logits=True)[0, 0]
                    kernels.require(logits.dtype == torch.float32 and tuple(logits.shape) == (args.vocab_size,)
                                    and logits.isfinite().all().item(), 'invalid full-vocabulary O row')
                    raw = memoryview(logits.contiguous().numpy()).cast('B')
                    output.write(raw)
                    digest.update(raw)
            kernels.require(text._implementation() == execution['implementation_sha256'],
                            'oracle implementation changed during execution')
            return dict(schedule=execution['schedule'], execution=execution, initial=runtime['initial'],
                        layers=trace, file=str(path), rows=len(positions), logits_f32_sha256=digest.hexdigest(),
                        captures=None if capture_dir is None else capture_dir.name)
    finally:
        weights.release_block()
        for name in text._SHARED:
            setattr(shared, name, None)
