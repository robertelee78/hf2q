"""Canonical whole-prefix O, retaining immutable completed-layer state archives.

Original source blocks execute once per layer. Only the independently declared
products, canonical scalar-slot attention and full-key index slices are bound.
This is not NVIDIA arithmetic, serving, or an independent acceptance verdict.
"""
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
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


def _restore(directory, binding, layers, transition=None):
    # Only the newest published state needs tensor loading. Earlier immutable
    # archives remain independently verifiable through StateCheckpoint when
    # the fixed-input layer comparison consumes them.
    for layer in reversed(range(layers)):
        path = _archive(directory, layer)
        if not path.exists():
            continue
        from .transition import load_checkpoint
        restored = load_checkpoint(path, binding, transition)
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


@dataclass(frozen=True)
class PrefixInput:
    ids: list[int]
    positions: list[int]
    directory: str | Path
    binding: dict
    context: int
    capture_positions: tuple[int, ...] = ()
    initial_hidden: torch.Tensor | None = None
    token_types: torch.Tensor | None = None
    transition: dict | None = None


@dataclass
class _Pass:
    args: object
    length: int
    positions: object
    directory: Path
    streams: Path
    capture_dir: object
    execution: dict
    hashes: torch.Tensor
    image_mask: object
    hidden: torch.Tensor
    pre_mix: torch.Tensor
    runtime: dict
    next_layer: int
    trace: list
    producer_tensors: dict
    captures: set
    transition: object


def _clear_shared(shared):
    for name in text._SHARED:
        setattr(shared, name, None)


def _init(weights, request, kernel, query_byte_budget, *, expert_outer=False):
    kernels.require(isinstance(request, PrefixInput), 'canonical input must be a PrefixInput')
    kernels.require(type(request.context) is int and 0 < request.context <= weights.args.max_seq_len,
                    'canonical logical context exceeds physical capacity')
    model = weights.model
    args = replace(weights.args, max_seq_len=request.context)
    ids, positions = request.ids, request.positions
    initial_hidden, token_types = request.initial_hidden, request.token_types
    text._input(ids, positions, args)
    length = len(ids)
    captures = set(request.capture_positions)
    kernels.require(all(type(p) is int and 1 <= p <= length for p in captures),
                    'invalid diagnostic capture position')
    kernels.require(token_types is None or (token_types.device.type == 'cpu' and
                    token_types.dtype == torch.int64 and tuple(token_types.shape) == (1, length)),
                    'invalid image token types')
    directory = Path(request.directory).absolute()
    directory.mkdir(parents=True, exist_ok=True)
    streams = directory / 'selections'
    streams.mkdir(exist_ok=True)
    capture_dir = Path(tempfile.mkdtemp(prefix='captures-', dir=directory)) if captures else None
    execution = dict(schedule='canonical-whole-prefix/serial-attention-slots-v1', binding=request.binding,
                     compiled_arithmetic=kernel.provenance(), query_byte_budget=query_byte_budget,
                     ids_i64_sha256=tensor_sha(torch.tensor(ids, dtype=torch.int64)),
                     positions=positions, model_args=asdict(args),
                     physical_max_seq_len=weights.args.max_seq_len,
                     initial_hidden_sha256=None if initial_hidden is None else tensor_sha(initial_hidden),
                     token_types_sha256=None if token_types is None else tensor_sha(token_types),
                     implementation_sha256=text._implementation())
    if expert_outer:
        execution['expert_schedule'] = 'expert-outer-v1'
    execution = json.loads(_canonical(execution))
    from .transition import validate_transition
    transition = validate_transition(request.transition, execution, directory)
    restored = _restore(directory, execution, args.n_layers, transition)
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
        pre_mix = model.make_identity_pre_mix(hidden, args.hc_mult)
        runtime = dict(kv_owner=None, topk_owner=None, candidates=None,
                       initial=dict(embedding_bf16_sha256=tensor_sha(hidden),
                                    hash_ids_i64_sha256=tensor_sha(hashes),
                                    token_map_i64_sha256=tensor_sha(state.token_map)))
        next_layer, trace, producer_tensors = 0, [], {}
    else:
        next_layer, trace, runtime = restored['next_layer'], restored['trace'], restored['runtime']
        tensors = restored['tensors']
        hidden, pre_mix = tensors['residual'], tensors['pre_mix']
        producer_tensors = {key: value for key, value in tensors.items()
                            if key in ('compress_kv', 'index_k', 'topk_idxs')}
    _owners(runtime, args, next_layer)
    kernels.require(tuple(hidden.shape) == (1, length, args.hc_mult, args.dim) and
                    hidden.dtype == torch.bfloat16 and
                    tuple(pre_mix.shape) == (1, length, args.hc_mult) and pre_mix.dtype == torch.float32,
                    'canonical checkpoint residual geometry differs')
    return _Pass(args, length, positions, directory, streams, capture_dir, execution, hashes,
                 image_mask, hidden, pre_mix, runtime, next_layer, trace, producer_tensors, captures, transition)


def _advance(weights, current, block, layer, kernel, query_byte_budget, *, reused,
             forward=None, publish=True):
    model, shared = weights.model, weights.model.shared_attn
    args, length, runtime = current.args, current.length, current.runtime
    _clear_shared(shared)
    try:
        with ExitStack() as resources:
            _shared(current.producer_tensors, runtime, args, length, shared)
            from .transition import candidate_execution
            candidate_binding = (current.execution if runtime['candidates'] is None else
                candidate_execution(runtime['candidates']['producer'], current.execution, current.transition))
            shared.candidates = (None if runtime['candidates'] is None else
                _candidates(runtime['candidates'], current.streams, candidate_binding, args, length, resources))
            ratio = args.compress_ratios[layer]
            if ratio and not block.attn.is_kv_source:
                kernels.require(runtime['kv_owner'] is not None,
                                'canonical consumer has no completed KV producer')
            if ratio and not block.attn.is_index_source:
                kernels.require(runtime['topk_owner'] is not None,
                                'canonical consumer has no completed index producer')
            # Full start0 overwrites every reachable source cache slot and never
            # reads compressor partial-group or window-cache tails. Keep those
            # resident allocations; only shared publications and adapters vary.
            batch.bind_attention(block.attn, model, args)
            if block.attn.indexer is not None:
                block.attn.indexer.freqs_cis = block.attn.freqs_cis
                block.attn.indexer.__dict__.pop('_adr066_query_plan', None)
                candidate_path = None
                if block.attn.indexer.is_candidate_source:
                    candidate_path = Path(tempfile.mkdtemp(prefix=f'layer-{layer:02}-', dir=current.streams))
                batch.bind_indexer(block.attn.indexer, model, kernel=kernel,
                    query_byte_budget=query_byte_budget, resources=resources,
                    candidate_directory=candidate_path, binding=text._stream_binding(current.execution, layer))
            for p in current.captures:
                text._capture(current.capture_dir, layer, p - 1, 'input',
                              dict(residual=current.hidden[:, p - 1:p], pre_mix=current.pre_mix[:, p - 1:p],
                                   hash_ids=current.hashes[:, p - 1:p]))
            hidden = current.hidden
            if block.engram is not None:
                hidden = block.engram(hidden, current.hashes[:, :, block.engram.layer_hash_index],
                                      None if current.image_mask is None else ~current.image_mask)
            current.hidden, current.pre_mix = (block if forward is None else forward)(
                hidden, 0, current.pre_mix, current.image_mask)
            if block.attn.is_kv_source:
                runtime['kv_owner'] = layer
                # These slices alias resident buffers. Only a later forward on
                # this block needs independent storage; top-k is a fresh result.
                for name, value in (
                    ('compress_kv', block.attn.compress_kv_cache[:, :length // ratio]),
                    ('index_k', block.attn.indexer.k_cache[:, :length // ratio])):
                    current.producer_tensors[name] = value.clone() if reused else value
            if block.attn.is_index_source:
                runtime['topk_owner'] = layer
                current.producer_tensors['topk_idxs'] = shared.topk_idxs
            if layer == args.candidate_source_layer:
                kernels.require(isinstance(shared.candidates, batch.CandidateRows),
                                'canonical producer did not publish full candidate rows')
                runtime['candidates'] = dict(producer=layer, record=shared.candidates.record())
    finally:
        # Drop per-pass closures as well as their closed stream handles. The
        # class methods remain authoritative for the next adapter installation.
        block.attn.__dict__.pop('forward', None)
        if block.attn.indexer is not None:
            block.attn.indexer.__dict__.pop('forward', None)
        _clear_shared(shared)
    if publish:
        _publish(current, layer)


def _publish(current, layer):
    for p in current.captures:
        text._capture(current.capture_dir, layer, p - 1, 'output',
                      dict(residual=current.hidden[:, p - 1:p], pre_mix=current.pre_mix[:, p - 1:p]))
    tensors = dict(residual=current.hidden, pre_mix=current.pre_mix, **current.producer_tensors)
    current.trace.append(dict(layer=layer, outputs={key: tensor_sha(value) for key, value in tensors.items()},
                              kv_owner=current.runtime['kv_owner'], topk_owner=current.runtime['topk_owner'],
                              archive=str(_archive(current.directory, layer))))
    StateCheckpoint(_archive(current.directory, layer), binding=current.execution).save(
        layer + 1, tensors, current.runtime, current.trace)
    current.next_layer = layer + 1
    print(f'completed ISTA canonical block {layer}', file=sys.stderr, flush=True)


def _finish(model, current, norm, head):
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(mode='wb', prefix='main-', suffix='.f32',
                                     dir=current.directory, delete=False) as output:
        path = Path(output.name)
        for position in current.positions:
            row = model.Block.hc_pre(None, current.hidden[:, position - 1:position],
                                    current.pre_mix[:, position - 1:position])
            logits = head(norm(row), full_logits=True)[0, 0]
            kernels.require(logits.dtype == torch.float32 and tuple(logits.shape) == (current.args.vocab_size,)
                            and logits.isfinite().all().item(), 'invalid full-vocabulary O row')
            raw = memoryview(logits.contiguous().numpy()).cast('B')
            output.write(raw)
            digest.update(raw)
    kernels.require(text._implementation() == current.execution['implementation_sha256'],
                    'oracle implementation changed during execution')
    return dict(schedule=current.execution['schedule'], execution=current.execution, initial=current.runtime['initial'],
                layers=current.trace, file=str(path), rows=len(current.positions),
                logits_f32_sha256=digest.hexdigest(),
                captures=None if current.capture_dir is None else current.capture_dir.name)


@torch.inference_mode()
def prefill(weights, inputs, *, kernel, query_byte_budget, stop=None, on_layer=None, on_result=None,
            expert_outer=False):
    """Advance independent prefixes layer-outer, publishing only complete layers.

    One resident source block and its expert cache serve every unfinished pass.
    STOP is observed before each pass-layer and result, never inside a forward.
    """
    kernels.require(type(query_byte_budget) is int and query_byte_budget > 0,
                    'canonical query byte budget must be a positive integer')
    kernels.require(type(expert_outer) is bool, 'expert_outer must be a boolean')
    shared = weights.model.shared_attn
    _clear_shared(shared)
    try:
        passes = [_init(weights, request, kernel, query_byte_budget, expert_outer=expert_outer)
                  for request in inputs]
        kernels.require(passes, 'canonical inputs must not be empty')
        kernels.require(len({current.directory for current in passes}) == len(passes),
                        'canonical pass directories must be independent')
        layout = weights.model.EngramLayout.from_args(weights.args)
        with arithmetic.arithmetic(weights.model, kernel):
            for layer in range(weights.args.n_layers):
                active = [(index, current) for index, current in enumerate(passes) if current.next_layer == layer]
                if not active:
                    continue
                block = None
                try:
                    if expert_outer:
                        from .cohort import advance
                        text._poll(stop)
                        block = weights.block(layer, layout)
                        advance(weights, active, block, layer, kernel, query_byte_budget,
                                stop=stop, on_layer=on_layer)
                        continue
                    for offset, (index, current) in enumerate(active):
                        text._poll(stop)
                        if block is None:
                            block = weights.block(layer, layout)
                        _advance(weights, current, block, layer, kernel, query_byte_budget,
                                 reused=offset + 1 < len(active))
                        if on_layer is not None:
                            on_layer(index, current.next_layer)
                finally:
                    block = None
                    weights.release_block()
            text._poll(stop)
            norm, head = weights.head()
            results = []
            for index, current in enumerate(passes):
                text._poll(stop)
                result = _finish(weights.model, current, norm, head)
                results.append(result)
                if on_result is not None:
                    on_result(index, result)
            return results
    finally:
        weights.release_block()
        _clear_shared(shared)
