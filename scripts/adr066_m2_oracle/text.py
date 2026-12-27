"""Token-serial official trajectory, with one decoded block resident at a time."""
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
from safetensors.torch import save_file

from adr066_oracle import kernels, runner
from adr066_oracle.graft_donor import tensor_sha
from adr066_oracle.reference import reference
from . import arithmetic, cache, tokens
from .resume import StateCheckpoint
from .stream import SelectionStream
from .weights import Weights


_OWNERS = (2, 8, 14, 20)
_INDEX = (*_OWNERS, 24, 28, 32, 36)
_SHARED = ('compress_kv', 'index_k', 'topk_idxs', 'candidates')


class Paused(InterruptedError):
    """The current layer is unpublished; resume from the last completed layer."""


def _poll(stop):
    if stop is not None and stop():
        raise Paused('oracle paused; incomplete layer retained, not published')


def _implementation():
    package = Path(__file__).resolve().parent
    files = [*package.glob('*.py'), *package.glob('*.c'), Path(sys.modules[Weights.__module__].__file__).parent.parent /
             'adr066_ista_reader.py']
    return {str(path.relative_to(package.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(set(files))}


def _input(ids, positions, args):
    kernels.require(ids and all(type(i) is int and 0 <= i < args.vocab_size for i in ids),
                    'invalid frozen token IDs')
    kernels.require(positions and all(type(i) is int and 1 <= i <= len(ids) for i in positions)
                    and positions == sorted(set(positions)), 'invalid or reordered prediction positions')
    kernels.require(len(ids) <= args.max_seq_len, 'frozen prefix exceeds oracle context')


def _stream_binding(binding, layer):
    return dict(execution=binding, producer=layer)


def _open_stream(stack, directory, record, binding):
    name, layer = record['directory'], record['producer']
    kernels.require(type(name) is str and Path(name).name == name and name not in ('.', '..'),
                    'invalid producer stream directory')
    return stack.enter_context(SelectionStream.open(directory / name,
                               binding=_stream_binding(binding, layer)))


def _topk(value, layer, p, args):
    visible = (p + 1) // args.compress_ratios[layer]
    offset = 1 if p == 0 else args.window_size
    kernels.require(value.dtype == torch.int32 and
                    tuple(value.shape) == (1, 1, min(args.index_topk, visible)) and
                    ((value == -1) | ((value >= offset) & (value < offset + visible))).all().item(),
                    'official producer top-k is outside its physical cache')


def _capture(directory, layer, p, stage, values):
    if directory is not None:
        path = directory / f'{layer:02}-{p:07}-{stage}.safetensors'
        kernels.require(not path.exists(), 'diagnostic capture already exists')
        save_file({key: value.detach().contiguous() for key, value in values.items()}, str(path))


@torch.inference_mode()
def prefill(weights, ids, positions, directory, *, binding, kernel, stop=None,
            capture_positions=(), initial_hidden=None, token_types=None):
    """Write full-vocabulary rows without a context-by-vocabulary allocation.

    Each original Block.forward is called once per scalar token in ascending
    position order. Completed producer rows, not the producer's final row, are
    replayed to consumers. Checkpoints publish only complete layers. A pause
    discards no evidence and never presents a partial layer as resumable state.
    Diagnostic captures are explicit bounded positions, not the long corpus.
    """
    model, args = weights.model, weights.args
    _input(ids, positions, args)
    length = len(ids)
    captures = set(capture_positions)
    kernels.require(all(type(i) is int and 1 <= i <= length for i in captures),
                    'invalid diagnostic capture position')
    kernels.require(token_types is None or (token_types.device.type == 'cpu' and
                    token_types.dtype == torch.int64 and tuple(token_types.shape) == (1, length)),
                    'invalid image token types')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    streams = directory / 'selections'
    streams.mkdir(exist_ok=True)
    # Captures belong to one execution attempt, including failed attempts.
    capture_dir = Path(tempfile.mkdtemp(prefix='captures-', dir=directory)) if captures else None
    execution = dict(binding=binding, compiled_arithmetic=kernel.provenance(),
                     ids_i64_sha256=tensor_sha(torch.tensor(ids, dtype=torch.int64)),
                     positions=positions, model_args=asdict(args),
                     initial_hidden_sha256=None if initial_hidden is None else tensor_sha(initial_hidden),
                     token_types_sha256=None if token_types is None else tensor_sha(token_types),
                     implementation_sha256=_implementation())
    # Dataclass tuples become the canonical JSON array identity on disk.
    execution = json.loads(json.dumps(execution, allow_nan=False))
    checkpoint = StateCheckpoint(directory / 'checkpoint', binding=execution)
    restored = checkpoint.load()
    shared = model.shared_attn
    for name in _SHARED:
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
            runtime = dict(topk=None, candidates=None,
                           initial=dict(embedding_bf16_sha256=tensor_sha(hidden),
                                        hash_ids_i64_sha256=tensor_sha(hashes),
                                        token_map_i64_sha256=tensor_sha(state.token_map)))
            layer0, trace, producer_kv, producer_index = 0, [], None, None
        else:
            layer0, trace, runtime = restored['next_layer'], restored['trace'], restored['runtime']
            tensors = restored['tensors']
            hidden, pre_mix = tensors['residual'], tensors['pre_mix']
            producer_kv, producer_index = tensors.get('compress_kv'), tensors.get('index_k')
            kernels.require(len(trace) == layer0 and [row['layer'] for row in trace] == list(range(layer0)),
                            'checkpoint trace is not a completed layer prefix')
            del tensors, restored
        del state
        kernels.require(tuple(hidden.shape) == (1, length, args.hc_mult, args.dim) and
                        hidden.dtype == torch.bfloat16 and
                        tuple(pre_mix.shape) == (1, length, args.hc_mult) and pre_mix.dtype == torch.float32,
                        'checkpoint residual geometry differs')
        with arithmetic.arithmetic(model, kernel):
            for layer in range(layer0, args.n_layers):
                _poll(stop)
                with ExitStack() as stack:
                    old_topk = None if runtime['topk'] is None else _open_stream(
                        stack, streams, runtime['topk'], execution)
                    old_candidates = None if runtime['candidates'] is None else _open_stream(
                        stack, streams, runtime['candidates'], execution)
                    block = weights.block(layer, layout)
                    cache.bind_attention(block.attn, model)
                    ratio = args.compress_ratios[layer]
                    if ratio and not block.attn.is_kv_source:
                        kernels.require(producer_kv is not None and producer_index is not None,
                                        'consumer has no completed KV producer')
                        shared.compress_kv, shared.index_k = producer_kv, producer_index
                    writer, record = None, None
                    if block.attn.is_index_source:
                        path = Path(tempfile.mkdtemp(prefix=f'layer-{layer:02}-', dir=streams))
                        writer = stack.enter_context(SelectionStream.create(
                            path, length=length, topk=args.index_topk, ratio=ratio,
                            has_candidates=layer == args.candidate_source_layer,
                            binding=_stream_binding(execution, layer)))
                        record = dict(directory=path.name, producer=layer)
                    next_hidden, next_mix = torch.empty_like(hidden), torch.empty_like(pre_mix)
                    for p in range(length):
                        _poll(stop)
                        if ratio and not block.attn.is_index_source:
                            kernels.require(old_topk is not None, 'consumer has no completed top-k producer')
                            shared.topk_idxs = torch.from_numpy(old_topk.read_topk(p))
                        if layer > args.candidate_source_layer >= 0:
                            kernels.require(old_candidates is not None, 'consumer has no candidate producer')
                            shared.candidates = torch.from_numpy(old_candidates.read_candidates(p))
                        row, mix = hidden[:, p:p + 1], pre_mix[:, p:p + 1]
                        mask = None if image_mask is None else image_mask[:, p:p + 1]
                        if p + 1 in captures:
                            values = dict(residual=row, pre_mix=mix, hash_ids=hashes[:, p:p + 1])
                            if ratio and not block.attn.is_index_source:
                                values['topk_idxs'] = shared.topk_idxs
                            if layer > args.candidate_source_layer >= 0:
                                values['candidates'] = shared.candidates
                            _capture(capture_dir, layer, p, 'input', values)
                            del values
                        if block.engram is not None:
                            slot = block.engram.layer_hash_index
                            row = block.engram(row, hashes[:, p:p + 1, slot, :],
                                               None if mask is None else ~mask)
                        result, result_mix = block(row, p, mix, mask)
                        next_hidden[:, p:p + 1].copy_(result)
                        next_mix[:, p:p + 1].copy_(result_mix)
                        if writer is not None:
                            # Validate physical IDs, not candidate membership: the
                            # official masked-reentry behavior is not repaired here.
                            _topk(shared.topk_idxs, layer, p, args)
                            writer.write(p, shared.topk_idxs,
                                         shared.candidates if layer == args.candidate_source_layer else None)
                        if p + 1 in captures:
                            _capture(capture_dir, layer, p, 'output',
                                     dict(residual=result, pre_mix=result_mix))
                    del row, mix, result, result_mix
                    if writer is not None:
                        writer.finalize()
                        runtime['topk'] = record
                        if layer == args.candidate_source_layer:
                            runtime['candidates'] = record
                    if block.attn.is_kv_source:
                        producer_kv = block.attn.compress_kv_cache[:, :length // ratio]
                        producer_index = block.attn.indexer.k_cache[:, :length // ratio]
                    hidden, pre_mix = next_hidden, next_mix
                    del next_hidden, next_mix, block
                    weights.release_block()
                    tensors = dict(residual=hidden, pre_mix=pre_mix)
                    if producer_kv is not None:
                        tensors.update(compress_kv=producer_kv, index_k=producer_index)
                    trace.append(dict(layer=layer, outputs={key: tensor_sha(value) for key, value in tensors.items()},
                                      topk=runtime['topk'], candidates=runtime['candidates']))
                    checkpoint.save(layer + 1, tensors, runtime, trace)
                    del tensors
                    print(f'completed ISTA serial block {layer}', file=sys.stderr, flush=True)
            _poll(stop)
            norm, head = weights.head()
            digest = hashlib.sha256()
            with tempfile.NamedTemporaryFile(mode='wb', prefix='main-', suffix='.f32',
                                             dir=directory, delete=False) as output:
                path = Path(output.name)
                for position in positions:
                    _poll(stop)
                    # Original hc_pre is stateless; collapse only this scored row.
                    row = model.Block.hc_pre(None, hidden[:, position - 1:position],
                                            pre_mix[:, position - 1:position])
                    logits = head(norm(row), full_logits=True)[0, 0]
                    kernels.require(logits.dtype == torch.float32 and tuple(logits.shape) == (args.vocab_size,)
                                    and logits.isfinite().all().item(), 'invalid full-vocabulary O row')
                    raw = memoryview(logits.contiguous().numpy()).cast('B')
                    output.write(raw)
                    digest.update(raw)
            kernels.require(_implementation() == execution['implementation_sha256'],
                            'oracle implementation changed during execution')
            return dict(schedule='official-scalar-per-position-per-layer', execution=execution,
                        initial=runtime['initial'], layers=trace, file=str(path),
                        rows=len(positions), logits_f32_sha256=digest.hexdigest(),
                        captures=None if capture_dir is None else capture_dir.name)
    finally:
        weights.release_block()
        for name in _SHARED:
            setattr(shared, name, None)


def _configure(threads):
    # Same frozen B6 settings, but an O process may execute several independent
    # pass contexts. Torch forbids setting inter-op threads again after work.
    kernels.require(type(threads) is int and 1 <= threads <= 8,
                    'oracle CPU thread count must be an integer in 1..8')
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_default_device('cpu')


def _model_args(model, source, case, context):
    args = runner.real_config(model, source, len(case['ids']))
    args.max_seq_len = context
    kernels.require(args.n_layers == 40 and args.dim == 5120 and args.vocab_size == 129280 and
                    tuple(args.kv_source_layers) == _OWNERS and tuple(args.index_source_layers) == _INDEX
                    and tuple(args.compress_ratios[:40]) == (0, 0) + (2,) * 18 + (1,) * 20,
                    'ISTA oracle topology differs')
    return args


def _image_inputs(weights, case, original, projector):
    from .vision import FrozenImage
    spans = [FrozenImage(item['start'], item['stop'], Path(item['path']).read_bytes(), item['sha256'])
             for item in case['images']]
    prepared = original.prepare(case['ids'], case['token_types'], spans)
    initial_hidden = weights.embedding()(prepared.input_ids)
    initial_hidden, proof = projector.merge(prepared, initial_hidden)
    return initial_hidden, prepared.token_types, proof


def _manifest(directory, report):
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / 'manifest.json.tmp'
    with temporary.open('w') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(directory / 'manifest.json')
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def run(source, reader, token_map_document, cases, output, *, context, expert_cache_bytes, kernel,
        threads=1, stop=None, projector_reader=None, projector_budget_bytes=None,
        schedule='serial', query_byte_budget=None, case_contexts=None, case_outputs=None,
        on_layer=None, expert_outer=False, transition=None):
    """Independent O only; explicit context and schedule bind the frozen proof.

    Serial remains the scalar control. Canonical-prefix prepares the cohort
    before loading one resident block per layer. ``context`` is its physical
    capacity; case_contexts retain each pass's logical context. case_outputs
    publish one-case manifests with traces in root/000. on_layer(index,
    next_layer) observes only immutable completed-layer publications.
    """
    kernels.require(type(context) is int and 0 < context <= 2 ** 31 - 1 and
                    cases and all(len(case['ids']) <= context for case in cases),
                    'explicit context is invalid or smaller than the frozen prefix')
    kernels.require(schedule in ('serial', 'canonical-prefix'), 'invalid oracle schedule')
    kernels.require(type(expert_outer) is bool and (transition is None or expert_outer),
                    'checkpoint transition requires expert-outer execution')
    if schedule == 'canonical-prefix':
        kernels.require(type(query_byte_budget) is int and query_byte_budget > 0,
                        'canonical query byte budget must be a positive integer')
        names = {case['name'] for case in cases}
        kernels.require(case_contexts is None or
                        (set(case_contexts) == names and
                         all(type(value) is int and 0 < value <= context for value in case_contexts.values()) and
                         all(len(case['ids']) <= case_contexts[case['name']] for case in cases)),
                        'logical case contexts are invalid or exceed physical context')
        kernels.require(case_outputs is None or set(case_outputs) == names,
                        'case output roots must cover exactly the canonical cases')
        if case_outputs is not None:
            case_outputs = {name: Path(path).absolute() for name, path in case_outputs.items()}
            kernels.require(len(set(case_outputs.values())) == len(cases) and
                            (len(cases) == 1 or Path(output).absolute() not in case_outputs.values()),
                            'canonical case output roots overlap each other or the aggregate manifest')
        kernels.require(on_layer is None or callable(on_layer), 'canonical layer callback is not callable')
    else:
        kernels.require(query_byte_budget is None, 'serial control does not accept a query slice budget')
        kernels.require(case_contexts is None and case_outputs is None and on_layer is None and
                        not expert_outer and transition is None,
                        'serial control does not accept canonical cohort options')
    token_map = tokens.checked(token_map_document, source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    kernels.require(cases and len({case['name'] for case in cases}) == len(cases), 'empty/duplicate oracle cases')
    _configure(threads)
    reader_binding = reader.provenance()
    del reader_binding['accesses']
    results = []
    with reference(source, token_map, False) as (model, _image, provenance):
        if schedule == 'canonical-prefix':
            from .prefix import PrefixInput, prefill as execute_prefill
            args = _model_args(model, source, cases[0], context)
            weights = Weights(reader, model, args, expert_cache_bytes=expert_cache_bytes)
            original, projector = None, None
            if any(case.get('images') for case in cases):
                from .vision import OfficialSource, Projector
                kernels.require(projector_reader is not None, 'image case requires the bound publisher projector')
                original = OfficialSource(source)
                projector = Projector(projector_reader, original, max_parameter_bytes=projector_budget_bytes)
            inputs = []
            for index, case in enumerate(cases):
                kernels.require(not case.get('image'), 'use explicit ordered images with expanded IDs/types')
                initial_hidden, token_types, projector_proof = None, None, None
                if case.get('images'):
                    initial_hidden, token_types, projector_proof = _image_inputs(weights, case, original, projector)
                else:
                    kernels.require(not case.get('token_types'), 'text case has unexpected image types')
                directory = (output / f'{index:03}' if case_outputs is None
                             else case_outputs[case['name']] / '000')
                inputs.append(PrefixInput(ids=case['ids'], positions=case['positions'], directory=directory,
                    binding=dict(source=provenance, reader=reader_binding,
                                 token_map=token_map_document['token_map_u32le_sha256'], case=case,
                                 projector=projector_proof, expert_cache_bytes=expert_cache_bytes,
                                 environment=runner.environment()),
                    context=context if case_contexts is None else case_contexts[case['name']],
                    capture_positions=case.get('capture_positions', ()),
                    initial_hidden=initial_hidden, token_types=token_types, transition=transition))
            # All image merges finish before any resident LLM block is decoded.
            del original, projector, initial_hidden, token_types

            results = [None] * len(cases)

            def result(index, trace):
                case = cases[index]
                row = dict(name=case['name'], workload=case['workload'], positions=case['positions'],
                           model_args=trace['execution']['model_args'], trace=trace,
                           expert_cache_budget=expert_cache_bytes,
                           expert_cache_peak=None, expert_cache_peak_scope='cohort')
                results[index] = row
                if case_outputs is not None:
                    _manifest(case_outputs[case['name']], dict(
                        schema='hf2q/adr066-m2-canonical-oracle-v1', source=provenance,
                        implementation_sha256=trace['execution']['implementation_sha256'],
                        reader=reader.provenance(), cases=[row],
                        expert_cache_peak=weights.peak_expert_bytes, expert_cache_peak_scope='cohort'))

            traces = execute_prefill(weights, inputs, kernel=kernel, query_byte_budget=query_byte_budget,
                                     stop=stop, on_layer=on_layer, on_result=result, expert_outer=expert_outer)
            kernels.require(len(traces) == len(results) and all(row is not None for row in results),
                            'canonical cohort result coverage differs')
            peak = weights.peak_expert_bytes
            del weights, inputs, traces
        else:
            for index, case in enumerate(cases):
                kernels.require(not case.get('image'), 'use explicit ordered images with expanded IDs/types')
                args = _model_args(model, source, case, context)
                weights = Weights(reader, model, args, expert_cache_bytes=expert_cache_bytes)
                initial_hidden, token_types, projector_proof = None, None, None
                if case.get('images'):
                    from .vision import OfficialSource, Projector
                    kernels.require(projector_reader is not None, 'image case requires the bound publisher projector')
                    original = OfficialSource(source)
                    projector = Projector(projector_reader, original, max_parameter_bytes=projector_budget_bytes)
                    initial_hidden, token_types, projector_proof = _image_inputs(weights, case, original, projector)
                    del projector, original
                else:
                    kernels.require(not case.get('token_types'), 'text case has unexpected image types')
                trace = prefill(weights, case['ids'], case['positions'], output / f'{index:03}',
                                binding=dict(source=provenance, reader=reader_binding,
                                             token_map=token_map_document['token_map_u32le_sha256'], case=case,
                                             projector=projector_proof,
                                             expert_cache_bytes=expert_cache_bytes, environment=runner.environment()),
                                kernel=kernel, stop=stop, capture_positions=case.get('capture_positions', []),
                                initial_hidden=initial_hidden, token_types=token_types)
                results.append(dict(name=case['name'], workload=case['workload'], positions=case['positions'],
                                    model_args=asdict(args), trace=trace, expert_cache_budget=expert_cache_bytes,
                                    expert_cache_peak=weights.peak_expert_bytes))
                del weights, initial_hidden, token_types
    report = dict(schema=('hf2q/adr066-m2-serial-oracle-v1' if schedule == 'serial'
                          else 'hf2q/adr066-m2-canonical-oracle-v1'), source=provenance,
                  implementation_sha256=_implementation(), reader=reader.provenance(), cases=results)
    if schedule == 'canonical-prefix':
        report.update(expert_cache_peak=peak, expert_cache_peak_scope='cohort')
    _manifest(output, report)
    return report
