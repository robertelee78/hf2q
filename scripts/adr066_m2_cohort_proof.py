#!/usr/bin/env python3
"""Replay selected completed O layers from immutable input states, never live O.

Run old/new/fault in separate exclusive processes. Full tensor bytes and capture
slices are compared with stored O; no full-model logits or acceptance is claimed.
"""
import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import resource
import time

import torch

from adr066_ista_reader import IstaReader
from adr066_m2_oracle import prefix, text, tokens
from adr066_m2_oracle.compiled import Kernel
from adr066_m2_oracle.resume import StateCheckpoint
from adr066_m2_oracle.weights import Weights
from adr066_oracle import runner
from adr066_oracle.graft_donor import tensor_sha
from adr066_oracle.reference import reference


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def _checkpoint(root, pass_id, layer):
    path = root / pass_id / '000' / 'layers' / f'{layer:02}'
    manifest = json.loads((path / 'manifest.json').read_text())
    state = StateCheckpoint(path, binding=manifest['binding']).load()
    assert state is not None and state['next_layer'] == layer + 1
    return manifest, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--stored-o', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=('old', 'new', 'fault'), required=True)
    parser.add_argument('--pass-id', action='append', required=True)
    parser.add_argument('--layer', type=int, action='append', required=True)
    parser.add_argument('--stop-file', type=Path, required=True)
    args = parser.parse_args()
    text._poll(args.stop_file.exists)
    assert len(set(args.pass_id)) == len(args.pass_id) and len(args.pass_id) >= 2
    assert len(set(args.layer)) == len(args.layer) and all(1 <= layer < 40 for layer in args.layer)
    args.output.mkdir(parents=True, exist_ok=False)
    settings = json.loads(args.settings.read_text())
    runner.configure(1)
    lookup = tokens.checked(json.loads(Path(settings['token_map']).read_text()), settings['source'])
    report = dict(schema='hf2q/adr066-m2-stored-layer-cohort-proof-v1', arm=args.arm,
                  harness_sha256=_sha(__file__), settings_sha256=_sha(args.settings),
                  stored_o=str(args.stored_o.absolute()), pass_ids=args.pass_id, layers=[],
                  scope=__doc__, started_at=time.time(), source_implementation=text._implementation())
    def save():
        (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    with torch.inference_mode(), reference(settings['source'], lookup, False) as (model, _, source), \
         IstaReader({n:Path(p) for n,p in settings['members'].items()}, decoder=Path(settings['decoder'])) as reader, \
         Kernel(settings['library'], threads=settings['threads']) as kernel:
        model_args = runner.real_config(model, settings['source'], 32768)
        model_args.max_seq_len = 32768
        weights = Weights(reader, model, model_args, expert_cache_bytes=settings['expert_cache_bytes'])
        layout = model.EngramLayout.from_args(model_args)
        report.update(source=source, kernel=kernel.provenance())
        for layer in args.layer:
            text._poll(args.stop_file.exists)
            prepared, references, capture_inputs = [], [], []
            input_started = time.monotonic()
            for index, pass_id in enumerate(args.pass_id):
                old_manifest, old_state = _checkpoint(args.stored_o, pass_id, layer - 1)
                execution = old_manifest['binding']
                case = execution['binding']['case']
                assert source == execution['binding']['source']
                provenance = reader.provenance()
                del provenance['accesses']
                assert provenance == execution['binding']['reader']
                logical = model.ModelArgs(**execution['model_args'])
                token_ids = torch.tensor([case['ids']], dtype=torch.int64)
                mask = None if not case.get('images') else torch.tensor([case['token_types']]) >= 0
                hashes_state = model.NgramHashState(logical, layout, None)
                hashes_state.cache.zero_()
                hashes = hashes_state(token_ids, 0, None if mask is None else ~mask)
                assert tensor_sha(hashes) == old_state['runtime']['initial']['hash_ids_i64_sha256']
                new_execution = dict(execution, implementation_sha256=text._implementation(),
                                     compiled_arithmetic=kernel.provenance())
                if args.arm != 'old':
                    new_execution['expert_schedule'] = 'expert-outer-v1'
                directory = args.output / f'layer-{layer:02}' / pass_id
                captures = directory / 'captures'
                captures.mkdir(parents=True)
                streams = directory / 'selections'
                streams.mkdir()
                # The requested early/producer layers precede candidate pruning.
                assert old_state['runtime']['candidates'] is None
                values = dict(args=logical, length=len(case['ids']), positions=case['positions'],
                    directory=directory, streams=streams, capture_dir=captures, execution=new_execution,
                    hashes=hashes, image_mask=mask, hidden=old_state['tensors']['residual'],
                    pre_mix=old_state['tensors']['pre_mix'], runtime=old_state['runtime'],
                    next_layer=layer, trace=old_state['trace'],
                    producer_tensors={k:v for k,v in old_state['tensors'].items()
                                      if k in ('compress_kv', 'index_k', 'topk_idxs')},
                    captures={1, len(case['ids'])})
                if 'transition' in {f.name for f in fields(prefix._Pass)}:
                    values['transition'] = None
                prepared.append(prefix._Pass(**values))
                references.append(dict(pass_id=pass_id, input_manifest_sha256=_sha(
                    args.stored_o/pass_id/'000/layers'/f'{layer-1:02}'/'manifest.json')))
                capture_inputs.append({p:dict(residual=values['hidden'][:, p-1:p].clone(),
                    pre_mix=values['pre_mix'][:, p-1:p].clone(), hash_ids=hashes[:, p-1:p].clone())
                    for p in values['captures']})
            input_seconds = time.monotonic() - input_started
            active = list(enumerate(prepared))
            decodes = []
            lookup_calls = []
            original_expert = weights.expert
            def expert(*pos, **kw):
                before = len(reader._accesses)
                started = time.monotonic()
                value = original_expert(*pos, **kw)
                lookup_calls.append(dict(layer=pos[3], expert=pos[4],
                    seconds=time.monotonic()-started, accesses=len(reader._accesses)-before))
                return value
            weights.expert = expert
            materialize = getattr(weights, '_materialize_expert', None)
            if materialize is not None:
                def decoded(*pos, **kw):
                    started = time.monotonic()
                    value = materialize(*pos, **kw)
                    decodes.append(dict(layer=pos[3], expert=pos[4], seconds=time.monotonic()-started))
                    return value
                weights._materialize_expert = decoded
            started = time.monotonic()
            with text.arithmetic.arithmetic(model, kernel):
                block = weights.block(layer, layout)
                if args.arm == 'old':
                    for offset, current in enumerate(prepared):
                        text._poll(args.stop_file.exists)
                        prefix._advance(weights, current, block, layer, kernel,
                            settings['query_byte_budget'], reused=offset+1<len(prepared))
                else:
                    from adr066_m2_oracle import cohort
                    if args.arm == 'fault':
                        original_accumulate = cohort._accumulate
                        def shifted(instance, item, expert_id):
                            original_x = item.x
                            item.x = torch.roll(original_x, 1, 0)
                            try:
                                original_accumulate(instance, item, expert_id)
                            finally:
                                item.x = original_x
                        cohort._accumulate = shifted
                    try:
                        cohort.advance(weights, active, block, layer, kernel, settings['query_byte_budget'],
                                       stop=args.stop_file.exists)
                    finally:
                        if args.arm == 'fault':
                            cohort._accumulate = original_accumulate
            seconds = time.monotonic()-started
            block = None
            weights.release_block()
            weights.expert = original_expert
            if materialize is not None:
                weights._materialize_expert = materialize
            result = dict(layer=layer, input_seconds=input_seconds, wall_seconds=seconds,
                          process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          decodes=decodes, expert_lookups=lookup_calls, comparisons=[])
            for index, current in enumerate(prepared):
                old_manifest, old_state = _checkpoint(args.stored_o, args.pass_id[index], layer)
                actual = StateCheckpoint(prefix._archive(current.directory, layer), binding=current.execution).load()
                same_state = (actual['tensors'].keys() == old_state['tensors'].keys() and all(
                    _same(value, old_state['tensors'][key]) for key,value in actual['tensors'].items()))
                capture_same = True
                from safetensors.torch import load_file
                for p in current.captures:
                    for stage in ('input', 'output'):
                        path = current.capture_dir / f'{layer:02}-{p-1:07}-{stage}.safetensors'
                        captured = load_file(path)
                        expected = (capture_inputs[index][p] if stage == 'input' else
                                    {k:old_state['tensors'][k][:,p-1:p] for k in ('residual','pre_mix')})
                        capture_same &= captured.keys() == expected.keys() and all(
                            _same(value, expected[key]) for key,value in captured.items())
                result['comparisons'].append(dict(**references[index], state_bytes_equal=same_state,
                    capture_state_slices_equal=capture_same,
                    output_hashes_equal=current.trace[-1]['outputs'] == old_manifest['trace'][-1]['outputs']))
            if args.arm != 'old':
                assert len(decodes) == len({(row['layer'], row['expert']) for row in decodes})
            report['layers'].append(result)
            save()
            print(json.dumps(dict(arm=args.arm, layer=layer, wall_seconds=seconds,
                                  peak_rss_bytes=result['process_peak_rss_bytes'],
                                  comparisons=result['comparisons'])), flush=True)
            del prepared, old_state, actual, current
        equal = all(row['state_bytes_equal'] and row['capture_state_slices_equal'] and
                    row['output_hashes_equal'] for layer in report['layers'] for row in layer['comparisons'])
        report.update(all_equal=equal, planted_fault_detected=args.arm == 'fault' and not equal,
                      finished_at=time.time())
        save()
        assert (not equal) if args.arm == 'fault' else equal


if __name__ == '__main__':
    try:
        main()
    except text.Paused:
        raise SystemExit(75)
