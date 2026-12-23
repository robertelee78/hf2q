#!/usr/bin/env python3
"""D1 developer proof. Run after the ignored converted_bundled_draft test.

python scripts/adr070_mtp.py CAPTURE NEW_OUTPUT --source H_ROOT --c2 C2_DESCRIPTOR

The only model activation input to the CPU replay is the committed target tape.
Recompute anchors, decode H's separate MTP on CPU, and seal the reference and
full-vocabulary sensitivity results before opening any native proposal data.
This is a same-input diagnostic, not independent verification of the entire
1,027-token target prefill, speculative acceptance, or product qualification.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import uuid
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from safetensors import SafetensorError, safe_open
from tokenizers import Tokenizer
import torch

import adr070_graph_report as graph
from adr070_bundle.formats import MAIN, DRAFT, H, PROFILE, source_hash
from adr070_calibrate import metrics
from adr070_oracle import common, draft, target
from adr070_oracle.common import bf, record, rms
from verify_adr066_lossless import text_identity

CASES = {'short': 5, 'long': 1027}
WIDTH, VALID, RANK = 2304, 200058, 256
MODE = 'dspark-b8-r256/f64-f32-bf16/f32-matrix/bf16-kv/rope1e6/l1024-g-l1024/v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def calibration(tape):
    x = torch.from_numpy(np.stack([tape[f'draft/markov/step{i}/logits'] for i in range(7)])).double()
    signs = (torch.arange(x.numel()).view_as(x) % 2) * 2 - 1
    noise = signs * x.square().mean(-1, keepdim=True).sqrt()
    top = x.topk(2, dim=-1).values
    return dict(self=metrics(x, x), bf16=metrics(x, bf(x.float()).double()),
                rms={str(s): metrics(x, x + s * noise) for s in (.005, .02, .05)},
                margins=(top[:, 0] - top[:, 1]).tolist(),
                saturation=(x.abs() == 30).sum(-1).tolist())


def checkpoint(mtp):
    """Private B2 module, replacing synthetic weight creation only."""
    spec = importlib.util.spec_from_file_location('adr070_oracle.h_draft', draft.__file__)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    touched = set()

    def tensor(key):
        value = mtp.get_tensor(key)
        require(value.dtype == torch.bfloat16, f'not BF16: {key}')
        touched.add(key)
        return value.float()

    class Layer(common.Weights):
        def __call__(self, key, *shape, **kwargs):
            if self.prefix == 'markov':
                suffix = {'rnn': 'rnn_proj.weight', 'rnn_bias': 'rnn_proj.bias',
                          'hidden_out': 'hidden_out.weight', 'hidden_bias': 'hidden_out.bias',
                          'lookup': 'markov_w1.weight'}[key]
                name = 'markov_head.' + suffix
            else:
                suffix = {'input': 'input_layernorm', 'post': 'post_attention_layernorm',
                          'q': 'self_attn.q_proj', 'k': 'self_attn.k_proj', 'v': 'self_attn.v_proj',
                          'q_norm': 'self_attn.q_norm', 'k_norm': 'self_attn.k_norm',
                          'k_ctx': 'self_attn.k_proj_ctx', 'v_ctx': 'self_attn.v_proj_ctx',
                          'k_norm_ctx': 'self_attn.k_norm_ctx', 'out': 'self_attn.o_proj',
                          'gate': 'mlp.gate_proj', 'up': 'mlp.up_proj', 'down': 'mlp.down_proj'}[key]
                name = f'layers.{int(self.prefix.removeprefix("draft"))}.{suffix}.weight'
            value = tensor(name)
            require(value.shape == shape, f'{name}: expected {shape}, got {value.shape}')
            return value

    oracle.Weights = Layer
    return oracle, tensor, touched


def folded(head, projection, bias):
    # Tile only the independent rows of the immutable F64 fold. Keep all
    # padded rows in this oracle so excluding them is tested at selection.
    weight = torch.empty((len(head), RANK))
    offset = torch.empty(len(head))
    for start in range(0, len(head), 4096):
        section = slice(start, start + 4096)
        weight[section], offset[section] = draft.fold(head[section], projection, bias)
    return weight, offset


def replay(main, mtp, taps, out):
    oracle, tensor, touched = checkpoint(mtp)
    head = main.get_tensor('model.llm.unembed.weight').float()
    embedding = main.get_tensor('model.llm.embed.weight')
    embed_norm = main.get_tensor('model.llm.embed_norm.weight').float()
    require(head.shape == embedding.shape == (201024, WIDTH), 'wrong shared geometry')
    alpha = bf(tensor('fuse_weight').softmax(-1))
    folded_once = None

    def fold_once(head, projection, bias):
        nonlocal folded_once
        if folded_once is None:
            folded_once = folded(head, projection, bias)
            for name, value in zip(('folded', 'bias'), folded_once, strict=True):
                with (out / f'{name}.bf16').open('xb') as f:
                    value[:VALID].bfloat16().view(torch.uint16).numpy().tofile(f)
        return folded_once

    oracle.fold = fold_once
    runs = {}
    for case, n in CASES.items():
        tape = {}
        features = taps[:n]
        scores = target.head(features[-1, -1], head, VALID)
        anchor = int(scores.argmax())
        first = bf(rms(embedding[anchor].float(), embed_norm))
        x = torch.cat((first[None], tensor('mask_embed').expand(7, -1)))
        record(tape, 'draft', block=x, alpha=alpha)

        def mix(index, rows):
            result = torch.zeros_like(rows[:, 0])
            for col in range(4):
                result += rows[:, col] * alpha[index, col]
            owner = f'layers.{index}' if index < 3 else 'markov_head'
            return bf(rms(result, tensor(owner + '.dflare_norm.weight')))

        for i in range(3):
            path = f'draft/layer{i}'
            x = oracle.decoder(x, mix(i, features), i, tape, path)
            # Inputs to the CPU context projection are not retained in the
            # native cache. Its actual K,V (including local eviction) are.
            with (out / f'{case}-layer{i}-context.npy').open('xb') as f:
                np.save(f, tape.pop(path + '/context'), allow_pickle=False)
        hidden = bf(rms(x, tensor('norm.weight')))[1:]
        feature = mix(3, features[-1:])
        record(tape, 'draft', hidden=hidden, markov_feature=feature)
        proposals = oracle.markov(hidden, feature, head, anchor, VALID, tape, 'draft/markov')
        require(touched == set(mtp.keys()) and len(touched) == 54, 'unconsumed H tensors')
        for key in ('folded', 'bias'):
            tape.pop('draft/markov/' + key)  # compared as full raw BF16 arrays
        base = tape.pop('draft/markov/base')
        for i in range(7):
            path = f'draft/markov/step{i}'
            tape[path + '/base'] = base[i, :VALID]
            tape[path + '/correction'] = tape[path + '/correction'][:VALID]
        require(all(np.isfinite(a).all() for a in tape.values()), 'nonfinite H reference')
        with (out / f'{case}.npz').open('xb') as f:
            np.savez(f, **tape, target_logits=scores.numpy())
        runs[case] = dict(committed=n, anchor=anchor, tokens=proposals, sensitivity=calibration(tape))
    return runs


def reference(capture, out, source):
    inputs = {}
    for name in (MAIN, DRAFT, 'tiktoken/tokenizer.model', 'tokenizer.json'):
        path = source / name
        require(path.stat().st_size == H['files'][name]['size'], 'wrong size: ' + name)
        inputs[name] = sha(path)
        require(inputs[name] == source_hash(name), 'wrong H source: ' + name)
    tokenizer = Tokenizer.from_file(str(source / 'tokenizer.json'))
    tokens = tokenizer.encode(''.join(f'Note {i}: cedar.\n' for i in range(300)), add_special_tokens=False).ids
    path = capture / 'target-taps.f32'
    inputs[path.name] = sha(path)
    taps = np.fromfile(path, '<f4').reshape(CASES['long'], 4, WIDTH)
    require(np.isfinite(taps).all() and not (taps.view(np.uint32) & 0xffff).any(), 'invalid target taps')
    with safe_open(source / MAIN, framework='pt') as main, safe_open(source / DRAFT, framework='pt') as mtp:
        runs = replay(main, mtp, torch.from_numpy(taps), out)
    info = dict(schema='hf2q.adr070.d1.control.v1', source=H['revision'], mode=common.MODE,
                inputs=inputs, tokens=tokens[:CASES['long']], cases=runs,
                artifacts={p.name: sha(p) for p in sorted(out.iterdir())})
    write(out / 'reference.json', info)
    return info, taps


def events(capture, descriptor, info, origin):
    lines = [json.loads(line) for line in (capture / 'events.jsonl').read_text().splitlines()]
    require([v['stage'] for v in lines] == ['placed', *CASES, 'released'], 'incomplete native run')
    first, last = lines[0], lines[-1]
    manifest = first['manifest']
    doc = json.loads(descriptor.read_bytes())
    require(doc['generation'] == manifest['generation'] and manifest['profile'] == PROFILE, 'wrong generation')
    require(str(uuid.UUID(doc['generation'])) == doc['generation'], 'invalid generation')
    if doc['kind'] == 'hf2q.split-gguf.publication':
        name = descriptor.name.encode()
        key = hashlib.sha256(b'hf2q\0split-gguf-publication\0v1\0' + len(name).to_bytes(8, 'little') + name)
        member = doc['manifest']
        require(Path(member['name']).name == member['name'], 'unsafe manifest name')
        path = descriptor.parent / '.hf2q-split-generations' / key.hexdigest() / doc['generation'] / member['name']
        require(sha(path) == member['sha256'], 'manifest digest')
        doc = json.loads(path.read_bytes())
    require(doc == manifest and doc['kind'] == 'hf2q.split-gguf.manifest', 'foreign manifest')
    identity = text_identity(doc['text']['shards'])
    companion, = [v for v in doc['companions'] if v['role'] == 'dspark-drafter']
    require(identity == doc['text']['identity_sha256'] == companion['target_identity_sha256'], 'wrong pairing')
    binding = dict(identity='', target=identity, companion=companion['file']['sha256'], source=H['revision'],
                   tokenizer=info['inputs']['tiktoken/tokenizer.model'], profile=PROFILE,
                   head='shared-bf16/target-f32/draft-bf16-after-correction-cap30',
                   arithmetic=common.MODE, draft_mode=MODE,
                   taps=list(target.TAPS), input_physical_pass_slot=[list(target.PLAN[t]) for t in target.TAPS[:3]])
    binding['identity'] = hashlib.sha256(json.dumps(binding, separators=(',', ':')).encode()).hexdigest()
    require(first['binding'] == binding and first['tokens'] == info['tokens'], 'wrong DSpark binding or prompt')
    for event in lines[1:-1]:
        prefix = bytes.fromhex(event['target_prefix'])
        require(len(prefix) == 32 and hashlib.sha256(binding['identity'].encode() + prefix).hexdigest()
                == event['prefix'], 'unbound DSpark cache key')
    require(lines[1]['prefix'] != lines[2]['prefix'], 'repeated prefix key')
    plan = first['admission']['plan']
    require(plan['bundled'] and plan['slots'] == 2 and plan['capacity'] == 1035 and last['ledger'] == 0,
            'missing cohort ownership or cleanup')
    require(set(last['refusals']) == {'missing', 'duplicate', 'slot_for_logical', 'logical_for_slot', 'revision',
                                     'tokenizer', 'profile', 'head', 'vocabulary', 'empty',
                                     'invalid_span', 'padded_anchor', 'overrun',
                                     'partial_block'} and all(last['refusals'].values()), 'missing negative cases')
    for name in ('deepseek41_projection_control', 'deepseek41_projection_bf16'):
        actual = last['pipelines'][name]['origin']
        require(actual in ('runtime_source', 'precompiled_metallib') and (origin is None or actual == origin),
                'wrong compilation origin: ' + name)
    return {line['stage']: line for line in lines}


def check_fold(out, capture, name, count):
    ref, got = (np.fromfile(root / f'{name}.bf16', '<u2') for root in (out, capture))
    require(ref.size == got.size == count, f'{name}: wrong extent')
    diff = ref != got
    result = dict(path=name, elements=count, changed=int(diff.sum()), bitwise=not diff.any())
    if diff.any():
        i = int(diff.argmax())
        result.update(first_index=i, expected=int(ref[i]), candidate=int(got[i]))
    return result


def measure(case, path, ref, got, limits):
    field = path.split('/')[-1]
    kind = ('integer' if ref.dtype.kind in 'iu' else 'F32' if field in
            {'pre_norm', 'output', 'raw', 'context', 'target_logits'} else 'BF16')
    row = dict(case=case, path=path, shape=list(ref.shape), category=kind, field=field)
    graph.measure(row, ref, got, {}, limits)
    return row


def compare_case(case, capture, out, info, taps, event, limits):
    n = CASES[case]
    prefix = f'target{n - 1}'
    rows = []
    with np.load(out / f'{case}.npz', allow_pickle=False) as archive:
        control = {name: archive[name] for name in archive.files}
    with safe_open(capture / f'{case}-target.safetensors', framework='np') as source:
        common.compare(taps[n - 1], source.get_tensor(prefix + '/captures').reshape(4, WIDTH), prefix)
        for j, logical in enumerate(target.TAPS[:3]):
            physical, cycle, slot = target.PLAN[logical]
            key = f'{prefix}/visit{logical:02}.p{physical}.pass{cycle}.slot{slot}/live'
            common.compare(taps[n - 1, j], source.get_tensor(key), key)
        target_scores = source.get_tensor(prefix + '/logits')
        require(target_scores.shape == (VALID,) and int(target_scores.argmax()) == event['anchor'] and
                source.get_tensor(prefix + '/greedy').tolist() == [event['anchor']], 'wrong target anchor')
        rows.append(measure(case, 'target_logits', control.pop('target_logits'), target_scores, limits))
    with safe_open(capture / f'{case}.safetensors', framework='np') as trace:
        require(set(trace.keys()) == set(control), f'{case}: inventory {set(trace.keys()) ^ set(control)}')
        for path, ref in control.items():
            got = trace.get_tensor(path)
            require(got.shape == (ref.size,) and got.dtype == ref.dtype, f'{path}: wrong shape/type')
            rows.append(measure(case, path, ref, got.reshape(ref.shape), limits))
        for i in range(7):
            path = f'draft/markov/step{i}'
            top = int(trace.get_tensor(path + '/logits').argmax())
            require(trace.get_tensor(path + '/proposal').tolist() == [top] and event['tokens'][i] == top,
                    path + ': proposals inconsistent with scores')
    wanted = info['cases'][case]
    decisions = all(event[k] == wanted[k] for k in ('committed', 'anchor', 'tokens'))
    summary = graph.summarize(rows)
    summary['decisions_equal'] = decisions
    summary['passed'] &= decisions
    return dict(summary=summary, sites=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--c2', required=True, type=Path)
    parser.add_argument('--origin', choices=('runtime_source', 'precompiled_metallib'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True)
    report = dict(schema='hf2q.adr070.d1.report.v1', arithmetic=common.MODE, source_numeric=False,
                  b3_qualified=False, seal=graph.SEAL, passed=False, cases={})
    try:
        policy = graph.adr070_gates.load(graph.SEAL)
        limits = report['limits'] = {k: policy['numeric'][k] for k in ('same', 'alternate')}
        info, taps = reference(args.capture, out, args.source)
        report['reference_sha256'] = sha(out / 'reference.json')
        report['c2_sha256'] = sha(args.c2)
        run = events(args.capture, args.c2, info, args.origin)
        report['binding'] = run['placed']['binding']
        report['raw_sha256'] = {p.name: sha(p) for p in sorted(args.capture.iterdir()) if p.is_file()}
        require(report['raw_sha256']['target-taps.f32'] == info['inputs']['target-taps.f32'], 'changed taps')
        report['fold'] = [check_fold(out, args.capture, 'folded', VALID * RANK),
                          check_fold(out, args.capture, 'bias', VALID)]
        for case in CASES:
            report['cases'][case] = compare_case(case, args.capture, out, info, taps, run[case], limits)
        report['passed'] = all(row['bitwise'] for row in report['fold']) and all(
            run['summary']['passed'] for run in report['cases'].values())
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, IndexError, SafetensorError) as error:
        report['error'] = str(error)
        raise
    finally:
        write(out / 'report.json', report)
    print(json.dumps({case: v['summary'] for case, v in report['cases'].items()}, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
