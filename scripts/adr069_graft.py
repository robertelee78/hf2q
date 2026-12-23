#!/usr/bin/env python3
"""ADR-069 F2 only. Reserve the host for each of train and evaluate. No fetch or serving.

Use the original E1 environment for freeze, B2 CPU environment for train and evaluate.
Use a NEW evidence directory outside the checkout. Retain each printed SHA independently
before proceeding; never recover the expected digest from an untrusted artifact directory.

  python3 scripts/adr069_graft.py freeze --target "$B1" --out "$OUT"
  python3 scripts/adr069_graft.py train --target "$B1" --source "$SOURCE" --out "$OUT" --plan "$PLAN"
  python3 scripts/adr069_graft.py evaluate --target "$B1" --source "$SOURCE" --out "$OUT" --plan "$PLAN" --training "$TRAIN"
  python3 scripts/adr069_graft.py review --out "$OUT" --plan "$PLAN" --training "$TRAIN" --evaluation "$EVAL"

Before evaluation also run the independent F3s reader on the verified C2 descriptor:
  HF2Q_UNSAFE_EXPERIMENTS=1 HF2Q_QWEN4_GRAFT_C2="$C2" HF2Q_QWEN4_GRAFT_BANK="$OUT/bank.gguf" \\
    HF2Q_QWEN4_GRAFT_SHA256="$BANK" cargo test --locked --release --bin hf2q qwen4exp::reserved::bind_trained -- --ignored --nocapture
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import time

from graft_probe import qwen4_bank as bank, qwen4_panel as panel
from graft_probe.qwen4_bank import ROOT, require, sha


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def save(path, data):
    with path.open('xb') as f:
        f.write(data)
    print(path.name, sha(data), flush=True)


def sealed(path, digest):
    data = bank.read(path, 4 << 20, digest)
    result = json.loads(data)
    require(canonical(result) == data, 'noncanonical evidence')
    return result


def contract():
    paths = ['scripts/adr069_graft.py', 'scripts/generate_qwen4_encoding.py',
             'scripts/adr069_oracle/controls.py', 'scripts/adr069_oracle/reference.py',
             'scripts/graft_probe/qwen4_bank.py', 'scripts/graft_probe/qwen4_panel.py',
             'scripts/graft_probe/qwen4_teacher.py', 'scripts/test_adr069_graft.py',
             'src/inference/models/qwen4exp/reserved.rs']
    return dict(schema='hf2q.adr069.f2.v1', source=bank.SOURCE, revision=bank.REV,
                oracle=bank.REVIEW, positions=bank.POSITIONS, c2=bank.C2, mode=bank.MODE,
                gates=bank.GATES, freeze_merge=bank.FREEZE_MERGE, rubric=panel.RUBRIC,
                donor=panel.DONOR, eos=list(panel.EOS), output_limit=panel.LIMIT, batch=panel.BATCH,
                training='Layerwise Adam on BF16 attention, 32 steps at 0.025; seed 691038. '
                         'Last 6 teacher rows MSE + 0.25 prior student MSE, clip 1, 8 CPU threads.',
                code={name: sha((ROOT / name).read_bytes()) for name in paths})


def freeze(args):
    rows = panel.panels(args.target)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    plan = dict(contract=contract(), commit=commit, utc=now(), rows=rows,
                encoding={name: version(name) for name in ('transformers', 'tokenizers', 'tiktoken')})
    args.out.mkdir()
    save(args.out / 'plan.json', canonical(plan))


def runtime(target):
    return dict(host=platform.platform(), machine=platform.machine(), python=sys.version,
                libraries={name: version(name) for name in ('torch', 'safetensors', 'numpy')},
                threads=target.ref.torch.get_num_threads(), device='cpu', oracle=target.origins,
                shards=target.parts)


def verify_trace(payload, trace):
    # Independently recover the optimizer's [side,head,row,dim] BF16 from
    # F3s widened little-endian F32. Preserve even the sign of zero.
    for ordinal, (layer, step) in enumerate(zip(bank.LAYERS, trace, strict=True)):
        require(step['layer'] == layer and len(step['loss']) == 33 and
                all(type(v) is float and math.isfinite(v) and v >= 0 for v in step['loss']) and
                all(re.fullmatch('[0-9a-f]{64}', step[k]) for k in ('teacher', 'student_query', 'initial')),
                'missing training trace')
        h = hashlib.sha256()
        for side in range(2):
            for head in range(2):
                for row in range(bank.ROWS):
                    begin = (ordinal * 2 + side) * bank.PLANE + (row * 2 + head) * 1024
                    words = payload[begin:begin+1024].cast('H')
                    h.update(words[1::2].tobytes())
        require(h.hexdigest() == step['final'] != step['initial'], 'wrong learned plane')


def bind_training(args, plan, source):
    training = sealed(args.out / 'train.json', args.training)
    require(training['plan'] == args.plan and plan['utc'] < training['started'] < training['finished'],
            'wrong training run or chronology')
    provenance = training['runtime']
    require(provenance['shards'] == {k: v['sha256'] for k, v in source['files'].items()
                                     if k.endswith('.safetensors')}, 'incomplete B1 evidence')
    data = bank.read(args.out / 'bank.gguf', bank.PAYLOAD + 32768, training['bank'])
    payload = bank.validate(data, training['bank'])
    require(training['content'] == sha(payload), 'wrong trained content')
    verify_trace(payload, training['trace'])
    return training, payload


def produce(args, plan):
    from graft_probe.qwen4_teacher import Target
    root = args.out
    started = now()
    save(root / 'train-start.json', canonical(dict(utc=started, plan=args.plan)))
    target = Target(args.source, args.target)
    learned, trace = target.train([r for r in plan['rows'] if r['group'] == 'train'])
    data = bank.export(learned)
    save(root / 'bank.gguf', data)
    save(root / 'train.json', canonical(dict(plan=args.plan, started=started, finished=now(),
         bank=sha(data), content=sha(memoryview(data)[-bank.PAYLOAD:]), trace=trace,
         runtime=runtime(target), maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


def evaluate(args, plan, training, payload):
    from graft_probe.qwen4_teacher import Target
    from safetensors.torch import save as serialize
    root = args.out
    started = now()
    require(training['finished'] < started, 'bad evaluation chronology')
    digest = hashlib.sha256()
    with (root / 'pairs.jsonl').open('xb') as stream:
        target = Target(args.source, args.target)
        require(runtime(target) == training['runtime'], 'evaluation stack changed')
        learned = bank.reload(payload)
        for index, (arm, rows) in enumerate(panel.schedule(plan['rows'])):
            before = time.monotonic()
            records, mass, tape = target.generate([r['ids'] for r in rows], learned if arm == 'bank' else None,
                                                  panel.LIMIT, panel.EOS)
            elapsed = time.monotonic() - before
            raw = serialize(tape)
            save(root / f'logits-{index:02}.safetensors', raw)
            batch = dict(arm=arm, ids=[r['id'] for r in rows], records=records, mass=mass,
                         logits_sha256=sha(raw), elapsed_s=elapsed, utc=now())
            data = canonical(batch)
            digest.update(data)
            stream.write(data)
            stream.flush()
            print(batch['utc'], arm, batch['ids'], flush=True)
            del raw, tape
    save(root / 'evaluation.json', canonical(dict(plan=args.plan, training=args.training,
         bank=training['bank'], started=started, finished=now(), pairs=digest.hexdigest(),
         maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


def verify_logits(root, index, item):
    from safetensors.torch import load
    import torch
    records = item['records']
    size = panel.BATCH * panel.LIMIT * 248320 * 2 + 4096
    data = bank.read(root / f'logits-{index:02}.safetensors', size, item['logits_sha256'])
    tape = load(data)
    require(set(tape) == {f'step.{i}' for i in range(len(item['mass']))}, 'incomplete logits tape')
    for step in range(len(tape)):
        values = tape[f'step.{step}']
        require(values.shape == (len(records), 248320) and values.dtype == torch.bfloat16
                and values.isfinite().all().item(), 'invalid BF16 logits')
        for row, actual, record in zip(values, values.argmax(-1).tolist(), records, strict=True):
            # A batched decode continues until its longest member terminates.
            # Only the active prefix of each lane is a generation decision.
            if step < len(record['output']):
                require(record['logits'][step] == sha(row.view(torch.uint8).numpy())
                        and actual == record['output'][step], 'wrong row or greedy decision')


def review(args, plan, training):
    evaluation = sealed(args.out / 'evaluation.json', args.evaluation)
    require(evaluation['plan'] == args.plan and evaluation['training'] == args.training and
            evaluation['bank'] == training['bank'] and training['finished'] < evaluation['started'] <
            evaluation['finished'], 'unbound evaluation')
    data = bank.read(args.out / 'pairs.jsonl', 4 << 20, evaluation['pairs'])
    observations = []
    last = evaluation['started']
    for line in data.splitlines(keepends=True):
        item = json.loads(line)
        require(canonical(item) == line and last < item['utc'] < evaluation['finished'] and item['elapsed_s'] > 0,
                'bad batch receipt')
        last = item['utc']
        observations.append(item)
    report = panel.score(plan['rows'], observations)
    for index, batch in enumerate(observations):
        verify_logits(args.out, index, batch)
    report.update(plan=args.plan, training=args.training, evaluation=args.evaluation,
                  bank=training['bank'], content=training['content'], utc=now(), contract=plan['contract'])
    save(args.out / 'report.json', canonical(report))
    for name in ('mechanics', 'capability', 'efficacy', 'outcome', 'scope'):
        print(name, report[name])
    return 0 if report['outcome'] == 'artifact_floor_met' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'train', 'evaluate', 'review'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--out', type=Path, required=True)
        if name != 'review':
            cmd.add_argument('--target', type=Path, required=True)
        if name != 'freeze':
            cmd.add_argument('--plan', required=True)
        if name in ('train', 'evaluate'):
            cmd.add_argument('--source', type=Path, required=True)
        if name in ('evaluate', 'review'):
            cmd.add_argument('--training', required=True)
        if name == 'review':
            cmd.add_argument('--evaluation', required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    for path in (ROOT, getattr(args, 'target', None), getattr(args, 'source', None)):
        if path is not None:
            require(not args.out.is_relative_to(path.resolve()), 'evidence must be outside source and checkout')
    source = bank.locks()
    if args.command == 'freeze':
        return freeze(args)
    plan = sealed(args.out / 'plan.json', args.plan)
    require(plan['contract'] == contract(), 'changed code, policy or rubric after freeze')
    panel.validate_panel(plan['rows'])
    if args.command == 'train':
        return produce(args, plan)
    training, payload = bind_training(args, plan, source)
    if args.command == 'evaluate':
        return evaluate(args, plan, training, payload)
    return review(args, plan, training)


if __name__ == '__main__':
    sys.exit(main())
