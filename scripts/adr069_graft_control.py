"""Post-hoc donor control for an unchanged ADR-069 F2 experiment.

Keep the original report and all its inputs read-only. Use a fresh external
output directory. Pin each printed hash before proceeding (render uses E1,
capture and compare use B2). Reserve the host for capture, never for compare.

  common=(--base "$ORIGINAL" --report "$REPORT_SHA" --out "$NEW")
  python3 scripts/adr069_graft_control.py render "${common[@]}" --target "$B1"
  python3 scripts/adr069_graft_control.py capture "${common[@]}" --target "$B1" --source "$SOURCE" --prompts "$INPUT_SHA"
  python3 scripts/adr069_graft_control.py compare "${common[@]}" --prompts "$INPUT_SHA" --capture "$CAPTURE_SHA"
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import adr069_graft as experiment
from adr069_graft import bank, canonical, now, panel, require, save, sealed, sha


def groups(rows):
    return [batch for batch in panel.batches(rows) if batch[0]['group'] == 'comparison']


def render(args, plan):
    from generate_qwen4_encoding import reference
    require(all(version(k) == v for k, v in plan['encoding'].items()), 'different E1 runtime')
    require(panel.panels(args.target) == plan['rows'], 'original panel did not reproduce')
    module, tokenizer = reference(args.target)
    encoder = module.Qwen4ChatEncoder(tokenizer)
    prompts = []
    for batch in groups(plan['rows']):
        items = []
        for row in batch:
            segments = encoder.encode(messages=[{'role': 'system', 'content': panel.DONOR},
                                                {'role': 'user', 'content': row['prompt']}],
                                      enable_thinking=False, add_generation_prompt=True)
            ids = encoder.to_tokens(segments)
            require(ids != row['ids'] and ids[-2:] == row['ids'][-2:], 'missing native intervention')
            items.append(dict(id=row['id'], ids=ids))
        prompts.append(items)
    args.out.mkdir()
    save(args.out / 'prompts.json', canonical(dict(report=args.report, donor=panel.DONOR,
         script=sha(Path(__file__).read_bytes()), batches=prompts, utc=now())))


def capture(args, prompts, training):
    from graft_probe.qwen4_teacher import Target
    from safetensors.torch import save as serialize
    started = now()
    require(prompts['utc'] < started, 'capture predates rendering')
    target = Target(args.source, args.target)
    require(experiment.runtime(target) == training['runtime'], 'changed B2 target')
    batches = []
    for i, batch in enumerate(prompts['batches']):
        records, mass, tape = target.generate([row['ids'] for row in batch], None, panel.LIMIT, panel.EOS)
        raw = serialize(tape)
        save(args.out / f'logits-{i:02}.safetensors', raw)
        batches.append(dict(ids=[row['id'] for row in batch], records=records, mass=mass,
                            logits_sha256=sha(raw)))
        del tape, raw
    save(args.out / 'capture.json', canonical(dict(prompts=args.prompts, started=started,
                                                  batches=batches, finished=now())))


def decisions(directory, index, batch, rows):
    from safetensors import safe_open
    require(batch['ids'] == [row['id'] for row in rows], 'wrong order')
    experiment.verify_logits(directory, index, batch)
    with safe_open(directory / f'logits-{index:02}.safetensors', framework='pt', device='cpu') as tape:
        logits = tape.get_tensor('step.0')
        for vector, row, entry in zip(logits, rows, batch['records'], strict=True):
            output = entry['output']
            require(0 < len(output) <= panel.LIMIT and not any(t in panel.EOS for t in output[:-1])
                    and (output[-1] in panel.EOS or len(output) == panel.LIMIT)
                    and len(output) == len(entry['logits']) <= len(batch['mass']), 'invalid trajectory')
            correct, upper, ended = panel.blind(row['answer'], row['alternate'], output, True)
            a, = row['answer']
            b, = row['alternate']
            yield dict(output=output, correct=correct, uppercase=upper, terminated=ended,
                       margin=float(vector[a]) - float(vector[b]))


def compare(args, report, plan, prompts):
    capture = sealed(args.out / 'capture.json', args.capture)
    require(capture['prompts'] == args.prompts and prompts['utc'] < capture['started'] < capture['finished'],
            'unbound donor run')
    evaluation = sealed(args.base / 'evaluation.json', report['evaluation'])
    require(evaluation['plan'] == report['plan'] and evaluation['training'] == report['training'] and
            evaluation['bank'] == report['bank'], 'foreign evaluation')
    raw = bank.read(args.base / 'pairs.jsonl', 4 << 20, evaluation['pairs'])
    observations = [json.loads(line) for line in raw.splitlines()]
    scores = panel.score(plan['rows'], observations)
    require(all(report[k] == v for k, v in scores.items()), 'changed original verdict')
    pairs = {}
    for i, ((arm, rows), batch) in enumerate(zip(panel.schedule(plan['rows']), observations, strict=True)):
        if rows[0]['group'] != 'comparison' or arm == 'fresh_disable':
            continue
        for row, result in zip(rows, decisions(args.base, i, batch, rows), strict=True):
            pairs.setdefault(row['id'], {})[arm] = result
    for i, (rows, batch) in enumerate(zip(groups(plan['rows']), capture['batches'], strict=True)):
        require(not any(batch['mass']), 'bank active during donor control')
        for row, result in zip(rows, decisions(args.out, i, batch, rows), strict=True):
            pairs[row['id']]['donor'] = result
    require(len(pairs) == 100, 'missing comparisons')
    raw = b''.join(canonical(dict(id=i, **values)) for i, values in sorted(pairs.items()))
    save(args.out / 'comparisons.jsonl', raw)
    totals = {arm: {field: sum(p[arm][field] for p in pairs.values())
                    for field in ('correct', 'terminated', 'uppercase')}
              for arm in ('disabled', 'bank', 'donor')}
    receipt = dict(schema='hf2q.adr069.f2.donor.v1', revision=bank.REV, c2=bank.C2, mode=bank.MODE,
                   positions=bank.POSITIONS, report=args.report, pairs=evaluation['pairs'],
                   prompts=args.prompts, capture=args.capture, comparisons=sha(raw),
                   held_out=len(pairs), totals=totals, post_hoc=True,
                   **{k: report[k] for k in ('plan', 'training', 'bank', 'content', 'evaluation',
                                              'mechanics', 'capability', 'efficacy', 'promotion')})
    save(args.out / 'receipt.json', (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)+'\n').encode())
    print(json.dumps(totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('render', 'capture', 'compare'):
        cmd = sub.add_parser(mode)
        cmd.add_argument('--base', type=Path, required=True)
        cmd.add_argument('--report', required=True)
        cmd.add_argument('--out', type=Path, required=True)
        if mode != 'compare':
            cmd.add_argument('--target', type=Path, required=True)
        if mode != 'render':
            cmd.add_argument('--prompts', required=True)
        if mode == 'capture':
            cmd.add_argument('--source', type=Path, required=True)
        if mode == 'compare':
            cmd.add_argument('--capture', required=True)
    args = parser.parse_args()
    for directory in (args.base, bank.ROOT, getattr(args, 'target', None), getattr(args, 'source', None)):
        if directory:
            require(not args.out.resolve().is_relative_to(directory.resolve()), 'use an external directory')
    report = sealed(args.base / 'report.json', args.report)
    plan = sealed(args.base / 'plan.json', report['plan'])
    require(plan['contract'] == report['contract'] == experiment.contract(), 'changed frozen experiment')
    panel.validate_panel(plan['rows'])
    base = argparse.Namespace(out=args.base, plan=report['plan'], training=report['training'])
    training, _ = experiment.bind_training(base, plan, bank.locks())
    require(training['bank'] == report['bank'] and training['content'] == report['content'], 'different bank')
    if args.mode == 'render':
        return render(args, plan)
    prompts = sealed(args.out / 'prompts.json', args.prompts)
    require(prompts['report'] == args.report and prompts['donor'] == panel.DONOR and
            prompts['script'] == sha(Path(__file__).read_bytes()) and report['utc'] < prompts['utc'],
            'unbound inputs')
    for batch, rows in zip(prompts['batches'], groups(plan['rows']), strict=True):
        require([p['id'] for p in batch] == [r['id'] for r in rows], 'changed split')
    if args.mode == 'capture':
        return capture(args, prompts, training)
    compare(args, report, plan, prompts)


if __name__ == '__main__':
    main()
