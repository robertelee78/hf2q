#!/usr/bin/env python3
"""C3 paired profile proof: prepare, seal before candidate access, capture, compare.

Use the B2 CPU environment. A probe is diagnostic even with no violations.
For image and video, prepare and seal also use `uv run --offline` with the
same locked, isolated tokenizer dependencies as generate_qwen4_encoding.py.
Report scope is the target head and direct native consumers. An actual agent
run, V0 container, independent free-text readers, MTP-head, serving, long
context, and speed verdicts are deliberately not inferred from these cells.
Raw logits are little-endian [rows, 248320] in their original head dtype.
The CSV joins each logit row to the input that produced it. Next-input NLL
is a diagnostic in nats, not answer quality (IDs include media placeholders).
At the end of each prompt all next-input fields are empty, even inside a block.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from four_agent import adr069_gates as gates

FREEZE = 'ddd0e06c50505553c87cc12b0cb47d511f8211707f7c45222600f094d1bbf613'
VOCAB = 248320
PROFILES = {'qwen4exp-q8_0-ple-q8_0': 'Q8_0', 'qwen4exp-q4_k_m-ple-q8_0': 'Q4_K_M'}
COLORS = ['red', 'green', 'blue', 'yellow']
CANON = gates.ROOT / 'scripts/four_agent/fixtures/canonical-coding-requests.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def load(path):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), 'duplicate key in ' + str(path))
        return result
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def write(path, obj):
    with path.open('x') as dst:
        json.dump(obj, dst, allow_nan=False, separators=(',', ':'))


def requests(panel, probe):
    cases = []

    def add(chat, media=None):
        chat.update(add_generation_prompt=True, enable_thinking=False)
        cases.append(dict(chat=chat, media=media, generate=128 if probe else
                          (4096 if panel == 'coding_tools' else 512)))

    if panel == 'coding_tools':
        canonical = load(CANON)
        for entry in canonical[:1] if probe else canonical:
            add(entry['request'])
        if not probe:
            sys.path.insert(0, str(CANON.parents[1]))
            import coding_instances
            for i in range(24):
                chat = load(CANON)[0]['request']
                chat['messages'][-1]['content'] = coding_instances.select(i).user
                add(chat)
    elif panel in ('image', 'video'):
        order = 'left to right' if panel == 'image' else 'first to last'
        question = f'List the colors {order}, lowercase separated by comma.'
        for i in range(1 if probe else 4):
            pair = [i, (i + 1) % 4]
            for colors in (pair, pair[::-1]):
                content = [{'type': panel}]
                # The Rust E1 producer fits whole rows to exactly 1536 input IDs.
                content.append({'type': 'text', 'text': question})
                add({'messages': [{'role': 'user', 'content': content}]}, colors)
    elif panel == 'retrieval':
        for i in range(3):
            content = [f'The only amber key is K{690000+i}.\n', 'Return only the amber key.']
            add({'messages': [{'role': 'user', 'content': content}]})
    else:
        raise ValueError('unknown panel')
    return dict(panel=panel, cases=cases, window=128)


def rust(binary, root, name, **kwargs):
    env = {**os.environ, 'HF2Q_C3_ROOT': str(root), **{'HF2Q_C3_' + k: str(v) for k, v in kwargs.items()}}
    require(env.get('HF2Q_UNSAFE_EXPERIMENTS') == '1', 'explicit experimental acknowledgment required')
    subprocess.run([binary.resolve(), f'forward::proof::profiles::{name}', '--ignored', '--nocapture',
                    '--test-threads=1'], check=True, env=env)


def panel(root):
    plan = load(root / 'panel.json')
    req = load(root / 'requests.json')
    require(plan['schema'] == 'hf2q.qwen4.c3.panel.v1' and plan['head'] == 'target'
            and plan['requests'] == digest(root / 'requests.json') and req['panel'] == plan['panel']
            and plan['cache'] == 'cold-then-contiguous' and plan['mask'] == 'causal-valid-segment0',
            'panel binding mismatch')
    probe = req['cases'][0]['generate'] == 128
    require(req == requests(plan['panel'], probe), 'not the declared C3 workload')
    n = 0
    for i, (case, expected) in enumerate(zip(plan['cases'], req['cases'], strict=True)):
        ids = case['ids']
        require(ids and all(type(x) is int and 0 <= x < VOCAB for x in ids)
                and len(ids) == len(case['positions']) and case['generate'] == expected['generate']
                and case['windows'] == [len(ids[j:j+128]) for j in range(0, len(ids), 128)], 'bad row schedule')
        require(bool(case['media']) == bool(expected['media']), 'missing or unexpected media')
        if expected['generate'] == 512:
            require(len(ids) == 1536 and case['padded_messages'], 'wrong 2048-position span')
            content = case['padded_messages'][0]['content']
            first, question = expected['chat']['messages'][0]['content']
            require(content[-1] == question and content.count(first) == 1, 'wrong question or key')
            middle = content[:-1]
            offset = middle.index(first)
            middle.pop(offset)
            while middle and middle[-1] == ' ':
                middle.pop()
            depth = (5, 50, 95)[i] if plan['panel'] == 'retrieval' else 0
            require(offset == depth * len(middle) // 100 and middle
                    and all(x == f'row {j}: basalt\n' for j, x in enumerate(middle)), 'wrong padding')
        else:
            require(case['padded_messages'] is None, 'unexpected filler')
        if case['media']:
            require(case['media']['patches'] == digest(root / f'{i}.patches'), 'changed media')
        n += len(ids)
    return plan, n, probe


def media_ids(root, hf, plan):
    if plan['panel'] not in ('image', 'video'):
        return None
    require(hf is not None, 'supply --hf to check the original media expansion')
    script = Path(__file__).with_name('adr069_media_ids.py')
    raw = subprocess.check_output(['uv', 'run', '--offline', script, hf, root], timeout=90)
    record = json.loads(raw)
    require(record['panel_sha256'] == digest(root / 'panel.json')
            and record['cases'] == len(plan['cases']), 'changed media panel')
    return dict(record, driver=digest(script))


def logits(path, count, expected):
    dtype = np.dtype('<u2' if path.suffix == '.bf16' else '<f4')
    require(path.stat().st_size == count * VOCAB * dtype.itemsize and digest(path) == expected,
            'wrong logits: ' + str(path))
    return np.memmap(path, dtype=dtype, mode='r', shape=(count, VOCAB))


def widen(block):
    # NumPy has no built-in BF16. Restore the exact high half, including -0.
    if block.dtype == np.dtype('<u2'):
        return np.left_shift(block, 16, dtype=np.uint32).view(np.float32)
    return block


def metrics(a, b, panel_sha, rows, cases):
    """All valid rows, full vocabulary, temperature 1, F64 accumulations."""
    require(a.shape == b.shape and a.ndim == 2 and a.size and a.shape[1] >= 2, 'shape mismatch')
    require(all(c['ids'] for c in cases) and sum(len(c['ids']) for c in cases) == len(a),
            'unmatched case boundaries')
    locations = ((case, pos, c['ids']) for case, c in enumerate(cases) for pos in range(len(c['ids'])))
    sums = np.zeros(2)
    peaks = np.zeros(2)
    changes, total, worst = 0, 0., 0.
    with rows.open('x') as out:
        out.write('row,reference,test,margin,entropy,kl,case,position,input_id,next_input_id,'
                  'reference_nll,test_nll,reference_squared_norm,error_squared_norm,reference_peak,max_abs\n')
        for start in range(0, len(a), 8):
            x = np.asarray(widen(a[start:start+8]), dtype=np.float64)
            y = np.asarray(widen(b[start:start+8]), dtype=np.float64)
            require(np.isfinite(x).all() and np.isfinite(y).all(), 'nonfinite logits')
            norms, maxima = [], []
            for i, v in enumerate((x, y - x)):
                square = v * v
                sums[i] += square.sum()
                norms.append(square.sum(axis=1))
                del square
                maxima.append(np.abs(v).max(axis=1))
                peaks[i] = max(peaks[i], maxima[i].max())
            del v

            def logp(z):
                shifted = z - z.max(1, keepdims=True)
                return shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
            lx, ly = logp(x), logp(y)
            p = np.exp(lx)
            # Sum generalized KL with cancellation-safe small differences.
            delta = ly - lx
            close = np.abs(delta) < .5
            terms = np.exp(ly) - p - p * delta
            terms[close] = p[close] * (np.expm1(delta[close]) - delta[close])
            kl = terms.sum(1)
            entropy = -(p*lx).sum(1)
            top = np.partition(x, -2, axis=1)[:, -2:]
            margin = top[:, 1] - top[:, 0]
            ref, test = x.argmax(1), y.argmax(1)
            require(np.isfinite(kl).all() and (kl >= 0).all(), 'invalid KL')
            changes += int((ref != test).sum())
            total += float(kl.sum())
            worst = max(worst, float(kl.max()))
            for i in range(len(x)):
                case, pos, ids = next(locations)
                token = ids[pos]
                require(type(token) is int and 0 <= token < a.shape[1], 'invalid input ID')
                label = nll_x = nll_y = ''
                if pos + 1 < len(ids):
                    label = ids[pos + 1]
                    require(type(label) is int and 0 <= label < a.shape[1], 'invalid next input ID')
                    nll_x, nll_y = -lx[i, label], -ly[i, label]
                out.write(f'{start+i},{ref[i]},{test[i]},{margin[i]},{entropy[i]},{kl[i]},'
                          f'{case},{pos},{token},{label},{nll_x},{nll_y},'
                          f'{norms[0][i]},{norms[1][i]},{maxima[0][i]},{maxima[1][i]}\n')
    def ratio(values):
        require(values[0] or not values[1], 'zero reference with nonzero error')
        return float(values[1]/values[0]) if values[0] else 0.
    return dict(panel_sha256=panel_sha, rows=len(a), relative_l2=ratio(sums)**.5,
                relative_peak=ratio(peaks), top1_changes=changes, mean_kl=total/len(a), max_kl=worst,
                row_evidence_sha256=digest(rows))


def utc():
    return datetime.now(timezone.utc).isoformat()


def seal(args, policy):
    root = args.root
    plan, count, probe = panel(root)
    sha = digest(root / 'panel.json')
    merge = os.environ.get('HF2Q_C3_B3_MERGE', '')
    require(probe or (len(merge) == 40 and len(bytes.fromhex(merge)) == 20 and int(merge, 16)),
            'retain the independently accepted HF2Q_C3_B3_MERGE SHA')
    value = dict(schema='hf2q.qwen4.c3.seal.v1', freeze=FREEZE, panel_sha256=sha, rows=count,
                 panel=plan['panel'], probe=probe, mode='target-bf16-f32-recurrent', merge=merge)
    if plan['panel'] in ('image', 'video'):
        value['media_ids'] = media_ids(root, args.hf, plan)
    if not probe:
        from adr069_oracle.profiles import capture
        require(count >= policy['real_panel']['min_rows'], 'insufficient full panel')
        require(args.sources and args.hf, 'supply --sources and --hf for T CPU controls')
        record = capture(args.hf, args.sources, root, plan)
        f32, bf16 = [logits(root / ('logits.' + mode), count, record['hashes'][mode][0])
                     for mode in ('f32', 'bf16')]
        control = metrics(f32, bf16, sha, root / 'baseline.csv', plan['cases'])
        value.update(reference=record, control=control)
        violations = gates.numerical(control, policy['real_panel']['caps'])
        if violations:
            write(root / 'withheld.json', dict(**value, violations=violations))
            raise ValueError('reference exceeds B3 ceilings: ' + str(violations))
        value['limits'] = {mode: gates.panel_limits(control, mode, policy)
                           for mode in ('same_mode', *PROFILES.values())}
    value['sealed_utc'] = utc()
    write(root / 'seal.json', value)
    print(digest(root / 'seal.json'))


def binding(args):
    path = args.root / 'seal.json'
    require(digest(path) == args.seal, 'wrong independently retained seal')
    record = load(path)
    plan, count, probe = panel(args.root)
    require(record['schema'] == 'hf2q.qwen4.c3.seal.v1' and record['freeze'] == FREEZE
            and record['panel_sha256'] == digest(args.root / 'panel.json')
            and record['rows'] == count and record['probe'] is probe and record['panel'] == plan['panel'],
            'seal does not describe this panel')
    if plan['panel'] in ('image', 'video'):
        require(record.get('media_ids', {}).get('panel_sha256') == record['panel_sha256'],
                'missing checkpoint expansion proof')
    if not probe:
        require(record['merge'] and record['merge'] == os.environ.get('HF2Q_C3_B3_MERGE')
                and record['reference']['revision'] == 'c93e56b88723044caa5fb44d752795e41f7a0cc8',
                'wrong reference provenance')
    return record, plan


def consumer(panel_name, index, request, actual):
    tokens = actual['tokens']
    if not (tokens and len(tokens) <= request['generate'] and tokens[-1] in (248044, 248046)
            and all(type(n) is int and 0 <= n < VOCAB and n not in (248044, 248046) for n in tokens[:-1])
            and actual['valid_utf8'] is True and actual['assistant']):
        return 'invalid or incomplete generation'
    assistant = actual['assistant']
    text = (assistant['content'] or '').strip()
    calls = assistant['tool_calls']
    if assistant['reasoning_content'] or '<|' in text or '\ufffd' in text:
        return 'leaked controls'
    if panel_name == 'coding_tools':
        if index == 6:
            return 'reader review required' if text and not calls else 'missing final report'
        turn = load(CANON)[index + 1 if index < 6 else 1]['request']['messages']
        expected = turn[-2]['tool_calls'][0]['function']
        if calls != [dict(name=expected['name'], arguments=json.loads(expected['arguments']))]:
            return 'wrong tool or arguments'
    else:
        expected = ('K' + str(690000 + index) if panel_name == 'retrieval' else
                    ','.join(COLORS[i] for i in request['media']))
        if calls or text != expected:
            return 'wrong ordered answer'
    return 'pass'


def compare(args, policy):
    root = args.root
    record, plan = binding(args)
    artifact = load(args.payload)
    require(artifact['schema'] == 'hf2q.qwen4.c3.payload.v1' and artifact['packed'] == 201
            and artifact['expert_slices'] == 20480 and artifact['protected_bf16'] > 0, 'wrong replay receipt')
    require(digest(args.payload.with_suffix('.slices.csv')) == artifact['slices_csv_sha256'],
            'changed per-expert or PLE evidence')
    mode = PROFILES[artifact['profile']]
    losses = artifact['codec_loss']
    expected = {'per_layer_token_embd.weight': 'Q8_0'}
    for layer in range(40):
        for role in ('gate_up_exps', 'down_exps', 'gate_shexp', 'up_shexp', 'down_shexp'):
            key = f'blk.{layer}.ffn_{role}.weight'
            expected[key] = 'Q8_0' if mode == 'Q8_0' else ('Q6_K' if role.startswith('down') else 'Q4_K')
    require(losses.keys() == expected.keys(), 'missing codec loss planes')
    for key, codec in expected.items():
        item = losses[key]
        require(item['codec'] == codec and item['elements'] == np.prod(item['shape'])
                and item['expert_slices'] == (256 if '_exps.' in key else 0)
                and all(np.isfinite(item[k]) and item[k] >= 0 for k in ('relative_l2', 'relative_peak')),
                'invalid codec loss: ' + key)
    captures, arrays, tasks, binaries = [], [], [], set()
    req = load(root / 'requests.json')
    for arm, path in [('control', args.control), ('model', args.candidate)]:
        receipt = load(path / 'receipt.json')
        observed = load(path / 'observation.json')
        require(record['sealed_utc'] <= observed['started_utc'] <= observed['finished_utc']
                and observed['seal'] == args.seal and observed['receipt'] == digest(path / 'receipt.json')
                and observed['merge'] == record['merge'] and observed['freeze'] == FREEZE,
                'wrong capture provenance')
        require(len(bytes.fromhex(observed['binary'])) == 32, 'invalid executable provenance')
        binaries.add(observed['binary'])
        require(receipt['schema'] == 'hf2q.qwen4.c3.capture.v1' and receipt['seal'] == args.seal
                and receipt['panel_sha256'] == record['panel_sha256'] and receipt['model'] == artifact[arm]
                and receipt['profile'] == ('qwen4exp-bf16' if arm == 'control' else artifact['profile'])
                and receipt['mtp'] == artifact['mtp'] and receipt['projector'] == artifact['projector']
                and receipt['table']['placement'] == 'SsdPrefetch'
                and bytes(receipt['table']['model_set']).hex() == receipt['model']
                and receipt['table']['artifact_bytes'] == 128*1250028*(256 if arm == 'control' else 136),
                'wrong artifact, table or panel')
        tasks.append([])
        array = logits(path / 'logits.bf16', record['rows'], receipt['logits'])
        offset = 0
        for i, (data, case, actual) in enumerate(zip(req['cases'], plan['cases'], receipt['cases'], strict=True)):
            require(actual['rows'] == len(case['ids']) and len(bytes.fromhex(actual['plan'])) == 32,
                    'wrong case rows or plan')
            offset += actual['rows']
            require(actual['tokens'] and actual['tokens'][0] == int(widen(array[offset-1]).argmax()),
                    'wrong greedy decision')
            tasks[-1].append(consumer(plan['panel'], i, data, actual))
        arrays.append(array)
        captures.append(receipt)
    require(len(binaries) == 1, 'different C2 and C3 capture executables')
    a, b = captures
    require(a['tokenizer'] == b['tokenizer'] and a['model'] != b['model'] and a['target'] != b['target']
            and a['target'] == artifact['control_target'] and b['target'] == artifact['target']
            and a['weight_bytes'] > b['weight_bytes'] > 0,
            'non-distinct or unmatched captures')
    for x, y in zip(a['cases'], b['cases'], strict=True):
        require(x['plan'] != y['plan'] and x['features_sha256'] == y['features_sha256'],
                'plan alias or mismatched media features')
    args.output.mkdir()
    results = {'loss': metrics(*arrays, record['panel_sha256'], args.output / 'loss.csv', plan['cases'])}
    violations = {}
    if record['probe']:
        violations['calibration'] = ['diagnostic: no independent real-panel seal']
    else:
        baseline = record['control']
        require(digest(root / 'baseline.csv') == baseline['row_evidence_sha256'], 'changed control evidence')
        for kind in ('bf16', 'f32'):
            x, y = record['reference']['hashes'][kind]
            require(x == y, 'unreproduced reference')
            source = logits(root / ('logits.' + kind), record['rows'], x)
            if kind == 'bf16':
                results['same_mode'] = metrics(source, arrays[0], record['panel_sha256'],
                                               args.output / 'c2.csv', plan['cases'])
        for key, name in [('same_mode', 'same_mode'), ('loss', mode)]:
            require(gates.panel_limits(baseline, name, policy) == record['limits'][name], 'changed B3 limits')
            violations[key] = gates.compare_panel(baseline, results[key], name)
    held = any(violations.values()) or any(t != 'pass' for arm in tasks for t in arm)
    report = dict(schema='hf2q.qwen4.c3.comparison.v1', seal=args.seal, artifact=artifact,
                  payload_sha256=digest(args.payload), captures=[digest(d/'receipt.json') for d in (args.control, args.candidate)],
                  observations_sha256=[digest(d/'observation.json') for d in (args.control, args.candidate)],
                  freeze=FREEZE, merge=record['merge'], compared_utc=utc(),
                  panel=plan['panel'], head='target', probe=record['probe'], observations=results,
                  violations=violations, consumers=dict(control=tasks[0], candidate=tasks[1]),
                  cell='held' if held else 'passed', qualification='experimental; no serving or complete task-suite verdict')
    write(args.output / 'comparison.json', report)
    print(json.dumps(dict(cell=report['cell'], violations=violations, output=str(args.output))))
    return 2 if held else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('prepare', 'seal', 'capture', 'compare'):
        cmd = sub.add_parser(name)
        cmd.add_argument('root', type=Path)
        if name in ('prepare', 'capture'):
            cmd.add_argument('--binary', required=True, type=Path, help='built hf2q Rust test executable')
        if name in ('prepare', 'seal'):
            cmd.add_argument('--hf', type=Path, required=name == 'prepare')
        else:
            cmd.add_argument('--seal', required=True)
        if name == 'prepare':
            cmd.add_argument('--panel', required=True, choices=['coding_tools', 'image', 'video', 'retrieval'])
            cmd.add_argument('--probe', action='store_true')
        elif name == 'seal':
            cmd.add_argument('--sources', type=Path)
        elif name == 'capture':
            cmd.add_argument('--model', required=True, type=Path)
            cmd.add_argument('--output', required=True, type=Path)
        else:
            for field in ('control', 'candidate', 'payload', 'output'):
                cmd.add_argument('--' + field, required=True, type=Path)
    args = parser.parse_args()
    require(digest(gates.FREEZE) == FREEZE, 'wrong B3 freeze')
    policy = gates.load()['numerical']
    if args.action == 'prepare':
        args.root.mkdir()
        write(args.root / 'requests.json', requests(args.panel, args.probe))
        rust(args.binary, args.root, 'c3_inputs', HF=args.hf)
        plan, _, _ = panel(args.root)
        media_ids(args.root, args.hf, plan)
    elif args.action == 'seal':
        seal(args, policy)
    elif args.action == 'capture':
        record, _ = binding(args)
        observation = dict(freeze=FREEZE, merge=record['merge'], seal=args.seal, binary=digest(args.binary),
                           started_utc=utc())
        rust(args.binary, args.root, 'c3_capture', SEAL=args.seal, MODEL=args.model, OUT=args.output)
        require(load(args.output / 'receipt.json')['seal'] == args.seal, 'missing or foreign capture')
        write(args.output / 'observation.json', dict(**observation, finished_utc=utc(),
              receipt=digest(args.output / 'receipt.json')))
    else:
        return compare(args, policy)
    return 0


if __name__ == '__main__':
    sys.exit(main())
