#!/usr/bin/env python3
"""Compare independently sealed *affected* B4 consumer records; no workflow or model dispatch."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from family_control_consumers import FAMILIES, NATIVE, consume, fields, native_control
from four_agent.q3_stats import NEUTRAL_RATIO, paired_effect, precise
from verify_family_controls import ROOT, dependency, file_sha, lock, packed, reader
from verify_qwen38_production_default import canonical, digest, equal, loads, require, sha


def graft(read, family, model, subject):
    """Independently reconstruct ADR-059 gates 4/5, including reasoning."""
    manifest = loads(read('canary-manifest.json'))
    require(manifest['canary'] == 'adr-059-gates-4-5' and manifest['git_rev'] == subject['source_sha'] and
            manifest['model_sha256'] == model['sha256'] and sha(manifest['model'].encode()) == model['path_sha256']
            and manifest['scheduler'] in ('fifo-serial', 'inflight-batched') and manifest['tq_kv'] in ('0', '1'),
            'graft identity')
    require(manifest['artifacts'] == subject['banks'] and set(subject['banks']) == {'zero_slot', 'live'}
            and subject['banks']['zero_slot'] != subject['banks']['live'], 'graft bank identity')
    for name, key in (('zero', 'zero_slot'), ('live', 'live')):
        require(sha(read('graft-' + name + '.gguf')) == manifest['artifacts'][key], 'wrong bank')
    outputs = {}
    for arm in ('baseline', 'zero', 'live', 'disable'):
        response = loads(read('response-' + arm + '.json'))
        choice, = response['choices']
        message = choice['message']
        content, reasoning = message.get('content') or '', message.get('reasoning_content') or ''
        require(response['model'] == model['id'] and (content or reasoning) and
                choice['finish_reason'] in ('length', 'stop') and
                content + '\n--reasoning--\n' + reasoning == manifest['arms'][arm], 'bad graft response')
        outputs[arm] = sha(canonical({'message': message, 'finish': choice['finish_reason']}))
    require(outputs['baseline'] == outputs['zero'] == outputs['disable'] != outputs['live'], 'graft canary')
    return dict(outputs=outputs, **fields(manifest, 'scheduler', 'tq_kv', 'artifacts'))


def glp(read, family, model, subject):
    """Gate34 raw outputs, not a judge's free-form PASS or a claim of efficacy."""
    panel = (ROOT / 'scripts/grammar_probe/gate34/panel.tsv').read_text().splitlines()
    ids = [line.split('\t')[0] for line in panel if line and not line.startswith('#')]
    results = {}
    dose = None
    for arm in ('baseline', 'zero', 'live', 'disable'):
        meta = loads(read(arm + '/meta.json'))
        flags = meta['serve_flags']
        require(meta['request_errors'] == 0 and meta['model_id'] == model['id'] and meta['pass'] == arm and
                flags[:2] == ['serve', '--model'] and sha(flags[2].encode()) == model['path_sha256'] and
                flags[3] == '--port', 'GLP consumer identity')
        if arm in ('zero', 'live'):
            require(flags[5::2] == ['--glp', '--glp-alpha'] and len(flags) == 9, 'wrong GLP mode')
            if arm == 'zero':
                require(float(flags[8]) == 0, 'nonzero control dose')
                vector = flags[6]
            else:
                require(flags[6] == vector and math.isfinite(float(flags[8])) and float(flags[8]) > 0,
                        'wrong GLP dose/vector')
                dose = flags[8]
        else:
            require(len(flags) == 5, 'modified unbound arm')
        rows = [loads(line) for line in read(arm + '/results.jsonl').splitlines()]
        require(len(rows) == meta['panel_rows'] == 48 and [str(r['prompt_id']) for r in rows] == ids and
                all(r['pass'] == arm and r['finish'] in ('stop', 'length') and r['completion_tokens'] > 0
                    for r in rows), 'missing GLP panel coverage')
        results[arm] = sha(canonical({'responses': [fields(r, 'prompt_id', 'finish', 'content', 'completion_tokens')
                                                   for r in rows]}))
    require(results['baseline'] == results['zero'] == results['disable'] != results['live'],
            'GLP disabled drift or ineffective live control')
    require(sha(read('vector.gguf')) == subject['glp_sha256'], 'GLP vector identity')
    return {'panel': results, 'dose': dose, 'vector': subject['glp_sha256']}


def stable(cell, output):
    if cell in NATIVE['deepseek']:
        return output['pairs']
    if cell == 'policy':
        return fields(output, 'selected', 'descriptor', 'profile', 'cached_requests',
                      'cached_draft_rounds', 'cached_draft_accepted')
    if cell == 'structured':
        return output['wire_sha256']
    if cell == 'tools':
        return [w['consumer_sha256'] for w in output]
    if cell == 'default':
        return {name: fields(r, 'prompt_tokens', 'completion_tokens', 'semantic_sha256',
                             'dflash2_rounds', 'dflash2_accepted_tokens') for name, r in output.items()}
    return output


def compare(frozen, before, after, cells):
    for cell in cells:
        # The historical digest authenticates that old run, not a different
        # native pin. Always enforce its hard invariants via the consumer,
        # then compare the exact same-plan pre-change and candidate controls.
        require(cell in frozen or cell in ('graft', 'glp'), 'no frozen route ' + cell)
        require(cell in before and cell in after, 'missing arm: ' + cell)
        require(equal(stable(cell, before[cell]), stable(cell, after[cell])), 'consumer drift: ' + cell)


def replay(path, seal, source, family, cells, data):
    require(file_sha(path) == seal, 'wrong sealed arm')
    model = data['models'][family]
    with zipfile.ZipFile(path) as bundle:
        read = reader(bundle)
        subject = loads(read('subject.json'))
        require(subject['source_sha'] == source and subject['model_sha256'] == model['sha256'] and
                digest(subject['binary_sha256']) and digest(subject['crate_sha256']) and
                subject['binary_sha256'] not in (data['studio']['subject']['binary_sha256'],
                                                 data['release']['binary_sha256']) and
                subject['family'] == family and subject['exit_code'] == 0 and subject['cleanup'] is True,
                'wrong subject or unsuccessful run')
        native = dependency(subprocess.check_output(['git', 'show', source + ':Cargo.lock'], cwd=ROOT))
        require(subject['native'] == native and native['source'] == data['native']['source'], 'native identity')
        packed(read, subject)
        for name in ('host', 'settings', 'command', 'log'):
            raw = read(name + '.txt')
            require(raw.strip() and sha(raw) == subject[name + '_sha256'], 'wrong ' + name)
        hardware = loads(read('host.txt'))
        for key in ('chip', 'arch', 'model', 'memory_bytes'):
            require(hardware[key] == data['studio']['subject']['host'][key], 'wrong Studio hardware')
        require(hardware['os_version'], 'missing host OS')
        if 'glp' in cells or 'graft' in cells:
            require(len(cells) == 1, 'run each intervention under a separate seal')
            cell, = cells
            value = (glp if cell == 'glp' else graft)(read, family, model, subject)
            return subject, {cell: value}
        native_cells = NATIVE.get(family, ())
        result = consume(read, family, model, subject, [c for c in cells if c not in native_cells])
        for cell in cells:
            if cell in native_cells:
                result[cell] = native_control(read, family, cell, subject, model, data['studio']['native_controls'][family])
        if 'default' in cells:
            identity = loads(read('qwen38/production-default/benchmark/identity.json'))
            require(identity['hardware'] == hardware and
                    identity['native'] == dict(native, requirement='=' + native['version']), 'default hardware/native')
        return subject, result


def performance(pairs, calibration=False):
    """Lower is better. One pair per whole warm block, never per token/lane."""
    require(len(pairs) == 6 and all(type(x) in (float, int) for pair in pairs for x in pair),
            'expected six complete numeric pairs')
    effect = paired_effect(pairs)
    lower, upper = effect['ratio_ci95']
    require(precise(effect) and upper <= NEUTRAL_RATIO and (not calibration or lower >= 1 / NEUTRAL_RATIO),
            f'noisy or regressed: {lower:.5f}..{upper:.5f}')
    return fields(effect, 'blocks', 'ratio', 'ratio_ci95', 'half_width_pp')


def campaign(path, seal, family, cells, candidate, data):
    """A/A then A/B from raw trials, never pooled across routes."""
    require(len(cells) == 1 and cells[0] in ('tools', 'default', *NATIVE['deepseek']) and
            file_sha(path) == seal, 'wrong paired ledger')
    ledger = loads(path.read_bytes())
    require(set(ledger) == {'aa', 'ab'}, 'unexpected campaign stages')
    seen = set()
    last = 0
    baseline = None
    arms = {}
    report = {}
    for stage in ('aa', 'ab'):
        require(len(ledger[stage]) == 6, 'missing/excess pairs')
        measures = {}
        for index, pair in enumerate(ledger[stage]):
            order = ['reference', 'subject'] if index % 2 == 0 else ['subject', 'reference']
            require([trial['role'] for trial in pair] == order, 'pair order')
            rows = {}
            for trial in pair:
                role = trial['role']
                revision = candidate if stage == 'ab' and role == 'subject' else data['base']
                packet = trial['sha256']
                require(digest(packet) and packet not in seen, 'duplicate/invalid evidence')
                seen.add(packet)
                arm, raw = replay(path.parent / (packet + '.zip'), packet, revision, family, cells, data)
                require(last < arm['started_ns'] < arm['ended_ns'] and arm['warmup_passed'] is True,
                        'time order or warmup failure')
                last = arm['ended_ns']
                key = fields(arm, 'binary_sha256', 'crate_sha256', 'native')
                require(arms.setdefault(revision, key) == key, 'build changed mid-campaign')
                if baseline is None:
                    baseline = arm, raw
                check_pair(data, family, cells, *baseline, arm, raw)
                if cells == ['tools']:
                    rows[role] = fields(raw['tools'][1], 'maximum_cold_ttft_ms', 'maximum_cached_ttft_ms',
                                        'maximum_tool_result_ms', 'cohort_cold_wall_ms')
                elif cells[0] in NATIVE['deepseek']:
                    rows[role] = fields(raw[cells[0]], 'serial_median_ms', 'cohort_median_ms')
                else:
                    rows[role] = {case + '_' + key: raw['default'][case][key] for case in ('short', 'long')
                                  for key in ('prefill_time_secs', 'decode_time_secs')}
                if not measures:
                    measures = {key: [] for key in rows[role]}
            for metric in measures:
                measures[metric].append((rows['subject'][metric], rows['reference'][metric]))
        report[stage] = {key: performance(pairs, stage == 'aa') for key, pairs in measures.items()}
    return report


def check_pair(data, family, cells, left, before, right, after):
    for key in ('host_sha256', 'settings_sha256', 'command_sha256', 'model_sha256'):
        require(left[key] == right[key], 'unmatched ' + key)
    if left['source_sha'] != right['source_sha']:
        require(left['binary_sha256'] != right['binary_sha256'], 'same binary on both arms')
    frozen = set(data['studio']['observed'][family]).union(NATIVE.get(family, ()))
    compare(frozen, before, after, cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=FAMILIES)
    parser.add_argument('candidate', help='independently verified candidate Git SHA')
    parser.add_argument('cells', nargs='+', choices=('tools', 'cache', 'cancel', 'default', 'structured',
                                                     'policy', 'graft', 'glp', 'parity', 'overlap', *NATIVE['deepseek']))
    parser.add_argument('--before', nargs=2, metavar=('ZIP', 'SHA256'))
    parser.add_argument('--after', nargs=2, metavar=('ZIP', 'SHA256'))
    parser.add_argument('--campaign', nargs=2, metavar=('LEDGER', 'SHA256'))
    args = parser.parse_args()
    data = lock()
    require(re.fullmatch('[0-9a-f]{40}', args.candidate) and args.candidate != data['base'], 'candidate identity')
    require(len(set(args.cells)) == len(args.cells), 'duplicate cell')
    if args.campaign:
        require(not args.before and not args.after, 'choose a campaign or one pair')
        result = campaign(Path(args.campaign[0]), args.campaign[1], args.family, args.cells, args.candidate, data)
    else:
        require(args.before and args.after, 'both independently sealed arms required')
        left, before = replay(Path(args.before[0]), args.before[1], data['base'], args.family, args.cells, data)
        right, after = replay(Path(args.after[0]), args.after[1], args.candidate, args.family, args.cells, data)
        check_pair(data, args.family, args.cells, left, before, right, after)
        result = {'before': before, 'after': after, 'performance': 'not judged by a single pair'}
    print(json.dumps({'family': args.family, 'cells': args.cells, 'candidate': args.candidate, 'result': result}))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        sys.exit('B4 comparison refused: ' + str(error))
