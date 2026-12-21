"""Offline B6 task latency only: no context-matrix, speed or release verdict."""
from datetime import datetime
import json
import math
from statistics import median

from adr066_reference_task_client import PIN
from adr066_reference_task_validate import loads, validate_run
from adr066_reference_wire import HTTP, SSE, digest, usage_counts
from capture_adr066_reference_tasks import evidence_files, validate_plan
from deepseek_omp_task import config_pin
from deepseek_omp_wire import read_stream
from four_agent.q3_stats import NEUTRAL_RATIO, paired_effect
from verify_adr066_reference_lock import require


class ReferenceEvents(SSE):
    def __init__(self):
        super().__init__()
        self.times = []

    def dispatch(self, data, received_ns):
        before = len(self.text), len(self.reasoning), len(self.tool_fragments)
        super().dispatch(data, received_ns)
        tokens = self.text[before[0]:] + self.reasoning[before[1]:]
        for call in self.tool_fragments[before[2]:]:
            tokens.extend(call.get('function', {}).get(key, '') for key in ('name', 'arguments'))
        if any(token.strip() for token in tokens):
            self.times.append(received_ns)


def reference_metrics(wire):
    record = loads((wire / 'transport.json').read_bytes())
    events = ReferenceEvents()
    parser = HTTP(events)
    with (wire / 'response.http').open('rb') as raw:
        for size, ns in record['reads']:
            parser.feed(raw.read(size), ns)
    parser.finish()
    start = record['started_ns']
    return {'semantic_ttft_ms': (events.times[0] - start) / 1e6,
            'client_e2e_ms': (record['finished_ns'] - start) / 1e6,
            'max_semantic_gap_ms': max(((b - a) / 1e6 for a, b in zip(events.times, events.times[1:])), default=None)}


def reference(root, count, thinking):
    manifest = loads((root / 'manifest.json').read_bytes())
    require(manifest['purpose'] == 'reference-observation-only', 'not an actual pinned B2 reference')
    plan = manifest['plan']
    validate_plan(plan)
    require(plan['clients'] == count and plan['thinking'] == thinking and plan['arm'] == 'automatic'
            and plan['output_tokens'] == 2048, 'unmatched reference task')
    result = validate_run(root)
    cells = {}
    for rank, client in enumerate(manifest['clients']):
        session = [o for o in result['observations'] if o['session_id'] == client['session_id']]
        require(len(session) == 13, 'missing reference streams')
        for index, row in enumerate(session):
            _, c, _ = usage_counts(row['usage'])
            require((c == 0) == (index == 0), 'unmatched reference cache phase')
            cells[rank, index] = reference_metrics(root / row['wire'])
    return manifest, cells


def candidate(root, count, thinking, schema, sources, b6_hash):
    report = loads((root / 'summary.json').read_bytes())
    require(report['schema'] == schema and report['family'] == '1017' and report['omp'] == PIN
            and report['status'] == 'observed-needs-matched-B6-comparison' and not report.get('failure')
            and report['collector_sources'] == sources and report['thresholds_sha256'] == b6_hash,
            'wrong candidate capture identity')
    # summary.json is written after the successful file inventory.
    files = evidence_files(root)
    files.pop('summary.json')
    require(files == report['files'], 'candidate artifacts changed')
    cell = report['cohorts'][str(count)]
    require(cell['thinking'] == thinking and cell['config_pin'] == config_pin(thinking)
            and len(cell['recovery']) == len(cell['clients']) == count
            and len(cell['observations']) == len(cell['direct']) == count * 13, 'incomplete candidate task')
    cells = {}
    for rank in range(count):
        for index in range(13):
            _, reply, _ = read_stream(root / f'n{count}/proxy-{rank}/{index:06}')
            cells[rank, index] = reply
    return report, cells


def limit(values):
    require(len(values) == 5 and all(math.isfinite(t) and t > 0 for t in values), 'need five positive reference times')
    m = median(values)
    spread = median(max(t / m, m / t) for t in values)
    factor = min(spread, NEUTRAL_RATIO)
    return {'median': m, 'R': spread, 'F': factor, 'limit': factor * m}


def fairness(a, b, field):
    # Each block is one full task per slot. Nearest-rank p95 of 13 is
    # observation 13. Gap is already the maximum within each stream.
    def worst(block):
        return max((row[field] for row in block.values() if row[field] is not None), default=None)
    refs, candidates = list(map(worst, a)), list(map(worst, b))
    if field == 'max_semantic_gap_ms' and all(t is None for t in refs + candidates):
        return {'measurable': False}
    require(all(t is not None and t > 0 for t in refs + candidates), 'missing paired fairness measurements')
    effect = paired_effect(list(zip(candidates, refs)))
    require(effect['ratio_ci95'][0] <= NEUTRAL_RATIO and max(candidates) <= 1.5 * max(refs),
            'B6 paired regression or safety cap: ' + field)
    return {'measurable': True, 'effect': effect, 'ceiling': 1.5 * max(refs)}


def compare(references, candidates, count, schema, sources, b6_hash):
    thinking = 'off' if count == 1 else 'high'
    ref = [reference(root, count, thinking) for root in references]
    a = [cells for _, cells in ref[1:]]
    limits = {(rank, index, field): limit([run[rank, index][field] for run in a])
              for rank, index in a[0] for field in ('semantic_ttft_ms', 'client_e2e_ms')
              if index or field == 'semantic_ttft_ms'}
    print(json.dumps({'reference_before_unblinding': {str(k): v for k, v in limits.items()}}), flush=True)
    cand = [candidate(root, count, thinking, schema, sources, b6_hash) for root in candidates]
    b = [cells for _, cells in cand[1:]]
    previous = None
    for i, ((reference_run, _), (candidate_run, _)) in enumerate(zip(ref, cand)):
        require(reference_run['reference_identity']['inputs']['host_receipt'] == candidate_run['host_receipt_sha256'],
                'reference/candidate host mismatch')
        require([c['sentinel'] for c in reference_run['clients']] ==
                [c['sentinel'] for c in candidate_run['cohorts'][str(count)]['clients']],
                'reference/candidate task sentinel mismatch')
        require(candidate_run['binary_sha256'] == cand[0][0]['binary_sha256'], 'changed candidate binary')
        pair = (candidate_run, reference_run) if i % 2 == 0 else (reference_run, candidate_run)
        if not i:
            pair = sorted(pair, key=lambda run: datetime.fromisoformat(run['started_utc']))
        for run in pair:
            start, end = (datetime.fromisoformat(run[k]) for k in ('started_utc', 'finished_utc'))
            require(start < end and (previous is None or previous < start), 'overlapping or out-of-order pairs')
            previous = end
    measured = {}
    for (rank, index, field), bounds in limits.items():
        values = [run[rank, index][field] for run in b]
        require(all(math.isfinite(t) and t > 0 for t in values) and median(values) <= bounds['limit'],
                f'B6 {field} exceeds matched limit: rank={rank} stream={index}')
        measured[str((rank, index, field))] = median(values)
    effects = {k: fairness(a, b, k) for k in ('semantic_ttft_ms', 'max_semantic_gap_ms')} if count == 4 else {}
    print(json.dumps({'status': 'pass', 'scope': 'E6 matched task latency only', 'clients': count,
                      'median_ms': measured, 'fairness': effects,
                      'reference': [digest(root / 'manifest.json') for root in references],
                      'candidate': [digest(root / 'summary.json') for root in candidates]}))
