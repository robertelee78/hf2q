"""B6 numerical contrast for a single 1214 context cell. Not hardware qualification.

The caller replays both engines' wires and verifies artifacts, host, policy, cache,
quality and process ownership. Each row is one client in one cold or suffix wave.
The candidate reader must be lazy: freeze all reference limits before using it.
"""
import math
from statistics import median

from capture_adr066_reference_baseline import put_json
from deepseek_omp_compare import fairness, limit
from verify_adr066_reference_lock import require


TTFT = 'semantic_ttft_ms'
E2E = 'client_e2e_ms'
GAP = 'max_semantic_gap_ms'
RATES = ('prefill_tokens_per_sec', 'decode_tokens_per_sec')
PHASES = ('cold', 'warm')
REPEATS = range(6)  # zero is the single declared warmup


def index(cell, rows):
    """Check every warmup and measured request before excluding warmups from medians."""
    grouped = {}
    for row in rows:
        n, rank, phase = row['repeat'], row['client'], row['phase']
        key = n, phase, rank
        require(row['cell'] == cell['id'] and type(n) is int and n in REPEATS
                and type(rank) is int and 0 <= rank < cell['clients'] and phase in PHASES
                and row['warmup'] is (n == 0) and key not in grouped, 'crossed or duplicate context row')
        require(row['started_ns'] < row['finished_ns'], 'invalid request interval')
        for field in (TTFT, E2E, *RATES):
            value = row[field]
            require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                    'missing or invalid counter: ' + field)
        gap = row[GAP]
        require(gap is None or (type(gap) in (int, float) and math.isfinite(gap) and gap >= 0),
                'invalid semantic gap')
        grouped[key] = row
    require(len(grouped) == len(REPEATS) * len(PHASES) * cell['clients'], 'incomplete context cell')
    return grouped


def interval(rows, n, clients):
    waves = []
    for phase in PHASES:
        wave = [rows[n, phase, rank] for rank in range(clients)]
        start = min(row['started_ns'] for row in wave)
        end = max(row['finished_ns'] for row in wave)
        require(max(row['started_ns'] for row in wave) < min(row['finished_ns'] for row in wave),
                'clients did not run concurrently')
        waves.append((start, end))
    require(waves[0][1] < waves[1][0], 'suffix not strictly after cold cohort')
    return waves[0][0], waves[1][1]


def pair_order(reference, candidate, clients):
    events = sorted((*interval(rows, n, clients), n, engine)
                    for n in REPEATS for engine, rows in enumerate((reference, candidate)))
    require(all(left[1] < right[0] for left, right in zip(events, events[1:])),
            'overlapping engine intervals')
    # Warmups may share their own first launch, but precede all
    # measurements of that engine. Process ownership is checked separately.
    for side in (0, 1):
        require([n for _, _, n, engine in events if engine == side] == list(REPEATS),
                'warmup or measured repeats out of order')
    expected = [(n, side) for n in REPEATS[1:] for side in ((0, 1) if n % 2 else (1, 0))]
    require([(n, engine) for _, _, n, engine in events if n] == expected,
            'out-of-order engine pair')


def strata(clients):
    for phase in PHASES:
        for rank in range(clients):
            yield phase, rank, (TTFT, E2E) if phase == 'warm' else (TTFT,)


def metrics(rows, phase, rank, field):
    return [rows[n, phase, rank][field] for n in REPEATS[1:]]


def compare_contexts(cells, read_reference, read_candidate, freeze):
    """Seal *every* control stratum before reading even the first candidate."""
    cells = tuple(cells)
    controls = {}
    limits = {}
    for cell in cells:
        key = cell['id']
        require(key not in controls and cell['clients'] in (1, 4), 'duplicate or invalid cell')
        a = controls[key] = index(cell, read_reference(cell))
        limits[key] = {f'{phase}/{rank}': {k: limit(metrics(a, phase, rank, k)) for k in fields}
                       for phase, rank, fields in strata(cell['clients'])}
    require(controls, 'empty context comparison')
    put_json(freeze, {'reference_before_unblinding': limits})
    return [contrast(cell, controls[cell['id']], index(cell, read_candidate(cell)), limits[cell['id']])
            for cell in cells]


def contrast(cell, a, b, limits):
    clients = cell['clients']
    pair_order(a, b, clients)
    require(all(a[key]['prompt_sha256'] == b[key]['prompt_sha256'] for key in a),
            'paired rendered tokens differ')
    results = {}
    for phase, rank, fields in strata(clients):
        label = f'{phase}/{rank}'
        measurements = {}
        for field in (*fields, *RATES):
            control = median(metrics(a, phase, rank, field))
            candidate = median(metrics(b, phase, rank, field))
            meets = (candidate >= control if field in RATES else candidate <= limits[label][field]['limit'])
            measurements[field] = {'reference': control, 'candidate': candidate, 'meets': meets}
        results[label] = measurements
    effects = {}
    if clients == 4:
        # One request per slot in each phase: its p95 is that observation.
        for phase in PHASES:
            def blocks(rows):
                return [{i: rows[n, phase, i] for i in range(clients)} for n in REPEATS[1:]]
            left, right = blocks(a), blocks(b)
            effects[phase] = {k: fairness(left, right, k) for k in (TTFT, GAP)}
    return {'cell': cell['id'], 'medians': results, 'fairness': effects,
            'scope': 'context numerical comparison only; not a quality, policy or release verdict'}
