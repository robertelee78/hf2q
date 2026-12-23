"""ADR-070 B3 per-cell decision, evaluated from the trusted freeze checkout.

The reviewer supplies a trusted seal, a precommitted matched-input digest
and the trusted arm plan (geometry, treatment, executable and draft identities).
Run and slot fields are derived from independently checked raw receipts, not
self-attestation by the server. This does not certify campaign completeness.
"""
from hashlib import sha256
import json
from pathlib import Path
import re

from family_comparison import positive, timing
from adr069_gates import check_prefix, numerical

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / 'scripts/fixtures/adr070-gates.json'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(seal):
    body = FREEZE.read_bytes()
    require(sha256(body).hexdigest() == seal, 'freeze changed')
    plan = json.loads(body)
    for name, expected in plan['inputs_sha256'].items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == expected, 'changed input: ' + name)
    return plan


def calibration(path, seal):
    policy = load(seal)['numeric']
    data = path.read_bytes()
    require(sha256(data).hexdigest() == policy['calibration_sha256'], 'wrong diagnostic')
    observations = json.loads(data)
    rows = {'self': observations['self'], 'bf16': observations['bf16'], **observations['rms']}
    return {mode: {k: numerical(v, policy[mode]) for k, v in rows.items()}
            for mode in ('same', 'alternate')}


def size(n):
    require(type(n) is int and 0 <= n < 2**64, 'invalid byte count')
    return n


def memory(host, run, clients, context, bundled):
    owners = run['owners']
    require(owners.keys() == set(host['owners']), 'incomplete memory owners')
    charge = size(sum(size(n) for n in owners.values()))
    local = min(context, 1024)
    require(owners['weights'] > 0 and owners['target_kv'] >= clients * (32768*context + 163840*local),
            'undercharged BF16 target')
    if bundled:
        require(owners['draft'] > 0 and owners['draft_kv'] >= clients * 4096 * (context + 2*local),
                'undercharged BF16 draft')
    capacity = min(host['recommended_max'], size(run['recommended']),
                   host['physical'] - host['reserve'] - size(run['other']))
    require(0 < size(run['peak']) <= capacity and charge <= capacity, 'memory overflow')
    require(0 < size(run['largest_buffer']) <= size(run['buffer_limit']), 'buffer overflow')
    require(size(run['swap_growth']) == 0 and run['cleanup'] is True, 'resource failure')


def decide(packet, *, seal, merge_ns, cell, expected):
    """BF16-KV cell. A reduced-KV trial needs its own reviewed byte model first."""
    plan = load(seal)
    host = plan['host']
    require(re.fullmatch('[0-9a-f]{64}', cell) and packet['seal'] == seal, 'unsealed cell')
    comparator = expected['arm']
    require(comparator in ('P', 'M', 'V', 'ordinary', 'prior') and packet['arm'] == comparator
            and packet['matched'] is True, 'invalid comparator')
    if comparator == 'M':
        require(packet['revision'] == plan['comparison']['laptop_mlx_serve'], 'wrong mlx-serve')
    clients, context, cache = expected['clients'], expected['context'], expected['cache']
    require(type(clients) is int and type(context) is int and
            context in host['contexts_by_clients'].get(str(clients), ()), 'unadmitted geometry')
    require(cache in ('cold', 'append', 'disk_restore'), 'cache treatment')
    for role in ('baseline', 'candidate'):
        arm = expected[role]
        require(re.fullmatch('[0-9a-f]{64}', arm['executable']) and type(arm['bundled']) is bool,
                'invalid arm identity')
    previous = size(merge_ns)
    for stage in ('aa', 'ab'):
        for pair in packet[stage]:
            for arm in pair['order']:
                run = pair[arm]
                identity = expected['candidate' if stage == 'ab' and arm == 'B' else 'baseline']
                require(run['executable'] == identity['executable'] and run['bundled'] is identity['bundled'],
                        'wrong executable or draft')
                require(run['cell'] == cell and run['seal'] == seal, 'unmatched or changed cell')
                require(previous < size(run['start_ns']) < size(run['end_ns']), 'late freeze or overlap')
                previous = run['end_ns']
                require(run['quality'] is True and run['exact'] is True and run['complete'] is True,
                        'quality or completion failure')
                duration = positive(run['makespan_s'])
                require(duration <= 28800 and positive(run['max_request_s']) <= min(7200, duration),
                        'timeout or inconsistent duration')
                require(duration <= (run['end_ns'] - run['start_ns']) / 1e9, 'impossible makespan')
                memory(host, run, clients, context, identity['bundled'])
                for slot in run['slots']:
                    require(slot['turns'], 'missing turn evidence')
                    for index, turn in enumerate(slot['turns']):
                        treatment = 'append' if index else cache
                        require(0 < size(turn['prompt']) <= context, 'prompt outside context')
                        require(check_prefix(turn['cached'], turn['lcp'], turn['prompt'], treatment, 1),
                                'incompatible prefix')
    return timing(packet['aa'], packet['ab'], clients, plan['comparison']['blocks'])
