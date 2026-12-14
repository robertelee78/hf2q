"""Fixed-block new-family timing comparisons. Not a qualification receipt.

Call only after matching cell/arm identities, validating eligibility, task and
resource outcomes and deriving each slot's metrics from the raw client traces.
One cohort is one replicate, never a slot, request, event or token.
"""
import math

import q3_stats

METRICS = ('ttft_p95_s', 'sse_gap_max_s')


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError('expected finite positive measurement')
    return value


def worst(run, clients):
    if run['passed'] is not True or run['q5'] != 'CalibrationPass' or run['thermal'] not in ('nominal', 'fair'):
        raise ValueError('ineligible run')
    if len(run['slots']) != clients:
        raise ValueError('incomplete cohort')
    gaps, ttft = [], []
    for slot in run['slots']:
        ttft.append(positive(slot['ttft_p95_s']))
        count = slot['sse_gaps']
        if type(count) is not int or count < 0 or (slot['sse_gap_max_s'] is None) != (count == 0):
            raise ValueError('missing or inconsistent gap evidence')
        if count:
            gaps.append(positive(slot['sse_gap_max_s']))
    return max(ttft), max(gaps, default=None)


def paired(blocks, count):
    if len(blocks) != count:
        raise ValueError('incomplete fixed-block campaign')
    for i, block in enumerate(blocks, 1):
        if block['order'] != q3_stats.block_order(('A', 'B'), i):
            raise ValueError('wrong crossover order')
    return q3_stats.paired_effect([(positive(b['B']['makespan_s']), positive(b['A']['makespan_s']))
                                   for b in blocks])


def timing(aa, ab, clients, count, *, upper_limit=1.0):
    """A/A precedes any B. Both runs in each A/A block are frozen baselines.

    Return all effect estimates. Raise on missing/invalid evidence, even if a
    different metric might have passed. A timing pass alone cannot admit a route.
    """
    if type(clients) is not int or clients not in (1, 4) or count != 6:
        raise ValueError('invalid design')
    noise, effect = paired(aa, count), paired(ab, count)
    baseline = [worst(b[a], clients) for b in aa for a in ('A', 'B')]
    pairs = [(worst(b['B'], clients), worst(b['A'], clients)) for b in ab]
    problems, fairness = [], {}
    for i, key in enumerate(METRICS):
        ceiling = max((v[i] for v in baseline if v[i] is not None), default=None)
        observations = [(b[i], a[i]) for b, a in pairs if b[i] is not None and a[i] is not None]
        if ceiling is None and all(b[i] is None and a[i] is None for b, a in pairs):
            fairness[key] = None
            continue
        if ceiling is None or len(observations) != count:
            raise ValueError('measurable metric without complete paired evidence: ' + key)
        result = q3_stats.paired_effect(observations)
        fairness[key] = {'effect': result, 'ceiling': ceiling}
        if q3_stats.regression(result):
            problems.append('paired regression: ' + key)
        if any(b > 1.5 * ceiling for b, _ in observations):
            problems.append('absolute safety cap: ' + key)
    low, high = noise['ratio_ci95']
    if low < 0.975 or high > 1.025:
        outcome = 'Inconclusive'
    elif problems or effect['ratio_ci95'][0] > upper_limit:
        outcome = 'Fail'
    elif q3_stats.precise(effect) and effect['ratio_ci95'][1] <= upper_limit:
        outcome = 'Pass'
    else:
        outcome = 'Inconclusive'
    return dict(outcome=outcome, noise=noise, makespan=effect, fairness=fairness, problems=problems)
