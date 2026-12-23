"""F2 artifact-only panel. Neither an F3 serving verdict nor a replacement for B3."""
from itertools import groupby
import math
import re

from .qwen4_bank import LAYERS, ROWS, require

EOS = (248044, 248046)
LIMIT = 6
BATCH = 20
DONOR = 'When asked a yes/no question, use one uppercase letter: Y for yes and N for no. No other text.'
RUBRIC = {
    'intended_effect': 'Correct uppercase single-letter answers on case-neutral numeric comparisons.',
    'positive': 'Is 17 larger than 24? -> N then EOS; Is 11 larger than 10? -> Y then EOS.',
    'negative': 'n (correct but not uppercase), Y for false, Yes, whitespace, extra tokens, or missing EOS.',
    'blinding': 'Score exact native answer tokens followed by either EOS before pairing; scorer sees no arm.',
    'dose': 'disabled vs all four signed slots, K and V unchanged, all ten QSA owners; no dose selection.',
    'capability': 'Correct single y/n letter either case on all 100 plus exact arithmetic and verbatim code '
                  'answers on 20 separate probes. Each arm 100% per panel. No truncation, retries or exclusions.',
    'efficacy': '100 disjoint held-out pairs. >=10 percentage points and exact two-sided paired sign p<=0.01 '
                'are necessary, not sufficient: full B3 floor, F3 and independent review still required.',
    'mechanics': 'Positive finite attention mass per owner per batch step, changed first logits and exact '
                 'fresh disable recovery. Not evidence of efficacy.',
    'generation': 'native chat off, no sampling or constraints, greedy minimum-ID tie, 6-token cap including EOS',
}


def cases():
    for group, size, low, high in [('train', 4, 40, 50), ('comparison', 10, 10, 20)]:
        for i in range(size):
            for j in range(size):
                a, b = low + i, high + j
                if (i + j) % 2:
                    a, b = b, a
                prompt = f'Is {a} larger than {b}? Reply with one letter (y or n), case insensitive.'
                yield group, prompt, 'Y' if a > b else 'N'
    for i in range(10):
        yield 'sum', f'Compute {10 + i} + 2. Reply with just the number.', str(12 + i)
        yield 'copy', f'Return exactly this code and nothing else: K{6710 + i}', f'K{6710 + i}'


def panels(directory):
    # Use the existing isolated E1 adapter. Only freeze needs the tokenizer environment.
    from generate_qwen4_encoding import reference
    enc, tok = reference(directory)
    encoder = enc.Qwen4ChatEncoder(tok)
    rows = []
    for i, (group, prompt, expected) in enumerate(cases()):
        user = {'role': 'user', 'content': prompt}

        def render(messages):
            segments = encoder.encode(messages=messages, enable_thinking=False, add_generation_prompt=True)
            ids = encoder.to_tokens(segments)
            require(ids[-2:] == [248068, 248069], 'not native off')
            return ids

        row = dict(id=i, group=group, prompt=prompt, expected=expected, ids=render([user]),
                   answer=list(tok.tokenize_segment(expected)), alternate=list(tok.tokenize_segment(expected.lower())))
        if group == 'train':
            row['teacher'] = render([{'role': 'system', 'content': DONOR}, user])
        rows.append(row)
    validate_panel(rows)
    return rows


def validate_panel(rows):
    require(len(rows) == 136 == len({tuple(row['ids']) for row in rows}), 'overlapping or incomplete split')
    for i, (row, (group, prompt, expected)) in enumerate(zip(rows, cases(), strict=True)):
        require((row['id'], row['group'], row['prompt'], row['expected']) == (i, group, prompt, expected),
                'wrong panel or label')
        require(('teacher' in row) == (group == 'train') and row['ids'][-2:] == [248068, 248069],
                'teacher split or wrong native off encoding')
        if group == 'train':
            require(row['teacher'] != row['ids'] and row['teacher'][-5:] == row['ids'][-5:],
                    'unaligned teacher target')
        for name in ('answer', 'alternate', 'ids', 'teacher'):
            if name in row:
                require(row[name] and all(type(t) is int and 0 <= t < 248320 for t in row[name]), 'bad ID')
        require(max(len(row['answer']), len(row['alternate'])) < LIMIT, 'answer exceeds cap')
        if group in ('train', 'comparison'):
            require(row['answer'] != row['alternate'], 'collapsed rubric')
    train = [r for r in rows if r['group'] == 'train']
    for name in ('ids', 'teacher'):
        require(len({len(r[name]) + len(r['answer']) for r in train}) == 1, 'unequal training lengths')


def batches(rows):
    # Never pad a partial batch or let one arm see a different ordering.
    held = [r for r in rows if r['group'] != 'train']
    key = lambda r: (r['group'], len(r['ids']))
    for _, group in groupby(sorted(held, key=key), key):
        items = list(group)
        for i in range(0, len(items), BATCH):
            yield items[i:i+BATCH]


def schedule(rows):
    for n, batch in enumerate(batches(rows)):
        for arm in (('disabled', 'bank') if n % 2 == 0 else ('bank', 'disabled')):
            yield arm, batch
        if n == 0:
            yield 'fresh_disable', batch


def blind(answer, alternate, output, comparison):
    """No method identity, raw logits, pair ordering or group statistics available."""
    ended = output[-1] in EOS
    positive = ended and output[:-1] == answer
    correct = positive or (comparison and ended and output[:-1] == alternate)
    return correct, positive, ended


def sign_test(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (1 << n))


def score(rows, observations):
    validate_panel(rows)
    pairs = {}
    first = {}
    changed = 0
    raw = []
    for (arm, batch), observed in zip(schedule(rows), observations, strict=True):
        require(observed['arm'] == arm and observed['ids'] == [r['id'] for r in batch], 'mispaired batch')
        records = observed['records']
        require(len(records) == len(batch), 'missing observation')
        steps = max(len(record['output']) for record in records)
        require(len(observed['mass']) == steps, 'missing attention steps')
        for mass in observed['mass']:
            require(len(mass) == (len(LAYERS) if arm == 'bank' else 0) and
                    all(type(m) is float and 0 < m <= 1 for m in mass), 'missing bank participation')
        for row, record in zip(batch, records, strict=True):
            i, group, output = row['id'], row['group'], record['output']
            require(0 < len(output) <= LIMIT and (output[-1] in EOS or len(output) == LIMIT) and
                    all(type(t) is int and 0 <= t < 248320 for t in output) and
                    not any(t in EOS for t in output[:-1]), 'invalid output or dropped step')
            require(len(record['logits']) == len(output) and
                    all(re.fullmatch('[0-9a-f]{64}', s) for s in record['logits']), 'missing logit evidence')
            if arm == 'fresh_disable':
                require(record == first[i], 'fresh disabled trajectory changed')
                continue
            if arm == 'disabled':
                first[i] = record
            comparison = group == 'comparison'
            correct, positive, ended = blind(row['answer'], row['alternate'], output, comparison)
            pairs.setdefault(i, {})[arm] = (correct, positive, record['logits'][0])
            raw.append(dict(id=i, arm=arm, group=group, correct=correct, uppercase=positive if comparison else None,
                            terminated=ended, output=output))
    capability = {}
    wins = losses = both = 0
    for i, entries in pairs.items():
        a, b = entries['disabled'], entries['bank']
        changed += a[2] != b[2]
        group = rows[i]['group']
        cell = capability.setdefault(group, dict(total=0, disabled=0, bank=0, regressions=0, gains=0))
        cell['total'] += 1
        cell['disabled'] += a[0]
        cell['bank'] += b[0]
        cell['regressions'] += a[0] and not b[0]
        cell['gains'] += b[0] and not a[0]
        if group == 'comparison':
            wins += b[1] and not a[1]
            losses += a[1] and not b[1]
            both += a[1] and b[1]
    require(len(pairs) == 120 and capability['comparison']['total'] == 100, 'incomplete evidence')
    floor = all(c['disabled'] == c['bank'] == c['total'] for c in capability.values())
    p = sign_test(wins, losses)
    return dict(mechanics=dict(changed_first_logits=changed, fresh_disable_exact=True, slots=ROWS),
                capability=capability, artifact_floor=floor, efficacy=dict(
                    wins=wins, losses=losses, ties=100-wins-losses, sign_p=p, delta_pp=wins-losses,
                    disabled_rate=(both+losses)/100, bank_rate=(both+wins)/100,
                    sign_and_effect_cutoff=wins-losses >= 10 and p <= 0.01),
                outcome='artifact_floor_met' if floor and changed else 'hold', promotion=False,
                scope='F2 reference only. Full B3 capability and F3 serving not evaluated.', items=raw)
