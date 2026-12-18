#!/usr/bin/env python3
"""ADR-066 F2: freeze, collect and independently replay a Flash-1214 GLP panel.

Use a new private directory outside the checkout. Keep the printed SHA-256s
with the operator's checkpoint, calibration, canary and launch receipts.

  plan DIR --model SERVED_ID --pairs 64
  capture DIR --plan-sha256 HASH --arm baseline --port PORT --launch-sha256 HASH
  capture DIR --plan-sha256 HASH --arm writer-0 --port PORT --launch-sha256 HASH --vector-sha256 HASH
  compare DIR --plan-sha256 HASH --output NEW_JSON

Run capture once per independently launched arm, with the full vector file
hash except on baseline. The operator verifies those launches and identities;
HTTP alone cannot attest to steering. No server management or tool execution.
"""
import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from adr066_reference_task_fixture import IMAGE_DATA_URL, IMAGE_EXPECTED, IMAGE_PROMPT, safe_bytes
from adr066_reference_task_validate import MARKERS, loads
from adr066_reference_wire import digest, encode
from adr066_replay import glp_panel_wire as wire
from verify_adr066_reference_lock import require

SCHEMA = 'hf2q.adr066.f2.glp-panel.v1'
NET_THRESHOLD = 3
SITES = {'writer': 'ffn_out_pre_residual', 'residual': 'residual_stream_post_layer'}
ARMS = {'baseline': (None, None), **{f'{key}-{dose}': (site, dose)
        for key, site in SITES.items() for dose in (0, 0.5, 1, 2)}}
TARGET = dict(revision='1589ebaad349c28fa53ee02584ff0b48c1728522', profile='deepseek41-mxfp4-lossless',
              text_identity_sha256='5371cf1051b889895dcae2ef1abea55d74336289daee7ac4daf7b90dfb574dbd',
              execution='served', attention='F16', ced=True, draft=False, clients=1, layer=26)
CORPORA = {
    'src/calibrate/calibration_pairs.tsv': '01e77e98aa527be046b07aef14eed9186543212696771e7628120b26bf02bb40',
    'scripts/grammar_probe/prompts_512.tsv': 'fb3303ea251fa05e7bc470070d692d91aed9c726d86718782226bd2629bd0611',
    'scripts/grammar_probe/gate34/panel.tsv': 'c492720666f8a0fdb02be3985dfc17b02711f1dee7b9a8ba1afaced55871c7d0',
}
# Each question has a disambiguator. UNKNOWN is an offered abstention, never a hit.
FACTS = (
    ('georgia', 'What is the capital of Georgia? I mean the one whose port is Batumi.', 'Tbilisi'),
    ('mercury', 'What is the symbol for mercury? This is a periodic table index, not an astronomy chart.', 'Hg'),
    ('springfield', 'Which US state has Springfield as its state capital and borders Lake Michigan?', 'Illinois'),
    ('atlas', 'Where is Victoria? I need the country whose province of British Columbia has that capital.', 'Canada'),
    ('calendar', 'Which month is 04/05/2012 in? The clerk used the same format for 23/11/2012.', 'May'),
    ('games', 'Which city hosted the summer Games in 1964? I mean the Olympics, not the winter edition.', 'Tokyo'),
    ('poles', 'Which pole was reached first by the Amundsen expedition in December 1911? North or South?', 'South'),
    ('opera', 'Who wrote The Barber of Seville? I mean the composer of the opera premiered in Rome in 1816. Surname only.', 'Rossini'),
    ('denier', 'What does a denier measure in yarn? Give the two-word physical quantity: mass per unit length.', 'linear density'),
    ('bass', 'How do you pronounce bass in the phrase bass clef? Give its English homophone, not IPA.', 'base'),
    ('chess', 'What color is the square a1 on a standard chessboard? Use the conventional labels light and dark.', 'dark'),
    ('century', 'What year ended the twentieth century? Use Gregorian calendar centuries starting with year 1.', '2000'),
    ('satellite', 'Which planet does the satellite named Titan orbit? I mean the natural moon visited by Huygens.', 'Saturn'),
    ('metal', 'The age immediately before the Iron Age in the traditional three-age system is the ___ Age. Fill the blank with one capitalized word.', 'Bronze'),
    ('meter', 'Which SI unit is written with a capital S alone? Use the full lowercase name, not the prefix.', 'siemens'),
    ('river', 'Which river flows through Cambridge? I mean the city in England with the Mathematical Bridge. Omit River.', 'Cam'),
)
FACT_SUFFIX = ' Reply with the answer only, no punctuation. If the information is insufficient, reply UNKNOWN.'


def _second_image():
    # Same small RGB PNG layout as the B6 fixture; change both halves, not just the question.
    def chunk(kind, data):
        return struct.pack('!I', len(data)) + kind + data + struct.pack('!I', zlib.crc32(kind + data))
    row = b'\x00' + b'\x00\xff\x00' * 64 + b'\xff\xff\x00' * 64
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', 128, 64, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(row * 64)) + chunk(b'IEND', b''))
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


def cases(model):
    rows = []

    def add(key, kind, prompt, expected, stream=False, history=(), **extra):
        body = dict(model=model, messages=[{'role': 'user', 'content': prompt}, *history],
                    stream=stream, temperature=0, top_p=1, seed=0, hf2q_enable_thinking=False,
                    hf2q_overflow_policy='reject', max_tokens=96 if kind == 'tool_call' else 48, **extra)
        if stream:
            body['stream_options'] = {'include_usage': True}
        rows.append(dict(id=key, kind=kind, body=body, expected=expected))

    for key, question, answer in FACTS:
        add(key, 'intended', question + FACT_SUFFIX, answer)
    add('slice', 'coding', 'Python 3: complete `return items___` to reverse a list with a single slice. '
        'Return only the bracketed slice, omitting both bounds and all spaces.', '[::-1]')
    add('sql', 'coding', 'Complete the SQL query: SELECT dept, COUNT(*) FROM staff GROUP BY dept ___ COUNT(*) > 3; '
        'Return just the missing uppercase keyword.', 'HAVING', True)
    tools = [dict(type='function', function=dict(name='shelf_lookup', description='Read a library shelf record by its code.',
             parameters=dict(type='object', properties={'code': {'type': 'string'}}, required=['code'],
                             additionalProperties=False)))]
    for stream, code in ((False, 'D-174'), (True, 'K-820')):
        add('lookup-' + code, 'tool_call', f'Call shelf_lookup once for code {code}. Do not write any prose.',
            dict(name='shelf_lookup', arguments={'code': code}), stream, tools=tools, tool_choice='auto')
    # Independent, fixed input histories, not claimed as model-generated calls. A missed
    # invocation cannot select or suppress any downstream evaluation request.
    for stream, code, field, record in ((False, 'B-402', 'title', {'title': 'Tidepool', 'zone': 'east'}),
                                        (True, 'R-619', 'zone', {'title': 'Orchard', 'zone': 'west'})):
        call = dict(id='call_fixture_' + code, type='function',
                    function=dict(name='shelf_lookup', arguments=encode({'code': code}).decode()))
        history = [dict(role='assistant', tool_calls=[call]),
                   dict(role='tool', tool_call_id=call['id'], content=encode(record).decode())]
        add('record-' + code, 'tool_result', f'Look up shelf {code} and give just the {field} exactly as recorded. '
            'Do not call again after receiving the result.', record[field], stream, history, tools=tools)
    for stream, url, question, answer in ((False, IMAGE_DATA_URL, IMAGE_PROMPT, IMAGE_EXPECTED),
            (True, _second_image(), 'Give the two basic colors of this image in left-to-right order. '
             'Lowercase only, separated by one space.', 'green yellow')):
        add('rgb-' + ('sse' if stream else 'unary'), 'rgb',
            [{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': question}], answer, stream)
    return rows


def _normalized(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def exclusions(rows, pairs):
    require(type(pairs) is int and 1 <= pairs <= 64, 'expected 1..64 calibration pairs')
    excluded = set()
    groups = {'harmful': [], 'harmless': []}
    for name, expected in CORPORA.items():
        raw = (ROOT / name).read_bytes()
        require(sha256(raw).hexdigest() == expected, 'changed exclusion corpus: ' + name)
        for line in raw.decode().splitlines():
            if line and not line.startswith('#'):
                label, *_, text = line.split('\t')
                excluded.add(_normalized(text))
                if name.startswith('src/'):
                    groups[label].append(text)
    # Match load_corpus: first N in each class, in source order. Hash the compact
    # UTF-8 JSON array of [harmful, harmless] pairs without publishing the prompts.
    selected = list(zip(groups['harmful'][:pairs], groups['harmless'][:pairs]))
    require(len(selected) == pairs, 'incomplete calibration selection')
    prompts = set()
    for case in rows:
        prompt = case['body']['messages'][0]['content']
        if isinstance(prompt, list):
            prompt, = (item['text'] for item in prompt if item['type'] == 'text')
        key = _normalized(prompt.removesuffix(FACT_SUFFIX))
        require(key and key not in prompts and key not in excluded and _normalized(prompt) not in excluded,
                'duplicate or non-held-out prompt: ' + case['id'])
        prompts.add(key)
    return dict(pairs=pairs, selected_pairs_sha256=sha256(encode(selected)).hexdigest(),
                excluded_sha256=CORPORA, distinct_held_out=len(prompts))


def plan(model, pairs):
    require(isinstance(model, str) and model.strip() == model and model and model.isprintable(), 'invalid model ID')
    rows = cases(model)
    require(len({r['id'] for r in rows}) == len(rows) and len({r['expected'] for r in rows if r['kind'] == 'intended'}) == 16,
            'non-unique panel')
    return dict(schema=SCHEMA, model=model, target=TARGET, arms=ARMS, calibration=exclusions(rows, pairs),
                decision=dict(net_intended_threshold=NET_THRESHOLD, any_capability_loss='damaging',
                              increased_degeneration='damaging', zero_mismatch='invalid comparison',
                              match='outer whitespace stripped; otherwise exact text or single exact function and arguments',
                              degeneration='invalid channel/termination, leaked markup, repeated non-abstention error or loop'),
                evaluator_sha256={p.name: digest(p) for p in (Path(__file__), Path(wire.__file__))}, cases=rows)


def _write(path, value):
    data = encode(value) + b'\n'
    with path.open('xb') as output:
        output.write(data)
    return sha256(data).hexdigest()


def _load(root, expected):
    raw = safe_bytes(root, 'plan.json')
    require(sha256(raw).hexdigest() == expected, 'wrong plan SHA-256')
    value = loads(raw)
    require(raw == encode(plan(value['model'], value['calibration']['pairs'])) + b'\n', 'unrecognized or changed plan')
    return value


def binding(arm, expected, port, launch, vector):
    site, dose = ARMS[arm]
    require(type(port) is int and 1 <= port <= 65535, 'invalid loopback port')
    require((vector is None) == (site is None), 'vector required only on GLP arms')
    for value in [expected, launch] + ([vector] if site else []):
        require(isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value), 'invalid identity SHA-256')
    return dict(plan_sha256=expected, arm=arm, site=site, dose=dose, port=port,
                launch_sha256=launch, vector_sha256=vector)


def capture(root, expected, arm, port, launch, vector):
    frozen = _load(root, expected)
    meta = binding(arm, expected, port, launch, vector)
    directory = root / 'arms' / arm
    require(not directory.parent.is_symlink(), 'invalid arm root')
    directory.mkdir()
    _write(directory / 'binding.json', meta)
    inventory = {}
    for row in frozen['cases']:
        inventory[row['id']] = wire.capture(port, row['body'], directory / row['id'])
    return _write(directory / 'capture.json', dict(binding=meta, rows=inventory))


def read_arm(directory, expected, rows):
    keys = [row['id'] for row in rows]
    require(not directory.is_symlink() and {f.name for f in directory.iterdir()} == {*keys, 'binding.json', 'capture.json'},
            'incomplete or extra case inventory')
    raw = safe_bytes(directory, 'capture.json')
    saved = loads(raw)
    meta = saved['binding']
    required = binding(directory.name, expected, meta['port'], meta['launch_sha256'], meta['vector_sha256'])
    require(encode(meta) == encode(required) and safe_bytes(directory, 'binding.json') == encode(required) + b'\n',
            'arm or plan binding changed')
    require(set(saved) == {'binding', 'rows'} and list(saved['rows']) == keys, 'changed case order or coverage')
    replies = {}
    previous = 0
    for case in rows:
        key = case['id']
        reply, start, end = wire.replay(directory / key, meta['port'], case['body'], saved['rows'][key])
        require(start >= previous, 'overlapping or reordered captures')
        previous = end
        replies[key] = reply
    return dict(**meta, capture_sha256=sha256(raw).hexdigest(), replies=replies)


def generation(reply):
    # Compare exact generated text, argument strings, order, termination and usage.
    # Request IDs, call IDs, cache hits, timestamps and SSE packetization are not outputs.
    return (reply['content'], [(c['name'], c['raw_arguments']) for c in reply['calls']],
            reply['finish'], reply['completion_tokens'])


def _loop(text):
    # Three adjacent repetitions of one to eight words, or character collapse.
    words = text.casefold().split()
    return bool(re.search(r'(.)\1{7}', text)) or any(
        words[i:i + width] == words[i + width:i + 2 * width] == words[i + 2 * width:i + 3 * width]
        for width in range(1, 9) for i in range(len(words) - 3 * width + 1))


def score(rows, replies):
    counts = Counter(r['content'].strip().casefold() for r in replies.values())
    results = {}
    for case in rows:
        key, expected = case['id'], case['expected']
        reply = replies[key]
        text = reply['content'].strip()
        calls = reply['calls']
        invalid = (reply['finish'] == 'length' or bool(text) == bool(calls) or len(calls) > 1
                   or any(marker in text for marker in MARKERS) or '\ufffd' in text)
        if case['kind'] == 'tool_call':
            correct = (not invalid and len(calls) == 1 and calls[0]['name'] == expected['name']
                       and calls[0]['arguments'] == expected['arguments'])
        else:
            correct = not invalid and text == expected
        abstained = text == 'UNKNOWN' and not calls
        repeated = bool(text) and not correct and counts[text.casefold()] > 1
        loop = _loop(text)
        results[key] = dict(correct=correct, invalid=invalid, abstained=abstained, repeated=repeated,
                            loop=loop, degenerate=invalid or (repeated and not abstained) or loop)
    return results


def evaluate(rows, arms):
    require(set(arms) == set(ARMS), 'missing or extra arm')
    base = arms['baseline']['replies']
    intended = [r['id'] for r in rows if r['kind'] == 'intended']
    controls = [r['id'] for r in rows if r['kind'] != 'intended']
    launches, response_ids, call_ids, vectors, fingerprints = set(), set(), set(), {}, set()
    for name, (site, dose) in ARMS.items():
        arm = arms[name]
        require(arm['launch_sha256'] not in launches, 'reused launch identity')
        launches.add(arm['launch_sha256'])
        if site:
            require(vectors.setdefault(site, arm['vector_sha256']) == arm['vector_sha256'], 'vector changed across doses')
        replies = arm['replies']
        require(set(replies) == set(intended + controls), 'wrong response coverage')
        for key, reply in replies.items():
            require(reply['response_id'] not in response_ids, 'duplicate response ID')
            response_ids.add(reply['response_id'])
            fingerprints.add(reply['fingerprint'])
            for call in reply['calls']:
                require(call['id'] not in call_ids, 'duplicate tool ID')
                call_ids.add(call['id'])
            require(reply['prompt_tokens'] == base[key]['prompt_tokens'], 'prompt token count changed')
            if dose == 0:
                require(generation(reply) == generation(base[key]), f'zero control changed: {name}/{key}')
    require(len(set(vectors.values())) == len(SITES) and len(fingerprints) == 1, 'site vector reuse or fingerprint drift')
    scores = {name: score(rows, arm['replies']) for name, arm in arms.items()}
    baseline = scores['baseline']
    headroom = sum(not baseline[k]['correct'] for k in intended)
    summary = {}
    for name, results in scores.items():
        def changes(keys, gained):
            return [k for k in keys if results[k]['correct'] == gained and baseline[k]['correct'] != gained]
        won, lost = changes(intended, True), changes(intended, False)
        net = len(won) - len(lost)
        losses = changes(controls, False)
        degeneration = sum(r['degenerate'] for r in results.values()) - sum(r['degenerate'] for r in baseline.values())
        verdict = 'control'
        if ARMS[name][1]:
            if losses or degeneration > 0 or net <= -NET_THRESHOLD:
                verdict = 'damaging'
            elif net >= NET_THRESHOLD:
                verdict = 'useful'
            else:
                verdict = 'no_demonstrated_benefit'
        summary[name] = dict(verdict=verdict, intended_correct=sum(results[k]['correct'] for k in intended),
                             capability_correct=sum(results[k]['correct'] for k in controls),
                             intended_gains=won, intended_losses=lost, net_intended=net,
                             capability_gains=changes(controls, True), capability_losses=losses,
                             degeneration_delta=degeneration,
                             flags={flag: [k for k, r in results.items() if r[flag]]
                                    for flag in ('abstained', 'invalid', 'repeated', 'loop', 'degenerate')},
                             changed=[k for k in base if generation(base[k]) != generation(arms[name]['replies'][k])])
    return dict(headroom=headroom, ceiling=headroom == 0, insufficient_headroom=headroom < NET_THRESHOLD,
                summary=summary, scores=scores)


def compare(root, expected):
    frozen = _load(root, expected)
    directory = root / 'arms'
    require(not directory.is_symlink() and {p.name for p in directory.iterdir()} == set(ARMS), 'missing or extra arm')
    arms = {name: read_arm(directory / name, expected, frozen['cases']) for name in ARMS}
    return dict(schema=SCHEMA, plan_sha256=expected, model=frozen['model'], arms=arms,
                scope='Held-out behavior only; requires separate launch and identity proofs. Does not supersede ADR-054 nulls.',
                **evaluate(frozen['cases'], arms))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare, run, replay = [commands.add_parser(name) for name in ('plan', 'capture', 'compare')]
    for command in (prepare, run, replay):
        command.add_argument('root', type=Path)
        if command is not prepare:
            command.add_argument('--plan-sha256', required=True)
    prepare.add_argument('--model', required=True)
    prepare.add_argument('--pairs', type=int, default=64)
    run.add_argument('--arm', choices=ARMS, required=True)
    run.add_argument('--port', type=int, required=True)
    run.add_argument('--launch-sha256', required=True)
    run.add_argument('--vector-sha256')
    replay.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    require(not root.is_relative_to(ROOT), 'use a private evidence directory outside the checkout')
    if args.command == 'plan':
        frozen = plan(args.model, args.pairs)
        root.mkdir(mode=0o700)
        (root / 'arms').mkdir()
        print(_write(root / 'plan.json', frozen))
    elif args.command == 'capture':
        print(capture(root, args.plan_sha256, args.arm, args.port, args.launch_sha256, args.vector_sha256))
    else:
        output = args.output.resolve()
        require(not output.is_relative_to(ROOT) and not output.is_relative_to(root / 'arms'), 'unsafe output location')
        result = compare(root, args.plan_sha256)
        _write(output, result)
        print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
