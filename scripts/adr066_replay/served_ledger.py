"""Bind the served observer to frozen serial request sessions.

ROOT contains session directories numbered from 0. Each contains capture/
and control/ with the binary/model binding, effective props, order and
response files. The capture also contains the scored rows.bin, request
ranges and, only for an initialized session, an unscored cold primer.bin.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

HEADER = struct.Struct('<7I')
MODES = ('last', 'all', 'replay', 'encode', 'draft', 'prompt')
VOCAB = 129280


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unpack(f, end):
    while f.tell() < end:
        magic, kind, at, n, tail, h, vocab = HEADER.unpack(f.read(HEADER.size))
        require(magic == 0x31433747 and kind < len(MODES) and vocab == VOCAB, 'bad trace header')
        require(0 < n <= 1048576 and at <= 1048576 and tail in (0, 128), 'invalid extent')
        require(h == (1, n, 0, 0, n - 1, 0)[kind] and (kind != 4 or n == 6), 'missing scores')
        require(f.tell() + 4 * (n + h * vocab) <= end, 'scores exceed request boundary')
        ids = list(struct.unpack(f'<{n}I', f.read(n * 4)))
        require(max(ids) < VOCAB, 'unknown token')
        offset = f.tell()
        hashes = []
        for _ in range(h):
            raw = f.read(vocab * 4)
            require(len(raw) == vocab * 4, 'short logit row')
            hashes.append(digest(raw))
        yield dict(mode=MODES[kind], at=at, ids=ids, tail=tail, offset=offset, hashes=hashes)
    require(f.tell() == end, 'unaligned capture')


def reconstruct(name, records, usage):
    p, count = usage['prompt_tokens'], usage['completion_tokens']
    cached = usage['prompt_tokens_details']['cached_tokens']
    start = int(bool(records) and records[0]['mode'] == 'replay')
    require(0 <= cached < p and count > 0 and len(records) > start and records[start]['mode'] == 'prompt', name)
    prompt = records[start]['ids']
    require(len(prompt) == p and records[start]['at'] == cached, f'{name}: unmatched prefix')
    if start:
        at = max(cached - 128, 0)
        require(records[0]['at'] == at and records[0]['ids'] == prompt[at:cached], 'invalid sliced replay')
    ids = prompt[:cached]
    targets = {}
    drafts = []
    for j, b in enumerate(records[start + 1:], start=start + 1):
        at, new, mode = b['at'], b['ids'], b['mode']
        require(at <= len(ids), f'{name}: gap before block {j}')
        if mode == 'prompt':
            # The final arm seals the kept suffix and appends a dummy token.
            require(j == len(records) - 1 and at + 1 == len(new) and new[-1] == 0
                    and new[:-1] == ids[:at] and at >= p + count - 1, 'bad sealed prefix')
            del ids[at:]
            continue
        if mode == 'draft':
            drafts.append(j)
            continue
        # The first draw for a prefix remains its score, including a mismatch
        # replacement. A speculative suffix loses its scores on overwrite.
        diff = at
        while diff < min(at + len(new), len(ids)) and ids[diff] == new[diff - at]:
            diff += 1
        if diff < len(ids):
            for i in range(diff + 1, len(ids) + 1):
                targets.pop(i, None)
            drafts = [i for i in drafts if records[i]['at'] <= diff]
        ids[at:] = new
        first = len(ids) - len(b['hashes']) + 1
        for pos in range(max(first, p), min(len(ids) + 1, p + count)):
            targets.setdefault(pos, (j, pos - first))
    require(len(targets) == count and ids[:p] == prompt and len(ids) >= p + count - 1,
            f'{name}: missing positions or changed prompt')
    # Completion count excludes EOS. Keep an evaluated final token and EOS
    # separate: they affect the next cache hit, not this request's scores.
    committed = ids[:p + count - 1]
    forwarded = ids[p + count - 1:p + count + 1]
    keep = [j for j in drafts if records[j]['at'] < len(committed)
            and records[j]['ids'][0] == committed[records[j]['at']]]
    return dict(name=name, prompt=p, count=count, cached=cached, ids=committed,
                forwarded=forwarded, records=records, draft_blocks=keep,
                targets=[targets[pos] for pos in range(p, p + count)])


def semantic(reply):
    choice, = reply['choices']
    message = choice['message']
    require(message['role'] == 'assistant', 'not an assistant response')
    return (choice['finish_reason'], message.get('content'), message.get('reasoning_content'),
            [(t['type'], t['function']) for t in message.get('tool_calls', [])])


def binding(root, capture, policy):
    raw = (root / 'binding.json').read_bytes()
    record = json.loads(raw)
    env = record['env']
    require(bool(env.get('HF2Q_SCORE_FILE')) == capture, 'unexpected observation mode')
    for key, value in policy['reference_env'].items():
        require(env.get(key) == value, 'unexpected reference setting: ' + key)
    props = json.loads((root / 'props.json').read_bytes())
    require(props['settings'] == policy['reference_settings'], 'reference policy changed')
    args = record['cmd']
    require(args.count('--port') == 1, 'missing reference port')
    args[args.index('--port') + 1] = None
    for key in ('HOME', 'TMPDIR', 'HF2Q_SCORE_FILE'):
        env.pop(key, None)
    host = record['preflight']['current_host']
    for key in ('vm_stat', 'swap', 'free_reclaimable_bytes'):
        host.pop(key, None)
    return record, digest(raw)


def controls(root, control, policy):
    active, ref = binding(root, True, policy)
    inactive, check = binding(control, False, policy)
    require(active == inactive, 'control uses a different binary, model, host or settings')
    require((root / 'order.json').read_bytes() == (control / 'order.json').read_bytes(),
            'control request order changed')
    return dict(capture=ref, control=check, binary=active['sha256'])


def validate_reply(root, control, index, usage, original):
    file = f'{index:03}.reply'
    a, b = ((directory / file).read_bytes() for directory in (root, control))
    observed, baseline = json.loads(a), json.loads(b)
    require(observed['usage'] == usage, 'reported token counts changed')
    before = baseline['usage']
    for key in ('prompt_tokens', 'completion_tokens', 'prompt_tokens_details'):
        require(usage[key] == before[key], 'control token count changed')
    require(semantic(observed) == semantic(baseline), 'observer changed response')
    return dict(reply=digest(a), unobserved=digest(b),
                control_cached=before['prompt_tokens_details']['cached_tokens'],
                original=semantic(observed) == semantic(original))


def primer(root, control, case):
    """A concurrent cold initializer is evidence of schedule, not scored rows."""
    path = root / 'primer.bin'
    if not path.exists():
        require(case['cached'] == 0, 'missing cold initializer')
        return []
    p = case['prompt']
    with path.open('rb') as f:
        blocks = list(unpack(f, path.stat().st_size))
    inputs = [s for s in blocks if s['mode'] == 'prompt' and s['at'] == 0]
    if case['records'][0]['mode'] == 'replay':
        # A different cold prompt supplied the immutable global rows. Recreate
        # that exact prefill schedule and replay the cut's own last SWA window.
        # Never certify this as an exact anchor, even if all token IDs agree.
        cut = case['cached']
        require(len(inputs) == 1 and cut >= 128 and cut % 2 == 0, 'wrong slice geometry')
        donor = inputs[0]['ids']
        require(len(donor) > cut and donor[:cut] == case['ids'][:cut], 'wrong slice donor')
        files = [(folder / 'primer0.reply').read_bytes() for folder in (root, control)]
        left, right = map(json.loads, files)
        require(semantic(left) == semantic(right) and left['usage'] == right['usage']
                and left['usage']['prompt_tokens'] == len(donor)
                and left['usage']['prompt_tokens_details']['cached_tokens'] == 0,
                'changed slice initializer')
        at = 0
        for block in blocks[blocks.index(inputs[0]) + 1:]:
            end = at + len(block['ids'])
            require(block['at'] == at and block['ids'] == donor[at:end] and at < end <= len(donor),
                    'donor span mismatch')
            lead = len(donor) - 1
            lead = lead // 512 * 256 if lead >= 4096 else lead
            if end == len(donor):
                require(at == end - 1 and block['mode'] == 'last' and block['tail'] == 0,
                        'missing final donor token')
                case['donor'] = donor
                case['proof']['primer_replies'] = [list(map(digest, files))]
                return []
            require((at, end, block['mode'], block['tail']) in (
                (0, lead, 'encode', 0), (lead, len(donor) - 1, 'last', 128)),
                'unsupported donor schedule')
            at = end
        raise ValueError('incomplete slice initializer')
    require(case['cached'] == p - 1 and case['records'][0]['mode'] == 'prompt',
            'expected an exact pre-final anchor')
    require(len(inputs) == 2 and inputs[0]['ids'] != inputs[1]['ids'], 'bad cold initializer')
    prompt = case['ids'][:p]
    require(inputs[1]['ids'] == prompt, 'primer token mismatch')
    replies = []
    for index in range(2):
        files = [(folder / f'primer{index}.reply').read_bytes() for folder in (root, control)]
        left, right = map(json.loads, files)
        require(semantic(left) == semantic(right) and left['usage'] == right['usage']
                and left['usage']['prompt_tokens_details']['cached_tokens'] == 0,
                'changed initializer reply')
        replies.append(list(map(digest, files)))
    case['proof']['primer_replies'] = replies
    # The other slot may decode between spans. Match entire contiguous ID
    # ranges, never take the other slot's logits as proof for this request.
    at = 0
    widths = []
    for block in blocks[blocks.index(inputs[1]) + 1:]:
        if block['at'] != at or block['mode'] not in ('encode', 'last'):
            continue
        end = at + len(block['ids'])
        require(at < end <= p - 1 and block['ids'] == prompt[at:end], 'primer span mismatch')
        require((block['mode'], block['tail']) == (('last', 128) if end == p - 1 else ('encode', 0)),
                'wrong initializer CED mode')
        widths.append(end - at)
        at = end
        if at == p - 1:
            return widths
    raise ValueError('incomplete initializer')


def ledger(root, control, frozen, fixture, policy):
    pair = controls(root, control, policy)
    order = json.loads((root / 'order.json').read_bytes())
    require(order and len(set(order)) == len(order) and set(order) <= set(frozen), 'coverage changed')
    ranges = (root / 'ranges.jsonl').read_text().splitlines()
    result = []
    with (root / 'rows.bin').open('rb') as f:
        for index, (name, line) in enumerate(zip(order, ranges, strict=True)):
            ref, r = frozen[name], json.loads(line)
            require(r['name'] == name and r['index'] == index and r['start'] == f.tell(), 'bad range')
            require(r['usage']['prompt_tokens'] == ref['P'], f'{name}: changed prompt length')
            directory = (fixture / name).resolve()
            require(directory.is_relative_to(fixture.resolve()), 'invalid case path')
            request = (directory / 'request.http').read_bytes()
            response = (directory / 'response.http').read_bytes()
            require(digest(request) == ref['request'] and digest(response) == ref['response'], 'changed fixture')
            records = list(unpack(f, r['end']))
            row = reconstruct(name, records, r['usage'])
            if name.endswith('/image'):
                body = json.loads(request.split(b'\r\n\r\n', 1)[1])
                row['image'], = [part['image_url']['url'] for m in body['messages'] if isinstance(m['content'], list)
                                 for part in m['content'] if part['type'] == 'image_url']
            reply = validate_reply(root, control, index, r['usage'],
                                   json.loads(response.split(b'\r\n\r\n', 1)[1]))
            row['proof'] = dict(**pair, **reply, request=ref['request'], original_reply=ref['response'])
            row['matches_original'] = reply['original'] and r['usage']['completion_tokens'] == ref['T']
            result.append(row)
        require(not f.read(1), 'unclaimed trace bytes')
    result[0]['primer'] = primer(root, control, result[0])
    return result


def sessions(root, frozen, fixture, policy):
    rows = []
    names = set()
    for index in range(len(frozen)):
        session = root / str(index)
        if not session.exists():
            break
        part = ledger(session / 'capture', session / 'control', frozen, fixture, policy)
        for case in part:
            require(case['name'] not in names, 'duplicate case')
            names.add(case['name'])
            case['session'] = index
            rows.append(case)
    require(names and names == set(frozen), 'incomplete coverage')
    require(len({row['proof']['binary'] for row in rows}) == 1, 'observer changed')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'frozen', 'fixture', 'policy'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    policy = json.loads(args.policy.read_bytes())['primary']
    rows = sessions(args.root, json.loads(args.frozen.read_bytes()), args.fixture, policy)
    data = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    with (args.root / 'teacher.json').open('xb') as out:
        out.write(data)
    print('ledger', digest(data), 'target positions', sum(t['count'] for t in rows),
          'draft positions', 5 * sum(len(t['draft_blocks']) for t in rows))
    differences = [t['name'] for t in rows if not t['matches_original']]
    sliced = [t['name'] for t in rows if t['records'][0]['mode'] == 'replay']
    print('nonmatching original controls', differences, 'approximate sliced restores', sliced)
    if differences:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
