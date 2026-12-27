"""Read one exact frozen M2 input ledger; never select or discard scored rows."""
from array import array
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import sys

VOCAB = 129280
IMAGE_ID = 129264
_SCHEMA = 'hf2q/adr066-m2-frozen-input-ledger-v1'


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def ids_sha256(ids, count=None):
    values = array('I', ids if count is None else islice(ids, count))
    _require(values.itemsize == 4, 'U32 input hashing requires four-byte unsigned int')
    if sys.byteorder != 'little':
        values.byteswap()
    return hashlib.sha256(memoryview(values).cast('B')).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'duplicate input ledger JSON key')
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError('nonfinite input ledger JSON value')


def _positions(value, length):
    _require(type(value) is list and value and
             all(type(p) is int and 1 <= p <= length for p in value) and
             value == sorted(set(value)), 'invalid or reordered scored positions')


def _pass(row):
    _require(type(row) is dict and isinstance(row.get('id'), str) and
             re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', row['id']), 'unsafe or missing pass ID')
    _require(row['kind'] in ('task-fixed-teacher', 'context-end'), 'unsupported frozen pass kind')
    ids = row['ids']
    _require(type(ids) is list and ids and
             all(type(i) is int and 0 <= i < VOCAB for i in ids), 'invalid frozen token IDs')
    _require(type(row['token_count']) is int and row['token_count'] == len(ids) and
             type(row['context']) is int and len(ids) <= row['context'] < 2 ** 31,
             'pass token count or context differs')
    _require(ids_sha256(ids) == row['input_ids_u32le_sha256'], 'pass input hash differs')
    _positions(row['scored_positions'], len(ids))
    if row.get('images'):
        types = row['token_types']
        _require(type(types) is list and len(types) == len(ids) and
                 all(type(t) is int and -1 <= t <= 3 for t in types), 'image type geometry differs')
        covered = [False] * len(ids)
        previous = 0
        for image in row['images']:
            first, stop = image['start'], image['stop']
            _require(type(first) is type(stop) is int and previous <= first < stop <= len(ids),
                     'image span order or geometry differs')
            _require(all(ids[p] == IMAGE_ID and types[p] >= 0 for p in range(first, stop)) and
                     types[first] == 0 and types[stop - 1] == 3, 'image span IDs or boundary types differ')
            covered[first:stop] = [True] * (stop - first)
            previous = stop
        _require(all((types[p] >= 0) == covered[p] and (ids[p] == IMAGE_ID) == covered[p]
                     for p in range(len(ids))), 'image type or placeholder outside frozen span')
    else:
        _require(not row.get('token_types') and IMAGE_ID not in ids, 'unbound image positions')


def image_paths(row, root):
    """Validate bound local assets and return detached absolute image records."""
    result = []
    for image in row.get('images', []):
        name = Path(image['path'])
        _require(not name.is_absolute() and '..' not in name.parts, 'image asset path escapes ledger root')
        path = (root / name).resolve(strict=True)
        _require(path.is_relative_to(root), 'image asset resolves outside ledger root')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        _require(digest == image['sha256'], 'frozen image bytes changed')
        result.append(dict(image, path=str(path)))
    return result


def load(path, *, expected_sha256):
    """Validate internal consistency of the exact expected bytes, not acceptance.

    Optional/not-run cases stay in the returned document and never become
    executable merely because their IDs exist. Only document['passes'] runs.
    """
    _require(isinstance(expected_sha256, str) and re.fullmatch(r'[0-9a-f]{64}', expected_sha256),
             'exact lowercase ledger SHA-256 required')
    path = Path(path).resolve(strict=True)
    with path.open('rb') as stream:
        raw = stream.read((32 << 20) + 1)
    _require(len(raw) <= 32 << 20, 'frozen input ledger exceeds 32 MiB')
    _require(hashlib.sha256(raw).hexdigest() == expected_sha256, 'frozen ledger byte hash differs')
    document = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_nonfinite)
    _require(document['schema'] == _SCHEMA and document['candidate_outputs_observed'] is False,
             'unsupported input ledger or candidate observed before freeze')
    passes, cases = document['passes'], document['cases']
    _require(type(passes) is list and passes and type(cases) is list and cases,
             'empty input or position ledger')
    by_id, unions = {}, {}
    for row in passes:
        _pass(row)
        _require(row['id'] not in by_id, 'duplicate pass ID')
        by_id[row['id']], unions[row['id']] = row, set()
        image_paths(row, path.parent)
    names, prefix_hashes = set(), {}
    for case in cases:
        _require(type(case) is dict and isinstance(case['name'], str) and case['name'] not in names,
                 'duplicate or invalid case name')
        names.add(case['name'])
        _require(case['pass_id'] in by_id, 'case has no containing pass')
        row = by_id[case['pass_id']]
        _require(case['kind'] == row['kind'], 'case workload differs from containing pass')
        count = case['token_count']
        _require(type(count) is int and 0 < count <= len(row['ids']), 'invalid case prefix length')
        key = (case['pass_id'], count)
        if key not in prefix_hashes:
            prefix_hashes[key] = ids_sha256(row['ids'], count)
        _require(case['input_ids_u32le_sha256'] == prefix_hashes[key], 'case is not the exact containing prefix')
        _positions(case['positions'], count)
        unions[case['pass_id']].update(case['positions'])
        if case['kind'] == 'task-fixed-teacher':
            _require(type(case['prompt_tokens']) is type(case['response_positions']) is int and
                     case['positions'] == list(range(case['prompt_tokens'], count + 1)) and
                     len(case['positions']) == case['response_positions'], 'teacher response position missing')
        elif case['kind'] == 'context-end':
            _require(case['positions'] == [count] and count == row['token_count'], 'context end is not scored')
        else:
            raise ValueError('unsupported frozen workload kind')
    _require(all(sorted(unions[key]) == row['scored_positions'] for key, row in by_id.items()),
             'pass drops or adds frozen scored positions')
    counts = document['counts']
    task_cases = [c for c in cases if c['kind'] == 'task-fixed-teacher']
    actual = dict(distinct_task_cases=len(task_cases),
                  task_response_positions=sum(len(c['positions']) for c in task_cases),
                  task_maximal_passes=sum(p['kind'] == 'task-fixed-teacher' for p in passes),
                  task_compute_tokens=sum(p['token_count'] for p in passes if p['kind'] == 'task-fixed-teacher'),
                  context_cases=sum(c['kind'] == 'context-end' for c in cases),
                  active_compute_tokens=sum(p['token_count'] for p in passes))
    _require(all(type(counts[k]) is int and counts[k] == value for k, value in actual.items()),
             'frozen coverage or compute count differs')
    return document


def oracle_case(row, root, *, ledger_sha256):
    """Adapt a validated active pass for text.run without changing its input IDs."""
    case = dict(name=row['id'], workload=row['kind'], ids=row['ids'], positions=row['scored_positions'],
                ledger_sha256=ledger_sha256, pass_id=row['id'])
    if row.get('images'):
        case.update(images=image_paths(row, Path(root).resolve()), token_types=row['token_types'])
    return case
