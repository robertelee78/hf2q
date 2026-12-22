#!/usr/bin/env python3
"""Match the small local smoke record to the exact downloaded signed candidate."""
import hashlib
import json
from pathlib import Path
import re
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def record(path):
    value = json.loads(Path(path).read_text())
    require(set(value) == {'candidate_run_id', 'source_sha', 'version', 'binary_sha256'}, 'invalid tested-artifact fields')
    for field, pattern in (('candidate_run_id', r'[1-9][0-9]*'), ('source_sha', r'[a-f0-9]{40}'),
                           ('version', r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)'),
                           ('binary_sha256', r'[a-f0-9]{64}')):
        require(isinstance(value[field], str) and re.fullmatch(pattern, value[field]), 'invalid ' + field)
    return value


def candidate(root):
    root = Path(root)
    identity = record(root / 'candidate.json')
    proof = json.loads((root / 'signed/proof.json').read_text())
    require(identity['source_sha'] == proof['source_sha'] and identity['version'] == proof['version'] and
            identity['binary_sha256'] == proof['asset']['sha256'] == sha256(root / 'signed/hf2q-aarch64-apple-darwin'),
            'signed candidate identity changed')
    return identity


def verify(path, root):
    tested, actual = record(path), candidate(root)
    for field in actual:
        require(tested[field] == actual[field], 'tested artifact differs from candidate: ' + field)
    return actual


if __name__ == '__main__':
    try:
        require(len(sys.argv) in (2, 3), 'usage: verify_tested_artifact.py RECORD [VERIFIED_CANDIDATE_DIRECTORY]')
        value = verify(sys.argv[1], sys.argv[2]) if len(sys.argv) == 3 else record(sys.argv[1])
        print(json.dumps(value, separators=(',', ':')))
    except (ValueError, TypeError, KeyError, OSError) as error:
        print('tested artifact: ' + str(error), file=sys.stderr)
        sys.exit(1)
