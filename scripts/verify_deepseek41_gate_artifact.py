"""Verify the complete Flash-1214 release artifact before launching production/r2c.

Use Python 3.13 with numpy. Requires DEEPSEEK41_MODEL_PATH and every pin
in pins(). This checks published bytes, not source conversion or inference.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

import verify_adr066_lossless as audit


QUALIFICATION = Path(__file__).resolve().parents[1] / 'docs/research/ADR-066-c9a-1214-lossless-results.json'
AUDIT_SHA256 = '7ce8dd50f5cdd168c232fea44aba4567e9eac5db547184c21cac458a6c389c92'


def qualified(path=QUALIFICATION):
    record = audit.load(path.read_bytes())
    result = record['audit']
    canonical = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    audit.require(hashlib.sha256(canonical).hexdigest() == record['audit_sha256'] == AUDIT_SHA256,
                  'wrong Flash-1214 qualification audit')
    return result


def pins(publication):
    members = {row['name']: row['sha256'] for row in publication['members']}
    return {
        'DEEPSEEK41_PROFILE': publication['profile'],
        'DEEPSEEK41_GENERATION': publication['generation'],
        'DEEPSEEK41_MODEL_SHA256': publication['descriptor_sha256'],
        'DEEPSEEK41_MANIFEST_SHA256': members[audit.MANIFEST],
        'DEEPSEEK41_TEXT_SHA256': publication['text_identity_sha256'],
        'DEEPSEEK41_MMPROJ_SHA256': members['mmproj.gguf'],
        'DEEPSEEK41_DSPARK_SHA256': members['dspark.gguf'],
    }


@contextmanager
def verified(env):
    """Keep the audited file identities pinned across both server lifetimes."""
    result = qualified()
    expected = result['publication']
    selectors = pins(expected)
    for key, value in selectors.items():
        audit.require(env.get(key) == value, f'missing or unqualified {key}')
    path = Path(env.get('DEEPSEEK41_MODEL_PATH', ''))
    audit.require(path.is_absolute() and path.is_file(), 'expected absolute DEEPSEEK41_MODEL_PATH file')
    # Reject a different descriptor before following its manifest or hashing the shards.
    size = expected['bytes'] - sum(row['bytes'] for row in expected['members'])
    with audit.Files() as entry, audit.Files() as files:
        descriptor = entry.member(path.parent, path.name, size)
        audit.verify_hash((descriptor, expected['descriptor_sha256'], False))
        tensors, actual = audit.publication(files, path)
        audit.require(actual == expected and len(tensors) == result['output_tensors'],
                      'publication differs from the qualified Flash-1214 generation')

        def check_files():
            files.unchanged()
            entry.unchanged()

        check_files()
        receipt = dict(schema='hf2q.deepseek41.gate-artifact.v1', repo=result['repo'],
                       revision=result['revision'], audit_sha256=AUDIT_SHA256, pins=selectors,
                       members=actual['members'], bytes=actual['bytes'], output_tensors=len(tensors))
        yield receipt, check_files
        check_files()


def verify(env):
    with verified(env) as (receipt, _):
        return receipt


if __name__ == '__main__':
    try:
        print(json.dumps(verify(os.environ), sort_keys=True, indent=2))
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f'Flash-1214 release artifact refused: {exc}')
