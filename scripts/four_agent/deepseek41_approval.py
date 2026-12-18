#!/usr/bin/env python3
"""Prepare or check the ADR-066 Flash-1214 N4 client template. Never launches a client or server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import coding_family as family
from q5_artifacts import sha256
import qwen38_n1_process as child
from qwen38_n1_smoke import PREFLIGHT
from qwen38_n1_verdict import FIXTURE_SHA, WORKFLOW, loads, require
import qwen_n4_live_smoke as n4

HERE = Path(__file__).resolve().parent
FAMILY = 'deepseek41'
AUTH_SCHEMA = 'hf2q.deepseek41-n4-preflight.v1'
SANDBOX = Path('/usr/bin/sandbox-exec')


def authorization(path):
    raw = path.read_bytes()
    declared = loads(raw)
    require(isinstance(declared, dict) and set(declared) == {
        'schema', 'approved_by', 'approved', 'sandbox_proof_sha256', 'preflight'} and
        declared['schema'] == AUTH_SCHEMA and declared['approved'] is True and
        isinstance(declared['approved_by'], str) and declared['approved_by'].strip(),
        'explicit named Flash-1214 operating authorization required')
    n4.validate_preflight(declared['preflight'], PREFLIGHT, family=FAMILY)
    return declared, {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
                      'approved_by': declared['approved_by']}


def proof_root(proof, name):
    value = proof.get(name)
    require(isinstance(value, str) and Path(value).is_absolute(), 'missing absolute ' + name)
    root = Path(value).resolve(strict=True)
    require(str(root) == value and root.is_dir(), 'noncanonical ' + name)
    return root


def bindings(checklist, proof_path):
    declared, provenance = authorization(checklist)
    proof_hash = declared['sandbox_proof_sha256']
    proof = child.validate_proof(proof_path, proof_hash)
    sdk = proof_root(proof, 'sdk_root')
    require(sdk.name.endswith('.sdk') and str(sdk).startswith(('/Library/Developer/', '/Applications/')),
            'exact trusted SDK root')
    toolchain = proof_root(proof, 'toolchain_root')
    cargo = toolchain / 'bin/cargo'
    require(cargo.resolve(strict=True) == cargo and cargo.is_file() and os.access(cargo, os.X_OK) and
            sha256(cargo) == proof.get('cargo_sha256'), 'sandbox cargo mismatch')
    require(SANDBOX.is_file() and os.access(SANDBOX, os.X_OK) and
            sha256(SANDBOX) == proof.get('sandbox_exec_sha256'), 'sandbox executable mismatch')
    require(sha256(HERE / 'fixtures/canonical-coding-requests.json') == FIXTURE_SHA, 'canonical fixture drift')
    # Q5 supplies the endpoint, PID, run id and nonce at launch. Its model,
    # interpreter and source substitutions must match this checkout at check time.
    packet = {
        'schema': family.schema(FAMILY, 'coordinator-approval', 4), 'profile': family.profile(FAMILY, 4),
        'family': FAMILY, 'engine_kind': 'hf2q', 'model': family.DEEPSEEK41_MODEL,
        'family_controls': family.DEEPSEEK41_CONTROLS, 'approved': declared['approved'],
        'authorization': provenance, 'python_sha256': sha256(Path(sys.executable).resolve()),
        'sources': {name: sha256(HERE / name) for name in n4.MODULES},
        'agent_template': {
            'preflight': declared['preflight'], 'sandbox_proof_sha256': proof_hash,
            'toolchain': toolchain.name, 'sdk_root': str(sdk), 'cargo_sha256': proof['cargo_sha256'],
            'sandbox_exec_sha256': proof['sandbox_exec_sha256'], 'fixture_sha256': FIXTURE_SHA,
            'workflow_sha256': hashlib.sha256(WORKFLOW.encode()).hexdigest(),
        },
    }
    family.validate_binding(packet, FAMILY, 4)
    return packet, {'HF2Q_Q5_CARGO': str(cargo), 'HF2Q_Q5_TOOLCHAIN': toolchain.name,
                    'HF2Q_Q5_SANDBOX_PROOF': str(proof_path), 'HF2Q_Q5_SANDBOX_PROOF_SHA256': proof_hash}


def run(action, checklist, proof_path, template):
    require(not template.is_symlink(), 'template must not be a symlink')
    template = template.resolve()
    require(not any((parent / '.git').exists() for parent in template.parents), 'private template outside Git required')
    packet, env = bindings(checklist.resolve(strict=True), proof_path.resolve(strict=True))
    if action == 'prepare':
        n4.save_new(template, packet)
    else:
        actual = loads(template.read_bytes())
        # JSON types matter here: True == 1 in Python.
        require(json.dumps(actual, sort_keys=True) == json.dumps(packet, sort_keys=True), 'approval template drift')
    return {**env, 'HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE': str(template)}


def main():
    keys = sorted(family.preflight(n4.preflight(PREFLIGHT), FAMILY))
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        f'Operator/coordinator JSON: schema {AUTH_SCHEMA}, approved_by (name), approved (true), '
        'sandbox_proof_sha256 (reviewed digest), preflight (exactly these keys, each explicitly true): '
        + ', '.join(keys)))
    parser.add_argument('action', choices=('prepare', 'check'))
    parser.add_argument('--authorization', required=True, type=Path)
    parser.add_argument('--sandbox-proof', required=True, type=Path)
    parser.add_argument('--template', required=True, type=Path, help='private file outside Git; prepare requires a new path')
    args = parser.parse_args()
    os.umask(0o077)
    try:
        env = run(args.action, args.authorization, args.sandbox_proof, args.template)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(env, indent=2))


if __name__ == '__main__':
    main()
