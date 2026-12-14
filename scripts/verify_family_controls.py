#!/usr/bin/env python3
"""Authenticate the ADR-069/070 B4 control freeze. No model loading or workflow dispatch."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import zipfile

from family_control_consumers import FAMILIES, consume, fields, lifecycle, native_control, policy, wave
from family_control_probes import TESTS, cli_probes, rust_probes
from graft_probe.build_canary_graft import read_gguf_meta
from verify_qwen38_production_default import canonical, equal, loads, require, sha

ROOT = Path(__file__).resolve().parents[1]
REPO = 'robertelee78/hf2q'
FREEZE = ROOT / 'docs/research/adr069-070-family-controls.json'
DIGEST = '76536684de3173b5ec05ce4cedd2fe8a1526a7cc1c6682e67b549072e6b06666'
PROBE_DIGEST = 'eb70d4b1d3b33a7a4533bb718d19cdb9cd1c04fec85c88d11b77b9adb261be5f'


def prechange(base):
    raw = FREEZE.with_name('adr069-070-prechange-probes.json').read_bytes()
    require(sha(raw) == PROBE_DIGEST, 'pre-change probes changed')
    receipt = loads(raw)
    require(receipt['cut'] == base, 'wrong pre-change cut')
    groups = receipt['probes']
    require(groups.keys() == TESTS.keys() - set(receipt['not_run']), 'missing control group')
    for name, group in groups.items():
        require(group['passed'] == sorted(TESTS[name]), 'changed control selectors: ' + name)
    return receipt


def lock():
    raw = FREEZE.read_bytes()
    require(sha(raw) == DIGEST, 'control freeze changed; use the trusted B4 checkout')
    return loads(raw)


def file_sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def dependency(raw):
    packages = tomllib.loads(raw.decode())['package']
    native, = [p for p in packages if p['name'] == 'mlx-native']
    return fields(native, 'name', 'version', 'source', 'checksum')


def glp29(meta):
    # Validate the actual published vector, not a generated direction or a
    # version-1 family matrix inferred from a future family envelope.
    require(meta['glp.spec_version'] == 1 and meta['glp.mode'] == 'project' and
            meta['glp.hook_point'] == 'ffn_out_pre_residual' and meta['glp.alpha_default'] == 6 and
            meta['glp.base_model'] == 'deepseek-ai/DeepSeek-V4-Flash-0731' and
            meta['glp.base_revision'] == '7872f01b1d1fe23eabc4c98b48bffcef5a386062' and
            meta['glp.content_sha256'] == '15cf61d02399d21c33a19ef4b93d8e2c2a254677dcac0046462d3bfb47c06ab4',
            'published GLP checkpoint/site/mode/dose mismatch')


def rejected(check, *inputs):
    try:
        check(*inputs)
    except ValueError as error:
        return str(error)
    raise ValueError('negative control accepted: ' + check.__name__)


def local(data, story):
    require(dependency((ROOT / 'Cargo.lock').read_bytes()) == data['native'], 'wrong control native pin')
    entry = data['stories'][story]
    adr, = (ROOT / 'docs/adr').glob(f'ADR-{story}-*.md')
    blob = subprocess.check_output(['git', 'hash-object', str(adr)], cwd=ROOT, text=True).strip()
    require(blob == entry['adr_blob'] and file_sha(ROOT / f'docs/research/adr{story}-hub-lock.json') ==
            entry['target_lock_sha256'], 'wrong approved source or B1')
    for name, digest in data['local_sha256'].items():
        require(file_sha(ROOT / name) == digest, 'changed evidence or consumer: ' + name)
    for key, expected in data['glp_ladder'].items():
        path = ROOT / 'scripts/grammar_probe/gate34/ladder' / key
        raw = [(path / f).read_bytes() for f in ('meta.json', 'results.jsonl', 'verdicts.jsonl')]
        meta = loads(raw[0])
        rows, verdicts = [[loads(line) for line in body.splitlines()] for body in raw[1:]]
        require(sha(b''.join(raw)) == expected['bundle_sha256'] and meta['request_errors'] == 0 and
                meta['panel_wall_s'] == expected['panel_wall_s'] and len(rows) == len(verdicts) == expected['rows'] and
                Counter(r['prompt_id'] for r in rows) == Counter(v['prompt_id'] for v in verdicts) and
                Counter(v['output_validity'] for v in verdicts) == expected['validity'], 'changed ladder: ' + key)
    vector = read_gguf_meta(ROOT / 'scripts/grammar_probe/dsv4-glp29-real.gguf')
    glp29(vector)
    s4 = loads((ROOT / 'docs/research/adr066-s4-0731-results.json').read_bytes())
    require(s4['model_sha256'] == data['models']['deepseek']['sha256'] and len(s4['artifact_log_sha256']) == 5
            and s4['served']['ready_after'] is True and s4['served']['fatal_log_signatures'] == 0,
            'S4 mismatch')
    agent = s4['served']['agentic']
    require(agent['tool_semantics_pass'] is True and agent['cached_tokens'] == 6676, 'S4 cache/tool mismatch')
    return {'issue': entry['issue'], 'source': data['base'], 'native': data['native']['version'],
            'glp_rows': sum(item['rows'] for item in data['glp_ladder'].values()),
            'negative': [rejected(glp29, {**vector, key: value}) for key, value in
                         [('glp.mode', 'unrecognized'), ('glp.hook_point', 'attn_out_pre_residual'),
                          ('glp.base_revision', '0' * 40), ('glp.alpha_default', 0)]]}


def gh(*args):
    return subprocess.check_output(['gh', *args], cwd=ROOT)


def api(path):
    return loads(gh('api', f'repos/{REPO}/{path}'))


def published(data):
    for family, (var, *_) in FAMILIES.items():
        model = data['models'][family]
        path, digest = [gh('variable', 'get', f'{var}_MODEL_{suffix}', '-R', REPO).rstrip(b'\n')
                        for suffix in ('PATH', 'SHA256')]
        require(sha(path) == model['path_sha256'] and digest.decode() == model['sha256'], 'variable drift ' + var)
    release = data['release']
    tag = release['tag']
    raw = gh('release', 'download', tag, '-R', REPO, '--pattern', '*.proof.json', '-O', '-')
    proof = loads(raw)
    listing = api('releases/tags/' + tag)
    assets = {asset['name']: asset['digest'] for asset in listing['assets']}
    require(sha(raw) == release['proof_sha256'] and listing['target_commitish'] == proof['source_sha'] ==
            release['source'] and proof['asset']['sha256'] == release['binary_sha256'] and
            proof['verification']['codesign'] == proof['verification']['online_notarization'] == 'accepted' and
            assets[proof['asset']['name']] == 'sha256:' + release['binary_sha256'] and
            assets[f"hf2q-{proof['version']}.crate"] == 'sha256:' + release['crate_sha256'], 'public release mismatch')
    archive = data['studio']
    artifact = api(f"actions/artifacts/{archive['artifact']}")
    require(artifact['digest'] == 'sha256:' + archive['sha256'] and artifact['size_in_bytes'] == archive['bytes'] and
            artifact['workflow_run']['id'] == archive['run'] and artifact['workflow_run']['head_sha'] ==
            archive['subject']['source_sha'], 'Actions evidence identity')
    for link, digest in data['issue_comment_sha256'].items():
        comment = api('issues/comments/' + link.split('-')[-1])
        require(comment['html_url'] == f'https://github.com/{REPO}/issues/{link}' and
                sha(comment['body'].encode()) == digest, 'changed published evidence: ' + link)
    return {'model_variables': 8, 'issue_comments': len(data['issue_comment_sha256']), 'release': tag,
            'archive_expired': artifact['expired']}


def reader(bundle):
    require(len(bundle.namelist()) == len(set(bundle.namelist())), 'duplicate archive entry')
    def read(name):
        require(bundle.getinfo(name).file_size <= 32 * 1024 * 1024, 'oversize receipt: ' + name)
        return bundle.read(name)
    return read


def packed(read, subject):
    """Cross-bind the packed package, registry checksum, lock and metadata bytes."""
    root = 'dependency-provenance/'
    receipt = loads(read(root + 'receipt.json'))
    native = subject['native']
    require(receipt['status'] == 'pass' and receipt['package'] == {
        'name': 'hf2q', 'version': subject['version'], 'source': 'packed-crate',
        'crate_sha256': subject['crate_sha256']
    } and receipt['dependency'] == dict(native, requirement='=' + native['version']), 'package or pin mismatch')
    for key, name in [('cargo_lock', 'Cargo.lock'), ('cargo_metadata', 'cargo-metadata.json')]:
        raw = read(root + name)
        require(receipt['raw'][key] == {'path': name, 'sha256': sha(raw)}, 'packed evidence mismatch: ' + name)
        if key == 'cargo_lock':
            require(dependency(raw) == {k: v for k, v in native.items() if k != 'requirement'}, 'packed lock')
        else:
            package, = [p for p in loads(raw)['packages'] if p['name'] == 'mlx-native']
            require(fields(package, 'name', 'version', 'source') == fields(native, 'name', 'version', 'source'),
                    'packed Cargo resolution')


def historical(path, data):
    authority = data['studio']
    require(path.stat().st_size == authority['bytes'] and file_sha(path) == authority['sha256'], 'wrong Studio archive')
    with zipfile.ZipFile(path) as bundle:
        read = reader(bundle)
        raw = read('manifest.json')
        require(sha(raw) == authority['manifest_sha256'] and
                sha(read('standalone/proof.json')) == authority['proof_sha256'], 'signed candidate/manifest')
        manifest = loads(raw)
        subject = authority['subject']
        packed(read, subject)
        require(manifest['status'] == 'pass' and manifest['profile'] == 'canonical' and
                manifest['phase_ledger']['required_phases'] == authority['phases'] and
                all(manifest[k] == subject[k] for k in ('source_sha', 'crate_sha256', 'binary_sha256',
                                                        'standalone_candidate_run_id', 'version')) and
                manifest['dependency_provenance']['dependency'] == subject['native'] and
                loads(read('qwen38/production-default/benchmark/identity.json'))['hardware'] == subject['host'],
                'wrong gate, subject or host')
        stages = ['build-probe', 'build-debug', 'build-release', 'build-lcp', 'build-fixtures',
                  *authority['phases'], 'finalize']
        for stage in stages:
            end = loads(read(f'.cache-release/attempts/{stage}.end.json'))
            cleanup = end['cleanup']
            require(end['work'] == stage and end['status'] == 'pass' and end['exit_code'] == 0 and
                    0 < end['elapsed_seconds'] < 540 and cleanup['clean'] is True and cleanup['kill_sent'] is False
                    and not cleanup['remaining_listeners'] and not cleanup['remaining_processes'], stage)
        for family, expected in authority['observed'].items():
            require(manifest['receipt_sha256'][family] == authority['receipts'][family] and
                    manifest['families'][family]['status'] == 'pass', family)
            actual = consume(read, family, data['models'][family], subject, expected)
            require(equal(actual, expected), 'consumer mismatch: ' + family)
        native = authority['native_controls']
        for name, observed in native['deepseek'].items():
            require(equal(native_control(read, 'deepseek', name, subject, data['models']['deepseek'],
                                         native['deepseek']), observed), name)
        for family, cell in [('gemma', 'parity'), ('qwen', 'overlap')]:
            native_control(read, family, cell, subject, data['models'][family], native[family])
        # Change actual observed work, not a source-policy fixture. Bypass the
        # outer archive seal here so a hash mismatch cannot satisfy a negative.
        raw = read('qwen38/structured-outputs/server.log')
        model = loads(read('qwen38/model-verification.json'))['path']
        negatives = [rejected(policy, raw.replace(b'qwen38-27b-dflash2-50307d4c', b'qwen36-35b-a3b-dflash2-51ef7b69'),
                              'qwen38', model), rejected(policy, raw.replace(b'dflash2_engaged=true',
                              b'dflash2_engaged=false'), 'qwen38', model)]
        row = loads(read('deepseek/full-context-1/summary.json'))
        negatives.append(rejected(wave, row, 'qwen'))
        row['agents'][2]['continuation_cached_tokens'] -= 1
        negatives.append(rejected(wave, row, 'deepseek'))
        retry = loads(read('qwen/lifecycle/summary.json'))
        retry['unrelated_conversation_cached_tokens'] = 1
        negatives.append(rejected(lifecycle, retry))
        negatives.append(rejected(policy, raw, 'gemma', model))
        negatives.append(rejected(policy, raw.replace(b'HF2Q_QWEN_MOE_BATCHED=unset(default)',
                                                      b'HF2Q_QWEN_MOE_BATCHED=1(profile)'), 'qwen38', model))
        name = 'deepseek/decode-cohort/summary.json'
        summary = loads(read(name))
        summary['parity']['physical_to_logical'].reverse()
        negatives.append(rejected(native_control, lambda path: canonical(summary) if path == name else read(path),
                                  'deepseek', 'decode-cohort', subject, data['models']['deepseek'], native['deepseek']))
        return {'historical_stages': len(stages), 'source': subject['source_sha'], 'negative': negatives}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('story', choices=['069', '070'])
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--github', action='store_true')
    parser.add_argument('--released-cli', type=Path)
    parser.add_argument('--probe', choices=TESTS)
    parser.add_argument('--cli', type=Path, help='metadata-only refusal probes against a built integration CLI')
    args = parser.parse_args()
    data = lock()
    report = {'freeze': local(data, args.story)}
    before = prechange(data['base'])
    report['prechange'] = {'sha256': PROBE_DIGEST, 'not_run': before['not_run']}
    if args.github:
        report['published'] = published(data)
    if args.archive:
        report['hardware_receipts'] = historical(args.archive, data)
    if args.released_cli:
        release = data['release']
        require(file_sha(args.released_cli) == release['binary_sha256'], 'wrong installed binary')
        rows = cli_probes(args.released_cli, True)
        require(sha(canonical(rows)) == release['generate_receipt_sha256'], 'different CLI refusals')
        report['published_cli_refusals'] = list(rows)
    if args.cli:
        report['cli'] = dict(binary_sha256=file_sha(args.cli), refusals=cli_probes(args.cli, False))
        require(report['cli']['refusals'] == before['cli']['refusals'], 'cut CLI refusal drift')
    if args.probe:
        # The joint-decode and Gemma full-input tests require official
        # artifacts. They are not the operator's default release models.
        official = {
            'gemma-cancel-model': ('HF2Q_GEMMA4_GGUF', 'bf65b7e163216885790442d0324839101ba4b5b49f7be4ec0cf3d7c5c538ef53'),
            'qwen36-model': ('HF2Q_QWEN36_GGUF', '815a22cab21649948352c0eea6e9be0d9d15606e2024d86e7bdb71fb9df08220'),
            'qwen38-model': ('HF2Q_QWEN38_GGUF', 'cf0eb0103c1ffe7b3702670aa794a669bafbe328b95e892268305dd87c2c30d7'),
        }
        if args.probe in official:
            env, expected = official[args.probe]
            require(file_sha(Path(os.environ[env])) == expected, 'wrong official artifact')
            report['official_sha256'] = expected
        if args.probe == 'dflash-model':
            for family in ('qwen', 'qwen38'):
                path = Path(os.environ['HF2Q_' + FAMILIES[family][0] + '_GGUF'])
                require(file_sha(path) == data['models'][family]['sha256'], 'wrong Qwen geometry artifact')
        report['rust'] = rust_probes(args.probe)
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        sys.exit('B4 control verification failed: ' + str(error))
