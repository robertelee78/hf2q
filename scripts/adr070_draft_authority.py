#!/usr/bin/env python3
"""Replay ADR-070 D2a's closed negative investigation, never an admission path.

--fetch populates a new external directory. --raw verifies it offline. Only
publisher metadata, text, headers and five bounded BF16 ranges are read.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch

from adr069_draft_authority import Evidence, check_discovery, digest, pin, sha
from adr070_oracle.common import compare, summary
from adr070_oracle.external import SITES, probes
from family_reference_catalog import catalog, decode
from verify_adr066_reference_lock import require, verify_bytes
from verify_family_hub import RESEARCH, SOURCES

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'scripts/fixtures'
PROOF = FIXTURES / 'adr070-draft-authority.json'
SEAL = 'ae42b27a7f6e955a5ff13172548c6e9abd9de7f9ad954231f9f03fa4a7c14e52'
WEIGHTS = {'target': 'model-00001-of-00001.safetensors', 'inco': 'model.safetensors'}


def check_contract(proof, hub, receipt, b2, gates):
    h, d = hub['target'], hub['inco']
    target, draft = proof['target'], proof['draft']
    for key, expected in [('target', target), ('inco', draft)]:
        row = hub[key]
        require((row['repo'], row['revision']) == SOURCES['070'][key]
                and pin(row) == expected['pin'], f'wrong {key} revision')
    require(pin(receipt) == target['pin'] == gates['control']['target']
            and receipt['proof'] == 'fresh-local-payload-hashes'
            and receipt['lock_sha256'] == proof['bindings']['adr070-hub-lock.json'],
            'unbound target receipt')
    for name, value in target['tokenizer'].items():
        require(value == h['files'][name]['sha256'] == receipt['files'][name]['sha256'],
                f'wrong tokenizer: {name}')
    main = WEIGHTS['target']
    require(target['weights_sha256'] == h['files'][main]['lfs_sha256']
            == receipt['files'][main]['sha256'], 'wrong target/head checkpoint')
    require(d['license'] == draft['license'] == 'apache-2.0'
            and d['base_model'] == draft['declared_base'] == [h['repo']]
            and d['files'][WEIGHTS['inco']]['lfs_sha256'] == draft['weight_lfs'],
            'wrong D publication')
    require(d['training_reference']['training_commit'] is None and d['export_reference'] is None
            and all(x is None for x in draft['authority'].values()), 'unreviewed training authority')
    cfg = draft['descriptor']
    require(cfg == d['descriptor'], 'wrong D descriptor')
    sites = proof['runtime_hypothesis']
    require(sites['ordered_sites'] == [list(s) for s in SITES]
            and all(b2['visits'][i] == [p, cycle, slot] for i, p, cycle, slot in SITES),
            'wrong tap/pass/slot')
    require(sites['transform'] == 'visit-input live partial before depth/message'
            and sites['terminal'] == [48, 'final depth then learned norm'], 'wrong depth or terminal')
    require(cfg['dflash_config']['target_layer_ids'] == [s[0] for s in SITES] + [48]
            and sites['dtype'] == 'BF16' and sites['layout'] == ['tokens', 4 * cfg['hidden_size']],
            'wrong tap order or packing')
    require(all(row['verdict'] in ('incompatible', 'inconclusive-unadmitted')
                for row in proof['candidates'].values()), 'unreviewed compatibility')


def records():
    data = PROOF.read_bytes()
    require(sha(data) == SEAL, 'changed D2a evidence; independent review required')
    proof = decode(data)
    bound = {}
    for name, expected in proof['bindings'].items():
        directory = FIXTURES if name in ('adr070-oracle.json', 'adr070-gates.json',
                                         'adr070-draft-discovery.json') else RESEARCH
        data = (directory / name).read_bytes()
        require(sha(data) == expected, f'changed reference: {name}')
        bound[name] = decode(data)
    hub = bound['adr070-hub-lock.json']
    b2 = bound['adr070-oracle.json']
    check_contract(proof, hub, bound['adr070-target-payload-receipt.json'], b2, bound['adr070-gates.json'])
    pages = bound['adr070-draft-discovery.json']
    check_discovery(proof, pages)
    require({r['id'] + '@' + r['sha'] for group in pages.values() for page in group
             for r in page['body']} == proof['candidates'].keys(), 'unbound candidate')
    return proof, hub, b2


def publications(raw, proof, hub):
    d, h = hub['inco'], hub['target']
    files, card = raw.publication('target.hub.json', pin(h), proof['target']['catalog'])
    require(card['license'] == h['license'], 'wrong target license')
    for name, (key, expected) in proof['lineage'].items():
        lineage, _ = raw.publication(name, key, expected)
        if name == 'redhat.target.json':
            require(files.keys() == lineage.keys() and
                    {k for k in files if files[k] != lineage[k]} == {'README.md'},
                    'Red Hat verifier lineage changed')
    url = f"https://huggingface.co/api/models/{d['repo']}/commits/{d['revision']}"
    history = decode(raw.read('inco.commits', url, 150_000))
    require([{k: row[k] for k in ('id', 'title', 'message', 'date')} for row in history]
            == proof['history'], 'D mirror history changed')

    def candidate(item):
        key, expected = item
        raw.candidate(item, {pin(d): d})
        # Speculators stores capture ids outside dflash_config. Include the
        # alternate verifier and the two foreign-width findings explicitly.
        reason = expected['reason']
        if reason in ('redhat-unpinned-training-patches', 'foreign-width6144', 'foreign-varloop'):
            cfg = decode((raw.directory / (key.split('@')[1] + '.config')).read_bytes())
            require(cfg.get('aux_hidden_state_layer_ids') == expected.get('aux_ids'),
                    f'auxiliary captures changed: {key}')
            if reason == 'foreign-width6144':
                layer = cfg.get('transformer_layer_config', cfg)
                taps = expected.get('tap_ids') or expected['aux_ids']
                require(layer['hidden_size'] == 6144 and max(taps) > 48, f'foreign width: {key}')
            if reason == 'foreign-varloop':
                require(expected['base'] == 'thinkingmachines/TML-d24-varloop-research'
                        and expected['tap_ids'] == [2, 31, 36, 41, 46], f'foreign training base: {key}')

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(candidate, proof['candidates'].items()):
            pass
        for _ in pool.map(raw.source, proof['sources'].items()):
            pass
    # The card and config were also checked as members by Evidence.candidate.
    for name in ('README.md', 'config.json', d['runtime_reference']):
        verify_bytes((raw.directory / ('incoai.' + name)).read_bytes(), d['files'][name], name)
    data = (raw.directory / 'target.config.json').read_bytes()
    verify_bytes(data, h['files']['config.json'], 'H config')
    text = decode(data)['text_config']
    require(text['unpadded_vocab_size'] == proof['target']['valid_vocab'] and
            text['vocab_size'] == proof['target']['padded_vocab'] == proof['draft']['descriptor']['vocab_size'],
            'wrong head trim')


def read_header(raw, key, row):
    name = WEIGHTS[key]
    expected = row['headers'][name]
    size = row['files'][name]['size']
    length = expected['header_bytes']
    url = f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{name}"
    data = raw.read(key + '.header', url, length, extent=(8, length + 7, size))
    info, tensors = catalog(data, size)
    require(info == {k: v for k, v in expected.items() if k != 'http_206'}, f'wrong {key} header')
    return tensors


def read_samples(raw, proof, hub):
    headers = {key: read_header(raw, key, hub[key]) for key in WEIGHTS}
    require(digest(headers['inco']) == proof['draft']['tensor_catalog'], 'wrong D tensor catalog')
    for name, expected in proof['target']['head'].items():
        require(headers['target'][name] == expected, f'wrong head identity: {name}')
    weights = {}
    for name, sample in proof['samples'].items():
        key = sample['owner']
        row, filename = hub[key], WEIGHTS[key]
        tensor = headers[key][name]
        count, width = tensor['shape']
        n = sample['rows']
        require(tensor['dtype'] == 'BF16' and 0 < n <= count, f'invalid sample: {name}')
        start = 8 + row['headers'][filename]['header_bytes'] + tensor['data_offsets'][0]
        length = 2 * n * width
        extent = (start, start + length - 1, row['files'][filename]['size'])
        require(list(extent) == sample['range'], f'wrong tensor extent: {name}')
        url = f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{filename}"
        data = raw.read(name, url, length, extent=extent)
        require(sha(data) == sample['sha256'], f'wrong BF16 rows: {name}')
        # Widen the BF16 bits exactly; no pickle or foreign module loading.
        words = np.frombuffer(data, '<u2').reshape(n, width)
        weights[name] = torch.from_numpy(np.left_shift(words, 16, dtype='<u4').view('<f4'))
    return weights


def replay(raw, dump=None, consumer=None):
    proof, hub, b2 = records()
    publications(raw, proof, hub)
    tape = probes(b2, read_samples(raw, proof, hub))
    expected = proof['diagnostic']
    compare(expected['digests'], summary(tape), 'D2a')
    for key, values in expected['witnesses'].items():
        compare(values, tape[key].tolist(), key)
    if consumer:
        with np.load(consumer, allow_pickle=False) as other:
            compare(tape, other, 'consumer')
    if dump:
        with dump.open('xb') as output:
            np.savez(output, **tape)
    return {'target': proof['target']['pin'], 'draft': proof['draft']['pin'],
            'cutoff': proof['discovery_cutoff'], 'sources': len(proof['sources']),
            'verdicts': Counter(row['verdict'] for row in proof['candidates'].values()),
            'D': proof['candidates'][proof['draft']['pin']]['verdict'],
            'missing': list(proof['draft']['authority']), 'applicability': proof['applicability'],
            'diagnostic_only': expected['witnesses'], 'admitted': []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--raw', type=Path)
    mode.add_argument('--fetch', type=Path)
    parser.add_argument('--dump', type=Path, help='new external NPZ of diagnostic tensors')
    parser.add_argument('--compare', type=Path, help='check an independent diagnostic tape bitwise')
    args = parser.parse_args()
    if any(path and path.resolve().is_relative_to(ROOT) for path in (args.fetch, args.dump)):
        parser.error('evidence belongs outside this checkout')
    raw = Evidence(args.raw or args.fetch, bool(args.fetch))
    print(json.dumps(replay(raw, args.dump, args.compare), indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f'D2a evidence refused: {error}')
