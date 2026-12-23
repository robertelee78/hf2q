#!/usr/bin/env python3
"""Replay ADR-069 D3's negative findings. No candidate inference or admission path.

--raw reads the preserved evidence directory. --fetch instead populates a new
one from immutable public URLs (metadata, BF16 headers and AMD's foreign example
only). --oracle names the parent of the two independently frozen B2 captures.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from family_reference_catalog import MAX_HEADER, catalog, decode, fetch
from verify_adr066_reference_lock import normalize_hub, require, verify_bytes
from verify_family_hub import RESEARCH, SOURCES

FIXTURES = Path(__file__).resolve().parent / 'fixtures'
HUB = RESEARCH / 'adr069-hub-lock.json'
PROOF = FIXTURES / 'adr069-draft-authority.json'
DISCOVERY = FIXTURES / 'adr069-draft-discovery.json'
B2 = FIXTURES / 'adr069-oracle-review.json'
WEIGHTS = 'model.safetensors'
AMD = 'amd.taps_think.npz'
# Closed research set, not a registry. A different revision needs a new review.
CANDIDATES = '515e14303257f91fdd498f3b483153f6b9a09b1a3e8244136957c4c8b3cc8970'
CATALOG = '9035861cf5fae5dc86e9b282805a7049699778e146ad63b4cd65a9a2f4d8a569'
DISPOSITIONS = '8df36b3b3bb7d472a2e8e9adfc38c18bf6c3717f414c0480e997f879d69715c1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def pin(entry):
    return entry['repo'] + '@' + entry['revision']


def check_payload(hub, key):
    row = hub[key]
    receipt = decode((RESEARCH / f'adr069-{key}-payload-receipt.json').read_bytes())
    require((row['repo'], row['revision']) == SOURCES['069'][key] and
            pin(row) == pin(receipt) and receipt['proof'] == 'fresh-local-payload-hashes'
            and receipt['lock_sha256'] == sha(HUB.read_bytes()) and row['license'] == 'apache-2.0',
            f'unbound payload: {key}')
    expected = {name: {'size': f['size'], 'git_blob_sha1': f['git_blob_sha1'],
                       'sha256': f.get('sha256', f.get('lfs_sha256'))}
                for name, f in row['files'].items()}
    require(receipt['files'] == expected, f'payload identity mismatch: {key}')


def check_scope(hub, proof):
    candidates = proof['candidates']
    baseline = {pin(r) for r in [hub['radix'], hub['inco'], *hub['excluded']]}
    require(baseline <= candidates.keys() and digest(sorted(candidates)) == CANDIDATES,
            'candidate set changed')
    require(digest({key: row['verdict'] for key, row in candidates.items()}) == DISPOSITIONS,
            'unreviewed candidate disposition')
    require(proof['target']['pin'] == pin(hub['target']) and all(
        hub['target']['files'][name]['sha256'] == value
        for name, value in proof['target']['tokenizer'].items()), 'wrong target/tokenizer')


def check_discovery(proof, snapshot):
    require(snapshot.keys() == proof['discovery'].keys(), 'discovery terms changed')
    for term, pages in snapshot.items():
        start = f'https://huggingface.co/api/models?search={term}&limit=100&expand=sha'
        pins = set()
        require(pages and pages[0]['url'] == start, f'missing initial page: {term}')
        for i, page in enumerate(pages):
            stamp = parsedate_to_datetime(page['date']).strftime('%Y-%m-%dT%H:%M:%SZ')
            require(stamp == proof['discovery_cutoff'], f'wrong discovery cutoff: {term}')
            if i + 1 < len(pages):
                url = pages[i + 1]['url']
                require(url.startswith(start + '&cursor=') and page['link'] == [f'<{url}>; rel="next"'],
                        f'broken discovery cursor: {term}')
            else:
                require(not page['link'], f'unread discovery page: {term}')
            body = page['body']
            hits = sorted(row['id'] + '@' + row['sha'] for row in body)
            require(sha(json.dumps(body, separators=(',', ':')).encode()) == page['body_sha256']
                    and digest(hits) == page['pins_sha256'], f'discovery page drift: {term}')
            require(len(hits) == len(set(hits)) and pins.isdisjoint(hits),
                    f'duplicate discovery hit: {term}')
            pins.update(hits)
        require([len(pins), digest(sorted(pins))] == proof['discovery'][term],
                f'incomplete discovery set: {term}')
        require(pins <= proof['candidates'].keys(), f'undisposed discovery hit: {term}')


def check_evaluation_tokenizer(files, provider, tokenizer):
    for name in tokenizer:
        matches = files[name]['git_blob_sha1'] == provider[name]['git_blob_sha1']
        require(matches == (name in ('tiktoken.model', 'tokenizer_config.json')),
                'evaluation tokenizer provenance changed')


def check_catalog(tensors):
    # Includes every name, dtype, shape and data span. The two headers differ
    # only outside this map; do not infer weight identity from its equality.
    require(digest(tensors) == CATALOG, 'wrong BF16 draft catalog')


def check_taps(tensors):
    require(tensors['2.post'] == tensors['3.input'] and
            tensors['tap.next'] == tensors['3.attn.mixed'] and
            len({tensors['tap.' + k][2] for k in ('mean', 'final', 'next')}) == 3,
            'B2 tap boundary or transform collapsed')


def oracle_witnesses(oracle, proof, revision):
    review = decode(B2.read_bytes())
    require(review['target'] == revision and review['two_processes_byte_identical'], 'unbound B2')
    runs = [oracle / 'a', oracle / 'b']
    for name, expected in proof['oracle'].items():
        require(not (runs[0] / name).samefile(runs[1] / name), 'same B2 artifact twice')
        for run in runs:
            with (run / name).open('rb') as f:
                require(hashlib.file_digest(f, 'sha256').hexdigest() == review['artifact_sha256'][name],
                        f'B2 artifact differs: {name}')
                f.seek(0)
                size = int.from_bytes(f.read(8), 'little')
                require(0 < size <= MAX_HEADER, 'invalid B2 header')
                header = decode(f.read(size))
                for key, witness in expected.items():
                    item = header[key]
                    lo, hi = item['data_offsets']
                    f.seek(8 + size + lo)
                    require([item['dtype'], item['shape'], sha(f.read(hi - lo))] == witness,
                            f'wrong B2 capture: {name}/{key}')
    check_taps(proof['oracle']['bf16.prefill.safetensors'])
    real = proof['oracle']['real.safetensors']
    require(real['3.post'] == real['mtp.capture'] and real['mtp.capture'][1] == [1, 1, 8192]
            and real['3.attn.mixed'][1] == [1, 1, 2048], 'wrong real-shape MTP handoff')


class Evidence:
    def __init__(self, directory, online):
        self.directory = directory
        self.online = online
        if online:
            directory.mkdir()

    def read(self, name, url, limit, *, extent=None):
        require(Path(name).name == name and name not in ('.', '..'), 'invalid evidence member')
        path = self.directory / name
        if self.online:
            data = fetch(url, limit, extent=extent)
            with path.open('xb') as f:
                f.write(data)
            return data
        with path.open('rb') as f:
            data = f.read(limit + 1)
        require(len(data) <= limit, f'oversized evidence: {name}')
        return data

    def publication(self, filename, key, expected):
        repo, revision = key.split('@')
        url = f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true'
        info = decode(self.read(filename, url, 350_000))
        files = normalize_hub(info, revision)
        require(info['id'] == repo and digest(files) == expected, f'publication drift: {key}')
        return files, info.get('cardData') or {}

    def candidate(self, item, baseline):
        key, expected = item
        repo, revision = key.split('@')
        stem = repo.split('/')[0] if key in baseline else revision
        files, card = self.publication(stem + '.hub.json', key, expected['catalog'])
        require(len(files) == expected['files'] and expected['license'] == card.get('license')
                and expected['base'] == card.get('base_model'), f'license or base drift: {key}')
        tokens = sorted(n for n in files if re.search(
            r'tokeniz|tiktoken|encoding_qwen|chat_template|vocab[.]json|vocab.*_ids[.]txt|'
            r'merges[.]txt|shortlist.*npy', n, re.I))
        require(tokens == expected.get('tokenizer_members', []), f'tokenizer inventory: {key}')
        if key in baseline:
            # B1 also adds its own measured SHA-256 to certain Hub rows.
            locked = {n: {k: v for k, v in f.items() if k != 'sha256'}
                      for n, f in baseline[key]['files'].items()}
            require(files == locked, f'B1 member mismatch: {key}')
        for member, suffix in [('README.md', 'card'), ('config.json', 'config')]:
            if member not in files:
                continue
            file = stem + '.' + (member if key in baseline else suffix)
            url = f'https://huggingface.co/{repo}/resolve/{revision}/{member}'
            data = self.read(file, url, 160_000)
            verify_bytes(data, files[member], member)
            if member == 'config.json':
                config = decode(data)
                taps = (config.get('dflash_config') or {}).get('target_layer_ids')
                if key not in baseline:
                    require(taps == expected.get('tap_ids'), f'tap order changed: {key}')
                if key in baseline and 'descriptor' in baseline[key]:
                    require(config == baseline[key]['descriptor'], f'wrong descriptor: {key}')

    def header(self, key, row):
        expected = row['headers'][WEIGHTS]
        size = row['files'][WEIGHTS]['size']
        length = expected['header_bytes']
        url = f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{WEIGHTS}"
        raw = self.read(key + '.header', url, length, extent=(8, length + 7, size))
        summary, tensors = catalog(raw, size)
        require(summary == {k: v for k, v in expected.items() if k != 'http_206'},
                f'header not bound to B1: {key}')
        check_catalog(tensors)

    def source(self, item):
        name, row = item
        url = row['url']
        require(re.fullmatch(r'https://(?:raw[.]githubusercontent[.]com/[^/]+/[^/]+|'
                             r'huggingface[.]co/[^/]+/[^/]+/resolve)/[0-9a-f]{40}/.+', url),
                f'unpinned source: {name}')
        # Some cited excerpts are from the candidate documents just verified.
        if self.online and (self.directory / name).is_file():
            data = (self.directory / name).read_bytes()
        else:
            data = self.read(name, url, 3_300_000 if name == AMD else 300_000)
        require(sha(data) == row['sha256'], f'source digest: {name}')
        if 'lines' in row:
            lines = data.decode().splitlines()
            for start, quote in row['lines'].items():
                i = int(start) - 1
                require(lines[i:i + quote.count('\n') + 1] == quote.split('\n'),
                        f'source excerpt: {name}:{start}')
        if name == AMD:
            # Observe foreign export shapes, never deserialize or execute a model.
            with ZipFile(BytesIO(data)) as archive:
                result = {}
                for info in archive.infolist():
                    with archive.open(info) as f:
                        result[info.filename] = [info.file_size, f.read(128)[10:].decode().strip()]
                return result


def replay(raw, oracle):
    data = PROOF.read_bytes()
    proof = decode(data)
    hub = decode(HUB.read_bytes())
    check_scope(hub, proof)
    check_catalog(proof['catalog'])
    require(sha(data) == '92fc3a9f633a69e7d3ff8b3f20b7c56afefca970bb29f9e9410acd37a57a78d0',
            'changed D3 evidence; independent review required')
    for name, expected in proof['bindings'].items():
        root = FIXTURES if name in (B2.name, DISCOVERY.name) else RESEARCH
        data = (root / name).read_bytes()
        require(sha(data) == expected, f'changed reference: {name}')
        if name == DISCOVERY.name:
            check_discovery(proof, decode(data))
    for key in ('target', 'radix', 'inco'):
        check_payload(hub, key)
    oracle_witnesses(oracle, proof, hub['target']['revision'])
    for key in ('radix', 'inco'):
        raw.header(key, hub[key])
    baseline = {pin(r): r for r in [hub['radix'], hub['inco'], *hub['excluded']]}
    for file, (key, identity) in proof['lineage'].items():
        files, _ = raw.publication(file, key, identity)
        if file == 'radix.target.json':
            check_evaluation_tokenizer(files, hub['target']['files'], proof['target']['tokenizer'])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(lambda item: raw.candidate(item, baseline), proof['candidates'].items()):
            pass
        foreign = [value for value in pool.map(raw.source, proof['sources'].items()) if value]
    require(foreign == [proof['amd_foreign_capture']], 'AMD archive inventory differs')
    return {'target': proof['target'], 'verdicts': Counter(v['verdict'] for v in proof['candidates'].values()),
            'discovery_cutoff': proof['discovery_cutoff'], 'discovery': proof['discovery'],
            'pinned_sources': len(proof['sources']), 'catalog_per_bf16_draft': len(proof['catalog']),
            'b2_control': 'two captures; three distinct tiny taps, separate real-shape MTP',
            'authority': 'no exact-target paired export established; no candidate graph executed',
            'admitted': []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--raw', type=Path)
    mode.add_argument('--fetch', type=Path)
    parser.add_argument('--oracle', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(Evidence(args.raw or args.fetch, bool(args.fetch)), args.oracle), indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f'D3 evidence refused: {error}')
