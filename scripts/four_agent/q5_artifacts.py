"""ADR-063 Q5 model/projector identity and the text-only model locator.

Identity never hashes weights inline. For a single file the sha256 comes from the adjacent hf2q
conversion receipt `<artifact>.receipt.json`, field `output.sha256`, accepted only
when that receipt's `output.size` equals the file's size. Otherwise the identity is
size + mtime (plus any operator-provided digest, labeled unverified).

An ADR-066 split artifact binds the descriptor itself and the complete pinned C9a
publication. Only the three small JSON seals are hashed on the model volume;
weight and tensor-evidence digests come from the audit, not a new payload scan.

`hf2q serve` without `--mmproj` automatically loads a sibling projector
(`mmproj*` / `*-mmproj*.gguf`) or one bound by the conversion receipt beside the
text GGUF (src/serve/mod.rs automatic local-path resolution). The launchers'
QWEN38_VISION=off / missing MMPROJ only omit `--mmproj`, so they cannot disable it.
A text-only run therefore serves a hard link of the exact same file from a private
directory that contains nothing else.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct

import q5_case

RECEIPT_SUFFIX = '.receipt.json'
MAX_RECEIPT_BYTES = 1 << 20
INPUT_FILE_LIMIT = 64 << 20  # argv files hashed into the receipt; models are never hashed inline
LOCATOR_DIR = 'text-model'
SPLIT_SUFFIX = '.hf2q.json'
C9A_RESULTS = Path(__file__).resolve().parents[2] / 'docs/research/ADR-066-c9a-1214-lossless-results.json'
C9A_SHA256 = '0fe207be0539c596c8aa83b203682096733ad082eb8f7d45023c37b8fe923e16'


class ArtifactError(ValueError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def input_hashes(plan, output_root):
    """Hash source inputs, never files produced inside the owned run directory."""
    output = os.path.realpath(output_root)
    prefix = os.path.join(output, '')
    argv = plan['serve']['argv'] + (plan['client']['argv'] if plan.get('client') else [])
    if plan.get('client') and plan['client'].get('approval'):
        argv = argv + [plan['client']['approval']['template']]
    inputs, hashed = {}, {}
    artifact = (plan.get('artifact') or {}).get('path')
    for item in argv:
        # The split descriptor has its own bounded, no-symlink reader in artifact_identity.
        if item in inputs or not os.path.isabs(item) or (item == artifact and item.lower().endswith(SPLIT_SUFFIX)):
            continue
        path = os.path.realpath(item)
        if path == output or path.startswith(prefix):
            continue
        if os.path.isfile(item) and os.path.getsize(item) <= INPUT_FILE_LIMIT:
            if path not in hashed:
                hashed[path] = sha256(item)
            inputs[item] = hashed[path]
    return inputs


def file_checks(plan):
    paths = {'binary': plan['binary'], 'serve.argv[0]': plan['serve']['argv'][0]}
    if plan.get('artifact'):
        paths['artifact'] = plan['artifact']['path']
    if plan.get('client'):
        paths['client.argv[0]'] = plan['client']['argv'][0]
        if plan['client'].get('approval'):
            paths['client.approval.template'] = plan['client']['approval']['template']
    return {name: os.path.isfile(path) for name, path in paths.items()}


def _require_split(ok, detail):
    if not ok:
        raise ArtifactError('DeepSeek-V4.1 Flash-1214 C9a: ' + detail)


def _split_file(path, size=None):
    info = path.lstat()
    _require_split(stat.S_ISREG(info.st_mode), f'not a regular file: {path}')
    _require_split(size is None or info.st_size == size, f'wrong size: {path}')
    return {'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns, 'ctime_ns': info.st_ctime_ns,
            'device': info.st_dev, 'inode': info.st_ino}


def _sealed_json(path, digest, size=None):
    record = _split_file(path, size)
    _require_split(0 < record['bytes'] <= 65536, f'invalid metadata length: {path}')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as handle:
        raw = handle.read(record['bytes'] + 1)
    _require_split(len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == digest,
                   f'metadata digest mismatch: {path}')
    return q5_case.loads(raw), record


def _text_identity(shards):
    # Same ordered set encoding as verify_adr066_lossless.text_identity (without its tensor dependencies).
    digest = hashlib.sha256(b'hf2q\0split-gguf-set\0v1\0' + struct.pack('<Q', len(shards)))
    for i, shard in enumerate(shards):
        digest.update(struct.pack('<QQ', i, shard['bytes']))
        digest.update(bytes.fromhex(shard['sha256']))
    return digest.hexdigest()


def _deepseek41_identity(path, provided_sha256):
    descriptor = Path(path)
    _require_split(descriptor.is_absolute() and descriptor.resolve(strict=True) == descriptor,
                   f'unsafe descriptor path: {path}')
    results, _ = _sealed_json(C9A_RESULTS, C9A_SHA256)
    audit, conversion = results['audit'], results['conversion']
    publication = audit['publication']
    generation, profile = publication['generation'], publication['profile']
    digest = publication['descriptor_sha256']
    _require_split(provided_sha256 is None or provided_sha256 == digest, 'provided sha256 contradicts descriptor')
    doc, info = _sealed_json(descriptor, digest)
    members = {row['name']: row for row in publication['members']}
    manifest = members['manifest.hf2q.json']
    receipt = members['manifest.hf2q.json.receipt.json']
    _require_split(doc == {'schema_version': 1, 'kind': 'hf2q.split-gguf.publication', 'generation': generation,
                           'manifest': manifest, 'conversion_receipt': receipt}, 'wrong publication or seals')

    # Never resolve a member path supplied by the descriptor, manifest or receipt.
    leaf = descriptor.name.encode()
    key = hashlib.sha256(b'hf2q\0split-gguf-publication\0v1\0' + struct.pack('<Q', len(leaf)) + leaf).hexdigest()
    root = descriptor.parent / '.hf2q-split-generations' / key / generation
    _require_split(root.resolve(strict=True) == root, f'unsafe generation path: {root}')
    for seal in (manifest, receipt):
        parsed, attrs = _sealed_json(root / seal['name'], seal['sha256'], seal['bytes'])
        seal.update(attrs)
        if seal is manifest:
            model = parsed
        else:
            converted = parsed

    shards = [members[f'model-{i:05}-of-00009.gguf'] for i in range(1, 10)]
    target = _text_identity(shards)
    _require_split(target == publication['text_identity_sha256'], 'wrong ordered shard identity')
    companions = [{'role': role, 'architecture': arch, 'embedding_length': 5120,
                   'target_identity_sha256': target, 'file': members[name]}
                  for role, arch, name in (('vision-projector', 'deepseek41v', 'mmproj.gguf'),
                                           ('dspark-drafter', 'dflash', 'dspark.gguf'))]
    evidence = [members[name] for name in ('dspark.gguf.tensor-conversion.json', 'dspark.source-receipt.json',
                                           'conversion.tensor-receipt.json')]
    _require_split(model == {'schema_version': 1, 'kind': 'hf2q.split-gguf.manifest', 'generation': generation,
                             'profile': profile, 'text': {'architecture': 'deepseek41', 'embedding_length': 5120,
                                                          'identity_sha256': target, 'shards': shards},
                             'companions': companions, 'evidence': evidence}, 'wrong manifest or members')
    source = converted['source']
    _require_split(converted['schema_version'] == 3 and converted['quant_selector'] == profile
                   and source['kind'] == conversion['source_kind'] and len(source['files']) == conversion['source_files']
                   and source['snapshot_sha256'] == conversion['snapshot_sha256']
                   and converted['converter']['git_commit'] == conversion['source']
                   and converted['output'] == {'path': str(root / manifest['name']), 'size': manifest['bytes'],
                                               'sha256': manifest['sha256']}, 'wrong conversion receipt binding')

    for row in (*shards, *(c['file'] for c in companions), *evidence):
        row.update(_split_file(root / row['name'], row['bytes']))
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name.lower().endswith('.gguf'):
                _require_split(entry.name in members, f'unexpected GGUF: {entry.name}')
    total = info['bytes'] + sum(row['bytes'] for row in members.values())
    _require_split(total == publication['bytes'], 'wrong publication size')
    split = {'profile': profile, 'generation': generation, 'root': str(root), 'bytes': total,
             'repo': audit['repo'], 'revision': audit['revision'], 'source_snapshot_sha256': source['snapshot_sha256'],
             'manifest': manifest, 'conversion_receipt': receipt, 'text_identity_sha256': target,
             'shards': shards, 'companions': companions, 'evidence': evidence, 'payloads_hashed_by_supervisor': False}
    return {'path': path, **info, 'sha256': digest, 'provided_sha256': provided_sha256,
            'sha256_source': {'field': 'audit.publication.descriptor_sha256', 'results_sha256': C9A_SHA256},
            'sha256_hashed_by_supervisor': True, 'split': split}


def require_deepseek41_identity(identity):
    """Reject a single-file substitute, incomplete proof or stale frozen split identity."""
    path = (identity or {}).get('path')
    _require_split(isinstance(path, str) and path.endswith(SPLIT_SUFFIX) and 'split' in identity,
                   'expected a split publication identity')
    _require_split(identity == artifact_identity(path, identity.get('provided_sha256')), 'split identity changed')


def artifact_identity(path, provided_sha256=None):
    path = os.fspath(path)
    if path.lower().endswith(SPLIT_SUFFIX):
        try:
            return _deepseek41_identity(path, provided_sha256)
        except (OSError, KeyError, TypeError, q5_case.CaseError) as error:
            raise ArtifactError(f'cannot bind C9a split publication {path}: {error}') from error
    stat = os.stat(path)
    identity = {'path': path, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': None,
                'sha256_source': None, 'provided_sha256': provided_sha256, 'sha256_hashed_by_supervisor': False}
    receipt = path + RECEIPT_SUFFIX
    if os.path.isfile(receipt):
        if os.path.getsize(receipt) > MAX_RECEIPT_BYTES:
            identity['receipt_rejected'] = 'receipt larger than 1 MiB'
        else:
            try:
                with open(receipt, 'rb') as handle:
                    output = json.loads(handle.read()).get('output') or {}
            except (OSError, ValueError, AttributeError) as error:
                output, identity['receipt_rejected'] = {}, 'unreadable receipt: ' + repr(error)
            digest = output.get('sha256')
            if output and output.get('size') != stat.st_size:
                identity['receipt_rejected'] = 'receipt output.size differs from the file size'
            elif isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest):
                identity['sha256'] = digest
                identity['sha256_source'] = {'receipt': receipt, 'field': 'output.sha256',
                                             'receipt_sha256': sha256(receipt),
                                             'receipt_output_path_matches': output.get('path') == path}
            elif 'receipt_rejected' not in identity:
                identity['receipt_rejected'] = 'receipt has no 64-hex output.sha256'
    if provided_sha256:
        if identity['sha256'] and identity['sha256'] != provided_sha256:
            raise ArtifactError(f'provided sha256 {provided_sha256} contradicts {receipt} output.sha256')
        if not identity['sha256']:
            identity['sha256'] = provided_sha256
            identity['sha256_source'] = 'operator-provided, not verified by the supervisor'
    return identity


def projector_candidates(model_path):
    """Projectors hf2q could auto-load beside `model_path` (same name rule as the server)."""
    parent = os.path.dirname(model_path)
    found = []
    for name in sorted(os.listdir(parent)):
        full = os.path.join(parent, name)
        lower = name.lower()
        if full == model_path or not lower.endswith('.gguf') or not os.path.isfile(full):
            continue
        if lower.startswith('mmproj') or '-mmproj' in lower:
            found.append(artifact_identity(full))
    return found


def create_locator(model_path, out):
    """Hard link the exact model into `out/text-model/` (nothing else in that directory)."""
    directory = os.path.join(out, LOCATOR_DIR)
    os.mkdir(directory, 0o700)
    link = os.path.join(directory, os.path.basename(model_path))
    try:
        os.link(model_path, link)
    except OSError as error:
        raise ArtifactError(f'cannot hard link the model into the receipt directory (same volume required): {error}') from error
    source, linked = os.stat(model_path), os.stat(link)
    if (source.st_dev, source.st_ino) != (linked.st_dev, linked.st_ino):
        raise ArtifactError('text-only locator is not the same file')
    if os.listdir(directory) != [os.path.basename(model_path)]:
        raise ArtifactError('text-only locator directory is not private')
    return {'served_path': link, 'directory': directory, 'dev': linked.st_dev, 'ino': linked.st_ino,
            'same_file_as_artifact': True}


def remove_locator(locator):
    """Remove the hard link and anything the server created beside it; never follows links out."""
    removed, errors = [], []
    directory = locator['directory']
    try:
        for name in sorted(os.listdir(directory)):
            full = os.path.join(directory, name)
            try:
                if os.path.isfile(full) and not os.path.islink(full):
                    os.unlink(full)
                    removed.append(name)
                else:
                    errors.append('left non-regular entry: ' + name)
            except OSError as error:
                errors.append(repr(error))
        os.rmdir(directory)
    except OSError as error:
        errors.append(repr(error))
    return {'removed': removed, 'errors': errors, 'directory_removed': not os.path.exists(directory)}
