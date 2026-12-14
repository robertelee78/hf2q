#!/usr/bin/env python3
"""ADR-070 N4: test a packed hf2q and the exact registry library it used.

Run from a clean commit on a reserved Mac, with HF2Q_INKLING_SOURCE and
ADR070_TAPE pointing to H and the B2 control.npz. Requires Cargo, gh, curl,
jq, Python 3.12+ and the B2 Python environment. The output directory must not exist.
Keep the raw logs on failure; only a complete comparison emits closure.json.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
VERIFY = ['bash', ROOT / 'scripts/verify_release_dependency_provenance.sh']
REPO = 'robertelee78/mlx-native'
SUITES = {'storage': 6, 'activation': 7, 'expert': 12, 'moe': 1, 'state': 10}
ORIGINS = ('runtime_source', 'precompiled_metallib')


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def publication(pin):
    def api(route):
        return json.loads(subprocess.check_output(['gh', 'api', f'repos/{REPO}/{route}']))

    version = pin['version']
    tag = 'v' + version
    release = api('releases/tags/' + tag)
    require(release['tag_name'] == tag and not release['draft'] and not release['prerelease'], tag)
    commit = api('commits/' + tag)['sha']
    index = subprocess.check_output(['curl', '-fsSL', 'https://index.crates.io/ml/x-/mlx-native'])
    entry, = (r for r in map(json.loads, index.splitlines()) if r['vers'] == version)
    require(entry['name'] == 'mlx-native' and entry['yanked'] is False and
            entry['cksum'] == pin['checksum'], 'registry identity mismatch')
    merges = {}
    for story, pr in [('N1', 248), ('N2', 256), ('N3', 253), ('G1', 268)]:
        change = api(f'pulls/{pr}')
        merge = change['merge_commit_sha']
        require(change['merged'] and change['base']['ref'] == 'main' and
                api(f'compare/{merge}...{commit}')['status'] in ('ahead', 'identical'),
                f'{tag} does not contain {story}')
        merges[story] = dict(url=change['html_url'], head=change['head']['sha'], merge=merge)
    return dict(pin=pin, tag=tag, commit=commit, release=release['html_url'], merges=merges)


def build(out, tmp, env, release):
    # No workspace config, user patch, target cache or inherited Rust flags.
    home, target = tmp / 'home', tmp / 'target'
    home.mkdir()
    target.mkdir()
    env.update(CARGO_HOME=str(home), CARGO_TARGET_DIR=str(target), MACOSX_DEPLOYMENT_TARGET='14.0')
    version = tomllib.loads((ROOT / 'Cargo.toml').read_text())['package']['version']
    pkg = tmp / f'hf2q-{version}'
    with (out / 'build.log').open('w') as log:
        subprocess.run(['cargo', 'package', '--locked', '--no-verify'], cwd=ROOT,
                       env=dict(env, CARGO_TARGET_DIR=str(tmp / 'archive'), CARGO_HOME=str(tmp / 'pack-home')),
                       stderr=log, check=True)
        crate = tmp / 'archive/package' / (pkg.name + '.crate')
        with tarfile.open(crate) as archive:
            archive.extractall(tmp, filter='data')
        require(not any(home.iterdir()), 'Cargo home not fresh')
        subprocess.run([*VERIFY, 'check-build-root', pkg, ROOT, home, target], env=env, check=True)
        subprocess.run([*VERIFY, 'check-build-env', home, target], env=env, check=True)
        raw = tmp / 'metadata.json'
        with raw.open('w') as f:
            subprocess.run(['cargo', 'metadata', '--locked', '--format-version=1'], cwd=pkg,
                           env=env, stdout=f, stderr=log, check=True)
        evidence = out / 'provenance'
        evidence.mkdir()
        subprocess.run([*VERIFY, 'capture', pkg, raw, evidence, ROOT, home, target, 'true', 'true', sha(crate)],
                       env=env, check=True)
        subprocess.run([*VERIFY, 'verify', evidence, pkg / 'Cargo.lock'], env=env, check=True)
        pin = release['pin']
        metadata = json.loads(raw.read_bytes())
        native, = (p for p in metadata['packages'] if p['name'] == 'mlx-native')
        node, = (n for n in metadata['resolve']['nodes'] if n['id'] == native['id'])
        source = Path(native['manifest_path']).resolve().parent
        require(source.is_relative_to(home / 'registry/src') and native['source'] == pin['source'] and
                native['version'] == pin['version'], 'not the pinned registry source')
        cached = home / 'registry/cache' / source.parent.name / (source.name + '.crate')
        require(sha(cached) == pin['checksum'], 'cached crate checksum mismatch')
        require(vcs(source) == release['commit'], 'tag and registry VCS disagree')
        messages = out / 'artifacts.jsonl'
        with messages.open('w') as f:
            subprocess.run(['cargo', 'test', '--no-run', '--offline', '--release', '--locked',
                            '--bin', 'hf2q', '--message-format=json'], cwd=pkg, env=env,
                           stdout=f, stderr=log, check=True)
    return pkg, source, linkage(messages, native, node, target)


def vcs(directory):
    git = json.loads((directory / '.cargo_vcs_info.json').read_bytes())['git']
    require(not git.get('dirty'), f'dirty package {directory}')
    return git['sha1']


def linkage(messages, native, node, target):
    # The graph also contains a different sha2 and a host-build bytemuck.
    dependencies = {d['name']: d['pkg'] for d in node['deps']}
    required = {'metal', 'mlx_native', 'bytemuck', 'hex', 'sha2', 'half', 'safetensors', 'serde_json'}
    libraries = {}
    binaries = []
    with messages.open() as f:
        for event in map(json.loads, f):
            if event['reason'] != 'compiler-artifact':
                continue
            name = event['target']['name']
            if name == 'hf2q' and event['executable'] and event['profile']['test']:
                binaries.append(Path(event['executable']))
            if name not in required:
                continue
            if name != 'mlx_native' and (event['package_id'] != dependencies[name] or
                                         event['profile']['opt_level'] == '0'):
                continue
            for path in map(Path, event['filenames']):
                if path.suffix != '.rlib' or path.parent != target / 'release/deps':
                    continue
                if name == 'mlx_native':
                    require(event['package_id'] == native['id'] and event['manifest_path'] == native['manifest_path'],
                            'compiled library differs from resolver')
                require(name not in libraries, f'ambiguous {name} linkage')
                libraries[name] = path
    binary, = binaries
    require(binary.parent == target / 'release/deps' and libraries.keys() == required,
            f'missing linked consumer inputs: {required - libraries.keys()}')
    return binary, libraries


def compile_suites(out, tmp, source, libraries, env):
    # Public contracts, including the ignored hardware replays, are compiled
    # from the authenticated archive. Never build another native library.
    deps = ['-L', 'dependency=' + str(libraries['mlx_native'].parent)]
    for name, path in libraries.items():
        deps.extend(['--extern', f'{name}={path}'])
    # Establish that an API absent from this release really fails to resolve
    # against the same extern paths, not just that a compiler failed to run.
    symbol = 'unpublished_adr070_control'
    negative = subprocess.run(
        ['rustc', '--edition=2021', '--emit=metadata', '--error-format=json', *deps, '-'],
        cwd=tmp, env=env, input=f'use mlx_native::ops::{symbol}; fn main() {{}}',
        text=True, stderr=subprocess.PIPE)
    (out / 'unpublished.jsonl').write_text(negative.stderr)
    require(negative.returncode and any(
        (e.get('code') or {}).get('code') == 'E0432' and symbol in e['message']
        for e in map(json.loads, negative.stderr.splitlines())), 'unpublished API control failed')
    for name in SUITES:
        path = source / 'tests' / f'inkling_{name}.rs'
        subprocess.run(['rustc', '--test', '-O', '--edition=2021', *deps, path, '-o', tmp / name],
                       env=dict(env, CARGO_MANIFEST_DIR=str(source)), check=True)


def run(binary, filters, env, pkg, log, count):
    with log.open('w') as f:
        subprocess.run([binary, *filters, '--include-ignored', '--nocapture', '--test-threads=1'],
                       cwd=pkg, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    text = log.read_text()
    require(f'test result: ok. {count} passed; 0 failed; 0 ignored;' in text, f'incomplete {log.name}')
    return text.splitlines()


def observe(out, tmp, pkg, source, binary, env, index):
    origin = ORIGINS[index]
    folder = out / origin
    folder.mkdir()
    env = dict(env, MLX_PRECOMPILED_METALLIB=str(index), ADR070_SCRIPTS=str(pkg / 'scripts'))
    parity = []
    for name, count in SUITES.items():
        lines = run(tmp / name, [], env, pkg, folder / (name + '.log'), count)
        parity.extend(line for line in lines if 'bitwise_first=' in line or 'expected score order=' in line)
    require(all(sum(f'real{p}/' in row for row in parity) == count for p, count in [(11, 14), (20, 12)]),
            'missing state replay diagnostics')
    lines = run(binary, ['inkling_native_inventory', 'inkling2_loop::experts::tests::',
                         'convert::source_dtype::inkling::tests::'], env, pkg, folder / 'hf2q.log', 6)
    rows = [json.loads(line[line.index('{'):]) for line in lines if '"stage":' in line]
    with (folder / 'measurements.jsonl').open('w') as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    return observations(rows, origin, source), parity


def observations(rows, origin, source):
    inventory = {}
    results = []
    stages = Counter(row['stage'] for row in rows)
    require(stages['activation'] == 20 and stages['expert-site'] == 28 and stages['routing'] == 4 and
            stages['oracle'] == 1 and stages['pipeline'] == 23, f'incomplete {origin}: {stages}')
    for row in rows:
        if row['stage'] in ('activation', 'expert-site', 'routing', 'oracle'):
            results.append(row)
        if row['stage'] != 'pipeline':
            continue
        identity = row['identity']
        name = identity['kernel_name']
        require(identity['origin'] == origin and identity['pipeline_label'] == name and
                identity['precise_fp32_math'] and name not in inventory, f'wrong pipeline: {identity}')
        digest = identity['runtime_source_sha256']
        embedded = identity['embedded_metallib_sha256']
        if origin == 'runtime_source':
            require(embedded is None and digest == sha(source / 'src/shaders' / (row['source'] + '.metal')),
                    f'unregistered source: {name}')
        else:
            require(digest is None and re.fullmatch('[0-9a-f]{64}', embedded or ''), f'no metallib: {name}')
        inventory[name] = (row['device'], row['registry'], row['source'], identity['threadgroup_size_multiple_hint'])
    return inventory, results


def compare(runtime, precompiled):
    for label, a, b in zip(('pipeline inventory', 'consumer outputs', 'native diagnostics'),
                           (*runtime[0], runtime[1]), (*precompiled[0], precompiled[1]), strict=True):
        require(a == b, f'origin disagreement in {label}')


def check(out):
    # Explicit environment, including the interpreter search path but no Cargo
    # patch/override flags, shader switches or developer library search paths.
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'TMPDIR', 'LANG') if k in os.environ}
    for name in ('HF2Q_INKLING_SOURCE', 'ADR070_TAPE'):
        env[name] = str(Path(os.environ[name]).resolve(strict=True))
    env.update(PYTHONDONTWRITEBYTECODE='1', VECLIB_MAXIMUM_THREADS='1', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', HF2Q_GPU_BUSY='1')
    pin = json.loads(subprocess.check_output([*VERIFY, 'identity']))
    release = publication(pin)
    save(out / 'publication.json', release)
    with tempfile.TemporaryDirectory(prefix='adr070-') as scratch:
        tmp = Path(scratch).resolve()
        pkg, source, (binary, libraries) = build(out, tmp, env, release)
        compile_suites(out, tmp, source, libraries, env)
        a, b = [observe(out, tmp, pkg, source, binary, env, i) for i in range(2)]
        compare(a, b)
        return dict(schema='adr070.native-closure.v1', hf2q=vcs(pkg), native=release,
                    consumer_sha256=sha(binary), native_rlib_sha256=sha(libraries['mlx_native']),
                    tape_sha256=sha(Path(env['ADR070_TAPE'])), origins=ORIGINS, suites=SUITES,
                    kernels=sorted(a[0][0]), evidence={str(p.relative_to(out)): sha(p)
                    for p in sorted(out.rglob('*')) if p.is_file()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve()
    require(not out.is_relative_to(ROOT), 'choose an output outside the checkout')
    out.mkdir(mode=0o700)
    proof = check(out)
    save(out / 'closure.json', proof)
    print(out / 'closure.json')
