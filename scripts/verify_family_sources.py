#!/usr/bin/env python3
"""Re-derive ADR-069/070 B1 source identities. No imports from reference packages or model loads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / 'docs/research/adr069-070-reference-sources.json'
WHEEL = 'tml_renderers-0.5.1-cp311-abi3-macosx_11_0_arm64.whl'
WHEEL_SHA = '49c720f9ba5e2d0012b1a8ee75f2c2835c69db99716bcfbea51b6f3d7f93ee3e'
BASELINE = '1fbdcdfaa713fe5d96d74bb58762a012c461843c2ec94dac75b95d0c0eb904c4'
M_REV = 'b0e52437536096902a49df6864194af9d32dd31f'

# Only these source revisions and members may enter a candidate lock. The numeric
# GitHub API route must identify the canonical slug, not just follow a rename.
SOURCES = {
    'T': ('huggingface/transformers', 155220641, '228fb4590c2bb124b01671631881fe1e2b120884',
          'Apache-2.0', 'src/transformers/', '''
        cache_utils.py vision_utils.py models/qwen2_vl/image_processing_qwen2_vl.py
        models/qwen3_vl/video_processing_qwen3_vl.py models/qwen4/modeling_qwen4.py
        models/qwen4_exp/configuration_qwen4_exp.py models/qwen4_exp/modular_qwen4_exp.py
        models/qwen4_exp/modeling_qwen4_exp.py models/qwen4_moe/configuration_qwen4_moe.py
        models/qwen4_moe/modeling_qwen4_moe.py models/qwen4_moe/modular_qwen4_moe.py
        models/inkling2/image_processing_inkling2.py models/inkling2/modeling_inkling2.py
        models/inkling2/processing_inkling2.py models/inkling2_loop/modeling_inkling2_loop.py
        models/inkling2_loop/configuration_inkling2_loop.py'''),
    'P': ('ggml-org/llama.cpp', 612354784, '3118aeab4c604f6a9bb958e0230b377101ae1357',
          'MIT', '', '''
        conversion/qwen4exp.py src/models/qwen4exp.cpp conversion/inkling2.py
        src/models/inkling2-loop.cpp tools/mtmd/models/inkling2v.cpp gguf-py/gguf/constants.py'''),
    'V': ('Neywa-Labs/mlx-vlm', 787462297, '502f350f3aa86d38e1bf34f2d6cc4884e432f04f',
          'MIT', 'mlx_vlm/', '''
        models/cache.py models/qwen3_5/gated_delta.py models/qwen3_5/language.py
        models/qwen4/processing_qwen4.py models/qwen4_exp/config.py models/qwen4_exp/language.py
        models/qwen4_exp/ple_storage.py models/qwen4_exp/qsa_kernel.py models/qwen4_exp/qwen4_exp.py
        models/qwen4_exp/vision.py models/qwen4_moe/__init__.py models/qwen4_moe/config.py
        models/qwen4_moe_text/qwen4_moe_text.py models/qwen4_text/qwen4_text.py
        models/inkling2/language.py models/inkling2/vision.py quantization/nvfp4.py
        speculative/cache_state.py speculative/drafters/dflash2/dflash2.py
        speculative/drafters/inkling2_dspark/config.py speculative/drafters/inkling2_dspark/dspark.py
        speculative/drafters/inkling2_dspark/split.py speculative/drafters/qwen4_exp_mtp/qwen4_exp_mtp.py'''),
    'A': ('vllm-project/vllm', 599547518, '566b244ac548b61d2f5f26e7867554156fc1873c',
          'Apache-2.0', 'vllm/models/inkling2/nvidia/ops/', 'nvfp4.py block_scales.py'),
    'M': ('ddalcu/mlx-serve', 1159656889, M_REV, 'MIT', '', '''
        NOTICE LICENSE-APACHE-2.0 lib/fqms/LICENSE lib/xatlas/LICENSE build.zig build.zig.zon
        CHANGELOG.md benchmarks.md docs/performance.md src/sdk/config/model.zig
        src/engines/mlx/spec/dflash_tree.zig src/engines/mlx/spec/mtp/chain.zig
        src/plugins/qwen4_exp/config.zig src/plugins/qwen4_exp/plugin.zig src/plugins/qwen4_exp/forward.zig
        src/plugins/qwen4_exp/hc.zig src/plugins/qwen4_exp/mtp.zig src/plugins/qwen4_exp/ple.zig
        src/plugins/qwen4_exp/qsa/checkpoint.zig src/plugins/qwen4_exp/trunk/gdn.zig
        src/plugins/inkling2/AGENTS.md src/plugins/inkling2/config.zig src/plugins/inkling2/layers.zig
        src/plugins/inkling2/plugin.zig src/plugins/inkling2/draft.zig src/plugins/inkling2/dflash2.zig
        src/plugins/inkling2/vision.zig src/plugins/inkling2/rel.zig src/plugins/inkling2/kernels.zig'''),
    'sglang_export': ('sgl-project/sglang', 740303686, 'c19e9c7d19a873498c4fee1d789596c1a2b6e6f0',
                      'Apache-2.0', 'python/sglang/srt/models/', 'qwen4_exp.py qwen4_exp_mtp.py'),
    'sglang_capture': ('sgl-project/sglang', 740303686, '13e05b54003749cfd2763d612cc52fd68e82f0ff',
                       'Apache-2.0', 'python/sglang/srt/models/', 'qwen4_exp.py'),
    'gufo_derivative': ('gufo-org/gufo', 1331203700, 'bfcd8e8cb1e627d13559f6f27b2fc868cd7fd358',
                        'MIT', '', '''NOTICE tools/models/qwen4_35b_a3b/convert_dflash2.py
                        docs/internal/models/qwen4-35b-a3b/BENCHMARKS.md'''),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, limit=4 << 20):
    try:
        with urllib.request.urlopen(url, timeout=45) as response:
            require(response.status == 200 and response.url == url, f'unexpected response: {url}')
            data = response.read(limit + 1)
    except (OSError, HTTPException) as exc:
        raise ValueError(f'{url}: {exc}') from exc
    require(0 < len(data) <= limit, f'empty or oversized response: {url}')
    return data


def git(root, *args):
    result = subprocess.run(['git', '--no-optional-locks', '--no-replace-objects', '-C', str(root), *args],
                            capture_output=True, text=True, timeout=20)
    require(result.returncode == 0, f'M git {args[0]}: {result.stderr.strip()}')
    return result.stdout.strip()


def checkout(root):
    require(Path(git(root, 'rev-parse', '--show-toplevel')).resolve() == root.resolve(), 'M not checkout root')
    head = git(root, 'rev-parse', 'HEAD')
    require(head == M_REV, f'M revision mismatch: {head} != {M_REV}')
    changes = git(root, 'status', '--porcelain', '--untracked-files=all', '--ignore-submodules=none')
    require(not changes, f'M dirty checkout: {changes[:240]}')
    return git(root, 'rev-parse', 'HEAD^{tree}')


def github(key, root, pool):
    repo, repo_id, revision, license_id, prefix, names = SOURCES[key]
    commit = json.loads(fetch(f'https://api.github.com/repositories/{repo_id}/git/commits/{revision}'))
    require(commit['sha'] == revision and commit['url'] == f'https://api.github.com/repos/{repo}/git/commits/{revision}',
            f'{key}: canonical repository or revision mismatch')
    tree = commit['tree']['sha']
    require(re.fullmatch('[0-9a-f]{40}', tree), f'{key}: invalid tree')
    paths = ['LICENSE', *(prefix + name for name in names.split())]
    if key == 'M':
        require(tree == checkout(root), 'M tree mismatch')
        files = {name: sha((root / name).read_bytes()) for name in paths}
    else:
        def digest(name):
            return sha(fetch(f'https://raw.githubusercontent.com/{repo}/{revision}/{name}'))
        files = dict(zip(paths, pool.map(digest, paths), strict=True))
    return dict(repo=repo, github_id=repo_id, revision=revision, tree=tree, license=license_id, sha256=files)


def renderer():
    release = json.loads(fetch('https://pypi.org/pypi/tml-renderers/0.5.1/json'))
    matches = [f for f in release['urls'] if f['filename'] == WHEEL]
    require(len(matches) == 1 and matches[0]['digests']['sha256'] == WHEEL_SHA, 'R wheel identity mismatch')
    url = matches[0]['url']
    require(url.startswith('https://files.pythonhosted.org/packages/') and url.endswith('/' + WHEEL), 'R wheel URL')
    data = fetch(url, 20 << 20)
    require(sha(data) == WHEEL_SHA, 'R wheel SHA-256 mismatch')
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        files = {name: sha(wheel.read(name)) for name in wheel.namelist()}
    return dict(wheel=WHEEL, version='0.5.1', sha256=WHEEL_SHA, license='Apache-2.0',
                renderer='tml_renderers.renderers.Inkling2', parser='tml_renderers.renderer.Parser',
                tokenizer='tml_renderers.tokenizers.H200kBaseChatTokenizer', members_sha256=files)


def crate(version, checksum):
    name = f'mlx-native-{version}'
    data = fetch(f'https://static.crates.io/crates/mlx-native/{name}.crate', 16 << 20)
    require(sha(data) == checksum, f'{name} archive SHA-256 mismatch')
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        def read(path):
            return archive.extractfile(f'{name}/{path}').read()
        package = tomllib.loads(read('Cargo.toml').decode())['package']
        require(package['name'] == 'mlx-native' and package['version'] == version
                and package['license'] == 'MIT AND Apache-2.0', f'{name} manifest mismatch')
        revision = json.loads(read('.cargo_vcs_info.json'))['git']['sha1']
        files = {path: sha(read(path)) for path in (
            'Cargo.toml', '.cargo_vcs_info.json', 'LICENSE', 'LICENSE-APACHE-candle',
            'LICENSE-APACHE-splash', 'LICENSE-MIT-llamacpp', 'src/gguf/mod.rs',
            'src/gguf/header.rs', 'src/gguf/microscaling.rs', 'src/shaders/gated_delta_net_decode.metal')}
    return dict(crate=name, sha256=checksum, license=package['license'], vcs_revision=revision, members_sha256=files)


def derive(root):
    checkout(root)  # Reject local mismatches before any network requests.
    packages = tomllib.loads((ROOT / 'Cargo.lock').read_text())['package']
    native = [p for p in packages if p['name'] == 'mlx-native']
    require(len(native) == 1 and native[0].get('source') == 'registry+https://github.com/rust-lang/crates.io-index',
            'N requires one published mlx-native')
    pin = tomllib.loads((ROOT / 'Cargo.toml').read_text())['dependencies']['mlx-native']
    require(pin == '=' + native[0]['version'], 'N manifest/lock mismatch')
    with ThreadPoolExecutor(max_workers=6) as pool:
        wheel = pool.submit(renderer)
        baseline = pool.submit(crate, '0.27.2', BASELINE)
        current = pool.submit(crate, native[0]['version'], native[0]['checksum'])
        sources = {key: github(key, root, pool) for key in SOURCES}
        sources['N'] = dict(audit=baseline.result(), current=current.result())
        sources['R'] = wheel.result()
    sources['M']['scope'] = 'clean source checkout only; third-party terms in NOTICE; no execution or pack proof'
    sources['A']['fouroversix_mae'] = [
        'F32, enable_fp_fusion=False; row amax=max(abs(x)); encoder=min(div_rn(1536,amax),F32_MAX)',
        'decoder=div_rn(1,encoder); outer=amax*(1/1536)',
        '16 lanes: for factor in (1/6,0.25), scale=F32(E4M3(min(blockmax*(encoder*factor),448)))',
        'inverse=min(div_rn(1,scale*decoder),F32_MAX); round x*inverse to saturated finite E2M1 nearest-even, signed zero',
        'abs(((rounded*scale)*outer)-x); adjacent pairwise F32 sums 16->8->4->2->1',
        'choose 4 iff error4 < error6; ties select 6',
    ]
    return dict(schema='hf2q.family-sources.v1', sources=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mlx-serve', required=True, type=Path)
    parser.add_argument('--print-lock', action='store_true', help='emit candidate JSON for review instead of verifying')
    args = parser.parse_args()
    try:
        actual = derive(args.mlx_serve)
        if args.print_lock:
            print(json.dumps(actual, indent=2, sort_keys=True))
            return
        raw = LOCK.read_bytes()
        expected = json.loads(raw)
        for key, record in actual['sources'].items():
            require(expected['sources'][key] == record, f'{key}: source identity or member digest differs')
        require(expected == actual, 'source lock schema or membership differs')
        print(json.dumps(dict(verified=list(actual['sources']), lock_sha256=sha(raw))))
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
