"""B1-bound developer assets. No download, package loading or model reads on normal replay."""
import io
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np

from family_reference_catalog import catalog, decode as parse, fetch
from verify_family_sources import LOCK, ROOT, WHEEL, WHEEL_SHA, require, sha
from .common import compare, record
from .quant import decode

RESEARCH = ROOT / 'docs/research'
TARGET = parse((RESEARCH / 'adr070-hub-lock.json').read_bytes())['target']
SOURCES = parse(LOCK.read_bytes())['sources']
MAIN = 'model-00001-of-00001.safetensors'
REV = 'fcd43a4241eb71e9f56f5f4d4bb125438cc613d9'
# Additional read-only evidence at the same B1 commits, never imported.
EXTRA = {
    'A': {
        'vllm/models/inkling2/nvidia/ops/mxfp8.py': '58431169170558babc59b193eecfa94ddc57d4bfd89d02c5fab20698decc7799',
        'vllm/models/inkling2/quant_config.py': '40d461d8e6f82636a41e811f2418f4235812567c73705658a29b173a97a0925f',
        'vllm/models/inkling2/nvidia/ops/dspark.py': '11eab54c16b7e67ca2a35d75c311e207a2f4a9fe9e6e2233206fa912dd915c0a',
    },
    'T': {
        'src/transformers/models/inkling2/configuration_inkling2.py': 'fad88f56bead6f97fd4415a5701826b12ceb7cf3194352937018b966f7433cee',
        'src/transformers/modeling_rope_utils.py': '5b3fbc516d1448db9d8b4bc0539377e07729b4c9c2fd58a1a7dde2a54284bcca',
        'src/transformers/image_processing_backends.py': '0df351852d504936c33b09f5945b975bd33b1bf72e3b51c7af627eb82cc73718',
    },
}


def check_header(raw, name):
    expected = TARGET['headers'][name]
    summary, entries = catalog(raw, TARGET['files'][name]['size'])
    compare({k: v for k, v in expected.items() if k != 'http_206'}, summary, name)
    return entries


def geometry(entries, config, revision):
    require(revision == REV, 'row exception is revision specific')
    groups = {g['compute_dtype']: g for g in config['model']['parameter_groups']}
    result = {}
    for kind, layers, block in [('nvfp4', range(20), 16), ('mxfp8', range(20, 24), 32)]:
        group = groups[kind]
        nv = kind == 'nvfp4'
        expected = [1, 16] if nv else [32, 32]
        require(group['weight_block_shape'] == expected, f'{kind} JSON geometry')
        names = []
        for layer in layers:
            for suffix, cols in [('w13', 2304), ('w2', 1152)]:
                name = f'model.llm.layers.{layer}.mlp.experts.{suffix}_weight'
                names.append(name)
                dims = {'': ('U8' if nv else 'F8_E4M3', [128, 2304, cols // (2 if nv else 1)]),
                        '_scale': ('F8_E4M3' if nv else 'U8', [128, 2304, cols // block])}
                if nv:
                    dims.update(_amax=('F32', [128]), _outer_scale_denominator=('F32', [1]))
                else:
                    require(all(name + s not in entries for s in ['_amax', '_outer_scale_denominator']), name)
                for companion, (dtype, shape) in dims.items():
                    entry = entries[name + companion]
                    require((entry['dtype'], entry['shape']) == (dtype, shape), name + companion + ' geometry')
        require(sorted(names) == sorted(group['tensors']), kind + ' group membership')
        result[kind] = dict(count=len(names), stored=[1, block], declared=expected,
                            activation=group['required_activation_quantization'])
    return result


def assets(root, online):
    require(not root.resolve().is_relative_to(ROOT), 'keep reference data outside checkout')
    require(TARGET['revision'] == REV and SOURCES['R']['sha256'] == WHEEL_SHA, 'B1 mismatch')
    hub = f"https://huggingface.co/{TARGET['repo']}/resolve/{REV}/"

    def obtain(path, digest, source):
        file = root / path
        if file.is_file():
            data = file.read_bytes()
        else:
            require(online, f'missing {file}; use --fetch once')
            data = source()
            require(sha(data) == digest, f'{path} download hash')
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open('xb') as output:
                output.write(data)
        require(sha(data) == digest, f'{path} SHA-256')
        return data

    data = {}
    for name in ('tokenizer.json', 'tiktoken/tokenizer.model', 'tokenizer_config.json', 'config.json',
                 'hf_quant_config.json', 'processor_config.json', 'chat_template.jinja', 'README.md'):
        identity = TARGET['files'][name]
        data[name] = obtain('H/' + name, identity['sha256'], lambda: fetch(hub + name, identity['size']))
    for name, header in TARGET['headers'].items():
        extent = (8, 7 + header['header_bytes'], TARGET['files'][name]['size'])
        raw = obtain('H/' + name + '.header', header['header_sha256'], lambda: fetch(hub + name, extent=extent))
        data[name] = check_header(raw, name)
    for key in ('A', 'P', 'T', 'V'):
        src = SOURCES[key]
        for name, digest in (src['sha256'] | EXTRA.get(key, {})).items():
            if 'inkling2' in name or name.endswith('vision_utils.py') or name in EXTRA.get(key, {}):
                url = f"https://raw.githubusercontent.com/{src['repo']}/{src['revision']}/{name}"
                obtain(key + '/' + name, digest, lambda: fetch(url))

    def wheel():
        release = parse(fetch('https://pypi.org/pypi/tml-renderers/0.5.1/json'))
        url, = [f['url'] for f in release['urls'] if f['filename'] == WHEEL and f['digests']['sha256'] == WHEEL_SHA]
        require(url.startswith('https://files.pythonhosted.org/packages/'), 'R origin')
        return fetch(url, 20 << 20)

    data['wheel'] = obtain('R/' + WHEEL, WHEEL_SHA, wheel)
    return data


def renderer(data):
    # Import only from a fresh, private extraction of verified bytes. Never use a
    # preinstalled wheel or an executable that lived alongside the download.
    from .wheel import exercise
    require(sha(data['wheel']) == WHEEL_SHA, 'R wheel identity')
    require(not any(k.split('.')[0] == 'tml_renderers' for k in sys.modules), 'R already imported')
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(io.BytesIO(data['wheel'])) as archive:
        compare(SOURCES['R']['members_sha256'], {k: sha(archive.read(k)) for k in archive.namelist()}, 'R')
        archive.extractall(tmp)
        sys.path.insert(0, tmp)
        try:
            report = exercise(data)
        finally:
            sys.path.pop(0)
    report['geometry'] = geometry(data[MAIN], parse(data['hf_quant_config.json']), TARGET['revision'])
    report['header_sha256'] = {k: v['header_sha256'] for k, v in TARGET['headers'].items()}
    report['wheel_sha256'] = WHEEL_SHA
    return report


def payload(root, tape):
    """Read bounded samples from the B1-verified H store, not a fresh full payload hash."""
    import torch
    receipt = parse((RESEARCH / 'adr070-target-payload-receipt.json').read_bytes())
    require(receipt['lock_sha256'] == sha((RESEARCH / 'adr070-hub-lock.json').read_bytes()), 'stale receipt')
    require(receipt['proof'] == 'fresh-local-payload-hashes' and receipt['revision'] == REV == TARGET['revision']
            and receipt['repo'] == TARGET['repo'], 'unverified target receipt')
    path = root / MAIN
    identity = TARGET['files'][MAIN]
    require(path.stat().st_size == identity['size'] and receipt['files'][MAIN]['sha256'] == identity['lfs_sha256'],
            'incorrect target shard')
    with path.open('rb') as source:
        length = int.from_bytes(source.read(8), 'little')
        require(length == TARGET['headers'][MAIN]['header_bytes'], 'H prefix')
        entries = check_header(source.read(length), MAIN)
        config = (root / 'hf_quant_config.json').read_bytes()
        require(sha(config) == TARGET['files']['hf_quant_config.json']['sha256'], 'H config')
        geometry(entries, parse(config), REV)

        def sample(name, expert):
            t = entries[name]
            dtype = np.dtype('<f4' if t['dtype'] == 'F32' else 'u1')
            width = 1 if len(t['shape']) == 1 else t['shape'][-1]
            offset = expert * (2304 * width if width != 1 else 1)
            source.seek(8 + length + t['data_offsets'][0] + offset * dtype.itemsize)
            if width == 1:
                return np.frombuffer(source.read(4), dtype)[0]
            return np.frombuffer(source.read(2 * width), dtype).reshape(2, width)

        for p in (0, 19, 20, 23):
            for projection in ('w13', 'w2'):
                name = f'model.llm.layers.{p}.mlp.experts.{projection}_weight'
                for e in (0, 127):
                    packed, scales = sample(name, e), sample(name + '_scale', e)
                    outer = {} if p >= 20 else dict(amax=sample(name + '_amax', e),
                                                   denominator=sample(name + '_outer_scale_denominator', 0))
                    values = decode(packed, scales, **outer)
                    site = f'payload/{p}/{projection}/{e}'
                    # Second decoder: PyTorch float8 and direct scalar exponent arithmetic.
                    codes = torch.tensor(packed)
                    if p < 20:
                        bits = torch.stack((codes % 16, codes // 16), -1).flatten(1)
                        base = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[bits.long() % 8]
                        base = torch.where(bits >= 8, -base, base)
                        scale = torch.tensor(scales).view(torch.float8_e4m3fn).float()
                        a, d = outer['amax'], outer['denominator']
                        direct = (base * scale.repeat_interleave(16, 1)) * (a / d)
                        adapted = a * (np.float32(2688) / d) * np.float32(1 / 2688)
                        record(tape, site, direct=a / d, adapted=adapted)
                    else:
                        base = codes.view(torch.float8_e4m3fn).float()
                        scale = torch.pow(2., torch.tensor(scales).int() - 127)
                        direct = base * scale.repeat_interleave(32, 1)
                        record(tape, site, different_scale_columns=int(np.sum(scales[0] != scales[1])))
                    compare(direct.numpy(), values, site + '/independent-decode')
                    record(tape, site, packed=packed, scales=scales, values=values, **outer)
