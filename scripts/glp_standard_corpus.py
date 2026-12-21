#!/usr/bin/env python3
"""Independent, model-free upstream GLP corpus writer and byte-level consumer.

No Rust imports or generated production expectations. Fixtures encode the
pinned Weightless b262569e contract; output contains public synthetic vectors.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

SPEC = 'b262569eb3b7d6cc89887f5358b3231e894927a2'
LIMIT = 72 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(data):
    """Decode GGUF independently, then apply format (not execution) gates."""
    require(len(data) <= LIMIT, 'file budget')
    position = 0
    total_elements = 0

    def take(size):
        nonlocal position
        require(0 <= size <= len(data) - position, 'truncated field')
        value = data[position:position + size]
        position += size
        return value

    def scalar(fmt):
        return struct.unpack('<' + fmt, take(struct.calcsize('<' + fmt)))[0]

    def string():
        size = scalar('Q')
        require(size <= 1024 * 1024 and position + size <= 8 * 1024 * 1024, 'string budget')
        return take(size).decode('utf-8')

    def value(kind):
        nonlocal total_elements
        if kind == 8:
            return string()
        if kind == 9:
            element, count = scalar('I'), scalar('Q')
            require(element in range(13), 'unknown GGUF array element type')
            total_elements += count
            require(element != 9 and count <= 2_000_000 and total_elements <= 4_000_000, 'array budget')
            for _ in range(count):
                value(element)
            return None
        formats = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: 'B', 10: 'Q', 11: 'q', 12: 'd'}
        require(kind in formats, 'unknown GGUF type')
        result = scalar(formats[kind])
        require(kind != 7 or result in (0, 1), 'noncanonical bool')
        return result

    require(take(4) == b'GGUF' and scalar('I') == 3, 'GGUF version')
    count, metacount = scalar('Q'), scalar('Q')
    require(0 < count <= 4096 and metacount <= 4096, 'count budget')
    metadata = {}
    for _ in range(metacount):
        key, kind = string(), scalar('I')
        require(key not in metadata and not key.startswith('hf2q.glp.'), 'duplicate/native metadata')
        metadata[key] = (kind, value(kind))
        require(position <= 8 * 1024 * 1024, 'header budget')
    alignment = metadata.get('general.alignment', (4, 32))
    require(alignment[0] == 4 and 0 < alignment[1] <= 1024 * 1024 and alignment[1] % 8 == 0, 'alignment')
    alignment = alignment[1]
    directory = {}
    for _ in range(count):
        name, dimensions = string(), scalar('I')
        require(name not in directory and dimensions == 1, 'tensor identity/dimensions')
        width, dtype, offset = scalar('Q'), scalar('I'), scalar('Q')
        require(0 < width <= 16 * 1024 * 1024 and dtype == 0 and offset % alignment == 0, 'tensor type/width/alignment')
        directory[name] = (width, offset)
        require(position <= 8 * 1024 * 1024, 'directory budget')
    base = (position + alignment - 1) // alignment * alignment
    spans, tensors = [], {}
    require(sum(width * 4 for width, _ in directory.values()) <= 64 * 1024 * 1024, 'payload budget')
    for name, (width, offset) in directory.items():
        start, end = base + offset, base + offset + width * 4
        require(end <= len(data), 'tensor extent')
        spans.append((start, end))
        raw = data[start:end]
        tensors[name] = (raw, struct.unpack('<' + 'f' * width, raw))
    spans.sort()
    require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), 'overlapping payload')

    def get(key, kind, default=None):
        if key not in metadata:
            return default
        actual, entry = metadata[key]
        require(actual == kind, 'mistyped ' + key)
        return entry

    def finite(value):
        require(math.isfinite(value), 'nonfinite parameter')
        return value

    def csv_floats(key):
        value = get(key, 8)
        return None if value is None else [finite(float(item.strip())) for item in value.split(',')]

    def coordinates(value, rank, tensor=False):
        pattern = r'(0|[1-9][0-9]*)(?:\.(0|[1-9][0-9]*))?'
        match = re.fullmatch(pattern, value)
        require(match is not None, 'coordinate spelling')
        layer, row = int(match[1]), int(match[2] or 0)
        require(layer <= 0xffffffff and row < rank, 'coordinate range')
        require(not tensor or match[2] != '0', 'tensor row zero suffix')
        require(tensor or (rank > 1) == (match[2] is not None), 'metadata coordinate rank')
        return layer, row

    def mapping(key, rank=None):
        text = get(key, 8)
        result = {}
        if text is not None:
            for item in text.split(','):
                keytext, number = item.strip().split(':')
                if rank is None:
                    require(re.fullmatch(r'0|[1-9][0-9]*', keytext.strip()) is not None, 'layer scale coordinate')
                    coord = int(keytext.strip())
                else:
                    coord = coordinates(keytext.strip(), rank)
                require(coord not in result, 'duplicate scale/bias/margin')
                result[coord] = finite(float(number))
        return result

    legacy = not any(key.startswith('glp.') for key in metadata)
    version = get('glp.spec_version', 4, 1 if legacy else None)
    require(version in (1, 2, 3, 4), 'spec version')
    mode = get('glp.mode', 8, 'add')
    require(mode in ('add', 'project'), 'mode')
    hook = get('glp.hook_point', 8, 'residual_stream_post_layer' if legacy else None)
    require(hook in ('residual_stream_post_layer', 'ffn_out_pre_residual', 'attn_out_pre_residual', 'hc_fold_pre_engram'), 'hook')
    require(hook != 'hc_fold_pre_engram' or version >= 3, 'fold version')
    derived = get('glp.derived_at', 8)
    require(derived != '', 'empty derived_at')
    alpha = finite(get('glp.alpha_default', 6, 1.0))
    rank = get('glp.rank', 4, 1)
    require(1 <= rank <= 4096 and (rank == 1 or version >= 2), 'rank version/range')
    orthonormal = get('glp.orthonormal', 7)
    require(rank == 1 or orthonormal == 1, 'orthonormal claim')
    for key in ('glp.dir_scales', 'glp.layer_scales'):
        require(key not in metadata or version >= 2, 'strength version')
    for key in ('glp.clamp', 'glp.stream_convention', 'glp.layer_biases', 'glp.orientation_margin', 'glp.probe_sha256'):
        require(key not in metadata or version >= 4, 'v4 field on older version')
    require(not any(key in metadata for key in ('glp.clamp_tau', 'glp.layer_taus')), 'experimental threshold')
    scales = csv_floats('glp.dir_scales') or [1.0] * rank
    require(len(scales) == rank, 'direction scale count')
    layer_scales = mapping('glp.layer_scales')
    clamp = get('glp.clamp', 8, 'none')
    require(clamp in ('none', 'relu') and (clamp == 'none' or mode == 'project'), 'clamp mode')
    stream = get('glp.stream_convention', 8)
    require(stream in (None, 'single', 'mean', 'per_stream', 'concat'), 'stream')
    biases, margins = mapping('glp.layer_biases', rank), mapping('glp.orientation_margin', rank)
    require('glp.layer_biases' not in metadata or mode == 'project', 'bias mode')
    require(all(value > 0 for value in margins.values()), 'orientation margin')
    groups = {'direction': {}, 'probe': {}}
    widths = set()
    for name, (raw, values) in tensors.items():
        group, suffix = name.split('.', 1)
        require(group in groups, 'unknown tensor')
        require(group != 'probe' or version >= 4 and mode == 'project', 'probe version/mode')
        coord = coordinates(suffix, rank, tensor=True)
        require(coord[0] != 0 or hook == 'residual_stream_post_layer', 'layer zero hook')
        require(coord not in groups[group], 'duplicate coordinate')
        require(all(math.isfinite(value) for value in values), 'nonfinite tensor')
        norm2 = sum(value * value for value in values)
        require(not (mode == 'project' or group == 'probe') or norm2 > 0, 'zero row')
        require(group != 'direction' or mode != 'project' or abs(norm2 - 1) <= 1e-3, 'unit direction')
        groups[group][coord] = (raw, values)
        widths.add(len(values))
    directions, probes = groups['direction'], groups['probe']
    require(directions and len(widths) == 1, 'empty/different widths')
    layers = sorted({layer for layer, _ in directions})
    require(all((layer, row) in directions for layer in layers for row in range(rank)), 'incomplete rank')
    require(not probes or probes.keys() == directions.keys(), 'probe inventory')
    require(set(layer_scales) <= set(layers), 'absent scale layer')
    require(set(biases) <= set(directions) and set(margins) <= set(directions), 'absent bias/margin coordinate')
    require(all(all((layer, row) in biases for row in range(rank)) for layer in {key[0] for key in biases}), 'incomplete bias layer')
    width = next(iter(widths))
    require(not (rank > 1 or probes) or len(layers) * rank * rank * width <= 32_000_000, 'basis work budget')
    for layer in layers:
        for i in range(rank):
            effective = alpha * scales[i] * layer_scales.get(layer, 1)
            require(abs(effective) <= 3.4028234663852886e38, 'effective alpha overflow')
            for j in range(rank):
                write = directions[layer, j][1]
                if rank > 1:
                    left = directions[layer, i][1]
                    require(abs(sum(a * b for a, b in zip(left, write)) - (i == j)) <= 1e-3, 'orthonormal basis')
                if probes:
                    left = probes[layer, i][1]
                    require(abs(sum(a * b for a, b in zip(left, write)) - (i == j)) <= 1e-3, 'biorthogonality')
    content = hashlib.sha256(b''.join(groups[group][key][0] for group in ('direction', 'probe') for key in sorted(groups[group]))).hexdigest()
    probe_hash = hashlib.sha256(b''.join(probes[key][0] for key in sorted(probes))).hexdigest() if probes else None
    for key, actual in [('glp.content_sha256', content), ('glp.probe_sha256', probe_hash)]:
        declared = get(key, 8)
        require(declared is None or re.fullmatch('[0-9a-fA-F]{64}', declared) and declared.lower() == actual, 'digest mismatch/orphan')
    return {'spec_version': version, 'legacy': legacy, 'mode': mode, 'hook': hook, 'rank': rank, 'width': width,
            'coverage': layers, 'content_sha256': content, 'probe_sha256': probe_hash,
            'file_sha256': hashlib.sha256(data).hexdigest()}


def gguf(metadata, tensors, *, gguf_version=3, offsets=None, dimensions=1, dtype=0, array_type=4):
    def string(value):
        raw = value.encode()
        return struct.pack('<Q', len(raw)) + raw
    out = bytearray(b'GGUF' + struct.pack('<IQQ', gguf_version, len(tensors), len(metadata)))
    for key, kind, value in metadata:
        out += string(key) + struct.pack('<I', kind)
        if kind == 8:
            out += string(value)
        elif kind == 9:
            out += struct.pack('<IQ', array_type, len(value)) + b''.join(struct.pack('<I', item) for item in value)
        else:
            out += struct.pack('<' + {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'B',10:'Q',11:'q',12:'d'}[kind], value)
    payload = bytearray()
    for n, (name, values) in enumerate(tensors):
        offset = (len(payload) + 31) // 32 * 32
        payload += bytes(offset - len(payload))
        payload += struct.pack('<' + 'f' * len(values), *values)
        out += string(name) + struct.pack('<I', dimensions)
        out += struct.pack('<Q', len(values)) * dimensions
        out += struct.pack('<IQ', dtype, offsets[n] if offsets is not None else offset)
    out += bytes((-len(out)) % 32)
    return bytes(out + payload)


def corpus():
    cases = []
    e0, e1 = [1.,0.,0.,0.], [0.,1.,0.,0.]
    def base(version=1, hook='residual_stream_post_layer', mode='project'):
        return [('glp.spec_version',4,version),('glp.mode',8,mode),('glp.hook_point',8,hook)]
    def add(name, metadata, tensors=None, error=None, native=None, **wire):
        data = gguf(metadata, tensors if tensors is not None else [('direction.2', e0)], **wire)
        case = {'name':name, 'wire_hex':data.hex(), 'error':error}
        if native is not None:
            case['native_load'] = native
        if error is None:
            case['expected'] = inspect(data)
        else:
            try:
                inspect(data)
            except (ValueError, UnicodeError, struct.error):
                pass
            else:
                raise ValueError('independent consumer accepted negative case ' + name)
        cases.append(case)
    add('legacy-additive-defaults', [('general.name',8,'legacy')], [('direction.2',[2.,-3.,0.,0.])], native=False)
    add('v1-project', base(), native=True)
    add('v1-absent-mode-additive', [('glp.spec_version',4,1),('glp.hook_point',8,'residual_stream_post_layer')], native=True)
    add('v1-layer-zero-residual', base(), [('direction.0',e0)], native=False)
    add('v1-writer', base(hook='ffn_out_pre_residual'), native=True)
    add('v1-recognized-attention', base(hook='attn_out_pre_residual'), native=True)
    add('v1-transfer-provenance', base()+[('glp.derived_at',8,'ffn_out_pre_residual'),('general.license',8,'apache-2.0')], native=True)
    add('v1-ignorable-metadata', base()+[('glp.dose_cos',8,'2:0.2'),('producer.array',9,[1,2]),('producer.u64',10,2**40),('producer.f64',12,0.25)], native=False)
    rank2 = [('glp.rank',4,2),('glp.orthonormal',7,1)]
    rows = [('direction.10.1',e1),('direction.2',e0),('direction.10',e0),('direction.2.1',e1)]
    add('v2-rank-strengths', base(2)+rank2+[('glp.dir_scales',8,'1,0.5'),('glp.layer_scales',8,'10:2,2:-1')], rows, native=False)
    add('v3-fold', base(3,'hc_fold_pre_engram')+[('glp.derived_at',8,'hc_fold_pre_engram')], native=False)
    add('v3-fold-rank-strengths', base(3,'hc_fold_pre_engram')+rank2+[('glp.dir_scales',8,'1,2')], rows, native=False)
    for stream in ('single','mean','per_stream','concat'):
        add('v4-stream-'+stream, base(4)+[('glp.stream_convention',8,stream)], native=False)
    add('v4-clamp-unattested',base(4)+[('glp.clamp',8,'relu')],native=False)
    add('v4-affine-without-probes',base(4)+[('glp.layer_biases',8,'2:-0.5')],native=False)
    oblique = [('probe.10.1',[0.,1.,0.,-3.]),('direction.10.1',e1),('probe.2',[1.,0.,2.,0.]),
               ('direction.2',e0),('direction.10',e0),('probe.2.1',[0.,1.,0.,-3.]),
               ('probe.10',[1.,0.,2.,0.]),('direction.2.1',e1)]
    v4 = base(4)+rank2+[('glp.clamp',8,'relu'),('glp.stream_convention',8,'concat'),
          ('glp.layer_biases',8,'2.0:0.25,2.1:-0.5'),('glp.orientation_margin',8,'2.0:0.5,2.1:1,10.0:1,10.1:1')]
    info = inspect(gguf(v4,oblique))
    add('v4-oblique-grouped-digest',v4+[('glp.content_sha256',8,info['content_sha256']),('glp.probe_sha256',8,info['probe_sha256'])],oblique,native=False)
    add('v4-probe-high-gain',base(4),[('direction.2',e0),('probe.2',[1.,0.,5.,0.])],native=False)
    negatives = [
        ('unknown-mode', [('glp.mode',8,'erase')], 'glp.mode'),
        ('unknown-hook', [('glp.hook_point',8,'writer')], 'glp.hook_point'),
        ('unknown-version', [('glp.spec_version',4,5)], 'glp.spec_version'),
        ('wrong-version-type', [('glp.spec_version',10,2**32+1)], 'uint32'),
        ('wrong-rank-type', [('glp.rank',10,1)], 'uint32'),
        ('wrong-alpha-type', [('glp.alpha_default',8,'1')], 'float32'),
        ('nonfinite-alpha', [('glp.alpha_default',6,float('nan'))], 'float32'),
        ('rank-zero', [('glp.rank',4,0)], '1..=4096'),
        ('alpha-effective-overflow', [('glp.spec_version',4,2),('glp.alpha_default',6,3e38),('glp.dir_scales',8,'2')], 'overflows'),
        ('wrong-mode-type', [('glp.mode',9,[1])], 'string'),
        ('unknown-clamp', [('glp.spec_version',4,4),('glp.clamp',8,'clip')], 'glp.clamp'),
        ('unknown-stream', [('glp.spec_version',4,4),('glp.stream_convention',8,'flat')], 'glp.stream_convention'),
        ('v1-scales', [('glp.dir_scales',8,'1')], 'requires'),
        ('v1-layer-scales', [('glp.layer_scales',8,'2:1')], 'requires'),
        ('v1-clamp', [('glp.clamp',8,'none')], 'requires'),
        ('v3-stream', [('glp.spec_version',4,3),('glp.stream_convention',8,'mean')], 'requires'),
        ('v3-bias', [('glp.spec_version',4,3),('glp.layer_biases',8,'2:0')], 'requires'),
        ('v4-add-clamp', [('glp.spec_version',4,4),('glp.mode',8,'add'),('glp.clamp',8,'relu')], 'requires'),
        ('v4-add-bias', [('glp.spec_version',4,4),('glp.mode',8,'add'),('glp.layer_biases',8,'2:0')], 'requires'),
        ('orphan-probe-digest', [('glp.spec_version',4,4),('glp.probe_sha256',8,'0'*64)], 'orphan'),
        ('experimental-threshold', [('glp.spec_version',4,4),('glp.clamp_tau',6,0.1)], 'experimental'),
        ('absent-scale-layer', [('glp.spec_version',4,2),('glp.layer_scales',8,'3:1')], 'absent'),
        ('duplicate-scale-layer', [('glp.spec_version',4,2),('glp.layer_scales',8,'2:1,2:2')], 'duplicate'),
        ('invalid-scale', [('glp.spec_version',4,2),('glp.dir_scales',8,'nan')], 'nonfinite'),
        ('wrong-scale-count', [('glp.spec_version',4,2),('glp.dir_scales',8,'1,2')], 'exactly'),
        ('bad-content-digest', [('glp.content_sha256',8,'0'*64)], 'does not match'),
        ('bad-digest-spelling', [('glp.content_sha256',8,'xyz')], '64-hex'),
        ('zero-margin', [('glp.spec_version',4,4),('glp.orientation_margin',8,'2:0')], 'strictly positive'),
        ('negative-margin', [('glp.spec_version',4,4),('glp.orientation_margin',8,'2:-1')], 'strictly positive'),
        ('bias-row-suffix-on-rank1', [('glp.spec_version',4,4),('glp.layer_biases',8,'2.0:0')], 'invalid'),
        ('absent-bias-layer', [('glp.spec_version',4,4),('glp.layer_biases',8,'3:0')], 'absent'),
        ('nan-bias', [('glp.spec_version',4,4),('glp.layer_biases',8,'2:nan')], 'nonfinite'),
        ('empty-derived-at', [('glp.derived_at',8,'')], 'empty'),
    ]
    for name, changes, error in negatives:
        keys = {key for key,_,_ in changes}
        add(name,[entry for entry in base() if entry[0] not in keys]+changes,error=error)
    add('missing-version',[('glp.mode',8,'project'),('glp.hook_point',8,'residual_stream_post_layer')],error='required')
    add('missing-hook',[('glp.spec_version',4,1)],error='required')
    add('duplicate-metadata',base()+[('glp.mode',8,'add')],error='duplicate')
    add('native-envelope-distinct',base()+[('hf2q.glp.envelope',8,'{}')],error='native')
    add('noncanonical-bool',base()+[('glp.orthonormal',7,2)],error='bool')
    add('writer-layer-zero',base(hook='ffn_out_pre_residual'),[('direction.0',e0)],error='direction.0')
    add('v2-fold',base(2,'hc_fold_pre_engram'),error='requires')
    add('v3-fold-zero',base(3,'hc_fold_pre_engram'),[('direction.0',e0)],error='direction.0')
    add('incomplete-rank',base(2)+rank2,error='every direction')
    add('missing-orthonormal-claim',base(2)+[('glp.rank',4,2)],rows,error='orthonormal')
    add('nonorthogonal-basis',base(2)+rank2,[('direction.2',e0),('direction.2.1',e0)],error='orthonormal')
    add('nonunit-project',base(),[('direction.2',[2.,0.,0.,0.])],error='unit norm')
    add('all-zero-project',base(),[('direction.2',[0.,0.,0.,0.])],error='all zero')
    add('nonfinite-tensor',base(),[('direction.2',[float('inf'),0.,0.,0.])],error='nonfinite')
    add('unknown-tensor',base(),[('other.2',e0)],error='unrecognized')
    add('noncanonical-coordinate',base(),[('direction.02',e0)],error='canonical')
    add('row-zero-suffix',base(),[('direction.2.0',e0)],error='invalid')
    add('mismatched-widths',base(),[('direction.2',e0),('direction.3',[1.,0.])],error='widths')
    add('wrong-dimensions',base(),error='one-dimensional',dimensions=2)
    add('wrong-dtype',base(),error='F32',dtype=1)
    add('gguf-v2',base(),error='version 3',gguf_version=2)
    add('unaligned-offset',base(),error='unaligned',offsets=[1])
    add('out-of-file-offset',base(),error='payload exceeds',offsets=[2**63])
    add('overlapping-payload',base(),[('direction.2',e0),('direction.3',e0)],error='overlapping',offsets=[0,0])
    add('duplicate-tensor-name',base(),[('direction.2',e0),('direction.2',e0)],error='duplicate')
    add('v3-probe',base(3),[('direction.2',e0),('probe.2',e0)],error='require')
    add('v4-add-probe',base(4,mode='add'),[('direction.2',e0),('probe.2',e0)],error='require')
    add('incomplete-probes',base(4),[('direction.2',e0),('direction.3',e0),('probe.2',e0)],error='inventory')
    add('bad-biorthogonality',base(4),[('direction.2',e0),('probe.2',[1.01,0.,0.,0.])],error='biorthogonality')
    add('zero-probe',base(4),[('direction.2',e0),('probe.2',[0.,0.,0.,0.])],error='all zero')
    add('partial-rank-bias',base(4)+rank2+[('glp.layer_biases',8,'2.0:0')],[('direction.2',e0),('direction.2.1',e1)],error='every row')
    add('false-orthonormal-claim',base(2)+[('glp.rank',4,2),('glp.orthonormal',7,0)],rows,error='orthonormal')
    add('zero-width',base(),[('direction.2',[])],error='width')
    add('nonfinite-probe',base(4),[('direction.2',e0),('probe.2',[1.,0.,float('nan'),0.])],error='nonfinite')
    add('wrong-probe-digest',base(4)+[('glp.probe_sha256',8,'0'*64)],[('direction.2',e0),('probe.2',e0)],error='probe_sha256 mismatch')
    add('wrong-coordinate-rank',base(2)+rank2,[('direction.2',e0),('direction.2.2',e1)],error='invalid')
    add('wrong-alignment-type',base()+[('general.alignment',10,32)],error='general.alignment')
    add('zero-alignment',base()+[('general.alignment',4,0)],error='general.alignment')
    add('ignorable-empty-array',base()+[('producer.array',9,[])])
    add('unknown-empty-array-element',base()+[('producer.array',9,[])],
        error='unknown GGUF array element type',array_type=13)
    for name, raw, error in [
        ('excessive-metadata-count', b'GGUF'+struct.pack('<IQQ',3,1,4097), 'count'),
        ('excessive-string-length', b'GGUF'+struct.pack('<IQQQ',3,1,1,2**63), 'string'),
        ('excessive-array-length', b'GGUF'+struct.pack('<IQQ',3,1,1)+struct.pack('<Q',1)+b'x'+struct.pack('<IIQ',9,4,2**63), 'array'),
    ]:
        cases.append({'name':name,'wire_hex':raw.hex(),'error':error})
    truncated = gguf(base(),[('direction.2',e0)])[:-1]
    cases.append({'name':'truncated-payload','wire_hex':truncated.hex(),'error':'payload exceeds'})
    excessive = b'GGUF' + struct.pack('<IQQ',3,4097,0)
    cases.append({'name':'excessive-count','wire_hex':excessive.hex(),'error':'count'})
    return {'schema':'hf2q.glp.independent-corpus.v1','specification_revision':SPEC,'cases':cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-corpus', type=Path)
    parser.add_argument('--check-corpus', type=Path)
    parser.add_argument('--inspect', type=Path)
    args = parser.parse_args()
    if args.write_corpus:
        args.write_corpus.parent.mkdir(parents=True, exist_ok=True)
        args.write_corpus.write_text(json.dumps(corpus(), indent=2, allow_nan=False) + '\n')
    if args.check_corpus:
        document = json.loads(args.check_corpus.read_text())
        for case in document['cases']:
            try:
                result = inspect(bytes.fromhex(case['wire_hex']))
            except (ValueError, UnicodeError, struct.error):
                require(case['error'] is not None, 'unexpected refusal: ' + case['name'])
            else:
                require(case['error'] is None and result == case['expected'], 'unexpected acceptance/metadata: ' + case['name'])
        print(json.dumps({'cases':len(document['cases']),'status':'pass','consumer':'independent-python','specification_revision':SPEC}))
    if args.inspect:
        print(json.dumps(inspect(args.inspect.read_bytes()), indent=2))
    require(any(vars(args).values()), 'select --write-corpus, --check-corpus or --inspect')


if __name__ == '__main__':
    main()
