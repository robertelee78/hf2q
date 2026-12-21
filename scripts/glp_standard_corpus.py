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

    def parameter_float(text):
        require(re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?',
                             text.strip()) is not None, 'invalid float32')
        try:
            return finite(struct.unpack('<f', struct.pack('<f', float(text)))[0])
        except OverflowError as error:
            raise ValueError('float32 overflow') from error

    def csv_floats(key):
        value = get(key, 8)
        return None if value is None else [parameter_float(item) for item in value.split(',')]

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
                result[coord] = parameter_float(number)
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
    alpha = get('glp.alpha_default', 6, 1.0 if mode == 'add' else None)
    if alpha is not None:
        finite(alpha)
    rank = get('glp.rank', 4, 1)
    require(1 <= rank <= 4096 and (rank == 1 or version >= 2), 'rank version/range')
    orthonormal = get('glp.orthonormal', 7)
    require(rank == 1 or orthonormal == 1, 'orthonormal claim')
    for key in ('glp.dir_scales', 'glp.layer_scales'):
        require(key not in metadata or version >= 2, 'strength version')
    for key in ('glp.clamp', 'glp.stream_convention', 'glp.layer_biases', 'glp.probe_sha256'):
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
    require(set(biases) <= set(directions), 'absent bias coordinate')
    require(all(all((layer, row) in biases for row in range(rank)) for layer in {key[0] for key in biases}), 'incomplete bias layer')
    width = next(iter(widths))
    require(not (rank > 1 or probes) or len(layers) * rank * rank * width <= 32_000_000, 'basis work budget')
    for layer in layers:
        for i in range(rank):
            if alpha is not None:
                try:
                    # The specified alpha computation uses sequential F32
                    # multiplications, including intermediate overflow.
                    effective = struct.unpack('<f', struct.pack('<f', alpha * scales[i]))[0]
                    effective = struct.unpack('<f', struct.pack('<f', effective * layer_scales.get(layer, 1)))[0]
                except OverflowError as error:
                    raise ValueError('effective alpha overflow') from error
                require(math.isfinite(effective), 'effective alpha overflow')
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
    def row_reports(rows):
        return [{'layer': layer, 'direction': direction,
                 'sha256': hashlib.sha256(rows[layer, direction][0]).hexdigest(),
                 'norm': math.sqrt(sum(value * value for value in rows[layer, direction][1]))}
                for layer, direction in sorted(rows)]

    def coordinate_reports(values):
        return [{'layer': layer, 'direction': direction, 'value': values[layer, direction]}
                for layer, direction in sorted(values)]

    warnings = []
    if derived is not None and derived != hook:
        warnings.append('site_transfer')
    if clamp == 'relu' and 'glp.orientation_margin' not in metadata:
        warnings.append('orientation_unattested')
    if any(sum(value * value for value in row[1]) > 16 for row in probes.values()):
        warnings.append('high_probe_gain')
    if hook == 'hc_fold_pre_engram':
        warnings.append('paired_fold_writer')
    if stream is None:
        warnings.append('unresolved_stream')
    provenance = {key: bool(value) if kind == 7 else value
                  for key, (kind, value) in metadata.items()
                  if kind in (4, 6, 7, 8) and (kind != 6 or math.isfinite(value))}
    declared_content = get('glp.content_sha256', 8)
    report = {'spec_version': version, 'legacy': legacy, 'mode': mode, 'hook': hook,
            'rank': rank, 'width': width, 'coverage': layers, 'derived_at': derived,
            'alpha_default': alpha, 'orthonormal': None if orthonormal is None else bool(orthonormal),
            'dir_scales': scales, 'layer_scales': {str(key): value for key, value in layer_scales.items()},
            'clamp': clamp, 'stream_convention': stream,
            'layer_biases': coordinate_reports(biases), 'orientation_margins': coordinate_reports(margins),
            'directions': row_reports(directions), 'probes': row_reports(probes),
            'content_sha256': content, 'declared_content_sha256': declared_content.lower() if declared_content else None,
            'content_digest_verified': declared_content is not None, 'probe_sha256': probe_hash,
            'file_sha256': hashlib.sha256(data).hexdigest(), 'provenance': provenance,
            'warning_codes': warnings}
    report['policy_sha256'] = policy_digest(report)
    return report


def policy_digest(report):
    """Exact F32 bits and raw tensor hashes; never diagnostic F64 norms."""
    excluded = {'file_sha256', 'policy_sha256', 'provenance', 'warnings',
                'warning_codes', 'binding', 'declared_content_sha256',
                'content_digest_verified'}
    policy = {key: value for key, value in report.items() if key not in excluded}
    policy.update(schema='hf2q.glp.standard-inspection.v1', format='upstream', gguf_version=3,
                  specification=f'https://github.com/msuiche/weightless/blob/{SPEC}/docs/spec/GLP.md')
    for key in ('directions', 'probes'):
        policy[key] = [{key: value for key, value in row.items() if key != 'norm'}
                       for row in report[key]]
    bits = lambda value: struct.pack('>f', value).hex()
    policy['alpha_default'] = None if report['alpha_default'] is None else bits(report['alpha_default'])
    policy['dir_scales'] = [bits(value) for value in report['dir_scales']]
    policy['layer_scales'] = {key: bits(value) for key, value in report['layer_scales'].items()}
    for key in ('layer_biases', 'orientation_margins'):
        policy[key] = [dict(row, value=bits(row['value'])) for row in report[key]]
    canonical = json.dumps(policy, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def gguf(metadata, tensors, *, gguf_version=3, offsets=None, dimensions=1, dtype=0,
         array_type=4, tensor_shapes=None):
    def string(value):
        raw = value.encode()
        return struct.pack('<Q', len(raw)) + raw
    out = bytearray(b'GGUF' + struct.pack('<IQQ', gguf_version, len(tensors), len(metadata)))
    for key, kind, value in metadata:
        out += string(key) + struct.pack('<I', kind)
        if kind == 8:
            out += string(value)
        elif kind == 9:
            element = value['element_type'] if isinstance(value, dict) else array_type
            items = value['items'] if isinstance(value, dict) else value
            fmt = {4: 'I', 5: 'i', 6: 'f', 10: 'Q'}[element] if items else 'I'
            out += struct.pack('<IQ', element, len(items))
            out += b''.join(struct.pack('<' + fmt, item) for item in items)
        else:
            out += struct.pack('<' + {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'B',10:'Q',11:'q',12:'d'}[kind], value)
    payload = bytearray()
    for n, (name, values) in enumerate(tensors):
        offset = (len(payload) + 31) // 32 * 32
        payload += bytes(offset - len(payload))
        payload += struct.pack('<' + 'f' * len(values), *values)
        shape = tensor_shapes[name] if tensor_shapes is not None else [len(values)] * dimensions
        out += string(name) + struct.pack('<I', len(shape))
        out += struct.pack('<' + 'Q' * len(shape), *shape)
        out += struct.pack('<IQ', dtype, offsets[n] if offsets is not None else offset)
    out += bytes((-len(out)) % 32)
    return bytes(out + payload)


def corpus():
    cases = []
    from glp_standard_models import binding_targets
    targets = binding_targets(gguf)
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
    e2, negative_e3 = [0.,0.,1.,0.], [0.,0.,0.,-1.]
    rows = [('direction.10.1',negative_e3),('direction.2',e0),
            ('direction.10',e2),('direction.2.1',e1)]
    add('v2-rank-strengths', base(2)+rank2+[('glp.dir_scales',8,'1,0.5'),('glp.layer_scales',8,'10:2,2:-1')], rows, native=False)
    add('v3-fold', base(3,'hc_fold_pre_engram')+[('glp.derived_at',8,'hc_fold_pre_engram')], native=False)
    add('v3-fold-rank-strengths', base(3,'hc_fold_pre_engram')+rank2+[('glp.dir_scales',8,'1,2')], rows, native=False)
    packed = lambda values: struct.pack('<' + 'f' * len(values), *values)
    v1_digest = hashlib.sha256(packed(e0 + e2)).hexdigest()
    v2_digest = hashlib.sha256(packed(e0 + e1 + e2 + negative_e3)).hexdigest()
    add('v1-declared-digest',base()+[('glp.content_sha256',8,v1_digest)],
        [('direction.10',e2),('direction.2',e0)],native=True)
    add('v1-project-explicit-dose',base()+[('glp.alpha_default',6,1.0)],native=True)
    add('v1-project-zero-dose',base()+[('glp.alpha_default',6,0.0)],native=True)
    add('v1-project-negative-zero-dose',base()+[('glp.alpha_default',6,-0.0)],native=True)
    add('v1-writer-explicit-dose',base(hook='ffn_out_pre_residual')+
        [('glp.alpha_default',6,0.75)],native=True)
    add('v1-transfer-explicit-dose',base()+[('glp.alpha_default',6,0.5),
        ('glp.derived_at',8,'ffn_out_pre_residual')],native=True)
    add('v1-declared-digest-explicit-dose',base()+[('glp.alpha_default',6,0.25),
        ('glp.content_sha256',8,v1_digest)],[('direction.10',e2),('direction.2',e0)],native=True)
    add('v1-byte-identities-explicit-dose',base()+[('glp.alpha_default',6,0.1)],
        [('direction.10',[0.,0.,-0.6,0.8]),('direction.2',[0.6,0.8,-0.,0.])],native=True)
    add('v2-canonical-f32-policy',base(2)+[('glp.alpha_default',6,0.1),
        ('glp.dir_scales',8,'0.2'),('glp.layer_scales',8,'2:-0.0,10:0.3'),
        ('glp.derived_at',8,'producer é' + chr(10) + 'site')],native=False)
    add('v2-declared-digest',base(2)+rank2+[('glp.content_sha256',8,v2_digest)],rows,native=False)
    add('v3-declared-digest',base(3,'hc_fold_pre_engram')+rank2+
        [('glp.content_sha256',8,v2_digest)],rows,native=False)
    add('v2-nondefault-alpha',base(2)+rank2+[('glp.alpha_default',6,0.75),
        ('glp.dir_scales',8,'2,0.5'),('glp.layer_scales',8,'10:2,2:-1')],rows,native=False)
    for stream in ('single','mean','per_stream','concat'):
        add('v4-stream-'+stream, base(4)+[('glp.stream_convention',8,stream)], native=False)
    add('v4-clamp-unattested',base(4)+[('glp.clamp',8,'relu')],native=False)
    add('v4-affine-without-probes',base(4)+[('glp.layer_biases',8,'2:-0.5')],native=False)
    p20, p21 = [1.,0.,2.,0.], [0.,1.,0.,-3.]
    p100, p101 = [2.,0.,1.,0.], [0.,-3.,0.,-1.]
    oblique = [('probe.10.1',p101),('direction.10.1',negative_e3),('probe.2',p20),
               ('direction.2',e0),('direction.10',e2),('probe.2.1',p21),
               ('probe.10',p100),('direction.2.1',e1)]
    v4 = base(4)+rank2+[('glp.clamp',8,'relu'),('glp.stream_convention',8,'concat'),
          ('glp.layer_biases',8,'2.0:0.25,2.1:-0.5'),('glp.orientation_margin',8,'2.0:0.5,2.1:1,10.0:1,10.1:1')]
    probe_digest = hashlib.sha256(packed(p20 + p21 + p100 + p101)).hexdigest()
    full_digest = hashlib.sha256(packed(e0 + e1 + e2 + negative_e3 + p20 + p21 + p100 + p101)).hexdigest()
    add('v4-oblique-grouped-digest',v4+[('glp.content_sha256',8,full_digest),
        ('glp.probe_sha256',8,probe_digest)],oblique,native=False)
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
    add('v1-rank2',base()+rank2,rows,error='requires')
    add('v3-orientation-margin',base(3)+[('glp.orientation_margin',8,'2:1')],native=False)
    add('orientation-margin-outside-coverage',base(3)+[('glp.orientation_margin',8,'3:1')],native=False)
    add('absent-scale-layer',[entry for entry in base() if entry[0] != 'glp.spec_version']+
        [('glp.spec_version',4,2),('glp.layer_scales',8,'3:1')],native=False)
    add('escaped-tensor-coordinate',base(),[('direction.2' + chr(10) + 'INJECTED',e0)],error='canonical')
    add('zero-tensor-count',base(),[],error='contains no tensors')
    add('v3-probe-digest-with-probes',base(3)+[('glp.probe_sha256',8,
        hashlib.sha256(packed(e0)).hexdigest())],[('direction.2',e0),('probe.2',e0)],error='requires')
    add('off-diagonal-orthonormality',base(2)+rank2,
        [('direction.2',e0),('direction.2.1',[0.6,0.8,0.,0.])],error='orthonormal')
    add('off-diagonal-biorthogonality',base(4)+rank2,
        [('direction.2',e0),('direction.2.1',e1),
         ('probe.2',[1.,0.01,2.,0.]),('probe.2.1',p21)],error='biorthogonality')
    add('swapped-layer-content-digest',base(2)+rank2+[('glp.content_sha256',8,v2_digest)],
        [('direction.10.1',e1),('direction.2',e2),
         ('direction.10',e0),('direction.2.1',negative_e3)],error='does not match')
    add('underscore-scale-float',base(2)+[('glp.dir_scales',8,'1_0')],error='invalid float32')
    add('out-of-float32-scale',base(2)+[('glp.dir_scales',8,'1e39')],error='nonfinite')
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
    # These are independent, named expectations from the unchanged family
    # contracts, never inferred from the parser object being checked.
    qwen_native = {'v1-project', 'v1-absent-mode-additive', 'v1-writer',
                   'v1-transfer-provenance', 'ignorable-empty-array', 'v1-declared-digest',
                   'v1-project-explicit-dose', 'v1-project-zero-dose',
                   'v1-project-negative-zero-dose', 'v1-writer-explicit-dose',
                   'v1-transfer-explicit-dose', 'v1-declared-digest-explicit-dose',
                   'v1-byte-identities-explicit-dose'}
    native_supported = {'qwen35': qwen_native, 'qwen35moe': qwen_native,
                        'gemma4': qwen_native - {'v1-writer', 'v1-writer-explicit-dose'},
                        'deepseek4': qwen_native - {'v1-absent-mode-additive'},
                        'deepseek41': set()}
    for case in cases:
        if case['error'] is None:
            expected = case['expected']
            case['native_binding_verdicts'] = {
                family: 'supported' if case['name'] in names else 'refused'
                for family, names in native_supported.items()}
            case['binding_verdicts'] = {
                family: 'supported' if native == 'supported'
                and expected['alpha_default'] is not None
                and not (family == 'deepseek4' and expected['hook'] == 'residual_stream_post_layer')
                else 'refused'
                for family, native in case['native_binding_verdicts'].items()}
            case['binding_identities'] = {}
            for family, verdict in case['binding_verdicts'].items():
                identity = None
                if verdict == 'supported':
                    # Independent coordinates and raw hashes derive directly
                    # from the byte consumer, not the Rust binding report.
                    stream = 'single'
                    identity = {key: expected[key] for key in
                                ('mode', 'hook', 'derived_at', 'rank', 'width', 'alpha_default', 'coverage')}
                    identity.update(alpha=expected['alpha_default'], stream_convention=stream,
                                    directions=[{key: row[key] for key in ('layer', 'direction', 'sha256')}
                                                for row in expected['directions']])
                case['binding_identities'][family] = identity
    return {'schema':'hf2q.glp.independent-corpus.v1', 'specification_revision':SPEC,
            'binding_targets':targets, 'cases':cases}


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
