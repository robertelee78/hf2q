"""ADR-066 C10: bind a local IQ split publication to the native 1214 collection."""
import hashlib
import json
from pathlib import Path
import re
import struct

from verify_adr066_iq_peer import PROFILES


C7B = Path(__file__).resolve().parents[1] / 'docs/research/ADR-066-c7b-1214-results.json'
ORIGIN = ('https://github.com/robertelee78/hf2q/blob/192b4c55fba09170748ba9a59aae422431ae5520/'
          'docs/research/ADR-066-c7b-1214-results.json')
TYPES = {0: ('F32', 1, 4), 8: ('Q8_0', 32, 34), 13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210),
         16: ('IQ2_XXS', 256, 66), 18: ('IQ3_XXS', 256, 98), 21: ('IQ3_S', 256, 110),
         22: ('IQ2_S', 256, 82), 30: ('BF16', 1, 2)}
ARRAYS = {'hf2q.imatrix.datasets': (8, 1), 'deepseek41.ple.layers': (4, 2),
          'deepseek41.engram.table_rows_per_layer': (4, 2)}
TABLE = 'per_layer_token_embd.weight'
# The IQ profiles keep these matrices as the source has them.
STEERING = {'.hc_attn_fn.weight': 'F32', '.hc_ffn_fn.weight': 'F32', '.ffn_gate_inp.weight': 'BF16'}
TABLE_ROWS = [384006168, 384016682]


def check_source(source, official):
    # Reconstruct the local receipt, not a Hub identity. The caller compares
    # this snapshot to C9a, including controls not covered by the LFS lock.
    if (set(source) != {'kind', 'root', 'snapshot_sha256', 'files'} or
            source['kind'] != 'local_directory' or not isinstance(source['root'], str) or not source['root'] or
            not isinstance(source['files'], list)):
        raise ValueError('expected local IQ conversion')
    shards = {name: item for name, item in official.items() if name.endswith('.safetensors')}
    if len(shards) != 48:
        raise ValueError('incomplete Flash-1214 inventory')
    h = hashlib.sha256(b'hf2q.local-source.v1\0')
    previous = ''
    for item in source['files']:
        name, size, sha = item['path'], item['size'], item['sha256']
        if (set(item) != {'path', 'size', 'sha256'} or name <= previous or
                not re.fullmatch('[0-9a-f]{64}', sha) or type(size) is not int or not 0 <= size < 2**64):
            raise ValueError(f'invalid local source record: {name}')
        previous = name
        if name.endswith('.safetensors'):
            locked = shards.pop(name, None)
            if not locked or (size, sha) != (locked['size'], locked['lfs_sha256']):
                raise ValueError(f'wrong Flash-1214 source shard: {name}')
        path = name.encode()
        h.update(struct.pack('<Q', len(path)))
        h.update(path)
        h.update(struct.pack('<Q', size))
        h.update(sha.encode())
    if shards or h.hexdigest() != source['snapshot_sha256']:
        raise ValueError('incomplete or inconsistent Flash-1214 snapshot')


def banks(profile):
    gate_up, down, _ = PROFILES[profile]
    for layer in range(40):
        for role, codec, rows, width in [('gate', gate_up, 2304, 5120), ('up', gate_up, 2304, 5120),
                                         ('down', down, 5120, 2304)]:
            yield layer, role, f'blk.{layer}.ffn_{role}_exps.weight', codec, (384, rows, width)


def check_bindings(bindings, profile, audit):
    # C7b measured only routed banks, never the dense Engram table. Counts
    # must agree across projections, including the audited unobserved experts.
    if not isinstance(bindings, list) or len(bindings) != 120:
        raise ValueError('incomplete native IQ bindings')
    by_name = {b['target_tensor']: b for b in bindings}
    for layer, role, name, codec, (experts, rows, width) in banks(profile):
        binding = by_name.get(name)
        if not binding:
            raise ValueError(f'missing native IQ binding: {name}')
        counts = binding['counts']
        expected = dict(source_tensor=name, target_tensor=name, start_row=0, rows=experts * rows,
                        n_per_row=width, n_mat=experts, codec=codec, counts=counts, disposition='applied_tensor')
        if (binding != expected or any(type(binding[k]) is not type(v) for k, v in expected.items()) or
                not isinstance(counts, list) or len(counts) != experts or any(type(c) is not int for c in counts)):
            raise ValueError(f'invalid native IQ binding: {name}')
        if role == 'gate':
            observed = audit['layers'][layer]
            if (observed['layer'] != layer or sum(counts) != audit['assignments_per_bank'] or
                    (min(counts), max(counts)) != (observed['min'], observed['max']) or
                    [i for i, c in enumerate(counts) if not c] != observed['zero']):
                raise ValueError(f'counts differ from C7b: {name}')
            gate_counts = counts
        elif counts != gate_counts:
            raise ValueError(f'projection counts differ: {name}')


def check_receipt(conversion, manifest, path, profile, official):
    output = dict(path=str(path), size=manifest['bytes'], sha256=manifest['sha256'])
    if (set(conversion) != {'schema_version', 'source', 'converter', 'quant_selector', 'output',
                            'excluded_dspark', 'excluded_vision', 'peak_chunk_bound', 'imatrix'} or
            conversion['schema_version'] != 3 or type(conversion['schema_version']) is not int or
            conversion['quant_selector'] != profile or conversion['output'] != output or
            type(conversion['output']['size']) is not int):
        raise ValueError('wrong IQ conversion receipt')
    converter = conversion['converter']
    if (set(converter) != {'package', 'version', 'git_commit'} or converter['package'] != 'hf2q' or
            not isinstance(converter['version'], str) or not converter['version'] or
            not re.fullmatch('[0-9a-f]{40}', converter['git_commit'])):
        raise ValueError('invalid IQ converter identity')
    for key in ('excluded_dspark', 'excluded_vision'):
        exclusion = conversion[key]
        count = exclusion.get('tensor_count')
        if (type(count) is not int or count < 0 or set(exclusion) != {'tensor_count', 'status'} or
                exclusion['status'] != ('excluded_from_base_gguf' if count else 'none_detected')):
            raise ValueError(f'inconsistent IQ receipt: {key}')
    peak = conversion['peak_chunk_bound']
    bounds = {'max_chunk_elements', 'max_input_f32_bytes', 'max_f16_roundtrip_f32_bytes',
              'max_quantized_payload_bytes', 'max_working_vec_bytes'}
    if (set(peak) != bounds | {'strategy', 'scope'} or
            any(not isinstance(peak[k], str) or not peak[k] for k in ('strategy', 'scope')) or
            any(type(peak[k]) is not int or peak[k] < 0 for k in bounds)):
        raise ValueError('invalid IQ peak chunk receipt')
    check_source(conversion['source'], official)
    raw = C7B.read_bytes()
    lock = json.loads(raw)
    report, audit = lock['report'], lock['audit']
    if (lock['schema'] != 'hf2q.adr066.c7b.1214.v1' or report['dataset'] != 'cdv3' or
            report['imatrix_sha256'] != audit['sha256'] or report['banks'] != 120 or
            report['assignments_per_bank'] != audit['assignments_per_bank']):
        raise ValueError('inconsistent C7b calibration lock')
    identity = dict(sha256=audit['sha256'], bytes=lock['imatrix_bytes'], origin_url=ORIGIN,
                    datasets=['cdv3'], reference_lock_sha256=hashlib.sha256(raw).hexdigest())
    calibration = conversion['imatrix']
    if (not isinstance(calibration, dict) or set(calibration) != identity.keys() | {'bindings'} or
            type(calibration['bytes']) is not int or any(calibration[k] != v for k, v in identity.items())):
        raise ValueError('expected non-interim native C7b imatrix')
    check_bindings(calibration['bindings'], profile, audit)
    return dict(identity, binding_count=report['banks'], assignments_per_bank=audit['assignments_per_bank'],
                zero_count_gate_experts=sum(len(row['zero']) for row in audit['layers']))


def check_metadata(meta, calibration):
    expected = {'deepseek41.block_count': 40, 'deepseek41.embedding_length': 5120,
                'deepseek41.expert_count': 384, 'deepseek41.expert_used_count': 6,
                'deepseek41.expert_feed_forward_length': 2304, 'deepseek41.ple.layers': [1, 14],
                'deepseek41.embedding_length_per_layer_input': 256}
    if (any(meta.get(k) != v or type(meta[k]) is not type(v) for k, v in expected.items()) or
            meta.get('deepseek41.engram.table_rows_per_layer', TABLE_ROWS) != TABLE_ROWS):
        raise ValueError('wrong Flash-1214 geometry')
    # Native serde writes this same binding array compactly into shard zero.
    encoded = json.dumps(calibration['bindings'], separators=(',', ':'))
    fields = {k.removeprefix('hf2q.imatrix.'): v for k, v in meta.items() if k.startswith('hf2q.imatrix.')}
    if ('hf2q.quantization.interim' in meta or fields != dict(
            sha256=calibration['sha256'], origin_url=calibration['origin_url'], datasets=calibration['datasets'],
            reference_lock_sha256=calibration['reference_lock_sha256'], bindings=encoded)):
        raise ValueError('wrong native IQ imatrix metadata')
    return hashlib.sha256(encoded.encode()).hexdigest()


def check_tensors(outputs, profile):
    selected = {name: (codec.upper(), shape) for _, _, name, codec, shape in banks(profile)}
    selected[TABLE] = PROFILES[profile][2].upper(), (sum(TABLE_ROWS), 256)
    for (scope, name), tensor in outputs.items():
        if scope != 'text':
            continue
        if name in selected:
            if (tensor.dtype, tensor.shape) != selected.pop(name):
                raise ValueError(f'wrong IQ codec or shape: {name}')
        else:
            control = len(tensor.shape) == 1 or name.endswith('.engram_gate.weight')
            dense = next((ty for end, ty in STEERING.items() if name.endswith(end)), 'Q8_0')
            if (name.endswith('_exps.weight') or len(tensor.shape) not in (1, 2) or
                    tensor.dtype != ('F32' if control else dense)):
                raise ValueError(f'unexpected IQ text storage: {name}')
    if selected:
        raise ValueError(f'missing IQ tensor: {next(iter(selected))}')
