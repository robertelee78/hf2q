"""Convert the complete B3 DSpark text export; bind both publication members."""
import hashlib
import struct
import uuid
from pathlib import Path

import torch
from safetensors.torch import save_file

from adr066_replay import fixture
from adr066_replay.extract_candidates import require
from adr066_synthetic_oracle import file_inventory
from verify_adr066_lossless import (Files, MANIFEST, PROFILE, digest, document,
                                    text_identity, unique, verify_hash)


def bias_aliases(source):
    # model.py:1129 always runs the text router. B3 exports no VL branch;
    # the production converter requires all three VL vectors and discards
    # them only after bitwise comparison. Copy the exact F32 payloads.
    index = source.json('checkpoint/' + fixture.INDEX)['weight_map']
    aliases = {}
    for stage in range(3):
        key = f'model.mtp.{stage}.mlp.gate.e_score_correction_bias'
        data = source.tensor('checkpoint/' + index[key], key, 'F32', [8])
        aliases[fixture.converter_name(key) + '_vl'] = data
    return aliases


def checkpoint(directory, source, token_map, aliases):
    config = source.json('checkpoint/config.json')
    index = source.json('checkpoint/' + fixture.INDEX)
    weights = index['weight_map']
    require(not any('bias_vl' in k or k.startswith('model.vision.') for k in weights), 'expected text-only B3')
    excluded = config.pop('vision_config')
    config['vision_enabled'] = False
    directory.mkdir()
    fixture.write_json(directory / 'config.json', config)
    fixture.write_tokenizer(directory, config, token_map)
    shard = 'dspark-text-bias-aliases.safetensors'
    save_file({key: torch.frombuffer(bytearray(raw), dtype=torch.float32) for key, raw in aliases.items()},
              directory / shard, metadata={'format': 'pt'})
    index['metadata']['total_size'] += sum(map(len, aliases.values()))
    payloads = fixture.rename_shards(source, directory, index, extra_weights=dict.fromkeys(aliases, shard))
    return {'source': 'dspark/seeded-a/checkpoint', 'tensor_count': len(weights),
            'names': 'inverse of adr066_oracle.checkpoint.hf_name', 'unchanged_payload_sha256': payloads,
            'excluded_vision_config': excluded, 'vision_enabled': False, 'token_map': token_map,
            'text_only_bias_aliases': {k: {'copied_from': k.removesuffix('_vl'),
                                           'sha256': hashlib.sha256(v).hexdigest()} for k, v in aliases.items()},
            'files': file_inventory(directory)}


def model_identity(output, aliases):
    with Files() as files:
        descriptor = files.member(output, 'model.hf2q.json')
        publication_sha = digest(descriptor)
        pub = document(descriptor, 65536)
        gen = pub['generation']
        require(pub['schema_version'] == 1 and pub['kind'] == 'hf2q.split-gguf.publication'
                and str(uuid.UUID(gen)) == gen, 'invalid split publication')
        leaf = Path(descriptor.name).name.encode()
        key = hashlib.sha256(b'hf2q\0split-gguf-publication\0v1\0' + struct.pack('<Q', len(leaf)) + leaf).hexdigest()
        root = output / '.hf2q-split-generations' / key / gen

        def member(record, name=None):
            require(name is None or record['name'] == name, f'expected {name}')
            f = files.member(root, record['name'], record['bytes'])
            verify_hash((f, record['sha256'], False))
            return f

        manifest = document(member(pub['manifest'], MANIFEST))
        require(manifest['schema_version'] == 1 and manifest['kind'] == 'hf2q.split-gguf.manifest'
                and manifest['generation'] == gen and manifest['profile'] == PROFILE, 'generation/profile')
        if pub['conversion_receipt'] is not None:
            member(pub['conversion_receipt'], MANIFEST + '.receipt.json')
        text = manifest['text']
        shards = text['shards']
        target = text_identity(shards)
        require(shards and text['architecture'] == 'deepseek41' and text['embedding_length'] == 1024
                and text['identity_sha256'] == target, 'wrong verifier binding')
        stem = shards[0]['name'].removesuffix(f'-00001-of-{len(shards):05}.gguf')
        paths = [Path(member(row, f'{stem}-{i:05}-of-{len(shards):05}.gguf').name)
                 for i, row in enumerate(shards, 1)]
        draft, = manifest['companions']
        require(draft['role'] == 'dspark-drafter' and draft['architecture'] == 'dflash'
                and draft['embedding_length'] == 1024 and draft['target_identity_sha256'] == target,
                'wrong drafter binding')
        record = draft['file']
        member(record, 'dspark.gguf')
        receipts = unique((r['name'], r) for r in manifest['evidence'])
        require(receipts.keys() == {'conversion.tensor-receipt.json', 'dspark.source-receipt.json',
                                    'dspark.gguf.tensor-conversion.json'}, 'conversion evidence membership')
        stored = document(member(receipts['conversion.tensor-receipt.json']))
        require(stored['schema_version'] == 1 and stored['kind'] == 'hf2q.split-gguf.stored-evidence'
                and stored['quant_selector'] == PROFILE and stored['shards'] == shards
                and len(stored['experts']) == 8 * 16 * 3 and len(stored['engram']) == 2, 'text tensor receipt')
        expert = receipts['dspark.gguf.tensor-conversion.json']
        raw = document(member(expert))
        require(raw['schema_version'] == 1 and len(raw['experts']) == 3 * 8 * 3
                and raw['output_sha256'] == record['sha256'] and raw['output_bytes'] == record['bytes'],
                'drafter tensor receipt')
        lineage = document(member(receipts['dspark.source-receipt.json']))
        require(lineage['schema_version'] == 1 and lineage['target_text_identity_sha256'] == target
                and lineage['drafter_sha256'] == record['sha256'] and lineage['drafter_bytes'] == record['bytes']
                and lineage['expert_receipt_sha256'] == expert['sha256'], 'drafter lineage')
        dense = unique((row['source_name'], row) for row in lineage['tensors'])
        biases = unique((row['source_name'], row) for row in lineage['text_only_biases'])
        require(len(dense) == 69 and biases.keys() == aliases.keys(), 'drafter dense and text-only bias inventory')
        for name, payload in aliases.items():
            row = biases[name]
            text_name = name.removesuffix('_vl')
            sha = hashlib.sha256(payload).hexdigest()
            require(row['text_source_name'] == text_name and row['disposition'] == 'validated_equal_text_only_branch'
                    and row['source_payload']['sha256'] == dense[text_name]['source_payload']['sha256'] == sha
                    and row['decoded_f32_sha256'] == dense[text_name]['decoded_f32_sha256'] == sha, name)
        files.unchanged()
    return {'publication_sha256': publication_sha, 'manifest_sha256': pub['manifest']['sha256'],
            'text_identity_sha256': target, 'drafter_sha256': record['sha256']}, paths
