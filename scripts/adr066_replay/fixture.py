"""Metadata-only bridge from the B3 main export to the 1017 converter."""
import hashlib
import json
import os
from pathlib import Path
import string
import struct
import subprocess

from adr066_oracle.checkpoint import hf_name
from adr066_replay.extract_candidates import digest, require
from adr066_synthetic_oracle import file_inventory
from verify_adr066_lossless import PROFILE, text_identity

INDEX = 'model.safetensors.index.json'


def write_json(path, obj):
    with path.open('x') as out:
        json.dump(obj, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')


def converter_name(name):
    # Invert B3's exporter, not a fuzzy match against GGUF tensor names.
    key = name.removeprefix('model.').replace('.self_attn.', '.attn.')
    if not key.startswith('vision.'):
        key = key.replace('.mlp.', '.ffn.')
    key = key.replace('.gate.e_score_correction_bias', '.gate.bias').replace('.weight_scale_inv', '.scale')
    require(hf_name(key) == name, name)
    return key


def rename_shards(source, directory, index, *, extra_weights=None):
    by_shard = {}
    for name, shard in index['weight_map'].items():
        by_shard.setdefault(shard, set()).add(name)
    mapped, payloads = {}, {}
    for shard, names in sorted(by_shard.items()):
        with source.file('checkpoint/' + shard).open('rb') as reader, (directory / shard).open('xb') as writer:
            size, = struct.unpack('<Q', reader.read(8))
            header = json.loads(reader.read(size))
            metadata = header.pop('__metadata__')
            require(header.keys() == names, f'B3 shard membership: {shard}')
            renamed = {'__metadata__': metadata}
            for name, descriptor in header.items():
                key = converter_name(name)
                require(key not in mapped, f'duplicate converter key: {key}')
                mapped[key] = shard
                renamed[key] = descriptor  # Preserve dtype, shape and data_offsets verbatim.
            encoded = json.dumps(renamed, separators=(',', ':'), sort_keys=True).encode()
            encoded += b' ' * (-len(encoded) % 8)
            writer.write(struct.pack('<Q', len(encoded)))
            writer.write(encoded)
            # Never deserialize weights, including packed FP4 and UE8M0 scale bytes.
            payload = hashlib.sha256()
            while block := reader.read(1024 * 1024):
                payload.update(block)
                writer.write(block)
            payloads[shard] = payload.hexdigest()
    if extra_weights:
        require(mapped.keys().isdisjoint(extra_weights), 'duplicate converter aliases')
        mapped.update(extra_weights)
    write_json(directory / INDEX, {**index, 'weight_map': mapped})
    return payloads


def write_tokenizer(directory, config, token_map):
    # ASCII pairs differ only in case. Engram assigns compressed IDs in vocabulary
    # order, so IDs i and i+32 both map to i. The harness feeds IDs, not text.
    lower = list(string.ascii_lowercase) + ['a' + c for c in 'abcdef']
    words = lower + [word.upper() for word in lower]
    require([lower.index(word.lower()) for word in words] == token_map, 'B3 Engram map')
    write_json(directory / 'tokenizer.json', {
        'version': '1.0', 'truncation': None, 'padding': None, 'added_tokens': [],
        'normalizer': None, 'pre_tokenizer': None, 'post_processor': None, 'decoder': None,
        'model': {'type': 'BPE', 'dropout': None, 'unk_token': None, 'continuing_subword_prefix': None,
                  'end_of_word_suffix': None, 'fuse_unk': False, 'byte_fallback': False,
                  'ignore_merges': False, 'vocab': {word: i for i, word in enumerate(words)},
                  'merges': [' '.join(word) for word in words if len(word) > 1]},
    })
    write_json(directory / 'tokenizer_config.json', {
        **{key: words[config[key + '_id']] for key in ('bos_token', 'eos_token', 'pad_token')},
        'add_bos_token': False, 'add_eos_token': False,
    })


def prepare_checkpoint(main, dspark, directory, token_map):
    config = main.json('checkpoint/config.json')
    index = main.json('checkpoint/' + INDEX)
    # The verifier retains three excluded zero ratios. Borrow only those fields
    # from B3 DSpark after binding every main tensor to the identical frozen shard.
    # Including mtp.* would request a separate drafter even with --text-only.
    other = dspark.json('checkpoint/' + INDEX)['weight_map']
    for key, shard in index['weight_map'].items():
        require(main.identities['checkpoint/' + shard] == dspark.identities['checkpoint/' + other[key]], key)
    draft_names = other.keys() - index['weight_map'].keys()
    require(all(key.startswith('model.mtp.') for key in draft_names), 'unexpected DSpark-only weights')
    excluded = {other[key] for key in draft_names}
    text = config['text_config']
    donor = dspark.json('checkpoint/config.json')['text_config']
    require(donor['compress_ratios'] == text['compress_ratios'] + [0, 0, 0]
            and donor['num_nextn_predict_layers'] == 3, 'excluded DSpark metadata')
    fields = ('compress_ratios', 'num_nextn_predict_layers')
    changes = {k: {'main': text[k], 'dspark': donor[k]} for k in fields}
    text.update({k: donor[k] for k in fields})
    # The generic B3 exporter serializes vision geometry even when the main
    # graph was constructed without ViT, image embeddings or VL router biases.
    require(not any('bias_vl' in name or name.startswith('model.vision.') for name in index['weight_map']),
            'main replay requires the text-only oracle')
    excluded_vision = config.pop('vision_config')
    config['vision_enabled'] = False
    directory.mkdir()
    write_json(directory / 'config.json', config)
    write_tokenizer(directory, config, token_map)
    payloads = rename_shards(main, directory, index)
    return {'source': 'main/seeded-a/checkpoint', 'text_config_from_dspark': changes,
            'excluded_vision_config': excluded_vision, 'vision_enabled': False,
            'excluded_dspark': {'tensor_count': len(draft_names), 'config': dspark.identities['checkpoint/config.json'],
                                'index': dspark.identities['checkpoint/' + INDEX],
                                'shards': {name: dspark.identities['checkpoint/' + name] for name in excluded}},
            'names': 'inverse of adr066_oracle.checkpoint.hf_name', 'tensor_count': len(index['weight_map']),
            'token_map': token_map, 'unchanged_payload_sha256': payloads, 'files': file_inventory(directory)}


def model_identity(output):
    descriptor = output / 'model.hf2q.json'
    publication = json.loads(descriptor.read_bytes())
    # The fresh directory has a single publication. Bind its content as well as
    # the descriptor: the local split resolver itself does not hash large shards.
    generation = publication['generation']
    manifest_path, = (output / '.hf2q-split-generations').glob(f'*/{generation}/manifest.hf2q.json')
    require(digest(manifest_path) == publication['manifest']['sha256'], 'manifest hash')
    manifest = json.loads(manifest_path.read_bytes())
    text = manifest['text']
    require(manifest['profile'] == PROFILE and manifest['generation'] == generation
            and not manifest['companions'] and text['architecture'] == 'deepseek41' and text['shards']
            and text['embedding_length'] == 1024 and text['identity_sha256'] == text_identity(text['shards']),
            'expected a lossless 1017 verifier only')
    paths = []
    for shard in text['shards']:
        path = manifest_path.parent / shard['name']
        require(path.stat().st_size == shard['bytes'] and digest(path) == shard['sha256'], path)
        paths.append(path)
    return {'publication_sha256': digest(descriptor), 'manifest_sha256': publication['manifest']['sha256'],
            'text_identity_sha256': text['identity_sha256']}, paths


def convert(output, binary, *, identify=model_identity):
    binary = Path(binary).resolve(strict=True)
    command = [str(binary), 'convert', str(output / 'checkpoint'), '--text-only', '--quant', PROFILE,
               '-o', str(output / 'model.hf2q.json')]
    flags = {'HF2Q_UNSAFE_EXPERIMENTS': '1'}
    identity = digest(binary)
    subprocess.run(command, env={**os.environ, **flags}, stdin=subprocess.DEVNULL, check=True)
    model, paths = identify(output)
    return {'command': command, 'environment': flags, 'hf2q_sha256': identity, 'model': model}, paths
