#!/usr/bin/env python3
"""ADR-066 V3: compare converted LLM routes on B3's already-merged image rows.

prepare --proof PROOF --output NEW_DIR --hf2q BINARY
    Run the lossless text converter, then point HF2Q_V3_REPLAY at NEW_DIR
    for the native graph test. The reduced B3 tower is not a 1017 projector.
compare --proof PROOF --output NEW_DIR > comparison.json
    Compare serial, matrix, split-image and flash routes to vision/seeded-a.
    This does not qualify image decoding, the V2 encoder or served quality.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

from safetensors.torch import load_file, save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_oracle import evidence, runner
from adr066_replay import engram, fixture, inventory, main
from adr066_replay.extract_candidates import digest, require
from adr066_replay.extract_engram import Source
from adr066_synthetic_oracle import file_inventory, outside_checkout
from verify_adr066_lossless import gguf, load

FIXTURE = 'hf2q.adr066-v3-mixed-fixture.v1'
FIRST = 'position.00000.'
TYPES = [0, 1, 2, 3]  # start, patch, newline, end


def inputs(proof):
    # G4 authenticates the summary and every variant's raw calibration.
    _, dspark, _, identities, _ = main.frozen_inputs(proof)
    diagnostic = load(main.THRESHOLDS.read_bytes())['diagnostic']
    locked, limits = diagnostic['evidence'], diagnostic['variants']['vision']
    summary = load((proof / 'calibration-summary.json').read_bytes())
    source = Source(proof / 'vision/seeded-a', summary['variants']['vision']['artifacts'])
    for name in source.identities:
        source.file(name)
    manifest = source.json('manifest.json')
    calibration = load((proof / 'vision/calibration.json').read_bytes())
    require(manifest['variant'] == calibration['variant'] == 'vision' and manifest['reduction_order'] == 'forward'
            and manifest['seed'] == calibration['seed'] == locked['seed']
            and calibration['schema'] == 'hf2q.adr066-oracle-calibration.v2'
            and calibration['recipe_sha256'] == locked['recipe_sha256']
            and manifest['source'] == calibration['source'] and manifest['source']['revision'] == locked['source_revision']
            and manifest['token_count'] == locked['tokens'] == 8 and not manifest['production_fallback']
            and not manifest['f32_for_bf16_deviations'], 'B3 vision source/recipe')
    require(manifest['environment'] == runner.environment(), f'B3 CPU environment required: {manifest["environment"]}')
    oracle = inventory.reference(source)
    require(len(oracle) == manifest['tensor_count'] == limits['baseline_tensors']
            and source.identities['tensor-inventory.json']['sha256'] == limits['baseline_inventory_sha256']
            and all(len(calibration[k]) == n for k, n in limits['aligned_calibration_counts'].items()),
            'B6 vision inventory or calibration membership')
    identities['vision_artifacts'] = source.identities
    identities['dspark_config'] = dspark.identities['checkpoint/config.json']
    teacher = oracle[FIRST + 'teacher_forced.tokens']
    image_id = source.json('checkpoint/config.json')['image_token_id']
    tokens = [image_id] * len(TYPES) + manifest['recipe']['tokens'][len(TYPES):8]
    require(image_id == manifest['model_args']['image_token_id'] and image_id not in tokens[len(TYPES):]
            and teacher.dtype == torch.int64 and teacher.tolist() == [tokens], 'mixed teacher-forced IDs')

    # These seven entries precede the LLM. Authenticate them, but never count
    # an oracle tower output as a native observation. Check the actual merge.
    tower = {FIRST + name for name in limits['tower_units_max']} | {FIRST + 'vision.types'}
    require(tower == {k for k in oracle if k.startswith((FIRST + 'vision.', FIRST + 'module.vision.',
                                                         FIRST + 'module.aligner.'))}, 'B3 vision boundary')
    image = {key: oracle[FIRST + key] for key in ('vision.types', 'vision.embeddings')}
    types, rows = image['vision.types'], image['vision.embeddings']
    require(types.dtype == torch.int64 and types.tolist() == TYPES and rows.dtype == torch.bfloat16
            and rows.shape == (1, len(TYPES), 1024) and torch.isfinite(rows).all(), 'B3 merged image')
    index = source.json('checkpoint/' + fixture.INDEX)['weight_map']
    for pos, name in enumerate(('model.image_start', None, 'model.image_newline', 'model.image_end')):
        raw = (source.tensor('checkpoint/' + index[name], name, 'BF16', [1024]) if name else
               source.tensor('oracle.safetensors', FIRST + 'module.aligner.call.0000.outputs', 'BF16', [1, 1024]))
        require(rows[0, pos].view(torch.uint8).numpy().tobytes() == raw, f'image row {pos}')
    identities['premerged_inputs'] = {key: evidence.tensor_identity(oracle.pop(key)) for key in sorted(tower)}
    return source, dspark, identities, manifest['recipe']['token_map'], tokens, image, oracle, limits, calibration


def checkpoint(directory, source, dspark, token_map):
    config = source.json('checkpoint/config.json')
    index = source.json('checkpoint/' + fixture.INDEX)
    # As in G4, only the two fields describing excluded draft stages come
    # from DSpark. Every payload (including VL biases) is the vision variant's.
    text = config['text_config']
    donor = dspark.json('checkpoint/config.json')['text_config']
    require(text['num_nextn_predict_layers'] == 0 and donor['num_nextn_predict_layers'] == 3
            and donor['compress_ratios'] == text['compress_ratios'] + [0, 0, 0], 'excluded draft metadata')
    changes = {k: {'vision': text[k], 'dspark': donor[k]} for k in ('compress_ratios', 'num_nextn_predict_layers')}
    text.update({k: donor[k] for k in changes})
    directory.mkdir()
    fixture.write_json(directory / 'config.json', config)
    fixture.write_tokenizer(directory, config, token_map)
    payloads = fixture.rename_shards(source, directory, index)
    return {'source': 'vision/seeded-a/checkpoint', 'text_config_from_dspark': changes,
            'token_map': token_map, 'tensor_count': len(index['weight_map']),
            'unchanged_payload_sha256': payloads, 'files': file_inventory(directory)}


def verify_backbone(shards, source, tokens, token_map):
    index = source.json('checkpoint/' + fixture.INDEX)['weight_map']
    outputs, biases = {}, {}
    with ExitStack() as stack:
        for path in shards:
            gguf(stack.enter_context(path.open('rb')), 'text', outputs)
        for layer in range(8):
            for suffix in ('', '_vl'):
                key = f'model.layers.{layer}.mlp.gate.e_score_correction_bias{suffix}'
                raw = source.tensor('checkpoint/' + index[key], key, 'F32', [16])
                name = f'blk.{layer}.exp_probs_b{suffix}.bias'
                tensor = outputs['text', name]
                require(tensor.dtype == 'F32' and tensor.shape == (16,) and tensor.read(0, tensor.nbytes) == raw, name)
                biases[name] = hashlib.sha256(raw).hexdigest()
    return {'routing_bias_sha256': biases,
            'engram': engram.verify(shards, source, tokens, token_map, image_prefix=len(TYPES))}


def prepare(output, binary, source, dspark, identities, token_map, tokens, image):
    output.mkdir()
    adapted = checkpoint(output / 'checkpoint', source, dspark, token_map)
    fixture.write_json(output / 'tokens.json', tokens)
    save_file(image, output / 'vision.safetensors')
    conversion, paths = fixture.convert(output, binary)
    fixture.write_json(output / 'provenance.json', {
        'schema': FIXTURE, 'inputs': identities, 'checkpoint': adapted, 'conversion': conversion,
        'backbone': verify_backbone(paths, source, tokens, token_map), 'tokens': tokens,
        'vision_sha256': digest(output / 'vision.safetensors'),
    })
    print(output / 'model.hf2q.json', output / 'tokens.json', output / 'vision.safetensors')


class MixedPosition(inventory.Position):
    def capture(self):
        x = self.tensors
        mask = x['image_mask']
        require(mask.dtype == torch.uint8 and mask.shape == (self.rows,)
                and mask[self.row].item() == int(self.pos < len(TYPES)), f'image mask at {self.pos}')
        require(x['tokens'].dtype == torch.int32 and x['tokens'].shape == (self.rows,)
                and x['hashes'].dtype == torch.int64 and x['hashes'].shape == (self.rows, 8)
                and x['logits'].dtype == torch.float32 and x['logits'].shape == (self.rows, 64), 'append geometry')
        super().capture()
        if self.pos >= len(TYPES):
            return  # B3 serial text calls have None, not a false mask tensor.
        image = mask[self.row].bool().view(1, 1)
        self.put('module.engram_hash.call.0000.inputs.2', ~image)
        for layer in range(8):
            self.put(f'module.layers.{layer}.call.0000.inputs.3', image)
            self.put(f'module.layers.{layer}.ffn.gate.call.0000.inputs.1', image.flatten())
        # Image rows must bypass injection even when incoming residual drift
        # would fit the layer's propagated B6 envelope.
        for layer in (1, 5):
            before = x[f'blk.{layer - 1}.residual_out'].reshape(self.rows, 4, 1024)[self.row]
            after = x[f'blk.{layer}.residual_in'].reshape(self.rows, 4, 1024)[self.row]
            require(torch.equal(before, after), f'Engram changed image row {self.pos}, layer {layer}')


def compare(output, source, identities, token_map, tokens, image, oracle, limits, calibration):
    provenance = output / 'provenance.json'
    prep = load(provenance.read_bytes())
    ids = load((output / 'tokens.json').read_bytes())
    require(prep['schema'] == FIXTURE and prep['inputs'] == identities and prep['tokens'] == tokens == ids
            and all(type(i) is int for i in ids) and prep['checkpoint']['token_map'] == token_map
            and prep['checkpoint']['files'] == file_inventory(output / 'checkpoint'), 'fixture inputs changed')
    model, paths = fixture.model_identity(output)
    require(prep['conversion']['model'] == model and prep['backbone'] == verify_backbone(paths, source, tokens, token_map),
            'converted publication changed')
    path = output / 'vision.safetensors'
    supplied = load_file(path)
    require(prep['vision_sha256'] == digest(path) and supplied.keys() == image.keys()
            and all(evidence.tensor_identity(supplied[k]) == evidence.tensor_identity(v) for k, v in image.items()),
            'not the B3 merged image')
    raw = (output / 'logits.json').read_bytes()
    reference = {k: oracle[k] for k in (f'position.{pos:05d}.logits' for pos in range(len(tokens)))}
    routes = main.compare_routes(output, load(raw), tokens, reference, limits['target'], oracle, calibration,
                                 position=MixedPosition)
    expected = {'vision.safetensors'}
    for route in routes.values():
        expected.update(route['inventory']['files'])
    require(expected == {p.name for p in output.glob('*.safetensors')}, 'unexpected capture membership')
    return {'schema': 'hf2q.adr066-v3-mixed-trace.v1', 'scope': 'B6 vision LLM from premerged B3 rows only',
            'inputs': identities, 'environment': runner.environment(), 'model': model, 'backbone': prep['backbone'],
            'tokens': tokens, 'chunks': main.CHUNKS, 'image_types': TYPES, 'dead_prefix': len(TYPES),
            'derived': 'logical layer, router and inverted Engram masks from captured append image_mask',
            'vision_sha256': prep['vision_sha256'], 'provenance_sha256': digest(provenance),
            'logits_sha256': hashlib.sha256(raw).hexdigest(), 'routes': routes,
            'passed': all(route['passed'] for route in routes.values())}


def run():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('prepare', 'compare'):
        command = commands.add_parser(action)
        command.add_argument('--proof', required=True, type=Path)
        command.add_argument('--output', required=True, type=outside_checkout)
        if action == 'prepare':
            command.add_argument('--hf2q', required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.is_relative_to(args.proof.resolve()), 'keep replay outputs outside B3 evidence')
    runner.configure(1)
    source, dspark, identities, token_map, tokens, image, oracle, limits, calibration = inputs(args.proof)
    if args.action == 'prepare':
        prepare(args.output, args.hf2q, source, dspark, identities, token_map, tokens, image)
        return 0
    result = compare(args.output, source, identities, token_map, tokens, image, oracle, limits, calibration)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(run())
