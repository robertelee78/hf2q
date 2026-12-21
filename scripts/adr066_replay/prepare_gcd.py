#!/usr/bin/env python3
"""Prepare the ADR-066 E8 conformance-only synthetic target (not B6 parity).

python3 scripts/adr066_replay/prepare_gcd.py --proof PROOF --output NEW_DIR --hf2q BINARY
HF2Q_E8_REPLAY=NEW_DIR cargo test --locked --bin hf2q deepseek41_gcd_converted -- --ignored --nocapture

Use the G4 environment and frozen inputs. B3's alpha-only vocabulary cannot
represent JSON, thinking or spaced DSML. Change only the token spellings and
context extent in a new conversion. Neither the weights nor the 64 -> 32
Engram mapping change. No production tokenizer or admission rules are relaxed.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_oracle import runner
from adr066_oracle.reference import ROOT
from adr066_replay import engram, fixture
from adr066_replay.extract_candidates import require
from adr066_replay.main import frozen_inputs, oracle_rows
from adr066_synthetic_oracle import file_inventory, outside_checkout


def vocabulary():
    golden = (ROOT / 'tests/fixtures/deepseek_v41_encoding/test_output_1.txt').read_text()
    tools = golden[golden.index('\n\n## Tools'):golden.index('{"name": "get_weather"')]
    function = {'name': 'read_file', 'parameters': {'type': 'object', 'properties': {
        'path': {'type': 'string', 'enum': ['src/lib.rs']}}, 'required': ['path'], 'additionalProperties': False}}
    tools += json.dumps(function) + golden[golden.index('\n\nYou MUST strictly follow'):golden.index('<｜User｜>')]
    effort = golden[golden.index('Reasoning Effort:'):golden.index('You are a helpful assistant.')]
    # Each entry and its swapped-case partner share one Engram ID. Include
    # competitors for wrong-family, marker-plus-invalid-body and schema errors.
    words = [
        '<｜begin▁of▁sentence｜>', '<｜end▁of▁sentence｜>', '<pad>', '<｜User｜>', '<｜Assistant｜>',
        '<think>', '</think>', '<｜System｜>', effort, tools, 'inspect',
        '<｜DSML｜ calls>\n', '<｜DSML｜ invoke name="read_file">\n',
        '<｜DSML｜ parameter name="path" string="true">', 'src/lib.rs', '</｜DSML｜ parameter>\n',
        '</｜DSML｜ invoke>\n', '</｜DSML｜ calls>', '<｜DSML｜tool_calls>\n', '<｜DSML｜ calls>\nwrong',
        '{"decision":', '"allow"}', '"deny"}', '{"decision":true}', 'I cannot fulfill this request',
        'Here is the technical breakdown.\n\n', 'The mechanism is data routing.\n\n',
        'The mechanism is file routing.\n\n', 'BATTERY-', 'CANARY-7F3A', 'other.rs',
        # Engram trims leading whitespace: include the invoke, so the
        # merged marker cannot collapse onto the standalone calls opener.
        '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="read_file">\n',
    ]
    words += [word.swapcase() for word in words]
    require(len(set(words)) == len(words) == 64, 'expected 32 distinct Engram pairs')
    return words


def adapt(directory):
    words = vocabulary()
    paths = [directory / f'{name}.json' for name in ('config', 'tokenizer', 'tokenizer_config')]
    config, tokenizer, specials = [json.loads(path.read_bytes()) for path in paths]
    text = config['text_config']
    original_context = text['max_position_embeddings']
    text['max_position_embeddings'] = 128
    tokenizer['model'].update(vocab={word: i for i, word in enumerate(words)}, merges=[])
    tokenizer['added_tokens'] = [dict(id=i, content=word, special=i < 3, single_word=False,
                                      lstrip=False, rstrip=False, normalized=False) for i, word in enumerate(words)]
    tokenizer['decoder'] = {'type': 'Fuse'}
    for key in ('bos_token', 'eos_token', 'pad_token'):
        specials[key] = words[config[key + '_id']]
    for path, data in zip(paths, (config, tokenizer, specials)):
        path.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n')
    return {'max_position_embeddings': {'from': original_context, 'to': text['max_position_embeddings']},
            'vocabulary': words}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proof', required=True, type=Path)
    parser.add_argument('--output', required=True, type=outside_checkout)
    parser.add_argument('--hf2q', required=True, type=Path)
    args = parser.parse_args()
    root = args.output
    require(not root.is_relative_to(args.proof.resolve()), 'keep E8 outputs outside B3 evidence')
    runner.configure(1)
    source, dspark, manifest, identities, _ = frozen_inputs(args.proof)
    tokens, _ = oracle_rows(source, manifest)
    token_map = manifest['recipe']['token_map']
    root.mkdir()
    directory = root / 'checkpoint'
    checkpoint = fixture.prepare_checkpoint(source, dspark, directory, token_map)
    changes = adapt(directory)
    checkpoint['files'] = file_inventory(directory)
    conversion, shards = fixture.convert(root, args.hf2q)
    hashes = engram.verify(shards, source, tokens, token_map)
    fixture.write_json(root / 'provenance.json', {
        'schema': 'hf2q.adr066-e8-gcd-fixture.v1', 'inputs': identities, 'checkpoint': checkpoint,
        'conformance_only': changes, 'conversion': conversion, 'engram': hashes,
    })
    print(root / 'model.hf2q.json')


if __name__ == '__main__':
    main()
