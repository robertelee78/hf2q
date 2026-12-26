"""Derive the real compressed Engram vocabulary from authenticated source/tokenizer."""
import argparse
import array
import ast
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer


INVENTORY = Path(__file__).resolve().parents[2] / 'docs/research/adr066-reference-inventory.json'


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _verified(directory, name, entry):
    data = (directory / name).read_bytes()
    expected = entry['files']['inference/' + name if name in ('engram.py', 'config.json') else name]
    blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
    if len(data) != expected['size'] or blob != expected['git_blob_sha1']:
        raise ValueError(f'Unauthenticated token-map source: {name}')
    return data, dict(bytes=len(data), git_blob_sha1=blob, sha256=_sha(data))


class TokenizerView:
    def __init__(self, tokenizer):
        self.backend_tokenizer = tokenizer

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size()


def build(directory):
    directory = Path(directory)
    inventory = INVENTORY.read_bytes()
    entry = json.loads(inventory)['hub']['official']
    source, source_identity = _verified(directory, 'engram.py', entry)
    tokenizer, tokenizer_identity = _verified(directory, 'tokenizer.json', entry)
    tree = ast.parse(source.decode())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == 'build_compressed_token_map']
    if len(functions) != 1:
        raise ValueError('Official compressed-token-map function changed')
    # Execute only this exact, authenticated normalization function. No model,
    # synthetic token map, remote code import or hash-state approximation.
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(directory / 'engram.py'), 'exec'), namespace)
    backend = Tokenizer.from_str(tokenizer.decode())
    lookup, count = namespace['build_compressed_token_map'](TokenizerView(backend))
    config_data, config_identity = _verified(directory, 'config.json', entry)
    config = json.loads(config_data)
    if len(lookup) != config['vocab_size'] or count != config['engram_compressed_vocab_size']:
        raise ValueError('Derived Engram vocabulary differs from authenticated model geometry')
    if set(lookup) != set(range(count)):
        raise ValueError('Compressed token map has missing IDs')
    encoded = array.array('I', lookup)
    if encoded.itemsize != 4:
        raise ValueError('Token-map encoding requires U32')
    if sys.byteorder != 'little':
        encoded.byteswap()
    return dict(schema='hf2q/adr066-m2-compressed-token-map-v1',
                repository=entry['repo'], revision=entry['revision'],
                inventory_sha256=_sha(inventory), source=source_identity, config=config_identity,
                tokenizer=tokenizer_identity, tokenizers_version=version('tokenizers'),
                implementation_sha256=_sha(Path(__file__).read_bytes()),
                encoding='U32LE compressed ID per vocabulary ID',
                token_map_u32le_sha256=_sha(memoryview(encoded).cast('B')),
                compressed_vocabulary=count, lookup=lookup)


def checked(document, directory):
    actual = build(directory)
    if json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False) != json.dumps(
            actual, sort_keys=True, separators=(',', ':'), allow_nan=False):
        raise ValueError('Engram map does not reproduce from authenticated source/tokenizer')
    return actual['lookup']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    document = build(args.source)
    with args.output.open('x') as out:
        json.dump(document, out, sort_keys=True, separators=(',', ':'), allow_nan=False)
        out.write('\n')
    print(json.dumps({key: value for key, value in document.items() if key != 'lookup'}, sort_keys=True))


if __name__ == '__main__':
    main()
