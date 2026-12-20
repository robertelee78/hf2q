# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers==4.57.3", "tiktoken==0.12.0", "blobfile==3.1.0"]
# ///
"""Independent C3 input check in E1's isolated environment. Never load model weights."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from generate_qwen4_encoding import LOCK, member, reference


def expand(target, tokenizer):
    # As in V0, compile only the digest-checked processor method. Do not import
    # processor dependencies or allow a checkpoint to supply an auto-loader.
    name = 'processing_qwen4.py'
    tree = ast.parse(member(target, name))
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Qwen4VLProcessor']
    method, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_expand_pad_ids']
    scope = {}
    exec(compile(ast.Module([method], type_ignores=[]), name, 'exec'), scope)
    processor = SimpleNamespace(image_token_id=248056, video_token_id=248057, tokenizer=tokenizer)
    return scope['_expand_pad_ids'].__get__(processor)


def check(target, root):
    raw = (root / 'panel.json').read_bytes()
    panel = json.loads(raw)
    requests = json.loads((root / 'requests.json').read_bytes())
    if panel['panel'] not in ('image', 'video') or requests['panel'] != panel['panel']:
        raise ValueError('expected a C3 media panel')
    module, tokenizer = reference(target)
    encoder = module.Qwen4ChatEncoder(tokenizer)
    replace = expand(target, tokenizer)
    # Fixed B3 256x256 RGB and 4s/30fps vectors, not values inferred from the
    # panel under test. V0 selects 0,17,34,51,68,85,102,119 and pairs neighbors.
    image = '<|image_pad|>' * 64
    video = ''.join(f'<{t} seconds><|vision_start|>' + '<|video_pad|>' * 64 + '<|vision_end|>'
                    for t in ('0.3', '1.4', '2.5', '3.7'))
    for i, (case, request) in enumerate(zip(panel['cases'], requests['cases'], strict=True)):
        messages = case['padded_messages'] or request['chat']['messages']
        segments = encoder.encode(messages=messages, add_generation_prompt=True, enable_thinking=False)
        base = encoder.to_tokens(segments)
        ids = replace(base, iter([image]), iter([video]))
        if case['ids'] != ids:
            first = next((j for j, pair in enumerate(zip(ids, case['ids'])) if pair[0] != pair[1]),
                         min(len(ids), len(case['ids'])))
            raise ValueError(f"{panel['panel']} case {i}: checkpoint ID mismatch at row {first} "
                             f"({len(ids)} expected, {len(case['ids'])} supplied)")
    return dict(revision=LOCK['revision'], panel_sha256=hashlib.sha256(raw).hexdigest(),
                processor=LOCK['files']['processing_qwen4.py']['sha256'], cases=len(panel['cases']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('root', type=Path)
    print(json.dumps(check(**vars(parser.parse_args()))))
