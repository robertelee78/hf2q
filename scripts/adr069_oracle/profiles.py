"""C3 developer-only CPU target reference. Use the locked B2 source adapter.

The complete BF16 checkpoint is file-backed. Widen active expert slices and
selected PLE rows, not 256 experts or 128 table shards at once. No network,
converted candidate, generated prefix or installed Transformers is consulted.
"""
from contextlib import ExitStack
from functools import partial
import hashlib
import sys
from types import SimpleNamespace

import numpy as np
from safetensors import safe_open
import torch

from . import controls, reference as ref
from .reference import require, sha


class Experts:
    def __init__(self, weights, dtype):
        self.weights = weights
        self.dtype = dtype

    def __getitem__(self, index):
        return self.weights[int(index)].to(self.dtype)


def lookup(parts, dtype, ids):
    width = parts[0].size(0)
    values = [parts[i][j] for i, j in (divmod(x, width) for x in ids.flatten().tolist())]
    return torch.stack(values).reshape(*ids.shape, parts[0].size(1)).to(dtype)


def checkpoint(target, index, receipt):
    tensors = {}
    for part in sorted(set(index['weight_map'].values())):
        path = target / part
        record = receipt['files'][part]
        before = path.stat()
        with path.open('rb') as stream:
            require(before.st_size == record['size'] and
                    hashlib.file_digest(stream, 'sha256').hexdigest() == record['sha256'],
                    'unverified B1 member ' + part)
        with safe_open(path, framework='pt', device='cpu', backend='mmap') as file:
            for name in file.keys():
                require(name not in tensors and index['weight_map'][name] == part, 'B1 index mismatch')
                tensors[name] = file.get_tensor(name)
        after = path.stat()
        require((before.st_dev, before.st_ino, before.st_mtime_ns, before.st_ctime_ns) ==
                (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_ctime_ns), 'changed B1 member')
    require(tensors.keys() == index['weight_map'].keys(), 'incomplete HF source')
    return tensors


def model_for(engine, config, tensors, dtype):
    with torch.device('meta'):
        model = engine.Qwen4MoeModel(config)
    model.language_model.rotary_emb = engine.Qwen4MoeTextRotaryEmbedding(config.text_config)
    model.visual.rotary_emb = engine.Qwen4MoeVisionRotaryEmbedding(config.vision_config)
    # As in B2 real.Slices.attach, replace only the data access. All indexing,
    # expert dispatch, reductions, PLE decisions and masking are T's own code.
    tables = set()
    for name, module in model.named_modules():
        if name.endswith('mlp.experts'):
            for field in ('gate_up_proj', 'down_proj'):
                delattr(module, field)
                setattr(module, field, Experts(tensors[f'model.{name}.{field}'], dtype))
        elif name.endswith('ple_embedding'):
            # T looks at weight.device before dispatching even when the
            # embedding is offloaded. Preserve its original meta parameter.
            table = module.ngram_embedding
            shards = config.text_config.split_ngram_parts
            parts = [tensors[f'model.{name}.ngram_embedding.shard_{i}.weight'] for i in range(shards)]
            require(all(x.shape == (table.num_embeddings // shards, table.embedding_dim)
                        and x.dtype == torch.bfloat16 for x in parts), 'wrong PLE shard geometry')
            tables.add(name + '.ngram_embedding.weight')
            module.ngram_embedding.forward = partial(lookup, parts, dtype)
    state = {}
    for name in model.state_dict():
        if name in tables:
            continue
        value = tensors['model.' + name]
        state[name] = value.to(dtype) if value.is_floating_point() else value
    result = model.load_state_dict(state, strict=False, assign=True)
    require(len(tables) == 1 and set(result.missing_keys) == tables and not result.unexpected_keys,
            'incomplete T target')
    return model.eval(), tensors['lm_head.weight'].to(dtype)


def rows(engine, model, head, root, plan):
    for i, case in enumerate(plan['cases']):
        ids = torch.tensor([case['ids']])
        positions = torch.tensor(case['positions']).T[:, None, :]
        kinds = (ids == 248056).long() + 2 * (ids == 248057).long()
        binding = case['media']
        kind = plan['panel']
        if binding:
            grid = torch.tensor([binding['grid']])
            inferred, _ = model.get_rope_index(ids, kinds, grid if kind == 'image' else None,
                                              grid if kind == 'video' else None)
            controls.exact(positions, inferred, 'C3 media positions')
            path = root / f'{i}.patches'
            patches = np.fromfile(path, dtype='<f4')
            require(sha(patches) == binding['patches'], 'changed V1 input')
            features = model.visual(torch.from_numpy(patches).reshape(-1, 1536), grid).pooler_output
        else:
            require(not kinds.any() and torch.equal(positions, torch.arange(ids.numel()).expand_as(positions)),
                    'wrong C3 text positions')
        kv = ref.cache(engine, model.language_model.config)
        start = seen = 0
        for size in case['windows']:
            span = slice(start, start + size)
            count = int((kinds[:, span] != 0).sum())
            media = {}
            if count:
                media[kind] = SimpleNamespace(pooler_output=[features[seen:seen + count]])
                seen += count
            valid = ids.new_ones((1, start + size))
            result = model(input_ids=ids[:, span], cache=kv, position_ids=positions[..., span],
                           attention_mask=valid, mm_encoder_outputs=media)
            logits = (result['last_hidden_state'] @ head.T).contiguous()
            require(logits.dtype == head.dtype and logits.shape == (1, size, 248320)
                    and torch.isfinite(logits).all(), 'bad T logits')
            yield (logits.view(torch.uint16) if logits.dtype == torch.bfloat16 else logits).numpy()
            start += size
        require(start == ids.numel() and (not binding or seen == len(features)), 'partial CPU panel')


@torch.no_grad()
def capture(target, sources, root, plan):
    require(sys.byteorder == 'little', 'little-endian reference tapes required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data, origin = ref.sources(sources)
    engine = ref.load(data)
    controls.canonicalize(engine)
    raw, index, receipt = ref.checkpoint_metadata(target)
    weights = checkpoint(target, index, receipt)
    records = {}
    for mode, dtype in [('f32', torch.float32), ('bf16', torch.bfloat16)]:
        hashes = []
        for run in range(2):
            model, head = model_for(engine, ref.config(raw, tiny=False), weights, dtype)
            digest = hashlib.sha256()
            with ExitStack() as stack:
                if run == 0:
                    sink = stack.enter_context((root / ('logits.' + mode)).open('xb'))
                for block in rows(engine, model, head, root, plan):
                    if run == 0:
                        block.tofile(sink)
                    digest.update(block)
            hashes.append(digest.hexdigest())
            del model, head
        require(hashes[0] == hashes[1], 'independent runs differ: ' + mode)
        records[mode] = hashes
    return dict(runtime=torch.__version__, threads=torch.get_num_threads(), sources=origin,
                revision=receipt['revision'], hashes=records)
