"""Stream a single official 1214 donor prefill through the final compressed KV owner."""
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from adr066_replay import trained
from verify_adr066_lossless import Files, digest, load
from verify_adr066_reference_lock import CHUNK_BYTES, file_identity, stream_member
from . import checkpoint, kernels, runner
from .graft import INVENTORY, OWNERS, PROFILE, sha
from .kernels import require
from .reference import reference

AUDIT_SHA256 = '0fe207be0539c596c8aa83b203682096733ad082eb8f7d45023c37b8fe923e16'


def audited_map(path):
    audit = trained.AUDIT.read_bytes()
    require(sha(audit) == AUDIT_SHA256, 'wrong C9a audit')
    report = json.loads(audit)['audit']
    publication = report['publication']
    require(report['inventory_sha256'] == INVENTORY and publication['profile'] == PROFILE, 'unbound C9a publication')
    member, = (entry for entry in publication['members'] if entry['name'] == 'model-00001-of-00009.gguf')
    path = path.resolve(strict=True)
    with Files() as files:
        stream = files.member(path.parent, path.name, member['bytes'])
        require(digest(stream) == member['sha256'], 'wrong C9a metadata digest')
        mapping = trained.token_map(stream)
        files.unchanged()
    require(len(mapping) == 129280 and min(mapping) == 0 and max(mapping) == 99091, 'wrong Engram vocabulary')
    return mapping, {'audit_sha256': AUDIT_SHA256, 'generation': publication['generation'],
                     'text_identity_sha256': publication['text_identity_sha256'], 'metadata': member}


def verify_snapshot(root, official, receipt, *, initial):
    """Reuse the independent full payload pass only for unchanged, B2-locked LFS files."""
    expected = official['files']
    require(receipt['proof'] == 'fresh-local-payload-hashes' and receipt['repo'] == official['repo']
            and receipt['revision'] == official['revision'] and receipt['files'].keys() == expected.keys()
            and receipt['bytes'] == sum(item['size'] for item in expected.values()), 'wrong B2 payload receipt')
    buffer = bytearray(CHUNK_BYTES) if initial else None
    for name, pin in expected.items():
        path = (root / name).resolve(strict=True)
        record = receipt['files'][name]
        require(path.is_relative_to(root) and path.is_file() and record['size'] == pin['size'] == path.stat().st_size
                and record['git_blob_sha1'] == pin['git_blob_sha1']
                and record['file_identity'] == list(file_identity(path.stat())), f'changed checkpoint member: {name}')
        if 'lfs_sha256' in pin:
            require(record['sha256'] == pin['lfs_sha256'], f'wrong B2 payload SHA-256: {name}')
        elif initial:
            # Includes the exact index, tokenizer, config and Python used to execute the pass.
            require(record == stream_member(root, name, pin, buffer), f'wrong B2 file: {name}')


class LayerReader(checkpoint.Checkpoint):
    """Keep a single mmap per participating shard for the lifetime of a block."""
    @contextmanager
    def scope(self, prefix):
        with ExitStack() as stack:
            self.stack, self.opened, self.loaded = stack, {}, set()
            yield
            expected = {key for key in self.weight_map if key.startswith(prefix)}
            require(self.loaded == expected, f'incomplete or unexpected parameters for {prefix}: '
                    f'{sorted(self.loaded ^ expected)[:4]}')
            self.opened.clear()

    def tensor(self, name):
        require(name in self.weight_map and name not in self.loaded, f'missing or repeated parameter: {name}')
        shard = self.weight_map[name]
        if shard not in self.opened:
            self.opened[shard] = self.stack.enter_context(safe_open(self.directory / shard, framework='pt', device='cpu'))
        self.loaded.add(name)
        return self.opened[shard].get_tensor(name)


def bind_mapped(module, reader, prefix):
    """Bind meta shells without copying the vocab, Engram or 384 experts into RAM."""
    for name, shell in module.named_parameters():
        full = prefix + name
        source = reader.parameter(full)
        if shell.dtype == torch.float4_e2m1fn_x2:
            require(source.dtype == torch.int8, f'expected packed signed expert bytes: {full}')
            source = source.view(shell.dtype)
        require(shell.is_meta and source.device.type == 'cpu' and source.dtype == shell.dtype
                and source.shape == shell.shape, f'wrong mapped shape or dtype: {full}')
        parent, _, key = name.rpartition('.')
        target = module.get_submodule(parent)
        setattr(target, key, torch.nn.Parameter(source, requires_grad=False))
    # Linear.forward passes only weight; the official quantized Linear constructor
    # points its extra attribute to the scale Parameter that was just replaced.
    for part in module.modules():
        if hasattr(part, 'weight') and part.weight.dtype == torch.float4_e2m1fn_x2:
            part.weight.scale = part.scale


def load_block(model, layer, args, layout, reader):
    prefix = f'layers.{layer}.'
    embedding, expert = model.ParallelEngramEmbedding, model.Expert

    def table_shell(*shape):
        with torch.device('meta'):
            return embedding(*shape)

    def expert_shell(*shape, **kwargs):
        # Shared experts are FP8 and loaded by the normal checkpoint adapter.
        if kwargs.get('dtype') != torch.float4_e2m1fn_x2:
            return expert(*shape, **kwargs)
        with torch.device('meta'):
            return expert(*shape, **kwargs)

    model.ParallelEngramEmbedding, model.Expert = table_shell, expert_shell
    try:
        with checkpoint.parameter_allocation():
            block = model.Block(layer, args, layout).eval()
    finally:
        model.ParallelEngramEmbedding, model.Expert = embedding, expert
    # The pinned loader handles wo_a decoding and compressor promotions. Exclude
    # the mapped subtrees from its copying traversal; no forward until all bind.
    experts = block.ffn.experts
    del block.ffn.experts
    reader.load(block, prefix, skip_engram_table=True)
    bind_mapped(experts, reader, prefix + 'ffn.experts.')
    block.ffn.experts = experts
    if block.engram is not None:
        bind_mapped(block.engram.embed, reader, prefix + 'engram.embed.')
    return block


def tensor_sha(tensor):
    return sha(memoryview(tensor.contiguous().view(torch.uint8).numpy()))


def prefill(model, args, reader, ids):
    require(tuple(args.kv_source_layers) == tuple(OWNERS) and args.n_layers == 40 and args.head_dim == 512
            and tuple(args.index_source_layers) == (*OWNERS, 24, 28, 32, 36)
            and tuple(args.compress_ratios[:40]) == (0, 0) + (2,) * 18 + (1,) * 20,
            'unsupported compressed topology')
    tokens = torch.tensor([ids], dtype=torch.int64)
    layout = model.EngramLayout.from_args(args)
    state = model.NgramHashState(args, layout, None)
    state.cache.zero_()
    hashes = state(tokens, 0)
    with reader.scope('embed.'):
        with torch.device('meta'):
            embedding = model.ParallelEmbedding(args.vocab_size, args.dim)
        bind_mapped(embedding, reader, 'embed.')
        hidden = embedding(tokens).unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        del embedding
    pre_mix = model.make_identity_pre_mix(hidden, args.hc_mult)
    trace = {'embedding_sha256': tensor_sha(hidden), 'initial_pre_mix_sha256': tensor_sha(pre_mix),
             'engram_token_map_i64_sha256': tensor_sha(state.token_map), 'engram_rows_local': {}, 'blocks': []}
    published = {}
    for layer in range(max(OWNERS) + 1):
        with reader.scope(f'layers.{layer}.'):
            block = load_block(model, layer, args, layout, reader)
            if block.engram is not None:
                slot = block.engram.layer_hash_index
                rows = hashes[:, :, slot, :]
                require(((rows >= 0) & (rows < layout.num_embeddings[slot])).all().item(), 'Engram row out of range')
                trace['engram_rows_local'][layer] = rows[0].tolist()
                hidden = block.engram(hidden, rows, None)
            hidden, pre_mix = block(hidden, 0, pre_mix, None)
            record = {'layer': layer, 'residual_sha256': tensor_sha(hidden), 'pre_mix_sha256': tensor_sha(pre_mix),
                      'shards': sorted(reader.opened), 'parameters': len(reader.loaded)}
            require(block.attn.is_kv_source == (layer in OWNERS), 'unexpected publication site')
            if layer in OWNERS:
                ratio = OWNERS[layer][0]
                # Attention._compress_kv publishes only AFTER RoPE and group-16 E4M3
                # fake quantization. Never use compressor output or the indexer cache.
                cache = model.shared_attn.compress_kv
                require(cache is block.attn.compress_kv_cache and cache.dtype == torch.bfloat16,
                        f'wrong shared publication at layer {layer}')
                published[layer] = cache[0, :len(ids) // ratio]
                record.update(rope_positions=list(range(0, len(ids), ratio)),
                              kv_bf16_sha256=tensor_sha(published[layer]),
                              donor_topk_with_window_offset=model.shared_attn.topk_idxs[0].tolist())
            trace['blocks'].append(record)
            del block
        print(f'completed trained donor block {layer}', file=sys.stderr, flush=True)
    return published, trace


def produce(options, official):
    require(all(type(i) is int and 0 <= i < 129280 and i != 129264 for i in options.ids), 'invalid text donor ID')
    runner.configure(options.threads)
    root = options.checkpoint.resolve(strict=True)
    raw = options.receipt.read_bytes()
    receipt = load(raw)
    verify_snapshot(root, official, receipt, initial=True)
    mapping, publication = audited_map(options.metadata)
    implementation = runner.implementation_identity()
    scripts = Path(__file__).resolve().parents[1]
    for path in ('adr066_replay/trained.py', 'verify_adr066_reference_lock.py', 'verify_adr066_lossless.py'):
        implementation[path] = sha((scripts / path).read_bytes())
    reader = LayerReader(root)
    require(reader.official and set(reader.weight_map.values()) ==
            {name for name in official['files'] if name.endswith('.safetensors')}, 'wrong checkpoint shard catalog')
    source = root / 'inference'
    with reference(source, mapping) as (model, _, provenance):
        require(provenance['inventory_sha256'] == INVENTORY, 'unbound official source')
        args = runner.real_config(model, source, len(options.ids))
        with torch.inference_mode(), kernels.reduction_order('forward'):
            published, trace = prefill(model, args, reader, options.ids)
    verify_snapshot(root, official, receipt, initial=False)
    return published, {'authority': 'official trained Flash-1214 text prefill through layer 20, B3 CPU kernels',
                       'donor_ids': options.ids, 'source': provenance, 'checkpoint_root': str(root),
                       'receipt_sha256': sha(raw), 'receipt': receipt, 'engram_source': publication,
                       'environment': runner.environment(), 'implementation': implementation,
                       'model_args': asdict(args), 'reduction_order': 'forward', 'trace': trace}
