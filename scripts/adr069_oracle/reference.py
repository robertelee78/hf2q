"""CPU-only adapter for the B1 sources. Never import a checkout or installed Transformers.

Only `fetch` accesses the network. Parse verified bytes, not paths which could
change after verification. Keep eager math/cache bodies; drop HF registration,
acceleration, autoloading, capture and documentation decorators. MT is the
pinned mlx-vlm fusion expression on Torch tensors, not an MLX execution claim.
"""
import __future__
import abc
import ast
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
import urllib.request

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / 'docs/research'
RECIPE = ROOT / 'scripts/fixtures/adr069-oracle.json'
LOCK = RESEARCH / 'adr069-070-reference-sources.json'
PAYLOAD = RESEARCH / 'adr069-target-payload-receipt.json'
MODEL = 'modeling_qwen4_moe.py'
MTP = 'qwen4_exp_mtp.py'
FILES = {
    'T': ['src/transformers/' + file for file in (
        'cache_utils.py', 'masking_utils.py', 'vision_utils.py',
        'models/qwen4_moe/configuration_qwen4_moe.py', 'models/qwen4_moe/' + MODEL)],
    'V': ['mlx_vlm/speculative/drafters/qwen4_exp_mtp/' + MTP],
    'P': ['ggml/src/ggml-quants.c'],
}
# Additional files at the same two B1 revisions, not included in the common lock.
EXTRA = {
    'src/transformers/masking_utils.py': '248a7bead88ba40d212c28ec6381c7f9f1905f2140ead4260236423a815d5fb2',
    'ggml/src/ggml-quants.c': '1665bffa9c0ef0e692f8799523a729879960a6aa07adaa32f9efb41f7076a3da',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(data, digest, name):
    require(sha(data) == digest, f'identity mismatch: {name}')
    return data


def sources(directory, fetch=False):
    recipe = json.loads(RECIPE.read_bytes())
    lock = json.loads(verified(LOCK.read_bytes(), recipe['sources_sha256'], LOCK))['sources']
    data, origins = {}, {}
    for key, files in FILES.items():
        upstream = lock[key]
        for name in files:
            digest = upstream['sha256'].get(name, EXTRA.get(name))
            url = f"https://raw.githubusercontent.com/{upstream['repo']}/{upstream['revision']}/{name}"
            path = directory / Path(name).name
            if fetch and not path.exists():
                with urllib.request.urlopen(url, timeout=30) as stream:
                    body = verified(stream.read(512_000), digest, name)
                directory.mkdir(exist_ok=True, parents=True)
                with path.open('xb') as out:
                    out.write(body)
            with path.open('rb') as stream:
                data[path.name] = verified(stream.read(512_001), digest, name)
            origins[path.name] = {'url': url, 'sha256': digest}
    return data, origins


def checkpoint_metadata(directory):
    recipe = json.loads(RECIPE.read_bytes())
    receipt = json.loads(verified(PAYLOAD.read_bytes(), recipe['payload_receipt_sha256'], PAYLOAD))
    documents = []
    for name in ('config.json', 'model.safetensors.index.json'):
        member = receipt['files'][name]
        with (directory / name).open('rb') as stream:
            documents.append(json.loads(verified(stream.read(member['size'] + 1), member['sha256'], name)))
    return *documents, receipt


class EagerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def post_init(self):
        # Parameters are explicitly filled/reloaded by the recipe, never HF initialization.
        self.eval()

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def get_input_embeddings(self):
        return self.language_model.embed_tokens


class VisionConfig(SimpleNamespace):
    @property
    def num_attention_heads(self):
        return self.num_heads


class TextConfig(SimpleNamespace):
    def get_text_config(self):
        return self


def config(raw, tiny):
    text = TextConfig(**raw['text_config'], seed=1234, norm_topk_prob=True, _attn_implementation='eager')
    vision = VisionConfig(**raw['vision_config'], _attn_implementation='eager',
                          rope_parameters={'rope_type': 'axial', 'rope_theta': 10000.0})
    if tiny:
        # One complete 3:1 period. Keep real IDs, vocabulary, all 16 PLE heads,
        # 4 streams, GVA ratio, partial rotary, shared expert, media and MTP.
        text.__dict__.update(hidden_size=16, hc_lowrank=4, num_hidden_layers=4,
                             head_dim=32, num_attention_heads=4, num_key_value_heads=1,
                             indexer_head_dim=16, indexer_budget=8, linear_key_head_dim=8,
                             linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
                             num_experts=8, num_experts_per_tok=2, moe_intermediate_size=12,
                             shared_expert_intermediate_size=12, ple_embed_dim=16,
                             ngram_vocab_size_base=97, split_ngram_parts=4)
        text.rope_parameters = dict(text.rope_parameters, mrope_section=[2, 1, 1])
        vision.__dict__.update(depth=1, hidden_size=16, num_heads=2, intermediate_size=32,
                               out_hidden_size=16, num_position_embeddings=16)
    text.layer_types = ['indexed_attention' if t == 'full_attention' else t
                        for t in text.layer_types[:text.num_hidden_layers]]
    return SimpleNamespace(**{**raw, 'text_config': text, 'vision_config': vision})


def cache(ref, text):
    return ref.Cache(layers=[ref.LinearAttentionLayer(number_of_states=3 if i + 1 in text.ple_layer_ids else 1)
                             if t == 'linear_attention' else ref.DynamicCompressedLayer()
                             for i, t in enumerate(text.layer_types)])


def declarations(source, filename, include, namespace):
    tree = ast.parse(source, filename=filename)
    tree.body = [node for node in tree.body if include(node)]
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            node.decorator_list = [d for d in node.decorator_list if isinstance(d, ast.Name)
                                   and d.id in ('staticmethod', 'property', 'abstractmethod')]
    exec(compile(tree, filename, 'exec', flags=__future__.annotations.compiler_flag), namespace)


def load(data):
    ref = ModuleType('adr069_pinned')
    ns = vars(ref)
    ns.update(torch=torch, nn=nn, F=F, math=math, itertools=itertools, ABC=abc.ABC,
              abstractmethod=abc.abstractmethod, defaultdict=collections.defaultdict,
              is_torchdynamo_exporting=torch.onnx.is_in_onnx_export,
              is_torchdynamo_compiling=torch.compiler.is_compiling, is_tracing=lambda _: torch.jit.is_tracing(),
              is_flash_attention_requested=lambda c: c._attn_implementation.startswith('flash'),
              get_max_seqlen=lambda cu, *a, **kw: int(cu.diff().max()),
              torch_compilable_check=require, Qwen4MoePreTrainedModel=EagerModel,
              GradientCheckpointingLayer=nn.Module, MoeModelOutputWithPast=dict,
              Qwen4MoeBaseModelOutputWithPast=dict, BaseModelOutputWithPooling=SimpleNamespace,
              OutputRecorder=lambda cls, index: (cls, index),
              ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda name, eager: {'eager': eager}[name]),
              ACT2FN={'silu': F.silu, 'sigmoid': torch.sigmoid,
                      'gelu_pytorch_tanh': lambda x: F.gelu(x, approximate='tanh')})
    for file, names in (
        ('cache_utils.py', ('CacheLayerMixin', 'DynamicLayer', 'DynamicCompressedLayer', 'StaticLayer',
                            'StaticCompressedLayer', 'LinearAttentionCacheLayerMixin', 'LinearAttentionLayer',
                            'Cache', 'DummyLayer')),
        ('masking_utils.py', ('create_compression_mask', 'create_recurrent_attention_mask',
                              'build_selection_mask', 'build_attention_mask_from_topk')),
        ('vision_utils.py', ('get_vision_attention_seqlens', 'get_vision_cu_seqlens', 'get_vision_position_ids',
                             '_interpolation_axis_taps_weights', 'get_vision_interpolation_indices_and_weights')),
    ):
        declarations(data[file], file, lambda n: getattr(n, 'name', None) in names, ns)
    ns['ALL_COMPRESSED_CACHES'] = {'indexed_attention'}
    # T:75-987 contains the kernels and hash constants; 1037-2020 text/vision;
    # 2036-2405 is the multimodal splice. Exclude pretrained loading and registration.
    declarations(data[MODEL], MODEL, lambda n: 75 <= n.lineno <= 987 or 1037 <= n.lineno <= 2020
                 or getattr(n, 'name', None) == 'Qwen4MoeModel', ns)
    ns['AutoModel'] = SimpleNamespace(from_config=lambda c: (
        ref.Qwen4MoeTextModel if isinstance(c, TextConfig) else ref.Qwen4MoeVisionModel)(c))
    # Only the two tensor methods; no MLX imports, no vendor dispatch.
    cls = next(n for n in ast.parse(data[MTP]).body if getattr(n, 'name', '') == 'Qwen4ExpMTPDraftModel')
    methods = [n for n in cls.body if getattr(n, 'name', '') in ('_target_hidden', 'fuse_inputs')]
    declarations(ast.unparse(ast.Module(body=methods, type_ignores=[])), MTP, lambda n: True, ns)
    return ref
