"""Compact seeded recipes; generated HF shards remain outside the checkout."""
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path, PurePosixPath

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from . import kernels


def synthetic_config(model, variant, length):
    kernels.require(variant in ("main", "dspark", "vision"), "unknown fixture variant")
    args = model.ModelArgs(
        max_batch_size=1, max_seq_len=length + 8, temperature=0,
        dim=1024, moe_inter_dim=512, n_layers=8, n_mtp_layers=3 if variant == "dspark" else 0,
        vocab_size=64, n_heads=64, head_dim=512, rope_head_dim=64,
        n_routed_experts=16, n_activated_experts=6, index_n_heads=32,
        index_head_dim=128, index_topk=512, window_size=128, hc_mult=4,
        q_lora_rank=128, o_lora_rank=64, o_groups=8, route_scale=1.5, swiglu_limit=10.,
        compress_ratios=(0, 0, 2, 2, 2, 1, 1, 1) + ((0, 0, 0) if variant == "dspark" else ()),
        kv_source_layers=(2, 5), index_source_layers=(2, 4, 5, 6, 7),
        candidate_source_layer=5, candidate_topk_blocks=1, candidate_block_size=2,
        engram_layer_ids=(1, 5), engram_num_embeddings=(256, 256),
        engram_max_ngram_size=3, engram_vocab_size=17, engram_n_heads=2,
        engram_head_dim=32, engram_compressed_vocab_size=32,
        dspark_block_size=2 if variant == "dspark" else 0,
        dspark_target_layer_ids=(5, 6, 7) if variant == "dspark" else (),
        dspark_markov_rank=32, dspark_n_routed_experts=8, dspark_n_activated_experts=3,
        vision_n_layers=1 if variant == "vision" else 0, vision_dim=64,
        vision_n_heads=4, vision_inter_dim=128, vision_patch_size=2,
        vision_downsample_ratio=2, vision_min_pixels=16, vision_max_n_token=16,
        image_token_id=63,
    )
    validate_synthetic(args)
    return args


def validate_synthetic(args):
    expected = {"dim": 1024, "moe_inter_dim": 512, "n_layers": 8,
                "n_routed_experts": 16, "n_activated_experts": 6,
                "n_heads": 64, "head_dim": 512, "index_n_heads": 32,
                "index_head_dim": 128, "index_topk": 512, "hc_mult": 4, "window_size": 128}
    for name, value in expected.items():
        kernels.require(getattr(args, name) == value, f"synthetic geometry mismatch: {name}")
    kernels.require(tuple(args.compress_ratios[:8]) == (0, 0, 2, 2, 2, 1, 1, 1), "synthetic compression schedule mismatch")
    kernels.require(args.candidate_topk_blocks * args.candidate_block_size < args.max_seq_len - 8,
                    "fixture must actually exercise candidate pruning")
    if args.dspark_block_size:
        kernels.require((args.dspark_n_routed_experts, args.dspark_n_activated_experts) == (8, 3), "DSpark geometry mismatch")
    kernels.require(args.engram_head_dim % 32 == 0, "Engram width must be divisible by 32")


def hf_name(name):
    name = name.replace(".attn.", ".self_attn.")
    if not name.startswith("vision."):
        name = name.replace(".ffn.", ".mlp.")
    if name.endswith(".scale"):
        name = name[:-5] + "weight_scale_inv"
    if ".gate." in name:
        name = name.replace(".bias_vl", ".e_score_correction_bias_vl")
        if name.endswith(".bias"):
            name = name[:-4] + "e_score_correction_bias"
    return "model." + name


def hf_config(args):
    rename = {"dim": "hidden_size", "moe_inter_dim": "moe_intermediate_size",
              "n_layers": "num_hidden_layers", "n_heads": "num_attention_heads",
              "rope_head_dim": "qk_rope_head_dim", "norm_eps": "rms_norm_eps",
              "n_activated_experts": "num_experts_per_tok", "score_func": "scoring_func",
              "route_scale": "routed_scaling_factor", "window_size": "sliding_window",
              "kv_source_layers": "kv_source_layer_ids", "index_source_layers": "index_source_layer_ids",
              "candidate_source_layer": "candidate_source_layer_id", "engram_pad_id": "engram_pad_token_id",
              "n_mtp_layers": "num_nextn_predict_layers", "dspark_n_activated_experts": "dspark_num_experts_per_tok"}
    excluded = {"max_batch_size", "max_seq_len", "temperature", "dtype", "expert_dtype", "image_token_id",
                "original_seq_len", "rope_factor", "beta_fast", "beta_slow"}
    text = {rename.get(key, key): value for key, value in asdict(args).items()
            if key not in excluded and not key.startswith("vision_")}
    text.update(model_type="deepseek_v41_text", max_position_embeddings=args.max_seq_len,
                num_key_value_heads=1, hidden_act="silu", tie_word_embeddings=False,
                attention_bias=False, attention_dropout=0., use_cache=True,
                rope_scaling={"rope_type": "yarn", "factor": args.rope_factor, "beta_fast": args.beta_fast,
                              "beta_slow": args.beta_slow, "original_max_position_embeddings": args.original_seq_len})
    vision_names = {"n_layers": "num_hidden_layers", "dim": "hidden_size", "n_heads": "num_attention_heads",
                    "inter_dim": "intermediate_size", "max_n_token": "max_image_tokens"}
    vision = {vision_names.get(key.removeprefix("vision_"), key.removeprefix("vision_")): value
              for key, value in asdict(args).items() if key.startswith("vision_")}
    vision["model_type"] = "deepseek_v41_vision"
    return {"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dtype": "bfloat16",
            "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2, "image_token_id": args.image_token_id,
            "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
                                    "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
            "text_config": text, "vision_config": vision}


def seed_for(seed, name):
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little") % (2**63)


def random_values(shape, generator, name):
    if name.endswith("norm.weight") or name.endswith("q_weight") or name.endswith("k_weight"):
        return torch.ones(shape, dtype=torch.float32)
    if name.endswith("_scale"):
        return torch.full(shape, .1, dtype=torch.float32)
    scale = .1 if len(shape) < 2 else shape[-1]**-.5 * .5
    values = torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    if name.endswith("_base"):
        values[8:] += torch.eye(4).flatten() * 2
    return values


def encode_fp8_weight(values, block=32):
    rows, width = values.shape
    kernels.require(width % block == 0, "FP8 checkpoint width is not block aligned")
    padded = torch.nn.functional.pad(values, (0, 0, 0, -rows % block))
    tiles = padded.unflatten(0, (-1, block)).unflatten(-1, (-1, block))
    scale = kernels.pow2_ceil(tiles.abs().amax((1, 3)).clamp_min(1e-4) / 448.)
    quant = (tiles / scale[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quant.flatten(2, 3).flatten(0, 1)[:rows].contiguous(), scale.to(torch.float8_e8m0fnu)


@contextmanager
def parameter_allocation():
    """Allow FP4 shell allocation, not nondeterministic numerical algorithms.

    torch's debug garbage-filler has no FP4 kernel. Every parameter byte is
    overwritten by initialize()/Checkpoint.load() before a forward is allowed.
    Constructor buffers use explicit zero/full/computed values; the sole empty
    Engram history is zeroed by the caller before leaving allocation scope.
    """
    previous = torch.utils.deterministic.fill_uninitialized_memory
    torch.utils.deterministic.fill_uninitialized_memory = False
    try:
        yield
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = previous


def initialize(module, seed, prefix=""):
    """Initialize at most 32 rows of unquantized weights at a time."""
    parameters = dict(module.named_parameters())
    written = set()
    with torch.no_grad():
        for name, parameter in parameters.items():
            if name.endswith(".scale"):
                continue
            generator = torch.Generator(device="cpu").manual_seed(seed_for(seed, prefix + name))
            scale_parameter = parameters.get(name.removesuffix("weight") + "scale")
            if parameter.dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2):
                logical_width = parameter.size(1) * (2 if parameter.dtype == torch.float4_e2m1fn_x2 else 1)
                for start in range(0, parameter.size(0), 32):
                    stop = min(start + 32, parameter.size(0))
                    values = random_values((stop - start, logical_width), generator, name)
                    if parameter.dtype == torch.float4_e2m1fn_x2:
                        quant, scales = kernels.fp4_act_quant(values)
                        scale_parameter[start:stop].view(torch.uint8).copy_(scales.view(torch.uint8))
                    elif ".engram.embed." in "." + name:
                        quant, scales = kernels.act_quant(values, 32, "ue8m0", torch.float8_e8m0fnu)
                        scale_parameter[start:stop].view(torch.uint8).copy_(scales.view(torch.uint8))
                    else:
                        quant, scales = encode_fp8_weight(values)
                        scale_parameter[start // 32:(stop + 31) // 32].view(torch.uint8).copy_(scales.view(torch.uint8))
                    parameter[start:stop].view(torch.uint8).copy_(quant.view(torch.uint8))
                written.add(name.removesuffix("weight") + "scale")
            else:
                parameter.copy_(random_values(tuple(parameter.shape), generator, name).to(parameter.dtype))
            written.add(name)
    kernels.require(written == parameters.keys(), "parameter initialization did not cover every tensor")
    return {"parameter_count": len(written),
            "parameter_bytes_written": sum(p.numel() * p.element_size() for p in parameters.values()),
            "coverage": "all parameter tensors and their scale tensors overwritten before forward"}


def write_checkpoint(module, args, directory, prefix=""):
    directory = Path(directory)
    directory.mkdir()
    state = dict(module.named_parameters())
    groups = {}
    for name in state:
        full = prefix + name
        # One layer per shard; ties appear only once in named_parameters().
        parts = full.split(".")
        group = ".".join(parts[:2]) if parts[0] in ("layers", "mtp") else parts[0]
        groups.setdefault(group, []).append(name)
    weight_map, total = {}, 0
    for number, names in enumerate(groups.values(), 1):
        shard = {}
        for name in names:
            tensor = state[name].detach()
            full = prefix + name
            if full.endswith("wo_a.weight"):
                quant, scale = encode_fp8_weight(tensor.float())
                shard[hf_name(full)] = quant
                shard[hf_name(full.removesuffix("weight") + "scale")] = scale
            else:
                if tensor.dtype == torch.float4_e2m1fn_x2:
                    tensor = tensor.view(torch.int8)
                # The reference promotes head/confidence and pooled compressor
                # projections from checkpoint BF16 to F32 for computation.
                elif (full.endswith("head.weight") or ".confidence_head.proj.weight" in full
                      or ".compressor.wkv.weight" in full or ".compressor.wgate.weight" in full):
                    tensor = tensor.to(torch.bfloat16)
                shard[hf_name(full)] = tensor.contiguous()
        filename = f"model-{number:05d}-of-{len(groups):05d}.safetensors"
        save_file(shard, str(directory / filename), metadata={"format": "pt"})
        for name, tensor in shard.items():
            kernels.require(name not in weight_map, "duplicate checkpoint tensor")
            weight_map[name] = filename
            total += tensor.numel() * tensor.element_size()
    (directory / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, sort_keys=True, indent=2) + "\n")
    (directory / "config.json").write_text(json.dumps(hf_config(args), sort_keys=True, indent=2) + "\n")
    (directory / "oracle_model_args.json").write_text(json.dumps(asdict(args), sort_keys=True, indent=2) + "\n")


class Checkpoint:
    def __init__(self, directory):
        self.directory = Path(directory)
        index = json.loads((self.directory / "model.safetensors.index.json").read_text())
        self.weight_map = index["weight_map"]
        kernels.require(self.weight_map, "empty checkpoint index")
        # The published 1017 checkpoint uses official module paths. The
        # synthetic HF export renames projections, bias and scale tensors.
        # Bind the namespace once; never fill a missing key from the other.
        self.official = "layers.0.attn.wq_a.weight" in self.weight_map
        for name, shard in self.weight_map.items():
            path = PurePosixPath(shard)
            kernels.require(len(path.parts) == 1 and path.suffix == ".safetensors" and not path.is_absolute(),
                            "checkpoint index contains unsafe shard path")
            kernels.require((self.directory / shard).resolve().parent == self.directory.resolve(), "escaping checkpoint shard")
        for shard in set(self.weight_map.values()):
            with safe_open(self.directory / shard, framework="pt", device="cpu") as source:
                expected = {name for name, member in self.weight_map.items() if member == shard}
                kernels.require(set(source.keys()) == expected, "checkpoint index/shard membership differs")

    def tensor(self, name):
        kernels.require(name in self.weight_map, f"missing checkpoint tensor: {name}")
        with safe_open(self.directory / self.weight_map[name], framework="pt", device="cpu") as source:
            return source.get_tensor(name)

    def parameter(self, name):
        return self.tensor(name if self.official else hf_name(name))

    def load(self, module, prefix="", skip_engram_table=False):
        with torch.no_grad():
            for name, target in module.named_parameters():
                full = prefix + name
                if skip_engram_table and name in ("engram.embed.weight", "engram.embed.scale"):
                    continue
                source = self.parameter(full)
                if full.endswith("wo_a.weight"):
                    scale = self.parameter(full.removesuffix("weight") + "scale").float()
                    kernels.require(source.dtype == torch.float8_e4m3fn and scale.shape == (source.size(0) // 32, source.size(1) // 32),
                                    "invalid FP8 wo_a encoding")
                    source = (source.float().unflatten(0, (-1, 32)).unflatten(-1, (-1, 32)) * scale[:, None, :, None]).flatten(2, 3).flatten(0, 1).to(torch.bfloat16)
                if target.dtype == torch.float4_e2m1fn_x2:
                    kernels.require(source.dtype == torch.int8, "FP4 checkpoint must use signed packed bytes")
                    source = source.view(target.dtype)
                kernels.require(tuple(source.shape) == tuple(target.shape), f"checkpoint shape mismatch: {full}")
                promoted = target.dtype == torch.float32
                kernels.require(source.dtype == target.dtype or (promoted and source.dtype == torch.bfloat16),
                                f"checkpoint dtype mismatch: {full}")
                if source.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.float4_e2m1fn_x2):
                    target.view(torch.uint8).copy_(source.view(torch.uint8))
                else:
                    target.copy_(source)


def allocation_plan(module):
    parameter_bytes = sum(p.numel() * p.element_size() for p in module.parameters())
    buffer_bytes = sum(p.numel() * p.element_size() for p in module.buffers())
    # Conservative bound, not a measured peak: resident module, one HF shard,
    # snapshots, calibration tensors and temporary CPU reduction workspaces.
    return {"resident_parameter_bytes": parameter_bytes, "resident_buffer_bytes": buffer_bytes,
            "reserved_memory_bytes": 3 * parameter_bytes + buffer_bytes + 512 * 1024**2,
            "checkpoint_disk_upper_bytes": 2 * parameter_bytes + 16 * 1024**2,
            "measurement": "shape-derived reservation bound, not measured RSS"}
