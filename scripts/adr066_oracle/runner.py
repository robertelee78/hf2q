"""Execute official forwards; no reimplementation of the transformer graph."""
from dataclasses import asdict
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform

import torch
from PIL import Image
from safetensors.torch import load_file
from . import checkpoint, evidence, kernels
from .reference import reference


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "dependencies": {name: importlib.metadata.version(name)
                             for name in ("torch", "numpy", "safetensors", "sympy", "Pillow")},
            "device": "cpu", "threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def implementation_identity():
    package = Path(__file__).resolve().parent
    files = [package.parent / "adr066_synthetic_oracle.py", *sorted(package.glob("*.py"))]
    return {str(path.relative_to(package.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}


def configure(threads):
    kernels.require(1 <= threads <= 8, "oracle CPU thread count must be 1..8")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_default_device("cpu")


def tokens_for(recipe, length):
    values = recipe["tokens"]
    kernels.require(length >= 4 and length <= len(values), "token count outside deterministic recipe")
    return torch.tensor([values[:length]], dtype=torch.int64)


def vision_inputs(instance, image, args):
    # Lossless in-memory pixels; pinned image_processor performs resizing,
    # normalization, patch extraction and token-type layout, not a local clone.
    pixels = bytes((index * 37 + 11) % 256 for index in range(4 * 4 * 3))
    buffer = io.BytesIO()
    Image.frombytes("RGB", (4, 4), pixels).save(buffer, format="PNG")
    patches, nh, nw, lh, lw = image.load_image({"data": buffer.getvalue()}, args)
    types = image.image_token_types(lh, lw)
    item = image.ImageInput(0, patches, nh, nw, types)
    hidden = instance.embed(torch.full((1, types.numel()), args.image_token_id, dtype=torch.int64))
    instance.merge_image_embeddings([[item]], hidden)
    return hidden.detach(), types, patches


def serial(model, image, instance, args, recipe, length, trace):
    tokens = tokens_for(recipe, length)
    image_hidden, image_types = None, None
    if args.vision_enabled:
        image_hidden, image_types, patches = vision_inputs(instance, image, args)
        kernels.require(image_types.numel() <= length, "vision span exceeds teacher-forced token count")
        tokens[:, :image_types.numel()] = args.image_token_id
        trace.put("vision.patches", patches)
        trace.put("vision.embeddings", image_hidden)
        trace.put("vision.types", image_types)
    trace.put("teacher_forced.tokens", tokens)
    for position in range(length):
        trace.position = position
        current = tokens[:, position:position + 1]
        token_types, handle = None, None
        if image_hidden is not None and position < image_types.numel():
            # Upstream merge requires an entire image span in prefill. Encode it
            # once with that exact method, then inject one already-merged row at
            # embedding output so every LLM position still runs token-serially.
            def replace_embedding(_module, _inputs, _output, position=position):
                return image_hidden[:, position:position + 1].clone()
            handle = instance.embed.register_forward_hook(replace_embedding)
            token_types = image_types[position:position + 1].view(1, 1)
        try:
            output_ids, logits, main_hidden = instance(current, position, token_types=token_types)
        finally:
            if handle is not None:
                handle.remove()
        trace.put("logits", logits)
        trace.put("greedy_ids", output_ids)
        if args.dspark_block_size:
            result = instance.forward_spec(current[:, 0], main_hidden, position)
            if result is not None:
                ids, draft_logits, confidence = result
                trace.put("dspark.ids", ids)
                trace.put("dspark.logits", draft_logits)
                trace.put("dspark.confidence", confidence)
    kernels.require(trace.pruned > 0, "fixture did not exercise candidate pruning")


def run_synthetic(options, recipe):
    output = Path(options.output)
    output.mkdir()
    token_map = recipe["token_map"]
    trace, census = evidence.Capture(), evidence.RoundingCensus()
    implementation = implementation_identity()
    with reference(options.source, token_map, options.download) as (model, image, provenance):
        args = checkpoint.synthetic_config(model, options.variant, options.tokens)
        torch.manual_seed(options.seed)
        with checkpoint.parameter_allocation():
            instance = model.Transformer(args).eval()
            if instance.engram_hash is not None:
                instance.engram_hash.cache.zero_()
        initialization = checkpoint.initialize(instance, options.seed)
        checkpoint.write_checkpoint(instance, args, output / "checkpoint")
        # Executed oracle uses the bytes consumers get, including FP8 wo_a
        # decoded to BF16 and the checkpoint's BF16-to-FP32 head promotion.
        checkpoint.Checkpoint(output / "checkpoint").load(instance)
        with torch.inference_mode(), kernels.reduction_order(options.order), evidence.captures(model, instance, trace), census:
            serial(model, image, instance, args, recipe, options.tokens, trace)
        inventory = trace.save(output)
        manifest = {"schema": "hf2q.adr066-synthetic-oracle.v1", "variant": options.variant,
                    "seed": options.seed, "token_count": options.tokens, "reduction_order": options.order,
                    "source": provenance, "environment": environment(), "model_args": asdict(args),
                    "implementation": implementation,
                    "initialization": initialization,
                    "buffers": {"defined": sorted(name for name, _ in instance.named_buffers()),
                                "engram_history": "zero initialized; visible prefix overwritten by the official hash forward"},
                    "recipe": recipe, "allocation_plan": checkpoint.allocation_plan(instance),
                    "candidate_excluded_reachable_positions": trace.pruned,
                    "candidate_semantics": "level-one mask prunes; upstream topk(min(512,width)) can reinclude masked -inf positions",
                    "rounding_boundaries": census.manifest(), "f32_for_bf16_deviations": [],
                    "tensor_count": len(inventory), "production_fallback": False}
        (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def real_config(model, source, length):
    values = json.loads((Path(source) / "config.json").read_text())
    values.update(max_batch_size=1, max_seq_len=length + 8, temperature=0.)
    return model.ModelArgs(**values)


def plan(options, recipe):
    with reference(options.source, recipe["token_map"], options.download) as (model, _image, provenance):
        args = real_config(model, options.source, options.tokens) if options.real_layer is not None else checkpoint.synthetic_config(model, options.variant, options.tokens)
        with torch.device("meta"):
            instance = model.Block(options.real_layer, args) if options.real_layer is not None else model.Transformer(args)
        return {"source": provenance, "model_args": asdict(args), "allocation": checkpoint.allocation_plan(instance),
                "mode": "real-dimension single layer" if options.real_layer is not None else "synthetic",
                "execution": "none; meta tensors only"}


def single_layer(options, recipe):
    """One real-width Block, not a Transformer or an entire real checkpoint.

    External state carries producer caches for non-source layers. External HF
    shards are mmap-read; Engram table pages are gathered rather than copied.
    """
    kernels.require(options.real_layer is not None and 0 <= options.real_layer < 40, "real layer id outside backbone")
    output = Path(options.output)
    output.mkdir()
    trace, census = evidence.Capture(), evidence.RoundingCensus()
    with reference(options.source, recipe["token_map"], options.download) as (model, _image, provenance):
        args = real_config(model, options.source, options.tokens)
        layer_id = options.real_layer
        prefix = f"layers.{layer_id}."
        # Do not allocate the enormous real Engram table just to test a layer.
        # For real source weights bind its mmap directly below. Generated
        # real-width fixtures deliberately select a non-Engram source layer.
        layout = model.EngramLayout.from_args(args) if options.checkpoint else None
        kernels.require(options.checkpoint or layer_id not in args.engram_layer_ids,
                        "real Engram layer requires external HF checkpoint and hash-id state")
        original_embedding_init = model.ParallelEngramEmbedding.__init__

        def table_meta(self, rows, width):
            with torch.device("meta"):
                original_embedding_init(self, rows, width)

        model.ParallelEngramEmbedding.__init__ = table_meta
        try:
            with checkpoint.parameter_allocation():
                instance = model.Block(layer_id, args, layout).eval()
        finally:
            model.ParallelEngramEmbedding.__init__ = original_embedding_init
        if options.checkpoint:
            reader = checkpoint.Checkpoint(options.checkpoint)
            if instance.engram is not None:
                for name in ("weight", "scale"):
                    tensor = reader.tensor(checkpoint.hf_name(prefix + "engram.embed." + name))
                    expected = getattr(instance.engram.embed, name)
                    kernels.require(tensor.shape == expected.shape and tensor.dtype == expected.dtype,
                                    f"external Engram {name} shape/dtype mismatch")
                    setattr(instance.engram.embed, name, torch.nn.Parameter(tensor, requires_grad=False))
            reader.load(instance, prefix, skip_engram_table=True)
        else:
            checkpoint.initialize(instance, options.seed, prefix)
            checkpoint.write_checkpoint(instance, args, output / "checkpoint", prefix)
            checkpoint.Checkpoint(output / "checkpoint").load(instance, prefix)
        state = load_file(options.state, device="cpu") if options.state else {}
        ratio = args.compress_ratios[layer_id]
        if ratio and layer_id not in args.kv_source_layers:
            for name in ("compress_kv", "index_k"):
                kernels.require(name in state, f"non-source real layer requires state tensor: {name}")
        if ratio and layer_id not in args.index_source_layers:
            kernels.require("topk_idxs" in state, "non-index-source real layer requires topk_idxs state")
        if args.candidate_source_layer < layer_id and ratio:
            kernels.require("candidates" in state, "candidate consumer real layer requires candidates state")
        if instance.engram is not None:
            kernels.require("hash_ids" in state, "real Engram layer requires source hash_ids")
        for name in ("compress_kv", "index_k", "topk_idxs", "candidates"):
            if name in state:
                setattr(model.shared_attn, name, state[name])
        generator = torch.Generator().manual_seed(options.seed)
        residual = state.get("residual")
        if residual is None:
            residual = torch.randn((1, options.tokens, 4, args.dim), generator=generator, dtype=torch.float32).to(torch.bfloat16)
        kernels.require(residual.shape == (1, options.tokens, 4, args.dim), "real-layer residual shape mismatch")
        kernels.require(residual.dtype == torch.bfloat16, "real-layer residual must be BF16")
        pre_mix = state.get("pre_mix")
        if pre_mix is None:
            pre_mix = model.make_identity_pre_mix(residual, 4)
        kernels.require(pre_mix.shape == (1, options.tokens, 4) and pre_mix.dtype == torch.float32,
                        "real-layer pre_mix must be F32 [1,tokens,4]")
        with torch.inference_mode(), kernels.reduction_order(options.order), evidence.captures(model, instance, trace), census:
            for position in range(options.tokens):
                trace.position = position
                for name in ("topk_idxs", "candidates"):
                    if ratio and name in state:
                        value = state[name][:, position:position + 1]
                        if name == "candidates":
                            value = value[..., :(position + 1) // ratio]
                        setattr(model.shared_attn, name, value)
                hidden = residual[:, position:position + 1]
                if instance.engram is not None:
                    hidden = instance.engram(hidden, state["hash_ids"][:, position:position + 1])
                result = instance(hidden, position, pre_mix[:, position:position + 1], None)
                trace.put("layer.output", result)
        trace.save(output)
        manifest = {"schema": "hf2q.adr066-real-layer-oracle.v1", "layer_id": layer_id,
                    "source": provenance, "environment": environment(), "model_args": asdict(args),
                    "allocation_plan": checkpoint.allocation_plan(instance),
                    "rounding_boundaries": census.manifest(), "production_fallback": False,
                    "input": "external source states" if options.state else "seeded independent residual and identity pre-mix",
                    "weights": "external HF checkpoint" if options.checkpoint else "seeded synthetic real-dimension layer"}
        (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest
