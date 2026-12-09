"""Tensor traces, BF16 boundary census and measured oracle-only calibration."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import sys
import json
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from safetensors.torch import save_file
from . import kernels


def tensor_bytes(tensor):
    return memoryview(tensor.detach().view(torch.uint8).contiguous().reshape(-1).numpy())


def tensor_hash(tensor):
    return hashlib.sha256(tensor_bytes(tensor)).hexdigest()


class Capture:
    def __init__(self):
        self.position = 0
        self.tensors = {}
        self.dtypes = {}
        self.calls = Counter()
        self.pruned = 0
        self.kernel_calls = {}
        self.weight_identities = {}

    def put(self, name, value):
        if isinstance(value, torch.Tensor):
            key = f"position.{self.position:05d}.{name}"
            kernels.require(key not in self.tensors, f"duplicate trace key: {key}")
            self.dtypes[key] = str(value.dtype)
            # Clone packed raw bytes, never allocate an FP4 shell through
            # torch's unsupported deterministic empty-memory garbage-filler.
            tensor = value.detach()
            if tensor.dtype == torch.float4_e2m1fn_x2:
                tensor = tensor.view(torch.uint8)
            tensor = tensor.clone().contiguous()
            self.tensors[key] = tensor
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                self.put(f"{name}.{index}", item)

    def call_name(self, name):
        key = (self.position, name)
        number = self.calls[key]
        self.calls[key] += 1
        return f"{name}.call.{number:04d}"

    def save(self, directory):
        directory = Path(directory)
        save_file(self.tensors, str(directory / "oracle.safetensors"))
        inventory = {name: {"shape": list(tensor.shape), "dtype": self.dtypes[name], "sha256": tensor_hash(tensor)}
                     for name, tensor in sorted(self.tensors.items())}
        (directory / "tensor-inventory.json").write_text(json.dumps(inventory, sort_keys=True, indent=2) + "\n")
        (directory / "kernel-calls.json").write_text(json.dumps(
            {"calls": self.kernel_calls, "weights": self.weight_identities}, sort_keys=True, indent=2) + "\n")
        return inventory


@contextmanager
def captures(model, instance, trace):
    handles, originals = [], {}
    weight_names = {(p.data_ptr(), str(p.dtype), tuple(p.shape)): name
                    for name, p in instance.named_parameters()}
    module_names = {id(module): name for name, module in instance.named_modules()}

    def semantic_site():
        # Global kernel ordinals shift when MoE expert unions change. Bind the
        # event to the actual pinned source module/parameter instead.
        frame = sys._getframe(1)
        try:
            while frame is not None:
                for key in ("weight", "hc_fn"):
                    value = frame.f_locals.get(key)
                    if isinstance(value, torch.Tensor):
                        identity = (value.data_ptr(), str(value.dtype), tuple(value.shape))
                        if identity in weight_names:
                            return weight_names[identity]
                owner = frame.f_locals.get("self")
                if id(owner) in module_names:
                    return module_names[id(owner)] + "." + frame.f_code.co_name
                frame = frame.f_back
        finally:
            del frame
        raise ValueError("kernel event has no pinned semantic callsite")

    def routed_rows():
        frame = sys._getframe(1)
        try:
            while frame is not None:
                if isinstance(frame.f_locals.get("self"), model.MoE) and "idx" in frame.f_locals:
                    return frame.f_locals["idx"].tolist()
                frame = frame.f_back
        finally:
            del frame
        raise ValueError("routed expert event has no source token-row identity")

    for name, module in instance.named_modules():
        if isinstance(module, (model.Block, model.Gate, model.Indexer, model.NgramHashState,
                               model.Compressor, model.RMSNorm)) or name in ("vision", "aligner"):
            def hook(_module, inputs, result, name=name):
                call = trace.call_name("module." + name)
                trace.put(call + ".inputs", inputs)
                trace.put(call + ".outputs", result)
            handles.append(module.register_forward_hook(hook))
    original_candidate = model.select_candidate_blocks

    def candidate(logits, compress_lens, topk_blocks, block_size):
        result = original_candidate(logits, compress_lens, topk_blocks, block_size)
        call = trace.call_name("candidates")
        trace.put(call + ".scores", logits)
        trace.put(call + ".mask", result)
        trace.put(call + ".indices", torch.where(result, torch.arange(result.size(-1)), -1))
        reachable = torch.arange(result.size(-1)) < compress_lens
        trace.pruned += int((reachable & ~result).sum().item())
        return result

    model.select_candidate_blocks = candidate
    for name in ("act_quant", "fp4_act_quant", "fp8_gemm", "fp4_gemm", "sparse_attn", "hc_split_sinkhorn"):
        original = getattr(model, name)
        originals[name] = original

        def call(*args, name=name, original=original, **kwargs):
            site = semantic_site()
            rows = routed_rows() if ".ffn.experts." in "." + site else None
            if rows is not None:
                site += ".token_rows." + "_".join(map(str, rows))
            label = trace.call_name("kernel." + name + ".site." + site)
            key = f"position.{trace.position:05d}.{label}"
            attributes = {"kwargs": {key: str(value) for key, value in kwargs.items()}, "weight_inputs": {}}
            if rows is not None:
                attributes["routed_token_rows"] = rows
            # Weights already live in HF shards. Capture their identity, not an
            # enormous copy on every token; activation and scale inputs stay exact.
            for index, value in enumerate(args):
                if name in ("fp8_gemm", "fp4_gemm") and index in (2, 3):
                    identity = (value.data_ptr(), str(value.dtype), tuple(value.shape))
                    weight_name = weight_names[identity]
                    if weight_name not in trace.weight_identities:
                        trace.weight_identities[weight_name] = {
                            "shape": list(value.shape), "dtype": str(value.dtype), "sha256": tensor_hash(value)}
                    attributes["weight_inputs"][str(index)] = weight_name
                    continue
                trace.put(f"{label}.input.{index}", value)
                if not isinstance(value, torch.Tensor):
                    attributes[str(index)] = str(value)
            trace.kernel_calls[key] = attributes
            result = original(*args, **kwargs)
            trace.put(label + ".output", result)
            return result
        setattr(model, name, call)
    try:
        yield
    finally:
        model.select_candidate_blocks = original_candidate
        for name, original in originals.items():
            setattr(model, name, original)
        for handle in handles:
            handle.remove()


# These operations produce a new numeric BF16 result, rather than only viewing,
# gathering, concatenating or copying already rounded bytes. copy_/index_put_
# round only when their source has a different dtype.
BF16_ARITHMETIC = {"aten.mm.default", "aten.bmm.default", "aten.addmm.default", "aten.add.Tensor",
                   "aten.mul.Tensor", "aten.div.Tensor", "aten.sum.dim_IntList", "aten.mean.dim",
                   "aten.silu.default", "aten.gelu.default", "aten._scaled_dot_product_flash_attention_for_cpu.default",
                   "aten._scaled_dot_product_attention_math.default"}


class RoundingCensus(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.boundaries = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        operation = str(func)
        outputs = result if isinstance(result, (tuple, list)) else (result,)
        numeric = operation in BF16_ARITHMETIC
        if operation == "aten._to_copy.default":
            numeric = args[0].dtype != torch.bfloat16
        elif operation == "aten.copy_.default":
            numeric = args[0].dtype == torch.bfloat16 and args[1].dtype != torch.bfloat16
        elif operation == "aten.index_put_.default":
            numeric = args[0].dtype == torch.bfloat16 and args[2].dtype != torch.bfloat16
        if numeric and any(isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16 for t in outputs):
            source = "torch/internal"
            frame = sys._getframe(1)
            while frame is not None:
                filename = Path(frame.f_code.co_filename).name
                if filename in ("model.py", "vision.py", "image_processor.py", "kernels.py"):
                    source = f"{filename}:{frame.f_lineno}"
                    break
                frame = frame.f_back
            self.boundaries[(source, operation)] += 1
        return result

    def manifest(self):
        return [{"source": source, "operation": operation, "count": count}
                for (source, operation), count in sorted(self.boundaries.items())]


def metrics(reference, perturbed):
    kernels.require(reference.shape == perturbed.shape, "calibration tensor shape mismatch")
    a, b = reference.double(), perturbed.double()
    delta = b - a
    norm = torch.linalg.vector_norm(a)
    relative = torch.linalg.vector_norm(delta) / norm.clamp_min(torch.finfo(torch.float64).tiny)
    return {"max_absolute_error": delta.abs().max().item() if delta.numel() else 0.,
            "norm_relative_error": relative.item(), "bf16_rounding_units": (relative / 2.**-8).item()}


def conditional_expert_diagnostic(name):
    return ".kernel." in name and ".ffn.experts." in name


def tensor_identity(value):
    return {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": tensor_hash(value)}


def calibrate(reference, perturbed):
    """Account for every tensor; required semantic gaps never become a PASS."""
    only_reference = reference.keys() - perturbed.keys()
    only_perturbed = perturbed.keys() - reference.keys()
    incompatible = {name for name in reference.keys() & perturbed.keys()
                    if reference[name].shape != perturbed[name].shape or reference[name].dtype != perturbed[name].dtype}
    topology = {
        "baseline_only": {name: tensor_identity(reference[name]) for name in sorted(only_reference)},
        "perturbed_only": {name: tensor_identity(perturbed[name]) for name in sorted(only_perturbed)},
        "shape_or_dtype_disagreements": {
            name: {"baseline": tensor_identity(reference[name]), "perturbed": tensor_identity(perturbed[name])}
            for name in sorted(incompatible)},
    }
    gaps = sorted(name for name in only_reference | only_perturbed | incompatible
                  if not conditional_expert_diagnostic(name))
    floating, decisions, encoded, per_position = {}, {}, {}, []
    compared = 0
    for name in sorted((reference.keys() & perturbed.keys()) - incompatible):
        a, b = reference[name], perturbed[name]
        compared += 1
        if a.dtype in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
            floating[name] = metrics(a, b)
        elif a.is_floating_point():
            # FP8 encoded values/scales are compared as raw codes, not rounded
            # through an unsupported or lossy numpy float conversion.
            aa, bb = a.view(torch.uint8), b.view(torch.uint8)
            encoded[name] = {"equal": torch.equal(aa, bb), "different_bytes": int((aa != bb).sum().item())}
        else:
            decisions[name] = {"equal": torch.equal(a, b), "different_elements": int((a != b).sum().item())}
        if name.endswith(".logits"):
            aa, bb = a.double().reshape(-1, a.size(-1)), b.double().reshape(-1, b.size(-1))
            la, lb = aa.log_softmax(-1), bb.log_softmax(-1)
            kl = (la.exp() * (la - lb)).sum(-1).clamp_min(0)
            for index in range(aa.size(0)):
                per_position.append({"tensor": name, "row": index, "kl": kl[index].item(),
                                     "top1_agrees": aa[index].argmax().item() == bb[index].argmax().item()})
    if not per_position:
        gaps.append("full per-position logits absent")
    complete = not gaps
    return {
        "schema": "hf2q.adr066-oracle-calibration.v2",
        "comparison": "oracle-versus-oracle reverse K/tile reduction",
        "required_semantic_complete": complete, "required_semantic_gaps": gaps,
        "status": "complete with all conditional branch disagreements reported" if complete
                  else "unverified: required semantic state gap",
        "topology_disagreements": topology,
        "accounting": {"baseline_tensors": len(reference), "perturbed_tensors": len(perturbed),
                       "aligned_compatible_tensors": compared,
                       "baseline_only": len(only_reference), "perturbed_only": len(only_perturbed),
                       "incompatible_pairs": len(incompatible),
                       "conditional_policy": "only source-labelled routed-expert kernel diagnostics may be branch-dependent"},
        "bf16_unit": 2.**-8, "floating": floating, "decisions": decisions, "encoded": encoded,
        "per_position": per_position,
        "observed_envelope": {
            "max_bf16_rounding_units": max((v["bf16_rounding_units"] for v in floating.values()), default=0.),
            "max_per_position_kl": max((v["kl"] for v in per_position), default=None),
            "min_top1_agreement": sum(v["top1_agrees"] for v in per_position) / len(per_position) if per_position else None},
        "authority": "empirical input for B6 freeze, not candidate Metal acceptance or served quality",
    }


def compare_inventories(left, right):
    kernels.require(left.keys() == right.keys(), "reproduction output membership differs")
    for name in left:
        kernels.require(left[name] == right[name], f"non-reproducing output: {name}")
