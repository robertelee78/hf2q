"""ADR-066 C9a: independently compare the pinned 1017 dense weights with GGUF."""
import math

import numpy as np


_CHUNK = 2 ** 21  # elements; at most 8 MiB per F32 array
_WIRE = {name: np.dtype(dtype) for name, dtype in (
    ("BF16", "<u2"), ("F16", "<f2"), ("F32", "<f4"), ("F8_E4M3", "u1"), ("F8_E8M0", "u1"))}
_FLOATS = ("BF16", "F16", "F32")


def _e4m3fn():
    # Subnormals have no implicit one. Exponent 15 is finite except at mantissa 7.
    positive = []
    for code in range(127):
        exponent, fraction = divmod(code, 8)
        positive.append(math.ldexp(8 + fraction, exponent - 10) if exponent else fraction / 512)
    magnitude = np.array([*positive, math.nan], dtype=np.float32)
    return np.concatenate((magnitude, -magnitude))


_FP8 = _e4m3fn()


def _catalog():
    # Scope, class, source rank, official name, GGUF name. Dimensions come from
    # the locked source headers, never from the output or a conversion receipt.
    yield "text", "embedding", 2, "embed.weight", "token_embd.weight"
    yield "text", "head", 2, "head.weight", "output.weight"
    yield "text", "norm", 1, "norm.weight", "output_norm.weight"
    for scope, prefix, count in (("text", "layers", 40), ("drafter", "mtp", 3)):
        for layer in range(count):
            src, dst = f"{prefix}.{layer}.", f"blk.{layer}."
            for role, rank, hf, gguf in (
                ("sinks", 1, "attn.attn_sink", "attn_sinks.weight"),
                ("norm", 1, "attn.q_norm.weight", "attn_q_a_norm.weight"),
                ("norm", 1, "attn.kv_norm.weight", "attn_kv_a_norm.weight"),
                ("norm", 1, "attn_norm.weight", "attn_norm.weight"),
                ("norm", 1, "ffn_norm.weight", "ffn_norm.weight"),
                ("attention", 2, "attn.wq_a.weight", "attn_q_a.weight"),
                ("attention", 2, "attn.wq_b.weight", "attn_q_b.weight"),
                ("attention", 2, "attn.wkv.weight", "attn_kv.weight"),
                ("attention", 2, "attn.wo_a.weight", "attn_output_a.weight"),
                ("attention", 2, "attn.wo_b.weight", "attn_output_b.weight"),
                ("router", 2, "ffn.gate.weight", "ffn_gate_inp.weight"),
                ("routing_bias", 1, "ffn.gate.bias", "exp_probs_b.bias"),
                ("shared_expert", 2, "ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight"),
                ("shared_expert", 2, "ffn.shared_experts.w2.weight", "ffn_down_shexp.weight"),
                ("shared_expert", 2, "ffn.shared_experts.w3.weight", "ffn_up_shexp.weight"),
            ):
                yield scope, role, rank, src + hf, dst + gguf
            for branch in ("attn", "ffn"):
                for part, rank in (("base", 1), ("scale", 1), ("fn", 2)):
                    name = f"hc_{branch}_{part}"
                    yield scope, "hyperconnection", rank, src + name, dst + name + ".weight"
            if scope == "text":
                for role, rank, hf, gguf in (
                    ("vision_routing_bias", 1, "ffn.gate.bias_vl", "exp_probs_b_vl.bias"),
                    ("compressor", 2, "attn.compressor.wgate.weight", "attn_compressor_gate.weight"),
                    ("compressor", 2, "attn.compressor.wkv.weight", "attn_compressor_kv.weight"),
                    ("compressor", 1, "attn.compressor.norm.weight", "attn_compressor_norm.weight"),
                    ("indexer", 2, "attn.indexer.wq_b.weight", "indexer.attn_q_b.weight"),
                    ("indexer", 2, "attn.indexer.weights_proj.weight", "indexer.proj.weight"),
                    ("indexer", 2, "attn.indexer.wk.weight", "indexer.attn_k.weight"),
                    ("indexer", 1, "attn.indexer.k_norm.weight", "indexer.k_norm.weight"),
                    ("engram_projection", 2, "engram.wkv.weight", "engram_kv.weight"),
                    ("engram_gate", 2, "engram.q_weight", "engram_gate.weight"),
                ):
                    yield scope, role, rank, src + hf, dst + gguf
    yield "drafter", "main_projection", 2, "mtp.0.main_proj.weight", "fc.weight"
    yield "drafter", "norm", 1, "mtp.0.main_norm.weight", "enc.output_norm.weight"
    yield "drafter", "norm", 1, "mtp.2.norm.weight", "output_norm.weight"
    yield "drafter", "confidence", 2, "mtp.2.confidence_head.proj.weight", "conf_proj.weight"
    yield "drafter", "markov_embedding", 2, "mtp.2.markov_head.embed.weight", "markov_w1.weight"
    yield "drafter", "markov_head", 2, "mtp.2.markov_head.head.weight", "markov_w2.weight"

    for i in (1, 2):
        for part, rank in (("weight", 2), ("bias", 1)):
            yield "projector", "aligner", rank, f"aligner.w{i}.{part}", f"mm.{i}.{part}"
    yield "projector", "patch_reshape", 2, "vision.patch_embed.proj.weight", "v.patch_embd.weight"
    yield "projector", "patch_bias", 1, "vision.patch_embed.proj.bias", "v.patch_embd.bias"
    yield "projector", "norm", 1, "vision.norm.weight", "v.post_ln.weight"
    yield "projector", "sentinel", 1, "image_start", "v.token_embd.img_start"
    yield "projector", "sentinel", 1, "image_end", "v.token_embd.img_end"
    yield "projector", "sentinel", 1, "image_newline", "v.image_newline"
    for layer in range(32):
        for role, rank, hf, gguf in (
            ("attention", 2, "attn.wqkv.weight", "attn_qkv.weight"),
            ("attention", 1, "attn.wqkv.bias", "attn_qkv.bias"),
            ("attention", 2, "attn.wo.weight", "attn_out.weight"),
            ("attention", 1, "attn.wo.bias", "attn_out.bias"),
            ("swiglu_split", 2, "mlp.w1.weight", "ffn_gate.weight"),
            ("ffn_down", 2, "mlp.w2.weight", "ffn_down.weight"),
            ("norm", 1, "norm1.weight", "ln1.weight"),
            ("norm", 1, "norm2.weight", "ln2.weight"),
        ):
            yield "projector", role, rank, f"vision.blocks.{layer}.{hf}", f"v.blk.{layer}.{gguf}"


def _require(tensors, key, dtypes, shape):
    t = tensors.get(key)
    if t is None:
        raise ValueError(f"missing dense tensor {key}")
    if t.shape != shape or t.dtype not in dtypes or min(shape) <= 0:
        raise ValueError(f"{key}: expected {dtypes} {shape}, got {t.dtype} {t.shape}")
    if t.nbytes != math.prod(shape) * _WIRE[t.dtype].itemsize:
        raise ValueError(f"{key}: invalid {t.dtype} {shape} byte count {t.nbytes}")
    return t


def _read(t, start, count):
    wire = _WIRE[t.dtype]
    length = count * wire.itemsize
    raw = t.read(start * wire.itemsize, length)
    if len(raw) != length:
        raise ValueError(f"short {t.dtype} read at element {start}: {len(raw)} of {length} bytes")
    a = np.frombuffer(raw, dtype=wire)
    if t.dtype == "BF16":
        return np.left_shift(a, 16, dtype=np.uint32).view(np.float32)
    if t.dtype == "F16":
        return a.astype(np.float32)
    return a


def _compare(name, weight, side, offset, stored):
    count = math.prod(stored.shape)
    step = _CHUNK
    if weight.dtype == "F8_E4M3":
        # The official dense matrices contain whole 32x32 tiles. Keep tile
        # rows together so each original exponent is read exactly once.
        stride = 32 * weight.shape[1]
        step -= step % stride
        if not step:
            raise ValueError(f"{name}: tile row exceeds bounded scratch")
    for start in range(0, count, step):
        n = min(count - start, step)
        expected = _read(weight, offset + start, n)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            if weight.dtype == "F8_E4M3":
                scales = _read(side, start // 1024, n // 1024)
                if np.any(scales == 255):
                    raise ValueError(f"{name}: invalid E8M0 scale")
                factors = np.ldexp(np.float32(1), scales.astype(np.int16) - 127)
                expected = _FP8[expected]
                tiles = expected.reshape(-1, 32, side.shape[1], 32)
                tiles *= factors.reshape(-1, 1, side.shape[1], 1)
            elif side is not None:
                # Official Engram.forward uses q.float() * k.float() only.
                expected = np.multiply(expected, _read(side, start, n))
        if not np.isfinite(expected).all():
            raise ValueError(f"{name}: non-finite source value or product at chunk {start}")
        actual = _read(stored, start, n)
        # Exact finite F32 bits, including signed zeros. Never round the reference
        # to the destination type (especially for BF16 DSpark projections).
        mismatch = expected.view("<u4") != actual.view("<u4")
        if mismatch.any():
            i = int(mismatch.argmax())
            raise ValueError(f"{name}: value mismatch at {start + i}: {expected[i]} != {actual[i]}")


def _storage(scope, role, weight):
    if len(weight.shape) == 1 or role == "engram_gate":
        return "F32"
    if scope == "drafter":
        return "F32" if role in ("router", "confidence", "hyperconnection") else "BF16"
    if scope == "projector":
        if role == "patch_reshape" and weight.dtype != "F16":
            return "F32"
        return weight.dtype
    return "BF16" if weight.dtype == "BF16" else "F32"


def verify(source, outputs) -> tuple[set[str], set[tuple[str, str]], dict]:
    consumed, checked, classes, excluded = set(), set(), {}, []
    for scope, role, rank, name, target in _catalog():
        if name not in source:
            continue
        shape = source[name].shape
        if len(shape) != rank:
            raise ValueError(f"{name}: expected rank {rank}, got {shape}")
        dtypes = _FLOATS
        if rank == 2 and scope != "projector" and role != "engram_gate":
            dtypes += ("F8_E4M3",)
        weight = _require(source, name, dtypes, shape)
        inputs, side = [name], None
        if weight.dtype == "F8_E4M3":
            if any(d % 32 for d in shape):
                raise ValueError(f"{name}: incomplete 32x32 source tiles")
            inputs.append(name.removesuffix(".weight") + ".scale")
            side = _require(source, inputs[-1], ("F8_E8M0",), tuple(d // 32 for d in shape))
        elif role == "engram_gate":
            inputs.append(name.removesuffix("q_weight") + "k_weight")
            side = _require(source, inputs[-1], _FLOATS, shape)
        targets = [target]
        if role == "patch_reshape":
            if shape[1] != 3 * 14 * 14:
                raise ValueError(f"{name}: invalid RGB patch shape {shape}")
            shape = (shape[0], 3, 14, 14)
        elif role == "swiglu_split":
            if shape[0] % 2:
                raise ValueError(f"{name}: unequal SwiGLU halves")
            shape = (shape[0] // 2, shape[1])
            targets.append(target.removesuffix("ffn_gate.weight") + "ffn_up.weight")
        dtype = _storage(scope, role, weight)
        layout = "+".join(source[key].dtype for key in inputs) + "->" + dtype
        stats = classes.setdefault(f"{scope}.{role}:{layout}", {
            "source_tensors": 0, "source_bytes": 0, "output_tensors": 0, "output_bytes": 0, "values": 0})
        for part, dest in enumerate(targets):
            key = scope, dest
            stored = _require(outputs, key, (dtype,), shape)
            _compare(f"{name} -> {scope}:{dest}", weight, side, part * math.prod(shape), stored)
            checked.add(key)
            stats["output_tensors"] += 1
            stats["output_bytes"] += stored.nbytes
            stats["values"] += math.prod(shape)
        consumed.update(inputs)
        stats["source_tensors"] += len(inputs)
        stats["source_bytes"] += sum(source[key].nbytes for key in inputs)

    for key, stored in outputs.items():
        if stored.dtype not in ("MXFP4", "MXFP8") and key not in checked:
            raise ValueError(f"unmapped dense output {key}")
    # DSparkBlock.forward passes no image mask; only these three VL biases are
    # absent from dflash. The backbone VL biases are compared above as outputs.
    for layer in range(3):
        name = f"mtp.{layer}.ffn.gate.bias_vl"
        if name in source:
            bias = _require(source, name, ("F32",), (128,))
            values = _read(bias, 0, 128)
            if not np.isfinite(values).all():
                raise ValueError(f"{name}: non-finite source-only bias")
            text_name = name.removesuffix("_vl")
            text = _require(source, text_name, ("F32",), (128,))
            if values.tobytes() != _read(text, 0, 128).tobytes():
                raise ValueError(f"{name}: differs from {text_name}")
            excluded.append({"name": name, "bytes": bias.nbytes,
                             "reason": f"bit-identical to {text_name} in text-only DSpark"})
            consumed.add(name)
    return consumed, checked, {
        "comparison": "exact finite F32 bits after independent decoding; Engram gate is F32 q*k",
        "source_tensors": len(consumed), "source_bytes": sum(source[k].nbytes for k in consumed),
        "output_tensors": len(checked), "output_bytes": sum(outputs[k].nbytes for k in checked),
        "values": sum(s["values"] for s in classes.values()), "classes": classes,
        "excluded": excluded,
    }
