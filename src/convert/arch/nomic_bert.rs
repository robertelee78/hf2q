//! NomicBert (nomic-embed-text v1 / v1.5 / v2-moe) HF→GGUF tensor-name
//! + metadata mapper.
//!
//! Canonical NomicBert name mapping and metadata. Covers
//! BOTH the dense v1.5 path AND the v2-moe path (with caveats called
//! out in the table below).
//!
//! Per ADR-033 §P0 "Per-arch convert-side mapping": this is the
//! convert-side tensor-name + KV mapper for `LLM_ARCH_NOMIC_BERT`.
//!
//! NomicBert highlights (vs plain BERT):
//!
//!   - **Fused QKV.** The three Q/K/V projections live in one packed
//!     tensor `encoder.layers.<N>.attn.Wqkv` (no `query`/`key`/`value`
//!     split). Maps to GGUF `blk.<N>.attn_qkv.weight`.
//!   - **Rotary position embeddings, not absolute.** NomicBert uses RoPE
//!     (`rotary_emb_fraction == 1.0`, `rotary_emb_interleaved is False`),
//!     not learned position embeddings. The HF checkpoint typically
//!     omits `embeddings.position_embeddings` entirely; if it is present
//!     (legacy / mistakenly-trained), it is unused — we still return
//!     `None` so the caller can decide whether to skip-with-warning or
//!     error per [[feedback-no-loop-suppression-2026-05-17]].
//!   - **SwiGLU FFN, not up-then-down.** Non-MoE NomicBert asserts
//!     `activation_function == "swiglu"`. The FFN is two parallel
//!     up-projections `mlp.fc11` (gate side, applied through SiLU) and
//!     `mlp.fc12` (up side), then a single down `mlp.fc2`. Maps to
//!     GGUF `blk.<N>.{ffn_gate, ffn_up, ffn_down}.weight`. Note: this
//!     is the OPPOSITE of plain GELU BERT, which has only `mlp.fc1`
//!     (up) + `mlp.fc2` (down). The MoE variant flips back to plain
//!     `fc1`+`fc2` GELU per-expert — out of scope here.
//!   - **No biases on linear projections.** NomicBertModel asserts
//!     `qkv_proj_bias == is_moe`, `mlp_fc1_bias == is_moe`,
//!     `mlp_fc2_bias == is_moe`. With `is_moe == false` (the v1 path),
//!     attn.Wqkv, attn.out_proj, mlp.fc11/fc12/fc2 are all
//!     weights-only. LayerNorms (`norm1`, `norm2`, `emb_ln`) retain
//!     their `.bias` half (standard LayerNorm has γ + β).
//!   - **Mean pooling.** Nomic embeddings are mean-pooled over tokens;
//!     emitted as `nomic-bert.pooling_type = u32 1` (MEAN). Matches
//!     the peer's MEAN pooling type.
//!
//! Per [[feedback-no-backwards-compat-2026-05-18]]: no fallback / no
//! aliasing — every HF name we recognize maps to exactly one GGUF name,
//! and every other name returns `None` (the caller decides how to
//! surface the error). Per [[feedback-no-loop-suppression-2026-05-17]]:
//! callers MUST NOT silently skip a `None` — propagate as a typed
//! error.

use crate::backends::gguf::types::MetaValue;
use crate::convert::arch::bake::BakeOp;
use crate::convert::model_card::{
    emit_general_postlude, emit_general_prelude, get_model_id_components, ModelCard,
};

/// Per-arch context plumbed into [`map_tensor_name`] when the tensor
/// transform depends on hparams that aren't recoverable from the
/// safetensors shape alone. For nomic-bert that's just `num_experts`
/// (v2-moe; absent on v1.5). Other hparams either don't affect tensor
/// transforms (rope, layer_norm_epsilon, …) or are derivable from
/// the tensor shape (`n_inner`/`n_embd` are the two axes of the
/// expert tensors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NomicBertCtx {
    /// Some(N) for v2-moe (canonical hparam `num_experts` /
    /// `num_local_experts` per `bert.py:372`); None for v1.5 (no MoE
    /// path). Used to compute the `[E, F, H]` view of
    /// `mlp.experts.mlp.w1` / `.w2`.
    pub num_experts: Option<usize>,
}

/// Output of the NomicBert tensor-name mapper.
///
/// `Direct(s)` is "emit this tensor under GGUF name `s`"; `Drop` is
/// "canonical's `filter_tensors` deliberately discards this — do NOT
/// surface as an `UnmappedTensor` error". `DirectWithBake` is the
/// same as `Direct` but with a post-load data transform (see
/// [`BakeOp`]). The caller turns these into `MapOutcome::Direct` /
/// `MapOutcome::Drop` / `MapOutcome::DirectWithBake` in `cli_driver`.
/// Any HF name not handled here returns `None`, which the caller
/// surfaces as `MapOutcome::Unmapped` (typed error per
/// [[feedback-no-loop-suppression-2026-05-17]]).
#[derive(Debug, Clone, PartialEq)]
pub enum MappedTensor {
    /// Emit under the given GGUF tensor name.
    Direct(String),
    /// Emit under the given GGUF tensor name with a post-load
    /// [`BakeOp`] transform.
    DirectWithBake { gguf_name: String, bake: BakeOp },
    /// The canonical converter drops this tensor. Do not error; just
    /// skip.
    Drop,
}

/// Translate one HuggingFace tensor name (as seen in `model.safetensors`)
/// to a [`MappedTensor`] outcome. Returns `None` for genuinely unknown
/// names so the caller can raise a typed `UnmappedTensor`.
///
/// Accepts an optional `bert.` HF prefix (some checkpoints — typically
/// those exported from a wrapping `BertForMaskedLM`-style head — carry
/// it; nomic-embed-text-v1/v1.5 typically does not). Mirrors the
/// canonical prefix strip.
///
/// NomicBert weight kinds. v1.5 columns vs v2-moe columns:
///
/// | HF name                                          | GGUF name                            | v1.5 | v2-moe |
/// |--------------------------------------------------|--------------------------------------|:----:|:------:|
/// | `embeddings.word_embeddings.weight`              | `token_embd.weight`                  |  ✓   |   ✓    |
/// | `embeddings.token_type_embeddings.weight`        | `token_types.weight`                 |      |   ✓    |
/// | `embeddings.LayerNorm.weight`                    | `token_embd_norm.weight`             |      |   ✓    |
/// | `embeddings.LayerNorm.bias`                      | `token_embd_norm.bias`               |      |   ✓    |
/// | `emb_ln.weight`                                  | `token_embd_norm.weight`             |  ✓   |        |
/// | `emb_ln.bias`                                    | `token_embd_norm.bias`               |  ✓   |        |
/// | `encoder.layers.<N>.attn.Wqkv.weight`            | `blk.<N>.attn_qkv.weight`            |  ✓   |   ✓    |
/// | `encoder.layers.<N>.attn.Wqkv.bias`              | `blk.<N>.attn_qkv.bias`              |      |   ✓    |
/// | `encoder.layers.<N>.attn.out_proj.weight`        | `blk.<N>.attn_output.weight`         |  ✓   |   ✓    |
/// | `encoder.layers.<N>.attn.out_proj.bias`          | `blk.<N>.attn_output.bias`           |      |   ✓    |
/// | `encoder.layers.<N>.norm1.weight`                | `blk.<N>.attn_output_norm.weight`    |  ✓   |   ✓    |
/// | `encoder.layers.<N>.norm1.bias`                  | `blk.<N>.attn_output_norm.bias`      |  ✓   |   ✓    |
/// | `encoder.layers.<N>.mlp.fc11.weight`             | `blk.<N>.ffn_gate.weight`            |  ✓   |        |
/// | `encoder.layers.<N>.mlp.fc12.weight`             | `blk.<N>.ffn_up.weight`              |  ✓   |        |
/// | `encoder.layers.<N>.mlp.fc2.weight`              | `blk.<N>.ffn_down.weight`            |  ✓   |   ✓    |
/// | `encoder.layers.<N>.mlp.fc2.bias`                | `blk.<N>.ffn_down.bias`              |      |   ✓    |
/// | `encoder.layers.<N>.mlp.fc1.weight`              | `blk.<N>.ffn_up.weight`              |      |  ✓ †   |
/// | `encoder.layers.<N>.mlp.fc1.bias`                | `blk.<N>.ffn_up.bias`                |      |  ✓ †   |
/// | `encoder.layers.<N>.mlp.router.layer.weight`     | `blk.<N>.ffn_gate_inp.weight`        |      |  ✓ ‡   |
/// | `encoder.layers.<N>.norm2.weight`                | `blk.<N>.layer_output_norm.weight`   |  ✓   |   ✓    |
/// | `encoder.layers.<N>.norm2.bias`                  | `blk.<N>.layer_output_norm.bias`     |  ✓   |   ✓    |
///
/// `†` Dense FFN layers only (those where `bid % moe_every_n_layers != 0`
/// in v2-moe; the canonical converter asserts
/// `activation_function == "gelu"`
/// when `is_moe`, so the v2-moe dense path is GELU and uses fc1/fc2 with
/// biases). MoE layers don't have fc1/fc2.
///
/// `‡` MoE layers only (`mlp.router.layer.weight` is the routing
/// projection; emitted as `ffn_gate_inp.weight`).
///
/// Returns `Some(MappedTensor::Drop)` for:
///   - `mlp.experts.bias` — the canonical converter
///     drops this single-vector expert bias.
///     Not loaded by the peer's nomic-bert-moe inference path.
///   - `pooler.dense.weight/bias` — the canonical converter
///     drops the pooler.
///   - `embeddings.position_embeddings.weight` — unused on NomicBert
///     (RoPE replaces absolute positions); the canonical converter
///     drops it.
///
/// Returns `None` (`Unmapped` at caller) for:
///   - `encoder.layers.<N>.mlp.experts.mlp.w1` /
///     `encoder.layers.<N>.mlp.experts.mlp.w2` when `ctx.num_experts`
///     is `None` (i.e. v1.5 checkpoints don't carry expert tensors;
///     a v2-moe checkpoint that fails to populate `num_experts` is a
///     hard error). When `ctx.num_experts` is `Some(E)`, both surface
///     as `MappedTensor::DirectWithBake` carrying
///     [`BakeOp::MoeExpertReshape`] (w1) or
///     [`BakeOp::MoeExpertTranspose`] (w2).
///   - Any structurally-rejected name (wrong prefix, malformed layer
///     index, unknown per-block suffix).
///
/// `hf_shape` is the PyTorch-order safetensors shape; used only for
/// the MoE expert tensors to derive `n_inner` / `n_embd` from `E *
/// n_inner = shape[0]`.
pub fn map_tensor_name(
    hf_name: &str,
    hf_shape: &[usize],
    ctx: &NomicBertCtx,
) -> Option<MappedTensor> {
    // Strip the optional `bert.` prefix — see BertModel.filter_tensors.
    let name = hf_name.strip_prefix("bert.").unwrap_or(hf_name);

    // ---- Globals (embedding table + embedding LayerNorm) -----------------
    match name {
        "embeddings.word_embeddings.weight" => {
            return Some(MappedTensor::Direct("token_embd.weight".to_string()))
        }
        // Present in nomic-bert v2-moe (XLM-RoBERTa-style, segment IDs
        // re-introduced). Maps to BERT-family `token_types.weight`
        // (`MODEL_TENSOR.TOKEN_TYPES` in GGUF). Canonical handles via
        // BertModel inheritance at `bert.py:88-90`. NomicBert v1.5
        // didn't have this tensor — see prior assumption at function
        // doc-comment.
        // Source shape is [1, 768] (type_vocab_size=1, n_embd). Canonical
        // squeezes the singleton dim before emitting — see the
        // canonical Q8_0 GGUF dump where `token_types.weight` is 1-D
        // `[768]`, not 2-D `[768, 1]`. We attach `BakeOp::Squeeze` to
        // drop singleton dims from the gguf_shape; the element data is
        // preserved byte-exact.
        "embeddings.token_type_embeddings.weight" => {
            return Some(MappedTensor::DirectWithBake {
                gguf_name: "token_types.weight".to_string(),
                bake: BakeOp::Squeeze,
            })
        }
        // Present in nomic-bert v2-moe (XLM-RoBERTa LayerNorm at the
        // embedding output). Maps to `token_embd_norm.{weight,bias}`.
        "embeddings.LayerNorm.weight" => {
            return Some(MappedTensor::Direct("token_embd_norm.weight".to_string()))
        }
        "embeddings.LayerNorm.bias" => {
            return Some(MappedTensor::Direct("token_embd_norm.bias".to_string()))
        }
        "emb_ln.weight" => return Some(MappedTensor::Direct("token_embd_norm.weight".to_string())),
        "emb_ln.bias" => return Some(MappedTensor::Direct("token_embd_norm.bias".to_string())),
        // BertModel.filter_tensors drops the pooler at `bert.py:74-81`.
        "pooler.dense.weight" | "pooler.dense.bias" => return Some(MappedTensor::Drop),
        // BertModel.filter_tensors drops position embeddings at
        // `bert.py:82-90`. NomicBert uses RoPE — these are absent on
        // v1.5/v2-moe checkpoints anyway, but if a stray export carries
        // them, Drop matches canonical.
        "embeddings.position_embeddings.weight" => return Some(MappedTensor::Drop),
        _ => {}
    }

    // ---- Per-block: `encoder.layers.<N>.<rest>` --------------------------
    let stripped = name.strip_prefix("encoder.layers.")?;
    let dot = stripped.find('.')?;
    let (layer_str, rest_with_dot) = stripped.split_at(dot);
    // Parse layer index (must be a bare non-negative integer; reject
    // leading zeros / signs to keep the mapper strict — mirrors the
    // llama3 sibling).
    let layer: usize = layer_str.parse().ok()?;
    if layer.to_string() != layer_str {
        return None;
    }
    let rest = &rest_with_dot[1..]; // skip the dot

    // `mlp.experts.bias` is a single (n_embd,) shared expert bias that
    // the canonical converter drops. NOT a
    // per-expert bias — the peer's nomic-bert-moe inference doesn't
    // consume it.
    if rest == "mlp.experts.bias" {
        return Some(MappedTensor::Drop);
    }

    // v2-moe expert weight tensors. Shape-aware bakes per canonical
    // `bert.py:373-380`:
    //   - `mlp.experts.mlp.w1`: view to `[E, F, H]`, no data move →
    //     [`BakeOp::MoeExpertReshape`].
    //   - `mlp.experts.mlp.w2`: view to `[E, F, H]` + transpose(1,2) →
    //     [`BakeOp::MoeExpertTranspose`].
    //
    // Both safetensors are 2-D `[E * F, H]`; deriving `F` and `H`
    // requires `ctx.num_experts`. If the caller couldn't recover that
    // hparam (e.g. v1.5 checkpoint, or v2-moe checkpoint with malformed
    // config), the tensor is `Unmapped` so the convert errors with a
    // typed `UnmappedTensor`.
    if rest == "mlp.experts.mlp.w1" || rest == "mlp.experts.mlp.w2" {
        let Some(n_experts) = ctx.num_experts else {
            return None;
        };
        // safetensors stores w1/w2 as 2-D `[n_experts * n_inner, n_embd]`.
        // Sanity-check the rank and derive `n_inner`/`n_embd`.
        if hf_shape.len() != 2 {
            return None;
        }
        let outer = hf_shape[0];
        let n_embd = hf_shape[1];
        if n_experts == 0 || outer % n_experts != 0 {
            return None;
        }
        let n_inner = outer / n_experts;
        return Some(if rest == "mlp.experts.mlp.w1" {
            MappedTensor::DirectWithBake {
                gguf_name: format!("blk.{layer}.ffn_up_exps.weight"),
                bake: BakeOp::MoeExpertReshape {
                    n_experts,
                    n_inner,
                    n_embd,
                },
            }
        } else {
            MappedTensor::DirectWithBake {
                gguf_name: format!("blk.{layer}.ffn_down_exps.weight"),
                bake: BakeOp::MoeExpertTranspose {
                    n_experts,
                    n_inner,
                    n_embd,
                },
            }
        });
    }

    let suffix = match rest {
        // Fused QKV.
        // v1.5 has weight only; v2-moe has weight + bias.
        "attn.Wqkv.weight" => "attn_qkv.weight",
        "attn.Wqkv.bias" => "attn_qkv.bias",
        // Attention output projection.
        // v1.5 has weight only; v2-moe has weight + bias.
        "attn.out_proj.weight" => "attn_output.weight",
        "attn.out_proj.bias" => "attn_output.bias",
        // Post-attention LayerNorm — weight + bias on both v1.5 and v2-moe.
        "norm1.weight" => "attn_output_norm.weight",
        "norm1.bias" => "attn_output_norm.bias",
        // v1.5 SwiGLU FFN — fc11 is the gate, fc12 is the up,
        // fc2 is the down. All weight-only on v1.5.
        "mlp.fc11.weight" => "ffn_gate.weight",
        "mlp.fc12.weight" => "ffn_up.weight",
        // v2-moe dense FFN (layers where `bid % moe_every_n_layers != 0`)
        // is plain GELU: fc1 is the up, fc2 is the down. Both weight + bias.
        "mlp.fc1.weight" => "ffn_up.weight",
        "mlp.fc1.bias" => "ffn_up.bias",
        // `fc2` is shared between v1.5 (weight only) and v2-moe dense
        // (weight + bias).
        "mlp.fc2.weight" => "ffn_down.weight",
        "mlp.fc2.bias" => "ffn_down.bias",
        // v2-moe routing projection — `tensor_mapping.py:442` maps
        // `encoder.layers.{bid}.mlp.router.layer` to FFN_GATE_INP.
        "mlp.router.layer.weight" => "ffn_gate_inp.weight",
        // End-of-layer LayerNorm — weight + bias.
        "norm2.weight" => "layer_output_norm.weight",
        "norm2.bias" => "layer_output_norm.bias",
        // v2-moe expert weights (`mlp.experts.mlp.w1` /
        // `mlp.experts.mlp.w2`) need a shape-aware bake — view to
        // `[E, F, H]` + (for w2) transpose-last-two-dims. The bake
        // infrastructure for this lands in a follow-up commit; for
        // now they surface as `Unmapped` so the convert pipeline
        // hard-errors rather than silently emitting wrong-shape data.
        // Per [[feedback-no-loop-suppression-2026-05-17]].
        _ => return None,
    };

    Some(MappedTensor::Direct(format!("blk.{layer}.{suffix}")))
}

/// Build the GGUF metadata KV pairs for a NomicBert model from its HF
/// `config.json`. Port of `conversion/bert.py::NomicBertModel::set_gguf_parameters`
/// + the `BertModel.set_gguf_parameters` + `TextModel.set_gguf_parameters`
/// base it transitively `super()`s into.
///
/// NomicBert HF configs are typically GPT-Neo / Mosaic-style and use
/// `n_embd` / `n_layer` / `n_head` / `n_inner` (not the
/// `hidden_size` / `num_hidden_layers` family). We accept BOTH name
/// conventions and prefer the GPT-style key when present, to match
/// what `find_hparam(["n_embd", "hidden_size"])` does in the Python
/// base.
///
/// Required HF keys (at least one of each pair must be present;
/// missing-both → caller-side panic from the `.expect`):
///   - `n_embd`           OR `hidden_size`
///   - `n_layer`          OR `num_hidden_layers`
///   - `n_head`           OR `num_attention_heads`
///   - `max_position_embeddings` (mandatory)
///
/// Optional HF keys (defaulted):
///   - `n_inner` — defaults to `4 * embedding_length` per the
///     GPT-Neo `Config.__init__` default (NomicBert v1.5 supplies it
///     explicitly = 2048 for the 137M model).
///   - `layer_norm_epsilon` — defaults to `1.0e-12` per
///     `transformers.BertConfig` (NomicBert v1/v1.5 supply it).
///   - `rotary_emb_base` — defaults to `10000.0` per the
///     `NomicBertConfig` factory default.
///   - `_name_or_path` — defaults to `"model"`.
///
/// `file_type` is the chosen ggml file-type as a `u32` (matches
/// `gguf_writer.add_file_type(self.ftype)` at base.py).
pub fn build_metadata(
    config: &serde_json::Value,
    file_type: u32,
    model_card: Option<&ModelCard>,
    size_label: Option<&str>,
) -> Vec<(String, MetaValue)> {
    let raw_name = config
        .get("_name_or_path")
        .and_then(|v| v.as_str())
        .unwrap_or("model");
    // Parse the HF model id into canonical `general.*` components.
    // For nomic v2-moe (`"nomic-ai/nomic-xlm-2048"`) this gives:
    //   name = "Nomic Xlm 2048", organization = "Nomic Ai",
    //   basename = "nomic-xlm", version = "2048".
    // Used only on the v2-moe branch — v1.5 keeps the legacy raw
    // `_name_or_path` for `general.name` (no byte-cmp gate established
    // for the v1.5 nomic path yet, and changing it would break the
    // existing v1.5 metadata-builder tests).
    let id_components = get_model_id_components(raw_name);
    let raw_name_string = raw_name.to_string();

    // Pull a required `u64` from either of two HF keys.
    let pick_u64 = |k_gpt: &str, k_hf: &str| -> u32 {
        let v = config
            .get(k_gpt)
            .and_then(|v| v.as_u64())
            .or_else(|| config.get(k_hf).and_then(|v| v.as_u64()))
            .unwrap_or_else(|| panic!("config.json missing required key (`{k_gpt}` or `{k_hf}`)"));
        v as u32
    };

    let hidden_size = pick_u64("n_embd", "hidden_size");
    let n_layers = pick_u64("n_layer", "num_hidden_layers");
    let n_head = pick_u64("n_head", "num_attention_heads");

    // NomicBert has no GQA — head_count_kv == head_count.
    let n_head_kv = n_head;

    // Detect MoE via presence of `moe_every_n_layers`.
    // On the v2-moe code path: switch the architecture name to
    // `nomic-bert-moe` and emit the three MoE-specific KV pairs that
    // the peer's nomic-bert-moe loader requires:
    //   - `<arch>.expert_count` (`num_experts` or `num_local_experts`)
    //   - `<arch>.expert_used_count` (`moe_top_k`)
    //   - `<arch>.moe_every_n_layers`
    let moe_every_n = config
        .get("moe_every_n_layers")
        .and_then(|v| v.as_u64())
        .filter(|&n| n > 0)
        .map(|n| n as u32);
    let is_moe = moe_every_n.is_some();
    let arch_name = if is_moe {
        "nomic-bert-moe"
    } else {
        "nomic-bert"
    };

    // Hparam selection mirrors what canonical sees AFTER
    // `transformers.AutoConfig.from_pretrained` injects defaults.
    // For nomic v2-moe (transformers v5.5+), the injected fields that
    // override the explicit config.json values are:
    //   - `layer_norm_eps = 1e-12` (BERT-family default, takes priority
    //     over config's `layer_norm_epsilon = 1e-5` per
    //     `base.py:1191` find_hparam priority).
    //   - `max_position_embeddings = 2048` (BERT-family default; then
    //     `_xlmroberta_tokenizer_init` at `bert.py:104-111` subtracts
    //     `1 + pad_token_id` if max_position_embeddings is in hparams).
    //   - `head_dim = hidden_size / num_attention_heads` (transformers
    //     fills in when omitted from config).
    //   - `rope_parameters = {rope_theta: 1000.0, rope_type: 'default'}`
    //     (nomic_bert-specific transformers default; overrides config's
    //     `rotary_emb_base = 10000`).
    //
    // Verified by `python3 -c "from transformers import AutoConfig;
    // print(AutoConfig.from_pretrained(<v2-moe-dir>).to_dict())"` at
    // commit 28525977. The injected values reproduce in canonical's
    // GGUF dump as: `context_length=2046`, `rope.freq_base=1000.0`,
    // `attention.layer_norm_epsilon=1e-12`, `attention.key_length=64`,
    // `attention.value_length=64`.
    let head_dim = hidden_size / n_head;
    let pad_token_id = config
        .get("pad_token_id")
        .and_then(|v| v.as_u64())
        .map(|n| n as u32);
    let n_positions_raw = config
        .get("max_position_embeddings")
        .or_else(|| config.get("n_positions"))
        .and_then(|v| v.as_u64())
        .expect("config.json missing required key `max_position_embeddings` (or `n_positions`)")
        as u32;
    let ctx_len = if is_moe {
        // v2-moe uses Unigram (XLM-RoBERTa); canonical subtracts
        // `1 + pad_token_id` from max_position_embeddings via
        // `_xlmroberta_tokenizer_init`. For nomic v2-moe with
        // `pad_token_id=1` and AutoConfig-injected
        // `max_position_embeddings=2048`: `2048 - 2 = 2046`.
        let offset = 1 + pad_token_id
            .expect("v2-moe config.json: pad_token_id required for context_length offset");
        n_positions_raw.saturating_sub(offset)
    } else {
        n_positions_raw
    };

    let ffn_len = config
        .get("n_inner")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32)
        .unwrap_or(4 * hidden_size);

    // layer_norm_epsilon: for v2-moe canonical sees AutoConfig-injected
    // `layer_norm_eps = 1e-12` (BERT default; priority over config's
    // 1e-5 per `find_hparam` order). For v1.5 the config-explicit
    // value (typically 1e-12) is used directly.
    let ln_eps = if is_moe {
        1.0e-12_f32
    } else {
        config
            .get("layer_norm_epsilon")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0e-12) as f32
    };

    // rope_freq_base: for v2-moe canonical sees AutoConfig-injected
    // `rope_parameters.rope_theta = 1000.0` (nomic_bert-specific
    // transformers default; priority over config's
    // `rotary_emb_base = 10000`). For v1.5 the config value applies.
    let rope_theta = if is_moe {
        1000.0_f32
    } else {
        config
            .get("rotary_emb_base")
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32
    };

    if is_moe {
        // v2-moe path — emit the canonical key order observed in
        // gguf-dump of the canonical reference convert (verified at
        // commit 28525977). Canonical's order is:
        //   architecture, name, block_count, context_length,
        //   embedding_length, feed_forward_length, head_count,
        //   rope.freq_base, attention.layer_norm_epsilon,
        //   expert_count, attention.key_length, attention.value_length,
        //   attention.causal, pooling_type, moe_every_n_layers,
        //   expert_used_count, file_type
        // Mirroring this exact order helps the KV-section bytes
        // line up. (Tensor data bytes are the other independent
        // axis of byte-identity.)
        let n_experts = config
            .get("num_experts")
            .or_else(|| config.get("num_local_experts"))
            .and_then(|v| v.as_u64())
            .expect(
                "v2-moe config.json: `moe_every_n_layers` present but \
                 `num_experts` / `num_local_experts` missing",
            ) as u32;
        let moe_top_k = config
            .get("moe_top_k")
            .or_else(|| config.get("num_experts_per_tok"))
            .and_then(|v| v.as_u64())
            .expect(
                "v2-moe config.json: `moe_every_n_layers` present but \
                 `moe_top_k` / `num_experts_per_tok` missing",
            ) as u32;
        let n_layers_per_moe = moe_every_n.unwrap();
        let _ = n_head_kv; // canonical doesn't emit head_count_kv for nomic
                           // v2-moe path uses the title-cased name from
                           // `get_model_id_components` to match canonical's observed
                           // `general.name = "Nomic Xlm 2048"`. Falls back to the raw
                           // `_name_or_path` for "human sentence" / unparseable inputs.
        let v2moe_name = id_components
            .name
            .clone()
            .unwrap_or_else(|| raw_name_string.clone());
        let mut kv_v2moe = emit_general_prelude(
            arch_name,
            v2moe_name,
            &id_components,
            size_label,
            model_card,
            None, // Nomic embedding models don't ship generation_config.json
        );
        kv_v2moe.reserve(20);
        kv_v2moe.extend([
            (format!("{arch_name}.block_count"), MetaValue::U32(n_layers)),
            (
                format!("{arch_name}.context_length"),
                MetaValue::U32(ctx_len),
            ),
            (
                format!("{arch_name}.embedding_length"),
                MetaValue::U32(hidden_size),
            ),
            (
                format!("{arch_name}.feed_forward_length"),
                MetaValue::U32(ffn_len),
            ),
            (
                format!("{arch_name}.attention.head_count"),
                MetaValue::U32(n_head),
            ),
            (
                format!("{arch_name}.rope.freq_base"),
                MetaValue::F32(rope_theta),
            ),
            (
                format!("{arch_name}.attention.layer_norm_epsilon"),
                MetaValue::F32(ln_eps),
            ),
            (
                format!("{arch_name}.expert_count"),
                MetaValue::U32(n_experts),
            ),
            (
                format!("{arch_name}.attention.key_length"),
                MetaValue::U32(head_dim),
            ),
            (
                format!("{arch_name}.attention.value_length"),
                MetaValue::U32(head_dim),
            ),
            (
                format!("{arch_name}.attention.causal"),
                MetaValue::Bool(false),
            ),
            (format!("{arch_name}.pooling_type"), MetaValue::U32(1)),
            (
                format!("{arch_name}.moe_every_n_layers"),
                MetaValue::U32(n_layers_per_moe),
            ),
            (
                format!("{arch_name}.expert_used_count"),
                MetaValue::U32(moe_top_k),
            ),
        ]);
        // Canonical emits `general.quantization_version` and
        // `general.file_type` LAST (positions 50-51 in the canonical
        // Q8_0 GGUF dump — AFTER all tokenizer.* keys). `cli_driver`'s
        // metadata-emit phase pulls these two keys out of the prelude
        // and re-emits them after the tokenizer block. We still place
        // them here at the end of the arch keys for single-shot
        // consumers; cli_driver's reorder is a no-op when they're
        // already at the end.
        kv_v2moe.extend(emit_general_postlude(file_type));
        kv_v2moe
    } else {
        // v1.5 path (unchanged): preserve historical key set + order
        // for the working bge-style WordPiece + non-MoE convert.
        vec![
            (
                "general.architecture".into(),
                MetaValue::String(arch_name.into()),
            ),
            (
                "general.name".into(),
                MetaValue::String(raw_name_string.clone()),
            ),
            (
                format!("{arch_name}.context_length"),
                MetaValue::U32(ctx_len),
            ),
            (
                format!("{arch_name}.embedding_length"),
                MetaValue::U32(hidden_size),
            ),
            (format!("{arch_name}.block_count"), MetaValue::U32(n_layers)),
            (
                format!("{arch_name}.feed_forward_length"),
                MetaValue::U32(ffn_len),
            ),
            (
                format!("{arch_name}.attention.head_count"),
                MetaValue::U32(n_head),
            ),
            (
                format!("{arch_name}.attention.head_count_kv"),
                MetaValue::U32(n_head_kv),
            ),
            (
                format!("{arch_name}.attention.layer_norm_epsilon"),
                MetaValue::F32(ln_eps),
            ),
            (
                format!("{arch_name}.rope.freq_base"),
                MetaValue::F32(rope_theta),
            ),
            (format!("{arch_name}.pooling_type"), MetaValue::U32(1)),
            ("general.file_type".into(), MetaValue::U32(file_type)),
        ]
    }
}
