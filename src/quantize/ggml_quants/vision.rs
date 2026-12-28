//! Vision / audio tensor pattern gates.
//!
//! Per ADR-033 Decision §"Vision / audio tensor patterns" — these are the
//! **only** places modality-pattern membership is decided. The convert
//! dispatcher checks `is_vision_tensor_pattern(name) || is_audio_tensor_pattern(name)`
//! BEFORE calling `QuantPolicy::target_for`; tensors that match are
//! emitted F16 directly (modality-side), unmatched go through policy.
//!
//! `is_vision_tensor_pattern` is ported verbatim from
//! `src/quantize/layer_mix.rs:366` at HEAD. The audio sibling is new per
//! P-1 audit finding E (the inline filter at `src/backends/gguf.rs:322-333`
//! had an `audio_tower.` substring that the canonical layer_mix fn did
//! not — this module consolidates both into a single pair of fns).
//!
//! P6 deletes the layer_mix copy. The convert pipeline routes through
//! this module exclusively.
//!
//! Per [[feedback-no-backwards-compat-2026-05-18]]: this is new code, not
//! a wrapper around the layer_mix copy. Once P6 deletes layer_mix the
//! two will be one fn, but at P2 they coexist as separate sources of
//! truth keyed to their respective callers.

/// Returns `true` iff the GGUF tensor name belongs to a vision tower /
/// projector / patch-embd path.
///
/// Substrings checked (in source order — `contains` returns on first
/// match):
/// 1. `model.visual.`     — Qwen3-VL `model.visual.*` (post-HF rename)
/// 2. `vision_tower.`     — Llama-3-Vision / Mllama style
/// 3. `vision_model.`     — CLIP / SigLIP style
/// 4. `vit.`              — generic ViT prefix (some custom converters)
/// 5. `visual.` (prefix)  — bare `visual.*` (Qwen3-VL pre-HF rename)
/// 6. `.visual.`          — namespaced `<arch>.visual.<rest>`
#[inline]
pub fn is_vision_tensor_pattern(tensor_name: &str) -> bool {
    tensor_name.contains("model.visual.")
        || tensor_name.contains("vision_tower.")
        || tensor_name.contains("vision_model.")
        || tensor_name.contains("vit.")
        || tensor_name.starts_with("visual.")
        || tensor_name.contains(".visual.")
        // Per codex 0d28ae3f review: the old inline filter at
        // `src/backends/gguf.rs:339` caught `embed_vision` with NO
        // trailing dot — e.g. Gemma's `model.embed_vision.weight`.
        // Adding here as the canonical source.
        || tensor_name.contains("embed_vision")
        // GGUF-side vision namespace: per the peer's mmproj
        // schema, vision encoder tensors
        // are written under the `v.` prefix (`v.blk.<N>.*`,
        // `v.patch_embd.weight`, `v.position_embd.weight`, `v.std_bias`,
        // `v.std_scale`, `v.post_ln.*`). The convert orchestrator uses
        // the POST-MAPPED GGUF name, so this branch is what catches
        // gemma4_mmproj + gemma4_vision_mmproj output tensors after
        // map_tensor_name has rewritten them. Added 2026-05-21 for
        // task #73 (Gemma 4 VisionAudio mmproj port).
        || tensor_name.starts_with("v.")
        // Same for projector tensors under `mm.` (mm.input_projection.weight,
        // mm.soft_emb_norm.weight). Always F16 per mmproj schema.
        || tensor_name.starts_with("mm.")
}

/// Returns `true` iff the GGUF tensor name belongs to an audio tower /
/// whisper-style encoder path.
///
/// Substrings checked (in source order):
/// 1. `audio_tower`   — HF multi-modal audio adapters (Gemma audio etc.).
///    NO trailing dot — matches the old inline filter at
///    `src/backends/gguf.rs:339` which used `contains("audio_tower")`
///    and caught e.g. `model.audio_tower_proj.weight`. Codex 0d28ae3f
///    review flagged the dot-bearing form as too strict.
/// 2. `audio_model.`  — mirror of `vision_model.` for audio-side towers.
///    Trailing dot kept; no prior canonical source — NEW per ADR.
/// 3. `whisper.`      — Whisper-derived encoders. Trailing dot kept to
///    avoid false-positives on model-name substrings like
///    `whispering`. NEW per ADR (no prior canonical source).
///
/// Per ADR-033 amendment E: NEW companion to `is_vision_tensor_pattern`.
#[inline]
pub fn is_audio_tensor_pattern(tensor_name: &str) -> bool {
    tensor_name.contains("audio_tower")
        || tensor_name.contains("audio_model.")
        || tensor_name.contains("whisper.")
}
