//! ADR-059 — a bound graft bank plus its activation-affecting identity.
//!
//! Mirrors `inference/glp/bind.rs`'s role for GLP: the loader produces a
//! `BoundGraft`, the family model carries it, and the cache-identity
//! machinery consumes [`graft_params_hash`] so a grafted engine's saved
//! KV can never be addressed by an ungrafted (or differently-grafted)
//! one. Device placement is NOT done here: unlike a GLP direction (which
//! must live on-GPU beside the activations it steers), a graft bank is
//! spliced into per-request cache bytes by
//! `HybridKvCache::splice_graft_for_slot` at slot admission — the bank
//! stays host-side until then.

use super::reader::{GraftBank, GraftKind, GraftMode};

/// A loaded, bind-validated graft bank with its identity hash.
#[derive(Debug, Clone)]
pub struct BoundGraft {
    pub bank: GraftBank,
    /// Stable identity over every activation-affecting bank field (see
    /// [`graft_params_hash`]). Raw (pre-splice) values are hashed so the
    /// identity tracks the artifact FILE, not any derived cache state.
    pub identity_hash: u64,
}

impl BoundGraft {
    /// Bind a conformance-checked bank. Pure: no device work, no
    /// mutation — the hash is derived once and travels with the bank.
    pub fn bind(bank: GraftBank) -> Self {
        let identity_hash = graft_params_hash(Some(&bank));
        Self { bank, identity_hash }
    }

    /// The splice region length; also the position offset the request
    /// path must apply for every write/read on a grafted slot.
    pub fn n_slots(&self) -> u32 {
        self.bank.n_slots
    }
}

/// Fingerprint of the activation-affecting graft configuration: splice
/// site, mode, derivation kind, bank length, RoPE identity, and the raw
/// per-layer K/V bytes in layer order. Mirrors
/// `engine_qwen35::glp_steering_params_hash` semantics: `None` hashes a
/// constant so ungrafted keys stay stable and distinct; any change to
/// the bank's content or splice semantics changes the hash.
pub fn graft_params_hash(graft: Option<&GraftBank>) -> u64 {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    match graft {
        None => h.update(b"graft=none"),
        Some(bank) => {
            h.update(b"graft=v1");
            h.update(bank.hook_point.as_str().as_bytes());
            h.update(graft_mode_str(bank.mode).as_bytes());
            h.update(graft_kind_str(bank.kind).as_bytes());
            h.update(&bank.n_slots.to_le_bytes());
            h.update(&bank.rope_theta.to_le_bytes());
            h.update(&bank.rotary_dim.to_le_bytes());
            h.update(&bank.position_base.to_le_bytes());
            h.update([bank.mrope_interleaved as u8]);
            // The compressed_kv site's schedule array (None at every
            // other site) — a bank with a different schedule is a
            // different splice and must never share a cache identity.
            match &bank.compress_ratios {
                None => h.update(&0u8.to_le_bytes()),
                Some(ratios) => {
                    h.update(&1u8.to_le_bytes());
                    h.update(&(ratios.len() as u32).to_le_bytes());
                    for ratio in ratios {
                        h.update(&ratio.to_le_bytes());
                    }
                }
            }
            for (layer, kv) in &bank.layers {
                h.update(&layer.to_le_bytes());
                for value in kv.k.iter().chain(kv.v.iter()) {
                    h.update(&value.to_le_bytes());
                }
            }
        }
    }
    let digest = h.finalize();
    u64::from_le_bytes(digest[..8].try_into().expect("sha256 prefix"))
}

fn graft_mode_str(mode: GraftMode) -> &'static str {
    match mode {
        GraftMode::SplicePrefix => "splice_prefix",
    }
}

fn graft_kind_str(kind: GraftKind) -> &'static str {
    match kind {
        GraftKind::PrefillKv => "prefill_kv",
        GraftKind::SoftPromptKv => "softprompt_kv",
        GraftKind::DirectKv => "direct_kv",
    }
}
