//! Model fingerprinting from config.json metadata.
//!
//! Produces a stable, hashable identifier for RuVector lookups based on
//! model architecture properties that don't change between runs.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ir::ModelMetadata;

/// Errors from model fingerprinting.
#[derive(Error, Debug)]
#[allow(dead_code)]
pub enum FingerprintError {
    #[error("Model fingerprinting failed: {reason}")]
    FingerprintFailed { reason: String },

    #[error("Missing required metadata for fingerprinting: {field}")]
    MissingField { field: String },
}

/// A stable fingerprint of a model's architecture.
///
/// Contains the key properties that determine how a model should be quantized.
/// Two instances of the same model architecture produce the same fingerprint
/// regardless of where they're stored on disk.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct ModelFingerprint {
    /// Architecture name (e.g., "Gemma4ForConditionalGeneration")
    pub architecture: String,
    /// Total parameter count
    pub total_params: u64,
    /// Number of transformer layers
    pub layer_count: u32,
    /// Number of experts (0 for non-MoE models)
    pub expert_count: u32,
    /// Attention types present in the model (deduplicated, sorted)
    pub attention_types: Vec<String>,
    /// Hidden size of the model
    pub hidden_size: u64,
    /// Original dtype (e.g., "bfloat16")
    pub dtype: String,
    /// Intermediate (FFN) size, if known
    pub intermediate_size: Option<u64>,
    /// Number of attention heads
    pub num_attention_heads: u32,
    /// Number of key-value heads (for GQA)
    pub num_kv_heads: Option<u32>,
    /// Vocabulary size
    pub vocab_size: u64,
}

impl ModelFingerprint {
    /// Create a fingerprint from model metadata.
    ///
    /// This extracts the architecture-defining properties and normalizes them
    /// into a stable representation suitable for hashing and comparison.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, FingerprintError> {
        if metadata.architecture.is_empty() {
            return Err(FingerprintError::MissingField {
                field: "architecture".to_string(),
            });
        }

        // Deduplicate and sort attention/layer types for stable hashing
        let mut attention_types = metadata.unique_layer_types();
        attention_types.sort();

        Ok(Self {
            architecture: metadata.architecture.clone(),
            total_params: metadata.param_count,
            layer_count: metadata.num_layers,
            expert_count: metadata.num_experts.unwrap_or(0),
            attention_types,
            hidden_size: metadata.hidden_size,
            dtype: metadata.dtype.clone(),
            intermediate_size: metadata.intermediate_size,
            num_attention_heads: metadata.num_attention_heads,
            num_kv_heads: metadata.num_kv_heads,
            vocab_size: metadata.vocab_size,
        })
    }

    /// Produce a stable, hashable identifier string for RuVector lookups.
    ///
    /// Based on architecture name, param count, layer count, and hidden size.
    /// This is the primary key for finding stored conversion results.
    pub fn stable_id(&self) -> String {
        let mut hasher = DefaultHasher::new();
        self.architecture.hash(&mut hasher);
        self.total_params.hash(&mut hasher);
        self.layer_count.hash(&mut hasher);
        self.hidden_size.hash(&mut hasher);
        self.expert_count.hash(&mut hasher);
        self.vocab_size.hash(&mut hasher);
        format!("model-{:016x}", hasher.finish())
    }

    /// Estimated model size in bytes at f16 precision.
    ///
    /// This is an approximation: total_params * 2 bytes per f16 parameter.
    /// Used by heuristics to determine if a model fits in memory.
    pub fn estimated_f16_size_bytes(&self) -> u64 {
        self.total_params * 2
    }

    /// Estimated model size in bytes at the given bit width.
    pub fn estimated_size_bytes(&self, bits: u8) -> u64 {
        // Approximate: total_params * bits / 8
        // This doesn't account for scales/metadata overhead but is close enough
        // for heuristic memory fitting calculations.
        (self.total_params as f64 * bits as f64 / 8.0) as u64
    }

    /// Whether this is a Mixture of Experts model.
    pub fn is_moe(&self) -> bool {
        self.expert_count > 1
    }
}

impl std::fmt::Display for ModelFingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} ({}B params, {} layers, hidden={}{})",
            self.architecture,
            self.total_params as f64 / 1_000_000_000.0,
            self.layer_count,
            self.hidden_size,
            if self.is_moe() {
                format!(", {} experts", self.expert_count)
            } else {
                String::new()
            }
        )
    }
}
