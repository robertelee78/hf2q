//! Execution policy resolved at GGUF admission. A window layer alone does not
//! identify a graph: even the two uncompressed prefixes differ numerically.

use anyhow::{bail, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Route0731 {
    Window,
    /// Overlapping compressor, private rotated indexer and sparse selection.
    Indexed,
    /// Non-overlapping compressor; attend to every completed row.
    Dense,
}

impl Route0731 {
    pub fn from_ratio(ratio: u32) -> Option<Self> {
        match ratio {
            0 => Some(Self::Window),
            4 => Some(Self::Indexed),
            128 => Some(Self::Dense),
            _ => None,
        }
    }

    pub fn ratio(self) -> u32 {
        match self {
            Self::Window => 0,
            Self::Indexed => 4,
            Self::Dense => 128,
        }
    }

    pub fn is_window(self) -> bool {
        self == Self::Window
    }

    pub fn indexed(self) -> bool {
        self == Self::Indexed
    }

    pub fn coefficient(self) -> usize {
        1 + usize::from(self.indexed())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Compressor1017 {
    Gated,
    Projection,
}

/// Only producers own weights and write state. Consumers read the last
/// publisher, which can be different for KV, top-k and the candidate mask.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Source {
    Produce,
    Reuse(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SharedAttention {
    pub compressor: Compressor1017,
    pub kv: Source,
    pub index: Source,
    pub candidates: Option<Source>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerPlan {
    /// Each compressed 0731 layer always owns its own rows.
    Flash0731(Route0731),
    Flash1017 {
        /// None means window-only, not an unconfigured 0731 route.
        attention: Option<SharedAttention>,
        engram_slot: Option<usize>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivationQuant {
    NonRopeFp8Block64,
    Fp8Block32,
    HadamardMxfp4Block32,
    Mxfp4Block32,
    Fp4Block16E4m3Scale,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreMix {
    SameSublayer,
    Carried,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Numerics {
    pub per_head_q_norm: bool,
    pub pre_mix: PreMix,
    pub window_kv: ActivationQuant,
    pub compressed_kv: Option<ActivationQuant>,
    pub index_query: Option<ActivationQuant>,
    pub index_key: Option<ActivationQuant>,
    pub before_wo_a: Option<ActivationQuant>,
    /// Based on checkpoint class, never inferred from the GGUF storage type.
    pub low_precision_linear_input: Option<ActivationQuant>,
}

impl LayerPlan {
    pub fn route0731(self) -> Option<Route0731> {
        match self {
            Self::Flash0731(route) => Some(route),
            Self::Flash1017 { .. } => None,
        }
    }

    pub fn ratio(self) -> u32 {
        match self {
            Self::Flash0731(route) => route.ratio(),
            Self::Flash1017 { attention, .. } => match attention.map(|a| a.compressor) {
                None => 0,
                Some(Compressor1017::Gated) => 2,
                Some(Compressor1017::Projection) => 1,
            },
        }
    }

    pub fn numerics(self) -> Numerics {
        use ActivationQuant::*;
        match self {
            Self::Flash0731(route) => Numerics {
                per_head_q_norm: true,
                pre_mix: PreMix::SameSublayer,
                window_kv: NonRopeFp8Block64,
                compressed_kv: (!route.is_window()).then_some(NonRopeFp8Block64),
                index_query: route.indexed().then_some(HadamardMxfp4Block32),
                index_key: route.indexed().then_some(HadamardMxfp4Block32),
                before_wo_a: None,
                low_precision_linear_input: None,
            },
            Self::Flash1017 { attention, .. } => {
                let owns_kv = attention.is_some_and(|a| a.kv == Source::Produce);
                let computes_index = attention.is_some_and(|a| a.index == Source::Produce);
                Numerics {
                    per_head_q_norm: false,
                    pre_mix: PreMix::Carried,
                    window_kv: Fp8Block32,
                    compressed_kv: owns_kv.then_some(Fp4Block16E4m3Scale),
                    index_query: computes_index.then_some(Mxfp4Block32),
                    index_key: owns_kv.then_some(Mxfp4Block32),
                    before_wo_a: Some(Fp8Block32),
                    low_precision_linear_input: Some(Fp8Block32),
                }
            }
        }
    }
}

pub(super) fn resolve0731(ratios: &[u32]) -> Result<Vec<LayerPlan>> {
    ratios
        .iter()
        .map(|&ratio| match Route0731::from_ratio(ratio) {
            Some(route) => Ok(LayerPlan::Flash0731(route)),
            None => bail!("DeepSeek-V4 config: compress_ratios must contain one 0/4/128 value per layer, got {ratio}"),
        })
        .collect()
}

/// Source lists are strictly increasing and start at the first compressed
/// layer. Every KV source is an index source, but not conversely.
pub(super) fn resolve1017(
    layers: u32,
    kv_sources: &[u32],
    index_sources: &[u32],
    candidate: u32,
    engram_layers: &[u32],
) -> Vec<LayerPlan> {
    (0..layers)
        .map(|layer| {
            let attention = (layer >= kv_sources[0]).then(|| {
                let source = |ids: &[u32]| match ids.binary_search(&layer) {
                    Ok(_) => Source::Produce,
                    Err(next) => Source::Reuse(ids[next - 1]),
                };
                SharedAttention {
                    compressor: if layer < candidate {
                        Compressor1017::Gated
                    } else {
                        Compressor1017::Projection
                    },
                    kv: source(kv_sources),
                    index: source(index_sources),
                    candidates: match layer.cmp(&candidate) {
                        std::cmp::Ordering::Less => None,
                        std::cmp::Ordering::Equal => Some(Source::Produce),
                        std::cmp::Ordering::Greater => Some(Source::Reuse(candidate)),
                    },
                }
            });
            LayerPlan::Flash1017 {
                attention,
                engram_slot: engram_layers.iter().position(|&id| id == layer),
            }
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn plans0731(ratios: impl IntoIterator<Item = u32>) -> Vec<LayerPlan> {
    ratios
        .into_iter()
        .map(|ratio| LayerPlan::Flash0731(Route0731::from_ratio(ratio).unwrap()))
        .collect()
}
