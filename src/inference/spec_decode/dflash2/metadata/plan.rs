use super::super::config::{
    DFlash2Config, DFlash2LayerType, DFLASH2_CONVOLUTION_STAGES, DFLASH2_SELECTOR_RANK,
    DFLASH2_SELECTOR_TOP_K,
};
use super::{invalid, DFlash2ConfigError, DFlash2ConfigSchema, DFlash2SchemaError, Evidence, Source};
use serde::{Deserialize, Serialize};

/// On the wire these are three distinct cases: no key, explicit JSON null,
/// and a typed value. In particular, null does NOT inherit the target depth.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Export<T> {
    #[serde(skip)]
    Absent,
    Null,
    Value(T),
}

impl<T> Default for Export<T> {
    fn default() -> Self {
        Self::Absent
    }
}

impl<T> Export<T> {
    fn absent(&self) -> bool {
        matches!(self, Self::Absent)
    }
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    Full,
    Sliding(usize),
}

fn layers(types: Vec<DFlash2LayerType>, window: usize) -> Vec<Layer> {
    types
        .into_iter()
        .map(|kind| match kind {
            DFlash2LayerType::FullAttention => Layer::Full,
            DFlash2LayerType::SlidingAttention => Layer::Sliding(window),
        })
        .collect()
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoftcapOrder {
    BeforeCorrection,
    AfterCorrection,
}

/// Predecessor-dependent selector and grouped dynamic convolution. No default
/// order for a cap: before and after the selector correction are different laws.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Selector {
    pub block_size: usize,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub num_target_layers: Export<usize>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub final_logit_softcapping: Export<f64>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub selector_softcap_mode: Export<SoftcapOrder>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub output_multiplier: Export<f64>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub attention_value_scale: Export<f64>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub projector_type: Export<String>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub attention_mode: Export<String>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub attention_sink_bias: Export<bool>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub mask_token: Export<String>,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DraftPlan {
    pub is_causal: bool,
    pub layers: Vec<Layer>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub num_target_layers: Export<usize>,
    #[serde(default, skip_serializing_if = "Export::absent")]
    pub target_hidden_size: Export<usize>,
    #[serde(deserialize_with = "super::object")]
    pub dflash_config: Selector,
}

// Projection of authenticated B1 bytes. Non-projected publisher metadata is
// covered by the exact config digest too; this is not a generic HF parser.
#[derive(Deserialize)]
struct FlatExport {
    is_causal: bool,
    layer_types: Vec<DFlash2LayerType>,
    sliding_window: usize,
    use_sliding_window: bool,
    max_window_layers: usize,
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_parameters: Rope,
    #[serde(default)]
    block_size: Export<usize>,
    #[serde(default)]
    num_target_layers: Export<usize>,
    dflash_config: Selector,
}

#[derive(Deserialize)]
struct Rope {
    rope_theta: f64,
}

impl DraftPlan {
    pub(super) fn legacy(
        cfg: DFlash2Config,
        schema: DFlash2ConfigSchema,
    ) -> Result<Self, DFlash2SchemaError> {
        use Export::{Absent, Null, Value};
        // The four ADR-067 pins declare neither a cap nor a multiplier. Do
        // not silently assign an order to a future checkpoint with a cap.
        if cfg.final_logit_softcapping.is_some() || cfg.output_multiplier.is_some() {
            return Err(invalid("unsupported legacy selector export"));
        }
        let (num_target_layers, target_hidden_size) = match schema {
            DFlash2ConfigSchema::FlatTransformersV1 => (Value(cfg.num_target_layers), Absent),
            // Gemma's target depth comes from the verifier identity, not a
            // num_target_layers export. Its target_hidden_size is null.
            DFlash2ConfigSchema::NestedSpeculatorsV1 => (Absent, Null),
        };
        Ok(Self {
            // parse_config already requires false (nested: sliding_window_non_causal).
            is_causal: false,
            layers: layers(cfg.layer_types, cfg.sliding_window),
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            vocab_size: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            num_target_layers,
            target_hidden_size,
            dflash_config: Selector {
                block_size: cfg.block_size,
                conv_group_size: cfg.conv_group_size,
                conv_kernel_size: cfg.conv_kernel_size,
                mask_token_id: cfg.mask_token_id,
                selector_rank: cfg.selector_rank,
                selector_top_k: cfg.selector_top_k,
                target_layer_ids: cfg.target_layer_ids,
                num_target_layers: Absent,
                final_logit_softcapping: Absent,
                selector_softcap_mode: Absent,
                output_multiplier: Absent,
                attention_value_scale: Absent,
                projector_type: Absent,
                attention_mode: Absent,
                attention_sink_bias: Absent,
                mask_token: Absent,
            },
        })
    }

    pub(super) fn candidate(bytes: &[u8], source: Source<'_>) -> Result<Self, DFlash2SchemaError> {
        use Export::{Absent, Null, Value};
        let raw: FlatExport = serde_json::from_slice(bytes).map_err(DFlash2ConfigError::Json)?;
        let d = &raw.dflash_config;
        if !raw.use_sliding_window
            || raw.sliding_window != 2048
            || raw.num_hidden_layers != 5
            || raw.max_window_layers != raw.num_hidden_layers
            || raw.layer_types != [DFlash2LayerType::SlidingAttention; 5]
            || d.block_size != 8
            || d.conv_kernel_size != 2
            || d.conv_group_size != 16
            || d.selector_rank != DFLASH2_SELECTOR_RANK
            || d.selector_top_k != DFLASH2_SELECTOR_TOP_K
        {
            return Err(invalid(
                "unsupported draft window, block, convolution or selector",
            ));
        }
        let matches_export = match source.evidence {
            Evidence::InconclusiveUnadmitted { .. } => {
                raw.is_causal
                    && raw.block_size == Value(d.block_size)
                    && raw.num_target_layers == Null
                    && d.num_target_layers == Null
                    && d.target_layer_ids == [19, 23, 27, 31, 35]
                    && d.mask_token_id == 248077
                    && d.final_logit_softcapping == Null
                    && d.selector_softcap_mode == Absent
                    && d.output_multiplier == Value(1.0)
                    && d.projector_type == Null
                    && d.attention_value_scale == Null
                    && matches!(&d.attention_mode, Value(mode) if mode == "gqa")
                    && d.attention_sink_bias == Value(false)
                    && matches!(&d.mask_token, Value(mask) if mask == "<|MASK|>")
            }
            Evidence::TrainingUnresolved { .. } => {
                // The terminal export ID is 48, not physical block 47 or a
                // fabricated 49th layer. This does not define a capture hook.
                !raw.is_causal
                    && raw.block_size == Absent
                    && raw.num_target_layers == Value(source.target_depth)
                    && d.num_target_layers == Absent
                    && d.target_layer_ids == [5, 23, 41, 48]
                    && d.mask_token_id == 200056
                    && d.final_logit_softcapping == Value(30.0)
                    && d.selector_softcap_mode == Value(SoftcapOrder::AfterCorrection)
                    && d.output_multiplier == Absent
                    && d.projector_type == Absent
                    && d.attention_value_scale == Absent
                    && d.attention_mode == Absent
                    && d.attention_sink_bias == Absent
                    && d.mask_token == Absent
            }
            _ => false,
        };
        if !matches_export {
            return Err(invalid("ambiguous or unsupported DFlash2 family export"));
        }
        Ok(Self {
            is_causal: raw.is_causal,
            layers: layers(raw.layer_types, raw.sliding_window),
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            vocab_size: raw.vocab_size,
            max_position_embeddings: raw.max_position_embeddings,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_parameters.rope_theta,
            num_target_layers: raw.num_target_layers,
            target_hidden_size: Absent,
            dflash_config: raw.dflash_config,
        })
    }
}

impl super::VerifiedPlan {
    /// Metadata consumer: derive matrix extents in checkpoint order, without
    /// allocating a draft or guessing how target features are captured.
    pub fn requirements(&self) -> Requirements {
        let plan = self.plan();
        let d = &plan.dflash_config;
        let groups = plan.hidden_size / d.conv_group_size;
        Requirements {
            proposal_rows: d.block_size - 1,
            fc: [plan.hidden_size, plan.hidden_size * d.target_layer_ids.len()],
            dynamic_kernel_projection: [
                DFLASH2_CONVOLUTION_STAGES * d.conv_kernel_size * groups,
                plan.hidden_size,
            ],
            predecessor_and_successor_codebook_each: [plan.vocab_size, d.selector_rank],
        }
    }
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Requirements {
    pub proposal_rows: usize,
    pub fc: [usize; 2],
    pub dynamic_kernel_projection: [usize; 2],
    pub predecessor_and_successor_codebook_each: [usize; 2],
}
