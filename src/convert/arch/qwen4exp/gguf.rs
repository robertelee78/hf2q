//! Metadata of a converted Qwen4 file, under the shared qwen4exp keys.

use crate::arch::entries::qwen4exp::ENTRY;
use crate::backends::gguf::types::MetaValue as M;
use crate::core::provenance::KEY_SOURCE_SHA256;
use crate::input::config_parser::qwen4::{self, Layer, IMAGE_ID, PLE_LAYER, ROTARY_DIM, VIDEO_ID, VISION_LAYERS};

use super::catalog::{Catalog, Control, Mapping};

// B1 native LFS manifest (33 shards and tiktoken.model) under the canonical
// hf2q.source_sha256 convention. This checks a declaration, not its payload.
const SOURCE: &str = "e6dc033c6bae2388896a9103536eee91105e48eedba87f72e836b601bf40b560";
const B2_SOURCE: &str = "5a716616eef35d9b51ea74da539b221df644e2e01ad906c02f9e3ae43475fa81";

// Exact ordinal-zero controls from the pinned Qwen4-MoE hash definition
// (seed 1234, vocabulary 248320). B2 media witnesses exercise both orders.
// These are admission constraints, never replacement values for missing data.
pub(super) const MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
pub(super) const VOCAB: [u64; 16] = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
];
const B2_VOCAB: [u64; 16] = [
    97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
];

impl Control {
    pub fn key(&self) -> &'static str {
        match self {
            Self::Multipliers => "qwen4exp.ple.layer_multipliers",
            Self::Vocab => "qwen4exp.ple.head_vocab_sizes",
            Self::Offsets => "qwen4exp.ple.head_offsets",
        }
    }
}

pub(super) fn metadata(catalog: &Catalog, vision: bool) -> Vec<(&'static str, M)> {
    let p = catalog.profile;
    let mut fields = vec![
        ("general.architecture", M::String(if vision { "clip" } else { ENTRY.arch }.into())),
        ("general.type", M::String(if vision { "mmproj" } else { "model" }.into())),
        ("general.name", M::String("Qwen4-35B-A3B".into())),
        ("general.quantization_version", M::U32(2)),
        (KEY_SOURCE_SHA256, M::String(p.pick(SOURCE, B2_SOURCE).into())),
    ];
    if vision {
        fields.extend([
            ("clip.has_vision_encoder", M::Bool(true)),
            ("clip.has_text_encoder", M::Bool(false)),
            ("clip.use_gelu", M::Bool(true)),
            ("clip.projector_type", M::String("qwen3vl_merger".into())),
            ("clip.vision.image_size", M::U32(p.pick(768, 64))),
            ("clip.vision.patch_size", M::U32(16)),
            ("clip.vision.spatial_merge_size", M::U32(2)),
            ("clip.vision.embedding_length", M::U32(p.pick(1152, 16))),
            ("clip.vision.feed_forward_length", M::U32(p.pick(4304, 32))),
            ("clip.vision.attention.head_count", M::U32(p.pick(16, 2))),
            ("clip.vision.block_count", M::U32(p.pick(VISION_LAYERS, 1) as u32)),
            ("clip.vision.projection_dim", M::U32(p.hidden())),
            ("clip.vision.attention.layer_norm_epsilon", M::F32(1e-6)),
            ("clip.vision.is_deepstack_layers", M::ArrayBool(vec![false; p.pick(VISION_LAYERS, 1)])),
            ("clip.vision.image_mean", M::ArrayF32(vec![0.5; 3])),
            ("clip.vision.image_std", M::ArrayF32(vec![0.5; 3])),
        ]);
        return fields;
    }
    let plan = qwen4::plan();
    let layers = || plan[..p.layers()].iter().chain(&plan[qwen4::LAYERS..]);
    let ratios = layers().map(|l| if *l == Layer::Qsa { 4 } else { 0 }).collect();
    let recurrent = layers().map(|l| *l != Layer::Qsa).collect();
    fields.extend([
        ("qwen4exp.block_count", M::U32(p.layers() as u32 + 1)),
        ("qwen4exp.nextn_predict_layers", M::U32(1)),
        ("qwen4exp.context_length", M::U32(1048576)),
        ("qwen4exp.embedding_length", M::U32(p.hidden())),
        ("qwen4exp.vocab_size", M::U32(248320)),
        ("qwen4exp.hyper_connection.count", M::U32(4)),
        ("qwen4exp.hyper_connection.low_rank", M::U32(p.pick(256, 4))),
        ("qwen4exp.attention.head_count", M::U32(p.pick(16, 4))),
        ("qwen4exp.attention.head_count_kv", M::U32(p.pick(2, 1))),
        ("qwen4exp.attention.key_length", M::U32(p.pick(256, 32))),
        ("qwen4exp.attention.value_length", M::U32(p.pick(256, 32))),
        ("qwen4exp.attention.layer_norm_rms_epsilon", M::F32(1e-6)),
        ("qwen4exp.rope.dimension_sections", M::ArrayI32(p.pick([11, 11, 10, 0], [2, 1, 1, 0]).into())),
        ("qwen4exp.rope.freq_base", M::F32(10000000.0)),
        ("qwen4exp.rope.dimension_count", M::U32(p.pick(ROTARY_DIM, 8))),
        ("qwen4exp.full_attention_interval", M::U32(4)),
        ("qwen4exp.attention.indexer.head_count", M::U32(4)),
        ("qwen4exp.attention.indexer.key_length", M::U32(p.pick(128, 16))),
        ("qwen4exp.attention.indexer.top_k", M::U32(p.pick(2048, 8))),
        ("qwen4exp.attention.compress_ratios", M::ArrayI32(ratios)),
        ("qwen4exp.attention.recurrent_layers", M::ArrayBool(recurrent)),
        ("qwen4exp.ssm.conv_kernel", M::U32(4)),
        ("qwen4exp.ssm.state_size", M::U32(p.pick(128, 8))),
        ("qwen4exp.ssm.group_count", M::U32(p.pick(16, 2))),
        ("qwen4exp.ssm.time_step_rank", M::U32(p.pick(32, 4))),
        ("qwen4exp.ssm.inner_size", M::U32(p.pick(4096, 32))),
        ("qwen4exp.expert_count", M::U32(p.pick(256, 8))),
        ("qwen4exp.expert_used_count", M::U32(p.pick(8, 2))),
        ("qwen4exp.expert_feed_forward_length", M::U32(p.pick(512, 12))),
        ("qwen4exp.expert_shared_feed_forward_length", M::U32(p.pick(512, 12))),
        ("qwen4exp.embedding_length_per_layer_input", M::U32(p.pick(128, 1))),
        ("qwen4exp.ple.layers", M::ArrayI32(vec![PLE_LAYER as i32])),
        ("qwen4exp.ple.ngram_size", M::U32(3)),
        ("qwen4exp.ple.heads_per_ngram", M::U32(8)),
        ("qwen4exp.ple.conv_kernel", M::U32(4)),
        ("qwen4exp.ple.eos_token_id", M::U32(248044)),
        ("qwen4exp.ple.image_token_id", M::U32(IMAGE_ID)),
        ("qwen4exp.ple.video_token_id", M::U32(VIDEO_ID)),
    ]);
    for mapping in &catalog.text {
        if let Mapping::Control { control, .. } = mapping {
            let vocab = p.pick(&VOCAB, &B2_VOCAB);
            let values = match control {
                Control::Multipliers => MULTIPLIERS.to_vec(),
                Control::Vocab => vocab.to_vec(),
                Control::Offsets => vocab.iter().scan(0, |offset, size| {
                    let start = *offset;
                    *offset += size;
                    Some(start)
                }).collect(),
            };
            fields.push((control.key(), M::ArrayU64(values)));
        }
    }
    fields
}
