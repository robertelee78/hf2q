//! H's explicit configuration wins over library defaults. In particular,
//! modelopt/NVFP4 is not a uniform weight type, T's target has no RoPE,
//! and H does not identify A's activation implementation as authoritative.

use crate::arch::entries::inkling2_loop::{ENTRY, GLOBAL, TAPS};
use serde_json::{json, Value};

use super::catalog::Group;

pub(crate) fn configuration() -> Value {
    let local: Vec<_> = (0..24).filter(|l| !GLOBAL.contains(l)).collect();
    let mut text = json!({
        "model_type": "inkling2_loop_text", "model_max_length": 1048576,
        "torch_dtype": "bfloat16", "hidden_size": 2304, "num_hidden_layers": 24,
        "vocab_size": 201024, "num_attention_heads": 24, "num_key_value_heads": 8,
        "head_dim": 128, "d_rel": 16, "rel_extent": 1024, "q_bias": false, "o_bias": false,
        "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
        "use_value_norm_no_gamma": true, "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0, "local_layer_ids": local, "sconv_kernel_size": 4
    });
    let mut topology = json!({
        "unpadded_vocab_size": 200058, "final_logit_softcapping": 30.0,
        "swa_head_dim": 128, "swa_num_attention_heads": 24, "swa_num_key_value_heads": 8,
        "sliding_window_size": 1024, "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": true, "n_routed_experts": 128, "num_experts_per_tok": 8,
        "n_shared_experts": 0, "intermediate_size": 1152, "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0, "route_scale": 8.0, "use_gate_bias": true,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
    });
    text.as_object_mut()
        .unwrap()
        .append(topology.as_object_mut().unwrap());
    json!({
        "dtype": "bfloat16", "architectures": [ENTRY.hf_architecture],
        "model_type": ENTRY.model_type, "eos_token_id": 200006, "text_config": text,
        "vision_config": {
            "model_type": "inkling2_vision", "text_hidden_size": 2304, "temporal_patch_size": 2,
            "native_patch_size": 20, "adapter_merge_size": 2, "projection_hidden_dim": 4096,
            "projector_bias": false, "hidden_size": 1024, "num_hidden_layers": 23,
            "num_attention_heads": 16, "mlp_ratio": 4.0, "posemb_grid_size": 32, "layer_norm_eps": 1e-5
        },
        "mtp_config": {
            "hidden_size": 2304, "num_hidden_layers": 3, "num_attention_heads": 24,
            "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 9216,
            "max_position_embeddings": 1048576, "torch_dtype": "bfloat16", "q_bias": false,
            "o_bias": false, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
            "local_layer_ids": [0, 2], "sliding_window_size": 1024, "block_size": 8,
            "markov_rank": 256, "markov_head_type": "rnn_hidden", "target_layer_ids": TAPS
        },
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    })
}

pub(crate) fn processor() -> Value {
    json!({
        "image_processor": {
            "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
            "image_mean": [0.5,0.5,0.5], "image_processor_type": "Inkling2ImageProcessor",
            "image_std": [0.5,0.5,0.5], "rescale_factor": 0.00392156862745098,
            "size": {"height": 40, "width": 40}
        },
        "image_token": "<|unused_200054|>", "processor_class": "Inkling2Processor"
    })
}

pub(crate) const MODEL_GROUPS: [Group; 5] = [
    Group::Float,
    Group::Bfloat,
    Group::Nvfp4,
    Group::Mxfp8,
    Group::Head,
];

/// H lists the matrices but not their storage companions in these groups.
pub(crate) fn parameter_group(group: Group) -> Value {
    match group {
        Group::Float | Group::Bfloat => {
            let dtype = if group == Group::Float {
                "float32"
            } else {
                "bfloat16"
            };
            json!({"compute_dtype": dtype, "output_dtype": dtype,
                   "required_activation_quantization": null, "tensors": [],
                   "weight_block_shape": [], "weight_transform": "cast"})
        }
        Group::Head => json!({
            "compute_dtype": "bfloat16", "fwd_output_dtype": "float32", "output_dtype": "bfloat16",
            "required_activation_quantization": null, "tensors": [],
            "weight_block_shape": [], "weight_transform": "cast"
        }),
        Group::Nvfp4 => json!({
            "compute_dtype": "nvfp4", "output_dtype": "uint8",
            "required_activation_quantization": {
                "amax_type": "per_token", "block_size": 16, "format": "nvfp4_e2m1",
                "rounding": "nearest", "scale_dtype": "float8_e4m3fn", "scale_selection_rule": "fouroversix_mae"
            },
            "tensors": [], "weight_block_shape": [1,16], "weight_scale_format": "amax_denominator",
            "weight_transform": "nvfp4_nearest"
        }),
        Group::Mxfp8 => json!({
            "compute_dtype": "mxfp8", "output_dtype": "float8_e4m3fn",
            "required_activation_quantization": {
                "block_size": 32, "format": "mxfp8_e4m3", "rounding": "nearest", "scale_dtype": "ue8m0"
            },
            "tensors": [], "weight_block_shape": [32,32], "weight_transform": "mxfp8_nearest"
        }),
        Group::Companion => unreachable!("storage companion cannot be a parameter group"),
    }
}
