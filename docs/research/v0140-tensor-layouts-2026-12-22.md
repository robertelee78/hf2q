# Qwen4 and Inkling 2 Mini tensor layouts: public files and hf2q

Source reading only, for ADR-069 A2 and ADR-070 A1. Shapes are logical row-major; GGUF stores dimensions reversed. No model was loaded, so this is not proof that any hosted file matches.

Implementation baseline: hf2q 56d71319a5505a459467e8c2337693928fd6feeb.
Reference pin in hf2q data/llama_cpp_pin.txt: 74bca3950054eed1795f525cb9cf06bfe796492d. That pin predates fused Qwen tensors and Inkling support. Do not use that pin alone to infer the current public layout.

## Qwen4

Upstream examined: 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098.
Fused matrices concatenate output rows (logical axis 0, GGML ne[1]):
- ssm_beta_alpha.weight [64,2048]: rows 0..31 beta, 32..63 alpha. Not alternating. Each half needs the inverse value-head permutation before entering hf2q's source-order graph.
- attn_qkv_gate.weight [12288,2048]: Q rows 0..2047; K 2048..4095; V 4096..8191; Z gate 8192..12287. Q/K unchanged. Inverse-permute V and Z separately in 128-row head units; produce attn_qkv [8192,2048] and attn_gate [4096,2048].
- hc_attn_down_inject.weight and hc_ffn_down_inject.weight [260,8192]: first 256 rows down [256,8192], last 4 rows inject [4,8192]. No head permutation, transpose or scaling in this concatenation. HC up remains separate. These are Qwen HC tensors, not Inkling loop controllers.

Head order is the critical non-rename difference. HF/hf2q groups two value heads per key; upstream tiles the two groups across sixteen keys. For k=0..15, r=0..1, D=1 for beta/alpha or D=128 for V/Z:
  internal[(2*k+r)*D+c, :] = public[(16*r+k)*D+c, :]
Equivalent public-to-internal reshape [2,16,D,input], swap the first two axes, flatten. Apply separately inside each relevant part.

Coupled Qwen tensors must follow the same representation:
- ssm_dt.bias: inverse head permutation.
- ssm_a: inverse head permutation plus upstream stores -exp(A_log), whereas hf2q source-preserving graph consumes raw A_log and applies -exp. Avoid double exponentiation; blindly reversing this lossy numerical transform is not a source-value-preservation proof.
- ssm_conv1d.weight: preserve Q/K channels, inverse-permute only V channels; restore squeezed source geometry where required.
- ssm_out.weight [2048,4096]: ordinarily inverse-permute input columns in 128-column head groups; folded-Hadamard artifacts have a separate activation-side convention and cannot be guessed from the name.
- Applicable norm weights are shifted by +1 in the inherited upstream converter; hf2q preserves source values. More than tensor names must be reconciled.
- Upstream skips merges for some prequantized, folded and LoRA sources; its runtime supports separate representations too. Do not drop split-tensor inputs.

Quantized implications: whole-row split offsets are split_row * actual_row_stride. Row reorders can preserve ordinary packed blocks/scales. A 128-column ssm_out permutation can cut a 256-element K-quant block; moving whole blocks is not generally sufficient. Prefer representation-aware runtime indexing/activation permutation or a separately proven codec transform, without assuming a lossless repack.

Qwen primary sources:
https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/conversion/qwen4exp.py#L218-L227
https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/conversion/qwen.py#L470-L578
https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/conversion/qwen.py#L679-L733
https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/models/qwen4exp.cpp#L257-L305
https://github.com/robertelee78/hf2q/blob/56d71319a5505a459467e8c2337693928fd6feeb/src/convert/arch/qwen4exp/catalog.rs#L211-L282
https://github.com/robertelee78/hf2q/blob/56d71319a5505a459467e8c2337693928fd6feeb/src/inference/models/qwen4exp/forward/gdn/reduced.rs#L35-L94

## Inkling 2 Mini

Upstream examined: 3118aeab4c604f6a9bb958e0230b377101ae1357. Global physical layers are 5,11,17,23.
- Local attn_{k,v}_conv.weight [1024,4] -> attn_{k,v}_sconv.weight [1024,1,4]: singleton-axis restoration only; chronological taps unchanged.
- Global attn_{k,v}_conv.weight [1024,4] -> attn_{k,v}_sconv.static_w [4,1024]: internal[lag,c] = public[c,3-lag]. Reverse taps AND transpose. Internal lag zero is current.
- Global attn_{k,v}_conv_proj.weight [32,2304] -> attn_{k,v}_sconv.weight_proj: same shape/order. Eight heads with row 4*head+lag. Do NOT reverse the dynamic projection together with static taps.
- attn_post_conv / ffn_post_conv weights [2304,4] -> attn_sconv / ffn_sconv weights [2304,1,4]: singleton restoration, chronological taps unchanged.
- attn_rel_bias.weight [1024,16] -> attn_rel_logits.weight [16,1024]: transpose, no distance reversal.
- attn_q_clip.weight / attn_rel_clip.weight -> corresponding .scale: unchanged [24,128] / [24,16].
- attn_sink_proj.weight -> attn_sink.weight [24,2304]: unchanged.
- Global attn_{q,k,v}_inp_norm.weight -> {q,k,v}_input_norm.weight [2304]: unchanged. Local attn_norm remains separate.
- attn_res_query.weight -> attn_depth_query: block N>0 maps source attention query N-1; global [3,2304] Q/K/V, local [2304]. Block zero has no attention query. ffn_res_query -> ffn_depth_query uses source query N, not N-1; output_res_query -> output_depth_query [2304].
- exp_probs_b.bias -> ffn_gate_inp.bias [128]: router correction, not the router projection.
- loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.weight -> loop_{attn,k,v,mlp}_{down,gain,forget}.weight on blocks 6..17. Down [64,4608] reads [norm(current) | norm(message)]; gain/forget [2304,64]. Separate matrices, no Qwen-style HC concatenation.
- Each public block 6+i loop_msg_query.weight [4,2304] has [q[2i],kv[2i],kv[2i+1],q[2i+1]]. To recover the two internal [24,2304] banks: rows 0 and 3 -> loop_queries[2i], [2i+1]; rows 1 and 2 -> loop_kv_queries[2i], [2i+1]. hf2q already assembles this four-row runtime order from its separate banks.
- Attention q/k/v/output/gate/relative matrices retain source row order; this is not a target RoPE permutation or fused-QKV case.

The existing hf2q BF16 local/post tap loader itself transposes [C,1,4] to [4,C] WITHOUT reversal. Global .static_w is already lag-major. Its generic F32 branch does not perform this special handling. A uniform name alias or unconditional tap reversal is incorrect.

Expert caution: both source-preserving converters deinterleave W13 gate/up and corresponding scales already; do not deinterleave a published GGUF twice. Public NVFP4 outer multipliers do not recover hf2q's preserved original scale operands. Ordinary block formats require actual row-width alignment: 1152 input columns divide NVFP4/Q8_0 block sizes, not 256-element K blocks. File labels do not identify each tensor's encoding.

Inkling primary sources:
https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/conversion/inkling2.py#L309-L328
https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/conversion/inkling2.py#L362-L382
https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/src/models/inkling2.cpp#L114-L156
https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/src/models/inkling2.cpp#L228-L271
https://github.com/robertelee78/hf2q/blob/56d71319a5505a459467e8c2337693928fd6feeb/src/convert/arch/inkling2_loop/catalog.rs#L108-L241
https://github.com/robertelee78/hf2q/blob/56d71319a5505a459467e8c2337693928fd6feeb/src/inference/models/inkling2_loop/forward/load.rs#L175-L202
https://github.com/robertelee78/hf2q/blob/56d71319a5505a459467e8c2337693928fd6feeb/src/inference/models/inkling2_loop/forward/load.rs#L246-L286

## Limits

The header identities compared were:
- unsloth/Qwen4-35B-A3B-GGUF@3260a77d6f04ad2a5b227b1915b6a1d148140fad UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf SHA256 df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6.
- unsloth/Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1 Inkling-2-Mini-UD-Q4_K_XL.gguf SHA256 e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3.
- ggml-org/Inkling-2-Mini-GGUF@0bdc580634ceac4c4d921f452777bf44228de9af Inkling-2-Mini-NVFP4.gguf SHA256 d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37.
The source investigators independently confirmed repository metadata hashes, not payload byte streams. Exact producer commit, actual per-tensor encodings/offsets, folded transforms, numerical compatibility and payload-level permutations remain unverified. Bind any implementation acceptance to those artifact facts; the source matrix alone is not a loading or parity pass.
