# ADR070 Inkling 2 Mini: source audit

- Date: 2026-12-11.
- Scope: read-only research for [ADR-070](../adr/ADR-070-inkling2-mini.md). No conversion, model loading, inference, benchmark, training or runtime acceptance was performed.
- hf2q baseline: `85a947f5981ed765d31613bbae78de72ed21e6fb`.
- Evidence distinction: Hub inventory and HTTP range headers establish names, extents and advertised immutable identities, not freshly verified weight payloads or numerical equivalence. Implementation source establishes a reference mechanism, not a tested product capability.

## 1. Immutable source register

All subsequent path/line references use these exact identities. Hub paths are ordinary UTF-8 files unless explicitly identified as safetensors headers.

| ID | Source / immutable identity | License / use |
|---|---|---|
| H | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9), revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` | Apache-2.0 per card; record accompanying acceptable-use notice separately, not as a different weight license |
| T | [Transformers](https://github.com/huggingface/transformers/tree/228fb4590c2bb124b01671631881fe1e2b120884), `228fb4590c2bb124b01671631881fe1e2b120884` | Apache-2.0; developer-only oracle/reference |
| P | [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/3118aeab4c604f6a9bb958e0230b377101ae1357), `3118aeab4c604f6a9bb958e0230b377101ae1357` | MIT; conversion/graph/GGUF mathematical reference, not production dependency |
| V | [mlx-vlm](https://github.com/Blaizzy/mlx-vlm/tree/502f350f3aa86d38e1bf34f2d6cc4884e432f04f), `502f350f3aa86d38e1bf34f2d6cc4884e432f04f` | MIT; Apple-side graph/drafter reference |
| R | [tml-renderers 0.5.1](https://pypi.org/project/tml-renderers/0.5.1/), `tml_renderers-0.5.1-cp311-abi3-macosx_11_0_arm64.whl`, SHA-256 `49c720f9ba5e2d0012b1a8ee75f2c2835c69db99716bcfbea51b6f3d7f93ee3e` | Apache-2.0 (wheel METADATA lines 13–20); public Python interface inspected as ZIP, native extension not loaded |
| D | [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2), `4f9088ea66c21f2b99ed657d1941c306b03e84d2` | Apache-2.0; card names Inkling-2-Mini as base; exact target revision compatibility still requires qualification |
| M | local `/opt/mlx-serve`, HEAD `b0e52437536096902a49df6864194af9d32dd31f` | `git status --short` returned no changes at inspection. Own code MIT; embedded third-party components retain NOTICE/LICENSE terms. Reference only, never linked, invoked or used as a production fallback |
| A | [vLLM NVFP4 activation quantizer](https://github.com/vllm-project/vllm/blob/566b244ac548b61d2f5f26e7867554156fc1873c/vllm/models/inkling2/nvidia/ops/nvfp4.py), `566b244ac548b61d2f5f26e7867554156fc1873c` | Apache-2.0 per file SPDX; independently inspected algorithm authority, not runtime parity proof |
| N | [published mlx-native 0.27.2](https://crates.io/crates/mlx-native/0.27.2) | `MIT AND Apache-2.0`; downloaded crate SHA-256 independently equals Cargo.lock: `1fbdcdfaa713fe5d96d74bb58762a012c461843c2ec94dac75b95d0c0eb904c4` |

M citations below mean file/line at that clean commit, not an assumed public origin URL. B1 must retain the source snapshot/content hashes and actual comparator executable/artifact identity before a comparison. This audit did not execute M. R's wheel exposes interfaces, not the compiled renderer implementation; token/parser equivalence remains an explicit oracle task rather than a claim of source-level implementation audit.

### Official artifact inventory

H's Hub API with `blobs=true` reports:

| Member | Bytes | Advertised LFS SHA-256 |
|---|---:|---|
| `model-00001-of-00001.safetensors` | 19,526,019,168 | `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` |
| `mtp.safetensors` | 635,801,416 | `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2` |
| `tiktoken/tokenizer.model` | 3,386,494 | `f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8` |

Also inspected: H `config.json`, `hf_quant_config.json`, `model.safetensors.index.json`, `tokenizer_config.json`, `special_tokens_map.json`, `processor_config.json`, `generation_config.json`, `chat_template.jinja`, `README.md`. The index maps 1,244 main tensors to the single main shard and declares 19,525,870,752 tensor bytes; it does not catalog the separate MTP file. Conversion must explicitly discover and bind MTP and vision, not conclude that an index-only traversal has the whole product.

HTTP `Range: bytes=0-7` and `bytes=8-(header_length+7)` returned HTTP 206 and exact Content-Range for both safetensors files. Main header length 148,408; SHA-256 of JSON bytes `4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2`. MTP header length 5,664; SHA-256 `753b21c80ea24bce28d63e40a64e49fc27b4a9c59b855837b99e563868dc4bc1`. No weight payload was requested. Main header counts: BF16 994, F32 154, U8 48, F8_E4M3 48. These counts include scale companions, not 1,244 ordinary dense matrices.

## 2. Architecture: weights, visits and cache are different axes

H [config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/config.json#L9-L80) and card describe 26.4B stored parameters, 3.4B active, about 5.4B effective active with repeated computation. There are 24 physical layers; `[6,18)` executes three times, giving `6 + 12*3 + 6 = 48` logical visits. Width 2304; 24 query heads, 8 KV heads, dimension 128; 128 experts with top-8, intermediate 1152, no shared experts. The fixed loop rank is 64, depth-attention block size six. This is not a Qwen/Gemma/DeepSeek residual graph under another architecture label.

T [modeling_inkling2_loop.py:1460–1553](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1460-L1553) and P [inkling2-loop.cpp:3–123](https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/src/models/inkling2-loop.cpp#L3-L123) independently distinguish:

- Shared physical weights; independent KV and four short-convolution state windows for every visit. Sharing weight residency is good; aliasing a loop pass's cache is wrong.
- Extra cache slots appended after the original 24: first-pass/coda slots 0–23, second-core slots 24–35, third-core slots 36–47. Logical execution order is slots `0..17,24..35,36..47,18..23`. A monotonic logical visit index is not the reference cache-slot index.
- Later passes restart from the pre-loop hidden/depth-block state and receive learned messages from the previous pass's later blocks and output. They do not simply apply the same layer repeatedly to its last output. Depth attention combines normed stored blocks and live partial streams, with separate learned queries and q/k/v/MLP message gates.
- T [block/message residuals:147–176,927–953](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L147-L176) and M `layers.zig:276–310` are mathematical references for the depth/message rules. Full route parity must include these rounding points, not just attention.

Physical global layers are `[5,11,17,23]`; expansion yields eight global and forty local visits, with global logical visits `[5,11,17,23,29,35,41,47]` (zero based). Local attention window 1024. T [sliding/full attention:653–827](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L653-L827) shows no text RoPE: clipped q/k, unweighted value RMS, hidden-conditioned relative-position bias with reach 1024, a sink and sigmoid output gate. Global queries and relative states receive position log scaling after floor 8192, alpha 0.1. Local K/V convolutions are static; global K/V have dynamic head-conditioned coefficients; attention/MLP outputs also have causal convolutions of kernel size four. State snapshots require all of them.

A BF16 full global KV lower bound is `8 visits * 8 KV heads * 128 dims * 2(K,V) * 2 bytes = 32,768 bytes/token/slot`, approximately 32 GiB at 1,048,576 tokens before local rings, draft full-attention KV, checkpoints, scratch or weights. This is an arithmetic estimate, not a memory measurement. Four 1M slots cannot be promised by a 32 GB card recommendation. Context, slots and optional route commitments need checked host admission and exact qualification. Truncating the eight global histories to local windows changes the model.

### Routing and precision

T [router:1251–1271](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1251-L1271): F32 logits, sigmoid scores; correction bias affects selected indices, not final score weights; unbiased selected scores normalized with epsilon and multiplied by route scale eight. T `:859–910` uses soft-capped gate/up factors but sigmoid of the **raw** gate, with F32 expert accumulation. W13 source rows alternate gate/up; naive half-splitting is wrong (P `conversion/inkling2.py:80–85`). `torch.topk` does not define an exact tie ordering; ADR070 therefore freezes lower-index tie breaking in the diagnostic oracle and owned routes before candidates. Head trims the padded vocabulary 201024 to 200058 before softcap 30; the unembed's F32 forward output declaration must survive conversion.

## 3. NVFP4 is not MXFP4; storage preservation is not runtime numerics

H [hf_quant_config.json:1088–1184](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/hf_quant_config.json#L1088-L1184) assigns 40 expert matrices in layers 0–19 to NVFP4 and eight in layers 20–23 to MXFP8. Other groups: 74 F32 tensors, 993 BF16, and one BF16 unembed with F32 forward output. Companions increase header counts beyond the group membership counts.

| Format | Encoded values and scales | Header example / invariant |
|---|---|---|
| NVFP4 | Low-even/high-odd E2M1 nibbles in U8; E4M3FN scale per 16; F32 per-expert `*_amax[128]` and scalar `*_outer_scale_denominator[1]` | Layer 0 W13 `[128,2304,1152]` packed, scales `[128,2304,144]`; W2 `[128,2304,576]`, scales `[128,2304,72]`; logical widths double packed widths |
| MXFP8 | E4M3FN values, UE8M0 scales per 32 along row | Layer 20 W13 `[128,2304,2304]`, scales `[128,2304,72]`; W2 `[128,2304,1152]`, scales `[128,2304,36]` |
| MXFP4 | E2M1 with E8M0 block scale per 32 | Existing DeepSeek source codec; **not** the NVFP4 format above |

Important contradiction: quant JSON declares MXFP8 `weight_block_shape: [32,32]`, but header shapes prove stored scales repeat every **one row × 32 columns**, not across 32 rows. P [conversion/inkling2.py:140–218](https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/conversion/inkling2.py#L140-L218) explicitly detects and logs this discrepancy. The exact-revision adapter must validate the observed geometry, record this exception and reject any third geometry, not silently normalize arbitrary conflicting declarations.

P [decoder/repacker:33–85](https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/conversion/inkling2.py#L33-L85) distinguishes decoded weight values from output-kernel scaling. Its direct NVFP4 storage is GGML wire type 40, block 64 values / 36 bytes (four E4M3 scales plus 32 packed bytes), with the required nibble permutation and companion per-expert multiplier. See P [constants.py:7654,7907](https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/gguf-py/gguf/constants.py#L7654). P's converter warns it skips vision and MTP (`conversion/inkling2.py:126–127`): copying that product boundary would fail ADR070.

Two independently specified obligations:

1. **Source-value preserving conversion:** retain every dense BF16/F32 value, FP4/FP8 code, scale and exact companion semantics; reconstruct finite decoded source values with an independent oracle, without an F16 intermediate, head requantization, scale loss or prequantized-hosted substitution. A preserved code stream alone is insufficient if row order, companion scaling or dtype changes. F32 expansion, where needed for a portable destination, must carry the declared source-decoding contract and bounded streaming RSS.
2. **Source-numeric execution:** JSON explicitly requires per-token NVFP4 activation quantization (16, nearest, E4M3 scale, `fouroversix_mae`) and MXFP8 activation quantization (32, nearest, UE8M0). Preserve reference BF16/F32 rounding, router decisions, softcaps and accumulation. A weight-only matmul with the same codes is not automatically this mode. Pin the quantization selection/oracle implementation and freeze exact results before a Metal candidate; any distinct Apple served mode must be named, independently quality-qualified and fingerprinted.

M `plugin.zig:2014–2031` computes an MLX-adapted multiplier as `amax * (2688 / denominator)`, then `* (1/2688)`, whereas P's F32 source decoder uses `amax / denominator`. M `AGENTS.md:27–33` warns this changes a last bit; V [nvfp4.py:38–70,90–116](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/quantization/nvfp4.py#L38-L116) has its own output scaling/fusion. These are **not** algebraic license to erase rounding. B2/B3 must record source-decoded values and actual served-mode arithmetic separately and localize disagreement. A supplies an explicit `fouroversix_mae` implementation; it is not proof of Apple parity or every source rounding boundary.

### Activation selector authority

A's pinned `nvfp4.py` defines per-row `amax`, `encoder_scale=min(div_rn(1536,amax),F32_MAX)`, `decoder_scale=div_rn(1,encoder_scale)`, and `outer_scale=amax*(1/1536)`. Each16-value block tries scales `min(blockmax*(encoder_scale/6),448)` and `min(blockmax*(encoder_scale*.25),448)`, rounds each to E4M3, and uses saturated finite E2M1 nearest-even with sign-preserving zero. Candidate reconstruction is `(rounded*block_scale)*outer_scale`; absolute errors sum in a fixed pairwise tree. Choose4 only when `error4 < error6`; ties select6. Reciprocal rounding, multiplication order, F32 clamping and `enable_fp_fusion=False` are observable numeric contracts, not algebraic simplifications. B2 independently freezes zero, signed-zero, threshold/tie and scale-reduction fixtures and the BF16 input boundary before N2 implements Metal. No GPU kernel or model was executed in this audit.

The [renderer changelog](https://tinker-docs.thinkingmachines.ai/changelog/renderers/index.md) identifies0.5.1 and0.5.0 API changes: constructor effort replaces the removed effort-render method, and Inkling audio is explicitly refused. These mutable docs support the versioned wheel register, not override its `.99/1` discrepancy; exact0.5.1 rendering goldens remain B2's obligation.

## 4. Vision and language sequence placement

H config: 23-layer width-1024 vision tower, 16 heads, native patch 20, merge 2, temporal patch 2, learned position grid 32, projector hidden 4096, output 2304. This is not Qwen's temporal/spatial position contract despite shared nouns.

T [image_processing_inkling2.py:34–98](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/inkling2/image_processing_inkling2.py#L34-L98): retain native size, ceil to 40×40 merge blocks; alpha composite with an 8px checkerboard (204/153), integer rounding; pad with `-1` on the 0–255 input scale **before** rescale/normalize (not blindly `-1` after normalization); raster order, RGB mean/std .5, rescale 1/255; `[1,rows,columns]` image grid. Do not silently resize all images to 40×40. Large image decode/token costs require bounded request admission.

T [modeling_inkling2.py:1667–1704](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/inkling2/modeling_inkling2.py#L1667-L1704): class token per image, patch positions 1-indexed, class at `(0,0)`, 2D rotary and learned positional embedding, four-patch merge into each text soft token, per-image isolation. T [processing_inkling2.py:36–37](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/inkling2/processing_inkling2.py#L36-L37) expands `<|unused_200054|>` once per merged block. Text positions advance by actual soft-token count and continue the text relative-position/log-scaling rules. P [tools/mtmd/models/inkling2v.cpp](https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/tools/mtmd/models/inkling2v.cpp) and V [vision.py](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/inkling2/vision.py) are independent implementations to reconcile, not substitute authorities. M `AGENTS.md:207` explicitly says its image path has not been verified against mlx-lm's tower; an M image result cannot by itself be the vision oracle.

## 5. Tokenization, thinking and tools

H `tokenizer_config.json` declares `PreTrainedTokenizerFast`, context1048576, no automatic BOS, EOS200006 and PAD199999; the separate `chat_template.jinja` is authoritative even though `chat_template` is absent in the tokenizer config. Roles200000–200003, text200004, image200005, thinking200008, end-message200010, XML200024, tool-JSON200049 and tool-text200057 are distinct atomic controls; image expansion200054 and draft mask200056 are separate unused-token spellings with active model meanings. Ordinary text must not gain control semantics merely by spelling any of these. `special_tokens_map.json` and the full added-token decoder differ in which reserved spellings they enumerate, so effective semantics must be compared, not only raw file hashes. H `generation_config.json` defaults to sampling, temperature1.0, EOS200006 and PAD199999; greedy is a diagnostic control, not an accidental replacement production sampling policy.

H [chat_template.jinja:1–38,73–137](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/chat_template.jinja#L1-L38) defines role/content control tokens, compact sorted tool declarations, distinct thinking messages, named assistant invocations with `<|content_invoke_tool_json|>` and payload `{"name":...,"args":...}`, `<|end_message|>` boundaries, and `<|content_model_end_sampling|>` assistant termination (EOS 200006). Tool arguments must be parsed objects at rendering time, not OpenAI's JSON string passed through. Assistant tool identity and tool-result names require real call-ID mapping, not global last-tool guessing.

Template effort mapping: `none=0`, `minimal=.1`, `low=.2`, `medium=.7`, `high=.9`, `xhigh=max=.99`, absent `.9`; template numeric range `[0,.99]`. R's `tml_renderers/renderers.pyi:364–394` exposes `Inkling2(effort)` with `[0,1]`, `render_for_completion`, `bridge_to_next_turn`, `render_for_sft`, parser and stop IDs. **This is an observed boundary mismatch, not permission to guess.** B2 freezes rendered token sequences and parser behavior from the exact renderer, reconciles `.99/1`, no-effort/default behavior and continuation bridge. hf2q's public adapter uses the frozen `[0,.99]` template range unless the reviewed B2 record establishes a versioned correction; the 1.0 boundary must never silently produce a different prompt. H card says minimum effort does not fully disable internal reasoning. Budget enforcement and public off control are explicit API policy, not a claim that the trained model performs no internal computation.

R `tokenizers.pyi:14–22` separates `encode_ordinary` and `encode_special`. Rust must build trusted control spans explicitly and encode user/tool string content as ordinary text, including strings spelling any control token. Executing embedded Jinja or special-token enabling over arbitrary text would cross a trust boundary. Required fixtures include literal role/tool/image/EOS spellings, JSON escaping, invalid calls, chunk-split UTF-8/control tokens, multiple tool calls and turn bridges. A valid JSON envelope with the wrong tool or argument is a failure.

## 6. Bundled MTP: separate catalog, not a generic next-token head

The range-read MTP header has **54 BF16 tensors**, not part of the 1,244 main entries. Complete catalog by repeated pattern:

| Names | Count | Shapes |
|---|---:|---|
| `fuse_weight` | 1 | `[4,4]` |
| `layers.{0,1,2}.{dflare_norm,input_layernorm,post_attention_layernorm}.weight` | 9 | `[2304]` |
| `layers.{0,1,2}.mlp.{gate_proj,up_proj}.weight` | 6 | `[9216,2304]` |
| `layers.{0,1,2}.mlp.down_proj.weight` | 3 | `[2304,9216]` |
| `layers.{0,1,2}.self_attn.{q_norm,k_norm,k_norm_ctx}.weight` | 9 | `[128]` |
| `layers.{0,1,2}.self_attn.q_proj.weight` | 3 | `[3072,2304]` |
| `layers.{0,1,2}.self_attn.{k_proj,v_proj,k_proj_ctx,v_proj_ctx}.weight` | 12 | `[1024,2304]` |
| `layers.{0,1,2}.self_attn.o_proj.weight` | 3 | `[2304,3072]` |
| `markov_head.dflare_norm.weight`, `markov_head.hidden_out.bias`, `mask_embed`, `norm.weight` | 4 | `[2304]` each |
| `markov_head.hidden_out.weight` | 1 | `[2304,256]` |
| `markov_head.markov_w1.weight` | 1 | `[201024,256]` |
| `markov_head.rnn_proj.bias` | 1 | `[768]` |
| `markov_head.rnn_proj.weight` | 1 | `[768,5120]` |

H config: three layers, block eight = anchor plus seven proposals; Markov rank 256, `rnn_hidden`; target taps `[5,23,41,48]`; draft local layers `[0,2]`, so **layer 1 is global** and must retain full committed context beyond 1024. Draft has RoPE theta 1e6, unlike the target. Taps are logical visit-input states and terminal normalized state, not physical weight indices or raw reference cache slots (P `inkling2-loop.cpp:84–119`; M `config.zig:58–92`). V [dspark/config.py:19–69](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/speculative/drafters/inkling2_dspark/config.py#L19-L69), [dspark.py:132–259](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/speculative/drafters/inkling2_dspark/dspark.py#L132-L259) and [split.py:9–29](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/speculative/drafters/inkling2_dspark/split.py#L9-L29) establish the distinct artifact and recurrence/folding path. The Markov head depends on target embedding/head and unpadded vocabulary; it cannot be qualified from standalone tensor loading.

## 7. External speculation and local served comparator

D exists; an assertion that no Inkling DFlash2 checkpoint exists would be false. Its model is 989,975,616 bytes, advertised SHA-256 `217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee`. [Config](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/blob/4f9088ea66c21f2b99ed657d1941c306b03e84d2/config.json#L1-L68): five sliding 2048 draft layers; hidden2304, query32/KV8, dim128, intermediate6912, block8, convolution2/group16, selector16/rank256, taps `[5,23,41,48]`, mask200056, softcap30 **after correction**. `model_type=qwen3` in the draft config is implementation ancestry, not license to run the target as Qwen. Exact effective tokenizer, head, captures, target revision, scaling and selector arithmetic remain compatibility checks.

The [D2a resolution](#11-d2a-external-draft-compatibility) below supersedes this open compatibility question for the pinned set. It distinguishes a published inference recipe from the missing training/export authority.

D's [card](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/blob/4f9088ea66c21f2b99ed657d1941c306b03e84d2/README.md#L48-L126) reports H200 acceptance and throughput, including MTP and DFlash2. These numbers motivate ablations only, not Apple speed/quality proof. M `AGENTS.md:96–162` and `plugin.zig:845–1210` describe bundled and DFlash2 batched verification, per-slot rings, retained commits, sampled blocks and target grouping. Existing tree speculation is a candidate with its own distribution/grammar/state proof; not silently imported as a default. Prompt lookup and ordinary external autoregressive drafts must retain the common verifier/transaction contract where applicable; availability requires a genuine bound source, never fabricated weights.

M useful optimization evidence to inspect, **not adopted acceptance**:

- grouped expert reuse and shape/host-specific kernels (`AGENTS.md:43–89`), no assumption that one width's arithmetic equals another;
- packed biased attention against quantized KV in place (`layers.zig:481–558`), avoiding whole-history dequantization;
- source/global multiplier order (`plugin.zig:2014–2031`), precise exp/tanh (`AGENTS.md:78–79`), no F16 raw NVFP4 gather (`:194–195`);
- all 48 per-visit KV/conv entries, local ring retention bounds and full/global drafter layer (`config.zig:58–92`, `AGENTS.md:123–148`);
- combined batched target/drafter round and atomic path retention, including reordered lanes (`AGENTS.md:155–162`).

M's optional LoopCD changes target mathematics (contrastive hidden/logits), not an exact speed optimization. Keep source-default three-pass execution as control; any proposal must be separately named, quality-frozen and judged, never used to hide a slower exact graph. A comparator lock must record all such effective settings, head/draft quantization, cache precision, numerical mode, command-buffer settings, host routing and tree/chain policy. Do not turn its dynamic width timing into hf2q's unqualified default policy.

## 8. hf2q / published native reuse versus missing closure

At the audited hf2q base there is no Inkling entry in `src/arch`, source config path or native model graph; the runtime architecture contract does not admit `inkling2_loop`. Registration must be exact and independently gated per operation. Reuse registry/catalog, streaming source reader/writer, verified Hub resolution, receipt identity and bound projector patterns, not another family's tensor contract.

Existing `src/convert/source_dtype/mxfp4.rs:1–12,102–132` provides E2M1/nibble helpers for **DeepSeek's** format; `fp8.rs:126–184` provides E4M3 decoding. They do not supply Inkling's E4M3 NVFP4 block scales plus dual outer scaling or all source activation numerics. `source_reader.rs:891–941` contains FP8/MXFP4 paths, not an Inkling per-parameter-group decoder. `orchestrator.rs:194–259` already has a V4.1 bypass of the legacy F16 intermediate: extend the right source contract rather than copy the bypass or accidentally use the legacy route.

N `src/gguf/mod.rs:96,429,1379`, `header.rs:189–251` and `microscaling.rs:15–85,149–190` provide MXFP4, extent-disambiguated MXFP8 versus unscaled type43, CPU decode, shard/layout mechanisms. There is **no NVFP4 type40 contract** in this published crate. Existing type43 handling must be generalized/used with explicit Inkling encoding identity, not mislabel NVFP4 as type39 or assume DeepSeek markers automatically identify Inkling tensors. Generic matmul, grouped MoE, normalization, producer-precision/layout and cache primitives are building blocks; N does not establish Inkling relative-bias/sink, depth/message attention, dynamic four-conv, source activation quantizer, graph or vision correctness.

hf2q retains ownership of conversion/quant policy, exact family graph/cache, serving adapters, sampler/grammar, GLP/graft orchestration, admission and receipts. N owns new Metal/type/CPU primitives and their direct parity tests. Any needed extension closes only at a published native version, verified registry bytes and exact downstream Cargo.toml/Cargo.lock pin from a clean registry build; a local native checkout or this source audit is not closure.

## 9. GLP, GCD and KV grafts: required integration, not exclusions

Read with [ADR-053](../adr/ADR-053-glp-gcd-serving.md), [ADR-054](../adr/ADR-054-glp-runtime-calibration.md), [ADR-059](../adr/ADR-059-kv-grafts.md). Their existing supported-family lists do not imply Inkling support. Operator scope requires owned support and family-specific producer/consumer proofs, not permanent startup refusals presented as completion.

- GLP add/project math must address the actual post-visit stream or FFN writer. There is no ordinary additive-residual fold whose name alone defines Inkling's post-layer hook. Physical layer versus `(pass,physical,logical visit)` mapping must be versioned, captured and applied identically on serial, prefill, mixed and verify routes. Direction files cannot be silently broadcast across repeated visits; an explicit declared physical-sharing policy is distinct from a 48-visit bank. Zero-dose and unbound routes preserve baseline; actual calibration/canary/held-out quality are separate from mechanical nonzero movement. No compatible published Inkling vector was established by this audit.
- GCD applies to target post-logits decisions and native tool syntax, including thinking limits, top-p/temperature and exact speculation. Grammar-state overlap may run while target GPU work executes but only commit the accepted prefix; incomplete/invalid tool output cannot be published. Existing family-neutral grammar interfaces are reusable, not already-qualified Inkling integration.
- A KV graft is a real checkpoint-bound producer artifact, not target weight modification and not a borrowed Qwen bank. Its site schema must distinguish global/local visit, relative-bias distance and sink normalization, fixed fabricated positions versus live text/image positions, clipping/value norm, local expiration and convolution state policy. Cache image keys include bank digest, producer mode, sites, loop mapping, GLP and draft identities. Training/export or donor-capture provenance and quality limits must be established separately from consumer splice correctness; no invented compatible bank or generic RoPE position shift.
- Cached restore, persistence, four-agent verification, mixed prefill, tools, cancellation and replay must exercise the same interventions. Empty/zero controls, mismatched pin/site/visit rejection, exact unbinding recovery and peer isolation are indispensable; a compatible but losing optional optimization may be left unselected only after measured verdict, not used to waive these functional paths.

## 10. Remaining bounded decisions for execution

ADR070 assigns these decisions to explicit tasks before their consumers: B2 source activation quantizer oracle and renderer discrepancies; B3 frozen numeric/quality/performance bounds and host/1M envelope; N1 exact portable storage/companion convention and interoperability declaration; C3 lower-bit quant profiles and imatrix/capture precision; I1 GLP visit/hook schema; I3 graft site/position/conv producer schema; D2a/D2b alternative compatibility and adapter disposition; Q3 best qualified default matrix. None grants permission to lower quality bars after a candidate, reduce loop passes, ignore global state, fabricate companion artifacts, skip support obligations or call document approval runtime acceptance.

## 11. D2a external draft compatibility

**Decision: D is inconclusive-unadmitted. No external adapter selected.** The [machine record](../../scripts/fixtures/adr070-draft-authority.json) names every examined revision and its disposition. The [replay](../../scripts/adr070_draft_authority.py) binds it to [B1](adr070-hub-lock.json), [H's measured receipt](adr070-target-payload-receipt.json), the [code lock](adr069-070-reference-sources.json), [B2](adr070-oracle-decisions.md) and the [B3 control](../../scripts/fixtures/adr070-gates.json). This is a terminal research result for those pins, not evidence against the usefulness of speculation, a runtime denylist or a qualification result.

### What the publisher establishes

* D is the Apache-2.0 [public mirror](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/commit/4f9088ea66c21f2b99ed657d1941c306b03e84d2). Its commit title cites `incoai-internal/Inkling-2-Mini-DFlash2@6ed24812d1fb`, not a complete training/export identity. Its only predecessor contains `.gitattributes`. The public inventory is attributes, card, figure, config, checkpoint and SGLang patch. The [card](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/blob/4f9088ea66c21f2b99ed657d1941c306b03e84d2/README.md#L35) gives a mutable image tag and model names, not image digest, exact teacher/tokenizer revisions, trainer, export run or paired tensors. H200 acceptance and throughput neither select a capture transform nor predict Apple performance.
* [D config](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/blob/4f9088ea66c21f2b99ed657d1941c306b03e84d2/config.json) plus its B1 header: five noncausal sliding-2048 layers, 32/8 heads ×128, width 2304, FFN 6912, RoPE 10000, dynamic convolution 2/group 16 around attention and MLP, block 8 (anchor plus seven), mask 200056, top 16/rank 256. All 81 tensors are BF16; `[2304,9216]` fusion, `[256,2304]` selector projection, distinct predecessor and successor `[201024,256]` tables. No separate tokenizer, embedding or vocabulary head. Storage size, tap count and `model_type=qwen3` do not identify a teacher.
* The intended consumer is [H](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9), not an unspecified upstream alias. H's original checkpoint `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` binds distinct BF16 embedding and unembedding `[201024,2304]` and embedding norm; the record pins each header span, both tokenizer representations, configuration, specials and chat template. H calls for F32 target output, 200058 valid IDs. The [patch](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/blob/4f9088ea66c21f2b99ed657d1941c306b03e84d2/sglang_inkling_dflash2.py#L39) delegates D to DSpark captures and obtains the real vocabulary from the target (TP1); [S config](https://github.com/sgl-project/sglang/blob/1bbbc0f215a90eea26a6b3be968c0d20516f8457/python/sglang/srt/configs/inkling.py#L128-L140) explains the padded/unpadded naming. These are **required consumer identities**, not proof D was trained with those bytes.

### Capture discriminator

The patch's alias plus [S loop](https://github.com/sgl-project/sglang/blob/1bbbc0f215a90eea26a6b3be968c0d20516f8457/python/sglang/srt/models/inkling2.py#L560-L598), [packer](https://github.com/sgl-project/sglang/blob/1bbbc0f215a90eea26a6b3be968c0d20516f8457/python/sglang/srt/layers/aux_hidden_states.py#L30-L90) and P `inkling2-loop.cpp:84–122` support this **inference hypothesis**. S is a separately pinned public source, not identified as the image's build. Logical and physical indices are zero-based; core passes one-based. Slots below are P/B2 coordinates, not layer numbers to pass to a capture API.

| Logical input | Physical | Core pass | Slot | Feature before concatenation |
|---|---:|---:|---:|---|
| 5 | 5 | prelude | 5 | Live partial after visit 4 |
| 23 | 11 | 2 | 29 | Live partial after visit 22, not visit 10's output |
| 41 | 17 | 3 | 47 | Live partial after visit 40, not visit 28's output |
| 48 | — | terminal | — | Final depth output **then** learned RMS norm; no 49th visit |

For the first three, read `state.partial` **before** the current visit's depth query, previous-pass message gates, input norms or writers. Do not sum completed blocks or substitute one of the three global query/key/value mixes. Each new pass restarts from the saved prelude; earlier-pass messages have already affected earlier visits of the current pass. For 48, combine the retained incoming blocks at logical 0, 30, 36, 42 and visit 47's outgoing partial with the final depth query, then normalize (T `modeling_inkling2_loop.py:937–952,1469–1554`; [S terminal](https://github.com/sgl-project/sglang/blob/1bbbc0f215a90eea26a6b3be968c0d20516f8457/python/sglang/srt/models/inkling2.py#L501-L529)). Cast each feature to head weight dtype (BF16 here), pack in tap order per token `[tokens,9216]`, project then normalize. No GLP/graft or shortened loop assumed.

The [CPU discriminator](../../scripts/adr070_oracle/external.py) reconstructs that interpretation from all five B2 synthetic positions (IDs `1,7,2,11,3`, width 32), independently of the saved DSpark capture array, and compares bitwise. The tape retains same-width counterexamples: post-visit, every global depth read and normalized input, prior pass, raw final partial and pre-norm final depth. At position 4 visit 23, live channel 0 is `0.9375`, depth query 0 is `-0.30171415`. This distinguishes interpretations; it cannot recover an undisclosed trainer.

### Real-row reference, not end-to-end D outputs

The five original HTTP 206 ranges total 1,433,600 bytes. The record contains inclusive byte coordinates, total file lengths and SHA-256 per range. Replay rederives them from the B1-verified headers. D's whole-file SHA is a publisher LFS identity, **not** a local payload verification. No downloaded code executes and no full checkpoint is loaded.

* Four D fusion rows ×9216 over B2's four real-width synthetic context vectors give first channel `-7.689145`; interchanging middle vectors gives `-15.111907`. These vectors exercise the interface, not a real target trace.
* Use seven normalized width-2304 rows from B2's real-shape single-layer control, anchor 4, the first 32 H unembedding rows, D's full rank projection and the corresponding two 32-row codebook tiles. No invented D weights. Rank raw dot products, lower ID first on ties. For each of the 16 candidates `c` and predecessor `p` (anchor first, then previous candidates), compute `30*tanh((raw[c] + dot(pred[p] * project(h), succ[c])) / 30)`. This follows [S's lattice](https://github.com/sgl-project/sglang/blob/1bbbc0f215a90eea26a6b3be968c0d20516f8457/python/sglang/srt/models/dflash.py#L1652-L1673) **with D's patch** lines 93–131, also M `dflash2.zig:607–647`. Unpatched S and [generic Z](https://github.com/z-lab/dflash/blob/1a3834c3bcadca24a3b996ef102ec8dd957514a0/dflash/model.py#L591-L601) do not establish this ordering for Inkling.
* F32 operations on widened BF16 operands; save logits, top IDs, projection, edges, both cap orders, unit-temperature conditional probabilities along the greedy walk and selected IDs. The tile produces `29,13,3,2,28,1,15`, also by independent per-row NumPy F64 greedy walk. Reversing codebooks gives `29,11,1,31,7,1,9`; applying cap before correction changes scores by up to `0.11136627`. B2's separate bundled control gives `9,21,43,58,38,37,8`. These are diagnostic controls, **not** full-vocabulary predictions, D backbone outputs, measured acceptance, or authenticated training arithmetic.

### Finite compatibility and applicability matrix

At HTTP Date `2026-12-14T04:46:41Z`, the [preserved pages](../../scripts/fixtures/adr070-draft-discovery.json) cover Hub `search` terms `inkling-2-mini-dflash` (34), `inkling-2-mini-draft` (11), `inkling-2-mini-eagle` (0), `inkling-2-mini-mtp` (59), `inkling-dflash` (36) and `inkling2-dflash` (30). Limit 100, `expand=sha`, no next links. Replay uses these snapshots, not a fresh moving search. Each of 104 unique publications has a pinned normalized full file inventory digest (including Git/LFS identities), license/base declarations and verdict. Root cards/configs where present were checked as text/data; no claim about every Hub spelling or the contents of unexamined payloads. Absence of a license tag is not a legal determination.

| Scope | Verdict and reason |
|---|---|
| D and four other publications containing its advertised checkpoint | **Inconclusive-unadmitted**. A mirror or repack cannot supply the missing training run. |
| Red Hat Speculators BF16 and FP8 | **Inconclusive-unadmitted**. Different five taps `0,41,42,47,48`, mask 200058, three layers. The [training card](https://huggingface.co/RedHatAI/Inkling-2-Mini-speculator.dflash2/blob/c7850bd1d133a5cf04af153df9c631ced4a838ee/README.md#L26-L61) names H `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (only README identity differs from H in the normalized inventory) and Speculators `9a74c673c42b8c255336bf0df4353c71b5b9bb6a` **with Inkling patches**. No complete patched extraction identity and paired goldens established. Not D evidence. |
| Two cambash23 variants; 23 other unbound DFlash editions | **Inconclusive-unadmitted**. Global layers 1/3 or block 16 change the contract. The [WiSE recipe](https://github.com/shanedertrain/photon-forge/blob/989f976caf98ba31cf3e5114449c97b0fc9dd381/recipes/dflash2_wise_ft/README.md#L13-L29) names four taps, not an exact paired extractor/export. Converted editions do not establish target feature identity. |
| Two modified MTPs, four Loom packages, 60 target packages, one exit/dictionary kit | **Inconclusive-unadmitted** as independent trained proposals. Neither packaged targets, self-distillation/shortlists nor exit heuristics supply an authenticated replacement for D1 or an exact-H capture/output pair. |
| Three minseo25 variable-depth drafts | **Incompatible** with this fixed target contract: trained on `thinkingmachines/TML-d24-varloop-research`, five different taps `2,31,36,41,46`, not H's fixed loop. |
| modal-labs and inference-optimization Inkling (not Mini) | **Incompatible**: width 6144 and tap IDs beyond 48. |
| Prompt lookup/context copy | **Applicable, unqualified**. Copy only exact eligible token IDs from this request's committed context. D2b still owes a proposal consumer and ordinary target verification; a negative D verdict grants no exemption. |
| Autoregressive proposal | **Inconclusive-unadmitted**. No independently bound small proposer with proven token mapping established here. Require exact tokenizer correspondence, independent cache/RNG and verification. Bundled DSpark remains D1. |
| Tree | **Conditional, unqualified**. A search/verification policy, not another checkpoint. Isolate branch state, grammar, stops, KV/conv and captures; only the canonical committed path survives. D3 owes greedy equality and sampled target-law proof, including rejection, bonus and rollback. |

To change any negative disposition, independently bind the exact training target, tokenizer/head, arithmetic, extraction and export revisions to the released payload. Replay paired raw captures for prefill, continuation, verification and restore, plus projection, draft layers, selector and full proposals. No such pair was established for this set. No runtime, discovery, conversion, registry, default or speed claim follows.

### Reproduction

Use the [B2 CPU environment](adr070-oracle-decisions.md#reproduction-and-limits). `--fetch` creates a new external directory; `--raw` needs no network. The NPZ carries full diagnostic arrays, not just witnesses. `--compare` reports the first mismatching path/index. The [negative tests](../../scripts/test_adr070_draft_authority.py) include revision, tokenizer, equal-shaped head, order, pass, depth, terminal, selector, authority substitution and omitted-publication failures.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
E=$(mktemp -d)
python3 -B scripts/adr070_draft_authority.py --fetch \"$E/raw\" --dump \"$E/replay.npz\"
python3 -B scripts/adr070_draft_authority.py --raw \"$E/raw\" --compare \"$E/replay.npz\"
D2A_RAW=\"$E/raw\" python3 -B -m unittest discover -s scripts -p test_adr070_draft_authority.py -v
```
