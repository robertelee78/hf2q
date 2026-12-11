# Qwen4-35B-A3B graph/cache/vision audit

Read-only source/metadata audit. No weights fetched, model loads, builds, tests, benchmarks, ADR edits, or tracker writes. Source observations below are not numerical parity, hardware qualification, or throughput evidence. Recommendations and new feature contracts are explicitly design inferences.

## Immutable source key

All line numbers below refer to these exact revisions, not branch HEAD:

- **C** [official config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json).
- **I** [official tensor index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json).
- **T** [generated modeling_qwen4_moe.py](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py).
- **TM** [modular_qwen4_moe.py](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modular_qwen4_moe.py).
- **TE** [modular_qwen4_exp.py](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_exp/modular_qwen4_exp.py).
- **TC** [configuration_qwen4_exp.py](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_exp/configuration_qwen4_exp.py).
- **K** [transformers/cache_utils.py](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/cache_utils.py).
- **L** [llama.cpp qwen4exp.cpp](https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/src/models/qwen4exp.cpp).
- **M** [mlx-vlm qwen4_exp/language.py](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen4_exp/language.py).
- **MC** [mlx-vlm qwen4_exp/config.py](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen4_exp/config.py).
- **MS** [mlx-vlm qwen4_exp/qwen4_exp.py](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen4_exp/qwen4_exp.py).
- **MK** [mlx-vlm qwen4_exp/qsa_kernel.py](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen4_exp/qsa_kernel.py).
- **MA** [mlx-vlm models/cache.py](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/cache.py).
- **MX** [mlx-vlm speculative/cache_state.py](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/speculative/cache_state.py).
- **MT** [mlx-vlm native MTP runtime](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/speculative/drafters/qwen4_exp_mtp/qwen4_exp_mtp.py).
- **P** [official processing_qwen4.py](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/processing_qwen4.py).
- **PI** [official image preprocessing metadata](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/preprocessor_config.json), **PV** [video metadata](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/video_preprocessor_config.json).
- **TI** [transformers image processor](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py), **TV** [video processor](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py), **VP** [vision position utilities](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/vision_utils.py).

Local hf2q snapshot HEAD observed as **85a947f5981ed765d31613bbae78de72ed21e6fb**, remote `https://github.com/robertelee78/hf2q.git`; references below use its [immutable tree](https://github.com/robertelee78/hf2q/tree/85a947f5981ed765d31613bbae78de72ed21e6fb). Native dependency is published `mlx-native = 0.27.2` (Cargo.toml:222), and rust-analyzer resolved its installed source. Local `/opt/mlx-serve` observed clean at **b0e52437536096902a49df6864194af9d32dd31f**, remote `https://github.com/ddalcu/mlx-serve.git`; use that revision, not its comments' historical family names.

## 1. Family identity and exact geometry

**Observed:** official architecture is `Qwen4MoeForConditionalGeneration`, outer type `qwen4_moe`, text `qwen4_moe_text`, vision `qwen4_moe_vision`, not a Qwen3.5/3.8 architecture alias (C:1–8,77,128–145). TM imports the Qwen4-Exp classes; TE imports reusable Qwen3.5 DeltaNet/RoPE helpers, Qwen3-Next MoE helpers, Mamba convolution, GLM5-Next compression grouping (TE:38–71,303–342). This is source reuse, not permission to route the whole model through hf2q's qwen35 family.

| Component | Official geometry/behavior |
|---|---|
| Decoder | 40 layers; pattern three linear layers then QSA at zero-based 3,7,11,15,19,23,27,31,35,39; hidden 2048; four residual streams = 8192 features; low-rank HC mixer 256. |
| Vocabulary | 248320; untied embedding/head; text BOS/EOS 248044; no pad ID. |
| QSA main attention | Q=16×256; K/V=2×256; Q projection produces 2×16×256=8192 including sigmoid gate. Split is **per head** `[head, 2*256]` then chunk last axis, not first 4096 values globally as Q. Output 4096→2048. |
| Indexer | Four Q heads, one K head, head width 128; projected width 640; token budget 2048 = 512 complete four-token blocks, plus up to three unfinished-tail tokens. |
| DeltaNet | Q/K=16×128, V/Z=32×128, concatenated QKV=8192 channels; 4-tap depthwise SiLU convolution; one scalar a/b per value head; state `[B,32,128,128]`, fp32. |
| MoE | 256 routed experts, top 8; each SwiGLU intermediate 512; shared expert intermediate 512 with independent scalar sigmoid gate. FP32 softmax, select top-k, renormalize selected mass by default, cast selected weights to router dtype. |
| PLE | One-indexed layer ID 2 means zero-based decoder **1**. N-gram orders 2 and 3, eight heads/order =16 heads, each row width 2048/16=128; checkpoint row sharding into 128 parts is **not** head sharding. |
| Position | Max configured 1048576, theta 1e7, 64 rotated dimensions of main 256; the same **64** dimensions rotate indexer width 128, not 128×0.25=32. |
| Vision | 27 layers, width1152, 16 heads (72/head), MLP4304, RGB 2×16×16 stem, merge2, learned48×48 positions, output2048, no DeepStack. |

Sources: [C:14–25](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json#L14), C:27–123,128–142; [T:703–743](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L703), T:1398–1448. TC:158 establishes `norm_topk_prob=True` when absent from checkpoint config. TC:175–179 normalizes checkpoint `full_attention` entries to **indexed_attention**. MC:97–106 calls the same layers `qwen_sparse_attention`.

**Default trap:** mlx-vlm qwen4_moe/config.py:23–32 has class defaults 512 experts/top10, indexer256, split512, max context32768. Those are not this official checkpoint's explicit values. Parse the actual C overrides; do not transplant class defaults.

## 2. QSA exact selection and positional rules

**Observed graph:** from the same mixed 2048-wide block input, project index Q/K. Normalize Q per128 with zero-centered learned RMS weight and rotate its first64 coordinates. Pool **raw unnormalized, unrotated** K in groups of four valid tokens: fp32 mean, cast back to K dtype, RMSNorm, then rotate using the group's **first member's M-RoPE coordinates**. Score each block as `sum_h relu(dot(q_h, pooled_k))/sqrt(128)` in fp32. No learned score-head weighting. [T:1291–1358](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1291).

For a query with inclusive valid-token count `c`, only complete block indices `< floor(c/4)` can enter top512. Expand selected blocks to four real KV token indices. Separately append ranks `4*floor(c/4)..c-1` (at most3); these do not count against2048. Invalid/padded selection slots use -1. Cumulative valid-token ranks are mapped back to **physical KV columns** using searchsorted, not assumed equal to text/rotary positions. Group preparation skips padding; packed-sequence count jumps constrain block range to that sequence. [T:1113–1243](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1113).

**Important current-block edge:** when `c%4 != 0`, current token and preceding members of the unfinished block are always included causally. At `c%4 == 0`, the just-completed block enters scored competition; it is **not** an extra forced-current block once more than512 complete blocks exist. Earlier queries within a multi-token verify/prefill call must not see later members merely because their block is complete by call end. Do not replace this with sliding-window attention, token top2048, block-end RoPE, averaging rotated keys, or an always-forced most-recent full block. This follows directly from T:1216–1236.

Under-budget selection is mathematically dense causal over real visible tokens; implementation reduction order is still a qualification variable. `select_topk_indices` has an optional stable-sort path, but normal compression calls use default `deterministic=False`/torch.topk (T:1101–1110,1224). **Do not declare a universal tie winner from this source.** mlx-vlm uses argpartition (M:1026–1031), llama.cpp uses unordered top-k (L:960–962); a tie policy or margin-aware comparison must be explicit in qualification.

**Positions:** text model expands 2-D positions, discards the first plane if four planes were supplied, then uses three T/H/W planes (T:1628–1638). Main RoPE derives rotary width from **main head_dim** (T:1066–1074); interleaving overwrites frequency slots1,4,… with H and2,5,… with W according to sections11/11/10, duplicates frequency half, uses rotate-half on first64, leaves remaining coordinates untouched (T:1089–1098,1246–1288). Physical KV column, valid-token rank, and multimodal RoPE coordinate are three separate concepts.

**Caches:** main KV `[B,2,L,256]` plus compressed indexer keys and unfinished raw indexer K **and group-start cos/sin history**. T:1334–1352 concatenates raw128+cos64+sin64 before group preparation. Thus a reference tail is `[B,4,256]` with zero unused slots, not just the last three normalized keys. K:325–446 retains raw groups during speculative recording and reconstructs the accepted unfinished group on crop.

**Comparison facts:**
- llama.cpp implements raw+pooled indexer cache rows, pools only newly completed/regrouped blocks, uses group-first M-RoPE, carries per-query tail indices, and supports selected-row flash attention rather than constructing a full dense mask (L:731–844,891–998). It requires attention/indexer cache cell alignment, uniform nonzero compression ratio >1 dividing budget (L:65–84,634–637). Its metadata permits exactly one PLE module and only on recurrent layers (L:90–105,162–166): valid for this checkpoint, not a universal Qwen4 family limit.
- mlx-vlm QSAKVCache carries main KV, raw `index_keys`, `index_position_ids`, optional pooled `index_block_keys`, ratio; trim truncates raw keys/positions and invalidates pooled summaries (M:93–168). No-padding calls reuse already-completed pooled summaries; left padding changes physical starts (M:914–1003). Batch extraction/merge and persistence must carry these auxiliaries too.
- mlx-vlm's MK:210–266 dispatch explicitly falls back to masked dense paths for unsupported geometries/dtypes; singleton decode defaults to dense unless `allow_sparse_decode`. Presence of `qsa_sparse_attention` does not prove a particular request uses it. Unlike serving all dense KV, sparse selection should make attention cost depend on selected rows, but indexer scoring still grows with complete-block count. No measured speed claim follows.

## 3. GatedResidual, norms, and stream lifecycle

Let `X` have shape `[B,S,4,2048]`, `N` be grouped RMSNorm over each stream's2048 coordinates, and flatten only for linear projections:

`N_s = X_s / sqrt(mean(X_s²)+1e-6) * (1+w_s)`

`u = silu(W_down flatten(N) / 4)`

`G = sigmoid(W_up u)` reshaped to `[4,2048]`

`read(X) = mean_s(G_s * N_s)`

`inject_s = 2*sigmoid((W_inject flatten(N))_s /4)`

`write(X,Y)_s = X_s + inject_s * Y`.

The residual kept for writing is the **original unnormalized X**, not N. Gates are elementwise across stream×hidden for read, scalar per stream for write. No Sinkhorn, learned 4×4 residual combination, softmax-over-streams, extra ordinary attn/FFN prenorm, or final ordinary RMSNorm. Initialization repeats each token embedding four times; each block executes PLE add (only decoder1), attention read/branch/write, then MoE read/branch/write. Final `hyper_connection_mixer(use_combine=False)` uses a separate learned read, no write/injection, and outputs2048 for lm_head. [T:1490–1571](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1490), T:1659–1678.

All `Qwen4MoeTextRMSNorm` weights are zero-centered: FP32 normalization and multiplication by `(1+weight.float())`, then cast back (T:75–95). This applies to HC, QSA Q/K norms, indexer norms, PLE key/query/conv norms. **Exception:** DeltaNet `RMSNormGated` has one-centered weight, norm-before-gate, then configured sigmoid(Z), not `(1+w)` and not SiLU for this checkpoint (T:103–119,494–496,637–643). Different cast/multiply ordering is observable numerical semantics, not merely naming.

llama.cpp expects converter-folded `(1+w)` norms (L:374–376), optionally fuses down+injection projection, fuses read/write, and has no separate final output norm (L:380–455,577–586). mlx-vlm retains delta norms and adds1 at runtime (M:741–787); its sanitizer explicitly excludes `linear_attn.norm.weight` from folded-norm treatment (MS:21–32). `/opt/mlx-serve` folds delta norms at load and folds `/hc` into down/inject weights; copying those packed weights into an unfurled formula would double-scale. Sources: [serve hc.zig:268–357](https://github.com/ddalcu/mlx-serve/blob/b0e52437536096902a49df6864194af9d32dd31f/src/plugins/qwen4_exp/hc.zig#L268), [serve config norm convention:5017–5049](https://github.com/ddalcu/mlx-serve/blob/b0e52437536096902a49df6864194af9d32dd31f/src/sdk/config/model.zig#L5017).

## 4. N-gram PLE hashing, metadata and convolution

**Indexing resolved:** C `ple_layer_ids=[2]` is **one-indexed**; `layer_idx+1` membership places PLE at decoder `layers.1`; `ple_layer_index` is the ordinal in the PLE layer list, here **0**, used for hash constants, not decoder1 or human2. T:1530–1531 and MC:136–146 agree. I:59–65,193–195 confirms exact namespace and three hash metadata tensors. This is not a checkpoint inconsistency.

For each order `n=2,3`, `mixed_n = XOR_{j=0..n-1}(token[t-j] * multiplier[j])`; each of eight heads at that order uses `mixed_n % head_vocab_size[h] + head_offset[h]`. Concatenate embeddings in order2's eight heads, then order3's eight heads, flatten16×128→2048. Distinct head primes start at the first prime≥10,000,000 and use PLE-ordinal×16+head index; offsets are cumulative sums; total rows are padded to multiple512. Hash multiplier builder uses SplitMix64, seed default1234, per-PLE ordinal seed shift10007, bounded **odd** int64 multipliers (T:746–824,883–904; TC:151). Preserve checkpoint buffers as authoritative conversion metadata; reading code/config does **not** establish the stored buffers' numerical values. No prime-array or weight payload was fetched in this audit.

Lookback is two original token IDs, EOS-filled before sequence start. A preceding EOS resets older lookback; the **current token being EOS does not erase its own preceding context** (T:826–848). Packed sequence boundaries also reset in transformers (`seq_idx`); mlx-vlm's `_shift_right_ignore_eos` inspected M:1380–1399 handles EOS but does not take packed `seq_idx`, so do not infer equivalent packed-sequence support. Padding token IDs are replaced by configured EOS for PLE (T:1653–1657).

PLE computes normalized key per stream from n-gram embedding, normalized query per residual stream, `r_s = dot(key_s,query_s)/sqrt(2048)`, signed-square-root `sign(r)*sqrt(max(abs(r),1e-6))`, sigmoid, multiplied by the **shared**2048-wide value projection. It adds a SiLU depthwise **dilated** convolution of the grouped-normalized gated values. Kernel4, dilation3 means9 past normalized-value positions, not3. PLE output adds directly into all four residual streams **before** attention read. T:916–986. Cache identities in transformers are conv state0=DeltaNet, state1=PLE9-position normalized-value history, state2=two original token IDs (T:857–875,950–956). mlx-vlm has ArraysCache slots0/1 for inherited DeltaNet,2=PLE convolution,3=token IDs, and uses size4 only on PLE layers (M:1401–1413,1478–1489,2238–2244).

Metadata/conversion obligations: distinguish three integer hash buffers from quantizable embedding rows; preserve int64 multipliers and offsets/sizes or validate lossless narrowing; write **zero-based** GGUF PLE layer index; preserve `n_embd_per_layer`/per-head row width128 versus concat width2048; numeric-sort `shard_0..shard_127` and concatenate by rows, never lexicographically (I itself is lexicographically listed); do not turn128 checkpoint pieces into128 independent hash heads. L:107–148 validates head arrays and int32 gather-range bounds; L:1400–1485 hashes on host; L:1548–1554 flattens gathered heads. MS:285–314 remaps shard names, splits a joined table by row ranges, transposes Conv1d and Conv3d weights. [mlx-vlm mapped PLE storage](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen4_exp/ple_storage.py#L34) maps row payloads and materializes selected rows instead of requiring an eager full-table join (lines34–75,91–123); source mechanism only, not an I/O-performance qualification.

**Vision PLE trap:** transformers preserves original image/video placeholder IDs before visual embedding substitution and passes those IDs separately to PLE (T:2346–2399). Reconstructing IDs from substituted embeddings is wrong. llama.cpp's tokenless embedded-batch fallback substitutes a single image ID (or EOS if metadata absent), L:1431–1439; that is not automatically correct for video-pad248057, audio, or arbitrary `inputs_embeds`. This needs modality-specific ID transport.

## 5. DeltaNet exact recurrence and native reuse hazards

After QKV's causal depthwise4 convolution+SiLU: fp32 L2 normalize Q/K as `x/sqrt(sum(x²)+1e-6)`, then Q divide sqrt128. Each key head serves **two consecutive value heads**: transformers `repeat_interleave(2)` (T:278–294,403–419). Gates: `beta=sigmoid(b)`, `g=-exp(A_log.float())*softplus(a.float()+dt_bias)`, where g is nonpositive **log decay** (T:558–560).

For each value head, with `S` shape `[K,V]`:

`D = exp(g)*S`

`delta = beta*(v - k^T D)`

`S_new = D + k outer delta`

`output = q^T S_new`.

Read is after decay and write, not a prediction from old un-decayed state. T:430–442. Reference state and chunk intermediates are fp32 (T:283–286,408–411), output cast to query dtype, per-V-head RMSNorm×sigmoid(Z), output projection. Reference chunks default64, pad last chunk with neutral zeros, solve the unit-triangular correction system, and carry state across chunks (T:296–380). One state per linear layer is524288 fp32 elements=2MiB; 30 layers=60MiB before ping-pong, speculative captures, convolution and other caches. These are derived arithmetic sizes, not measurements.

**Critical hf2q/mlx-native mismatch:** existing decode shader uses `k_head = v_head % n_k_heads` (tiled), not Qwen4's `v_head/2`. [mlx-native0.27.2 shader source](https://docs.rs/crate/mlx-native/0.27.2/source/src/shaders/gated_delta_net_decode.metal):142–158,173–193. Existing hf2q chunk wrapper also explicitly expands `q[t,h%Hg]`, then casts F32→BF16 ([gpu_delta_net.rs:1724–1786](https://github.com/robertelee78/hf2q/blob/85a947f5981ed765d31613bbae78de72ed21e6fb/src/inference/models/qwen35/gpu_delta_net.rs#L1724)). These are not drop-in Qwen4 grouped-value attention semantics. New grouped mapping, explicit consecutive-head expansion, or a proven weight/state head permutation is required end-to-end (including Z,a,b,norm,out projection and saved captures if permuting value heads). Do not silently alter existing qwen35 semantics.

Other native contract hazards:
- Native kernel consumes **positive decay magnitude** then `exp(-g)`, whereas transformers passes negative log decay and uses `exp(g)`. hf2q `compute_g_and_beta_cpu` uses `softplus*(-ssm_a)`, since GGUF `ssm_a=-exp(A_log)` (gpu_delta_net.rs:1305–1324). Name equality is not sign equality.
- Existing builder applies ordinary pre-attention norm internally (gpu_delta_net.rs:2670–2681). Qwen4 HC read already supplies normalized/gated mixed input: reuse low-level ops, not an extra ordinary prenorm wrapper.
- Native L2 op is compatible at the mathematical epsilon placement: [mlx-native0.27.2 l2_norm.rs:1–15](https://docs.rs/crate/mlx-native/0.27.2/source/src/ops/l2_norm.rs). Chunk wrapper's BF16 intermediates are a different numerical path from reference fp32 recurrence; qualify separately.
- `apply_ssm_norm_and_gate` legacy helper actually uses SiLU at gpu_delta_net.rs:2345–2348, while other production dispatches use `ssm_norm_gate`/sigmoid. Audit the called path, not a suggestive function name or stale comment.
- Existing chunk eligibility requires >64 tokens, multiple64 and supportedK (gpu_delta_net.rs:160–194). Reference accepts remainder padding. New implementation needs correct tails, not silently dropped tokens.

**/opt/mlx-serve numerical difference:** its composed Qwen4 prework implements scaled RMSNorm for Q/K (trunk/gdn.zig:486–503) but `gdnQkNormEps` returns1e-6 for Qwen4; only GLM gets1e-6/dk ([sdk/config/model.zig:1343–1347](https://github.com/ddalcu/mlx-serve/blob/b0e52437536096902a49df6864194af9d32dd31f/src/sdk/config/model.zig#L1343)). Thus the composed equivalent L2 denominator is `sqrt(sum(x²)+128e-6)` rather than official `sqrt(sum(x²)+1e-6)`. This is an observed formula difference, not a measured quality failure. Do not treat local reference as an exact oracle or copy its epsilon. Its fp32 state, BF16 residual, fused kernels and deferred PLE are useful optimization references, but each needs reference-bound qualification.

### Complete rollback/lifecycle state

Not merely KV length:
1. Main K/V and physical/valid cursors for every QSA layer.
2. Complete indexer pools, partial raw K **plus group-start M-RoPE information**, compression phase/counts, physical-slot mapping.
3. All30 fp32 DeltaNet recurrent matrices and QKV-convolution histories.
4. PLE decoder1's9 normalized-value rows and2 original token IDs/EOS state.
5. Per-request M-RoPE delta/coordinate cursor, padding/packed metadata, slot ownership/generation.
6. Native MTP's **separate** QSA KV/indexer/position state, hidden handoff and consumed-row position; other drafter state separately.
7. For features below, steering/graft identities, graft extents, grammar/stop parser and speculative RNG/sampler state.

Transformers explicitly requests intermediate recurrent states for the suffix that may be rejected, computes that suffix sequentially after fast chunks, then caches state list (T:575–635). K:1353–1399 requires activating past recording before crop, slices each convolution history, restores recurrent history; crop(0) still prunes retained histories. K:1512–1543 saves pre-update state for complete rejection. Compressed cache crop reconstructs the unfinished group (K:410–445). mlx-vlm ArraysCache update_recurrent/update_window records bounded histories, validates prefix acceptance, restores metadata on commit/abort (MA:1077–1145,1310–1345); MX:192–230 translates accepted drafts to retained **accepted+1 input positions**. This off-by-one matters on zero/all acceptance.

Reuse hf2q's per-slot ping-pong/capture discipline, not its incomplete state shape: [kv_cache.rs:104–203](https://github.com/robertelee78/hf2q/blob/85a947f5981ed765d31613bbae78de72ed21e6fb/src/inference/models/qwen35/kv_cache.rs#L104); native capture writes state after each consumed token; gpu_delta_net.rs:109–157 materializes final conv capture into current ping-pong state after full acceptance. New QSA/PLE companions must commit/rollback atomically. `/opt/mlx-serve` [qsa/checkpoint.zig:94–137,303–345](https://github.com/ddalcu/mlx-serve/blob/b0e52437536096902a49df6864194af9d32dd31f/src/plugins/qwen4_exp/qsa/checkpoint.zig#L94) explicitly distinguishes pooled-bank coverage from position-specific raw leftover and refuses gaps; [PLE:548–565](https://github.com/ddalcu/mlx-serve/blob/b0e52437536096902a49df6864194af9d32dd31f/src/plugins/qwen4_exp/ple.zig#L548) materializes tiny tails so a view does not pin full prefill parents.

## 6. Vision/video preprocess and position contracts

**Official metadata:** image bicubic dynamic processor class Qwen2VLImageProcessorFast, patch16/temporal2/merge2, mean/std[0.5]*3, pixel-area min65536/max16777216. Video Qwen3VLVideoProcessor, same patch/temporal/merge and normalization, min4096/max25165824 (PI/PV). These `shortest_edge`/`longest_edge` values are pixel-area constraints in processor resize code, not image side lengths. TI:151–174 passes them to min/max_pixels.

Images convertRGB, rescale/normalize, resize to factor patch×merge=32, preserve aspect approximately with rounding/floor/ceil and reject ratio>200 (TI:63–109). Patch order groups2×2 spatial merge blocks; image pixels are repeated across the two temporal stem positions (TI:177–210); image_grid is `[1,H/16,W/16]`. Video sampling defaults target2fps,4–768 frames, uniformly rounded linspace; FPS and explicit frame count mutually exclusive, metadata-FPS absent fallback24 (TV:112–183). Odd temporal frame count repeats last frame, then patch order is temporal-pair then merge-block-major, matching stem input `[channel, temporal2, patch16, patch16]` flattened (TV:227–265). Pin actual decoded-frame preprocessing inputs/metadata; changing reader/sampling is changing model input.

Tower uses Conv3d2×16×16+bias, learned48×48 positions resampled **bilinear align_corners=True**, full 2-D axial RoPE over head72, LayerNorm eps1e-6 (not text RMSNorm), noncausal self-attention segmented per temporal patch/frame group,27 blocks, pre-shuffle norm then merge4×1152=4608→4608→2048 using GELU merger (T:1703–1806,1823–2020). Vision MLP uses `gelu_pytorch_tanh`; merger uses `nn.GELU()` default separately. VP:42–77 gives per-frame attention segments, VP:112–125 gives merge-block-major H/W IDs, VP:201–218 gives exact align-corners interpolation. No DeepStack injection sites for this checkpoint.

Official P:164–217 expands each image placeholder to prod(grid)/4 tokens. Video expansion is **per temporal pair/frame segment**, each preceded by `<{time:.1f} seconds>` and vision_start/video pads/vision_end; timestamps default midpoint(first,last) of temporal2, or start anchor if processor says start; odd indices repeat last. T:2139–2196 splits video grid intoT entries withT=1 because timestamps are separate text; temporal M-RoPE for each frame starts at segment text position, not blindly video time×token-per-second. Text spans advance normally; vision advances next text position by `max(THW coordinates)+1`, not feature-token count. T:2268–2314 retains `rope_deltas` for subsequent decode. `mm_token_type_ids` is required to derive multimodal positions; original placeholder IDs still drive PLE.

mlx-vlm reuses Qwen3-VL vision (qwen4_exp/vision.py:1–5), and qwen4/processing_qwen4.py:7–18 subclasses Qwen3VLProcessor with tokenizer-compat template fallback. That is not itself proof of identity to native official Qwen4VLProcessor, which uses pre-tokenized segment-based Qwen4 chat IDs and refuses truncation that drops vision pads (P:374–417). Test processor/token/grid parity before numerical tower parity.

hf2q reuse: existing `src/models/vit/config.rs:44–109` represents normalization, area limits, spatial merge, temporal patch and explicit-empty DeepStack; corresponding convert/mmproj and Qwen3-VL tower paths are reusable building blocks. Need new Qwen4 text consumer/splice/position binding, not qwen35 arch alias and not a fake ordinary image-token embedding. Existing `src/arch/entries/qwen35moe.rs:217–241` names old family, has `has_vision=false` for its specific repo, and is not the new checkpoint's capability contract.

## 7. Native MTP interface

**Observed:** official config declares one hybrid MTP layer; `full_attention` is normalized to indexed attention in TM's compatibility handling. Official index includes `mtp.fc_embedding`, `fc_hidden`, pre_fc norms, one attention+MoE block, separate HC mixer, and indexer weights. Transformers base runtime deliberately ignores `^mtp\.` unexpected keys (T:998): declarations/weights do not mean transformers runs native MTP.

MT:40–70,94–140 defines exact interface: previous **pre-collapse**8192 hidden state, not final2048 logits-head input; global RMSNorm over8192 (`pre_fc_norm_hidden`, no grouping), reshape four2048 streams and apply shared `fc_hidden`2048→2048; token embedding gets its own2048 RMSNorm+`fc_embedding`; broadcast projected embedding to all streams and add. One QSA+MoE HC block, no PLE, separate HC collapse. Returns collapsed2048 for shared output head and next8192 HC state for autoregressive drafter chaining. M:1729–1748 and2088–2097 reserve final pre-mixer hidden capture specifically for MTP; ordinary requested layer captures instead append **mixed**2048 states. Capture API semantics must be explicit.

llama.cpp exports pre-mixer8192 state (L:566–580), asserts one MTP block, global hidden norm, repeated token norm, concatenated fusion projection, separate QSA memory, next8192 state and collapsed output through shared lm_head (L:591–683). Fusion concatenation can represent the two MT projections, but validate converter ordering exactly.

MT:79–89 checks family prefix and hc_count only; hf2q compatibility needs stronger checkpoint/source identity, vocab/tokenizer, all geometry, layer-tap and position contracts. Native MTP has a runtime draft ceiling in this mlx-vlm source, but that is neither trained multi-head horizon nor hf2q's optimum. DFlash/other drafters require their own actual training/input tap contract; a2048 mixed capture is not interchangeable with native8192 HC handoff. All accepted tokens must be verified against exact active target including steering/graft/GCD semantics.

## 8. GLP, GCD, KV-graft: explicit new-family feature contracts

These are **design inferences/recommendations**, not claims of current hf2q Qwen4 support or learned efficacy. Operator requires complete new-family integration, including both GLP modes/sites and KV-graft; do not inherit DeepSeek exclusions.

### GLP capture/insertion

- Freeze `residual_stream_post_layer` as raw **post-MoE-write, pre-next-layer-PLE/HC-read** `[rows,4,2048]` state, at T:1569–1571. It is not the final learned HC collapse, average of streams, or the MoE input. Capture/calibration/export/apply must all name the same site/zero-based layer.
- Freeze `ffn_out_pre_residual` as dense2048 `Y=mlp(read(X))` **before** per-stream injection, T:1566–1569. Applying GLP there naturally reaches each stream via that block's own scalar injection weights; applying after injection is a different site. Include gated shared expert in Y, not only routed experts.
- Support residual shared2048 directions applied independently to each stream and explicit8192 per-stream directions; project each stream with **its own direction norm**, not one global8192 projection or stream0 norm for all. Project `X_s -= alpha*dot(X_s,d_s)/dot(d_s,d_s)*d_s`; add `X_s += alpha*v_s`. Writer site project/add is ordinary2048 arithmetic. Preserve exact dtype cast/storage semantics for BF16 residuals, and avoid extra host-sync per layer.
- Existing [glp/bind.rs:14–27,90–155](https://github.com/robertelee78/hf2q/blob/85a947f5981ed765d31613bbae78de72ed21e6fb/src/inference/glp/bind.rs#L14) accepts `MhcStreams` but hardcodes project-only and a DeepSeek error on add. Existing [apply_gpu.rs:170–217](https://github.com/robertelee78/hf2q/blob/85a947f5981ed765d31613bbae78de72ed21e6fb/src/inference/glp/apply_gpu.rs#L170) computes per-stream norms for projection and refuses add. Reuse arithmetic/identity infrastructure, implement explicit Qwen4 project **and add** paths and both capture sites; do not pass Qwen4 through a binder that silently inherits that refusal. hf2q `calibrate/qwen35.rs:5–12,98–106` currently exposes only dense residual capture with hc=None: not this capture schema.
- Existing dense GLP math [apply.rs:1–9](https://github.com/robertelee78/hf2q/blob/85a947f5981ed765d31613bbae78de72ed21e6fb/src/inference/glp/apply.rs#L1) and source identity binding remain reusable. Add Qwen4 site/hc/dtype/checkpoint identity and ensure every fast prefill/decode/verifier route applies exactly once. Capture both raw residual and writer sites independently; synthetic vectors establish arithmetic only, not behavior.

### QSA KV-graft policy candidate

Existing [graft/compatibility.rs:324–386](https://github.com/robertelee78/hf2q/blob/85a947f5981ed765d31613bbae78de72ed21e6fb/src/inference/graft/compatibility.rs#L324) recognizes old Qwen full-attention geometry; [kv_cache.rs:2521–2560](https://github.com/robertelee78/hf2q/blob/85a947f5981ed765d31613bbae78de72ed21e6fb/src/inference/models/qwen35/kv_cache.rs#L2521) splices K/V, advances full-attn cursors, and intentionally leaves drafter ungrafted. That alone is incomplete for Qwen4: main post-RoPE K is2×256, indexer raw key is128, so no unique indexer key/pool can be reconstructed from a K/V-only bank.

**Parent-selected design candidate:** separately qualified **always-visible graft region**, with no fabricated indexer keys. Freeze schema/producer/visibility before implementation. Candidate attention set is unique union of graft rows, selected real-token QSA block rows, and current real-token causal tail; graft rows live outside real-token QSA budget and are visible only in the declared request/slot, never counted as real n-gram tokens or DeltaNet transitions. Define whether real token RoPE coordinates shift by graft length and how M-RoPE3 planes/position_base are represented; preserve bank's post-RoPE coordinates. Define separate physical-row mapping so graft prefix cannot accidentally alter real compression block phase. These choices change target behavior; qualify as explicit feature, not claim unchanged base QSA semantics.

Site shape: all ten QSA graph layers3,7,…39; per bank row K/V2×256, rotary64/theta1e7/IMRoPE11,11,10. Preserve actual cache encoding (including quantized K/V) and immutable source/tokenizer/quant/site/visibility identity. Add graft extents to fork/trim/rollback/prefix/spill/cancel/slot generation, admission capacity and attention memory accounting; do not crop below graft floor or reuse ungrafted identities. Graft extraction/producer must distinguish ordinary K/V teacher rows from the policy's fabricated always-visible rows. Do not call it DeepSeek compressed_kv: Qwen4 pools **indexer keys for selection**, not actual attended K/V state.

Qualification must include independently trained/derived bank artifact with documented producer/site assumptions and held-out quality/coherence/dose checks. Zero-bank/synthetic canaries only establish reader/splice/selection arithmetic, isolation and no-op, never behavioral efficacy. An ungrafted drafter is acceptable only as separately qualified proposal-quality choice with exact grafted-target verification; MTP positional alignment must still match real target positions.

### GCD / speculative composition

GCD masks the collapsed lm_head's248320 logits, not8192 residual or indexer scores. Grammar/tokenizer state advances only for committed output; reject/abort must restore parser/stop/RNG/controller state along with all target/drafter auxiliaries. Exercise zero-accept, partial/all-accept, grammar-required low-probability tokens, EOS, UTF-8/token boundary streaming, tool strings, cancellation and cross-slot independence with GLP/graft active. Existing grammar infrastructure is reusable but family admission/capture/target-logit paths must advertise and prove the capability rather than fall back silently.

## 9. Scope and bounded validation tasks (not run)

1. **New family/config/tensor graph:** dedicated Qwen4-MoE identity, explicit config override tests, complete tensor lineage including integer hash buffers, HC norms/projections, PLE128-row shards, indexer, vision and MTP. Reject shape/type/source conflicts; no silent qwen35 fallback. Exercise actual config plus tiny malformed/edge metadata.
2. **Small reference arithmetic:** per-stream zero-centered RMS and writer one-centered RMS; HCread/write/final collapse; PLE signed-square-root gate (negative/zero/tiny positive), hash EOS boundaries/currentEOS/packed reset, numeric row shard boundaries, dilation3 taps9-back. Use nonidentical stream directions/head values to expose wrong averaging/head layout.
3. **DeltaNet tiny consumer-visible fixtures:** K/V heads16/32 or scaled4/8 with distinguishable heads; consecutive vs tiled mapping; pre-decay prediction; positive/negative gate adapter; cached1+1 vs2; lengths around63/64/65 and checkpoint/capture suffix. Check output **and** accepted-state continuation, not only final state shape.
4. **QSA boundaries:** under/over2048, all four block residues, current block completion, early queries in long prefill/verify, near-cutoff scores and ties, left padding and packed segments, nonmonotonic/repeated M-RoPE coordinates, partial block across chunk boundaries. Compare selected physical rows, scores/margins, output and continuation. Exact discrete selection first; tolerance with margin evidence where arithmetic paths differ.
5. **Lifecycle matrix on small state:** fresh/warm prefix, restore at every block residue, fork, mixed-slot lengths, partial/all rejection, complete abort, spill/reload, cancellation before/after PLE deferred gather and QSA pool publication; verify no cross-slot state leak and no giant parent retained by tiny view. Include MTP and external drafter cache state independently.
6. **Vision/video:** exact rendered IDs, mm types, selected frame indices/timestamps, normalized pixels/patch order, THW grids, learned interpolation and axial RoPE, feature counts, image and video-placeholder PLE IDs, prefilling/chunking multimodal spans and text continuation deltas. Single/multiple/non-square images and odd-frame video. Empty DeepStack means no latent injection fallback.
7. **GLP reader/consumer gates:** source/site/layer/width/mode/dtype binding; both sites, shared/per-stream project and add; independently produced vectors; alpha0 no-op and explicit expected nonzero interventions; same tokens across prefill/decode/speculation/cache lifecycle; held-out behavior/coherence and dose sweep separate from arithmetic.
8. **Graft design prerequisite then reader/consumer gates:** freeze always-visible schema/producer/real-token grouping/positions, exact checkpoint/quant compatibility, zero-bank no-op, synthetic unique K/V proving visibility and no duplicate attention, capacity/slot/fork/spill/trim/rollback, grammar/spec composition. Independently trained artifact + held-out quality required before automatic feature defaults.
9. **Performance qualification after coherence:** retain simple reference path, then compare genuinely sparse gather/attention, new-pool-only updates, fused HC projections/read/write, fused normalized gating/convolution, allocation-free owned state tails, mapped/quantized PLE row gather/prefetch, batch-invariant projections, native MTP vs eligible external draft plus target-only paths. Record actual engaged routes, memory/IO/cold vs warm, TTFT and end-to-end verified output rate. Automatic defaults selected by qualified workload/hardware/context/quant/artifact/feature-state tuple with truthful target-only fallback when no compatible fast candidate exists; not a source-reading speed ranking.

Integration gap summary: many low-level mlx-native ops, per-slot ownership, capture/rollback machinery, MoE storage, vision tower, identity/grammar/GLP/graft infrastructure are reusable. Missing is the coherent **Qwen4 graph and expanded state contract**: grouped residual, QSA selection/cache/positions, PLE hash/storage/dilated history, consecutive GVA mapping,8192 MTP handoff, new-family GLP both modes/sites, and QSA-aware always-visible graft admission/producer/selection. Neither a family alias nor copying another runtime's default dispatch is an adequate implementation.

### Additional inherited mlx-vlm source resolution

Directory-discovered `qwen4_moe/__init__.py` directly reexports Qwen4-Exp Model/LanguageModel/VisionModel and installs Qwen4Processor ([lines1–8](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen4_moe/__init__.py#L1)). Text-only `qwen4_moe_text/qwen4_moe_text.py` overrides LanguageModel to Qwen4-Exp and reuses Qwen4-Exp sanitization; its inherited [qwen4_text constructor:13–22](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen4_text/qwen4_text.py#L13) constructs the overridden class. These are explicit Qwen4-MoE routes, not inferred routing from old family names.

Inherited [qwen3_5/language.py:1189–1251](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen3_5/language.py#L1189) provides conv slot0, gated-delta slot1, then Qwen4's overridden output norm. Its recurrent adapter [qwen3_5/gated_delta.py:35–43](https://github.com/Blaizzy/mlx-vlm/blob/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen3_5/gated_delta.py#L35) uses **consecutive** `hk_idx = hv_idx/(Hv/Hk)`; ops/chunk paths use `mx.repeat` (387–389,448–449), unlike hf2q's tiled modulo mapping. It stores state transposed as `[B,Hv,Dv,Dk]` (52–54,585); equal K/V dimensions here can hide an accidental transpose. The adapter's `g` is already **multiplicative decay** from `exp(-exp(A_log.float())*softplus(a+dt_bias))` (408–414), not either transformers' negative log decay or native hf2q's positive magnitude. It performs `a+dt_bias` without the explicit `a.float()` before addition present in T:560; gate/input dtype and rounding must be recorded in numerical qualification rather than assuming bitwise equivalence.

mlx-vlm speculative verifier QSA dispatch explicitly enables sparse singleton decode at M:1951–1963, whereas ordinary attention dispatch at M:1146–1158 leaves the default false. This is another reason route engagement and verifier-versus-ordinary numerical agreement must be measured, not inferred from a kernel's existence.
