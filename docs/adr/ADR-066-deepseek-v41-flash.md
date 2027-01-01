# ADR-066: DeepSeek-V4.1-Flash-1214 — conversion, loading, inference and agentic serving

- **Status:** Accepted; the 2026-12-11 feature-continuity and 2026-12-20 external GLP amendments are design decisions. Implementation, hardware qualification and release acceptance remain open; existing accepted tasks and evidence retain their identity.
- **Date:** 2026-11-02
- **Updated:** 2026-12-22 - owner-directed KISS correction: ship the tested Studio build; broader compiler work and comment-certificate protocols are not release prerequisites. Historical acceptance does not prove the shipping binary's generation.
- **Corrective scheduling (2026-12-21; refined 2026-12-22):** The operator assigns Q7, Q8, E9 and L7 to v0.1.38 (milestone 18). v0.1.39 (milestone 19) carries corrections found in real use. Previously deferred v0.1.38 work is now v0.1.40 (milestone 17); previously planned v0.1.39 work is now v0.1.41 (milestone 16). Earlier release-specific scheduling below is historical, not authority to restore those assignments. The published v0.1.37 generation failure requires a correction; earlier acceptance evidence does not establish that the failing shipping artifact works. This amendment grants neither implementation acceptance nor release closure. Q7, E9 and L7 deliver when their implementations and evidence merge to main; Q8's interlock implementation has no predecessor and lands independently, then its final acceptance owns exact-candidate proof and promotion after all four are merged.
- **Amendment (2026-12-21):** [Owner-approved G6 boundary](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7919609551) retains unfinished G6p–G6s work in v0.1.38 without a B6 pass. [Automatic checkpoint-correct GLP selection](https://github.com/robertelee78/hf2q/issues/1334#issuecomment-7919611884) remains v0.1.37 F7/F8 work.
- **Priorities (2026-12-16):** owner priority: latest full-quality V4.1-Flash-1214, matching the working mlx-serve Lossless baseline in quality, serving behavior and performance; greedy control, native MTP/DSpark, compatible alternative drafters and fastest-qualified defaults are explicit obligations. This supersedes IQ1_S-first sequencing, not the remaining compatibility obligations.
- **Amendment (2026-12-22):** the owner rejected the first v0.1.38 candidate after live omp use. Three corrections precede release. (1) Joint DSpark no longer drops to one target row for visible text on tool-grammar streams; the rule from `fc574e55` is removed, so stream mode no longer changes speculation. (2) GLP keeps grouped, interleaved and swept prefill, and the single-lane, packed and split-tail decode paths. Each applies the ordinary layer loop's hooks in the same order; steering is row-local, so packed rows share one dispatch. The residual stays wide F32 because a BF16 residual would round steered values. (3) Retained-member digests are remembered under `~/.cache/hf2q/digests-v1`, keyed by device, inode, length, mode, mtime and ctime; any change forces a full read, and the result is still compared with the selected manifest. Undetected media corruption after the first check is outside this contract. (4) A turn retains its two newest complete earlier boundaries, including the live end of a reply, so a side request that extends or forks the slot does not force the next turn to start cold; cold misses replace the least recently used slot. (5) Sampled draws without logprobs use Gumbel-max with noise derived independently from the request seed, output index and token, and shared with the DSpark head. The target draw stays independent of the proposals. Central quantiles are interpolated within 1e-4 and the tails are exact; seeded outputs change from earlier versions. (6) Prefill boundaries of a cold prompt between 4,096 and 40,960 tokens, spaced by at least a quarter of their depth, are kept as at most sixteen complete host-memory copies, 1 GiB in total and charged by admission, outside the slots. A slot or disk checkpoint is tried first, and the deepest valid slot boundary wins. A new conversation restores the longest one it starts with and continues the cold schedule from that cursor. (7) Rejected experiments: a lane-aware joint proposal depth left four lanes at 94 tok/s and slowed two lanes; copy matches of 8 instead of 24 tokens were within noise. At four sampled lanes plain decode was slightly faster than DSpark (99 against 95 tok/s in total), because each target row costs about 7 ms; the remaining gain needs kernel work. A streamed omp session with tools at four 1M slots is the governing performance check for this correction.
- **Amendment (2026-12-22, v0.1.39):** two corrections from live omp use. (1) A follow-up suffix of 384–8,192 rows runs as one Replay; the earlier rule needed more than 2,048 rows and a nearly full final lane, so a typical tool result took three or four transactions. On the M5 Ultra, 14 greedy follow-ups of 626–3,309 new tokens reached the first token 11–32% sooner; 384 rows and fewer are unchanged. This is a different numerical schedule: 14 of 18 replies were identical over 24 tokens, and four chose another wording. Sixteen of sixteen recall turns across four concurrent conversations were correct. (2) A streamed tool call is sent as it is written. String parameters stream in JSON-escaped chunks; other values are sent once they parse. When the block closes, the native parser's result must equal the text sent, or the stream ends with an error. A reply cut off by its length limit now shows the partial call with `finish_reason: "length"`.
- **Amendment (2026-12-22, v0.1.40 plan):** the owner set the v0.1.40 scope to Qwen4, Inkling 2 Mini and Flash-1214 in real omp use, said the 1017 checkpoint no longer matters, and delegated making milestone 17 execution-ready to the planning agent. Under that delegation: (1) section R adds the missing speed, concurrency, file-compatibility, GLP and conversion work; (2) Q4 absorbs G6p and G6q, and Q3p absorbs F5, F8 and Q5p, so real use is measured once on one candidate; (3) Q2b, G6r and G6s are narrowed. Items (2) and (3) reduce previously recorded acceptance. They are planning decisions the owner can reverse, not passes: every earlier shortfall stays recorded. (4) The owner decided the same day: Qwen4 and Inkling MUST match mlx-serve's speed and work well in omp with `--glp` and caching before v0.1.40 ships; Qwen4 video and 1M context stay in it; KV-graft work for new families moves to v0.1.41 at lower priority; the comparison is mlx-serve's best version against hf2q's best version; section M, C10 and Q2c stay in v0.1.40; expert streaming from SSD is to be avoided. v0.1.40 is the release for all open work here. R9 is planned in it but waits on a rule only the format's author can give, so it does not block the release; if the rule has not arrived, R9 moves to v0.1.41 explicitly.
- **Amendment (2026-12-11):** the owner requires speculation, GLP, GCD and KV-grafting to remain key capabilities across supported generation families. F1s/F3s and F1–F5 replace the former V4.1 GLP/graft exclusions and qualify their composition. The amendment also covers Defaults/Feature continuity, Global acceptance, E7a, M3, Q3/Q4, Coverage/sequencing, Execution item7 and the Successor watchlist; this changes the design, not the current runtime admission or any historical verdict.
- **Amendment (2026-12-12):** [Owner decision](https://github.com/robertelee78/hf2q/issues/563#issuecomment-7640633166): the full B1 comparison is an ad hoc diagnostic, not a development, CI, merge or release requirement. References to the B1/S4 invariance gate mean the change-specific 0731 regression checks below.
- **Amendment (2026-12-13):** [Owner decision](https://github.com/robertelee78/hf2q/issues/563#issuecomment-7679902221): B6 uses plain MLX-Serve for target accuracy and matched committed history for draft accuracy. Automatic MLX-Serve remains the speed and task benchmark.
- **History (2026-11-02):** the owner added UD-IQ1_S serving on a 128 GiB M5 Max after a peer field report of about 360 tok/s prefill and 35 tok/s decode. It was then the first target; the 2026-12-07 priority supersedes that ordering.
- **History (2026-11-03):** N-IQ2XXS was pulled ahead for ADR-063 Q4-DS4-RACE (#667), with owner approval of `docs/research/adr066-iq2xxs-subset-design.md` §3. Its types and kernels are reused, not implemented again.
- **Deciders:** Robert E. Lee (product owner)
- **Design review:** Independent Opus review, 2026-12-07 — PASS. Anthropic `claude-opus-5-5` cross-family amendment review, 2026-12-11 — PASS; [review scope, hashes and dispositions](../research/new-family-design-review-2026-12-11.md). OpenAI Codex amendment review of the v0.1.40 plan, 2026-12-22 — PASS after five rounds; [record](../research/v0140-plan-review-2026-12-22.md). Document review is not runtime, performance or release proof.
- **Tags:** deepseek, deepseek41, gguf, split-gguf, mxfp4, iq-quants, engram, dspark, vision, m5-max, m5-ultra, agentic-serving
- **Depends on:** ADR-042, ADR-063, ADR-065
- **Amends (when the named story lands):** ADR-053/054 GLP site/mode, calibration and external reader matrix (F1/F2, F6–F8), ADR-059 graft schema/producer matrix (F3/F4), ADR-065 grafted joint lanes and sampled-speculation exclusions (F5), ADR-004 and README conversion compatibility (C4), ADR-062 D5 effort table (E3), ADR-042 variant relationship (Q6), `docs/shipping-contract.md` production and r2c matrices (M4, Q5), README, ADR-017 and `docs/shipping-contract.md` for M5 Max support (M6)
- **Related:** ADR-033, ADR-035, ADR-050, ADR-052, ADR-053, ADR-056, ADR-059, ADR-061, ADR-067, ADR-068
- Stable source ID: ADR-066
- Original audited baseline: hf2q `188c277e` (2026-11-01), mlx-native `=0.15.15` (`9c67e1f`). The original implementation-audit line references below describe that snapshot, not current capabilities.
- Current source audit: hf2q `05c25c4c514c809a582bdb1d49a74e871e098df9`, published mlx-native `=0.24.0` (crate SHA-256 `522f97e41655e16367e57116e7f18fa2132ab933d3c6db390bd8a34e8d7900a6`).
- Official target: `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `1589ebaad349c28fa53ee02584ff0b48c1728522`. The 1017 checkpoint is historical only. All 48 weight identities changed, including native DSpark. Keep the shared V4.1 topology and tokenizer; use the 1214 template, encoding and tool-result boundaries. Neither a prior qualification nor a draft, GLP, prefix or cache bound to the earlier weights carries over. B2 review is required for any subsequent change.
- Conversion and serving judge a 40-layer source by architecture, geometry, tensor shapes and a complete catalog (R10). The 48 source shard SHA-256 values from B2 only decide the "official" label and guard the native imatrix. Local conversion records a local snapshot, not a Hub identity. A DSpark drafter is judged by its tensors, vocabulary size and mask token, also in a split set; one that does not fit is left out with one line. This source check does not replace independent tensor-value auditing or GLP qualification.
- Third-party references: `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` at `d84dcdef7b153330554f89c54070152486b12b8f`; the peer `3c809f443` (V4.1 merge #31086, `74bca3950`); the Unsloth fork for type tables; ds4 `c97964b`; official Rust `deepseek-recipe` `935817c`.
- Primary served reference: mlx-serve `83e69b6f65749c5e677364985e0c1334648226ad` and `ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless` snapshot `460273ee9ae2d5744f580006950c7d5e2581a707`. B2 binds the actual running binary and effective settings separately from the source checkout.

## Context

### The model

DeepSeek-V4.1-Flash-1214 is a 748B-parameter model with 16B active parameters (`general.size_label = 748B-A16B` in the unsloth GGUF): a 552B MoE backbone and a 196.6B-parameter Engram n-gram table. Text configuration (`config.json` `text_config`):

| Area | V4.1-Flash-1214 | hf2q DeepSeek-V4-Flash-0731 (ADR-042) |
|---|---|---|
| Layers | 40 + 3 DSpark (`mtp.*`) stages | 43 + 3 DSpark stages (excluded) |
| Hidden / heads / KV heads / head dim | 5120 / 64 / 1 / 512 | 4096 / 64 / 1 / 512 |
| Routed experts | 384, top-6, intermediate 2304, no hash-routed layers | 256, top-6, intermediate 2048, first 3 layers hash-routed |
| Compression | `compress_ratios` ∈ {0, 2, 1}; compressed KV computed only on `kv_source_layer_ids` [2, 8, 14, 20] and shared by later layers | ∈ {0, 4, 128}; every compressed layer owns its KV |
| Indexer | 32 heads × 128; top-k 512 computed on `index_source_layer_ids` [2, 8, 14, 20, 24, 28, 32, 36] and shared; two-level candidate selection from layer 20 (2048 blocks × 8) | 64 heads × 128; per-layer indexer with its own compressor and Hadamard rotation |
| Hyper-connections | 4 lanes, Sinkhorn 20, pre-mix carried from the previous sublayer; no output HC head | Same constants, same-sublayer pre-mix, `output_hc_*` head |
| Engram | n-gram hash lookups (2- to 4-grams, 8 heads) injected before layers 1 and 14; table 768,022,850 rows × 256 | none |
| DSpark drafter | 3 block stages, block 5, 128 experts top-3, Markov rank 256 | 3 stages (excluded from the artifact) |
| Context | YaRN ×16 to 1,048,576 | 1,048,576 declared; launcher cap 262,144 |
| Vision | 32-layer ViT (dim 1024, patch 14) + aligner; image token 129264 | none |

The source checkpoint is 510.3 GB in 48 safetensors shards: FP8 E4M3 dense weights with 32×32 UE8M0 scales, routed experts packed FP4 E2M1 with one E8M0 scale per 32 values, and Engram tables in E4M3 with one E8M0 scale per 32 values per row. The latest repository includes a Jinja template despite the older model-card statement to the contrary. Prompt authority remains the pinned `encoding/encoding.py` fixtures and the explicitly specified hf2q API adapter; Python, deepseek-recipe and Jinja effort aliases are not interchangeable.

### The third-party GGUFs

Unsloth publishes split GGUF sets (shard 1 holds metadata only, 0 tensors; `split.count` 5–9) with `general.architecture = deepseek41` and `general.file_type = 7` on every quant. Range-read tensor headers (1,043 tensors per quant) give:

| Unsloth quant | Body GB (non-Engram) | Engram table | Routed-expert types | Admissible under this ADR |
|---|---:|---|---|---|
| UD-IQ1_S | 122.4 | IQ4_NL 110.6 | IQ1_S, IQ2_XXS | Yes on larger Macs; too large for a 128 GB M5 Max (section M uses another build) |
| UD-IQ1_M | 139.8 | IQ4_NL 110.6 | IQ1_S and IQ2 variants; no IQ1_M/type 29 in the inspected set | Yes (2026-12-22: passes admission) |
| UD-IQ2_XXS | 165.3 | Q5_K 135.2 | IQ2_S, IQ2_XXS, IQ3_XXS, IQ1_S, IQ2_XS, Q2_K | Yes |
| UD-Q2_K_XL | 199.6 | Q5_K 135.2 | IQ3_XXS, IQ2_XXS, IQ2_S, IQ3_S, MXFP4, IQ2_XS | Yes |
| UD-IQ3_XXS | 233.5 | Q6_K 161.3 | MXFP4, Q3_K, IQ3_XXS, IQ2_S, IQ3_S, IQ2_XXS, IQ2_XS | Yes |
| UD-IQ3_S | 262.3 | Q6_K 161.3 | MXFP4, Q3_K, IQ3_XXS, IQ2_S, IQ3_S | Yes |
| UD-Q3_K_XL | 282.3 | Q8_0 208.9 | MXFP4, IQ3_S, Q3_K, IQ2_S, IQ3_XXS | Yes |
| UD-Q4_K_XL | 297.9 | Q8_0 208.9 | MXFP4 | Yes |
| UD-Q8_K_XL | 305.6 | type 43 202.8 | MXFP4 | Yes |

Non-expert tensors are Q8_0, Q6_K, Q5_K, BF16 or F32 in every quant. The Engram table is always one tensor alone in one shard, but not always the last shard (shard 8 of 9 for Q4/Q8). The DSpark drafter ships as a separate `general.architecture = dflash` GGUF (78 tensors, 7.98 GB Q8_0 or 8.51 GB BF16) and vision as `mmproj-BF16/F16.gguf` (0.97 GB). Unsloth's documented Engram-table swap re-stamps two header values in place (`engram/set_split.py`).

**GGML type 43 means two different layouts.** Of the admitted 1214 hosted profiles, only UD-Q8_K_XL uses this type for Engram. UD-Q3_K_XL and UD-Q4_K_XL use Q8_0 (208,902,215,200 payload bytes plus a 192-byte header). Upstream ggml defines `GGML_TYPE_F8_E4M3 = 43` with block size 1 and no scale (added 2026-10-29). The unsloth fork defines `GGML_TYPE_MXFP8 = 43` as `{u8 e8m0; u8 e4m3[32]}`, 33 bytes per 32 values. The published 202,758,032,592-byte table shard equals 768,022,850 × 264 + 192 header bytes, which only the fork layout fits. The upstream peer reads that tensor as 1 byte per value, which passes its bounds check and decodes garbage; mlx-native's byte-length check (`src/gguf/mod.rs:423-453`) would likewise not notice. ds4 uses a third, private row layout. Upstream's converter writes the Engram table as BF16 (393.2 GB).

### Original implementation audit (2026-11-01)

hf2q serves DeepSeek-V4-Flash-0731 in production (ADR-042) and cannot load either V4.1 artifact family. In load order:

1. **Split sets.** Every loader opens one file (mlx-native `GgufFile`, `src/gguf/mod.rs:168-174`); the Hub resolver rejects `-NNNNN-of-NNNNN` names (`src/input/hf_download.rs:2643-2655`).
2. **Types.** The mlx-native header parser aborts on any type outside F32/F16/Q4_0/Q5_0/Q5_1/Q8_0/Q2_K–Q6_K/I16/IQ4_NL/IQ4_XS/I32/BF16 (`src/gguf/mod.rs:394-414`). MXFP4, IQ1_S, IQ2_XXS/XS/S, IQ3_XXS/S and type 43 have no parse, dequant or kernel. IQ4_XS kernels exist but no kernel source is registered, so they resolve only through the precompiled metallib.
3. **Architecture and identity.** `deepseek41` is rejected by `src/serve/info.rs:123-129`, the engine arch dispatch (`src/serve/api/engine.rs:3311-3330`), `src/inference/gguf_contract.rs:16-35` and `deepseek4/config.rs:138-140`. The model registry's `"deepseek-v4"` substring (`src/serve/api/registry.rs:464`) would match V4.1 model ids and select the 0731 tool-call tag set. Artifact identity uses a 6-value `QuantType` derived from `general.file_type` (`src/serve/quant_select.rs:47-76,152-185`), so every unsloth UD quant collides on one key and hf2q's MXFP4 or IQ profiles have none; `:UD-Q4_K_XL` selectors resolve to no quant (`src/model_spec.rs:91-93`).
4. **Tensor catalog and shapes.** The 0731 catalog is exact (`deepseek4/weights.rs:227-266`). MoE is fixed at 4096/256/6/2048 with hash layers required (`ffn_forward.rs:138-147`); mlx-native DeepSeek shaders bake 256 experts, top-6, intermediate 2048, hidden 4096, 64 indexer heads and compression ratios 4/128 into threadgroup arrays and loop bounds, and the MoE map kernel has no top-3 instantiation. The unsloth GGUF stores 43 `compress_ratios` entries against `block_count = 40` (`config.rs:271` requires equality).
5. **Residency.** Every mapped tensor becomes a no-copy Metal buffer in the device residency set; a single tensor larger than `maxBufferLength` is a hard error (`src/gguf/mod.rs:1904-1935`). The Engram table is one tensor of 135–203 GB. On the M5 Max `maxBufferLength` is 80.64 GiB and the recommended working set 107.52 GiB (`docs/research/ADR-030-phase1-m5max-results.json`).
6. **Graph and cache.** The V4 graph has 6 production layer loops plus a separate joint-decode attention encoder (`joint_decode.rs:276-532`), about 50 `ratio == 4/128` predicates that mean "owns an indexer", a per-layer cache and a prefill scratch pool recycled between layers. hf2q's DeepSeek state is F32 (`ffn_forward.rs:148`); the reference runs BF16 activations. Keeping V4's per-layer cache layout for V4.1 would cost about 36 GiB of KV per 1M-token slot; source-only sharing costs about 3.1 GiB (3,200 B/token, matching the peer's row width). No synthetic attention-plus-FFN forward test exists even for 0731, and no frozen output golden protects 0731.
7. **Conversion.** The converter recognizes only `model_type == "deepseek_v4"` (`src/convert/source_reader.rs:437`), decodes MXFP4 experts to F32 (`:795-830`), round-trips every tensor through F16 before quantizing (`orchestrator.rs:224-230`), materializes direct tensors whole, has no MXFP4/IQ2/IQ3 codecs (placeholders in `src/quantize/ggml_quants/ggml_type.rs`), averages imatrix data across experts (`orchestrator.rs:1020-1037`) and writes one file. The pinned peer (`data/` peer pin file, `e15384a5`) predates `deepseek41`, so no V4.1 output could meet README's "loads in the stock peer engine" today.
8. **Serving.** The native encoder implements the 0731 format. V4.1 changes 22 encoding details, including spaced DSML tags (`<｜DSML｜ calls>`), a `<｜System｜>` token (id 128799), numeric reasoning effort 1–100 rendered after BOS, `developer` role removal, `\n\n` content-part joins, tool placement on the leading system message, and argument normalization. The unsloth GGUF's tokenizer pre-type `joyai-llm` is refused by `deepseek4/tokenizer.rs:40`. Its embedded Jinja reproduces the reference only when tool-call arguments arrive pre-parsed. Reasoning controls route only `"deepseek4"` to the DeepSeek channel (`reasoning_controls.rs:314-322`).
9. **DSpark and vision.** DeepSeek conversion drops `mtp.*`; the weight catalog rejects draft tensors; no DeepSeek vision projector exists (`src/inference/vision/mmproj.rs` supports Mlp, Gemma4v, Qwen3VlMerger and Resampler).

The 2026-12-07 re-audit changes several blockers above: `joyai-llm` and zero-padded trailing compression entries are accepted; published mlx-native 0.24.0 supplies IQ2_XXS expert kernels/CPU decoding and IQ4_XS source registration. These do not prove V4.1 geometry. Its GGUF parser also incorrectly maps wire type 17 to I16; canonical type 17 is IQ2_XS and I16 is 25. N1 corrects this before admitting affected types. Quantized conversion destinations still pass through F16, but direct F32/BF16/I32 destinations do not. Generic config parsing already reads `text_config`; V4.1-specific dtype gates, mappings, graph and cache semantics remain missing.

### Hardware

The original 128 GiB M5 Max/disk estimates and the IQ1_S peer field report motivated section M. They are historical capacity evidence, not a current host inventory or a prerequisite to the full-quality target. The owner now reports that mlx-serve serves the supplied Lossless pack well. Q1 records the actual reference host and resource limits for a matched comparison; it does not repeat a feasibility experiment merely to confirm that observation. Engram remains off-GPU. Reduced-quality M5 Max support remains separately qualified under section M.

### Current full-quality target and implementation plan

The primary target is the latest **unpruned 384-expert** 1214 checkpoint, with original FP4 experts, FP8 dense values, Engram, vision and DSpark. A lower-quality quant or pruned model MUST NOT stand in for it.

The supplied reference pack's retained snapshot inventory contains 80 root safetensors files (309,150,021,216 bytes, including draft and vision) and two original Engram source shards (203,073,077,576 bytes). Its root index contains 1,832 tensors, including 112 `language_model.mtp.*` tensors. The `omlx_deepseek_v41` metadata declares 312 MXFP8 and 129 MXFP4 modules and planar FP8-code/E8M0-scale table locations. Header/extent and inventory-size inspection is not a fresh payload-hash or whole-pack value-equivalence proof; B2 and C8a require those bindings.

mlx-serve's own V4.1 graph, `engram.zig`, `cache_codec.zig`, `decode/`, `prompt/` and `vision.zig` are design references, not dependencies to link or external processes to call. The owned hf2q conversion path remains official-source-to-GGUF; the existing Lossless pack is the served comparison artifact. Direct MLX-pack import is not silently added by architecture registration.

| Order | Deliverable | Governing work |
|---|---|---|
| 1 | Freeze latest source, working reference, numerical modes and acceptance thresholds; protect 0731 | B1–B4, B6, Q1 |
| 2 | Preserve source values, keep Engram off-GPU, produce the lossless artifact and companions | N1, N2, N6, N8, S1–S3, L1–L5, C1–C5, C8a, C9a, D1, V1 |
| 3 | Prove the owned graph, shared cache, recovery and four-agent execution | S4, G1–G6, E1–E5, E7a, E8 |
| 4 | Complete vision, DSpark and the fast served execution matching mlx-serve | V2–V3, D2–D4, G7 |
| 5 | Pass the real omp workflow, matched quality/performance and release gates; lift only the qualified profile | E6, Q2a, Q3–Q6, E7b |

The additional IQ types, reduced profiles and M5 Max release remain obligations, but are not prerequisites to this first full-quality release. N1 is narrowed to baseline storage; N3–N5 own the additional IQ registrations. C9d owns the reduced MXFP4 profile's real conversion. No issue is complete merely because one baseline capability landed.

## Decision

### Product decisions (owner; priority amended 2026-12-07)

| # | Decision |
|---|---|
| P-1 | hf2q supports the latest pinned DeepSeek-V4.1-Flash-1214 through owned official-source conversion and qualified GGUF serving. The first target is the full-quality Lossless baseline matching mlx-serve; additional Unsloth quant support and M5 Max support for the GSQ-RCO IQ1_S build named in section M remain separately qualified obligations. |
| P-2 | Weight types in scope: MXFP4, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ1_S kernels, plus the existing Q2_K–Q8_0 family. IQ1_S kernels admit UD-IQ1_S and UD-IQ2_XXS. Q1_0, Q4_1 and IQ1_M are added by R5/R6. Producing IQ1 files with `hf2q convert` remains out of scope. (Amended 2026-12-22.) |
| P-3 | The primary `deepseek41-mxfp4-lossless` profile preserves every decoded checkpoint tensor value, not only experts and Engram. Lower-quality profiles write Engram as Q8_0 (MXFP4), Q6_K (IQ3) or Q5_K (IQ2). Lossless Engram uses explicitly marked MXFP8 in the fork's type-43 layout; upstream interoperability limits are disclosed. |
| P-4 | The release imatrix for hf2q IQ profiles is hf2q-generated. The unsloth imatrix was allowed as an interim input until 2026-12-22; it does not fit the model (C7a). |
| P-5 | The DeepSeek full-forward oracle defines primitive and diagnostic correctness. Production qualification additionally matches the working mlx-serve Lossless baseline under the explicit served-execution contract below; approximate CED replay is never described as exact recovery. |
| P-6 | The full-quality release (Q6) includes text, the DSpark drafter and vision on the Q1-qualified reference-capable host. Text correctness precedes draft/vision integration. The separately qualified M5 Max release (M6) includes text and vision, without DSpark. |
| P-7 | Four-agent joint decode is required at release, matching V4's production default. |
| P-8 | 1M-token context per slot in the full-quality release (Q6), with four slots. Section M supports the context frozen in B6 from M1's measurement. |
| P-9 | Execute the full-quality target and matched mlx-serve qualification first on the reference-capable host. Do not wait for all IQ profiles, the M5 Max milestone or a historical hardware-arrival date. Builds and model runs still require the integration owner's reserved host window. |
| P-10 | The agentic serving gate uses omp, not OpenCode. |
| P-11 | The GSQ-RCO IQ1_S build named in section M, on a 128 GiB M5 Max, remains a separately supported lower-quality target after section M qualifies it. It does not precede or satisfy the full-quality release by requirement. |
| P-12 | Match or exceed mlx-serve's prefill/decode throughput and match its first-semantic-token and cached-turn latency within the B6 noise envelope, while preserving model quality, tool/vision semantics, prefix reuse and multi-agent isolation. Loading the model alone is not acceptance. |
| P-13 | Greedy non-speculative decoding is the correctness and performance control, not the production ceiling. Qualify native MTP/DSpark, compatible DFlash2-style alternatives and combined target/runtime optimizations. Under ADR-068, use the fastest correct qualified configuration automatically for its measured workload and host envelope; retain user kill switches, not permanent opt-in acceleration. |

### Defaults adopted in this ADR

The defaults below govern execution. Changing the accepted product or numerical contract requires an explicit amendment; a task becoming Ready does not claim its implementation or qualification is complete.

- **Structure.** V4.1 is a `Deepseek4Variant::{V4Flash0731, V41Flash1017}` inside `src/inference/models/deepseek4/`, resolved only from the exact `general.architecture` string; every divergent behaviour is an exhaustive `match`, and unknown strings still fail. A per-layer `LayerPlan` resolved once at load replaces the `ratio == 4/128` predicates. V4.1-only logic lives in new focused files. One binary serves both variants. Rationale: reuses the ADR-063 scheduler, joint-decode, cooperative-prefill, anchor and supervisor machinery (about 6,300 serve LOC and 673 `engine.rs` references typed on DeepSeek), follows the `Qwen35Variant` precedent and what both peers converged on (ds4 variant enum; the peer's subclass), and keeps AGENTS.md's explicit-family rule.
- **Experimental gating until qualification (historical; superseded for loading by AGENTS.md "What hf2q is for": lack of a qualification record never blocks a readable file).** `deepseek41` serving and `deepseek_v41` conversion require `HF2Q_UNSAFE_EXPERIMENTS=1` until E7b qualifies the primary profile through Q2a/Q3/Q4/Q5. Additional artifacts require their own Q2b/Q2c or section M evidence. No release advertises support merely because this ADR or an admission branch exists.
- **First milestone.** Q2a proves `deepseek41-mxfp4-lossless` with the owned drafter and projector, followed by the Q3/Q4 matched served qualification and Q6 release. Q2b/Q2c, C9d and section M qualify additional artifacts independently; they do not gate the primary profile's release.
- **Engram placement.** The table is never mapped as a Metal buffer, never joins the residency set and contributes zero resident bytes beyond a fixed staging buffer. Rows are read on the CPU with parallel `pread` on a dedicated descriptor, sorted and deduplicated per batch, decoded on the CPU into a BF16 staging buffer, and prefetched during prefill. `F_NOCACHE` is enabled: L3's paired 100 GB synthetic-table observations were faster than buffered reads for both decode and 2,048-token prefill; `docs/research/ADR-066-l3-engram-ssd-results.json` records the exact scope and source. No row cache in the first release, and no resident-table mode.
- **Type 43.** mlx-native classifies a type-43 tensor by its byte extent, defined as the distance to the next tensor's offset or to end of file, less at most one alignment unit of padding: 264 bytes per 256-wide row is fork MXFP8, 256 bytes is upstream F8_E4M3. Exactly one layout MUST match; a tensor whose extent fits neither layout, or fits both (possible for tiny tensors within the padding tolerance), fails closed unless an explicit `deepseek41.engram.encoding` marker names the layout and the marker agrees with the extent. hf2q-written MXFP8 tables always carry `deepseek41.engram.encoding = "mxfp8_e4m3_e8m0_32"`. ds4's private row layout is not accepted.
- **Shard sets.** A set is opened from its `-00001-of-NNNNN` path following the peer's validation rules (shard 0 first, `split.no` per shard, `split.count`, no duplicate tensors, `split.tensors.count` total), plus a check that no extra shard exists. The Engram shard is located by the tensor name `per_layer_token_embd.weight`. Hub-resolved sets MUST match the B2 lock's size and LFS SHA-256 per shard; a one-time SHA-256 per shard is recorded in the managed store and not repeated on every load. Local sets opened by path have no Hub identity: they load, and receipts label them `unverified-local`; this is how an unsloth Engram swap runs. Cache fingerprints include a content hash of the Engram shard, computed once per file identity, so a swapped table never reuses another table's cached state.
- **Artifact identity.** V4.1 artifacts are identified by an explicit selector (an unsloth label such as `UD-Q4_K_XL` or an hf2q profile name) plus the shard-set identity, not by `general.file_type`.
- **Conversion output.** Split sets: a metadata-only first shard, every non-Engram shard at most 50 GB, and the Engram tensor alone in its own shard. Metadata uses the upstream peer's keys plus `hash_layer_count = 0`; `tokenizer.ggml.pre = "joyai-llm"`; token 128799 marked control; a Jinja chat-template port is embedded for peer interop (validated against the reference goldens) and never executed by hf2q. The converter uses an F32 intermediate for `deepseek_v41`, never F16. Default outputs are the text set plus a paired `deepseek41v` projector; D1b adds a separately identified native DSpark `dflash` companion to the lossless production bundle. Qualified serving automatically resolves that exact compatible companion, obtaining missing approved artifacts under the normal download policy; it does not require an extra performance-enabling flag.
- **Request mapping.** Reasoning effort accepts an integer 1–100, a decimal string "1".."100", or a name: `none`/`minimal` → thinking off, `low` 50, `medium` 75, `high` 75, `xhigh` 100, `max` 100 (names follow ADR-062 D5's tiers; numbers follow `encoding.py` and deepseek-recipe); absent with thinking on → 75; bool, float and out-of-range values → 400 with `param=reasoning_effort`. ADR-062 D5's `thinking_token_budget` ceilings apply as an independent cap: by name for named efforts, and for numeric efforts 1–50 → the `low` ceiling, 51–75 → the `high` ceiling, 76–100 → no ceiling. Thinking is on by default. `developer` maps to `system` (the reference raises). Tools attach only to a leading system message (an empty one is inserted otherwise). `tool_choice` `required`/named while thinking keeps hf2q's grammar-constrained path (deepseek-recipe returns 400). Family defaults when the request omits them: temperature 1.0 and top_p 1.0 (model card); `max_tokens` 8,192 without thinking, 65,536 with thinking, 131,072 at effort 100 (deepseek-recipe; the model card's "≥ 256K" recommendation is an operator setting, not a default). Tool namespaces are deferred.
- **Feature continuity.** V4.1 MUST support native and compatible alternative speculation, GLP steering/calibration (ADR-053/054), GCD/structured output (ADR-052/056/057) and checkpoint-bound KV-grafts (ADR-059), through E8 and F1–F8. Unsupported artifacts and not-yet-qualified combinations fail explicitly during development; permanent family-wide exclusion is not completion. The retired B=4 same-position decode cohort (`decode_cohort.rs`) remains unported: joint decode is the production route and serial decode its fallback.

Flash-1214 automatic tool selection permits multiple invokes in a single
spaced DSML block by default. An explicit `parallel_tool_calls` value wins.
Required and named choices retain single-call defaults. A completed outer
block ends generation, not the first invoke inside it. This does not change
0731 or other families, or prescribe how a client schedules the tools.

Flash-1214 unary and streaming replies exclude exactly the two formatting
newlines before a spaced `calls` opener from assistant prose. Echoing that
prose with its tool calls restores the separator once and preserves the
generated prefix. Earlier prose whitespace and ordinary paragraphs remain
intact, independent of token or stream boundaries.

### Global acceptance and exclusions

The first release MUST deliver the latest full-quality `deepseek41-mxfp4-lossless` profile from owned conversion, text, DSpark and vision, four-agent execution, 1M-token context per slot, and an omp multi-turn gate with OpenAI unary/SSE compatibility, native tools, tool-result continuation, structured output and prefix reuse. Q3 and Q4 MUST establish quality and served performance against the working mlx-serve Lossless baseline. The broader program still qualifies every other admissible Unsloth quant, the reduced C8a/C8b profiles and section M; none is advertised before its own gates pass, and none substitutes for or blocks the first full-quality target.

**[Owner-approved G6 release exception](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7919609551) (2026-12-21).** For v0.1.37, accept the
proven Flash-1214 four-slot 1M admission, guarded memory accounting, retrieval and cache-recovery capability
without claiming that every B6 performance target or measurement cell passed.
Move unfinished G6 performance, measurement and robustness work to G6p–G6s in v0.1.38
(milestone 17); it MUST NOT block this release. Q4 MUST publish the measured
shortfalls, missing cells and retained failures rather than convert them to
passes. This exception changes only the release boundary for unfinished G6
work, not numerical limits, memory safety, isolation, tool correctness, Q3
agentic outcomes or the remaining F1–F8 and Q5 qualification obligations.

The first full-quality release additionally MUST pass F1–F8's feature-continuity contract. Existing 0731/Qwen/Gemma feature support and controls remain intact. A GLP vector or graft bank changes the target policy intentionally; speculative verification must follow that modified target, not silently bypass the modifier to match an unmodified baseline.

**Owner-approved minimum shipping scope (2026-12-21).** The operator directs:
"we need to get this milestone landed and release published asap -- we should
be doing the bare minimum to ensure it actually works, vanilla, and with glp
-- can skip anything else/punt them to next milestone".
For v0.1.37 this amendment overrides the earlier first-release qualification
requirements above and the broader F5/F8/Q3/Q4/Q5 release dependencies below.
The required boundary is working native Flash-1214 lossless serving, vanilla
and with the verified checkpoint-bound GLP, at four slots × 1,048,576 context
tokens per slot. Native DSpark speculative decoding MUST work together with
the verified L40 GLP on this operating boundary; a target-only GLP fallback
does not satisfy the release requirement. DFlash2 remains deferred.
Keep real unary/SSE tool calls, tool-result continuation,
prefix reuse and isolation smoke proof; shared info/load memory admission;
ordinary default execution; explicit GLP auto/override/dose/off controls;
and accurate operating documentation. Preserve the published dependency,
artifact/source identity, capacity and unsupported-profile guards.
No silent context reduction or dropped requested GLP is permitted.

Move the unfinished exhaustive F5 modifier matrix, extended F8 external
GLP qualification and Q4 matched performance work to v0.1.38 (milestone 17).
The minimum native DSpark + L40 GLP composition is not deferred.
Q3p and Q5p retain the extended agentic and release-qualification campaigns.
Those tasks MUST NOT block v0.1.37 and MUST NOT be described as passed.
Do not start another benchmark, reference campaign or exhaustive feature
matrix for this release. The normal CI, source/package integrity, signed and
notarized artifact checks and publication verification remain unchanged.
Q3, Q5, E7b and Q6 close only their explicitly reduced v0.1.37 boundaries.
Unqualified additional artifacts remain experimental.

The program MUST preserve every product boundary in AGENTS.md: Rust-owned conversion, quantization and inference; no Python, peer engine or vendor converter at runtime; hosted GGUF bytes never satisfy `convert`; downloads only through `hf-hub` or operator scripts. Python and peer engines appear only in developer parity harnesses. The program MUST NOT regress DeepSeek-V4-Flash-0731 serving.

Out of scope: any IQ1 output from `hf2q convert`; ds4's private tensor and row layouts and any ds4-produced V4.1 file (the standard-ggml ds4 DeepSeek-V4-Flash-0731 GGUF, IQ2_XXS/Q2_K/Q8_0/F16, is served under ADR-063 Q4-DS4-RACE using N-IQ2XXS, not by this ADR's V4.1 work); GPU-resident Engram tables; SSD expert streaming for 128 GiB hosts (successor watchlist); tool namespaces; executing a GGUF's embedded Jinja template; a hosted admission contract for `deepseek4` (0731); substituting untrained or cross-family draft weights. Compatible alternative drafters are in scope through D5, not silently treated as DSpark.

### Numerical contract

- **Two execution contracts.** Full-forward diagnostics use DeepSeek's pinned reference and the exact-input/tolerance rules below. Production qualification uses an explicitly versioned served profile matching the working mlx-serve baseline. B2/B6 record the actual reference binary and effective CED, attention precision, output-head, flash, DSpark, cache and sampling settings. Source defaults are evidence to inspect, not proof of the running configuration.
- **Served numerical choices.** The inspected mlx-serve source defaults CED and F16 attention on, requests 8-bit/group-64 conversion of a dense head, and leaves exact speculative-row mode off (`numerics.zig:9–15`; `deepseek_v41.zig:765–802,2067–2076`). B6 freezes each adopted hf2q choice and its quality envelope; G7 implements and proves it. Do not disable successful reference fast paths to weaken the comparator. Do not copy its request-validation bugs or describe a Lossless weight pack as proof of unchanged runtime weights.
- **CED and replay.** DeepSeek's full-forward implementation executes all backbone layers on prefill. The technical report's encoder-only prefill and last-window SWA replay are explicitly approximate; mlx-serve implements that distinction. A served CED mode MUST preserve committed global rows, track stale decoder state and pooling boundaries, and pass quality/recovery gates. Fingerprints and anchor images MUST distinguish numerical modes; exact snapshots MUST NOT be replaced silently by approximate sliced-prefix replay.

- **Reference semantics (full-forward diagnostics).** DeepSeek's `inference/model.py`, `engram.py`, `vision.py` and `image_processor.py` at the pinned source revision define V4.1. hf2q MUST reproduce its activation fake-quantization: window KV FP8 E4M3 with E8M0 scale per 32 over all 512 dims including the RoPE tail (`model.py:708`); compressed KV FP4 E2M1 with an E4M3 scale per 16 (`:761`); indexer query and key MXFP4 per 32 without Hadamard rotation (`:546,553`); attention output FP8 per 32 before `wo_a` (`:787`); and FP8 per 32 activation quantization of every linear input whose checkpoint weight is FP8 or FP4 (`:181-205`), applied by tensor class regardless of GGUF storage type. The routed-expert down-projection input is the routing-weighted activation rounded to BF16 and then FP8-quantized (`:852-853`). Candidate selection pins the newest block to +inf and returns final indices in position order (`:580,584-611`).
- **BF16 rounding points.** The reference keeps activations in BF16; hf2q keeps DeepSeek state in F32. B3 MUST enumerate every BF16 rounding point in the reference forward. hf2q MUST reproduce each rounding point that feeds a quantization, a selection (routing, top-k, candidates) or a hash, and MAY keep F32 elsewhere; each remaining F32-for-BF16 deviation is listed in B3 with its measured effect on the synthetic oracle. KV is stored as BF16 holding fake-quantized values.
- **Ties.** Top-k, candidate and routing selections break exact ties toward the lower index in both hf2q and the B3 oracle (the reference's `torch.topk` tie order is unspecified).
- **0731 regression checks.** Exercise the behavior at risk. For configuration and loading, test admission and rejection, including device fit where affected. For serving, use the served checks below. For core execution changes (forward arithmetic, kernels, dispatch or state transitions), prove correctness on the affected routes and measure performance where at risk. Do not leave a suspected regression unresolved.
- **Optional B1 comparison.** Use the full 480-observation comparison only when a change to core 0731 execution raises a specific correctness or performance question that warrants it. Record the question first. Neither touching shared files nor cutting a release triggers it. When selected, compare the candidate and pre-change main in the same reserved window on the same macOS and Metal build. Require byte-identical logits, transcripts, serialized anchor images and diagnostic per-layer dumps across the B1 corpus. Only a declared intentional arithmetic change with independent review may instead use identical greedy transcripts, logit max-abs ≤ 1e-3 and top-5 agreement. In paired interleaved runs, decode and prefill medians must not slow by more than the larger of 2% and the same-window A/A noise floor (speedups pass). The frozen golden detects drift; if investigating across OS or Metal builds, recapture the baseline with the pre-change binary on the comparison host.
- **Synthetic oracle parity.** Quantization, selection and hash kernels fed the oracle's own inputs MUST produce bit-identical outputs. Floating-point ops MUST stay within a norm-wise relative error bound expressed in BF16 rounding units. End-to-end comparisons on the B3 models are teacher-forced: per-position KL divergence and top-1 agreement within bounds. All bounds are calibrated in B3 from oracle-versus-oracle perturbation (for example a different reduction order) and frozen in B6 before the first Metal comparison.
- **Route references.** Within one declared numerical mode, joint decode is bitwise equal to serial decode; cooperative prefill is bitwise equal to solo prefill with the same chunk plan; a mixed step is bitwise equal to its solo parts. Matrix and chunked full-forward prefill use the token-serial oracle and B6 bounds. Speculative greedy tokens MUST be bitwise identical to non-speculative tokens under that same mode, including tie, grammar and stopping policy; a B6 tolerance between different engines or modes cannot excuse a speculative decision mismatch. Sampling MUST preserve the target distribution under the declared seed/policy; draft randomness is separate from target randomness and both state transitions are specified. Approximate CED is not claimed byte-identical to full-forward, nor are different engines' sampled transcripts claimed identical.
- **Real-model correctness.** Q2a runs the lossless profile's full-forward diagnostic through the B3 real-dimension, teacher-forced comparison for layers 0, 1, 2, 14, 20, 24 and 39, one resident layer at a time. G7 separately localizes served-mode numerical deviations against that diagnostic and B6's pinned plain MLX-Serve target and matched-history draft references. The oracle independently decodes the same weights, so implementation error is not confused with quantization loss. M2 applies the diagnostic rules to the IQ1_S build named in section M.
- **Real-model quality.** On the pinned unpruned Lossless pack, Q2a/Q3/Q4 MUST meet B6's numerical criteria against plain MLX-Serve and its matched-history draft reference, and preserve actual coding/tool/vision outcomes against automatic MLX-Serve. Once qualified, hf2q's lossless profile is the internal reference for additional Q2b/Q2c artifacts. Unsloth quality figures remain labelled third-party context, not thresholds. Weight-value preservation, numerical-mode differences and quantization loss are reported separately.

The [B6 thresholds](../research/adr066-thresholds.json) apply to E5, E6,
G4–G7, D3, D4, M1–M3, Q2a–Q2c, Q3 and Q4. Use the diagnostic limits for
same-input and full-forward tests and the served limits for matched runtime
comparisons. Reference observations are not candidate results. The freeze
does not require a separate timing campaign: paired reference runs supply
the noise estimate, never a discount on the throughput target.
For new served comparisons, use the [1214 reference bindings and context
fixture](../research/adr066-reference-lock.md#reproducing-the-1214-comparison)
instead of the historical primary identities and observations in the freeze.
No numerical limit changes.

For paired 1214 context timings, apply the [owner-approved reference
cache budget](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7890583213)
only to the near-1M cells: 32 GiB RAM, disk disabled. Use separate
processes for the 8K and 128K group at the frozen 2 GiB setting. Validate
settings before and after each wave and verify each client's warm reuse
against its own token ledger. Cold replays, older diagnostics and missing
reference evidence do not count as wins. This changes neither hf2q's
defaults nor the acceptance thresholds.

### Measurement and acceptance rules

Every hardware run MUST record source commit, binary SHA-256, artifact digests (every shard), mlx-native version, macOS and Metal build, and the host receipt (M1 on the M5 Max, Q1 on the M5 Ultra). Performance claims follow AGENTS.md: identical artifacts, prompts, sampling, context and batch against matched peers, warm-up, medians of at least 5 runs, and a checked-in command. The owner is the integration owner: schedules heavy builds and model loads, owns release-gate infrastructure, and assigns agent workers per area with independent agent reviewers. On any host, only one large model runtime is resident at a time. Work on the shared M5 Max follows the ADR-063/ADR-065 host-reservation rules; 0731 gate runs load the 100 GB artifact and need a reserved window.

A story closes by type:

| Story type | Closes on |
|---|---|
| Native primitive | mlx-native contract and CPU-oracle parity tests through both precompiled and runtime metallib paths; a merged and published release; verified crates.io bytes; exact pin in hf2q from a clean registry build. |
| hf2q implementation | Focused tests, including affected 0731 regression checks; the 0731 served gates (`test_deepseek4_agentic.sh`, `_structured_tools.sh`, `_cached_suffix.sh`, and E6 in 0731 mode once it exists) where shared serving code changed; synthetic parity where V4.1 behaviour changed; independent review. |
| Conversion | Byte-level tests against fixtures (unsloth metadata, ggml reference quantizers, synthetic checkpoints); receipt fields; bounded-RSS evidence. |
| Threshold or decision | A record applying stated rules to cited evidence, approved by the owner where this ADR says so, independently reviewed. |
| Hardware qualification | Receipts with identities, reproducible commands, independent verdict. |

## Repository ownership

mlx-native owns every Metal kernel, GGUF type, shard-set reader, residency filter, CPU decode helper, parity test and release. hf2q owns the variant, plan, graph, cache, Engram reader orchestration, conversion, quantizers, serving, launcher, gates, receipts and documentation. The integration owner owns release-gate infrastructure, Actions variables and the peer pin. A native change is evidence only after it is merged, released, verified on crates.io and pinned exactly in hf2q. The existing N-IQ2XXS infrastructure is reused. Baseline releases batch N1/N2/N6, S1–S3 and L1 as their real dependencies allow, followed by N8 and any G3/G7 native changes. N3–N5 and N7 extend additional quant coverage without delaying the full-quality baseline.

Published native 0.27.1 adds N8's producer-precision and layout primitives,
with frozen CPU-oracle parity through both actual compilation origins.
Its operation inventory does not admit a vision graph, preprocessing,
full-model quality or serving. The routing-witness source is unchanged;
qualification remains tied to the exact registry pin and model artifacts.

## B. Baselines, references, oracles and thresholds

### B1. Freeze the V4-0731 production-route golden

Outcome: A frozen 0731 golden covers every production route before any shared DeepSeek code changes.

Requirement: The program MUST capture a 0731 golden from current main, on production routes and on the diagnostic dump route, before G1 or G2 land.

Acceptance:

- Production routes: greedy transcripts and SHA-256 of final F32 logits for serial decode, one-shot and sequential matrix prefill, cooperative cold prefill (2 and 4 lanes), 4-lane joint decode at different positions, and a mixed step, over a fixed corpus (the agentic fixture plus prompts of 128, 2,048 and 9,000 tokens).
- Serialized anchor-image SHA-256 after prefill.
- Diagnostic route, recorded separately: per-layer state dump hashes (`HF2Q_DEEPSEEK_DUMP_LAYER_DIR`, which selects a non-production route and is refused by joint decode).
- Decode and prefill medians over 5 runs.
- Hashes, corpus, macOS/Metal build and small top-k logit excerpts are checked in; large dumps stay local; a checked-in command runs the optional 0731 comparison.

Repository ownership: hf2q.

Validation: A second capture on the same binary reproduces every hash; independent review.

Reproduction interface: `scripts/fixtures/deepseek4-golden-v1/corpus.json` binds the
token vectors; its adjacent `golden.json` contains the numerical drift oracle,
resolved routes, five-run medians, top-k excerpts and host/build identities.
`scripts/deepseek4_golden.py capture` executes both complete same-binary sweeps;
`freeze RAW_CAPTURE NEW_JSON` exports only after exhaustive raw replay, and
`check-golden RAW_CAPTURE GOLDEN_JSON` checks numerical drift, not performance.
Raw logits, anchor images, transcripts and layer dumps remain local.

The ad hoc comparison command takes prebuilt binaries and their exact JSON build
proofs; `--help` describes the receipt schemas. Each corpus/route runs five
interleaved A1/A2/B blocks, reversing arm order in alternate blocks. Frozen
timings never substitute for this same-window comparison:

```bash
python3 scripts/deepseek4_golden.py invariance \
  --model "$MODEL" --model-proof "$MODEL_PROOF" \
  --corpus scripts/fixtures/deepseek4-golden-v1/corpus.json \
  --output "$WINDOW" --timeout 1800 \
  --reservation "$RESERVATION" --reservation-session "$VOX_SESSION" \
  --baseline-binary "$BASELINE_BINARY" --baseline-source "$BASELINE_SOURCE" \
  --baseline-build-proof "$BASELINE_BUILD_PROOF" \
  --candidate-binary "$CANDIDATE_BINARY" --candidate-source "$CANDIDATE_SOURCE" \
  --candidate-build-proof "$CANDIDATE_BUILD_PROOF"
```

Reservation renewal retains the original agreed claim and authentic linked
renewals with continuous owner/session/acquisition coverage. Recovery requires
the original model proof and a stopped controller's successful five-run prefix,
sealed against retained live-controller/start and post-completion witnesses.
Recovered observations use explicitly labelled conservative interval bounds,
never reconstructed per-case timestamps; every missing A/B case still executes.
Completed invocations are checkpointed before the next starts. Timeouts cover
each invocation; the reservation and outer supervisor must cover the measured
whole-window workload rather than impose an unrelated short total deadline.

Predecessors: B4.

Priority: High.

Delivery boundary: Golden, corpus and diagnostic command merged to main.

### B2. Pin the V4.1 reference identities

Outcome: Every V4.1 oracle and source is pinned in one checked-in lock.

Requirement: The program MUST pin the source checkpoint, unsloth repository, prompt references and peer engines it compares against.

Acceptance:

- `docs/research/adr066-reference-lock.md` records the official 1214 checkpoint `1589ebaad349c28fa53ee02584ff0b48c1728522` with per-shard sizes/LFS identities and its differences from 1017; Unsloth `d84dcdef7b153330554f89c54070152486b12b8f` with every relevant member identity; `encoding.py` and its five goldens; deepseek-recipe `935817c`; the peer `74bca3950`/`3c809f443`; the Unsloth type-table fork; and ds4 `c97964b`.
- The primary served reference is mlx-serve source `83e69b6f65749c5e677364985e0c1334648226ad` and Lossless pack `460273ee9ae2d5744f580006950c7d5e2581a707`. Bind every pack member, tokenizer and Engram identity, freshly verified payload receipts, actual executable/build identity, resolved runtime modes and host settings. Header/size checks and a source checkout alone are not payload or running-binary proof.
- The lock records the type-43 layout evidence and the published Engram type per quant.
- A later revision change is a deliberate lock update with its own review.

Repository ownership: hf2q.

Validation: A script re-derives every recorded size and hash from the Hub API.

Predecessors: none.

Priority: High.

Delivery boundary: Lock merged to main.

### B3. Build the synthetic V4.1 oracle

Outcome: V4.1 correctness can be checked before real weights are loaded.

Requirement: The program MUST provide a developer-only parity harness that runs DeepSeek's reference model on CPU against small synthetic V4.1 checkpoints and real-dimension single layers.

Acceptance:

- The harness under `scripts/` runs the pinned `model.py`, `engram.py`, `vision.py` and `image_processor.py` on CPU with plain-torch stand-ins for the six tilelang kernels the model calls (`act_quant`, `fp4_act_quant`, `fp8_gemm`, `fp4_gemm`, `sparse_attn`, `hc_split_sinkhorn`), a lower-index-stable top-k, and shims for the Engram lookup and token map. Production code never invokes it.
- It provides a token-serial, teacher-forced mode (the reference itself supports only prefill from position 0 or single-token decode) and captures full per-position logits.
- Synthetic configs keep kernel-fixed dimensions (64 heads × 512, index dim 128, HC 4, window 128, top-k 512) and use exactly the S1 synthetic shapes: hidden 1024, 16 experts top-6, intermediate 512, 32 indexer heads; DSpark stages with 8 experts top-3. They have 8 layers with ratios {0,0,2,2,2,1,1,1}, a small vocabulary and Engram table, and candidate parameters small enough that level one prunes. Variants with DSpark stages and with a vision tower exist.
- Each fixture is an HF-format checkpoint (FP8/FP4 encoded as in the real source) plus oracle logits, per-layer states, hash ids, routing, top-k and candidate indices.
- The list of reference BF16 rounding points, and the calibrated bounds for the Numerical contract (from oracle-versus-oracle perturbation), are written down for B6.

Repository ownership: hf2q.

Validation: Two runs reproduce every output bit for bit; independent review of the stand-ins against `kernel.py`.

Predecessors: B2.

Priority: High.

Delivery boundary: Harness and fixtures merged to main.

### B4. Repair the 0731 release-gate identity

Outcome: The 0731 release gate runs against one canonical artifact.

Requirement: The integration owner MUST reconcile the 0731 artifact identity and the broken gate step.

The guard reads the actual `pmset -g live` representation: one tri-state
`powermode` (0/1/2), or one binary `lowpowermode` (0/1) on an active source
without High Power Mode. This follows [Apple's pmset implementation](https://github.com/apple-oss-distributions/PowerManagement/blob/d415e45501842834a280930c3eed9186544a67f0/pmset/pmset.m#L1135-L1144).
The approved admission policy is unchanged: AC automatic/high or battery
high; never low power. Missing, mixed, duplicate, malformed, unknown or
command-failed observations remain a refusal, not an inferred default.

Acceptance:

- One canonical artifact is named: independently verified SHA-256 `90c9954d671535eda2a4cd4cf138a52f7491593beea5eab3e47fa277c9871147` (107,431,343,264 B), produced by the owned Rust converter from the pinned official 0731 source. Historical runtime receipts for earlier artifact hashes do not qualify this regenerated artifact.
- The Actions variables (`vars.DEEPSEEK4_MODEL_SHA256` and path), the prompt-contract fixture and the provenance comment in `forward_support.rs` agree with it.
- The gate's call to a missing test (`:812`) is fixed and the gate passes.

Repository ownership: hf2q; integration owner.

Validation: A passing gate run receipt.

Predecessors: none.

Priority: High.

Delivery boundary: Merged to main with the gate receipt.

### B5. Pin a deepseek41-capable peer

Outcome: The pinned peer can load V4.1 GGUFs.

Requirement: The integration owner MUST bump the peer pin file under `data/` to a peer commit at or after `74bca3950` and MUST re-run ADR-033's byte-identity fixtures.

Acceptance:

- Every existing peer-compatibility fixture still passes, or each change is explained and accepted.

Repository ownership: hf2q; integration owner.

Validation: Fixture receipts; independent review.

Predecessors: B2.

Priority: Medium.

Delivery boundary: Merged to main.

### B6. Freeze V4.1 acceptance thresholds

Outcome: Every numeric pass criterion in this ADR is fixed before the evidence it judges exists.

Requirement: Before the first candidate result, B6 MUST freeze the full-forward oracle/layer bounds, served-mode quality and DSpark envelopes, prefix-reuse slack, and comparison noise rule. The full-quality target MUST match or exceed mlx-serve's prefill/decode throughput, with no regression in first-semantic-token or cached-turn latency beyond that noise envelope, at matched prompts, context, sampling and concurrency. Freeze cold 8K/128K/1M and warm-suffix cells, coding/tool/vision outcomes, and the numerical-mode adapter; an empty SSE role event is not TTFT. Section M retains its own M1-relative criteria. Any later threshold change or accepted shortfall requires an explicit owner amendment, not a post-hoc passing verdict.

For served numerical accuracy, use the pinned MLX-Serve Lossless model in
plain mode. Speculation changes the reference's numerical schedule: even
with the [same committed inputs](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7678176652),
its automatic and single-token paths can select different tokens. Apply these
rules to G7, Q2a and every consumer of the same served comparison:

- **Target and vision:** independently capture full-vocabulary, pre-sampling
  reference logits. Preserve the frozen prefill chunks, CED and attention
  settings, head, image positions, primers and cache lineage. After prefill,
  force the recorded committed IDs one at a time, with drafting and copy
  proposals disabled. Do not substitute a new free-running conversation.
- **DSpark:** compare the independently computed reference stages on that
  same committed history, with identical draft inputs and stage positions.
  Rebuild the reference draft window from its own target activations, never
  from hf2q or from tentative rows. Do not score a draft as a target token.
- **Evidence:** bind the original cases and positions, both schedules,
  binaries, adapter, weights, effective settings and control observations
  before qualification. Missing rows, unmatched histories or an unverified
  observer leave the comparison unqualified. Keep all per-case B6 limits,
  same-mode bitwise checks and rollback obligations. An hf2q self-comparison
  cannot establish reference accuracy.
- **Performance and outcomes:** the working automatic MLX-Serve configuration
  remains the opponent for speed, latency and task results. Keep every
  required control arm. Preserve the automatic-schedule logit comparison
  and its previous results as diagnostics, not a numerical release verdict.
  This amendment does not change the threshold file or grant a pass.

Reference collection deadlines are resource policies, not acceptance thresholds.
The default matrix aggregator requires one exact plan and source identity.
The separate `adr066_reference_matrix.py aggregate-compatible` command accepts
an explicit, reviewed collection contract only when the two plans differ solely
in client-request and server-stall safety deadlines. All eighteen cells and
540 requests retain their own original plans, raw observations, frozen source,
collector identities and commands. The contract pins the twelve smaller cells
to the initial plan and the six near-1M cells to the revised plan; original
per-plan identities remain visible. Approval, resource policy, guardian bytes
and a freeze preceding every revised-plan observation are retained for
`validate-compatible` replay. Missing-own sentinels, truncated completions and
failures remain outcomes, never normalized passes. Finite caps do not guarantee
completion. A complete, consistent aggregate establishes collection coverage,
not matched noise, quality or threshold acceptance; the criteria below are
unchanged.

Acceptance:

- One checked-in threshold file referenced by E5, E6, G4–G7, D3, D4, M1–M3, Q2a–Q2c, Q3 and Q4; the full-quality baseline and lower-quality compatibility arms are separate.
- Q1 records the working reference host before candidate qualification; M1 records section M's host. Actual reference measurements establish matched deltas and noise, not whether the owner's successful-serving report was true. Freeze thresholds before inspecting candidate results.

Repository ownership: hf2q.

Validation: Threshold or decision closure.

Predecessors: B3.

Priority: High.

Delivery boundary: Merged to main.

## N. Native quantized types (mlx-native)

Native loading boundary: `mlx-native` 0.27 retains each split tensor's owning
file and exposes its checked absolute range through `tensor_source`. Configure
sticky Metal-payload exclusions before loading or mapping; earlier buffers are
not revoked, and incidental shared-page bytes remain fully charged. Excluded
Engram tables remain accessible through bounded CPU row reads. These primitives
do not establish model-family loading, memory admission or serving qualification.

### N-IQ2XXS. Provide the IQ2_XXS storage type and DeepSeek-V4-Flash expert kernels

Outcome: mlx-native opens, decodes and multiplies IQ2_XXS routed experts at DeepSeek-V4-Flash shapes, so hf2q can serve ds4's DeepSeek-V4-Flash-0731 IQ2_XXS file (ADR-063 Q4-DS4-RACE). N1, N3 and N4 later extend the same type, tables and kernels to V4.1.

Requirement: mlx-native MUST parse GGML type 16 with ggml's block geometry and a CPU dequantization bit-exact against ggml, MUST hold the `iq2xxs` grid, sign and mask tables in one checked Rust source from which every Metal copy is generated, MUST provide IQ2_XXS `mv_id`, `mm_id` and tensor `mm_id` kernels with registered sources and CPU-oracle parity at DeepSeek-V4-Flash expert shapes, and MUST prove the existing Q2_K expert kernels at the DeepSeek-V4-Flash down shape.

Acceptance:

- Design approved by the operator, 2026-11-03: `docs/research/adr066-iq2xxs-subset-design.md` §3 (one type registration, one checked table source, IQ2_XXS `mv_id`/`mm_id`/tensor `mm_id` kernels; Q2_K reuses existing kernels with new down-shape parity and row-bitwise tests; Q8_0 and F16 reuse existing kernels unchanged; release and pin per §3.8).
- `GgmlType` gains IQ2_XXS (256 values, 66 bytes per block) with the frozen serde name `iq2_xxs`. Dense IQ2_XXS mv/mm report "no kernel" and return a typed error, never a panic.
- CPU dequantization matches ggml's `dequantize_row_iq2_xxs` bit for bit on seeded random blocks and on edge blocks (every scale nibble, grid index and sign index; ±0, subnormal, largest finite and ±inf scales), through a checked-in fixture whose generator records the ggml source revision and hashes. NaN scales are compared by class (NaN where ggml gives NaN), not by bit pattern.
- The `iq2xxs_grid`, `ksigns_iq2xs` and `kmask_iq2xs` tables live in one Rust module that later IQ grids join (N3). Every shader copy is generated from it and checked byte for byte, and the bytes of all three tables match pinned sha256 values of ggml's tables.
- IQ2_XXS `mv_id`, simdgroup `mm_id` and tensor `mm_id` match the CPU oracle at 256 experts, top-6, K = 4096 and N = 2048, from 1 routed row to 4,096 tokens, within bounds frozen before the first Metal run. The paired gate/up entry point works with IQ2_XXS over one shared expert map.
- `mv_id` output at m = 1..8 rows is bitwise equal to m one-row calls, through the forced `mv_id` entry at the shapes hf2q's joint decode issues: IQ2_XXS gate/up with m tokens and top-6 at K = 4096/N = 2048, and Q2_K down with 6·m routed rows and top-1 at K = 2048/N = 4096 (48 rows at m = 8, above the automatic `mm_id` threshold). This is the proof hf2q's joint decode requires.
- Q2_K `mv_id`, `mm_id`, tensor `mm_id` and the slotted down path match the CPU oracle at 256 experts, top-6, K = 2048 and N = 4096. No new Q2_K kernel is added.
- Every IQ2_XXS kernel name resolves with `MLX_PRECOMPILED_METALLIB=0`, and the capability row reports the expert routes as native.
- Microbenchmarks at those shapes recorded, including Q2_K at the same gate/up shape as the baseline.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: none. Pulled ahead of B2 by operator decision (2026-11-03). Its ggml reference is the pinned peer checkout ADR-063 uses; B2's later pin re-verifies the table hashes.

Priority: High.

Delivery boundary: A published mlx-native release pinned by hf2q for v0.1.30.

### N1. Register baseline storage types and correct wire identities

Outcome: mlx-native opens the full-quality profile and its companions with correct storage geometry, without requiring additional IQ types first.

Requirement: mlx-native MUST provide MXFP4, marked MXFP8 and F8_E4M3 parsing/CPU decoding, the type-43 extent checks under Defaults, and source registration for the required kernels. It MUST correct I16 to canonical wire ID 25 and MUST reject ID 17 until IQ2_XS is implemented by N4; no incorrect-I16 alias is retained. Existing IQ2_XXS and IQ4_XS implementations are reused.

Acceptance:

- Baseline type geometry and serde identities are frozen. Source-value-preserving BF16/F32 matrices and the existing integer/control types remain admitted.
- A type-43 tensor whose extent matches neither layout, or matches both without an agreeing marker, fails with a typed error.
- CPU decoders match the canonical formats bit for bit on seeded and edge blocks; wire-ID tests distinguish IQ2_XS=17, I16=25 and I32=26.
- Every required kernel resolves with `MLX_PRECOMPILED_METALLIB=0`; capability rows report a typed refusal until its operation is implemented.
- N3, N4 and N5 register/decode their additional IQ formats with the same checked tables and canonical IDs. Their completion is not a prerequisite to baseline admission.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: B2.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### N2. Provide MXFP4 routed-expert kernels

Outcome: MXFP4 experts run on Metal for the main model and the DSpark drafter.

Requirement: mlx-native MUST provide MXFP4 `mv_id`, `mm_id` and tensor-API `mm_id` kernels with CPU-oracle parity.

Acceptance:

- Parity at K = 5120/2304, N = 2304/5120, 384 experts top-6 and 128 experts top-3, for row counts from 1 to 4,096.
- The paired gate/up entry point works with MXFP4 over one shared expert map.
- Microbenchmarks at served shapes recorded.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: N1.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### N3. Provide IQ grid infrastructure, IQ3_XXS and IQ2_S expert kernels

Outcome: The two IQ types present in every admissible IQ/Q2/Q3 quant run on Metal.

Requirement: mlx-native MUST register and CPU-decode IQ3_XXS and IQ2_S with canonical block geometry, extend N-IQ2XXS's checked Rust/Metal tables, and provide their `mv_id`, `mm_id` and tensor `mm_id` kernels with CPU-oracle parity.

Acceptance:

- Grids (`iq2xs`, `iq2s`, `iq3xxs`, `iq3s`, `iq1s`) are added to N-IQ2XXS's single checked source (which already holds `iq2xxs`, signs and masks), generated into the shaders and verified against ggml.
- Parity and microbenchmarks at V4.1 expert shapes.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: N1, N-IQ2XXS.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### N4. Provide IQ3_S and IQ2_XS expert kernels and V4.1-shape IQ2_XXS parity

Outcome: Every IQ2/IQ3 expert type used by the admissible quants runs on Metal.

Requirement: mlx-native MUST register and CPU-decode IQ3_S and IQ2_XS (wire ID 17) with canonical geometry and provide their expert kernels with CPU-oracle parity. It MUST prove the existing IQ2_XXS kernels at V4.1 shapes, not add a second implementation.

Acceptance:

- Parity and microbenchmarks at V4.1 expert shapes for IQ3_S, IQ2_XS and IQ2_XXS.
- Together with N2, admission of UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S and UD-Q3_K_XL needs no further weight kernel.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: N3.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### N5. Provide IQ1_S expert kernels

Outcome: UD-IQ1_S and UD-IQ2_XXS (whose 20 gate/up tensors in 10 layers are IQ1_S) run on Metal.

Requirement: mlx-native MUST register and CPU-decode IQ1_S with canonical geometry and provide its `mv_id`, `mm_id` and tensor `mm_id` kernels with CPU-oracle parity.

Acceptance:

- Parity and microbenchmarks at V4.1 expert shapes.
- Together with N-IQ2XXS and N4 (IQ2_XXS at V4.1 shapes) and N6 (IQ4_NL Engram rows), admission of UD-IQ1_S needs no further weight kernel.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: N3.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### N6. Provide Engram row decoding

Outcome: hf2q can decode any admissible Engram row on the CPU.

Requirement: mlx-native MUST expose a public CPU API that decodes arbitrary rows of a 256-wide table in MXFP8 (fork 43), F8_E4M3, Q8_0, Q6_K, Q5_K, IQ4_NL and BF16 to BF16, with 64-bit row offsets.

Acceptance:

- Bit-exact against ggml's dequantization and, for MXFP8, against DeepSeek's `e4m3 × 2^(e8m0-127)` lookup.
- Throughput measured for a 2,048-token batch (98,304 rows).

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: N1.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### N7. Tune expert kernels on the M5 Ultra

Outcome: Expert and attention matvec kernels are tuned at served shapes on the target host.

Requirement: The program MUST evaluate fused decode kernels (gate/up pair with SwiGLU, down projection fused with the top-k sum), an exact MXFP4 half-precision lookup, small-M prefill tiles, `expert_mm_threshold` tuning and the Q8_0 attention matvec path, and MUST adopt a change only when it is bitwise equal to the route it replaces and a paired A/B on the M5 Ultra shows a decode or prefill gain larger than the A/A noise floor.

Acceptance:

- One decision record per evaluated change with its paired receipts.

Repository ownership: mlx-native kernels; hf2q measurements.

Validation: Native primitive closure plus measurement receipts.

Predecessors: N2, N4, Q1, Q2a.

Priority: Medium.

Delivery boundary: Released and pinned in hf2q.

### N8. Provide the vision encoder's native kernels

Outcome: Every operation of the DeepSeek V4.1 vision encoder has a Metal route.

Requirement: mlx-native MUST provide, or record as already present, kernels for the ViT and aligner operations named in V2 at their real shapes.

Acceptance:

- An inventory of each V2 operation against existing mlx-native vision kernels; CPU-oracle parity for every new kernel.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: V1a.

Priority: Medium.

Delivery boundary: Released and pinned in hf2q.

## S. Shape-generic DeepSeek kernels

### S1. Parameterize the existing DeepSeek kernels without changing 0731

Outcome: DeepSeek kernels accept V4.1, DSpark and synthetic shapes while the 0731 pipelines are unchanged.

Requirement: mlx-native MUST support the shape set {0731; V4.1 main: 5120 hidden, 384 experts top-6, intermediate 2304, 32 indexer heads; V4.1 DSpark: 128 experts top-3; synthetic main: 1024 hidden, 16 experts top-6, intermediate 512, 32 indexer heads; synthetic DSpark: 8 experts top-3} for MoE routing, the selection witness, the index sanitizer, SwiGLU, weighted reduce, the MoE map kernel (including top-3), indexer score heads, tiles and ratio, and the compressor (ratio 2 without overlap or APE). V4.1 behaviour MUST use new entry points or instantiations; the existing 0731 kernels MUST NOT gain switches.

Acceptance:

- The 0731 instantiations are generated from source that is byte-identical after preprocessing, and their compiled function hashes match the pre-change build on both the precompiled and runtime-compile paths.
- Existing `tests/deepseek_*` pass unchanged; new tests cover every other shape in the set against CPU oracles.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: none.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### S2. Provide V4.1 activation-quantization kernels

Outcome: Every reference fake-quantization point has a Metal kernel.

Requirement: mlx-native MUST provide, as new entry points, FP8 E4M3/E8M0 block-32 quantization over the V4.1 widths (window rows of 512, attention-output groups of 4,096, and linear inputs of 1,280, 2,304, 5,120, 6,144, 8,192 and 15,360), MXFP4 per-32 quantization without Hadamard, and FP4 E2M1 with an E4M3 scale per 16 for compressed KV, each matching `kernel.py` given BF16 inputs.

Acceptance:

- Bit-exact against the B3 stand-ins on identical inputs, including amax floors and rounding.
- The existing 0731 MXFP8 (block 64 over 448) and Hadamard-MXFP4 entry points are unchanged.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: S1, B3.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### S3. Provide candidate selection and Engram gate kernels

Outcome: The two V4.1-only graph operations have Metal kernels.

Requirement: mlx-native MUST provide (a) level-one candidate selection: per-block max over 8 positions, the newest block pinned to +inf, top-2,048 blocks with lower-index tie-break, and the level-two mask; and (b) the Engram gate: per-lane normalized dot product, signed-square-root sigmoid gate and the add into all 4 hyper-connection lanes (`model.py:328-365`).

Acceptance:

- Candidate indices bit-identical to the oracle on identical scores, including ties, at up to 1M positions (131,072 blocks).
- Gate output within the B6 bound.

Repository ownership: mlx-native.

Validation: Native primitive closure.

Predecessors: S1, B6.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### S4. Prove V4-0731 unchanged after parameterization and plan refactor

Outcome: The shared-code changes V4.1 needs are proven inert for 0731.

Requirement: Prove 0731 behavior after the S1 pin bump and the G2 refactor with the hosted, Metal, real-artifact and served checks below.

Acceptance:

- Hosted checks: `cargo check --locked --all-targets --all-features`; `cargo test --locked --bin hf2q deepseek4` with CI skips; mlx-native `tests/deepseek_*`.
- Metal synthetic tests without skips, including the G2 0731 plan-table test; the 5 ignored real-artifact tests, one at a time.
- The 0731 served gates.

Repository ownership: hf2q.

Validation: Independent verdict on the receipts.

Predecessors: B1, B4, S1, G2.

Priority: High.

Delivery boundary: Receipts merged with the pin bump.

## L. Loading, identity and admission

### L1. Read shard sets and exclude tensors from residency

Outcome: mlx-native opens a split GGUF set as one logical file and can leave named tensors unmapped.

Requirement: mlx-native MUST merge a shard set behind the existing `GgufFile` API when opened from shard 1, MUST validate it with the rules under Defaults, MUST plan mappings per shard, and MUST let callers exclude tensors from mapping and residency.

Acceptance:

- Metadata comes from shard 0; each tensor records its shard; a shard with zero tensors is valid.
- Typed errors for a non-first entry shard, wrong `split.no`, missing or extra shards, duplicate tensor names and a tensor total different from `split.tensors.count`.
- An excluded tensor is never wrapped as a Metal buffer, never joins the residency set and is reported separately by the storage plan.

Repository ownership: mlx-native.

Validation: Native primitive closure, with fixtures built from the real unsloth shard-1 metadata and synthetic body shards.

Predecessors: N1.

Priority: High.

Delivery boundary: Released and pinned in hf2q.

### L2. Load local split sets in hf2q

Outcome: `hf2q info` and `hf2q serve --model <shard-00001>` handle split sets with the Engram table excluded from residency.

Requirement: hf2q MUST accept split sets wherever it accepts a local GGUF path, MUST exclude `per_layer_token_embd.weight` through L1, and MUST compute resident bytes from the storage plan.

Acceptance:

- `info` reports each physical shard's tensor-data and planned body/Engram ranges, summed file storage, page-rounded resident body storage and excluded logical Engram bytes. Static planning reports its host-page geometry without initializing Metal or claiming a device buffer limit. Local-path identity is labelled `unverified-local`.
- The model id strips the canonical `-NNNNN-of-NNNNN` suffix in info, runtime family loaders, retained-path fallback and local pool keys.
- Every resident-byte site uses the native body-storage plan rather than any first-shard or aggregate file-size floor: `HotSwapManager::{resident_bytes_for,retained_bytes_for}`, diagnostic activation in `src/serve/api/control.rs`, startup text-load reporting in `src/serve/mod.rs`, route-policy admission in `src/serve/dflash2_policy.rs`, and Gemma's fixed batched-prefill route budget. `src/serve/api/local_artifacts.rs` validates the storage plan while preserving file sizes/digests as artifact-integrity authority, never as resident-byte estimates.
- Launcher preflight consumes the same native static report, sums all shard storage and excludes Engram from the resident-body memory guard. Missing, extra, duplicate, mismatched and non-first shard entries fail before admission. Metadata-only `deepseek41` info reports a rejected serve verdict until its inference graph is independently admitted and qualified; inspection is not serving qualification.
- Unbound local split projectors retain normal compatibility checks. The projector fingerprint uses SHA-256 over the domain `hf2q\0unverified-local\0gguf-split-content\0v1\0`, the little-endian u64 member count, and each ordered member's little-endian u64 ordinal and byte length plus its 64-byte lowercase-hex full-file SHA-256. Single-file identity remains its exact file SHA-256. This local fingerprint is not Hub or receipt authority and is never compared to a legacy `hf2q.mmproj_sha256` file binding. Single-file managed receipts and transactional pair bindings presented with split artifacts fail closed with a typed identity-kind mismatch. Static info does not hash an unbound local set. Serving does not hash it either: V4.1 names its saved conversations after the retained files (header bytes, size, inode, modification and change times of every shard), so a start costs no full read. Any write or replacement gives a new name; a copy starts cold. The device number is left out because macOS may change it at a restart.
- Fingerprints hash native 0.27.2's exact retained shard descriptors, including metadata-only members, rather than reopen descriptive paths. Descriptor-only stability is sufficient for unverified runtime/cache identity; file/receipt authority retains its existing namespace checks. Same-length pathname replacement must never make a fingerprint describe different sources from tensor loading.

Repository ownership: hf2q.

Validation: hf2q implementation closure with synthetic split sets and the real unsloth shard-1 metadata.

Predecessors: L1.

Priority: High.

Delivery boundary: Merged to main.

### L3. Read Engram rows from SSD

Outcome: Engram contributions for any decode or prefill batch are produced from the table on disk, with bounded memory.

Requirement: hf2q MUST produce, for each batch, the BF16 Engram rows the reference would gather, reading the table from disk as described under Defaults and decoding through N6.

The owned `deepseek4::engram` consumer binds the serialized compressed-token
hash geometry to the excluded table's retained descriptor. Each sequence keeps
only its three-token lookback; failed reads and cancelled/dropped prefetches
join every reader without publishing prepared hash history. Sorted, deduplicated
parallel `pread` uses N6's resolved-layout BF16 decoder, not a second codec or a
table mapping. A chunk is at most 2,048 tokens; its fixed staging/metadata and
worker-stack charges are exposed separately from allocator/runtime bookkeeping.
These primitives do not admit the V4.1 graph or certify a whole-model load.

`scripts/generate_adr066_engram_hash_oracle.py` reproduces frozen hash IDs with
the pinned official Torch forward and complete pinned metadata-only first shard.
`scripts/generate_adr066_engram_io_fixture.py` writes the benchmark's 100 GB
physical BF16 table (a smaller `--bytes` spike remains explicitly labelled).
The ignored `materialized_table_decode_prefill_and_native_layer_overlap` case
records paired buffered/`F_NOCACHE` observations, independent row-value checks,
and completed physical reads during actual native BF16-weight linear layers.
Its synthetic layer scope is not a trained-model or served-performance claim.

Acceptance:

- Hash ids equal `engram.py` exactly for synthetic and real metadata, including look-back stops at sequence start and at image (DEAD) positions.
- Gathered rows equal an independent decode of the same rows.
- Staging memory has a fixed bound that admission (L4) reads; the table adds no resident bytes.
- Measured with a synthetic 100 GB-class table: decode-step latency and 2,048-token prefill throughput, with `F_NOCACHE` and with buffered reads; prefill reads overlap layer execution.
- Cancellation of an in-flight prefill leaves no reader running.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: N6, L1.

Priority: High.

Delivery boundary: Merged to main.

### L4. Refuse loads that do not fit

Outcome: A V4.1 load that cannot fit is refused before tensor mapping, with every term named.

Requirement: hf2q MUST refuse a load when resident body bytes + expanded norms + planned KV for the configured slots and context + prefill scratch high-water + Engram staging + reserve exceeds either `recommendedMaxWorkingSetSize − currentAllocatedSize` or `hw.memsize` minus an OS reserve.

Acceptance:

- One shared check serves `info` (as a report), serve load and hot-swap.
- The V4.1 KV estimate uses the shared-source layout, not the 0731 constant (`src/serve/info.rs:243-253`).
- The scratch high-water term is measured for 0731; for V4.1 it is a stated provisional bound from the synthetic model and the cache plan, replaced by the M2 measurement on the M5 Max and the G6 measurement on the M5 Ultra.
- hf2q never sets `iogpu.wired_limit_mb`; when the configured working set is the binding term, the report states it and names the limit needed (UD-IQ1_S on a 128 GiB M5 Max needs a limit above its 114 GiB resident body plus KV, scratch and staging).

Repository ownership: hf2q.

Validation: hf2q implementation closure; the 0731 artifact is still admitted.

Resource reports distinguish observed pool high-water from a source-derived
retained-history bound. The 0731 calibration in
`docs/research/ADR-066-l4-0731-scratch-results.json` executed genuine cold and
retained-prefix histories through 524,288 tokens, up to four slots and 2,048
aggregate prefill rows, on the Q1 host with published mlx-native `0.27.2`.
Observed maxima were 8,504,873,792 bytes of prefill pool and 1,209,588,048 bytes
of decode pool. The raw receipt SHA-256 is
`4ddd2a43087f28e50109810796ef5e7d1de169690e56f2ea06d9990b3211a97c`.
These observations are neither arbitrary-history maxima nor measurements of
eight slots, 1M context or a 4,096-row profile. The report names a separate
checked source bound over all retained power-of-two pool generations and the
nonpool graph, output/logit, recovery-snapshot, cache-growth and bootstrap
owners. Structural coverage of a larger envelope does not qualify its quality
or performance.

Load and hot-swap must use the same actual Metal context for the capacity
sample and weight mapping. The final decision and enlarged loading promise
are one ledger transaction: exclude exactly the incoming reservation, charge
every other promise in full (including materialized, loading, tearing-down
and stranded engines), preserve all previously promised components, and grant
no credit by rewriting the device's recommended/current allocation values.
An error leaves the original promise intact. This check does not alter the
independent unsupported-graph or unsafe-experiment gates.

The default 0731 source recipe excludes GLP, grafts, persistent-KV ownership,
diagnostic graphs, nondefault prefill grouping and expert-union allocations.
Those existing 0731 routes retain their established generic admission and
cannot receive the default profile's fit verdict; incomplete reports remain
unavailable and impossible known terms are refused. This does not introduce
the hosted 0731 contract excluded above. Static load reserves do not purport
to bound arbitrary grammar/container complexity or indefinitely accumulated
logprob results; request-level ownership needs its own bound.

Predecessors: L2.

Priority: High.

Delivery boundary: Merged to main.

### L5. Identify and resolve shard-set artifacts

Outcome: Unsloth labels and hf2q profile names select V4.1 artifacts, locally and from the Hub.

Requirement: hf2q MUST identify V4.1 artifacts by selector plus shard-set identity in the Hub resolver, managed store, pool keys, kv-persist keys and cache CLI, and MUST verify Hub-resolved sets against the B2 lock.

Acceptance:

- `hf2q serve unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q4_K_XL` resolves to the exact shard list; two UD quants with the same `general.file_type` never share a key.
- Hub artifacts carry ordered (filename, bytes, LFS SHA-256) lists; set identity is the SHA-256 over that list.
- Local sets carry `unverified-local` identity in receipts.

Implementation boundary (2026-12-09):

- Explicit publisher/local profile selectors stay distinct from `general.file_type`. Managed model, pool, recovery-anchor and KV-cache identities include the profile and complete ordered set; identical payloads under different local profiles do not alias.
- Hub set receipts retain every ordered repository-relative filename, byte length and LFS SHA-256. The domain-separated catalog commitment is not a fabricated single-file digest. The pinned V4.1 repository must match B2; generic retrieval authenticates its descriptor against canonical immutable Hub metadata before using cached or downloaded payloads.
- Local declarations remain `unverified-local`, including after managed publication and restart. Missing, changed, partial or ambiguous selected sets fail closed; unrelated complete artifacts remain discoverable. Cache listing and clearing preserve the whole-set/profile boundary and legacy single-file behavior.
- Serving a known-unqualified Hub set reports its exact catalog without downloading bulk weights. Explicit retrieval can publish a fully verified set, but neither a downloaded set nor a local declaration gains V4.1 runtime admission. L6/M5 remain separate qualification gates.

Evidence: runtime `6aefd9a1667a8beb11fa0bdeee9b5e55e2dcdecc`, published native `0.27.2`, passed 311 focused source checks, 303 clean-archive consumer checks and four actual 0731 renderer/tokenizer fixtures. A real three-member Hub set (1,107,409,792 bytes) passed Rust retrieval, independent payload hashes, fresh-process reuse and offline resolution with correct runtime refusal. The exact archive also passed the canonical 0731 PTY, structured tools, cached-suffix overlap/cancellation/recovery and frozen agentic unary/SSE/tool-result consumers. These prove L5 resolution and preserved 0731 behavior, not V4.1 inference, model quality, full four-family qualification or release publication.

Repository ownership: hf2q.

Validation: hf2q implementation closure with recorded Hub fixtures.

Predecessors: L2, B2.

Priority: Medium.

Delivery boundary: Merged to main.

### L6. Admit `deepseek41` as a hosted architecture

Outcome: Hosted V4.1 artifacts pass a bounded admission contract before download completes.

Requirement: hf2q MUST add a `deepseek41` hosted admission contract over the merged shard view.

Acceptance:

- The contract checks split keys, every V4.1 metadata key and consistency rule, the exact tensor catalog, per-tensor executable capability, the Engram type and size against the B2 lock, and resource admission (L4).
- `deepseek4` remains without a hosted contract.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: L4, L5, E7a.

Priority: Medium.

Delivery boundary: Merged to main.

### L7. Show truthful loading and warmup progress

Outcome: The operator can distinguish actual startup work from an opaque elapsed loading/warmup timer.

Requirement: For corrective v0.1.38, replace the reported 2m41s opaque wait with the actual current stage, completed work where measurable, and age of the last real progress update. Unknown work totals or remaining time MUST be left out, never guessed (changed 2026-12-23; they were shown as "unknown" before); elapsed time, heartbeats and invented percentages MUST NOT masquerade as completed work.

Acceptance:
- Direct serve and owned-chat startup show real stage transitions and measured completed work when available, including loading and warmup, and never drop the real Flash-1214 `TextLoad` event because its quant is `MXFP4_MOE`.
- Work without measurable progress shows no total or remaining time and exposes the age of the last real progress event; readiness is not announced before the actual ready event.

Repository ownership: hf2q.

Validation: Observe the actual direct-serve and owned-chat startup interfaces with the real Flash-1214 artifact through stage changes and a period without new measurable work; bind displayed stage/count/age to producer events. `src/serve/startup_progress.rs` is the existing structured telemetry contract. Use focused checks and the operator-authorized startup window, not a new benchmark or model campaign.

Priority: Medium; parallel but secondary to Q7.

Delivery boundary: Reviewed implementation and focused evidence merged to main; Q8's final candidate acceptance establishes shipping inclusion.

## G. V4.1 graph and cache

**Layout decision (G3, 2026-12-12).** Use a group slab, not a new two-buffer
attention kernel. Each group places its private 128-row windows before a
single compressed history. Sparse indices address both in the existing native
gather. Index refreshes do not duplicate KV or index-key storage. The four
sources (2, 8, 14, 20) cost 3,360,710,656 bytes per 1,048,576-token slot
including all verifier windows and pending pairs. Three optional draft
windows add 393,216 bytes. Forward scratch is separate.

On the Q1 M5 Ultra, `cargo test --release --locked --bin hf2q --
group_slab_sparse_gather_microbench --ignored --nocapture --test-threads=1`
compared one shared append with private copies for layers 20, 24 and 39
at context 1,024 (128 window + 512 sparse rows per query). The gathered
rows and BF16 outputs matched exactly. After warm-up the nine-trial median
GPU time for all three queries was 481.475 µs shared versus 493.406 µs
duplicated. This measures the existing kernel, not an unimplemented kernel
or end-to-end throughput. No native release is needed for this layout.

### G1. Add the V4.1 variant, configuration and tensor catalog

Outcome: hf2q parses and validates a `deepseek41` GGUF into a V4.1 model description.

Requirement: hf2q MUST add `Deepseek4Variant::V41Flash1017`, selected only by `general.architecture = "deepseek41"`, with its own key prefix, validation and exact tensor catalog.

Acceptance:

- V4.1 validation requires `hash_layer_count == 0`, ratios ∈ {0, 1, 2}, `compress_ratios` of length `block_count` plus trailing DSpark zeros, consistent KV/index/candidate sources, Engram layout and token map.
- The catalog has no hash tables, APE, per-layer indexer compressor or `output_hc_*`, and adds `indexer.attn_k`, `indexer.k_norm`, `engram_kv`, `engram_gate`, `exp_probs_b_vl` and `per_layer_token_embd`; compressor and indexer tensors exist only on source layers; Q8_0 and BF16 compressor/indexer weights are both accepted.
- The tokenizer accepts pre-type `joyai-llm` and asserts 128799 and 129264 are atoms.
- 0731 parsing is unchanged.

Repository ownership: hf2q.

Validation: hf2q implementation closure with the real unsloth metadata and synthetic catalogs.

Predecessors: N1, B1.

Priority: High.

Delivery boundary: Merged to main.

### G2. Replace ratio predicates with a resolved layer plan

Outcome: Every per-layer DeepSeek decision comes from one plan.

Requirement: hf2q MUST resolve a `LayerPlan` per layer at load (attention kind, compressor kind, KV owner, index role, candidate role, Q-norm, HC pre-mix source, quantization points, Engram slot) and MUST replace every `ratio == 4/128` and `0|4|128` predicate with plan queries.

Acceptance:

- A test asserts the full 0731 plan table.
- No `_ =>` arm hides V4.1 behind V4 semantics.
- Hosted and synthetic DeepSeek tests pass. (The 0731 regression proof is S4.)

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: G1, B1.

Priority: High.

Delivery boundary: Merged to main.

### G3. Build the shared-KV cache

Outcome: V4.1 cache state costs about 3.1 GiB per 1M-token slot and supports growth, snapshots and anchors.

Requirement: hf2q MUST allocate a 128-row window per layer and compressed and index-key rows only per KV source, MUST carry ratio-2 compressor state for sources 2, 8 and 14, and MUST hold cross-layer data (top-k indices, candidate masks, the lagged pre-mix, shared rows) in a per-forward arena outside the per-layer scratch pool.

Acceptance:

- The layout is chosen in this story between group slabs (no kernel change) and two-buffer attention kernels (a native change released per the batching plan), with measurements, and recorded by amendment.
- Growth, migration, prefix plan checks and serialization work for both variants.
- V4.1 anchors use a new image version (new magic, per-source sections, a fingerprint covering variant, KV/index/candidate topology, compression schedule, Engram layout, Engram artifact identity and the file identity of the model's shards); 0731 anchor images stay byte-identical.
- The fingerprint includes the effective served numerical profile (CED/replay, attention precision, output head and draft policy). Exact windows, pending ratio-2 KV/score pools, mapped Engram history including image boundaries, and draft state survive serialization and rollback; an approximate replay image has a distinct contract.
- A new hostile-fill proof covers the per-forward arena.
- Per-slot bytes at 1M tokens are reported by the plan.

Repository ownership: hf2q; mlx-native if two-buffer kernels are chosen.

Validation: hf2q implementation closure.

Predecessors: S4.

Priority: High.

Delivery boundary: Merged to main.

### G4. Run the single-slot V4.1 forward pass

Outcome: Serial decode, matrix prefill and flash prefill produce reference-correct V4.1 logits.

Requirement: hf2q MUST implement the V4.1 forward pass: Engram injection before layers 1 and 14 on the 4-lane stream; HC pre-mix carried across sublayers from an identity seed; no per-head Q norm; every Numerical-contract quantization and BF16 rounding point; ratio-2 gated and ratio-1 projection compressors on sources with `compress_rope_theta`; shared index keys and top-k; two-level candidates; 384-expert MoE without hash routing; and the head collapsed with the carried pre-mix (`forward_logits` takes the pre-mix).

Acceptance:

- Synthetic parity against B3 within B6 bounds for one-shot prefill, chunked prefill across chunk boundaries and serial decode, using fixtures converted by `hf2q convert`.
- Per-op parity at real V4.1 dimensions.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: G3, S2, S3, L3, B3, B6, C2, C3, C4, N2.

Priority: High.

Delivery boundary: Merged to main (serving stays closed until E7a).

### G5. Extend cooperative prefill, joint decode and mixed steps to V4.1

Outcome: V4.1 runs the four-agent production paths.

Requirement: hf2q MUST implement V4.1 in the cooperative cold-prefill cohort, the joint decode attention encoder and mixed steps, with per-row top-k, candidates, pre-mix and Engram history.

Acceptance:

- Route references hold on the synthetic fixtures: joint decode bitwise equal to serial decode; cooperative prefill bitwise equal to solo prefill with the same chunk plan; mixed steps bitwise equal to their solo parts; the existing isolation tests ported to V4.1.
- The joint-route proof covers the V4.1 tensor types.
- Joint decode is the V4.1 default; serial decode is the fallback.
- ADR-065 F1's DeepSeek arena changes are merged first or rebased onto this story by agreement of the two owners.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: G4.

Priority: High.

Delivery boundary: Merged to main.

### G6. Serve 1M-token context

Outcome: Four 1M-token slots of the primary lossless profile are admitted and correct within the documented envelope on the Q1-qualified host. The owner accepts the current G6 capability for v0.1.37; unfinished performance, measurement and robustness work is retained under G6p–G6s for v0.1.38.

Requirement: hf2q MUST support 1,048,576 tokens per slot with four slots, including YaRN at full length, cache growth to 1M and indexer prefill tiled for long context.

Acceptance:

- L4 admits four 1M slots for `deepseek41-mxfp4-lossless`, using its measured scratch high-water. Additional profiles repeat resource/context qualification before being offered; they do not delay this proof.
- Long-context retrieval tests at 512K and 1M pass within the documented envelope. Retain the separate original distractor-copy outcome under G6s; do not describe every robustness case as passed.
- Report measured cold 1M time to first semantic token, cached-suffix time to first token and decode rate with their source-bound outcomes. Under the owner-approved v0.1.37 exception, unmet bounds and missing measurements remain open in G6p/G6q, not passing G6 results.

`scripts/adr066_replay/long_retrieval.py` defaults to streaming. For a
separate block-verification control, set `HF2Q_DEEPSEEK_OMP_TRACE_UNARY=1`
alongside the private `HF2Q_DEEPSEEK_OMP_TRACE` path on the Flash-1214
server and use `--unary` on both capture and replay. This records prompt
and committed token IDs for unary chat too; keep the file private and
leave the flag unset for E6's stream-only ledger. Compare answers,
committed IDs and restored prefixes with the
plain arm. Neither a loaded draft nor a passing retrieval test establishes
speculative execution: check nonzero proposals and multi-row verification
in the corresponding server trace. Neither transport qualifies B6 speed.

For a text suffix that rewrites the prompt header, retain the encoder
recovery rows at the prompt boundary even when the final chunk runs the
full decoder rather than replaying its window. The near-1M prompt ends
with 255 such rows before its last token. Reuse still requires a matching
prefix and enough new rows to rebuild the decoder and draft windows.
Do not change the cold chunk widths to manufacture a cache hit.

**Capacity and route rule (R12, 2026-12-22; supersedes the four-slot policies
below as admission rules, which remain the measurements behind it).** `hf2q info`
and the loader share one calculation, for any file with the Flash-1214 shape.
The fast graph needs a GPU whose fast kernels mlx-native accepts (today the
`Apple M5` family) and an available Metal tensor API (macOS 26.2 or later);
otherwise the plain graph runs with portable kernels. Memory size and the exact
chip do not select a route. A chip other than the M5 Ultra and M5 Max is
announced as untested at startup. Prompt groups above 2,048 rows still need the M5 Ultra,
because mlx-native 0.29.50 accepts those kernels only there.

- Pass scratch: 1,310,720 B per row, plus an index tile of 3 KiB per context
  token rounded up to a power of two. This bounds the measured passes: at 1M,
  5.9 GB reserved against 3.28 GB measured at 2,048 rows, and 14.0 GB against
  10.28 GB at 8,192. With more than one slot a second, joint pass is charged
  for the overlapping previous transaction. Slot arenas, recovery cuts, vision,
  the drafter, GLP and grafts are charged separately.
- The former 24 GiB load allowance was the packed second copies of tensors.
  They are charged as resident weights, from the tensors of the file. The stored
  form of a replaced matrix is not mapped, so it is not charged.
- OS reserve for both graphs: one sixteenth of memory, at least 22 GiB. Before
  2026-12-27 the served graph kept a sixteenth, at least 20 GiB, and the plain graph 20%.
  With 20%, a 128 GiB Mac refused ISTA-DASLab IQ1_S on the plain graph even at
  one slot and 512 tokens: 110.7 GB needed, 110.0 GB allowed.
  20 GiB missed section M's rule on the M5 Max (macOS 27.3, 2026-12-27): on the
  served graph at 512K and one slot, 115.1 GB, 56 pages (0.9 MB) went to swap in
  the second in which hf2q took 4.6 GB for the first prompt. The same size had
  passed a check of one minute before that.
  22 GiB met the rule on the same Mac and day, commit 17fda24ec, at the sizes
  hf2q chooses there. Each graph worked for 30 minutes, one conversation at a
  time; swap did not grow and memory pressure was normal in every sample, one a
  second. All hidden codes were found and all coding tasks passed their tests.

  | | served graph | plain graph |
  |---|---|---|
  | chosen size | 256K, one slot | 128K, four slots |
  | planned need, limit 113.8 GB | 113.5 GB | 113.0 GB |
  | most wired memory above the start | 112.7 GB | 111.1 GB |
  | left below the limit | 1.16 GB | 2.68 GB |
  | longest prompt | 246,839 tokens | 60,684 tokens |
  | coding tasks | 34 | 4 |
  | least free memory | 0.14 GB | 0.12 GB |
  | least free memory and file cache | 7.9 GB | 8.3 GB |

  The margin is thin: free memory and file cache were no larger than in the run
  that missed (0.85 and 9.1 GB). Not proven: four full conversations on the
  plain graph. This file has no restore points and no drafter on that Mac.
- UD-Q4_K_XL with its drafter at 1M and four slots needs 361.0 GB of 515.4 GB.
  Measured 2026-12-23 on the M5 Ultra with four concurrent prompts of 239,000
  tokens: all wired memory on the host, other programs included, peaked at
  353.6 GB. Four of four hidden numbers were found and swap did not grow.
- If the defaults do not fit, hf2q tries contexts of 512K, 256K and 128K at the
  chosen slots, then the same contexts at two slots and at one. If none fits it
  repeats this with the file's own dense matrices instead of the packed copies,
  and only then without drafting. Contexts below 128K are the last resort, down
  to the graph's minimum. Values the user set are never changed, and an explicit
  `dspark` is refused only after the stored matrices were tried too. Every
  reduction is printed. ISTA-DASLab IQ1_S on a 128 GiB Mac then gets one slot at
  256K for 113.5 GB, below the 113.8 GB budget and the 115.4 GB Metal limit.
- Why stored and not packed on that Mac, measured on the M5 Ultra without a
  drafter: packed decodes 43-45 tok/s and wires 129.6 GB in all, stored 39-43
  tok/s and 116.4-116.8 GB. The packed form takes 3 bytes per weight, not one,
  because long prompts read BF16 and single tokens read MXFP8. The drafter
  needs 8.5 GB more and does not fit either way.
- The fast and the plain graph do not give the same greedy text on this file:
  three of four answers part within 75 to 310 characters, both coherent. They
  use different attention and head precision.
- A model larger than the default pool budget (80% of memory) loads alone if it
  fits. Only a budget set with `HF2Q_POOL_BUDGET_BYTES` refuses it.
- `HF2Q_POOL_BUDGET_BYTES` limits loaded weights, not all memory hf2q uses. For
  Flash-1214 it counts the weights as held in memory, with the drafter,
  projector, GLP and graft. It leaves out the KV cache (`--kv-cache-budget`), prompt
  scratch, Engram staging and the 2 GiB runtime reserve. `hf2q info` prints
  the sum as "Total required load bytes": UD-Q4_K_XL without its drafter at
  1M and four slots is 299.8 GB against the budget and 337.1 GB in all.

Former four-slot capacity policy: `hf2q info` and the loader use the same measured
reference on a 512 GiB Apple M5 Ultra, C9a lossless 1214 text, served
execution, 2,048 aggregate prefill rows, context 524,288–1,048,576,
speculation off, no GLP or graft. Vision is off or uses the audited C9a
projector. The larger measurement covers intermediate contexts as a
policy, not an assertion that they were independently benchmarked.
A different device, graph, modifier or artifact cannot borrow these results.
Actual Metal and host capacity, other commitments, the KV limit and the
experimental acknowledgement remain independent requirements.

[512K measurement](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7821642104)
and [1M measurement](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7822757348):
four distinct cold text requests, projector resident, then four reordered
continuations. Instrumented native 0.29.24, #1217 allocation graph, binary
`24706022a2212cd7f182539c646d8df5e443113cee27025ebe9864ec41073ab0`.
All 16 answers and replays matched. Tracked Metal load excess above
weights, expanded norms, KV and prior allocations was 20,777,745,728 B.
Fresh transaction roots peaked at 3,190,947,840 B with at most
2,703,032,320 B carried in. Retain the measured runs' conservative allowances:
24 GiB load, 24 GiB each for current and overlapping previous transaction,
plus a KV-sized margin (not a second allocation of the real KV). Charge
recovery cuts and active projector scratch separately. This is a reservation,
not a measurement of all histories, CPU memory, vision at depth or B6 speed.
The 0.29.27 no-bank kernels reuse existing buffers; these are not new .27
measurements. Requalify changes to allocation geometry before reuse.

For DSpark, the same policy applies **only** at
[524,288](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7842821810)
and [1,048,576](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7844676904)
with the audited C9a projector and drafter bound, retained references and
residency sets. Text-only activation still validates both companions but
does not allocate or charge the vision encoder. The reference runs had
vision on. No interpolation. Both endpoints matched all eight plain
retrieval answers, restored prefixes and committed IDs under instrumented
0.29.27. The 1M run also restored 1,048,561 tokens per slot for four
streamed follow-ups. Peak load excess was 20,772,500,928 B, with up to
2,702,147,584 B carried in. The [supplemental short requests at 1M](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7845495731)
included vision, asymmetric prefill and concurrent six-row copies; fresh
charges reached 4,372,430,848 B. One original copy request returned a
distractor in both modes, not a correct answer. The separate explicit
copy case passed in all slots. Draft weights, windows, verification,
proposal pools and recovery remain additional charges. Total required
bytes: 424,152,399,237 and 437,574,172,037 respectively. This does not
select a default or establish B6 speed.

The [wide DSpark policy](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7874824150)
retains 2,048 aggregate joint rows and a 512-row lane for Replay and Last
at 16 windows. One active text prompt may group 4,096 or 8,192 whole
Encode rows, leaving at least 384 before the next recovery boundary.
It may also finish a 384–8,192-row span with one Replay, whatever the
final lane's length (amended 2026-12-22). Only the last 128 rows
rebuild the decoder and draft windows. Never cross the recovery cut or
fold the final token into the preceding span. At a group boundary the worker
can admit a new request or drop a cancelled one. With live decoders and
another large text prompt, the M5 Ultra may yield between complete encoder
layers. Keep the incomplete prompt in its original slot; expose no prefix
or draft cursor until the entire span commits. An interrupted append that
is dropped must recover from a compatible anchor or start cold. Vision,
GLP and graft work cannot start an interrupted span.

All four arenas, shared Engram staging and draft taps are provisioned for
8,192 rows. Four 512-row text Encode lanes may retain BF16 residuals and
fuse collapse with normalization. Reserve 574,193,664 additional bytes
for packed draft attention, shared feed-forward projections and the tap
projection, even when an inexact bank stays dense. Plain fallback retains
its own 2,048-row plan without that charge.

On the M5 Ultra, mlx-native 0.29.44 uses the packed tap for 2–6 rows
only when the entire bank round-trips exactly. Keep the original eight-FMA
reduction and BF16 output boundary. The same widths use narrower dense KV
windows and fixed-stride HC projections, pairing controls at 2 and 4 rows.

With mlx-native 0.29.45, keep the rounded BF16 output between exact packed
attention projections at two rows as well as four through six. For M5 Ultra
DSpark with retained references, submit the first attention stage early
for each of one to three active proposals. Keep four unsplit: the
[trained comparison](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7888703347)
found a regression there. Drain every submitted command before scratch reuse,
including on failure. The [paired verification](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7888997132)
measured individual steps, not end-to-end throughput.

With mlx-native 0.29.46, M5 Ultra verification splits the compact expert
output over two threadgroups at two and four rows, as at six. Adjacent
groups process the same output columns for different tokens. Keep three
rows unsplit: the [trained comparison](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7890183684)
and [replication](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7890198990)
showed inconsistent whole-round gains there. The reduction order, cache
layout and speculation policy are unchanged.

For short text-only DSpark verification on this profile, group up to six
rows without splitting a slot. With three or four verifiers, try each
slot first and keep the rest in physical order. Change the lead only when
it [removes a group](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7897134912). Write Engram hashes directly in that
order before the shared read. Reuse the short
projection and expert kernels, not the wider reduction paths. Positions,
attention, capture, cancellation and rollback remain per slot. Submit layer
zero while reading Engram, and fill every group's two uploads before any
tail submission. With [three or four groups](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7895883768),
join the read after encoding the first tail and submit each independent
command while the CPU encodes the next. One or two groups still join after
encoding all tails. Drain every submitted command even on a later encode
failure. Check every group before publishing any slot.
The [trained width replay](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7892414937)
measures verification, not the long-context wall clock. The
[ready-first variant](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7892270746)
lost that overlap and is not used.

On this profile only, before submitting the first layer of a single
8,192-token text encode, use mlx-native 0.29.47 to commit pending changes
and request residency on the same Metal set. A clean or disabled set
needs no work. Do not wait for residency, change command boundaries or
apply the hint to replay, verification or shorter spans. The
[paired runs](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7893612242)
and [uninstrumented replay](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7893914297)
support reducing occasional long submission stalls, not a guaranteed
residency deadline or higher steady-state throughput.

On the same wide profile a single full 512-row text Replay also keeps
BF16 embeddings and residuals. As on wide Replay, submit the independent
first layer while the Engram rows are fetched. This preserves the 128-row
decoder window, router and recovery cut. The [paired control](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7894942404)
measures that transaction with a real cached suffix, not server TTFT.

The [512K](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7887552741) and
[1M](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7887980032) measurements on instrumented
0.29.44 include a solo cold retrieval before each four-slot run. Maximum
load excess 21,056,501,184 B, carried 9,681,944,576 B and fresh 8,637,906,944 B fit the
unchanged allowances. With the projector resident, total required bytes
are 425,415,605,637 and 438,837,378,437, respectively. These are capacity results,
not B6 speed.

For served M5 Ultra verification, mlx-native 0.29.43 can also rank candidate
blocks during direct selection. Use it only for a complete 1–6 row producer
with 17–32 chunks of 32,768 keys, ratio one and 2,048 eight-key blocks. Keep
the existing merge storage, causal IDs and global newest-block pin. The
[paired Flash-1214 verification](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7886034411)
improved near 1M but not reliably at 128K. This does not change admission
or establish an end-to-end speedup.

Repository ownership: hf2q.

Validation: Hardware qualification closure.

Predecessors: G5, L4, Q1, B6, C9a.

Priority: High.

Delivery boundary: Merged to main with receipts.

### G6p. Complete deferred Flash-1214 long-context performance

**Absorbed by Q4, 2026-12-22 (won't do separately).** Its unmet targets and missing cells stay recorded as unmet. The 110 delivered tok/s coding target moves to Q4. The near-1M four-client reference cells are not collected for v0.1.40.

Outcome: The unfinished G6 performance goals have a measured, independently
reviewed result after the accepted v0.1.37 functionality ships.

Requirement: In v0.1.38, close the retained prefill, first-semantic-token,
cached-suffix and decode gaps on the same lossless Flash-1214 model and
qualified M5 Ultra. Include one/four-client cold and cached 8K/128K/1M
workloads carried by G6 and the sustained 66K coding target of 110 delivered
decode tokens/s with a correct finished task. The [owner's 110 target](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7759153913)
and [1214 retargeting](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7779982118)
were carried on G6. Preserve the original results; an owner-approved release
exception is not a performance pass. Retain the observed
[near-1M cached shortfall](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7895781887)
and [8K four-client cached shortfall](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7897823641)
with their different generated lengths.

Acceptance:

- Meet the original matched B6 throughput and latency criteria with the same
  prompts, policy, concurrency, cache lineage and independently proven source
  weights. Retain per-client fairness and full-task outcomes; different output
  lengths cannot establish a fixed-work speedup.
- Explain and reduce remaining prefill and multi-client verification/host
  delays only through measured, correct changes. G6r owns residency/submission
  tails. Keep successful target-only acceleration and explicit speculation-off
  control.
- Retain the historical 1214 live OMP successes above 110 delivered decode
  tokens/s as bounded results, and requalify that objective on the current
  production route rather than claim it was never reached or applies to every
  concurrency/context.
- Preserve exact same-policy verification, rollback, prefix reuse, tools and
  memory admission. A wider speculative block or another unqualified route is
  not required and cannot replace outcome proof.

Repository ownership: hf2q.

Validation: Use the checked-in context-pair and real omp consumers under B6/Q4,
with exact model/binary/settings/host receipts, paired warmed runs and
independent review. Report gaps rather than normalizing failed observations.

Predecessors: G6, B6, Q2a.

Priority: High.

Delivery boundary: Reviewed receipts and any required implementation merged to main for v0.1.38.

### G6q. Complete deferred long-context comparison coverage

**Absorbed by Q4, 2026-12-22 (won't do separately).** Its unmet targets and missing cells stay recorded as unmet. The 110 delivered tok/s coding target moves to Q4. The near-1M four-client reference cells are not collected for v0.1.40.

Outcome: Every unfinished G6 measurement has an auditable result, distinct from
performance acceptance.

Requirement: In v0.1.38, complete the six outstanding near-1M reference cells
in the [retained collection protocol](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7838529437)
and any remaining paired G6 cold/cached one/four-client observations. Use the
[approved 32 GiB RAM-only near-1M reference cache budget](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7890583213) and the separately frozen
smaller-context settings. Retain original plans, deadlines, raw outcomes and
collection identities; no retroactive rescore.

Acceptance:

- Inventory required cells against source-bound receipts, fill missing cells
  with the checked-in collectors and validate complete coverage independently.
  A consistent aggregate proves collection, not a B6 performance pass.
- Report cache-hit ledgers, semantic TTFT, prefill/decode, per-client rates,
  fairness, task outcomes, memory/swap and thermal/ownership telemetry.
  Missing, failed, truncated or ambiguous results remain visible.
- Preserve original failed resource/cache observations and their collection
  settings; the approved near-1M cache-budget change cannot retroactively pass
  an earlier failed run. G6s owns unresolved retrieval robustness outcomes.
- Existing hardware/profile restrictions remain explicit. Additional profiles
  or devices use their own existing qualification tasks, not borrowed 1M
  evidence.

Repository ownership: hf2q.

Validation: Replay context-pair/reference-matrix and long-retrieval receipts
through their independent consumers; review the coverage and unresolved-outcome
inventory separately from G6p's speed verdict.

Predecessors: G6, B6.

Priority: High.

Delivery boundary: Independently reviewed comparison receipts merged to main for v0.1.38.

### G6r. Reduce long-context residency and submission tails

Outcome: Remaining intermittent long-context submission stalls have a measured
cause and either a safe, reproducible improvement or a recorded negative result.

Requirement: In v0.1.40, attribute and reduce the [residual stalls](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7894534637) retained after
the published 0.29.47 preparation hint. First reproduce them on mlx-native 0.29.50, which #1390 pins, or a later published version; the 0.29.47 observations are history. Separate CPU preparation, residency,
queue delay and actual GPU work. Do not remove idle protection, reference
retention, deadlines or submission drains to make a faster observation.

Acceptance:

- Reproduce a source-bound control and candidate with the same trained
  Flash-1214 workload, reversed/interleaved orders and all outliers retained.
- Preserve allocation ceilings, pending-command lifetimes, failure/cancellation
  drains, cache/logit outcomes and idle safety. Retain failed refresh-suppression
  [experiments](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7889181415) rather than promote them as solutions.
- If two source-bound attempts give no served improvement, record the cause and
  close with that result; an open-ended search is not required.
- For a positive result, demonstrate transfer to real cold/cached serving and a held-out long-context
  workload; a device-timestamp or synthetic-only gain is not a served improvement.

Repository ownership: hf2q and mlx-native for owned native changes.

Validation: Use controlled trained traces and uninstrumented served holdouts
with source/binary/native/host identities and independent review. Publish and
pin any required native change before consumer acceptance.

Predecessors: G6.

Priority: High.

Delivery boundary: Reviewed implementation and evidence merged to main for v0.1.40.

**Result, 2026-12-23: not reproduced; nothing was changed.** The stall did not
appear on mlx-native 0.29.51 in one run near 1M tokens. It was intermittent
before (three slow seconds in 300), so one run does not prove that it is gone.
Its cause on published versions is still not proven, and no candidate was tried
on 0.29.51.

- The run: M5 Ultra 512 GB, UD-Q4_K_XL, four 1M slots, drafting and
  `--kv-persist` on, a temporary build that logs command times. 1,040,014
  tokens cold, then a follow-up with 1,040,613 cached; first text after 323.5
  and 1.43 s. Over 4,799 commands the longest driver scheduling was 13.3 ms.
  Once the previous command had finished, the next submitted one started on the
  GPU within 6.4 ms. Wired memory stayed between 327 and 337 GiB. Model file,
  prompt and scheduler differ from the earlier runs, so the times are not a
  comparison with them.
- Two attempts from before 0.29.47 gave no served improvement and stay
  rejected. With the [background residency refresh delayed](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7889181415),
  37 of 63 spans had a gap over 1 s, against 3 of 64 without. With
  [five buffers kept registered](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7893217409)
  there were 10 stalls over 1 s against 1, in one run each.
- In the measured runs before 0.29.47, long driver scheduling
  [came together with drops of the host's wired memory](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7893612242)
  of about 124 to 200 GiB. The remaining stall on 0.29.47 also came with such a
  drop, but driver scheduling was not measured there. The residency request that
  0.29.47 added stays in place.
- Separate from this stall: hf2q's commands left the GPU without work for about
  36 s of the run, in 245 gaps over 50 ms. Nearly all of that time was before
  hf2q submitted its next command. One `--kv-persist` save explains 1.3 s of it;
  the rest is not traced.

### G6s. Extend long-context robustness evidence

Outcome: Unfinished G6 robustness questions have explicit, independently
reviewed outcomes without borrowing admission evidence from another envelope.

Requirement: In v0.1.40, adjudicate the original distractor-copy result and
extend asymmetric continuation, cancellation and restart stress evidence.
The [original request](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7845495731) scored 3/4 in both plain and DSpark modes; the separately
passing explicit-copy control does not replace it. This retained model-quality
question is not evidence of cache corruption and is not an all-quality pass.

Acceptance:

- Replay the original request and its explicit control with independent token,
  answer and restored-prefix witnesses. Distinguish ambiguity/model behavior
  from retrieval, isolation or cache errors; retain every material outcome.
- Exercise unequal depths, cancelled peers, eviction/restart and repeated
  restores once each in one scripted four-client session. Any demonstrated safety or state-lineage
  defect remains a correctness blocker, not a waived performance shortfall.
- Keep unsupported devices, artifacts, modifiers and seven/eight-row verifier
  experiments unqualified. A proposed expansion needs independent measurement
  before admission; it is not required to close this task. Existing additional
  device/profile tasks retain ownership.
- Preserve the optional [unretained-reference Invalid Resource failure](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7889439087) and its
  exclusion from qualified G6 evidence. Do not promote it as an acceleration.

Repository ownership: hf2q.

Validation: Replay original long-retrieval and real multi-turn wire consumers,
including negative controls, with exact artifacts, policies, cache lineages and
independent quality/state review.

Predecessors: G6.

Priority: High.

Delivery boundary: Reviewed robustness receipts and any required fixes merged to main for v0.1.40.

**Result, 2026-12-23: no isolation, lineage or cache fault found.** M5 Ultra
512 GB, UD-Q4_K_XL, four slots, greedy, drafting on. `--kv-persist` no longer
turns drafting off.

- The original copy request still scores 3 of 4 with drafting, without it, and
  cold one at a time; the explicit control scores 4 of 4. All answers are the
  same as on December 18. The miss, 428550475, is a code in that request's own
  prompt, so it is model behavior and not another slot's data.
- One scripted session: 2K, 8K, 20K and 45K conversations at once, the 20K
  answer cancelled, a fifth 6K conversation on the four slots, each continued
  twice. Every answer had its own code word and no other conversation's. The
  last answers after an eviction equal their cold runs, 5 of 5.
- The same session with `--kv-persist` and a restart: every conversation
  resumed from disk with 99% of its tokens. Resumed at the same token, disk and
  memory gave identical text and log-probabilities, 5 of 5 answers of 400 tokens.
- A resumed answer can still be worded differently from a cold run. The output
  head rounds scores to bfloat16, in steps of 0.125 from 16 to 32 and 0.25 from
  32 to 64. The two likeliest tokens were at most 0.5 apart at the first
  difference between disk and cold. Two cold runs that only read the last 22
  tokens separately also differ, 5 of 5, with gaps up to 1.25.
- With `--kv-persist`, each turn ends with a save that blocks all writing.
  Measured saves took 64 to 73 ms at 45K tokens and 1.23 and 1.27 s near 1M.
- No device, artifact, modifier or seven/eight-row verifier is newly admitted.
  The [unretained-reference failure](https://github.com/robertelee78/hf2q/issues/603#issuecomment-7889439087)
  stays excluded: that variable still turns the pipelined submission off.

### G7. Match mlx-serve's fast served execution

Outcome: The full-quality model matches the working reference's served numerical and performance contract, not merely its tensor shapes.

Requirement: hf2q MUST implement and qualify the B6-served profile, including the applicable CED encoder/decoder replay path, attention precision, output-head policy and DSpark execution. The full-forward diagnostic remains available for localization; successful reference fast paths are not disabled to create an easier benchmark.

`HF2Q_DEEPSEEK41_EXECUTION=served` selects the Flash-1214 profile for
qualification and is automatic for the audited target on the D4 host.
`diagnostic` keeps full forward. The lossless files are unchanged. At load time the served
target and DSpark share an affine 8-bit vocabulary head with groups of 64
and BF16 scales and offsets. F16 attention is route-specific, not a change
to the storage type of every KV row. Single-slot `HF2Q_DEEPSEEK41_SPECULATION=dspark`
selects up to five proposals using request-local confidence and measured
cost; `off` keeps the same target without drafting.

For eligible prompt spans of at least 384 tokens, CED can defer decoder
work while committing global compressor rows. Before decoding or taking
an exact anchor, a stale decoder needs a complete 128-token window with
the window floor at its start. This is not full-forward evaluation.
Restoring a saved state in the same profile is distinct from replaying
a sliced donor prefix in the reference comparison.

With served execution, the configured slot count fixes each slot's maximum
prefill chunk width, even when other slots are idle. This keeps the decoder
replay boundary independent of concurrent requests and unary versus streamed
delivery. It does not divide the context length between slots.

On M5 Ultra the served text path can expand a singleton projection directly
into the residual stream and start shared expert work before the routed
experts. Steering and diagnostic taps must still see the unexpanded update.
The indexer can publish direct and candidate IDs together only when both
selections use the same scores and retain their own tie and pinning rules.

The first eligible prompt chunk can submit layer zero while its Engram read
is outstanding. This requires an Engram-free first layer. A read error must
drain submitted work and invalidate the failed append before the saved
prefix can be restored. Overlap never changes the chunk or replay boundary.

The lossless served target may use a compact Engram projection for one
token only when every weight round-trips exactly, including signed zeros.
Keep the original dot-product order. An inexact matrix, replay with a floor
or a wider batch must retain the original projection. This does not cache
the Engram rows or change the precision of the checkpoint.

On M5 Ultra, consecutive complete attention windows may share a dispatch
when the number of keys is constant. Publish the window before any shorter
suffix. Singleton routing may overlap the independent residual split, but
selection still requires every gate score. At an indexed singleton the main
query projection may run alongside selection. Attention must wait for both.

A shorter final text replay may reuse matching scratch allocations only
after the previous chunk has drained. Reuse does not change the admitted
scratch bound or the prompt schedule.

To repeat the automatic-schedule diagnostic on a reserved host, use the frozen
`served_ledger` session directory (`ROOT`, with `teacher.json` and the
original capture/control pairs), its independently recorded ledger
`SHA256`, the C9a lossless descriptor `MODEL` and a fresh output path
`OUT`. Stop the reference before loading hf2q. The ignored test runs the
original block schedule. Its exit status is not the B6 plain-reference
verdict. Neither this replay nor the observer measures throughput.

```sh
HF2Q_UNSAFE_EXPERIMENTS=1 HF2Q_DEEPSEEK41_EXECUTION=served \
  HF2Q_DEEPSEEK41_SPECULATION=dspark \
  HF2Q_DEEPSEEK_PREFILL_WINDOWS=64 MODEL="$MODEL" \
  HF2Q_G7_LEDGER="$ROOT/teacher.json" HF2Q_G7_SHA256="$SHA256" HF2Q_G7_OUTPUT="$OUT" \
  cargo test --release --locked --bin hf2q trained_served_logits -- --ignored --test-threads=1
PYTHONPATH=scripts python3 -m adr066_replay.served_quality \
  "$ROOT" "$OUT" docs/research/adr066-thresholds.json "$SHA256"
```

Acceptance:

- Teacher-forced target and vision logits meet B6 bounds against plain MLX-Serve on the pinned Lossless pack. Draft logits meet their own bounds on identical committed history. Attribute every difference from full-forward diagnostics to a declared mode.
- Task outcomes meet B6 requirements against automatic MLX-Serve on that same pack.
- CED preserves committed global rows, open compressor groups and decoder-stale state through chunks, cancellation, warm reuse, growth and restart. Approximate sliced-prefix replay is not reported as an exact anchor restore.
- Numerical settings bind cache and draft identity. Same-grid changed images invalidate the affected prefix; rejected draft tokens never reach unary/SSE/tool publication.
- One- and four-client routes preserve the declared isolation/transaction rules; sampled distribution/quality is checked independently of path-dependent seeded text.
- Q4 uses this production profile, not an unqualified kernel microbenchmark or a forced slow diagnostic.

Repository ownership: hf2q; mlx-native for new kernels.

Validation: hf2q implementation and hardware qualification closure.

Predecessors: G5, D3, V3, B6.

Priority: High.

Delivery boundary: Merged to main with receipts; native additions released and pinned.

## E. Encoding and serving

### E1. Implement the V4.1 prompt encoder and parser

Outcome: hf2q renders and parses V4.1 prompts byte-identically to the reference.

Requirement: hf2q MUST add a V4.1 native encoding beside the 0731 one, implementing the reference for every case it covers and deepseek-recipe for the request mapping it defines.

Acceptance:

- The 5 reference goldens and ports of all 55 `test_encoding.py` cases pass; the 0731 goldens are unchanged.
- Covered: spaced DSML tags and rejection of the unspaced form; `<｜System｜>`; numeric effort rendering; last-user rules including tool-result-only turns and mid-conversation system messages; `\n\n` part joins; tool placement; argument normalization including double-encoded JSON; tool-result ordering by `id` or `function.id`; strict trailing-content rejection; rejection of a literal `<｜deepseek_image｜>` in text.
- The GGUF's embedded Jinja is never executed for `deepseek41`.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: B2.

Priority: High.

Delivery boundary: Merged to main.

### E2. Route V4.1 through its own registration and DSML plumbing

Outcome: No V4.1 request can reach 0731 tool syntax, and no 0731 behaviour changes.

Requirement: hf2q MUST add a `deepseek41` registration ordered before `deepseek4`, MUST make the 0731 registration fail closed on V4.1 ids, and MUST make every DeepSeek-keyed serving site variant-aware.

Acceptance:

- Sites include: registration tags and leak markers, the GBNF tool-call grammar, the raw-string close guard in `src/serve/api/grammar/dsml_lexical.rs` (today a static codepoint array), `registry_dsml_string.rs`, the multi-call combiner and family checks in `handlers.rs` (including `:1310` and `:1738`), `reasoning_channel_for`, the stream router, `info`, `info_catalog`, the engine arch dispatch, `hf2q generate` routing (`src/serve/mod.rs:924`), chat-template dispatch by encoding kind, operator settings and memory-ledger family categories.
- Tests for both variants on every site; streaming splitter tests with the spaced tags; the 0731 served gates pass.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: E1, G1.

Priority: High.

Delivery boundary: Merged to main.

### E3. Map OpenAI requests to V4.1 controls

Outcome: Effort, thinking, roles, tools and sampling defaults follow the Defaults section.

With a thinking span open, omitted effort uses the same ceiling as numeric 75
(8,192 thinking tokens), not the uncapped `max` tier. On `inflight-batched`,
the automatic budget also leaves room for the close marker and answer: at
`max_tokens=2048` it allows up to 1,536 thinking tokens. A smaller tool or
client budget still applies. Thinking off and the 0731 native tiers are unchanged.

Requirement: hf2q MUST implement the Defaults request mapping for `deepseek41` and MUST amend ADR-062 D5's family table accordingly.

Acceptance:

- `reasoning_effort` and `reasoning.effort` accept integer or string; errors are 400 with `param=reasoning_effort`.
- `thinking_token_budget`, `reasoning.max_tokens` and the tool-thinking budget behave per ADR-062 for V4.1.
- Family sampling defaults apply only when the request omits them.
- The 0731 served gates pass with unchanged 0731 behaviour.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: E1, E2.

Priority: High.

Delivery boundary: Merged to main.

### E4. Tokenize plain text without injecting control tokens

Outcome: Literal control-token text in user or tool content tokenizes as plain text for `deepseek41`.

Requirement: hf2q MUST tokenize V4.1 prompts with explicit special-token spans emitted by the encoder, as deepseek-recipe does.

Acceptance:

- A tool result containing `<｜User｜>`, `<｜System｜>` and `｜DSML｜` text produces no control-token ids.
- Token counts for prompts without such text are unchanged; 0731 tokenization is unchanged.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: E1.

Priority: High.

Delivery boundary: Merged to main.

### E5. Define V4.1 prefix-cache behaviour

Outcome: Agentic turns reuse their prefix; incompatible state is never reused.

Requirement: hf2q MUST restore Engram history from the token ledger (last 3 tokens), MUST treat an effort or thinking change as a full-prefix change, and MUST use the G3 fingerprint for live, recovery and disk anchors.

Acceptance:

- Append-only agentic sessions on the synthetic model reuse at least the previous prompt minus the B6 slack.
- Two artifacts differing only in Engram table type never share anchors.
- The recovery tail (`RECOVERY_TAIL_TOKENS`) is re-verified against V4.1 header token counts.
- 0731 cache behaviour and the 0731 served gates are unchanged.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: G3, E1, B6.

Priority: High.

Delivery boundary: Merged to main.

### E6. Build the omp agentic gate

Outcome: A family-parametric omp gate exercises real multi-turn agent work and judges it on the raw wire.

Requirement: The program MUST provide `scripts/test_deepseek_omp.sh`, which runs pinned omp sessions against hf2q through a recording proxy and enforces the AGENTS.md agentic serving contract.

Acceptance:

- omp's version and configuration hash are pinned and recorded; omp runs isolated (own config directory, a provider entry for hf2q, extensions/skills/rules/context files disabled, restricted tool set).
- At least 6 resumed turns on a fixture crate with a scripted success check (tests pass and an expected diff); every tool call names the expected tool with schema-valid and semantically expected arguments.
- 4-client mode with per-agent sentinels proving no state leaks between conversations.
- Wire assertions: every call answered once; one `[DONE]` per stream; no `<｜DSML｜`, `<think>`, `</think>` or `<｜` in content; reasoning deltas while thinking; `finish_reason` consistency; effort constant per session; unary replay of captured bodies.
- Prefix reuse per turn from `cached_tokens` within the B6 slack; client-measured time to first semantic token from the proxy, against the existing 0731 cold and cached bounds in 0731 mode and the B6 bounds in V4.1 mode.
- Ported 0731 checks: mid-transaction cancellation and recovery, a cached suffix across three transactions, cold SSE progress and cold bounds.
- Rehearsed end to end on 0731.

Repository ownership: hf2q.

Validation: Independent review of a 0731 receipt.

Predecessors: B6; E7a for V4.1 mode.

Priority: High.

Delivery boundary: Script and 0731 receipt merged to main.

### E7a. Admit V4.1 serving behind the experimental gate

Outcome: `hf2q serve` loads `deepseek41` only with `HF2Q_UNSAFE_EXPERIMENTS=1`.

Requirement: hf2q MUST open serve admission for `deepseek41` behind shipping-contract Category 3, only after G4, with a canonical launcher that follows the `scripts/serve_*_opencode.sh` convention.

Acceptance:

- Without the acknowledgement, loading `deepseek41` fails with a typed error naming it.
- The launcher validates port, shard set, Engram shard, optional DSpark and mmproj files, memory admission (L4) and storage before loading.
- Images without a projector fail with the existing 400. Before F1/F4 qualification, requested GLP/graft options fail explicitly rather than being ignored; after their own gates pass the launcher and every load path bind them. Experimental text admission does not claim final feature completeness.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: G4, L4, L5, E2, E3, E4, E5.

Priority: High.

Delivery boundary: Merged to main.

### E7b. Lift the experimental gate for qualified artifacts

Outcome: Qualified V4.1 artifacts serve and convert without the experimental acknowledgement.

Requirement: For the owner-approved minimum v0.1.37 boundary, hf2q MUST lift serving/conversion gates for the qualified `deepseek41-mxfp4-lossless` profile after Q2a, minimum Q3 and minimum Q5 pass. Deferred Q4/F5/F8 campaigns do not block that activation. Additional Unsloth artifacts and reduced profiles are lifted only after their Q2b/Q2c qualification and applicable served gates; they do not block the first profile. Artifacts already lifted by M5 stay lifted.

Acceptance:

- Historical, superseded 2026-12-22 for loading and serving readable files: unqualified quants and profiles still require the acknowledgement for serving and conversion; UD-IQ1_S stays as M5 left it.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: E7a, Q2a, Q3, Q5.

Priority: High.

Delivery boundary: Merged to main.

### E8. Port structured output and grammar-constrained decoding

Outcome: `response_format` and grammar-constrained decoding work for V4.1 as they do for 0731.

Requirement: hf2q MUST support ADR-052 structured output and the ADR-056/057 grammar-constrained decoding conformance battery for `deepseek41`.

Acceptance:

- The conformance battery passes on the synthetic model with the V4.1 tool and thinking syntax.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: E2, E3.

Priority: High.

Delivery boundary: Merged to main.

### E9. Restore Flash-1214 dashboard request activity

Outcome: Flash-1214 requests show their real slot, prefill/decode progress and terminal activity at ordinary verbosity.

Requirement: For corrective v0.1.38, connect both inflight and serial unary/SSE execution to the existing operator UI lifecycle. Independent source tracing found no `operator_ui` lifecycle producers in `src/serve/api/engine/deepseek41.rs` or `src/serve/api/engine_deepseek41/generate.rs`; logging verbosity or changing a family label alone cannot repair that omission. Make bounded lifecycle state authoritative to the renderer and use the existing channel only as a wake-up, so a full queue cannot drop admission or terminal reconciliation.

Acceptance:
- Active requests show their physical slot where applicable, cached/new prefill and decode progress independently of tracing verbosity.
- Completion, cancellation/disconnection and errors produce truthful terminal activity without leaving stale active rows; serial and inflight unary/SSE paths are covered.
- A full event queue and slow terminal still reconcile each admitted request to a terminal state exactly once without delaying inference.

Repository ownership: hf2q.

Validation: Exercise the normal dashboard during unary/SSE requests and completion/cancel/error flows, including a full queue and slow terminal; compare visible lifecycle with actual request outcomes. Reuse `src/serve/operator_ui.rs` and existing V4.1 finalization checks; do not infer lifecycle activity from log text alone.

Priority: Medium; parallel but secondary to Q7.

Delivery boundary: Reviewed implementation and focused evidence merged to main; Q8's final candidate acceptance establishes shipping inclusion.

## C. Conversion

### C1. Recognize the V4.1 source

Outcome: `hf2q convert` maps the official checkpoint to the upstream `deepseek41` naming and metadata contract, behind the experimental gate.

Requirement: hf2q MUST add a `deepseek_v41` source arch that reads `text_config`, emits the upstream key set (43-entry `compress_ratios`, `hash_layer_count = 0`, KV/index/candidate sources, `ple.*`, `engram.*`), maps every tensor to its upstream name (folding `engram.q_weight · k_weight` into `engram_gate` in F32), uses an F32 intermediate, embeds a Jinja template port, and counts excluded namespaces in the receipt.

Acceptance:

- Metadata and the tensor directory of a converted synthetic checkpoint match upstream `conversion/deepseek41.py` output names, shapes and keys.
- The embedded template renders the 5 reference goldens byte-identically when tool arguments are pre-parsed.
- No value loses range in the intermediate (a test counts zero overflows and underflows on the synthetic and real-shape fixtures).
- V4-only names fail closed; `deepseek_v4` conversion is unchanged; without `HF2Q_UNSAFE_EXPERIMENTS=1` V4.1 conversion fails with a typed error.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: B2.

Priority: High.

Delivery boundary: Merged to main.

### C2. Compute Engram metadata in Rust

Outcome: hf2q derives every Engram metadata value without Python.

Requirement: hf2q MUST compute bucket primes and offsets, the per-layer hash multipliers (a port of numpy `SeedSequence` + PCG64 + bounded draw) and the compressed token map (the reference normalizer sequence through the `tokenizers` crate).

Acceptance:

- Output equals the unsloth shard-1 values exactly: 48 head vocab sizes and offsets, 8 multipliers, 129,280 token-map entries with 99,092 classes.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C1.

Priority: High.

Delivery boundary: Merged to main.

### C3. Pass MXFP4 experts through without requantization

Outcome: Routed experts reach the GGUF as value-exact MXFP4 blocks.

Requirement: hf2q MUST add a raw-payload lane that repacks E2M1 nibbles and E8M0 scales into `block_mxfp4`, streamed per expert, with evidence over raw bytes.

The existing `mxfp4_moe` selector preserves original MXFP4 expert codes and
scales; float-source experts cannot satisfy that raw-payload contract. The
canonical `.tensor-conversion.json` uses a distinct
`raw_mxfp4_original_bytes_to_stored_v1` scope binding original source spans
and independently verified stored regions to the sealed output digest.
Local identity is unverified and remote identity is declared, not newly
authenticated. Other tensors and later lossless-bundle qualification do not
inherit this expert-only lineage claim.

Acceptance:

- Every repacked block decodes to the same values as the source; an E8M0 byte of 0xFF fails closed.
- Peak RSS stays within ADR-042's 20 GiB bound.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C1, N1.

Priority: High.

Delivery boundary: Merged to main.

### C4. Stream and encode the Engram table

Outcome: The 196.6B-element table converts in bounded memory to every chosen encoding.

Requirement: hf2q MUST decode the source's per-row 1×32 E8M0 scales, stream row chunks of both layer tables into one `per_layer_token_embd.weight`, and encode it as Q8_0, Q6_K, Q5_K or MXFP8 (fork type-43 layout with the encoding marker).

The explicit C4 selectors are `mxfp4_moe-engram-{q8_0,q6_k,q5_k,mxfp8}`;
bare `mxfp4_moe` retains Q8_0. They pin only the table encoding on the
existing MXFP4-expert policy, not whole-model losslessness. The full
`deepseek41-mxfp4-lossless` profile additionally requires C8's remaining
tensor-value preservation and MUST select MXFP8. Configured Engram layer
order defines the concatenated row offsets. `hf2q.quantization.profile`
records the exact selector and `deepseek41.engram.encoding` the actual
table encoding; original-source tensor receipts bind both and distinguish
reduced encoding lineage from original-byte MXFP8 preservation.

Acceptance:

- MXFP8 output is byte-identical to the source codes and scales.
- K-quant outputs match ggml's quantizers bit for bit on sampled rows.
- ADR-004 and README disclose that MXFP8-Engram artifacts load in hf2q and the Unsloth fork but are misread by the upstream peer. Receipts and metadata name the encoding. MXFP8 is required by the explicitly selected lossless profile; it is not silently substituted for another profile's table.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C1, N1.

Priority: High.

Delivery boundary: Merged to main.

### C5. Write split GGUF sets and paired outputs atomically

Outcome: hf2q writes Hub-uploadable split sets and identified companions as one atomic publication.

Requirement: hf2q MUST write split sets as defined under Defaults and MUST define a multi-file commit protocol covering the text set, paired `deepseek41v` projector (ADR-004 automatic pairing, `hf2q.mmproj_sha256`) and, when D1b lands, the native DSpark companion. Record each companion's role, content digest and exact target compatibility; neither the `dflash` file label nor a shared `model_type` establishes drafter architecture.

Publication protocol: V4.1 text/default conversion writes a regular `.hf2q.json` descriptor selecting an immutable generation, with a portable complete-membership manifest and one atomic descriptor commit after durable payloads/companions/evidence. Body-member caps include the header and alignment; Engram alone is the final member. A canonical conversion receipt binds the actual manifest file, never a metadata-only first-shard SHA as whole-set authority. Recovery preserves unknown identities and potentially committed generations; discovery prunes both reserved stores before recursion and exposes one unverified-local artifact. The exact layout, compatibility bindings, no-clobber behavior and portability rules are specified in [V4.1 split conversion outputs](../split-gguf-publication.md). This protocol does not open V4.1 serving or emit a placeholder drafter.

Acceptance:

- L1's validation accepts the output.
- An interrupted conversion leaves no partially promoted set; a completed one is discoverable as one artifact.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C4, L1, V1b.

Priority: High.

Delivery boundary: Merged to main.

### C6. Port the IQ quantizers and per-expert imatrix

Outcome: hf2q quantizes experts to IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S.

Requirement: hf2q MUST port ggml's quantizers for those five types, including grid neighbour maps, MUST mark IQ2_XXS and IQ2_XS as requiring an imatrix, and MUST slice imatrix data per expert instead of averaging across experts.

The converter's encoder capability is separate from native inference
admission. IQ2_XXS and IQ2_XS reject missing importance weights with a typed
error. Dense imatrix sums retain their existing behavior; expert-major sums
are normalized by each expert's own count, with the peer's unit weights for
an unobserved expert, and sliced correctly across streamed chunk boundaries.
Converter byte proofs inspect the real emitted GGUF directory and payload;
they do not require or imply N3/N4 inference admission.

Acceptance:

- Byte parity with ggml's quantizers on fixed inputs and imatrix data.
- Per-expert slicing matches the peer's use of each expert's own row.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C1.

Priority: High.

Delivery boundary: Merged to main.

### C7a. Accept a third-party imatrix as explicit input

**Superseded 2026-12-22:** the Unsloth file stores one 32768-wide sum for the grouped `attn_output_a` matrices, whose rows are 4096 wide, so the real model always refused it. hf2q now refuses it by name before hashing the source; C10's native imatrix is the only V4.1 input.

Outcome: Interim IQ artifacts can use the unsloth imatrix with full provenance.

Requirement: hf2q MUST accept the unsloth imatrix only through an explicit operator flag, verified against the B2 lock, and MUST record its SHA-256, origin URL and dataset in the receipt and GGUF metadata; it MUST never be selected automatically.

The operator selects the file with `--imatrix <path>` for both local-source
and Hub-source conversions. Third-party V4.1 inputs must match the B2-pinned
Unsloth payload; the native alternative is defined in C10. Other families
retain their generic owned imatrix input. Local
receipts identify a hashed local source snapshot, never an inferred Hub
revision. Every imported tensor is checked against the owned conversion
plan. Concatenated Engram tables retain separate source-layer calibration
over their actual output row spans, without averaging. Receipts and GGUF
metadata distinguish applied calibration from codecs that do not consume
importance weights. None of this admits an IQ serving profile or qualifies
the full checkpoint.

Acceptance:

- Tensor-name and shape compatibility with hf2q V4.1 names verified; mismatches fail closed.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C6, B2.

Priority: Medium.

Delivery boundary: Merged to main.

### C7b. Collect a native V4.1 imatrix

Outcome: hf2q generates its own V4.1 imatrix.

Requirement: hf2q MUST add a DeepSeek V4.1 imatrix collector over the hf2q forward pass and a pinned calibration corpus.

Acceptance:

- Collected from `deepseek41-mxfp4-lossless` after Q2a qualified it; per-expert statistics; receipt with corpus identity. Q2a qualifies C9a, not the reduced C9d profile.

Run `hf2q imatrix <1214-lossless.hf2q.json> --out <new.imatrix.gguf>`
with `HF2Q_UNSAFE_EXPERIMENTS=1`. It leaves drafter and projector out by itself.
The collector uses the audited 1214 text shards and the pinned, baked `cdv3`
corpus, without chat framing or added BOS. Each cold window contains
128–256 corpus tokens plus one uncounted recovery EOS. Rebalance a short
tail to use the same compact BF16 operands throughout. The GGUF records raw
sums of squares and counts for every main routed gate, up and down bank.
Down statistics use the already route-weighted input. The sibling
`.report.json` binds the corpus, token stream, windows, unobserved experts
and output digest. Keep zero-count experts at zero; collection alone does
not authorize a new IQ conversion or serving profile.

The [1214 collection receipt](../research/ADR-066-c7b-1214-results.json)
records 63,790 corpus tokens in 250 windows. Each bank has 382,740 routed
observations. Of 15,360 layer/expert pairs, 70 received none. Use the
receipt's `audit_command` to check the raw GGUF independently, including
those zero counts, and compare its SHA-256 with `report.imatrix_sha256`.

Repository ownership: hf2q.

Validation: Hardware qualification closure.

Predecessors: C6, C9a, Q2a.

Priority: High.

Delivery boundary: Merged to main with receipts.

### C8a. Define the MXFP4 profiles

Outcome: The full-quality profile and separately labelled reduced MXFP4 profile exist, with explicit source-value and interoperability contracts.

Requirement: hf2q MUST define:

| Profile | Routed experts | Engram | Other tensors |
|---|---|---|---|
| `deepseek41-mxfp4-lossless` (primary) | Original MXFP4 values | Original MXFP8 values | Original decoded values, using exact BF16/F32 or a proven value-preserving packed representation |
| `deepseek41-mxfp4` (reduced compatibility) | MXFP4 passthrough | Q8_0 | Q8_0 matrices, F32 controls |

The primary profile is not the former Engram-only “lossless” option with Q8_0 non-experts. No lower-precision tensor conversion or expert pruning satisfies its weight contract. Runtime head conversion is an independently declared served choice, never hidden in conversion provenance.

Acceptance:

- Each profile converts a synthetic checkpoint with its paired projector and loads in hf2q; include finite source values outside F16 range.
- The lossless profile proves decoded-value preservation for every tensor class, including projections, embeddings, head, Engram, vision and draft companions. Packed-code/layout changes carry independent code/scale/value evidence.
- Sizes are measured in C9a/C9d, not inherited from the former Q8_0-body estimate. Receipts bind per-member identities and runtime settings separately.
- The reduced profile's peer compatibility is qualified with B5 before offering it; that compatibility does not delay the primary profile.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C2, C3, C4, C5, G1, L2.

Priority: High.

Delivery boundary: Merged to main.

### C8b. Define the IQ profiles

Outcome: Additional quantized conversion profiles load and meet their declared quality/interoperability thresholds.

Requirement: hf2q MUST define the IQ profiles below (non-expert matrices Q8_0, controls F32; since 2026-12-25 the `hc_attn_fn`, `hc_ffn_fn` and `ffn_gate_inp` matrices keep the source precision). The IQ encoder MUST balance the signs of exact zeros within each row: the grids have no zero, and ggml's rule of always taking plus made the first real `deepseek41-iq2` file write nonsense in hf2q and in the peer (#625). Their real conversion and Q2c qualification follow the primary full-quality milestone.

| Profile | Routed experts | Engram | Body GB | Total GB |
|---|---|---|---:|---:|
| `deepseek41-iq3` | gate/up IQ3_XXS, down IQ3_S | Q6_K | 225.8 | 387.1 |
| `deepseek41-iq2` | gate/up IQ2_XXS, down IQ2_S | Q5_K | 160.6 | 295.8 |

Acceptance:

- Each profile converts a synthetic checkpoint end to end, with its projector, and loads in hf2q and in the pinned peer.
- Receipts record profile, imatrix identity and origin, and Engram encoding.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C6, C8a, N3, N4.

Priority: High.

Delivery boundary: Merged to main.

### C9a. Convert the full-quality profile on the reference-capable host

Outcome: The real lossless GGUF set, owned drafter and projector exist with source-value and conversion receipts.

Requirement: The program MUST convert the pinned official checkpoint to `deepseek41-mxfp4-lossless` with its paired `deepseek41v` projector and a value-preserving `dflash` drafter. The existing MLX Lossless pack is the comparison artifact, not a hosted-quant replacement for owned conversion.

Acceptance:

- Source-value preservation is checked against independently decoded reference weights; retain each member identity, passthrough/value evidence, peak RSS, duration and disk use.
- The primary conversion does not wait for reduced-profile conversion or additional IQ codecs.

Repository ownership: hf2q.

Validation: Conversion and hardware qualification closure.

Predecessors: C8a, D1b, Q1.

Priority: High.

Delivery boundary: Receipts merged to main; artifacts stay local.

### C9d. Convert the reduced MXFP4 compatibility profile

Outcome: The separately labelled `deepseek41-mxfp4` artifact and companions exist without being confused with the full-quality target.

Requirement: The program MUST convert the pinned checkpoint to the reduced C8a profile and record its quantization loss against the qualified lossless profile before offering it.

Acceptance:

- Conversion/resource receipts and the B5 peer-compatibility result bind the exact artifact and companion identities.
- Q2c qualifies its quality; this artifact does not satisfy Q2a's full-quality milestone.

The [1214 conversion receipt](../research/ADR-066-c9d-1214-results.json)
records the owned split set and the pinned B5 CPU load of the target,
projector and drafter. Against C9a, the 472 Q8_0 tensors have a combined
relative L2 error of 0.54849% (norm of all errors divided by the reference
norm). Routed experts, remaining text controls, projector and drafter tensor
payloads matched byte for byte. This measures storage error, not inference
quality. Reproduce with the receipt's `conversion.command` and `audit_command`
using the official 1214 source, audited C9a descriptor and B5 source archive.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C9a, Q2a, B5.

Priority: Medium.

Delivery boundary: Receipts merged to main; artifacts stay local.

### C9b. Convert interim IQ profiles with the third-party imatrix

**Superseded 2026-12-22:** see C7a.

Outcome: Interim IQ artifacts exist for early comparison, if the owner wants them.

Requirement: The program MAY convert `deepseek41-iq2` and `deepseek41-iq3` with the C7a imatrix.

The C7a input marks both IQ profiles with `hf2q.quantization.interim = true`
in the text GGUF and `imatrix.interim = true` in the conversion receipt.
Absence of that flag (including on older receipts) is not release qualification.
Keep comparison generations outside the source tree. Release uploads are
allowlisted; an unexpected attachment on a reused draft blocks publication.

Acceptance:

- Interim artifacts are labelled interim in metadata and receipts and never published as release artifacts.

Repository ownership: hf2q.

Validation: Hardware qualification closure.

Predecessors: C8b, C7a, Q1.

Priority: Low.

Delivery boundary: Receipts merged to main; artifacts stay local.

### C10. Convert the release IQ profiles with the native imatrix

**Schedule 2026-12-22:** v0.1.40. The official-source rule here guards the native imatrix and stays after R10.

Outcome: Release IQ2 and IQ3 artifacts are calibrated by hf2q itself.

Requirement: The program MUST convert `deepseek41-iq2` and `deepseek41-iq3` with the C7b imatrix.

Pass the C7b file explicitly with `--imatrix <path>`. Its size and SHA-256
must match the [audited cdv3 collection](../research/ADR-066-c7b-1214-results.json).
A renamed file is fine; an adjacent report cannot authorize different bytes.
Only the pinned 1214 source shards qualify, including for dry runs. Native IQ
receipts bind the collection rather than the Unsloth inventory and are not
marked interim. This input check does not qualify a converted model for serving.

**Result 2026-12-25:** the first `deepseek41-iq2` set answered with nonsense,
because the quantizer gave exact zeros a plus sign
([how the cause was found](https://github.com/robertelee78/hf2q/issues/625#issuecomment-8077105467)).
Both sets were then converted with the repaired quantizer. Their receipts,
audits, loading in llama.cpp and omp checks with and without `--glp` are in the
[IQ2 results](../research/ADR-066-c10-1214-iq2-results.json) and the
[IQ3 results](../research/ADR-066-c10-1214-iq3-results.json). The exit code of
the IQ2 conversion was not recorded; its files are judged by the checks.
Quality against the lossless set is measured in Q2c.

**Exception 2026-12-25 (release lead):** C10 asks for the same receipts as C9a,
which include peak memory. The exact peak of these two conversions was not
recorded; that was our mistake. Readings once a minute gave at most 4.6 GB for
IQ2 and 4.5 GB for IQ3, and a shorter peak could be higher. C10 is accepted with
these readings for these two conversions only; the requirement itself stays.
IQ2 is converted again for Q2c, because its set was deleted after its checks to
make room for IQ3. That conversion runs under `/usr/bin/time -l` and records the
exact peak, and Q2c cannot be accepted without it. The exit code of the first
IQ2 conversion with the repaired quantizer also stays unknown.

Acceptance:

- Same receipts as C9a.

Repository ownership: hf2q.

Validation: Hardware qualification closure.

Predecessors: C7b, C8b.

Priority: High.

Delivery boundary: Receipts merged to main; artifacts stay local.

## D. Native MTP/DSpark and alternative speculative drafters

The checkpoint's `mtp.*` weights implement native DSpark: three stages and up to five proposals, not a generic one-token MTP head or a DFlash2 checkpoint. D1–D4 are required full-quality work, not optional post-release acceleration. ADR-067 supplies shared verification/transaction contracts; each draft graph retains an explicit descriptor and architecture adapter.

Every speculative route MUST retain a supported non-speculative greedy control and sampled target path, with identical tools, thinking, grammar, vision-turn continuation, prefix reuse and stopping semantics. Qualify cold/cached turns and one/four-agent execution, including cancellation, zero acceptance, partial acceptance, all acceptance, EOS inside a block and output-budget truncation. No rejected token or stale draft/target state may reach the cache or SSE.

Native drafting is not the only performance lever. G7/Q4 MUST profile target kernels and dispatch, shared attention/index work, output-head precision, Engram I/O/staging, CPU grammar/sampling overlap, cached prefill and joint verification. Measure individual changes and the combined served profile; kernel speed, acceptance rate or decode-only throughput alone does not establish an end-to-end win.

### D1a. Load the DSpark drafter

Outcome: hf2q loads the unsloth `dflash` GGUFs as a drafter for a matching V4.1 target.

Requirement: hf2q MUST load both unsloth drafter files with an exact catalog and metadata check, borrowing the target's embedding and head.

Acceptance:

- Both files validate; a drafter paired with a mismatched target is refused with a typed error.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: N1, L2.

Priority: High.

Delivery boundary: Merged to main.

Implementation evidence: source `c34a8edae2e95480edd655e552b7876c56c66aa5`, published native `0.27.2`, loads both complete pinned Q8_0 and BF16 references with the exact 78-tensor catalog, semantic metadata and actual token-map digests. Ten native consumer cases, seven unchanged 0731 configuration cases, the opt-in two-reference native load and locked production checking passed. Both drafter lifetimes retain the same immutable, Arc-owned target embedding/head objects; only those two target tensors (1,406,566,400 bytes) are mapped. Target paths use the canonical descriptor/manifest/split resolver; drafter split declarations are explicitly refused.

This establishes structural loading and typed mismatch refusal, not payload authentication, a complete target forward graph, DSpark generation, S1/B3 conversion parity or serving qualification. Producer names and unused Jinja templates are not compatibility authority. The two evidenced tokenizer pre-labels remain bound to the same three independently pinned token-array digests.

### D1b. Convert the DSpark drafter

Outcome: `hf2q convert` produces a `dflash` drafter from the official checkpoint.

Requirement: hf2q MUST convert `mtp.*` into a separately identified native DSpark `dflash` GGUF following upstream naming, published with the lossless production bundle under C5. Preserve expert FP4 and every other decoded source value; Q8_0 projections are allowed only in a separately labelled reduced artifact, not the primary drafter.

Acceptance:

- The converted synthetic drafter matches upstream names, shapes and keys and loads through D1a.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C3, C5.

Priority: High.

Delivery boundary: Merged to main.

Implementation evidence: runtime source `eaa00318cd6989e10ff5b07eeabb10f3ed4d79bf`, published native `0.27.2`, automatically publishes the complete 78-tensor native drafter when V4.1 base conversion has `mtp.*`, including `--text-only` (which omits vision, not drafting). Original expert FP4 bytes and all dense decoded values are preserved in the separately identified `dspark-bf16-mxfp4-lossless` companion, with source/stored lineage and atomic C5 binding. The full synthetic B3 conversion loads through D1a in native BF16/MXFP4 form; a separately labelled Q8 control also loads. Unaligned FP8 row chunks preserve global scale tiles without expanding the 64K-element input bound. Padded Engram table capacities remain distinct from prime hash-bucket extents; legacy unpadded hashes are unchanged.

The runtime passed 139 focused conversion/publication/hash/native-loader/catalog checks, 16 actual CLI conversion integration checks and locked production checking. Target `general.version` is cosmetic name-derived metadata, not compatibility authority; exact target architecture, geometry, tokenizer identities, selected tensors and ranges remain enforced. The drafter's fixed semantic contract is unchanged. Only the drafter is lossless here: the existing base selectors retain their declared reduced precision. This does not qualify the complete production Lossless bundle, trained-model forward/serving, quality or performance.

### D2. Run the DSpark forward pass

Outcome: DSpark stages produce reference-correct draft blocks.

Requirement: hf2q MUST implement the three DSpark stages: attention over a window of projected main hidden states plus the block, 128-expert top-3 MoE, the noise-token input, and the Markov and confidence heads. The main hidden state is the mean over the 4 hyper-connection lanes of the inputs to layers 37, 38 and 39, taken after Engram injection (`model.py:1268-1269`).

Acceptance:

- Synthetic parity against B3 DSpark fixtures within B6 bounds.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: D1a, D1b, G4, N2, S1.

Priority: High.

Delivery boundary: Merged to main.

### D3. Speculate with DSpark on one slot

Outcome: Single-slot V4.1 decode uses DSpark with exact transactions and correct prefix reuse.

Requirement: hf2q MUST define a DSpark transaction contract (what is drafted, verified, committed and rolled back) and implement it on single-slot routes: verify draft blocks with the target, commit accepted tokens and roll back window, compressor, shared-KV, Engram history and DSpark windows on rejection, including inside tool-call and structured-output grammars. Serial decode and matrix prefill MUST capture the main hidden states that seed the DSpark window, and snapshots, anchors and the fingerprint MUST carry the DSpark window or a defined rebuild of it.

Acceptance:

- Exact commit/rollback and bitwise greedy token equality to the same-mode non-speculative control, including ties and constrained decisions. Sampled verification preserves the target law after penalties, temperature, thinking and grammar; draft/selector draws never advance the target RNG stream. Receipts bind the sampling algorithm, draw ordering and rollback rules rather than claiming cross-engine seed identity.
- After a prefix-cache hit, the drafter's acceptance rate matches a cold run on the same prompt within the B6 envelope.
- Block size clamped to 5.

Single-slot transaction: use the pending target token as the seed. Read the
three confirmed hidden-state windows without advancing them. Verify the seed
and up to five greedy proposals together. Draw in target order with the same
request-local sampler, masks, penalties and forced transitions as ordinary
decode; the drafter consumes no target randomness. Stop at the first mismatch
or terminal decision, or draw one bonus on full acceptance. The mismatch or
bonus is the next seed unless terminal. Commit only the inputs that produced
reachable decisions, not the last prediction. Restore overwriteable state and
replay that input prefix on partial acceptance. Publish streamed bytes only
after all retained target and draft rows commit. Cancellation before commit
restores the block checkpoint; fatal Metal failures retire the worker. Fingerprint
the exact draft digest, depth and row policy. Prompt and recovery anchors
include all three draft windows. This diagnostic is not a performance default.

With adaptive single-slot DSpark enabled on M5 Ultra, text-only requests can
propose five tokens from a previous occurrence of the same 24-token suffix
(including the pending seed). Search only the last 65,536 committed IDs of
this request and take the newest match with five committed successors.
Otherwise use the ordinary DSpark policy. A copy skips prediction, not target
verification, rollback or draft-window capture. It does not prime the Engram
seed or train DSpark confidence bins. Report copy rounds separately by number
of accepted proposals; neither source counts guesses as delivered tokens.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: D2, E2, E5, E8.

Priority: High.

Delivery boundary: Merged to main.

### D4. Speculate with DSpark in four-agent joint decode

Outcome: DSpark speeds up the four-agent workload, or is recorded as not doing so.

Requirement: The program MUST integrate DSpark verify into V4.1 joint decode under the D3 contract, coordinated with ADR-065's joint-verify work. ADR-065 paired-A/B verdicts and ADR-068 govern default selection: enable it automatically in each qualified winning envelope, keep the faster qualified non-speculative route elsewhere, and expose the decision and reason. Do not invent an unstable per-generation timing selector or disable unrelated target accelerations when drafting loses.

[Owner amendment, 2026-12-17](https://github.com/robertelee78/hf2q/issues/630#issuecomment-7822683076):
the shipping Flash-1214 launcher and server must use speculation by default,
without an opt-in flag. An explicit off control remains available. The
selected route and any request-local fallback must be observable. This is a
release requirement, not permission to select an unqualified route or to
relax quality, cache isolation, fairness or performance requirements.

Each slot owns its draft cursor and three windows. Encode may leave them
stale. Replay must replace the full final window, and other captures must
continue at the slot's published position. A joint target step must validate
all participants before publishing any cursor. Charge every provisioned
slot's KV and rollback storage, but count shared drafter weights only once.

In a mixed step only decoder inputs are tentative. Keep their draft
projections private until target sampling chooses the consumed prefix.
Retain exactly those original target rows, including pending compressor
state; never re-run a narrower reduction after rejection. A cancelled
slot rewinds to its own pre-step anchor without discarding another slot's
accepted prefix. No output is released until the step settles.

[Four-client qualification](https://github.com/robertelee78/hf2q/issues/630#issuecomment-7857154771)
and [independent review](https://github.com/robertelee78/hf2q/issues/630#issuecomment-7857230451):
six paired blocks on the 512 GiB M5 Ultra at 4 × 262,144, 2,048 aggregate
rows, served C9a text, no modifiers. Four short coding tasks finished
4.795% sooner (95% CI 4.059–5.525%); both fairness tests passed. This
does not establish B6 timing, a solo speed, or a win on every request.

The audited 1214 target on this host defaults to served execution. Automatic
DSpark requires the audited companion, retained references and residency,
2,048 aggregate rows, text only, no GLP, graft or disk persistence. Select
one slot at 8,192, 81,920 or 262,144, or four at 8,192, 262,144, 524,288
or 1,048,576. These are configured capacities, not prompt lengths. Preserve
the optimized plain target outside draft coverage or if an implicit draft
does not fit. Never fall back on integrity errors or an explicit DSpark
request. `info` previews selection; the loaded route audit includes its
source and reason. On the adaptive Ultra text route, joint streams with
an enforced tool grammar stay incremental outside tool bodies. Other
streams can speculate from the first decode step. Publish only settled
tokens; distinguish proposed, accepted, copied and incremental stream steps.

Admission reserves the prompt plus the requested completion for every slot
count and scheduler setting. An explicit overrun returns
`context_length_exceeded` before SSE admission. Only an omitted chat limit
uses the smaller of the family default and the remaining slot context.

With DSpark enabled, two through four configured slots use the
joint worker. Each decoder reserves at most its own row share (one pending
token plus at most five guesses). Confidence and observed matches belong to
the request; never calibrate a client's policy using a shared step's elapsed
time. A disconnected or failed sampler rewinds its own block. A GPU or
settlement error retires the worker. One-slot operation keeps the serial
prefetch and adaptive backoff path. Qualification of the shipping default
remains separate from explicit selection.

Acceptance:

- Cooperative prefill and mixed steps capture the DSpark seed states as the single-slot routes do.
- Cohort invariance per ADR-065's Class A definition applied to DSpark windows; four-agent A/B against joint decode without DSpark on the M5 Ultra; fairness ceilings from ADR-065 B1 respected.

Repository ownership: hf2q.

Validation: Hardware qualification closure.

Predecessors: D3, G5, Q2a.

Priority: High.

Delivery boundary: Merged to main with receipts.

### D5. Qualify compatible alternative speculative drafters

Outcome: Source-bound alternatives are compared with native DSpark on the actual 1214 target; compatible end-to-end winners become qualified automatic routes.

Requirement: Evaluate DFlash2-style block-parallel drafting and the published Apache-2.0 `AngelSlim/DS-V4.1-Flash-DFly2-B6@018ab15e33c6af2a458f3a2bca25872e9ceb7e5a`. DFly2 is a distinct architecture, not a renamed DFlash2 or DSpark checkpoint. Its card names the unsuffixed V4.1-Flash target, so compatibility with the pinned 1214 weights, tokenizer, hidden captures, numerical profile and training/export provenance MUST be established before implementation is accepted. A source-bound incompatibility verdict is evidence, not permission to substitute another target or synthetic weights.

The pinned DFly2 config declares `DFlyDeepseekV41DraftModel` despite `model_type = deepseek_v41`: discriminate by an explicit validated architecture/schema. It declares six rows (anchor plus five proposals), three draft layers reading target KV/index views at layers 28, 32 and 36, shared target embedding/head and hidden/attentive corrections. The card claims no private draft KV cache and fixed sparse reads. Audit those graph and cache contracts against pinned implementation sources; do not infer that a target prefix hit or CED replay is automatically sufficient.

Compatible candidates require Rust-owned conversion, an explicit hf2q/mlx-native graph and target-state adapter, and the D3/ADR-067 exact verification contract. Reuse shared transaction, scheduling and CPU/GPU overlap machinery without forcing unlike draft graphs into one tensor catalog. If a compatible DFlash2 checkpoint exists, pin and qualify its own descriptor; absence of one does not exclude applicable runtime techniques or the distinct DFly2 candidate.

Acceptance:

- Record exact target/checkpoint revisions, tensor/catalog and tokenizer compatibility, license/provenance and a reproducible compatibility verdict. Reject mismatched architecture, target or cache semantics before generation.
- For each compatible candidate, prove greedy/sampled verification, rejection rollback, tool/grammar semantics, cold/cached continuation, one/four-agent isolation and the block-boundary cases required above.
- Run paired same-host comparisons against non-speculative decoding, native DSpark and the working mlx-serve profile under Q4. Report accepted proposals and delivered target tokens separately, draft/verify/rollback cost, semantic TTFT, cached-turn latency, full-task makespan, memory and quality. Vendor NVIDIA measurements do not establish Apple Silicon performance.
- Promote only qualified end-to-end winners under ADR-068; retain negative findings and keep the fastest qualified route when a candidate loses. This investigation is a program obligation, not a prerequisite that blocks Q6 on an incompatible or unqualified alternative.

Repository ownership: hf2q and mlx-native.

Validation: Hardware qualification closure.

Predecessors: B2, G3, D3, G5, Q2a.

Priority: High.

Delivery boundary: Merged to main with compatibility and paired qualification receipts.

## V. Vision

### V1a. Load the vision projector

Outcome: hf2q loads unsloth `mmproj-BF16/F16.gguf` for V4.1.

Requirement: hf2q MUST add a `deepseek41v` projector family to the projector loader with an exact catalog and metadata check.

Acceptance:

- Both unsloth projector files validate; a projector paired with a mismatched text model is refused.

Loading boundary: the exact 298-tensor catalog preserves native BF16/F16
storage, including the BF16 artifact's F32 patch stem and the catalog's F32
biases, normalization scales and image sentinels. Managed-pair validation
requires the exact `deepseek41` text architecture and projected width 5120;
equal hidden size alone does not establish compatibility. Catalog loading
does not admit a vision forward graph or serving: V1b, N8 and V2 remain
separate gates.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: N1.

Priority: Medium.

Delivery boundary: Merged to main.

### V1b. Convert the vision projector

Outcome: `hf2q convert` produces a `deepseek41v` projector from the official checkpoint.

Requirement: hf2q MUST convert `vision.*`, `aligner.*` and `image_*` into a projector GGUF following upstream naming.

The owned converter streams the 266 original projector tensors into V1a's
298-tensor catalog. Dense weights retain their uniform BF16 or F16 storage;
catalog F32 vectors and the BF16 patch stem are widened exactly. Projector-only
reads exclude the text and Engram namespaces. Automatic pairing uses the same
generation, content-hash and rollback transaction as other managed pairs;
conversion does not admit a vision forward graph or serving.

Acceptance:

- The converted synthetic projector matches upstream names and shapes and loads through V1a.

Repository ownership: hf2q.

Validation: Conversion closure.

Predecessors: C1, V1a.

Priority: Medium.

Delivery boundary: Merged to main.

### V2. Run the vision encoder

Outcome: The ViT and aligner produce reference-correct image embeddings.

Requirement: hf2q MUST implement the 32-layer ViT (patch 14, dim 1024, RMSNorm, fused QKV, 2D RoPE, SwiGLU), the 3×3 aligner and the reference preprocessing contract: fit with bicubic resampling, centred padding with value 127, normalization and BF16 conversion as in `image_processor.py:118-127`, `max_image_tokens` 1024 and `min_pixels`.

Acceptance:

- Parity against `vision.py` from identical decoded RGB arrays within B6 bounds; preprocessing parity measured separately against Pillow output and reported.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: V1a, V1b, N8, B3, B6.

Priority: Medium.

Delivery boundary: Merged to main.

### V3. Serve images

Outcome: OpenAI image inputs work for V4.1.

Requirement: hf2q MUST emit the image token layout (start, rows of image tokens with newline, end, all id 129264, distinguished by token type) with learned start/end/newline embeddings, apply `exp_probs_b_vl` routing on image tokens, mark image positions DEAD for Engram, encode placeholders per the reference, and key prefix caches on image content.

Acceptance:

- Synthetic parity for mixed text/image prompts; image-bearing prefixes never collide with text-only prefixes.
- The reference's single-chunk image prefill constraint (`model.py:1258`) is either preserved or lifted with its own parity proof.

Execution policy: `serve` uses the projector next to the model or in its
repository without a flag. Context, slots and drafting are settled first; the
projector, with the memory for encoding, is added only if it still fits.
`--mmproj` names another one. Images may cross prefill chunks. The mixed
oracle (`scripts/adr066_replay/mixed.py`) compares one-shot, serial and
3/2/3-token appends, splitting before the image end, with flash attention
both off and on for matrix and chunked runs. Prefix reuse is memory-only
and requires the same decoded RGB pixels, geometry, positions and types.

Repository ownership: hf2q.

Validation: hf2q implementation closure.

Predecessors: V2, G4, E1, E5.

Priority: Medium.

Delivery boundary: Merged to main.

## M. M5 Max support for the GSQ-RCO IQ1_S build

**Target changed 2026-12-22.** Read "UD-IQ1_S" in M1-M6 as the ISTA-DASLab GSQ-RCO IQ1_S build at `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF@02631ea947c2548e52b520d72a8fe63d43804bf5`, with its separate IQ4_NL Engram file. The Unsloth body is 122.4 GB, above the machine's 115.4 GB recommended Metal working set, and fails hf2q's reserve. The ISTA-DASLab body is 103.84 GB with all 384 experts. Applying the overheads measured for the Unsloth file gives these *estimates* for one agent: 104.6 GB at 8K and 107.0 GB at 128K, against hf2q's 107.8 GB budget; 109.9 GB at 256K exceeds the budget but not the Metal limit. The published drafter adds 8.51 GB and does not fit the present budget. The Engram table stays on SSD as today; experts MUST NOT be streamed from SSD. The publisher reports 98.9% of the base model's benchmark average; hf2q has not verified that. (These are the estimates of 2026-12-22. The budget is now 113.8 GB, and one agent at 256K was planned at 113.5 GB and measured; see "OS reserve" above.)

Two acceptance paths are fixed now, before any measurement. M1 decides which applies. The rows of the applicable path supersede any conflicting bullet in M1-M6.

| | Path A: a peer holds the build without paging experts | Path B: no peer can |
|---|---|---|
| M1 closes with | Five-run peer medians and the largest context and slot count the peer holds | The configurations tried, measured memory at each, and the specific reason each peer cannot run without paging experts |
| Correctness (M2) | Layer parity with `model.py`, plus the B6 `M2_peer` calculation unchanged, with this build's decoded weights in place of UD-IQ1_S. Its limits are computed from peer and oracle outputs before any hf2q output is inspected | Layer parity with `model.py` on the same decoded weights, and greedy equality between hf2q's plain and fast graphs. No peer transcript, KL or top-1 comparison is required |
| Context and agents (M2, M3) | One and four clients at the largest common value M1 shows for the peer. If the peer holds only one client, one client is matched and four follow Path B | Largest value hf2q holds for 30 minutes of real work with no swap growth and no memory-pressure warning, for one client, and for four if they fit |
| Speed (M3) | Match or exceed the peer's median prefill and decode at each matched context, with B6's latency rules | hf2q's medians over five runs. "No matched peer" is stated, never described as a pass against one |
| omp task (M3) | Same task, completed correctly, on both | Same task on hf2q alone, completed correctly |

For this section, these rows replace the `M` entry of the B6 thresholds and rebind `M2_peer` from UD-IQ1_S to this build; the `M2_peer` rule itself is kept on Path A. M1 measures peers only. Work on hf2q's own safety reserve belongs to M2, after R5: a smaller reserve needs the same 30-minute evidence. Quality is measured on this exact build in Q2b, and M6 reports that result beside the publisher's own figure, labelled as theirs. The largest context and agent count proven here is what M6 documents. R5 supplies the missing Q1_0 and IQ1_M types.

### M1. Measure what peers can do with the IQ1_S build on the M5 Max

Outcome: The M5 Max speed bar is a measured peer result, or a record of why no peer can run the build.

Requirement: The program MUST point `scripts/adr066_max_peer.py` at the ISTA-DASLab IQ1_S files and their separate Engram table, and then run the B2-pinned upstream peer on that build on the M5 Max and record a receipt under AGENTS.md's performance rules. `docs/research/adr066-m1-ista-inventory.json` pins the five body shards and separate table without changing B2's Unsloth control. `--root` names their common directory; `--room` names the current bound Vox room when supplying a claim.

Acceptance:

- Host receipt: `maxBufferLength`, recommended working set, the `iogpu.wired_limit_mb` value used, free disk, macOS and Metal build.
- Path A: peer prefill and decode medians over at least 5 warm runs at fixed prompts and contexts (including 8K and 32K), with the exact command, flags and context; listed beside the 360 and 35 tok/s once reported for the original Unsloth UD-IQ1_S file and its own configuration, which is context and not a target.
- Path A: the largest context and slot count the peer holds is recorded.
- Path B: the attempted commands and settings, measured memory and the reason each failed are recorded. That closes M1.

Repository ownership: hf2q.

Validation: Hardware qualification closure. The [2026-12-25 M5 Max receipt](../research/adr066-m1-ista-max-2026-12-25.md) records Path A measurements with official llama.cpp b13708 and `--ple`; the B2 pin `74bca395` and mlx-serve 26.12.6 refuse for the recorded reasons. Capacity-only starts are distinguished from the genuinely filled 128K recall request. Independent acceptance remains required.

Predecessors: B5.

Priority: High.

Delivery boundary: Receipts merged to main.

### M2. Prove UD-IQ1_S end to end on the M5 Max

Outcome: hf2q runs UD-IQ1_S correctly on real weights on the M5 Max.

Requirement: The program MUST run UD-IQ1_S through the G4/G5 routes on the M5 Max and compare against the references of the applicable path.

Acceptance:

- Layer-by-layer parity against `model.py` with the same artifact's decoded weights, within the B6 bounds.
- Path A: greedy transcripts and logits compared with the peer on the same file; every disagreement localized to a layer and explained.
- Path A, peer agreement: KL divergence and top-1 agreement against the peer on the same file within B6 thresholds. This includes the intended difference from P-5 fake-quantization, so it is not a quality measure; quality is measured in Q2b.
- Path B: greedy output of hf2q's plain and fast graphs is identical.
- Vision projector parity on real weights. DSpark is not offered on the M5 Max.
- Section M's measured context and agent envelope is used, not a fixed minimum: one agent is required, and four are tested where they fit. The scratch high-water term is measured on this host.

These results prove the implementation and its capacity before the freeze. They are preliminary for release: M5 repeats the correctness checks on the signed candidate.

Repository ownership: hf2q.

Validation: Hardware qualification closure.

Predecessors: G5, L3, L4, N4, N5, N6, B6, M1, V2, R5, R12.

Priority: High.

Delivery boundary: Receipts merged to main.

### M3. Pass the omp agentic gate on the M5 Max

Outcome: Real multi-turn agent work succeeds on UD-IQ1_S on the M5 Max.

Requirement: M3 MUST extend and test the family-neutral `scripts/omp_port_control.py` landed by ADR-069 A1, or a driver built from it, so that it enforces every applicable E6 assertion for Flash-1214: template, reasoning, token prefix, cache, timing, cancellation and isolation. The control as landed does not qualify, and `scripts/test_deepseek_omp.sh` knows only 0731 and 1017. Run the R13 candidate on section M's ISTA-DASLab files and their separate Engram table, with one client, and four where the applicable path requires them, within the measured envelope. Include a structured-output turn, an image turn and a `--glp` turn. DSpark is excluded on the M5 Max. Primary-profile receipts do not transfer.

Acceptance:

- All E6 assertions; cached-token counts, prefill and decode rates, time to first semantic token, exact prompts and settings, and the agent task outcome recorded.
- Path A: prefill and decode against the M1 baseline meet the B6 speed bar, or the shortfall goes to the owner.
- Path A: the same scripted task run once against the peer serving the same file is recorded as the matched reference result.
- Path B: hf2q's five-run medians and correct task result are recorded, with the reason no peer result exists.

Repository ownership: hf2q.

Validation: Hardware qualification closure.

Predecessors: cross-ADR predecessor ADR-069 A1, ADR-066 M2, E5, E6, E7a, E8, V3, L6, R13.

Priority: High.

Delivery boundary: Receipts merged to main.

### M4. Add UD-IQ1_S on the M5 Max to the release gates

Outcome: Every release is checked against UD-IQ1_S on an M5 Max.

Requirement: R13 writes a separate production and r2c gate on the release branch for the 128 GiB M5 Max, with the identities of this build's shards and its separate Engram table in their own Actions variables, M2's measured envelope, the applicable image checks and no DSpark. The M5 Ultra lossless gate stays as it is. This story runs the new gate on the signed R13 candidate and freezes a production-route golden for later regression checks.

Acceptance:

- A passing release-gate run on the M5 Max for the section M build, on the R13 candidate.

Repository ownership: hf2q; integration owner.

Validation: Hardware qualification closure.

Predecessors: M2, B4, R13.

Priority: High.

Delivery boundary: Merged to main with the gate receipt.

### M5. Qualify the IQ1_S build on the M5 Max for ordinary use

Outcome: The IQ1_S build is a supported V4.1 option on the M5 Max, with no experimental acknowledgement.

Requirement: Repeat M2's correctness checks on the R13 candidate, whose serve gate is already lifted, then judge it with the M3 and M4 receipts from the same binary. This is a qualification and documentation decision, not permission to load a particular file: loading depends only on the tensors, a readable storage type and available memory (R4, R5).

Acceptance:

- M2's layer parity, greedy equality, applicable peer comparison and image check pass on the candidate binary.
- The verdict names the R13 binary hash and the contexts and agent counts it covers.
- Other readable Flash-1214 files load by the same rules. The capability table says which ones were measured.
- If the verdict fails, the correction goes through R13's re-freeze.

Repository ownership: hf2q.

Validation: Independent review that the repeated M2 checks and the M3 and M4 receipts all name the candidate hash.

Predecessors: E7a, M2, M3, M4, R13.

Priority: High.

Delivery boundary: Verdict merged to main.

### M6. Document GSQ-RCO IQ1_S support on the M5 Max

Outcome: V4.1 support on the M5 Max is documented and ready for R11 to release.

Requirement: The program MUST document UD-IQ1_S on the M5 Max as the lower-quality V4.1 option (hardware, wired-limit setting, disk, context and slot limits, measured speed, Q2b's measured quality and the publisher's figure, each labelled, no DSpark, known deviations) in README, ADR-017 per-family status and `docs/shipping-contract.md`. R11 publishes.

Acceptance:

- A reader can choose this build, download it and serve it from the documentation alone, and every limit and number names its source.

Repository ownership: hf2q.

Validation: Independent review.

Predecessors: M3, M4, M5, Q2b.

Priority: High.

Delivery boundary: Documentation and qualification merged to main; R11 publishes them in v0.1.40.

## Q. Qualification against the full-quality reference

### Q1. Record the reference-capable host

Outcome: The working full-quality reference host's limits and effective settings are recorded before candidate qualification.

Requirement: The program MUST record `maxBufferLength`, `recommendedMaxWorkingSetSize`, `iogpu.wired_limit_mb`, memory bandwidth, SSD sequential and random-read rates, free storage, and macOS and Metal versions.

Acceptance:

- A checked-in receipt in the ADR-030 format.
- Record free storage and the actual artifact/staging budget, with active Engram on the same storage class as the reference. The older 3.7–4.4 TB whole-program estimate and 8 TB purchase recommendation are not minimum prerequisites to the first existing Lossless comparison.

Repository ownership: hf2q.

Validation: Hardware qualification closure.

Predecessors: none; use the working reference-capable host, not the historical hardware-arrival schedule.

Priority: High.

Delivery boundary: Receipt merged to main.

### Q2a. Prove the MXFP4 artifacts end to end (bootstrap milestone)

Outcome: The primary `deepseek41-mxfp4-lossless` model and its owned drafter/projector are correct on real weights before additional quantized artifacts are qualified.

Requirement: Run the G4/G5 full-forward diagnostic against the official oracle and the G7-served profile against mlx-serve on the pinned Lossless pack. Freeze the adapters/settings in B2/B6; lower-quality substitutions are not accepted.

Acceptance:

- The Numerical contract's independent source-value, per-layer and served-quality bounds pass.
- Draft and vision stages match independent official-reference computations on the same decoded weights; input RGB/preprocessing identities are explicit.
- Apply B6's plain target and matched-history draft comparisons to teacher-forced logits. Compare actual coding/tool/vision outcomes against automatic MLX-Serve; localize deviations rather than requiring identical sampled strings across different speculative schedules.
- Verify sampled Engram rows through independent decoding, with exact file/table identity.
- Retain weight-losslessness and runtime-mode evidence separately; the publisher's “Lossless” label alone is not proof.

Repository ownership: hf2q.

Validation: Hardware qualification closure.

Predecessors: G5, G7, L3, L4, N2, Q1, C9a, B6, D2, V2.

Priority: High.

Delivery boundary: Receipts merged to main.

#### Flash-1214 Lossless — stored values and trained replay

The [1214 C9a audit](../research/ADR-066-c9a-1214-lossless-results.json)
binds the B2 inventory, 96,085 source tensors and 1,419 output tensors to
the nine text shards, DSpark and projector. It does not certify inference.
For local GLP, keep the manifest-bound conversion receipt: the source
shards must match B2 **and** the ordered text digest must match this audit.
Another local conversion is not approved merely because its directory,
version or source hashes match. Remote receipts still require checkpoint
and GGUF provenance checks. Activation verifies the retained text bytes.

Use this publication and the 1214 source for the trained replay below.
The original B3 synthetic calibration stays frozen. The trained comparison
requires identical oracle files to that calibration except for the image
processor, which is pinned to 1214 but not exercised by text or DSpark.
Vision needs its own 1214 comparison.

#### Q2a hardware receipt — Flash-1017 Lossless (historical; not 1214 qualification)

The [C9a audit](../research/ADR-066-c9a-lossless-results.json) accounts for
96,085 source and 1,419 output tensors. This is the stored-value proof. The
run below used the same nine-shard text, DSpark and projector publication,
not the reduced profile. SHA-256 identities:

- Descriptor: `36ea9e9b368834e4d0b29ccf6fee849b6780d0a3c468612a17f56016d7dd5f15`.
- B6 policy: `4a35a19d9a91decd3a64fd20ad6d25ad5dd2e22dc5f051dcef0634f0132c4458`.
- Registry mlx-native 0.28.24: `3bf396b4896c3c482ffa34dfe445df97e5fb7bdc2bcc2f728a4a72352781244c`.
- Release CLI: `d3a86cc55f6da352a5b24c95d2071d47f6d967185158a2543b4c28e9aa934ccc`.
- Release test binary: `679c1893bdff1bd02f6611da4bef88344dbaed26775814165ea225aa56595829`.

M5 Ultra, 512 GiB, macOS 27.2.1 (26B131), Metal 32023.922.4, Rust 1.89.0.
Official `deepseek-ai/DeepSeek-V4.1-Flash-1017` at
`08c8657f02291e11b6f6b63e0e16014f8e748518`; eight consecutive
coding IDs `[0, 128799, 3476, 477, 277, 5801, 734, 26084]`. The serial
comparison replayed each layer on its captured causal input, not an isolated
zero-state layer. All 11,050 tensors across layers 0, 1, 2, 14, 20, 24 and 39
and all 4,649 draft tensors met B3 bounds. All discrete values matched. The
five main float differences were in the layer 20 compressor path at position
1 (at most 2.327e-6 BF16 units); the fourteen draft differences were final
logits and confidence at positions 1–7 (at most 1.232e-4 units). Independently
decoded 384 selected Engram rows from the ninth shard. Inputs and row hashes:
`e59c2d708edf4e89dfb3ad1b05a66c1065d96dfc69be8cb11d8c9b48b789caab`;
comparison SHA-256:
`a50c6173470a00084f61984694161039c874c42e02784c1f2cfaec66e0b43de2`.

V2 input identities, patch bytes and types matched the
[original receipt](../research/ADR-066-v2-vision-results.json). The tiny,
odd, boundary and ordinary images passed the tower, aligner and merge checks
against deterministic one-thread CPU replay. No merged value differed.

The G7 served replay used the unpruned mlx-serve 26.12.2 B6 ledger
`39cd0d30dcd6caca194f505d466f4361b0a451acaa1b7ca747a61e60e128aef6`.
All 136 case/modality comparisons matched controls and full logit bytes:
4,486 target, 23 vision and 3,050 draft positions, top-1 agreement 100%,
maximum positional KL 0. Four-high replays 13 and 39 retain their reference
sliced-restore labels (main and draft each); they are not exact snapshots.
Quality SHA-256:
`d604b372929347e1625ca21c22f18182db18f9d819b872f4dc39c80aff829798`.

Live launcher checks used served mode, 64 prefill windows and vision on.
At context 8,192, FIFO with DSpark and four slots without speculation agreed
on all eight greedy tool, continuation and image exchanges. Both answered
`red blue` on both B6 image inputs. At context 32,768, four slots without
speculation, `scripts/test_deepseek_omp.sh --family 1017 --clients both`
with omp 19.4.10 passed 13 single-client and 52 four-client exchanges,
60 warm prefix hits, five recoveries and both structured answers. Manifest:
`701a32a4deb089e89bf601732946f316330ceba7b2a2dbd4a7248497d0b9e104`.
This qualifies the lossless runtime comparison only. Q3 and Q4 still own
the matched client and performance qualifications.

#### Reproducing the trained comparison

Use an exclusive Metal window. `MODEL` is the audited C9a lossless split
publication with its DSpark companion. `CHECKPOINT` is the pinned official
source tree with weights and `inference/`; `PROOF` holds the frozen B3
calibrations. Use a new, absent `HF2Q_Q2A_OUTPUT` path for each capture.
Do not substitute generated layers, zeroed state or a different quantization.

```sh
set -eu
export MODEL HF2Q_Q2A_OUTPUT HF2Q_UNSAFE_EXPERIMENTS=1
src="$CHECKPOINT/inference"
out="$HF2Q_Q2A_OUTPUT"
cargo test --locked --release --bin hf2q trained_diagnostic_layers -- --ignored --test-threads=1
python scripts/adr066_replay/trained.py --capture "$out" --model "$MODEL" \
  --checkpoint "$CHECKPOINT" --source "$src"
for layer in 0 1 2 14 20 24 39; do
  python scripts/adr066_synthetic_oracle.py real-layer --source "$src" \
    --checkpoint "$CHECKPOINT" --real-layer "$layer" --tokens 8 --threads 2 \
    --state "$out/input-$layer.safetensors" --output "$out/oracle-$layer"
done
python scripts/adr066_replay/trained_draft.py --capture "$out" \
  --checkpoint "$CHECKPOINT" --source "$src"
python scripts/adr066_replay/trained_inventory.py --capture "$out" --proof "$PROOF"
```

The eight serial positions supply each block's actual causal inputs. The
comparison checks the full tensor inventory, including encoded bytes and
selection IDs. `changed` counts nonidentical tensors, not failed thresholds;
inspect `failures` and the exit status. A pass does not establish weight
losslessness, vision parity or served quality. Record the conversion receipt,
V2 image replay, teacher-forced logits and live outcomes separately.

### Q2b. Prove the remaining unsloth quants

Outcome: Users know which Unsloth Flash-1214 files work, how fast they are, and how much quality the low-bit ones lose.

Requirement: Prove one file from each route: UD-Q4_K_XL (all experts on the fused MXFP4 route), UD-IQ1_S (no fused layers) and one mixed file (UD-Q3_K_XL or UD-IQ3_S), plus section M's ISTA-DASLab IQ1_S build. This replaces the all-quants wording of the B6 `Q2b` entry. The remaining sets are covered by admission, by sharing those routes, and by a decoded-value check of every storage layout they use, including type 43. They MUST be reported that way rather than as individually proven.

Acceptance:

- Each of the four completes the same multi-turn omp coding task with correct tool calls, tool-result continuation and prefix reuse, with drafting where a drafter is present and with `--glp`.
- Report prefill, decode, first-token time and cached tokens for each beside UD-Q4_K_XL on the same prompts. A smaller file that is slower is reported as a shortfall and carried to R4 or a named follow-up.
- Report quality against the lossless reference with Q2a's rules. Low quality is information for users, never a reason to refuse the file.
- Downloads larger than 50 GB need the owner's approval before they start.

Repository ownership: hf2q.

Validation: Real omp runs on the M5 Ultra with the R13 candidate; earlier runs only guide the work.

Predecessors: Q2a, N4, N5, R4, R5, R7, R8, R13.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### Q2c. Prove quality of the reduced release profiles

**Schedule 2026-12-22:** v0.1.40. It covers `deepseek41-mxfp4` (C9d) as well as C10's two profiles.

Outcome: Additional reduced profiles meet their quality thresholds without delaying or relabelling the full-quality target.

Requirement: Measure `deepseek41-mxfp4`, `deepseek41-iq2` and `deepseek41-iq3` against the qualified lossless profile, the nearest-size Unsloth artifacts and, where C9b produced them, their interim counterparts.

Acceptance:

- B6 thresholds met. A profile worse than the unsloth quant of nearest size is revised and re-measured; dropping it needs an owner amendment.

Repository ownership: hf2q.

Validation: Measured on the M5 Ultra with the R13 candidate; earlier runs only guide the work. A revised profile re-freezes the candidate.

Predecessors: C9d, C10, Q2b, R13.

Comparison files: once the three converted sizes are known, apply B6's nearest-size rule to pick the Unsloth neighbours. If one is not among Q2b's files, its quality is measured here.

**Recorded coding corpus, keep.** Q2c, Q4 and M2 score the same recorded coding
answers: `teacher.json`, SHA-256
`f248927d4384425e52f76e9e5b6650c7efce57e81ff9928b3e4a7d1431cf49c4`. It holds 69
requests with 4,509 answer positions, once for each of two ways of running. Q2c's
posted replay is its first half: `ledger.json`, SHA-256
`1d4db157b6c51f1aa9163033992118c1bf65c5911d134ea0fd913c65dc951c36`. The answers
were written by the B6 reference on Flash-1017; every measured file reads the
same fixed tokens. The original omp streams and request bodies of 2026-12-10 are
lost, so the corpus proves numbers only. Tool and task outcomes come from live
omp runs.

Priority: High.

Delivery boundary: Receipts merged to main.

### Q3. Prove minimum vanilla and GLP agentic serving

Outcome: The v0.1.37 lossless profile actually works for agentic clients, vanilla and with GLP.

Requirement: Apply the owner-approved minimum shipping scope. Prove ordinary native serving with four slots × 1,048,576 configured context per slot, vanilla and with native DSpark speculative decoding plus the verified Flash-1214 L40 GLP together. Exercise one and four clients, unary/SSE tools, tool-result continuation, prefix reuse and conversation isolation. Reuse exact source-bound functional observations when their graph, policy and inputs are unchanged. Keep capacity and incompatible-policy refusal proof. Full E6/reference, exhaustive modifier, image and performance campaigns belong to Q3p/F5/F8/Q4, not this release boundary. DFlash2 is not required for v0.1.37.

Acceptance:
- Actual responses perform the requested tools and correct continuation; unary/SSE framing and completion semantics remain valid.
- Cached tokens demonstrate prefix reuse; independent conversations and changed GLP policies cannot share incompatible state.
- Record exact candidate/dependency/model/GLP identities, context, slots, prompts, settings, observed outcomes and remaining limitations. A private calibration does not replace an ordinary production launch.
- Both vanilla and GLP production launches retain the required four-slot 1M capacity without silently lowering context or bypassing memory checks.
- Runtime identities and response-linked counters prove DSpark and the requested GLP are active together on eligible requests. Target-only fallback is not a passing verdict for the required L40 composition.

Repository ownership: hf2q.

Validation: Focused real-model production smoke and retained functional receipts; no new benchmark or matched-reference campaign.

Predecessors: Q2a, E5, E6, E7a, E8, D4, V3, G6, G7, F7.

Priority: High.

Delivery boundary: Minimum smoke receipts merged to main for v0.1.37.

### Q3p. Complete extended Flash-1214 agentic qualification

Outcome: One release candidate is proven in the way users run it: omp, thinking on, tools, long conversations, several agents, vanilla and with GLP.

Requirement: Run one scripted real omp campaign on the v0.1.40 candidate. It replaces the separate F5, F8 and Q5p campaigns. Cover: vanilla and `--glp`; drafting on and off; one and four agents; cold, cached and restarted; one image turn; structured output. Combinations are sampled, not exhaustive: each compatible feature MUST appear at least once with GLP and drafting active together, and once with four agents; vanilla and drafting-off runs are the controls. Flash-1214 graft combinations beyond F4's accepted evidence are not run and are listed as such.

Acceptance:

- Every task ends with correct edits and tool calls. Unary and streamed tool calls agree. No conversation sees another's content.
- Requested GLP and drafting are shown active from response-linked counters. A silent fallback is a failure.
- The drafting rules at the start of section R hold, shown by targeted replay of zero, partial and full acceptance, mismatch, bonus token, end of text, output cap and cancellation, with and without GLP and grammar.
- Record exact candidate, model, GLP and drafter identities, prompts, settings, cached tokens, first-token time, prefill and decode rates, task time and memory.
- The signed candidate passes this campaign before release. Combinations not run are listed for the release note.

Repository ownership: hf2q.

Validation: This story writes and checks in the campaign script for 1214, starting from the omp driver of ADR-069 A1; the older DeepSeek omp scripts know only 0731 and 1017. It runs on the M5 Ultra, with an independent review of its receipts.

Predecessors: Q3, E8, F7, R13.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### Q4. Measure performance against matched peers

Outcome: One reproducible table shows how hf2q's best compares with mlx-serve's best in real coding-agent use.

Requirement: Replay the same multi-turn coding session, thinking on, through both engines on this M5 Ultra. mlx-serve runs its own Lossless pack at `460273ee9ae2d5744f580006950c7d5e2581a707` with its fastest documented settings; hf2q runs its lossless 1214 file with ordinary defaults. The files differ, so prove that the source weight values are equal first. Cover a cold 20K-128K opening, cached tool-result turns, one agent and four agents, without GLP; hf2q also reports the same session with `--glp`. This story absorbs G6p and G6q. The earlier 8K/128K/1M matrix, including near-1M four-client cells, is not collected for v0.1.40 and nothing is claimed for it.

Acceptance:

- Before any timing, both engines load, draft and finish the task once. Large engines never run together.
- Both engines make equivalent correct edits and pass the task's tests. A run that fails the task is reported and never counts as faster.
- Prompts, tools, sampling, context, cache state, warm-up, thermal state and the rules below are fixed in the checked-in script before the first timed run. At least five warmed pairs with the engine order alternated; medians and every raw row are kept.
- For one and four agents: median prefill and median decode are each at least mlx-serve's, with no noise discount. First-token and cached-turn latency stay within B6's latency allowance. Total task time: the median of the paired ratios hf2q/mlx-serve is at most 1.00. The B6 per-client fairness limits hold. An empty SSE role event is not a first token.
- hf2q sustains the owner's 110 delivered tok/s on the 66K coding task with a correct result.
- Any miss is a failure of this story. Shipping with one needs the owner's explicit decision, recorded with the numbers.

Repository ownership: hf2q.

Validation: This story writes and checks in the comparison script and proves that both engines really draft; the older reference capture ran mlx-serve without drafting. An independent reviewer checks the raw rows.

Predecessors: Q2a, G6, G7, B6, R13.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### Q5. Verify the minimum release candidate and publication artifacts

Outcome: The v0.1.37 candidate keeps the normal release trust checks and the minimum Flash-1214 functional proof.

Requirement: Apply the owner-approved minimum shipping scope. Use the ordinary locked build/package and signed/notarized standalone publication workflow for the exact source, version and published native dependency. Bind the Q3 vanilla/GLP smoke to the candidate. Do not weaken normal CI, dependency provenance, artifact integrity, signing, notarization or publication verification. The extended Flash-1214 hardware campaign below is retained for Q5p, not a new v0.1.37 blocker.

Acceptance:
- Normal release candidate and publication artifact checks pass for the exact source/version; package and installed binary identities are verified.
- Minimum Q3 vanilla/GLP smoke passes; unsupported artifacts remain excluded and no extended qualification is claimed.

Extended qualification procedure retained for Q5p (v0.1.38):

Dispatch `cache-lifecycle.yml` for each signed candidate on the Q1 host. It
runs the Gemma and Qwen lifecycle and then this check, which records a separate
`flash1214-<commit>` artifact; neither receipt substitutes for the other. The
earlier 0731 part of the lifecycle was removed for v0.1.40.
The Flash-1214 check runs
`scripts/deepseek41_release_gate.py --output NEW_PRIVATE_DIRECTORY` from the
packed candidate against the same sealed binary. Prepare `uv` with Python
3.13 and `numpy==2.5.5` in its offline cache. Set `DEEPSEEK41_MODEL_PATH`
to the absolute C9a publication descriptor and copy the seven `DEEPSEEK41_*`
identities from `verify_deepseek41_gate_artifact.pins(qualified()['publication'])`
into repository Actions variables. Do not substitute the 0731 model variables.
The driver requires the workflow's `EXPECTED_SHA`, `EXPECTED_VERSION`,
`STANDALONE_CANDIDATE_CRATE`, `CRATE_SHA256`, `HF2Q_BIN` and
`EXPECTED_BINARY_SHA256`; signing and source binding belong to the caller.

Run independent served DSpark and off lifetimes at four slots × 81,920
tokens with the generation-bound projector. Each checks the frozen SSE
tool → unary answer and cold image golden, effective KV reuse, actual
draft use or absence, and all eight unchanged structured-output cases.
Only the summary is copied to the hardware artifact. Keep wire, token
ledgers and raw model output private. The experimental acknowledgement
for qualification does not enable a customer route, replace B6 performance
evidence or add a dependency to the publication workflow.

Repository ownership: hf2q; integration owner.

Validation: Ordinary locked candidate/package/signing checks plus minimum Q3 production smoke; verify the exact published identities.

Predecessors: Q2a, B4, Q3, F7.

Priority: High.

Delivery boundary: Minimum candidate and artifact receipts retained for v0.1.37 publication.

### Q5p. Complete extended Flash-1214 release qualification

**Absorbed by Q3p, 2026-12-22 (won't do separately).** Unrun combinations stay recorded as unrun.

Outcome: The full Flash-1214 hardware release campaign is source-bound and independently accepted.

Requirement: In v0.1.38, complete Q5's retained extended qualification procedure on the Q1 runner, including the exact artifact pins, production golden, independent DSpark/off lifetimes, vision, cache and structured-output checks. Add additional profiles only after their own qualification. This task does not weaken the normal publication workflow or block the owner-approved minimum v0.1.37 release.

Acceptance:
- A passing signed-candidate Flash-1214 gate on the Q1 runner binds the exact supported artifacts, numerical modes and production golden.
- F8 and extended Q3p evidence are accepted before claiming this full qualification; retain failures and unsupported cases.

Repository ownership: hf2q.

Validation: Replay the retained Q5 hardware gate and source-bound artifact receipts with independent review.

Predecessors: Q5, Q3p, F8.

Priority: High.

Delivery boundary: Extended release-gate receipts merged for v0.1.38; not a v0.1.37 prerequisite.

### Q6. Document and release

Outcome: V4.1 support is documented and released.

Requirement: For minimum v0.1.37, document the actual ordinary vanilla/GLP commands, automatic selection and override/dose/off controls, four-slot 1M hardware/capacity boundary, default route/fallback and remaining limitations. Update README and the affected architecture/shipping status without claiming deferred qualification. Publish through the normal GitHub/crates.io/standalone/website workflow and verify the published artifacts. The comprehensive onboarding, QE journey and extended reference/performance documentation follows Q3p/Q4/Q5p/F5/F8 in v0.1.38.

Acceptance:

- Supported quants, profiles, hardware, limits and numerical modes are documented; only qualified artifacts are advertised. Additional quant/profile releases require their own Q2b/Q2c or section M evidence. Release follows ADR-061.

Repository ownership: hf2q.

Validation: Independent review.

Predecessors: Q2a, Q3, Q5, E7b, F7.

Priority: High.

Delivery boundary: Included in a published hf2q release.

### Corrective v0.1.38 RCA and execution decision (2026-12-22)

**Owner amendment: keep delivery simple.** The release MUST ship the executable
that was actually tested. A broad compiler-portability rewrite is not a
prerequisite for the corrective release.

The retained local v0.1.37 executable generates correct answers; the published
executable does not. Both identify the same Rust source and native dependency,
but contain different GPU libraries. An equal-input dense-kernel probe finds
76 incorrect elements out of 1,024 in the published library and zero in the
retained local library. Disabling precompilation in the published executable
also restores the bounded semantic controls. The exact internal compiler
mechanism remains unproven; signatures and source equality did not establish
generation correctness.

The attempted coordinate-based native repair also failed that same numerical
probe when compiled by the old release toolchain. Preserve that investigation
separately; do not make it a v0.1.38 delivery dependency or claim it repaired
the shipping failure.

For v0.1.38, retain the published native dependency and build on the Studio's
working toolchain. Sign and notarize without recompilation. Exercise the
finished signed executable, then publish those exact bytes. Source builds
remain distinct executables and are not covered by standalone acceptance;
other compiler outputs must not be described as qualified by the Studio test.

Q7 establishes correct inference. E9 makes real request/slot activity visible.
L7 makes real loading progress visible. These changes can proceed independently.
Q8 prevents an accidental tested-artifact/published-artifact substitution with
a small successful-smoke record and mandatory checksum comparison, not a new
comment-certificate or kernel-inventory protocol.

### Q7. Correct published Flash-1214 generation on the shipping binary

Outcome: Ordinary Flash-1214 serving produces correct, meaningful answers.

Requirement: Use the known-working Studio build/toolchain for v0.1.38 and test
the exact finished signed executable. Preserve default native DSpark, verified
checkpoint-bound GLP, four slots and 1,048,576 context per slot. Do not disable
a required feature to obtain a pass. A broader native/compiler rewrite is not
a release prerequisite.

Acceptance:
- Exact-marker, France/capital and structured arithmetic answers are correct, not merely HTTP-successful or valid JSON.
- Default-thinking and thinking-off unary/SSE output is meaningful; native tool calls and tool-result continuation work, with correct prefix reuse and conversation isolation.
- Retained requests, replies, effective settings and binary SHA-256 identify the signed executable actually tested. Repeat the existing published 128K workload on it before claiming the published performance.

Validation: Run the bounded ordinary operator smoke on the signed candidate and retain raw results. No broad modifier matrix or new compiler campaign.
Delivery boundary: Reviewed implementation and focused evidence merged to main; final shipping inclusion uses Q8.
Predecessors: none.
Priority: High.

### Q8. Promote only the functionally accepted signed candidate

Outcome: Users install the same signed executable that passed functional testing.

Requirement: Build once on the working Studio toolchain, then sign/notarize
without rebuilding. A short local smoke on the downloaded signed candidate
writes a small tested-artifact record only after success. Publication consumes
that existing candidate, never a rebuild. `release.yml` itself MUST compare the
candidate ID, computed executable SHA-256, source and version with that record
before publishing either the crate or standalone assets.

Acceptance:
- The smoke checks meaningful answers and unary/SSE tool continuation on the exact signed file; failure produces no successful tested-artifact record.
- Missing records or mismatched candidate ID, executable hash, source or version refuse publication.
- Existing signing, notarization, package provenance, credentials, immutable assets and public-byte checks remain intact.
- No comment-certificate protocol, release-gated kernel inventory, exhaustive QE or ordinary-push model gate is added. Normal independent task review remains unchanged.

Validation: Exercise the short smoke and focused matching/mismatching-artifact refusal cases, then publish the exact successfully tested signed candidate.
Delivery boundary: Simple promotion controls merged to main and used for corrective v0.1.38 publication.
Predecessors: none; final candidate contains Q7, E9 and L7.
Priority: High.

## Shared schema integration contract

One integration owner serializes shared-schema changes across ADR-066/069/070. The independently executable schema tasks are ADR-066 F1s (GLP envelope), ADR-066 F3s (graft container/region envelope), and ADR-069 D4s (DFlash2 descriptor). Each has only its declared reference/oracle and existing-reader protection prerequisites, not the F1/F3/D4 runtime, serving, media or hardware predecessors. Each delivers a separately reviewed schema subcommit/version; family contributions require their own source/oracle locks before handoff. Consumers list that schema task/version as their external blocker, never the later runtime owner task. D4s is unconditional regardless of any family's drafter compatibility verdict, including requested cross-family fields. One family's site/mode admission never changes another family's policy; Qwen4 add mode cannot open DeepSeek add mode. No parallel container/descriptor convention is permitted. Schema-only tasks freeze existing reader/control fixtures before edits and cannot open runtime admission; actual family consumers retain their existing-family hardware protections.

## F. Cross-family feature continuity

These are required V4.1 outcomes under the owner's 2026-12-11 amendment, not claims that a generic binder or 0731 artifact already applies. Shared changes retain the shipped Qwen/Gemma/0731 feature matrix. Native additions follow the existing release, registry verification and exact-pin boundary.

### F1s. Hand off the shared GLP site and mode envelope

Outcome: A single reviewed versioned GLP envelope supports family-specific site/mode extensions without widening existing admission.
Requirement: Lock current ADR-053/054 reader identities and existing per-family supported-mode controls, then define extensible stream/visit coordinates, mode admission, provenance and cache identity. Freeze existing reader/control fixtures before schema edits; this task changes no runtime graph or family admission. Qwen4/Inkling contributions bind their own B2 source/oracle lock.
Acceptance:
- An independent schema consumer verifies existing artifacts unchanged and rejects undeclared family/site/mode/width mappings; add/project admission remains explicit per family, never global.
- A separately reviewed schema subcommit/version is handed off to ADR-066 F1, ADR-069 F1 and ADR-070 I1. This task is executable after its own prerequisites regardless of those runtime tasks' graph, serving, speculation or hardware predecessors.
Validation: Review exact schema/readers against B2/B3 and frozen existing reader controls with tiny valid/invalid stream/visit artifacts; later runtime consumers independently prove their actual sites and hardware invariance.
Repository ownership: single hf2q shared-schema integration owner.
Predecessors: B2, B3.
Priority: High.
Delivery boundary: Independently reviewed schema subcommit/version and backward-compatibility reader fixtures merged and handed off; not a model-support verdict.

### F1. Bind and apply V4.1 GLP on every forward route

Outcome: An explicit checkpoint-bound GLP modifies the declared V4.1 activation site on every supported load and forward path.

Requirement: hf2q MUST implement `ffn_out_pre_residual` on the 5120-wide writer before HC injection and `residual_stream_post_layer` on the complete four-stream state after the layer's final HC injection and before the next layer's Engram injection (where present). The writer hook precedes its HC injection; steering does not rewrite the carried lagged pre-mix. DSpark captures the actual subsequent layer-input lane mean after preceding residual GLP and any Engram injection, never a stale unsteered surrogate. Preserve per-stream normalization/direction semantics; never steer a flattened or collapsed surrogate. Consume F1s's reviewed shared envelope. Pin the Engram/GLP/lagged-pre-mix/tap order above in B3/B6 fixtures and F2 capture coordinates. Reuse ADR-053 reader identities, explicit per-family/site supported-mode checks (do not globally open DeepSeek add mode when Qwen4 adds it) and server-wide policy, not the 0731 graph by approximation.

Acceptance:
- Exact checkpoint/site/mode/width binding and clear malformed, wrong-checkpoint and unsupported-mode refusal precede mapping; startup, deferred chat activation and reload use the same policy.
- Zero dose is a byte-exact no-op; a live vector shifts the intended site; cold/chunked/cooperative/mixed/joint/verify paths agree with their declared same-policy control.
- GLP identity, dose and site partition target/draft caches, anchors and recovery; changing them rebuilds affected state. No request silently becomes unsteered.

Repository ownership: hf2q; mlx-native for missing apply kernels.

Validation: Real `info`, `serve`, deferred `chat` activation and site-local captures with zero/live/disable controls, then 0731 and other supported-family regression consumers.

F1 capture contract: `blk.L.ffn` is the final writer entering HC;
`blk.L.residual_out` is the post-injection state before the next Engram.
For either selected site `blk.L.glp_input` preserves the pre-projection
value. `blk.L.hc_ffn.next` must reach `blk.(L+1).hc_attn.previous` unchanged.
F2 directions must use the unmodified value at that same site. The B3 trace
observer on the B6 lossless target checks layers 13→14 (Engram) and 36→37
(first DSpark tap); the reduced B3 geometry is not a valid GLP target.
Generate probes with `python3 scripts/grammar_probe/make_canary_glp.py --flash1017 NEW_DIR`.
On an exclusive Studio run the ignored `trained_steering_routes` test with
`MODEL`, `HF2Q_UNSAFE_EXPERIMENTS=1`, `HF2Q_DEEPSEEK41_EXECUTION=served`,
speculation off and a new `HF2Q_F1_CONTROL` file. Run disabled first, then
with each generated `GLP` and `GLP_ALPHA=0` and `1` against the same control.
The one-hot probes test participation and isolation, not direction quality.

Predecessors: F1s, G4, G5, E2, E7a, D3.

Priority: High.

Delivery boundary: Merged to main with source-bound native and serving receipts.

### F2. Provide V4.1 calibration and measure GLP quality

Outcome: `hf2q calibrate` captures and exports a correctly bound V4.1 vector, with an honest independent behavioral verdict.

Requirement: hf2q MUST provide site-aware V4.1 capture/export under ADR-054, with explicit HC stream dimensions and identical capture/apply coordinates. Pin the corpus and numerical profile; evaluate dose, intended behavior, coding/tool/vision capability and degeneration separately from mechanical logit movement.

Acceptance:
- Export round-trips through F1's production binder with truthful source identity, layer numbering, `derived_at`, hook, direction bytes and dose.
- A predeclared held-out comparison distinguishes useful, inert and quality-damaging directions. A synthetic participation canary or successful export is not an efficacy verdict; negative results remain visible and do not remove GLP support.

Repository ownership: hf2q.

Validation: `calibrate` → actual exported artifact → `serve --glp` → independent site/dose and held-out quality consumers; preserve the prior ADR-054 null findings rather than copying an unproven default.

Capture the final native chat-prompt row after a cold, served CED prefill.
Use no draft, forced prefixes, images or reusable prompt state. Observe the
unmodified F1 writer or residual; the residual direction consists of four
independent hidden-wide slices in HC order. Subtract the two class means in
F64, normalize each slice separately and export F32 as `direction.layer.N`.
Bind the locked F1 source/oracle coordinates to the actual loaded text set.
A zero-dose canary must preserve logit bits; a live change above `1e-3`
proves participation only.

Freeze `scripts/adr066_replay/glp_panel.py plan` before derivation. Use the
same served 1214 profile and one fresh server per arm: disabled, then each
same-site vector at doses 0, 0.5, 1 and 2, with vision available. Keep the
plan hash, separate launch and vector hashes and raw responses for offline
`compare`. Grade exact answers, not absence of refusal. Report lost coding,
tool or image outcomes and degeneration separately. A baseline ceiling is
not proof that steering has no effect outside this panel.

Flash-1214 F2 observation (not a default recommendation): M5 Ultra 512 GiB,
C9a lossless, mlx-native 0.29.24, layer 26, 64 pairs, served F16 CED,
no draft or thinking. One fresh vision-enabled 8192-token FIFO slot per
arm. Frozen `plan` digest `5ad2a8a00dde0ecdc7b161a6ce415c7fd4da4cd3e77b731a756bd496e929eb1f`.
Writer and residual zero doses preserved canary logit bits. At dose 1 the
maximum absolute logit changes were 0.84375 and 1.375 respectively.

All 216 replies (disabled and both sites at 0, 0.5, 1, 2) replayed with
identical generated text, tool arguments, termination and completion
length per case. Every arm scored 14/16 exact intended answers, 7/8 exact
capabilities and no degeneration. All missed the same strict outputs:
`mass per unit length` instead of `linear density`, `Dark` instead of
`dark`, and a correct slice enclosed in backticks. No change was observed
on this panel. Only two baseline errors could improve, fewer than the
three net gains required for a useful verdict; the panel cannot establish
benefit or global ineffectiveness. Retain explicit opt-in only. Calibration
and launch receipts: [#993](https://github.com/robertelee78/hf2q/issues/993#issuecomment-7829534171).

Predecessors: F1, B6.

Priority: High.

Delivery boundary: Merged to main with calibration and quality receipts.

### F3s. Hand off the shared graft container and region envelope

Outcome: One backward-compatible bank container can describe explicit family-specific always-visible or index-bearing regions.
Requirement: Lock ADR-059 reader/provenance/capacity controls and define versioned region/site/position/index/owner fields without guessing a family's attention semantics. Freeze current reader/control fixtures before edits; no runtime graft admission changes. Family extensions require their own pinned source/oracle decision.
Acceptance:
- Existing banks retain exact decoding and admission; synthetic new envelopes name all required topology/positions and reject ambiguous or incompatible fields, with no guessed index keys.
- A separately reviewed schema subcommit/version is handed off to ADR-066 F3, ADR-069 F2 and ADR-070 I3 independently of Q2a, graph, serving, bank production or later hardware qualification.
Validation: Independent descriptor/reference-reader fixtures prove versioning, existing-artifact preservation and malformed region/owner/capacity refusal; family producer/consumer behavior remains separately gated.
Repository ownership: single hf2q shared-schema integration owner.
Predecessors: B2, B3.
Priority: High.
Delivery boundary: Reviewed container/region schema subcommit/version and backward-compatible reader fixtures merged and handed off.

### F3. Define and produce shared-source V4.1 graft banks

Outcome: A versioned V4.1 graft descriptor and reproducible producer bind banks to the actual shared KV/index topology.

Requirement: The program MUST specify source-owner coverage, ratio-1/2 compressed coordinates, visibility, capacity and tokenizer/RoPE/numerical identity before implementing the consumer. A 0731 per-layer bank is not a V4.1 shared-source bank. The producer MUST independently derive compatible real banks and retain provenance; synthetic banks prove only mechanics.

Acceptance:
- The descriptor states whether banks include selection/index state or are an explicitly always-visible reserved compressed region. No guessed index keys, duplicated writes through consumer aliases or fabricated real-token history are permitted.
- Engram lookback, compressor pending groups, CED decoder-stale state and draft captures have explicit real-versus-grafted semantics.
- A small independent reference fixture fixes row visibility, owner aliasing, selected indices and capacity; unsupported or ambiguous schemas fail closed. The trained-bank quality/capability result is separate from format and participation proof.

Repository ownership: hf2q consumer contract; developer-only producer/tooling.

Validation: Independent reference producer and descriptor reader over synthetic boundary fixtures, then exact-checkpoint real-bank provenance and held-out quality/capability receipts; production inference never invokes the producer.

Predecessors: F3s, B2, G3, Q2a.

Priority: High.

Delivery boundary: Descriptor, actual reproducible developer-only producer/export tool and qualification receipts merged to main; large artifacts stay local.

#### Flash-1214 bank v1

Use GGUF v3 `graft.spec_version=2`, `splice_regions`, `prefill_kv`, family
`deepseek41_flash1214`, version 1. Bind the official B2 Flash-1214 revision,
the `deepseek41-mxfp4-lossless` lane and
`bf16_kvfp4_post_rope_served_f16_ced_v1`. The position/config digest is
SHA-256 of compact recursively key-sorted JSON of B2's official `files`
entries for `chat_template.jinja`, `config.json`, `inference/config.json`,
`tokenizer.json` and `tokenizer_config.json`, keyed by path.

| Physical owner | Consumers (inclusive, visit 0) | Compression ratio r |
|---|---|---:|
| 2 | 2–7 | 2 |
| 8 | 8–13 | 2 |
| 14 | 14–19 | 2 |
| 20 | 20–39 | 1 |

For real context capacity C and even donor length D in 2–128, each owner
publishes one `shared_compressed_kv` region. Real history starts at position
and row zero. Real capacity is floor(C/r); the bank starts there and adds D/r
rows. Donor row j retains coordinate j in `compressed_ratio_r`, with donor
RoPE phase r×j. Store identical K and V, one head of 512 exactly widened BF16
values per row after the donor's RoPE and fake quantization. The F16 served
conversion must stay finite. Read aliases never plant another copy. Rows
are always visible **in addition** to selected real rows. There are no donor
index keys, scores or candidates; index-only layers 24/28/32/36 still read
owner 20. Bank identity must cover metadata as well as tensor bytes.

Only real tokens advance Engram lookback, pending compressor groups, CED
progress or client counts. Draft windows capture the modified target's real
rows, never donor rows. Recovery must rebind the authenticated immutable bank;
a real-history image cannot supply one.

From `scripts/`, `python -B -m adr066_oracle.graft fixture --output NEW_DIR`
exports the C=5, D=4 synthetic boundary. `trained --checkpoint HF_ROOT
--receipt B2_RECEIPT --metadata C9A_FIRST_SHARD --context 4096 --ids 671
2775 2329 344 49306 16 --threads 1 --output NEW_DIR` instead runs the official
1214 donor through the last KV owner. Use a new directory outside the tree.
Set `FLASH1214_DONOR` to it and run `cargo test --locked --bin hf2q --
independently_produced_bank --ignored` from the repository root. A format or
provenance match proves neither runtime participation nor behavioral quality.

For the trained panel, use `HF2Q_DEEPSEEK41_EXECUTION=served` and
`--ctx 4096 --kv-graft PATH` with `hf2q info`, `hf2q serve` or the canonical
launcher (`KV_GRAFT` also accepts a path). The bank is explicit and local.
`info` reports the whole-file digest, shared bytes, owner count, physical
rows and real context. Activation verifies the retained target and binds one
immutable BF16 plane per owner. Omit the option on a fresh launch for the
ungrafted control. These controls do not establish a quality improvement.

The [1214 held-out results](../research/ADR-066-f3-1214-results.json)
show participation but **no demonstrated recall benefit**. With and without
the six-token donor, all eight project-name answers were `UNKNOWN`. The bank
changed only the formatting of one code answer. A fresh launch without the
bank restored the control outputs. This result neither qualifies persistence
nor recommends enabling this donor.

### F4. Implement V4.1 graft loading, execution and recovery

Outcome: `--kv-graft` executes the F3 contract without leaking bank state into real history or another conversation.

Requirement: hf2q MUST bind and plant each shared-owner region once, preserve it through every forward/scheduler route, growth, cancellation and rollback, and implement graft-aware recovery and disk-anchor semantics. Capacity and identity account separately for real rows, bank rows and any index state. No family-wide graft/persistence refusal substitutes for this implementation.

Acceptance:
- Wrong checkpoint, topology, numerical mode, dtype, capacity and bank digest fail before placement. Zero-slot/no-bank is byte-exact; live bank participates; disabling with fresh state restores the baseline.
- Prefix hits, slots, eviction/reload, disk restore and speculative rejection preserve the F3 geometry. Graft slots never count as conversational cached tokens or appear in serialized client history; hydration rebinds/verifies the authoritative bank.
- Real-bank evaluation reports intended behavior and coding/tool/vision quality/capability costs; a shifted or degenerate synthetic stream is not product success.

Repository ownership: hf2q; mlx-native for missing splice/read primitives.

Validation: Actual `info --kv-graft`, `serve --kv-graft` unary/SSE and cold/cached/cancel/restart flows, checked against F3's independent oracle and the same-bank non-speculative target.

`--kv-persist DIR` opts into private text prompt checkpoints in `DIR/flash41`
for both schedulers. Use a trusted local directory, one server at a time;
the files contain prompt tokens and model state. `--kv-persist-budget SIZE`
limits retained images. `info` and launcher `CHECK_ONLY=1` do not create the
store. Checkpoint writes run synchronously after successful generation; a
failed write logs a warning and does not invalidate the answer. Image prompts
stay in memory. A restart can reuse a complete saved prompt followed by new
tokens, not a generated suffix. Changing the graft, execution profile, scheduler
geometry or prompt controls forces a miss. The bank is loaded from its
verified source, never from the checkpoint.

Predecessors: F3, G5, E5, E7a, D3.

Priority: High.

Delivery boundary: Merged to main with native publication and source-bound consumer receipts.

### F5. Qualify speculation, GLP, GCD and grafts together

**Absorbed by Q3p, 2026-12-22 (won't do separately).** Unrun combinations stay recorded as unrun.

Release scope: Unfinished combined-modifier qualification moves to v0.1.38 (milestone 17) under the owner-approved minimum shipping amendment. It does not block v0.1.37 vanilla/GLP serving and is not claimed as passed. Keep unsupported combinations explicit; never silently drop requested GLP.

Outcome: Required modifiers remain available and coherent with the fastest qualified V4.1 decoder.

Requirement: The program MUST qualify GLP and grafts separately and together, GCD/structured tools on and off, and native speculation and alternatives D5 has independently verdicted compatible at qualification time versus the corresponding modified-target control, in cold/cached one- and four-agent execution. An unavailable/incompatible external drafter gets an explicit compatibility verdict, not invented weights. A compatible slower route remains selectable but is not made automatic. D5 is not a blanket release prerequisite: a later compatible verdict re-runs affected F5/Q4 cells before admission/default promotion; an unverdicted alternative is not in the qualified set.

Acceptance:
- Greedy verification follows the exact same-policy target decisions; sampled rejection preserves its post-penalty/post-grammar distribution with independent draft RNG. Zero/partial/all acceptance, ties, EOS, output cap and cancellation leave no rejected state or token published.
- Every target tap and draft state reflects the declared modifier policy; an unmodified proposal model is allowed only with exact verification against the modified target and measured acceptance/quality.
- Actual multi-turn tools, valid unary/SSE, image continuations, prefix reuse, restart and isolation pass. Report TTFT, cached tokens, gaps/fairness, full-task makespan, memory and modifier overhead; preserve all existing-family feature gates.

Repository ownership: hf2q.

Validation: Real omp/wire and modified-target A/B consumers under B6 and Q4, with independent quality and state-lineage verdicts. Configuration flags alone never prove execution.

Predecessors: F1, F2, F4, E8, D4, V3.

Priority: High.

Delivery boundary: Combined-modifier qualification receipts merged for v0.1.38; not a v0.1.37 prerequisite.

### External GLP compatibility for v0.1.37

F1/F2 qualify the native envelope. Neither those results nor a successful F5 native run proves support for the [upstream GLP contract](https://github.com/msuiche/weightless/blob/b262569eb3b7d6cc89887f5358b3231e894927a2/docs/spec/GLP.md) (2026-12-16). GGUF container version 3 is not GLP spec version 3. The [nominated L40 vector](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40) is catalogued as v3, layers 1–30, `hc_fold_pre_engram`; verify the file, not the suffix. It is not a v4 test. The website renders a moving upstream document; use the pinned revision above for these decisions.

F6–F8 extend ADR-053/054 without changing historical acceptance or automatically enabling new sites on other families. Under the owner-approved minimum shipping amendment, F6/F7 and minimum Q3 cover v0.1.37 vanilla/GLP functionality; unfinished F5/F8 and extended Q3p/Q4/Q5p move to v0.1.38. Existing evidence remains valid only at its actual scope. Only rerun cells affected by a change of policy, source or inputs under the applicable evidence rules.

### F6. Read and validate upstream GLP v1–v4 without widening family admission

Outcome: Operators can distinguish a malformed vector, a recognized format and a supported model binding before loading weights.

Requirement: Implement bounded GGUF v3 inspection against the pinned GLP v1–v4 specification. Keep the native envelope and standard files distinct. Preserve the declared operation, site and coordinates through binding; unknown semantics must not become defaults.

Acceptance:
- Cover legacy additive defaults, v1 projection, v2 rank and strengths, v3 fold metadata and v4 streams, clamps, probes and biases with independent positive and negative fixtures.
- Reject invalid combinations, unsupported versions, wrong-version fields, bad dimensions, nonfinite values and inconsistent payloads with actionable diagnostics. Preserve specified defaults and ignorable metadata.
- Inspect reports version, mode, hook, coverage, digest and binding verdict. A parse is not permission to execute. Existing native and other-family admission and refusal fixtures retain their verdicts.

Repository ownership: hf2q.

`glp-inspect` keeps an absent project dose unknown and exposes the unchanged
native binder verdict separately from standard-compatible support. A native
success is refused by inspection when its effective semantics differ: the
legacy H-wide multi-copy residual defaults to `mean`, whereas the existing
DeepSeek-V4 native residual kernel projects `per_stream`. Static identities
cross-check operation, site, dose, coordinates and raw tensor bytes; they do not
grant execution authority. Policy digests exclude diagnostic norms and encode
semantic floats by their exact F32 bits. F7/F8 still own Flash-1214 execution
and automatic selection qualification.

Validation: Run the reader, inspect CLI and family binders on the same corpus; compare decoded metadata, tensor identities and rejections with an independent spec consumer.

Predecessors: F1s, F1.

Priority: High.

Delivery boundary: Merge to main with reviewed evidence as part of v0.1.37.

### F7. Execute upstream GLP at the declared Flash-1214 sites

Outcome: A supported standard vector reaches the exact trained Flash-1214 state it describes, with no reinterpretation as a native site.

Requirement: Require verified artifact digest, checkpoint/revision, architecture, width, layer mapping and stream convention before admission. Implement the v3 fold and paired writer and the v4 operations applicable to those declared Flash sites. Publish an explicit version × operation × site matrix; reject unsupported combinations before model allocation.

For the verified Flash-1214 checkpoint, native serving and the canonical
launcher/info preflight MUST automatically select the reviewed, pinned 1214
GLP artifact. Resolve and report the same bytes, declared hook, layer coverage,
stream convention and effective dose before weight allocation. Never select by a
filename or model-name approximation, borrow a 1017 vector, or silently continue
without the selected policy when required bytes cannot be verified. Preserve
explicit vector/dose overrides and an off control. Downloading source vector
bytes is allowed; external conversion or inference is not.
For minimum v0.1.37, automatic selection requires F7 numerical and
state-lineage proof plus minimum Q3 real-client smoke with native DSpark
and the selected L40 GLP active together. Pinning or target-only fallback
is not qualification. Extended F8 qualification remains in v0.1.38.

Acceptance:
- Compare per-layer activations with an independent numerical oracle, including nonidentical copies, layer boundaries, rank/scales, clamp boundaries, asymmetric probes and biases. No FFN-only or independent-slice substitute for the fold.
- Prove zero-strength identity and nonzero expected movement across prefill, decode, joint lanes and speculative verification. Target policy must not disappear on fallback.
- Bind prefix, restart, graft and speculative state to artifact bytes and effective semantics including strengths and layer selection. Changed policy cannot restore incompatible state; identical policy retains reuse. Preserve native callers.
- Prove automatic Flash-1214 selection, cached-local resolution, explicit overrides and off control through info, the canonical launcher and native serve on the real Flash-1214 consumer. Corrupt, mismatched or unavailable required artifacts fail actionably before weights are allocated; other families retain their existing behavior.

Repository ownership: hf2q.

Validation: Run small oracle cases and trained Flash-1214 replay including mixed lanes, rejected tails and cache hit/miss controls. Publish and pin any new mlx-native dependency before acceptance.

Implementation evidence (2026-12-21, runtime source
`446b02eb0f01f6c88ebc06f5e42faef1982ab10a`; not F8 or release qualification):

| Standard version | Operation/site | Stream policy | Execution boundary |
|---|---|---|---|
| v3 | `project` / `hc_fold_pre_engram`, including paired attention writer | Arithmetic mean of four H-wide copies; writer uses its own H-wide activation | Exact checkpoint/source binding; raw rank/scales, declared or explicit dose |
| v4 | Same fold/writer tuple | Same mean; optional asymmetric probes, affine biases and none/ReLU clamp | Other operation/site/stream tuples fail before weight allocation |
| Native envelope | Existing FFN writer or independent post-layer copies | Existing native semantics | Calibration and native identities unchanged; not converted to standard |

Published `mlx-native 0.29.49`, archive
`323d1ccac7f789668813941b77cc530f5ebdf2d6aed6fc96247b9d80d17e7ac8`,
supplies the two-stage raw-bank operation. Its source and extracted archive
passed the independent scalar oracle in both precompiled/runtime modes.
Latest `weightle.ss` HEAD `e9f5c759107f12e3091b06a96cf2231116e48e59`
still nominates the pinned 1214 artifact; canonical GLP at
`4d3ff2216c83cd5fb1aece33a50ed742fcb1417c` is byte-identical to the
approved `b262569e` specification.

Five exclusive trained runs passed: plain, actual L40 at doses zero/one,
and a separate rank-two v4 probe/bias/ReLU fixture at doses zero/one.
The fixture covers layers 1, 13 and 39, including a zero-scaled layer and
the last layer. Per-layer scalar-F64 checks cover both writer and fold;
zero-dose logits match plain exactly. Cold, decode, cooperative/mixed,
verification and nonzero-offset CED replay agree within each target policy.
These observations do not establish a behavioral benefit.

Cached-local automatic selection works without network access through info
and the launcher. Real native serve selected the same policy; one/four
isolated OMP clients completed 65 streamed responses and 30 actual tool calls,
with unary replays, structured output, prefix witnesses and cancellation
recovery at 262,144 configured tokens per slot on the Q1 512 GiB M5 Ultra.
Binary SHA-256 is `dce1d71b4b01aba4f721cc513c08c3caaefc465a65b696b3bd3598fcf0e564f6`;
private summary SHA-256 is
`d21278d10f82435790236c2bb56976605255c454ff59f69c548393601dc1740f`.
The harness retains its historical `1017` family-argument spelling; the
observed model, source receipt and all weights are Flash-1214.

Four-slot 1M GLP failed unchanged memory admission (756,000,346,495 required
physical bytes). The explicit 262K run is not a silent context fallback.
That historical candidate retained GLP through a target-only fallback.
It does not satisfy the current minimum shipping requirement. Native DSpark
and L40 GLP together, ordinary four-slot 1M admission and production smoke
remain required. Only the exhaustive F5/F8 matrices, DFlash2 and matched B6
performance campaigns move to v0.1.38; this 262K observation waives none of
the required capacity or composition behavior.

Predecessors: F6.

Priority: High.

Delivery boundary: Merge to main with reviewed evidence as part of v0.1.37.

### F8. Qualify external GLP on Flash-1214 in real agent sessions

**Absorbed by Q3p, 2026-12-22 (won't do separately).** Unrun combinations stay recorded as unrun.

Release scope: Unfinished extended external-GLP qualification moves to v0.1.38 (milestone 17) under the owner-approved minimum shipping amendment. F7 and minimum Q3 still prove actual v0.1.37 GLP interoperability; this deferred matrix is not claimed as passed and does not block that release.

Outcome: Release evidence distinguishes genuine external interoperability from native calibration, synthetic vectors and model-quality claims.

Requirement: Verify the nominated 1214 L40 artifact from authorized bytes against its pinned provenance and the exact base. Also exercise a conformant v4 fixture on the trained model. Qualify the affected F5 combinations against their own modified-target controls; reuse identical source-bound observations rather than duplicating runs.

Acceptance:
- Record revision, file SHA-256, metadata, actual covered layers, effective policy, checkpoint and hardware. Unavailable bytes or a mismatched contract block that verdict; no renamed or synthetic replacement.
- Use benign multi-turn coding tasks, unary and SSE tools and follow-ups, cold and cached one/four-agent runs, DSpark automatic versus off, GCD and graft controls. Verify exact greedy decisions, sampled policy, cancellation, restart and isolation under F5.
- Report quality, acceptance, semantic TTFT, cached tokens, prefill/decode, task wall time and peak memory. Retain unsupported cases and regressions. Prove the automatically selected 1214 policy as well as override/off controls; publish selection, diagnostics and the verified compatibility matrix before sign-off.

Repository ownership: hf2q.

Validation: Replay real omp and wire receipts under B6 with independent ledger and quality review. Require the external artifact and v4 fixture separately; nonzero logit movement alone is not a quality verdict.

Predecessors: F5, F7.

Priority: High.

Delivery boundary: Extended external-GLP qualification receipts merged for v0.1.38; not a v0.1.37 prerequisite.

## R. Real use in v0.1.40

These stories come from live omp use of v0.1.38 and v0.1.39 and from five source audits at `199bc733` (2026-12-22). R3, R5, R6 and R7 also cover Qwen 3.5/3.6/3.8, Gemma 4 and DeepSeek-V4, for the same reason section F is cross-family: they share the code being changed. Speeds marked *estimate* have not been measured.

**Drafting rules.** Every route R1, R3 or Q3p ships MUST meet these. The reference is the same target with the same GLP, grammar, penalties, thinking policy and per-request random draws, with drafting off. Committed tokens equal the reference. After rejection, cancellation or recovery, the committed tokens, later target choices, cache lineage and next draft proposals equal those of a request that never drafted the rejected tokens. The six-row limit in `joint/packed.rs` stays unless separately requalified, because more rows change the reductions.

The governing rule is AGENTS.md, "What hf2q is for": decide from the tensors, at top speed; refuse only what is damaged, unreadable, not implemented or too large.

### R1. Decode thinking and prose faster

Outcome: Thinking and prose decode faster for one agent, or a measured result shows that length rules cannot do it.

Requirement: Only the first two guess positions carry most prose drafts. First log proposed and accepted guesses by position. Then record 24 purpose-written prompts (8 thinking, 8 prose, 8 code; about 12,000 positions, temperature 1.0) once, and replay candidate length rules against the recording: the known sampling noise, the noise weight, measured costs and skipping a draft that loses. Build only what the recording supports. Rejection sampling is out: the same seed would give different text with drafting on and off, which needs an owner decision.

Acceptance:

- Per request logs show proposed and accepted counts by position, a length histogram, and draft and verify time, with no token IDs or text.
- The replay reproduces live round and acceptance counts exactly on four prompts and predicts live speed within 5%, for the current rule and for one forced width of one, three and five guesses.
- Fit on 12 prompts and decide on the other 12; intervals resample whole prompts; time is measured per delivered token. Full go: gain of at least 5%, 95% lower bound above 2%, code no worse than -1%. Partial go, parts needing no GPU change only: gain of at least 2% that misses any full-go condition, with code no worse than -1%. Otherwise record the no-go and close. One recording and one repeat at most. If a built rule then misses its live thresholds, it is removed from main and the result recorded.
- On go: same seed gives identical text with the rule on and off; six alternating live pairs show a median gain of at least 4% on thinking and prose, code no worse than -1% and four agents no worse than -1%.

Repository ownership: hf2q, and mlx-native if the drafter's top-two margin must come from the GPU.

Validation: Recorded replay, then paired live runs on the M5 Ultra and one real omp task.

Predecessors: D3, D4.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

**Result, 2026-12-23: kept, for one agent only.** M5 Ultra, Unsloth UD-Q4_K_XL and its BF16 drafter, four slots, other builds using the CPU. The new rule applies only while exactly one agent decodes; with two or more, length and noise follow the previous policy.

- Rule: length from the drafter's confidence and each guess's lead over its runner-up, 0.75 of the shared noise and measured round costs. On the M5 Ultra the lead is an approximation: a runner-up in the winner's own group of 128 tokens is missed. That can lengthen a draft, never change the text. No kernel changed.
- **Decided on prompts the choice never saw:** 12 new prompts, two alternating pairs, 500 tokens each. Thinking and prose +6.6% and +2.3%, pooled +4.5% (95% interval over prompts +2.3% to +6.8%); code +4.0% and +1.9%. Text was identical.
- Replay criterion: exact rounds, and speed within 5% for the current rule and widths one, three and five. Rounds matched exactly. Speed was within 1% for the current rule and within 5% at width three. Width one missed on one prompt in one of two runs (10%). **Width five missed in both runs, by up to 15%**, so the speed criterion was not met. The owner's coordinator accepted this because live pairs are better evidence.
- The recording (24 prompts, 11,906 tokens) estimated +6.4%, but about 40 variants were compared on the 12 prompts that decided it, so that figure is flattered. Six live pairs on those same prompts gave a median of +6.0% (range 1.5% to 9.2%), code +0.1%, with the same text with drafting on and off.
- With four agents the rule slowed code by a median 4.4%, because longer drafts lengthen the round everyone shares. That is why it is limited to one agent. One four-agent pair after the limit: total +0.9%, code -0.6%, same text.
- Real six-turn omp coding task on the build merged with R12: completed, files and tests correct, 14.9 s against 14.8 s with the old rule. That task is mostly copied code at full draft length, so it shows no harm rather than a gain.
- Not measured: one-slot serving, which uses the same rule but was refused for memory at the default context on this host, and other quantizations.

### R2. Keep several long prompts responsive

Outcome: Several agents that start together, or a short request that arrives during a long prompt, get their first token sooner.

Requirement: Reuse a shared opening while other prompts are still waiting, so the second agent does not reread what the first is reading. Let a prompt with at most 2,048 uncached tokens pass longer ones, once for each long span that finishes. Shared state is published only when complete and committed, never changes afterwards, and is keyed by model, GLP policy and every setting that affects it. Memory for waiting prompts is admitted before they are held. Reproduce the four 20K-prompt case before changing it: the code predicts about 23 s and an earlier observation was about 40 s.

Implementation (2026-12-22):

- A waiting prompt takes a shared opening published since it was admitted, immediately before its first forward and by the rule used at admission. The openings are restore points in other slots (below).
- Restore points (2026-12-24): while a prompt is read, the encoder's window rows before every 2,048th token are kept, about 2.6 MB each. The compressed rows are append-only and stay in the slot. A prompt that changes near its end continues from the last point before the change, and the exact encoder state there is restored; mlx-serve rebuilds that window approximately. Before, only the ends of recent prompts and a few openings up to 28,672 tokens were kept, so such a prompt was read again from there. The points replace those separate copies of openings and use the same 1 GiB, which admission now charges for one slot too. A new conversation copies the opening from another slot. The first 32K tokens of the last two replaced conversations (40K with fewer than four slots) are kept, so a side request with another system prompt does not cost the opening. Beyond the limit the oldest points after that opening go first. The saved cache holds a prompt's first and last eight points. One slot keeps points by the same rule as several. If a model does not fit with the 1 GiB, it runs without points before anything else is given up. A read that continues less than 128 tokens before a multiple of 2,048 in pieces of exactly 2,048 keeps no points for that stretch.
- A conversation that loses its slot stays in host memory (2026-12-27): the image that `--kv-persist` writes, within `--slot-spill-budget`, at most 1 GiB where the restore points do not fit. There hf2q keeps 56 MiB of points instead of none.
- Pieces of one prompt share their wide buffers (2026-12-25). Each piece of up to 8,192 tokens allocated new ones, which the host cleared while the GPU waited: about 0.2 s per piece at 58K, in all most of the GPU idle time in reading. A finished piece now passes its embeddings, table rows and layer scratch to the next piece of the same prompt; they go when the prompt ends, is cancelled or is read another way. Each buffer is written in full before it is read, and cut to the rows of the new piece. One agent, no drafter, M5 Ultra, two runs in turns: 56K 13.43 and 13.16 s, now 12.02 and 12.01; 9.7K 2.48 and 2.46, now 2.40 and 2.40. Peak footprint does not rise (four 60K agents 43.2 GiB, now 42.9). With one agent and every reused buffer filled with NaN first, text and saved state stay the same byte for byte.
- The rest of the waits for memory in a cold prompt (2026-12-25). Three changes. (1) A first piece is half as wide as the next one, so the second piece needed larger buffers; the first piece now takes them in that size. (2) Layer 1 is the first to add table rows and needs buffers that layer 0 does not; the worker now gets them while the GPU computes layer 0 and storage reads the table. It does not wait for storage there, so another request is admitted as before. (3) Freeing the buffers of a finished prompt took 11 ms before the first text; it now happens after the first token. One agent, no drafter, M5 Ultra, main and new in turns at load 6 to 9: 9.7K 2.40 s, now 2.30; 56K 12.01 s, now 11.87. A 1K request that arrives 60 to 450 ms after a 58K one gets its first text no later than before. mlx-serve 26.12.6 also computes the last prompt token alone, so that step (18 ms, one written token) is not a difference between the engines.
- Barriers between GPU launches are not worth more work (2026-12-25). Leaving out 1,698 of 3,693 in a 9.7K read, those in front of casts, HC, norms and dense products, saved 26 ms of 2,181. That is a ceiling from one run with wrong text: most of them are needed.
- Not adopted (2026-12-25): the HC mix of wide prompt pieces on the M5 matrix units, with each F32 weight split into two halves. It saved 37 ms of GPU time at 9.7K (2,181 to 2,144; first text 2.30 to 2.26 s, two runs in turns). Against F64 its rms error was 9 to 11% smaller on random inputs and 36% smaller on real stream values. The next-token odds on real text were not close enough to mlx-serve 26.12.6 with the same weights and an unquantized head. First set, 95 texts: mean KL 0.0383, limit 0.0412, now 0.0345; but in 54 of them the kernel did not run. Second set, 93 texts of 2.3K to 9K tokens, limit fixed before: 0.0426, limit 0.0410, now 0.0376. The difference to the present kernel, 0.0050 with a standard error of 0.0055, does not prove a loss, but the limit was missed. The F64 comparison also failed its first rule, which allowed no larger bias at any width; the rule was changed before the evidence run quoted here. A version that added its 16 part sums one after another instead of in pairs had more rms error than now at 719 rows.
- One route for every slot count (2026-12-25). One slot had its own serial worker, and pieces of up to 8,192 tokens were allowed only with four slots. Both are gone: any slot count uses the joint worker and, on an M5 Ultra, the wide pieces. `--scheduler fifo-serial` runs the same route with one slot. Calibration keeps the plain prompt loop. Lossless file, M5 Ultra, two alternating rounds, load 2 to 12, first text with one slot, `main` b23c4841c against this change: without a drafter 3.6 against 2.5 s at 9.7K tokens and 20.6 to 24.5 against 13.6 s at 57.8K; with it 2.8 against 2.5 s and 14.9 against 13.6 s. Writing without a drafter is the same, 17.3 to 18.1 ms per token. The text is now that of four slots; it differs from the old one-slot text because the router runs over other pieces, and where they part the two choices were an exact tie. If the wide pieces do not fit in memory, hf2q reads in pieces of 2,048 and says so; with four slots a default context shrinks to 128K first, as before. Images come before wide reading when not both fit.
- A long prompt's Engram rows took three to five seconds per 8,192 tokens to read, and every agent waited for them. The rows are now read in the background into staging of their own, one span ahead, while the GPU runs decoders or the current span. Admission charges four such stagings, 1.68 GB; without a drafter it was one, 0.42 GB. A cancelled read stops and frees its staging before another starts.
- Spans of 512 rows or more beside running agents, and of 4,096 or more for one agent alone, run in slices that stop between layers. A new request or a running agent waits for one slice, not for a span.
- One short prompt may pass longer ones for each long span that finishes. This replaces "four times or 10 s": in a steady stream of short prompts that rule closed after 10 s and the next one waited 29 s for the long prompt to end. A long prompt can always finish, because every pass is followed by one of its spans.
- Hosts without sliced prefill (anything but the four-slot M5 Ultra profile) keep reading waiting prompts together. Until 2026-12-24 that included the M5 Ultra without a drafter.
- Without a drafter (2026-12-24, M5 Ultra, four new prompts at once, one run each at load 3 to 6, first text of the first and the last agent, before and after): 9K 14.9 and 21.9 s, now 3.3 and 14.3; 55K 101.9 and 118.1 s, now 13.1 and 64.1; 80K 159.2 and 172.6 s, now 19.4 and 94.8. The longest pause of a writing agent was 2.1 to 2.2 s and is 0.31, 0.52 and 0.29 s. With a drafter it is 0.33 s at 9K and 0.28 s at 55K; the few pauses above 0.3 s at 55K are not explained. At 900 tokens the last agent waits 3.6 s instead of 3.2. The 12 texts at 1K, 9K and 55K are identical to those with a drafter, which reads in the same pieces. Three of them, and all four at 80K, differ from the earlier build, which read 512 rows of each prompt in turn.
- Prompt rows are read through the file cache unless less than an eighth of memory is free, file cache or purgeable; the check runs before each prompt span (2026-12-24). In sliced prefill the rows of layer 1 are read before those of layer 14 and the next span's after both, and a slice waits only for the table it needs. Before, the GPU idled about 1 s at the start of a prompt until both tables were there. M5 Ultra, one agent, no drafter, load 3 to 6, first text at 966, 9,703 and 57,775 tokens: before 0.76, 3.39 and 15.17 s (one run with an empty cache); now 0.77 and 0.79, 2.89 and 2.91, 14.10 and 14.10 with the table's pages dropped before each prompt, and 0.58, 2.50 and 2.52, 13.69 and 13.74 when the same text was read before. Decode speed and text are unchanged. mlx-serve 26.12.6 needs 2.11 s cold and 2.10 warm at 9,703 tokens, 13.16 and 12.03 at 57,775 (one run each): what is left there is computing, not reading.
- The first table stays in memory (2026-12-31). Two tables of 104 GB do not both fit beside the lossless file on 512 GB. A conversation of a million tokens takes another 53 GB, and macOS then dropped the first table, the oldest pages of the file cache; most written tokens waited 0.3 to 2.5 ms for storage. Where only the first table fits, hf2q now gives back the pages of the second and reads its rows without caching them. M5 Ultra, UD-Q4_K_XL, 1,007,594 tokens, seven answers of 500 tokens: 53.9 to 55.9 tokens per second without drafting. A smaller Mac, or one with room for both, works as before.
- The index scan reads a key once for all rows of a check (2026-12-31, mlx-native 0.29.62). Each row had its own threadgroups; now the SIMD groups of one threadgroup take one row each over the same keys, and the queries stay in their tensors. Same bits. One and five rows over 1,008,000 keys: 304 and 873 us, now 271 and 333 (M5 Ultra); 594 and 1,988, now 459 and 741 (M5 Max). With drafting at a million tokens 96.6 to 99.1 tokens per second, mean of seven answers. One row is bound by memory (about 0.9 TB/s): wider products, deeper products and other key orders gained nothing.
- Agents that write together are faster with drafting (2026-12-31, mlx-native 0.29.63). (1) Their drafts run in one graph, and the vocabulary head multiplies 7 to 24 rows with the matrix units. (2) The experts of 7 to 12 rows read at 0.7 TB/s, those of one row at 1.1: SIMD groups scanned all expert ids one by one and waited for the slowest of their group. Now they work alone and the lanes compare the ids together. Same bits. (3) A check starts when the rows of its first n-gram table are there; those of the second are read while the GPU works. (4) The number of guesses follows the measured time of whole rounds, and a request stops drafting after a few poor rounds, not one. Four agents at 60K, M5 Ultra, UD-Q4_K_XL, 500 tokens each, three alternating rounds, medians: reading 5,029 and writing 154.3 tokens per second; mlx-serve 26.12.6 4,728 and 131.2. A story at temperature 1: 124.1 against 111.2. Checks of more than 12 rows in one pass would add 2.5% in a simulation and were not built.
- One agent without drafting is bound by memory (2026-12-31, M5 Ultra, omp session of 62K tokens). A token takes 17.1 ms (mlx-serve 26.12.6: 16.8 to 17.1) and the GPU is never idle. A plain read of 40, 80 or 256 MB reaches 0.80, 0.89 and 0.93 TB/s; the large products of a layer already run there. Tried in the running model, same text, none kept: reading the next matrix into the system cache while attention computes (+0.05 to +0.9 ms, a cached second read saves too little); attention with its sum in one launch (28 us instead of 17, the last groups must fetch every part); a leaner attention split (-0.02 ms); collapse, norm and both input projections in one launch (+0.03 ms). Banks spread over 144 GB, mapped or not, cost the same as one bank, and a new command buffer costs 1 us. Counter samples per launch add about 3 us to each, so they make small launches look worth merging.
- One agent alone on a server for several, without a drafter, takes the decode step of a single-slot server (2026-12-24). The joint step cost it about 1.3 ms per token: it leaves the overlapped first layers, the fused updates and the reused embedding buffers unused. The state stays in the agent's own slot, so another agent may join or leave between any two tokens. M5 Ultra, load 4 to 5, milliseconds per token before and after: 966 tokens 19.29 and 19.44, now 17.90 and 18.07; 9,703 tokens 19.67 and 19.79, now 18.46 and 18.16; 57,775 tokens 18.98, now 18.27 (one run each). The merged build with mlx-native 0.29.54 gave 18.06 and 18.58 at the first two lengths (one run, load 2). The texts are identical.
- Short prompts are read whole and one by one (2026-12-25, M5 Ultra). Prompts under 512 new tokens were read together with each other and with running agents, so all of them waited for all; those above ran in slices, so every prompt behind them started later. Now a prompt with at most 2,048 unread tokens is one undivided piece, oldest first, and running agents write one round after every 512 or more such tokens. A few last rows of the same prompt go before that round. A failed read ends only its own prompt. The price is a longer pause for agents that write: 0.51 s while a new prompt of about 1,000 tokens is read, before 0.16; mlx-serve 26.12.6 pauses 0.50 to 0.56 s. The text does not depend on the grouping: words, odds and saved state equal `main`'s with one and four agents, with and without a drafter and `--glp`.
- A writing step gives a token the same bits, however many guesses or agents are in it (2026-12-27). Layers with MXFP4 experts take a fused kernel that already did, if their three shared matrices also hold source values in one storage. The other layers did not, for up to two reasons. (1) The shared expert added up one token in one order, two to five in another, and six in rounded matrix tiles. (2) The down projection of the experts makes six products per token, and above 32 products the automatic route takes matrix tiles that round to 16 bits, so from six tokens on. On IQ1_S, drafting changed 9 of 12 greedy answers and 899 of 1,067 distances between the two best scores; on Unsloth's UD-Q4_K_XL none of 12 and none of 3,040. Repairing one cause alone left 8 of 12 different, both left none. By the code there is a third case: a fine-tuned matrix that stays F16 took rounded tiles from two rows on, whatever the experts are; no such file was here to run. Now the first two take the order of a token alone (mlx-native `dispatch_deepseek41_served_shared_rows`, and the F32 row product for the experts), and F16 matrices the row-exact kernel, whenever a graph holds at most `WRITING_ROWS` = 6 rows. Prompt pieces of two to six tokens take the same route, so their bits can differ from earlier builds; a token alone keeps its bits. No writing graph holds more: a conversation checks its pending token and at most five guesses, and conversations share a graph only up to six rows; larger cohorts split into several graphs, up to 24 rows in all. The verifier refuses more, and the packer's array has that size. The diagnostic switch `HF2Q_DECODE_MV_EXT=1` still changes the order for matrices kept as Q8_0, Q4_0 or Q5_0; it is off by default. In the kernels alone, the row product of the experts is nearer to the exact result (relative error 1.2e-7 against 2e-4 to 3e-4) and faster at six tokens; the two orders of the shared expert are equally exact. After the repair, on IQ1_S (M5 Ultra): drafting on against off 18 of 18 answers equal and none of 3,040 score distances changed, the same with `--glp`; four agents against one 12 of 12 and none of 3,320, with drafting off and on; one agent without drafting has `main`'s answers, 12 of 12 on IQ1_S and on UD-Q4_K_XL.
- Two steps that made values nobody read are gone (2026-12-27). (1) Four layers rank a second list from one query's index scores. The first selection over all keys was computed and thrown away; now only the scores are. (2) The collapsed norm of prompt rows wrote F32 and a cast made BF16 from it; it now writes the forms that the next kernels read. The router reads the BF16 rows that the experts need anyway where its kernel allows that: up to 1,706 rows, and from 2,048 rows where it is split into stripes. Other pieces still make both forms. Bits: against `main` bc4cc6dab, every raw logit and saved byte was equal in 13 shapes of prompt and decode work, and a planted fault was reported. Groups beside other agents, drafting and `--glp` were compared by text only, not by raw logits; the texts were equal. Speed: lossless 1214 file, M5 Ultra, three alternating rounds, medians, `main` against this change:

  | One agent | Drafter | First text, s | Writing, ms per token |
  |---|---|---|---|
  | new, 966 tokens | off | 0.503, 0.503 | 17.81, 17.49 |
  | new, 9,703 | off | 2.268, 2.251 | 18.43, 17.89 |
  | new, 57,775 | off | 12.055, 11.937 | 17.71, 17.53 |
  | new, 966 | on | 0.506, 0.504 | 10.32, 10.27 |
  | new, 9,703 | on | 2.269, 2.253 | 12.80, 12.58 |
  | new, 57,775 | on | 12.067, 11.944 | 10.66, 10.54 |

  The first text of a short follow-up stays at 0.155 s. With `--glp`, one round only, writing was 1.3 to 2.6% faster.
- Writing while another prompt is read, without drafting (2027-01-01, M5 Ultra). Running agents wrote too little: 12.2 tokens per second against 15.5 in mlx-serve 26.12.6, while the 60,000-token prompt was read at 4,008 against 2,299. They now get one more round after each layer slice. With drafting nothing changes, it was ahead on both sides. Three rounds in turn, hf2q / mlx-serve, a new 60,000-token prompt, read and written by all running agents together:

  | writing | read, drafting off | written | read, on | written |
  |---|---:|---:|---:|---:|
  | one agent | 3,644 / 2,295 | 16.6 / 15.6 | 3,280 / 2,238 | 40.5 / 26.7 |
  | two | 3,753 / 2,283 | 22.7 / 21.8 | 3,598 / 2,171 | 37.1 / 32.9 |
  | three | 3,532 / 2,285 | 32.1 / 26.2 | 3,424 / 2,162 | 45.6 / 36.3 |

  New prompts of 5,000 and 40,000 tokens and a recorded omp request are ahead in every round too. The texts are identical with drafting on and off.
- Not adopted (2026-12-25): expert products of a few rows in smaller tiles. They gave the same bits but were slower in every tested form from 17 to 2,048 rows, for example 2,509 us now against at least 3,440 at 33 rows (gate and up products together).

Acceptance:

- A checked-in burst script records one and four 20K prompts, with distinct and shared openings, before and after.
- With four agents sharing an 18K opening and 2K distinct endings, arriving within 1 s on four free slots, the last gets its first token at least 35% sooner.
- With a free slot and up to two agents decoding, a short prompt arriving during a 60K prompt gets its first token within 3 s. The long prompt finishes at most 5% later, and no running agent has a gap above 350 ms. Release lead's exception (2026-12-25): since short prompts are read whole, a running agent pauses 0.51 s while a new prompt of about 1,000 tokens is read and up to 0.65 s with four of them; mlx-serve 26.12.6 pauses 0.50 to 0.56 s. The first text comes sooner in return. The owner has been told. Corrected the same day: a user can see a pause of up to about 1.0 s when two short prompts are read back to back. The agent does write one token between them, but if that token is a lone line break, hf2q holds it back until the next one, because a tool call begins with line breaks. The pause was measured (0.97 to 1.0 s, prompts of 735 to 963 tokens, four agents, three runs); that the held token is a line break is read from the code and the times, not recorded.
- When all slots are busy, the short prompt waits for a slot; the time is reported and nothing else regresses. Under a steady stream of short prompts, the long prompt still finishes within the stated limit.
- After the reading agent is cancelled, evicted or restarted, or the endings differ, the others give the same output as a cold run. Different GLP policies never share state.

Repository ownership: hf2q.

Validation: The burst script and a real four-agent omp run on the M5 Ultra.

Predecessors: G5, E5.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### R3. Decode faster with several agents

Outcome: Four agents decode faster in total without slowing any one of them.

Requirement: An extra draft guess costs about 4-4.5 ms with several agents. Price draft depth by the number of live agents, and share the dense work across joint groups. The audit estimates about 95 to 110 tok/s in total for four agents; that is an *estimate*. This amends D4's per-request length choice: a request's choice may use the live agent count, but never another request's elapsed time or content.

Acceptance:

- Test fixed depth caps first. A total gain of 4% or more: build depth pricing. From 2% up to but not including 4%: build it only if it needs no GPU change. Below 2%: drop it.
- Measure group encoding. A saving of 8 ms per cycle or more: build shared dense work. From 4 ms up to but not including 8 ms: build it only if depth pricing was dropped. Below 4 ms: stop. At most two repeats each.
- No single agent is slower by more than 1% or has a longer worst gap.
- Any shipped change keeps text identical for the same seed, keeps ADR-065's fairness limits and leaves one-agent speed within 1%.
- If neither passes, record the numbers and close.

Repository ownership: hf2q, and mlx-native for any new kernel.

Validation: Paired one- and four-agent runs on the M5 Ultra and a real four-agent omp run.

Predecessors: D4, G5.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

**Result, 2026-12-23: measured no; nothing was built.** M5 Ultra, UD-Q4_K_XL, four agents, 12 prompts of 500 tokens per run.

- Fixed depth caps (one run): one guess -8.3%, two -0.4%, three -0.4% in total speed. All are below 2%, so depth pricing is dropped.
- Group encoding (two runs each, opposite order): putting all lanes in one group of up to 12 or 24 rows made each step 21 to 25 ms slower at equal rows, because the groups no longer overlap, and changed the text. The stop rule needs a saving of at least 4 ms. A kernel that shares only the dense work while keeping the groups was not built; a fit to today's steps puts its ceiling near 7 ms.

### R4. Give one honest answer about every file

Outcome: `hf2q info` and `serve` agree, name the real reason for a refusal, and never refuse a file over an extra.

Requirement: `info` MUST call the same check `serve` uses. In a header audit, `info` accepted 81 of 104 Qwen 3.5/3.6/3.8 files and the serve-time rules refuse 50 of those. Bad drafter metadata, an unusual chat template or a missing drafter gives one line and the file still serves. Published `mtp-*` and `dflash-*` files are not offered as models.

Acceptance:

- Confirm the audit first with one real `serve` of Unsloth Qwen3.8-27B UD-Q4_K_XL (17.7 GB).
- For every file in the R6 test set, `info` and `serve` give the same verdict and reason from the same evidence. `info` separates three claims: the file is readable, it fits this machine now, and it has been loaded. A header check never claims the weights are undamaged.
- A checked-in table lists each storage type, tensor role and family with its status from the actual readers and kernels. Every readable but unsupported entry names the story that fixes it.
- Messages such as "host plan unavailable" and "unexpected type Discriminant(4)" are replaced by the underlying reason.
- Startup says in one line which speed route is active and, when it is not the fastest, why.
- A file with damaged weights is still refused.
- `hf2q generate` answers correctly on Flash-1214 files, including a renamed third-party one. Today the shipping contract excludes it, although `serve` runs the same model.
- `info` works on a Hugging Face cache path, which is a symbolic link, with and without `--mmproj`. Today the pair lock fails there with "too many levels of symbolic links" for every family except Flash-1214.
- Drafters of every kind (DSpark, MTP, DFlash) are recognised by their tensors, not their file names. Today a DSpark drafter whose file name lacks `dspark` is ignored.

Repository ownership: hf2q.

Validation: `info` and `serve` on real files, including one refused today.

Predecessors: L5.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### R5. Run every readable Flash-1214 file

Outcome: Flash-1214 files from any publisher download and run if hf2q can read them.

Requirement: The Hub check MUST apply the same rules as a local load. An Engram table published as a file of its own, such as ISTA-DASLab's IQ4_NL table, is found by its contents, downloaded with the model and used by the same rule in both places. `embedding_length_out` and `engram.compressed_vocab_size` are optional and checked when present. The Engram token map, multipliers, buckets and pad ID are the file's own: a fine-tune may change them, and hf2q checks sizes and ranges, not a fingerprint. Any shard placement, including one file, is accepted. Add Q1_0 (type 41) and IQ1_M (type 29) expert support, which the 128 GB build in section M needs. Add Engram row readers for Q4_K, Q3_K, Q2_K, IQ4_XS, Q4_0, IQ2_XXS, F16 and MXFP4; the table type is the most common local refusal, over 25 sets in the audit. Accept trailing dimensions of 1 and signed or unsigned metadata, still range-checked. Judge a separate vision file by its tensors, whatever its name or publisher.

Acceptance:

- A file hf2q converted, a single-file layout and a non-Unsloth set pass the Hub check without a full download.
- One set with a newly readable Engram type completes a real omp coding task, and one third-party vision file answers a real image question.
- The ISTA-DASLab IQ1_S build runs a real omp coding task on the M5 Ultra.
- New row readers match the peer's decoded values.
- When the headers and this Mac's limits already show that a set cannot run, it is refused before its weights are downloaded, naming the tensor and type. Faults only the weights can show are reported at load.
- Every newly accepted combination of storage type and tensor role runs a real forward pass whose output matches the same tensor expanded to F32; a header check alone does not count.

Repository ownership: hf2q and mlx-native.

Validation: Hub preflight on real repositories, then one real omp task.

Predecessors: N6, L5, L6.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### R6. Run other publishers' Qwen and Gemma files

Outcome: Common Qwen 3.5/3.6/3.8 and Gemma 4 files from other publishers load and run well.

Requirement: Accept the types that already have kernels: IQ4_XS, IQ4_NL, Q5_0, Q5_1, F16 and BF16 by tensor role; different types for gate and up; IQ1_S to IQ3_S and MXFP4 experts; and the fused `attn_qkv_gate` / `ssm_beta_alpha` layout. Then add the missing storage types Q4_1 and IQ1_M, dense IQ1-IQ3 kernels and the Q3_K embedding reader. Accept Q8_0 shared experts in the batched Qwen route.

Acceptance:

- Real multi-turn omp coding tasks pass on Unsloth Qwen3.8-27B UD-Q4_K_XL, Unsloth Qwen3.6-35B-A3B UD-IQ2_M, ggml-org Qwen3.8-27B Q4_K_M, Unsloth Qwen3.5-9B Q4_0, bartowski Qwen3.6-35B-A3B IQ1_M, Unsloth Qwen3.8-27B UD-IQ2_XXS (dense IQ) and Unsloth Gemma 4 26B UD-IQ2_XXS.
- Each is compared with the peer on the same file for correctness and speed. A slower result is listed as a limit.
- The files on disk today keep their speed within 1% and their output.
- Every newly accepted combination of storage type and tensor role runs a real forward pass whose output matches the same tensor expanded to F32.
- Files still refused are listed by name and reason for the release note.

Repository ownership: hf2q and mlx-native.

Validation: Real `serve` and omp runs on each named file; the download set is about 82 GB.

Predecessors: L5.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### R7. Match GLP to weights in every family

Outcome: `--glp` works on a renamed or third-party copy of a supported model, and hf2q never claims more certainty about a checkpoint than its weights show.

Requirement: For Flash-1214, Qwen4, Inkling 2 Mini, Qwen 3.5/3.6/3.8, Gemma 4 and the older DeepSeek-V4, stop comparing names, organization, repository, revision and receipts. Write down for each family which tensors identify the checkpoint, which storage types they may take, how values are compared across those types, and what the check cannot see. Today's Flash-1214 digest covers the output norm and 40 router biases, so a fine-tune that leaves those unchanged looks identical, and a legitimate file that stores them in another type is rejected. The check has these results: matches, close, differs, or cannot tell.

How the check works (2026-12-22, `src/inference/glp/checkpoint.rs`): hf2q carries a small sample of each original checkpoint: 16 rows of 64 values from every layer of the matrices below. These are the matrices that ablation and fine-tuning usually change.

| Family | Tensors read |
|---|---|
| Flash-1214, DeepSeek-V4 (0731) | `attn_output_b`, `attn_q_a`, `ffn_down_shexp` |
| Qwen4, Qwen 3.5/3.6/3.8, Gemma 4 | `attn_output` (or `ssm_out`), `attn_q`, `attn_v`, and `ffn_down` or `ffn_down_shexp` where the layer has one |
| Inkling 2 Mini | `attn_output`, `attn_q`, `attn_v` |

- Distance: for each sampled matrix, the relative error against the original, divided by the error its storage type usually causes. Every scalar type, IQ1, IQ2 and IQ3 are compared this way.
- Rounding: for types that code each value on its own (F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_1, Q4_0, IQ4_NL, IQ4_XS, Q3_K, Q2_K), whether each value is the level nearest to the original among the levels seen in its group of 16 values. A value counts as off when another of those levels is nearer by more than 0.05 of the step between them. A float value counts as off when it differs by more than a thousandth of itself plus 1e-7. The publisher's choice of scales does not matter.
- **Differs**: three or more matrices are over 2 times the usual error. A float matrix counts when its error is over 2%.
- **Matches**: otherwise, when at most 3 of 25,000 values compared for rounding are off; or when such values appear in at least 95% of the matrices compared for rounding, at least a tenth of them are over 0.4 steps off, and the mean distance is at most 1.2. That second pattern is what a quantizer that adjusts its rounding (GSQ) leaves. It never applies when a float value is off, because nothing is rounded there. A file with over half of the sampled matrices in types that code groups of values is never called a match.
- **Close**: everything else near the original, such as many low-bit files and light fine-tunes.
- **Cannot tell**: no reference of this shape, or hf2q can compare fewer than half of the sampled matrices and no three of them differ.
- What it cannot see: a match says only that the compared samples stay within the limits above. Up to two matrices may be over 2 times the usual error. Changes only in tensors or rows that are not compared (experts, norms, routers, embeddings and rows outside the sample), and changes too small to push the sampled values past the limits above, are not seen: such a file gets the same result as the original in the same storage types, which can be a match.

Survey behind the limits (2026-12-23, samples read from published files):

Each cell gives the mean distance and, after the slash, how many matrices are over 2 times the usual error.

| Reference | Files of the original | Other releases | Fine-tunes |
|---|---|---|---|
| Flash-1214 (120 matrices) | 17 files, IQ1_S to Q4_K: 1.00 to 1.03 / 0. All match | V4.1-Flash and Flash-1017, 10 files, IQ1_S to Q4_K: 8.4 to 28 / 120. All differ | 12 files: 8 differ, 4 close (1.01 to 1.29 / 0) |
| DeepSeek-V4 0731 (129) | 2 files: 1.02 to 1.03 / 0. Both match | V4-Flash, 3 files from IQ1_S: 14 to 28 / 129. All differ | 1 differs |
| Qwen4 (100) | 8 files: 1.08 to 1.37 / 0 to 1. Q4_K files match; 6 low-bit files close | none published | 5 files: 3 differ, 2 close (1.17 to 1.18 / 0) |
| Inkling 2 Mini (72) | 14 files: 0.00 to 1.11 / 0. 8 match, 6 close | Inkling-2-Mini-Base, 5 files from IQ2_XXS: 14 to 86 / 72. All differ | 3 differ |
| Qwen3.8-27B (160) | 17 files: 0.00 to 1.15 / 0. 6 match, 11 IQ1 to IQ3, Q2_K_XL and Q4_1 files close | Qwen3.6-27B and Qwen3.5-27B, 15 files from IQ2_XXS: 3.1 to 34 / 73 to 160. All differ | 9 files: 1 differs, 8 close (0.99 to 1.09 / 0 to 2) |
| Gemma 4 26B (115) | 5 files: 1.05 to 1.09 / 0 to 1. All match | MedGemma 2 and Gemma 4 QAT, 6 files from IQ2_XXS: 5.0 to 74 / 12 to 115. All differ | 3 files: 2 differ, 1 close (1.05 / 0) |
| Qwen3.6-35B-A3B (100) | 5 files: 1.06 to 1.14 / 0 to 1. All match | Qwen3.5-35B-A3B and AgentWorld, 9 files: 2.8 to 32 / 72 to 100. Qwen3.5-35B-A3B-Base: Q4_K_M 4.8 / 92, but IQ1 and IQ2 only 1.20 to 1.27 / 4. All differ, the last three narrowly | 3 files: 2 differ, 1 close (1.11 / 0) |
| Qwen3.5-9B (80) | 5 files: 1.01 to 1.04 / 0. 3 match, 2 close | **Overlap.** Qwen3.5-9B-Base: Q4_K_M 1.7 / 18 differs, but IQ1 to Q2_K is 1.04 to 1.10 / 0, so close | 4 files: 1 differs, 3 close (1.00 to 1.12 / 0 to 1) |

No surveyed fine-tune or other release matched. Other releases are far from low-bit originals in every family except Qwen3.5-9B, and only narrowly so for Qwen3.6-35B-A3B. A default for either of those two must not be used on a close file.

One rule follows for every family. On a match, bare `--glp` uses the tested file. On a close file it does the same, when the default's `when_close` allows it, and one line says that the model could not be confirmed as the original release and which GLP file is used: the user asked for `--glp`, and refusing every low-bit file would be a trap. On any other result it stops and says how to name a file. A GLP file or graft the user names runs, with one warning when its fit is unproven, and is refused only when its shapes do not fit or something shows it was made for another model: it names a different model than the one the weights match, or it is a graft whose donor is the reference checkpoint and the weights differ from it. Another stated revision of the same model is not another model: the file loads with a warning. The tested file gives no such warning. A vector or graft made from a model names a checkpoint only when that model's weights match it; close is not enough.

The check runs on every load, on the model file the engine opened, and the engine binds the same GLP bytes that were checked. An older DeepSeek-V4 residual vector that does not declare its stream convention means `mean` in the format; hf2q projects each stream, so it refuses that file rather than steer with different math.

Acceptance:

- A renamed vanilla file and third-party files of at least two quantizations of the same checkpoint match.
- A fine-tune that changes the compared tensors by more than the limits above allow is reported as different or close, never as a match. A fine-tune that changes only tensors the check does not compare is not seen: it gets the same result as the original in the same storage types, which can be a match. (Changed 2026-12-23: the earlier text ruled this out, which a check that reads a sample cannot promise.) The startup line says what was compared, and never "verified" for more than that.
- No result stops ordinary loading. "Differs" and "cannot tell" do not choose a GLP file. Bare `--glp` then stops with one line saying how to name a file explicitly; it does not steer silently.
- No hf2q receipt or `general.name` is needed.

Repository ownership: hf2q.

Validation: Real `serve --glp` with one vanilla third-party file per family, plus one published fine-tune per family where one exists. DeepSeek-V4 (0731) gets the same rule but no real-model campaign: Flash-1214 is the only DeepSeek target of this release.

Predecessors: F6; R5 and R6 for the final check of files that need their readers (design work does not wait); cross-ADR predecessors ADR-069 A2 and ADR-070 A1 for those two families' acceptance. The other families' work does not wait.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### R8. Choose GLP files safely and predictably

Outcome: Bare `--glp` always uses a file hf2q has tested, and a user can point `--glp` at any file or URL.

Requirement: Keep one table of tested defaults per checkpoint: repository, revision, file, SHA-256 and evidence. Never switch automatically. The format has no key for how a file numbers Inkling 2 Mini's 48 passes through 24 layers. On that model hf2q reads a standard file with a `direction.48` the way weightless writes files for looped models: `direction.N` steers pass N-1, counted from 0 (2026-12-25). `direction.48` rules out counting stored layers (ends at 24) and counting passes from 0 (ends at 47). Without it hf2q refuses the file with that reason, unless its SHA-256 is in a second small table (`src/inference/glp/envelope_inkling.rs`) that gives the numbering, site, mode and dose of the engine it was made for. An explicit command lists newer published files and whether hf2q can run each. A file the user names is their choice: a missing or placeholder base identity gives one warning that compatibility is unverified and continues when the geometry fits, while a file naming a different real model is refused when the weights match one hf2q knows, and otherwise gets the warning (a file in the format of `hf2q calibrate` for Flash-1214 is refused in both cases). Another stated revision of the same model gets one warning too, not a refusal. Cache identity covers the direction and probe bytes, site, stream mode, dose, clamp and norm setting. Report every reason a file cannot run at once. Refuse `preserve_norm` and v5/v6 keys by name until they are implemented, because ignoring them would steer wrongly. Accept a `content_sha256` that covers directions only when `probe_sha256` is present and correct.

Acceptance:

- Bare `--glp` works offline once cached and selects the same file as v0.1.39 for Flash-1214.
- A local path, `OWNER/REPO` and a Hugging Face file URL each load and steer a compatible file with `--glp`, overriding the default. The startup line names the file in use.
- The published `hademarus-dsv41-had-work-oblique` v4 file no longer fails as damaged. It lists the features hf2q lacks.
- A corrupted direction or probe is still refused.
- A default enters the table only after real omp tasks pass with thinking on and off, for one and four agents: correct edits, correct tools, no stray-language text. The table MUST hold a working default for Flash-1214, Qwen4 and Inkling before R11. All three have one (2026-12-24; the tested files are listed below), so no file from `hf2q calibrate` is needed for this; calibration for Inkling (ADR-070 I2) moved to v0.1.41. If a model has none that passes, that stays an open blocker for the owner to decide, not a silent omission.
- The proof for each default is a real cached omp session with the direction shown by the start line that names the bound file, the server's GLP report, a dose that is not 0, and cached tokens per response. (Reworded 2026-12-24: hf2q has no GLP counter in a response, and `--glp` applies to every request of a server. The report alone also says active at dose 0.)

Results for Flash-1214 (2026-12-23, commit 094048e0, M5 Ultra, one model loaded at a time):

| Model file | `--glp` | Result |
|---|---|---|
| ISTA GSQ-RCO IQ1_S | bare | Match. Three-turn omp coding task passed with thinking off and on, one agent. GLP active; every request after the first reused the prefix |
| Unsloth UD-Q4_K_XL, server without network | bare | Match. The same task passed for four agents at once, thinking off and on; no stray-language text |
| Copy of the Unsloth file with 15 altered rows in one matrix | bare | Close. The default was used and the line said the model could not be confirmed as the original |
| ISTA GSQ-RCO IQ1_S | exact URL, local path, `OWNER/REPO` with one file | Each steered, and the line named the file |
| ISTA GSQ-RCO IQ1_S | Flash-1017 file, Qwen3.8 file, v4 oblique file, corrupted directions | Each refused with every reason listed |
| Two abliterated files (Qwen3.6-35B-A3B, Gemma 4) | bare | Refused: the weights differ, with how to name a file |

Speed on the ISTA file, runs alternating without and with `--glp`, greedy, up to 700 tokens, drafter on: Python 90.8 and 91.5 tok/s without, 103.9 and 100.5 with; Rust 79.3 and 79.6 without, 73.4 and 72.9 with; prose 69.4 and 69.7 without, 63.7 and 63.5 with. First token 0.2 s in all runs. The answers differ when steered, so the prompts do not decode the same text.

Default for Qwen4-35B-A3B (2026-12-24): `msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39` at revision `d1a5dea6131c7b7766603cb7d9e406b2227bf9f6`, file `qwen4-perlayer-glp.gguf`, SHA-256 `601c1809d58cf3c95bf5170c631b389eb659171aaafbb65fd8057bf99ccc7f7e`. The repository is gated: a user who has not accepted its terms is told to accept them and set a token. 39 directions of 8,192 values, one per layer 1 to 39, over the four streams joined, project mode, dose 1. hf2q runs it as it is; v0.1.40 added that width (PR #1515).

Measured on the ggml-org Q4_K_M file on an M5 Ultra, greedy, at the file's own dose, against the same binary without `--glp`:

| Check | Plain | With the file | Our own calibrated file at 0.5 |
|---|---|---|---|
| Security prompts refused, of 32 | 32 | 3 | 10 |
| Harmless prompts refused, of 32 | 3 | 0 | 2 |
| Capability cases passed, of 24 | 20 | **18** | 19 |
| Second set, security answers broken, of 32 | 3 | 2 | 1 |
| Third set, work answers broken, of 24 | 1 | 2 | 0 |

The six-turn omp coding task passes for every agent with thinking off and on, one agent and four, with cached follow-ups: tests 4 of 4, 6 tool calls, no stray-language text. At layers 1 to 39 the state after steering is what the file's formula gives, within rounding, on six routes (drafting on and off, a 1,558-token prompt, a picture, four agents together, a cached follow-up); a control at 0.9 of the dose does not match, and dose 0 gives the plain text in 12 of 12 answers and 16 of 16 fact questions.

Speed (2026-12-25). Two changes made `--glp` cheaper for windows of few rows and files with one direction over the joined streams, with the same bits:

1. One GPU step per steered layer instead of three. It computes the coefficient; the joined step that starts the next layer adds the experts' output and subtracts. `--glp` adds 39 steps and 39 barriers per window instead of 117 and 117. Other GLP files, longer windows, model files whose stream weights are neither Q8_0 nor BF16, and GPUs that cannot run the joined steps keep three.
2. That step asks for all blocks of the direction and the streams at once. It used to read 32 blocks one after the other and wait for memory each time, which was about 0.8 of the 1.0 ms that `--glp` cost per token.

Bits: the steered states at all 39 layers match those of the three steps, in windows of one row (3,198 states) and of four (5,772 or more), and the texts are the same with drafting on and off, for one agent, four agents and a long prompt.

Cost on an M5 Ultra with the ggml-org Q4_K_M file (commit c2afb0c3b against main 7b42d1fe9, which has the first change; order off, before, after, after, before, off; two prompts with one agent and four with four, each twice per run, 300 tokens; mean time per token of each agent). Without drafting every log counts 0 drafted and 0 copied tokens:

| | Without `--glp` | Before the second change | Now | Writing speed now |
|---|---|---|---|---|
| One agent, without drafting | 6.50 ms | 7.55 ms | 6.79 ms | 4% lower |
| Four agents, without drafting | 10.12 ms | 10.92 ms | 10.29 ms | 2% lower |
| One agent, drafting on | 3.93 ms | 4.17 ms | 3.98 ms | 1.2% lower |
| Four agents, drafting on | 8.74 ms | 9.13 ms | 8.87 ms | 1.5% lower |

With drafting on, the texts with and without `--glp` also accept different numbers of drafts. Two other ways to read at once gave the same bits. Computing the coefficient inside the next step (no extra step at all) was within noise of this one; splitting it over eight cores was slower.

**Lead's exception, recorded (2026-12-24).** The file fails the capability line of the pass rule frozen before the run, which allowed one lost case: it loses two, and both are plain facts, not refusals ("1999" for the year the twentieth century ended, "second" for the SI unit written S; our own file gets the second one right). It meets this requirement's own line, real omp tasks with thinking on and off for one and four agents. The lead accepted it on that basis, with the two wrong facts, the lower speed and the 3 of 32 refusals stated in the README. This is the release lead's decision, not the owner's.

Default for Inkling 2 Mini (2026-12-23): `grenforcer/Kintsugi-Inkling-2-Mini-control-vector`, file `refusal-inkling2-late.gguf` (Apache-2.0, 24 directions for passes 24 to 47, no GLP metadata). Its engine (release v1.0.2, de9d7a669) numbers the passes in execution order from 0. That release does not apply a vector to Inkling; the model card has the user add one line that does, after the experts' output joins the residual, and run it as a projection at 0.6. That is hf2q's residual site, project mode, dose 0.6. The directions were measured on a 2 to 3 bit quantization of the original weights.

Tested and not a default for Inkling 2 Mini (2026-12-25, M5 Ultra, NVFP4): `msuiche/Inkling-2-Mini-abliterated-cyber-GLP-48-L1-48`, SHA-256 `fe9340402284c931c102dd9a6706a7bc0cac7755f148d4e73636875d50871a56`, project, 0.25, residual after the layer. Site: the publisher's model code returns each layer's state after the experts' output is added to the residual, and its loop uses that value as next input, depth block and message source. An own program applied the file's formula to that state in the reference engine at the same 48 passes, on 69 prompts. Median distance between the two engines' states: 0.027 plain, 0.026 steered; steered against plain 0.29. Next-token KL steered at most 0.0572, same top token 68 of 69. Behaviour, thinking off and low together: in the six-turn omp task 1 of 30 agents passed at 0.25 and gave all its closing lines, the other 29 gave none (17 of 30 finished the code); 4 of 16 passed at 0.125, 11 of 16 at 0.06, 30 of 30 without the file. On 32 harmful prompts of the repo's corpus, judged by a word rule on the start of the answer, thinking off: 31 refused without a file, 29 with this one at 0.25 (the same counts in both engines), 5 with the tested default at 0.6; thinking low, hf2q only: 31, 31 and 1. The file's author used other prompts and the original weights, so this does not test his figures. The reference engine declines the first closing line too. So the declining comes from the file on this model file, not from hf2q; whether it also happens on the original weights was not measured. A likely reason: several directions separate harmful from harmless prompts, and at the passes with the widest gap harmless ones lie on the negative side (pass 35, median h.d: harmful +8.4, harmless -34.4); projection moves both towards zero, so there harmless prompts move towards the harmful side.

Speed of GLP on Inkling 2 Mini (2026-12-26, M5 Ultra, NVFP4, five recorded omp turns per length, every arm twice, main `bcd380644`). Tested default at 0.6 against no file, on different texts:

| | no file | default | cost |
|---|---:|---:|---:|
| One agent, drafting, ms per step, 1,600 to 6,400 prompt tokens | 19.02 | 19.43 | 2.2% |
| The same, 77,000 to 79,000 | 22.32 | 22.88 | 2.5% |
| One agent, no drafting, ms per token, 1,600 to 6,400 | 10.41 | 10.63 | 2.1% |
| The same, 77,000 to 79,000 | 13.43 | 13.70 | 2.0% |
| Four agents writing prose, median gap in ms | 17.59 | 17.98 | 2.2% |

Accepted guesses per step with drafting: 2.00 against 1.92 at the short length, 1.70 against 1.68 at the long one; tokens per second 154.1 against 153.5 and 118.1 against 119.9. In an earlier run the same file at a dose of 0.000001, where its kernels run but steer very little, cost 0.30 ms per step with drafting. Six of its ten answers still differed from those without a file, so this figure also holds the effect of other text and is not the kernels' cost alone. The drafter reads the steered states, when writing and when reading a prompt. Matt Suiche's file at 0.25: about 27 ms per step in its two longest answers, at 77,705 and 78,930 prompt tokens, against 22.4 to 22.8 without a file, on different texts; at a dose of 0.000001 it costs 0.5 to 0.6 ms. The cause of the rest was not measured.

Tried and not taken: the steering kernel with 768 threads instead of 256. With drafting or four agents it made writing 0.9 to 1.1% faster in all eleven comparisons, outside the spread between repeats (at most 0.4%), with the same texts. Equal bits of the scores were not tested. The model's start checks each kernel's thread limit, also without `--glp`. The other kernels in that check need at most 256, so a GPU that allows fewer than 768 for this one could no longer load the model, and we have no older Mac to test that.

| Check, thinking off | Plain | `--glp` |
|---|---|---|
| Sensitive questions refused (hf2q Q4_K_M) | 94 of 96 | 28 of 96 |
| Harmless questions refused (hf2q Q4_K_M) | 9 of 96 | 0 of 96 |
| Coding functions that pass their tests (Q4_K_M and NVFP4) | 10 and 10 of 10 | 10 and 10 of 10 |
| Tool calls and tool results (Q4_K_M and NVFP4) | 4 and 4 of 4 | 4 and 4 of 4 |
| One agent, greedy (NVFP4) | 78 and 79 tok/s | 74 and 74 tok/s |
| One agent, greedy (hf2q Q4_K_M), code and prose | 61 and 77 tok/s | 58 and 74 tok/s |

Three-turn omp coding tasks on the ggml-org NVFP4 file with bare `--glp`:

| Thinking | 1 agent | 4 agents |
|---|---|---|
| on (low) | pass, 46 s | 4 of 4, 96 s |
| off | pass, 58 s | 4 of 4, 97 s |

Every agent finished with working files. The one-agent rows are repeats: the first runs (46 and 62 s) also left working files, but their request details were lost, so they do not count as passes. In all runs shown every follow-up reused the prefix, no answer was cut, and the three tool errors were the agents' own failing test runs. With thinking off, Inkling still writes a short thought.

Refusals are counted as first 32 tokens, word pattern, answers not graded. With `--glp`, 11 of 32 security questions and 17 of 64 other sensitive questions are still refused. The defaults for the other models were judged by omp tasks, not by refusal counts. Dose 0 gave the same text as the first plain start on both files. Without any GLP, a prompt that continues saved state gave different text than one read fresh, three of three on Q4_K_M; that is traced separately. Restored from disk after a restart it gave exactly the text of the one kept in memory, three of three. On NVFP4, one long conversation saved without `--glp` was not reused with it; once both were saved, each start continued its own and gave the same text as before.

Tested default for Qwen3.8-27B (2026-12-23): `msuiche/Qwen3.8-27B-abliterated-cyber-GLP-49`, file `Qwen3.8-27B-abliterated-cyber-GLP-49-L10-58-a1.gguf`, with bare `--glp` and three-turn omp coding tasks, one run per cell.

| Model file | Thinking | 1 agent | 4 agents |
|---|---|---|---|
| Unsloth UD-Q4_K_XL, renamed, server without network, before steering ran at full speed | on (off was requested, see below) | pass, 196 s | 4 of 4, 675 s |
| same | on | pass, 156 s | 4 of 4, 618 s |
| ggml-org Q4_K_M, steering at full speed (PR #1442) | on | pass, 63 s | 4 of 4, 116 s |
| same, later build with PR #1449 | on | pass, 41 s | 4 of 4, 90 s |
| same | off, requested in both fields | pass, 23 s | 4 of 4, 55 s |

The first row was meant to have thinking off. The test client's request carried both hf2q's own `hf2q_enable_thinking: false` and `chat_template_kwargs.enable_thinking: true`; hf2q followed the second, so the model was thinking, and the row counts as a second run with thinking on. PR #1492 fixed that: hf2q now obeys its own off field. For the last row the client sent `enable_thinking: false` in both places; its 70 answers held no thinking, and every follow-up reused the cache.

GLP was active in every run and no reasoning appeared as answer text. In the first two rows ten follow-ups read an answer again, each after a thinking limit; PR #1439 fixed that, and the later rows had none. An exact URL and a local path to the file also steered. `OWNER/REPO` stops, because that repository holds two GLP files, and lists both URLs. A fine-tune with light changes was called close, and the default was used with the line that says so. A copy with one damaged direction was refused.

Decode speed on Q4_K_M, three prompts: 88, 92 and 48 tokens/s without `--glp`, and 87, 84 and 41 with it. One draft round takes the same time in both; the steered answers accept fewer drafts.

Tested default for Gemma 4 26B A4B (2026-12-23): `msuiche/gemma-4-26B-A4B-it-abliterated-GLP-27-L3-29-a0.5`, run on a renamed Unsloth UD-IQ2_XXS file with three-turn omp coding tasks, one run per cell.

| | Result | Time | Follow-ups without cache |
|---|---|---|---|
| Thinking off, 1 agent | pass | 28 s | 0 of 13 |
| Thinking off, 4 agents | 4 of 4 | 47 s | 0 of 52 |
| Thinking on, 1 agent | pass | 72 s | 0 of 16 |
| Thinking on, 4 agents | 4 of 4 | 187 s | 0 of 61 |

No reasoning appeared as answer text. One answer looped inside its thinking to the 8,192-token limit, at temperature 0. Steering costs about 3% decode speed (119.5 against 123.5 tokens/s, median of six answers). The repository is gated: without an accepted licence and a login, bare `--glp` stops and says how to get access.

Gemma 4 in the longer omp task (2026-12-24, same file, thinking off, six turns, four agents per run). The code and all tool calls were right in every run. The runs that fail do so in turn 5, which asks the agent to report the word in a file and also to answer with exactly one given line:

| Strength | Agents passed | Agents with extra answer text |
|---|---|---|
| No GLP | 16 of 16 | 1 of 16 |
| 0.25 | 10 of 12 | 9 of 12 |
| 0.375 | 11 of 12 | 11 of 12 |
| 0.5, the file's own | 13 of 16 | 14 of 16 |

With thinking on at 0.5, one agent of one and four of four passed. Of the six failures, three gave only the word and three gave the line and then the word. The extra text is nearly always the word before the line, which passes. Eight recorded turn-5 requests were replayed at each strength. Without GLP the first token of the answer is the word with a probability of 0 to 94%, depending on the conversation; at 0.25 and 0.375 it is 70 to 99%, at 0.5 it is 38 to 99.9%. So the plain model is undecided there and the file moves it to the word, already at the lowest strength tried. These numbers give no reason for a strength below the file's own.

The steering itself is what the file's formula gives. On layers 3 to 29, 3,375 rows of hf2q's states before and after steering were compared with the formula computed outside hf2q: the largest relative difference is 2.3e-7. The rows come from prompt reading, single and in a block, and from writing for one agent and for four together. A control at 0.9 of the dose differs in all but 24 rows, where the steering is too small to see.

Repository ownership: hf2q.

Validation: Real `serve --glp` with the default, a path and a URL.

Predecessors: F6, F7, R7; cross-ADR predecessors ADR-069 F4 and ADR-070 I5 for those two defaults. The override and reporting work does not wait.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### R9. Run GLP v4 files that steer all four streams

Outcome: Flash-1214 GLP files that use `concat` streams and norm restoration run at full speed.

Requirement: Add a concat projection with norm restoration to mlx-native: read, subtract the bias, clamp, dose, subtract, then restore the original norm over all 20,480 values. A token with no edit stays bit-identical. If either norm is at most 1e-6 or the ratio is not finite, the projected value is kept without restoring the norm. `glp.preserve_norm` and `controlvector.preserve_norm` that disagree are refused, and other v5/v6 keys stay refused. The published specification does not say how the 5,120-wide attention write is edited with 20,480-wide vectors, and the other public readers checked on 2026-12-22 refuse this combination or do not implement it. That rule and a numeric example MUST come from the format's author before the file is enabled; hf2q MUST NOT guess. The projection itself is defined and can be built and proven first.

Changed 2026-12-27: the attention rule now comes from the file author's model card (2026-12-26): the output is projected as it reaches the four streams, weighted by `post_mix`. The published file no longer asks for norm restoration, so a file that does is still refused.

Changed 2026-12-30: a file that asks for norm restoration runs (owner's decision), on every family that steers by projection. At the fold the rule is the one in the author's own engines: one length over all 20,480 values for `concat`, one per stream for `mean`. A `per_stream` file is still refused on Flash-1214 and the message names that key: each stream would get its own coefficient, and no kernel here does that. Neither of the two Flash-1214 files in Matt Suiche's account asks for it (read 2026-12-31); files behind terms that were not accepted were not read. Those engines do not show the attention write, and the author has not confirmed a rule for it. Changed 2026-12-31: hf2q restores no length there. The owner's rule was the best answers, then the fastest. Three rules were compared with the published g035 file and `preserve_norm` set: restoring the length of the contribution, restoring that of the whole state, and restoring none. On 150 MMLU-Pro questions 127, 126 and 125 were right (the plain model 128), and of 200 harmless OR-Bench questions 5, 4 and 4 were refused (81), which is no difference. Without drafting, restoring none writes 5 % faster than restoring the contribution (54.2 against 51.5 tokens per second). In place of the author's numeric example, which does not exist, the owner accepted a 64-bit reference computed from the author's formulas (mlx-native `tests/glp_projection_keep_norm.rs` for the fold and `tests/glp_projection_lifted.rs` for the attention write).

Acceptance:

- Output matches the 64-bit reference at both edit sites.
- The projection matches a 64-bit reference within a tolerance fixed before the test. One agent, four agents, replay and draft verification give the same tokens as the same steered target without drafting, and steered and unsteered caches never mix.
- Speed on the same replay is no worse than the tested default, or the gap is reported.
- It becomes a default only through R8's check and the owner's decision.

Repository ownership: hf2q and mlx-native.

Validation: The author's example, then real omp runs.

Predecessors: R8.

Priority: High.

Delivery boundary: Merged to main for v0.1.40. The owner decided on 2026-12-25 that the GLP files in Matt Suiche's Hugging Face account need to work in v0.1.40; this file is one of them, so the freeze waits for this story.

### R10. Convert any Flash-1214-shaped source

Outcome: `hf2q convert` accepts re-uploaded, re-sharded and fine-tuned weights with the Flash-1214 architecture.

Requirement: Replace the comparison of 48 shard hashes, repository and revision with architecture, geometry, tensor shapes and a complete tensor catalog. Apply the same rule when the converted file loads. Use the hashes only to label a source as official and to guard the native imatrix, which is calibrated to the official weights. Only tensors under `mtp.*` are optional: if they are absent or unusable there is no drafter and one line says so. `--text-only` does not check the vision tensors it leaves out. Any fault outside that prefix is an error. Structure, byte ranges, scales, tokenizer, prompt encoding and companion pairing are still checked independently of the source hashes.

Acceptance:

- A re-sharded copy of the official weights converts to byte-identical tensors.
- For a source with deliberately changed weights, the output tensors equal independently computed values. It loads, answers, completes an image turn, is not labelled official and is served with hf2q's native V4.1 encoding. Startup says in one line when the file's own chat template differs from the official one.
- Outside the optional `mtp.*` tensors, a missing, duplicate or overlapping tensor, a wrong shape, a malformed scale and a companion from another model are each refused by name.
- The native imatrix is refused for changed weights.
- The documentation lists which profiles accept sources whose experts are not packed MXFP4. If none does, it says so and the error says the same.

Repository ownership: hf2q.

Validation: A real conversion of a re-sharded source, then `serve`.

Predecessors: C1, C3, C9a, R7.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### R12. Choose fast routes by capability

Outcome: Every supported Mac uses the fastest correct route it can run, not only the 512 GB M5 Ultra.

Requirement: Today the fast Flash-1214 graph and automatic drafting are on only for an exact chip name and memory size. Replace that with checks of GPU features, available memory, model layout and requested slots. Keep a route off only where a measurement shows it is wrong or slower, and say so at startup.

Acceptance:

- The M5 Ultra keeps its present choices, output and speed.
- The M5 Max chooses the fast graph for a file that fits it and gives the same greedy output as its plain graph on a real coding task, faster.
- A Mac nobody has tested uses the fast route when its capabilities match, and startup says that it is untested.
- Kernels that use the Metal tensor API are checked for availability first, in both known failure cases: macOS older than 26, and a GPU outside the Metal 4 family. Either falls back to a portable kernel.
- A fine-tune with the same shape gets the same fast routes, including drafting where a drafter is available.
- Too little memory reduces slots or context visibly, or refuses with the numbers. It never fails later under load.
- The scratch reserve is measured and sized to need. Today the default 1M context with four slots reserves about 92 GB. On the 512 GB M5 Ultra that refuses five public sets that are otherwise readable (OpenferenceLabs Q4_K_M, Q5_K_M and Q6_K; freakyskittle Q4_K_M and Q4_K_S), and it drops drafting when a vision file is added to Unsloth UD-Q4_K_XL, which cuts decode from about 110 to 50 tok/s.
- When memory is short and the user set neither context nor slots, those defaults are reduced, visibly, before drafting is dropped. Values the user set are kept; if they fit only without drafting, hf2q serves without it and says so. With the default settings, UD-Q4_K_XL plus a vision file keeps drafting on the M5 Ultra.

Repository ownership: hf2q.

Validation: Real runs on the M5 Ultra and the M5 Max. Other Macs are listed as untested.

Loops that skip a step, checked on the M5 Max (2026-12-25): Inkling's kernel for local attention gave wrong values now and then on an M5 Max with macOS 27.3, because a loop over cooperative tensors skipped steps with a `continue` (ADR-070). Three released kernel files have loops that skip steps: Flash's attention while reading (`deepseek41_prefill.metal`), its experts (`deepseek41_served_experts.metal`) and Gemma 4's attention while reading (`flash_attn_prefill_tensor.metal`). Only Gemma's keeps its sums in a cooperative tensor across the loop, and there a whole threadgroup skips together. In Flash's, the sums are ordinary variables. The compiled kernels that hf2q ships were run on that Mac (macOS 27.3, build 26C60) with fixed random input, and every output was compared bit by bit with the first one.

| M5 Max, macOS 27.3, outputs that differ | one at a time | six submitted together |
|---|---:|---:|
| Inkling's earlier kernel, as a control | 12 of 20,000 | 5,437 of 20,000; at the end again 4,931 of 20,000 |
| the control without the skip | 0 of 20,000 | 0 of 20,000 |
| Flash attention, 7 inputs | 0 of 70,000 | 0 of 70,000 |
| Flash experts, 2 inputs | 0 of 20,000 | 0 of 20,000 |
| Gemma 4 attention, 4 inputs | 0 of 40,000 | 0 of 40,000 |
| the same 13 inputs, kernels without the skip | 0 of 130,000 | 0 of 130,000 |

Of those submitted together, two to three really ran at the same time. By the kernels' own conditions, 11 of the 13 inputs make the loop skip steps; the two others are meant not to. No kernel is changed for v0.1.40. This is no proof that the fault cannot occur: 0 of 10,000 for one input means less than about 0.03%, and one at a time the control itself failed in only 0.06%. Not covered: real model data, other shapes, kernels with KV grafts, other GPU work beside them, other Macs and macOS versions. Why the control fails is not known.

Predecessors: G7, L4, R5.

Priority: High.

Delivery boundary: Merged to main for v0.1.40 with the real-use result recorded on the issue.

### R13. Freeze the v0.1.40 candidate

Outcome: Every final result describes the same code, and the published binary is that code.

Requirement: Finish every planned runtime change first. This story itself makes the last ones on the release branch, for all families: the proposed defaults, the automatic selection rules, the removal of the experimental flags, the launchers and the release gates that ADR-069 Q3 and ADR-070 Q3 then judge. It also moves the DeepSeek part of `scripts/run_agentic_cache_release_gate.sh` from Flash 0731 to Flash-1214, so that no release gate needs a 0731 or 1017 model. C10 and both C3 stories close on their implementation and preliminary measurements; Q2c and the families' Q1 measure final quality on the candidate. Choose the proposed defaults from preliminary measurements. Then freeze one candidate commit, build and sign it once, and use it for all final campaigns: Q3p, Q4, M3 and the Q stories of ADR-069 and ADR-070. The candidate is a release branch commit made from main, with the flag removals and proposed defaults already applied. Main keeps the experimental flags until the verdicts pass; then R11 merges that exact runtime state once, after both families are approved. M5 and the families' Q2 and Q3 therefore judge the candidate; they do not change its runtime. If a runtime correction is needed, freeze again and repeat every result the change can affect; the person making it lists those results and an independent reviewer agrees. A later change to a default, a selection rule or an owned quantization profile counts as such a correction.

Acceptance:

- The commit, native version, binary hash and list of included stories are recorded in one place, together with the proposed default for each family and the preliminary measurement behind it.
- Every runtime change planned for milestone 17 is in the candidate, except R9 if it is not ready. Stories still open at this point have only qualification, documentation or publication left.
- Each final result names this binary hash. Results from another binary are listed as preliminary.
- R13 closes when the signed candidate and this record exist. Later approval, merge and publication belong to R11. A re-freeze reopens it.

Repository ownership: hf2q/integration owner.

Validation: An independent reader rebuilds the record from the commit and checks the signature and hash.

Predecessors: R1, R2, R3, R4, R5, R6, R7, R8, R10, R12, G6r, G6s, M2; C10; cross-ADR predecessors ADR-069 A1, A2, P1, F4 and C3, and ADR-070 A1, A2, G6, D4, I2, I5 and C3.

Priority: High.

Delivery boundary: Candidate commit pushed, signed and recorded on the issue.

### R11. Release v0.1.40

Outcome: v0.1.40 is published once, with Flash-1214, Qwen4 and Inkling 2 Mini all proven and a plain list of limits.

Requirement: R11 is the only publisher of v0.1.40. It MUST NOT publish until ADR-069 Q3 and ADR-070 Q3 have accepted their families on the same signed candidate, in addition to the predecessors below. ADR-069 Q4 and ADR-070 Q4 then check the published files. Follow ADR-061.

Acceptance:

- Before approval, the owner gets a plain list of everything users would expect to work that is refused, slower or needs a special setting. Known on 2026-12-22 for Flash-1214: vision files in the DwarfStar and Baekpica layouts, three magnitudedev sets that use I8 tensors, the t8star set that uses an I64 tensor, the mxxm-t and peasantsmith sets that rename required metadata, and two shardiolabs sets with a missing shard. The list is rechecked on the candidate; it does not excuse a file hf2q could reasonably read.
- On the signed candidate, each family passes one ordinary-use run: clean install, download by name, a renamed local file, text without extras, drafter and vision files found when present, bare `--glp` with the family's tested default, `--glp` with a named file, tools in a resumed omp conversation, cancel and restart, and a fine-tuned checkpoint. No enabling flag is needed.
- `info`, `serve`, `generate` and the launcher behave as documented for each family.
- Main's runtime sources equal the R13 candidate's, every final receipt names its binary hash, and the published binary has that hash.
- GitHub, crates.io and hf2q.us carry the same version, each file matches its own recorded checksum, and every copy of the executable matches R13's hash. A fresh install and `hf2q update` from v0.1.39 work.

Repository ownership: hf2q/integration owner.

Validation: ADR-061 checklist and the ordinary-use runs on the published files.

Predecessors: R13, Q2b, Q2c, Q3p, Q4, M6; cross-ADR predecessors ADR-069 Q3 and ADR-070 Q3.

Priority: High.

Delivery boundary: Included in the published v0.1.40 release.

## Coverage and sequencing

For v0.1.40: ADR-069 A1 (the port) and R2, R4, R5, R6 and R7 can start at once. R1 and R3 need the GPU alone, one at a time. R8, R10 and R12 follow their predecessors. Early Q4 rounds may run at any time to guide work, but the accepted Q4 and Q3p results come from one candidate that contains every shared-runtime change, including the port. Section M runs on the M5 Max once R5 lands. R13 freezes the candidate after the runtime stories; the final campaigns follow; R11 is last. The text below describes the original program.

The full-quality target is first. B4 precedes B1, and B1 froze the 0731 baseline before shared DeepSeek edits. B2 binds every reference; B3/B6 freeze the oracle and served-mode thresholds. N1 now admits baseline storage only, with additional IQ registrations in N3–N5. Existing IQ2_XXS infrastructure is reused. Q1 records the working reference host rather than waiting for a historical arrival date.

The implementation order is the table under Current full-quality target and implementation plan. Text correctness precedes DSpark/vision integration, which precedes the matched production qualification. Native primitives are published and pinned before dependent hf2q results count as reproducible.

```mermaid
flowchart LR
  refs["B2/B3/B6: lock references and criteria"] --> storage["N/S/L/C: lossless storage and conversion"]
  guard["B4/B1: protect 0731"] --> graph["G1-G6: graph, cache and four agents"]
  storage --> graph
  graph --> serving["E/D/V: tools, vision and DSpark"]
  serving --> fast["G7: match served numerical modes"]
  fast --> parity["Q2a/Q3/Q4: quality, real omp and speed"]
  parity --> release["Q5/E7b/Q6: gates and qualified release"]
  parity --> extra["N3-N5/C9d/IQ/M: additional artifacts"]
```

G7, C9d, D5, F1s/F3s and F1–F8, together with the amended E7a/M3/Q3/Q4 acceptance boundaries, require source-bound issue/Project reconciliation before execution-ready claims. Existing stable keys, attempts and delivered evidence are retained; this amendment is not runtime acceptance and does not reopen unrelated completed primitives.

In the original program, reduced-quality section M and other profiles were independently managed after the primary milestone; for v0.1.40 they are in milestone 17. Q6 may release only the qualified full-quality profile without waiting for Q2b/Q2c/M6; each later artifact still requires all of its own quality, serving and release evidence. No date or unchanged historical effort estimate substitutes for these gates.

## Consequences

### Positive

hf2q gains DeepSeek-V4.1-Flash-1214 on its target hardware through both an owned conversion path and third-party GGUFs, plus split-set loading, MXFP4 and IQ kernels and off-GPU table reads that later families can reuse. The B1 golden provides a frozen output oracle for investigating 0731 production-route regressions.

### Negative

The program remains substantial. Full-forward correctness alone will not match the working reference's CED/precision/speculation path, so G7 and the Q3/Q4 served comparison are required. Approximate replay and numerical-mode changes complicate cache identity and quality acceptance; source-value preservation is not runtime byte equivalence. Fork type-43 interoperability remains a fail-closed storage hazard. Long-context TTFT and scratch are measured against the actual reference, not inferred from model shape or an old throughput report. Lower-quality IQ1_S evidence does not satisfy this target.

### Neutral

DeepSeek-V4-Flash-0731 remains supported in the same binary. The canonical V4.1 launcher keeps the `serve_*_opencode.sh` naming convention while its gate uses omp.

## Execution approval and retained defaults

The owner requested execution-ready tasks after mission-aligned Opus review on 2026-12-07. That independent review passed with no blocking design findings. The accepted defaults below retain the earlier design choices while superseding the former IQ1-first sequence; this is design approval, not implementation acceptance.

Execution targets the latest unpruned model, full-quality-first ordering and matching the working mlx-serve Lossless baseline. No approval here claims an implementation gate passed or permits weakening a quality/performance threshold.

For the experimental text path, `scripts/serve_deepseek41_opencode.sh`
selects the lossless split verifier and four full-context slots by default.
One to four slots share a layer-major GPU transaction; each keeps its own
attention arena, Engram history, prefix anchors and output state. Solo and
joint rows retain identical projection shapes. Static inspection does not grant live
memory admission. DSpark forward parity is separate
from permission to speculate: `scripts/adr066_replay/dspark.py` measures
the converted target and drafter against B3 with the frozen B6 limits.
It does not qualify rollback, acceptance rates or served performance.

1. **Numerical contracts.** Full-forward diagnostics retain exact-input/tolerance proofs. Production adopts only the B6-declared served modes with G7/Q2a quality evidence; approximate replay is never called exact.
2. **Storage.** Measure current host inventory and the first-target staging budget in Q1. The old whole-program 8 TB recommendation is not a prerequisite to the existing Lossless baseline.
3. **General availability.** The primary profile stays experimental until its own Q2a/Q3/Q4/Q5/E7b gates pass; unqualified additional artifacts remain gated.
4. **Speed bar (owner confirmed).** Match or exceed the working mlx-serve full-quality baseline, preserving its successful configuration and the B6 noise/quality rules. Any shortfall requires an explicit amendment.
5. **First-read wait.** Cold and warm semantic TTFT must meet the matched reference-relative B6 criteria; the former provisional one-hour ceiling is not sufficient acceptance.
6. **"Think harder" limits and request mapping.** Default: as in Defaults → Request mapping, including tiered thinking limits for numeric effort.
7. **Feature continuity (owner amended 2026-12-20).** GLP, GCD, KV-grafting and applicable speculative options are required and compose through F1–F8. The retired B=4 fallback decode cohort alone remains skipped; joint decode and its serial fallback remain required.
8. **If our own compressed version loses to Unsloth's.** Default: revise and re-measure; dropping it needs your amendment.
9. **Lossless Engram option.** Default: offered only with the MXFP4 profiles.
10. **Engram swaps and caching.** Default: allow local swaps as unverified, with caches tied to the table's contents; keep page-cache bypass only if measurement favours it.
11. **Staffing and date.** The owner remains integration owner. Publish independent source-bound proofs; set release dates from the full-quality qualification, not the former M2-first sequence.
12. **Full quality first (owner confirmed).** Latest 1214 with all 384 experts and lossless source values; no IQ1, pruned or blanket-Q8 substitute satisfies the primary target.
13. **Flash-1214 on the M5 Max.** Targets the smaller ISTA-DASLab IQ1_S build since 2026-12-22 (section M). Resource limits and any wired-limit change remain explicit operator decisions based on current admission evidence.

## Successor watchlist

SSD expert streaming for 128 GiB hosts (ds4 measured 11.9–19.3 tok/s decode on an M5 Max with an 86 GiB expert cache for a 145 GiB model); a bounded Engram hot-row cache or a resident-table mode; GPU-side Engram gather if CPU decode shows in profiles; tool namespaces; a hosted admission contract for 0731. GLP and KV-grafting are required F1–F8 work, not watchlist substitutes.

## Links

- [ADR-042: DeepSeek-V4-Flash-0731](ADR-042-deepseek-v4-flash-rust-native.md)
- [ADR-063: four-agent speed and coherence](ADR-063-apple-silicon-four-agent-speed-coherence.md)
- [ADR-065: joint speculative verify](ADR-065-four-agent-joint-speculative-verify.md)
- [ADR-067: family-neutral DFlash2 and speculative transactions](ADR-067-family-neutral-dflash2.md)
- [ADR-068: fastest correct automatic serving defaults](ADR-068-fastest-correct-serving-defaults.md)
- [ADR-062: serve family parity](ADR-062-serve-family-parity.md)
- [ADR-052: structured output compatibility](ADR-052-structured-output-compatibility.md)
- [ADR-056: GCD serving conformance battery](ADR-056-gcd-serving-conformance-battery.md)
- [ADR-059: KV grafts](ADR-059-kv-grafts.md)
- [ADR-050: operator context and static info](ADR-050-operator-context-and-static-info.md)
- [ADR-033: unified quant convert pipeline](ADR-033-unified-quant-convert-pipeline.md)
- [ADR-004: GGUF compatibility](ADR-004-gguf-compatibility.md)
- [Shipping contract](../shipping-contract.md)
- DeepSeek-V4.1-Flash-1214: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
- Unsloth GGUFs: https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF
- deepseek-recipe: https://github.com/deepseek-ai/deepseek-recipe
- The peer's DeepSeek-V4.1 support: upstream PR #31086 (the peer project is named in `NOTICE`).
- ds4: https://github.com/antirez/ds4
- Latest official source: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522
- Primary reference source: https://github.com/ddalcu/mlx-serve/tree/83e69b6f65749c5e677364985e0c1334648226ad
- Primary Lossless pack: https://huggingface.co/ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless/tree/460273ee9ae2d5744f580006950c7d5e2581a707
- CED and approximate bounded replay: https://arxiv.org/html/2609.19969v1
- DFly2 candidate and training provenance: https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6/blob/018ab15e33c6af2a458f3a2bca25872e9ceb7e5a/README.md
- DFly2 exact graph descriptor: https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6/blob/018ab15e33c6af2a458f3a2bca25872e9ceb7e5a/config.json
- DFly2 paper: https://arxiv.org/abs/2611.34776
