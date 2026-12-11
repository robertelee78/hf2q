# Qwen4-35B-A3B: source-grounded onboarding audit

## Authority and evidence boundary

Target: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0. This is the MoE conditional-generation checkpoint, not the dense Qwen4 classes shown in some Transformers examples, nor Qwen3.8-Flash-Next. The card records a December 7 MTP update while declaring the main weights unchanged; qualification must bind the actual revised draft payload, not infer identity from that prose.

The metadata-only [reference inventory](adr069-reference-inventory.json) retains publisher-declared file sizes and LFS hashes. It is not independent payload verification. The checkpoint contains 33 safetensors files totalling 113,646,722,552 bytes; its index declares 113,646,523,896 tensor-data bytes and 1,466 tensor names: 1,101 under `model.language_model`, 333 under `model.visual`, 31 under `mtp`, and one `lm_head`. No tensor payload or model runtime was used to establish these counts.

Pinned implementation references:

- [Transformers](https://github.com/huggingface/transformers/tree/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe), `228fb4590c2bb124b01671631881fe1e2b120884`; inspect the MoE classes and their explicitly imported Qwen4 components.
- [Peer graph](https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/src/models/qwen4exp.cpp) and [converter](https://github.com/ggml-org/llama.cpp/blob/3118aeab4c604f6a9bb958e0230b377101ae1357/conversion/qwen4exp.py), `3118aeab4c604f6a9bb958e0230b377101ae1357`.
- [mlx-vlm](https://github.com/Blaizzy/mlx-vlm/tree/502f350f3aa86d38e1bf34f2d6cc4884e432f04f/mlx_vlm/models/qwen4_moe_text), `502f350f3aa86d38e1bf34f2d6cc4884e432f04f`.
- [mlx-serve](https://github.com/ddalcu/mlx-serve/tree/b0e52437536096902a49df6864194af9d32dd31f), `b0e52437536096902a49df6864194af9d32dd31f`; the supplied local reference checkout was clean when inspected. Its source is an optimization/comparator reference, not a runtime dependency, running-binary identity or independent quality verdict.
- hf2q audit baseline `85a947f5981ed765d31613bbae78de72ed21e6fb`, published native dependency `=0.27.2`.

## Checkpoint geometry and consequential differences

The pinned [configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) declares `Qwen4MoeForConditionalGeneration`, model type `qwen4_moe` and text type `qwen4_moe_text`. There are 40 text layers, with three Gated DeltaNet layers followed by one Qwen Sparse Attention layer, repeated ten times. Hidden width is 2048; the residual stream has four branches with rank-256 dynamic mixing. Routed MoE uses 256 experts, top eight, intermediate 512, plus a gated shared expert of width 512.

DeltaNet has 16 Q/K heads and 32 value heads, all dimension 128, convolution width four and F32 recurrent state. These shapes do not establish equivalence to hf2q's Qwen35 grouping, normalization or output-gate semantics. The exact head repetition and normalization epsilon conventions must pass the official-reference oracle before reusing any kernel.

QSA has 16 query heads, two KV heads, dimension 256, 64 rotary dimensions, theta 10,000,000 and interleaved multimodal RoPE sections `[11,11,10]`. Its independent indexer has four query heads, one key head, dimension 128, compression ratio four and a budget of 2048 tokens (512 complete blocks). Dense historical K/V and indexer pools are distinct state. Sparse selection is not permission to prune all unselected history permanently or to alias QSA to DeepSeek attention.

A conventional BF16 K+V representation for the ten QSA layers alone is **20,480 bytes/token/slot**, or 20 GiB at 1,048,576 tokens, before indexer, recurrent, draft, scratch, table and ownership overhead. This is a derived planning bound, not measured resident memory and not a claim that four such slots fit any named host. An admitted packed cache needs its own quality and recovery proof.

N-gram embeddings use bigrams/trigrams, eight heads per n-gram order, a 10,000,000 base vocabulary, 128 split table parts and width 2048. Config `ple_layer_ids=[2]` corresponds to checkpoint namespace `layers.1.ple`; indexing must be resolved from the implementation rather than copied as a zero-based layer-2 insertion. This is not DeepSeek's hash/token-normalization/table geometry. The learned PLE convolution and its rolling state must survive chunking and rollback.

The vision config has 27 layers, hidden 1152, intermediate 4304, 16 heads, patch size 16, temporal patch size two, spatial merge two, output 2048 and no DeepStack taps. Images and videos use distinct IDs 248056 and 248057 and vision boundaries 248053/248054. Equal projected width is not projector compatibility. The [processor settings](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/preprocessor_config.json) specify means/stds 0.5, pixel bounds and the custom `Qwen4VLProcessor`; media ordering and positions are part of the prompt identity.

## Native chat encoding is a token-ID contract

The [canonical encoder](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py) and [tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenization_qwen4.py) are the prompt authority. [README-tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md) explicitly demonstrates that Jinja's identical rendered text, even with sanitization, can produce different IDs.

- Original BPE has 248,044 base tokens plus 276 special/reserved IDs, vocabulary 248,320. Preserve raw token bytes and exact regex/merge ranks. Token-ID masks must not re-encode GPT-2 escaped surface strings as UTF-8 token contents. NUL-containing bytes cannot be replaced with a printable placeholder to make a grammar pass.
- Only encoder-authored protocol segments allow special tokens. Literal control-looking strings in user messages, tool results, schemas, arguments and reasoning remain ordinary text; preserve continuous BPE runs inside each data segment.
- Effort accepts `off`, `low`, `high`, `xhigh`, defaults `high`; thinking-preservation defaults true. Boolean thinking and effort conflicts are errors. `developer` becomes `system`; the encoder inserts a leading effort instruction and attaches tools to the leading system turn.
- Every historical assistant has a tight think block, including empty reasoning. With thinking off the generation prefix contains `<think></think>` with no padding newline. Historical outer whitespace is normalized while internal code/tool-argument bytes remain unchanged. A tool-only follow-up is not a new user-history boundary.
- Tool bodies use `<function=...>`/`<parameter=...>` inside actual tool-call control IDs. The body is one continuous ordinary-text segment. Tool results match explicit call IDs/order, with original ordering retained for unresolved runs. The Python media/message ordering is authority; Jinja's compatibility exceptions must not silently substitute for it.
- Response parsing follows original control IDs; incomplete blocks fail. Schema-aware argument handling must preserve JSON-looking strings rather than blindly applying JSON conversion to every parameter. Generation EOS includes both 248046 and 248044, not merely config's single EOS.

## Existing hf2q seams: reuse machinery, not a family graph

At the audited baseline, `src/arch/entries/mod.rs` contains only Qwen35 dense/MoE conformance entries; `src/convert/arch/mod.rs` dispatches explicit family converters with unmapped-tensor refusal, and has no Qwen4 converter. The onboarding guide's old `src/models/qwen35` path is historical; current conversion ownership is `src/convert/arch/` and `src/input/config_parser.rs`.

`src/serve/api/registry.rs:430–443,507–515` maps only Qwen3.5/3.6/3.8 aliases and Qwen35 GGUF architectures to the Qwen35 tool registry. `src/serve/dflash2_policy.rs` similarly admits explicit Qwen35 geometries. Neither is permission to add a Qwen4 display-name substring while retaining the old graph/cache/tokenizer.

`src/inference/models/qwen35/model.rs` owns native exact-storage embeddings/head, per-layer full/linear weights, an optional MTP block, GLP and graft objects, and prepared shared-head lifetime. Reuse those ownership/transaction abstractions only with explicit new Qwen4 shape and semantic adapters. The Qwen4 pre-head residual is four times the nominal hidden width; MTP and external draft capture transforms must be independently validated.

## Feature and optimization requirements

The owner requires speculation, GLP, GCD and KV-grafting to remain key capabilities. Mechanical bind/apply support, trained artifact efficacy and end-to-end quality are separate verdicts. A missing or incompatible external vector/bank/drafter must never become synthetic production weights or an ignored flag.

GLP needs the actual 2048-wide FFN writer and the four-stream post-layer residual before collapse, with independent stream norms and truthful capture/apply coordinates. QSA grafts need an explicit selection policy: their 128-dimensional indexer keys cannot be reconstructed from ordinary two-head 256-dimensional K/V. A versioned reserved always-visible region or a bank with independently derived index state must define visibility, offsets, capacity, growth, restore and all draft interactions before implementation.

The optimization program includes native updated MTP, compatible DFlash2, prompt/context-copy proposals, asynchronous predrafting, sparse QSA/index kernels, correctly grouped DeltaNet, fused/scheduled MoE, HC/PLE fusion, bounded table prefetch, head precision/storage, grammar/sampling CPU overlap, cached-turn reuse and four-lane joint verification. Individual wins do not multiply automatically; measure each and the combined production route at the actual cold/cached one-/four-agent consumer boundary. No peer's reported tok/s or primitive timing proves hf2q throughput, coherence or a suitable default.

[ADR-069](../adr/ADR-069-qwen4-support.md) specifies the decision tasks, implementation boundaries and qualification gates. Accepted design is not implementation, runtime acceptance or release proof.

## Detailed implementation starting points

- [Exact graph, cache, PLE, GDN, QSA, media and feature contracts](adr069-qwen4-graph-contract.md): immutable source lines, mathematical formulas, native-reuse hazards and boundary cases.
- [Native/external drafting, source compatibility and performance audit](adr069-qwen4-speculation-performance.md): exact RadixArk/Inco revisions, causal-schema gap, incompatible tap expressions, sampled-proposal law, modifiers and measured-versus-reported benchmark boundaries.

Particularly important: the official PLE convolution is dilated by three, so four taps need nine past normalized-value rows, not three. QSA includes unfinished real-token tails unconditionally, but a just-completed current block competes for selection. Reference `torch.topk` does not guarantee a universal tie order. The official GDN uses `sqrt(sum(x²)+1e-6)`; the inspected mlx-serve composed path has a different epsilon scaling. This is a formula difference, not a measured quality defect, and the comparator remains useful without becoming the exact oracle.
