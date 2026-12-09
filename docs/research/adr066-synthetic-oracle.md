# ADR-066 synthetic CPU oracle

This developer-only harness executes the official Python forward graph. It is
not a production quantization/inference fallback and is never called by Rust
serving code. The [B2 lock](adr066-reference-lock.md) binds every executed source
to official revision `08c8657f02291e11b6f6b63e0e16014f8e748518`. Source bytes
(size and Git blob identity) are checked before **any** upstream module executes;
`kernel.py` is checked for independent review, not imported through TileLang.
No real checkpoint or actual huge weights are necessary for the synthetic proof.

## Reproduction

Use an isolated Python environment with torch supporting `float4_e2m1fn_x2` and
`float8_e8m0fnu`, numpy, safetensors, sympy and Pillow. The manifest records their
actual versions, Python, platform, deterministic mode and CPU thread count.
Generated checkpoints, states and complete receipts must be outside the checkout;
existing output directories are refused. Only the compact deterministic
[recipe](../../scripts/fixtures/adr066-synthetic-oracle.json) and generator are
checked in. Do not run the full proof outside the integration owner's reserved
CPU window.

```sh
python scripts/adr066_synthetic_oracle.py plan \
  --source /tmp/hf2q-b3-reference/inference --download --variant dspark --tokens 8
python -m unittest discover -s scripts -p test_adr066_synthetic_oracle.py -v
python scripts/adr066_synthetic_oracle.py proof \
  --source /tmp/hf2q-b3-reference/inference --output /tmp/adr066-b3-proof \
  --tokens 8 --threads 1 --seed 660576
```

`plan` uses meta tensors only and reports a shape-derived reservation bound, not
measured RSS. `proof` runs each variant in **three fresh child processes**: two
identical seeded runs and one oracle-only reverse-reduction perturbation. It
compares every generated file (including all HF checkpoint shards), every tensor
identity, and full per-position logits before emitting `proof.json`. Child
failures stop the proof; no PASS receipt is manufactured. Independent stand-in
review remains a separate acceptance requirement.

The main fixture is exactly hidden 1024, intermediate 512, 16 routed experts,
top-6, 32 indexer heads, eight backbone layers with ratios
`[0,0,2,2,2,1,1,1]`. Fixed geometry is 64 heads × 512, index dimension 128, HC 4,
window 128 and index top-k 512. Vocabulary 64, a supplied 64-to-32 compressed
map, two small Engram tables, and candidate one-block/top-1 with block size 2
keep the checkpoint bounded while exercising real level-one exclusion. The
DSpark variant adds three stages, each with 8 experts/top-3 and draft block 2;
all stages run through the official `forward_spec`, with temperature zero.
The vision variant executes official image resizing/normalization/patching,
ViT and aligner. Official image merging runs once on a complete image span;
its merged embedding rows then feed individual teacher-forced LLM positions.
This preserves the reference's full-image prefill restriction without substituting
a local vision graph or omitting per-position logits.

HF-format fixtures use `model.*`, `self_attn`, `mlp`,
`e_score_correction_bias` and `weight_scale_inv` names. FP8 weight blocks are
32×32 with E8M0 scales; FP4 routed expert weights are signed packed bytes with
low-nibble-first E2M1 codes and a scale per row/per 32 K values. Engram scales
are per row/per 32. `wo_a` is FP8 in the checkpoint, independently decoded to
BF16 for grouped einsum. Head/confidence BF16 storage is promoted to F32 on
load as in the reference. The oracle reloads the exported HF bytes **before**
execution, so outputs do not refer to pre-export initialization values.

Deterministic numerical algorithms remain enabled. Torch's optional uninitialized
memory garbage-filler has no FP4 implementation, so only model parameter
allocation temporarily disables that filler, with exception-safe restoration
before initialization, checkpoint loading or any forward. The seeded initializer
checks complete parameter/scale coverage and records the written tensor/byte
counts. Every constructor buffer has an explicit zero/full/computed value;
the reference's otherwise-empty Engram history is explicitly zeroed before the
allocation scope ends, and the official hash forward overwrites each visible
prefix before reading it. Packed traces clone uint8 storage rather than asking
torch to allocate an unsupported FP4 shell. No numerical fallback is introduced.

Each output contains the HF checkpoint/index/config, full `oracle.safetensors`,
a shape/dtype/SHA-256 inventory and provenance manifest. Captures include
per-layer inputs/outputs and carried pre-mix, compressor/norm states, original
hash IDs, routing weights/expert indices, indexer top-k, candidate scores/masks/
indices, quantizer inputs and encoded outputs/scales, GEMM activation inputs,
and sparse attention inputs/outputs. Weights are in the checkpoint rather than
duplicated per token. FP4 trace bytes retain their original dtype in the tensor
inventory. Hashes are over raw little-endian storage, not float-converted values.

### Pinned candidate semantics

Official `model.py:574–581` masks excluded candidates to negative infinity, but
selects `min(512,width)` indices and only filters by reachable position, not
finite score. At small fixture widths, masked positions can therefore return in
level-two top-k. The oracle **preserves** this pinned behavior; its positive
candidate-exclusion count proves intermediate level-one pruning, not effective
level-two elimination. No source repair or smaller top-k silently changes the
oracle. Exact selection ties, including negative infinity, choose lower indices
as required by ADR-066.

## BF16 rounding boundaries for B6

All source positions below refer to the locked files. The baseline reproduces
all BF16 boundaries; there are **no chosen F32-for-BF16 deviations** in this
oracle. F32 reductions, routing scores, HC coefficients and logits remain F32
where the official graph does. The runtime census additionally enumerates each
executed source/ATen operation and count in `manifest.rounding_boundaries`.
That dynamic list complements this source census; an unexercised branch is not
claimed covered by a short fixture.

| Boundary | Reference source | Consumers requiring the rounded value |
|---|---|---|
| BF16 checkpoint embeddings/norm parameters, and BF16 load of FP8 grouped output projection | `model.py:152–178,281–293,646–650`; `convert.py:157–173` | All subsequent activations |
| FP8/FP4 scaled block GEMM output | `kernel.py:208–307,478–591`; `model.py:181–205` | Normalization, nonlinearities and subsequent quantization |
| BF16 dense linear/einsum outputs (including grouped `wo_a`) | `model.py:207,278,462,515,518,789,1075` | Quantization, index scores and MoE/attention |
| RMSNorm F32 normalization → incoming dtype | `model.py:288–293`; `vision.py:30–34` | Quantization, routing, indexer and head |
| Engram row dequantization → BF16 | `model.py:317–320` | Engram `wkv` activation quantization |
| Engram gated residual sum → stream dtype | `model.py:353–365` | HC, routing and all layer inputs |
| RoPE/inverse RoPE F32 complex result copied into BF16 destination | `model.py:392–406` | Window/compressed KV, index keys/queries and attention output quantization |
| Ratio-2 F32 gated pooling → incoming dtype **before** RMSNorm | `model.py:464–485` | Compressed KV and index-key quantization |
| Indexer BF16 projections, projection scaling, einsum, weighting and head reduction | `model.py:544–558` | Candidate masks and top-k |
| FP8 fake-quant reconstruction → incoming BF16 | `kernel.py:81–86`; `model.py:708,787,1044,1064,1073` | Window cache and grouped output projection |
| FP4 fake-quant reconstruction → incoming BF16 | `kernel.py:167–172`; `model.py:546,553,761` | Index query/key selection and compressed cache |
| Sparse attention **unnormalized** exponential probabilities → BF16 per 64-position tile | `kernel.py:373–380` | Value GEMM numerator; denominator stays F32 |
| Sparse attention divided accumulator → BF16 | `kernel.py:382–387` | Inverse RoPE and output fake quantization |
| Routed expert F32 SiLU×up×routing-weight → BF16 | `model.py:843–853` | Down-projection activation quantization |
| MoE F32 routed/shared accumulation → BF16 | `model.py:895–906` | HC residual expansion |
| HC collapse and residual expansion → stream dtype | `model.py:959–968` | Attention/FFN inputs and carried residual |
| DSpark target-layer HC mean and F32-norm projection → BF16 | `model.py:1131–1138,1268–1269` | DSpark attention quantization and routing |
| Image pixel normalization → BF16 | `image_processor.py:126–129` | Vision patch projection |
| Vision dense projections, rotary casts, SDPA output, residual adds, SiLU and product | `vision.py:18–21,37–84` | Vision block input/output |
| Vision aligner projections/GELU and image embedding insertion into BF16 stream | `vision.py:106–119`; `model.py:1231–1242` | LLM quantization and image-specific routing |

The six plain-torch stand-ins mirror amax floors, saturating formats,
power-of-two scale rounding, FP4 ties-to-even, scale indexing and after-dot
scaling, sparse online maximum/sum updates, BF16 probability casts, attention
sink normalization and Sinkhorn epsilon placement. GEMM accumulation is F32
with an explicit per-block order; it is not advertised as instruction-identical
to a GPU tensor core. Independent review must compare these rules directly to
locked `kernel.py`, not accept unit tests as its own review.

## Calibration evidence and freeze boundary

`proof` generates `calibration.json` for each variant **before any Metal candidate
comparison**. The perturbation reverses K-block accumulation and sparse 64-row
tile processing while retaining every official BF16 boundary. It measures aligned
floating tensors' norm-wise relative error in BF16 rounding units (`2^-8`),
maximum absolute errors, every per-position KL/top-1 result, integer/boolean
decision changes and raw encoded-byte disagreements. Checkpoint bytes, source,
implementation, environment, model arguments, recipe and seed must match between
the baseline and perturbation.

Kernel events are identified by their actual source module/weight and, for
routed experts, their source token-row IDs—not global call ordinals that shift
when an expert union changes. Every tensor is accounted for: the full receipt
records baseline-only/perturbed-only tensors and shape/dtype differences with
hashes, plus all aligned numeric/discrete disagreements. Only source-labelled
routed-expert kernel diagnostics may be conditional; different expert/token
branches are reported, never compared as if they were the same rows. Every
other fixed semantic/module/kernel state is required. A missing or incompatible
required state produces an **unverified** calibration and prevents the proof
receipt; no intersection-only PASS, forced routing or tolerance expansion is
permitted. The two unperturbed processes still require identical complete file
and tensor inventories, including every conditional diagnostic.

Full measurements and source identities stay in the local receipt; the generator
also emits `calibration-summary.json` with accounted branch counts, changed
discrete states, the full calibration hash and all per-position results. Empirical
maxima/minima are observations, **not invented constants, universal numerical
bounds, a B6 freeze, or model-quality evidence**. B6 must explicitly freeze its
accepted envelope before candidate graph comparisons. Large observed errors,
route changes or draft-token disagreements are retained rather than suppressed;
zero observed perturbation is not padded with an arbitrary tolerance. A short
fixture does not exercise every long-context tile boundary; broader calibration
requires an extended, reviewed fixture identity.

The checked-in [executed calibration summary](adr066-oracle-calibration-summary.json)
binds the reviewed source, generator and environment to the nine isolated
eight-token runs. All three unperturbed pairs were byte-identical and required
semantic membership was complete. The recorded DSpark and vision top-1
disagreements remain observations, not accepted candidate tolerances.

## Real-dimension one-layer mode

```sh
python scripts/adr066_synthetic_oracle.py plan \
  --source /tmp/hf2q-b3-reference/inference --real-layer 2 --tokens 4
python scripts/adr066_synthetic_oracle.py real-layer \
  --source /tmp/hf2q-b3-reference/inference --real-layer 2 --tokens 4 \
  --output /tmp/adr066-real-layer-2 --threads 1
```

This constructs one real-width official `Block`, not a `Transformer`: hidden
5120, intermediate 2304, 384 routed experts/top-6, q rank 1280, output rank 1024
and the real fixed attention geometry. Without `--checkpoint`, a source layer
without Engram is generated deterministically and written in HF format. This
is geometry/numerical evidence, never real trained-model validation.

For actual external HF weights add `--checkpoint` and `--state`. Only that
layer's tensors are loaded. Real Engram tables are bound read-only from mmap
and lookup gathers only selected raw rows; no whole table is materialized.
`--state` is a safetensors file with `residual` `[1,tokens,4,5120]`, `pre_mix`
`[1,tokens,4]`, and producer `compress_kv`/`index_k` for non-source layers,
per-position `topk_idxs` for non-index sources, `candidates` for candidate
consumers, and `hash_ids` for Engram layers. Top-k rows may be padded with -1;
candidate rows are sliced to each position's compressed length. Missing required
producer states fail rather than manufacturing a cache or hash. Without supplied
residual/pre-mix the synthetic lane explicitly uses seeded independent residuals
and identity mixes; it does not claim an actual preceding-layer trajectory.
Large generated layers/checkpoints require a separately reserved CPU/disk window.
