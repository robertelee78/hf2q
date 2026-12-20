# ADR-066 reference lock

Authority: [accepted ADR-066, B2](../adr/ADR-066-deepseek-v41-flash.md#b2-pin-the-v41-reference-identities), approved at `c8a5fc8f9cf1479ed62f5f4c0bd987e13c86242a`.
Current checkpoint: **DeepSeek-V4.1-Flash-1214**. Reference update based on `17a777ed350d9edc45b319fb7bf1ea5ba676d606`.

The [inventory](adr066-reference-inventory.json) binds Git blob identities and sizes for every member, plus LFS sizes and SHA-256 where applicable. No model is selected from a mutable branch. A Git blob identity hashes `blob <size>\0<payload>`, not the payload alone.

| Role | Pinned revision | Members |
|---|---|---:|
| lossless | [ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless @ `460273ee9ae2d5744f580006950c7d5e2581a707`](https://huggingface.co/ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless/tree/460273ee9ae2d5744f580006950c7d5e2581a707) | 104 |
| official | [deepseek-ai/DeepSeek-V4.1-Flash-1214 @ `1589ebaad349c28fa53ee02584ff0b48c1728522`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | 85 |
| official_previous | [deepseek-ai/DeepSeek-V4.1-Flash-1017 @ `08c8657f02291e11b6f6b63e0e16014f8e748518`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | 84 |
| unsloth | [unsloth/DeepSeek-V4.1-Flash-1214-GGUF @ `d84dcdef7b153330554f89c54070152486b12b8f`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f) | 98 |

`official_previous` is for comparison only. The 48 official weight hashes all changed. The tokenizer, configuration and 96,085 tensor names match, but the template, encoder, and placement of 256 vision tensors differ. Use 1214's own DSpark. The new encoder SHA-256 is `bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f`. The five output fixtures are unchanged. The peer pack (512,229,848,042 bytes) shares the template, tokenizer files and both Engram shard identities with this checkpoint.

Bounded reads of the 192-byte standalone table headers and split-set directories establish the following 1214 storage types. The split numbers are one-based. Inventory membership does not admit a new profile or establish quality.

| Selector | Engram | Table shard / count |
|---|---|---|
| UD-IQ1_S; UD-IQ1_M (excluded) | IQ4_NL | 5/5 |
| UD-IQ2_XXS | Q5_K | 6/6 |
| UD-Q2_K_XL | Q5_K | 7/7 |
| UD-IQ3_XXS | Q6_K | 7/7 |
| UD-IQ3_S | Q6_K | 8/8 |
| UD-Q3_K_XL | Q8_0 | 8/8 |
| UD-Q4_K_XL; Q8_0 | Q8_0 | 8/9 |
| UD-Q8_K_XL | fork MXFP8 (43) | 8/9 |
| BF16 | BF16 | 8/9 |

The primary peer is [mlx-serve v26.12.4](https://github.com/ddalcu/mlx-serve/tree/83e69b6f65749c5e677364985e0c1334648226ad), binary SHA-256 `87e239c015ae950b10e302e6c868f7c437cfcd4c8dde87ad154fbcbd09b9c5f3`. The tag identifies comparison source, not a build attestation. Reproduce with `python3 scripts/verify_adr066_reference_lock.py --hub --sources --geometry --goldens`; verify each local pack separately with `--pack official` or `--pack lossless`, `--local PATH --allow-large-payload` in a reserved window. Metadata is not a payload, runtime or performance receipt.

## Reproducing the 1214 comparison

Use the 1214 identities above for **both** sides of a new comparison. The
candidate is hf2q's unpruned `deepseek41-mxfp4-lossless` conversion of the
official 1214 revision, with its own paired vision and DSpark. The reference
is the 1214 Lossless pack on the official v26.12.4 executable. The [B6
freeze](adr066-thresholds.json) still supplies the numerical limits, workload
and noise rules. Its 1017 primary identities, input and plan hashes and old
observations are historical, not 1214 runtime evidence. The base plan uses `26.12.4`. For paired context timing, launch
one arm at a time. Keep the 2 GiB RAM cache at 8K and 128K. Start a
separate reference process for near-1M with `--prefix-cache-mem 34359738368`
(32 GiB), including both client counts and all three arms. Keep disk caching
off. A single 1M snapshot exceeds the smaller budget. This is the only
[approved override](https://github.com/robertelee78/hf2q/issues/640#issuecomment-7890583885);
the base plan hash and all performance thresholds stay unchanged.

For paired runs, use `adr066_context_capture.reference_command` with the
validated plan and the cells assigned to that process. Capture and replay
`/props` immediately before and after each wave. Reject any settings drift,
nonzero cold reuse or missed suffix restore, even on just one client. Keep
previous diagnostics unscored. The standalone reference-only commands
below intentionally use the original base profile, not the paired override.

The [context fixture](../../scripts/fixtures/adr066-reference-context.txt)
is the exact B6 corpus, including the final newline. From the repo root,
choose a new private output directory and prepare the plan without a model
load:

```sh
RUN=$(mktemp -d)
capture=scripts/capture_adr066_reference_baseline.py
python3 "$capture" sources --output "$RUN/source"
python3 "$capture" plan --corpus scripts/fixtures/adr066-reference-context.txt \
  --output "$RUN/plan.json" --output-tokens 256 --suffix-tokens 512 \
  --repeats 5 --warmups 1 --port 18091 --ready-timeout 600 \
  --request-timeout 72060 --stall-timeout 72000 --wire-bytes 134217728
shasum -a 256 "$RUN/plan.json" docs/research/adr066-reference-inventory.json
```

Expected SHA-256:

- Plan `3a504226bcd903c7c0a1c97a460d6ed1b59b5ef7d7ba5869480de7c193651eb4`
- Inventory `cf498f31165f7207033c7ce03f8d7da3f95bf2223b0a4eabc8431c755ae8f09b`

Stop on a mismatch. The plan covers 8K, 128K and near-1M, one and four
clients, automatic, DSpark and speculation off. Safety deadlines are not
performance thresholds. In a reserved Q1 window the integration owner can
inspect a single reference-only cell as follows. Set `REFERENCE_BINARY`
and `MODEL_DIR` to the installed peer executable and its 1214 pack. Generate
the two local receipts once for unchanged files; retain them with the
observations. Never load the candidate at the same time.

```sh
python3 scripts/verify_adr066_release_binary.py --binary "$REFERENCE_BINARY" \
  --receipt "$RUN/release.json"
python3 scripts/verify_adr066_reference_lock.py --pack lossless \
  --local "$MODEL_DIR" --allow-large-payload --receipt "$RUN/payload.json"
cell=near1M-4-automatic
python3 "$capture" run-cell --cell "$cell" --plan "$RUN/plan.json" \
  --binary "$REFERENCE_BINARY" --model "$MODEL_DIR" \
  --payload-receipt "$RUN/payload.json" --release-receipt "$RUN/release.json" \
  --host-receipt docs/research/ADR-066-q1-m5ultra-results.json \
  --sources "$RUN/source" --output "$RUN/$cell" --reserved-host
python3 "$capture" validate --input "$RUN/$cell"
```

Keep each cell's raw wire evidence and failures. `run-cell` collects all
repeats in one process. It cannot establish B6 paired timing: alternate
engines by pair (reference first on odd pairs), retain the five warmed
reference observations and calculate their noise allowance before
unblinding the candidate. Do not schedule a separate reference campaign.
Context filler is not a retrieval result.
For agentic tasks use the actual 1214 `/v1/models` ID on a separately
reserved, already-ready owner endpoint; the cell collector stops its own
process.

## Historical 1017 lock and measurements

All material below describes the earlier checkpoint and tool versions only. Use the [historical inventory](https://github.com/robertelee78/hf2q/blob/17a777ed350d9edc45b319fb7bf1ea5ba676d606/docs/research/adr066-reference-inventory.json) with the corresponding scripts when interpreting older receipts. Do not use it to qualify 1214.

Implementation base: `5f3d488895aa47d2aad3e7f31a7cdfc62182bc1a`.

The complete machine-readable lock is [adr066-reference-inventory.json](adr066-reference-inventory.json).
It records **every** member, not a filename sample: byte size and Git blob SHA-1,
plus LFS payload SHA-256 and LFS size where the Hub stores a pointer. A Git blob
identity hashes `blob <size>\0<payload>`; it is not the plain payload SHA-1.
Xet storage identifiers are not substituted for LFS payload digests. A revision
change requires a reviewed lock update; the verifier neither resolves `main`
nor rewrites expected identities.

## Official checkpoint and prompt authority

| Source | Immutable revision | Members |
|---|---|---:|
| [Official checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | `08c8657f02291e11b6f6b63e0e16014f8e748518` | 84 |
| [Earlier checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) | `1bae0e1088993b9b82de08f59de5be5a34e42170` | 83 |
| [Unsloth artifacts](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/8a6ec9cf118e785a362ea94ee123c61c70553be6) | `8a6ec9cf118e785a362ea94ee123c61c70553be6` | 78 |
| [Primary Lossless pack](https://huggingface.co/ddalcu/DeepSeek-V4.1-Flash-1017-MLX-Serve-Lossless/tree/85002f89c120efa1bfa10afc497b253d6c90bc2f) | `85002f89c120efa1bfa10afc497b253d6c90bc2f` | 89 |

All 83 previous members have identical size, Git blob identity and, where
applicable, LFS identity in the latest official snapshot. Its sole addition is
`chat_template.jinja`. This includes all **48 safetensors shards**, totaling
510,296,708,312 bytes, configuration, tokenizer, inference source and encoding
fixtures. This is an immutable upstream inventory relationship, not a claim
that a locally retained official checkpoint has been freshly payload-hashed.

`encoding/encoding.py` is 37,962 bytes, SHA-256
`13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2`.
The lock also binds `encoding/test_encoding.py`, all five JSON inputs and all
five TXT expected outputs. Output SHA-256:

| Golden | SHA-256 |
|---|---|
| 1 | `91f79aa955717b414a82aabfb38bcd83ab5a998bd47db89d2a26338e8d3de550` |
| 2 | `9fa162587b73ab9b315be5c88d433f9e0e681b4b36926952f289099ed9bc1dab` |
| 3 | `cf2b801d0738c88abb691bf4a096000c0e0737faab8a54a4ba5243c5513a3711` |
| 4 | `94433b68370dcc69fa61efc5011b5d0e28685e4716fee1ee77fbbfc0c9935b54` |
| 5 | `4d673091746553d1cb2e40a3fc01dc09a7c53c40627096a3e49c97a269a81f64` |

`--goldens` downloads only pinned prompt files, validates their content before
executing the developer oracle, and reproduces all five UTF-8 outputs byte for
byte using the official `load_cases` / `encode_case(..., thinking_mode="chat")`
route. It does not load images, tokenizers or model weights. Python, recipe and
Jinja effort aliases remain distinct; the hf2q adapter is governed by the ADR.

## Source engines and type tables

The inventory binds the complete Git commit and root tree identities below.
It additionally binds size, Git blob and payload SHA-256 for the peer and fork's
`ggml/include/ggml.h`, `ggml/src/ggml-common.h` and `ggml/src/ggml.c`.

| Reference | Full commit |
|---|---|
| [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe/tree/935817c66f5d6e64838f419692545f06787e485f) | `935817c66f5d6e64838f419692545f06787e485f` |
| [Peer merge](https://github.com/ggml-org/llama.cpp/commit/74bca3950054eed1795f525cb9cf06bfe796492d) | `74bca3950054eed1795f525cb9cf06bfe796492d` |
| [Peer comparison source](https://github.com/ggml-org/llama.cpp/tree/3c809f44383bcebc318b8cddd8c6d11aaa861e9b) | `3c809f44383bcebc318b8cddd8c6d11aaa861e9b` |
| [Unsloth publication-compatible fork](https://github.com/unslothai/llama.cpp/tree/4c4de092d03c1be09101c03adde849b0d7a93a40) | `4c4de092d03c1be09101c03adde849b0d7a93a40` |
| [ds4](https://github.com/antirez/ds4/tree/c97964b8aa77034a8e17afb10ca7a686c40ab511) | `c97964b8aa77034a8e17afb10ca7a686c40ab511` |
| [Primary mlx-serve source](https://github.com/ddalcu/mlx-serve/tree/1932fe6be7bd002c77173ef3dd3729f78ae0acbe) | `1932fe6be7bd002c77173ef3dd3729f78ae0acbe` |

The fork pin is the inspected `dsv41-all` revision whose enum assigns MXFP8 to
43, not the current default branch. Later fork branches relocate MXFP8 (for
example to 63); their type tables are not interchangeable with this lock.
ds4's private V4.1 row representation is not an admitted artifact format.

## Unsloth coverage and type-43 geometry

All 78 members are locked, including UD-IQ1_M as an **excluded comparison**,
every split member of each admissible quant, both DSpark companions, both
projectors, the imatrix, all four interchangeable Engram files and the Engram
restamping script. Inclusion in the identity inventory does not admit IQ1_M.

The pinned [Engram guide](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/8a6ec9cf118e785a362ea94ee123c61c70553be6/engram/README.md)
and ADR header audit give:

| Quant | Engram type | Table shard / set count |
|---|---|---|
| UD-IQ1_S; UD-IQ1_M (excluded) | IQ4_NL | 5 / 5 |
| UD-IQ2_XXS | Q5_K | 6 / 6 |
| UD-Q2_K_XL | Q5_K | 7 / 7 |
| UD-IQ3_XXS | Q6_K | 7 / 7 |
| UD-IQ3_S | Q6_K | 8 / 8 |
| UD-Q3_K_XL | fork MXFP8, wire 43 | 8 / 8 |
| UD-Q4_K_XL; UD-Q8_K_XL | fork MXFP8, wire 43 | 8 / 9 |

A bounded HTTP Range read of the published standalone MXFP8 table establishes
GGUF v3, one tensor, name `per_layer_token_embd.weight`, shape
256 × 768,022,850, wire type 43, tensor-relative offset zero and data start 192.
The exact 192 header bytes are recorded in `type43_geometry` and re-read by
`--geometry`; a server ignoring Range is rejected without reading its payload.

The fork block is one E8M0 scale byte plus 32 E4M3 codes, **33 bytes / 32
values**. A 256-wide row is 264 bytes. Therefore:

```text
768,022,850 × 264 + 192 = 202,758,032,592 bytes
```

This exactly matches the pinned member size. Upstream's wire 43 is unscaled
F8_E4M3 (one byte/value): its 256-byte rows cannot account for that extent.
The header and size establish layout, **not payload integrity or decoded-value
parity**. Restamping a standalone table changes its content hash; such a local
swap cannot retain the original Hub identity.

## Primary served comparison artifact

The Lossless inventory contains 80 root safetensors shards totaling
309,150,021,216 bytes and two Engram safetensors shards totaling
203,073,077,576 bytes. Including its seven non-weight members, all 89 members
total **512,229,676,014 bytes**. No draft or vision shard is excluded.

Both Engram members preserve the official checkpoint's size, Git blob and LFS
payload identity under `engram/`:

| Member suffix | Bytes | LFS SHA-256 |
|---|---:|---|
| `model-00047-of-00048.safetensors` | 101,535,150,936 | `76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5` |
| `model-00048-of-00048.safetensors` | 101,537,926,640 | `9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd` |

The official and served pack tokenizer identities also agree:

| Member | Bytes | Git blob SHA-1 |
|---|---:|---|
| `tokenizer.json` | 6,367,257 | `6a15814dd25c934028034531da744c689f87ff21` |
| `tokenizer_config.json` | 801 | `f3dad388a2bbfd6a8605bd02754acd86d9ca5112` |

A retained Hugging Face tree-cache file is useful provenance, but is not the
fresh local payload receipt. The verifier checks local bytes independently
against the pinned live-API inventory; it never trusts cache metadata as proof.
The inventory's `payload_evidence` and `runtime_evidence` describe evidence at
initial metadata capture. Subsequent receipts, when present, are separate
observations, bound to the SHA-256 of that immutable inventory.

The [fresh local payload receipt](adr066-lossless-payload-receipt.json) verifies
**all 89 members and 512,229,676,014 bytes**, including both Engram source
shards and both tokenizer files, against the lock. The separate
[metadata/source/golden receipt](adr066-reference-metadata-receipt.json) records
the successful Hub, Git source, five-golden and header/extent checks. Both bind
inventory SHA-256
`02797a9e28cc933e0ab6030366e6e330a5a2decef1e2d57e6fa8355080deab9b`.

## Installed executable and effective runtime boundary

The observed `command -v mlx-serve` entry is a symlink to the installed
26.12.2 macOS arm64 distribution, not the retained source checkout's build
output. The resolved executable is 41,488,944 bytes, SHA-256
`8d3d621fd48dface0b9bf6bf24294f6f55269eda12b53149362ad2ccc8213346`;
Mach-O UUID `962E6C09-300B-330D-9995-707EBDEAF70A`, minimum macOS 26.2,
SDK 26.5. Its signature reports Developer ID Application: David Dalcu,
team `S77TW432YG`, timestamp 2026-12-04 19:46:30. This is observed signature
metadata, not an independently executed signature/notarization validation.

`mlx-serve --version` (no model load) reports:

```text
mlx-serve 26.12.2 (fast)
mlx 0.33.0
mlx-c a26f2d584a14
nax on (M5 neural accelerators)
ggml 1.1.1 (171527522)
llama.cpp b12774
gguf 3
ds4 9139e2a
```

`--version` does **not** report the mlx-serve source commit. The
[installed-release receipt](adr066-installed-release-receipt.json) separately
establishes byte identity between this executable and the executable streamed
from the official [v26.12.2 release asset](https://github.com/ddalcu/mlx-serve/releases/tag/v26.12.2).
That 99,060,437-byte archive has SHA-256
`1a51266901f533323d1167437d9bbc1c26b1b83beb55b8c3347eee6b11c01689`;
its exact tag commit is `c05df81c58d671a718e067b63ebba7e2d2f86f6d`.
This proves official-release asset identity and its release-tag association,
**not** a signed source attestation or reproducible build. The GitHub artifact
attestation endpoint returned HTTP 404. The actual installed build must not be
labelled `1932fe6`; that primary comparison-source pin is unchanged. Its embedded
ds4 revision also differs from the standalone ds4 comparison-source pin above.

Initially no running reference existed. The subsequently authorized
[controlled runtime receipt](adr066-reference-runtime-receipt.json) binds one
actual installed-release process to the freshly verified pack. It used a fresh
temporary `HOME` and `TMPDIR`, an environment allowlist, no outside plugins,
loopback only, context 1,048,576 and maximum concurrency 4. Before load, file
identities matched the fresh streaming receipt, the binary digest matched,
the port was free, no contending runtime/build existed and more than 360 GiB
was free/reclaimable. No operator profile was read or changed.

These five levers were **explicit process inputs**, not guessed defaults:
`MLX_SERVE_DSV41_CED=1`, `MLX_SERVE_DSV41_ATTN_F16=1`,
`MLX_SERVE_DSV41_HEAD8=1`, `MLX_SERVE_DSV41_FLASH_ATTN=1`,
`MLX_SERVE_DSV41_EXACT=0`. They define this selected comparison profile,
not an assertion about the owner's earlier unrecorded serving session.

| Setting | Actual captured evidence |
|---|---|
| CED | One request logged 413 encoder-only rows plus 128 replay rows; CED was exercised, not merely enabled in source. |
| Attention precision | Explicit process input selects F16 at loaded-model initialization in installed-release `deepseek_v41.zig:1984`; no dtype dump instrumented the individual attention kernels. |
| Output head | Actual load log: head requantized to 8-bit. Installed-release source specifies group 64. Lossless pack identity does not imply an unchanged runtime head. |
| Flash attention | Actual load log: flash and heads-region twin compiled; explicitly selected on. The log is not a per-kernel execution trace. |
| Exact speculative rows | Explicitly selected off; `/v1/models` reports `spec_exact=false`. Do not confuse this with the separately reported MTP acceptance policy `exact`. |
| Native DSpark | Load log: three stages; request log: `spec=dspark`, block 5, one stage round. `/props.settings.mtp`: loaded/on, adaptive, depth 6, exact acceptance, no context ceiling. |
| Alternative drafter / PLD | `/props`: drafter none, PLD enabled with length 5 / key 3. The exercised request used DSpark, not PLD. |
| KV / decode quantization | `/props`: KV off, attention mode auto, decode-attention quantization false. |
| Prefix cache | `/props`: RAM enabled, budget 2,147,483,648 bytes, disk tier zero. Logs: capacity 32; decode-end checkpoint at token 543. No warm-reuse claim. |
| Engram read cache | The request logged its Engram row wait without a “codes past the page cache” suffix; no independent row-cache-capacity or descriptor-state dump was exposed. |
| Chunk / scheduling | `/props`: chunk 8,192, prefill/decode share 0.25, maximum concurrency 4. The endpoint also reports `total_slots=1`; no four-agent qualification is inferred. |
| Sampling / context / TP | Exact request: temperature 0, seed 0, max_tokens 1, unary; context 1,048,576 from launch; no distributed launch. Top-p/top-k were omitted, and `/v1/models` reports generation defaults null: no independent resolved sampler-parameter dump was exposed. |

The single completion materialized CED and DSpark only; it is **not a quality,
performance, four-agent, vision, prefix-reuse or exact-recovery acceptance run**.
The response's incidental timing counters are retained as raw evidence and are
not a benchmark. `/v1/models` reports native `mtp_loaded=false` /
`mtp_available=false` while `/props` reports loaded/on and the actual request
uses DSpark. This observed reporting discrepancy is retained rather than
silently choosing one endpoint as universal truth.

The controlled process was terminated in `finally`, reaped, and its listener
was confirmed gone; both cleanup facts are in the receipt. Scratch profile
state was removed. Q1 owns the full host/resource receipt; this capture binds
the model identifier, machine model, memory preflight and loaded settings but
does not replace Q1. The installed-release association is proven separately;
signed/reproducible source-build attestation, individual attention/flash kernel
execution traces and the unexposed sampler/Engram internals remain unproven.
B6 must explicitly adopt the selected profile and freeze its quality envelope.

## Reproduction and receipt meaning

From the repository root (Python standard library only):

```sh
python3 -m unittest discover -s scripts -p test_adr066_reference_lock.py -v
python3 scripts/verify_adr066_reference_lock.py \
  --hub --sources --goldens --geometry --receipt /tmp/adr066-reference-metadata.json
```

This re-derives every recorded Hub member's size and Git/LFS identity, checks
exact resolved revisions and membership, checks source commits/root trees and
inspected type-table bytes, reproduces the five goldens and checks published
type-43 geometry. **`hub-metadata-only` is not local payload proof.**

To reproduce installed executable/release association without running it, set
`REFERENCE_BINARY` to the installed executable:

```sh
python3 scripts/verify_adr066_release_binary.py --binary "$REFERENCE_BINARY" \
  --receipt /tmp/adr066-installed-release.json
```

This hashes the small executable, checks the exact release tag and published
asset digest, then streams the archive without extracting it to disk. The
executable inside it must match the installed executable byte for byte.

Only in an integration-owner-reserved model/GPU window, with the same freshly
verified file identities and more than 360 GiB free/reclaimable:

```sh
python3 scripts/capture_adr066_reference_runtime.py \
  --binary "$REFERENCE_BINARY" --model "$MODEL_DIR" \
  --payload-receipt /tmp/adr066-lossless-payload.json --port 18091 \
  --receipt /tmp/adr066-reference-runtime.json \
  --raw-log /tmp/adr066-reference-runtime.log --one-completion --reserved-host
```

The helper checks contention, binds a free private port, uses fresh supported
HOME-based profile isolation and explicit environment, records `/props` and
`/v1/models`, makes at most one seeded one-token completion, and guarantees
process cleanup on success/failure. The raw log stays local; the checked-in
receipt uses logical artifact/profile labels instead of personal paths.

For a separately reserved disk-hash window, set `MODEL_DIR` to the retained
Lossless pack directory and run:

```sh
python3 scripts/verify_adr066_reference_lock.py \
  --pack lossless --local "$MODEL_DIR" --allow-large-payload \
  --receipt /tmp/adr066-lossless-payload.json
```

The streaming pass uses one worker and one reusable 8 MiB buffer, reads every
pack member including both Engram sources and tokenizer files, applies Darwin
`F_NOCACHE`, and records fresh SHA-256 plus size and observed file identities.
It never memory-maps, materializes or modifies shards. Missing members, wrong
sizes, same-size corruption, changed files and escaping symlinks fail closed.
Large hashing requires the explicit reservation flag. Receipts are emitted only
after all requested operations pass; existing receipt paths are never overwritten.
Extra local cache/download bookkeeping is not mistaken for a Hub member.

Payload hashes prove retained-byte identity, not model quality, conversion
value equivalence, runtime numerical modes or served performance. Official and
Unsloth full payloads have not been downloaded or hashed by this work.

## Source-bound baseline observations

`scripts/capture_adr066_reference_baseline.py` extends the one-token identity
capture with an explicitly planned cold/warm, one/four-client measurement
matrix. It binds the installed release's API/template/counter source blobs,
retains actual HTTP/SSE bytes and read timestamps, and measures first semantic
output rather than an empty role event. Server prefill/decode counters retain
their source-defined meanings; per-slot rates are not summed as throughput.

First fetch the small source lock and declare every budget, without loading a
model. Set `CONTEXT_CORPUS` to a reviewed printable-ASCII context file; its exact
contents and digest become part of the immutable plan:

```sh
python3 scripts/capture_adr066_reference_baseline.py sources \
  --output /tmp/adr066-installed-source
python3 scripts/capture_adr066_reference_baseline.py plan \
  --corpus "$CONTEXT_CORPUS" --output /tmp/adr066-baseline-plan.json \
  --output-tokens 256 --suffix-tokens 512 --repeats 5 --warmups 1 \
  --port 18091 --ready-timeout 600 --request-timeout 72060 \
  --stall-timeout 72000 --wire-bytes 134217728
```

These explicit budgets are not measured acceptance thresholds. The plan
declares 18 cells and 540 cold/warm generation requests, including near-1M
prompts with suffix and output headroom. Only the integration owner may run
that matrix in a reserved, uncontended model window:

```sh
python3 scripts/capture_adr066_reference_baseline.py run \
  --plan /tmp/adr066-baseline-plan.json --binary "$REFERENCE_BINARY" \
  --model "$MODEL_DIR" --payload-receipt /tmp/adr066-lossless-payload.json \
  --release-receipt docs/research/adr066-installed-release-receipt.json \
  --host-receipt docs/research/ADR-066-q1-m5ultra-results.json \
  --sources /tmp/adr066-installed-source \
  --output /tmp/adr066-baseline-observations --reserved-host
python3 scripts/capture_adr066_reference_baseline.py validate \
  --input /tmp/adr066-baseline-observations
```

The helper preserves the B2 launch policy and isolates its HOME/TMPDIR. It
verifies exact rendered prompt tokenization, cache counts, client identities
and cleanup without generation retries. Offline validation replays retained
wire bytes; it is not model-quality acceptance. The small ASCII adapter does
not claim omp/tool/vision task coverage, teacher-forced layer parity, complete
DSpark transaction/cost attribution, or a B6 threshold freeze.

Readiness retains loading HTTP 503 probes as failed HTTP evidence and polls
only the pinned loading-error envelopes within the declared readiness
deadline. Malformed or unexpected responses remain fatal; generation is
never retried.

### Independently scheduled context cells

`run-cell` uses the same immutable full plan but collects exactly one declared
cell, including every warm-up, repetition, client rank and cold/warm pair.
Only the integration owner may reserve and execute each real-model window.
For example, after creating a new `/tmp/adr066-baseline-units` directory:

```sh
python3 scripts/capture_adr066_reference_baseline.py run-cell \
  --plan /tmp/adr066-baseline-plan.json --cell 8K-1-automatic \
  --binary "$REFERENCE_BINARY" --model "$MODEL_DIR" \
  --payload-receipt /tmp/adr066-lossless-payload.json \
  --release-receipt docs/research/adr066-installed-release-receipt.json \
  --host-receipt docs/research/ADR-066-q1-m5ultra-results.json \
  --sources /tmp/adr066-installed-source \
  --output /tmp/adr066-baseline-units/8K-1-automatic --reserved-host
python3 scripts/capture_adr066_reference_baseline.py validate \
  --input /tmp/adr066-baseline-units/8K-1-automatic
```

Keep failed attempts and use new output paths; do not replace them with a
passing retry. After collecting all 18 declared cells, supply their exact
unit paths to the offline aggregator. This example derives only the fixed
path list from the plan; it does not scan attempts or select successful runs:

```sh
set --
for cell in $(jq -r '.cells[].id' /tmp/adr066-baseline-plan.json); do
  set -- "$@" --unit "/tmp/adr066-baseline-units/$cell"
done
python3 scripts/capture_adr066_reference_baseline.py aggregate \
  --plan /tmp/adr066-baseline-plan.json "$@" \
  --output /tmp/adr066-baseline-aggregate
python3 scripts/capture_adr066_reference_baseline.py validate-aggregate \
  --input /tmp/adr066-baseline-aggregate
```

Aggregation requires all 18 unique cells and replays their original wire,
complete row identities and common source/profile/host/input bindings.
Missing, duplicate, extra, failed or inconsistent units cannot establish a
complete matrix. The production CLI rejects explicitly simulated evidence.
Independent scheduling records 18 fresh runtime starts rather than the
monolithic plan's three model loads. Different windows do not establish
matched clocks, same-window A/A noise or performance equivalence. Existing
non-matrix evidence gaps and the B6 threshold/acceptance boundary remain.

## Actual-client task observations

`scripts/capture_adr066_reference_tasks.py` collects a separate task surface:
the pinned official omp client bootstraps an isolated session, then performs
six explicit resumed coding turns using real read/write/bash tools. Each
client owns its fixture crate, session, configuration and isolation sentinel.
The one-client and four-client cohorts are distinct observations, not a
replacement for the context matrix above.

Only the integration owner supplies a reserved, already-ready reference
endpoint. Its authorization receipt uses schema
`hf2q.adr066-reference-endpoint.v1` and binds the owner/reservation/expiry,
PID lifetime, listener, model, executable, B2 levers, source lock, payload,
release and Q1 host receipts. The collector neither starts nor adopts that
runtime and never signals it; the owner must unload it afterward. Do not run
hf2q and the full reference model concurrently.

Point `ADR066_OMP_BINARY` at the separately verified official client artifact,
not an arbitrary installed wrapper. With the owner's endpoint receipt at
`/tmp/adr066-task-endpoint.json`, declare the observation bounds first:

```sh
python3 scripts/capture_adr066_reference_tasks.py plan \
  --output /tmp/adr066-task-plan.json \
  --model DeepSeek-V4.1-Flash-1017-MLX-Serve-Lossless \
  --clients 1 --thinking off --arm automatic \
  --request-timeout-s 120 --client-timeout-s 180 \
  --max-response-bytes 8388608 --output-tokens 2048
python3 scripts/capture_adr066_reference_tasks.py preflight \
  --plan /tmp/adr066-task-plan.json \
  --endpoint-receipt /tmp/adr066-task-endpoint.json \
  --output /tmp/adr066-task-endpoint-check --reserved-host
python3 scripts/capture_adr066_reference_tasks.py run \
  --plan /tmp/adr066-task-plan.json \
  --endpoint-receipt /tmp/adr066-task-endpoint.json \
  --output /tmp/adr066-task-observations --reserved-host \
  --omp-binary "$ADR066_OMP_BINARY"
python3 scripts/capture_adr066_reference_tasks.py validate \
  --input /tmp/adr066-task-observations
```

Outputs must be new paths. Request bounds are safety limits, not frozen
quality, latency or noise thresholds. Original wire, failed attempts,
tool effects, fixture verification and cleanup remain evidence; a collected
manifest is not a successful validation. Public retry/recovery settings are
disabled, but internal SDK retries without a public disable switch are
observed and unexpected attempts are refused.

Requested thinking/effort and observed non-whitespace reasoning presence and
character counts are recorded separately. Individual replies may omit a
reasoning trace. Each thinking-enabled client session must nevertheless show
at least one non-whitespace SSE reasoning observation; evidence is not pooled
across clients. Optional traces do not bypass request controls, semantic
checks or typed channel validation, and do not establish hidden reasoning
execution for every response.

Unary replays and structured/image requests are explicitly separate direct
API observations, not claims about omp's schema or image UI. Functional tests
may script only the external service; their actual client/tools/confinement
checks do not establish reference-model quality or performance. This adapter
does not close the numerical, token-prefix, noise or DSpark evidence gaps,
freeze B6 thresholds, or complete B6/E6.
