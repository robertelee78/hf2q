# hf2q

[![CI](https://github.com/robertelee78/hf2q/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robertelee78/hf2q/actions/workflows/ci.yml)
[![License: Apache-2.0 OR MIT](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](#license)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](https://www.rust-lang.org)
[![Platform: Apple Silicon](https://img.shields.io/badge/platform-Apple%20Silicon-lightgrey.svg)](#install)
[![Backend: mlx-native](https://img.shields.io/badge/backend-mlx--native-purple.svg)](https://crates.io/crates/mlx-native)

Pure-Rust CLI for converting HuggingFace models to hardware-optimized
formats — and serving them through an OpenAI-compatible HTTP API on
Apple Silicon. **No C++ at build, test, or runtime** (ADR-008
sovereignty rule); the inference path runs entirely on `mlx-native`
Metal kernels we own end-to-end.

> **Serving reliability is part of correctness.** The canonical SlotAware
> launchers for native Qwen, Gemma, and DeepSeek give each agent an independent
> full logical context while sharing model weights. Qwen SlotAware prefill advances in bounded GPU
> transactions so active streams can decode and cancellation can be observed
> between chunks. A fatal Metal command-buffer/watchdog/ignored-submission
> error, or an independently observed transaction deadline that never
> returns, fails the affected Qwen, Gemma, or DeepSeek worker closed;
> the process must be recreated rather than submitting more work to a poisoned
> queue. See [Full-context agentic serving](#full-context-agentic-serving),
> [the shipping contract](docs/shipping-contract.md), and the family ADRs for
> the exact supported surface and current evidence.

| | |
|---|---|
| **License** | Apache-2.0 OR MIT (dual); third-party attribution in [`NOTICE`](NOTICE) |
| **Rust** | 1.89+ |
| **Inference backend** | Exact [`mlx-native`](https://crates.io/crates/mlx-native) registry pin in `Cargo.toml` (Apple Metal) — ADR-008 |
| **Output formats** | GGUF; full-model MLX-affine safetensors output is planned under [ADR-046](docs/adr/ADR-046-evidence-driven-apple-auto-quant.md). |
| **Status** | This checkout describes the hf2q 0.1.39 release candidate and resolves a published, checksum-pinned registry `mlx-native` dependency. Public availability requires the `v0.1.39` tag, signed GitHub artifact, crates.io bytes, and hf2q.us stable record to match. The signed standalone executable must pass real inference before those same bytes are published. Support is family- and scheduler-specific; see `docs/shipping-contract.md`. |

```bash
curl -fsSL https://hf2q.us/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
hf2q setup
hf2q doctor

# Follow the getting-started guide to download and convert official Qwen3.8,
# enable GLP/GCD/PhantomKV, and connect omp with four parallel workers:
# https://hf2q.us/docs/getting-started/
```

---

## What it does

`hf2q` is two tools fused into one binary:

1. **A conversion pipeline.** Read HuggingFace `config.json` +
   `*.safetensors`, normalize tensor names per architecture, run
   quantization (legacy block `Q4_0` / `Q8_0`, K-quants
   `Q{2..6}_K_{S,M,L}`, imatrix-weighted K-quants including
   `imatrix-adaptive`, or mixed-bit `dynamic-quant-*`) and emit GGUF
   or mlx-lm safetensors.
   No `llama.cpp` (the pinned upstream GGUF engine, referred to
   throughout as "the peer" — see [`NOTICE`](NOTICE)) or `candle`
   is involved at build, test or runtime
   (ADR-008 — "candle divorce"; sovereignty rule in
   `docs/arch-onboarding.md`).

2. **An inference + serving engine.** Load a GGUF, run prefill +
   speculative-or-vanilla decode on the GPU via `mlx-native`, expose
   it through an OpenAI-style `/v1/chat/completions`, `/v1/embeddings`
   and `/v1/models` HTTP API. Supports tools / function-calling,
   streaming SSE, source-matched paired vision on qualified Gemma and Qwen
   paths, grammar-constrained sampling, and a persistent block-prefix KV
   cache.

Native generation and chat serving support **Gemma 4 (dense + MoE)**,
**Qwen 3.5 / 3.6 (`qwen35` / `qwen35moe`)**, **Qwen 3.8-27B through the
`qwen35` graph**, **Qwen4-35B-A3B**, and **DeepSeek-V4-Flash-0731**. The audited
**DeepSeek-V4.1-Flash-1214 lossless** profile supports native chat serving,
including checkpoint-bound GLP; standalone generation remains unsupported.
**BERT / Nomic-BERT** are embedding-only. Conversion additionally supports legacy `qwen3moe`, dense
Qwen3-VL, Llama 3, and MiniMax M2.7 artifacts.
Standalone Qwen3-VL generation and serving fail closed before model load
pending ADR-041; it must not be confused with the qualified Qwen3.8
text/projector pair. The
operation-specific source of truth is
[`docs/shipping-contract.md`](docs/shipping-contract.md).

## Install

Apple Silicon is currently the only supported target — the inference path is
Metal-only. The primary installation path is the signed and notarized
standalone release:

```bash
curl -fsSL https://hf2q.us/install.sh | sh
hf2q setup --accept-defaults
hf2q doctor
```

Cargo and exact-source builds remain available alternatives:

```bash
cargo install hf2q --locked
hf2q setup
```

For a source-development checkout:

```bash
git clone git@github.com:robertelee78/hf2q.git
cd hf2q
cargo build --release --locked
./target/release/hf2q --help
./target/release/hf2q setup
```

The build records the commit it was made from, because conversion receipts name
it: the checked-out commit, or the one a published package or release carries.
For a source tree without git, set `GIT_COMMIT_SHA` to the full commit id.

The source tree now contains the reviewed standalone installer, updater,
rollback, data-preserving uninstaller, and protected signed-byte release rail.
The rail builds a locked packed-source candidate, signs and notarizes its exact
bytes, and publishes only that verified candidate through a complete draft
release. Model/cache/performance qualification is separate and remains owned by
the relevant model and serving decisions. v0.1.7 passed the credentialed Apple
candidate, exact public binary, stable-record, clean install, setup, update
already-current, and data-preserving uninstall gates. The branded installer at
`https://hf2q.us/install.sh` is a static bootstrap that reads the stable release
record and runs the exact immutable versioned GitHub release installer.
`hf2q update` follows the installation owner: standalone installations use
the signed release channel, Cargo installations delegate to Cargo, and source
checkouts receive exact update instructions without automatic repository
mutation.

`hf2q setup` inventories the selected Apple-Silicon host and records defaults
that the existing `convert` and `serve` commands consume. It downloads,
converts, loads, and serves nothing. Complete automation is non-interactive:

```bash
hf2q setup --accept-defaults
```

The canonical Qwen3.8 guide profile records Q4_K_M conversion, localhost port
8081, and inflight-batched serving with four active slots, the same scheduler and slot
count a plain `hf2q serve` uses with no config. Interactive setup can
change those choices, except the scheduler, which only `--serve-scheduler` sets. Explicit command
flags still win. The active-slot count accepts 1-8 on every family (default
4); a value above 8 is rejected because raising the bound requires a
hands-on qualification at the new width. Use the global
`--state-root /absolute/path` option for a custom config root and pass the same
option to later convert or serve commands. See [`docs/setup.md`](docs/setup.md)
for the exact prompts, schema, precedence, filesystem, and failure contract.

The exact `mlx-native` declaration in `Cargo.toml` resolves from `crates.io`.
For local mlx-native development place a path
override in a gitignored `.cargo/config.toml` (template at
`Cargo.toml:217+`) — out-of-the-box `cargo build` does NOT path-pin
to a sibling checkout.

`cargo build` requires:

- macOS with Metal Performance Shaders (M1 or newer).
- A working Rust toolchain at the version pinned in `Cargo.toml`
  (`rust-version = "1.89.0"`).
- Per-arch disk floor for convert (`src/arch/entries/`): **100 GB** for
  Qwen 3.5 dense, **150 GB** for Qwen 3.5 MoE. Smoke preflight refuses
  to start below `disk_floor_gb + 10`.

For the complete first-run path, use
**[Getting started: hf2q + omp](docs/getting-started.md)**.
It installs hf2q, serves Qwen3.8 with four inference slots, checks a real
conversation, and connects omp through an isolated local-model profile.

`hf2q doctor` enumerates the runtime checks (hardware detection, disk
space, optional RuVector backend); run it after `cargo install` if
anything misbehaves.

Tab completion is automatic for standalone and Cargo installations. The
standalone installer activates it against the stable installed binary; a Cargo
install activates it on the first accepted normal `hf2q` command. Help,
version, and parse-error exits remain non-mutating. hf2q keeps dynamic,
public-command-only adapters current for Bash, Zsh, and Fish, so newly added
commands and quant/architecture values appear without regenerating snapshots.
For every user-facing local GGUF argument, an empty or bare value prefers
`${XDG_DATA_HOME:-$HOME/.local/share}/hf2q/models`. That includes decoder models
for `chat`, `generate`, `serve`, `info`, and `parity`, plus projectors for
`generate`, `serve`, and `info`; typing an explicit relative, home-relative, or
absolute path keeps normal filesystem completion.
Open a new shell after the first activation when hf2q reports that setup was
updated.

Source/debug and unmanaged binaries never modify normal shell state. Set
`HF2Q_NO_COMPLETION_INSTALL=1` to opt out for a distro-managed or read-only
home. The explicit
`hf2q completions --shell <bash|elvish|fish|powershell|zsh>` surface remains
available for package maintainers and custom shell setups; that output is a
static snapshot. See [Shell completion](docs/shell-completion.md) for exact
paths, lifecycle cleanup, overrides, and troubleshooting.

## CLI subcommands

| Command | What it does |
|---|---|
| `hf2q setup` | Learn the Apple-Silicon host and record defaults consumed by `convert` and `serve`. |
| `hf2q update` | Check or update through the detected standalone or Cargo channel; source checkouts receive non-mutating instructions. Standalone `--rollback` restores one retained version. |
| `hf2q uninstall` | Preview or remove channel-owned release files while preserving configuration, caches, and models unless explicit purge flags are confirmed. |
| `hf2q convert` | HuggingFace safetensors → GGUF; `repo[:quant]` derives hardware defaults and a managed output. |
| `hf2q gguf-patch` | Rewrite a GGUF's metadata in place (e.g. inject a chat template). |
| `hf2q info` | Preview static GGUF serving support and the resolved context/memory plan without loading tensor data or Metal. |
| `hf2q glp-inspect PATH [--json] [--model MODEL]` | Inspect a GLP v1–v4 file and say whether hf2q can run it on a model, with every reason when it cannot. |
| `hf2q glp-inspect --published --model MODEL` | List the GLP files on Hugging Face for a model and whether hf2q can run each. |
| `hf2q generate` | Single-shot text generation from a GGUF on the local GPU. |
| `hf2q chat` | Minimal diagnostic terminal chat; a model operand prepares and starts its owned local server. |
| `hf2q serve` | Local-first `repo[:quant]` preparation plus an OpenAI-compatible HTTP API. |
| `hf2q parity` | ADR-009 parity validation against locked reference outputs. |
| `hf2q smoke` | ADR-012 end-gate smoke test for a registered architecture. |
| `hf2q cache` | Manage `~/.cache/hf2q/` (list / size / clear). |
| `hf2q doctor` | Diagnose hardware, cache, RuVector, disk. |
| `hf2q completions` | Generate shell completions. |

Run `hf2q <command> --help` for the full flag surface.

`glp-inspect` reports the vector's operation, hook, covered layers, strengths,
stream and clamp policy, probes, biases, payload digests, provenance and warnings.
With `--model` pointing to a local GGUF, it also says which checkpoint the
weights match and whether hf2q can run the file on it, listing every missing
feature at once. No model is loaded. Flash-1214 runs v3/v4 `project` files at
`hc_fold_pre_engram`, for the mean of the four streams or all four at once; the
other families run one direction per layer.

An undeclared project dose stays `alpha_default: null` (`not declared` in
human output); it is not silently replaced by 1.0. Legacy additive multipliers
still default to 1.0, and an explicit zero remains zero. Missing, unreadable
or invalid `--model` metadata is a command error.

Inspection follows the pinned specification's Apply parameters and Reader
conformance items 12–13: orientation margins have no extra version gate, and
layer-scale entries outside sparse coverage are preserved rather than rejected
(the existing-layer requirement applies to biases). This does not widen runtime
admission.

`policy_sha256` hashes compact UTF-8 JSON with recursively sorted object keys.
Start with the inspection report, omit `file_sha256`, `policy_sha256`,
`provenance`, `warnings`, `warning_codes`,
`declared_content_sha256` and `content_digest_verified`, and remove each
direction/probe's diagnostic `norm`. Replace every semantic float (`alpha_default`,
direction/layer scales, biases and orientation margins) with its eight lowercase
hex F32 bits; an unknown dose remains null. Row SHA-256 values identify exact
little-endian tensor bytes. This excludes platform-dependent F64 diagnostics
and float-printing differences; the independent Python consumer reproduces and
checks the policy digest.

Interactive human commands show the exact hf2q.us rabbit mark once on stderr.
The bare `hf2q` command is the branded interactive overview; explicit
`--help` and `--version` requests remain protocol-clean.
cmux, Ghostty, Kitty, and other positively detected Kitty-capable terminals
receive the native PNG raster; iTerm2-compatible terminals receive their native
inline image; Alacritty and Apple's Terminal receive an ANSI truecolor pixel
raster compiled from the same exact packaged SVG. hf2q never substitutes a
hand-drawn rabbit or rerasterizes it during command startup. Use global
`--terminal-graphics auto|kitty|iterm2|ansi|off` to override rendering; `off`
suppresses the complete logo and wordmark banner.
Explicit help/version, completions, pipes, CI, `serve --quiet`, hidden helpers, and
`--log-format json` stay protocol-clean.

### Inspect and plan a serve

Preview the exact local artifacts and planning controls before committing RAM
to a model load:

```bash
hf2q info \
  --model deepseek.gguf \
  --ctx 262144 \
  --scheduler inflight-batched \
  --max-slots 4 \
  --kv-cache-budget 8GiB \
  --kv-persist /var/cache/hf2q/kv \
  --kv-persist-budget 32GiB
```

`info` reports the detected family, quantization, GGUF maximum and effective
context, scheduler, concurrent-slot cap, estimated KV residency, tokenizer and
tensor-directory validation, a model-file-plus-full-slot-KV planning estimate,
vision capability, and either `Serve support: ready` or the exact static
rejection reason. It names the projector next to the model that
`serve` would use; add `--mmproj path.gguf` to check another one. The command
does not load the model's tensor payloads, initialize Metal, or claim a successful runtime warmup; scratch and
allocator overhead remain outside the static estimate.

For **Qwen4-35B-A3B**, use any GGUF of the model, from any publisher, single or
split:

```sh
hf2q serve --model Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
```

`info`, `serve` and `generate` recognize the model from the file. hf2q picks
the longest context and the most conversations (up to four) that fit in memory
now; `--ctx` and `--max-slots` fix them. The n-gram table stays on the SSD.
It can be a file of its own: hf2q looks for it in the same repository, or beside
a local model and in a folder `ngram`, `ple` or `engram` there.
A projector (`mmproj`) next to the model, or at the root of its Hugging Face
snapshot, turns images and video on; `--mmproj` chooses one. When memory is
short, hf2q first shortens the context to 64K tokens and then starts without
images, says how much memory they need, and refuses requests that hold one; with
`--mmproj` it does not start without them. The model's draft
(MTP) block makes answers faster when it is in the model or in a file next to
it; without one, or when a separate one would leave less than 64K tokens of
context, hf2q says so at startup and runs plainly. With `--kv-cache-budget`,
both stay down to 8K. Qwen4 runs alone:
the same server cannot hold a second model or an embedding model yet, and
`--kv-graft` does not work with it. `--glp` and `hf2q chat` do.

In our tests a Qwen4 answer did not depend on what other agents did at the same
time. It can differ with what hf2q remembers of the prompt: after a restart
without `--kv-persist`, when a conversation no longer fits in memory, when
another conversation has read the same beginning, or when the last answer was
changed or left out. The rounding depends on how the rows are read.

Send images (PNG, JPEG, WebP, GIF) as `image_url` and videos as `video_url` parts, in user
messages or tool results, with a `data:<type>;base64,` URL. hf2q reads every
video that macOS can play, such as MP4 and QuickTime with H.264 or HEVC, and
looks at two frames a second.

Every request continues from the longest beginning it shares with an earlier
one, whoever sent it: no session header or client id is needed. Conversations
that no longer fit in the running slots stay in memory within
`--slot-spill-budget`. Add `--kv-persist PATH` to continue after a restart too;
hf2q then uses at most 64 GiB of disk, and never more than half of the free
space plus what the directory already holds; `--kv-persist-budget SIZE` sets
your own limit. The start line shows it. Older conversations go first; one
that alone exceeds the limit cannot be fully continued after a restart. The limit
counts per model family, so two families in one directory can each reach it.
Gemma 4 saves nothing yet with the default scheduler.
Qwen 3.5, 3.6 and 3.8 save a conversation once it has been quiet for 2 seconds,
about every ten minutes when it never is, and at a normal stop. If hf2q is
killed, what came after the last save is read again; after going back to an
earlier message, the whole conversation is, until the next save. A stop waits up
to 30 seconds for the disk and says when that was not enough. Another fine-tune,
GLP file or dose starts cold.
The directory holds your conversations unencrypted.

To convert Qwen4 weights yourself, give `hf2q convert` a repository name or a
local directory, and a new output name:

```sh
hf2q convert Qwen/Qwen4-35B-A3B --quant q4_k_m --output Qwen4-35B-A3B-Q4_K_M.hf2q.json
```

Fine-tunes and re-uploads convert too, whatever their name and however their
weights are split into files. hf2q checks the config and every tensor's name,
shape and type, and names what is damaged, missing or not Qwen4. A source without
the draft block or the vision tower converts without it.

| `--quant` | Size | Experts | N-gram table | Other matrices |
|---|---:|---|---|---|
| `bf16` | 113.7 GB | BF16 | BF16 | BF16 |
| `q8_0` | 61.2 GB | Q8_0 | Q8_0 | Q8_0 |
| `q4_k_m` | 40.1 GB | Q5_K, down matrices Q6_K | IQ4_NL | Q8_0 |

`bf16` keeps every matrix value of the source. In all three, a few
tiny norm values are rounded, nine in the official source, because the layout
that other engines read cannot hold them exactly; `convert` names their tensors.
The residual mixers, the sparse-attention index, the DeltaNet alpha and beta
projections and the table's filter stay BF16, and norms and expert routers stay
F32. The size includes a 0.9 GB projector; `--text-only` leaves it out. No
calibration file is used.

For a header check of a Qwen4 source without converting it,
use `hf2q convert "$SOURCE" --experimental-catalog qwen4exp`
on the local HF directory, or `hf2q info --model "$PATH" --experimental-catalog qwen4exp`
on that directory. For a GGUF, use plain `hf2q info`.
These commands check structure only: no download,
weight conversion, output artifact, payload verification or serving admission.
For Inkling 2 Mini, set `HF2Q_UNSAFE_EXPERIMENTS=1` and use
`--experimental-catalog inkling2_loop` with the local HF directory. `info` also accepts its metadata-only catalog GGUF.

Inkling 2 Mini converts the same way, to one ordinary GGUF:

```bash
export HF2Q_UNSAFE_EXPERIMENTS=1
hf2q convert thinkingmachines/Inkling-2-Mini --quant q4_k_m -o inkling.gguf
hf2q generate --model inkling.gguf --prompt "What is 2+2?" --no-thinking
MODEL=inkling.gguf PORT=8080 scripts/serve_inkling_opencode.sh
```

A local copy of the source works too: `hf2q convert "$SOURCE" --quant q4_k_m -o inkling.gguf`.
Its weights may be split into any number of files.
The official source already stores the experts of layers 0-19 in 4 bits (NVFP4)
and those of layers 20-23 in 8 bits.

| `--quant` | Size | Experts, layers 0-19 | Experts, layers 20-23 | Other large matrices |
|---|---:|---|---|---|
| `q8_0` | 27.8 GB | Q8_0 | Q8_0 | Q8_0 |
| `nvfp4` | 17.6 GB | kept as they are | Q8_0 | Q8_0 |
| `q4_k_m` | 15.7 GB | kept as they are | Q4_K, down matrices Q8_0 | Q4_K, output matrix Q8_0 |

What each loses against the source weights, measured with llama.cpp on 16
passages of 2,048 tokens of code and documentation:

| `--quant` | Mean KL divergence | Same most likely token | Perplexity (source: 2.3563) |
|---|---:|---:|---:|
| `q8_0` | 0.0042 | 98.11% | 2.3547 |
| `nvfp4` | 0.0042 | 98.14% | 2.3589 |
| `q4_k_m` | 0.0127 | 96.51% | 2.3698 |

`q4_k_m` is the smallest. For less loss in this test take `nvfp4`: `q8_0` is
10 GB larger and nearly identical in it, because most experts have only 4 bits in
the source. The sizes are for the files; serving also needs memory for the
conversations. `hf2q convert` makes these three types of Inkling for now; files
that others publish in other types load as well.

`hf2q convert` says which tensors it kept. The vision projector goes to
`NAME-mmproj.gguf` beside the model, with every source value kept, and is found
there automatically; `--text-only` leaves it out. The source's own drafter
(`mtp.safetensors`) goes to `dspark-NAME.gguf`. Serving also accepts
compatible public GGUFs and same-shape fine-tunes, regardless of filename or
publisher. A compatible projector beside the model is discovered automatically;
an unusable automatic projector leaves text serving available with one line.
An explicitly requested unusable projector fails with the reason. With a
projector, users and tools can send PNG, JPEG, WebP and GIF pictures (the first
frame) as `image_url` data URLs, as many as the context holds. A very large
picture is scaled down, a phone photo is turned upright as the file says, and a
damaged file is refused with the reason. With thinking turned off, Inkling still
writes a short thought before it answers, because without it the model often
ignores a tool request; `"thinking_token_budget": 0` turns that off too. A
tensor-compatible bundled drafter beside the model is discovered automatically.
After the first streamed text, it proposes up to seven tokens for one
conversation that writes, and up to three for each of two to four. While a
short prompt waits or is being read, it makes no new guesses, but keeps each
conversation's draft history current. On the M5 Ultra with the public NVFP4 model and four
1,048,576-token slots, drafting added about 17 GB of process memory; keeping
histories current added about 1.9% to four-writer step time.
In automatic mode, a missing or unusable drafter leaves text serving available
with one reason line, naming a damaged `dspark-` companion when present.
`HF2Q_DFLASH2=1` requires a usable drafter and fails startup with the reason
when it is missing, incompatible or does not fit; `HF2Q_DFLASH2=off` disables drafting.

Without context settings, ordinary `serve --model FILE` selects the largest
context that fits live host/Metal memory. It preserves the default four slots
when each can retain at least 131072 tokens, reducing implicit slots before
going below that context. Automatic context choices round down to 1024-token
boundaries; the server reports its choice and how to raise it. Explicit
`--ctx` and `--max-slots` are never silently reduced; a saved slot count is
a preference that may be lowered to preserve context. Up to eight slots are
supported when they fit. The launcher uses the same fitting policy unless
`CTX`, `SCHEDULER` or `MAX_SLOTS` explicitly overrides it. System-wide swap
growth produces at most one warning per loaded cohort, not a request refusal.

Follow-up requests reuse matching native token prefixes without a client-specific
session header. Changed messages, images or inference/GLP policy cannot reuse
incompatible state. `--kv-persist PATH` also enables native restart recovery.
hf2q creates and reuses its private cache key automatically; keep its state
directory for restarts. If persistence is unavailable, serving continues with
in-memory reuse and a warning. `--kv-persist-budget` sets the disk limit; `0`
means no limit.
Cache writes are best effort: a crash can cost the last turn's reuse and
require that turn to be read again; conversation history is not lost.

Streaming tool calls announce each call's ID and name as soon as its header is
known. Validated arguments follow when that call closes, without waiting for
other parallel calls. If the token limit interrupts a call, SSE can show its
header without arguments; unary output carries an empty arguments string.
The response ends with `finish_reason: "length"`; do not execute that
incomplete call.

This path remains experimental, not release-qualified. Public-file intermediate
numerical differences remain under qualification even where decoded rows and
final predictions agree.

`--ctx` is a logical token cap for **each** conversation slot. It is never
divided by `--max-slots`. `--max-slots` defaults to 4 under `inflight-batched`
and accepts 1-8 on supported generic serving families; experimental families
have narrower slot limits. `--kv-cache-budget` is different: it is one shared
physical-residency ceiling used for admission as active slots retain KV state.
Thus `--ctx 262144 --max-slots 4` advertises 262,144 tokens to every slot, while
`--kv-cache-budget 8GiB` limits their aggregate physical growth.
`--kv-persist-budget 32GiB` is a third, independent limit: it caps disk data
written when `serve --kv-persist PATH` is enabled. It does not change context
or active-slot memory.

The precedence is CLI, `[serve]` in `$HOME/.hf2q/config.toml`, then the model or
built-in default. When both `--ctx` and `[serve] ctx` are absent, hf2q uses the
maximum declared by that model's GGUF, except the experimental Inkling
memory-selected default described above. A requested context above the declared
maximum fails before tensor loading; it is never silently clamped. Setup leaves
`ctx` absent unless the operator intentionally edits in a global cap.

### Quantization variants

The `hf2q convert` pipeline accepts two families of `--quant <name>`
values, parsed via
[`QuantSelector::from_name`](src/convert/quant_selector.rs):

| Family | Variants | Notes |
|---|---|---|
| Standard GGUF ftypes | `f32`, `f16`, `bf16`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `q2_k`, `q3_k_{s,m,l}`, `q4_k_{s,m}`, `q5_k_{s,m}`, `q6_k`, `iq4_nl` | Byte-identical to stock `llama-quantize` output for the same ftype. |
| APEX algorithmic tiers (MoE arches only) | `apex-quality`, `apex-i-quality`, `apex-balanced`, `apex-i-balanced`, `apex-compact`, `apex-i-compact`, `apex-mini` | Per-tier overlay derived from `mudler/apex-quant`. Auto-detects against the per-model fingerprint manifest at [`data/apex-references/manifest.json`](data/apex-references/manifest.json) (ADR-033 §9). I-tier variants require imatrix data via `--imatrix <file>` or `--imatrix-corpus <name>` (Pi shipped 2026-05-19 — see [I-tier APEX](#i-tier-apex-imatrix-aware-quantization) below). |

Reserved names surface as typed errors with actionable hints:
`--quant dwq` → "reserved for the future DWQ-train pipeline";
`--quant apex` (unqualified) → suggests `apex-balanced` etc.;
`--quant tq1_0`/`tq2_0` → "recognized ftype but out of v1 scope".

DeepSeek-V4.1 conversion accepts any complete source with the Flash-1214
architecture: official, re-uploaded, re-sharded or fine-tuned. It checks the
configuration, the tokenizer and every tensor's name, shape and type, and names
what is wrong. Only the `mtp.*` tensors are optional: without usable ones the
result has no DSpark drafter, replies are slower, and one line says so. File
hashes only decide whether the source is called official and whether the native
imatrix may be used.

| Profiles | Source experts |
|---|---|
| `deepseek41-mxfp4-lossless`, `deepseek41-mxfp4`, `deepseek41-iq3`, `deepseek41-iq2`, `mxfp4_moe`, `mxfp4_moe-engram-*` | Packed MXFP4 only |
| Standard types such as `q4_k_m` | Packed MXFP4, BF16, F16 or F32; experimental, not yet proven on a complete model |

Every V4.1 profile except `deepseek41-mxfp4-lossless` requires
`HF2Q_UNSAFE_EXPERIMENTS=1`.
`--quant mxfp4_moe-engram-{q8_0,q6_k,q5_k,mxfp8}` explicitly selects
Engram storage while preserving original MXFP4 routed experts; bare
`mxfp4_moe` keeps Q8_0 Engram. These are not whole-model lossless profiles.
Use `--quant deepseek41-mxfp4-lossless` to preserve original packed MXFP4
experts, original MXFP8 Engram and decoded BF16/F32 values elsewhere.
Missing packed experts or scaled FP8 tables fail conversion. This selects
artifact storage only, not a runtime head conversion or serving mode.
Metadata and conversion receipts name the selected encoding/profile.
MXFP8 Engram preserves the original E4M3 codes and per-32 E8M0 scales in
the Unsloth fork's 33-byte type-43 blocks, marked
`deepseek41.engram.encoding = "mxfp8_e4m3_e8m0_32"`.
hf2q's native reader and the Unsloth fork understand this layout; the
upstream peer instead interprets type 43 as unscaled F8_E4M3 and silently
misreads it. Do not load these artifacts with the upstream peer.

Experimental `deepseek41-iq3` and `deepseek41-iq2` require an explicit
`--imatrix <path>`. Use the [audited native Flash-1214 calibration](docs/research/ADR-066-c7b-1214-results.json)
with the official 1214 weights; it is refused for any other weights. No other imatrix is
accepted for V4.1, including Unsloth's, whose layout does not fit this model.
Both profiles use Q8_0 for other matrices and F32 for controls. The
hyper-connection and router matrices keep the source precision.
Conversion alone does not qualify a profile for serving.

| `--quant` | Routed gate/up | Routed down | Engram |
|---|---|---|---|
| `deepseek41-iq3` | IQ3_XXS | IQ3_S | Q6_K |
| `deepseek41-iq2` | IQ2_XXS | IQ2_S | Q5_K |

V4.1 text/default conversion writes a `.hf2q.json` descriptor selecting a
complete immutable split generation, including its real paired projector.
Use `--text-only` for intentional vision omission; `--mmproj` still writes
a standalone GGUF. Inspect the descriptor with `hf2q info --model`; this
does not enable V4.1 serving. See [split outputs and atomic publication](docs/split-gguf-publication.md)
for relocation, upload, identity and recovery rules.

## Quick start: convert + serve a model

For a repository that already publishes a supported GGUF, conversion is not
required. These commands share one local-first resolver:

```bash
# Show receipt-backed, managed, cached, and loose local GGUF options.
hf2q serve list                    # `hf2q chat list` is identical

# Exact quant: reuse an hf2q-bound artifact or compatible local structural
# match, or download that exact hosted quant into the standard Hugging Face
# cache and publish a managed XDG symlink after complete authentication.
hf2q serve owner/repository:Q4_K_M

# No quant: use the most recently used compatible local artifact, otherwise
# the newest compatible local artifact. Only with no local candidate, choose
# the setup/live hardware recommendation and nearest lower hosted tier. When
# none exists, use the nearest higher hosted tier that already passed runtime
# resource admission. Native source conversion is the final fallback when no
# admitted hosted GGUF exists.
hf2q serve owner/repository

# Chat uses the same preparation path and owns the server it starts.
hf2q chat owner/repository:Q4_K_M
```

Inventory rows are runnable text-model choices. Projector-only GGUFs are
reported through the selected text row's `MMPROJ` column, not repeated as
standalone models.

Large model libraries may be linked into the managed model directory one
model directory at a time. hf2q resolves a direct child directory link to a
bounded canonical scan root, but never trusts its filenames: reuse still
requires a unique quant/byte-length catalog match plus bounded GGUF metadata,
tensor-directory, tokenizer, and runtime-support admission (or an existing
hf2q receipt/binding). The large tensor payload is not hashed before serving.
A symlink is also accepted when it is the final regular-file leaf, which
supports individually linked GGUF and `mmproj` files. hf2q retains the target
descriptor and revalidates both link and target identities before activation;
it never traverses a symlink as a nested directory. An hf2q conversion receipt
beside that exact target supplies repository identity even when the source
repository has no hosted GGUF; authority files themselves are never followed
through symlinks.

Owned chat reports what first use is actually doing: local-store discovery,
the exact local candidate and bounded GGUF inspection, immutable Hub
metadata, hosted download selection, native conversion fallback, text
load/warmup, projector load/warmup, and finally an authenticated ready
endpoint. A compatible local structural hit explicitly says
`no model download or full-file hash needed`.
Spinners are used for work without real byte counters. Payloads show
completed/total bytes, percentage, measured transfer rate, and ETA. GGUF files
arrive over plain HTTPS ranges, and an interrupted download continues from the
bytes on disk. Source weights for a conversion use Xet. Non-TTY
output carries the same facts as bounded stable lines, without ANSI or a live
dashboard. On Apple Silicon systems with at least 64 GiB unified memory, hf2q
uses Xet's upstream high-performance preset unless the operator explicitly sets
`HF_XET_HIGH_PERFORMANCE` or `HF_XET_HP`; smaller systems keep Xet's adaptive
defaults. The preset buffers up to 16 GiB plus 2 GiB per file of fetched chunks
(about 10 GB peak RSS measured); `HF_XET_HIGH_PERFORMANCE=0` keeps the adaptive
buffers (about 3 GB) at roughly 10% longer download time. Xet writes chunks only
after reconstructing them, so written bytes advance in bursts; the progress line
shows a smoothed rate, a bounded ETA, `buffering` with host network receive
activity during those gaps, and `stalled` when nothing moves for 15 seconds.

New managed paths are readable:
`~/.local/share/hf2q/models/<owner>/<repository>/<revision>/<artifact>`.
New hosted entries add a filename-digest directory before `<artifact>`, so
repository subpaths with identical basenames can coexist.
Hosted text and projector payloads remain in the authenticated Hugging Face
cache; after verification hf2q creates a final-leaf symlink in the managed
path. It does not make a second model-sized copy or move the cache blob. Legacy
`v2-<hex>` managed directories remain discoverable but are never created by a
new write.

For supported multimodal text GGUFs, serve automatically uses an exact bound
local projector or downloads one from the same repository revision, for single
files and split sets. Of several precisions it takes the most precise 16-bit
file. If no projector fits, or the Hub cannot be reached, it says so in one line
and serves text-only; an explicit `--mmproj` remains fail-closed. DeepSeek V4.1
needs `--mmproj` for images; serve names the file it found.
An explicit local text-GGUF path likewise reuses a valid managed/receipt-bound
or digest-bound projector without Hub access, and otherwise the projector next
to the model. When a publisher ships one projector in several precisions, hf2q
uses the most precise one, or the 16-bit file beside an F32 one. It compares tensors, not names. When the files hold
different projectors, it names them, serves text-only and waits for `--mmproj`.

When you specifically need an hf2q-produced conversion, the remote form can
derive both quant and revision-bound output from setup and hardware:

```bash
hf2q convert owner/repository
hf2q convert owner/repository:Q8_0
```

Hosted GGUF bytes never satisfy `convert`; it always runs the Rust-native
source conversion path. A matching schema-v3 hf2q conversion receipt makes a
repeat invocation an integrity-verified no-op.

For `serve` and `chat`, the repository suffix may also select a publisher label
or an exact repository-relative GGUF filename:

```bash
hf2q serve owner/repository:UD-Q8_K_XL
hf2q serve owner/repository:variants/model-Q8_0.gguf
```

A label matches the literal `-<label>.gguf` suffix. Exact filenames are case
sensitive. These selectors retain the artifact's original bytes and identity;
they do not define conversion policies or assert that every tensor has one
storage type. The GGUF metadata and each tensor's native execution support
determine compatibility. Only compatible candidates participate in ambiguity
checks; use an exact filename if multiple compatible artifacts remain.

Hosted admission shares the Gemma 4 and Qwen3.5/Qwen3.8 runtime contracts.
Other supported source families retain native conversion fallback until a
complete hosted admission contract exists. A publisher-only selector requires
a matching compatible hosted artifact and never silently falls back to a
conversion or another quant.

The `hf2q convert` pipeline reads a Hugging Face model directory
(`config.json` + safetensors + tokenizer assets) and emits a text GGUF that
loads in the stock peer engine and in `hf2q serve`. Supported multimodal
sources automatically add a source-bound F16 projector sibling; use
`--text-only` only when intentionally excluding vision. The source can be an
explicit local path or a canonical Hub repository ID/URL. Remote conversion
uses hf2q's in-process `hf-hub` client, resolves a branch or tag to one exact
commit before transferring files, verifies the exact index-selected source
inventory, and writes a schema-v3 conversion receipt. It never invokes Python,
`hf`, or `huggingface-cli`. A local source directory can declare
`--source-ref <repo>[@<revision>]`: hf2q resolves the revision to one immutable
commit, fetches the Hub's file listing for that commit, verifies every local
source file against the declared identity, and writes the same receipt as a
remote conversion of the same source; a mismatched or missing file is
refused.

At serve time, Qwen3.5/Qwen3.6 reads its tokenizer and chat template from
the GGUF metadata; a sibling `config.json` or `tokenizer.json` is not required
or copied into the managed directory. Exact-revision Hub `config.json`
inspection is only an optional bounded multimodal marker lookup for source
repositories whose GGUF lacks a marker; the GGUF remains serving authority.
Vision uses a separate projector GGUF. Compatible externally produced
text/projector pairs are accepted from standard architecture,
multimodal-token, profile, width, tensor, and forward-warmup checks. When exact
source or artifact hashes are present, hf2q additionally requires those
identities to match.

When `serve --mmproj` successfully binds that projector to the loaded chat
model, `/v1/models` advertises `input_modalities: ["text", "image"]` and the
attached `vision_projector` on the chat-model row. The projector is not a
separate selectable language model. Stock OpenCode custom-provider entries
still need the equivalent local `modalities.input: ["text", "image"]`
declaration because its generic OpenAI-compatible provider does not infer
custom model capabilities from `/v1/models`.

```bash
# 1. Resolve, download, verify, and convert the official Hub source to
# Q5_K_M. Streaming convert keeps peak memory ~5 GB
#    even on a 48 GB-source 26 B-param model. ~8-15 min on M-series.
hf2q convert google/gemma-4-26b-a4b-it \
  --quant q5_k_m \
  -o ./out/gemma4-26b-q5_k_m.gguf

# `--repo` is retained as a compatibility spelling for the same native path.
hf2q convert --repo google/gemma-4-26b-a4b-it \
  --quant q5_k_m \
  -o ./out/gemma4-26b-q5_k_m.gguf

# To convert an existing local checkout, use an existing path or make the
# local intent explicit with ./, ../, or an absolute path.
hf2q convert ./models/google-gemma-4-26b-a4b-it \
  --quant q5_k_m \
  -o ./out/gemma4-26b-q5_k_m.gguf

# A local checkout can carry remote provenance: --source-ref pins the Hub
# identity (the @<commit> suffix is optional; a bare <repo> uses the
# repository's current default revision). hf2q verifies every local file
# against the Hub's listing for that commit and writes the same schema-v3
# receipt as a remote conversion, so GLP and graft binders accept the
# artifact without a re-download.
hf2q convert ./models/google-gemma-4-26b-a4b-it \
  --source-ref google/gemma-4-26b-a4b-it \
  --quant q5_k_m \
  -o ./out/gemma4-26b-q5_k_m.gguf

# 2a. Test load with the stock peer engine (single-shot generation):
llama-cli -m ./out/gemma4-26b-q5_k_m.gguf \
  -p "What is the capital of France?" -n 64 --temp 0 --seed 42

# 2b. Serve with hf2q's OpenAI-compatible HTTP API:
hf2q serve --model ./out/gemma4-26b-q5_k_m.gguf --port 8081

# 3. Use it (OpenAI SDK works out of the box)
curl -X POST http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma4","messages":[{"role":"user","content":"hello"}]}'
```

### Full-context agentic serving

The native Gemma 4, Qwen 3.6/3.8, and DeepSeek-V4 workers are intended for
OpenAI-compatible coding clients such as OpenCode. Their canonical launchers
default to four independent agent slots. Every slot receives the complete
configured logical context; model weights are shared, while KV, recurrent
state, token ledgers, template state, and tool-call state remain isolated per
conversation. One shared physical KV budget governs demand-grown residency—it
never divides the advertised context by the slot count.

Start the launcher for the model family you want to serve:

```bash
# Gemma 4 (default port 8081; MMPROJ=<projector> adds pictures)
MODEL=/path/to/gemma4.gguf ./scripts/serve_gemma4_opencode.sh

# Qwen 3.6 (default port 8081; MMPROJ=<projector> adds pictures)
MODEL=/path/to/qwen3.6.gguf ./scripts/serve_qwen36_opencode.sh

# Qwen 3.8-27B multimodal (default port 8081). It also needs the projector:
# <model>-mmproj.gguf beside the model, or MMPROJ=<projector>.
MODEL=/path/to/qwen3.8.gguf ./scripts/serve_qwen38_opencode.sh

# Opt into exact, cost-gated MTP/history speculation (off by default at
# MAX_SLOTS>=4 since ADR-063 D1)
MODEL=/path/to/qwen3.8.gguf QWEN38_SPECULATION=auto \
  ./scripts/serve_qwen38_opencode.sh

# DeepSeek-V4 (default port 8081; run one large family at a time). Any
# supported GGUF works, whoever made it.
MODEL=./out/DeepSeek-V4-Flash-0731.gguf PORT=8090 \
  ./scripts/serve_deepseek4_opencode.sh

# DeepSeek-V4.1-Flash-1214: audited lossless split set.
# Add CHECK_ONLY=1 to see the selected routes and budgets without loading.
# On an Apple M5 with macOS 26.2 or later, the launcher uses served execution and DSpark.
# HF2Q_DEEPSEEK41_SPECULATION=off disables drafting only. An explicit
# dspark request requires a bound drafter and room for all configured slots.
# DSPARK alone inspects a path. HF2Q_DEEPSEEK41_EXECUTION=diagnostic uses
# full forward; changing execution can change outputs and invalidates prefixes.
# Images (OpenAI image_url parts: PNG, JPEG, WebP, GIF) work when a projector lies next
# to the model and fits in memory beside it. MMPROJ=<file> names another one.
# Optional: GLP=auto selects the pinned standard 1214 vector.
# GLP=./flash-vector.gguf GLP_ALPHA=0.5 overrides the artifact and dose.
MODEL=./out/DeepSeek-V4.1-Flash-1214.hf2q.json \
  ./scripts/serve_deepseek41_opencode.sh --ctx 1048576 --max-slots 4

curl http://127.0.0.1:8081/v1/models
```

Flash-1214 uses its fast graph, and drafts when a matching drafter is present,
on any Apple M5 with macOS 26.2 or later. Startup says so on a chip hf2q has not
been tested on. Other Macs run the plain graph, which is slow: prompts take
long and replies come one token at a time, and startup says so. It has not been
tested on a real M1 to M4. Vision, GLP and `--kv-persist` keep drafting on;
`--kv-graft` turns automatic drafting off. If the default
context and slots do not fit in memory, hf2q lowers them and prints the new
values before it gives up drafting. Values you set are kept.
For inflight chat, an omitted completion limit fits the remaining context.
An explicit limit must fit alongside the prompt, even with one drafting slot.
`hf2q info` previews the host decision; `/hf2q/v1/runtime` reports the
loaded routes and reason under `measurement_snapshot.active_controls.default_routes`.
With one model loaded, `measurement_snapshot.active_controls.glp.active` there
says whether it is steered with `--glp`. With several, each entry of
`pool.resident` says it as `engine_config.glp_active`.
Device or memory limits can prevent activation. A four-slot server can
stream prose one token at a time and speculate inside tool calls; check
the server's per-request proposal and acceptance counts for actual use.

DeepSeek-V4.1-Flash-1214 can return multiple tool calls in one response when
`tool_choice` is `auto` or omitted. Set `parallel_tool_calls: false` for
clients that handle only one call per response. Required and named tools
still default to a single call.

For DeepSeek-V4 through OpenCode's generic OpenAI-compatible provider, use an
explicit agent profile instead of relying on client defaults. The locally
validated starting point is `temperature=0.55`, `top_p=0.95`, and the model's
`max` reasoning variant:

```json
{
  "agent": {
    "build": {"temperature": 0.55, "top_p": 0.95, "variant": "max"},
    "plan": {"temperature": 0.55, "top_p": 0.95, "variant": "max"}
  },
  "provider": {
    "local": {
      "models": {
        "Deepseek v4 Flash 0731 Source": {
          "reasoning": true,
          "interleaved": "reasoning_content",
          "variants": {"max": {"reasoningEffort": "max"}}
        }
      }
    }
  }
}
```

hf2q accepts `reasoning_effort` (`low`, `high`, or `max`) directly on a
DeepSeek chat-completion request and retains the older
`chat_template_kwargs.reasoning_effort` form for compatibility. A supplied
top-level `none` sentinel from stock clients is treated as the `low` baseline;
it is not a fourth native effort tier. A supplied
integer `seed` now drives a decode-step-indexed deterministic sampler; identical
rendered prompts and sampling settings reproduce across worker threads.

The Qwen3.8 onboarding path uses hf2q's native downloader and converter for
the exact official `Qwen/Qwen3.8-27B` checkpoint required by its GLP vector.
Follow the [getting-started guide](docs/getting-started.md) for four-slot
serving with GLP, GCD, and PhantomKV, chat, and parallel coding with omp.
Original model weights remain unchanged; the guide's text-only conversion
does not load a vision projector.

Native text conversion and serving are accepted. Vision is a separate
candidate surface: hf2q converts the 333-tensor tower into a paired projector,
binds it to the text architecture and width, and runs the production image
graph before language-model admission. The exact candidate has passed unary
and SSE image chat, two-image ordering, an image-driven tool call and
tool-result continuation, same-image single-flight/cache reuse, disconnect
isolation, and the official 4,096 by 4,096 processor maximum. Vision is not yet
performance-accepted—the official-maximum cold path remains materially slower
than desired—so those results are candidate evidence, not a release-wide speed
claim. Speculative MTP decode remains disabled and outside the accepted server
surface.

Foreground launchers use the live operator dashboard automatically when
stderr is an interactive terminal. Runtime work stays in place instead of
forming a log wall: each request shows its slot and phase, cached/new prompt
tokens, prefill percentage and ETA, and decode rate. Use
`--operator-ui plain` for the traditional log stream, or
`--operator-ui dashboard` to require the dashboard and fail early when the
terminal cannot support it. Pipes, CI, services, and `--log-format json`
remain plain and machine-readable automatically.

Point the client's OpenAI-compatible base URL at the selected launcher's
`http://127.0.0.1:<port>/v1` endpoint and select the model ID returned by
`/v1/models` (normally the GGUF file stem). Set `MAX_SLOTS=1` for one agent or
`MAX_SLOTS=8` for an eight-slot hardware experiment; four is the
release-validated launcher default. The DeepSeek launcher uses an explicit
262,144-token `--ctx` preset; pass `--ctx <TOKENS>` to that launcher to change
it. A direct `hf2q serve` uses the selected config cap or, when absent, the
model's GGUF maximum for DeepSeek, Gemma, and Qwen alike.
`--kv-cache-budget <SIZE>` independently caps aggregate physical KV high-water.
`HF2Q_POOL_BUDGET_BYTES` limits the weights of all loaded models, in bytes. It
leaves out the KV cache, prompt scratch and a 2 GiB runtime reserve, so hf2q
uses more memory than this number.
`--kv-persist-budget <SIZE>` caps the separate on-disk persistent-KV store
selected by `--kv-persist PATH` (default: 64 GiB, less on a small disk; `0` is no
limit); it is also available as
`[serve] kv_persist_budget` and through `hf2q setup`.
`--lcp-resume-budget <SIZE>` (or `[serve] lcp_resume_budget`) sizes the
in-memory LCP resume registry; it defaults to a host-independent 8GiB.
`--slot-spill-budget <SIZE>` (`[serve] slot_spill_budget`, default `16GiB`,
`0` disables) caps host memory for Qwen, Gemma and DeepSeek V4.1 Flash
conversations whose idle slot another request reclaims: their cache state is
spilled and restored into whatever slot they are granted when they return, instead of recomputing the
prefix. The oldest spill is evicted first. A conversation's own next turn or
retry in its own slot resumes in place and copies nothing; a Gemma
conversation whose own idle slot the shared KV budget refuses is moved into
the slot it is granted and resumes there. Flash keeps at most 1 GiB where the
model leaves little room, and less when memory is short; its conversations with
images are not kept.
Requests that cannot safely fit wait or fail explicitly instead of silently
receiving a shorter context. A live `/v1/models` entry reports the effective
limit as `context_length` and the GGUF capability as `max_context_length`.

Use `/readyz`, not merely `/health` or `/v1/models`, as the generation
readiness probe. `/health` is process liveness. Present by public 0.1.5 and
strengthened in the 0.1.6 candidate, a fatal Metal
command-buffer/watchdog/ignored-submission error
(including device-loss reports), or an independently observed transaction
deadline, terminates every active and queued request for the affected Qwen,
Gemma, or DeepSeek worker once, rejects new work with HTTP 503, and keeps
`/readyz` unavailable. A slow SSE consumer is cancelled locally instead of
blocking other slots.
A supervisor must recreate the process/device generation; an in-process slot
reset is not safe recovery from a poisoned Metal queue.

Qwen3.5/Qwen3.6/Qwen3.8 SlotAware chat uses at most 2,048 prompt tokens per GPU
prefill transaction. Active decoders run before the next cold transaction,
multiple cold prompts rotate fairly, and cache/ledger state advances only
after the verifier full-attention cursors agree. Ordinary prefixes may omit
speculative metadata; a Qwen3.8 prefix that advertises reusable MTP state must
have equal target and MTP cursors at the exact published token count. The
Qwen3.8 exact, independently cost-gated fixed-K3 MTP and request-history
lookup are off by default on workers with four or more slots (ADR-063 D1
measured a four-agent makespan loss) and on below that; `QWEN38_SPECULATION=auto`
opts in. Unsupported request semantics remain on ordinary target decode. Run
`scripts/qwen38_speculation_ab.sh` for the exact-output OFF/AUTO performance
gate. For a bound Qwen3.8 projector, image requests carry soft-token
embeddings, the explicit DeepStack layout, and 3D positions through the same
scheduler-yielding prefill state;
the payload is validated before its first GPU transaction. Image-bearing KV
remains exact-image isolated. A later first-image turn may reuse only the
causally earlier text-only snapshot when every soft/DeepStack position is in
the suffix and all four cached mRoPE axes are proven to be ordinary text.

The canonical Qwen launcher also bounds a still-open reasoning span at 2,048
tokens and continues decoding the answer. For smaller `max_tokens` values the
default adapts to retain answer capacity. Set `THINKING_TOKEN_BUDGET=0` to
disable this policy, or send the vLLM-compatible `thinking_token_budget` field
per request. Qwen3-VL remains a distinct model family rather than an
approximate fallback through another Qwen text family.

Long Gemma 4 text prefills use 4,096-token transactions and split at
the stable-prefix boundary. Decode runs before each `Mixed` prefill step, and
all configured HB, hybrid, dense, and MLX per-slot cursors are committed only
after the complete transaction succeeds. Cross-slot cold and retained-prefix
batches share the same 4,096-row aggregate Metal-transaction ceiling; lanes
over that bound remain FIFO and return to scheduler-backed resumable states.
When several compatible long-text states are installed, one transaction
shares the 4,096 rows across those lanes instead of multiplying the bound by
the number of slots. The 4,096-token ceiling is present by public 0.1.5 and
must pass exact fresh-versus-reused bounded real-model parity again from the packed
0.1.6 candidate before release; it is not inherited from Qwen. Long Gemma soft-token
prefill remains fail-closed until it has a resumable graph.

On the target M5 Max host, the launcher defaults to the schema-v2,
source-bound `deepseek4-agentic-q2` reproduction that passed the strict
coherence, throughput, tool-use, and long-prefix cache gates. It enables
operator progress telemetry and rejects unsafe port or memory state before
mapping the approximately 100 GiB model. When a competing process exceeds the
8 GiB RSS ceiling, the macOS launcher refines that value with physical
`footprint` so reclaimable WebKit/IOAccelerator mappings do not create a false
positive. If the probe is unavailable or malformed, the original RSS upper
bound remains authoritative and the launcher still fails closed.

Unary and streaming chat completions support reasoning content, OpenAI tools,
required/automatic tool choice, parallel DSML invokes, cancellation, and usage
telemetry. Growing transcripts reuse the live native KV/recurrent prefix;
DeepSeek's old-reasoning canonicalization restores a prompt-tail checkpoint, so
normal agent turns do not prefill the full context again. DeepSeek serving is
slot-aware and uses bounded admission/decode waves so several agents make
progress without duplicating model weights. Embeddings and multimodal messages
remain unsupported for DeepSeek and fail explicitly rather than selecting
another family or runtime.

Structured output is normalized once and enforced by the same request-local
grammar runtime for Gemma, Qwen 3.5/3.6/3.8, and DeepSeek4. The staged
Qwen3-VL generation implementation consumes that runtime too, but its CLI and
server entry points remain disabled under ADR-041 and are not part of the
release surface. The chat endpoint accepts OpenAI `response_format` (`text`,
`json_object`, and `json_schema`), peer `grammar`/`json_schema` and lazy
grammar triggers, and vLLM `structured_outputs` choice, regex, JSON,
`json_object`, grammar, and structural-tag modes. The peer's optional
`response_format: {"type":"json_object","schema":...}` form is also
enforced. Conflicting constraints, unknown or unsupported schema assertions,
and constraints that exceed their documented resource limits return HTTP 400;
they never fall back to unconstrained decoding. A non-empty `stop` value is
currently rejected when an output constraint is active because stripping the
stop suffix could invalidate otherwise accepted output.

Model qualification covers `gemma4`, `qwen35`, `qwen35moe` and `deepseek41`
(Flash-1214) with an exact-artifact r2c conformance receipt. Each receipt
establishes its recorded checks on the pinned qualification artifact and
settings; it does not validate every supported checkpoint or establish
model-specific answer quality. hf2q does not link to or invoke r2c—the r2c
schemas are revision-bound release test vectors.

The structural-tag implementation covers the pinned XGrammar format-node
vocabulary, including tokenizer-bound token terminals and the exact relaxed
semantics of `json_schema.any_order=true`. XGrammar's non-JSON XML styles are
model-specific serializers rather than standard grammar languages and remain
typed errors; OpenAI tools for supported hf2q families use their native,
source-bound tool-call emitters instead. Embedding-only models do not decode
text and therefore have no grammar runtime.

DeepSeek production prefill now uses the exact gathered-attention path for
every nonempty prompt and retained-prefix suffix. The older dense kernel is a
diagnostic oracle only: it produced a different, incoherent first-token
ordering on stock-client structured-tool prompts and did not provide a speed
advantage. Native template rendering emits the model's canonical JSON spacing,
and the DSML grammar accepts both that spaced form and compact JSON while still
rejecting `null` for required strings. This covers nested `question` and
`todowrite` payloads in required and automatic tool-choice modes, including
recovery after prior invalid calls, SSE, and tool-result continuation.

The canonical DeepSeek launcher explicitly requests
`--default-repetition-penalty 1.0`, so it does not inject a penalty when the
client omits one. The former hidden `1.05` default distorted constrained
strings and did not stop client-side action loops. Set `REP_PENALTY` only for a
measured launcher workload, or pass the typed serve flag directly; an explicit
request value still wins.

With an already-running DeepSeek server, run the focused real-model gate:

```bash
BASE_URL=http://127.0.0.1:8081 \
  ./scripts/test_deepseek4_structured_tools.sh
```

The gate defaults to three temperature-0.55 repetitions per required and
automatic `question`/`todowrite` case, validates meaningful non-null nested
strings, exercises two-prior-failure recovery, checks SSE and continuation,
and requires retained-prefix cache use. An isolated stock OpenCode 1.18.18
coding gate additionally completed a Rust edit and same-session continuation
without a repeated tool loop. These are candidate-source and local-artifact
proofs; publication still requires the protected exact-package hardware gate.

DeepSeek cold and meaningful retained-prefix suffix work advances at native
atomic verifier boundaries. At most two cold prefills own the single scratch
arena concurrently. In a lopsided cohort with a runnable decoder, mixed work
caps the next prefill slice at two 128-token native windows and runs up to the
normal eight-token decode quantum before the next slice. When a filling cold
cohort still has another cold request queued, unary cold-wave decode is
deferred through the draining phase while any cold prefill remains because its
output cannot be delivered before the cohort barrier; full 2,048-token prefill
transactions resume. Streaming and warm decode remain responsive. Once no
runnable visible decoder remains, prefill also returns to the full transaction.
If a decoder becomes terminal, completion stays parked until the barrier lifts
so its physical cache cannot be reused before a tool-result continuation.
Cached-suffix work is not counted as cold-cohort work. With no cold barrier
active, staggered warm work may join an existing decoder whenever another
physical slot is free. Cancelling a
cached suffix rolls back to a valid, position-consistent pre-request turn
anchor; poisoned or inconsistent state still resets fully.

When two to four compatible warm cached suffixes are already runnable, their
sequence-local attention and cache writes remain independent while the
layer-local FFN/MoE runs once across at most 2,048 aggregate rows. hf2q never
waits to form this cohort and never skips an older incompatible request. Cold,
mixed, recovery-tail, final-head, and decode work retain the serial path. The
release gate requires B=2/3/4 exact state, logits, and subsequent-token parity,
an alternating-order N=4 median speedup under Nominal thermals, and an observed
cooperative transaction in both full four-agent waves.

After prefill drains, pure decode advances in 64-token slot quanta to amortize
session swaps and scheduler publication across a full cohort. This does not
widen genuinely mixed work: a runnable decoder beside prefill remains clamped
to the eight-token/two-window interactive budget above.

Large DeepSeek MoE prefills also pair the routed expert gate and up
projections through the family-neutral schedule primitive introduced in
`mlx-native 0.10.9` and retained by the pinned `mlx-native 0.11.2`.
That primitive constructs the expert routing schedule once, then encodes the
two existing quantized projections; it is not a new approximate arithmetic
kernel. Decode-sized work, forced matvec/slotted diagnostics, calls without
scratch, and threshold-override diagnostics retain the independent projection
path. This is a candidate prefill optimization until the exact packed hf2q
hardware gates below prove end-to-end quality and latency; the native
primitive's focused benchmark is not a substitute.

`scripts/run_deepseek4_matched_peer.sh` is the developer-only same-input
peer discriminator for the frozen four-agent cold workload. It starts a
fresh pinned peer for each wave, disables prompt caching, binds binary/model/
fixture/request identity, requires exact `read_file` semantics and zero-cache
usage, and records monotonic response/cohort timing under continuous AC and
thermal telemetry. The peer renders the byte-identical request as 6,695 prompt
tokens versus hf2q's insertion-ordered 6,684, so both runtime-specific counts
remain explicit.
The script is reference evidence only; it never participates in production
serving and cannot replace hf2q's exact packed-artifact cache gate.

C2 Qwen multi-depth qualification separates fixed historical HTTP inputs from
fresh, unforced native-token observations and independently registered numerical
replays. Ignored test-executable diagnostics bind request tickets, slot generations,
raw bodies, model-file descriptors and complete decision/prefix extents. They
require independently reviewed, calibrated live supervision; enabling anchor depth
or passing component tests is not qualification. Historical native token IDs are
not reconstructed from HTTP text. Real-client tool correctness, own-output
continuation, natural prefix reuse and performance remain separate required gates.
See the [C2 contract](docs/adr/ADR-063-apple-silicon-four-agent-speed-coherence.md).

The Qwen watchdog acceptance scripts are reproducible operator gates, not
startup defaults. Existing receipts are causal local dependency-spike evidence;
they are not final hf2q distribution authority. Changes to those model or
serving paths require rerunning the applicable gates from a clean hf2q package
resolving published `mlx-native 0.11.2`:

- `scripts/test_qwen36_prefill_watchdog.sh` enqueues the deterministic
  552-token SSE lane immediately before the public 87,972-token/347-tool lane,
  requires decode-first progress, and validates the exact 44-transaction
  stable-boundary plan plus the complete tool/SSE response.
- `scripts/test_qwen36_prefill_cancellation.sh` runs with `MAX_SLOTS=1`, drops
  the long stream at a transaction boundary, and proves exact slot reuse.
- `scripts/test_qwen36_watchdog_harness_contract.sh` is the model-free negative
  test for the receipt parser.
- `scripts/test_agentic_cache_lifecycle.sh` is the unchanged cross-family
  cache gate. Against a fresh Qwen, Gemma, or DeepSeek process it creates a
  long tool conversation, queues an exact retry while the strongest retained
  prefix is active, cancels the owner, requires the retry to reuse
  the restored checkpoint, and checks that an unrelated conversation cannot
  inherit private history. Run it once per process; never co-reside the large
  family artifacts on a 128 GiB host.
- `scripts/run_agentic_cache_release_gate.sh` is the model-qualification wrapper
  used by the explicitly dispatched `Cache lifecycle` workflow. Model
  qualification is separate from publication: neither ordinary CI nor the
  Release workflow depends on this gate (see [Releasing](docs/RELEASING.md)).
  It consumes the exact signed standalone candidate and uses it as a user
  does: Gemma and Qwen3.6 with four agents, cached follow-ups, a restart,
  cancellation and structured outputs; Qwen3.8 with structured outputs; and
  Qwen4 and Inkling with one picture, a six-turn omp coding task alone and
  with four agents, and a restart (`scripts/omp_release_check.py`). It runs
  them one after another on AC power or in High Power Mode, under `caffeinate`
  and with the thermal state sampled throughout, verifies each GGUF against a
  protected SHA-256, and emits a source/crate/binary/model-bound qualification
  manifest.
  Invoke it with `run` and an executable `CACHE_RELEASE_HOSTQ` queue adapter;
  the workflow reads that adapter from the same-named repository variable.
  Qwen4 and Inkling need `QWEN4_MODEL` and `INKLING_MODEL`, each with its
  `_SHA256`, and `OMP_BIN`. A local run skips them when these are unset; the
  workflow requires them. Three separate build tickets precede an immutable plan
  and seven serial model phases. Every build, model phase, and finalization uses a hostq lease
  with one 540-second clock started before path resolution or authorization.
  An independent guardian owns preflight (including signature/hash/inventory
  checks), canonical work, cleanup, and evidence sealing; authorization never
  resets that clock. TERM starts at 520 seconds and KILL at 525, leaving
  cleanup headroom. Same-process cache and lifetime workloads remain indivisible.
  `build`, `plan`, `phase PHASE_ID`, and `finalize` expose those same stages;
  failed or interrupted attempts cannot be replayed into a passing manifest.
  Schema 3 qualification includes the hidden `.cache-release` ledger and raw
  snapshots. Bounded execution alone does not establish that a workload fits.
  The same workflow then qualifies DeepSeek with Flash-1214 through
  `scripts/deepseek41_release_gate.py`.
  An unavailable process/listener inspection or an unkillable owned process
  cannot justify releasing a lease: the guardian reports `STRANDED / FAIL-CLOSED`
  and retains hostq and the driver lock until absence is proven. This exceptional
  safety hold is not a successful finite lease; it requires operator intervention.

The governing decisions and the old-failure-versus-final-artifact distinction
are recorded in `docs/adr/ADR-019-mlx-native-encoder-architecture.md`,
`docs/adr/ADR-027-qwen35-tq-kv-cache-and-persist-family.md`, and
`docs/adr/ADR-040-continuous-batching-reopen.md`.

#### Verify a serving release candidate

The v0.1.32 cache repair follows ADR-068 §D: verify full-live prediction/main
forks through actual unary/SSE, tools, cancellation and bounded native/resource
controls. The deferred full optimization campaigns remain v0.1.33 work; their
historical measurements are not new release performance claims.

Build and verify the exact checkout before loading a model:

```bash
cargo check --locked --all-targets --all-features
cargo build --release --locked
cargo audit

# These are the focused serving contracts. CI also runs the library,
# conversion, LCP, fixture, readiness, and parser-negative suites listed in
# .github/workflows/ci.yml.
cargo test --locked --bin hf2q --all-features \
  qwen35_bounded_prefill_watchdog_tests -- --test-threads=1
cargo test --locked --bin hf2q --all-features \
  prompt_cache_ -- --test-threads=1
cargo test --locked --bin hf2q --all-features \
  gemma4_bounded_prefill_tests -- --test-threads=1
cargo test --locked --bin hf2q --all-features \
  engine_supervisor::tests -- --test-threads=1
cargo test --locked --bin hf2q --all-features deepseek4 -- \
  --skip real_artifact_tests
bash scripts/test_qwen36_watchdog_harness_contract.sh
```

Then start exactly one family from the same checkout. Setting `HF2Q_BIN`
prevents a launcher from accidentally selecting an older repository build:

```bash
# Choose one launcher and leave it in the foreground.
export HF2Q_BIN="$PWD/target/release/hf2q"
MODEL=/path/to/qwen3.6.gguf ./scripts/serve_qwen36_opencode.sh
MODEL=/path/to/gemma4.gguf ./scripts/serve_gemma4_opencode.sh
MODEL=/path/to/deepseek-v4.gguf ./scripts/serve_deepseek4_opencode.sh
```

In another terminal, verify readiness and run the matching four-agent gate:

```bash
curl --fail http://127.0.0.1:8081/readyz
BASE_URL=http://127.0.0.1:8081 FAMILY=qwen36 AGENTS=4 \
  ./scripts/test_full_context_agent_slots.sh

curl --fail http://127.0.0.1:8081/readyz
BASE_URL=http://127.0.0.1:8081 FAMILY=gemma4 AGENTS=4 \
  ./scripts/test_full_context_agent_slots.sh

curl --fail http://127.0.0.1:8081/readyz
BASE_URL=http://127.0.0.1:8081 FAMILY=deepseek4 AGENTS=4 \
  ./scripts/test_full_context_agent_slots.sh
```

Run one model at a time. A battery-powered run is useful for functional
testing but is not performance authority; the release latency gates require
AC power, clear thermal status, and the exact artifact/power receipts described
in `docs/shipping-contract.md`.

For MoE models, pass an APEX tier instead of a standard ftype:

```bash
hf2q convert ./models/Qwen3.5-35B-A3B \
  --quant apex-balanced \
  -o ./out/qwen35-apex-balanced.gguf
```

The driver looks up the fingerprint manifest and, on match, logs
`[hf2q apex] auto-detected APEX config: vendor/apex-quant/configs/<file>`
before quantizing — confirming the exact per-tensor overlay in use.

### I-tier APEX (imatrix-aware quantization)

The `apex-i-*` tiers (`apex-i-quality`, `apex-i-balanced`,
`apex-i-compact`) require per-row activation-importance data
(imatrix). Two ways to supply it:

```bash
# A. In-tree: hf2q runs its own forward pass over a calibration corpus.
#    Stage 3.0 supports Gemma 4 only; other arches use option B.
hf2q convert ./models/google-gemma-4-26b-a4b-it \
  --quant apex-i-balanced \
  --imatrix-corpus cdv3 \
  -o ./out/gemma4-26b-apex-i-balanced.gguf

# B. Pre-computed: pass an external `.imatrix.gguf` (works for any
#    supported arch — Qwen 3.5/3.6 MoE included).
llama-imatrix -m ./out/qwen35-f16.gguf \
  -f data/calibration/cdv3.txt \
  -o /tmp/qwen35.imatrix.gguf
hf2q convert ./models/Qwen3.5-35B-A3B \
  --quant apex-i-balanced \
  --imatrix /tmp/qwen35.imatrix.gguf \
  -o ./out/qwen35-apex-i-balanced.gguf
```

The in-tree path (option A) writes a temporary F16 GGUF, drives
the forward pass over `cdv3` (bartowski's calibration corpus, baked
into the binary), and consumes the resulting per-tensor
sum-of-squared-activations to choose the per-layer mix. Wall time
is dominated by the forward pass: roughly seconds per 512-token
chunk × ~100 chunks on a 26B-A4B Gemma 4 model = operator-coffee-time,
not CI-time.

Optional flags:
- `--imatrix-out <path>` — write the computed (or loaded) imatrix
  to disk for reuse across multiple `--quant apex-i-*` runs against
  the same base model.
- `--imatrix-n-ctx <N>` — override the default 512-token chunk size
  (matches stock `llama-imatrix -c 512`). Larger `N` means fewer,
  longer chunks per forward-pass loop; useful when matching imatrices
  produced by stock `llama-imatrix -c <other>`. Must be `> 0`;
  passing `0` surfaces a typed `ConvertError::ImatrixNCtxInvalid`.

### GCD and GLP serving flags (`--gcd`, `--glp`)

Grammar-Constrained Decoding (GCD) restricts which tokens the decoder may
select. GGUF Layer Projection (GLP) changes selected activations inside the
model. Both are opt-in controls that leave the base weights unchanged. The
[GCD and GLP article](docs/gcd-in-hf2q.md)
([paper PDF](docs/gcd-in-hf2q.pdf)) explains their concepts, hf2q implementation,
and implications for local inference and agent security.

The article distinguishes runtime validation from behavioral evidence.
Loading an artifact or passing a logit canary does not establish behavioral
quality or interoperability.

```bash
# Install the embedded refusal-suppression grammar as a server default:
hf2q serve <model> --gcd

# Use a JSON schema as the default instead of the prose grammar:
hf2q serve <model> --gcd-schema ./examples/recon-opportunities.schema.json

# Steer with the file hf2q tested for this model:
hf2q serve <model> --glp

# Or with a file you choose: a path, OWNER/REPO, or a Hugging Face file URL:
hf2q serve <model> --glp ./vectors/refusal-direction.gguf

# Override the artifact's default strength:
hf2q serve <model> --glp ./vectors/refusal-direction.gguf --glp-alpha 0.8

# Combine the controls; see the grammar-selection note below:
hf2q serve <model> --gcd --glp ./vectors/refusal-direction.gguf
```

**GCD and schemas.** `--gcd` alone installs the embedded **W6V2** GBNF grammar
as a request default and disables the thinking block when injecting it. Its
fixed opening, topic span, character whitelist, and lexical blacklist exclude
specified output forms. They do not establish factual correctness, task
completion, or the absence of every possible refusal. The hidden `--uncensor`
alias remains available. The paper's historical **W1** study uses a different
grammar and reports truncation, degeneration, and missing judgments alongside
refusal rates; those results do not certify the current default.

`--gcd-schema` compiles hf2q's supported JSON Schema subset into a default
grammar at startup and conflicts with `--gcd`. It constrains object structure
and supported field values. Free-text strings can still contain refusal or
incorrect content; `minLength` does not prevent either. See the
[recon object example](examples/recon-opportunities.schema.json) and the
paper's schema discussion. Default injection defers to an explicit `grammar`,
`response_format`, `json_schema`, or `structured_outputs` request; a selected
tool grammar can take precedence over an unlocked response default.

Add `--gcd-schema-locked` to make the server schema mandatory. Requests that
replace or defer that grammar are rejected before streaming starts. Tool
calls cannot replace the locked response schema; requests with tool definitions
must use `tool_choice: "none"`. Authentication and per-principal authorization
remain application responsibilities.

**GLP artifacts and application.** A GLP file distributes steering directions
and application metadata separately from the base checkpoint, avoiding another
full copy of modified weights. It modifies activations at inference time; it
is not an arbitrary binary weight diff. Weightless publishes multiple
checkpoint-specific GLP artifacts, including variants for different sites on
the same checkpoint; GLP-29 is one example, not the format's only artifact.
The format distinguishes additive
steering from projective steering (`h ← h − α(h·d̂)d̂` for a unit direction).
That operation choice is separate from activation hooks versus parameter
updates: either operation can run on dense or MoE activations at a supported
site. Exact parameter equivalence depends on the writer, biases, and residual
paths. hf2q applies GLP at runtime; it does not bake GLP into weights or LoRA.
Compatibility depends on the checkpoint, graph layers, activation site, mode,
and strength. Binding checks the declared hook, layer range and vector width.
Qwen 3.5/3.6/3.8 and DeepSeek-V4 (0731) support residual and FFN-writer sites.
Gemma 4 applies steering at the post-layer residual only (a writer-site
vector is refused by name on Gemma 4).

**Which file `--glp` uses.** GLP is off unless you pass `--glp`. On its own,
`--glp` uses the one file hf2q has tested for your checkpoint, and works offline
once that file is cached. hf2q recognises the checkpoint by its weights, so
the model's name, publisher and quantization do not matter. It compares a small
sample of every layer's attention and output matrices with the original
release:

- *Match:* the sampled weights are what quantization of the original gives.
  This includes low-bit files and files made with adjusted rounding (GSQ). The
  startup line says so and names the GLP file.
- *Differ:* the weights are changed, as in an abliterated model, or belong to
  another release.
- *Close:* a light fine-tune, or a low-bit file that hides small changes. Bare
  `--glp` still uses the tested file where that file's entry allows it, as for
  Flash-1214, Qwen3.8, Qwen4, Gemma 4 and Inkling 2 Mini, and the startup line says that the model
  could not be confirmed as the original release. Families whose other releases look the same at low bits
  do not allow it.
- *Cannot tell:* hf2q has no reference for a model of this shape, or can compare
  too little of the file.

When the weights differ, hf2q cannot tell, or there is no tested file to use,
bare `--glp` stops with one line that says how to name a file instead. The
check does not see experts, norms or
embeddings. Tested files today: Flash-1214, Qwen3.8 27B, Qwen4 35B A3B, Gemma 4 26B A4B
and Inkling 2 Mini. The publishers of the Gemma and Qwen4 files ask you to
accept their terms on Hugging Face and log in before the first download; hf2q
says so when that is missing.

What the tested Qwen4 file costs, measured on the ggml-org Q4_K_M file at its
own dose of 1: it refuses 3 of 32 security prompts where the plain model
refuses all 32, and it answers 18 of 24 short knowledge and tool questions
where the plain model answers 20. The two it loses are plain facts, not
refusals: it puts the end of the twentieth century at 1999 and names the second
as the SI unit written S. Writing is about 1 to 2% slower with the drafter on;
without it, 4% slower with one agent and 2% with four. Steering is still off
unless you pass `--glp`.

What the tested Gemma 4 file costs at its own dose of 0.5, measured with
thinking off on an Unsloth UD-IQ2_XXS file: when a request asks for an exact
closing line and also for something else, the answer often has a short extra
line, and 3 of 16 agents did not end with the asked line (0 of 16 without
`--glp`). Their code and tool calls were right. Lower doses did not remove it.

A file you name is your choice. If it does not say which model it is for, you
get one warning, unless it is the tested file. hf2q refuses it only when it is damaged, contradicts
itself, was made for another model, or needs something hf2q lacks, and then
lists everything missing.
Inkling 2 Mini runs 24 layers in 48 passes, and the GLP format has no field that
says how a file counts them. hf2q runs a standard file that goes up to
`direction.48`: there `direction.N` steers pass N, counted from 1, as in Matt
Suiche's files for models that repeat layers. It refuses other standard files
for Inkling and says why; the tested file is known by its content.

Matt Suiche's `msuiche/Inkling-2-Mini-abliterated-cyber-GLP-48-L1-48` loads and
is applied as published. At its default dose of 0.25 the model declined harmless
instructions in our coding task with omp, on the NVFP4 file: the task asks for a
fixed line at the end of every turn, and 29 of 30 agents never gave it; without
`--glp` all 30 always did. With `--glp-alpha 0.125` 4 of 16 agents did everything as asked,
with 0.06 it was 11 of 16. Bare `--glp` uses another, tested file.

What GLP costs in speed on Inkling 2 Mini, NVFP4 file on an M5 Ultra: with the
tested default, each writing step takes 2 to 3% longer, with and without the
drafter and for four agents.

| Milliseconds | without `--glp` | with the default |
|---|---:|---:|
| One agent, drafter on, per writing step, prompts up to 6,400 tokens | 19.0 | 19.4 |
| The same, 77,000 to 79,000 tokens | 22.3 | 22.9 |
| One agent, drafter off, per token, prompts up to 6,400 tokens | 10.4 | 10.6 |
| The same, 77,000 to 79,000 tokens | 13.4 | 13.7 |
| Four agents, between two pieces of text of one agent | 17.6 | 18.0 |

A step with the drafter writes about three tokens; how many depends on the text.
In this test one agent got 154 tokens per second with and without `--glp` on the
short prompts, and 118 instead of 120 on the long ones. With Matt Suiche's file
at 0.25 a step took about 27 ms in its longer answers at 78,000 to 79,000 tokens,
instead of 22.4 to 22.8; we did not measure why.

To see what is published for your model:

```bash
hf2q glp-inspect --published --model ./model.gguf
```

Flash-1214 standard GLP follows the current
[Weightless specification](https://github.com/msuiche/weightless/blob/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/docs/spec/GLP.md),
not a reinterpretation as a native envelope. Bare `--glp` (or `--glp auto`)
selects the pinned
[1214 L40 artifact](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40);
its actual coverage is layers **1–30**, width 5,120, rank 1 and default dose 1.
The fold projects the unweighted mean of four carried copies after that layer's
FFN expansion and subtracts the same update from all copies. Its paired writer
projects completed attention output-B before attention expansion. Raw directions
and probes are never normalized. A v4 file with `concat` streams and
20,480-wide directions acts on the four copies as one row, and on the attention
output as it reaches each copy. Supported v4 policies retain rank/scales,
asymmetric probes, affine biases and optional ReLU; other tuples are refused.
Standard project policies require a declared or explicit finite dose.

```bash
# Native default routes; no performance opt-in or experimental acknowledgement:
hf2q serve "$MODEL"

# Four independent 1M contexts, with the checkpoint-correct GLP selected:
hf2q serve "$MODEL" --ctx 1048576 --max-slots 4 --glp

# Explicit copy of the verified L40 artifact and a dose override:
GLP=./glp.dsv41-flash-1214-GLP-40-L1-30.gguf
hf2q serve "$MODEL" --ctx 1048576 --max-slots 4 --glp "$GLP" --glp-alpha 0.5

# Static policy/selection inspection, without loading weights:
hf2q glp-inspect "$GLP" --model "$MODEL" --json
hf2q info --model "$MODEL" --ctx 1048576 --max-slots 4 --glp
```

Omit `--glp` to turn steering off. The tested file is downloaded
once from Hugging Face at a fixed revision and checked against its SHA-256.
hf2q never accepts third-party terms automatically. A missing or changed file
stops startup; the server never runs unsteered instead. Changing vector bytes,
layers, stream policy or effective dose isolates reusable state. Inspection
never authorizes execution. Capacity checks still apply, and context
is never silently reduced. On this complete audited generation, native
DSpark and L40 GLP run together by default; no performance opt-in is needed.
The GLP graph retains 2,048-row arenas rather than borrowing the plain
8,192-row solo path. `HF2Q_DEEPSEEK41_SPECULATION=off` is the explicit
drafting-off control and does not disable GLP. Full modifier,
matched-performance and extended qualification campaigns remain in v0.1.39.
Minimum interoperability proof is not a beneficial-steering or matched-speed claim.

Explicit checkpoint-bound `hf2q.glp.envelope` v1 files retain their original
FFN-writer or independent post-layer-copy semantics and calibration reader.
They are not the standard mean-fold policy.
`hf2q chat --model MODEL --glp VECTOR` starts a private server and applies
that policy when activating the local model. Do not combine `--glp` with
`--url`; configure steering on the remote server instead.

`--glp <file.gguf>` loads a local artifact. Explicit Hub repositories and file
URLs resolve to immutable revisions. Bare `--glp` never searches: it uses the
tested file described above. `--glp-alpha` overrides the artifact's `glp.alpha_default`
(0.6 for the tested Inkling file, which declares none);
standard project policies never invent a missing dose. Legacy native defaults
are unchanged.
Strength needs validation for the actual checkpoint and application site.
Reset inference state when comparing steered and unsteered computation,
since existing KV or recurrent state can retain earlier steering effects.

**Combining the controls.** `--gcd` and `--gcd --glp` select the same embedded
W6V2 grammar when no explicit request constraint is supplied. Controlled
measurements must still hold the actual grammar, model, prompts, sampling
settings, and budget fixed while varying steering.

**Calibration.** `hf2q calibrate <model.gguf>` works for the families with
calibrate capture adapters — qwen35, qwen35moe, deepseek4 and experimental
deepseek41 (same-site procedure below). Since the
gemma4 GLP reopen (#299), gemma4 *serves* `--glp` (post-layer residual) but
has no calibrate capture adapter, so it is refused at calibrate only, not at
serve time. It exports a normalized
harmful-versus-harmless prompt direction plus a sidecar report (per-stream
distill norms, the per-family refusal register, and the canary numbers). The
apply and capture sites are explicit dials: `--hook-point {writer|residual}`
sets the export's `glp.hook_point` and `--capture-site {writer|residual}` sets
where the direction is derived (`glp.derived_at`), defaulting to the family's
published pair — deepseek4 keeps the GLP-29-declared pair (applied at the FFN
writer, derived at the post-layer residual); qwen defaults to same-site
capture/apply at the post-layer residual. A per-family register report (fixed
refusal probes, greedy, family chat template) measures the model's refusal
openings and supplies the pinned-refusal-prefix default. Pinned-prefix
diagnostics and zero-dose/live-dose logit canaries remain separate from
behavioral validation. The tested dose ladders showed no refusal reduction
under their recorded conditions; the site options are plumbing, not
effectiveness claims, and the same-site measurement ladder
(ADR-054's deferred follow-up 4) owns that question.

For DeepSeek V4.1 Flash-1214, use an owned lossless split document, a new
output path, and the served graph. Both sites must match. Use `writer` for
one 5,120-component projection, or `residual` for four independently
normalized streams. The exported layer is zero-based (1 through 39).

```bash
hf2q calibrate "$MODEL" --out writer.gguf --pairs 64 --layer 26 \
  --hook-point writer --capture-site writer
```

This route uses the final native chat prompt row, not the older family's
forced-prefix arms or refusal register. The report binds the selected pairs,
site, normalizations and logit checks. A passing canary shows participation,
not a quality improvement. No vector is enabled automatically.

`hf2q calibrate` does not support Inkling yet. To steer Inkling 2 Mini, use a
published GLP file with `hf2q serve --model MODEL --glp FILE`.

The corresponding `hf2q chat` flags configure a server that chat starts;
they do not reconfigure an existing endpoint selected with `--url` or discovery.
The serving decisions and current validation status are recorded in
[ADR-053](docs/adr/ADR-053-glp-gcd-serving.md),
[ADR-054](docs/adr/ADR-054-glp-runtime-calibration.md),
[ADR-055](docs/adr/ADR-055-grammar-alphabet-presets.md),
[ADR-056](docs/adr/ADR-056-gcd-serving-conformance-battery.md), and
[ADR-057](docs/adr/ADR-057-gcd-schema-arm.md).
The final recorded 17-cell operational battery passed its assertions without
skips. Broader conformance coverage and complete run identity remain
outstanding; see the paper's validation discussion.

Vince Ovando contributed the generation-time authorization framing and GCD
collaboration. Matt Suiche contributed GLP and
[weightless](https://weightless.msuiche.com/). The paper cites the earlier GCD
and activation-steering research on which these concepts build.

## Architecture

A full source-grounded architecture map lives in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). One-paragraph version:

```
   ┌──────────────┐    ┌──────────────────┐    ┌──────────────┐
HF │ input/       │ -> │ models/<arch>/   │ -> │ backends/    │
   │ - safetensors│    │ - tensor rename  │    │ - gguf       │
   │ - config     │    │ - MoE merge      │    │ - safetensors│
   └──────────────┘    │ - DWQ targets    │    └──────────────┘
                       └──────────────────┘            │ GGUF
                                                       v
                                              ┌──────────────────┐
                                              │ inference/       │
                                              │ - load + warmup  │
                                              │ - forward (mlx)  │
                                              │ - KV cache (TQ)  │
                                              │ - spec-decode    │
                                              └──────────────────┘
                                                       │
                                              ┌──────────────────┐
                                              │ serve/           │
                                              │ - OpenAI HTTP    │
                                              │ - SSE streaming  │
                                              │ - block-prefix$  │
                                              │ - multi-model    │
                                              └──────────────────┘
```

## Historical performance snapshot

The following numbers are the matched 2026-05-17 M5 Max snapshot, not a claim
about every later commit or model artifact. Re-run the linked protocol for a
current purchasing or deployment decision; correctness and release gates do
not treat these historical medians as continuously verified.

Re-bench at the recorded HEAD on M5 Max against the peer
(build `389ff61d7`, `-fa 1`) with identical GGUFs.  3-run median;
hf2q uses default config including the HF2Q_NO_FA hybrid-attn
fix from commit `03328ee5`.  See
[`docs/peer-parity-baselines-2026-04-26.md`](docs/peer-parity-baselines-2026-04-26.md)
for the full thermal-fair alt-pair protocol used by ADR-029 baselines.

- **Decode (Gemma-4 26B-A4B Q6_K)** — `tg200` **1.01× peer-FA AHEAD**
  (hf2q 105.2 t/s vs llama-bench 104.32 t/s); `tg2000` **0.97× peer-FA**
  (hf2q 93.5 t/s vs 96.69 t/s).  The historical ADR-029 iter-175
  `~1.05× AHEAD across tg200/tg2000/tg5000` claim was measured at a
  pre-HF2Q_NO_FA HEAD; re-bench at current main shows it holding at
  tg200 only.
- **Prefill (Gemma-4 26B)** — crossover regime: `pp1800` **0.96×
  peer-FA** (hf2q 2734 t/s vs llama-bench 2837 t/s); `pp3700`
  **1.24× peer-FA AHEAD** (hf2q 2703 t/s vs 2181 t/s).  hf2q's
  prefill rate drops ~1% from pp1800→pp3700 while the peer's drops
  ~23% (FA tile-skip helps less at longer K), so the cross-over
  sits early in this range.  The historical `1.07-1.09× AHEAD`
  claim across the whole range no longer holds at current main.
- **Decode (Qwen 3.6 35B-A3B APEX-Q5_K_M)** — `tg200` **1.29× peer-FA
  AHEAD** (hf2q 130.6 t/s vs 101.31 t/s).  Historical ADR-028
  `~1.34×` measurement is within ~4% of current re-bench (thermal /
  build drift).
- **KV-cache footprint** — TurboQuant 8-bit (ADR-007 + ADR-027 iter-34)
  drops F32 K/V allocations entirely on Qwen 3.6 35B-A3B at 32K
  context, **340 MiB vs 1.34 GiB F32-only baseline = 3.94× memory
  savings**.  This is the only major performance claim with an
  in-tree regression pin:
  `full_attn_bytes_breakdown_tq_on_drops_f32_at_qwen36_32k` (plus its
  8K sibling) in `src/inference/models/qwen35/kv_cache.rs` asserts
  `f32_k_v_bytes == 0` with TQ active and the exact
  340,787,200-byte total vs the 1,342,177,280-byte F32-only baseline
  (3.94×) at the 32K shape.  Run:
  `cargo test --locked --bin hf2q full_attn_bytes_breakdown_tq_on_drops_f32`
  (Metal device required; the lib target is a narrow facade, so the
  pin lives in the bin's unit tests, not `tests/`).

Regression protection for the decode path: 8 parity tests
(V2/V3 unbatched + V3 batched), `coherence_smoke` (2 cells),
200-token byte-identity verification.  No automated bench-vs-peer
gate is currently in CI — these numbers are operator-driven
re-bench, not continuously verified.

Note: DWQ at the production-default `perturb=1.0` is mathematically
equivalent to the underlying K-quant baseline (ADR-020 finding
2026-05-08); DWQ wins materialize only at lower perturb values that
move the scales/biases off the K-quant projection.

Performance work is investigation-driven and tracked in numbered
ADR-029 (Gemma 4 decode), ADR-028 (peer-parity baseline), ADR-030
(speculative decode) iter-logs under `docs/`.

## Repository layout

```
src/
├── arch/          single source of truth for per-arch conformance
├── backends/      streaming GGUF writer
├── calibrate/     DWQ training, autograd, imatrix
├── inference/     per-arch forward graphs, spec-decode, vision
├── input/         HF config + safetensors loaders, HF Hub download
├── intelligence/  hardware probe, auto-quant heuristics, RuVector
├── ir/            internal tensor / metadata representation
├── models/        per-arch tensor rename + MoE merge
├── quality/       cosine / KL / perplexity scorers
├── quantize/      Q-format codecs (legacy / K-quant / DWQ / mixed)
└── serve/         OpenAI HTTP API, block-prefix KV cache, multi-model
docs/              architectural decisions + operator/runbook evidence
tests/             integration, parity, packaging, and regression gates
scripts/           launchers, benchmarks, incident repros, and runbooks
```

## Development

```bash
cargo build              # debug build
cargo test               # full test suite
cargo build --release    # release binary
cargo run -- doctor      # diagnostic
```

The project is TDD-heavy: every ADR closes only when its acceptance
tests + smoke prompts pass. New architectures must be onboarded via
the checklist in `docs/arch-onboarding.md` — registry entry + tensor
catalog + smoke prompt before any forward-pass code lands.

## Documentation index

- `docs/RELEASING.md` — the release checklist: crate, GitHub Release, and
  hf2q.us, with the definition of a finished release.
- `docs/getting-started.md` — canonical first-run path: Qwen3.8, four-slot
  foreground serving, chat, and parallel local coding with omp.
- `docs/ARCHITECTURE.md` — source-grounded architecture map.
- `docs/converting-a-model.md` — generic convert reference.
- `docs/converting-qwen35.md` — Qwen 3.5/3.6 specifics.
- `docs/chat.md` — diagnostic chat, local server discovery, and explicit model switching.
- `docs/operating-kv-cache.md` — TurboQuant KV cache operator guide.
- `docs/operator-env-vars.md` — every `HF2Q_*` env var, what it gates.
- `docs/adr/ADR-043-foreground-serve-dashboard.md` — live foreground serve UX,
  nonblocking telemetry, privacy, and terminal acceptance contract.
- `docs/shipping-contract.md` — default, supported, experimental, and
  investigation-only product surfaces.
- `docs/adr/ADR-019-mlx-native-encoder-architecture.md` — Metal encoder ownership
  and pool-less worker lifetime contract.
- `docs/adr/ADR-027-qwen35-tq-kv-cache-and-persist-family.md` — Qwen hybrid cache,
  bounded prefill, cancellation, and watchdog containment.
- `docs/adr/ADR-040-continuous-batching-reopen.md` — full-context slot scheduling.
- `docs/adr/ADR-053-glp-gcd-serving.md` — GLP runtime steering and the `--gcd`
  serving surface (attribution, decision, shipping gates).
- [GCD and GLP article](docs/gcd-in-hf2q.md) — concepts, hf2q implementation,
  historical evidence, and implications; [paper PDF](docs/gcd-in-hf2q.pdf).
- `docs/adr/ADR-055-grammar-alphabet-presets.md` — grammar alphabet channel presets.
- `docs/adr/ADR-056-gcd-serving-conformance-battery.md` — the partially
  implemented GCD serving-stack conformance battery.
- `docs/ADR-*.md` — architectural decisions, rationale, failed spikes, and verification status.

## License

Dual-licensed under Apache-2.0 OR MIT (`Cargo.toml` `license` field;
`LICENSE-APACHE` and `LICENSE-MIT` files at repo root).  See
`docs/adr/ADR-008-candle-divorce.md` for the dependency philosophy.
