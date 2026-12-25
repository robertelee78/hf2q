# Our own Qwen4 files: conversion, loss and drafting

Evidence note for ADR-069 C3 (#1015), with the list of rounded source values
that ADR-069 A2 (#1384) asks for. It records what was run, on which files, and
every result, including the ones that failed. It does not accept the task.
Unless another machine is named, everything ran on one M5 Ultra, with one model
loaded at a time.

## 1. Files

All files come from `Qwen/Qwen4-35B-A3B` at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. `hf2q convert` made them, without a
calibration file. Each has 1,246 tensors: 912 in the model and 334 in the
projector.

| File | Member | Bytes | SHA-256 |
|---|---|---:|---|
| lossless (`bf16`) | 00001-of-00004 | 10,948,480 | `e86d7e25061793241f2508314152e1a6cef5c2be8000e6e6de616b5b47cceb2f` |
| lossless (`bf16`) | 00002-of-00004 | 49,726,927,072 | `39a3c1ce7b56c0a3a0f75be8308c773bfd7e46e0dd48f58bfa62be532f1df125` |
| lossless (`bf16`) | 00003-of-00004 | 22,112,195,488 | `4d6a5855e70e4b8649498224a6072f8b41236b877b368337c249eb23892a872d` |
| lossless (`bf16`) | 00004-of-00004 | 40,960,917,696 | `0e291b62c496132cf812153d6e2fc8fb1111a0dd77dfb6a7ce7abb3a829b694a` |
| lossless (`bf16`) | projector | 902,822,144 | `0497dd8f96bdf4ceb4132f71ef2f607bfa9f7598022c2401269b92c51509a590` |
| `q8_0` | 00001-of-00003 | 10,948,480 | `209b602080d7fbd48509b8973f392e56b02ce9551bfbb5d3cced5bf0a09e0882` |
| `q8_0` | 00002-of-00003 | 38,558,303,232 | `4b36554f25c6bd486869d1957575bc5a1128d4e45cf4c2689ff7e6c89e36c28a` |
| `q8_0` | 00003-of-00003 | 21,760,487,616 | `a854221d332738678d4b576698d176324f4641ac832df504f37fb1d4e08c1cfb` |
| `q8_0` | projector | 902,822,144 | `5f6108930ed009427066543776e56ac7add4f2c2afc4a826df3bc7a58e12b4ee` |
| `q4_k_m` | 00001-of-00003 | 10,948,512 | `9181f8c3799aaa6e4de47b242896a618d09be8ebfe5d2a13101b5beef261ea04` |
| `q4_k_m` | 00002-of-00003 | 27,638,432,768 | `b3f1e72b2d9bfff76f2d02cb177b5d77ac8f9514db5192155d4f57e7aaf1f87b` |
| `q4_k_m` | 00003-of-00003 | 11,520,258,240 | `25c15df4de64218e07f987267b8da131fbcc92d995cb89ae581a5ecfb1750dd5` |
| `q4_k_m` | projector | 902,822,144 | `200ca01b68f814009b7b499cf800c31b3a4a21de3551b79c7993ce2a06119caf` |
| `q4_k_m`, first recipe | 00001-of-00003 | 10,948,512 | `e1a50659d9c09c90660c51d3ea471e63a1cc0bf6665231bd199d631abc39b1e2` |
| `q4_k_m`, first recipe | 00002-of-00003 | 22,049,522,688 | `5036e8681fbf97b158f31633841daf9abaa85115b49aaace8f098bbf75a964ff` |
| `q4_k_m`, first recipe | 00003-of-00003 | 11,520,258,240 | `25c15df4de64218e07f987267b8da131fbcc92d995cb89ae581a5ecfb1750dd5` |
| `q4_k_m`, first recipe | projector | 902,822,144 | `5a7dcc59217d62b6cb019600e67bb6b6bf5ddc12b761d0aee1b379aab685f396` |

These are the SHA-256 values that `convert` wrote into each file set's manifest.
Two conversions of the same source give other whole-file hashes, because each
writes its own id into the header. Tensors are therefore compared one by one.

hf2q recognises a file by its tensor list, samples of the weights, and the length,
inode and modification time of each member (`files.rs`). That is enough to keep
the saved conversations of two files apart, but it is not a digest of all weights.
A copy of the same file gets another identity and only reads its conversations again.

| Program | Commit | SHA-256 of the binary |
|---|---|---|
| hf2q, conversion of `q4_k_m` and `bf16` | `757aa0fe9` (the merged converter `2b0636186` differs in one comment) | `8ce42805bfd3ed8db2ff268ca13176c525bce18c1f80b6998a5d4961497b2cb9` |
| hf2q, conversions on the second Mac | `2b0636186` | `2ccf1dcc306d5f8a4000890ee3cc91d8a07b351b8965b66c822f392296ac35b7` |
| hf2q, drafting | `93bd4fc55` | `0327d79e1df6fb08a3532fe6dec1fe0ebf14f7b3953ef9a17c85e3cddcd957bc` |
| llama.cpp `llama-perplexity`, the pinned tree of `data/llama_cpp_pin.txt` | tree `74bca3950054eed1795f525cb9cf06bfe796492d` | `66e7cfd552e1ae537c3fdb8c72ae7ffc9664169e24f97e9ec141fa8137fa2760` |

No record shows which binary wrote the measured `q8_0` file. The second Mac's
conversion, from a recorded commit and binary, equals it in all 1,246 tensors.

Two public files serve as a comparison in section 5:

| File | Revision | Member | Bytes | SHA-256 |
|---|---|---|---:|---|
| `unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_XL | `3260a77d6f04ad2a5b227b1915b6a1d148140fad` | 00001-of-00002 | 24,719,106,144 | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` |
| | | 00002-of-00002 | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `ggml-org/Qwen4-35B-A3B-GGUF`, Q4_K_M | `3491e7cd686ae33d406931faf76db98fc6cb9c06` | 00001-of-00003 | 10,948,032 | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| | | 00002-of-00003 | 27,989,660,224 | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| | | 00003-of-00003 | 4,897,230,240 | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |

Their SHA-256 values are the names under which the Hugging Face cache stores them;
they were not computed again for this note.

## 2. Conversion

```sh
HF2Q_UNSAFE_EXPERIMENTS=1 hf2q convert SOURCE --quant q4_k_m --output NAME.hf2q.json
```

| Machine | Source | `--quant` | GGUF bytes | Time | Peak memory | Tensors equal to the files above |
|---|---|---|---:|---:|---:|---|
| M5 Ultra | 33 shards rebuilt offline from the lossless file and the published headers | `q4_k_m` | 40,072,461,664 | 404 s, 8 threads | 0.41 GB | this is the file above |
| M5 Max | 33 downloaded shards | `q4_k_m` | 40,072,461,664 | 334 s | 366,641,152 B | 1,246 of 1,246 |
| M5 Max | 33 downloaded shards | `q8_0` | 61,232,561,504 | 196 s | 392,282,112 B | 1,246 of 1,246 |

In both sources all 33 shards have the published SHA-256
(`docs/research/adr069-hub-lock.json`). "Equal" means name, shape, type and
SHA-256 of the payload. The second Mac's `q8_0` is 32 bytes longer than the file
in section 1. That fits the output names: `general.name` holds the name without its
suffix, and `Qwen4-35B-A3B-q8_0` is five bytes longer than `Qwen4-35B-A3B`. The
header is padded to a multiple of 32 bytes, so 10,948,480 becomes 10,948,512. This
is a calculation; the two headers were not compared. The second Mac's record is
[#1384, comment 8049887525](https://github.com/robertelee78/hf2q/issues/1384#issuecomment-8049887525).
There the converted `q4_k_m` was also served: 17 x 23 gave 391, and the number in
a picture was read as 749201. Its `q8_0` was not served.

## 3. Values

Two readers, written separately and without converter code, compared a `bf16`
conversion with the source: 1,466 source tensors, 1,246 GGUF tensors,
56,823,261,843 values. Both cover everything, including the expert and head
slicing. The first found three planted faults; the second found one changed byte
in a real payload and named its exact place
([record](https://github.com/robertelee78/hf2q/issues/1384#issuecomment-8049729435)).

**Nine values cannot be read back.** The layout that other engines read stores a
norm weight `w` as F32 `1 + w`. For nine very small weights that sum has too few
digits left: F32 holds about seven, and 1.00000281632 becomes 1.00000286. The stored value is the correctly rounded sum in all nine.

| Tensor | Index | Source `w` (BF16) | Stored `1 + w` (F32) | Read back (BF16) | Rounding |
|---|---:|---|---|---|---:|
| `blk.1.ple_norm_query.weight` | 1024 | 2.81632e-06 (`0x363d`) | 1.00000286 (`0x3f800018`) | 2.86102e-06 (`0x3640`) | 4.5e-08 |
| `blk.5.hc_attn_norm.weight` | 4663 | 6.04987e-06 (`0x36cb`) | 1.00000608 (`0x3f800033`) | 6.07967e-06 (`0x36cc`) | 3.0e-08 |
| `blk.7.hc_attn_norm.weight` | 2541 | 2.19047e-06 (`0x3613`) | 1.00000215 (`0x3f800012`) | 2.14577e-06 (`0x3610`) | 4.5e-08 |
| `blk.9.hc_ffn_norm.weight` | 2128 | 4.35114e-06 (`0x3692`) | 1.00000429 (`0x3f800024`) | 4.29153e-06 (`0x3690`) | 6.0e-08 |
| `blk.16.hc_ffn_norm.weight` | 3545 | -1.37836e-06 (`0xb5b9`) | 0.999998629 (`0x3f7fffe9`) | -1.37091e-06 (`0xb5b8`) | 7.5e-09 |
| `blk.32.hc_ffn_norm.weight` | 3903 | -6.52671e-06 (`0xb6db`) | 0.999993443 (`0x3f7fff92`) | -6.55651e-06 (`0xb6dc`) | 3.0e-08 |
| `blk.34.hc_attn_norm.weight` | 7646 | 8.16584e-06 (`0x3709`) | 1.00000811 (`0x3f800044`) | 8.10623e-06 (`0x3708`) | 6.0e-08 |
| `blk.36.hc_ffn_norm.weight` | 2678 | -2.83122e-06 (`0xb63e`) | 0.999997139 (`0x3f7fffd0`) | -2.86102e-06 (`0xb640`) | 3.0e-08 |
| `blk.37.hc_attn_norm.weight` | 2931 | 1.09076e-05 (`0x3737`) | 1.00001097 (`0x3f80005c`) | 1.09673e-05 (`0x3738`) | 6.0e-08 |

This is neither quantization nor a conversion fault. The reference model computes
the same sum, `1 + weight.float()`, with the same rounding each time it runs (see
`adr069-qwen4-graph-contract.md`), so the file holds the number that the reference
multiplies by. Only the original `w` can no longer be recovered; the sum is off by
at most 0.00000006. The owner accepted the nine values as listed on 2026-12-24,
without a separate exact file. The same nine are stored in `bf16`, `q8_0`
and `q4_k_m`. `convert` names their tensors.

**Two values differ from an exact calculation but read back exactly.** The
layout stores `A_log` as `-exp(A_log)`. Of 960 such values, `blk.12.ssm_a[18]`
and `blk.33.ssm_a[12]` are one step off in the last bit: the source is -2.203125
(`0xc00d`), hf2q stores `0xbde23783`, and the nearest F32 is `0xbde23782`. Maths
libraries differ in that bit. All 960 source values, these two included, are
recovered exactly.

## 4. Quantizers

Every quantized tensor of both files was made again with ggml's own
`ggml_quantize_chunk` (pinned build, no importance matrix) from the BF16 values
of the lossless file, and compared byte by byte:

| File | Q8_0 | Q5_K | Q6_K | IQ4_NL | Different |
|---|---:|---:|---:|---:|---:|
| `q8_0` | 356 tensors, 59.48 GB | - | - | - | 0 |
| `q4_k_m` | 232 tensors, 2.64 GB | 82 tensors, 15.13 GB | 41 tensors, 9.03 GB | 1 tensor, 11.52 GB | 0 |

The existing codec and slicing tests were also run once on `93bd4fc55`:

```sh
cargo test --locked --bin hf2q -- --test-threads 4 quantize::ggml_quants:: \
  convert::orchestrator::tests:: convert::arch::qwen35moe_full::tests:: convert::arch::bake::tests::
```

246 passed, 0 failed, 14 ignored (diagnostic dumps). They include the
fixed-input comparisons with ggml's bytes (`byte_cmp_im`, `byte_cmp_noim`) for
Q8_0, Q5_K, Q6_K and IQ4_NL. The slicing tests among them belong to other model
families; Qwen4's own slicing is covered by section 3.

## 5. Loss of the text model

```sh
llama-perplexity -m LOSSLESS -f TEXT -c 2048 --chunks 16 -ngl 999 --kl-divergence-base REF
llama-perplexity -m FILE     -f TEXT -c 2048 --chunks 16 -ngl 999 --kl-divergence-base REF --kl-divergence
```

The text is made from this repository, 269,200 bytes, of which the first 32,768
tokens (about 133,000 bytes) are measured:

```sh
C=3869ad948aff2b0b43232b8f819557913866ef52
for f in src/serve/multi_model.rs src/convert/arch/qwen4exp.rs src/serve/sampler_pure.rs \
  scripts/deepseek_omp_task.py docs/ARCHITECTURE.md docs/shipping-contract.md README.md \
  docs/arch-onboarding.md src/inference/gguf_storage.rs; do
  git show $C:$f | head -c 45000; echo
done
```

16 passages of 2,048 tokens. Text SHA-256
`ffbe07d5481d0ce515a5897f9f33c5891f988355bdffe76ae1620a2594fb6f88`, stored
reference SHA-256
`324179fc28e2de73f71483c5e3fd375b3ec93fd47f2ff303b966d8812a9c1eda`. The runs are
from two sessions on 2026-12-24. The second one ran the public files, wrote the
same reference again, byte for byte, and repeated `q8_0` and `q4_k_m` with the
same figures. "99.9 %" is the KL that 99.9 % of the tokens stay below.

| Run | Mean KL | KL, 99.9 % | Largest KL | Same best token | Perplexity |
|---|---:|---:|---:|---:|---:|
| **Limit** | **0.0151** | **0.60** | none | **94.85 %** | **3.4055** |
| Lossless, repeated twice | 0.000000 | 0.0001 | 0.0001 | 100 % | 3.3718 |
| Lossless, physical batch 128 | 0.000000 | 0.0001 | 0.0001 | 100 % | 3.3718 |
| Lossless, physical batch 2048 | 0.000000 | 0.0001 | 0.0001 | 100 % | 3.3718 |
| Lossless, physical batch 32 | 0.004413 | 0.1459 | 0.8488 | 97.929 % | 3.3711 |
| Lossless, flash attention off, twice | 0.005049 | 0.1781 | 0.5447 | 97.849 % | 3.3745 |
| `q8_0` | 0.009421 | 0.3056 | 2.2247 | 96.823 % | 3.3755 |
| `q4_k_m` | 0.013442 | 0.4158 | 2.0707 | 96.035 % | 3.3741 |
| `q4_k_m`, first recipe | **0.022777, missed** | **0.6315, missed** | 3.6799 | **94.685 %, missed** | 3.3821 |
| Unsloth UD-Q4_K_XL, for comparison | 0.017724 | 0.5986 | 2.2648 | 95.430 % | 3.3873 |
| ggml-org Q4_K_M, for comparison | 0.022687 | 0.6836 | 2.4420 | 94.666 % | 3.3826 |

- Our `q8_0` and `q4_k_m` are within all four limits, and closer to the lossless
  file than both public Q4 files in every column. The limits are for our own files;
  the public ones are not judged by them. By the same figures Unsloth's file would
  be over the mean KL, and ggml-org's over everything but the perplexity.
- Repeats give the same figures, digit for digit. What varies is the path through
  the engine: another attention kernel or a very small batch moves the lossless
  file by a mean KL of 0.004 to 0.005 and changes about 2 % of the best tokens.
- `q8_0` is at about twice that ordinary variation, `q4_k_m` at under three times.
- The single largest KL is reported without a limit. It is mostly chance: on another
  text the lossless file reached 3.94 against itself with flash attention off. On
  this text it is higher for every quantized file than in any control.
- **Two perplexities for the lossless file.** 3.3718 is computed from the full
  output. 3.3705 is computed from the stored reference, which keeps
  log-probabilities in 16-bit steps and cuts off everything more than 16 below
  the best one, so very unlikely words look slightly likelier. The limit is 1 %
  above 3.3718. With 3.3705 it would be 3.4042, and every file here stays below
  that too.

**Where the limits come from.** The owner set all four on 2026-12-24
([decision](https://github.com/robertelee78/hf2q/issues/1015#issuecomment-8058941364)).

The first three are older. Their controls ran on 2026-12-23 at 16:45 to 16:47.
They were written down at 16:48: three times the largest control mean,
three points below the lowest control and 1 % above the perplexity. `q8_0` and
the first `q4_k_m` ran at 22:21. The factors are judgement, not statistics, and
they were chosen when results of the same files on another text were known; that
text predicted that the first `q4_k_m` would miss. They were not changed
afterwards. The batch-32 control is new and would not have changed them. The new
recipe was chosen on other text and first run on this one with the limits fixed.

The fourth, 0.60 for the 99.9th percentile, is new. The owner asked for a limit on
the worst case. It is the figure of the better of the two public Q4 files on this
text, rounded. **The results of all files here were known when it was chosen**, and
it does not come from the controls.

**Confirmation on a second text.** The fourth limit was chosen with the results
known. A review therefore withheld its seal. On 2026-12-25 text, files, order and
rules were fixed and
[posted](https://github.com/robertelee78/hf2q/issues/1015#issuecomment-8059116215)
first; then every file ran once, with no change afterwards. The first three limits
follow the same derivation from new controls; the fourth is Unsloth's figure on the
same text. The text is 144,008 bytes of this repository, SHA-256
`3c2bd2e6b715627c9869f93441ef17375d2685f3f78034ae614022501061f803`; the post has
the commands to make it.

| Run | Mean KL | KL, 99.9 % | Largest KL | Same best token | Perplexity |
|---|---:|---:|---:|---:|---:|
| **Limit by the posted rule** | **0.023046** | **0.924879** | none | **93.554 %** | **4.788713** |
| Lossless | reference | | | | 4.7413 |
| Lossless, flash attention off (the largest control) | 0.007682 | | | | |
| `q8_0`: passed | 0.013237 | 0.356787 | 3.5276 | 95.491 % | 4.746958 |
| `q4_k_m`: passed | 0.019998 | 0.667929 | 3.5400 | 94.440 % | 4.750029 |
| Unsloth UD-Q4_K_XL, for comparison | 0.025616 | 0.924879 | 4.7291 | 93.860 % | 4.752525 |

This text is harder: the lossless file itself varies more on it. The owner's fixed
limits belong to the first text. If they were applied to this one, `q8_0` would
pass and `q4_k_m` would miss three of the four (mean KL, 99.9 % and best token).

## 6. Loss of the draft layer

The draft layer proposes words and the main model checks them, so its loss can
cost speed but should not change the text. Twelve requests (four code, four
prose, four with a tool call), temperature 0, thinking off, at most 500 tokens,
one conversation at a time. "Off" is the same file with the draft layer left out;
hf2q still copies repeated text from the conversation then.

| | Lossless | `q8_0` | `q4_k_m` |
|---|---:|---:|---:|
| Draft layer, size | 1.75 GB | 0.93 GB | 0.66 GB |
| Drafts accepted, code | 73.8 % | 75.8 % | 74.6 % |
| Drafts accepted, prose | 59.4 % | 61.0 % | 62.4 % |
| Drafts accepted, tool calls | 82.3 % | 84.0 % | 83.2 % |
| **Drafts accepted, all** | **69.7 %** (3,306 of 4,740) | **71.8 %** (3,522 of 4,903) | **71.5 %** (3,455 of 4,832) |
| Tokens per step, all | 3.07 | 3.21 | 3.23 |
| Same answer with the draft layer on and off | 12 of 12 | 12 of 12 | 12 of 12 |
| Tokens per second, on / off | 124 / 78 | 210 / 114 | 216 / 120 |

No loss was observed in these twelve requests. This does not isolate the effect of
quantizing the draft layer, because the main model differs too. The small differences do not mean
that the smaller files draft better: each file writes its own text (`q8_0` gave
the lossless answer in 2 of 12 requests, `q4_k_m` in 1), and twelve requests are
few. The speeds are single runs, given for orientation.

## 7. Use

| | Lossless | `q8_0` | `q4_k_m` |
|---|---|---|---|
| Picture: shapes and colours; left or right | right | right | right |
| Picture: 749201 in a normal font | right | right | right |
| Picture: 749201, first drawing, coarse pixels | **wrong** | **wrong** | **wrong** |
| Code hidden in 27,230 tokens of text | right | right | right |

These answers come from hf2q `01bbaf819` (binary SHA-256
`8d9b649f0970a48d1c5a13ecc9ef4c650d3c2ebeede6cab200780529547b0d1b`), one run per
file at temperature 0. The first drawing was replaced after its result was known. llama.cpp misread it
too, and the owner approved the normal font on 2026-12-24. The projector is the
same in all three files.

**Coding in omp 19.4.10**, same hf2q, one run per file, no repeat. Every request,
tool call, argument, tool result and answer is in
[the record](adr069-c3-qwen4-omp-record-2026-12-25.txt); only folder names and the
model's reasoning are left out.

| `scripts/omp_release_check.py qwen4` | Lossless | `q8_0` | `q4_k_m` |
|---|---|---|---|
| One agent, opening: answer without a tool | right | right | **wrong: ran `echo` in bash, then gave the right answer** |
| Turn 0: `read` the source | right | right | not run |
| Turn 1: `write` the implementation | right | right | not run |
| Turn 2: `write` four tests | right | right | not run |
| Turns 3 and 4: `bash`, run the tests and show the diff | right | right | not run |
| Turn 5: `read` a file with a code | right | right | not run |
| After a restart of hf2q: answer from the saved conversation | right, 7,145 tokens reused | right, 7,207 tokens reused | not run |
| Four agents at once, the same opening and six turns each | right, 28 of 28 | right, 28 of 28 | not run |
| **Result** | **passed** | **passed** | **failed** |

| Open task: write `stats.py` with its tests, extend it in six turns | Lossless | `q8_0` | `q4_k_m` |
|---|---|---|---|
| Tool calls | 18 | 21 | 17 |
| Its own tests | pass | pass | pass |
| Six separate checks of the final code | pass | pass | pass |

The check stops at the first wrong step, so the other steps of `q4_k_m` did not run.
Section 8 looks at that step, without establishing its cause, and has five later runs
under a rule that was fixed first. An earlier build
had passed the check with this file, with one agent, with four, and after a restart;
that run has no record that others can read.

The new `q4_k_m` costs 5.6 GB more than the first recipe. Reading is 5 to 7 %
slower, and four agents with 14,000-token prompts take about 15 % longer in
total. One agent writes no slower.

## 8. The failed opening, and the final omp check

The failed request ends with "Use no tools. Answer exactly: ...". `q4_k_m` started
a tool call instead. hf2q's prompt equals the output of Qwen's own encoder, token
for token (4,344 tokens), so the encoder is not the reason. The cause is not
established.

**A first test and its withdrawn verdict.** The
[first plan](https://github.com/robertelee78/hf2q/issues/1015#issuecomment-8059744645)
sent the same request with 100 random names. In hf2q `q4_k_m` called a tool 17
times, Unsloth's file 4 times, our first recipe and the lossless file never. By that plan
this was the fault of our recipe. The verdict is withdrawn, because the test was
not what it claimed: all 100 prompts shared their first 4,221 tokens, so they were
close to one case repeated 100 times. The same file gave 2 to 6 tool calls in llama.cpp
with four batch sizes, 19 with its flash attention off, and 6 in hf2q when it read
row by row. An earlier pass with a wrong model name in the request gave no tool call
in any file and was discarded. `q8_0` and ggml-org's file had no tool call in this
test. In hf2q the counts of the six files come from the release-check binary (section 7),
the row-by-row count from a diagnosis build of the same commit (SHA-256
`a2b43dbc97a757c1c9c76ab9b808a2c02c92406e1df9bc324890c1723009f76b`).

**The second test.** 100 openings, each with its own first line after the tool
definitions. They are not separate cases. Each has 4,347 to 4,361 tokens. The first
1,762 are the same in all: the start of the prompt and the tool definitions, which come
before the system text. After that only the first line ("Session", 12 random digits)
and the agent and folder names differ, the names at four places near the end; the
rest of the text is the same again. So the 100 vary less than 100 separate requests
would, and the counts are less certain than their number suggests.

The rule was fixed before the first run: over three readings a recipe may
have no more tool calls than Unsloth's file, or an excess within chance. It must
also meet the owner's four limits in section 5.

| Tool calls | hf2q `01bbaf819` | llama.cpp | llama.cpp, flash attention off | Together |
|---|---:|---:|---:|---:|
| `q4_k_m` | 3 of 100 | 3 of 100 | 3 of 100 | **9 of 300** |
| Unsloth UD-Q4_K_XL | 4 of 100 | 8 of 100 | 10 of 100 | **22 of 300** |
| `q4_k_m`, first recipe | 0 of 100 | 0 of 100 | 0 of 100 | 0 of 300 |
| Lossless | 0 of 87 | 0 of 100 | 0 of 100 | 0 of 287 |

- `q4_k_m` passes with fewer tool calls than Unsloth's file. The part of the rule about
  an excess within chance was not used, and it is not part of the owner's rule. It still calls a tool in about 3 of 100 such openings, and the
  lossless file in none.
- The hf2q run of the lossless file ended at its time limit after 87 openings.
- The first recipe does better here, but it misses three of the four loss limits. It is
  not closer to the original either. The mean log score of the right start minus that
  of a tool call, in hf2q, is at least 10.2 for it, 6.5 for the lossless file (87
  openings), at least 6.1 for `q4_k_m` and 3.2 for Unsloth. "At least": only the 40
  best first tokens were recorded, and the tool call was not among them in 4 openings
  of the first recipe and in 1 of `q4_k_m`. There the 40th score took its place.
- While looking for the cause, a one-sided rounding in long windows of hf2q was found
  and removed (ADR-069, amendment of 2026-12-25). It is not shown to change this
  result: `q4_k_m` had 0 of 100 with a first version of that change and 3 of 100 with the
  final one. The first version read row by row had 1 in 73, where the time limit ended
  the run. The cause of the wrong tool calls is not established.

**Which hf2q ran the openings.** The second test used diagnosis builds, not the binary of
the release check. They have extra code that is switched on by environment variables. In
the runs of this table only `Q4DIAG_LOGITS` was set, which writes down the 40 best first
tokens. The exploratory run of 73 openings, with the build of the second line, also had
`Q4DIAG_SMALL=lxa`, which reads products, experts and attention row by row.

| Result | Diagnosis build of | SHA-256 |
|---|---|---|
| The hf2q column of the table above | `01bbaf819` | `c2fbe954c4bf0d28c1276264c833e2c7e3758b25c6b56dc7eee39b6df5fe00fc` |
| 0 of 100, first version of the change | `01bbaf819` with that change | `4254d50a5bc68e50b3162b1bc4342629f3bf41cece6fab1993b42040d3cdda9a` |
| 3 of 100, final version | `835596bb4` | `81601e3bda0bee93d9d697d9ba3783f6ea0336c4585059e216c9fd49beaf3313` |

None of the three was compared with a normal build of its commit. An earlier diagnosis
build of `01bbaf819` with the same switch (SHA-256
`cc39b2217268c0b59ad7849fa0d4c7da7e92ab4abf7632cf955631489810e4f1`) was: in the first
test it gave the same 404 answers as the release-check binary, word for word (four
files, the failed request and 100 names each).

**The omp release check with five beginnings.** Rule, fixed before the first run: the
complete check runs once for each of five beginnings, and all five must pass. Build
`835596bb4` (binary SHA-256
`b0b5a1213cdad5cea3bf2c968194ea279b3d27bead86bea08c711f7688516c28`), `q4_k_m` as in
section 1.

| Beginning | Picture | One agent, 7 turns | Four agents, 28 turns | After a restart | Result |
|---|---|---|---|---|---|
| omp's own system prompt | right | right | right | right | passed |
| one about a payments service in front | right | right | right | right | passed |
| one about a weather station in front | right | right | right | right | passed |
| one about the repository in front | right | right | right | right | passed |
| one in German and English in front | right | right | right | right | passed |

These are 25 openings and 150 task turns. With a rate of 3 in 100, 25 openings can pass
by luck about half of the time; this is a rough figure, because the openings resemble each
other. The five runs show that the whole task works, not
that the wrong tool call is gone. The failed run of section 7 stays on record.
[The record](adr069-c3-qwen4-omp-record-2026-12-25.txt) has every turn (part D) and
the number of every opening that went wrong (part E).


## 9. Limits of this evidence

- The loss was measured on two texts of 32,768 tokens each, in llama.cpp and not in hf2q.
- One of the four limits was chosen after the results were known; the second text
  confirms it by a rule fixed beforehand. The first recipe
  stays recorded as not passed.
- The readers, the byte comparison and the request script are not in the
  repository. The commands above and the hashes are.
