# ADR-070 C3: accuracy of the Inkling 2 Mini files hf2q makes

Measured 2026-12-25 and 2026-12-26 on an M5 Ultra. Refs #1065.

## Result

All three files pass the four limits. The tasks the owner asked for besides (below) have not been run yet.

| | Limit | `q4_k_m` | `nvfp4` | `q8_0` |
|---|---:|---:|---:|---:|
| Size | | 15.7 GB | 17.6 GB | 27.8 GB |
| Same most likely token | at least 94.85 % | 96.505 % | 98.143 % | 98.106 % |
| Mean KL | at most 0.0151 | 0.012725 | 0.004210 | 0.004154 |
| Perplexity, ratio to the reference | at most 1.01 | 1.007135 | 1.002512 | 1.000750 |
| KL, 99.9th percentile | at most 0.60 | 0.483515 | 0.208734 | 0.210759 |
| Largest single KL | none | 1.308097 | 1.262299 | 1.321132 |

`q8_0` is 10 GB larger than `nvfp4` and no better in this test, because most
experts have only 4 bits in the source.

## Method

- Reference: the source weights, converted by llama.cpp 5c9cd370's own converter
  without hf2q code. All expert values and all other text tensors equal the
  source.
- Program: `llama-perplexity --kl-divergence` of the same llama.cpp build, on 16
  passages of 2,048 tokens of code and documentation. Every file saw the same
  text (SHA-256 `ffbe07d5…`) and was measured once.
- The owner fixed the limits on 2026-12-25, before any of these files was
  measured against this reference.
- Order: first the reference against itself, then the files. The files were
  measured only if every control stayed within a third of the KL limit (0.0050)
  and changed at most 3 in 100 tokens.

## The reference against itself

| Control | Same most likely token | Mean KL | KL, 99.9th percentile | Largest KL |
|---|---:|---:|---:|---:|
| Repeat | 99.988 % | 0.000000 | 0.000050 | 0.000063 |
| Physical batch 128 | 99.187 % | 0.001474 | 0.089927 | 1.270875 |
| Physical batch 2,048 | 99.523 % | 0.001031 | 0.080544 | 0.953404 |
| Physical batch 32 | 99.187 % | 0.001474 | 0.089927 | 1.270875 |

Batch 32 gave the same numbers as batch 128, so it adds no further check. The
largest single KL is about as high here as for the files, so it says little about
them.

## Values

Every text tensor was read with ggml and compared with the reference. The table
gives the relative L2 error of the rounded tensors, by kind of tensor and for the
worst single tensor.

| Type | By kind of tensor | Worst single tensor |
|---|---:|---:|
| Q4_K, in `q4_k_m` | 7.2 to 7.8 % | 8.1 %, `blk.12.attn_rel` |
| Q8_0, in `q4_k_m` | 0.54 to 0.56 % | 0.56 % |
| Q8_0, in `nvfp4` and `q8_0` | 0.54 to 0.64 % | 0.71 %, `blk.12.attn_rel` |

All other text tensors are equal. `q4_k_m` and `nvfp4` have every tensor of the
reference. `q8_0` leaves out 40 small scale tensors on purpose: their factors are
multiplied into the expert weights before rounding. The projector and the drafter
were not part of this check.

## Real use

hf2q 17cb65454, drafting on, one run each.

| | `q4_k_m` | `nvfp4` | `q8_0` |
|---|---|---|---|
| omp release check: picture, six coding turns alone, the same by four agents, restart, one more turn | pass | pass | pass |
| Three more pictures: shapes and colours, a number, left or right | 3 of 3 right | 3 of 3 right | 3 of 3 right |
| Code hidden in 100,000 characters (32,171 tokens) | found | found | found |

## Tasks

Each file, and the source weights without rounding as the control, runs the same 768 items
once: temperature 0, reasoning off, drafting on, one file loaded at a time.

| Items | Number | An item passes when |
|---|---:|---|
| Rust coding tasks through omp, one agent | 24 | each of six steps starts with the requested call, no call fails, only the requested file changes and all tests pass |
| The same, four agents at once | 24 | the same |
| Pictures: six digits, the digits as JSON, which colour is on the left | 288 | the answer is exactly right |
| A code hidden at 5, 50 and 95 % of 2,048, 8,192 and 131,072 tokens, and a changed copy | 432 | the answer is exactly the code |

A file passes when, compared item by item with the control, no group shows a loss in a
one-sided sign test at 5 %, and the file has at most 3 more failures than the control in
each coding group and at most 4 more in each group of pictures or codes and in their sums.
At least 18 of 24 coding tasks must pass. Five failures on one side are the first number
the sign test can tell from chance, so 4 is the largest difference that may still be chance.
The [rule](https://github.com/robertelee78/hf2q/issues/1065#issuecomment-8105764693) is fixed before the first run (SHA-256 `1af58c68…`).

**Not run yet.** The results of all three files and of the control go here.

## Speed

M5 Ultra, hf2q 17cb65454, 2026-12-26. Three rounds, each with other texts. Within a round every file got the same texts,
with and without drafting. Only a time stamp in the first line differed; it kept
earlier prompts from being reused, and the prompt lengths were equal. Each answer
was at most 160 tokens. This is a description of three runs, not a test with
repeated pairs and confidence intervals. "Reading" is prompt tokens divided by the
time to the first text, so it includes the first token.

**One agent, drafting off** (medians)

| | `q4_k_m` | `nvfp4` | `q8_0` |
|---|---:|---:|---:|
| Reading, about 1.4K to 1.7K tokens | 3,478 per s | 3,681 per s | 3,263 per s |
| Reading, about 12K to 15K tokens | 5,020 per s | 5,476 per s | 4,858 per s |
| Writing after the short prompt | 10.8 ms per token | 11.5 ms | 13.3 ms |
| Writing after the long prompt | 11.0 ms per token | 11.8 ms | 13.5 ms |

**One agent, writing with drafting on** (ms per token, one value per text). How
much drafting saves depends on the text, so there is no single figure.

| | `q4_k_m` | `nvfp4` | `q8_0` |
|---|---:|---:|---:|
| Short prompt, texts 1, 2, 3 | 9.3, 9.8, 7.0 | 7.8, 10.2, 9.3 | 10.4, 10.5, 12.3 |
| Long prompt, texts 1, 2, 3 | 7.6, 9.3, 10.2 | 6.3, 7.0, 10.1 | 12.0, 10.6, 11.2 |

**Four agents at once, drafting off** (one run per row)

| Tokens per prompt | First text of the slowest agent: `q4_k_m`, `nvfp4`, `q8_0` | ms per token: `q4_k_m`, `nvfp4`, `q8_0` |
|---|---:|---:|
| 1,151 to 1,225 | 1.66 s, 1.49 s, 1.78 s | 20.1, 19.4, 23.2 |
| 1,385 to 1,456 | 1.75 s, 1.60 s, 1.92 s | 20.7, 19.5, 24.1 |
| 1,411 to 1,734 | 1.82 s, 1.70 s, 2.08 s | 20.3, 19.6, 24.3 |
| 10,743 to 11,472 | 11.86 s, 10.96 s, 12.66 s | 36.2, 34.7, 40.9 |
| 12,244 to 12,526 | 13.00 s, 12.10 s, 13.98 s | 38.7, 37.5, 44.0 |
| 12,968 to 14,493 | 14.73 s, 13.60 s, 15.75 s | 39.1, 38.8, 44.4 |

With several agents writing hf2q does not draft, and drafting on gave about the
same times.

Two earlier sets of timings do not count. In the first, each file got other
texts. In the second, a build ran beside round 0; that round was run again.

## Memory

Process footprint on a 512 GB M5 Ultra, where hf2q chose four slots of 1,048,576
tokens. In whole GiB it was the same for all three files, in the 18 matched server
runs and in the 24 runs that do not count for speed:

| | Drafting off | Drafting on |
|---|---:|---:|
| After the start, no request | 129 GiB | 146 GiB |
| After one short request | 130 GiB | 147 GiB |
| After prompts of about 1K and 10K tokens, one and four agents | 134 GiB | 151 GiB |

Most of it comes from the slots, which hf2q sets up at full length when it starts.
Calculated from the code, for four slots:

| Part | GiB |
|---|---:|
| Keys and values of the 8 passes that see the whole context | 128.0 |
| Keys and values of the 40 passes that see 1,024 tokens | 0.6 |
| Keys and values of the drafter | 16.0 |
| Sum with drafting on | 144.6 |

The rest, and the growth during use, was not traced. The footprint
leaves out the weights, as the equal numbers for files of 15.7 and 27.8 GB show; they
need memory of their own.

## Conversion from the published source

`hf2q convert thinkingmachines/Inkling-2-Mini` on an M5 Max, main 8587deae8, into an
empty cache, so hf2q downloaded the source itself (revision `5703cc20…`; the weights are
the same as in `fcd43a42…`, only the README differs). Projector and drafter are written
with each file.

| File | Same bytes as the files measured here |
|---|---|
| `q4_k_m`, projector, drafter | yes, all three SHA-256 values are equal ([record](https://github.com/robertelee78/hf2q/issues/1065#issuecomment-8132692491)) |
| `nvfp4` | **running** |
| `q8_0` | **running** |

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `q4_k_m` | 15,721,016,064 | `74295f0120688fcf55a59ef028f9414270517965c053b7cdf1d4fe8bdcf9a914` |
| `nvfp4` | 17,633,594,112 | `e3c6c73c683002625c86298d60cb181f063b71f3b3e1472e7b5b96bcd97c586d` |
| `q8_0` | 27,825,729,984 | `f54a24944ec2d21e582ac649a9d066f45bf3bc194522d785b4906f40fd0326d2` |
| reference | 22,924,076,096 | `165ea1ca450e7acd3a2a9db6b17002faf5e1c49f14d06067ebf735394bbbdeb5` |

## What this does not show

- The limits were not chosen blind. Older runs against a reference from an
  unsaved build were known: 96.53, 97.95 and 98.05 % same most likely token,
  mean KL 0.0128, 0.0046 and 0.0045, 99.9th percentile 0.42, 0.23 and 0.20
  (`q4_k_m`, ggml-org's NVFP4 file, `q8_0`).
- The perplexity ratio is taken against stored, rounded scores. The reference
  against itself already reads 1.0014, so the ratio is slightly strict.
- The loss is measured on one text and in llama.cpp, not in hf2q.
- `hf2q convert` does not make Q5_K_M and Q6_K for Inkling in v0.1.40; they are work for
  v0.1.41 ([owner decision](https://github.com/robertelee78/hf2q/issues/1065#issuecomment-8134064927)).
  Earlier test versions of both, made another way, are recorded on #1065.
- An older coding task with `q4_k_m` (build 5f8c5b424) failed once: in the picture turn
  the model did not trust a coarse drawing of a number and ran into the 90 s limit. For
  the second run the picture was replaced by an ordinary screenshot and the limit raised
  to 150 s; it passed. One start of that run was cut off by our job queue and repeated.
  In the check above `q4_k_m` read the coarse number correctly.
- ADR-070 B3 froze a much stricter number for changed arithmetic: a mean KL of at most
  0.00025. These files miss it, and so did the earlier test versions of Q8_0, Q6_K, Q5_K_M
  and Q4_K_M. The reference read in other batch sizes differs from itself by 0.0010 to
  0.0015 here. On 2026-12-26 the owner decided that for these three files the four limits
  and the tasks count instead. The tasks have not been run yet.
- B3's speed test with repeated pairs and 95 % intervals was not run on these files. The
  speed above comes from three rounds, with a build from before the later Inkling speed work.
- No quantizer was changed for these files, but no other model was converted again to show
  that it still comes out the same.
