# ADR-070 C3: accuracy of the Inkling 2 Mini files hf2q makes

Measured 2026-12-25 and 2026-12-26 on an M5 Ultra. Refs #1065.

## Result

All three files pass the four limits.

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

Every tensor was read with ggml and compared with the reference. Relative error:
Q4_K 7.2 to 7.8 %, Q8_0 0.5 to 0.6 %. Everything else is equal and no tensor is
missing.

## Real use

hf2q 17cb65454, drafting on, one run each.

| | `q4_k_m` | `nvfp4` | `q8_0` |
|---|---|---|---|
| omp release check: picture, six coding turns alone, the same by four agents, restart, one more turn | pass | pass | pass |
| Three more pictures: shapes and colours, a number, left or right | 3 of 3 right | 3 of 3 right | 3 of 3 right |
| Code hidden in 100,000 characters (32,171 tokens) | found | found | found |

## Speed

M5 Ultra, hf2q 17cb65454, 2026-12-26. Three rounds, each with other texts. Within a round every file got the same
prompts, with and without drafting, and nothing was reused from earlier prompts.
Each answer was at most 160 tokens.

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
tokens. It was the same for all three files in all 36 server
runs:

| | Drafting off | Drafting on |
|---|---:|---:|
| After the start, no request | 129 GiB | 146 GiB |
| After one short request | 130 GiB | 147 GiB |
| After prompts of about 1K and 10K tokens, one and four agents | 134 GiB | 151 GiB |

This memory comes from the slots, not from the file: hf2q sets up all four at
full length when it starts. By the code they take 144.6 GiB with drafting on.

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
- Q5_K_M and Q6_K were not made. Whether they are offered is not decided.
