# ADR-070 C3: accuracy of the Inkling 2 Mini files hf2q makes

Measured 2026-12-25 on an M5 Ultra. Refs #1065.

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
- Real use (coding, pictures, long text), speed and memory are measured
  separately and recorded on #1065.
