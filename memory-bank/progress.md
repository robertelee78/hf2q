# progress

## AWA projects, tasks and milestones; references do not prove delivery

- project: [https://github.com/users/robertelee78/projects/70](https://github.com/users/robertelee78/projects/70)
- project: [https://github.com/users/robertelee78/projects/60](https://github.com/users/robertelee78/projects/60)
- task: [https://github.com/robertelee78/hf2q/issues/495](https://github.com/robertelee78/hf2q/issues/495)
- milestone: [https://github.com/robertelee78/hf2q/milestone/6](https://github.com/robertelee78/hf2q/milestone/6)

## Validated ADR-066 implementation boundaries

- C1: experimental V4.1 base-text conversion landed in `52a5f713302a1d7cfdd003a7b37d4fabe654bc67` ([delivery evidence](https://github.com/robertelee78/hf2q/issues/613#issuecomment-7542682116)). Fifteen new conversion cases and focused caller/regression checks passed; `convert_integration` had 16 passes and one existing ignored case. This does not qualify V4.1 inference or serving.
- B3: the official-graph CPU oracle landed in `0f7598388651c18af0af793b1a8c7fa3716bba10` ([delivery evidence](https://github.com/robertelee78/hf2q/issues/576#issuecomment-7542858011)). Seventeen tests and nine isolated eight-token main/DSpark/vision runs passed; unperturbed pairs were byte-identical. `docs/research/adr066-oracle-calibration-summary.json`, SHA-256 `7ffa0f34973584b2a0de3a359b6189b754aab6c8dfb3b7a261ba05cedfad8c87`, retains DSpark/vision decision disagreements. It is not a B6 threshold freeze or trained-model quality result.
- E4: span-aware native V4.1 tokenization landed in `5eb418fcf2284687867034008a5951ee9d531b28` ([PR](https://github.com/robertelee78/hf2q/pull/936)). Fifty encoder/tokenizer tests and two full-vocabulary consumer cases passed; all five ordinary golden token vectors/counts were preserved. Legacy 0731 encoder/tokenizer checks had ten passes and three existing model-dependent ignored cases. This does not enable V4.1 serving.
- Native `0.26.0` ([release](https://github.com/robertelee78/mlx-native/releases/tag/v0.26.0)) is published from `04c6829da0e1186355f9a9d82ad557b9854d286b`; archive SHA-256 `97aba77f13e8b8bd0959aec53aa2aa947dc8ebd0b877f4326bd9103ac7fe28f9` was independently matched to crates.io bytes. Exact-archive consumer checks had 34 passes in each precompiled/runtime mode. The two routing-witness ops and four selection shaders are byte-identical to `0.24.0`; model and serving qualification are not inherited.

- C6 source `8c18b0f47d446ada587e69e5cd994a36fb39bda2` adds five IQ conversion codecs against peer `74bca3950054eed1795f525cb9cf06bfe796492d`; the 29-fixture manifest SHA-256 is `7666b50c47f01f699a4243ea8dfb25675c4a3d6d07f056063ad13cdf5763c3f8`. Eight codec/conversion edge tests and the focused quantization, imatrix, GGUF-reader, and conversion caller checks passed. Fixture-only peak RSS was 28,033,024 bytes; this does not qualify full-model memory use or native inference support for the new formats.
