# progress

## AWA projects, tasks and milestones; references do not prove delivery

- project: [https://github.com/users/robertelee78/projects/70](https://github.com/users/robertelee78/projects/70)
- project: [https://github.com/users/robertelee78/projects/60](https://github.com/users/robertelee78/projects/60)
- task: [https://github.com/robertelee78/hf2q/issues/495](https://github.com/robertelee78/hf2q/issues/495)
- milestone: [https://github.com/robertelee78/hf2q/milestone/6](https://github.com/robertelee78/hf2q/milestone/6)

## Validated ADR-066 implementation boundaries

- C1: experimental V4.1 base-text conversion landed in `52a5f713302a1d7cfdd003a7b37d4fabe654bc67` ([delivery evidence](https://github.com/robertelee78/hf2q/issues/613#issuecomment-7542682116)). Fifteen new conversion cases and focused caller/regression checks passed; `convert_integration` had 16 passes and one existing ignored case. This does not qualify V4.1 inference or serving.
- B3: the official-graph CPU oracle landed in `0f7598388651c18af0af793b1a8c7fa3716bba10` ([delivery evidence](https://github.com/robertelee78/hf2q/issues/576#issuecomment-7542858011)). Seventeen tests and nine isolated eight-token main/DSpark/vision runs passed; unperturbed pairs were byte-identical. `docs/research/adr066-oracle-calibration-summary.json`, SHA-256 `7ffa0f34973584b2a0de3a359b6189b754aab6c8dfb3b7a261ba05cedfad8c87`, retains DSpark/vision decision disagreements. It is not a B6 threshold freeze or trained-model quality result.
