use super::super::dspark::{load_converted_b3, TokenMapIdentity};
use super::*;
use crate::core::split_artifact::resolve_split_bundle;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

// Reconstruct the fixture vocabulary independently of both GGUF headers.
fn token_map() -> TokenMapIdentity {
    let lower: Vec<_> = ('a'..='z')
        .map(|c| c.to_string())
        .chain(('a'..='f').map(|c| format!("a{c}")))
        .collect();
    let words: Vec<_> = lower
        .iter()
        .cloned()
        .chain(lower.iter().map(|w| w.to_uppercase()))
        .collect();
    let merges: Vec<_> = words
        .iter()
        .filter(|w| w.len() == 2)
        .map(|w| format!("{} {}", &w[..1], &w[1..]))
        .collect();
    let digest = |bytes: Vec<u8>| hex::encode(Sha256::digest(bytes));
    TokenMapIdentity {
        tokens_sha256: digest(serde_json::to_vec(&words).unwrap()),
        token_types_sha256: digest(serde_json::to_vec(&vec![1; 64]).unwrap()),
        merges_sha256: digest(serde_json::to_vec(&merges).unwrap()),
    }
}

pub(crate) fn fixture(
    root: &std::path::Path,
    bound: bool,
) -> Result<(
    Flash1017,
    Arc<super::super::dspark::DsparkWeights>,
    [u32; 8],
)> {
    let target = root.join("model.hf2q.json");
    let bundle = resolve_split_bundle(&target)?.context("missing B3 publication")?;
    let [companion] = bundle.manifest().companions.as_slice() else {
        anyhow::bail!("expected a single B3 companion")
    };
    let path = bundle.generation_dir().join(&companion.file.name);
    let tokens: [u32; 8] = serde_json::from_slice(&fs::read(root.join("tokens.json"))?)?;
    let ctx = GpuContext::new()?;
    let weights = Arc::new(load_converted_b3(
        &target,
        &path,
        ctx.device().clone(),
        token_map(),
        12,
        2,
    )?);
    let text = &bundle.manifest().text;
    let gguf = GgufFile::open(bundle.first_shard_path())?;
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing Engram")?;
    let identity = CacheIdentity {
        glp_sha256: None,
        graft_sha256: None,
        model_sha256: hex::decode(&text.identity_sha256)?
            .try_into()
            .expect("SHA-256"),
        engram_sha256: hex::decode(&text.shards[table.shard_index].sha256)?
            .try_into()
            .expect("SHA-256"),
        replay: ReplayPolicy::Exact,
        attention: AttentionPrecision::Bf16,
        flash_attention: false,
        stored_dense: false,
        output_head: OutputHead::AsLoaded,
        draft: if bound {
            DraftPolicy::Dspark {
                artifact_sha256: hex::decode(&companion.file.sha256)?
                    .try_into()
                    .expect("SHA-256"),
                exact_rows: true,
                adaptive: false,
                depth: 2,
            }
        } else {
            DraftPolicy::Disabled
        },
    };
    let model = Flash1017::load(gguf, ctx, identity, 16, tokens.len(), Default::default())?;
    Ok((model, weights, tokens))
}

#[test]
#[ignore = "requires Metal and scripts/adr066_replay/dspark.py prepare; run compare on the resulting traces"]
fn converted_dspark_forward() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF2Q_D2_REPLAY").context("set HF2Q_D2_REPLAY")?);
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, weights, tokens) = fixture(&root, false)?;
    let empty = model.cache().snapshot()?;
    for (name, plan) in [
        ("serial", &[1usize; 8][..]),
        ("one_shot", &[8][..]),
        ("chunked", &[3, 2, 3][..]),
    ] {
        let mut draft = Draft::new(&model, weights.clone())?;
        for &count in plan {
            let start = model.cache().position();
            let (_, taps) = trace::capture_main(
                &mut model,
                &tokens[start..start + count],
                &root.join(format!("{name}-{start}.safetensors")),
                Flash1017::forward_with_taps,
            )?;
            ensure!(model.cache().position() == start + count, "target cursor");
            for row in 0..count {
                let pos = start + row;
                let output = trace::capture_draft(
                    &root.join(format!("{name}-draft-{pos}.safetensors")),
                    || draft.forward(&mut model, &taps, row..row + 1, tokens[pos]),
                )
                .with_context(|| format!("{name} position {pos}"))?;
                ensure!(output.is_none() == (pos == 0), "only position zero seeds");
                if let Some(output) = output {
                    ensure!(
                        output.ids.shape() == [3]
                            && output.ids.as_logical_slice::<i32>()?[0] == tokens[pos] as i32
                            && output.logits.shape() == [2, 64]
                            && output.confidence.shape() == [2],
                        "DSpark block layout"
                    );
                }
                ensure!(
                    draft
                        .forward(&mut model, &taps, row..row + 1, tokens[pos])
                        .is_err(),
                    "duplicate main row accepted"
                );
            }
            if name == "one_shot" {
                let mut bulk = Draft::new(&model, weights.clone())?;
                ensure!(
                    bulk.forward(&mut model, &taps, 0..7, tokens[6])?.is_none(),
                    "prefill generated a draft"
                );
                let last = bulk
                    .forward(&mut model, &taps, 7..8, tokens[7])?
                    .context("missing draft")?;
                let bytes = fs::read(root.join("one_shot-draft-7.safetensors"))?;
                let serial = safetensors::SafeTensors::deserialize(&bytes)?;
                ensure!(
                    serial.tensor("logits")?.data()
                        == bytemuck::cast_slice::<f32, u8>(last.logits.as_logical_slice::<f32>()?),
                    "bulk seed changed logits"
                );
            }
        }
        model.cache().restore(&empty)?;
    }
    Ok(())
}

impl Draft {
    pub(crate) fn check_proposal_scratch(&self, model: &mut Flash1017) -> Result<DraftBlock> {
        use super::super::forward_support::POISON_SCRATCH;

        let pool = model
            .proposal_pool
            .take()
            .context("missing proposal pool")?;
        let control = self.propose(model, 3476)?;
        model.proposal_pool = Some(pool);
        POISON_SCRATCH.set(true);
        let held = self.propose(model, 3476);
        POISON_SCRATCH.set(false);
        let held = held?;
        let pool = model.proposal_pool.as_ref().unwrap();
        assert!(pool.free_bytes() > 0);
        let retained = pool.free_bytes();
        // A second anchor must not overwrite any still-live part of the first.
        let _other = self.propose(model, 477)?;
        assert_eq!(model.proposal_pool.as_ref().unwrap().free_bytes(), retained);
        let _ = self.predict(model, 477, None)?;
        let peak = model.proposal_pool.as_ref().unwrap().free_bytes();
        POISON_SCRATCH.set(true);
        let prediction = self.predict(model, 3476, None);
        POISON_SCRATCH.set(false);
        let (ids, confidence, _) = prediction?;
        let _ = self.predict(model, 477, None)?;
        assert_eq!(model.proposal_pool.as_ref().unwrap().free_bytes(), peak);
        for (got, expected) in [
            (&ids, &control.ids),
            (&confidence, &control.confidence),
            (&held.ids, &control.ids),
            (&held.logits, &control.logits),
            (&held.confidence, &control.confidence),
        ] {
            assert_eq!(got.as_slice::<u8>()?, expected.as_slice::<u8>()?);
        }
        Ok(held)
    }
}
