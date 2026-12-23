//! G5 route parity against the converted G4 verifier, not against another
//! batching plan. Each control has its own G3 cache; only the independent
//! single-slot graph's weights and scratch are reused between controls.

use super::super::cache::flash1017::Snapshot;
use super::*;
use crate::core::split_artifact::resolve_split_bundle;
use std::{fs, mem, path::{Path, PathBuf}};

mod encode;
mod seed;

const ROWS: usize = 14;
const VOCAB: usize = 64;

struct Proof<'a> {
    joint: Flash1017,
    solo: &'a mut Flash1017,
    controls: Vec<Cache>,
    images: [Vec<u8>; 2],
}

impl Proof<'_> {
    // Include nonmembers, poisoned state, the exact token ledger, all rings,
    // completed KV/index rows and any pending half of a ratio-two group.
    fn check_caches(&mut self) -> Result<()> {
        let [actual, expected] = &mut self.images;
        for (slot, control) in self.controls.iter().enumerate() {
            let lane = self.joint.cache_at(slot)?;
            ensure!(
                lane.position() == control.position()
                    && lane.progress() == control.progress()
                    && lane.mapped_history() == control.mapped_history(),
                "slot {slot} cursor or Engram history differs from solo"
            );
            actual.clear();
            expected.clear();
            lane.write_image(&mut *actual)?;
            control.write_image(&mut *expected)?;
            ensure!(
                actual == expected,
                "slot {slot} cache image differs from solo"
            );
        }
        Ok(())
    }

    fn step(&mut self, lanes: &[(usize, &[u32])]) -> Result<()> {
        let outputs = self
            .joint
            .forward_batch(lanes)
            .with_context(|| format!("joint append {lanes:?}"))?;
        self.compare(lanes.iter().map(|&(id, ids)| (id, ids, &[][..])), outputs)
    }

    fn mixed_step(&mut self, lanes: &[(usize, &[u32], &[ImageSpan])]) -> Result<()> {
        let outputs = self.joint.forward_batch_vision(lanes)?;
        self.compare(lanes.iter().copied(), outputs)
    }

    fn compare<'a>(
        &mut self,
        lanes: impl ExactSizeIterator<Item = (usize, &'a [u32], &'a [ImageSpan])>,
        outputs: Vec<MlxBuffer>,
    ) -> Result<()> {
        ensure!(outputs.len() == lanes.len(), "missing or extra lane logits");
        for ((slot, tokens, images), output) in lanes.zip(outputs) {
            let control = &mut self.controls[slot];
            let start = control.position();
            mem::swap(self.solo.cache(), control);
            let reference = if images.is_empty() {
                self.solo.forward(tokens)
            } else {
                self.solo
                    .forward_vision_with_taps(tokens, images)
                    .map(|(logits, _)| logits)
            };
            mem::swap(self.solo.cache(), control);
            let reference = reference.with_context(|| format!("solo slot {slot} at {start}"))?;
            let end = start + tokens.len();
            ensure!(
                control.position() == end
                    && control.progress()
                        == (Progress {
                            decoder: end,
                            draft: 0
                        }),
                "incorrect solo progress in slot {slot}"
            );
            let shape = [tokens.len(), VOCAB];
            ensure!(
                output.shape() == shape && reference.shape() == shape,
                "wrong logits extent in slot {slot} at {start}"
            );
            let actual = output.as_logical_slice::<f32>()?;
            let expected = reference.as_logical_slice::<f32>()?;
            for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                ensure!(
                    a.is_finite() && a.to_bits() == b.to_bits(),
                    "slot {slot} position {} logit {}: joint {a:?}, solo {b:?}",
                    start + i / VOCAB,
                    i % VOCAB
                );
            }
        }
        self.check_caches()
    }

    fn reject(&mut self, lanes: &[(usize, &[u32])]) -> Result<()> {
        ensure!(
            self.joint.forward_batch(lanes).is_err(),
            "accepted invalid batch {lanes:?}"
        );
        self.check_caches()
    }

    fn anchor(&mut self, slot: usize) -> Result<(Snapshot, Snapshot)> {
        Ok((
            self.joint.cache_at(slot)?.snapshot()?,
            self.controls[slot].snapshot()?,
        ))
    }

    fn restore(&mut self, slot: usize, anchors: &(Snapshot, Snapshot)) -> Result<()> {
        self.joint.cache_at(slot)?.restore(&anchors.0)?;
        self.controls[slot].restore(&anchors.1)?;
        Ok(())
    }

    fn two_slots(&mut self, a: &[u32; 8], b: &[u32; 8]) -> Result<()> {
        // Keep G4's [3,2,3] on slot zero while its peer follows [4,3,1].
        self.step(&[(1, &b[..4]), (0, &a[..3])])?;
        self.step(&[(0, &a[3..5]), (1, &b[4..7])])?;
        self.step(&[(1, &b[7..]), (0, &a[5..])])?;
        self.step(&[(0, &[13]), (1, &[39])])
    }

    fn mixed_slots(&mut self, a: &[u32; 8], b: &[u32; 8], images: &[ImageSpan]) -> Result<()> {
        // The image is on a nonzero slot with a text-only neighbor. A bad
        // second lane must not advance, poison or alter the first lane.
        ensure!(self
            .joint
            .forward_batch_vision(&[(0, &b[..4], &[]), (1, &b[..3], images)])
            .is_err());
        self.check_caches()?;
        self.mixed_step(&[(1, &a[..3], images), (0, &b[..4], &[])])?;
        let history = self.joint.cache_at(1)?.mapped_history();
        ensure!(!history.is_empty() && history.iter().all(|&id| id == -1));
        self.mixed_step(&[(0, &b[4..7], &[]), (1, &a[3..5], images)])?;
        let history = self.joint.cache_at(1)?.mapped_history();
        ensure!(history[0] >= 0 && history[1] == -1);
        self.mixed_step(&[(1, &a[5..], images), (0, &b[7..], &[])])?;
        self.step(&[(0, &[13]), (1, &[39])])
    }

    fn four_slots(&mut self, a: &[u32; 8], b: &[u32; 8], window: usize) -> Result<()> {
        let c = a.map(|id| id ^ 19);
        let d = b.map(|id| id ^ 25);
        let empty = self.anchor(2)?;
        // Both requests fit the context; only the graph's row budget fails.
        self.reject(&[(2, &[7; ROWS + 1])])?;
        self.reject(&[(1, &b[..7]), (3, &d[..])])?;
        self.step(&[(2, &c[..4]), (0, &a[..3]), (3, &d[..5]), (1, &b[..2])])?;
        self.step(&[(3, &d[5..]), (1, &b[2..6]), (0, &a[3..5]), (2, &c[4..7])])?;

        // Unequal positions 5/6/7/8. Replay the same decode with exactly the
        // same prefixes in a different order, then decode a common token.
        let prefill = (0..4)
            .map(|slot| self.anchor(slot))
            .collect::<Result<Vec<_>>>()?;
        let mut decode: [(usize, &[u32]); 4] = [(3, &[9]), (1, &[17]), (0, &[33]), (2, &[8])];
        self.step(&decode)?;
        for (slot, anchors) in prefill.iter().enumerate() {
            self.restore(slot, anchors)?;
        }
        self.check_caches()?;
        decode.reverse();
        self.step(&decode)?;
        self.step(&[(1, &[21]), (3, &[21]), (2, &[21]), (0, &[21])])?;

        // Reject a bad later lane without publishing or poisoning valid peers.
        self.reject(&[])?;
        self.reject(&[(0, &[3]), (4, &[10])])?;
        self.reject(&[(1, &[5]), (3, &[])])?;
        self.reject(&[(3, &[6]), (2, &[7]), (3, &[8])])?;
        self.reject(&[(2, &[13]), (0, &[4, VOCAB as u32])])?;
        self.step(&[(3, &[11]), (1, &[13, 14, 15])])?;

        // Rewind just one pending pair and reset a different lane to zero.
        // The other two must continue without losing their mixed-step state.
        ensure!(self.joint.cache_at(1)?.restore(&prefill[0].0).is_err());
        self.restore(0, &prefill[0])?;
        self.restore(2, &empty)?;
        self.check_caches()?;
        self.step(&[(2, &d[..4]), (3, &[49]), (0, &[4, 5, 6]), (1, &[24])])?;

        // Frozen B3 has 16 positions, not a 128-row window's worth. Use its
        // real context edge; a longer conversion also visits 127/128/129.
        let context = self.controls[3].plan().context();
        let edge = (context - 1).min(window - 1);
        while self.controls[3].position() < edge {
            let rows = (edge - self.controls[3].position()).min(a.len());
            self.step(&[(3, &a[..rows])])?;
        }
        self.reject(&[(0, &[12]), (3, &b[..context - edge + 1])])?;
        for _ in edge..context {
            self.step(&[(2, &[9]), (0, &[13]), (3, &[7]), (1, &[31])])?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires Metal and the converted B3 main from scripts/adr066_replay/main.py prepare"]
fn converted_joint_routes_match_solo() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF2Q_G4_REPLAY").context("set HF2Q_G4_REPLAY")?);
    joint_proof(&root, &[])
}

#[test]
#[ignore = "requires Metal and the converted B3 vision model from scripts/adr066_replay/mixed.py prepare"]
fn converted_mixed_joint_routes_match_solo() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF2Q_V3_REPLAY").context("set HF2Q_V3_REPLAY")?);
    joint_proof(&root, &[tests::b3_image(&root)?])
}

fn joint_proof(root: &Path, images: &[ImageSpan]) -> Result<()> {
    let bundle =
        resolve_split_bundle(&root.join("model.hf2q.json"))?.context("missing B3 publication")?;
    let tokens: [u32; 8] = serde_json::from_slice(&fs::read(root.join("tokens.json"))?)?;
    let other = tokens.map(|id| id ^ 43);
    let text = &bundle.manifest().text;
    ensure!(text.embedding_length == 1024, "expected synthetic B3 main");
    let gguf = GgufFile::open(bundle.first_shard_path())?;
    let cfg = Deepseek4Config::from_gguf(&gguf)?;
    let window = cfg.sliding_window as usize;
    let context = (cfg.max_position_embeddings as usize).min(window + 2);
    ensure!(
        cfg.vocab_size as usize == VOCAB && cfg.num_hidden_layers == 8 && context >= 16,
        "unexpected B3 geometry"
    );
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing Engram")?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    for flash_attention in [false, true] {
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
            flash_attention,
            stored_dense: false,
            output_head: OutputHead::AsLoaded,
            draft: DraftPolicy::Disabled,
        };
        let load = || {
            Flash1017::load(
                GgufFile::open(bundle.first_shard_path())?,
                GpuContext::new()?,
                identity,
                context,
                ROWS,
                Default::default(),
            )
        };
        let mut solo = load()?;
        let counts: &[usize] = if images.is_empty() { &[2, 4] } else { &[2] };
        for &count in counts {
            let mut joint = load()?;
            joint.provision_slots(count)?;
            let controls = (0..count)
                .map(|_| Cache::allocate(solo.ctx.device(), solo.cfg.clone(), context, identity))
                .collect::<Result<Vec<_>>>()?;
            let mut proof = Proof {
                joint,
                solo: &mut solo,
                controls,
                images: Default::default(),
            };
            if !images.is_empty() {
                proof.mixed_slots(&tokens, &other, images)
            } else if count == 2 {
                proof.two_slots(&tokens, &other)
            } else {
                proof.four_slots(&tokens, &other, window)
            }
            .with_context(|| {
                format!("G5 slots={count} flash={flash_attention} context={context}")
            })?;
        }
    }
    Ok(())
}
