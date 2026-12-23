//! Independent ADR-069 B2 states, not model execution or numerical parity.
//! Each schedule owns its own recurrent states, including F32 chunk rounding.
use super::*;
use anyhow::{anyhow, Result};
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, path::Path};

#[derive(Deserialize)]
pub(in crate::inference::models::qwen4exp) struct Recipe {
    pub(in crate::inference::models::qwen4exp) ids: Vec<u32>,
    pub(in crate::inference::models::qwen4exp) next_id: u32,
    pub(in crate::inference::models::qwen4exp) splits: Vec<usize>,
}

type Tensors<'a> = HashMap<String, TensorView<'a>>;

fn get<'a>(data: &'a Tensors<'_>, name: &str, dtype: Dtype, shape: &[usize]) -> &'a [u8] {
    let view = &data[name];
    assert_eq!(view.dtype(), dtype, "{name}");
    assert_eq!(view.shape(), shape, "{name}");
    view.data()
}

fn integer(src: &[u8], i: usize) -> u32 {
    u32::try_from(i64::from_le_bytes(
        src[i * 8..i * 8 + 8].try_into().unwrap(),
    ))
    .unwrap()
}

fn checked(root: &Path, review: &Value, name: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(root.join(name))?;
    ensure!(
        review["artifact_sha256"][name] == format!("{:x}", Sha256::digest(&bytes)),
        "unreviewed B2 payload: {name}"
    );
    Ok(bytes)
}

pub(in crate::inference::models::qwen4exp) fn positions(
    media: &Tensors<'_>,
    recipe: &Recipe,
) -> (Vec<Token>, Vec<Token>) {
    let n = recipe.ids.len();
    let ids = get(media, "ids", Dtype::I64, &[1, n]);
    let pos = get(media, "positions", Dtype::I64, &[3, 1, n]);
    let target: Vec<_> = (0..n)
        .map(|i| {
            assert_eq!(integer(ids, i), recipe.ids[i]);
            Token {
                id: integer(ids, i),
                absolute: i as u32,
                segment: 0,
                valid: true,
                media: 0,
                rope: std::array::from_fn(|axis| integer(pos, axis * n + i)),
            }
        })
        .collect();
    let mut draft = target[1..].to_vec();
    draft.push(Token {
        id: recipe.next_id,
        absolute: n as u32,
        rope: target[n - 1].rope.map(|v| v + 1),
        valid: true,
        media: 0,
        segment: 0,
    });
    (target, draft)
}

pub(in crate::inference::models::qwen4exp) struct Capture<'a> {
    at: usize,
    planes: Vec<(Component, &'a [u8])>,
    lookback: [u32; 2],
}

impl<'a> Capture<'a> {
    pub(in crate::inference::models::qwen4exp) fn new(
        data: &'a Tensors<'_>,
        dtype: Dtype,
        at: usize,
        n: usize,
    ) -> Self {
        let state = |name: &str, kind, shape: &[usize]| {
            get(data, &format!("cache.{at}.{name}"), kind, shape)
        };
        let mut planes = Vec::new();
        for i in 0..3 {
            planes.push((
                Component::Recurrent(i),
                state(&format!("{i}.state"), Dtype::F32, &[1, 4, 8, 8]),
            ));
            planes.push((
                Component::Convolution(i),
                state(&format!("{i}.conv0"), dtype, &[1, 64, 4]),
            ));
        }
        planes.push((
            Component::PleConvolution,
            state("1.conv1", dtype, &[1, 64, 9]),
        ));
        let lookback = state("1.conv2", Dtype::I64, &[1, 2]);
        let hashes = get(data, "1.rows", Dtype::I64, &[1, n, 16]);
        planes.push((Component::PleHashes, &hashes[..at * 16 * 8]));
        for (layer, prefix, counts) in [(3, "3", "3.counts"), (4, "mtp.0", "mtp.counts")] {
            let visible = integer(get(data, counts, Dtype::I64, &[1, n]), at - 1) as usize;
            assert_eq!(visible, at);
            for (component, name, shape) in [
                (Component::Keys(layer), "keys", vec![1, 1, at, 32]),
                (Component::Values(layer), "values", vec![1, 1, at, 32]),
                (
                    Component::Pools(layer),
                    "pools",
                    vec![1, visible.div_ceil(4), 16],
                ),
                (Component::RawTail(layer), "tail", vec![1, 4, 32]),
            ] {
                planes.push((component, state(&format!("{prefix}.{name}"), dtype, &shape)));
            }
        }
        for (component, name) in [
            (Component::PreMixer, "mtp.capture"),
            (Component::MtpHidden, "mtp.post"),
        ] {
            let rows = get(data, name, dtype, &[1, n, 64]);
            let width = rows.len() / n;
            planes.push((component, &rows[(at - 1) * width..at * width]));
        }
        Self {
            at,
            planes,
            lookback: [integer(lookback, 0), integer(lookback, 1)],
        }
    }

    pub(in crate::inference::models::qwen4exp) fn span(&self, request: Request) -> &'a [u8] {
        let (_, bytes) = self
            .planes
            .iter()
            .find(|(k, _)| *k == request.plane.component)
            .unwrap();
        &bytes[request.first_row * request.plane.row_bytes..]
    }

    fn compare(&self, slot: &Cache, target: &[Token], mtp: &[Token]) -> Result<()> {
        let progress = slot.progress();
        assert_eq!(progress.target.lookback, self.lookback);
        for (stream, ledger) in [(Stream::Target, target), (Stream::Mtp, mtp)] {
            let cursor = progress.cursor(stream);
            assert_eq!(cursor.physical, self.at);
            assert_eq!(cursor.valid, self.at);
            assert_eq!(cursor.phase(), self.at % 4);
            assert_eq!(cursor.complete(), self.at / 4);
            assert_eq!(
                slot.positions(stream)?.collect::<Result<Vec<_>>>()?,
                ledger[..self.at]
            );
        }
        assert_eq!(slot.plan().planes().len(), self.planes.len() + 2);
        for &(component, expected) in &self.planes {
            assert_eq!(
                slot.read(component)?,
                expected,
                "B2 row {} {component:?}",
                self.at
            );
        }
        Ok(())
    }
}

fn exercise(
    plan: &Plan,
    backend: Backend<'_>,
    captures: &[Capture<'_>],
    target: &[Token],
    mtp: &[Token],
) -> Result<()> {
    let n = target.len();
    let mut slot = Cache::allocate(plan.clone(), captures[0].at, Backend::Host, usize::MAX)?;
    let mut sibling = Cache::allocate(plan.clone(), n, backend, usize::MAX)?;
    let mut previous = 0;
    for capture in captures {
        let stop = capture.at;
        if stop > slot.capacity() {
            slot.grow(stop, backend, usize::MAX)?;
        }
        let original = slot.snapshot(slot.image_bytes()?)?;
        let ticket = slot.ticket();
        let mut rejected = slot.transaction(ticket, usize::MAX)?;
        rejected.stage(&target[previous..stop], &mtp[previous..stop], |r| {
            Ok(Payload::Host(capture.span(r)))
        })?;
        rejected.prepare(0)?.publish();
        assert_eq!(slot.snapshot(usize::MAX)?.bytes, original.bytes);
        assert!(sibling.transaction(ticket, usize::MAX).is_err());
        let mut tx = slot.transaction(ticket, usize::MAX)?;
        tx.stage(&target[previous..stop], &mtp[previous..stop], |r| {
            Ok(Payload::Host(capture.span(r)))
        })?;
        tx.prepare(stop - previous)?.publish();
        capture.compare(&slot, target, mtp)?;
        sibling.migrate_from(&slot)?;
        capture.compare(&sibling, target, mtp)?;
        let image = sibling.snapshot(sibling.image_bytes()?)?;
        // Rewind a longer live slot, then restart in a fresh allocation.
        sibling.restore(original.key, &original.bytes)?;
        assert_eq!(sibling.snapshot(usize::MAX)?.bytes, original.bytes);
        let mut restart = Cache::allocate(plan.clone(), stop, backend, usize::MAX)?;
        restart.restore(image.key, &image.bytes)?;
        capture.compare(&restart, target, mtp)?;
        if let Backend::Metal(device) = backend {
            for &(key, expected) in &capture.planes {
                let plane = plan.planes().iter().find(|p| p.component == key).unwrap();
                let Some(precision) = plane.precision else {
                    continue;
                };
                let dtype = precision.dtype();
                let mut output = device.alloc_buffer(
                    expected.len(),
                    dtype,
                    vec![
                        expected.len() / plane.row_bytes,
                        plane.row_bytes / dtype.size_of(),
                    ],
                )?;
                restart.copy_to_device(key, &mut output)?;
                assert_eq!(float_bytes(&output)?, expected);
            }
        }
        slot = restart;
        previous = stop;
    }
    assert_eq!(previous, n);
    if captures.len() == n {
        // Retain across 3->4->5 and roll back from the completed group to
        // the exact open block, including its provisional summary and RoPE.
        for keep in [1, 2, 3, 4, 5, n - 1] {
            let mut branch = Cache::allocate(plan.clone(), n, backend, usize::MAX)?;
            let mut tx = branch.transaction(branch.ticket(), usize::MAX)?;
            for (i, capture) in captures.iter().enumerate() {
                tx.stage(&target[i..=i], &mtp[i..=i], |r| {
                    Ok(Payload::Host(capture.span(r)))
                })?;
            }
            tx.prepare(keep)?.publish();
            captures[keep - 1].compare(&branch, target, mtp)?;
            captures[n - 1].compare(&slot, target, mtp)?;
        }
    }
    Ok(())
}

fn replay(backend: Backend<'_>) -> Result<()> {
    let root = std::env::var_os("HF2Q_QWEN4_B2")
        .context("HF2Q_QWEN4_B2 must name a captured B2 directory")?;
    let root = Path::new(&root);
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/fixtures");
    let review: Value =
        serde_json::from_slice(&fs::read(fixtures.join("adr069-oracle-review.json"))?)?;
    let input = fs::read(fixtures.join("adr069-oracle.json"))?;
    ensure!(
        review["recipe_sha256"] == format!("{:x}", Sha256::digest(&input)),
        "B2 recipe mismatch"
    );
    let recipe: Recipe = serde_json::from_slice(&input)?;
    let n = recipe.ids.len();
    let model: Fingerprint = hex::decode(
        review["artifact_sha256"]["checkpoint/model.safetensors"]
            .as_str()
            .context("B2 model digest")?,
    )?
    .try_into()
    .map_err(|_| anyhow!("invalid B2 digest"))?;
    for (name, precision, dtype) in [
        ("bf16", Precision::Bf16, Dtype::BF16),
        ("f32", Precision::F32, Dtype::F32),
    ] {
        let media_bytes = checked(root, &review, &format!("{name}.media.safetensors"))?;
        let media = SafeTensors::deserialize(&media_bytes)?
            .tensors()
            .into_iter()
            .collect::<Tensors<'_>>();
        let (target, mtp) = positions(&media, &recipe);
        let mut identity = tests::identity();
        identity.model_set = model;
        identity.precision = precision;
        identity.native_mtp = Some(model);
        identity.media = Some(Media {
            content: Sha256::digest(&media_bytes).into(),
            grids: Sha256::digest(&input).into(),
            frames: Sha256::digest(media["video.patches"].data()).into(),
            projector: model,
        });
        let plan = tests::tiny(&identity)?;
        for (schedule, chunks) in [
            ("serial", vec![1; n]),
            ("split", recipe.splits.clone()),
            ("prefill", vec![n]),
        ] {
            let bytes = checked(root, &review, &format!("{name}.{schedule}.safetensors"))?;
            let data = SafeTensors::deserialize(&bytes)?
                .tensors()
                .into_iter()
                .collect::<Tensors<'_>>();
            let mut stop = 0;
            let mut captures = Vec::new();
            for size in chunks {
                stop += size;
                captures.push(Capture::new(&data, dtype, stop, n));
            }
            exercise(&plan, backend, &captures, &target, &mtp)?;
            eprintln!(
                "Qwen4 G1 {name}.{schedule}: {} exact target/MTP boundaries, {stop} rows",
                captures.len()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires independently captured ADR-069 B2 files"]
fn qwen4_b2_host_state() -> Result<()> {
    replay(Backend::Host)
}

#[test]
#[ignore = "requires independently captured ADR-069 B2 files and reserved Metal host"]
fn qwen4_b2_device_state() -> Result<()> {
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    replay(Backend::Metal(&device))
}
