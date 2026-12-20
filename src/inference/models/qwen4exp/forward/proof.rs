//! Export candidate-only flat arrays. The independent comparison process
//! owns the reference activations; only the sealed media inputs enter here.
use super::super::cache::{
    self,
    replay::{positions, Recipe},
    Backend, Precision,
};
use super::*;
use safetensors::{
    tensor::{serialize_to_file, TensorView},
    Dtype, SafeTensors,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Default)]
struct Tape {
    numbers: BTreeMap<String, Vec<f32>>,
    indices: BTreeMap<String, Vec<i64>>,
    probe: bool,
}
impl Tape {
    fn name(&self, layer: usize, site: &str) -> String {
        if self.probe {
            format!("qsa.{site}")
        } else if layer == 4 {
            site.to_owned()
        } else {
            format!("{layer}.{site}")
        }
    }
    fn state(&mut self, prefix: &str, c: Component, d: DType, raw: &[u8]) -> Result<()> {
        use Component::*;
        let (i, name) = match c {
            Recurrent(i) => (i, "state"),
            Convolution(i) => (i, "conv0"),
            PleConvolution => (PLE_LAYER, "conv1"),
            Keys(i) => (i, "keys"),
            Values(i) => (i, "values"),
            Pools(i) => (i, "pools"),
            RawTail(i) => (i, "tail"),
            _ => return Ok(()),
        };
        let dtype = if matches!(c, Recurrent(_)) {
            DType::F32
        } else {
            d
        };
        self.numbers
            .insert(format!("{prefix}.{i}.{name}"), decode(dtype, raw)?);
        Ok(())
    }
    fn save(&self, name: &str) -> Result<()> {
        let output = env_path("HF2Q_QWEN4_FORWARD_OUTPUT")?.join(format!("{name}.safetensors"));
        ensure!(!output.exists(), "refusing to replace existing capture");
        let mut views = BTreeMap::new();
        for (k, v) in &self.numbers {
            views.insert(
                k,
                TensorView::new(Dtype::F32, vec![v.len()], bytemuck::cast_slice(v))?,
            );
        }
        for (k, v) in &self.indices {
            views.insert(
                k,
                TensorView::new(Dtype::I64, vec![v.len()], bytemuck::cast_slice(v))?,
            );
        }
        serialize_to_file(views, None, &output)?;
        println!(
            "{}: {} sites",
            output.display(),
            self.indices.len() + self.numbers.len()
        );
        Ok(())
    }
}
impl Observer for Tape {
    fn floats(&mut self, layer: usize, site: &str, x: &[f32]) {
        self.numbers
            .entry(self.name(layer, site))
            .or_default()
            .extend_from_slice(x);
    }
    fn integers(&mut self, layer: usize, site: &str, x: &[i64]) {
        self.indices
            .entry(self.name(layer, site))
            .or_default()
            .extend_from_slice(x);
    }
}
fn env_path(name: &str) -> Result<PathBuf> {
    Ok(std::env::var_os(name)
        .with_context(|| format!("requires {name}"))?
        .into())
}
fn recipe() -> Result<(Recipe, serde_json::Value)> {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/fixtures");
    let recipe = fs::read(fixtures.join("adr069-oracle.json"))?;
    let review: serde_json::Value =
        serde_json::from_slice(&fs::read(fixtures.join("adr069-oracle-review.json"))?)?;
    ensure!(
        review["recipe_sha256"] == hex::encode(Sha256::digest(&recipe)),
        "wrong B2 inputs"
    );
    Ok((serde_json::from_slice(&recipe)?, review))
}
fn cache_for(source: &Source, device: &MlxDevice, p: Precision, n: usize) -> Result<Cache> {
    let mut identity = cache::tests::identity();
    identity.model_set = source.descriptor.model_set;
    identity.tokenizer = source.descriptor.token_map;
    identity.precision = p;
    let plan = if source.descriptor.hidden == 16 {
        cache::tests::tiny(&identity)?
    } else {
        cache::Plan::new(&identity)?
    };
    Cache::allocate(plan, n, Backend::Metal(device), 128 << 20)
}
fn reader<'a>(
    source: &'a Source,
    device: &MlxDevice,
    p: Precision,
    n: usize,
    cancel: &AtomicBool,
) -> Result<ple::Reader<'a>> {
    let envelope = ple::Envelope {
        budget: ple::Budget::observe(Some(device), 16 << 30)?,
        tokens: n,
        boundaries: 1,
        precision: p,
    };
    source
        .table
        .load(ple::Placement::SsdPrefetch, envelope, Some(device), cancel)
}
fn coordinates(tokens: &[Token]) -> Vec<i64> {
    (0..3)
        .flat_map(|axis| tokens.iter().map(move |t| i64::from(t.rope[axis])))
        .collect()
}

#[test]
fn malformed_artifact_has_typed_refusal() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let doc = dir.path().join("bad.hf2q.json");
    fs::write(&doc, b"{}")?;
    let err = Source::open(&doc)
        .err()
        .context("malformed source admitted")?;
    assert_eq!(err.downcast_ref::<Refusal>(), Some(&Refusal::Artifact));
    Ok(())
}

#[test]
#[ignore = "requires reviewed B2 media, converted split set and Metal"]
fn tiny_target() -> Result<()> {
    let (recipe, review) = recipe()?;
    let source = Source::open(&env_path("HF2Q_QWEN4_FORWARD_TINY")?)?;
    let device = MlxDevice::new()?;
    let cancel = AtomicBool::new(false);
    let n = recipe.ids.len();
    let err = source
        .load(&device, 128 << 20)
        .err()
        .context("B2 admitted as production target")?;
    assert_eq!(err.downcast_ref::<Refusal>(), Some(&Refusal::Profile));
    for (mode, p) in [("bf16", Precision::Bf16), ("f32", Precision::F32)] {
        let d = p.dtype();
        let file = format!("{mode}.media.safetensors");
        let input = fs::read(env_path("HF2Q_QWEN4_B2")?.join(&file))?;
        ensure!(
            review["artifact_sha256"][&file] == hex::encode(Sha256::digest(&input)),
            "wrong B2 media"
        );
        let media = SafeTensors::deserialize(&input)?
            .tensors()
            .into_iter()
            .collect();
        let (target, _) = positions(&media, &recipe);
        let image = decode(d, media["image.features"].data())?;
        let video = decode(d, media["video.features"].data())?;
        let mut graph = source.map(&device, d, 128 << 20, None)?;
        let err = source
            .map(&device, d, graph.weight_bytes() - 1, None)
            .err()
            .context("undercharged target admitted")?;
        assert_eq!(err.downcast_ref::<Refusal>(), Some(&Refusal::Placement));
        let mut table = reader(&source, &device, p, n, &cancel)?;
        for (schedule, chunks) in [
            ("serial", vec![1; n]),
            ("prefill", vec![n]),
            ("split", recipe.splits.clone()),
        ] {
            let mut slot = cache_for(&source, &device, p, n)?;
            let mut tape = Tape::default();
            let mut start = 0;
            let mut images = image.as_slice();
            let mut videos = video.as_slice();
            for size in chunks {
                let stop = start + size;
                let tokens = &target[start..stop];
                let count = |id| tokens.iter().filter(|t| t.id == id).count() * 16;
                let (im, ir) = images.split_at(count(IMAGE_ID));
                images = ir;
                let (vi, vr) = videos.split_at(count(VIDEO_ID));
                videos = vr;
                let window = |pending_limit| Window {
                    tokens,
                    media: Media {
                        image: im,
                        video: vi,
                    },
                    pending_limit,
                    cancel: &cancel,
                };
                if start == 0 && schedule == "prefill" {
                    let ticket = slot.ticket();
                    let err = graph
                        .step(
                            &mut slot,
                            &mut table,
                            Window {
                                media: Media::default(),
                                ..window(1 << 20)
                            },
                        )
                        .err()
                        .context("missing soft embeddings accepted")?;
                    assert_eq!(err.downcast_ref::<Refusal>(), Some(&Refusal::Media));
                    let err = graph
                        .step(&mut slot, &mut table, window(0))
                        .err()
                        .context("unadmitted publication")?;
                    ensure!(err.to_string().contains("pending payload"), "{err:#}");
                    assert_eq!(ticket, slot.ticket());
                    assert_eq!(slot.progress().target.physical, 0);
                }
                let output =
                    graph.execute(&mut slot, &mut table, window(1 << 20), Some(&mut tape))?;
                assert_eq!(output.pre_mixer.len(), size * 64);
                for row in output.logits.chunks_exact(248320) {
                    let winner =
                        row.iter()
                            .enumerate()
                            .fold(0, |best, (i, v)| if *v > row[best] { i } else { best });
                    tape.indices
                        .entry("top1".into())
                        .or_default()
                        .push(winner as i64);
                }
                let prefix = format!("cache.{stop}");
                for plane in slot.plan().planes() {
                    tape.state(&prefix, plane.component, d, slot.read(plane.component)?)?;
                }
                tape.indices.insert(
                    format!("{prefix}.1.conv2"),
                    slot.progress().target.lookback.map(i64::from).into(),
                );
                start = stop;
            }
            let committed = slot
                .positions(cache::Stream::Target)?
                .collect::<Result<Vec<_>>>()?;
            assert_eq!(committed, target);
            tape.indices.insert(
                "ids".into(),
                committed.iter().map(|t| i64::from(t.id)).collect(),
            );
            tape.indices
                .insert("positions".into(), coordinates(&committed));
            tape.save(&format!("{mode}.{schedule}"))?;
        }
    }
    Ok(())
}

mod continuation;
mod joint;
mod real;

mod profiles;
