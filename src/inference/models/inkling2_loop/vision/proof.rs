//! Opt-in developer capture. Never open any reference activations here.
use std::fs::{self, File};
use std::io::{BufWriter, Seek, Write};
use std::path::PathBuf;

use safetensors::{Dtype, SafeTensors};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::quantize::ggml_quants::GgmlType;

/// Synthetic weights use the same BF16 GGUF loading and execution path. The
/// small shapes are test-only and can never pass production authentication.
fn fixture(root: &Path, key: &str, dims: Dimensions, hashes: &mut Value) -> Result<Tower> {
    let bytes = fs::read(root.join(format!("{key}.safetensors")))?;
    hashes[key] = json!(hex::encode(Sha256::digest(&bytes)));
    let tensors = SafeTensors::deserialize(&bytes)?;
    let mut names = tensors.names();
    names.sort_unstable();
    let mut w = GgufWriter::new(tempfile::tempfile()?);
    w.write_header(names.len() as u64, 1)?;
    w.write_metadata_kv(
        "general.architecture",
        &MetaValue::String("inkling2_vision".into()),
    )?;
    for name in &names {
        let t = tensors.tensor(name)?;
        ensure!(t.dtype() == Dtype::BF16, "wrong fixture type");
        let dims: Vec<_> = t.shape().iter().rev().map(|&x| x as u64).collect();
        w.reserve_tensor_info(name, &dims, GgmlType::BF16)?;
    }
    w.pad_to_alignment()?;
    for (i, name) in names.into_iter().enumerate() {
        w.stream_tensor_payload(i, tensors.tensor(name)?.data())?;
    }
    w.finalize()?;
    let mut file = w.into_inner();
    file.rewind()?;
    Tower::load(&GgufFile::from_file(file)?, dims)
}

struct Capture {
    raw: BufWriter<File>,
    sites: Vec<Value>,
}

impl Capture {
    fn image(&mut self, tower: &mut Tower, image: Image<'_>, path: &str) -> Result<MlxBuffer> {
        let mut write = |name: &str, shape: &[usize], dtype: &str, data: &[u8]| -> Result<()> {
            self.sites
                .push(json!({"name":format!("{path}/{name}"), "shape":shape, "dtype":dtype}));
            self.raw.write_all(data)?;
            Ok(())
        };
        tower.run(image, &mut Trace(Some(&mut write)))
    }
}

// Exercise the actual loader, not just the manifest parser. Materialize
// only the directory and evidence: a bad projector must fail before any
// text or draft payload is consulted. Never mutate the operator's files.
fn reject_corrupt_projectors(batch: &Batch<'_>, path: &Path) -> Result<()> {
    use crate::core::split_artifact::{INKLING_RECEIPT, SPLIT_MANIFEST_FILE};
    use std::io::Read;
    let set = resolve_split_bundle(path)?.context("missing C2 set")?;
    let temp = tempfile::tempdir()?;
    let root = temp.path().canonicalize()?;
    let manifest = root.join(SPLIT_MANIFEST_FILE);
    fs::copy(set.manifest_path(), &manifest)?;
    for record in set.manifest().files() {
        let target = root.join(&record.name);
        if record.name == INKLING_RECEIPT {
            fs::copy(set.generation_dir().join(&record.name), target)?;
        } else {
            File::create_new(target)?.set_len(record.bytes)?;
        }
    }
    let projector = root.join("mmproj.gguf");
    let source = set.projector_path().context("no C2 projector")?;
    let gguf = GgufFile::open(source)?;
    let size = gguf
        .shard_info(0)
        .context("no directory")?
        .tensor_data_offset;
    let mut header = vec![0; usize::try_from(size)?];
    File::open(source)?.read_exact(&mut header)?;
    let revision = gguf
        .metadata_string("hf2q.catalog.source_revision")
        .context("no pin")?;
    let revision_at = header
        .windows(revision.len())
        .position(|s| s == revision.as_bytes())
        .context("no revision field")?;
    let directory: Value = serde_json::from_slice(&fs::read(root.join(INKLING_RECEIPT))?)?;
    let matrix = directory["tensors"]
        .as_array()
        .context("no tensors")?
        .iter()
        .filter_map(|entry| entry["name"].as_str())
        .find(|name| {
            gguf.tensor_info(name)
                .is_some_and(|t| matches!(t.shape.as_slice(), [m, n] if m != n))
        })
        .context("no rectangular projector tensor")?;
    let mut prefix = (matrix.len() as u64).to_le_bytes().to_vec();
    prefix.extend(matrix.as_bytes());
    prefix.extend(2_u32.to_le_bytes());
    let dims = header
        .windows(prefix.len())
        .position(|s| s == prefix)
        .context("no matrix dimensions")?
        + prefix.len();
    for expected in [
        "wrong pairing or source",
        "wrong Inkling directory",
        "tensor digest mismatch",
    ] {
        let mut invalid = header.clone();
        match expected {
            "wrong pairing or source" => invalid[revision_at] ^= 1,
            "wrong Inkling directory" => invalid[dims..dims + 16].rotate_left(8),
            _ => {} // valid directory, sparse (zero) payload
        }
        File::options()
            .write(true)
            .open(&projector)?
            .write_all(&invalid)?;
        let err = batch
            .bind(&manifest, Some(&projector))
            .err()
            .context("corrupt projector admitted")?;
        ensure!(
            err.to_string().contains(expected),
            "expected {expected}, got {err:#}"
        );
        println!("projector refusal: {err}");
    }
    Ok(())
}

#[test]
#[ignore = "requires reserved Metal device, pinned H C2 descriptor and adr070_vision.py prepare"]
fn inkling_vision_capture() -> Result<()> {
    let root = PathBuf::from(std::env::var("ADR070_VISION")?);
    let bundle = PathBuf::from(std::env::var("ADR070_BUNDLE")?);
    let origin = std::env::var("ADR070_ORIGIN")?;
    ensure!(
        matches!(origin.as_str(), "runtime_source" | "precompiled_metallib"),
        "wrong compilation origin"
    );
    let out = root.join(&origin);
    fs::create_dir(&out)?;
    let rgba: Vec<u8> = (0..41 * 83 * 4).map(|i| i as u8).collect();
    let images = [
        Image {
            bytes: &rgba,
            width: 83,
            height: 41,
            channels: 4,
            grid: [1, 2, 3],
        },
        Image {
            bytes: &[213, 9, 72],
            width: 1,
            height: 1,
            channels: 3,
            grid: [1, 1, 1],
        },
    ];
    let batch = Batch::admit(&images, 7, 2 << 30)?;
    let mut inputs = json!({});
    let mut capture = Capture {
        raw: BufWriter::new(File::create_new(out.join("capture.bin"))?),
        sites: vec![],
    };
    let _lock = crate::inference::hf2q_gpu_test_lock();
    {
        let dims = Dimensions {
            width: 32,
            heads: 4,
            output: 32,
            depth: 23,
        };
        let mut tiny = fixture(&root, "tiny", dims, &mut inputs)?;
        let first = capture.image(&mut tiny, images[0], "image0")?;
        let second = capture.image(&mut tiny, images[1], "image1")?;
        let reverse = [images[1], images[0]];
        let replay = tiny.forward(&Batch::admit(&reverse, 7, 2 << 30)?)?;
        // Cancel after one layer, then resume an unrelated one-row image
        // one layer at a time. Neither the class nor the grid may leak.
        let mut cancelled = tiny.begin(images[0])?;
        assert!(tiny.advance(&mut cancelled)?.is_pending());
        drop(cancelled);
        let mut progress = tiny.begin(images[1])?;
        for _ in 0..dims.depth {
            assert!(tiny.advance(&mut progress)?.is_pending());
        }
        let Poll::Ready(stepped) = tiny.advance(&mut progress)? else {
            anyhow::bail!("missing final image projection");
        };
        assert!(tiny.advance(&mut progress).is_err());
        for (actual, expected) in replay
            .iter()
            .zip([&second, &first])
            .chain([(&stepped, &second)])
        {
            assert_eq!(actual.shape(), expected.shape());
            assert!(actual
                .as_slice::<f32>()?
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.as_slice::<f32>()?.iter().map(|x| x.to_bits())));
        }
    }
    {
        let mut wide = fixture(
            &root,
            "real",
            Dimensions {
                depth: 1,
                ..OFFICIAL
            },
            &mut inputs,
        )?;
        capture.image(&mut wide, images[0], "realVision")?;
    }
    reject_corrupt_projectors(&batch, &bundle)?;
    let binding = resolve_split_bundle(&bundle)?.context("expected C2 descriptor")?;
    let err = batch
        .bind(&bundle, Some(binding.first_shard_path()))
        .err()
        .context("wrong explicit companion admitted")?;
    ensure!(
        err.to_string().contains("not the bound companion"),
        "unexpected explicit error: {err}"
    );
    let explicit = (origin == "precompiled_metallib")
        .then(|| binding.projector_path().expect("bound projector"));
    let Binding::Ready(mut tower) = batch.bind(&bundle, explicit)? else {
        anyhow::bail!("no verified Inkling projector");
    };
    ensure!(
        tower.identity() == binding.manifest().text.identity_sha256,
        "C2 identity changed"
    );
    for (i, &image) in batch.images.iter().enumerate() {
        let out = capture.image(&mut tower, image, &format!("official{i}"))?;
        assert_eq!(out.shape(), [image.count(), 2304]);
    }
    capture.raw.flush()?;
    let mut pipelines = json!({});
    for name in ["deepseek41_projection_control", "deepseek41_projection_f32"] {
        let identity = tower.ctx.registry.pipeline_identity(name)?;
        pipelines[name] = json!(identity);
        ensure!(
            pipelines[name]["origin"] == origin,
            "pipeline origin mismatch: {name}"
        );
    }
    let receipt = json!({
        "identity":tower.identity(), "manifest":binding.manifest(), "explicit":explicit.is_some(),
        "pipeline_device":tower.ctx.device.metal_device().name(), "registry":tower.ctx.device.registry_id(),
        "pipelines":pipelines, "inputs":inputs, "payload_bytes":batch.payload_bytes,
        "soft_tokens":batch.tokens, "sites":capture.sites,
    });
    serde_json::to_writer(File::create_new(out.join("capture.json"))?, &receipt)?;
    Ok(())
}
