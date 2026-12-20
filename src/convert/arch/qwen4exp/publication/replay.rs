//! Independent of Stream, Destination, the HF stripe walk and the profile
//! classifier. Reproduce packed bytes from the pinned C2 artifact instead
//! of trusting a candidate-supplied receipt or identifying a model by name.
use super::*;
use crate::input::config_parser::qwen4::{PART_ROWS, TABLE_PARTS};
use crate::quantize::ggml_quants::{q4_k, q6_k, q8_0};
use half::bf16;
use mlx_native::GgmlType;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

fn env(key: &str) -> Result<PathBuf> {
    Ok(std::env::var_os(key)
        .with_context(|| format!("set {key}"))?
        .into())
}

#[derive(Default)]
struct Loss {
    ref2: f64,
    delta2: f64,
    peak: f64,
    error: f64,
}

impl Loss {
    fn relative(&self) -> Result<(f64, f64)> {
        ensure!(
            self.ref2.is_finite()
                && self.delta2.is_finite()
                && (self.ref2 > 0. || self.delta2 == 0.),
            "invalid source or decoded values"
        );
        Ok(if self.ref2 == 0. {
            (0., 0.)
        } else {
            ((self.delta2 / self.ref2).sqrt(), self.error / self.peak)
        })
    }
}

const HEADER: &str = "tensor,codec,partition,index,first_row,rows,columns,packed_offset,packed_bytes,packed_sha256,source_squared_norm,error_squared_norm,source_max_abs,error_max_abs,relative_l2,relative_peak";

fn replay(
    control: &VerifiedSet,
    candidate: &VerifiedSet,
    name: &str,
    csv: &mut impl Write,
) -> Result<serde_json::Value> {
    let src = control.text().tensor_source(name)?;
    let target = candidate
        .text()
        .tensor_info(name)
        .context("missing plane")?;
    let shape = &src.tensor_info().shape;
    ensure!(
        target.shape == *shape && src.tensor_info().ggml_type == GgmlType::BF16,
        "wrong source geometry"
    );
    let table = name == "per_layer_token_embd.weight";
    let (planes, rows, k) = match shape.as_slice() {
        &[n, 128] if table && n == TABLE_PARTS * PART_ROWS => (TABLE_PARTS, PART_ROWS, 128),
        _ if table => anyhow::bail!("invalid PLE shard geometry"),
        &[planes, rows, k] => (planes, rows, k),
        &[rows, k] => (1, rows, k),
        _ => anyhow::bail!("invalid packed rank"),
    };
    let codec = if table || candidate.profile == Profile::Q8 {
        GgmlType::Q8_0
    } else if name.ends_with("ffn_down_exps.weight") || name.ends_with("ffn_down_shexp.weight") {
        GgmlType::Q6_K
    } else {
        GgmlType::Q4_K
    };
    ensure!(codec == target.ggml_type, "unexpected C3 codec");
    let file = src.try_clone_file()?;
    VerifiedSet::prepare_table_reads(&file)?;
    ensure!(
        src.range().end - src.range().start == (planes * rows * k * 2) as u64,
        "wrong source span"
    );
    let (loss, digest) = replay_rows(
        &file,
        src.range().start,
        name,
        codec,
        (planes, rows, k),
        table,
        csv,
    )?;
    ensure!(
        digest == candidate.tensor_sha256(name).context("missing digest")?,
        "C2 row replay mismatch"
    );
    let (relative_l2, relative_peak) = loss.relative()?;
    Ok(json!({
        "codec":format!("{codec:?}"), "shape":shape, "elements":planes * rows * k,
        "expert_slices":if table || planes == 1 { 0 } else { planes },
        "rounding":if table { "BF16 gather" } else { "F32 decode" },
        "relative_l2":relative_l2, "relative_peak":relative_peak,
    }))
}

// Each physical expert and each original PLE shard has its own denominator.
// Row and byte offsets are relative to the beginning of the flattened tensor.
fn replay_rows(
    file: &fs::File,
    mut at: u64,
    name: &str,
    codec: GgmlType,
    (planes, rows, k): (usize, usize, usize),
    table: bool,
    csv: &mut impl Write,
) -> Result<(Loss, String)> {
    let partition = if table {
        "ple_shard"
    } else if planes == 1 {
        "shared"
    } else {
        "expert"
    };
    let mut packed_offset = 0usize;
    let mut data = vec![0u8; rows.min(8192) * k * 2];
    let mut wide = Vec::with_capacity(data.len() / 2);
    let mut expected = Sha256::new();
    let mut decoded = vec![0f32; data.len() / 2];
    let mut total = Loss::default();
    for index in 0..planes {
        let mut loss = Loss::default();
        let mut slice = Sha256::new();
        let mut bytes = 0usize;
        let mut left = rows;
        while left > 0 {
            let n = left.min(8192);
            let part = &mut data[..n * k * 2];
            file.read_exact_at(part, at)?;
            at += part.len() as u64;
            wide.clear();
            wide.extend(
                part.chunks_exact(2)
                    .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32()),
            );
            let packed = match codec {
                GgmlType::Q8_0 => q8_0::quantize(&wide, k, None)?,
                GgmlType::Q4_K => q4_k::quantize(&wide, k, None),
                GgmlType::Q6_K => q6_k::quantize(&wide, k, None),
                _ => anyhow::bail!("unexpected packed type"),
            };
            let values = &mut decoded[..wide.len()];
            mlx_native::gguf::test_only_dequantize(&packed, codec, values)
                .map_err(|e| anyhow::anyhow!("decoding {name}: {e}"))?;
            for (&x, &value) in wide.iter().zip(values.iter()) {
                let y = if table {
                    bf16::from_f32(value).to_f32()
                } else {
                    value
                };
                let x = f64::from(x);
                let delta = f64::from(y) - x;
                loss.ref2 += x * x;
                loss.delta2 += delta * delta;
                loss.peak = loss.peak.max(x.abs());
                loss.error = loss.error.max(delta.abs());
            }
            bytes += packed.len();
            slice.update(&packed);
            expected.update(packed);
            left -= n;
        }
        let (l2, peak) = loss.relative()?;
        writeln!(csv, "{name},{codec:?},{partition},{index},{},{rows},{k},{packed_offset},{bytes},{},{},{},{},{},{l2},{peak}",
            rows * index, hex::encode(slice.finalize()), loss.ref2, loss.delta2, loss.peak, loss.error)?;
        packed_offset += bytes;
        total.ref2 += loss.ref2;
        total.delta2 += loss.delta2;
        total.peak = total.peak.max(loss.peak);
        total.error = total.error.max(loss.error);
    }
    Ok((total, hex::encode(expected.finalize())))
}

#[test]
fn loss_partitions_reset_at_expert_and_table_boundaries() -> Result<()> {
    // The second plane is lossy; its neighbors are exactly zero. The PLE
    // case crosses a read boundary inside each shard, not between shards.
    for (table, rows) in [(false, 2), (true, 8193)] {
        let file = tempfile::tempfile()?;
        let offset = 23;
        let width = 128;
        let elements = rows * width;
        file.set_len(offset + (3 * elements * 2) as u64)?;
        let mut source = vec![0f32; elements];
        source[elements - 2..].copy_from_slice(&[1., 0.5]);
        file.write_all_at(
            &[0x80, 0x3f, 0x00, 0x3f],
            offset + (4 * elements - 4) as u64,
        )?;
        let mut csv = Vec::new();
        let (total, _) = replay_rows(
            &file,
            offset,
            "weight",
            GgmlType::Q8_0,
            (3, rows, width),
            table,
            &mut csv,
        )?;
        let text = std::str::from_utf8(&csv)?;
        let records: Vec<_> = text
            .lines()
            .map(|s| s.split(',').collect::<Vec<_>>())
            .collect();
        assert_eq!(records.len(), 3);
        assert_eq!(records[0][14], "0");
        assert_eq!(records[2][15], "0");
        assert_eq!(records[1][2], if table { "ple_shard" } else { "expert" });
        assert_eq!(records[1][4], rows.to_string());
        assert_eq!(records[2][7], (2 * rows * 136).to_string());
        let bytes = q8_0::quantize(&source, width, None)?;
        assert_eq!(records[1][9], hex::encode(Sha256::digest(bytes)));
        assert_eq!(records[0][9], records[2][9]);
        assert_eq!(total.ref2, 1.25);
        assert!(total.delta2 > 0.);
        assert_eq!(records[1][11].parse::<f64>()?, total.delta2);
    }
    Ok(())
}

#[test]
#[ignore = "C3: authenticated C2 and converted C3 sets, full SSD replay; no Metal"]
fn c3_payload_proof() -> Result<()> {
    ensure!(
        crate::debug::INVESTIGATION_ENV.unsafe_experiments_acked,
        "requires acknowledgment"
    );
    let control = VerifiedSet::open(&env("HF2Q_C3_CONTROL")?)?;
    // No production pin bypass: this test alone inspects a new candidate
    // before its independently reproduced payload hashes are reviewed.
    let candidate = open_set(&resolve(&env("HF2Q_C3_MODEL")?)?)?;
    let p = candidate.profile;
    ensure!(
        p.packed() && control.profile == Profile::B1 && control.identity() != candidate.identity(),
        "wrong C3 pair"
    );
    let (base, base_draft) = control.payloads()?;
    let (target, draft) = candidate.payloads()?;
    let pins = Profile::B1.pins()?;
    ensure!(
        hex::encode(base) == pins.0 && hex::encode(base_draft) == pins.1,
        "unrecognized C2 value control"
    );
    let projector = control
        .projector_digest()?
        .context("C2 projector required")?;
    ensure!(
        candidate.projector_digest()?.as_deref() == Some(projector.as_str())
            && draft == base_draft
            && base != target,
        "projector, MTP or body identity mismatch"
    );
    let receipt_path = env("HF2Q_C3_RECEIPT")?;
    let csv_path = receipt_path.with_extension("slices.csv");
    let mut csv = std::io::BufWriter::new(fs::File::create_new(&csv_path)?);
    writeln!(csv, "{HEADER}")?;
    let mut losses = std::collections::BTreeMap::new();
    let mut slices = 0u64;
    let mut protected = 0;
    for name in control.text().tensor_names() {
        let kind = candidate
            .text()
            .tensor_info(name)
            .context("missing tensor")?
            .ggml_type;
        if kind == GgmlType::BF16 {
            ensure!(
                control.tensor_sha256(name) == candidate.tensor_sha256(name),
                "protected plane changed: {name}"
            );
            protected += 1;
        } else {
            let loss = replay(&control, &candidate, name, &mut csv)
                .with_context(|| format!("replaying {name}"))?;
            slices += loss["expert_slices"]
                .as_u64()
                .context("invalid slice count")?;
            losses.insert(name, loss);
        }
    }
    let packed = losses.len();
    ensure!(
        slices == 40 * 2 * 256 && packed == 40 * 5 + 1,
        "missing C3 payloads"
    );
    csv.flush()?;
    csv.get_ref().sync_all()?;
    let mut digest = Sha256::new();
    std::io::copy(&mut fs::File::open(csv_path)?, &mut digest)?;
    let target = hex::encode(target);
    let receipt = json!({
        "schema":"hf2q.qwen4.c3.payload.v1", "profile":p.name(), "control":hex::encode(control.identity()),
        "model":hex::encode(candidate.identity()), "target":target, "mtp":hex::encode(draft),
        "control_target":hex::encode(base), "codec_loss":losses,
        "slices_csv_sha256":hex::encode(digest.finalize()),
        "companions":{"projector":"BF16 byte-identical", "mtp":"BF16 byte-identical"},
        "projector":projector, "protected_bf16":protected, "packed":packed, "expert_slices":slices,
        "table":candidate.tensor_sha256("per_layer_token_embd.weight").context("missing table")?,
        "source_value":"protected byte-identical; packed replay exact, lossy", "quality":"not measured"
    });
    let mut out = fs::File::create_new(receipt_path)?;
    serde_json::to_writer_pretty(&mut out, &receipt)?;
    out.sync_all()?;
    println!("(Profile::{p:?}, (\"{target}\", MTP, Some(\"{projector}\"))),");
    Ok(())
}
