use super::*;
use crate::input::hf_download::check_conversion_output_preflight;
use crate::quantize::ggml_quants::{quantizer_for, Quantizer};
use half::{bf16, f16};
use mlx_native::gguf::inkling::ExpertCodec;
use std::{env, fs, path::PathBuf};

fn encode(m: Matrix, values: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>> {
    ensure!(values.iter().all(|x| x.is_finite()), "nonfinite C3 source");
    let bytes = quantizer_for(m.wire)?.quantize(values, m.stride(), weights)?;
    for block in bytes.chunks_exact(m.wire.type_size()) {
        let scales = match m.wire {
            Wire::Q4_K | Wire::Q5_K => &block[..4],
            Wire::Q6_K => &block[block.len() - 2..],
            Wire::Q8_0 => &block[..2],
            _ => unreachable!(),
        };
        ensure!(
            scales
                .chunks_exact(2)
                .all(|s| f16::from_le_bytes([s[0], s[1]]).is_finite()),
            "C3 block scale overflow"
        );
    }
    Ok(bytes)
}

// One full expert, or one 512-row dense stripe. Never mix experts in a
// codec call: the shared GGML kernel broadcasts its imatrix over rows.
pub(crate) fn stream_source(
    file: &GgufFile,
    m: Matrix,
    mut consume: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    let name = m.name();
    let source = file.tensor_source(&name)?;
    let info = source.tensor_info();
    let dense = m.experts() == 1;
    let (kind, wire) = if dense {
        (GgmlType::BF16, Wire::BF16)
    } else {
        (GgmlType::MXFP8, Wire::MXFP8)
    };
    let row = wire.row_size(m.width());
    ensure!(
        info.ggml_type == kind
            && info.shape == m.shape(m.width())
            && source.range().end - source.range().start == (row * m.rows() * m.experts()) as u64,
        "{name}: wrong C2 storage or extent"
    );
    let chunk = if dense { 512 } else { m.rows() };
    let mut raw = vec![0; row * chunk];
    let mut values = vec![0.; m.stride() * chunk];
    let mut offset = source.range().start;
    for expert in 0..m.experts() {
        for start in (0..m.rows()).step_by(chunk) {
            let n = chunk.min(m.rows() - start);
            let raw = &mut raw[..n * row];
            source.read_exact_at(offset, raw)?;
            offset += raw.len() as u64;
            let values = &mut values[..n * m.stride()];
            if dense {
                for (value, b) in values.iter_mut().zip(raw.chunks_exact(2)) {
                    *value = bf16::from_le_bytes([b[0], b[1]]).to_f32();
                }
            } else {
                for (x, b) in values
                    .chunks_exact_mut(m.stride())
                    .zip(raw.chunks_exact(row))
                {
                    ExpertCodec::MXFP8.decode_row(b, &mut x[..MID])?;
                }
            }
            consume(expert, values)?;
        }
    }
    Ok(())
}

pub(crate) fn convert(source: &Path, name: &str, output: &Path, dry_run: bool) -> Result<()> {
    let profile = Profile::parse(name)?;
    let path = PathBuf::from(
        env::var_os("HF2Q_INKLING_IMATRIX")
            .context("missing Inkling imatrix: set HF2Q_INKLING_IMATRIX")?,
    );
    let sha = env::var("HF2Q_INKLING_IMATRIX_SHA256")
        .context("missing preselection freeze: HF2Q_INKLING_IMATRIX_SHA256")?;
    ensure!(
        output
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.ends_with(".c3.gguf")),
        "Inkling C3 requires a new dependent .c3.gguf output, not a C2 descriptor"
    );
    ensure!(
        dry_run || !output.try_exists()?,
        "Inkling C3 output already exists"
    );
    let set = VerifiedSet::open(source)?;
    let im = Calibration::read(&path, &sha, &set.identity)?;
    let binding = Binding::new(profile, &set.identity, &sha)?;
    let size = binding.bytes()?;
    let mut plan = serde_json::Map::new();
    for m in profile.plan() {
        plan.insert(
            m.name(),
            json!({"wire":m.wire.name(),"logical":m.shape(m.width()),
            "storage":m.shape(m.stride()),"bytes":m.bytes()}),
        );
    }
    let mut unchanged: Vec<_> = set
        .text
        .tensor_names()
        .into_iter()
        .filter(|s| !plan.contains_key(*s))
        .collect();
    unchanged.sort_unstable();
    let mut report = json!({"schema":"hf2q.inkling2.c3.conversion.v1", "dry_run":dry_run,
        "profile":profile.name(), "c2":set.identity,"imatrix_sha256":sha,"bytes":size,
        "policy":policy(), "matrices":plan,"preserved_text":unchanged,
        "preserved_companions":["mmproj.gguf","dspark.gguf"],"qualified":false});
    if !dry_run {
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        check_conversion_output_preflight(super::super::REPO, output, size)?;
        let mut temp = tempfile::NamedTempFile::new_in(parent)?;
        let mut writer = GgufWriter::new(temp.as_file_mut());
        binding.header(&mut writer)?;
        for (idx, m) in profile.plan().enumerate() {
            writer.begin_tensor_payload(idx)?;
            let mut current = None;
            let mut weights = (m.wire != Wire::Q8_0).then(|| vec![0.; m.stride()]);
            stream_source(&set.text, m, |expert, values| {
                if current != Some(expert) {
                    if let Some(row) = &mut weights {
                        im.weights(m, expert, row);
                    }
                    current = Some(expert);
                }
                let bytes = encode(m, values, weights.as_deref())?;
                writer.write_tensor_payload_chunk(idx, &bytes)?;
                Ok(())
            })
            .with_context(|| format!("encoding {}", m.name()))?;
            writer.finish_tensor_payload(idx)?;
        }
        writer.finalize()?;
        writer.into_inner().sync_all()?;
        set.validate()?;
        let mut file =
            StableRegularFile::from_open_file(temp.as_file().try_clone()?, temp.path(), size)?
                .context("unstable C3 overlay")?;
        binding.check(&GgufFile::from_file(file.try_clone()?)?)?;
        report["overlay_sha256"] = Value::String(file.sha256()?.context("unstable C3 payload")?);
        crate::core::no_replace::persist_no_replace(temp.into_temp_path(), output)?;
    }
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c3_reconstruction_uses_real_codecs_and_never_crosses_padded_rows() -> Result<()> {
        for profile in [Profile::Q8, Profile::Q6, Profile::Q5M, Profile::Q4M] {
            let m = profile.plan().find(|m| m.experts() == EXPERTS).unwrap();
            let mut x = vec![0.; m.stride() * 2];
            for (row, sign) in x.chunks_exact_mut(m.stride()).zip([1., -1.]) {
                for (i, v) in row[..MID].iter_mut().enumerate() {
                    *v = sign * (1. + (i % 17) as f32) / 17.;
                }
            }
            let mut weights = vec![1.; m.stride()];
            weights[MID..].fill(0.);
            let bytes = encode(m, &x, (m.wire != Wire::Q8_0).then_some(weights.as_slice()))?;
            let mut decoded = vec![0.; x.len()];
            mlx_native::gguf::test_only_dequantize(&bytes, m.native(), &mut decoded)?;
            assert!(decoded[MID - 1] > 0. && decoded[m.stride()] < 0.);
            assert!(decoded.iter().zip(&x).all(|(a, b)| (a - b).abs() < 0.12));
            assert!(encode(m, &x, Some(&weights[..MID - 1])).is_err());
        }
        Ok(())
    }
}
