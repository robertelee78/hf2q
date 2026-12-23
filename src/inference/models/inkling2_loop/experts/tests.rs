use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::convert::source_dtype::inkling::{Experts, Projection, Storage};
use crate::quantize::ggml_quants::GgmlType as Wire;
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{io::Seek, process::Command, time::Instant};

#[test]
fn physical_bank_and_lane_admission() -> Result<()> {
    assert!(Layer::bytes(24).is_err());
    assert!(Workspace::bytes(48, 1, &[1]).is_err());
    assert!(Workspace::bytes(11, 1, &[2]).is_err());
    assert!(Workspace::bytes(20, 0, &[0]).is_err());
    for (p, row, scales) in [(19, 1296, 8), (20, 2376, 0)] {
        assert_eq!(
            Layer::bytes(p)?,
            128 * (4612 + 2304 * (row + row / 2) + scales)
        );
        let token = Workspace::bytes(p, 2, &[2])? / 2;
        let slot_values = if Format::layer(p)? == Format::Nv {
            8 * 1152 * 4
        } else {
            0
        };
        assert_eq!(Workspace::bytes(p, 1, &[1])?, token + slot_values);
        assert_eq!(Workspace::bytes(p, 17, &[17, 1, 0, 3])?, 68 * token);
        // Grouped scratch is paid once for both projections, not for a
        // masked cohort or one-row decode. Both formats stage activations.
        let extra = 4 * (op::GroupedScratch::MAP_WORDS + 96 * S * H);
        assert_eq!(Workspace::bytes(p, 96, &[96])?, 96 * token + extra);
        assert_eq!(Workspace::bytes(p, 96, &[95])?, 96 * token);
    }
    Ok(())
}

fn artifact(p: usize, source: &Experts<'_>, tensors: &SafeTensors<'_>) -> Result<GgufFile> {
    let s = Storage::SourcePreserved;
    let gate = source.matrix(p, Projection::GateUp)?;
    let down = source.matrix(p, Projection::Down)?;
    let mut w = GgufWriter::new(tempfile::tempfile()?);
    w.write_header(gate.tensor_count(s) + down.tensor_count(s) + 2, 2)?;
    w.write_metadata_kv(
        "general.architecture",
        &MetaValue::String("inkling2_loop".into()),
    )?;
    let (key, value) = s.encoding().unwrap();
    w.write_metadata_kv(key, &value)?;
    let gate = gate.reserve(&mut w, s)?;
    let down = down.reserve(&mut w, s)?;
    let name = format!("blk.{p}.ffn_gate_inp");
    let router = w.reserve_tensor_info(&format!("{name}.weight"), &[2304, 128], Wire::BF16)?;
    let bias = w.reserve_tensor_info(&format!("{name}.bias"), &[128], Wire::F32)?;
    w.pad_to_alignment()?;
    gate.stream(&mut w)?;
    down.stream(&mut w)?;
    for (idx, suffix, dtype) in [(router, "weight", Dtype::BF16), (bias, "bias", Dtype::F32)] {
        let tensor = tensors.tensor(&format!("model.llm.layers.{p}.mlp.gate.{suffix}"))?;
        assert_eq!(tensor.dtype(), dtype);
        w.stream_tensor_payload(idx, tensor.data())?;
    }
    w.finalize()?;
    let mut f = w.into_inner();
    f.rewind()?;
    Ok(GgufFile::from_file(f)?)
}

struct Control<'a> {
    p: usize,
    tape: &'a SafeTensors<'a>,
}

impl Control<'_> {
    fn data(&self, name: &str, kind: Dtype) -> Result<&[u8]> {
        let x = self.tape.tensor(&format!("{}.{name}", self.p))?;
        assert_eq!(x.dtype(), kind);
        Ok(x.data())
    }
    fn floats(&self, name: &str) -> Result<impl Iterator<Item = f32> + '_> {
        Ok(self
            .data(name, Dtype::F32)?
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap())))
    }
    fn compare(&self, run: usize, name: &str, buffer: &MlxBuffer) -> Result<()> {
        let mut error = 0.;
        let mut norm = 0.;
        let mut delta = 0f64;
        let mut peak = 0f64;
        let mut first = None;
        let mut changed = 0;
        let bf = (buffer.dtype() == DType::BF16)
            .then(|| buffer.as_slice::<bf16>())
            .transpose()?;
        let fp = (buffer.dtype() == DType::F32)
            .then(|| buffer.as_slice::<f32>())
            .transpose()?;
        assert_eq!(
            buffer.element_count() * 4,
            self.data(name, Dtype::F32)?.len()
        );
        for (i, y) in self.floats(name)?.enumerate() {
            let x = bf.map_or_else(|| fp.unwrap()[i], |b| b[i].to_f32());
            assert!(x.is_finite() && y.is_finite(), "{name}[{i}]");
            if x.to_bits() != y.to_bits() {
                changed += 1;
                first.get_or_insert((i, x, y));
            }
            let d = (x as f64 - y as f64).abs();
            error += d * d;
            norm += (y as f64).powi(2);
            delta = delta.max(d);
            peak = peak.max(y.abs() as f64);
        }
        let (error, norm) = (error.sqrt(), norm.sqrt());
        let actual: &[u8] = match (bf, fp) {
            (Some(values), None) => bytemuck::cast_slice(values),
            (None, Some(values)) => bytemuck::cast_slice(values),
            _ => anyhow::bail!("unsupported expert site dtype"),
        };
        eprintln!(
            "{}",
            json!({
                "stage":"expert-site", "physical":self.p, "run":run, "site":name,
                "sha256":hex::encode(Sha256::digest(actual)),
                "elements":buffer.element_count(), "changed":changed, "first_index_actual_reference":first,
                "error_l2":error, "reference_l2":norm, "max_abs":delta, "reference_peak":peak,
                "arithmetic":CONTROL, "relative_l2_limit":0.006, "relative_peak_limit":0.003
            })
        );
        assert!(error <= 0.006 * norm && delta <= 0.003 * peak, "{name}");
        Ok(())
    }
    fn planes(&self, run: usize, name: &str, planes: &Planes, packed: bool) -> Result<()> {
        for (key, b) in [("codes", &planes.codes), ("scales", &planes.scales)] {
            if !packed && key == "codes" {
                continue;
            }
            let expected = self.data(&format!("{name}.{key}"), Dtype::U8)?;
            let bytes = b.as_slice::<u8>()?;
            self.exact(run, name, key, bytes, expected);
        }
        if let Some(o) = &planes.outer {
            self.exact(
                run,
                name,
                "outer",
                bytemuck::cast_slice(o.as_slice::<f32>()?),
                self.data(&format!("{name}.outer"), Dtype::F32)?,
            );
        }
        Ok(())
    }
    fn exact(&self, run: usize, plane: &str, field: &str, actual: &[u8], reference: &[u8]) {
        let first = actual.iter().zip(reference).position(|(x, y)| x != y);
        eprintln!(
            "{}",
            json!({
                "stage":"activation", "physical":self.p, "run":run, "plane":plane, "field":field,
                "bytes":actual.len(), "reference_bytes":reference.len(), "first_difference":first,
                "sha256":hex::encode(Sha256::digest(actual)),
                "reference_sha256":hex::encode(Sha256::digest(reference))
            })
        );
        assert_eq!(actual.len(), reference.len(), "{plane}.{field}");
        assert_eq!(first, None, "{plane}.{field}");
    }
    fn replay(&self, d: &MlxDevice, r: &mut KernelRegistry, file: GgufFile) -> Result<()> {
        let p = self.p;
        let payload = Layer::bytes(p)?;
        let scratch = Workspace::bytes(p, 1, &[1])?;
        assert!(Layer::load(d, &file, p, payload - 1).is_err());
        assert!(Layer::load(d, &file, p + 1, usize::MAX).is_err());
        assert!(Workspace::new(d, p, 1, &[1], scratch - 1).is_err());
        let started = Instant::now();
        let bank = Layer::load(d, &file, p, payload)?;
        drop(file);
        let mut w = Workspace::new(d, p, 1, &[1], scratch)?;
        eprintln!(
            "{}",
            json!({
                "stage":"placement", "arithmetic":CONTROL, "physical":p,
                "packed_bytes":payload, "scratch_bytes":scratch, "prepare_ns":started.elapsed().as_nanos()
            })
        );
        let mut input = alloc(d, DType::BF16, &[1, K])?;
        assert_eq!(self.data("input", Dtype::F32)?.len(), K * 4);
        for (x, y) in input
            .as_mut_slice::<bf16>()?
            .iter_mut()
            .zip(self.floats("input")?)
        {
            *x = bf16::from_f32(y);
            assert_eq!(x.to_f32(), y);
        }
        let mut status = alloc(d, DType::U32, &[1])?;
        let mut wrong = Workspace::new(d, if p < 20 { 20 } else { 11 }, 1, &[1], usize::MAX)?;
        assert!(wrong
            .encode(
                &mut d.command_encoder()?,
                r,
                d,
                &bank,
                1,
                &[1],
                &input,
                &status,
                true,
            )
            .is_err());
        let mut captured = [Vec::new(), Vec::new()];
        for run in 0..3 {
            let sentinel = if run == 2 { 0x80000000 } else { 0 };
            status.as_mut_slice::<u32>()?[0] = sentinel;
            let start = Instant::now();
            let mut e = d.command_encoder()?;
            w.encode(&mut e, r, d, &bank, 1, &[1], &input, &status, run == 0)?;
            let encode = start.elapsed();
            let gpu = e.commit_wait_with_gpu_time()?;
            eprintln!(
                "{}",
                json!({
                    "stage":"execution", "physical":p, "run":run, "status_in":sentinel,
                    "encode_ns":encode.as_nanos(), "gpu_seconds":gpu.1-gpu.0,
                    "wall_ns":start.elapsed().as_nanos()
                })
            );
            assert_eq!(status.as_slice::<u32>()?, &[sentinel]);
            if sentinel != 0 {
                continue;
            }
            let ids = w.ids.as_slice::<u32>()?;
            eprintln!(
                "{}",
                json!({
                    "stage":"routing", "physical":p, "run":run, "ids":ids,
                    "reference_cutoff_margin":self.floats("margin")?.next()
                })
            );
            assert!(ids.iter().map(|&x| i64::from(x)).eq(self
                .data("ids", Dtype::I64)?
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()))));
            let packed = run == 0 || !bank.is_nv();
            self.planes(run, "first", &w.first, packed)?;
            // Uncaptured NV writes reconstructions instead of codes. Require both
            // projections to match the independently checked packed pass exactly.
            for ((name, buffer), reference) in [("w13", &w.w13), ("down", &w.down)]
                .into_iter()
                .zip(&mut captured)
            {
                let bytes = bytemuck::cast_slice(buffer.as_slice::<u16>()?);
                if run == 0 {
                    reference.extend_from_slice(bytes);
                } else {
                    self.exact(run, name, "packed_projection", bytes, reference);
                }
            }
            for (site, values) in [
                ("router", &w.logits),
                ("weights", &w.weights),
                ("w13", &w.w13),
                ("down", &w.down),
                ("accumulated", &w.accumulated),
                ("output", &w.output),
            ] {
                self.compare(run, site, values)?;
            }
            if packed {
                self.compare(run, "mid", &w.mid)?;
            }
            self.planes(run, "second", &w.second, packed)?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires immutable HF2Q_INKLING_SOURCE and sealed ADR070_TAPE; reserved Apple host"]
fn checkpoint_packed_route() -> Result<()> {
    let oracle = Command::new("python3")
        .args([
            "-B",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/scripts/adr070_expert_probe.py"
            ),
        ])
        .env("VECLIB_MAXIMUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()?;
    ensure!(
        oracle.status.success(),
        "{}",
        String::from_utf8_lossy(&oracle.stderr)
    );
    let tape = SafeTensors::deserialize(&oracle.stdout)?;
    eprintln!(
        "{}",
        json!({
            "stage":"oracle", "arithmetic":CONTROL, "source_numeric":false,
            "scope":"physical experts only; not vocabulary logits",
            "reference_sha256":hex::encode(Sha256::digest(&oracle.stdout))
        })
    );
    let root = std::path::PathBuf::from(std::env::var("HF2Q_INKLING_SOURCE")?);
    let file = std::fs::File::open(root.join("model-00001-of-00001.safetensors"))?;
    // SAFETY: the opt-in witness requires the checkpoint remain immutable throughout.
    let bytes = unsafe { memmap2::Mmap::map(&file)? };
    let config = std::fs::read(root.join("hf_quant_config.json"))?;
    let source = Experts::bind("fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", &config, &bytes)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let d = MlxDevice::new()?;
    let mut r = KernelRegistry::new();
    for p in [11, 20] {
        let start = Instant::now();
        let gguf = artifact(p, &source, &tensors)?;
        eprintln!(
            "{}",
            json!({"stage":"conversion","physical":p,"convert_ns":start.elapsed().as_nanos()})
        );
        Control { p, tape: &tape }.replay(&d, &mut r, gguf)?;
    }
    Ok(())
}
