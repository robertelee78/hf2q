use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::quantize::ggml_quants::GgmlType as Wire;
use mlx_native::GgufFile;
use safetensors::{
    tensor::{serialize, TensorView},
    Dtype, SafeTensors,
};
use std::{
    collections::BTreeMap,
    fs,
    io::{Seek, Write},
    path::Path,
};

#[derive(Default)]
pub(super) struct Tape(BTreeMap<String, (Dtype, usize, Vec<u8>)>);
impl Tape {
    pub(super) fn add<T: bytemuck::Pod>(&mut self, path: &str, field: &str, x: &[T], ty: Dtype) {
        let key = format!("{path}/{field}");
        let previous = self
            .0
            .insert(key.clone(), (ty, x.len(), bytemuck::cast_slice(x).to_vec()));
        assert!(previous.is_none(), "duplicate {key}");
    }
    pub(super) fn write(&self, path: &Path) -> Result<()> {
        let views = self
            .0
            .iter()
            .map(|(key, (ty, len, bytes))| {
                Ok((key.as_str(), TensorView::new(*ty, vec![*len], bytes)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut out = fs::File::create_new(path)?;
        out.write_all(&serialize(views, None)?)?;
        Ok(())
    }
}

// Real-width packed hit banks are already native rows. The other weights take
// the ordinary dense GGUF path; prefix state is not part of the model.
fn convert(src: &SafeTensors<'_>) -> Result<GgufFile> {
    let mut names = src.names();
    names.retain(|n| {
        !n.contains(".packed.")
            && !n.ends_with(".hit_ids")
            && (n.starts_with("blk.") || n.starts_with("token_") || n.starts_with("output"))
    });
    names.sort_unstable();
    let mut writer = GgufWriter::new(tempfile::tempfile()?);
    writer.write_header(names.len() as u64, 1)?;
    writer.write_metadata_kv(
        "general.architecture",
        &MetaValue::String("inkling2_loop_fixture".into()),
    )?;
    let mut parts = Vec::with_capacity(names.len());
    for name in names {
        let tensor = src.tensor(name)?;
        let wire = match tensor.dtype() {
            Dtype::BF16 => Wire::BF16,
            Dtype::F32 => Wire::F32,
            _ => anyhow::bail!("unexpected {name} type"),
        };
        let dims: Vec<_> = tensor.shape().iter().rev().map(|&n| n as u64).collect();
        let index = writer.reserve_tensor_info(name, &dims, wire)?;
        parts.push((index, tensor));
    }
    writer.pad_to_alignment()?;
    for (index, tensor) in parts {
        writer.stream_tensor_payload(index, tensor.data())?;
    }
    writer.finalize()?;
    let mut file = writer.into_inner();
    file.rewind()?;
    Ok(GgufFile::from_file(file)?)
}

fn diagnostic() -> Trace {
    Trace {
        tape: Some(Tape::default()),
        ..Trace::default()
    }
}
pub(super) fn tiny<'a>(worker: &'a Worker<'_>, root: &Path) -> Result<Target<'a>> {
    let d = worker.device;
    let bytes = fs::read(root.join("tiny.safetensors"))?;
    let file = convert(&SafeTensors::deserialize(&bytes)?)?;
    let shared = Weights::read(d, &file, None, 32, None)?;
    let layers = (0..24)
        .map(|p| Weights::read(d, &file, Some(p), 32, None))
        .collect::<Result<_>>()?;
    let bank = Rc::new(Bank {
        identity: "B2".into(),
        tokenizer_identity: None,
        _public_draft: None,
        glp: None,
        depth: None,
        shared,
        layers,
        draft: None,
        joint: RefCell::default(),
        _queue: admission::Queue::new(d, None),
    });
    Target::new(worker, bank, cache::Pool::new(None, 1), 5, 59)
}

fn isolated(
    worker: &Worker<'_>,
    root: &Path,
    p: usize,
    official: Option<&Weights>,
    trace: &mut Trace,
) -> Result<()> {
    let d = worker.device;
    let bytes = fs::read(root.join(format!("real{p}.safetensors")))?;
    let src = SafeTensors::deserialize(&bytes)?;
    let synthetic;
    let w = if let Some(w) = official {
        w
    } else {
        let file = convert(&src)?;
        let bank = moe::synthetic(d, p, &src)?;
        synthetic = Weights::read(d, &file, Some(p), WIDTH, Some(bank))?;
        &synthetic
    };
    let input = |name: &str| -> Result<Vec<f32>> {
        let x = src.tensor(name)?;
        ensure!(x.dtype() == Dtype::BF16, "wrong seed {name}");
        Ok(x.data()
            .chunks_exact(2)
            .map(|pair| bf16::from_le_bytes([pair[0], pair[1]]).to_f32())
            .collect())
    };
    let rows = |name: &str| -> Result<Vec<Vec<f32>>> {
        Ok(input(name)?
            .chunks_exact(WIDTH)
            .map(<[f32]>::to_vec)
            .collect())
    };
    let logical = if p == 11 { 23 } else { 44 };
    let v = VisitPlan::reference().0[logical];
    trace.path = format!("real{p}");
    trace.ints(
        "visit_pass_slot",
        &[logical as i64, v.pass as i64, v.cache_slot as i64],
    );
    let mut slot = Slot::new(d, WIDTH, v, 4)?;
    slot.seed(
        &input("kv")?,
        [
            &input("history0")?,
            &input("history1")?,
            &input("history2")?,
            &input("history3")?,
        ],
    )?;
    let mut o = Ops::new(worker, WIDTH)?;
    let bank = (p == 11).then(|| rows("bank")).transpose()?;
    let mut blocks = rows("blocks")?;
    let attention = attend(
        &mut o,
        w,
        v,
        &mut slot,
        3,
        input("live")?,
        &mut blocks,
        bank.as_deref(),
        trace,
    )?;
    finish(&mut o, w, &mut slot, 3, attention, &blocks, trace)?;
    Ok(())
}

fn directory() -> Result<std::path::PathBuf> {
    Ok(std::env::var("HF2Q_INKLING_GRAPH")?.into())
}

#[test]
#[ignore = "reserved Metal device and scripts/adr070_graph.py inputs"]
fn graph_control() -> Result<()> {
    let d = MlxDevice::new()?;
    let root = directory()?;
    let worker = Worker::new(&d);
    let mut target = tiny(&worker, &root)?;
    let mut trace = diagnostic();
    assert!(target.token(59).is_err());
    for token in [1, 7, 2, 11, 3] {
        let row = target.advance(token, &mut trace)?;
        assert_eq!(row.logits.len(), 59);
        assert!(target.slots.iter().all(|s| s.cursor() == target.cursor));
    }
    assert!(target.token(3).is_err());
    for p in [11, 20] {
        isolated(&worker, &root, p, None, &mut trace)?;
    }
    trace
        .tape
        .unwrap()
        .write(&root.join("candidate.safetensors"))?;
    // A divergent cursor must be rejected before any other visit changes.
    let mut broken = tiny(&worker, &root)?;
    broken.token(1)?;
    let fresh = Slot::new(&d, 32, VisitPlan::reference().0[18], 5)?;
    let saved = std::mem::replace(&mut broken.slots[24], fresh);
    assert!(format!("{:#}", broken.token(7).err().unwrap()).contains("cursor mismatch"));
    broken.slots[24] = saved;
    broken.token(7)?;
    assert_eq!(broken.position(), 2);
    Ok(())
}

#[test]
#[ignore = "reserved Metal device, authenticated H C2 generation and G1 prefix fixtures"]
fn converted_target() -> Result<()> {
    let root = directory()?;
    let d = MlxDevice::new()?;
    let path = std::env::var("HF2Q_INKLING_C2")?;
    let worker = Worker::new(&d);
    let mut target = Target::load(&worker, Path::new(&path), 2)?;
    let mut trace = diagnostic();
    for p in [11, 20] {
        isolated(&worker, &root, p, Some(&target.bank.layers[p]), &mut trace)?;
    }
    trace
        .tape
        .unwrap()
        .write(&root.join("official-layers.safetensors"))?;
    let mut trace = diagnostic();
    for token in [1, 7] {
        let row = target.advance(token, &mut trace)?;
        assert_eq!(row.logits.len(), VOCAB);
        assert!(target.slots.iter().all(|s| s.cursor() == target.cursor));
        let greedy = row.greedy();
        eprintln!(
            "{}",
            serde_json::json!({"identity":target.identity(),"arithmetic":Target::ARITHMETIC,"source_numeric":false,"qualified":false,"position":target.cursor-1,"token":token,"top1":greedy,"peak":row.logits[greedy],"vocab":row.logits.len()})
        );
    }
    trace
        .tape
        .unwrap()
        .write(&root.join("official-target.safetensors"))?;
    Ok(())
}

#[test]
fn loop_messages_exclude_restart_and_require_completed_block() -> Result<()> {
    let mut blocks = vec![vec![1.], vec![2.]];
    let mut last = vec![4.];
    assert!(restart(&mut blocks, &mut last).is_err());
    blocks.push(vec![3.]);
    let messages = restart(&mut blocks, &mut last)?;
    assert_eq!(blocks, [vec![1.]]);
    assert_eq!(last, [2.]);
    assert_eq!(messages, [vec![3.], vec![4.]]);
    Ok(())
}

#[test]
fn cap_only_the_completed_f32_projection_before_token_selection() -> Result<()> {
    let projected = 30.03125_f32;
    let y = finish_head(vec![projected, -projected, 5000.], 2)?;
    assert_eq!(y.len(), 2);
    assert!((y[0] as f64 - (projected as f64 / 30.).tanh() * 30.).abs() < 3e-6);
    assert_eq!(y[1], -y[0]);
    assert_ne!(y[0], (bf(projected) / 30.).tanh() * 30.);
    assert!(finish_head(vec![f32::INFINITY], 1).is_err());
    Ok(())
}
