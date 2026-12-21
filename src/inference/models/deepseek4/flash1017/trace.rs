//! Test-only B3 captures. Keep immutable Metal views alive through completion;
//! snapshot reusable arena slots in command order, before their next writer.
use super::*;
use mlx_native::ops::deepseek41_activation_quant::{
    dispatch_deepseek41_activation_quant_bf16, DeepSeek41ActivationQuantLayout,
};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use std::{cell::RefCell, collections::BTreeMap, path::Path};

mod steering;
mod standard;

type Capture = BTreeMap<String, MlxBuffer>;
thread_local! {
    static ACTIVE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(super) fn capturing() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

pub(super) fn hold(label: &str, x: &MlxBuffer) -> Result<()> {
    ACTIVE.with_borrow_mut(|state| {
        if let Some(views) = state {
            let view = x.with_shape(x.shape().to_vec())?;
            ensure!(
                views.insert(label.to_owned(), view).is_none(),
                "duplicate B3 capture {label}"
            );
        }
        Ok(())
    })
}

pub(super) fn snapshot(graph: &mut Encode<'_, '_>, label: &str, x: &MlxBuffer) -> Result<()> {
    if !ACTIVE.with_borrow(Option::is_some) {
        return Ok(());
    }
    let copy = alloc(graph.device, x.dtype(), x.shape().to_vec(), "B3 snapshot")?;
    graph
        .session
        .encoder_mut()
        .blit_copy_bytes(x, 0, &copy, 0, x.data_byte_len() as u64)?;
    hold(label, &copy)
}

// The production path quantizes in place. Record the native code and scale
// planes on exactly its BF16 input; Python also checks the actual reconstruction.
pub(super) fn planes(
    graph: &mut Encode<'_, '_>,
    x: &MlxBuffer,
    layout: DeepSeek41ActivationQuantLayout,
) -> Result<()> {
    if layout.format() != DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32
        || !ACTIVE.with_borrow(Option::is_some)
    {
        return Ok(());
    }
    let codes = alloc(graph.device, DType::U8, x.shape().to_vec(), "B3 FP8")?;
    let scales = alloc(
        graph.device,
        DType::U8,
        vec![layout.rows(), layout.width() / 32],
        "B3 E8M0",
    )?;
    graph
        .session
        .barrier_between(&[x, graph.invalid], &[&codes, &scales, graph.invalid]);
    dispatch_deepseek41_activation_quant_bf16(
        graph.session.encoder_mut(),
        graph.registry,
        graph.device,
        x,
        &codes,
        &scales,
        graph.invalid,
        layout,
    )?;
    hold("pending.codes", &codes)?;
    hold("pending.scales", &scales)
}

pub(super) fn quant(label: &str, x: &MlxBuffer, reconstructed: &MlxBuffer) -> Result<()> {
    ACTIVE.with_borrow_mut(|state| -> Result<()> {
        if let Some(views) = state {
            for plane in ["codes", "scales"] {
                let buf = views
                    .remove(&format!("pending.{plane}"))
                    .context("missing B3 FP8 plane")?;
                ensure!(
                    views.insert(format!("{label}.{plane}"), buf).is_none(),
                    "duplicate {label} plane"
                );
            }
        }
        Ok(())
    })?;
    hold(&format!("{label}.raw"), x)?;
    hold(&format!("{label}.reconstructed"), reconstructed)
}

fn view(x: &MlxBuffer) -> Result<TensorView<'_>> {
    let (dtype, bytes) = match x.dtype() {
        DType::F32 => (
            Dtype::F32,
            bytemuck::cast_slice(x.as_logical_slice::<f32>()?),
        ),
        DType::BF16 => (
            Dtype::BF16,
            bytemuck::cast_slice(x.as_logical_slice::<u16>()?),
        ),
        DType::I32 => (
            Dtype::I32,
            bytemuck::cast_slice(x.as_logical_slice::<i32>()?),
        ),
        DType::U8 => (Dtype::U8, x.as_logical_slice::<u8>()?),
        dtype => anyhow::bail!("unexpected B3 capture dtype {dtype:?}"),
    };
    Ok(TensorView::new(dtype, x.shape().to_vec(), bytes)?)
}

/// Record the inverse of the actual native text mask, not a second
/// classification based on fixture IDs. No intersection means all text.
pub(super) fn image_mask(
    device: &MlxDevice,
    rows: usize,
    text: Option<&MlxBuffer>,
) -> Result<()> {
    if !ACTIVE.with_borrow(Option::is_some) {
        return Ok(());
    }
    let mut mask = alloc(device, DType::U8, vec![rows], "B3 image mask")?;
    let dest = mask.as_logical_mut_slice::<u8>()?;
    if let Some(text) = text {
        for (out, &value) in dest.iter_mut().zip(text.as_logical_slice::<u8>()?) {
            *out = u8::from(value == 0);
        }
    } else {
        dest.fill(0);
    }
    hold("image_mask", &mask)
}

pub(super) fn append(
    model: &mut Flash1017,
    tokens: &[u32],
    images: &[ImageSpan],
    path: &Path,
) -> Result<MlxBuffer> {
    capture_main(model, tokens, path, |model, tokens| {
        let logits = if images.is_empty() {
            model.forward(tokens)?
        } else {
            model.forward_vision(tokens, images, &mut Default::default())?
        };
        Ok((logits, ()))
    })
    .map(|(logits, ())| logits)
}

pub(super) fn capture_main<T>(
    model: &mut Flash1017,
    tokens: &[u32],
    path: &Path,
    forward: impl FnOnce(&mut Flash1017, &[u32]) -> Result<(MlxBuffer, T)>,
) -> Result<(MlxBuffer, T)> {
    ensure!(!path.exists(), "refusing to overwrite {}", path.display());
    ensure!(
        ACTIVE.replace(Some(Capture::new())).is_none(),
        "nested B3 capture"
    );
    let result = forward(model, tokens);
    let buffers = ACTIVE.take().context("missing B3 capture")?;
    let (logits, taps) = result?;
    let mut views = buffers
        .iter()
        .map(|(name, x)| Ok((name.as_str(), view(x)?)))
        .collect::<Result<Vec<_>>>()?;
    let Deepseek4Variant::V41Flash1017(extra) = &model.cfg.variant else {
        unreachable!()
    };
    let hashes = &model.hashes[..extra.engram.output_len(tokens.len())?];
    views.push((
        "hashes",
        TensorView::new(
            Dtype::I64,
            vec![tokens.len(), hashes.len() / tokens.len()],
            bytemuck::cast_slice(hashes),
        )?,
    ));
    views.push((
        "tokens",
        TensorView::new(Dtype::I32, vec![tokens.len()], bytemuck::cast_slice(tokens))?,
    ));
    views.push(("logits", view(&logits)?));
    serialize_to_file(views, None, path)?;
    Ok((logits, taps))
}

impl Flash1017 {
    /// Hold all projected rows of the original dispatch, before ring wrap.
    /// Encode bypasses the served prompt checkpoint and its delta entirely.
    pub(crate) fn encoder_trace(&mut self, tokens: &[u32]) -> Result<Capture> {
        ensure!(
            ACTIVE.replace(Some(Capture::new())).is_none(),
            "nested encoder capture"
        );
        let result = self.forward_inner(
            tokens,
            &[],
            None,
            Step::Encode,
            None,
            &mut PromptScratch::default(),
        );
        let buffers = ACTIVE.take().context("missing encoder capture")?;
        ensure!(result?.is_none(), "unexpected encoder logits");
        Ok(buffers)
    }
}

// The stage calls the same KV projection twice, first for committed
// main features, then for the temporary block. Keep both complete traces.
pub(super) fn main_kv<T>(layer: usize, project: impl FnOnce() -> Result<T>) -> Result<T> {
    if !ACTIVE.with_borrow(Option::is_some) {
        return project();
    }
    let mut outer = ACTIVE.replace(Some(Capture::new())).unwrap();
    let result = project();
    let prefix = format!("blk.{layer}.");
    for (label, value) in ACTIVE.take().unwrap() {
        let key = label.replacen(&prefix, &format!("{prefix}main."), 1);
        ensure!(
            outer.insert(key, value).is_none(),
            "duplicate main KV trace"
        );
    }
    ACTIVE.set(Some(outer));
    result
}

pub(super) fn capture_draft(
    path: &Path,
    forward: impl FnOnce() -> Result<Option<DraftBlock>>,
) -> Result<Option<DraftBlock>> {
    ensure!(!path.exists(), "refusing to overwrite {}", path.display());
    ensure!(
        ACTIVE.replace(Some(Capture::new())).is_none(),
        "nested B3 capture"
    );
    let result = forward();
    let buffers = ACTIVE.take().context("missing B3 capture")?;
    let block = result?;
    let mut views = buffers
        .iter()
        .map(|(name, x)| Ok((name.as_str(), view(x)?)))
        .collect::<Result<Vec<_>>>()?;
    if let Some(output) = &block {
        views.push(("ids", view(&output.ids)?));
        views.push(("logits", view(&output.logits)?));
        views.push(("confidence", view(&output.confidence)?));
    }
    serialize_to_file(views, None, path)?;
    Ok(block)
}
