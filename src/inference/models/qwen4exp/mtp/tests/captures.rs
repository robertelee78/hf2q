use super::*;
use half::bf16;

pub(super) fn words<'a>(data: &'a Tensors<'_>, name: &str, shape: &[usize]) -> Result<&'a [u16]> {
    let view = data
        .get(name)
        .with_context(|| format!("missing capture {name}"))?;
    ensure!(
        view.dtype() == Dtype::BF16 && view.shape() == shape,
        "wrong capture layout for {name}"
    );
    bytemuck::try_cast_slice(view.data()).map_err(|_| anyhow::anyhow!("unaligned {name}"))
}

fn integers<'a>(data: &'a Tensors<'_>, name: &str) -> Result<&'a [i64]> {
    let view = &data[name];
    ensure!(view.dtype() == Dtype::I64, "expected I64 {name}");
    bytemuck::try_cast_slice(view.data()).map_err(|_| anyhow::anyhow!("unaligned {name}"))
}

fn f(bits: u16) -> f32 {
    bf16::from_bits(bits).to_f32()
}

#[derive(Default)]
struct Delta {
    values: usize,
    first: Option<(usize, f32, f32)>,
    changed: usize,
    sum2: f64,
    ref2: f64,
    max: f64,
    peak: f64,
}

impl Delta {
    fn observe(&mut self, value: u16, reference: u16) -> Result<()> {
        if value != reference {
            self.first
                .get_or_insert((self.values, f(value), f(reference)));
            self.changed += 1;
        }
        let reference = f(reference) as f64;
        let diff = (f(value) as f64 - reference).abs();
        ensure!(diff.is_finite(), "nonfinite at element {}", self.values);
        self.values += 1;
        self.sum2 += diff * diff;
        self.ref2 += reference * reference;
        self.max = self.max.max(diff);
        self.peak = self.peak.max(reference.abs());
        Ok(())
    }

    fn finish(self, stage: &str) -> Result<()> {
        let relative = |n: f64, d: f64| if n == 0.0 { 0.0 } else { n / d };
        let l2 = relative(self.sum2.sqrt(), self.ref2.sqrt());
        let peak = relative(self.max, self.peak);
        eprintln!("D1 {stage}: changed={}/{} first(index,actual,reference)={:?} relative_l2={l2} relative_peak={peak}", self.changed,self.values,self.first);
        // ADR-069 B3 same-mode bounds for isolated B2 sites; no full-panel claim.
        ensure!(
            self.values > 0 && l2 <= 0.001 && peak <= 0.003,
            "{stage} first difference {:?}, relative_l2={l2}, relative_peak={peak}",
            self.first
        );
        Ok(())
    }
}

// Exercise both uses of the *same* head after the original target has gone.
// Only the independently captured vocabulary coordinates are projected here;
// no 248320-wide output allocation or end-to-end logits claim.
fn heads(target: &Target, recipe: &replay::Recipe, data: &Tensors<'_>, n: usize) -> Result<()> {
    let h = target.descriptor().hidden;
    let weights = target.head().as_slice::<u16>()?;
    let official = data.contains_key("head.ids");
    let ids = if official {
        integers(data, "head.ids")?
            .iter()
            .map(|&x| u32::try_from(x))
            .collect::<std::result::Result<Vec<_>, _>>()?
    } else {
        recipe.ids.clone()
    };
    let width = if official { ids.len() } else { VOCAB as usize };
    let target_sites = if official {
        ("target.collapse", "target.selected_logits")
    } else {
        ("collapse", "logits")
    };
    let draft_logits = if official {
        "mtp.selected_logits"
    } else {
        "mtp.logits"
    };
    for (hidden, logits) in [target_sites, ("mtp.collapse", draft_logits)] {
        let input = words(data, hidden, &[1, n, h])?;
        let expected = words(data, logits, &[1, n, width])?;
        let mut delta = Delta::default();
        for (i, row) in input.chunks_exact(h).enumerate() {
            for (j, &id) in ids.iter().enumerate() {
                let col = id as usize;
                let w = &weights[col * h..(col + 1) * h];
                let sum = row.iter().zip(w).map(|(&x, &y)| f(x) * f(y)).sum::<f32>();
                let reference = expected[i * width + if official { j } else { col }];
                delta.observe(bf16::from_f32(sum).to_bits(), reference)?;
            }
        }
        delta.finish(logits)?;
    }
    Ok(())
}

pub(super) fn exercise(
    draft: &NativeMtp<'_>,
    fusion: &mut Fusion<'_, '_>,
    registry: &mut KernelRegistry,
    recipe: &replay::Recipe,
    data: &Tensors<'_>,
    media: Option<&Tensors<'_>>,
    slot: Option<&Cache>,
) -> Result<()> {
    let target = draft.target();
    let desc = target.descriptor();
    let h = desc.hidden;
    let width = desc.capture_width;
    let n = if media.is_some() { recipe.ids.len() } else { 1 };
    let shape = [1, n, width];
    // B2's isolated real-width layer 3 is a writer-row probe, not a claim
    // to have run all forty layers. Tiny 3.post is the final decoder writer.
    let post = words(data, "3.post", &shape)?;
    let captured = words(data, "mtp.capture", &shape)?;
    let tokens = words(data, "mtp.token", &[1, n, h])?;
    let reference = words(data, "mtp.fused", &shape)?;
    refused(
        target.capture(CaptureSite::PostMixer, &post[..width]),
        Refusal::Capture,
    )?;
    refused(target.capture(desc.capture, &post[..h]), Refusal::Capture)?;
    let tap = target.capture(desc.capture, &post[..width])?;
    refused(
        fusion.project(&tap, Successor::Token(VOCAB), registry),
        Refusal::TokenMap,
    )?;
    refused(
        fusion.project(&tap, Successor::Soft(&[]), registry),
        Refusal::Embedding,
    )?;
    let mut delta = Delta::default();
    for i in 0..n {
        let span = i * width..(i + 1) * width;
        let row = match slot {
            Some(cache) if i + 1 == n => bytemuck::try_cast_slice(cache.read(Component::PreMixer)?)
                .map_err(|_| anyhow::anyhow!("unaligned G1 capture"))?,
            _ => &post[span.clone()],
        };
        let capture = target.capture(desc.capture, row)?;
        ensure!(
            capture.bits() == &captured[span.clone()],
            "pre-mixer handoff row {i}"
        );
        let next = if let Some(media) = media {
            let kinds = integers(media, "mm_types")?;
            let kind = kinds.get(i + 1).copied().unwrap_or(0);
            if kind == 0 {
                Successor::Token(recipe.ids.get(i + 1).copied().unwrap_or(recipe.next_id))
            } else {
                let site = match kind {
                    1 => "image.features",
                    2 => "video.features",
                    _ => anyhow::bail!("unexpected media kind {kind}"),
                };
                let prior = kinds[..=i].iter().filter(|&&v| v == kind).count();
                let count = kinds.iter().filter(|&&v| v == kind).count();
                let features = words(media, site, &[count, h])?;
                Successor::Soft(&features[prior * h..(prior + 1) * h])
            }
        } else {
            Successor::Token(*recipe.ids.last().context("empty real embedding probe")?)
        };
        let actual_token = match &next {
            Successor::Token(id) => target.embedding_row(*id)?,
            Successor::Soft(row) => *row,
        };
        ensure!(
            actual_token == &tokens[i * h..(i + 1) * h],
            "successor input row {i}"
        );
        let fused = fusion
            .project(&capture, next, registry)
            .with_context(|| format!("fusion row {i}"))?;
        ensure!(
            fused.shape() == [1, width] && fused.dtype() == mlx_native::DType::BF16,
            "projection layout"
        );
        for (&x, &y) in fused.as_slice::<u16>()?.iter().zip(&reference[span]) {
            delta.observe(x, y)?;
        }
    }
    delta.finish("mtp.fused")?;
    heads(target, recipe, data, n)
}
