//! Conversation-owned draft history and reusable prompt-capture planes.
use super::*;

pub(in super::super) struct Memory {
    pub(super) history: History,
    pub(in super::super) prompt: Capture,
    pub(in super::super) active: bool,
    pub(super) proof_id: u64,
    pub(super) proof_disables: usize,
}

impl Memory {
    pub(super) fn new(d: &MlxDevice, capacity: usize, prompt_rows: usize) -> Result<Self> {
        let pair = |rows: usize| -> Result<[MlxBuffer; 2]> {
            Ok([
                alloc(d, DType::BF16, &[rows, KV])?,
                alloc(d, DType::BF16, &[rows, KV])?,
            ])
        };
        Ok(Self {
            history: History {
                planes: [pair(NEAR)?, pair(capacity)?, pair(NEAR)?],
                feature: alloc(d, DType::F32, &[WIDTH])?,
                first: 0,
                end: 0,
                written: 0,
            },
            prompt: Capture::new(d, prompt_rows)?,
            active: true,
            proof_id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            proof_disables: 0,
        })
    }

    pub(in super::super) fn disable(&mut self, error: &anyhow::Error) {
        if self.active {
            tracing::warn!(%error, "Inkling optional drafting disabled; continuing target-only");
            self.active = false;
            self.proof_disables += 1;
            proof::event(serde_json::json!({"event":"disable","memory":self.proof_id,
                "disable_count":self.proof_disables,"error":error.to_string()}));
        }
        self.history.forget();
    }

    pub(super) fn rewind(&mut self, position: usize) {
        if position < self.history.end {
            self.history.end = position;
            self.history.first = self.history.first.min(position);
        }
    }

    pub(super) fn forget(&mut self) {
        self.history.forget();
    }
}

pub(super) struct History {
    pub(super) planes: [[MlxBuffer; 2]; LAYERS],
    pub(super) feature: MlxBuffer,
    pub(super) first: usize,
    pub(super) end: usize,
    pub(super) written: usize,
}

impl History {
    pub(super) fn forget(&mut self) {
        (self.first, self.end, self.written) = (0, 0, 0);
    }

    pub(super) fn keys(&self, layer: usize) -> Keys {
        let ring = self.planes[layer][0].shape()[0];
        let first = self
            .first
            .max(self.written.saturating_sub(ring))
            .max(self.end.saturating_sub(ring))
            .min(self.end);
        Keys {
            first: first as u32,
            count: (self.end - first) as u32,
            ring: ring as u32,
        }
    }
}

pub(in super::super) struct Capture {
    taps: [MlxBuffer; 4],
    mixed: MlxBuffer,
    rounded: MlxBuffer,
    stats: MlxBuffer,
    status: MlxBuffer,
}

impl Capture {
    fn new(d: &MlxDevice, rows: usize) -> Result<Self> {
        let plane = || alloc(d, DType::F32, &[rows, WIDTH]);
        let mut status = alloc(d, DType::U32, &[1])?;
        status.as_mut_slice::<u32>()?[0] = 0;
        Ok(Self {
            taps: [plane()?, plane()?, plane()?, plane()?],
            mixed: plane()?,
            rounded: alloc(d, DType::BF16, &[rows, WIDTH])?,
            stats: alloc(d, DType::F32, &[rows, 10])?,
            status,
        })
    }

    /// Copy before this half-visit can reuse its input, including paired tiles.
    pub(in super::super) fn record(
        &self,
        o: &Ops<'_>,
        e: &mut CommandEncoder,
        logical: usize,
        source: &MlxBuffer,
    ) -> Result<()> {
        if let Some(i) = TAPS[..3].iter().position(|&tap| tap as usize == logical) {
            proof::fault("prompt_record")?;
            let n = source.element_count();
            mlx_native::ops::copy::dispatch_copy_f32(
                e,
                &mut o.registry.borrow_mut(),
                o.device.metal_device(),
                source,
                &self.taps[i],
                0,
                0,
                n,
            )?;
            e.memory_barrier();
        }
        Ok(())
    }

    pub(super) fn finish(
        &self,
        gpu: &mut Gpu<'_, '_>,
        controller: &state::ordered::gate::Controller,
        sources: &[&MlxBuffer],
        shared: &Weights,
        n: usize,
        wide_route: bool,
    ) -> Result<()> {
        let Gpu { e, r, d } = gpu;
        let mixed = self
            .mixed
            .slice_view(0, n * WIDTH)
            .with_shape(vec![n, WIDTH])?;
        let terminal = self.taps[3]
            .slice_view(0, n * WIDTH)
            .with_shape(vec![n, WIDTH])?;
        let rounded = self
            .rounded
            .slice_view(0, n * WIDTH)
            .with_shape(vec![n, WIDTH])?;
        let stats = self
            .stats
            .slice_view(0, n * 2 * sources.len())
            .with_shape(vec![n, 2 * sources.len()])?;
        let query = shared.get("output_depth_query")?;
        let norm = shared.get("output_norm.weight")?;
        if wide_route {
            wide::mix(e, r, d, sources, query, &stats, &mixed)?;
            wide::norm(e, r, d, &mixed, norm, &rounded, &self.status)?;
        } else {
            controller.chain_mix(e, r, d, sources, query, &stats, &mixed)?;
            e.memory_barrier();
            controller.chain_norm(e, r, d, &mixed, norm, &rounded)?;
        }
        e.memory_barrier();
        mlx_native::ops::elementwise::dispatch_cast_bf16_to_f32_with_encoder(
            e,
            r,
            d.metal_device(),
            &rounded,
            &terminal,
            (n * WIDTH).try_into()?,
        )?;
        e.memory_barrier();
        Ok(())
    }

    pub(super) fn taps(&self) -> [&MlxBuffer; 4] {
        let [a, b, c, d] = &self.taps;
        [a, b, c, d]
    }
}

/// Condition a final writer in its existing command buffer. The caller checks
/// the target and optional status after that buffer settles, before publication.
pub(in super::super) fn encode_tile(
    ops: &Ops<'_>,
    bank: &Bank<'_>,
    memory: &mut Option<Memory>,
    encoder: &mut CommandEncoder,
    sources: &[&MlxBuffer],
    end: usize,
    wide: bool,
) -> Result<()> {
    let drafter = bank.draft.borrow();
    let Some(drafter) = drafter.as_ref() else {
        return Ok(());
    };
    let Some(Memory {
        history, prompt, ..
    }) = memory.as_mut().filter(|memory| memory.active)
    else {
        return Ok(());
    };
    let rows = sources.last().context("missing prompt terminal")?.shape()[0];
    let mut registry = ops.registry.borrow_mut();
    let mut gpu = Gpu {
        e: encoder,
        r: &mut registry,
        d: ops.device,
    };
    prompt.finish(
        &mut gpu,
        bank.depth.as_ref().context("missing prompt controller")?,
        sources,
        &bank.shared,
        rows,
        wide,
    )?;
    proof::fault("prompt_absorb")?;
    drafter.absorb(
        &mut gpu,
        history,
        prompt.taps(),
        Kept { first: 0, rows },
        end,
    )
}

pub(in super::super) fn check_tile(t: &Target<'_>) -> Result<()> {
    if let Some(memory) = t.memory.as_ref().filter(|memory| memory.active) {
        ensure!(
            memory.prompt.status.as_slice::<u32>()?[0] == 0,
            "nonfinite draft terminal capture"
        );
    }
    Ok(())
}

/// CPU steering changes the completed writer after its fence. Only this path
/// needs a separate submission to condition on the final steered values.
pub(in super::super) fn remember_tile(
    t: &mut Target<'_>,
    sources: &[&MlxBuffer],
    rows: usize,
) -> Result<()> {
    if !t.memory.as_ref().is_some_and(|memory| memory.active) {
        return Ok(());
    }
    let mut encoder = t.ops.device.command_encoder()?;
    encode_tile(
        &t.ops,
        &t.bank,
        &mut t.memory,
        &mut encoder,
        sources,
        t.cursor + rows,
        t.wide,
    )?;
    encoder.commit_and_wait()?;
    check_tile(t)
}
