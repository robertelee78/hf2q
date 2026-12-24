//! Experts of a prompt tile, or of the independent rows of the writing graph.
use super::*;

/// Reusable workspaces for one number of rows. The two storage formats of
/// the source bundle have one each, the ordinary GGUF has its own.
pub(super) struct Scratch {
    nv: Option<experts::Workspace>,
    mx: Option<experts::Workspace>,
    public: Option<experts::public::Workspace>,
    rows: usize,
    status: MlxBuffer,
    /// Independent writing groups retain their own expert results.
    groups: Vec<Scratch>,
}

impl Scratch {
    pub(super) fn allocate(device: &MlxDevice, rows: usize) -> Result<Self> {
        u32::try_from(rows)?;
        Ok(Self {
            nv: None,
            mx: None,
            public: None,
            rows,
            status: alloc(device, DType::U32, &[1])?,
            groups: Vec::new(),
        })
    }

    pub(super) fn status(&mut self) -> &mut MlxBuffer {
        &mut self.status
    }

    /// Experts of `lanes` sequences with `stride` rows each. The result is
    /// the workspace's own plane, valid until the next use.
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        w: &Weights,
        stride: u32,
        lanes: &[u32],
        input: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<&mut MlxBuffer> {
        // Workspaces are sized by their total rows, however these are split.
        let rows = [self.rows as u32];
        if let Some(layer) = &w.public_expert {
            use experts::public::Workspace;
            let space = match &mut self.public {
                Some(space) => space,
                none => none.insert(Workspace::new(
                    d,
                    rows[0],
                    &rows,
                    Workspace::bytes(rows[0], &rows)?,
                )?),
            };
            space.encode(e, r, d, layer, stride, lanes, input, status)?;
            return Ok(&mut space.accumulated);
        }
        let layer = w.expert.as_ref().context("missing expert")?;
        let (space, physical) = if layer.is_nv() {
            (&mut self.nv, 0)
        } else {
            (&mut self.mx, 20)
        };
        let space = match space {
            Some(space) => space,
            none => none.insert(experts::Workspace::new(
                d,
                physical,
                rows[0],
                &rows,
                experts::Workspace::bytes(physical, rows[0], &rows)?,
            )?),
        };
        space.encode(e, r, d, layer, stride, lanes, input, status, false)?;
        Ok(&mut space.accumulated)
    }

    /// Rows of the writing graph. Each has its own result, whatever the
    /// others are; the workspaces only know up to four sequences.
    pub(super) fn rows<'a>(
        &'a mut self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        w: &Weights,
        input: &MlxBuffer,
        status: &MlxBuffer,
        output: &'a MlxBuffer,
    ) -> Result<&'a MlxBuffer> {
        if self.rows <= graph::LANES {
            let lanes = &[1; graph::LANES][..self.rows];
            return Ok(self.encode(e, r, d, w, 1, lanes, input, status)?);
        }
        if self.groups.is_empty() {
            let groups = (0..self.rows)
                .step_by(graph::LANES)
                .map(|first| Self::allocate(d, (self.rows - first).min(graph::LANES)))
                .collect::<Result<Vec<_>>>()?;
            r.try_register_source(
                "offset_copy_f32",
                mlx_native::ops::copy::COPY_SHADER_SOURCE,
            )?;
            self.groups = groups;
        }
        let row_bytes = WIDTH * if w.narrow() { 2 } else { 4 };
        for (i, group) in self.groups.iter_mut().enumerate() {
            let first = i * graph::LANES;
            let n = group.rows;
            let input = input
                .slice_view((first * row_bytes) as u64, n * WIDTH)
                .with_shape(vec![n, WIDTH])?;
            let lanes = &[1; graph::LANES][..n];
            let raw = group.encode(e, r, d, w, 1, lanes, &input, status)?;
            e.memory_barrier();
            // Reuse the graph's completed attention output as the contiguous
            // expert plane; no extra result allocation or host copy is needed.
            mlx_native::ops::copy::dispatch_copy_f32(
                e,
                r,
                d.metal_device(),
                raw,
                output,
                0,
                first * WIDTH,
                n * WIDTH,
            )?;
        }
        Ok(output)
    }
}

// The convolution and commit both round F32 on first read. Transfer the
// producer buffer itself to the tile, leaving its previous raw plane in
// scratch. Both buffers have identical shape and live through completion.
pub(super) fn encode_tile(
    o: &mut Ops<'_>,
    w: &Weights,
    gate: &depth::Gate,
    command: &mut mlx_native::CommandEncoder,
    raw: &mut MlxBuffer,
) -> Result<()> {
    let registry = &mut *o.registry.borrow_mut();
    let status = o.scratch.status.clone();
    o.scratch.status.as_mut_slice::<u32>()?[0] = 0;
    let n = raw.shape()[0] as u32;
    let output = o.scratch.encode(
        command,
        registry,
        o.device,
        w,
        n,
        &[n],
        &gate.result,
        &status,
    )?;
    std::mem::swap(output, raw);
    if gate.device_check() {
        gate.encode_check(command, registry, o.device, &status)?;
    }
    Ok(())
}

pub(super) fn check_tile(scratch: &Scratch, gate: &depth::Gate, w: &Weights) -> Result<()> {
    let status = scratch.status.as_logical_slice::<u32>()?[0];
    // On failure re-scan in host order before reporting an expert error.
    if !gate.device_check() || status != 0 {
        gate.check()?;
    }
    ensure!(
        status == 0,
        "Inkling packed expert failure at physical {}: status {status:#x}",
        w.physical()
    );
    Ok(())
}
