//! Experts of a prompt tile, or of the independent rows of the writing graph.
use super::*;

/// Reusable workspaces for one number of rows. The two storage formats of
/// the source bundle have one each, the ordinary GGUF has its own.
pub(super) struct Scratch {
    nv: Option<experts::Workspace>,
    mx: Option<experts::Workspace>,
    public: Option<experts::public::Workspace>,
    rows: usize,
    /// The rows a workspace is made for.
    full: usize,
    tiles: bool,
    /// Whether these are rows of the writing graph.
    writing: bool,
    status: MlxBuffer,
}

impl Scratch {
    /// `tiles`: a prompt tile of a host that runs the tile kernels.
    pub(super) fn allocate(device: &MlxDevice, rows: usize, tiles: bool) -> Result<Self> {
        u32::try_from(rows)?;
        Ok(Self {
            nv: None,
            mx: None,
            public: None,
            rows,
            full: rows,
            tiles,
            writing: false,
            status: alloc(device, DType::U32, &[1])?,
        })
    }

    /// Use the front of the workspace for a tile of `rows` rows.
    pub(super) fn fit(&mut self, rows: usize) -> Result<()> {
        ensure!(
            self.nv.is_none() && self.mx.is_none(),
            "only public experts share a workspace between tiles"
        );
        self.rows = rows;
        self.public.as_mut().map_or(Ok(()), |space| space.fit(rows))
    }

    /// The kernels only set the flag. Whoever keeps the space after a fault
    /// has to clear it.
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
                none => {
                    let full = [self.full as u32];
                    let bytes = Workspace::bytes(full[0], &full)?;
                    let space = Workspace::new(d, full[0], &full, bytes, self.tiles)?;
                    let space = none.insert(space);
                    space.fit(self.rows)?;
                    space
                }
            };
            space.writing = self.writing;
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
    /// others are.
    pub(super) fn rows(
        &mut self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        w: &Weights,
        input: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<&MlxBuffer> {
        self.writing = true;
        let n = self.rows as u32;
        Ok(self.encode(e, r, d, w, n, &[n], input, status)?)
    }
}

// The convolution and commit both round F32 on first read. Transfer the
// producer buffer itself to the tile, leaving its previous raw plane in
// scratch. Both buffers have identical shape and live through completion.
// Without the first `skip` rows, the rest goes to its place in the raw plane.
pub(super) fn encode_tile(
    o: &mut Ops<'_>,
    w: &Weights,
    gate: &depth::Gate,
    command: &mut mlx_native::CommandEncoder,
    raw: &mut MlxBuffer,
    skip: usize,
) -> Result<()> {
    let registry = &mut *o.registry.borrow_mut();
    let status = o.scratch.status.clone();
    let rows = raw.shape()[0];
    let mut input = gate.result.clone();
    let n = match &mut o.scratch.public {
        Some(space) if skip > 0 && w.public_expert.is_some() => {
            let n = rows - skip;
            let part = |plane: &MlxBuffer, size| {
                plane
                    .slice_view((skip * WIDTH * size) as u64, n * WIDTH)
                    .with_shape(vec![n, WIDTH])
            };
            input = part(&gate.result, DType::BF16.size_of())?;
            // The next tile fits the workspace again.
            space.fit(n)?;
            space.accumulated = part(raw, DType::F32.size_of())?;
            o.scratch.rows = n;
            n
        }
        _ => rows,
    } as u32;
    let output = o
        .scratch
        .encode(command, registry, o.device, w, n, &[n], &input, &status)?;
    if n as usize == rows {
        std::mem::swap(output, raw);
    }
    if gate.device_check() {
        gate.encode_check(command, registry, o.device, &status)?;
    }
    Ok(())
}

pub(super) fn flagged(scratch: &Scratch) -> Result<bool> {
    Ok(scratch.status.as_logical_slice::<u32>()?[0] != 0)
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
