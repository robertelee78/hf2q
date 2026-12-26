//! The steps between the products of a prompt tile whose projections are
//! stored as BF16: the same bits as from F32 with less memory to move.
use super::*;
use mlx_native::CommandEncoder;

const SHADER: &str = include_str!("planes.metal");
const QUERIES: &str = "inkling_tile_queries";
const KV: &str = "inkling_tile_kv";
/// Of the attention's BF16 output, and of the experts' in F32.
const WRITERS: [&str; 2] = ["inkling_tile_writer_bfloat", "inkling_tile_writer_float"];
const COMMIT: &str = "inkling_tile_commit";
/// Rows of the short histories.
const TAPS: usize = 4;

pub(super) fn build(r: &mut KernelRegistry, d: &MlxDevice) -> Result<()> {
    for name in [QUERIES, KV, COMMIT].iter().chain(&WRITERS) {
        wide::build(r, d, name, SHADER)?;
    }
    Ok(())
}

/// The front of an F32 plane as BF16 of the same shape.
pub(super) fn narrow(plane: &MlxBuffer) -> Result<MlxBuffer> {
    let front = plane.view_dtype(DType::BF16)?;
    let front = front.slice_view(0, plane.element_count());
    Ok(front.with_shape(plane.shape().to_vec())?)
}

/// Where a tile starts, and the caches of its visit.
pub(super) struct Visit<'a> {
    pub(super) start: usize,
    pub(super) rows: usize,
    pub(super) global: bool,
    pub(super) cache: state::VisitCache<'a>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    start: u32,
    rows: u32,
    capacity: u32,
    global: u32,
    boundary: u32,
    ffn: u32,
}

/// Raw projections and what attention reads.
pub(super) struct Inputs<'a> {
    pub(super) q: &'a MlxBuffer,
    pub(super) rel: &'a MlxBuffer,
    pub(super) k: &'a MlxBuffer,
    pub(super) v: &'a MlxBuffer,
    pub(super) dynamic: Option<[&'a MlxBuffer; 2]>,
    /// For query and relative, then for keys and values.
    pub(super) scales: [&'a MlxBuffer; 2],
    pub(super) taps: [&'a MlxBuffer; 2],
    /// Query, relative, key, value.
    pub(super) out: [&'a MlxBuffer; 4],
}

impl Visit<'_> {
    fn capacity(&self) -> usize {
        self.cache.keys.element_count() / (8 * 128)
    }

    fn params(&self) -> Params {
        Params {
            start: self.start as u32,
            rows: self.rows as u32,
            capacity: self.capacity() as u32,
            global: self.global.into(),
            boundary: 0,
            ffn: 0,
        }
    }

    /// Queries, relative states, keys and values. Bit zero of `status` is set
    /// if one is not finite. The caller has put a barrier before this.
    pub(super) fn inputs(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &Inputs<'_>,
        status: &MlxBuffer,
    ) -> Result<()> {
        ensure!(
            x.dynamic.is_some() == self.global,
            "global KV alone has dynamic taps"
        );
        let params = self.params();
        let [query, relative, key, value] = x.out;
        let buffers = [
            x.q,
            x.rel,
            x.scales[0],
            x.scales[1],
            query,
            relative,
            status,
        ];
        let groups = [24, self.rows];
        wide::launch(e, r, d, (QUERIES, SHADER), &params, &buffers, groups, 32)?;
        let [dk, dv] = x.dynamic.unwrap_or([x.k, x.v]);
        let (kh, vh) = (self.cache.key_history, self.cache.value_history);
        let [kt, vt] = x.taps;
        let buffers = [x.k, x.v, kh, vh, kt, vt, dk, dv, key, value, status];
        let groups = [16, self.rows];
        wide::launch(e, r, d, (KV, SHADER), &params, &buffers, groups, 32)?;
        e.memory_barrier();
        Ok(())
    }

    /// The convolved output of a half visit with the residual. Bit zero of
    /// `status` is set if one is not finite.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn writer(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        raw: &MlxBuffer,
        taps: &MlxBuffer,
        live: &MlxBuffer,
        finish: state::Finish<'_>,
        result: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<()> {
        let mut params = self.params();
        // The histories are bound as for this read, not in the order of commit.
        let (mut history, mut save) = (self.cache.attention_history, result);
        match finish {
            state::Finish::Attention => {}
            state::Finish::Boundary { save: plane } => {
                params.boundary = 1;
                save = plane;
            }
            state::Finish::Ffn => {
                params.ffn = 1;
                history = self.cache.ffn_history;
            }
        }
        let name = WRITERS[usize::from(raw.dtype() == DType::F32)];
        let buffers = [raw, taps, history, live, save, result, status];
        let groups = [self.rows, 1];
        wide::launch(e, r, d, (name, SHADER), &params, &buffers, groups, 256)?;
        e.memory_barrier();
        Ok(())
    }

    /// Keys and values for the rows to come, and the short histories of the
    /// raw key, value and both writers. A global visit after a history has its
    /// keys and values in place already (`wide::attention`).
    pub(super) fn commit(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        [key, value]: [&MlxBuffer; 2],
        raw: [&MlxBuffer; 4],
    ) -> Result<()> {
        ensure!(
            !self.global || self.start + self.rows <= self.capacity(),
            "tile past the context"
        );
        let copied = match (self.global, self.start) {
            (true, 0) => self.rows,
            (true, _) => 0,
            (false, _) => self.rows.min(sequence::WINDOW),
        };
        self.copy(e, r, d, [key, value], raw, copied)
    }

    /// The last `copied` keys and values, and the short histories.
    pub(super) fn copy(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        [key, value]: [&MlxBuffer; 2],
        raw: [&MlxBuffer; 4],
        copied: usize,
    ) -> Result<()> {
        let c = &self.cache;
        let [k, v, attention, experts] = raw;
        let buffers = [
            key,
            value,
            k,
            v,
            attention,
            experts,
            c.keys,
            c.values,
            c.key_history,
            c.value_history,
            c.attention_history,
            c.ffn_history,
        ];
        let groups = [TAPS + copied, 1];
        let params = self.params();
        wide::launch(e, r, d, (COMMIT, SHADER), &params, &buffers, groups, 256)?;
        e.memory_barrier();
        Ok(())
    }
}
