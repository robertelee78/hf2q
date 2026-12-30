//! One decoder block over the packed rows of all lanes. Only the branches
//! with a history look at a lane's own span; everything else is per row.
use super::super::layout::{EXPERTS, SLOTS};
use super::gpu::{Pass, Size, SMALL};
use super::load::Block;
use super::*;
use mlx_native::GgmlType;
use std::sync::LazyLock;
use DType::{BF16, F16, F32, U32};

/// One lane's rows in a packed window.
#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    pub lane: usize,
    pub start: usize,
    pub rows: usize,
    /// Rows of this stream that the cache holds.
    pub prefix: usize,
    /// First row of the index block that is open at the start of the window,
    /// and where that row is in the raw index scratch.
    pub block: usize,
    pub raw: usize,
}

impl Span {
    pub fn new(lane: usize, start: usize, rows: usize, prefix: usize) -> Self {
        Self {
            lane,
            start,
            rows,
            prefix,
            block: prefix / 4 * 4,
            raw: start + RAW_SLACK * lane,
        }
    }
}

/// Room per lane for an open block and for rows that a draft adds.
pub(super) const RAW_SLACK: usize = 16;
/// Until here every key is attended: 512 blocks of four and an open one.
const ALL: usize = 512 * 4 + 3;
/// Room for the blocks that four rows attend to; see q4_tiles.
const TILE: usize = 2056;
/// q4_attend: keys of one partial sum, and the most sums of a row and head.
const KEYS: usize = 32;
const PARTS: usize = ALL.div_ceil(KEYS);
/// Parts of a long recurrence; two gained 1% on an M5 Ultra, four and eight 3.6%.
const OVERLAPS: usize = 4;
/// Scores of one selection pass.
const SHEET: usize = 32 << 20;

/// What a rejected row needs to be scanned again.
pub(super) struct Scan {
    pub qkv: B,
    pub decay: B,
    pub beta: B,
}

#[derive(Default)]
pub(super) struct Scratch {
    /// Most rows of one window that memory was reserved for.
    pub most: usize,
    rows: usize,
    /// The states after so many rows of the window are kept too; 0: none.
    /// Only for a window of one long span: see `kept`.
    pub keep: usize,
    /// Most experts that a token uses in one block.
    used: usize,
    pub b: HashMap<&'static str, B>,
    /// Per DeltaNet layer: inputs of the recurrence and convolution tails,
    /// for windows of at most SMALL rows.
    pub scans: Vec<Scan>,
    pub tails: Vec<B>,
    /// Per QSA layer, the draft block last.
    pub raw: Vec<B>,
    /// Per lane, in the order of the cache: the next recurrent states and, for
    /// a span of one row, convolution tails. The cache takes them by a swap.
    pub states: Vec<Vec<(Component, B)>>,
    scores: Option<B>,
    /// The index blocks in F16, for "q4_score_tensor".
    pools: Option<B>,
}

const PLANES: &[(&str, DType, usize)] = &[
    ("x0", F32, 8192),
    ("x1", F32, 8192),
    ("norm", F32, 8192),
    ("down", F32, 4 * 260),
    ("low", F32, 256),
    // Of the experts' branch and of the mixer's; see Branch.
    ("coeff", F32, 4),
    ("mixer_coeff", F32, 4),
    ("mixed", F32, 2048),
    ("halves", F16, 2048),
    ("branch", F32, 2048),
    ("mixer", F32, 2048),
    ("wide", F32, 12288),
    ("rates", F32, 64),
    // Of the recurrence in windows of more than SMALL rows.
    ("conv", F32, 8192),
    ("decay", F32, 32),
    ("beta", F32, 32),
    ("core", F32, 4096),
    ("gated", F32, 4096),
    ("index", F32, 640),
    ("ranker", F32, 512),
    // "ranker" in F16, for "q4_score_tensor".
    ("cuts", F16, 512),
    ("picks", U32, 512),
    // For the target rows and for the draft rows of a window.
    ("phase", BF16, 2 * 128),
    ("router", F32, 257),
    ("shared", F32, 1024),
    ("active", F32, 512),
    ("base", F32, 2048),
    ("routed", F32, 8 * 2048),
    ("embeds", F32, 2048),
    ("ngram", F32, 2048),
    // Its last rows are saved when the window is done.
    ("normalized", F32, 8192),
    // For the rows of the model and for those of the output head.
    ("broken", U32, 2),
];

/// Name, the plane it shares, how many numbers per row lie before it, and width.
/// A mixer, the experts, the step between two blocks, the n-gram step and the
/// draft's input follow each other, and nothing here is needed by a later one.
const SHARED: &[(&str, &str, usize, usize)] = &[
    ("up", "routed", 0, 8192),
    ("query", "core", 0, 4096),
    ("gate", "conv", 0, 8 * 512),
    ("lift", "conv", 8 * 512, 8 * 512),
    ("pair", "wide", 0, 10240),
    ("opened", "routed", 0, 8192),
    ("fused", "routed", 0, 4 * 4096),
];

impl Scratch {
    pub fn new(used: usize) -> Self {
        Self { used, ..Self::default() }
    }

    fn plane(device: &MlxDevice, ty: DType, n: usize) -> Result<B> {
        Ok(device.alloc_buffer(n * ty.size_of(), ty, vec![n])?)
    }

    /// Room for `rows` packed rows. Contents do not survive a growth.
    pub fn reserve(
        &mut self,
        device: &MlxDevice,
        rows: usize,
        lanes: usize,
        joined: bool,
    ) -> Result<()> {
        // Room for any window at once, which is while the model loads: to
        // clear it later would hold up the first long prompts.
        let rows = if rows <= SMALL { SMALL } else { rows.max(self.most).max(super::WINDOW) };
        if self.rows < rows {
            for &(name, ty, width) in PLANES {
                self.b.insert(name, Self::plane(device, ty, rows * width)?);
            }
            for &(name, plane, at, width) in SHARED {
                let view = self.b[plane].slice_view((rows * at * 4) as u64, rows * width);
                self.b.insert(name, view);
            }
            let places = self.used.next_multiple_of(SLOTS);
            self.b.insert("ids", Self::plane(device, U32, rows * places)?);
            self.b.insert("weights", Self::plane(device, F32, rows * places)?);
            // For the flags of experts that only fill a group.
            self.b.insert("spare", Self::plane(device, U32, rows)?);
            if places > SLOTS {
                // In place of "router": the shared expert's gate is open.
                let mut open = Self::plane(device, F32, rows * 257)?;
                open.as_logical_mut_slice::<f32>()?.fill(100.0);
                self.b.insert("open", open);
            }
            self.b.insert("tiles", Self::plane(device, U32, (rows / 4 + 5) * TILE)?);
            self.raw = (0..=QSA)
                .map(|_| Self::plane(device, BF16, (rows + 4 * RAW_SLACK) * 256))
                .collect::<Result<_>>()?;
            self.rows = rows;
        }
        if self.scans.is_empty() {
            for name in ["first", "carry"] {
                self.b.insert(name, Self::plane(device, F32, 4 * 8192)?);
            }
            self.b.insert("logits", Self::plane(device, F32, SMALL * VOCAB)?);
            if joined {
                let parts = SMALL * 16 * PARTS;
                self.b.insert("parts", Self::plane(device, F32, parts * 256)?);
                self.b.insert("sums", Self::plane(device, F32, parts * 2)?);
            }
            for _ in 0..LAYERS - QSA {
                self.scans.push(Scan {
                    qkv: Self::plane(device, F32, SMALL * 8192)?,
                    decay: Self::plane(device, F32, SMALL * 32)?,
                    beta: Self::plane(device, F32, SMALL * 32)?,
                });
                self.tails.push(Self::plane(device, F32, SMALL * 32768)?);
            }
        }
        while self.states.len() < lanes {
            self.states.push(
                (0..LAYERS)
                    .flat_map(|i| {
                        let net = (i + 1) % 4 != 0;
                        [
                            (i == PLE_LAYER).then_some((Component::PleConvolution, 9 * 8192)),
                            net.then_some((Component::Recurrent(i), 32 * 128 * 128)),
                            net.then_some((Component::Convolution(i), 4 * 8192)),
                        ]
                    })
                    .flatten()
                    .map(|(c, n)| Ok((c, Self::plane(device, F32, n)?)))
                    .collect::<Result<_>>()?,
            );
        }
        Ok(())
    }

    pub fn write<T: bytemuck::Pod>(&mut self, name: &str, at: usize, values: &[T]) -> Result<()> {
        let plane = self.b.get_mut(name).context("Qwen4 scratch")?;
        plane.as_logical_mut_slice::<T>()?[at..at + values.len()].copy_from_slice(values);
        Ok(())
    }

    fn spare(&self, lane: usize, component: Component) -> Result<&B> {
        let mut all = self.states[lane].iter();
        let found = all.find(|(c, _)| *c == component);
        Ok(&found.context("Qwen4 scratch")?.1)
    }

    /// The recurrent state and the convolution tail of a layer after `keep` rows.
    /// Such a window has one lane, so the places of the others are free.
    pub fn kept(&self, layer: usize) -> Result<(&B, (&B, usize))> {
        let state = self.spare(1, Component::Recurrent(layer))?;
        Ok((state, (&self.tails[layer - layer / 4], 8 * 32768)))
    }

    /// Where the convolution tails of a span go.
    fn tail_at(&self, layer: usize, span: Span, row: usize) -> Result<(&B, usize)> {
        Ok(if span.rows == 1 {
            (self.spare(span.lane, Component::Convolution(layer))?, 0)
        } else {
            (&self.tails[layer - layer / 4], row * 32768)
        })
    }

    /// One coefficient per steered row or stream, and direction.
    pub fn steering(&mut self, device: &MlxDevice, rows: usize, rank: usize) -> Result<()> {
        let need = 4 * rows * rank;
        if self.b.get("steer").is_none_or(|b| b.element_count() < need) {
            self.b.insert("steer", Self::plane(device, F32, need)?);
        }
        Ok(())
    }

    /// The open index block of a span, from the cache.
    pub fn open(&mut self, cache: &Cache, layer: usize, span: Span) -> Result<()> {
        let n = (span.prefix - span.block) * 256;
        if n != 0 {
            let tail: &[u8] = cache.read(Component::RawTail(layer))?;
            let raw = self.raw[layer / 4].as_logical_mut_slice::<u16>()?;
            bytemuck::cast_slice_mut(&mut raw[span.raw * 256..][..n]).copy_from_slice(&tail[..n * 2]);
        }
        Ok(())
    }

    /// The rows of the block that is open after `end` rows, zero padded.
    pub fn tail(&self, layer: usize, span: Span, end: usize) -> Result<Vec<u8>> {
        let open = end % 4;
        let first = (span.raw + end - open - span.block) * 256;
        let raw = self.raw[layer / 4].as_logical_slice::<u16>()?;
        let mut tail = bytemuck::cast_slice(&raw[first..first + open * 256]).to_vec();
        tail.resize(4 * 256 * 2, 0);
        Ok(tail)
    }

    pub fn phases(&mut self, at: usize, tokens: impl Iterator<Item = Token>) -> Result<()> {
        // T,H,W are interleaved up to the last frequency.
        static INVERSE: LazyLock<[f32; 32]> =
            LazyLock::new(|| std::array::from_fn(|i| 1.0 / 1e7f32.powf(i as f32 / 32.0)));
        let plane = self.b.get_mut("phase").context("Qwen4 scratch")?;
        let rows = &mut plane.as_logical_mut_slice::<bf16>()?[at * 128..];
        for (token, row) in tokens.zip(rows.chunks_exact_mut(128)) {
            for j in 0..32 {
                let (s, c) = (token.rope[j % 3] as f32 * INVERSE[j]).sin_cos();
                for k in [j, j + 32] {
                    row[k] = bf16::from_f32(c);
                    row[64 + k] = bf16::from_f32(s);
                }
            }
        }
        Ok(())
    }
}

/// The output of a layer's experts, or of its attention or recurrence, until
/// it is added to the streams.
#[derive(Clone, Copy)]
pub(super) enum Branch {
    Mixer,
    Experts,
}

impl Branch {
    /// Its rows and their four stream coefficients.
    pub fn planes(self) -> (&'static str, &'static str) {
        match self {
            Self::Mixer => ("mixer", "mixer_coeff"),
            Self::Experts => ("branch", "coeff"),
        }
    }
}

/// The residual streams between two mixers: a buffer, the last branch if it
/// still has to be added to it, and the layer whose steering then has to be
/// taken from it; a short window has its coefficients in "steer". `held`: the
/// experts' branch before a pending mixer's was only added for the reader, too.
#[derive(Clone, Copy)]
pub(super) struct Streams {
    pub at: &'static str,
    pub pending: Option<Branch>,
    pub held: bool,
    pub steer: Option<usize>,
}

/// What no index block of a layer is longer than, if its values are small enough
/// for "q4_pick". A normalized and rotated value is at most 16 times the largest
/// weight of its norm, and the parts that the kernel sums hold values up to 271.
fn bounded(w: &Block) -> Result<Option<f32>> {
    let mut most = 0f32;
    for name in ["indexer.q_norm.weight", "indexer.k_norm.weight"] {
        let weights = w.get(name)?.data.as_logical_slice::<f32>()?;
        if !weights.iter().all(|v| v.abs() <= 16.0) {
            return Ok(None);
        }
        most = weights.iter().fold(0.0, |a, v| a.max(v.abs()));
    }
    // 128 normalized values, rounded to BF16.
    Ok(Some(most * 128f32.sqrt() * 1.01))
}

pub(super) fn blocks(w: &super::load::Bank) -> bool {
    !matches!(w.ty, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32)
}

impl Streams {
    pub fn new(at: &'static str) -> Self {
        Self { at, pending: None, held: false, steer: None }
    }

    /// The buffers of the pending branch. A kernel without one reads neither.
    pub fn branch(self) -> (&'static str, &'static str) {
        self.pending.unwrap_or(Branch::Experts).planes()
    }

    pub fn other(self) -> &'static str {
        if self.at == "x0" {
            "x1"
        } else {
            "x0"
        }
    }
}

pub(super) struct Run<'a, 'g, 'd> {
    pub pass: &'a mut Pass<'g, 'd>,
    pub s: &'a Scratch,
    pub caches: &'a [&'a Cache],
    pub spans: &'a [Span],
    pub rows: usize,
    /// First row in "phase".
    pub phase: usize,
    /// First row in "broken" for the flags of `settle` and `read`.
    pub flags: usize,
    pub glp: Option<&'a super::steer::Steering>,
    pub seen: Option<&'a RefCell<Vec<Vec<f32>>>>,
}

impl Run<'_, '_, '_> {
    /// Add a pending branch and optionally normalize the streams. `hold`: write
    /// only the normalized rows, and add the branch again the next time. The
    /// streams are the largest rows of a window, and this writes them once a
    /// layer, not twice.
    pub fn settle(&mut self, x: &mut Streams, norm: Option<&B>, cut: usize, hold: bool) -> Result<()> {
        if x.steer.is_some() && self.rows > SMALL {
            return self.settle_steered(x, norm, cut, hold);
        }
        if let Some(layer) = x.steer.take() {
            if x.pending.is_some() {
                self.settle(x, None, 0, false)?;
            } else {
                self.pass.barrier();
            }
            self.unsteer(layer, x.at)?;
        }
        let s = self.s;
        let to = x.other();
        let hold = hold && x.pending.is_some();
        let flags = usize::from(x.pending.is_some())
            + 2 * usize::from(norm.is_some())
            + 4 * usize::from(x.held)
            + 8 * usize::from(hold);
        if flags == 0 {
            return Ok(());
        }
        let (branch, coeff) = x.branch();
        let (held, held_coeff) = Branch::Experts.planes();
        let wide = self.rows > SMALL;
        self.pass.barrier();
        self.pass.run(
            if wide { "q4_streams_wide" } else { "q4_streams" },
            [self.rows, flags, cut, 0],
            &[
                (1, &s.b[x.at], 0),
                (2, &s.b[coeff], 0),
                (3, &s.b[branch], 0),
                (4, norm.unwrap_or(&s.b["norm"]), 0),
                (5, &s.b[to], 0),
                (6, &s.b["norm"], 0),
                (7, &s.b["broken"], self.flags),
                (8, &s.b[held_coeff], 0),
                (9, &s.b[held], 0),
            ],
            if wide { Size::Groups(self.rows, 1, 256) } else { Size::Groups(4, self.rows, 256) },
        )?;
        if hold {
            *x = Streams { held: true, ..Streams::new(x.at) };
        } else if x.pending.is_some() {
            *x = Streams::new(to);
        }
        self.pass.barrier();
        Ok(())
    }

    /// Collapse the streams into "mixed" through one hyper-connection. `cut`:
    /// for the matrices that read "mixed".
    pub fn read(&mut self, w: &Block, keys: [&str; 3], x: &mut Streams, cut: usize) -> Result<()> {
        let (s, rows) = (self.s, self.rows);
        let mixer = keys == ATTN;
        let (_, coeff) = if mixer { Branch::Mixer } else { Branch::Experts }.planes();
        let [norm, down, up] = [w.get(keys[0])?, w.get(keys[1])?, w.get(keys[2])?];
        let kernels = match (down.ty, up.ty) {
            _ if rows > SMALL || !self.pass.joined() => None,
            (GgmlType::Q8_0, GgmlType::Q8_0) => Some(("q4_down_q8", "q4_up_q8")),
            (GgmlType::Q8_0, GgmlType::BF16) => Some(("q4_down_q8", "q4_up_bf16")),
            (GgmlType::BF16, GgmlType::Q8_0) => Some(("q4_down_bf16", "q4_up_q8")),
            (GgmlType::BF16, GgmlType::BF16) => Some(("q4_down_bf16", "q4_up_bf16")),
            _ => None,
        };
        if let Some((first, second)) = kernels {
            let to = x.other();
            // Without steering the kernel reads neither of the two.
            let (coefficients, direction) = match (self.glp, x.steer) {
                (Some(glp), Some(layer)) => (&s.b["steer"], glp.direction(layer)?),
                _ => (&s.b[coeff], &norm.data),
            };
            let (branch, branch_coeff) = x.branch();
            self.pass.barrier();
            self.pass.run(
                if rows == 1 { first } else { "q4_norm" },
                [rows, down.rows, usize::from(x.pending.is_some()), usize::from(x.steer.is_some())],
                &[
                    (1, &down.data, 0),
                    (2, &s.b[x.at], 0),
                    (3, &s.b[branch_coeff], 0),
                    (4, &s.b[branch], 0),
                    (5, &norm.data, 0),
                    (6, &s.b[to], 0),
                    (7, &s.b["norm"], 0),
                    (8, &s.b["down"], 0),
                    (9, coefficients, 0),
                    (10, direction, 0),
                ],
                if rows == 1 { Size::Groups(down.rows.div_ceil(8), 4, 256) } else { Size::Groups(4 * rows, 1, 256) },
            )?;
            if rows > 1 {
                self.pass.barrier();
                self.pass.down_rows(down, &s.b["norm"], &s.b["down"], rows)?;
            }
            if x.pending.is_some() || x.steer.is_some() {
                *x = Streams::new(to);
            }
            self.pass.barrier();
            self.pass.run(
                second,
                [rows, down.rows, 0, 0],
                &[
                    (1, &up.data, 0),
                    (2, &s.b["down"], 0),
                    (3, &s.b["norm"], 0),
                    (4, &s.b[coeff], 0),
                    (5, &s.b["mixed"], 0),
                ],
                Size::Groups(128, rows, 256),
            )?;
            self.pass.barrier();
            return Ok(());
        }
        self.settle(x, Some(&norm.data), self.pass.cut(&[down], rows), mixer && rows > SMALL)?;
        // One product per stream, at the same time. A single product of 8192
        // inputs keeps only a few cores busy.
        let half = self.pass.halves(down, rows);
        let size = if half { 2 } else { 4 };
        for stream in 0..4 {
            let x = s.b["norm"].slice_view((stream * rows * 2048 * size) as u64, rows * 2048);
            let y = s.b["down"].slice_view((stream * rows * down.rows * 4) as u64, rows * down.rows);
            self.product(&down.stream(stream), &x, &x, &y)?;
        }
        self.pass.barrier();
        self.pass.run(
            "q4_low",
            [rows, down.rows, self.pass.cut(&[up], rows), 0],
            &[(1, &s.b["down"], 0), (2, &s.b["low"], 0), (3, &s.b[coeff], 0), (4, &s.b["broken"], self.flags)],
            Size::Threads(down.rows, rows, 32),
        )?;
        self.pass.barrier();
        // One kernel for both steps is faster only for the long windows.
        let joined = match up.ty {
            GgmlType::BF16 if rows >= 512 => Some("q4_lift_tensor"),
            GgmlType::Q8_0 if rows >= 512 => Some("q4_lift_q8_tensor"),
            _ => None,
        };
        if let Some(name) = joined.filter(|_| half && self.pass.halves(up, rows)) {
            self.pass.run(
                name,
                [rows, cut, 0, 0],
                &[
                    (1, &up.data, 0),
                    (2, &s.b["low"], 0),
                    (3, &s.b["norm"], 0),
                    (4, &s.b["mixed"], 0),
                    (5, &s.b["halves"], 0),
                    (6, &s.b["broken"], self.flags),
                ],
                Size::Groups(2048 / 32, rows.div_ceil(128), 128),
            )?;
            self.pass.barrier();
            return Ok(());
        }
        self.product(up, &s.b["low"], &s.b["low"], &s.b["up"])?;
        self.pass.barrier();
        self.pass.run(
            "q4_mix",
            [rows, cut, usize::from(half), 0],
            &[(1, &s.b["up"], 0), (2, &s.b["norm"], 0), (3, &s.b["mixed"], 0), (4, &s.b["halves"], 0), (5, &s.b["broken"], self.flags)],
            Size::Threads(2048, rows, 256),
        )?;
        self.pass.barrier();
        Ok(())
    }

    /// `y = x * w` for all rows, from "halves" if the product reads F16.
    fn product(&mut self, w: &super::load::Lin, x: &B, halves: &B, y: &B) -> Result<()> {
        if self.pass.halves(w, self.rows) {
            self.pass.lin_half(w, halves, y, self.rows)
        } else {
            self.pass.lin(w, x, y, self.rows)
        }
    }

    fn from_mixed(&mut self, w: &super::load::Lin, y: &B) -> Result<()> {
        self.product(w, &self.s.b["mixed"], &self.s.b["halves"], y)
    }

    pub fn layer(&mut self, w: &Block, layer: usize, x: &mut Streams) -> Result<()> {
        let attention = (layer + 1) % 4 == 0 || layer == LAYERS;
        let readers = if attention { QSA_IN } else { DELTA_IN };
        self.read(w, ATTN, x, self.pass.cut(&w.all(readers)?, self.rows))?;
        if attention {
            self.heads(w, layer, true)?;
            self.attend(w, layer)?;
        } else {
            self.delta(w, layer)?;
        }
        self.steer_mixer(layer)?;
        x.pending = Some(Branch::Mixer);
        let cut = self.pass.cut(&w.all(FFN_IN)?, self.rows);
        // "halves" holds rounded rows, so nobody may need the exact ones.
        let half = cut & 1 != 0 && self.pass.half_experts(w.experts.as_ref().context("missing Qwen4 experts")?, self.rows)?;
        self.read(w, FFN, x, cut | 2 * usize::from(half))?;
        self.experts(w, half)?;
        self.steer_experts(layer)?;
        x.pending = Some(Branch::Experts);
        self.steer_streams(layer, x)
    }

    fn delta(&mut self, w: &Block, layer: usize) -> Result<()> {
        let (s, rows) = (self.s, self.rows);
        let index = layer - layer / 4;
        let small = rows <= SMALL;
        let (qkv, decay, beta) = if small {
            let scan = &s.scans[index];
            (&scan.qkv, &scan.decay, &scan.beta)
        } else {
            (&s.b["conv"], &s.b["decay"], &s.b["beta"])
        };
        self.from_mixed(w.get("attn_qkv_gate.weight")?, &s.b["wide"])?;
        self.from_mixed(w.get("ssm_beta_alpha.weight")?, &s.b["rates"])?;
        self.pass.barrier();
        // Nothing of one row can be rejected, so it needs no "scans".
        let one = self.spans.iter().all(|span| span.rows == 1 && span.prefix != 0);
        if one && self.pass.joined() {
            for span in self.spans {
                let cache = self.caches[span.lane];
                let (tails, at) = s.tail_at(layer, *span, self.tail_row(*span, 0))?;
                self.pass.run(
                    "q4_delta",
                    [0],
                    &[
                        (1, &s.b["wide"], span.start * 12288),
                        (2, &w.get("ssm_conv1d.weight")?.data, 0),
                        (3, cache.plane(Component::Convolution(layer))?, 0),
                        (4, tails, at),
                        (5, &s.b["rates"], span.start * 64),
                        (6, &w.get("ssm_a")?.data, 0),
                        (7, &w.get("ssm_dt.bias")?.data, 0),
                        (8, &w.get("ssm_norm.weight")?.data, 0),
                        (9, cache.plane(Component::Recurrent(layer))?, 0),
                        (10, s.spare(span.lane, Component::Recurrent(layer))?, 0),
                        (11, &s.b["gated"], span.start * 4096),
                    ],
                    Size::Groups(32, 1, 1024),
                )?;
            }
            self.pass.barrier();
            return self.pass.lin(w.get("ssm_out.weight")?, &s.b["gated"], &s.b["mixer"], rows);
        }
        // The recurrence leaves room on the GPU: a long span does it in OVERLAPS parts,
        // each beside the convolution of the next and the output of the last one.
        let parts = if matches!(self.spans, [span] if self.wide(span.rows) && span.rows >= 1024) { OVERLAPS } else { 1 };
        let part = rows.div_ceil(parts).next_multiple_of(8);
        self.convolve(w, layer, qkv, 0, part)?;
        self.pass.run(
            "q4_decay",
            [rows, 0, 0, 0],
            &[
                (1, &s.b["rates"], 0),
                (2, &w.get("ssm_a")?.data, 0),
                (3, &w.get("ssm_dt.bias")?.data, 0),
                (4, decay, 0),
                (5, beta, 0),
            ],
            Size::Threads(32, rows, 32),
        )?;
        for i in 0..parts {
            self.pass.barrier();
            if parts == 1 {
                for span in self.spans {
                    self.recur(layer, *span, 0..span.rows, [qkv, decay, beta])?;
                }
                continue;
            }
            let first = i * part;
            self.recur(layer, self.spans[0], first..rows.min(first + part), [qkv, decay, beta])?;
            if i + 1 < parts {
                self.convolve(w, layer, qkv, first + part, part)?;
            }
            if i > 0 {
                self.delta_out(w, first - part, part)?;
            }
        }
        self.pass.barrier();
        let done = if parts == 1 { 0 } else { (parts - 1) * part };
        self.delta_out(w, done, rows - done)?;
        self.pass.barrier();
        self.product(w.get("ssm_out.weight")?, &s.b["gated"], &s.b["gated"], &s.b["mixer"])
    }

    /// The convolutions of `rows` rows of every span from `first` on; only
    /// "q4_conv_wide" can leave some out.
    fn convolve(&mut self, w: &Block, layer: usize, qkv: &B, first: usize, rows: usize) -> Result<()> {
        let s = self.s;
        let small = self.rows <= SMALL;
        for span in self.spans {
            let history = self.caches[span.lane].plane(Component::Convolution(layer))?;
            let (tails, at) = s.tail_at(layer, *span, self.tail_row(*span, 0))?;
            let wide = self.wide(span.rows);
            self.pass.run(
                if wide { "q4_conv_wide" } else { "q4_conv" },
                [span.rows, if wide { s.keep } else { usize::from(small) }, usize::from(span.prefix != 0), first],
                &[
                    (1, &s.b["wide"], span.start * 12288),
                    (2, &w.get("ssm_conv1d.weight")?.data, 0),
                    (3, history, 0),
                    (4, tails, at),
                    (5, qkv, span.start * 8192),
                ],
                if wide { Size::Groups(rows.min(span.rows - first), 1, 256) } else { Size::Threads(8192, span.rows, 256) },
            )?;
        }
        Ok(())
    }

    /// The gated output of `rows` rows of the window from `first` on.
    fn delta_out(&mut self, w: &Block, first: usize, rows: usize) -> Result<()> {
        let s = self.s;
        let cut = self.pass.cut(&[w.get("ssm_out.weight")?], self.rows);
        let width = if cut & 2 != 0 { 2048 } else { 4096 };
        self.pass.run(
            "q4_delta_out",
            [rows, cut, 0, 0],
            &[
                (1, &s.b["core"], first * 4096),
                (2, &s.b["wide"], first * 12288),
                (3, &w.get("ssm_norm.weight")?.data, 0),
                (4, &s.b["gated"], first * width),
                (5, &s.b["broken"], first),
            ],
            Size::Threads(rows * 1024, 1, 32),
        )
    }

    /// Where the convolution tail after `row` of a span is.
    pub fn tail_row(&self, span: Span, row: usize) -> usize {
        if self.rows <= SMALL {
            span.start + row
        } else {
            span.lane
        }
    }

    /// Whether "q4_conv_wide" and "q4_scan_wide" read so many rows of a span.
    /// Written for the GPUs that have matrix units; no other was measured.
    fn wide(&self, rows: usize) -> bool {
        self.pass.tensor() && rows > SMALL
    }

    /// The recurrence of some rows of a span, after that of the rows before them.
    /// It goes on from the state that those left.
    fn recur(&mut self, layer: usize, span: Span, rows: Range<usize>, inputs: [&B; 3]) -> Result<()> {
        let s = self.s;
        let end = s.spare(span.lane, Component::Recurrent(layer))?;
        let mut first = rows.start;
        while first < rows.end {
            let last = if first < s.keep { rows.end.min(s.keep) } else { rows.end };
            let from = match first {
                0 => self.caches[span.lane].plane(Component::Recurrent(layer))?,
                n if n == s.keep => s.kept(layer)?.0,
                _ => end,
            };
            let to = if last == s.keep { s.kept(layer)?.0 } else { end };
            if first > rows.start {
                self.pass.barrier();
            }
            let now = Span { start: span.start + first, rows: last - first, prefix: span.prefix + first, ..span };
            // "q4_conv_wide" wrote the inputs of the whole span, also of a short part.
            self.scan(now, inputs, now.rows, [false, self.wide(span.rows)], [from, to])?;
            first = last;
        }
        Ok(())
    }

    /// `again`: only the state is wanted. `wide`: as `convolve` read the span.
    fn scan(
        &mut self,
        span: Span,
        [qkv, decay, beta]: [&B; 3],
        rows: usize,
        [again, wide]: [bool; 2],
        [initial, state]: [&B; 2],
    ) -> Result<()> {
        self.pass.run(
            if wide { "q4_scan_wide" } else { "q4_scan" },
            [rows, usize::from(again), usize::from(span.prefix != 0), 0],
            &[
                (1, qkv, span.start * 8192),
                (2, decay, span.start * 32),
                (3, beta, span.start * 32),
                (4, initial, 0),
                (5, state, 0),
                (6, &self.s.b["core"], span.start * 4096),
            ],
            Size::Groups(8, 32, 128),
        )
    }

    /// Recompute the recurrent states of a span as of its first `rows` rows.
    pub fn rewind(&mut self, span: Span, rows: usize) -> Result<()> {
        for layer in (0..LAYERS).filter(|i| (i + 1) % 4 != 0) {
            let scan = &self.s.scans[layer - layer / 4];
            let component = Component::Recurrent(layer);
            let states = [self.caches[span.lane].plane(component)?, self.s.spare(span.lane, component)?];
            self.scan(span, [&scan.qkv, &scan.decay, &scan.beta], rows, [true, self.wide(span.rows)], states)?;
        }
        Ok(())
    }

    /// Project "mixed" to heads. Keys, values and completed index pools go
    /// to their final place, past the rows that the cache holds.
    /// `asks`: the rows attend, so their queries are wanted as well.
    pub fn heads(&mut self, w: &Block, layer: usize, asks: bool) -> Result<()> {
        let s = self.s;
        if asks {
            self.from_mixed(w.get("heads")?, &s.b["wide"])?;
            self.from_mixed(w.get("index")?, &s.b["index"])?;
        } else {
            self.from_mixed(&w.get("heads")?.part(8192..9216), &s.b["wide"])?;
            self.from_mixed(&w.get("index")?.part(512..640), &s.b["index"])?;
        }
        self.pass.barrier();
        let raw = &s.raw[layer / 4];
        let tensor = self.pass.tensor();
        for span in self.spans {
            let cache = self.caches[span.lane];
            let tiled = usize::from(tensor && span.rows > SMALL);
            if !asks {
                self.pass.run(
                    "q4_keys",
                    [span.rows, span.prefix, span.prefix - span.block, 0],
                    &[
                        (1, &s.b["wide"], span.start * 1024),
                        (4, &s.b["index"], span.start * 128),
                        (6, &w.get("attn_k_norm.weight")?.data, 0),
                        (8, &s.b["phase"], (self.phase + span.start) * 128),
                        (10, cache.plane(Component::Keys(layer))?, 0),
                        (11, cache.plane(Component::Values(layer))?, 0),
                        (13, raw, span.raw * 256),
                    ],
                    Size::Groups(span.rows, 1, 5 * 32),
                )?;
                continue;
            }
            self.pass.run(
                "q4_heads",
                [span.rows, span.prefix, span.prefix - span.block, tiled],
                &[
                    (1, &s.b["wide"], span.start * 9216),
                    (4, &s.b["index"], span.start * 640),
                    (5, &w.get("attn_q_norm.weight")?.data, 0),
                    (6, &w.get("attn_k_norm.weight")?.data, 0),
                    (7, &w.get("indexer.q_norm.weight")?.data, 0),
                    (8, &s.b["phase"], (self.phase + span.start) * 128),
                    (9, &s.b["query"], span.start * 4096),
                    (10, cache.plane(Component::Keys(layer))?, 0),
                    (11, cache.plane(Component::Values(layer))?, 0),
                    (12, &s.b["ranker"], span.start * 512),
                    (13, raw, span.raw * 256),
                ],
                Size::Groups(span.rows, 1, 25 * 32),
            )?;
        }
        self.pass.barrier();
        for span in self.spans {
            let first = span.prefix / 4;
            let count = (span.prefix + span.rows) / 4 - first;
            if count != 0 {
                self.pass.run(
                    "q4_pool",
                    [span.rows, first, 0, 0],
                    &[
                        (1, raw, (span.raw + first * 4 - span.block) * 256),
                        (2, &w.get("indexer.k_norm.weight")?.data, 0),
                        (3, self.caches[span.lane].plane(Component::Pools(layer))?, 0),
                    ],
                    Size::Threads(count * 32, 1, 32),
                )?;
            }
        }
        self.pass.barrier();
        Ok(())
    }

    fn attend(&mut self, w: &Block, layer: usize) -> Result<()> {
        let s = self.s;
        for span in self.spans {
            let end = span.prefix + span.rows;
            if end > ALL {
                let sheet = s.scores.as_ref().context("Qwen4 score sheet")?;
                let width = end / 4;
                let pools = self.caches[span.lane].plane(Component::Pools(layer))?;
                let step = (SHEET / width).min(span.rows);
                let threads = self.pass.picks();
                let cuts = &s.b["cuts"];
                let ranks = self.pass.tensor() && span.rows > SMALL;
                let near = s.pools.as_ref().zip(if ranks { bounded(w)? } else { None });
                if let Some((halves, _)) = near {
                    self.pass.run(
                        "q4_half_query",
                        [0],
                        &[(1, &s.b["ranker"], span.start * 512), (2, cuts, span.start * 512)],
                        Size::Threads(span.rows * 512, 1, 256),
                    )?;
                    self.pass.run(
                        "q4_half_pools",
                        [0],
                        &[(1, pools, 0), (2, halves, 0)],
                        Size::Threads(width * 128, 1, 256),
                    )?;
                    self.pass.barrier();
                }
                for at in (0..span.rows).step_by(step) {
                    let (rows, row) = (step.min(span.rows - at), span.start + at);
                    let params = [rows, span.prefix + at, width, 0];
                    let (ranker, picks) = ((&s.b["ranker"], row * 512), (&s.b["picks"], row * 512));
                    if let Some((halves, longest)) = near {
                        self.pass.run(
                            "q4_score_tensor",
                            params,
                            &[(1, cuts, row * 512), (2, halves, 0), (3, sheet, 0)],
                            Size::Groups(width.div_ceil(64), rows.div_ceil(32), 128),
                        )?;
                        self.pass.barrier();
                        self.pass.run(
                            "q4_pick",
                            [rows, span.prefix + at, width, longest.to_bits() as usize],
                            &[(1, sheet, 0), (2, picks.0, picks.1), (3, ranker.0, ranker.1), (4, pools, 0)],
                            Size::Groups(rows, 1, threads),
                        )?;
                    } else {
                        self.pass.run(
                            "q4_score",
                            params,
                            &[(1, ranker.0, ranker.1), (2, pools, 0), (3, sheet, 0)],
                            Size::Groups(width.div_ceil(8), rows, 256),
                        )?;
                        self.pass.barrier();
                        self.pass.run(
                            "q4_select",
                            params,
                            &[(1, sheet, 0), (2, picks.0, picks.1)],
                            Size::Groups(rows, 1, threads),
                        )?;
                    }
                    self.pass.barrier();
                }
            }
        }
        let output = w.get("attn_output.weight")?;
        let cut = self.pass.cut(&[output], self.rows);
        // Where the rows of a span start in "gated", in F32 numbers: the product
        // reads all rows of the window as one block, which is half as long in F16.
        let gated = |span: &Span| span.start * if cut & 2 != 0 { 2048 } else { 4096 };
        let mut parts = Vec::new();
        for span in self.spans {
            let cache = self.caches[span.lane];
            let selected = usize::from(span.prefix + span.rows > ALL);
            if self.pass.tensor() && span.rows > SMALL {
                let tiles = span.rows.div_ceil(4);
                self.pass.run(
                    "q4_tiles",
                    [span.rows, span.prefix, selected, 0],
                    &[(1, &s.b["picks"], span.start * 512), (2, &s.b["tiles"], (span.start / 4 + span.lane) * TILE)],
                    Size::Groups(tiles, 1, 32),
                )?;
                self.pass.barrier();
                self.pass.run(
                    "q4_attend_tensor",
                    [span.rows, span.prefix, cut, 0],
                    &[
                        (1, &s.b["query"], span.start * 4096),
                        (2, cache.plane(Component::Keys(layer))?, 0),
                        (3, cache.plane(Component::Values(layer))?, 0),
                        (4, &s.b["tiles"], (span.start / 4 + span.lane) * TILE),
                        (5, &s.b["wide"], span.start * 9216),
                        (6, &s.b["gated"], gated(span)),
                        (7, &s.b["broken"], span.start),
                    ],
                    Size::Groups(2, tiles, 256),
                )?;
                continue;
            }
            let params = [span.rows, span.prefix, selected, cut];
            let keys = cache.plane(Component::Keys(layer))?;
            let values = cache.plane(Component::Values(layer))?;
            // By the length of the window: a short span can start late in a
            // long one, and "parts" has room for a short window only.
            if self.rows <= SMALL && self.pass.joined() {
                // Above ALL keys a row sees 2,048 of them and its open block.
                let count = (span.prefix + span.rows).min(ALL).div_ceil(KEYS);
                let at = span.start * 16 * PARTS;
                self.pass.run(
                    "q4_attend_parts",
                    params,
                    &[
                        (1, &s.b["query"], span.start * 4096),
                        (2, keys, 0),
                        (3, values, 0),
                        (4, &s.b["picks"], span.start * 512),
                        (5, &s.b["parts"], at * 256),
                        (6, &s.b["sums"], at * 2),
                    ],
                    Size::Groups(count, 2 * span.rows, 256),
                )?;
                parts.push((span, params));
                continue;
            }
            let (name, size) = if span.rows <= SMALL {
                ("q4_attend", Size::Groups(16, span.rows, 256))
            } else {
                ("q4_attend_wide", Size::Groups(2, span.rows, 128))
            };
            self.pass.run(
                name,
                params,
                &[
                    (1, &s.b["query"], span.start * 4096),
                    (2, keys, 0),
                    (3, values, 0),
                    (4, &s.b["picks"], span.start * 512),
                    (5, &s.b["wide"], span.start * 9216),
                    (6, &s.b["gated"], gated(span)),
                    (7, &s.b["broken"], span.start),
                ],
                size,
            )?;
        }
        if !parts.is_empty() {
            self.pass.barrier();
        }
        for (span, params) in parts {
            let at = span.start * 16 * PARTS;
            self.pass.run(
                "q4_attend_sum",
                params,
                &[
                    (1, &s.b["parts"], at * 256),
                    (2, &s.b["sums"], at * 2),
                    (3, &s.b["wide"], span.start * 9216),
                    (4, &s.b["gated"], gated(span)),
                ],
                Size::Groups(16, span.rows, 256),
            )?;
        }
        self.pass.barrier();
        self.product(output, &s.b["gated"], &s.b["gated"], &s.b["mixer"])
    }

    /// `half`: the experts read F16 rows.
    fn experts(&mut self, w: &Block, half: bool) -> Result<()> {
        let (s, rows) = (self.s, self.rows);
        let b = |name: &str| &s.b[name];
        let [gate, up, down] = w.experts.as_ref().context("missing Qwen4 experts")?;
        // Nothing else needs this plane until the next layer.
        let halves = b("wide");
        let router = w.get("router")?;
        let whole = router.rows == EXPERTS + 1;
        let logits = b(if whole { "router" } else { "wide" });
        let down_shared = w.get("ffn_down_shexp.weight")?;
        // A wider one takes planes of the mixer, which is done.
        let width = down_shared.width;
        let [shared, active] = if width <= 512 { ["shared", "active"] } else { ["gated", "core"] }.map(b);
        self.from_mixed(router, logits)?;
        self.from_mixed(w.get("ffn_gate_up_shexp.weight")?, shared)?;
        self.pass.barrier();
        if w.used != SLOTS {
            self.pass.run(
                "q4_route_used",
                [rows, router.rows - 1, w.used, 0],
                &[(1, logits, 0), (2, b("ids"), 0), (3, b("weights"), 0), (4, b("router"), 0)],
                Size::Threads(rows * 32, 1, 32),
            )?;
        } else if whole {
            self.pass.run(
                "q4_route",
                [rows, 0, 0, 0],
                &[(1, logits, 0), (2, b("ids"), 0), (3, b("weights"), 0)],
                Size::Threads(rows * 32, 1, 32),
            )?;
        } else {
            self.pass.run(
                "q4_route_few",
                [rows, router.rows - 1, 0, 0],
                &[(1, logits, 0), (2, b("ids"), 0), (3, b("weights"), 0), (4, b("router"), 0)],
                Size::Threads(rows * 32, 1, 32),
            )?;
        }
        self.pass.run(
            "q4_swiglu",
            [rows, 2 * width, self.pass.cut(&[down_shared], rows), width],
            &[(1, shared, 0), (2, shared, width), (3, active, 0), (4, b("broken"), 0)],
            Size::Threads(width, rows, 256),
        )?;
        self.pass.barrier();
        let tiles = half && self.pass.expert_tiles([gate, up, down], rows)?;
        if tiles {
            // One threadgroup, so that it takes no time beside a product.
            let ids = b("ids").slice_view(0, rows * SLOTS);
            self.pass.list_tiles(&ids, rows)?;
        }
        self.product(down_shared, active, active, b("base"))?;
        // Kernels that join steps for few rows, by the types of the tensors.
        let few = rows <= SMALL && self.pass.joined();
        let joined = match (gate.ty, up.ty) {
            _ if !few || gate.stride != up.stride => None,
            (GgmlType::Q4_K, GgmlType::Q4_K) => Some("q4_gate_up_q4k"),
            (GgmlType::Q5_K, GgmlType::Q5_K) => Some("q4_gate_up_q5k"),
            _ => None,
        };
        let sum = match down.ty {
            _ if !few => None,
            GgmlType::Q4_K => Some("q4_down_sum_q4k"),
            GgmlType::Q5_K => Some("q4_down_sum_q5k"),
            GgmlType::Q6_K => Some("q4_down_sum_q6k"),
            _ => None,
        };
        for group in 0..w.used.div_ceil(SLOTS) {
            let (at, n) = (group * rows * SLOTS, rows * SLOTS);
            let [ids, weights] = [b("ids"), b("weights")].map(|p| p.slice_view(4 * at as u64, n));
            // Later groups add to the sum so far instead of the shared expert.
            let [shared, open] = if group == 0 { ["base", "router"] } else { ["branch", "open"] }.map(b);
            let filled = w.used - group * SLOTS;
            let flags = b(if filled < SLOTS { "spare" } else { "broken" });
            if group > 0 {
                self.pass.barrier();
            }
            if tiles {
                if group > 0 {
                    self.pass.list_tiles(&ids, rows)?;
                }
                let bufs = [b("halves"), halves, flags];
                self.pass.gate_up_tiles([gate, up], bufs, rows)?;
            } else if let Some(name) = joined {
                self.pass.run(
                    name,
                    [rows, gate.stride, 0, 0],
                    &[
                        (1, &gate.data, 0),
                        (2, &up.data, 0),
                        (3, b("mixed"), 0),
                        (4, &ids, 0),
                        (5, b("gate"), 0),
                    ],
                    Size::Groups(256, rows * 8, 64),
                )?;
            } else {
                let (act, to) = if half {
                    let products = [(gate, b("gate")), (up, b("lift"))];
                    // One call runs them side by side.
                    let calls = if gate.ty == up.ty && gate.stride == up.stride { 2 } else { 1 };
                    for (i, products) in products.chunks(calls).enumerate() {
                        self.pass.experts_half(products, b("halves"), &ids, rows, [false, i != 0])?;
                    }
                    ("q4_swiglu_experts", halves)
                } else {
                    self.pass.gate_up([gate, up], b("mixed"), &ids, [b("gate"), b("lift")], rows)?;
                    ("q4_swiglu", b("gate"))
                };
                self.pass.barrier();
                self.pass.run(
                    act,
                    [rows, 512, 0, 512],
                    &[(1, b("gate"), 0), (2, b("lift"), 0), (3, to, 0), (4, flags, 0)],
                    Size::Threads(512, rows * 8, 256),
                )?;
            }
            if filled < SLOTS {
                self.pass.barrier();
                let (plane, width) = if half { (halves, 512) } else { (b("gate"), 1024) };
                let size = Size::Threads(width, rows * SLOTS, 256);
                self.pass.run("q4_clear", [rows, filled, width, half as usize], &[(1, plane, 0), (2, b("broken"), 0)], size)?;
            }
            self.pass.barrier();
            if let Some(name) = sum {
                self.pass.run(
                    name,
                    [rows, down.stride, 0, 0],
                    &[
                        (1, &down.data, 0),
                        (2, b("gate"), 0),
                        (3, &ids, 0),
                        (4, &weights, 0),
                        (5, shared, 0),
                        (6, open, 0),
                        (7, b("branch"), 0),
                    ],
                    Size::Groups(1024, rows, 64),
                )?;
                continue;
            }
            if tiles {
                self.pass.down_tiles(down, halves, b("routed"), rows)?;
            } else if half {
                self.pass.experts_half(&[(down, b("routed"))], halves, &ids, rows, [true; 2])?;
            } else {
                self.pass.experts(down, b("gate"), &ids, b("routed"), rows, true, blocks(gate) && blocks(down))?;
            }
            self.pass.barrier();
            self.pass.run(
                "q4_sum",
                [rows, 0, 0, 0],
                &[
                    (1, b("routed"), 0),
                    (2, &weights, 0),
                    (3, shared, 0),
                    (4, open, 0),
                    (5, b("branch"), 0),
                ],
                Size::Threads(2048, rows, 256),
            )?;
        }
        Ok(())
    }

    /// Add the n-gram rows in "ngram" to the settled streams.
    pub fn ngrams(&mut self, w: &Block, x: &mut Streams) -> Result<()> {
        self.settle(x, None, 0, false)?;
        let (s, rows) = (self.s, self.rows);
        let b = |name: &str| &s.b[name];
        self.pass.lin(w.get("ple_key_value")?, b("ngram"), b("pair"), rows)?;
        self.pass.barrier();
        self.pass.run(
            "q4_ple_gate",
            [rows, 0, 0, 0],
            &[
                (1, b("pair"), 0),
                (3, b(x.at), 0),
                (4, &w.get("ple_norm_key.weight")?.data, 0),
                (5, &w.get("ple_norm_query.weight")?.data, 0),
                (6, &w.get("ple_norm_conv.weight")?.data, 0),
                (7, b("opened"), 0),
                (8, b("normalized"), 0),
            ],
            Size::Groups(4, rows, 256),
        )?;
        self.pass.barrier();
        for span in self.spans {
            let at = span.start * 8192;
            self.pass.run(
                "q4_ple_add",
                [span.rows, 0, usize::from(span.prefix != 0), usize::from(span.rows == 1)],
                &[
                    (1, b("normalized"), at),
                    (2, &w.get("ple_conv1d.weight")?.data, 0),
                    (3, self.caches[span.lane].plane(Component::PleConvolution)?, 0),
                    (4, b("opened"), at),
                    (5, b(x.at), at),
                    (6, s.spare(span.lane, Component::PleConvolution)?, 0),
                ],
                Size::Threads(8192, span.rows, 256),
            )?;
        }
        self.pass.barrier();
        Ok(())
    }

    /// Draft input rows: `next` embeddings with the target's last streams.
    pub fn fuse(
        &mut self,
        w: &Block,
        next: (&B, usize),
        hidden: (&B, usize),
        row: usize,
        rows: usize,
        [cut, half]: [bool; 2],
    ) -> Result<()> {
        self.pass.run(
            if half { "q4_fuse_half" } else { "q4_fuse" },
            [rows, usize::from(cut), 0, 0],
            &[
                (1, next.0, next.1 * 2048),
                (2, hidden.0, hidden.1 * 8192),
                (3, &w.get("nextn.enorm.weight")?.data, 0),
                (4, &w.get("nextn.hnorm.weight")?.data, 0),
                // `Pass::run` counts in numbers of the buffer's type, F32.
                (5, &self.s.b["fused"], row * 4 * 4096 / if half { 2 } else { 1 }),
            ],
            Size::Groups(rows, 1, 256),
        )
    }
}

impl Scratch {
    /// Room for the index scores of streams that are `end` rows long. The
    /// blocks in F16 are for the matrix units only.
    pub fn sheet(&mut self, device: &MlxDevice, spans: &[Span], tensor: bool) -> Result<()> {
        let need = spans
            .iter()
            .filter(|s| s.prefix + s.rows > ALL)
            .map(|s| {
                let width = (s.prefix + s.rows) / 4;
                width * (SHEET / width).min(s.rows)
            })
            .max()
            .unwrap_or(0);
        if self.scores.as_ref().is_none_or(|b| b.element_count() < need) && need != 0 {
            self.scores = Some(Self::plane(device, F32, need.next_power_of_two())?);
        }
        let long = spans.iter().filter(|s| tensor && s.prefix + s.rows > ALL && s.rows > SMALL);
        let need = long.map(|s| (s.prefix + s.rows) / 4).max().unwrap_or(0);
        if self.pools.as_ref().is_none_or(|b| b.element_count() < need * 128) && need != 0 {
            // qwen4_admission counts these bytes.
            self.pools = Some(Self::plane(device, F16, need.next_power_of_two() * 128)?);
        }
        Ok(())
    }
}
