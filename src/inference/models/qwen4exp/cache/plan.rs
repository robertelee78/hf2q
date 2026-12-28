use super::{Cursor, Progress, Token};
use crate::input::config_parser::qwen4::{self, Layer};
use anyhow::{ensure, Context, Result};
use mlx_native::DType;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub type Fingerprint = [u8; 32];

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Precision {
    Bf16,
    F32,
}

impl Precision {
    pub fn dtype(self) -> DType {
        match self {
            Self::Bf16 => DType::BF16,
            Self::F32 => DType::F32,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Media {
    pub content: Fingerprint,
    pub grids: Fingerprint,
    pub frames: Fingerprint,
    pub projector: Fingerprint,
}

#[derive(Clone, Debug, Serialize)]
pub struct Steering {
    pub layer: u32,
    pub site: u32,
    pub mode: u32,
    pub dose_bits: u32,
    pub vector: Fingerprint,
}

/// Identity of the independently verified, externally owned attention bank.
/// No graft rows are ever counted as conversation or compression history.
#[derive(Clone, Debug, Serialize)]
pub struct Graft {
    pub schema: u32,
    pub slots: u32,
    pub content: Fingerprint,
    pub positions: Fingerprint,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum Auxiliary {
    Grammar,
    Penalties,
    StopParser,
    TargetRng,
    DraftRng,
    ExternalDraft,
    Capture,
    Modifier,
}

/// One exact, fixed-width checkpoint per enabled consumer. Variable-length
/// codecs include their cursor and canonical padding inside their declared size.
#[derive(Clone, Debug, Serialize)]
pub struct Extension {
    pub kind: Auxiliary,
    pub schema: Fingerprint,
    pub bytes: u32,
}

/// Content digests are supplied by the admitted loader/request. The logical
/// conversation generation follows a migration, not a physical worker index.
#[derive(Clone, Debug, Serialize)]
pub struct Identity {
    pub conversation: Fingerprint,
    pub generation: u64,
    pub model_set: Fingerprint,
    pub profile: Fingerprint,
    pub tokenizer: Fingerprint,
    pub encoding: Fingerprint,
    pub media: Option<Media>,
    pub numerics: Fingerprint,
    pub precision: Precision,
    pub sampling: Fingerprint,
    pub native_mtp: Option<Fingerprint>,
    pub external_draft: Option<Fingerprint>,
    pub steering: Vec<Steering>,
    pub graft: Option<Graft>,
    pub extensions: Vec<Extension>,
    pub packed: bool,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Stream {
    Target,
    Mtp,
}

/// Indices are physical decoder indices; native MTP is the appended block.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Component {
    Positions(Stream),
    PleHashes,
    PleConvolution,
    Recurrent(usize),
    Convolution(usize),
    Keys(usize),
    Values(usize),
    Pools(usize),
    RawTail(usize),
    PreMixer,
    Extension(Auxiliary),
}

#[derive(Clone, Copy, Serialize, PartialEq, Eq, Debug)]
enum Length {
    Physical,
    Groups,
    Fixed,
}

/// All appendable planes are row-major, including K/V [row, head, width].
/// Fixed states use one row with all axes flattened in source order.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct Plane {
    pub component: Component,
    pub stream: Stream,
    pub precision: Option<Precision>,
    pub row_bytes: usize,
    length: Length,
}

impl Plane {
    pub(crate) fn capacity(self, rows: usize, packed: bool) -> usize {
        match self.length {
            Length::Fixed => 1,
            Length::Groups if !packed => rows.div_ceil(4),
            _ => rows,
        }
    }

    /// The most rows that these appends can bring. Consecutive unpacked ones
    /// may begin in a partial group.
    pub(crate) fn pending_rows(self, tokens: usize, cuts: usize) -> usize {
        match self.length {
            Length::Fixed => cuts,
            Length::Groups => tokens.min((tokens + 3).div_ceil(4) + cuts - 1),
            Length::Physical => tokens,
        }
    }

    /// The graph writes a pool when its group is complete. The one after them
    /// is old memory, perhaps of another conversation, and must not be saved.
    pub fn rows(self, cursor: Cursor) -> usize {
        match self.length {
            Length::Physical => cursor.physical,
            Length::Groups => cursor.complete(),
            Length::Fixed => usize::from(cursor.physical != 0),
        }
    }

    // Only fixed states can be overwritten.
    fn stable_rows(self, cursor: Cursor) -> usize {
        match self.length {
            Length::Physical => cursor.physical,
            Length::Groups => cursor.complete(),
            Length::Fixed => 0,
        }
    }

    pub(super) fn undo(self, progress: Progress) -> std::ops::Range<usize> {
        let cursor = progress.cursor(self.stream);
        self.stable_rows(cursor) * self.row_bytes..self.rows(cursor) * self.row_bytes
    }

    pub(super) fn change(self, from: Progress, to: Progress) -> std::ops::Range<usize> {
        let old = from.cursor(self.stream);
        let new = to.cursor(self.stream);
        let end = self.rows(new);
        let first = if old == new {
            end
        } else {
            self.stable_rows(old)
        };
        first * self.row_bytes..end * self.row_bytes
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bytes {
    pub host: usize,
    pub device: usize,
}

impl Bytes {
    pub fn total(self) -> Result<usize> {
        self.host
            .checked_add(self.device)
            .context("Qwen4 cache size overflow")
    }
}

#[derive(Serialize)]
pub(super) struct Geometry {
    pub layers: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub index: usize,
    pub rotary: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub channels: usize,
    pub streams_width: usize,
}

#[derive(Clone)]
pub struct Plan {
    pub(super) planes: Arc<[Plane]>,
    pub(super) packed: bool,
    pub(super) mtp: bool,
    pub(super) fingerprint: Fingerprint,
    model_set: Fingerprint,
}

impl Plan {
    pub fn new(identity: &Identity) -> Result<Self> {
        Self::build(
            identity,
            Geometry {
                layers: qwen4::LAYERS,
                kv_heads: 2,
                head: 256,
                index: 128,
                rotary: qwen4::ROTARY_DIM as usize,
                value_heads: 32,
                key_dim: 128,
                value_dim: 128,
                channels: 8192,
                streams_width: 4 * 2048,
            },
        )
    }

    pub(super) fn build(identity: &Identity, g: Geometry) -> Result<Self> {
        ensure!(
            g.layers > qwen4::PLE_LAYER && g.layers <= qwen4::LAYERS && g.layers % 4 == 0,
            "invalid Qwen4 plan"
        );
        ensure!(
            identity
                .extensions
                .windows(2)
                .all(|w| w[0].kind < w[1].kind),
            "duplicate or unordered Qwen4 state extensions"
        );
        ensure!(
            identity
                .extensions
                .iter()
                .any(|e| e.kind == Auxiliary::ExternalDraft)
                == identity.external_draft.is_some(),
            "external draft requires its bound state codec"
        );
        ensure!(
            identity
                .steering
                .iter()
                .all(|s| (s.layer as usize) < g.layers && f32::from_bits(s.dose_bits).is_finite()),
            "invalid Qwen4 steering binding"
        );
        let mtp = identity.native_mtp.is_some();
        let p = identity.precision;
        let mut planes = Vec::new();
        // What the convolutions still need stays F32. Rounding it to BF16 makes
        // tiny differences between two windows four times as large.
        let mut add = |component, stream, length, precision: Option<Precision>, width| {
            let row_bytes = width * precision.map_or(1, |p| p.dtype().size_of());
            planes.push(Plane {
                component,
                stream,
                length,
                precision,
                row_bytes,
            });
        };
        use Component::*;
        use Length::*;
        use Stream::*;
        add(Positions(Target), Target, Physical, None, Token::BYTES);
        if mtp {
            add(Positions(Mtp), Mtp, Physical, None, Token::BYTES);
        }
        add(PleHashes, Target, Physical, None, 16 * 8);
        let layers = qwen4::plan();
        for i in 0..g.layers + usize::from(mtp) {
            let (stream, layer) = if i == g.layers {
                (Mtp, layers[qwen4::LAYERS])
            } else {
                (Target, layers[i])
            };
            if i == qwen4::PLE_LAYER {
                add(
                    PleConvolution,
                    Target,
                    Fixed,
                    Some(Precision::F32),
                    g.streams_width * 9,
                );
            }
            match layer {
                Layer::DeltaNet => {
                    add(
                        Recurrent(i),
                        stream,
                        Fixed,
                        Some(Precision::F32),
                        g.value_heads * g.key_dim * g.value_dim,
                    );
                    add(
                        Convolution(i),
                        stream,
                        Fixed,
                        Some(Precision::F32),
                        g.channels * 4,
                    );
                }
                Layer::Qsa => {
                    for key in [Keys(i), Values(i)] {
                        add(key, stream, Physical, Some(p), g.kv_heads * g.head);
                    }
                    add(Pools(i), stream, Groups, Some(p), g.index);
                    add(
                        RawTail(i),
                        stream,
                        Fixed,
                        Some(p),
                        4 * (g.index + 2 * g.rotary),
                    );
                }
            }
        }
        if mtp {
            // Inside a window the draft block reads these streams in F32. Rounded
            // here, its history would depend on where the windows ended.
            add(PreMixer, Target, Fixed, Some(Precision::F32), g.streams_width);
        }
        for ext in &identity.extensions {
            ensure!(ext.bytes > 0, "empty Qwen4 extension");
            add(Extension(ext.kind), Target, Fixed, None, ext.bytes as usize);
        }
        let mut digest = Sha256::new();
        digest.update(b"hf2q.qwen4exp.exact.v6");
        serde_json::to_writer(&mut digest, &(identity, g, &planes))?;
        Ok(Self {
            planes: planes.into(),
            packed: identity.packed,
            mtp,
            fingerprint: digest.finalize().into(),
            model_set: identity.model_set,
        })
    }

    /// Whether it holds the history of the native draft block.
    pub fn drafts(&self) -> bool {
        self.mtp
    }

    pub fn planes(&self) -> &[Plane] {
        &self.planes
    }
    pub fn fingerprint(&self) -> Fingerprint {
        self.fingerprint
    }

    pub fn model_set(&self) -> Fingerprint {
        self.model_set
    }

    /// The most one mark of a conversation can hold.
    pub(crate) fn prompt_bytes(&self) -> Result<usize> {
        self.planes()
            .iter()
            .filter(|p| p.length != Length::Physical)
            .try_fold(0_usize, |n, p| {
                n.checked_add(p.row_bytes)
                    .context("Qwen4 prompt size overflow")
            })
    }

    /// Exact storage payload. Device buffers are charged only for float planes;
    /// integer ledgers and consumer codecs are always resident on the host.
    pub fn bytes(&self, capacity: usize, on_device: bool) -> Result<Bytes> {
        ensure!(
            (1..=1_048_576).contains(&capacity),
            "Qwen4 context outside model bound"
        );
        let mut bytes = Bytes::default();
        for plane in self.planes() {
            let total = if on_device && plane.precision.is_some() {
                &mut bytes.device
            } else {
                &mut bytes.host
            };
            let count = plane.capacity(capacity, self.packed);
            let n = count
                .checked_mul(plane.row_bytes)
                .context("Qwen4 plane size overflow")?;
            *total = total.checked_add(n).context("Qwen4 cache size overflow")?;
        }
        ensure!(
            bytes.total()? <= isize::MAX as usize,
            "Qwen4 cache exceeds address space"
        );
        Ok(bytes)
    }
}
