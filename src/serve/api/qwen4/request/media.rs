//! Images and videos of a chat. Clients send every one of them again with
//! each turn, so what was learned about one is kept by the digest of its text
//! and its pixels are decoded again only when the encoder needs them.
use super::{invalid, wire::Part, ApiError};
use crate::{
    core::qwen4_encoding::{Layout, Span},
    inference::{
        models::qwen4exp::cache::Token,
        vision::qwen4::{video::File, Grid, ImagePlan, Prepared, VideoPlan, PATCH_FEATURES, PATCH_PIXELS, VIDEO_PATCHES},
    },
};
use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc, LazyLock, Mutex, MutexGuard, PoisonError, TryLockError, Weak,
    },
    time::Duration,
};

/// Decoded pixels that all requests together keep after the first check. What
/// does not fit is decoded again when a slot needs it.
const KEPT: usize = 512 << 20;
static USED: AtomicUsize = AtomicUsize::new(0);

/// Memory for pictures when an image has `most` patches at most. One image and
/// one video are decoded at a time. A slot has the pixels of one source, and
/// the features of the one it reads and of the next.
pub(in crate::serve) fn memory(most: usize, slots: usize) -> u64 {
    // As stored with 16 bits and transparency, twice while it is turned.
    let decoded = 16 * crate::inference::vision::preprocess::MAX_DECODED_IMAGE_PIXELS as usize;
    let decoding = (most + VIDEO_PATCHES) * PATCH_PIXELS + decoded;
    let slot = most.max(VIDEO_PATCHES) * (PATCH_PIXELS + 2 * PATCH_FEATURES);
    (KEPT + decoding + slots * slot) as u64
}

/// Bytes of `KEPT`, given back when dropped.
struct Share(usize);

impl Share {
    fn take(bytes: usize) -> Option<Self> {
        // Same loop as the deprecated `fetch_update`; `try_update` is newer than the MSRV.
        let mut used = USED.load(Relaxed);
        while used + bytes <= KEPT {
            match USED.compare_exchange_weak(used, used + bytes, Relaxed, Relaxed) {
                Ok(_) => return Some(Self(bytes)),
                Err(now) => used = now,
            }
        }
        None
    }
}

impl Drop for Share {
    fn drop(&mut self) {
        USED.fetch_sub(self.0, Relaxed);
    }
}

/// Wait for a lock, unless the caller gives up.
fn turn<'a>(lock: &'a Mutex<()>, stop: &dyn Fn() -> bool) -> Result<MutexGuard<'a, ()>> {
    loop {
        match lock.try_lock() {
            Ok(one) => return Ok(one),
            Err(TryLockError::Poisoned(one)) => return Ok(one.into_inner()),
            Err(TryLockError::WouldBlock) => ensure!(!stop(), "cancelled"),
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The projector's identity and the patches one picture may have.
pub(crate) type Projection = ([u8; 32], usize);

/// A place among the requests the server accepts, free once nobody holds it.
pub(crate) type Admitted = Arc<tokio::sync::OwnedSemaphorePermit>;

/// Who waits for a request while it is prepared.
#[derive(Default)]
pub(crate) struct Caller {
    pub admitted: Option<Admitted>,
    /// Its other end drops when the client leaves.
    pub client: Option<Weak<()>>,
}

impl Caller {
    fn gone(&self) -> bool {
        let client = self.client.as_ref();
        client.is_some_and(|client| client.strong_count() == 0)
    }
}

enum Plan {
    Image(ImagePlan),
    Video(VideoPlan),
}

impl Plan {
    fn grid(&self) -> Grid {
        match self {
            Self::Image(plan) => plan.grid(),
            Self::Video(plan) => plan.grid(),
        }
    }

    fn open(
        data: &str,
        video: bool,
        most: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<(Self, Prepared)> {
        // An image need not wait for a video.
        static ONE: [Mutex<()>; 2] = [const { Mutex::new(()) }; 2];
        let _one = turn(&ONE[usize::from(video)], stop)?;
        let bytes = STANDARD.decode(data).context("not valid base64")?;
        if video {
            let file = File::new(&bytes)?;
            let plan = file.plan(most)?;
            let pixels = plan.prepare(&file, stop)?;
            Ok((Self::Video(plan), pixels))
        } else {
            let plan = ImagePlan::new(&bytes, most)?;
            let pixels = plan.prepare(&bytes)?;
            Ok((Self::Image(plan), pixels))
        }
    }
}

pub(crate) struct Source {
    /// Digest of the picture and of everything that shapes its features.
    id: [u8; 32],
    data: String,
    /// Patches one picture may have here.
    most: usize,
    /// A decoder that outlives its request still counts as one.
    _admitted: Option<Admitted>,
    plan: Arc<Plan>,
    pixels: Mutex<Pixels>,
}

#[derive(Clone)]
enum Pixels {
    Dropped,
    Decoding,
    Ready(Arc<Prepared>, Option<Arc<Share>>),
    Failed,
}

impl Source {
    fn new(
        part: &Part<'_>,
        (projector, most): Projection,
        caller: &Caller,
    ) -> Result<Self> {
        static SEEN: LazyLock<Mutex<HashMap<[u8; 32], Arc<Plan>>>> = LazyLock::new(Mutex::default);
        let seen = || SEEN.lock().unwrap_or_else(PoisonError::into_inner);
        let (kind, data) = part
            .data
            .strip_prefix("data:")
            .and_then(|uri| uri.split_once(";base64,"))
            .context("send the file itself as a data:<type>;base64, URL")?;
        let mut hash = Sha256::new();
        hash.update(b"hf2q.qwen4.media.v3\0");
        hash.update(projector);
        hash.update([u8::from(part.video)]);
        hash.update(data);
        let id = hash.finalize().into();
        let known = seen().get(&id).cloned();
        let (plan, pixels) = if let Some(plan) = known {
            (plan, Pixels::Dropped)
        } else {
            let (plan, pixels) = Plan::open(data, part.video, most, &|| caller.gone())
                .with_context(|| format!("cannot read this {kind} file"))?;
            let plan = Arc::new(plan);
            let mut seen = seen();
            if seen.len() >= 4096 {
                seen.clear();
            }
            seen.insert(id, plan.clone());
            let share = Share::take(std::mem::size_of_val(pixels.patches()));
            let pixels = share.map_or(Pixels::Dropped, |share| {
                Pixels::Ready(Arc::new(pixels), Some(Arc::new(share)))
            });
            (plan, pixels)
        };
        Ok(Self {
            id,
            data: data.to_owned(),
            most,
            _admitted: caller.admitted.clone(),
            plan,
            pixels: Mutex::new(pixels),
        })
    }

    pub(crate) fn video(&self) -> bool {
        matches!(*self.plan, Plan::Video(_))
    }

    /// The decoded patches. `None` while another thread still decodes them,
    /// so the caller can serve somebody else meanwhile.
    pub(crate) fn pixels(self: &Arc<Self>) -> Result<Option<Arc<Prepared>>> {
        let hold = |s: &Self, new| *s.pixels.lock().unwrap_or_else(PoisonError::into_inner) = new;
        let held = self.pixels.lock().unwrap_or_else(PoisonError::into_inner).clone();
        match held {
            Pixels::Ready(pixels, _) => return Ok(Some(pixels)),
            Pixels::Failed => bail!("a picture cannot be decoded again"),
            Pixels::Decoding => std::thread::sleep(Duration::from_millis(1)),
            Pixels::Dropped => {
                hold(self, Pixels::Decoding);
                let source = self.clone();
                std::thread::Builder::new()
                    .name("qwen4-media".into())
                    .spawn(move || {
                        let alone = || Arc::strong_count(&source) == 1;
                        let read = Plan::open(&source.data, source.video(), source.most, &alone);
                        hold(&source, match read {
                            Ok((_, pixels)) => Pixels::Ready(Arc::new(pixels), None),
                            Err(_) => Pixels::Failed,
                        });
                    })?;
            }
        }
        Ok(None)
    }

    /// The encoder is done with the pixels.
    pub(crate) fn release(&self) {
        *self.pixels.lock().unwrap_or_else(PoisonError::into_inner) = Pixels::Dropped;
    }

    fn layout(&self) -> Layout<'_> {
        let grid = self.plan.grid();
        Layout {
            width: grid.width / 2,
            height: grid.height / 2,
            timestamps: match &*self.plan {
                Plan::Image(_) => &[],
                Plan::Video(plan) => plan.timestamps(),
            },
        }
    }
}

#[derive(Default)]
pub(crate) struct Media {
    pub sources: Vec<Arc<Source>>,
    pub spans: Vec<Span>,
}

impl Media {
    pub(super) fn open(
        parts: &[Part<'_>],
        projector: Result<Projection, Option<&str>>,
        caller: &Caller,
    ) -> Result<Self, ApiError> {
        if parts.is_empty() {
            return Ok(Self::default());
        }
        let projector = projector.map_err(ApiError::images_off)?;
        let sources = parts
            .iter()
            .map(|part| {
                Source::new(part, projector, caller)
                    .map(Arc::new)
                    .map_err(|e| invalid(&part.param, format!("{e:#}")))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            sources,
            spans: Vec::new(),
        })
    }

    pub(super) fn layouts(&self) -> Vec<Layout<'_>> {
        self.sources.iter().map(|s| s.layout()).collect()
    }

    /// Ledger rows for tokens that start at row `start`. Placeholders carry
    /// the digest of their picture, eight rows for all of it.
    pub(crate) fn tokens(&self, start: usize, ids: &[u32], dst: &mut Vec<Token>) {
        dst.clear();
        let mut next = self.spans.partition_point(|s| s.pads.end <= start);
        dst.extend(ids.iter().enumerate().map(|(i, &id)| {
            let row = start + i;
            while self.spans.get(next).is_some_and(|s| s.pads.end <= row) {
                next += 1;
            }
            let span = self.spans.get(next).filter(|s| s.pads.contains(&row));
            let media = span.map_or(0, |span| {
                let at = (span.rows.start + row - span.pads.start) % 8 * 4;
                let digest = &self.sources[span.source].id[at..at + 4];
                u32::from_le_bytes(digest.try_into().expect("four bytes"))
            });
            Token {
                id,
                absolute: row as u32,
                rope: Span::rope(&self.spans, row),
                segment: 0,
                valid: true,
                media,
            }
        }));
    }

    pub(crate) fn ledger(&self, ids: &[u32]) -> Vec<u8> {
        let mut tokens = Vec::new();
        self.tokens(0, ids, &mut tokens);
        let mut bytes = Vec::with_capacity(ids.len() * Token::BYTES);
        for token in tokens {
            token.append(&mut bytes);
        }
        bytes
    }
}
