//! Exact LE codec. Physical lengths are the only untrusted size fields: plane
//! extents, phase, positions and PLE lookback are re-derived from live schema
//! and the ledgers. An approximation cannot use this version or fidelity tag.
use super::{
    transaction::validate, Cache, Component, Cursor, Fingerprint, Progress, Stream, Token,
};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"Q4EXACT1";
const HEADER: usize = MAGIC.len() + 32 + 4 + 4;
const CHECKSUM: usize = 32;

/// Keep this key in the authoritative anchor index, independently of the
/// image. It binds *all* bytes, including same-length sibling histories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnchorKey(pub Fingerprint);

pub struct Anchor {
    pub key: AnchorKey,
    pub bytes: Vec<u8>,
}

impl Anchor {
    pub(crate) const OVERHEAD: usize = HEADER + CHECKSUM;
}

fn take<'a>(input: &mut &'a [u8], len: usize) -> Result<&'a [u8]> {
    let (bytes, rest) = input
        .split_at_checked(len)
        .context("truncated Qwen4 anchor")?;
    *input = rest;
    Ok(bytes)
}

fn cursor(data: &[u8], packed: bool) -> Result<Cursor> {
    let mut cursor = Cursor::default();
    for row in data.chunks_exact(Token::BYTES) {
        cursor.push(Token::parse(row)?, packed)?;
    }
    Ok(cursor)
}

impl Cache {
    pub fn image_bytes(&self) -> Result<usize> {
        self.plan
            .planes()
            .iter()
            .try_fold(Anchor::OVERHEAD, |n, plane| {
                let rows = plane.rows(self.progress.cursor(plane.stream));
                n.checked_add(rows * plane.row_bytes)
                    .context("Qwen4 anchor size overflow")
            })
    }

    pub fn snapshot(&self, limit: usize) -> Result<Anchor> {
        let size = self.image_bytes()?;
        ensure!(
            size <= limit && size <= isize::MAX as usize,
            "Qwen4 anchor exceeds admission"
        );
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size)?;
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&self.plan.fingerprint);
        for n in [self.progress.target.physical, self.progress.mtp.physical] {
            bytes.extend_from_slice(&u32::try_from(n)?.to_le_bytes());
        }
        for index in 0..self.storage.len() {
            bytes.extend_from_slice(self.visible(index)?);
        }
        let key = AnchorKey(Sha256::digest(&bytes).into());
        bytes.extend_from_slice(&key.0);
        Ok(Anchor { key, bytes })
    }

    /// Accepts borrowed bytes (including a disk mapping). No allocation or
    /// destination mapping is sized by the image. All validation precedes copy.
    pub fn restore(&mut self, expected: AnchorKey, image: &[u8]) -> Result<()> {
        ensure!(
            image.len() >= HEADER + CHECKSUM
                && image.len() <= self.owned.total()?.saturating_add(HEADER + CHECKSUM),
            "invalid Qwen4 anchor size"
        );
        let (payload, checksum) = image.split_at(image.len() - CHECKSUM);
        let mut input = payload;
        ensure!(
            take(&mut input, MAGIC.len())? == MAGIC,
            "unsupported Qwen4 image version or fidelity"
        );
        ensure!(
            take(&mut input, 32)? == self.plan.fingerprint,
            "incompatible Qwen4 anchor identity"
        );
        let target = u32::from_le_bytes(take(&mut input, 4)?.try_into()?) as usize;
        let mtp = u32::from_le_bytes(take(&mut input, 4)?.try_into()?) as usize;
        ensure!(
            target <= self.capacity && mtp <= target && (self.plan.mtp || mtp == 0),
            "incompatible Qwen4 anchor cursor"
        );
        ensure!(
            checksum == expected.0 && AnchorKey(Sha256::digest(payload).into()) == expected,
            "Qwen4 anchor checksum or branch mismatch"
        );
        let mut sources = Vec::new();
        sources.try_reserve_exact(self.storage.len())?;
        let mut progress = Progress::default();
        // Position ledgers precede the dependent pools in the physical plan.
        for &plane in self.plan.planes() {
            let data = match plane.component {
                Component::Positions(stream) => {
                    let (n, dst) = match stream {
                        Stream::Target => (target, &mut progress.target),
                        Stream::Mtp => (mtp, &mut progress.mtp),
                    };
                    let data = take(&mut input, n * Token::BYTES)?;
                    *dst = cursor(data, self.plan.packed)?;
                    data
                }
                _ => take(
                    &mut input,
                    plane.rows(progress.cursor(plane.stream)) * plane.row_bytes,
                )?,
            };
            validate(plane, progress, data)?;
            sources.push(data);
        }
        ensure!(input.is_empty(), "trailing Qwen4 anchor payload");
        self.destinations()?.replace(sources, progress);
        Ok(())
    }
}
