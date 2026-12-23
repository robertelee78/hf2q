use super::Stream;
use anyhow::{ensure, Result};

const EOS: u32 = 248044;

/// Physical ledger, before visual embedding substitution. Absolute position,
/// packed segment, valid rank and RoPE coordinates are independent quantities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    pub absolute: u32,
    pub rope: [u32; 3],
    pub segment: u32,
    pub valid: bool,
    /// Part of the digest of the image or video frame behind a placeholder,
    /// so equal placeholders of different media never count as equal rows.
    pub media: u32,
}

impl Token {
    pub(crate) const BYTES: usize = 8 * 4;

    pub(crate) fn append(self, dst: &mut Vec<u8>) {
        let [t, h, w] = self.rope;
        for value in [
            self.id,
            self.absolute,
            t,
            h,
            w,
            self.segment,
            u32::from(self.valid),
            self.media,
        ] {
            dst.extend_from_slice(&value.to_le_bytes());
        }
    }

    pub(super) fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() == Self::BYTES,
            "Qwen4 truncated position record"
        );
        let mut fields = [0; 8];
        for (field, raw) in fields.iter_mut().zip(bytes.chunks_exact(4)) {
            *field = u32::from_le_bytes(raw.try_into()?);
        }
        let [id, absolute, t, h, w, segment, valid, media] = fields;
        ensure!(valid <= 1, "invalid Qwen4 padding flag");
        Ok(Self {
            id,
            absolute,
            rope: [t, h, w],
            segment,
            valid: valid != 0,
            media,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cursor {
    pub physical: usize,
    pub valid: usize,
    pub segment: u32,
    pub segment_valid: usize,
    pub first_group: usize,
    pub next_absolute: u32,
    pub next_rope: u32,
    /// Raw two-token PLE window. EOS masking is applied when computing hashes,
    /// not when recording the physical tail (including the EOS row itself).
    pub lookback: [u32; 2],
}

impl Default for Cursor {
    fn default() -> Self {
        Self {
            physical: 0,
            valid: 0,
            segment: 0,
            segment_valid: 0,
            first_group: 0,
            next_absolute: 0,
            next_rope: 0,
            lookback: [EOS; 2],
        }
    }
}

impl Cursor {
    /// Exclusive end of complete pools. Only first_group..complete() may
    /// compete; the provisional pool at complete() is never a candidate.
    pub fn complete(self) -> usize {
        self.first_group + self.segment_valid / 4
    }
    pub fn phase(self) -> usize {
        self.segment_valid % 4
    }
    pub fn rope_delta(self) -> i64 {
        i64::from(self.next_rope) - i64::from(self.next_absolute)
    }

    pub(in crate::inference::models::qwen4exp) fn push(&mut self, token: Token, packed: bool) -> Result<()> {
        ensure!(
            token.id < 248320
                && token.absolute < 1_048_576
                && token.rope.iter().all(|&x| x < 1_048_576),
            "invalid Qwen4 token or position"
        );
        ensure!(
            self.physical == 0 || token.absolute == self.next_absolute,
            "noncontiguous Qwen4 physical history"
        );
        if self.physical == 0 {
            self.segment = token.segment;
        } else if token.segment != self.segment {
            ensure!(
                packed && token.segment > self.segment,
                "unexpected packed sequence boundary"
            );
            self.first_group += self.segment_valid.div_ceil(4);
            self.segment_valid = 0;
            self.next_rope = 0;
            self.lookback = [EOS; 2];
            self.segment = token.segment;
        }
        self.physical += 1;
        self.next_absolute = token.absolute + 1;
        if token.valid {
            self.valid += 1;
            self.segment_valid += 1;
            for pos in token.rope {
                self.next_rope = self.next_rope.max(pos + 1);
            }
        }
        self.lookback = [self.lookback[1], if token.valid { token.id } else { EOS }];
        Ok(())
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Progress {
    pub target: Cursor,
    pub mtp: Cursor,
}

impl Progress {
    pub fn cursor(self, stream: Stream) -> Cursor {
        match stream {
            Stream::Target => self.target,
            Stream::Mtp => self.mtp,
        }
    }
}
