//! Verify length-prefixed access units against the sole out-of-band PPS/SPS.
//! Entropy-coded macroblocks belong to the decoder, not to preflight.

use super::avc::{Bits, Config};
use super::{check, Cancel, Cursor, Invalid, Refusal, Unsupported};

#[derive(Default)]
pub(super) struct Order {
    previous: Option<i64>,
    reference_number: u32,
    reference_top: i64,
}

#[derive(PartialEq, Eq)]
struct Picture {
    idr: Option<u32>,
    reference: bool,
    frame: u32,
    top: i64,
    bottom: i64,
}

impl Order {
    pub(super) fn sample(
        &mut self,
        bytes: &[u8],
        config: &Config,
        cancelled: Cancel<'_>,
    ) -> Result<bool, Refusal> {
        let mut sample = Cursor(bytes);
        let mut picture = None;
        let mut last_mb = 0;
        while !sample.0.is_empty() {
            check(cancelled)?;
            let first = sample.0.len() == bytes.len();
            let length = match config.length {
                1 => usize::from(sample.byte()?),
                2 => usize::from(sample.short()?),
                _ => sample.word()? as usize,
            };
            let (&header, body) = sample.take(length)?.split_first().ok_or(Invalid)?;
            let kind = header & 31;
            let reference = header & 0x60 != 0;
            if header & 0x80 != 0 || (reference && matches!(kind, 6 | 9)) {
                return Err(Invalid);
            }
            let mut bits = Bits::new(body);
            match kind {
                1 | 5 => {
                    let mb = bits.ue()?;
                    if mb >= config.coded.0 * config.coded.1 / 256 {
                        return Err(Invalid);
                    }
                    let next = self.slice(&mut bits, config, reference, kind == 5)?;
                    if let Some(previous) = &picture {
                        if mb <= last_mb || previous != &next {
                            return Err(Unsupported); // multiple pictures or disordered slices
                        }
                    } else {
                        if mb != 0 {
                            return Err(Invalid);
                        }
                        picture = Some(next);
                    }
                    last_mb = mb;
                }
                6 if picture.is_none() => sei(bits, cancelled)?,
                9 if first => {
                    bits.read(3)?;
                    bits.end()?;
                }
                // No in-band parameter sets, extension slices or format changes.
                _ => return Err(Unsupported),
            }
        }
        let picture = picture.ok_or(Invalid)?;
        let idr = picture.idr.is_some();
        let poc = picture.top.min(picture.bottom);
        if !idr && self.previous.is_none_or(|prev| poc <= prev) {
            return Err(Unsupported);
        }
        self.previous = Some(poc);
        if picture.reference {
            self.reference_number = if idr { 0 } else { self.reference_number + 1 };
            self.reference_top = picture.top;
        }
        Ok(idr)
    }

    fn slice(
        &self,
        bits: &mut Bits<'_>,
        cfg: &Config,
        reference: bool,
        idr: bool,
    ) -> Result<Picture, Refusal> {
        let intra = match bits.ue()? {
            0 | 5 if !idr => false,
            2 | 7 => true,
            _ => return Err(Unsupported), // B, SP, SI
        };
        if bits.ue()? != cfg.pps {
            return Err(Invalid);
        }
        let frame = bits.read(cfg.frame_bits)?;
        let idr_id = if idr {
            if frame != 0 || !reference {
                return Err(Invalid);
            }
            let id = bits.ue()?;
            if id > 65535 {
                return Err(Invalid);
            }
            Some(id)
        } else {
            if frame != (self.reference_number + 1) % (1 << cfg.frame_bits) {
                return Err(Unsupported);
            }
            None
        };
        let (top, bottom) = self.poc(bits, cfg, idr, reference)?;
        if !intra {
            prediction(bits, cfg)?;
        }
        if reference {
            if idr {
                bits.read(2)?;
            } else if bits.flag()? {
                marking(bits)?;
            }
        }
        if cfg.cabac && !intra && bits.ue()? > 2 {
            return Err(Invalid);
        }
        if !(-cfg.qp..=51 - cfg.qp).contains(&bits.se()?) {
            return Err(Invalid);
        }
        if cfg.deblock {
            match bits.ue()? {
                1 => (),
                0 | 2 => {
                    if !(-6..=6).contains(&bits.se()?) || !(-6..=6).contains(&bits.se()?) {
                        return Err(Invalid);
                    }
                }
                _ => return Err(Invalid),
            }
        }
        if bits.end().is_ok() {
            return Err(Invalid); // header with no slice data
        }
        bits.flag()?;
        Ok(Picture {
            idr: idr_id,
            reference,
            frame,
            top,
            bottom,
        })
    }

    // H.264 §8.2.1. Frame numbers are gap-free, MMCO 5 resets are excluded,
    // and frame pictures are mandatory. All sums span at most 1,800 frames.
    fn poc(
        &self,
        bits: &mut Bits<'_>,
        cfg: &Config,
        idr: bool,
        reference: bool,
    ) -> Result<(i64, i64), Refusal> {
        let index = if idr { 0 } else { self.reference_number + 1 };
        match cfg.poc_type {
            0 => {
                let modulus = 1i64 << cfg.poc_bits;
                let prev = if idr { 0 } else { self.reference_top };
                let diff = i64::from(bits.read(cfg.poc_bits)?) - prev.rem_euclid(modulus);
                let top = prev + diff + if diff <= -modulus / 2 {
                    modulus
                } else if diff > modulus / 2 {
                    -modulus
                } else {
                    0
                };
                let bottom = if cfg.bottom_present { top + i64::from(bits.se()?) } else { top };
                Ok((top, bottom))
            }
            1 => {
                let n = (index - u32::from(!reference)) as usize;
                let mut expected = cfg.expected_poc(n);
                if !reference {
                    expected += i64::from(cfg.non_ref);
                }
                let top = expected + if cfg.zero_delta { 0 } else { i64::from(bits.se()?) };
                let mut bottom = top + i64::from(cfg.bottom);
                if cfg.bottom_present && !cfg.zero_delta {
                    bottom += i64::from(bits.se()?);
                }
                Ok((top, bottom))
            }
            _ => {
                let top = 2 * i64::from(index) - i64::from(!reference);
                Ok((top, top))
            }
        }
    }
}

fn prediction(bits: &mut Bits<'_>, cfg: &Config) -> Result<(), Refusal> {
    let max_index = if bits.flag()? { bits.ue()? } else { cfg.refs };
    if max_index > 31 {
        return Err(Invalid);
    }
    if bits.flag()? {
        let mut count = 0;
        loop {
            match bits.ue()? {
                3 => break,
                0..=2 if count <= max_index => {
                    bits.ue()?;
                    count += 1;
                }
                _ => return Err(Invalid),
            }
        }
    }
    if cfg.weighted {
        if bits.ue()? > 7 || bits.ue()? > 7 {
            return Err(Invalid);
        }
        for _ in 0..=max_index {
            for channels in [1, 2] {
                if bits.flag()? {
                    for _ in 0..2 * channels {
                        if !(-128..=127).contains(&bits.se()?) {
                            return Err(Invalid);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn marking(bits: &mut Bits<'_>) -> Result<(), Refusal> {
    for _ in 0..=32 {
        match bits.ue()? {
            0 => return Ok(()),
            1 | 2 | 4 | 6 => {
                bits.ue()?;
            }
            3 => {
                bits.ue()?;
                bits.ue()?;
            }
            5 => return Err(Unsupported), // picture-order reset inside a GOP
            _ => return Err(Invalid),
        }
    }
    Err(Invalid)
}

// Permit encoder identification, not arbitrary SEI (e.g. HDR, rotation,
// alternate transfer characteristics or picture timing).
fn sei(mut bits: Bits<'_>, cancelled: Cancel<'_>) -> Result<(), Refusal> {
    loop {
        check(cancelled)?;
        if bits.octet()? != 5 {
            return Err(Unsupported);
        }
        let mut size = 0usize;
        loop {
            let part = bits.octet()?;
            size += usize::from(part);
            if part != 255 {
                break;
            }
            if size > 4 * 1024 * 1024 {
                return Err(Invalid);
            }
        }
        if size < 16 {
            return Err(Invalid);
        }
        for i in 0..size {
            if i % 4096 == 0 {
                check(cancelled)?;
            }
            bits.octet()?;
        }
        if bits.end().is_ok() {
            return Ok(());
        }
    }
}
