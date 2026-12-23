//! AVCDecoderConfigurationRecord, sequence and picture parameter sets (H.264
//! §§7.3, E.1). Read RBSP directly from the immutable, escaped NAL bytes.

use super::{children, geometry, single_entry, Cursor, Invalid, Refusal, Timing, Unsupported};

#[derive(Clone, Copy)]
pub(super) struct Bits<'a> {
    input: Cursor<'a>,
    zeros: u8,
    byte: u8,
    left: u8,
}

impl<'a> Bits<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { input: Cursor(data), zeros: 0, byte: 0, left: 0 }
    }

    pub(super) fn octet(&mut self) -> Result<u8, Refusal> {
        let mut byte = self.input.byte()?;
        if self.zeros == 2 && byte <= 3 {
            if byte != 3 {
                return Err(Invalid);
            }
            byte = self.input.byte()?;
            if byte > 3 {
                return Err(Invalid);
            }
            self.zeros = 0;
        }
        self.zeros = if byte == 0 { self.zeros + 1 } else { 0 };
        Ok(byte)
    }

    pub(super) fn flag(&mut self) -> Result<bool, Refusal> {
        if self.left == 0 {
            self.byte = self.octet()?;
            self.left = 8;
        }
        self.left -= 1;
        Ok(self.byte & (1 << self.left) != 0)
    }

    pub(super) fn read(&mut self, n: u32) -> Result<u32, Refusal> {
        let mut value = 0;
        for _ in 0..n {
            value = value << 1 | u32::from(self.flag()?);
        }
        Ok(value)
    }

    pub(super) fn ue(&mut self) -> Result<u32, Refusal> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
            if zeros > 31 {
                return Err(Invalid);
            }
        }
        Ok(((1u32 << zeros) - 1) + self.read(zeros)?)
    }

    pub(super) fn se(&mut self) -> Result<i32, Refusal> {
        let code = self.ue()?;
        let magnitude = code.div_ceil(2) as i32;
        Ok(if code & 1 == 0 { -magnitude } else { magnitude })
    }

    pub(super) fn end(mut self) -> Result<(), Refusal> {
        if !self.flag()? || self.read(u32::from(self.left))? != 0 {
            return Err(Invalid);
        }
        self.input.end()
    }

    fn scaling_lists(&mut self, n: usize) -> Result<(), Refusal> {
        for i in 0..n {
            if self.flag()? {
                let mut scale = 8;
                for _ in 0..if i < 6 { 16 } else { 64 } {
                    let delta = self.se()?;
                    if !(-128..=127).contains(&delta) {
                        return Err(Invalid);
                    }
                    scale = (scale + delta) & 255;
                    if scale == 0 {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Config {
    pub coded: (u32, u32),
    pub length: usize,
    pub frame_bits: u32,
    pub poc_type: u32,
    pub poc_bits: u32,
    pub zero_delta: bool,
    pub non_ref: i32,
    pub bottom: i32,
    cycle: Option<Cycle>,
    pub cabac: bool,
    pub qp: i32,
    pub deblock: bool,
    pub pps: u32,
    pub bottom_present: bool,
    pub refs: u32,
    pub weighted: bool,
}

// Type-1 POC is a repeating sum of at most 255 signed offsets. Compute
// prefix sums once per sequence, not once per slice.
struct Cycle {
    length: usize,
    prefix: [i64; 256],
}

impl Config {
    pub(super) fn expected_poc(&self, n: usize) -> i64 {
        let Some(Cycle { length, prefix }) = &self.cycle else {
            return 0;
        };
        (n / length) as i64 * prefix[*length] + prefix[n % length]
    }
}

const NCLX: &[u8] = b"nclx\x00\x01\x00\x01\x00\x01\x00";
const NCLC: &[u8] = b"nclc\x00\x01\x00\x01\x00\x01";

fn aspect(bits: &mut Bits<'_>) -> Result<(), Refusal> {
    if bits.flag()? {
        match bits.read(8)? {
            1 => (),
            255 => {
                let width = bits.read(16)?;
                if width == 0 || width != bits.read(16)? {
                    return Err(Unsupported);
                }
            }
            _ => return Err(Unsupported),
        }
    }
    Ok(())
}

fn vui(
    bits: &mut Bits<'_>,
    color: Option<&[u8]>,
    scale: u32,
    delta: u32,
    refs: u32,
    max_buffered: u32,
) -> Result<(), Refusal> {
    aspect(bits)?;
    if bits.flag()? {
        bits.flag()?; // overscan_appropriate_flag
    }
    let signal = bits.flag()?;
    if signal {
        if bits.read(3)? > 5 || bits.flag()? {
            return Err(Unsupported); // full range
        }
        if bits.flag()? {
            for _ in 0..3 {
                // 2 means unspecified, not a contradictory color. The V0
                // vectors supply explicit primaries and transfer via nclx.
                match bits.read(8)? {
                    1 => (),
                    2 if color.is_some() => (),
                    _ => return Err(Unsupported),
                }
            }
        } else if color.is_none() {
            return Err(Unsupported);
        }
    } else if color != Some(NCLX) {
        return Err(Unsupported);
    }
    if bits.flag()? && (bits.ue()? > 5 || bits.ue()? > 5) {
        return Err(Invalid);
    }
    if bits.flag()? {
        let unit = u64::from(bits.read(32)?);
        let rate = u64::from(bits.read(32)?);
        bits.flag()?; // even CFR x264 streams may clear fixed_frame_rate_flag
        if unit == 0 || rate == 0 || 2 * unit * u64::from(scale) != rate * u64::from(delta) {
            return Err(Timing);
        }
    }
    if bits.flag()? || bits.flag()? || bits.flag()? {
        return Err(Unsupported); // HRD or per-picture timing syntax
    }
    if bits.flag()? {
        bits.flag()?;
        for _ in 0..4 {
            if bits.ue()? > 16 {
                return Err(Invalid);
            }
        }
        if bits.ue()? != 0 {
            return Err(Unsupported); // max_num_reorder_frames
        }
        let buffered = bits.ue()?;
        if buffered > max_buffered || buffered < refs {
            return Err(Invalid);
        }
    }
    Ok(())
}

fn sequence(
    nal: &[u8],
    header: &[u8; 3],
    display: (u32, u32),
    color: Option<&[u8]>,
    scale: u32,
    delta: u32,
    config: &mut Config,
) -> Result<u32, Refusal> {
    let mut bits = parameter_set(nal, 7)?;
    for &value in header {
        if bits.octet()? != value {
            return Err(Invalid);
        }
    }
    let id = bits.ue()?;
    if id > 31 {
        return Err(Invalid);
    }
    if header[0] == 100 {
        if bits.ue()? != 1 || bits.ue()? != 0 || bits.ue()? != 0 || bits.flag()? {
            return Err(Unsupported); // chroma format, depth, lossless bypass
        }
        if bits.flag()? {
            bits.scaling_lists(8)?;
        }
    }
    config.frame_bits = log2_range(&mut bits)?;
    config.poc_type = bits.ue()?;
    match config.poc_type {
        0 => config.poc_bits = log2_range(&mut bits)?,
        1 => {
            config.zero_delta = bits.flag()?;
            config.non_ref = bits.se()?;
            config.bottom = bits.se()?;
            let n = bits.ue()? as usize;
            if n > 255 {
                return Err(Invalid);
            }
            if n != 0 {
                let mut prefix = [0; 256];
                for i in 0..n {
                    prefix[i + 1] = prefix[i] + i64::from(bits.se()?);
                }
                config.cycle = Some(Cycle { length: n, prefix });
            }
        }
        2 => (),
        _ => return Err(Invalid),
    }
    let refs = bits.ue()?;
    if refs > 16 || bits.flag()? {
        return Err(Unsupported); // gaps in frame_num
    }
    let mut side = || {
        bits.ue()?
            .checked_add(1)
            .and_then(|n| n.checked_mul(16))
            .ok_or(Invalid)
    };
    let (w, h) = (side()?, side()?);
    geometry(w, h)?;
    let max_buffered = level_capacity(header, w * h / 256, scale, delta)?;
    if refs > max_buffered {
        return Err(Invalid);
    }
    if !bits.flag()? {
        return Err(Unsupported); // interlaced
    }
    bits.flag()?;
    let mut raster = (w, h);
    if bits.flag()? {
        for side in [&mut raster.0, &mut raster.1] {
            let a = bits.ue()?;
            let b = bits.ue()?;
            let crop = a.checked_add(b).and_then(|n| n.checked_mul(2)).ok_or(Invalid)?;
            *side = side.checked_sub(crop).ok_or(Invalid)?;
        }
    }
    if raster != display {
        return Err(Unsupported);
    }
    config.coded = (w, h);
    if bits.flag()? {
        vui(&mut bits, color, scale, delta, refs, max_buffered)?;
    } else if color != Some(NCLX) {
        return Err(Unsupported);
    }
    bits.end()?;
    Ok(id)
}

// Annex A table A-1, in macroblocks. A claimed low level cannot be used
// to hide a larger frame, macroblock rate or decoded picture buffer.
fn level_capacity(
    &[profile, constraints, level]: &[u8; 3],
    frame: u32,
    scale: u32,
    delta: u32,
) -> Result<u32, Refusal> {
    let level_1b = profile != 100 && level == 11 && constraints & 0x10 != 0;
    let (rate, size, dpb): (u32, u32, u32) = match level {
        9 if profile == 100 => (1485, 99, 396),
        10 => (1485, 99, 396),
        11 if level_1b => (1485, 99, 396),
        11 => (3000, 396, 900),
        12 => (6000, 396, 2376),
        13 | 20 => (11880, 396, 2376),
        21 => (19800, 792, 4752),
        22 => (20250, 1620, 8100),
        30 => (40500, 1620, 8100),
        31 => (108000, 3600, 18000),
        32 => (216000, 5120, 20480),
        40 | 41 => (245760, 8192, 32768),
        _ => return Err(Unsupported),
    };
    if frame > size || u64::from(frame) * u64::from(scale) > u64::from(rate) * u64::from(delta) {
        return Err(Invalid);
    }
    Ok((dpb / frame).min(16))
}

fn log2_range(bits: &mut Bits<'_>) -> Result<u32, Refusal> {
    let value = bits.ue()?;
    if value > 12 {
        return Err(Invalid);
    }
    Ok(value + 4)
}

fn parameter_set(nal: &[u8], kind: u8) -> Result<Bits<'_>, Refusal> {
    let (&header, body) = nal.split_first().ok_or(Invalid)?;
    if header & 0x9f != kind || header & 0x60 == 0 {
        return Err(Invalid);
    }
    Ok(Bits::new(body))
}

fn picture(nal: &[u8], sps: u32, profile: u8, config: &mut Config) -> Result<(), Refusal> {
    let mut bits = parameter_set(nal, 8)?;
    config.pps = bits.ue()?;
    if config.pps > 255 || bits.ue()? != sps {
        return Err(Invalid);
    }
    config.cabac = bits.flag()?;
    if config.cabac && profile == 66 {
        return Err(Unsupported); // CABAC
    }
    config.bottom_present = bits.flag()?;
    if bits.ue()? != 0 {
        return Err(Unsupported); // slice groups
    }
    config.refs = bits.ue()?;
    if config.refs > 31 || bits.ue()? > 31 {
        return Err(Invalid);
    }
    config.weighted = bits.flag()?;
    let bipred = bits.read(2)?;
    let initial_qp = bits.se()?;
    if bipred > 2
        || !(-26..=25).contains(&initial_qp)
        || !(-26..=25).contains(&bits.se()?)
        || !(-12..=12).contains(&bits.se()?)
    {
        return Err(Invalid);
    }
    config.qp = 26 + initial_qp;
    config.deblock = bits.flag()?;
    bits.flag()?;
    if bits.flag()? {
        return Err(Unsupported); // redundant pictures
    }
    if bits.end().is_err() {
        if profile != 100 {
            return Err(Invalid);
        }
        let transform = bits.flag()?;
        if bits.flag()? {
            bits.scaling_lists(if transform { 8 } else { 6 })?;
        }
        if !(-12..=12).contains(&bits.se()?) {
            return Err(Invalid);
        }
        bits.end()?;
    }
    Ok(())
}

fn sized_nal<'a>(cursor: &mut Cursor<'a>) -> Result<&'a [u8], Refusal> {
    let size = cursor.short()?;
    cursor.take(usize::from(size))
}

pub(super) fn configuration(
    stsd: &[u8],
    w: u32,
    h: u32,
    scale: u32,
    delta: u32,
) -> Result<Config, Refusal> {
    let mut entry = Cursor(single_entry(stsd, b"avc1")?);
    if entry.wide()? != 1 {
        return Err(Unsupported); // reserved bytes followed by data_reference_index
    }
    entry.take(16)?;
    if u32::from(entry.short()?) != w || u32::from(entry.short()?) != h {
        return Err(Unsupported);
    }
    entry.take(12)?;
    if entry.short()? != 1 || entry.take(32)?[0] > 31 || entry.word()? != 0x0018_ffff {
        return Err(Unsupported);
    }
    let [avcc, color, pasp, clap, btrt, field] =
        children(entry.0, [b"avcC", b"colr", b"pasp", b"clap", b"btrt", b"fiel"])?;
    if color.is_some_and(|value| value != NCLX && value != NCLC)
        || btrt.is_some_and(|data| data.len() != 12)
        || field.is_some_and(|data| data != [1, 0])
    {
        return Err(Unsupported);
    }
    if let Some(data) = pasp {
        let mut ratio = Cursor(data);
        let x = ratio.word()?;
        if x == 0 || x != ratio.word()? {
            return Err(Unsupported);
        }
        ratio.end()?;
    }
    if let Some(data) = clap {
        let mut aperture = Cursor(data);
        for value in [w, h, 0, 0] {
            let n = aperture.word()?;
            let d = aperture.word()?;
            if d == 0 || value.checked_mul(d) != Some(n) {
                return Err(Unsupported);
            }
        }
        aperture.end()?;
    }
    let mut record = Cursor(avcc.ok_or(Invalid)?);
    if record.byte()? != 1 {
        return Err(Unsupported);
    }
    let header: &[u8; 3] = record.array()?;
    let [profile, constraints, level] = *header;
    if !matches!(profile, 66 | 77 | 100) || constraints & 3 != 0 || level > 41 {
        return Err(Unsupported);
    }
    let length = match record.byte()? {
        0xfc => 1,
        0xfd => 2,
        0xff => 4,
        _ => return Err(Invalid),
    };
    let mut config = Config { length, ..Config::default() };
    if record.byte()? != 0xe1 {
        return Err(Unsupported);
    }
    let id = sequence(
        sized_nal(&mut record)?,
        header,
        (w, h),
        color,
        scale,
        delta,
        &mut config,
    )?;
    if record.byte()? != 1 {
        return Err(Unsupported);
    }
    picture(sized_nal(&mut record)?, id, profile, &mut config)?;
    if !record.0.is_empty() && (profile != 100 || record.0 != [0xfd, 0xf8, 0xf8, 0]) {
        return Err(Unsupported);
    }
    Ok(config)
}
