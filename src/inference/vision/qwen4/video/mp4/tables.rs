//! Cross-check all table counts before expanding any chunk. The only expanded
//! state is a file offset and a physical-order index per bounded sample.

use super::{
    avc, check, children, full_box, samples, Cancel, Clock, Cursor, Invalid, Limit, Metadata,
    Refusal, Timing, Unsupported,
};

const MAX_FRAMES: usize = 1800;

struct Sizes<'a> {
    count: usize,
    fixed: u32,
    bits: usize,
    data: &'a [u8],
}

impl<'a> Sizes<'a> {
    fn parse(stsz: Option<&'a [u8]>, stz2: Option<&'a [u8]>) -> Result<Self, Refusal> {
        let (mut cursor, fixed, bits) = match (stsz, stz2) {
            (Some(bytes), None) => {
                let mut cursor = full_box(bytes)?;
                let fixed = cursor.word()?;
                (cursor, fixed, if fixed == 0 { 32 } else { 0 })
            }
            (None, Some(bytes)) => {
                let mut cursor = full_box(bytes)?;
                let bits = cursor.word()? as usize;
                if !matches!(bits, 4 | 8 | 16) {
                    return Err(Invalid);
                }
                (cursor, 0, bits)
            }
            _ => return Err(Invalid),
        };
        let count = cursor.word()? as usize;
        if !(2..=MAX_FRAMES).contains(&count) {
            return Err(Limit);
        }
        if cursor.0.len() != (count * bits).div_ceil(8) {
            return Err(Invalid);
        }
        Ok(Self {
            count,
            fixed,
            bits,
            data: cursor.0,
        })
    }

    fn get(&self, i: usize) -> Result<u32, Refusal> {
        let mut cursor = Cursor(&self.data[i * self.bits / 8..]);
        Ok(match self.bits {
            0 => self.fixed,
            4 => u32::from((cursor.byte()? >> (4 - i % 2 * 4)) & 15),
            8 => u32::from(cursor.byte()?),
            16 => u32::from(cursor.short()?),
            _ => cursor.word()?,
        })
    }
}

fn entries(bytes: &[u8], size: usize, bound: usize) -> Result<(usize, Cursor<'_>), Refusal> {
    let mut cursor = full_box(bytes)?;
    let n = cursor.word()? as usize;
    if n > bound || cursor.0.len() != n * size {
        return Err(Invalid);
    }
    Ok((n, cursor))
}

fn cadence(bytes: &[u8], count: usize, media: Clock) -> Result<u32, Refusal> {
    let (runs, mut table) = entries(bytes, 8, count)?;
    let mut left = count;
    let mut duration = 0;
    for _ in 0..runs {
        let n = table.word()? as usize;
        let delta = table.word()?;
        if n == 0 || delta == 0 || (duration != 0 && duration != delta) {
            return Err(Timing);
        }
        duration = delta;
        left = left.checked_sub(n).ok_or(Timing)?;
    }
    if left != 0 || media.ticks != count as u64 * u64::from(duration) {
        return Err(Timing);
    }
    if u64::from(media.scale) > 60 * u64::from(duration)
        || media.ticks > 60 * u64::from(media.scale)
    {
        return Err(Limit);
    }
    Ok(duration)
}

fn offsets(
    stsc: &[u8],
    stco: Option<&[u8]>,
    co64: Option<&[u8]>,
    sizes: &Sizes<'_>,
    starts: &mut [u32],
    cancelled: Cancel<'_>,
) -> Result<(), Refusal> {
    let (chunks, mut offsets) = match (stco, co64) {
        (Some(bytes), None) => entries(bytes, 4, sizes.count)?,
        (None, Some(bytes)) => entries(bytes, 8, sizes.count)?,
        _ => return Err(Invalid),
    };
    let (runs, mut table) = entries(stsc, 12, chunks)?;
    let mut first = table.word()? as usize;
    if first != 1 {
        return Err(Invalid);
    }
    let mut remaining = starts.iter_mut();
    for i in 0..runs {
        let per_chunk = table.word()? as usize;
        if table.word()? != 1 {
            return Err(Unsupported); // description index must never change
        }
        let next = if i + 1 == runs {
            chunks + 1
        } else {
            table.word()? as usize
        };
        if next <= first
            || next > chunks + 1
            || per_chunk == 0
            || per_chunk > remaining.len() / (next - first)
        {
            return Err(Invalid);
        }
        for _ in first..next {
            let mut offset = if co64.is_some() {
                u32::try_from(offsets.wide()?).map_err(|_| Invalid)?
            } else {
                offsets.word()?
            };
            for _ in 0..per_chunk {
                check(cancelled)?;
                let size = sizes.get(sizes.count - remaining.len())?;
                if size == 0 {
                    return Err(Invalid);
                }
                *remaining.next().ok_or(Invalid)? = offset;
                offset = offset.checked_add(size).ok_or(Invalid)?;
            }
        }
        first = next;
    }
    if remaining.len() != 0 {
        return Err(Invalid);
    }
    Ok(())
}

// Offsets need not increase in decoding order. Scan mdats once in physical
// order; reject shared/overlapping data, headers, and cross-box samples.
fn contained(
    bytes: &[u8],
    starts: &[u32],
    sizes: &Sizes<'_>,
    cancelled: Cancel<'_>,
) -> Result<(), Refusal> {
    let mut indexes = [0u16; MAX_FRAMES];
    let order = &mut indexes[..sizes.count];
    for (i, index) in order.iter_mut().enumerate() {
        *index = i as u16;
    }
    order.sort_unstable_by_key(|&i| starts[i as usize]);
    let mut file = Cursor(bytes);
    let (mut lower, mut upper) = (0, 0);
    for &i in order.iter() {
        check(cancelled)?;
        let start = starts[i as usize] as usize;
        while start >= upper {
            check(cancelled)?;
            let (kind, data) = file.atom()?;
            if kind == b"mdat" {
                upper = bytes.len() - file.0.len();
                lower = upper - data.len();
            }
        }
        let end = start + sizes.get(i as usize)? as usize;
        if start < lower || end > upper {
            return Err(Invalid);
        }
        lower = end;
    }
    Ok(())
}

pub(super) fn inspect(
    bytes: &[u8],
    stbl: &[u8],
    media: Clock,
    (width, height): (u32, u32),
    cancelled: Cancel<'_>,
) -> Result<Metadata, Refusal> {
    let [stsd, stts, stsz, stz2, stsc, stco, co64, stss, sdtp] = children(
        stbl,
        [b"stsd", b"stts", b"stsz", b"stz2", b"stsc", b"stco", b"co64", b"stss", b"sdtp"],
    )?;
    let sizes = Sizes::parse(stsz, stz2)?;
    let count = sizes.count;
    let duration = cadence(stts.ok_or(Timing)?, count, media)?;
    let config = avc::configuration(stsd.ok_or(Invalid)?, width, height, media.scale, duration)?;
    let (coded_width, coded_height) = config.coded;
    if u64::from(coded_width * coded_height) * count as u64 > 300_000_000 {
        return Err(Limit);
    }
    let mut starts = [0; MAX_FRAMES];
    let starts = &mut starts[..count];
    offsets(stsc.ok_or(Invalid)?, stco, co64, &sizes, starts, cancelled)?;
    contained(bytes, starts, &sizes, cancelled)?;

    let mut sync = stss
        .map(|table| entries(table, 4, count).map(|(_, data)| data))
        .transpose()?;
    let dependencies = sdtp.map(full_box).transpose()?;
    if dependencies.is_some_and(|d| d.0.len() != count) {
        return Err(Invalid);
    }
    let mut order = samples::Order::default();
    for (i, &start) in starts.iter().enumerate() {
        check(cancelled)?;
        let start = start as usize;
        let sample = &bytes[start..start + sizes.get(i)? as usize];
        let idr = order.sample(sample, &config, cancelled)?;
        if let Some(table) = &mut sync {
            if idr && table.word()? as usize != i + 1 {
                return Err(Invalid);
            }
        } else if !idr {
            return Err(Invalid); // absent stss declares every sample a sync sample
        }
        if let Some(d) = dependencies {
            let flags = d.0[i];
            let depends = (flags >> 4) & 3;
            if flags & 0x40 != 0
                || depends == 3
                || (idr && depends == 1)
                || (flags >> 2) & 3 == 3
                || flags & 1 != 0
            {
                return Err(Invalid);
            }
        }
    }
    if let Some(table) = sync {
        table.end()?;
    }
    Ok(Metadata {
        width,
        height,
        coded_width,
        coded_height,
        count,
        timescale: media.scale,
        duration,
    })
}
