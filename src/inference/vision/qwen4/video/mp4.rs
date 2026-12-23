//! The video.v1 ISO BMFF subset. Walk only known container paths, never search
//! for fourccs in opaque bytes. No codec or OS API sees the file on refusal.

use super::{Metadata, Refusal};
use Refusal::{Cancelled, Invalid, Limit, Timing, Unsupported};

mod avc;
mod samples;
mod tables;
#[cfg(test)]
mod tests;

type Cancel<'a> = &'a (dyn Fn() -> bool + Sync);
type Tag = [u8; 4];

fn check(cancelled: Cancel<'_>) -> Result<(), Refusal> {
    if cancelled() {
        return Err(Cancelled);
    }
    Ok(())
}

/// A cursor never crosses its enclosing box, sample, or parameter set.
#[derive(Clone, Copy)]
struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Refusal> {
        let (head, tail) = self.0.split_at_checked(n).ok_or(Invalid)?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<&'a [u8; N], Refusal> {
        self.take(N)?.try_into().map_err(|_| Invalid)
    }

    fn byte(&mut self) -> Result<u8, Refusal> {
        Ok(self.take(1)?[0])
    }

    fn short(&mut self) -> Result<u16, Refusal> {
        Ok(u16::from_be_bytes(*self.array()?))
    }

    fn word(&mut self) -> Result<u32, Refusal> {
        Ok(u32::from_be_bytes(*self.array()?))
    }

    fn wide(&mut self) -> Result<u64, Refusal> {
        Ok(u64::from_be_bytes(*self.array()?))
    }

    fn atom(&mut self) -> Result<(&'a Tag, &'a [u8]), Refusal> {
        let size = self.word()?;
        let tag = self.array()?;
        let length = match size {
            0 if tag == b"mdat" => self.0.len(), // last top-level box, through EOF
            1 => usize::try_from(self.wide()?)
                .ok()
                .and_then(|n| n.checked_sub(16))
                .ok_or(Invalid)?,
            _ => (size as usize).checked_sub(8).ok_or(Invalid)?,
        };
        Ok((tag, self.take(length)?))
    }

    fn end(self) -> Result<(), Refusal> {
        if !self.0.is_empty() {
            return Err(Invalid);
        }
        Ok(())
    }
}

/// All nested collections have fixed cardinality. Unknown boxes (including
/// edits, composition offsets, references and encryption) are not skipped.
fn children<'a, const N: usize>(
    bytes: &'a [u8],
    names: [&Tag; N],
) -> Result<[Option<&'a [u8]>; N], Refusal> {
    let mut found = [None; N];
    let mut cursor = Cursor(bytes);
    while !cursor.0.is_empty() {
        let (tag, body) = cursor.atom()?;
        let index = names.iter().position(|&name| name == tag).ok_or(Unsupported)?;
        if found[index].replace(body).is_some() {
            return Err(if tag == b"trak" { Unsupported } else { Invalid });
        }
    }
    Ok(found)
}

fn only<'a>(bytes: &'a [u8], name: &Tag) -> Result<&'a [u8], Refusal> {
    children(bytes, [name])?[0].ok_or(Invalid)
}

fn full_box(bytes: &[u8]) -> Result<Cursor<'_>, Refusal> {
    let mut cursor = Cursor(bytes);
    if cursor.word()? != 0 {
        return Err(Unsupported);
    }
    Ok(cursor)
}

fn single_entry<'a>(bytes: &'a [u8], tag: &Tag) -> Result<&'a [u8], Refusal> {
    let mut entries = full_box(bytes)?;
    if entries.word()? != 1 {
        return Err(Unsupported);
    }
    only(entries.0, tag)
}

fn matrix(cursor: &mut Cursor<'_>) -> Result<(), Refusal> {
    for expected in [65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30] {
        if cursor.word()? != expected {
            return Err(Unsupported);
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Clock {
    scale: u32,
    ticks: u64,
}

// mvhd/mdhd/tkhd have the same version-dependent creation/modification times.
fn header(cursor: &mut Cursor<'_>, track: bool) -> Result<bool, Refusal> {
    let flags = cursor.word()?;
    let version = flags >> 24;
    let flags = flags & 0xff_ffff;
    let supported = if track {
        flags & !7 == 0 && flags & 1 != 0
    } else {
        flags == 0
    };
    if version > 1 || !supported {
        return Err(Unsupported);
    }
    cursor.take(if version == 1 { 16 } else { 8 })?;
    Ok(version == 1)
}

fn duration(cursor: &mut Cursor<'_>, wide: bool) -> Result<u64, Refusal> {
    let (ticks, unknown) = if wide {
        (cursor.wide()?, u64::MAX)
    } else {
        (u64::from(cursor.word()?), u64::from(u32::MAX))
    };
    if ticks == 0 || ticks == unknown {
        return Err(Timing);
    }
    Ok(ticks)
}

fn clock(bytes: &[u8], movie: bool) -> Result<Clock, Refusal> {
    let mut cursor = Cursor(bytes);
    let wide = header(&mut cursor, false)?;
    let scale = cursor.word()?;
    let ticks = duration(&mut cursor, wide)?;
    if scale == 0 || scale > i32::MAX as u32 {
        return Err(Timing);
    }
    if movie {
        if cursor.word()? != 65536 {
            return Err(Unsupported); // playback rate
        }
        cursor.take(12)?;
        matrix(&mut cursor)?;
        cursor.take(28)?;
    } else {
        cursor.take(4)?;
    }
    cursor.end()?;
    Ok(Clock { scale, ticks })
}

fn track(bytes: &[u8], movie: Clock) -> Result<(u32, u32), Refusal> {
    let mut cursor = Cursor(bytes);
    let wide = header(&mut cursor, true)?;
    if cursor.word()? == 0 || cursor.word()? != 0 {
        return Err(Invalid);
    }
    if duration(&mut cursor, wide)? != movie.ticks {
        return Err(Timing);
    }
    cursor.take(16)?;
    matrix(&mut cursor)?;
    let (w, h) = (cursor.word()?, cursor.word()?);
    cursor.end()?;
    if (w | h) & 65535 != 0 {
        return Err(Unsupported);
    }
    geometry(w >> 16, h >> 16)?;
    Ok((w >> 16, h >> 16))
}

fn geometry(w: u32, h: u32) -> Result<(), Refusal> {
    if !(32..=1920).contains(&w)
        || !(32..=1920).contains(&h)
        || (w | h) & 1 != 0
        || w * h > 2_073_600
    {
        return Err(Limit);
    }
    Ok(())
}

fn handler(bytes: &[u8], kind: &Tag) -> Result<(), Refusal> {
    let mut cursor = full_box(bytes)?;
    if cursor.word()? != 0 || cursor.array()? != kind {
        return Err(Unsupported);
    }
    cursor.take(12)?;
    if !cursor.0.is_empty() && cursor.0.last() != Some(&0) {
        return Err(Invalid);
    }
    Ok(())
}

// Common MP4 writers add an iTunes encoder tag. Only permit inline UTF-8
// metadata; in particular, never treat an arbitrary meta/dinf as harmless.
fn user_data(bytes: &[u8], cancelled: Cancel<'_>) -> Result<(), Refusal> {
    let meta = full_box(only(bytes, b"meta")?)?;
    let [hdlr, ilst] = children(meta.0, [b"hdlr", b"ilst"])?;
    handler(hdlr.ok_or(Invalid)?, b"mdir")?;
    let mut items = Cursor(ilst.ok_or(Invalid)?);
    while !items.0.is_empty() {
        check(cancelled)?;
        let (tag, body) = items.atom()?;
        if tag[0] != 0xa9 {
            return Err(Unsupported);
        }
        let mut data = Cursor(only(body, b"data")?);
        if data.word()? != 1 {
            return Err(Unsupported);
        }
        data.word()?;
        std::str::from_utf8(data.0).map_err(|_| Invalid)?;
    }
    Ok(())
}

pub(super) fn inspect(bytes: &[u8], cancelled: Cancel<'_>) -> Result<Metadata, Refusal> {
    check(cancelled)?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err(Limit);
    }
    let mut file = Cursor(bytes);
    let (tag, ftyp) = file.atom()?;
    if tag != b"ftyp" {
        return Err(Unsupported);
    }
    if ftyp.len() < 8 || ftyp.len() % 4 != 0 {
        return Err(Invalid);
    }
    if !matches!(&ftyp[..4], b"isom" | b"mp41" | b"mp42") {
        return Err(Unsupported);
    }
    let mut movie = None;
    while !file.0.is_empty() {
        check(cancelled)?;
        let (tag, body) = file.atom()?;
        match tag {
            b"moov" if movie.is_none() => movie = Some(body),
            b"moov" | b"ftyp" => return Err(Invalid),
            b"free" | b"skip" | b"mdat" => (),
            _ => return Err(Unsupported),
        }
    }
    let [mvhd, trak, udta] = children(movie.ok_or(Invalid)?, [b"mvhd", b"trak", b"udta"])?;
    if let Some(data) = udta {
        user_data(data, cancelled)?;
    }
    let movie = clock(mvhd.ok_or(Timing)?, true)?;
    let [tkhd, mdia] = children(trak.ok_or(Invalid)?, [b"tkhd", b"mdia"])?;
    let display = track(tkhd.ok_or(Invalid)?, movie)?;
    let [mdhd, hdlr, minf] = children(mdia.ok_or(Invalid)?, [b"mdhd", b"hdlr", b"minf"])?;
    handler(hdlr.ok_or(Invalid)?, b"vide")?;
    let media = clock(mdhd.ok_or(Timing)?, false)?;
    if u128::from(movie.ticks) * u128::from(media.scale)
        != u128::from(media.ticks) * u128::from(movie.scale)
    {
        return Err(Timing);
    }
    let [vmhd, dinf, stbl] = children(minf.ok_or(Invalid)?, [b"vmhd", b"dinf", b"stbl"])?;
    if vmhd.ok_or(Invalid)? != [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0] {
        return Err(Unsupported);
    }
    let dref = only(dinf.ok_or(Invalid)?, b"dref")?;
    if single_entry(dref, b"url ")? != [0, 0, 0, 1] {
        return Err(Unsupported);
    }
    tables::inspect(bytes, stbl.ok_or(Invalid)?, media, display, cancelled)
}
