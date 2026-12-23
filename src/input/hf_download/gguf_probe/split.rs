//! Wire bounds before native split discovery. A B2 metadata-only member need
//! not be padded to the data alignment. Body members have no model metadata.

use std::collections::HashSet;

use super::{Reader, GGUF_MAGIC, GGUF_VERSION, MAX_METADATA};
#[cfg(test)]
use super::{align_up, tensor_bytes};
#[cfg(test)]
use crate::inference::models::deepseek4::engram::reader::ENGRAM_TABLE_NAME;
#[cfg(test)]
use crate::quantize::ggml_quants::GgmlType;

// B2's full verifier includes the VL biases, not the separate draft/projector.
pub(in crate::input::hf_download) const B2_TENSORS: u64 = 1_043;

fn metadata<'a>(
    reader: &mut Reader<'a>,
    member: Option<(usize, usize)>,
) -> Result<(Option<&'a str>, u64), String> {
    if reader.take(4)? != GGUF_MAGIC || reader.u32()? != GGUF_VERSION {
        return Err("expected GGUF v3".into());
    }
    let tensors = reader.u64()?;
    let count = reader.u64()?;
    if count > MAX_METADATA {
        return Err(format!("invalid split GGUF metadata count {count}"));
    }
    let mut keys = HashSet::with_capacity(count as usize);
    let mut architecture = None;
    let mut elements = 0;
    for _ in 0..count {
        let key = reader.string()?;
        if key.len() > 256 || !keys.insert(key) {
            return Err("oversized or duplicate GGUF metadata key".into());
        }
        let kind = reader.u32()?;
        if let Some((index, shards)) = member {
            let expected = match key {
                b"split.no" => Some((2, index as u64)),
                b"split.count" => Some((2, shards as u64)),
                b"split.tensors.count" => Some((5, B2_TENSORS)),
                // The 1214 publisher pads some tensor directories to a 4 KiB
                // boundary. A zero-length string also occurs on UD-Q2_K_XL.
                b"unsloth.reflink_pad" if index != 0 && kind == 8 => {
                    let pad = reader.string()?;
                    if pad.len() >= 4096 || pad.iter().any(|&byte| byte != b' ') {
                        return Err("invalid split reflink padding".into());
                    }
                    continue;
                }
                _ if index != 0 || key.starts_with(b"split.") => {
                    return Err(format!("unexpected metadata on split member {index}"));
                }
                _ => None,
            };
            if let Some((wire, value)) = expected {
                let actual = match kind {
                    2 => u64::from(u16::from_le_bytes(reader.take(2)?.try_into().unwrap())),
                    5 => u64::from(reader.u32()?),
                    _ => return Err("invalid split key type".into()),
                };
                if kind != wire || actual != value {
                    return Err(format!(
                        "invalid {} on member {index}",
                        String::from_utf8_lossy(key)
                    ));
                }
                continue;
            }
        }
        if key == b"general.architecture" {
            if kind != 8 {
                return Err("invalid general.architecture type".into());
            }
            let value = reader.string()?;
            if value.len() > 128 || !value.is_ascii() {
                return Err("invalid general.architecture".into());
            }
            architecture = Some(std::str::from_utf8(value).expect("ASCII architecture"));
        } else {
            reader.skip_value(kind, &mut elements)?;
        }
    }
    if let Some((index, _)) = member {
        for key in ["split.no", "split.count", "split.tensors.count"] {
            if !keys.contains(key.as_bytes()) {
                return Err(format!("missing {key} on member {index}"));
            }
        }
        if index == 0
            && (architecture != Some("deepseek41") || tensors != 0 || elements > 1_000_000)
        {
            return Err("expected bounded metadata-only deepseek41 first member".into());
        }
    }
    Ok((architecture, tensors))
}

/// Generic explicit transfers do not imply runtime eligibility. Identify the
/// architecture from the complete metadata, not a filename or a prefix match.
pub(in crate::input::hf_download) fn architecture(bytes: &[u8]) -> Result<&str, String> {
    metadata(&mut Reader::new(bytes), None)?
        .0
        .ok_or_else(|| "missing general.architecture".into())
}

/// The type that the header names for the whole model, if it names one.
pub(in crate::input::hf_download) fn file_type(bytes: &[u8]) -> Result<Option<u32>, String> {
    let mut reader = Reader::new(bytes);
    reader.skip(16)?;
    let mut elements = 0;
    for _ in 0..reader.u64()? {
        let key = reader.string()?;
        match reader.u32()? {
            4 if key == b"general.file_type" => return reader.u32().map(Some),
            kind => reader.skip_value(kind, &mut elements)?,
        }
    }
    Ok(None)
}

/// Bytes of one member's header, or `INCOMPLETE` when the prefix is short.
pub(in crate::input::hf_download) fn header_len(bytes: &[u8]) -> Result<usize, String> {
    let mut reader = Reader::new(bytes);
    let (_, tensors) = metadata(&mut reader, None)?;
    if tensors > super::MAX_TENSORS {
        return Err(format!("tensor count {tensors} exceeds {}", super::MAX_TENSORS));
    }
    for _ in 0..tensors {
        reader.string()?;
        let rank = reader.u32()?;
        if !(1..=8).contains(&rank) {
            return Err(format!("invalid tensor rank {rank}"));
        }
        for _ in 0..rank {
            reader.u64()?;
        }
        reader.u32()?;
        reader.u64()?;
    }
    Ok(reader.position())
}

/// Number of tensors and authenticated bytes needed for native header parsing.
#[cfg(test)]
pub(in crate::input::hf_download) fn b2_header(
    bytes: &[u8],
    logical: u64,
    index: usize,
    count: usize,
) -> Result<(u64, usize), String> {
    let mut reader = Reader::new(bytes);
    let (_, tensors) = metadata(&mut reader, Some((index, count)))?;
    if index == 0 {
        if reader.position() as u64 != logical {
            return Err("unexpected payload on B2 metadata member".into());
        }
        return Ok((0, reader.position()));
    }
    if !(1..=B2_TENSORS).contains(&tensors) {
        return Err(format!("invalid B2 body tensor count {tensors}"));
    }
    let mut end = 0;
    for _ in 0..tensors {
        let name = reader.string()?;
        let rank = reader.u32()? as usize;
        if !(1..=128).contains(&name.len()) || !name.is_ascii() || !(1..=3).contains(&rank) {
            return Err("invalid B2 tensor name or rank".into());
        }
        let mut shape = [0; 3];
        for dimension in &mut shape[..rank] {
            *dimension = reader.u64()?;
            if *dimension == 0 || *dimension > u32::MAX as u64 {
                return Err("invalid B2 tensor dimension".into());
            }
        }
        let wire = reader.u32()?;
        // Type 43 is ambiguous outside this locked profile. Only B2's
        // dedicated Engram shard may use the fork's MXFP8 geometry. Native
        // admission checks the encoding and exact extent against the lock.
        let length = if wire == u32::from(GgmlType::MXFP8)
            && tensors == 1
            && name == ENGRAM_TABLE_NAME.as_bytes()
        {
            super::storage_bytes(&shape[..rank], GgmlType::MXFP8)?
        } else {
            tensor_bytes(&shape[..rank], wire)?
        };
        let offset = reader.u64()?;
        end = end.max(
            offset
                .checked_add(length)
                .ok_or("B2 tensor extent overflow")?,
        );
    }
    let data = align_up(reader.position() as u64, 32)?;
    if data > bytes.len() as u64 || data.checked_add(end).is_none_or(|end| end > logical) {
        return Err("B2 directory or tensor exceeds authenticated extent".into());
    }
    Ok((tensors, data as usize))
}
