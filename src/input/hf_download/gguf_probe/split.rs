//! Wire bounds before native split discovery. A B2 metadata-only member need
//! not be padded to the data alignment. Body members have no model metadata.

use std::collections::HashSet;

use super::{Reader, GGUF_MAGIC, GGUF_VERSION, MAX_METADATA};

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
