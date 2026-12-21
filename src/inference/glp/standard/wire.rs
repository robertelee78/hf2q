//! Strict upstream traversal using the existing GLP checked byte reader.
use super::{fail, Error, MAX_FILE_BYTES};
use crate::inference::glp::reader::Reader;
use std::collections::BTreeMap;

const MAX_HEADER: usize = 8 * 1024 * 1024;
const MAX_STRING: u64 = 1024 * 1024;
const MAX_ITEMS: u64 = 4096;
const MAX_ARRAY: u64 = 2_000_000;

#[derive(Debug)]
pub(super) enum Value {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    Other,
}

#[derive(Debug)]
pub(super) struct Tensor {
    pub name: String,
    pub width: usize,
    pub start: usize,
    pub end: usize,
}

pub(super) struct Wire {
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<Tensor>,
}

fn string(reader: &mut Reader<'_>) -> Result<String, Error> {
    // Check the standard header budget before allocating a string. Reader's
    // checked take still owns EOF/offset validation.
    let length = reader.u64()?;
    if length > MAX_STRING || length > MAX_HEADER.saturating_sub(reader.pos) as u64 {
        return fail("GGUF string exceeds the standard GLP header budget");
    }
    let raw = reader.take(length as usize)?;
    String::from_utf8(raw.to_vec())
        .map_err(|_| Error::Malformed("invalid UTF-8 in GGUF string".into()))
}

fn value(reader: &mut Reader<'_>, kind: u32, array_budget: &mut u64) -> Result<Value, Error> {
    Ok(match kind {
        0 | 1 => {
            reader.take(1)?;
            Value::Other
        }
        2 | 3 => {
            reader.take(2)?;
            Value::Other
        }
        4 => Value::U32(reader.u32()?),
        5 => {
            reader.take(4)?;
            Value::Other
        }
        6 => Value::F32(reader.f32()?),
        7 => match reader.take(1)?[0] {
            0 => Value::Bool(false),
            1 => Value::Bool(true),
            _ => return fail("GGUF bool must be encoded as 0 or 1"),
        },
        8 => Value::Str(string(reader)?),
        9 => {
            let element = reader.u32()?;
            let count = reader.u64()?;
            if element > 12 {
                return fail("unknown GGUF array element type");
            }
            if element == 9 || count > MAX_ARRAY || count > *array_budget {
                return fail("GGUF metadata array exceeds budget or nests arrays");
            }
            *array_budget -= count;
            for _ in 0..count {
                value(reader, element, array_budget)?;
                if reader.pos > MAX_HEADER {
                    return fail("GGUF metadata exceeds header budget");
                }
            }
            Value::Other
        }
        10..=12 => {
            reader.take(8)?;
            Value::Other
        }
        _ => return fail(format!("unknown GGUF metadata type {kind}")),
    })
}

pub(super) fn parse(bytes: &[u8]) -> Result<Wire, Error> {
    if bytes.len() > MAX_FILE_BYTES {
        return fail("standard GLP file exceeds byte budget");
    }
    let mut reader = Reader::new(bytes);
    if reader.take(4)? != b"GGUF" || reader.u32()? != 3 {
        return fail("standard GLP requires GGUF container version 3");
    }
    let tensors = reader.u64()?;
    let metadata = reader.u64()?;
    if tensors == 0 {
        return fail("standard GLP contains no tensors; at least one direction is required");
    }
    if tensors > MAX_ITEMS || metadata > MAX_ITEMS {
        return fail("GGUF metadata/tensor count exceeds standard GLP budget");
    }
    let mut values = BTreeMap::new();
    let mut array_budget = 4_000_000;
    for _ in 0..metadata {
        let key = string(&mut reader)?;
        if key.starts_with("hf2q.glp.") {
            return fail("native hf2q GLP envelope is not an upstream standard file");
        }
        let kind = reader.u32()?;
        let entry = value(&mut reader, kind, &mut array_budget)?;
        if values.insert(key.clone(), entry).is_some() {
            return fail(format!("duplicate GGUF metadata key {key:?}"));
        }
        if reader.pos > MAX_HEADER {
            return fail("GGUF metadata exceeds header budget");
        }
    }
    let alignment = match values.get("general.alignment") {
        None => 32,
        Some(Value::U32(n)) if *n > 0 && *n <= 1024 * 1024 && *n % 8 == 0 => *n as usize,
        _ => {
            return fail("general.alignment must be uint32, positive, a multiple of 8 and <=1 MiB")
        }
    };
    let mut directory = Vec::with_capacity(tensors as usize);
    let mut names = std::collections::BTreeSet::new();
    let mut payload = 0usize;
    for _ in 0..tensors {
        let name = string(&mut reader)?;
        if !names.insert(name.clone()) {
            return fail(format!("duplicate tensor {name:?}"));
        }
        if reader.u32()? != 1 {
            return fail(format!("tensor {name:?} must be one-dimensional"));
        }
        let width = reader.u64()?;
        if width == 0 || width > (64 * 1024 * 1024 / 4) {
            return fail(format!("tensor {name:?} has invalid or over-budget width"));
        }
        if reader.u32()? != 0 {
            return fail(format!("tensor {name:?} must have F32 dtype"));
        }
        let offset = reader.u64()?;
        let offset = usize::try_from(offset)
            .map_err(|_| Error::Malformed("tensor offset exceeds address space".into()))?;
        if offset % alignment != 0 {
            return fail(format!("tensor {name:?} has an unaligned offset"));
        }
        let size = width as usize * 4;
        payload = payload
            .checked_add(size)
            .ok_or_else(|| Error::Malformed("payload size overflow".into()))?;
        if payload > 64 * 1024 * 1024 {
            return fail("standard GLP tensor payload exceeds 64 MiB");
        }
        directory.push((name, width as usize, offset, size));
        if reader.pos > MAX_HEADER {
            return fail("GGUF tensor directory exceeds header budget");
        }
    }
    let data = reader
        .pos
        .checked_add(alignment - 1)
        .map(|n| n / alignment * alignment)
        .ok_or_else(|| Error::Malformed("GGUF data alignment overflow".into()))?;
    let mut tensors = Vec::with_capacity(directory.len());
    for (name, width, offset, size) in directory {
        let start = data
            .checked_add(offset)
            .ok_or_else(|| Error::Malformed("tensor data offset overflow".into()))?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| Error::Malformed("tensor extent overflow".into()))?;
        if end > bytes.len() {
            return fail(format!("tensor {name:?} payload exceeds file length"));
        }
        tensors.push(Tensor {
            name,
            width,
            start,
            end,
        });
    }
    let mut ranges: Vec<_> = tensors.iter().collect();
    ranges.sort_unstable_by_key(|tensor| tensor.start);
    for pair in ranges.windows(2) {
        if pair[0].end > pair[1].start {
            return fail("overlapping standard GLP tensor payloads");
        }
    }
    Ok(Wire {
        metadata: values,
        tensors,
    })
}
