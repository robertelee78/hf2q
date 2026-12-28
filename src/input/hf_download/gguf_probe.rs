//! Allocation-bounded GGUF header parser for hosted preflight.
//!
//! The general runtime parser intentionally accepts large local GGUF
//! metadata. A network preflight has a stricter trust boundary: every count,
//! string, array, descriptor, and tensor range must fit the authenticated
//! prefix and a small explicit resource budget before payload transfer.

pub(super) mod split;

pub(super) const INCOMPLETE: &str = "authenticated GGUF prefix is incomplete";
const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const MAX_METADATA: u64 = 4096;
const MAX_TENSORS: u64 = 100_000;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_ELEMENTS: u64 = 2_000_000;
const MAX_TOTAL_ARRAY_ELEMENTS: u64 = 4_000_000;
const MAX_ALIGNMENT: u64 = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ProbedGgufHeader {
    pub(super) architecture: String,
    pub(super) requires_projector: bool,
    /// A display label; absent or unknown values do not block a file.
    pub(super) file_type: Option<u32>,
    pub(super) tensor_count: u64,
    pub(super) tensor_data_offset: u64,
}

pub(super) fn parse_bounded_header(
    bytes: &[u8],
    logical_bytes: u64,
) -> Result<ProbedGgufHeader, String> {
    let mut reader = Reader::new(bytes);
    if reader.take(4)? != GGUF_MAGIC {
        return Err("bad GGUF magic".into());
    }
    if reader.u32()? != GGUF_VERSION {
        return Err("hosted preflight supports only GGUF v3".into());
    }
    let tensor_count = reader.u64()?;
    let metadata_count = reader.u64()?;
    if tensor_count == 0 || tensor_count > MAX_TENSORS {
        return Err(format!(
            "tensor count {tensor_count} is outside 1..={MAX_TENSORS}"
        ));
    }
    if metadata_count == 0 || metadata_count > MAX_METADATA {
        return Err(format!(
            "metadata count {metadata_count} is outside 1..={MAX_METADATA}"
        ));
    }
    let minimum_tensor_directory = tensor_count
        .checked_mul(24)
        .ok_or("tensor directory size overflow")?;
    if minimum_tensor_directory > logical_bytes {
        return Err("tensor directory cannot fit authenticated object".into());
    }

    let mut architecture = None;
    let mut file_type = None;
    let mut alignment = 32_u64;
    let mut total_array_elements = 0_u64;
    let mut projector_profile = None;
    let mut vision_token_markers = None;
    for _ in 0..metadata_count {
        let key = reader.string()?;
        let value_type = reader.u32()?;
        match key {
            b"general.architecture" => {
                if architecture.is_some() || value_type != 8 {
                    return Err("general.architecture must be one unique string".into());
                }
                let value = reader.string()?;
                if value.len() > 128 || !value.is_ascii() {
                    return Err("general.architecture is not a bounded ASCII value".into());
                }
                architecture = Some(
                    std::str::from_utf8(value)
                        .map_err(|_| "general.architecture is not UTF-8")?
                        .to_owned(),
                );
            }
            b"general.file_type" if value_type == 4 => file_type = Some(reader.u32()?),
            b"general.alignment" => {
                if value_type != 4 {
                    return Err("general.alignment must be u32".into());
                }
                alignment = reader.u32()? as u64;
            }
            b"hf2q.vision.projector_profile" => {
                if projector_profile.is_some() || value_type != 8 {
                    return Err("hf2q.vision.projector_profile must be one unique string".into());
                }
                projector_profile = Some(!reader.string()?.is_empty());
            }
            b"tokenizer.ggml.tokens" => {
                if vision_token_markers.is_some() {
                    return Err("tokenizer.ggml.tokens must be unique".into());
                }
                vision_token_markers = Some(reader.string_array_contains_all(
                    value_type,
                    &mut total_array_elements,
                    &[b"<|vision_start|>", b"<|image_pad|>", b"<|vision_end|>"],
                )?);
            }
            _ => reader.skip_value(value_type, &mut total_array_elements)?,
        }
    }
    if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_ALIGNMENT {
        return Err(format!("invalid GGUF alignment {alignment}"));
    }
    let architecture = architecture.ok_or("GGUF has no general.architecture")?;

    let mut maximum_relative_end = 0_u64;
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let dimensions = reader.u32()? as usize;
        if !(1..=8).contains(&dimensions) {
            return Err(format!(
                "tensor dimension count {dimensions} is outside 1..=8"
            ));
        }
        let mut shape = [0_u64; 8];
        for dimension in shape.iter_mut().take(dimensions) {
            *dimension = reader.u64()?;
            if *dimension == 0 {
                return Err("tensor shape contains zero".into());
            }
        }
        let ggml_type = reader.u32()?;
        let relative_offset = reader.u64()?;
        let tensor_bytes = tensor_bytes(&shape[..dimensions], ggml_type)
            .map_err(|error| format!("tensor {}: {error}", String::from_utf8_lossy(name)))?;
        let relative_end = relative_offset
            .checked_add(tensor_bytes)
            .ok_or("tensor relative range overflow")?;
        maximum_relative_end = maximum_relative_end.max(relative_end);
    }
    let tensor_data_offset = align_up(reader.position() as u64, alignment)?;
    if tensor_data_offset > bytes.len() as u64 {
        return Err(format!(
            "GGUF directory ends at byte {tensor_data_offset}, beyond authenticated prefix {}",
            bytes.len()
        ));
    }
    let maximum_end = tensor_data_offset
        .checked_add(maximum_relative_end)
        .ok_or("tensor absolute range overflow")?;
    if maximum_end > logical_bytes {
        return Err(format!(
            "tensor directory ends at {maximum_end}, beyond authenticated object {logical_bytes}"
        ));
    }
    Ok(ProbedGgufHeader {
        requires_projector: architecture == "gemma4"
            || architecture.contains("qwen3vl")
            || projector_profile.unwrap_or(false)
            || vision_token_markers.unwrap_or(false),
        architecture,
        file_type,
        tensor_count,
        tensor_data_offset,
    })
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn position(&self) -> usize {
        self.position
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], String> {
        let end = self
            .position
            .checked_add(length)
            .ok_or("GGUF prefix cursor overflow")?;
        let value = self
            .bytes
            .get(self.position..end)
            .ok_or(INCOMPLETE)?;
        self.position = end;
        Ok(value)
    }

    fn skip(&mut self, length: u64) -> Result<(), String> {
        let length = usize::try_from(length).map_err(|_| "GGUF skip exceeds usize")?;
        self.take(length).map(|_| ())
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("exact read"),
        ))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("exact read"),
        ))
    }

    fn string(&mut self) -> Result<&'a [u8], String> {
        let length = self.u64()?;
        if length > MAX_STRING_BYTES {
            return Err(format!(
                "GGUF string length {length} exceeds {MAX_STRING_BYTES} byte hosted cap"
            ));
        }
        let length = usize::try_from(length).map_err(|_| "GGUF string exceeds usize")?;
        self.take(length)
    }

    fn skip_value(
        &mut self,
        value_type: u32,
        total_array_elements: &mut u64,
    ) -> Result<(), String> {
        match value_type {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4 | 5 | 6 => self.skip(4),
            8 => self.string().map(|_| ()),
            9 => {
                let element_type = self.u32()?;
                if element_type == 9 {
                    return Err("nested GGUF metadata arrays are unsupported".into());
                }
                let count = self.u64()?;
                if count > MAX_ARRAY_ELEMENTS {
                    return Err(format!(
                        "GGUF metadata array count {count} exceeds {MAX_ARRAY_ELEMENTS} hosted cap"
                    ));
                }
                *total_array_elements = total_array_elements
                    .checked_add(count)
                    .ok_or("GGUF aggregate array count overflow")?;
                if *total_array_elements > MAX_TOTAL_ARRAY_ELEMENTS {
                    return Err(format!(
                        "GGUF aggregate array elements exceed {MAX_TOTAL_ARRAY_ELEMENTS} hosted cap"
                    ));
                }
                match element_type {
                    0 | 1 | 7 => self.skip(count),
                    2 | 3 => self.skip(count.checked_mul(2).ok_or("array size overflow")?),
                    4 | 5 | 6 => self.skip(count.checked_mul(4).ok_or("array size overflow")?),
                    10 | 11 | 12 => self.skip(count.checked_mul(8).ok_or("array size overflow")?),
                    8 => {
                        for _ in 0..count {
                            self.string()?;
                        }
                        Ok(())
                    }
                    other => Err(format!("unsupported GGUF array element type {other}")),
                }
            }
            10 | 11 | 12 => self.skip(8),
            other => Err(format!("unsupported GGUF metadata value type {other}")),
        }
    }

    fn string_array_contains_all(
        &mut self,
        value_type: u32,
        total_array_elements: &mut u64,
        needles: &[&[u8]],
    ) -> Result<bool, String> {
        if value_type != 9 || self.u32()? != 8 {
            return Err("tokenizer.ggml.tokens must be an array of strings".into());
        }
        let count = self.u64()?;
        if count > MAX_ARRAY_ELEMENTS {
            return Err(format!(
                "GGUF metadata array count {count} exceeds {MAX_ARRAY_ELEMENTS} hosted cap"
            ));
        }
        *total_array_elements = total_array_elements
            .checked_add(count)
            .ok_or("GGUF aggregate array count overflow")?;
        if *total_array_elements > MAX_TOTAL_ARRAY_ELEMENTS {
            return Err(format!(
                "GGUF aggregate array elements exceed {MAX_TOTAL_ARRAY_ELEMENTS} hosted cap"
            ));
        }
        let mut found = vec![false; needles.len()];
        for _ in 0..count {
            let value = self.string()?;
            for (index, needle) in needles.iter().enumerate() {
                found[index] |= value == *needle;
            }
        }
        Ok(found.into_iter().all(|present| present))
    }
}

fn align_up(value: u64, alignment: u64) -> Result<u64, String> {
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or("GGUF alignment overflow".into())
}

/// GGUF stores dimensions innermost-first. Block-quantized payloads cannot
/// span rows, so the first wire dimension is divided by the block width.
fn tensor_bytes(shape: &[u64], ggml_type: u32) -> Result<u64, String> {
    // Types that hf2q reads but does not write. Type 43 has two layouts; the
    // runtime reader tells them apart, and the smaller one bounds both here.
    match ggml_type {
        40 => return blocks_bytes(shape, 64, 36),
        41 => return blocks_bytes(shape, 128, 18),
        42 => return blocks_bytes(shape, 64, 18),
        43 => return blocks_bytes(shape, 1, 1),
        _ => {}
    }
    let storage = crate::quantize::ggml_quants::GgmlType::try_from(ggml_type)
        .map_err(|_| format!("unsupported GGML tensor type {ggml_type}"))?;
    storage_bytes(shape, storage)
}

fn storage_bytes(
    shape: &[u64],
    storage: crate::quantize::ggml_quants::GgmlType,
) -> Result<u64, String> {
    blocks_bytes(shape, storage.block_size() as u64, storage.type_size() as u64)
}

fn blocks_bytes(shape: &[u64], block_values: u64, block_bytes: u64) -> Result<u64, String> {
    let inner = shape[0];
    if inner % block_values != 0 {
        return Err(format!(
            "innermost dimension {inner} is not divisible by GGML block {block_values}"
        ));
    }
    let outer = shape[1..]
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .ok_or("tensor outer shape overflow")?;
    outer
        .checked_mul(inner / block_values)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or("tensor byte length overflow".into())
}
