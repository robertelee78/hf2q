//! Shared single-container and member-local stored-byte checks.
use super::*;
use crate::convert::source_reader::RawSourceTensorEvidence;

pub(super) struct Destination<'a> {
    pub file: &'a File,
    pub tensor_start: u64,
    pub file_bytes: u64,
}

// Split receipts additionally reproduce the original byte planes for reversible
// microscaled layouts. Reduced Engram records retain the writer's observed
// source hashes, not a claim of source-value recovery from reduced bytes.
fn verify_payload(
    file: &File,
    start: u64,
    len: usize,
    expected: &str,
    source: Option<(&RawSourceTensorEvidence, &RawSourceTensorEvidence, bool)>,
) -> Result<()> {
    let Some((codes, scales, mxfp4)) = source else {
        if hash_region(file, start, len as u64)? != expected {
            bail!("stored payload does not reproduce captured bytes");
        }
        return Ok(());
    };
    let block_bytes = if mxfp4 { 17 } else { 33 };
    if len % block_bytes != 0 {
        bail!("microscaled stored payload is not block aligned");
    }
    let mut scratch = [0u8; 33 * 2048];
    let mut source_codes = [0u8; 32 * 2048];
    let mut source_scales = [0u8; 2048];
    let codes_per_block = if mxfp4 { 16 } else { 32 };
    let capacity = block_bytes * 2048;
    let mut stored_hash = Sha256::new();
    let mut code_hash = Sha256::new();
    let mut scale_hash = Sha256::new();
    let mut position = 0;
    while position < len {
        let count = (len - position).min(capacity);
        file.read_exact_at(
            &mut scratch[..count],
            start
                .checked_add(position as u64)
                .context("stored region overflow")?,
        )?;
        stored_hash.update(&scratch[..count]);
        for (index, block) in scratch[..count].chunks_exact(block_bytes).enumerate() {
            source_scales[index] = block[0];
            let packed = &mut source_codes[index * codes_per_block..(index + 1) * codes_per_block];
            if mxfp4 {
                // Invert the producer's adjacent-nibble -> GGML half-block
                // repack, rather than hashing GGML nibbles as source bytes.
                for j in 0..8 {
                    packed[j] = (block[1 + 2 * j] & 15) | ((block[2 + 2 * j] & 15) << 4);
                    packed[8 + j] = (block[1 + 2 * j] >> 4) | (block[2 + 2 * j] & 0xf0);
                }
            } else {
                packed.copy_from_slice(&block[1..]);
            }
        }
        let blocks = count / block_bytes;
        let codes = &source_codes[..blocks * codes_per_block];
        let scales = &source_scales[..blocks];
        if scales.contains(&255) {
            bail!("reserved/nonfinite stored E8M0 scale");
        }
        if !mxfp4 && codes.iter().any(|code| code & 0x7f == 0x7f) {
            bail!("nonfinite stored E4M3 Engram code");
        }
        code_hash.update(codes);
        scale_hash.update(scales);
        position += count;
    }
    if hex::encode(stored_hash.finalize()) != expected
        || hex::encode(code_hash.finalize()) != codes.sha256
        || hex::encode(scale_hash.finalize()) != scales.sha256
    {
        bail!("stored microscaled bytes do not reproduce observed source/output hashes");
    }
    Ok(())
}

fn chunk_start(
    destination: &Destination<'_>,
    tensor_bytes: usize,
    offset: u64,
    bytes: usize,
) -> Result<u64> {
    let absolute = destination
        .tensor_start
        .checked_add(offset)
        .context("destination offset overflow")?;
    if offset
        .checked_add(bytes as u64)
        .is_none_or(|end| end > tensor_bytes as u64)
        || absolute
            .checked_add(bytes as u64)
            .is_none_or(|end| end > destination.file_bytes)
    {
        bail!("stored chunk exceeds destination tensor/member bounds");
    }
    Ok(absolute)
}

pub(super) fn verify_raw_evidence<'a>(
    gguf: &GgufFile,
    original: &[RawMxfp4ExpertEvidence],
    tables: &[EngramTableEvidence],
    quant_selector: &str,
    verify_source_bytes: bool,
    mut destination: impl FnMut(&str) -> Result<Destination<'a>>,
) -> Result<(Vec<RawMxfp4StoredExpert>, Vec<StoredEngramTable>)> {
    if original.is_empty() && tables.is_empty() {
        bail!("original-source tensor evidence is empty");
    }
    let mut experts = Vec::with_capacity(original.len());
    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    for evidence in original {
        let info = gguf
            .tensor_info(&evidence.tensor_name)
            .context("raw MXFP4 destination tensor missing")?;
        let shape = &info.shape;
        if shape.len() != 3
            || shape.contains(&0)
            || format!("{:?}", info.ggml_type).to_ascii_lowercase() != GgmlType::MXFP4.name()
            || evidence.wire_type != GgmlType::MXFP4 as u32
            || evidence.logical_shape != shape[1..]
            || shape[2] % GgmlType::MXFP4.block_size() != 0
        {
            bail!("raw MXFP4 destination geometry/type mismatch");
        }
        let elements = shape[1]
            .checked_mul(shape[2])
            .context("raw expert size overflow")?;
        let bytes = (elements / GgmlType::MXFP4.block_size())
            .checked_mul(GgmlType::MXFP4.type_size())
            .context("raw expert payload size overflow")?;
        let next = groups.entry(&evidence.tensor_name).or_default();
        if evidence.expert_index != *next
            || *next >= shape[0]
            || evidence.element_offset
                != elements
                    .checked_mul(*next)
                    .context("expert offset overflow")?
            || evidence.output_payload_bytes != bytes
            || evidence.source_payload.byte_len != (elements / 2) as u64
            || evidence.source_scales.byte_len != (elements / 32) as u64
        {
            bail!("raw MXFP4 expert coverage/length mismatch");
        }
        let destination = destination(&evidence.tensor_name)?;
        let relative = bytes
            .checked_mul(*next)
            .context("raw payload offset overflow")? as u64;
        let absolute = chunk_start(&destination, info.byte_len, relative, bytes)?;
        verify_payload(
            destination.file,
            absolute,
            bytes,
            &evidence.output_payload_sha256,
            verify_source_bytes.then_some((
                &evidence.source_payload,
                &evidence.source_scales,
                true,
            )),
        )?;
        experts.push(RawMxfp4StoredExpert {
            original: evidence.clone(),
            tensor_shape_outermost_first: shape.clone(),
            absolute_payload_offset: absolute,
        });
        *next += 1;
    }
    for (name, count) in groups {
        let info = gguf.tensor_info(name).context("raw tensor disappeared")?;
        let elements = info
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .context("fused raw tensor size overflow")?;
        let bytes = (elements / GgmlType::MXFP4.block_size())
            .checked_mul(GgmlType::MXFP4.type_size())
            .context("fused raw tensor payload size overflow")?;
        if count != info.shape[0] || info.byte_len != bytes {
            bail!("raw MXFP4 receipt does not cover the complete fused tensor");
        }
    }
    let mut engram = Vec::with_capacity(tables.len());
    if !tables.is_empty() {
        let info = gguf
            .tensor_info("per_layer_token_embd.weight")
            .context("Engram destination tensor missing")?;
        let shape = &info.shape;
        if shape.len() != 2 || shape.contains(&0) {
            bail!("Engram destination geometry mismatch");
        }
        let encoding = gguf
            .metadata_string("deepseek41.engram.encoding")
            .context("Engram encoding marker missing")?;
        if gguf.metadata_string("hf2q.quantization.profile") != Some(quant_selector) {
            bail!("Engram profile/receipt selector mismatch");
        }
        let ty = match encoding {
            "mxfp8_e4m3_e8m0_32" => GgmlType::MXFP8,
            "q8_0" => GgmlType::Q8_0,
            "q6_k" => GgmlType::Q6_K,
            "q5_k" => GgmlType::Q5_K,
            _ => bail!("unsupported Engram encoding marker"),
        };
        if format!("{:?}", info.ggml_type).to_ascii_lowercase() != ty.name()
            || shape[1] % ty.block_size() != 0
        {
            bail!("Engram marker disagrees with stored type/geometry");
        }
        let row_bytes = (shape[1] / ty.block_size())
            .checked_mul(ty.type_size())
            .context("Engram row size overflow")?;
        let destination = destination("per_layer_token_embd.weight")?;
        let mut next_row = 0usize;
        for table in tables {
            if table.encoding != encoding
                || table.wire_type != ty as u32
                || table.logical_shape.len() != 2
                || table.logical_shape[0] == 0
                || table.logical_shape[1] != shape[1]
                || table.row_offset != next_row
            {
                bail!("Engram source row coverage/encoding mismatch");
            }
            let rows = table.logical_shape[0];
            let bytes = rows
                .checked_mul(row_bytes)
                .context("Engram payload size overflow")?;
            next_row = next_row
                .checked_add(rows)
                .context("Engram row coverage overflow")?;
            if next_row > shape[0] || table.output_payload_bytes != bytes {
                bail!("Engram output length/row coverage mismatch");
            }
            let elements = rows
                .checked_mul(shape[1])
                .context("Engram source size overflow")?;
            if let Some(scales) = &table.source_scales {
                if scales.byte_len != (elements / 32) as u64
                    || table.source_payload.byte_len != elements as u64
                {
                    bail!("Engram original codes/scales length mismatch");
                }
            } else if ty == GgmlType::MXFP8
                || ![2u64, 4].iter().any(|size| {
                    (elements as u64).checked_mul(*size) == Some(table.source_payload.byte_len)
                })
            {
                bail!("Engram source dtype/scale length mismatch");
            }
            let relative = (table.row_offset as u64)
                .checked_mul(row_bytes as u64)
                .context("Engram destination offset overflow")?;
            let absolute = chunk_start(&destination, info.byte_len, relative, bytes)?;
            let source = if verify_source_bytes && ty == GgmlType::MXFP8 {
                Some((
                    &table.source_payload,
                    table
                        .source_scales
                        .as_ref()
                        .context("MXFP8 source scales missing")?,
                    false,
                ))
            } else {
                None
            };
            verify_payload(
                destination.file,
                absolute,
                bytes,
                &table.output_payload_sha256,
                source,
            )?;
            engram.push(StoredEngramTable {
                original: table.clone(),
                absolute_payload_offset: absolute,
            });
        }
        if next_row != shape[0] || shape[0].checked_mul(row_bytes) != Some(info.byte_len) {
            bail!("Engram receipt does not cover the complete table");
        }
    }
    Ok((experts, engram))
}
