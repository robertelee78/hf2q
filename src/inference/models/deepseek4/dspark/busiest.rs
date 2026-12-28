//! A drafter without the experts it rarely picks, for a Mac that cannot hold
//! all of them. The target checks every guess, so its answers stay the same.

use mlx_native::gguf::GgufFile;
use mlx_native::{DType, MlxBuffer, MlxDevice, MlxError};
use sha2::{Digest, Sha256};

/// SHA-256 of the three selection biases of the DSpark drafter of
/// DeepSeek-V4.1-Flash-1214. They are F32 in every GGUF of it.
const FLASH_1214: &str = "80422bc3d307b4a25bdafcc84ac7fb01cb55a09810e8b0f37bb12e0edb5c48ca";

/// Its experts with 84 % of all picks in coding sessions and in chats in five
/// languages. In other sessions and chats a drafter with only these wrote 90 to
/// 98 % as fast as the complete one.
const KEPT: [&[u8]; 3] = [
    &[
        3, 5, 8, 14, 17, 19, 27, 33, 34, 36, 41, 43, 47, 54, 63, 65, 67, 68, 70, 71, 72, 73, 85, 86,
        92, 93, 95, 97, 101, 110, 117, 120, 121, 126,
    ],
    &[
        1, 3, 5, 6, 10, 11, 24, 25, 26, 29, 52, 53, 56, 58, 61, 62, 63, 66, 70, 74, 78, 80, 82, 98,
        107, 109, 111, 113, 114, 115, 118, 121, 122, 123, 126,
    ],
    &[
        6, 9, 11, 12, 17, 19, 20, 27, 38, 58, 78, 79, 81, 82, 83, 85, 93, 94, 97, 98, 101, 102, 103,
        116, 118, 122, 127,
    ],
];

/// Lower than any score, so that no missing expert is ever picked.
const NEVER: f32 = -1e6;

fn split(name: &str) -> Option<(&'static [u8], &str)> {
    let (layer, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    Some((KEPT.get(layer.parse::<usize>().ok()?)?, suffix))
}

fn is_bank(suffix: &str) -> bool {
    suffix.ends_with("_exps.weight")
}

/// Bytes on the GPU, or `None` for a drafter whose picks nobody has counted.
pub(crate) fn resident_bytes(gguf: &GgufFile) -> Option<u64> {
    let mut hash = Sha256::new();
    for layer in 0..KEPT.len() {
        let source = gguf.tensor_source(&format!("blk.{layer}.exp_probs_b.bias")).ok()?;
        let range = source.range();
        let mut bytes = vec![0; usize::try_from(range.end - range.start).ok()?];
        source.read_exact_at(range.start, &mut bytes).ok()?;
        hash.update(&bytes);
    }
    if hex::encode(hash.finalize()) != FLASH_1214 {
        return None;
    }
    gguf.tensor_names().into_iter().try_fold(0u64, |total, name| {
        let info = gguf.tensor_info(name)?;
        let bytes = match split(name) {
            Some((kept, suffix)) if is_bank(suffix) => info.byte_len / info.shape[0] * kept.len(),
            // Restored projections are held unquantized.
            _ if info.ggml_type == mlx_native::GgmlType::Q8_0 => {
                info.shape.iter().product::<usize>() * 2
            }
            _ => info.byte_len,
        };
        total.checked_add(u64::try_from(bytes).ok()?)
    })
}

/// One tensor, copied out of the file. The kept experts come first.
pub(super) fn load(
    gguf: &GgufFile,
    name: &str,
    device: &MlxDevice,
) -> mlx_native::Result<MlxBuffer> {
    let Some((kept, suffix)) = split(name) else {
        return gguf.load_tensor(name, device);
    };
    if is_bank(suffix) {
        let source = gguf.tensor_source(name)?;
        let info = source.tensor_info();
        let stride = info.byte_len / info.shape[0];
        let shape = vec![kept.len(), info.shape[1], info.shape[2]];
        let mut bank = device.alloc_buffer(stride * kept.len(), DType::U8, shape)?;
        for (out, &expert) in bank.as_mut_slice::<u8>()?.chunks_exact_mut(stride).zip(kept) {
            source
                .read_exact_at(source.range().start + (usize::from(expert) * stride) as u64, out)
                .map_err(|error| MlxError::GgufParseError(format!("read {name}: {error}")))?;
        }
        return Ok(bank);
    }
    let mut tensor = gguf.load_tensor(name, device)?;
    if matches!(suffix, "exp_probs_b.bias" | "ffn_gate_inp.weight") {
        let experts = tensor.shape()[0];
        let width = tensor.element_count() / experts;
        let old = tensor.as_slice::<f32>()?.to_vec();
        let rest = (0..experts).filter(|&expert| !kept.iter().any(|&k| usize::from(k) == expert));
        let order = kept.iter().map(|&k| usize::from(k)).chain(rest);
        let rows = tensor.as_mut_slice::<f32>()?.chunks_exact_mut(width);
        for (row, (out, expert)) in rows.zip(order).enumerate() {
            out.copy_from_slice(&old[expert * width..][..width]);
            if width == 1 && row >= kept.len() {
                out[0] = NEVER;
            }
        }
    }
    Ok(tensor)
}
