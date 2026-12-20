//! C3 v1: target MoE data planes and a separately labeled Q8_0 PLE table.
//! Unweighted per-block codecs; no importance file or activation fallback.
use super::catalog::{Profile, Tensor};
use crate::quantize::ggml_quants::{q4_k, q6_k, q8_0, GgmlType, GgufFtype};
use anyhow::{ensure, Result};
use half::{bf16, f16};

impl Profile {
    pub(super) fn requested(family: &str, quant: &str) -> Result<Self> {
        match (family, quant) {
            ("qwen4exp", "bf16") => Ok(Self::B1),
            ("qwen4exp-b2", "bf16") => Ok(Self::B2),
            ("qwen4exp", "q8_0" | "Q8_0") => Ok(Self::Q8),
            ("qwen4exp", "q4_k_m" | "Q4_K_M") => Ok(Self::Q4),
            ("qwen4exp", _) => {
                anyhow::bail!("experimental Qwen4 requires --quant bf16, q8_0 or q4_k_m")
            }
            ("qwen4exp-b2", _) => anyhow::bail!("Qwen4 B2 requires --quant bf16"),
            _ => anyhow::bail!("unknown experimental family {family}"),
        }
    }

    pub(super) fn file_type(self) -> GgufFtype {
        match self {
            Self::B1 | Self::B2 => GgufFtype::BF16,
            Self::Q8 => GgufFtype::MostlyQ8_0,
            Self::Q4 => GgufFtype::MostlyQ4_K_M,
        }
    }

    pub(super) fn precision(self) -> &'static str {
        match self {
            Self::B1 | Self::B2 => "BF16",
            Self::Q8 => "Q8_0",
            Self::Q4 => "Q4_K_M",
        }
    }

    pub(super) fn packed(self) -> bool {
        matches!(self, Self::Q8 | Self::Q4)
    }

    /// Body policy. Routers, GR, PLE projections, attention/indexer, recurrent
    /// controls, both vocabulary matrices, block 40 and the projector stay BF16.
    /// `storage` applies the independent PLE lookup-table policy.
    pub(super) fn codec(self, tensor: &Tensor) -> GgmlType {
        let Some((index, role)) = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|s| s.split_once('.'))
        else {
            return GgmlType::BF16;
        };
        if !self.packed() || !index.parse::<usize>().is_ok_and(|i| i < self.layers()) {
            return GgmlType::BF16;
        }
        match role {
            "ffn_gate_up_exps.weight" | "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" => {
                self.file_type().primary_type()
            }
            "ffn_down_exps.weight" | "ffn_down_shexp.weight" => match self {
                Self::Q4 => GgmlType::Q6_K,
                _ => GgmlType::Q8_0,
            },
            _ => GgmlType::BF16,
        }
    }
}

pub(super) fn native(codec: GgmlType) -> mlx_native::GgmlType {
    match codec {
        GgmlType::Q8_0 => mlx_native::GgmlType::Q8_0,
        GgmlType::Q4_K => mlx_native::GgmlType::Q4_K,
        GgmlType::Q6_K => mlx_native::GgmlType::Q6_K,
        GgmlType::BF16 => mlx_native::GgmlType::BF16,
        _ => unreachable!("not a Qwen4 codec"),
    }
}

/// Each chunk starts and ends on whole rows. The largest K is 2048 and
/// each expert is an integral number of chunks. Widen exactly once, never
/// through F16. Scratch is reused between chunks, not sized to the tensor.
pub(super) fn encode(
    codec: GgmlType,
    k: usize,
    src: &[u8],
    wide: &mut Vec<f32>,
) -> Result<Vec<u8>> {
    ensure!(
        k > 0 && k % codec.block_size() == 0 && src.len() % (2 * k) == 0,
        "partial Qwen4 quantization row"
    );
    wide.clear();
    wide.extend(
        src.chunks_exact(2)
            .map(|x| bf16::from_le_bytes([x[0], x[1]]).to_f32()),
    );
    ensure!(wide.iter().all(|x| x.is_finite()), "nonfinite Qwen4 source");
    let bytes = match codec {
        GgmlType::Q8_0 => q8_0::quantize(wide, k, None)?,
        GgmlType::Q4_K => q4_k::quantize(wide, k, None),
        GgmlType::Q6_K => q6_k::quantize(wide, k, None),
        _ => anyhow::bail!("not a packed Qwen4 codec"),
    };
    let finite = |b: &[u8]| f16::from_le_bytes([b[0], b[1]]).is_finite();
    ensure!(
        bytes.len() == codec.row_size(k) * (wide.len() / k)
            && bytes
                .chunks_exact(codec.type_size())
                .all(|block| match codec {
                    GgmlType::Q4_K => finite(block) && finite(&block[2..]),
                    GgmlType::Q6_K => finite(&block[block.len() - 2..]),
                    _ => true, // q8_0 rejects nonfinite scales at the encoder.
                }),
        "invalid Qwen4 encoded extent or scale"
    );
    Ok(bytes)
}

#[cfg(test)]
mod tests;

// Generation-independent pins: SHA256 over sorted GGUF name || NUL ||
// lowercase stored tensor SHA256. A split seal is a separate identity, not
// evidence that an arbitrary re-sealed payload came from the locked source.
const MTP: &str = "1edd05ff503fd332d18876914644c6502ca09598944c306fca253e3c6c993a35";
type Pins = (&'static str, &'static str, Option<&'static str>);
const APPROVED: &[(Profile, Pins)] = &[
    (
        Profile::B1,
        (
            "b425792a59af0a5604f120c8740a26ab30e98d565c055099e1d3c2c3b876a937",
            MTP,
            None,
        ),
    ),
    (
        Profile::B2,
        (
            "1f46319fdd12bd649243836a93975f977550d3193ca5c95bca938a86724712fc",
            "131e72eb5427d21bacab04e5d030e3d6d128589d9874287587a39da2538a51be",
            None,
        ),
    ),
];

impl Profile {
    pub(crate) fn pins(self) -> Result<Pins> {
        APPROVED
            .iter()
            .find_map(|&(p, pins)| (self == p).then_some(pins))
            .ok_or_else(|| anyhow::anyhow!("unreviewed Qwen4 payload: {}", self.name()))
    }

    pub(super) fn storage(self, tensor: &Tensor) -> GgmlType {
        if self.packed() && tensor.name == super::layout::TABLE {
            GgmlType::Q8_0
        } else {
            self.codec(tensor)
        }
    }
}

impl super::VerifiedSet {
    pub(crate) fn payloads(&self) -> Result<([u8; 32], [u8; 32])> {
        use sha2::{Digest, Sha256};
        let prefix = format!("blk.{}.", self.profile.layers());
        let mut names = self.text().tensor_names();
        names.sort_unstable();
        let mut target = Sha256::new();
        let mut draft = Sha256::new();
        for name in names {
            let hash = if name.starts_with(&prefix) {
                &mut draft
            } else {
                &mut target
            };
            hash.update(name);
            hash.update([0]);
            hash.update(
                self.tensor_sha256(name)
                    .ok_or_else(|| anyhow::anyhow!("missing {name}"))?,
            );
        }
        Ok((target.finalize().into(), draft.finalize().into()))
    }

    pub(crate) fn projector_digest(&self) -> Result<Option<String>> {
        use sha2::{Digest, Sha256};
        let Some(file) = self.projector() else {
            return Ok(None);
        };
        let mut names = file.tensor_names();
        names.sort_unstable();
        let mut hash = Sha256::new();
        for name in names {
            hash.update(name);
            hash.update([0]);
            hash.update(
                self.tensor_sha256(name)
                    .ok_or_else(|| anyhow::anyhow!("missing {name}"))?,
            );
        }
        Ok(Some(hex::encode(hash.finalize())))
    }

    pub(super) fn verify_quantized_payload(&self) -> Result<()> {
        let (target, draft) = self.payloads()?;
        let pins = self.profile.pins()?;
        ensure!(
            hex::encode(target) == pins.0 && hex::encode(draft) == pins.1,
            "Qwen4 quantized target or native MTP payload mismatch"
        );
        if let Some(projector) = self.projector_digest()? {
            ensure!(
                pins.2 == Some(projector.as_str()),
                "Qwen4 quantized pair projector mismatch"
            );
        }
        Ok(())
    }
}
