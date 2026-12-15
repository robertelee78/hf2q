//! C3 is a dependent GGUF, never a standalone model. Authenticated C2 owns
//! every unlisted tensor and both companions. In particular we never expand
//! already-4-bit experts into larger K quants, or perturb either W13 gate.
use super::{VerifiedSet, VisitPlan, REVISION};
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::core::bounded_file::StableRegularFile;
use crate::quantize::ggml_quants::GgmlType as Wire;
use anyhow::{ensure, Context, Result};
use mlx_native::{gguf::GgufHeaderLimits, GgmlType, GgufFile};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{Cursor, Seek, Write};
use std::path::Path;

mod calibration;
mod convert;
pub(crate) use calibration::{Calibration, CORPUS};
pub(super) use convert::convert;
#[cfg(test)]
pub(crate) use convert::stream_source;

pub(crate) const DENSE: [&str; 4] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
];
pub(crate) const DOWN: &str = "ffn_down_exps.weight";
pub(crate) const EXPERTS: usize = 128;
pub(crate) const MID: usize = 1152;
pub(crate) const ARITHMETIC: &str = "experimental C3 GGML F32 mv/mv_id on C2 activations; BF16 producer boundaries; no H activation claim";
const ARCH: &str = "inkling2_loop_c3_overlay";
const POLICY: &str = "hf2q.inkling2.c3.v1";
const KEY: &str = "hf2q.inkling2.c3";
const MIX: &str = "physical Q/K/V/O plus MX W2; M promotes V and global O to Q6_K; W2 right zero extension to whole blocks; other C2 bytes unchanged";

pub(crate) fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[derive(Clone, Copy)]
pub(crate) enum Profile {
    Q8,
    Q6,
    Q5M,
    Q4M,
}
impl Profile {
    pub(crate) fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "q8_0" => Ok(Self::Q8),
            "q6_k" => Ok(Self::Q6),
            "q5_k_m" => Ok(Self::Q5M),
            "q4_k_m" => Ok(Self::Q4M),
            _ => anyhow::bail!(
                "unknown Inkling C3 profile {name}; expected q8_0, q6_k, q5_k_m or q4_k_m"
            ),
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Q8 => "Q8_0",
            Self::Q6 => "Q6_K",
            Self::Q5M => "Q5_K_M",
            Self::Q4M => "Q4_K_M",
        }
    }
    pub(crate) fn plan(self) -> impl Iterator<Item = Matrix> {
        (0..24).flat_map(move |physical| {
            let n = if physical < 20 { 4 } else { 5 };
            (0..n).map(move |site| {
                let promote = site == 2 || (site == 3 && (physical + 1) % 6 == 0);
                let wire = match self {
                    Self::Q8 => Wire::Q8_0,
                    Self::Q6 => Wire::Q6_K,
                    Self::Q5M | Self::Q4M if promote => Wire::Q6_K,
                    Self::Q5M => Wire::Q5_K,
                    Self::Q4M => Wire::Q4_K,
                };
                Matrix {
                    physical,
                    site,
                    wire,
                }
            })
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Matrix {
    pub physical: usize,
    site: usize,
    pub wire: Wire,
}
impl Matrix {
    pub(crate) fn suffix(self) -> &'static str {
        if self.experts() == 1 {
            DENSE[self.site]
        } else {
            DOWN
        }
    }
    pub(crate) fn name(self) -> String {
        format!("blk.{}.{}", self.physical, self.suffix())
    }
    pub(crate) fn experts(self) -> usize {
        if self.site == 4 {
            EXPERTS
        } else {
            1
        }
    }
    pub(crate) fn rows(self) -> usize {
        [3072, 1024, 1024, 2304, 2304][self.site]
    }
    pub(crate) fn width(self) -> usize {
        [2304, 2304, 2304, 3072, MID][self.site]
    }
    pub(crate) fn stride(self) -> usize {
        self.width().next_multiple_of(self.wire.block_size())
    }
    pub(crate) fn bytes(self) -> usize {
        self.experts() * self.rows() * self.wire.row_size(self.stride())
    }
    pub(crate) fn native(self) -> GgmlType {
        match self.wire {
            Wire::Q8_0 => GgmlType::Q8_0,
            Wire::Q6_K => GgmlType::Q6_K,
            Wire::Q5_K => GgmlType::Q5_K,
            Wire::Q4_K => GgmlType::Q4_K,
            _ => unreachable!("closed C3 plan"),
        }
    }
    fn shape(self, k: usize) -> Vec<usize> {
        if self.experts() == 1 {
            vec![self.rows(), k]
        } else {
            vec![EXPERTS, self.rows(), k]
        }
    }
}

fn policy() -> Value {
    json!({
        "version":POLICY, "source_revision":REVISION, "mix":MIX,
        "profiles":["Q8_0","Q6_K","Q5_K_M","Q4_K_M"],
        "calibration":calibration::WEIGHTING, "token_ids":CORPUS,
        "control":crate::inference::models::inkling2_loop::experts::CONTROL,
        "arithmetic":ARITHMETIC,
        "gates_sha256":digest(include_bytes!("../../../../scripts/fixtures/adr070-gates.json")),
    })
}

struct Binding {
    profile: Profile,
    metadata: String,
}
impl Binding {
    fn new(profile: Profile, source: &str, imatrix: &str) -> Result<Self> {
        ensure!(
            imatrix.len() == 64
                && imatrix
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "expected frozen lowercase Inkling imatrix SHA-256"
        );
        let metadata = json!({"profile":profile.name(), "c2":source, "imatrix_sha256":imatrix,
                              "policy":policy()})
        .to_string();
        Ok(Self { profile, metadata })
    }
    fn header<W: Write + Seek>(&self, w: &mut GgufWriter<W>) -> Result<()> {
        w.write_header(self.profile.plan().count() as u64, 2)?;
        w.write_metadata_kv("general.architecture", &MetaValue::String(ARCH.into()))?;
        w.write_metadata_kv(KEY, &MetaValue::String(self.metadata.clone()))?;
        for m in self.profile.plan() {
            let dims: Vec<_> = m
                .shape(m.stride())
                .into_iter()
                .rev()
                .map(|n| n as u64)
                .collect();
            w.reserve_tensor_info(&m.name(), &dims, m.wire)?;
        }
        w.pad_to_alignment()?;
        Ok(())
    }
    fn bytes(&self) -> Result<u64> {
        let mut w = GgufWriter::new(Cursor::new(Vec::new()));
        self.header(&mut w)?;
        Ok(w.into_inner().position() + self.profile.plan().map(|m| m.bytes() as u64).sum::<u64>())
    }
    fn check(&self, file: &GgufFile) -> Result<()> {
        ensure!(
            file.metadata_string("general.architecture") == Some(ARCH)
                && file.metadata_string(KEY) == Some(self.metadata.as_str())
                && file.tensor_count() == self.profile.plan().count(),
            "C3 source, calibration, profile or catalog mismatch"
        );
        let mut offset = file
            .shard_info(0)
            .context("missing C3 directory")?
            .tensor_data_offset;
        for m in self.profile.plan() {
            let src = file.tensor_source(&m.name())?;
            let info = src.tensor_info();
            let end = offset
                .checked_add(m.bytes() as u64)
                .context("C3 extent overflow")?;
            ensure!(
                info.shape == m.shape(m.stride())
                    && info.ggml_type == m.native()
                    && src.range() == (offset..end),
                "{}: wrong C3 wire, shape or extent",
                m.name()
            );
            offset = end;
        }
        ensure!(offset == self.bytes()?, "C3 extent mismatch");
        Ok(())
    }
}

pub(crate) struct Overlay {
    pub file: GgufFile,
    pub profile: Profile,
    backing: StableRegularFile,
}
impl Overlay {
    pub(crate) fn open(
        path: &Path,
        profile: Profile,
        c2: &str,
        imatrix: &str,
        sha: &str,
    ) -> Result<Self> {
        let binding = Binding::new(profile, c2, imatrix)?;
        let mut backing = StableRegularFile::open_exact(path, binding.bytes()?)?
            .context("missing or wrong-sized Inkling C3 overlay")?;
        let file = GgufFile::from_file_with_limits(
            backing.try_clone()?,
            GgufHeaderLimits {
                max_read_bytes: 1 << 20,
                max_declared_allocation_bytes: 2 << 20,
                max_metadata_entries: 2,
                max_tensors: profile.plan().count() as u64,
                max_string_bytes: 1 << 16,
                max_total_array_elements: 1,
                max_nesting_depth: 1,
            },
        )?;
        binding.check(&file)?;
        ensure!(
            backing.sha256()?.as_deref() == Some(sha),
            "C3 overlay SHA-256 mismatch"
        );
        Ok(Self {
            file,
            profile,
            backing,
        })
    }
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.backing.is_stable()?,
            "C3 overlay changed during placement"
        );
        Ok(())
    }
}
