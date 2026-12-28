//! ADR-005 Phase 3 (lines 901-918): static hardware → quant selection table.
//!
//! Provisional thresholds; refined by measurement before Phase 4 ships. The
//! table lives here in code (per ADR-005:913) and is unit-tested against
//! synthetic [`GpuInfo`] fixtures so boundary cases are deterministic.
//!
//! Decision table (ADR-005:905-911):
//!
//! | Available GPU/unified memory | Quant type |
//! |------------------------------|------------|
//! | ≥ 64 GiB                     | Q8_0       |
//! | 32 – 64 GiB                  | Q6_K       |
//! | 16 – 32 GiB                  | Q4_K_M     |
//! | 8 – 16 GiB                   | Q3_K_M     |
//! | < 8 GiB                      | refuse     |
//!
//! Production callers populate [`GpuInfo`] from
//! [`crate::core::hardware::HardwareProfiler::detect`]
//! (`src/intelligence/hardware.rs:185`), whose `total_memory_bytes`/
//! `available_memory_bytes` fields are bytes-typed exactly as this module
//! expects. Tests construct [`GpuInfo`] directly via [`GpuInfo::from_gib`].
//!
//! Per W50's iter-117 audit (commit 84a6ce3): zero dependencies on other
//! Phase 3 iters — purely a static lookup table + struct + thin
//! `HardwareProfile` adapter.

use std::path::Path;

use anyhow::{anyhow, Context, Result};

/// Canonical GGML quant-type names referenced by the Phase 3 selection
/// table. Matches the string conventions already used throughout hf2q
/// (`src/quantize/apex.rs` `KQuantSpec.name`, `src/backends/gguf.rs`
/// `quant_name_to_ggml_type`, `QuantInfo.ggml_type`).
///
/// Defined locally in this module (rather than reusing
/// [`crate::cli::QuantMethod`]) because `QuantMethod` is the broader
/// conversion-time policy surface. This type is the smaller runtime pool and
/// cache identity set, including identities read from an existing GGUF header.
///
/// Variant names intentionally match the GGML wire identifiers
/// (`Q4_K_M`, etc.) rather than upper-camel-case Rust convention; this
/// keeps `as_str()` a bit-identical pass-through and avoids a renaming
/// translation layer at every serialization boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum QuantType {
    /// 2-bit K-quant. Used by explicit-path runtimes such as DeepSeek;
    /// never selected by the generic hardware table.
    Q2_K,
    /// 8-bit per weight, K-block-free legacy quant. Best fidelity in the table.
    Q8_0,
    /// 6.5 bpw K-quant.
    Q6_K,
    /// 5.5 bpw K-quant, "M" mix profile.
    Q5_K_M,
    /// 4.5 bpw K-quant, "M" mix profile (default for medium-VRAM machines).
    Q4_K_M,
    /// 3.5 bpw K-quant, "M" mix profile (lowest supported in the static table).
    Q3_K_M,
    /// 2.06 bpw grid codebook (`general.file_type` 19). Pool identity for
    /// externally produced DeepSeek-V4 files such as ds4's 0731 GGUF
    /// (ADR-063 Q4-DS4-RACE L1). hf2q never converts to it and the
    /// hardware table never selects it.
    IQ2_XXS,
    /// Mixed MXFP4 experts. The verifier checks the exact profile separately.
    MXFP4_MOE,
    /// Any other or missing label. A label never decides whether a file runs;
    /// the family loader reads the storage type of every tensor.
    OTHER,
}

impl QuantType {
    /// Complete runtime pool/cache identity set. Exhaustive operations use
    /// this catalog so a new quant type cannot leave stale cache namespaces.
    pub const ALL: [Self; 9] = [
        Self::Q2_K,
        Self::Q8_0,
        Self::Q6_K,
        Self::Q5_K_M,
        Self::Q4_K_M,
        Self::Q3_K_M,
        Self::IQ2_XXS,
        Self::MXFP4_MOE,
        Self::OTHER,
    ];

    /// Canonical GGML name (matches `quant_name_to_ggml_type` strings in
    /// `src/backends/gguf.rs:1038-1057`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q2_K => "Q2_K",
            Self::Q8_0 => "Q8_0",
            Self::Q6_K => "Q6_K",
            Self::Q5_K_M => "Q5_K_M",
            Self::Q4_K_M => "Q4_K_M",
            Self::Q3_K_M => "Q3_K_M",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::MXFP4_MOE => "MXFP4_MOE",
            Self::OTHER => "OTHER",
        }
    }

    /// Parse the canonical GGML name back into a `QuantType`.  Case-
    /// insensitive on input (e.g. `q4_k_m` is accepted) so `hf2q
    /// cache clear --quant q4_k_m` matches what an operator types
    /// from muscle memory.  Returns `Err` with a message naming all
    /// supported variants when the input is unrecognized.
    ///
    /// Pair-wise inverse of [`Self::as_str`]:
    ///   `QuantType::from_canonical_str(qt.as_str()).unwrap() == qt`
    /// for every variant.
    pub fn from_canonical_str(name: &str) -> std::result::Result<Self, String> {
        match name.to_ascii_uppercase().as_str() {
            "Q2_K" => Ok(Self::Q2_K),
            "Q8_0" => Ok(Self::Q8_0),
            "Q6_K" => Ok(Self::Q6_K),
            "Q5_K_M" => Ok(Self::Q5_K_M),
            "Q4_K_M" => Ok(Self::Q4_K_M),
            "Q3_K_M" => Ok(Self::Q3_K_M),
            "IQ2_XXS" => Ok(Self::IQ2_XXS),
            "MXFP4_MOE" => Ok(Self::MXFP4_MOE),
            "OTHER" => Ok(Self::OTHER),
            other => Err(format!(
                "unknown quant type {other:?}: supported = Q2_K, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, IQ2_XXS, MXFP4_MOE, OTHER"
            )),
        }
    }

    /// Map an exact GGUF `general.file_type` value to its pool identity.
    pub fn from_gguf_file_type(file_type: u32) -> Option<Self> {
        use crate::quantize::ggml_quants::GgufFtype;

        match GgufFtype::try_from(file_type).ok()? {
            GgufFtype::MostlyQ2_K => Some(Self::Q2_K),
            GgufFtype::MostlyQ8_0 => Some(Self::Q8_0),
            GgufFtype::MostlyQ6_K => Some(Self::Q6_K),
            GgufFtype::MostlyQ5_K_M => Some(Self::Q5_K_M),
            GgufFtype::MostlyQ4_K_M => Some(Self::Q4_K_M),
            GgufFtype::MostlyQ3_K_M => Some(Self::Q3_K_M),
            GgufFtype::MostlyIQ2_XXS => Some(Self::IQ2_XXS),
            GgufFtype::MostlyMXFP4_MOE => Some(Self::MXFP4_MOE),
            _ => None,
        }
    }

    /// Exact GGUF `general.file_type` value represented by this identity.
    pub const fn gguf_file_type(self) -> u32 {
        use crate::quantize::ggml_quants::GgufFtype;

        match self {
            Self::Q2_K => GgufFtype::MostlyQ2_K as u32,
            Self::Q8_0 => GgufFtype::MostlyQ8_0 as u32,
            Self::Q6_K => GgufFtype::MostlyQ6_K as u32,
            Self::Q5_K_M => GgufFtype::MostlyQ5_K_M as u32,
            Self::Q4_K_M => GgufFtype::MostlyQ4_K_M as u32,
            Self::Q3_K_M => GgufFtype::MostlyQ3_K_M as u32,
            Self::IQ2_XXS => GgufFtype::MostlyIQ2_XXS as u32,
            Self::MXFP4_MOE => GgufFtype::MostlyMXFP4_MOE as u32,
            // The specification's own "not a known single type" value.
            Self::OTHER => 1024,
        }
    }
}

impl std::fmt::Display for QuantType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Read the exact pool identity from a GGUF header.
///
/// Unknown and missing labels share one bucket. Artifact identity comes from
/// the file itself, so the bucket never merges two different models.
pub fn quant_type_from_gguf_path(path: &Path) -> Result<QuantType> {
    let gguf = crate::inference::gguf_storage::open(path)
        .with_context(|| format!("open GGUF header for pool identity: {}", path.display()))?;
    quant_type_from_gguf(&gguf)
}

pub(crate) fn quant_type_from_gguf_file(
    file: std::fs::File,
    display_path: &Path,
) -> Result<QuantType> {
    let gguf = mlx_native::gguf::GgufFile::from_file(file).with_context(|| {
        format!(
            "open retained GGUF header for pool identity: {}",
            display_path.display()
        )
    })?;
    quant_type_from_gguf(&gguf)
}

/// The pool identity of any file; a label hf2q has no name for is `OTHER`.
pub(crate) fn quant_type_from_gguf(gguf: &mlx_native::gguf::GgufFile) -> Result<QuantType> {
    if gguf.metadata_string("general.architecture") == Some(crate::arch::entries::inkling2_loop::ENTRY.arch) {
        anyhow::bail!(crate::arch::entries::inkling2_loop::refusal("serving"));
    }
    Ok(gguf
        .metadata_u32("general.file_type")
        .and_then(QuantType::from_gguf_file_type)
        .unwrap_or(QuantType::OTHER))
}

/// GPU / unified-memory descriptor for the Phase 3 selection rule.
///
/// Construction:
/// - **Production**: [`GpuInfo::from_hardware_profile`] adapts
///   [`crate::core::hardware::HardwareProfile`] (Apple Silicon
///   unified memory is reported via `sysinfo::System::total_memory`,
///   `src/intelligence/hardware.rs:191`).
/// - **Tests**: [`GpuInfo::from_gib`] for deterministic boundary fixtures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuInfo {
    /// Total available GPU / unified memory, in bytes. On Apple Silicon
    /// (the primary target per ADR-006) this is the unified-memory pool
    /// shared between CPU and Metal GPU.
    pub memory_bytes: u64,
}

impl GpuInfo {
    /// Construct a fixture from a whole-GiB amount. Used by tests; production
    /// callers should use [`Self::from_hardware_profile`].
    pub fn from_gib(gib: u64) -> Self {
        Self {
            memory_bytes: gib.saturating_mul(1u64 << 30),
        }
    }

    /// Construct from raw bytes. Used by [`Self::from_hardware_profile`] and
    /// any caller that already has a byte count in hand.
    pub fn from_bytes(memory_bytes: u64) -> Self {
        Self { memory_bytes }
    }

    /// Adapter from the hf2q-wide hardware profile. Uses
    /// `available_memory_bytes` rather than `total_memory_bytes` because the
    /// selection rule's intent (per ADR-005:905) is "memory available to host
    /// the model right now," not the machine's nameplate RAM. On a busy host
    /// these can differ by tens of GiB.
    pub fn from_hardware_profile(profile: &crate::core::hardware::HardwareProfile) -> Self {
        Self::from_bytes(profile.available_memory_bytes)
    }

    /// Memory expressed as GiB (1024^3 bytes). `f64` for display only —
    /// the selection rule operates on the integer floor (see
    /// [`select_quant`]) to make boundaries crisp and reproducible.
    pub fn memory_gib_f64(&self) -> f64 {
        self.memory_bytes as f64 / (1u64 << 30) as f64
    }

    /// Integer-floor GiB, the value the selection rule keys off of.
    pub fn memory_gib_floor(&self) -> u64 {
        self.memory_bytes / (1u64 << 30)
    }
}

/// ADR-005 Phase 3 static thresholds, ordered high → low. The first row
/// whose threshold is `≤ available_gib_floor` wins.
///
/// Provisional per ADR-005:903 ("refined by measurement before Phase 4
/// ships"). The *rule shape* — static table, VRAM-indexed, documented —
/// is committed; the numbers are tunable.
const THRESHOLDS_GIB: &[(u64, QuantType)] = &[
    (64, QuantType::Q8_0),
    (32, QuantType::Q6_K),
    (16, QuantType::Q4_K_M),
    (8, QuantType::Q3_K_M),
];

/// Minimum supported configuration. Below this, [`select_quant`] returns
/// `Err` rather than silently picking a lower-fidelity quant. ADR-005:911
/// explicitly mandates the refusal behavior.
pub const MIN_SUPPORTED_GIB: u64 = 8;

/// Select the appropriate quant type for the given hardware.
///
/// Returns `Err` with a clear message naming the minimum supported config
/// when memory is below 8 GiB (ADR-005:911).
///
/// The comparison is on integer-floor GiB so that, e.g., 7.99 GiB is
/// "below 8" (refused) and 8.00 GiB is "exactly 8" (accepted). This makes
/// fixture testing deterministic — see this module's `tests` submodule.
pub fn select_quant(info: &GpuInfo) -> Result<QuantType> {
    let gib_floor = info.memory_gib_floor();
    if gib_floor < MIN_SUPPORTED_GIB {
        return Err(anyhow!(
            "hf2q requires at least {min} GiB of GPU/unified memory; \
             detected {detected} GiB ({bytes} bytes). \
             Minimum supported configuration: {min} GiB → Q3_K_M.",
            min = MIN_SUPPORTED_GIB,
            detected = gib_floor,
            bytes = info.memory_bytes,
        ));
    }
    for &(threshold, quant) in THRESHOLDS_GIB {
        if gib_floor >= threshold {
            return Ok(quant);
        }
    }
    // Unreachable: THRESHOLDS_GIB's lowest entry is 8 GiB and we've already
    // refused < 8 GiB above. If you remove the 8 GiB row, also update
    // MIN_SUPPORTED_GIB so the static contract still holds.
    unreachable!(
        "quant selection fell through table at {gib_floor} GiB — \
         THRESHOLDS_GIB lower bound and MIN_SUPPORTED_GIB are out of sync"
    )
}
