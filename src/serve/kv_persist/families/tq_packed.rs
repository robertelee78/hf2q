//! ADR-017 Phase B-tq.1 — TurboQuant-packed K/V on-disk envelope.
//!
//! Implements the `payload_kind = "tq_packed_v1"` envelope payload for
//! the Phase A.3 spiller's atomic-rename block writer (`write_envelope`
//! in `kv_persist/format.rs`).  At codec_version=1 the envelope carries
//! the EXACT bytes that ADR-007's TurboQuant codec produces — encoded
//! Lloyd-Max indices + per-block scale + Hadamard rotation flag — so
//! the on-disk shape is decoupled from the runtime TQ inference path.
//! ADR-007's codec is deterministic by construction (Lloyd-Max
//! centroids are compile-time constants and FWHT is a fixed orthogonal
//! transform), so a SHA-256 round-trip of pack→unpack→re-pack returns
//! byte-identical bytes — the deterministic-rebuild guarantee
//! (ADR-017 §B-tq §D2).
//!
//! ## Scope of this iter (B-tq.1)
//!
//! This module ships the SUBSTRATE — envelope codec + parity tests —
//! NOT a full `KvCacheSpill` family hook with engine integration.  The
//! family-hook wire-up (analogous to `gemma4_dense.rs`'s
//! `Gemma4DenseSpill`) lands in B-tq.2 once the runtime TQ path
//! stabilises (ADR-007 reopen 2026-05-05 noted Path C completion plan
//! as the destination for the GPU-side TQ correctness work).
//!
//! At v1 the envelope can be exercised end-to-end via:
//!
//! ```text
//! TqPackedV1Header { codec_version: 1, ... } + indices_bytes
//!                          ↓ pack_tq_v1_payload
//!                     payload bytes (passed to write_envelope)
//!                          ↓ unpack_tq_v1_payload
//! TqPackedV1Header + indices_bytes (byte-equal to input)
//! ```
//!
//! Round-trip parity is enforced via `tq_packed_v1_round_trip_byte_exact`.
//!
//! ## Storage format
//!
//! ```text
//! tq_packed_v1 payload bytes:
//!   [   0..  4]: u32 LE — magic = `b"TQP1"` (0x31_50_51_54)
//!   [   4..  8]: u32 LE — codec_version (must be 1 at this iter)
//!   [   8.. 12]: u32 LE — bits_per_coord (2 | 3 | 4 | 8)
//!   [  12.. 16]: u32 LE — head_dim
//!   [  16.. 20]: u32 LE — n_kv_heads
//!   [  20.. 24]: u32 LE — n_tokens covered by this block
//!   [  24.. 28]: u32 LE — flags (bit 0: hadamard rotated, bit 1: split-channel)
//!   [  28.. 32]: u32 LE — reserved (zero at v1)
//!   [  32.. 40]: f64 LE — scale (per-block multiplicative scale on dequantize)
//!   [  40.. ..]: indices (packed nibble or byte stream — bits_per_coord-dependent)
//! ```
//!
//! Bit packing for `bits_per_coord = 4`: low nibble at even position,
//! high nibble at odd position (matches `flash_attn_vec_tq.metal`'s
//! decode at ADR-007 §C-0b).  For `bits_per_coord = 8`: one byte per
//! index (Lloyd-Max codebook of 256 centroids).  For 2/3-bit: bit
//! packing per ADR-007 §3.
//!
//! ## Why a pure-envelope module first
//!
//! The runtime TQ inference path has documented correctness work
//! pending (ADR-007 reopen 2026-05-05).  Splitting "on-disk envelope"
//! from "engine integration" lets B-tq.1's storage format land NOW
//! at codec_version=1 while the GPU-side TQ work converges; B-tq.2
//! plugs the family hook in without touching the storage codec, so
//! B-tq.1's envelope MUST be byte-stable across that transition.
//! That's enforced by the round-trip + magic-byte tests below.

use sha2::{Digest, Sha256};

/// Magic bytes prefixing the `tq_packed_v1` payload.  ASCII `"TQP1"`
/// stored little-endian as `0x31_50_51_54`.
pub const TQ_PACKED_V1_MAGIC: u32 = u32::from_le_bytes([b'T', b'Q', b'P', b'1']);

/// Frozen codec version per ADR-007 freeze 2026-05-05.  Bumping this
/// requires a B-tq.X envelope migration plan (read both versions,
/// write only the latest).  Until then, on-disk bytes always carry
/// `codec_version == 1`.
pub const TQ_PACKED_CODEC_VERSION_V1: u32 = 1;

/// Bit width of the Lloyd-Max index stream.  Per ADR-007 the runtime
/// path supports `2 | 3 | 4 | 8`; this module accepts any non-zero
/// value ≤ 8 to allow forward-compat tests, but production callers
/// stick to the four documented values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TqBitsPerCoord(pub u32);

impl TqBitsPerCoord {
    /// Returns `Err` for invalid bit widths (zero or > 8).
    pub fn new(b: u32) -> Result<Self, TqEnvelopeError> {
        if b == 0 || b > 8 {
            return Err(TqEnvelopeError::InvalidBitsPerCoord(b));
        }
        Ok(Self(b))
    }
}

/// Flag bits in the `flags` u32 of the v1 header.
pub mod flags {
    /// Hadamard rotation was applied before quantization (decode must
    /// apply inverse FWHT after centroid gather, per
    /// ADR-007 §C-0b decode order).
    pub const HADAMARD_ROTATED: u32 = 1 << 0;
    /// 2.5-bit split-channel mode (first d/4 use 3-bit, remaining 3d/4
    /// use 2-bit; per ADR-007 Decision §3).  When set, `bits_per_coord`
    /// reports the BLENDED rate (encoded as 0 to disambiguate from
    /// uniform 2/3/4/8).  v1 reserves but does not pack split-channel
    /// indices yet.
    pub const SPLIT_CHANNEL_25BIT: u32 = 1 << 1;
}

/// Errors produced by [`pack_tq_v1_payload`] and [`unpack_tq_v1_payload`].
#[derive(Debug, PartialEq, Eq)]
pub enum TqEnvelopeError {
    /// Bits-per-coord field was zero or > 8.
    InvalidBitsPerCoord(u32),
    /// Payload byte length doesn't match `n_tokens × n_kv_heads ×
    /// head_dim × bits_per_coord / 8` plus the 40-byte header.
    PayloadSizeMismatch { expected: usize, got: usize },
    /// Magic prefix didn't match `TQ_PACKED_V1_MAGIC`.
    BadMagic { got: u32 },
    /// Codec version != 1 at this iter.
    UnsupportedCodecVersion(u32),
    /// Buffer too short to contain even the header.
    Truncated { got: usize },
    /// Reserved field was non-zero (forward-compat strict-decode).
    ReservedNonZero { got: u32 },
}

/// Header fields for the `tq_packed_v1` payload.  Wire format is
/// fixed-width little-endian per [`pack_tq_v1_payload`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TqPackedV1Header {
    /// MUST equal [`TQ_PACKED_CODEC_VERSION_V1`].
    pub codec_version: u32,
    /// Lloyd-Max bit width per coordinate.
    pub bits_per_coord: TqBitsPerCoord,
    /// Inner contiguous head dimension.
    pub head_dim: u32,
    /// Number of K/V heads at this layer.
    pub n_kv_heads: u32,
    /// Number of tokens packed in this block.
    pub n_tokens: u32,
    /// Flag bits — see [`flags`].
    pub flags: u32,
    /// Per-block multiplicative scale applied at dequantize
    /// (`f64` for round-trip stability — most TQ runtimes use f32 but
    /// the envelope carries f64 to avoid silent precision loss when
    /// the codec is upgraded to f64-scale variants).
    pub scale: f64,
}

impl TqPackedV1Header {
    /// Number of bytes the indices stream occupies (excludes the
    /// 40-byte header).
    ///
    /// At `bits_per_coord = 8` this is `n_kv_heads × n_tokens × head_dim`.
    /// At `bits_per_coord = 4`: `n_kv_heads × n_tokens × head_dim / 2`
    /// (rounded up if head_dim odd; production head_dims are 256/512
    /// so always even).
    /// At `bits_per_coord ∈ {2, 3}`: `ceil(n_kv_heads × n_tokens ×
    /// head_dim × bits / 8)`.
    pub fn indices_bytes_len(&self) -> usize {
        let bits = self.bits_per_coord.0 as usize;
        let total_bits =
            (self.n_kv_heads as usize) * (self.n_tokens as usize) * (self.head_dim as usize) * bits;
        // Ceil-div by 8 (safe — `total_bits` always fits a usize at
        // production scales: 2 × 4096 × 512 × 8 = 33 MiB max).
        total_bits.div_ceil(8)
    }

    /// Total payload byte length (header + indices).
    pub fn total_bytes(&self) -> usize {
        TQ_PACKED_V1_HEADER_BYTES + self.indices_bytes_len()
    }
}

/// Fixed wire-size of the v1 header.  4 + 4 + 4 + 4 + 4 + 4 + 4 + 4 + 8 = 40.
pub const TQ_PACKED_V1_HEADER_BYTES: usize = 40;

/// Serialize a `tq_packed_v1` payload from header + indices bytes.
///
/// The returned `Vec<u8>` is the EXACT bytes that
/// `kv_persist::format::write_envelope` will atomically rename to disk.
///
/// # Errors
///
/// * [`TqEnvelopeError::PayloadSizeMismatch`] if `indices.len() !=
///   header.indices_bytes_len()` (caller passed malformed indices).
pub fn pack_tq_v1_payload(
    header: &TqPackedV1Header,
    indices: &[u8],
) -> Result<Vec<u8>, TqEnvelopeError> {
    let expected = header.indices_bytes_len();
    if indices.len() != expected {
        return Err(TqEnvelopeError::PayloadSizeMismatch {
            expected,
            got: indices.len(),
        });
    }

    let mut out = Vec::with_capacity(header.total_bytes());
    out.extend_from_slice(&TQ_PACKED_V1_MAGIC.to_le_bytes());
    out.extend_from_slice(&header.codec_version.to_le_bytes());
    out.extend_from_slice(&header.bits_per_coord.0.to_le_bytes());
    out.extend_from_slice(&header.head_dim.to_le_bytes());
    out.extend_from_slice(&header.n_kv_heads.to_le_bytes());
    out.extend_from_slice(&header.n_tokens.to_le_bytes());
    out.extend_from_slice(&header.flags.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes()); // reserved
    out.extend_from_slice(&header.scale.to_le_bytes());
    out.extend_from_slice(indices);
    debug_assert_eq!(out.len(), header.total_bytes());
    Ok(out)
}

/// Deserialize a `tq_packed_v1` payload into header + indices slice.
///
/// Returns the parsed header AND a slice of the indices bytes (borrowed
/// from `payload` — caller controls lifetime).
///
/// # Errors
///
/// * [`TqEnvelopeError::Truncated`] if `payload.len() < 40`.
/// * [`TqEnvelopeError::BadMagic`] if the first 4 bytes don't match
///   [`TQ_PACKED_V1_MAGIC`].
/// * [`TqEnvelopeError::UnsupportedCodecVersion`] if `codec_version != 1`.
/// * [`TqEnvelopeError::InvalidBitsPerCoord`] if `bits_per_coord` is 0 or > 8.
/// * [`TqEnvelopeError::ReservedNonZero`] if the reserved field is non-zero.
/// * [`TqEnvelopeError::PayloadSizeMismatch`] if the indices section is
///   shorter than the header's declared shape.
pub fn unpack_tq_v1_payload(payload: &[u8]) -> Result<(TqPackedV1Header, &[u8]), TqEnvelopeError> {
    if payload.len() < TQ_PACKED_V1_HEADER_BYTES {
        return Err(TqEnvelopeError::Truncated { got: payload.len() });
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ])
    };
    let read_f64 = |off: usize| -> f64 {
        f64::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
            payload[off + 4],
            payload[off + 5],
            payload[off + 6],
            payload[off + 7],
        ])
    };

    let magic = read_u32(0);
    if magic != TQ_PACKED_V1_MAGIC {
        return Err(TqEnvelopeError::BadMagic { got: magic });
    }
    let codec_version = read_u32(4);
    if codec_version != TQ_PACKED_CODEC_VERSION_V1 {
        return Err(TqEnvelopeError::UnsupportedCodecVersion(codec_version));
    }
    let bits_raw = read_u32(8);
    let bits_per_coord = TqBitsPerCoord::new(bits_raw)?;
    let head_dim = read_u32(12);
    let n_kv_heads = read_u32(16);
    let n_tokens = read_u32(20);
    let flags = read_u32(24);
    let reserved = read_u32(28);
    if reserved != 0 {
        return Err(TqEnvelopeError::ReservedNonZero { got: reserved });
    }
    let scale = read_f64(32);

    let header = TqPackedV1Header {
        codec_version,
        bits_per_coord,
        head_dim,
        n_kv_heads,
        n_tokens,
        flags,
        scale,
    };

    let expected_indices = header.indices_bytes_len();
    let actual_indices = payload.len() - TQ_PACKED_V1_HEADER_BYTES;
    if actual_indices != expected_indices {
        return Err(TqEnvelopeError::PayloadSizeMismatch {
            expected: expected_indices,
            got: actual_indices,
        });
    }
    Ok((header, &payload[TQ_PACKED_V1_HEADER_BYTES..]))
}

/// SHA-256 of a `tq_packed_v1` payload.  Convenience for the
/// deterministic-rebuild guarantee (ADR-017 §B-tq §D2): packing
/// the SAME header + indices twice MUST produce byte-identical
/// payloads, hence identical SHA-256.
pub fn sha256_payload(payload: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(payload);
    hasher.finalize().into()
}

// ============================================================================
// Phase B-tq.3 — codec_version=2 envelope (engine-wired path)
// ============================================================================
//
// Why v2:
//   v1 carries `bits_per_coord × n_kv_heads × n_tokens × head_dim` indices
//   plus a single `scale: f64`.  The runtime `MlxKvCache` actually stores
//   per-token-per-head norms — `k_norms: [num_kv_heads, capacity] F32` —
//   computed by `dispatch_hadamard_quantize_kv` as the FWHT-normalized
//   block magnitude prior to Lloyd-Max quantization, then consumed at
//   decode by the TQ-aware FA kernel (`flash_attn_vec_tq.metal`).  The
//   single `scale` field of v1 cannot round-trip these per-token-per-head
//   norms.  v2 extends the body with a raw F32 norms stream (LE) so the
//   engine can capture+restore live KV state byte-exact.
//
// Header layout — IDENTICAL fixed 40-byte shape as v1, only the magic
// and codec_version differ:
//
//   [   0..  4]: u32 LE — magic = b"TQP2" (0x32_50_51_54)
//   [   4..  8]: u32 LE — codec_version = 2
//   [   8.. 12]: u32 LE — bits_per_coord (2 | 3 | 4 | 8)
//   [  12.. 16]: u32 LE — head_dim
//   [  16.. 20]: u32 LE — n_kv_heads
//   [  20.. 24]: u32 LE — n_tokens
//   [  24.. 28]: u32 LE — flags (HADAMARD_ROTATED | SPLIT_CHANNEL_25BIT)
//   [  28.. 32]: u32 LE — reserved (zero at v2)
//   [  32.. 40]: f64 LE — scale (forward-compat carry; runtime usually 1.0
//                          on the per-token-norm path, since the
//                          per-block magnitude already lives in `norms`)
//
// Body:
//   [  40.. 40+I]: indices  — `bits × n_kv_heads × n_tokens × head_dim / 8`
//                              bytes; same packing as v1
//   [40+I..40+I+N]: norms   — `n_kv_heads × n_tokens` F32 LE values
//                              (i.e. `4 × n_kv_heads × n_tokens` bytes)
//
// One envelope per (K or V) buffer, mirroring v1.  The spiller wraps two
// v2 envelopes per (layer, range) — one for K, one for V — and stores
// both atomically via the existing `write_envelope` path.
//
// Why share the v1 magic/version test approach: identical 40-byte header
// shape means a single sha-stable change (magic byte 4 flips from `1` to
// `2`) is the ONLY difference up to byte 39.  v1 round-trip tests still
// PASS unchanged; v2 round-trip tests are added below.  CI catches any
// silent format drift via the frozen-magic + frozen-codec-version tests
// for BOTH versions.

/// Magic bytes prefixing the `tq_packed_v2` payload.  ASCII `"TQP2"`
/// stored little-endian as `0x32_50_51_54`.
pub const TQ_PACKED_V2_MAGIC: u32 = u32::from_le_bytes([b'T', b'Q', b'P', b'2']);

/// Frozen codec version for the v2 (engine-wired, per-token-norm) envelope.
/// Bumping this requires a B-tq.X envelope migration plan (read all prior
/// versions, write only the latest).  Until then on-disk bytes always
/// carry `codec_version == 2` for v2 payloads.
pub const TQ_PACKED_CODEC_VERSION_V2: u32 = 2;

/// Fixed wire-size of the v2 header — equal to v1's 40 bytes by design.
pub const TQ_PACKED_V2_HEADER_BYTES: usize = TQ_PACKED_V1_HEADER_BYTES;

/// Header fields for the `tq_packed_v2` payload.  Wire format mirrors
/// v1 byte-for-byte; the body adds a per-token-per-head F32 norms stream
/// after the indices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TqPackedV2Header {
    /// MUST equal [`TQ_PACKED_CODEC_VERSION_V2`].
    pub codec_version: u32,
    /// Lloyd-Max bit width per coordinate (same field as v1).
    pub bits_per_coord: TqBitsPerCoord,
    /// Inner contiguous head dimension.
    pub head_dim: u32,
    /// Number of K/V heads at this layer.
    pub n_kv_heads: u32,
    /// Number of tokens packed in this block.
    pub n_tokens: u32,
    /// Flag bits — see [`flags`].
    pub flags: u32,
    /// Per-block multiplicative scale (`f64` for forward-compat with v1
    /// callers).  On the per-token-norm path runtime typically stores
    /// 1.0 here because the magnitude lives in the norms stream.
    pub scale: f64,
}

impl TqPackedV2Header {
    /// Number of bytes the indices stream occupies (excludes the 40-byte
    /// header AND the trailing norms stream).  Same formula as v1.
    pub fn indices_bytes_len(&self) -> usize {
        let bits = self.bits_per_coord.0 as usize;
        let total_bits =
            (self.n_kv_heads as usize) * (self.n_tokens as usize) * (self.head_dim as usize) * bits;
        total_bits.div_ceil(8)
    }

    /// Norms-per-position derived from `head_dim`.  Per the runtime
    /// allocator at `forward_mlx.rs:1289+` and `forward_mlx.rs:1705+`,
    /// `norms_per_pos = (head_dim / 256).max(1)` — i.e. 1 for
    /// `head_dim <= 256` (sliding layers in Gemma 4) and 2 for
    /// `head_dim = 512` (global layers).  Exposed as a method (not a
    /// header field) so the v2 wire format stays at codec_version=2;
    /// the value is a deterministic function of `head_dim` so callers
    /// always agree.
    pub fn norms_per_pos(&self) -> usize {
        ((self.head_dim as usize) / 256).max(1)
    }

    /// Number of bytes the F32 norms stream occupies
    /// (`4 × nkv × ntok × norms_per_pos`).  At sliding layers
    /// (head_dim ≤ 256) `norms_per_pos = 1` and the formula reduces
    /// to the prior `4 × nkv × ntok`; at global layers
    /// (head_dim = 512) `norms_per_pos = 2` and the buffer holds two
    /// per-block norms per (head, position).
    pub fn norms_bytes_len(&self) -> usize {
        (self.n_kv_heads as usize) * (self.n_tokens as usize) * self.norms_per_pos() * 4
    }

    /// Total payload byte length (header + indices + norms).
    pub fn total_bytes(&self) -> usize {
        TQ_PACKED_V2_HEADER_BYTES + self.indices_bytes_len() + self.norms_bytes_len()
    }
}

/// Serialize a `tq_packed_v2` payload from header + indices bytes + F32
/// norms stream.
///
/// `norms_le` is `n_kv_heads × n_tokens` F32 values written
/// little-endian.  The caller is responsible for the row-major ordering
/// `[head, token]` — the same layout the runtime `MlxKvCache.k_norms`
/// uses — so capture/restore round-trip is byte-exact.
///
/// # Errors
///
/// * [`TqEnvelopeError::PayloadSizeMismatch`] if `indices.len() !=
///   header.indices_bytes_len()` or `norms_le.len() !=
///   header.norms_bytes_len()`.
pub fn pack_tq_v2_payload(
    header: &TqPackedV2Header,
    indices: &[u8],
    norms_le: &[u8],
) -> Result<Vec<u8>, TqEnvelopeError> {
    let expected_idx = header.indices_bytes_len();
    if indices.len() != expected_idx {
        return Err(TqEnvelopeError::PayloadSizeMismatch {
            expected: expected_idx,
            got: indices.len(),
        });
    }
    let expected_norms = header.norms_bytes_len();
    if norms_le.len() != expected_norms {
        return Err(TqEnvelopeError::PayloadSizeMismatch {
            expected: expected_norms,
            got: norms_le.len(),
        });
    }

    let mut out = Vec::with_capacity(header.total_bytes());
    out.extend_from_slice(&TQ_PACKED_V2_MAGIC.to_le_bytes());
    out.extend_from_slice(&header.codec_version.to_le_bytes());
    out.extend_from_slice(&header.bits_per_coord.0.to_le_bytes());
    out.extend_from_slice(&header.head_dim.to_le_bytes());
    out.extend_from_slice(&header.n_kv_heads.to_le_bytes());
    out.extend_from_slice(&header.n_tokens.to_le_bytes());
    out.extend_from_slice(&header.flags.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes()); // reserved
    out.extend_from_slice(&header.scale.to_le_bytes());
    out.extend_from_slice(indices);
    out.extend_from_slice(norms_le);
    debug_assert_eq!(out.len(), header.total_bytes());
    Ok(out)
}

/// Deserialize a `tq_packed_v2` payload into header + indices slice +
/// norms slice.  All slices borrow from `payload`.
///
/// # Errors
///
/// * [`TqEnvelopeError::Truncated`] if `payload.len() < 40`.
/// * [`TqEnvelopeError::BadMagic`] if the magic doesn't match
///   [`TQ_PACKED_V2_MAGIC`].
/// * [`TqEnvelopeError::UnsupportedCodecVersion`] if `codec_version != 2`.
/// * [`TqEnvelopeError::InvalidBitsPerCoord`] if `bits_per_coord` is 0 or > 8.
/// * [`TqEnvelopeError::ReservedNonZero`] if the reserved field is non-zero.
/// * [`TqEnvelopeError::PayloadSizeMismatch`] if the body size doesn't
///   match the header's declared `indices + norms` shape.
pub fn unpack_tq_v2_payload(
    payload: &[u8],
) -> Result<(TqPackedV2Header, &[u8], &[u8]), TqEnvelopeError> {
    if payload.len() < TQ_PACKED_V2_HEADER_BYTES {
        return Err(TqEnvelopeError::Truncated { got: payload.len() });
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ])
    };
    let read_f64 = |off: usize| -> f64 {
        f64::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
            payload[off + 4],
            payload[off + 5],
            payload[off + 6],
            payload[off + 7],
        ])
    };

    let magic = read_u32(0);
    if magic != TQ_PACKED_V2_MAGIC {
        return Err(TqEnvelopeError::BadMagic { got: magic });
    }
    let codec_version = read_u32(4);
    if codec_version != TQ_PACKED_CODEC_VERSION_V2 {
        return Err(TqEnvelopeError::UnsupportedCodecVersion(codec_version));
    }
    let bits_raw = read_u32(8);
    let bits_per_coord = TqBitsPerCoord::new(bits_raw)?;
    let head_dim = read_u32(12);
    let n_kv_heads = read_u32(16);
    let n_tokens = read_u32(20);
    let flags = read_u32(24);
    let reserved = read_u32(28);
    if reserved != 0 {
        return Err(TqEnvelopeError::ReservedNonZero { got: reserved });
    }
    let scale = read_f64(32);

    let header = TqPackedV2Header {
        codec_version,
        bits_per_coord,
        head_dim,
        n_kv_heads,
        n_tokens,
        flags,
        scale,
    };

    let expected_idx = header.indices_bytes_len();
    let expected_norms = header.norms_bytes_len();
    let body_len = payload.len() - TQ_PACKED_V2_HEADER_BYTES;
    if body_len != expected_idx + expected_norms {
        return Err(TqEnvelopeError::PayloadSizeMismatch {
            expected: expected_idx + expected_norms,
            got: body_len,
        });
    }
    let idx_start = TQ_PACKED_V2_HEADER_BYTES;
    let idx_end = idx_start + expected_idx;
    let norms_end = idx_end + expected_norms;
    Ok((
        header,
        &payload[idx_start..idx_end],
        &payload[idx_end..norms_end],
    ))
}

// ============================================================================
// Phase B-tq.3 — raw-bytes capture/restore helpers
// ============================================================================
//
// These helpers connect the runtime `MlxKvCache` byte buffers to the v2
// envelope codec WITHOUT depending on the MLX device.  They operate on
// raw byte slices (the same shape `MlxBuffer::as_slice` / `as_mut_slice`
// produces) so they're unit-testable on a CPU host without GPU.
//
// Memory layout (matches `MlxKvCache` at `forward_mlx.rs:450-467`):
//   * k_packed / v_packed: `[num_kv_heads, capacity, head_dim_packed]` U8
//                          where `head_dim_packed = head_dim * bits / 8`
//   * k_norms / v_norms:   `[num_kv_heads, capacity]` F32
//
// "Range" is a token range `[range.start, range.end)` along the position
// axis (capacity).  Capture extracts `[head, range.start..range.end,
// 0..head_dim_packed]` from `*_packed` and `[head, range.start..range.end]`
// from `*_norms`, concatenated into a single v2 envelope payload.

/// Pack one (K or V) v2 envelope from a slice of the runtime KV cache.
///
/// `packed_bytes` is `[num_kv_heads, capacity, hd_packed]` U8 row-major,
/// where `hd_packed = head_dim × bits_per_coord / 8`.  `norms_bytes_le`
/// is `[num_kv_heads, capacity]` F32 LE (i.e. raw bytes from
/// `MlxBuffer::as_slice` on the F32 buffer).  `range` is the token slice
/// to capture, in `[0, capacity)`.
///
/// Returns the byte-exact `tq_packed_v2` payload ready to insert into a
/// `TqPackedSpill` via [`TqPackedSpill::insert_block_v2`].
///
/// # Errors
///
/// * `CodecErr` if any of the shape arguments would cause an out-of-bounds
///   read on the input slices, or if `range.end > capacity` /
///   `range.start >= range.end`.
pub fn capture_tq_v2_payload_from_buffers(
    packed_bytes: &[u8],
    norms_bytes_le: &[u8],
    capacity: u32,
    n_kv_heads: u32,
    head_dim: u32,
    bits_per_coord: TqBitsPerCoord,
    range: std::ops::Range<u32>,
    flags: u32,
    scale: f64,
) -> Result<Vec<u8>, crate::serve::multi_model::SpillErrorKind> {
    use crate::serve::multi_model::SpillErrorKind;

    if range.end <= range.start || range.end > capacity {
        return Err(SpillErrorKind::CodecErr);
    }
    let bits = bits_per_coord.0;
    if bits == 0 || bits > 8 {
        return Err(SpillErrorKind::CodecErr);
    }
    // hd_packed must be exact multiple at any practical bits-per-coord.
    // For bits=4 with head_dim=256 → 128 bytes.  For bits=8 with
    // head_dim=512 → 512 bytes.  Reject non-byte-aligned shapes to keep
    // the row stride deterministic.
    if (head_dim as u64) * (bits as u64) % 8 != 0 {
        return Err(SpillErrorKind::CodecErr);
    }
    let hd_packed = ((head_dim as u64) * (bits as u64) / 8) as usize;

    let cap_us = capacity as usize;
    let nkv_us = n_kv_heads as usize;
    let n_tokens = (range.end - range.start) as usize;

    // Bounds-check input slices.  packed: nkv × cap × hd_packed.
    let expected_packed = nkv_us
        .checked_mul(cap_us)
        .and_then(|v| v.checked_mul(hd_packed))
        .ok_or(SpillErrorKind::CodecErr)?;
    if packed_bytes.len() != expected_packed {
        return Err(SpillErrorKind::CodecErr);
    }
    // **B-tq.7**: norms_per_pos = (head_dim / 256).max(1).  D=256
    // sliding layers have 1 norm per position; D=512 global layers
    // have 2.  norms layout = `[nkv, capacity, norms_per_pos]` F32.
    let norms_per_pos = ((head_dim as usize) / 256).max(1);
    let norms_stride = norms_per_pos * 4; // F32 = 4 bytes per norm value

    // norms: nkv × cap × norms_per_pos × 4 (F32 LE).
    let expected_norms = nkv_us
        .checked_mul(cap_us)
        .and_then(|v| v.checked_mul(norms_stride))
        .ok_or(SpillErrorKind::CodecErr)?;
    if norms_bytes_le.len() != expected_norms {
        return Err(SpillErrorKind::CodecErr);
    }

    // Extract indices: [head, range.start..range.end, 0..hd_packed].
    let mut idx = Vec::with_capacity(nkv_us * n_tokens * hd_packed);
    for h in 0..nkv_us {
        let head_base = h * cap_us * hd_packed;
        let row_start = head_base + (range.start as usize) * hd_packed;
        let row_end = head_base + (range.end as usize) * hd_packed;
        idx.extend_from_slice(&packed_bytes[row_start..row_end]);
    }

    // Extract norms: [head, range.start..range.end, 0..norms_per_pos]
    // in F32 LE bytes.  Stride per (head, pos) is `norms_stride` bytes.
    let mut norms = Vec::with_capacity(nkv_us * n_tokens * norms_stride);
    for h in 0..nkv_us {
        let head_base = h * cap_us * norms_stride;
        let row_start = head_base + (range.start as usize) * norms_stride;
        let row_end = head_base + (range.end as usize) * norms_stride;
        norms.extend_from_slice(&norms_bytes_le[row_start..row_end]);
    }

    let header = TqPackedV2Header {
        codec_version: TQ_PACKED_CODEC_VERSION_V2,
        bits_per_coord,
        head_dim,
        n_kv_heads,
        n_tokens: n_tokens as u32,
        flags,
        scale,
    };
    pack_tq_v2_payload(&header, &idx, &norms).map_err(|_| SpillErrorKind::CodecErr)
}

/// Restore (write back) a v2 envelope payload into runtime KV-cache byte
/// buffers.  Inverse of [`capture_tq_v2_payload_from_buffers`].
///
/// Reads `payload` (a v2 envelope), validates header against the runtime
/// shape `(capacity, n_kv_heads, head_dim, bits_per_coord)`, and writes
/// the indices into `packed_bytes_mut[head, range.start..range.end,
/// 0..hd_packed]` and norms into `norms_bytes_mut_le[head,
/// range.start..range.end]`.
///
/// # Errors
///
/// * `CodecErr` for any shape mismatch, OOB write, or envelope parse
///   error.
pub fn restore_tq_v2_payload_into_buffers(
    payload: &[u8],
    packed_bytes_mut: &mut [u8],
    norms_bytes_mut_le: &mut [u8],
    capacity: u32,
    n_kv_heads: u32,
    head_dim: u32,
    bits_per_coord: TqBitsPerCoord,
    range: std::ops::Range<u32>,
) -> Result<TqPackedV2Header, crate::serve::multi_model::SpillErrorKind> {
    use crate::serve::multi_model::SpillErrorKind;

    if range.end <= range.start || range.end > capacity {
        return Err(SpillErrorKind::CodecErr);
    }
    let (header, idx, norms) =
        unpack_tq_v2_payload(payload).map_err(|_| SpillErrorKind::CodecErr)?;

    // Header must agree with caller-declared runtime shape.
    if header.bits_per_coord != bits_per_coord
        || header.head_dim != head_dim
        || header.n_kv_heads != n_kv_heads
        || header.n_tokens != (range.end - range.start)
    {
        return Err(SpillErrorKind::CodecErr);
    }

    let bits = bits_per_coord.0;
    if (head_dim as u64) * (bits as u64) % 8 != 0 {
        return Err(SpillErrorKind::CodecErr);
    }
    let hd_packed = ((head_dim as u64) * (bits as u64) / 8) as usize;
    let cap_us = capacity as usize;
    let nkv_us = n_kv_heads as usize;
    let n_tokens = (range.end - range.start) as usize;

    let expected_packed = nkv_us
        .checked_mul(cap_us)
        .and_then(|v| v.checked_mul(hd_packed))
        .ok_or(SpillErrorKind::CodecErr)?;
    if packed_bytes_mut.len() != expected_packed {
        return Err(SpillErrorKind::CodecErr);
    }
    // **B-tq.7**: norms_per_pos derived from head_dim.
    let norms_per_pos = ((head_dim as usize) / 256).max(1);
    let norms_stride = norms_per_pos * 4;

    let expected_norms = nkv_us
        .checked_mul(cap_us)
        .and_then(|v| v.checked_mul(norms_stride))
        .ok_or(SpillErrorKind::CodecErr)?;
    if norms_bytes_mut_le.len() != expected_norms {
        return Err(SpillErrorKind::CodecErr);
    }

    // Body length sanity (already enforced by unpack but cheap).
    let expected_idx_len = nkv_us * n_tokens * hd_packed;
    let expected_norms_len = nkv_us * n_tokens * norms_stride;
    if idx.len() != expected_idx_len || norms.len() != expected_norms_len {
        return Err(SpillErrorKind::CodecErr);
    }

    // Write indices: [head, range.start..range.end, 0..hd_packed].
    for h in 0..nkv_us {
        let head_base = h * cap_us * hd_packed;
        let row_start = head_base + (range.start as usize) * hd_packed;
        let row_end = head_base + (range.end as usize) * hd_packed;
        let src_off = h * n_tokens * hd_packed;
        let src_end = src_off + n_tokens * hd_packed;
        packed_bytes_mut[row_start..row_end].copy_from_slice(&idx[src_off..src_end]);
    }

    // Write norms: [head, range.start..range.end, 0..norms_per_pos]
    // (F32 LE bytes) with stride = norms_stride per (head, pos).
    for h in 0..nkv_us {
        let head_base = h * cap_us * norms_stride;
        let row_start = head_base + (range.start as usize) * norms_stride;
        let row_end = head_base + (range.end as usize) * norms_stride;
        let src_off = h * n_tokens * norms_stride;
        let src_end = src_off + n_tokens * norms_stride;
        norms_bytes_mut_le[row_start..row_end].copy_from_slice(&norms[src_off..src_end]);
    }

    Ok(header)
}

// ============================================================================
// Phase B-tq.4 — K+V bundle codec
// ============================================================================
//
// The spiller's `KvCacheSpill::snapshot_block` returns ONE `Vec<u8>` per
// (layer, range) block — but TQ-packed has TWO envelopes per block (K
// and V).  The bundle codec packs both v2 envelopes into a single
// `Vec<u8>` for the spiller's persist path:
//
//   [   0..  4]: u32 LE — bundle magic = b"TQK2" (0x32_4B_51_54)
//   [   4.. 12]: u64 LE — k_payload_len
//   [  12..12+K]: k_payload (a tq_packed_v2 envelope)
//   [12+K..12+K+8]: u64 LE — v_payload_len
//   [12+K+8..12+K+8+V]: v_payload (a tq_packed_v2 envelope)
//
// The bundle magic disambiguates from a bare v1/v2 envelope so
// `TqPackedSpill::insert_block` can magic-dispatch correctly; the v1
// substrate path (synthesize_block, B-tq.1 tests) and the v2 raw-bytes
// path (capture_tq_v2_payload_from_buffers test path) continue to
// accept bare envelopes.

/// Magic bytes prefixing the K+V bundle.  ASCII `"TQK2"` stored
/// little-endian as `0x32_4B_51_54`.
pub const TQ_PACKED_KV_BUNDLE_MAGIC: u32 = u32::from_le_bytes([b'T', b'Q', b'K', b'2']);

/// Wire-size of the bundle's fixed prefix (magic + k_len + 0 +
/// v_len_offset is computed dynamically per-bundle).  This is the
/// minimum byte count required to begin parsing.
pub const TQ_PACKED_KV_BUNDLE_HEADER_BYTES: usize = 12;

/// Pack a K+V bundle from two `tq_packed_v2` envelopes.  The K and V
/// payloads must both have the v2 magic; we don't otherwise validate
/// (the caller — `TqPackedSpill` — already validated via
/// `pack_tq_v2_payload`).
pub fn pack_tq_v2_kv_bundle(
    k_payload: &[u8],
    v_payload: &[u8],
) -> Result<Vec<u8>, TqEnvelopeError> {
    if k_payload.len() < 4 || v_payload.len() < 4 {
        return Err(TqEnvelopeError::Truncated {
            got: k_payload.len().min(v_payload.len()),
        });
    }
    let k_magic = u32::from_le_bytes([k_payload[0], k_payload[1], k_payload[2], k_payload[3]]);
    let v_magic = u32::from_le_bytes([v_payload[0], v_payload[1], v_payload[2], v_payload[3]]);
    if k_magic != TQ_PACKED_V2_MAGIC || v_magic != TQ_PACKED_V2_MAGIC {
        return Err(TqEnvelopeError::BadMagic {
            got: if k_magic != TQ_PACKED_V2_MAGIC {
                k_magic
            } else {
                v_magic
            },
        });
    }

    let total = TQ_PACKED_KV_BUNDLE_HEADER_BYTES + k_payload.len() + 8 + v_payload.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&TQ_PACKED_KV_BUNDLE_MAGIC.to_le_bytes());
    out.extend_from_slice(&(k_payload.len() as u64).to_le_bytes());
    out.extend_from_slice(k_payload);
    out.extend_from_slice(&(v_payload.len() as u64).to_le_bytes());
    out.extend_from_slice(v_payload);
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

/// Unpack a K+V bundle.  Returns `(k_payload, v_payload)` slices
/// borrowing from the input bundle.
pub fn unpack_tq_v2_kv_bundle(bundle: &[u8]) -> Result<(&[u8], &[u8]), TqEnvelopeError> {
    if bundle.len() < TQ_PACKED_KV_BUNDLE_HEADER_BYTES {
        return Err(TqEnvelopeError::Truncated { got: bundle.len() });
    }
    let magic = u32::from_le_bytes([bundle[0], bundle[1], bundle[2], bundle[3]]);
    if magic != TQ_PACKED_KV_BUNDLE_MAGIC {
        return Err(TqEnvelopeError::BadMagic { got: magic });
    }
    let k_len = u64::from_le_bytes([
        bundle[4], bundle[5], bundle[6], bundle[7], bundle[8], bundle[9], bundle[10], bundle[11],
    ]) as usize;
    let k_start = TQ_PACKED_KV_BUNDLE_HEADER_BYTES;
    let k_end = k_start + k_len;
    if bundle.len() < k_end + 8 {
        return Err(TqEnvelopeError::Truncated { got: bundle.len() });
    }
    let v_len = u64::from_le_bytes([
        bundle[k_end],
        bundle[k_end + 1],
        bundle[k_end + 2],
        bundle[k_end + 3],
        bundle[k_end + 4],
        bundle[k_end + 5],
        bundle[k_end + 6],
        bundle[k_end + 7],
    ]) as usize;
    let v_start = k_end + 8;
    let v_end = v_start + v_len;
    if bundle.len() != v_end {
        return Err(TqEnvelopeError::PayloadSizeMismatch {
            expected: v_end,
            got: bundle.len(),
        });
    }
    Ok((&bundle[k_start..k_end], &bundle[v_start..v_end]))
}

// ============================================================================
// Phase B-tq.2 — engine-side family hook
// ============================================================================
//
// `TqPackedSpill` wraps the [`pack_tq_v1_payload`] / [`unpack_tq_v1_payload`]
// envelope codec from B-tq.1 in the [`KvCacheSpill`] trait surface so the
// Phase A.3 spiller can dispatch snapshot/restore to TQ-active layers without
// changing the spiller core.
//
// **B-tq.2 v1 scope:** the hook holds an in-memory
// `BTreeMap<(layer_rank, range_start), Vec<u8>>` of pre-packed `tq_packed_v1`
// payloads.  The payloads can come from:
//   * Synthetic test fixtures (current iter — proves the trait surface +
//     round-trip parity).
//   * Future engine wiring (B-tq.3) that hooks `dispatch_hadamard_quantize_kv`
//     post-quantize results into the in-memory map.
//
// The on-disk envelope is FROZEN at codec_version=1 (B-tq.1 magic +
// version regression tests pin this), so B-tq.3's engine integration
// can land WITHOUT touching the on-disk wire format — the hook's
// `snapshot_block` / `restore_block` impl stays byte-stable across the
// transition.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, RwLock};

use crate::serve::kv_persist::format::ModelFingerprint;
use crate::serve::kv_persist::spiller::KvCacheSpill;
use crate::serve::multi_model::SpillErrorKind;
use crate::serve::quant_select::QuantType;

/// Shape config for [`TqPackedSpill`].  Mirrors the ADR-007 codec
/// parameters and the `tq_packed_v1` header fields.
#[derive(Clone, Debug, PartialEq)]
pub struct TqPackedConfig {
    /// Number of model layers (drives `KvCacheSpill::n_layers`).
    pub num_layers: usize,
    /// Per-layer K/V head count.  Length MUST equal `num_layers`.
    pub nkv_heads: Vec<u32>,
    /// Per-layer head dim.  Length MUST equal `num_layers`.
    pub head_dim: Vec<u32>,
    /// Lloyd-Max bit width.  Per ADR-007 production: 8.  Test fixtures
    /// may use 2/3/4.
    pub bits_per_coord: TqBitsPerCoord,
    /// Per-block scale (set at quantize time; carried through the
    /// envelope verbatim).  Tests use 1.0 unless they specifically
    /// exercise non-trivial scale.
    pub scale: f64,
    /// Set bit 0 to indicate Hadamard rotation was applied before
    /// quantization (production: always true on the TQ-active path).
    pub flags: u32,
    /// Block alignment in tokens.  ADR-017 §D3 default = 256.
    pub block_tokens: u32,
}

impl TqPackedConfig {
    /// Validate config invariants.
    pub fn validate(&self) -> Result<(), SpillErrorKind> {
        if self.num_layers == 0
            || self.nkv_heads.len() != self.num_layers
            || self.head_dim.len() != self.num_layers
            || self.block_tokens == 0
        {
            return Err(SpillErrorKind::CodecErr);
        }
        Ok(())
    }
}

/// Phase B-tq.2 + B-tq.4 family hook for TurboQuant-packed K/V layers.
///
/// The internal `blocks` map is keyed by `(layer_rank, range_start)`
/// and stores pre-packed envelope payloads (v1 substrate or
/// v2-engine-wired or v2-K+V-bundle, all magic-dispatched).
/// `snapshot_block(layer, range)` returns the stored bytes verbatim
/// when `engine_arc` is unbound, OR upgrades the `Arc<Engine>` and
/// reads through `MlxModelWeights::tq_v2_snapshot_block` when bound;
/// `restore_block(layer, range, payload)` validates the envelope and
/// stores, OR additionally writes back through
/// `MlxModelWeights::tq_v2_restore_block` when bound.  Both ops are
/// O(log n) in the number of stored blocks (`BTreeMap` lookup) plus
/// at most one cross-thread Engine call.
pub struct TqPackedSpill {
    cfg: TqPackedConfig,
    /// Pre-packed payloads keyed by (layer_rank, range_start).  Held
    /// behind `RwLock` so `&self` snapshot calls don't serialize on a
    /// write-lock — the spiller's trigger sites may run concurrent
    /// snapshots from multiple tokio tasks.  `restore_block` takes
    /// `&mut self` so the write-lock acquisition is lock-free.
    blocks: RwLock<BTreeMap<(usize, u32), Vec<u8>>>,
    /// Optional model fingerprint for §F4 namespace keying.  When
    /// `None`, falls back to the spiller's legacy `(repo, quant, "",
    /// "", "")` fingerprint per the trait default.
    fingerprint: RwLock<Option<ModelFingerprint>>,
    /// **Phase B-tq.4** — live `Engine` clone (production engine-wired
    /// path).  When `Some`, `snapshot_block` / `restore_block` route
    /// through `MlxModelWeights::tq_v2_snapshot_block` /
    /// `tq_v2_restore_block` (shipped at `forward_mlx.rs:4667+`)
    /// instead of the in-memory `blocks` map.  When `None`, falls back
    /// to the in-memory map (B-tq.2 substrate path; preserved for
    /// tests + the synthetic/insert_block contract).
    ///
    /// Mirrors `Gemma4DenseSpill::engine_arc` at
    /// `gemma4_dense.rs:269-291`.  Stores `Engine` value (not
    /// `Arc<Engine>` and not `Weak<Engine>`): the P0-bench fix from
    /// 2026-05-04 (`gemma4_dense.rs::engine_arc` doc) explains why
    /// — `Engine` is `#[derive(Clone)]` over `inner: Arc<EngineInner>`,
    /// so cloning into this slot keeps the worker-channel alive
    /// (Arc<EngineInner> strong-count) without polluting the OUTER
    /// `Arc<Engine>` that `LoaderWrapper::load`'s `try_unwrap`
    /// operates on.
    engine_arc: Arc<RwLock<Option<crate::serve::api::engine::Engine>>>,
}

impl TqPackedSpill {
    /// Construct a new TQ-packed spill from shape config.  The block
    /// map starts empty.  **B-tq.4**: `engine_arc` starts `None`; the
    /// factory's `try_construct` populates it before the hook is
    /// returned to the spiller.
    ///
    /// Tests + synthetic fixtures use this constructor + manual
    /// `insert_block` to populate the in-memory map.  The production
    /// engine-wired path uses [`Self::new_with_engine`] instead.
    pub fn new(cfg: TqPackedConfig) -> Result<Self, SpillErrorKind> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            blocks: RwLock::new(BTreeMap::new()),
            fingerprint: RwLock::new(None),
            engine_arc: Arc::new(RwLock::new(None)),
        })
    }

    /// Set the model fingerprint for §F4 namespace keying.
    pub fn set_fingerprint(&self, fp: ModelFingerprint) {
        if let Ok(mut slot) = self.fingerprint.write() {
            *slot = Some(fp);
        }
    }

    // ========================================================================
    // Phase B-tq.4 — engine-bound construction + bind methods
    // ========================================================================
    //
    // These mirror `Gemma4DenseSpill`'s pattern at
    // `gemma4_dense.rs:392-460`.  The factory's `try_construct`
    // downcasts `Arc<dyn Any>` to `Arc<Engine>`; if successful, we
    // store an `Engine` clone (cheap — clones the inner Arc<EngineInner>
    // worker channel) in `engine_arc`.  See the `engine_arc` field
    // doc-comment for the P0-bench-fix rationale.

    /// **Phase B-tq.4** — production constructor: build a spill from
    /// shape config AND a live `Engine` clone.  The engine is stored
    /// in `engine_arc`; subsequent `snapshot_block` / `restore_block`
    /// calls route through it.
    pub fn new_with_engine(
        cfg: TqPackedConfig,
        engine: crate::serve::api::engine::Engine,
    ) -> Result<Self, SpillErrorKind> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            blocks: RwLock::new(BTreeMap::new()),
            fingerprint: RwLock::new(None),
            engine_arc: Arc::new(RwLock::new(Some(engine))),
        })
    }

    /// **Phase B-tq.4** — populate `engine_arc` post-construction.
    /// Used by `EngineBindable::bind_engine` and by tests that
    /// construct via `new` then bind separately.
    pub fn set_engine_arc(&self, engine: crate::serve::api::engine::Engine) {
        if let Ok(mut slot) = self.engine_arc.write() {
            *slot = Some(engine);
        }
    }

    /// **Phase B-tq.4** — clear `engine_arc` (the
    /// `EngineBindable::unbind_engine` path).  After this returns,
    /// `snapshot_block` / `restore_block` fall back to the in-memory
    /// `blocks` map.
    pub fn clear_engine_arc(&self) {
        if let Ok(mut slot) = self.engine_arc.write() {
            *slot = None;
        }
    }

    /// **Phase B-tq.4** — try to construct a `TqPackedSpill` whose
    /// `engine_arc` is bound to a live `Engine`.  The factory's
    /// `try_construct` calls this with the type-erased
    /// `Arc<dyn Any + Send + Sync>` from the registry's
    /// `try_substitute_on_load`.
    ///
    /// Returns `None` on type mismatch (silent no-op per the
    /// `FamilyHookFactory` contract — caller falls through to the
    /// stub registration).
    pub fn try_from_engine_arc(
        cfg: TqPackedConfig,
        engine_dyn: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Option<Self> {
        let engine_arc = engine_dyn
            .downcast::<crate::serve::api::engine::Engine>()
            .ok()?;
        // Cheap-clone the inner Engine.  See `engine_arc` field doc
        // for why this doesn't break `LoaderWrapper::load`'s
        // `try_unwrap` — `Engine: Clone` over `inner: Arc<EngineInner>`,
        // so cloning into our slot is independent of the OUTER Arc.
        let engine: crate::serve::api::engine::Engine = (*engine_arc).clone();
        // Unused: the outer Arc<Engine> drops at end of scope (its
        // strong count returns to whatever the registry holds), keeping
        // try_unwrap's contract intact.
        drop(engine_arc);
        Self::new_with_engine(cfg, engine).ok()
    }

    /// **Phase B-tq.4** — engine-bound snapshot path.  Mirrors
    /// `Gemma4DenseSpill::snapshot_via_engine` at
    /// `gemma4_dense.rs:873-938`.
    ///
    /// Bridges into the engine's worker thread via the existing
    /// `Engine::Request::KvSnapshotTq` message (added in this iter
    /// alongside `tq_v2_snapshot_block`'s wrapper).  The worker
    /// thread reads `MlxModelWeights.kv_caches[layer]` and packs two
    /// `tq_packed_v2` envelopes (one for K, one for V); we pack
    /// those into a K+V bundle and return.
    ///
    /// Returns `None` on engine-side failure (engine dropped, layer
    /// out of range, codec error) — matches the trait's "no work" /
    /// fall-through semantic.
    fn snapshot_via_engine(
        &self,
        engine: &crate::serve::api::engine::Engine,
        layer_rank: usize,
        range: Range<u32>,
    ) -> Option<Vec<u8>> {
        if layer_rank >= self.cfg.num_layers {
            return None;
        }
        if range.end <= range.start {
            return None;
        }
        let bits = self.cfg.bits_per_coord;
        let flags = self.cfg.flags;
        let scale = self.cfg.scale;
        // Bridge to the engine's worker thread.  The wrapper handles
        // the channel send + response; here we just consume the
        // `(k_payload, v_payload)` and bundle.
        let (k_payload, v_payload) = engine
            .tq_packed_v2_snapshot_block(layer_rank, range, bits, flags, scale)
            .ok()?;
        pack_tq_v2_kv_bundle(&k_payload, &v_payload).ok()
    }

    /// **Phase B-tq.4** — engine-bound restore path.  Inverse of
    /// `snapshot_via_engine`.  Mirrors
    /// `Gemma4DenseSpill::restore_via_engine` at
    /// `gemma4_dense.rs:940-987`.
    fn restore_bundle(
        &self,
        layer_rank: usize,
        range: Range<u32>,
        payload: &[u8],
    ) -> Result<(), SpillErrorKind> {
        let (k_payload, v_payload) =
            unpack_tq_v2_kv_bundle(payload).map_err(|_| SpillErrorKind::CodecErr)?;

        // Validate v2 envelope shape against the runtime config
        // BEFORE crossing the engine boundary — silent corruption is
        // expensive on a real GPU.
        let (header_k, _idx_k, _norms_k) =
            unpack_tq_v2_payload(k_payload).map_err(|_| SpillErrorKind::CodecErr)?;
        let (header_v, _idx_v, _norms_v) =
            unpack_tq_v2_payload(v_payload).map_err(|_| SpillErrorKind::CodecErr)?;
        if header_k.bits_per_coord != self.cfg.bits_per_coord
            || header_v.bits_per_coord != self.cfg.bits_per_coord
            || header_k.head_dim != self.cfg.head_dim[layer_rank]
            || header_v.head_dim != self.cfg.head_dim[layer_rank]
            || header_k.n_kv_heads != self.cfg.nkv_heads[layer_rank]
            || header_v.n_kv_heads != self.cfg.nkv_heads[layer_rank]
            || header_k.n_tokens != range.end.saturating_sub(range.start)
            || header_v.n_tokens != range.end.saturating_sub(range.start)
        {
            return Err(SpillErrorKind::CodecErr);
        }

        // Engine-bound write-back.
        let engine_opt = self
            .engine_arc
            .read()
            .map_err(|_| SpillErrorKind::IoErr)?
            .as_ref()
            .cloned();
        if let Some(engine) = engine_opt {
            engine
                .tq_packed_v2_restore_block(
                    layer_rank,
                    range.clone(),
                    self.cfg.bits_per_coord,
                    k_payload,
                    v_payload,
                )
                .map_err(|_| SpillErrorKind::IoErr)?;
        }
        // Always cache the bundle in the in-memory map — preserves
        // the substrate-path invariant that a restored block can be
        // re-read by `snapshot_block` without round-tripping through
        // the engine again.  This is also the fallback path when
        // engine_arc is unbound (test fixtures + B-tq.2 substrate).
        let mut map = self.blocks.write().map_err(|_| SpillErrorKind::IoErr)?;
        map.insert((layer_rank, range.start), payload.to_vec());
        Ok(())
    }

    /// Insert a pre-packed envelope payload (test fixture / future
    /// engine wiring).  Accepts EITHER a `tq_packed_v1` (substrate) OR a
    /// `tq_packed_v2` (engine-wired) payload — peeks at the magic prefix
    /// to discriminate.  Returns `Err(SpillErrorKind::CodecErr)` if
    /// neither magic matches or the payload fails strict parse.
    pub fn insert_block(
        &self,
        layer_rank: usize,
        range_start: u32,
        payload: Vec<u8>,
    ) -> Result<(), SpillErrorKind> {
        if layer_rank >= self.cfg.num_layers {
            return Err(SpillErrorKind::CodecErr);
        }
        if payload.len() < 4 {
            return Err(SpillErrorKind::CodecErr);
        }
        let magic = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
        match magic {
            m if m == TQ_PACKED_V1_MAGIC => {
                let _ = unpack_tq_v1_payload(&payload).map_err(|_| SpillErrorKind::CodecErr)?;
            }
            m if m == TQ_PACKED_V2_MAGIC => {
                let _ = unpack_tq_v2_payload(&payload).map_err(|_| SpillErrorKind::CodecErr)?;
            }
            _ => return Err(SpillErrorKind::CodecErr),
        }
        if let Ok(mut map) = self.blocks.write() {
            map.insert((layer_rank, range_start), payload);
            Ok(())
        } else {
            Err(SpillErrorKind::IoErr)
        }
    }

    /// Number of currently-cached blocks (test introspection).
    pub fn block_count(&self) -> usize {
        self.blocks.read().map(|m| m.len()).unwrap_or(0)
    }

    /// Forge a synthetic `tq_packed_v1` payload for the given (layer,
    /// range) using the spill's config.  The indices stream is
    /// deterministic from `(layer_rank, range.start)`.  Used by tests
    /// + future engine wiring as a fixture path.
    pub fn synthesize_block(
        &self,
        layer_rank: usize,
        range: Range<u32>,
    ) -> Result<Vec<u8>, SpillErrorKind> {
        if layer_rank >= self.cfg.num_layers {
            return Err(SpillErrorKind::CodecErr);
        }
        let n_tokens = range.end.saturating_sub(range.start);
        if n_tokens == 0 {
            return Err(SpillErrorKind::CodecErr);
        }
        let header = TqPackedV1Header {
            codec_version: TQ_PACKED_CODEC_VERSION_V1,
            bits_per_coord: self.cfg.bits_per_coord,
            head_dim: self.cfg.head_dim[layer_rank],
            n_kv_heads: self.cfg.nkv_heads[layer_rank],
            n_tokens,
            flags: self.cfg.flags,
            scale: self.cfg.scale,
        };
        let n_indices = header.indices_bytes_len();
        let mut indices = vec![0u8; n_indices];
        // Deterministic per-(layer, range_start) pattern.
        for (i, b) in indices.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31))
                .wrapping_add((layer_rank as usize).wrapping_mul(0x9E37))
                .wrapping_add(range.start as usize)
                & 0xFF) as u8;
        }
        pack_tq_v1_payload(&header, &indices).map_err(|_| SpillErrorKind::CodecErr)
    }
}

impl KvCacheSpill for TqPackedSpill {
    fn block_alignment(&self) -> u32 {
        self.cfg.block_tokens
    }

    fn n_layers(&self) -> usize {
        self.cfg.num_layers
    }

    fn snapshot_block(&self, layer_rank: usize, range: Range<u32>) -> Option<Vec<u8>> {
        if layer_rank >= self.cfg.num_layers {
            return None;
        }
        // **Phase B-tq.4**: production engine-bound path — when
        // `engine_arc` is populated, read live KV state from the
        // engine via `MlxModelWeights::tq_v2_snapshot_block` (shipped
        // at `forward_mlx.rs:4667+`) and pack into a K+V bundle.  Mirrors
        // `Gemma4DenseSpill::snapshot_via_engine` at
        // `gemma4_dense.rs:1015`.
        let engine_opt = self
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned());
        if let Some(engine) = engine_opt {
            return self.snapshot_via_engine(&engine, layer_rank, range);
        }
        // **B-tq.2 fallback path**: in-memory map (synthesize_block /
        // insert_block / test fixtures).  Returns the stored bytes
        // verbatim — the spiller's persist path treats them as
        // opaque envelope bytes.
        let map = self.blocks.read().ok()?;
        map.get(&(layer_rank, range.start)).cloned()
    }

    fn restore_block(
        &mut self,
        layer_rank: usize,
        range: Range<u32>,
        payload: &[u8],
    ) -> Result<(), SpillErrorKind> {
        if layer_rank >= self.cfg.num_layers {
            return Err(SpillErrorKind::CodecErr);
        }
        if payload.len() < 4 {
            return Err(SpillErrorKind::CodecErr);
        }
        let magic = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);

        // **Phase B-tq.4**: K+V bundle path — restore both K and V
        // envelopes through the engine into the live MlxKvCache
        // buffers.  Falls back to the in-memory map if engine_arc is
        // unbound.
        if magic == TQ_PACKED_KV_BUNDLE_MAGIC {
            return self.restore_bundle(layer_rank, range, payload);
        }

        let (bits, hd, nkv, ntok) = match magic {
            m if m == TQ_PACKED_V1_MAGIC => {
                let (h, idx) =
                    unpack_tq_v1_payload(payload).map_err(|_| SpillErrorKind::CodecErr)?;
                // Defensive re-pack ⇒ byte equality (B-tq.1 D2 guard).
                let repacked = pack_tq_v1_payload(&h, idx).map_err(|_| SpillErrorKind::CodecErr)?;
                if repacked != payload {
                    return Err(SpillErrorKind::ParityFail);
                }
                (h.bits_per_coord, h.head_dim, h.n_kv_heads, h.n_tokens)
            }
            m if m == TQ_PACKED_V2_MAGIC => {
                let (h, idx, norms) =
                    unpack_tq_v2_payload(payload).map_err(|_| SpillErrorKind::CodecErr)?;
                // Defensive re-pack ⇒ byte equality (B-tq.3 D2 guard,
                // mirrors v1's guard against silent tampering).
                let repacked =
                    pack_tq_v2_payload(&h, idx, norms).map_err(|_| SpillErrorKind::CodecErr)?;
                if repacked != payload {
                    return Err(SpillErrorKind::ParityFail);
                }
                (h.bits_per_coord, h.head_dim, h.n_kv_heads, h.n_tokens)
            }
            _ => return Err(SpillErrorKind::CodecErr),
        };
        // Layout-mismatch guards: dtype-equivalent for TQ-packed is
        // `(bits_per_coord, head_dim, n_kv_heads)`.  A future engine
        // upgrade that bumps any of these without bumping
        // `codec_version` would silently corrupt restored state — fail
        // loud here.
        if bits != self.cfg.bits_per_coord {
            return Err(SpillErrorKind::CodecErr);
        }
        if hd != self.cfg.head_dim[layer_rank] {
            return Err(SpillErrorKind::CodecErr);
        }
        if nkv != self.cfg.nkv_heads[layer_rank] {
            return Err(SpillErrorKind::CodecErr);
        }
        if ntok != range.end.saturating_sub(range.start) {
            return Err(SpillErrorKind::CodecErr);
        }
        let mut map = self.blocks.write().map_err(|_| SpillErrorKind::IoErr)?;
        map.insert((layer_rank, range.start), payload.to_vec());
        Ok(())
    }

    fn model_fingerprint(&self, _repo: &str, _quant: QuantType) -> Option<ModelFingerprint> {
        self.fingerprint.read().ok().and_then(|fp| fp.clone())
    }

    /// **Phase B-tq.6** — snapshot the per-model `PromptCache` via
    /// the engine worker bridge.  Mirrors `Gemma4DenseSpill::snapshot_prompt_cache`.
    /// Without this impl, the TQ-active path inherits the trait
    /// default no-op (returns `None`) — `/shutdown drain` would NOT
    /// flush the prompt_cache to disk → warm-path full-equality
    /// replay (R-P5 = 44,500× speedup) would never engage.
    fn snapshot_prompt_cache(&self) -> Option<Vec<u8>> {
        let engine = self
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())?;
        engine.request_prompt_cache_snapshot().ok().flatten()
    }

    /// **Phase B-tq.6** — restore the per-model `PromptCache` from a
    /// previously-snapshotted byte payload.  Inverse of
    /// `snapshot_prompt_cache`.
    fn restore_prompt_cache(&mut self, payload: &[u8]) -> Result<(), SpillErrorKind> {
        let engine = self
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())
            .ok_or(SpillErrorKind::CodecErr)?;
        engine
            .request_prompt_cache_restore(payload.to_vec())
            .map_err(|_| SpillErrorKind::CodecErr)
    }
}

// ============================================================================
// Phase B-tq.4 — EngineBindable + TqPackedSpillFactory
// ============================================================================
//
// `EngineBindable` lets the registry call `bind_engine(Arc<dyn Any>)` after
// a successful load — TqPackedSpill downcasts to `Arc<Engine>` and
// populates `engine_arc`.  Mirrors `Gemma4DenseSpill::bind_engine` at
// `gemma4_dense.rs:1441-1474`.
//
// `TqPackedSpillFactory` is the registry-side factory that
// `cmd_serve` registers at startup; on the first successful engine
// load, the registry's `try_substitute_on_load` invokes
// `factory.try_construct(engine_dyn)` which returns a fully-wired
// `(Arc<Mutex<dyn KvCacheSpill>>, Arc<dyn EngineBindable>)` tuple.
// Mirrors `Gemma4DenseSpillFactory` at `gemma4_dense.rs:1591-1692`.

impl crate::serve::kv_persist::EngineBindable for TqPackedSpill {
    fn bind_engine(&self, engine_dyn: Arc<dyn std::any::Any + Send + Sync>) {
        // Try `Arc<Engine>` (production LoaderWrapper path).  Silent
        // no-op on type mismatch per the EngineBindable contract.
        if let Ok(engine_arc) = engine_dyn.downcast::<crate::serve::api::engine::Engine>() {
            // Cheap-clone Engine (Arc<EngineInner>); see engine_arc
            // field doc for the P0-bench-fix rationale.
            let engine: crate::serve::api::engine::Engine = (*engine_arc).clone();
            self.set_engine_arc(engine);
        }
        // Mismatch ⇒ drop type-erased Arc silently.
    }

    fn unbind_engine(&self) {
        self.clear_engine_arc();
    }
}

/// **Phase B-tq.4** — `FamilyHookFactory` impl for `TqPackedSpill`.
///
/// Carries the shape-only `TqPackedConfig` captured at `cmd_serve`
/// startup.  On `try_construct(engine_dyn)`:
///
///   1. Calls [`TqPackedSpill::try_from_engine_arc`] which downcasts
///      to `Arc<Engine>` and constructs a fully-wired spill on
///      success.
///   2. On `None` (type mismatch) → returns `None` (the registry's
///      caller leaves the prior stub registration in place).
///   3. On `Some(spill)` → wraps the spill in the
///      `(Arc<Mutex<dyn KvCacheSpill>>, Arc<dyn EngineBindable>)`
///      tuple expected by the `FamilyHookFactory` trait.  The same
///      spill instance is referenced by both ends of the tuple — so
///      a `bind_engine` call through the registry side mutates the
///      same engine slot that a `restore_block` call through the
///      spiller side reads.
pub struct TqPackedSpillFactory {
    cfg: TqPackedConfig,
}

impl TqPackedSpillFactory {
    /// Construct a factory carrying the supplied shape config.  The
    /// config is captured by value; subsequent factory invocations
    /// reuse the same shape (the loaded model's TQ-packed shape is
    /// immutable across evict/readmit cycles).
    pub fn new(cfg: TqPackedConfig) -> Self {
        Self { cfg }
    }
}

impl crate::serve::kv_persist::registry::FamilyHookFactory for TqPackedSpillFactory {
    fn try_construct(
        &self,
        engine_dyn: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Option<(
        Arc<std::sync::Mutex<dyn crate::serve::kv_persist::spiller::KvCacheSpill>>,
        Arc<dyn crate::serve::kv_persist::EngineBindable>,
    )> {
        // **ADR-017 §B-tq.4 iter-4** — prefer the live engine
        // descriptor over the `cmd_serve` fallback `cfg`.  The
        // fallback was a 2-layer `[sliding, global]` shape that
        // mis-shapes Gemma 4's actual layer pattern (most layers
        // sliding, every Nth global) — caused
        // `restore_block CodecErr` bails on `layer >= 1`.
        //
        // Downcast `engine_dyn` to `Arc<Engine>` to read the
        // descriptor, then fall back to `self.cfg` if the descriptor
        // isn't populated (HF2Q_TQ_KV=0 path or non-Gemma).
        let cfg_for_spill: TqPackedConfig = match engine_dyn
            .clone()
            .downcast::<crate::serve::api::engine::Engine>()
        {
            Ok(engine_arc) => {
                let descriptor = engine_arc.tq_packed_descriptor().cloned();
                drop(engine_arc); // release strong-count
                match descriptor {
                    Some(d) => TqPackedConfig {
                        num_layers: d.num_layers,
                        nkv_heads: d.nkv_heads,
                        head_dim: d.head_dim,
                        bits_per_coord: d.bits_per_coord,
                        scale: d.scale,
                        flags: d.flags,
                        block_tokens: d.block_tokens,
                    },
                    None => self.cfg.clone(),
                }
            }
            Err(_) => self.cfg.clone(),
        };

        // 1. Try to materialize a fully-wired spill from the engine
        //    using the per-layer-correct cfg.
        let spill = TqPackedSpill::try_from_engine_arc(cfg_for_spill.clone(), engine_dyn)?;

        // 2. Wrap in the dual-end tuple.  Both ends point at the
        //    SAME spill instance (Arc), so binding/unbinding through
        //    the registry side updates the engine_arc that the
        //    spiller side reads.  Mirrors `Gemma4DenseSpillFactory`'s
        //    spill_arc.clone() pattern at `gemma4_dense.rs:1641-1642`.
        //
        //    For TQ-packed the spiller-side instance is the same as
        //    the bindable-side instance (no separate dual-spill-
        //    instance dance like Gemma4Dense's path) because the
        //    TQ-packed engine_arc is the SOLE bridge — there's no
        //    EngineHandle backwards-compat path to maintain.
        let spill_arc = Arc::new(spill);
        let bindable: Arc<dyn crate::serve::kv_persist::EngineBindable> = spill_arc.clone();

        // 3. Build the spiller-side spill.  Different instance than
        //    the bindable-side because `KvCacheSpill::restore_block`
        //    takes `&mut self` (in-memory map insert), so the
        //    spiller's Mutex needs an owned spill.  The spiller's
        //    spill is freshly constructed via `new_with_engine`
        //    using a CLONE of the same engine — both spills route
        //    through the same worker thread.
        let spiller_engine = spill_arc
            .engine_arc
            .read()
            .ok()
            .and_then(|g| g.as_ref().cloned())?;
        // **B-tq.4 iter-4 fix**: spiller_side MUST use the same
        // descriptor-driven cfg as spill_arc.  Earlier code passed
        // `self.cfg.clone()` (the cmd_serve fallback) which mismatched
        // the bindable's cfg and caused `restore_block CodecErr` on
        // every layer >= 1 (because fallback cfg = [sliding, global]
        // pattern that doesn't match Gemma 4's actual layer mix).
        let spiller_side = TqPackedSpill::new_with_engine(cfg_for_spill, spiller_engine).ok()?;
        let kv_hook: Arc<std::sync::Mutex<dyn crate::serve::kv_persist::spiller::KvCacheSpill>> =
            Arc::new(std::sync::Mutex::new(spiller_side));

        Some((kv_hook, bindable))
    }
}
