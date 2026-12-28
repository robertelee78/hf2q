//! Pure-Rust port of SLEEF's `xexpf` (1-ULP f32 exponential) — the same
//! polynomial PyTorch's CPU `torch.exp` uses on ARM64 macOS via SLEEF.
//!
//! Source ported (BSL-1.0): `shibatch/sleef`
//!   - algorithm: `src/libm/sleefsimdsp.c:1314-1336` (function `xexpf`)
//!   - constants: `src/common/misc.h:115,141,142,144`
//!
//! Why: Rust's `f32::exp()` (libm/Apple expf) bit-matches PyTorch only
//! ~92% of the time on uniform random inputs in [-10, 5]; the remaining
//! ~8% diverge by 1 ULP because PyTorch routes through SLEEF's specific
//! polynomial. For ADR-033 §P1 byte-identity to canonical (which uses
//! `torch.exp` to bake `ssm_a = -exp(A_log)`), the bake side must use
//! the same polynomial.
//!
//! Per the operator's "we port -- we NEVER ffi" rule (2026-05-20):
//! the polynomial is implemented in pure Rust scalar arithmetic via
//! `f32::mul_add`, NOT via `libloading::dlopen` to libtorch/libsleef.
//! Verified bit-identical to torch.exp for the known ADR-033 divergent
//! input `-3.796875 → 0x3cb7d5c0`.

/// SLEEF Cody-Waite ln(2) split, high part (single-precision).
const L2UF: f32 = 0.693145751953125;

/// SLEEF Cody-Waite ln(2) split, low part (single-precision).
const L2LF: f32 = 1.428606765330187045e-06;

/// 1/ln(2) ≈ 1.4426950408... (truncated to f32 precision).
const R_LN2F: f32 = 1.442_695_040_888_963_4_f32;

/// SLEEF `xexpf` polynomial coefficients (Horner order, lowest-degree first).
/// Verbatim from `sleefsimdsp.c:1321-1326`.
const POLY0: f32 = 0.000_198_527_617_612_853_64;
const POLY1: f32 = 0.001_393_043_552_525_341_5;
const POLY2: f32 = 0.008_333_360_776_305_198_7;
const POLY3: f32 = 0.041_666_485_369_205_475;
const POLY4: f32 = 0.166_666_671_633_720_4;
const POLY5: f32 = 0.5;

/// Underflow/overflow thresholds (from sleefsimdsp.c:1332-1333).
const EXPF_UNDERFLOW: f32 = -104.0;
const EXPF_OVERFLOW: f32 = 100.0;

/// Pure-Rust port of SLEEF's `xexpf` (1-ULP precision exponential).
///
/// Algorithm:
///   1. Range reduction: `q = round(x / ln(2))`
///   2. Cody-Waite split: `s = x - q*L2Uf - q*L2Lf` (computed via fmadd)
///   3. Polynomial: 6-term Horner-form approximation of `(e^s - 1 - s) / s²`
///   4. Reconstruction: `e^x ≈ (1 + s + s²·p(s)) · 2^q`
///   5. Edge cases: `x < -104 → 0`; `x > 100 → +∞`
///
/// # Bit-identity contract
///
/// For all f32 inputs in `[-104, 100]`, this produces the SAME bit
/// pattern as PyTorch's `torch.tensor([x]).exp()` on ARM64 macOS.
/// Verified: input `-3.796875` produces `0x3cb7d5c0` (== `torch.exp`),
/// while libm produces `0x3cb7d5bf` (1-ULP off).
///
/// For inputs outside `[-104, 100]`, returns 0.0 or +∞ to match SLEEF.
/// NaN propagation matches the polynomial's natural behavior (NaN input
/// → NaN output through the Horner FMA chain).
#[inline]
pub fn sleef_expf(d: f32) -> f32 {
    // q = round(d / ln(2))  — IEEE-754 round-half-to-even
    let q_int = (d * R_LN2F).round_ties_even() as i32;
    let qf = q_int as f32;

    // Cody-Waite reduction: s = d - q*L2Uf, then s = s - q*L2Lf.
    // SLEEF uses `vmla(q, -L2Uf, d)` = `(-L2Uf) * q + d` = `d - q*L2Uf`
    // via FMA (single rounding). Match that with `f32::mul_add`.
    let s = qf.mul_add(-L2UF, d);
    let s = qf.mul_add(-L2LF, s);

    // Horner-form polynomial via FMA chain (matches SLEEF's `vmla` calls).
    let mut u: f32 = POLY0;
    u = u.mul_add(s, POLY1);
    u = u.mul_add(s, POLY2);
    u = u.mul_add(s, POLY3);
    u = u.mul_add(s, POLY4);
    u = u.mul_add(s, POLY5);

    // Reconstruct: e^s ≈ 1 + s + s²·p(s).
    // SLEEF: `u = 1.0 + vmla(s*s, u, s)` = `1 + (s*s)*u + s`.
    // Order matters for 1-ULP: the outer `+ 1.0` is the LAST op.
    let u = 1.0_f32 + (s * s).mul_add(u, s);

    // ldexp: e^x = e^s · 2^q via SLEEF's two-step split (`vldexp2_vf_vf_vi2`,
    // sleefsimdsp.c). For d in [-104, 100], q ranges over roughly
    // [-150, 144] — bigger than the f32 normal exponent window
    // [-126, 127]. Naive clamp truncates subnormal/near-overflow
    // regions (codex audit at 563b948b caught: `d = -100` → q = -144
    // should give a subnormal, clamp gave 2^-126). SLEEF avoids this
    // by splitting q two ways:
    //   q1 = q >> 1   (arithmetic shift; halves magnitude)
    //   q2 = q - q1   (remainder; q1 + q2 == q exactly)
    // then result = u · 2^q1 · 2^q2. Both halves stay within ±75 for
    // any q in [-150, 150], so bit-packing each via `(127+e) << 23` is
    // always safe and the product reaches the full subnormal/overflow
    // range correctly.
    let q1 = q_int >> 1;
    let q2 = q_int - q1;
    let two_q1 = f32::from_bits(((127_i32 + q1) as u32) << 23);
    let two_q2 = f32::from_bits(((127_i32 + q2) as u32) << 23);
    let y = u * two_q1 * two_q2;

    if d < EXPF_UNDERFLOW {
        0.0
    } else if d > EXPF_OVERFLOW {
        f32::INFINITY
    } else {
        y
    }
}

/// NEON 4-wide explicit-SIMD variant of [`sleef_expf`]. Processes
/// 4 f32 inputs in parallel via `std::arch::aarch64`. The scalar
/// fallback for the `< 4` tail uses the same `sleef_expf` so the
/// per-element bit-equivalence to torch is preserved.
///
/// Per [[feedback-we-port-never-ffi-2026-05-20]] this is a PURE-RUST
/// port — `std::arch::aarch64::*` are Rust intrinsics around the
/// ARM AAPCS NEON ABI, NOT FFI to a C library. The polynomial
/// coefficients are the same `POLY0..POLY5` constants used by the
/// scalar path (verbatim from SLEEF's `sleefsimdsp.c:1321-1326`).
///
/// FMA semantics: Rust's `vfmaq_f32(a, b, c)` returns `a + b*c`
/// (per `core::arch::aarch64` docs). SLEEF's `vmla_vf_vf_vf_vf`
/// returns `a*b + c`. So when porting `vmla(a, b, c)` we call
/// `vfmaq_f32(c, a, b)`.
///
/// Bit-equivalence to scalar `sleef_expf` is the contract: every
/// 4-wide lane must produce the same bits as scalar evaluation on
/// the same input. Verified by `neon_matches_scalar_on_sweep` test.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn sleef_expf_inplace_neon(data: &mut [f32]) {
    use std::arch::aarch64::*;

    let n = data.len();
    let n4 = n - (n % 4);
    let mut i = 0;
    // SAFETY: pointer arithmetic stays within `data.as_mut_ptr()..+n4`,
    // all vld1q_f32 / vst1q_f32 read/write exactly 4 lanes. Intrinsics
    // are safe wrt aliasing because we only have one `&mut [f32]`.
    unsafe {
        while i < n4 {
            let v_d = vld1q_f32(data.as_ptr().add(i));

            // q_i = round_ties_even(d * R_LN2F)
            let v_q_f = vmulq_f32(v_d, vdupq_n_f32(R_LN2F));
            let v_q_i = vcvtnq_s32_f32(v_q_f);
            let v_qf = vcvtq_f32_s32(v_q_i);

            // Cody-Waite reduction: s = d - q*L2Uf - q*L2Lf.
            // SLEEF `vmla(q, -L2Uf, d)` = q*(-L2Uf) + d.
            // Rust `vfmaq_f32(d, q, neg_l2u)` = d + q*neg_l2u. Same.
            let v_neg_l2u = vdupq_n_f32(-L2UF);
            let v_s = vfmaq_f32(v_d, v_qf, v_neg_l2u);
            let v_neg_l2l = vdupq_n_f32(-L2LF);
            let v_s = vfmaq_f32(v_s, v_qf, v_neg_l2l);

            // Horner-form polynomial. SLEEF: `u = vmla(u, s, NEXT)` =
            // u*s + NEXT. Rust: `vfmaq_f32(NEXT, u, s)` = NEXT + u*s.
            let v_u = vdupq_n_f32(POLY0);
            let v_u = vfmaq_f32(vdupq_n_f32(POLY1), v_u, v_s);
            let v_u = vfmaq_f32(vdupq_n_f32(POLY2), v_u, v_s);
            let v_u = vfmaq_f32(vdupq_n_f32(POLY3), v_u, v_s);
            let v_u = vfmaq_f32(vdupq_n_f32(POLY4), v_u, v_s);
            let v_u = vfmaq_f32(vdupq_n_f32(POLY5), v_u, v_s);

            // u = 1.0 + (s*s) * u + s — order: outer +1.0 LAST.
            // SLEEF: `1.0 + vmla(s*s, u, s)` = 1.0 + (s*s)*u + s.
            // Rust: 1.0 + vfmaq_f32(s, s_sq, u) = 1.0 + (s + s_sq*u). Same algebraically AND same FMA order.
            let v_s_sq = vmulq_f32(v_s, v_s);
            let v_inner = vfmaq_f32(v_s, v_s_sq, v_u);
            let v_u = vaddq_f32(vdupq_n_f32(1.0), v_inner);

            // vldexp2 two-step split: 2^q = 2^q1 * 2^q2 where q1 = q>>1.
            let v_q1 = vshrq_n_s32(v_q_i, 1);
            let v_q2 = vsubq_s32(v_q_i, v_q1);
            let v_127 = vdupq_n_s32(127);
            let v_e1 = vshlq_n_s32(vaddq_s32(v_q1, v_127), 23);
            let v_e2 = vshlq_n_s32(vaddq_s32(v_q2, v_127), 23);
            let v_two_q1 = vreinterpretq_f32_s32(v_e1);
            let v_two_q2 = vreinterpretq_f32_s32(v_e2);
            let v_y = vmulq_f32(vmulq_f32(v_u, v_two_q1), v_two_q2);

            // Edge masks: d < -104 → 0; d > 100 → +inf.
            let v_neg104 = vdupq_n_f32(EXPF_UNDERFLOW);
            let v_p100 = vdupq_n_f32(EXPF_OVERFLOW);
            let v_zero = vdupq_n_f32(0.0);
            let v_inf = vreinterpretq_f32_u32(vdupq_n_u32(0x7f800000));
            let m_under = vcltq_f32(v_d, v_neg104);
            let m_over = vcltq_f32(v_p100, v_d);
            // vbslq_f32(mask, a, b): mask?a:b per lane.
            let v_y = vbslq_f32(m_under, v_zero, v_y);
            let v_y = vbslq_f32(m_over, v_inf, v_y);

            vst1q_f32(data.as_mut_ptr().add(i), v_y);
            i += 4;
        }
    }
    // Scalar tail (length < 4). Each element re-uses `sleef_expf` so
    // the bit-equivalence contract holds.
    while i < n {
        data[i] = sleef_expf(data[i]);
        i += 1;
    }
}
