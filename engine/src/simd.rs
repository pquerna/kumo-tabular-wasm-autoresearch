//! Core math, WASM SIMD128, and `+relaxed-simd` kernels for Kumo-Tabular-Small.
//!
//! Implements in-place `Q8_BLK4` + `2u7` `QuantTile` (`i32x4_relaxed_dot_i8x16_i7x16_add`,
//! with `i16` parity fallback), pre-decoded FP16->FP32 `4out` dense kernels, head-major SDPA,
//! SIMD norms/nonlinearities, and portable scalar fallbacks for native `cargo test`.

use crate::layout::{MAX_ROWS, Q8Ref};

/// Convert IEEE-754 binary16 bits to f32.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: u32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Convert f32 to IEEE-754 binary16 bits using round-to-nearest-even,
/// preserving +/-0, subnormals, +/-inf, and NaNs.
#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp_bits = (bits >> 23) & 0xff;
    let frac = bits & 0x007f_ffff;
    if exp_bits == 0xff {
        return if frac == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((frac >> 13) as u16)
        };
    }
    let exp = (exp_bits as i32) - 127;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp >= -14 {
        let half_lsb = (frac >> 13) & 1;
        let rounded = frac + 0x0fff + half_lsb;
        if rounded >= 0x0080_0000 {
            let exp_f16 = (exp + 16) as u16;
            if exp_f16 >= 31 {
                return sign | 0x7c00;
            }
            return sign | (exp_f16 << 10);
        }
        return sign | (((exp + 15) as u16) << 10) | ((rounded >> 13) as u16);
    }
    if exp >= -25 {
        let shift = (-14 - exp + 13) as u32;
        let mant = frac | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let tie_mask = (1u32 << shift) - 1;
        let lsb = (mant >> shift) & 1;
        let rem = mant & tie_mask;
        let mut sub = (mant >> shift) as u16;
        if rem > half || (rem == half && lsb != 0) {
            sub += 1;
        }
        return sign | sub;
    }
    sign
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub unsafe fn f16x4_vec_to_f32x4(h_u16: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let h = u32x4_extend_low_u16x8(h_u16);
    let sign = i32x4_shl(v128_and(h, i32x4_splat(0x8000)), 16);
    let abs_h = v128_and(h, i32x4_splat(0x7fff));
    let norm = i32x4_add(i32x4_shl(abs_h, 13), i32x4_splat(0x3800_0000));
    let sub = f32x4_mul(
        f32x4_convert_i32x4(abs_h),
        f32x4_splat(1.0 / 16_777_216.0),
    );
    let norm_or_sub = v128_bitselect(sub, norm, i32x4_lt(abs_h, i32x4_splat(0x0400)));
    let inf_nan = i32x4_add(norm, i32x4_splat(0x3800_0000));
    let mag = v128_bitselect(inf_nan, norm_or_sub, i32x4_ge(abs_h, i32x4_splat(0x7c00)));
    v128_or(sign, mag)
}

#[inline]
pub fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    assert!(src.len() == dst.len());
    let n = src.len();
    let mut i = 0;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 4 <= n {
            let h = v128_load64_zero(sp.add(i).cast());
            v128_store(dp.add(i).cast(), f16x4_vec_to_f32x4(h));
            i += 4;
        }
    }
    while i < n {
        dst[i] = f16_to_f32(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn f32_to_f16_x4(v: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let sign = v128_and(u32x4_shr(v, 16), i32x4_splat(0x8000));
    let abs_bits = v128_and(v, i32x4_splat(0x7fff_ffff));
    // Normal & overflow path (exp >= -14, abs_bits >= 0x3880_0000)
    let half_lsb = v128_and(u32x4_shr(abs_bits, 13), i32x4_splat(1));
    let biased = i32x4_sub(abs_bits, i32x4_splat(0x3800_0000));
    let rounded = i32x4_add(biased, i32x4_add(i32x4_splat(0x0fff), half_lsb));
    let norm_h = i32x4_min(u32x4_shr(rounded, 13), i32x4_splat(0x7c00));
    // Subnormal & zero path (|x| < 2^-14): 0.5 + |x| rounds to nearest-even 2^-24 grid
    let sub_h = i32x4_sub(
        f32x4_add(abs_bits, f32x4_splat(0.5)),
        i32x4_splat(0x3f00_0000),
    );
    let nan_h = v128_or(
        i32x4_splat(0x7e00),
        v128_and(u32x4_shr(abs_bits, 13), i32x4_splat(0x03ff)),
    );
    let mag = v128_bitselect(
        sub_h,
        norm_h,
        i32x4_lt(abs_bits, i32x4_splat(0x3880_0000)),
    );
    let mag = v128_bitselect(nan_h, mag, i32x4_gt(abs_bits, i32x4_splat(0x7f80_0000)));
    v128_or(sign, mag)
}

#[inline]
pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    assert!(src.len() == dst.len());
    let n = src.len();
    let mut i = 0;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 8 <= n {
            let h0 = f32_to_f16_x4(v128_load(sp.add(i).cast()));
            let h1 = f32_to_f16_x4(v128_load(sp.add(i + 4).cast()));
            v128_store(dp.add(i).cast(), u16x8_narrow_i32x4(h0, h1));
            i += 8;
        }
        if i + 4 <= n {
            let h0 = f32_to_f16_x4(v128_load(sp.add(i).cast()));
            let packed = u16x8_narrow_i32x4(h0, h0);
            *(dp.add(i) as *mut u64) = i64x2_extract_lane::<0>(packed) as u64;
            i += 4;
        }
    }
    while i < n {
        dst[i] = f32_to_f16(src[i]);
        i += 1;
    }
}

#[inline(always)]
pub fn read_f32_slice(weights: &[u8], off: usize, len: usize) -> &[f32] {
    let bytes = &weights[off..off + len * 4];
    debug_assert_eq!(bytes.as_ptr() as usize % 4, 0);
    unsafe { core::slice::from_raw_parts(bytes.as_ptr() as *const f32, len) }
}

#[inline(always)]
pub fn read_u16_slice(weights: &[u8], off: usize, len: usize) -> &[u16] {
    let bytes = &weights[off..off + len * 2];
    debug_assert_eq!(bytes.as_ptr() as usize % 2, 0);
    unsafe { core::slice::from_raw_parts(bytes.as_ptr() as *const u16, len) }
}

#[inline(always)]
pub fn read_i8_slice(weights: &[u8], off: usize, len: usize) -> &[i8] {
    let bytes = &weights[off..off + len];
    unsafe { core::slice::from_raw_parts(bytes.as_ptr() as *const i8, len) }
}

/// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
#[inline(always)]
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erff_accurate(x * core::f32::consts::FRAC_1_SQRT_2))
}

/// Abramowitz & Stegun 7.1.26 erf(x) (max error < 1.5e-7, matches f32 erf).
#[inline(always)]
fn erff_accurate(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Portable scalar exp(x) for x <= 0 matching `fast_exp_neg_x4` (max rel err < 3e-7 on [-87.33654, 0]).
#[inline(always)]
pub fn fast_exp_neg_scalar(x: f32) -> f32 {
    const MIN_V: f32 = -87.33654;
    if !(x > MIN_V) {
        return 0.0;
    }
    let log2e = 1.442_695_040_888_963_4f32;
    let n_f = (x * log2e).round_ties_even();
    let r = n_f.mul_add(2.121_944_4e-4, n_f.mul_add(-0.693_359_375, x));
    let mut p = 1.987_569_1e-4f32;
    p = p.mul_add(r, 1.398_199_95e-3);
    p = p.mul_add(r, 8.333_452e-3);
    p = p.mul_add(r, 4.166_579_6e-2);
    p = p.mul_add(r, 1.666_666_6e-1);
    p = p.mul_add(r, 5.0e-1);
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);
    let pow2 = f32::from_bits(((n_f + 12583039.0).to_bits()) << 23);
    p * pow2
}

/// Fast SIMD exp(x) for x <= 0: max rel error < 3e-7 on [-87.33654, 0], exact 1.0 at 0.0, 0.0 for x <= -87.33654.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn fast_exp_neg_x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let min_v = f32x4_splat(-87.33654);
    let clamped = f32x4_pmax(min_v, x);
    let log2e = f32x4_splat(1.442_695_040_888_963_4);
    let n_f = f32x4_nearest(f32x4_mul(clamped, log2e));
    let r = f32x4_relaxed_madd(
        n_f,
        f32x4_splat(2.121_944_4e-4),
        f32x4_relaxed_madd(n_f, f32x4_splat(-0.693_359_375), clamped),
    );
    let mut p = f32x4_splat(1.987_569_1e-4);
    p = f32x4_relaxed_madd(p, r, f32x4_splat(1.398_199_95e-3));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(8.333_452e-3));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(4.166_579_6e-2));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(1.666_666_6e-1));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(5.0e-1));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(1.0));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(1.0));
    let pow2 = i32x4_shl(f32x4_add(n_f, f32x4_splat(12583039.0)), 23);
    let res = f32x4_mul(p, pow2);
    v128_and(res, f32x4_gt(x, min_v))
}

/// Fast portable scalar GELU matching `gelu_x4` (2-piece Chebyshev erf(x/sqrt(2)) on [0,2) and [2,5.5), max err 6.6e-5).
#[inline(always)]
pub fn gelu_approx(x: f32) -> f32 {
    let ax = x.abs();
    let erf_ax = if ax >= 5.5 {
        1.0f32
    } else if ax < 2.0 {
        let u = ax * ax;
        let mut p = -8.387_723e-6f32;
        p = p.mul_add(u, 1.904_199_1e-4);
        p = p.mul_add(u, -2.296_800_3e-3);
        p = p.mul_add(u, 1.987_693_4e-2);
        p = p.mul_add(u, -1.329_571_5e-1);
        p = p.mul_add(u, 7.978_832_5e-1);
        ax * p
    } else {
        let mut p = -2.261_668_4e-4f32;
        p = p.mul_add(ax, 5.965_869e-3);
        p = p.mul_add(ax, -6.544_758e-2);
        p = p.mul_add(ax, 3.825_995e-1);
        p = p.mul_add(ax, -1.258_579_4e0);
        p = p.mul_add(ax, 2.212_016e0);
        p = p.mul_add(ax, -6.252_967e-1);
        p
    };
    let erf_u = erf_ax.copysign(x);
    0.5 * x * (1.0 + erf_u)
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn gelu_x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let ax = f32x4_abs(x);
    let u = f32x4_mul(ax, ax);
    let mut p1 = f32x4_splat(-8.387_723e-6);
    p1 = f32x4_relaxed_madd(p1, u, f32x4_splat(1.904_199_1e-4));
    p1 = f32x4_relaxed_madd(p1, u, f32x4_splat(-2.296_800_3e-3));
    p1 = f32x4_relaxed_madd(p1, u, f32x4_splat(1.987_693_4e-2));
    p1 = f32x4_relaxed_madd(p1, u, f32x4_splat(-1.329_571_5e-1));
    p1 = f32x4_relaxed_madd(p1, u, f32x4_splat(7.978_832_5e-1));
    let erf1 = f32x4_mul(ax, p1);

    let mut p2 = f32x4_splat(-2.261_668_4e-4);
    p2 = f32x4_relaxed_madd(p2, ax, f32x4_splat(5.965_869e-3));
    p2 = f32x4_relaxed_madd(p2, ax, f32x4_splat(-6.544_758e-2));
    p2 = f32x4_relaxed_madd(p2, ax, f32x4_splat(3.825_995e-1));
    p2 = f32x4_relaxed_madd(p2, ax, f32x4_splat(-1.258_579_4e0));
    p2 = f32x4_relaxed_madd(p2, ax, f32x4_splat(2.212_016e0));
    p2 = f32x4_relaxed_madd(p2, ax, f32x4_splat(-6.252_967e-1));

    let one = f32x4_splat(1.0);
    let erf_mid = v128_bitselect(erf1, p2, f32x4_lt(ax, f32x4_splat(2.0)));
    let erf_ax = v128_bitselect(one, erf_mid, f32x4_ge(ax, f32x4_splat(5.5)));
    let sign_x = v128_and(x, i32x4_splat(i32::MIN));
    let erf_u = v128_or(erf_ax, sign_x);
    f32x4_mul(f32x4_mul(f32x4_splat(0.5), x), f32x4_add(one, erf_u))
}

#[inline(never)]
pub fn gelu_inplace(x: &mut [f32]) {
    let n = x.len();
    let mut i = 0;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let xp = x.as_mut_ptr();
        while i + 4 <= n {
            let v = gelu_x4(v128_load(xp.add(i).cast()));
            v128_store(xp.add(i).cast(), v);
            i += 4;
        }
    }
    while i < n {
        x[i] = gelu_approx(x[i]);
        i += 1;
    }
}

/// Portable scalar tanh(x) matching `tanh_x4`.
#[inline(always)]
pub fn tanh_approx(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let ax = x.abs();
    let mag = if ax < 0.125 {
        let x2 = ax * ax;
        let p = (-17.0f32 / 315.0)
            .mul_add(x2, 2.0 / 15.0)
            .mul_add(x2, -1.0 / 3.0);
        (ax * x2).mul_add(p, ax)
    } else {
        let e = fast_exp_neg_scalar(-2.0 * ax);
        (1.0 - e) / (1.0 + e)
    };
    mag.copysign(x)
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn tanh_x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let abs_x = f32x4_abs(x);
    let sign_x = v128_and(x, i32x4_splat(i32::MIN));
    let one = f32x4_splat(1.0);
    let e = fast_exp_neg_x4(f32x4_mul(f32x4_splat(-2.0), abs_x));
    let large = f32x4_div(f32x4_sub(one, e), f32x4_add(one, e));
    let x2 = f32x4_mul(abs_x, abs_x);
    let mut p = f32x4_splat(-17.0 / 315.0);
    p = f32x4_relaxed_madd(p, x2, f32x4_splat(2.0 / 15.0));
    p = f32x4_relaxed_madd(p, x2, f32x4_splat(-1.0 / 3.0));
    let small = f32x4_relaxed_madd(f32x4_mul(abs_x, x2), p, abs_x);
    let mag = v128_bitselect(small, large, f32x4_lt(abs_x, f32x4_splat(0.125)));
    v128_or(v128_or(sign_x, mag), f32x4_ne(x, x))
}

#[inline(never)]
pub fn apply_gated_log_scale_head(q_head: &mut [f32], g_out: &[f32], ls: f32) {
    assert!(q_head.len() == g_out.len());
    let n = q_head.len();
    let mut i = 0;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let qp = q_head.as_mut_ptr();
        let gp = g_out.as_ptr();
        let ls_v = f32x4_splat(ls);
        let one = f32x4_splat(1.0);
        while i + 4 <= n {
            let q0 = v128_load(qp.add(i).cast());
            let g0 = tanh_x4(v128_load(gp.add(i).cast()));
            v128_store(
                qp.add(i).cast(),
                f32x4_mul(f32x4_mul(q0, ls_v), f32x4_add(one, g0)),
            );
            i += 4;
        }
    }
    while i < n {
        q_head[i] = q_head[i] * ls * (1.0 + tanh_approx(g_out[i]));
        i += 1;
    }
}

/// Portable scalar `(sin(x), cos(x))` matching `sincos_x4` (3-stage Cody-Waite for |x| <= 8192).
#[inline(always)]
pub fn sincos_approx(x: f32) -> (f32, f32) {
    if !(x.abs() <= 8192.0) {
        return x.sin_cos();
    }
    const DP1: f32 = 1.5703125;
    const DP2: f32 = 4.837512969970703e-4;
    const DP3: f32 = 7.549789948768648e-8;
    let q_f = (x * core::f32::consts::FRAC_2_PI).round_ties_even();
    let q = q_f as i32;
    let y = q_f.mul_add(-DP3, q_f.mul_add(-DP2, q_f.mul_add(-DP1, x)));
    let y2 = y * y;
    let y3 = y2 * y;
    let s_poly = (-1.9515295891e-4f32)
        .mul_add(y2, 8.3321608736e-3)
        .mul_add(y2, -1.6666654611e-1);
    let sin_y = s_poly.mul_add(y3, y);
    let c_poly = (2.443315711809948e-5f32)
        .mul_add(y2, -1.388731625493765e-3)
        .mul_add(y2, 4.166664568298827e-2);
    let cos_y = (y2 * y2).mul_add(c_poly, (-0.5f32).mul_add(y2, 1.0));
    let (s_raw, c_raw) = if (q & 1) != 0 {
        (cos_y, sin_y)
    } else {
        (sin_y, cos_y)
    };
    let s = if (q & 2) != 0 { -s_raw } else { s_raw };
    let c = if ((q + 1) & 2) != 0 { -c_raw } else { c_raw };
    (s, c)
}

#[cfg(target_arch = "wasm32")]
#[cold]
#[inline(never)]
fn sincos_x4_fallback(x: core::arch::wasm32::v128) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use core::arch::wasm32::*;
    let (s0, c0) = f32x4_extract_lane::<0>(x).sin_cos();
    let (s1, c1) = f32x4_extract_lane::<1>(x).sin_cos();
    let (s2, c2) = f32x4_extract_lane::<2>(x).sin_cos();
    let (s3, c3) = f32x4_extract_lane::<3>(x).sin_cos();
    (f32x4(s0, s1, s2, s3), f32x4(c0, c1, c2, c3))
}

#[cfg(target_arch = "wasm32")]
#[cold]
#[inline(never)]
unsafe fn sincos_4_fallback_to_ptrs(
    x0: f32,
    x1: f32,
    x2: f32,
    x3: f32,
    s_dst: *mut f32,
    c_dst: *mut f32,
) {
    let (s0, c0) = x0.sin_cos();
    let (s1, c1) = x1.sin_cos();
    let (s2, c2) = x2.sin_cos();
    let (s3, c3) = x3.sin_cos();
    unsafe {
        *s_dst = s0;
        *s_dst.add(1) = s1;
        *s_dst.add(2) = s2;
        *s_dst.add(3) = s3;
        *c_dst = c0;
        *c_dst.add(1) = c1;
        *c_dst.add(2) = c2;
        *c_dst.add(3) = c3;
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn sincos_x4_fast(x: core::arch::wasm32::v128) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use core::arch::wasm32::*;
    const DP1: f32 = 1.5703125;
    const DP2: f32 = 4.837512969970703e-4;
    const DP3: f32 = 7.549789948768648e-8;
    let q_f = f32x4_nearest(f32x4_mul(x, f32x4_splat(core::f32::consts::FRAC_2_PI)));
    let q = i32x4_trunc_sat_f32x4(q_f);
    let y = f32x4_relaxed_nmadd(
        q_f,
        f32x4_splat(DP3),
        f32x4_relaxed_nmadd(
            q_f,
            f32x4_splat(DP2),
            f32x4_relaxed_nmadd(q_f, f32x4_splat(DP1), x),
        ),
    );
    let y2 = f32x4_mul(y, y);
    let y3 = f32x4_mul(y2, y);
    let mut s_poly = f32x4_splat(-1.9515295891e-4);
    s_poly = f32x4_relaxed_madd(s_poly, y2, f32x4_splat(8.3321608736e-3));
    s_poly = f32x4_relaxed_madd(s_poly, y2, f32x4_splat(-1.6666654611e-1));
    let sin_y = f32x4_relaxed_madd(s_poly, y3, y);

    let mut c_poly = f32x4_splat(2.443315711809948e-5);
    c_poly = f32x4_relaxed_madd(c_poly, y2, f32x4_splat(-1.388731625493765e-3));
    c_poly = f32x4_relaxed_madd(c_poly, y2, f32x4_splat(4.166664568298827e-2));
    let cos_y = f32x4_relaxed_madd(
        f32x4_mul(y2, y2),
        c_poly,
        f32x4_relaxed_madd(f32x4_splat(-0.5), y2, f32x4_splat(1.0)),
    );

    let swap = i32x4_ne(v128_and(q, i32x4_splat(1)), i32x4_splat(0));
    let sin_raw = v128_bitselect(cos_y, sin_y, swap);
    let cos_raw = v128_bitselect(sin_y, cos_y, swap);
    let sin_sign = i32x4_shl(v128_and(q, i32x4_splat(2)), 30);
    let cos_sign = i32x4_shl(
        v128_and(i32x4_add(q, i32x4_splat(1)), i32x4_splat(2)),
        30,
    );
    (v128_xor(sin_raw, sin_sign), v128_xor(cos_raw, cos_sign))
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn sincos_x4(x: core::arch::wasm32::v128) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use core::arch::wasm32::*;
    if i32x4_bitmask(f32x4_le(f32x4_abs(x), f32x4_splat(8192.0))) != 15 {
        return sincos_x4_fallback(x);
    }
    sincos_x4_fast(x)
}

#[inline(never)]
pub fn cell_embed_sincos(
    x_in: &[f32],
    n_cols: usize,
    idx_c: usize,
    r_total: usize,
    imp: f32,
    freq: &[f32],
    phi_batch: &mut [f32],
) {
    let n_f = freq.len();
    debug_assert!(n_f % 4 == 0 && phi_batch.len() >= r_total * (2 * n_f));
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let fp = freq.as_ptr();
        let pp = phi_batch.as_mut_ptr();
        let xp = x_in.as_ptr();
        for r in 0..r_total {
            let raw_v = *xp.add(r * n_cols + idx_c);
            let xv = if raw_v.is_nan() { imp } else { raw_v };
            let xv_v = f32x4_splat(xv);
            let phi = pp.add(r * (2 * n_f));
            let mut f = 0;
            while f + 4 <= n_f {
                let arg = f32x4_mul(xv_v, v128_load(fp.add(f).cast()));
                if i32x4_bitmask(f32x4_le(f32x4_abs(arg), f32x4_splat(8192.0))) != 15 {
                    sincos_4_fallback_to_ptrs(
                        f32x4_extract_lane::<0>(arg),
                        f32x4_extract_lane::<1>(arg),
                        f32x4_extract_lane::<2>(arg),
                        f32x4_extract_lane::<3>(arg),
                        phi.add(f),
                        phi.add(n_f + f),
                    );
                } else {
                    let (s, cs) = sincos_x4_fast(arg);
                    v128_store(phi.add(f).cast(), s);
                    v128_store(phi.add(n_f + f).cast(), cs);
                }
                f += 4;
            }
        }
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        for r in 0..r_total {
            let raw_v = x_in[r * n_cols + idx_c];
            let xv = if raw_v.is_nan() { imp } else { raw_v };
            let phi = &mut phi_batch[r * (2 * n_f)..(r + 1) * (2 * n_f)];
            for f in 0..n_f {
                let (s, cs) = sincos_approx(xv * freq[f]);
                phi[f] = s;
                phi[n_f + f] = cs;
            }
        }
    }
}

#[inline(always)]
pub fn add_slice(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    debug_assert_eq!(n, src.len());
    let mut i = 0;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        while i + 16 <= n {
            v128_store(dp.add(i).cast(), f32x4_add(v128_load(dp.add(i).cast()), v128_load(sp.add(i).cast())));
            v128_store(dp.add(i + 4).cast(), f32x4_add(v128_load(dp.add(i + 4).cast()), v128_load(sp.add(i + 4).cast())));
            v128_store(dp.add(i + 8).cast(), f32x4_add(v128_load(dp.add(i + 8).cast()), v128_load(sp.add(i + 8).cast())));
            v128_store(dp.add(i + 12).cast(), f32x4_add(v128_load(dp.add(i + 12).cast()), v128_load(sp.add(i + 12).cast())));
            i += 16;
        }
        while i + 4 <= n {
            v128_store(dp.add(i).cast(), f32x4_add(v128_load(dp.add(i).cast()), v128_load(sp.add(i).cast())));
            i += 4;
        }
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

#[inline(always)]
pub fn add_scaled_slice(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len();
    debug_assert_eq!(n, src.len());
    let mut i = 0;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let sc = f32x4_splat(scale);
        while i + 16 <= n {
            v128_store(dp.add(i).cast(), f32x4_relaxed_madd(v128_load(sp.add(i).cast()), sc, v128_load(dp.add(i).cast())));
            v128_store(dp.add(i + 4).cast(), f32x4_relaxed_madd(v128_load(sp.add(i + 4).cast()), sc, v128_load(dp.add(i + 4).cast())));
            v128_store(dp.add(i + 8).cast(), f32x4_relaxed_madd(v128_load(sp.add(i + 8).cast()), sc, v128_load(dp.add(i + 8).cast())));
            v128_store(dp.add(i + 12).cast(), f32x4_relaxed_madd(v128_load(sp.add(i + 12).cast()), sc, v128_load(dp.add(i + 12).cast())));
            i += 16;
        }
        while i + 4 <= n {
            v128_store(dp.add(i).cast(), f32x4_relaxed_madd(v128_load(sp.add(i).cast()), sc, v128_load(dp.add(i).cast())));
            i += 4;
        }
    }
    while i < n {
        dst[i] += src[i] * scale;
        i += 1;
    }
}

/// RMSNorm with affine weight: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i].
#[inline]
pub fn rms_norm_affine(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert!(w.len() >= n && out.len() >= n);
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        let op = out.as_mut_ptr();
        let mut s0 = f32x4_splat(0.0);
        let mut s1 = f32x4_splat(0.0);
        let mut i = 0;
        while i + 8 <= n {
            let v0 = v128_load(xp.add(i).cast());
            let v1 = v128_load(xp.add(i + 4).cast());
            s0 = f32x4_relaxed_madd(v0, v0, s0);
            s1 = f32x4_relaxed_madd(v1, v1, s1);
            i += 8;
        }
        while i + 4 <= n {
            let v0 = v128_load(xp.add(i).cast());
            s0 = f32x4_relaxed_madd(v0, v0, s0);
            i += 4;
        }
        let sv = f32x4_add(s0, s1);
        let mut ss = (f32x4_extract_lane::<0>(sv) + f32x4_extract_lane::<1>(sv))
            + (f32x4_extract_lane::<2>(sv) + f32x4_extract_lane::<3>(sv));
        while i < n {
            let v = *xp.add(i);
            ss += v * v;
            i += 1;
        }
        let inv = 1.0 / (ss / n as f32 + eps).sqrt();
        let inv_v = f32x4_splat(inv);
        let mut j = 0;
        while j + 8 <= n {
            v128_store(
                op.add(j).cast(),
                f32x4_mul(f32x4_mul(v128_load(xp.add(j).cast()), inv_v), v128_load(wp.add(j).cast())),
            );
            v128_store(
                op.add(j + 4).cast(),
                f32x4_mul(f32x4_mul(v128_load(xp.add(j + 4).cast()), inv_v), v128_load(wp.add(j + 4).cast())),
            );
            j += 8;
        }
        while j + 4 <= n {
            v128_store(
                op.add(j).cast(),
                f32x4_mul(f32x4_mul(v128_load(xp.add(j).cast()), inv_v), v128_load(wp.add(j).cast())),
            );
            j += 4;
        }
        while j < n {
            *op.add(j) = *xp.add(j) * inv * *wp.add(j);
            j += 1;
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv = 1.0 / (ss / n as f32 + eps).sqrt();
        for idx in 0..n {
            out[idx] = x[idx] * inv * w[idx];
        }
    }
}

/// RMSNorm in-place without affine weight: x[i] *= rsqrt(mean(x^2) + eps).
#[inline]
pub fn rms_norm_inplace_no_affine(x: &mut [f32], eps: f32) {
    let n = x.len();
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let xp = x.as_mut_ptr();
        let mut s0 = f32x4_splat(0.0);
        let mut s1 = f32x4_splat(0.0);
        let mut i = 0;
        while i + 8 <= n {
            let v0 = v128_load(xp.add(i).cast());
            let v1 = v128_load(xp.add(i + 4).cast());
            s0 = f32x4_relaxed_madd(v0, v0, s0);
            s1 = f32x4_relaxed_madd(v1, v1, s1);
            i += 8;
        }
        while i + 4 <= n {
            let v0 = v128_load(xp.add(i).cast());
            s0 = f32x4_relaxed_madd(v0, v0, s0);
            i += 4;
        }
        let sv = f32x4_add(s0, s1);
        let mut ss = (f32x4_extract_lane::<0>(sv) + f32x4_extract_lane::<1>(sv))
            + (f32x4_extract_lane::<2>(sv) + f32x4_extract_lane::<3>(sv));
        while i < n {
            let v = *xp.add(i);
            ss += v * v;
            i += 1;
        }
        let inv = 1.0 / (ss / n as f32 + eps).sqrt();
        let inv_v = f32x4_splat(inv);
        let mut j = 0;
        while j + 8 <= n {
            v128_store(xp.add(j).cast(), f32x4_mul(v128_load(xp.add(j).cast()), inv_v));
            v128_store(xp.add(j + 4).cast(), f32x4_mul(v128_load(xp.add(j + 4).cast()), inv_v));
            j += 8;
        }
        while j + 4 <= n {
            v128_store(xp.add(j).cast(), f32x4_mul(v128_load(xp.add(j).cast()), inv_v));
            j += 4;
        }
        while j < n {
            *xp.add(j) *= inv;
            j += 1;
        }
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut ss = 0.0f32;
        for &v in x.iter() {
            ss += v * v;
        }
        let inv = 1.0 / (ss / n as f32 + eps).sqrt();
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

/// FP16 linear layer: out[o] = bias[o] + sum_i W_f16[o, i] * x[i] (bias optional).
pub fn linear_f16(
    x: &[f32],
    weights: &[u8],
    w_off: usize,
    b_off: Option<usize>,
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) {
    let w_u16 = read_u16_slice(weights, w_off, out_dim * in_dim);
    let bias = b_off.map(|bo| read_f32_slice(weights, bo, out_dim));
    for o in 0..out_dim {
        let row = &w_u16[o * in_dim..(o + 1) * in_dim];
        let mut acc = bias.map_or(0.0f32, |b| b[o]);
        for i in 0..in_dim {
            acc += f16_to_f32(row[i]) * x[i];
        }
        out[o] = acc;
    }
}

/// Q8_G64 dot product: int8 weights x f32 activations using WASM SIMD128.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn q8_dot_row_f32_simd(w_q: *const i8, w_s: *const u16, x: *const f32, ng: usize) -> f32 {
    use core::arch::wasm32::*;
    let mut acc = f32x4_splat(0.0);
    for g in 0..ng {
        let base = g * 64;
        let mut gsum = f32x4_splat(0.0);
        for blk in 0..4 {
            let off = base + blk * 16;
            let wv = unsafe { v128_load(w_q.add(off) as *const v128) };
            let w_lo16 = i16x8_extend_low_i8x16(wv);
            let w_hi16 = i16x8_extend_high_i8x16(wv);

            let w0 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(w_lo16));
            let w1 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(w_lo16));
            let w2 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(w_hi16));
            let w3 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(w_hi16));

            let x0 = unsafe { v128_load(x.add(off) as *const v128) };
            let x1 = unsafe { v128_load(x.add(off + 4) as *const v128) };
            let x2 = unsafe { v128_load(x.add(off + 8) as *const v128) };
            let x3 = unsafe { v128_load(x.add(off + 12) as *const v128) };

            gsum = f32x4_add(gsum, f32x4_mul(w0, x0));
            gsum = f32x4_add(gsum, f32x4_mul(w1, x1));
            gsum = f32x4_add(gsum, f32x4_mul(w2, x2));
            gsum = f32x4_add(gsum, f32x4_mul(w3, x3));
        }
        let s = f32x4_splat(f16_to_f32(unsafe { *w_s.add(g) }));
        acc = f32x4_add(acc, f32x4_mul(gsum, s));
    }
    f32x4_extract_lane::<0>(acc)
        + f32x4_extract_lane::<1>(acc)
        + f32x4_extract_lane::<2>(acc)
        + f32x4_extract_lane::<3>(acc)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn q8_dot_row_f32_scalar(w_q: &[i8], w_s: &[u16], x: &[f32], ng: usize) -> f32 {
    let mut acc = 0.0f32;
    for g in 0..ng {
        let base = g * 64;
        let mut gsum = 0.0f32;
        for k in 0..64 {
            gsum += (w_q[base + k] as f32) * x[base + k];
        }
        acc += gsum * f16_to_f32(w_s[g]);
    }
    acc
}

/// Q8_G64 linear layer: out[o] = bias[o] + sum_i W_q8[o, i] * x[i] (or accumulate if `add_to_out`).
pub fn linear_q8_g64(
    x: &[f32],
    weights: &[u8],
    w_ref: Q8Ref,
    b_off: usize,
    out: &mut [f32],
    add_to_out: bool,
) {
    let rows = w_ref.rows;
    let cols = w_ref.cols;
    let ng = cols / 64;

    let w_scales = read_u16_slice(weights, w_ref.scales_off, rows * ng);
    let w_data = read_i8_slice(weights, w_ref.data_off, rows * cols);
    let bias = read_f32_slice(weights, b_off, rows);

    for o in 0..rows {
        let dot = {
            #[cfg(target_arch = "wasm32")]
            unsafe {
                q8_dot_row_f32_simd(
                    w_data.as_ptr().add(o * cols),
                    w_scales.as_ptr().add(o * ng),
                    x.as_ptr(),
                    ng,
                )
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                q8_dot_row_f32_scalar(
                    &w_data[o * cols..(o + 1) * cols],
                    &w_scales[o * ng..(o + 1) * ng],
                    x,
                    ng,
                )
            }
        };
        if add_to_out {
            out[o] += dot + bias[o];
        } else {
            out[o] = dot + bias[o];
        }
    }
}

/// Q8_G64 linear slice (rows `row_start..row_start+row_count` of `w_ref`).
pub fn linear_q8_g64_slice_f32(
    x: &[f32],
    weights: &[u8],
    w_ref: Q8Ref,
    b_off: usize,
    row_start: usize,
    row_count: usize,
    out: &mut [f32],
) {
    let cols = w_ref.cols;
    let ng = cols / 64;
    let w_scales = read_u16_slice(weights, w_ref.scales_off, w_ref.rows * ng);
    let w_data = read_i8_slice(weights, w_ref.data_off, w_ref.rows * cols);
    let bias = read_f32_slice(weights, b_off, w_ref.rows);

    for r in 0..row_count {
        let o = row_start + r;
        let dot = {
            #[cfg(target_arch = "wasm32")]
            unsafe {
                q8_dot_row_f32_simd(
                    w_data.as_ptr().add(o * cols),
                    w_scales.as_ptr().add(o * ng),
                    x.as_ptr(),
                    ng,
                )
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                q8_dot_row_f32_scalar(
                    &w_data[o * cols..(o + 1) * cols],
                    &w_scales[o * ng..(o + 1) * ng],
                    x,
                    ng,
                )
            }
        };
        out[r] = dot + bias[o];
    }
}

/// Apply precomputed split-half RoPE (d_head = 32, half = 16) in-place to `[num_heads, 32]`.
/// `cos_t` and `sin_t` must have length `>= 16`.
#[inline]
pub fn apply_rope_split_half_32_precomp(
    vec: &mut [f32],
    cos_t: &[f32],
    sin_t: &[f32],
    num_heads: usize,
) {
    assert!(cos_t.len() >= 16 && sin_t.len() >= 16 && vec.len() >= num_heads * 32);
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let cp = cos_t.as_ptr();
        let sp = sin_t.as_ptr();
        let c0 = v128_load(cp.cast());
        let c1 = v128_load(cp.add(4).cast());
        let c2 = v128_load(cp.add(8).cast());
        let c3 = v128_load(cp.add(12).cast());
        let s0 = v128_load(sp.cast());
        let s1 = v128_load(sp.add(4).cast());
        let s2 = v128_load(sp.add(8).cast());
        let s3 = v128_load(sp.add(12).cast());

        let base_ptr = vec.as_mut_ptr();
        for h in 0..num_heads {
            let hp = base_ptr.add(h * 32);
            macro_rules! rot4 {
                ($off:expr, $c:expr, $s:expr) => {{
                    let x1 = v128_load(hp.add($off).cast());
                    let x2 = v128_load(hp.add($off + 16).cast());
                    v128_store(
                        hp.add($off).cast(),
                        f32x4_relaxed_nmadd(x2, $s, f32x4_mul(x1, $c)),
                    );
                    v128_store(
                        hp.add($off + 16).cast(),
                        f32x4_relaxed_madd(x1, $s, f32x4_mul(x2, $c)),
                    );
                }};
            }
            rot4!(0, c0, s0);
            rot4!(4, c1, s1);
            rot4!(8, c2, s2);
            rot4!(12, c3, s3);
        }
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        for h in 0..num_heads {
            let base = h * 32;
            for k in 0..16 {
                let x1 = vec[base + k];
                let x2 = vec[base + 16 + k];
                vec[base + k] = x1 * cos_t[k] - x2 * sin_t[k];
                vec[base + 16 + k] = x2 * cos_t[k] + x1 * sin_t[k];
            }
        }
    }
}

/// Apply split-half RoPE (theta = 100_000, d_head = 32) in-place to a token's heads `[H, 32]`.
#[inline]
pub fn apply_rope_split_half_32(vec: &mut [f32], pos: usize, num_heads: usize) {
    let mut cos_t = [0.0f32; 16];
    let mut sin_t = [0.0f32; 16];
    let p = pos as f32;
    for k in 0..16 {
        let inv_freq = 1.0f32 / (100_000.0f32).powf((2 * k) as f32 / 32.0);
        let ang = p * inv_freq;
        sin_t[k] = ang.sin();
        cos_t[k] = ang.cos();
    }
    for h in 0..num_heads {
        let base = h * 32;
        for k in 0..16 {
            let x1 = vec[base + k];
            let x2 = vec[base + 16 + k];
            vec[base + k] = x1 * cos_t[k] - x2 * sin_t[k];
            vec[base + 16 + k] = x2 * cos_t[k] + x1 * sin_t[k];
        }
    }
}

// ============================================================================
// Milestone 2 Kernels: QuantTile, Q8_BLK4 (2u7 + i16), FP16 & FP32 4out
// ============================================================================

pub const TILE: usize = 64;
pub const QT_GRP_STRIDE: usize = (TILE + 1) * 64; // 4160 i16s = 8320 B (0x2080)
pub const MAX_Q8_IN: usize = 1024;

pub struct QuantTile {
    pub vals: Vec<i16>,
    pub scales: [f32; TILE + 4],
}

impl QuantTile {
    pub fn new() -> Self {
        Self {
            vals: vec![0i16; (MAX_Q8_IN / 64) * QT_GRP_STRIDE],
            scales: [0.0; TILE + 4],
        }
    }

    #[inline(never)]
    pub fn prepare_u7(&mut self, in_dim: usize, x: &[f32], n: usize) {
        assert!(in_dim % 64 == 0 && in_dim <= MAX_Q8_IN && n <= TILE && x.len() >= n * in_dim);
        let ng = in_dim >> 6;
        #[cfg(target_arch = "wasm32")]
        {
            use core::arch::wasm32::*;
            for t in 0..n {
                let mut m0 = f32x4_splat(0.0);
                let mut m1 = f32x4_splat(0.0);
                let mut m2 = f32x4_splat(0.0);
                let mut m3 = f32x4_splat(0.0);
                unsafe {
                    let rp = x.as_ptr().add(t * in_dim);
                    for j in (0..in_dim).step_by(16) {
                        m0 = f32x4_max(m0, f32x4_abs(v128_load(rp.add(j).cast())));
                        m1 = f32x4_max(m1, f32x4_abs(v128_load(rp.add(j + 4).cast())));
                        m2 = f32x4_max(m2, f32x4_abs(v128_load(rp.add(j + 8).cast())));
                        m3 = f32x4_max(m3, f32x4_abs(v128_load(rp.add(j + 12).cast())));
                    }
                    let mv = f32x4_max(f32x4_max(m0, m1), f32x4_max(m2, m3));
                    let max_abs = f32x4_extract_lane::<0>(mv)
                        .max(f32x4_extract_lane::<1>(mv))
                        .max(f32x4_extract_lane::<2>(mv))
                        .max(f32x4_extract_lane::<3>(mv));
                    let (scale, inv_s) = if max_abs > 1e-30 {
                        (max_abs / 8191.0, 8191.0 / max_abs)
                    } else {
                        (0.0, 0.0)
                    };
                    *self.scales.as_mut_ptr().add(t) = scale;
                    let inv = f32x4_splat(inv_s);
                    let vp = (self.vals.as_mut_ptr() as *mut u8).add(t * 128);
                    for g in 0..ng {
                        quant64_2u7_simd(rp.add(g * 64), vp.add(g * (QT_GRP_STRIDE * 2)), inv);
                    }
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let vals_u8 = unsafe {
                core::slice::from_raw_parts_mut(
                    self.vals.as_mut_ptr() as *mut u8,
                    self.vals.len() * 2,
                )
            };
            for t in 0..n {
                let row = &x[t * in_dim..(t + 1) * in_dim];
                let mut max_abs = 0.0f32;
                for &v in row {
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                let (scale, inv_s) = if max_abs > 1e-30 {
                    (max_abs / 8191.0, 8191.0 / max_abs)
                } else {
                    (0.0, 0.0)
                };
                self.scales[t] = scale;
                for g in 0..ng {
                    let dp_hi = g * (QT_GRP_STRIDE * 2) + t * 128;
                    let dp_lo = dp_hi + 64;
                    for c in 0..64 {
                        let q = (row[g * 64 + c] * inv_s).round_ties_even();
                        let qi = if q.is_nan() {
                            0
                        } else {
                            (q as i32).clamp(-8192, 8191)
                        };
                        let u = (qi + 8192).clamp(0, 16383) as u16;
                        vals_u8[dp_hi + c] = (u >> 7) as u8;
                        vals_u8[dp_lo + c] = (u & 127) as u8;
                    }
                }
            }
        }
    }

    #[inline(never)]
    pub fn prepare_i16(&mut self, in_dim: usize, x: &[f32], n: usize) {
        assert!(in_dim % 64 == 0 && in_dim <= MAX_Q8_IN && n <= TILE && x.len() >= n * in_dim);
        let ng = in_dim >> 6;
        #[cfg(target_arch = "wasm32")]
        {
            use core::arch::wasm32::*;
            for t in 0..n {
                let mut m0 = f32x4_splat(0.0);
                let mut m1 = f32x4_splat(0.0);
                let mut m2 = f32x4_splat(0.0);
                let mut m3 = f32x4_splat(0.0);
                unsafe {
                    let rp = x.as_ptr().add(t * in_dim);
                    for j in (0..in_dim).step_by(16) {
                        m0 = f32x4_max(m0, f32x4_abs(v128_load(rp.add(j).cast())));
                        m1 = f32x4_max(m1, f32x4_abs(v128_load(rp.add(j + 4).cast())));
                        m2 = f32x4_max(m2, f32x4_abs(v128_load(rp.add(j + 8).cast())));
                        m3 = f32x4_max(m3, f32x4_abs(v128_load(rp.add(j + 12).cast())));
                    }
                    let mv = f32x4_max(f32x4_max(m0, m1), f32x4_max(m2, m3));
                    let max_abs = f32x4_extract_lane::<0>(mv)
                        .max(f32x4_extract_lane::<1>(mv))
                        .max(f32x4_extract_lane::<2>(mv))
                        .max(f32x4_extract_lane::<3>(mv));
                    let (scale, inv_s) = if max_abs > 1e-30 {
                        (max_abs / 32767.0, 32767.0 / max_abs)
                    } else {
                        (0.0, 0.0)
                    };
                    *self.scales.as_mut_ptr().add(t) = scale;
                    let inv = f32x4_splat(inv_s);
                    let vp = self.vals.as_mut_ptr().add(t * 64);
                    for g in 0..ng {
                        let sp = rp.add(g * 64);
                        let dp = vp.add(g * QT_GRP_STRIDE);
                        macro_rules! quant8 {
                            ($j:expr) => {{
                                let a = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                                    v128_load(sp.add($j).cast()),
                                    inv,
                                )));
                                let b = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                                    v128_load(sp.add($j + 4).cast()),
                                    inv,
                                )));
                                v128_store(dp.add($j).cast(), i16x8_narrow_i32x4(a, b));
                            }};
                        }
                        quant8!(0);
                        quant8!(8);
                        quant8!(16);
                        quant8!(24);
                        quant8!(32);
                        quant8!(40);
                        quant8!(48);
                        quant8!(56);
                    }
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            for t in 0..n {
                let row = &x[t * in_dim..(t + 1) * in_dim];
                let mut max_abs = 0.0f32;
                for &v in row {
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                let (scale, inv_s) = if max_abs > 1e-30 {
                    (max_abs / 32767.0, 32767.0 / max_abs)
                } else {
                    (0.0, 0.0)
                };
                self.scales[t] = scale;
                for g in 0..ng {
                    let dp = g * QT_GRP_STRIDE + t * 64;
                    for c in 0..64 {
                        let q = (row[g * 64 + c] * inv_s).round_ties_even();
                        let qi = if q.is_nan() {
                            0
                        } else {
                            (q as i32).clamp(-32767, 32767)
                        };
                        self.vals[dp + c] = qi as i16;
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn f16x4_load_to_f32x4(p: *const u8) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    unsafe { f16x4_vec_to_f32x4(v128_load64_zero(p.cast())) }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn hsum4_i32x4(
    s0: core::arch::wasm32::v128,
    s1: core::arch::wasm32::v128,
    s2: core::arch::wasm32::v128,
    s3: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let a01 = i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s0, s1),
        i32x4_shuffle::<1, 3, 5, 7>(s0, s1),
    );
    let a23 = i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s2, s3),
        i32x4_shuffle::<1, 3, 5, 7>(s2, s3),
    );
    i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(a01, a23),
        i32x4_shuffle::<1, 3, 5, 7>(a01, a23),
    )
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn hsum4_f32x4(
    s0: core::arch::wasm32::v128,
    s1: core::arch::wasm32::v128,
    s2: core::arch::wasm32::v128,
    s3: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let a01 = f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s0, s1),
        i32x4_shuffle::<1, 3, 5, 7>(s0, s1),
    );
    let a23 = f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s2, s3),
        i32x4_shuffle::<1, 3, 5, 7>(s2, s3),
    );
    f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(a01, a23),
        i32x4_shuffle::<1, 3, 5, 7>(a01, a23),
    )
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn hmax4_f32x4(
    s0: core::arch::wasm32::v128,
    s1: core::arch::wasm32::v128,
    s2: core::arch::wasm32::v128,
    s3: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let a01 = f32x4_pmax(
        i32x4_shuffle::<0, 2, 4, 6>(s0, s1),
        i32x4_shuffle::<1, 3, 5, 7>(s0, s1),
    );
    let a23 = f32x4_pmax(
        i32x4_shuffle::<0, 2, 4, 6>(s2, s3),
        i32x4_shuffle::<1, 3, 5, 7>(s2, s3),
    );
    f32x4_pmax(
        i32x4_shuffle::<0, 2, 4, 6>(a01, a23),
        i32x4_shuffle::<1, 3, 5, 7>(a01, a23),
    )
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn quant64_2u7_simd(sp: *const f32, dp_hi: *mut u8, q_inv: core::arch::wasm32::v128) {
    use core::arch::wasm32::*;
    let dp_lo = unsafe { dp_hi.add(64) };
    let bias = i16x8_splat(8192);
    let zero16 = i16x8_splat(0);
    let max14 = i16x8_splat(16383);
    let m127 = i16x8_splat(127);
    macro_rules! q16 {
        ($c:expr) => {{
            let a0 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                v128_load(sp.add($c).cast()),
                q_inv,
            )));
            let b0 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                v128_load(sp.add($c + 4).cast()),
                q_inv,
            )));
            let u0 = i16x8_min(
                i16x8_max(i16x8_add(i16x8_narrow_i32x4(a0, b0), bias), zero16),
                max14,
            );
            let a1 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                v128_load(sp.add($c + 8).cast()),
                q_inv,
            )));
            let b1 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                v128_load(sp.add($c + 12).cast()),
                q_inv,
            )));
            let u1 = i16x8_min(
                i16x8_max(i16x8_add(i16x8_narrow_i32x4(a1, b1), bias), zero16),
                max14,
            );
            v128_store(
                dp_hi.add($c).cast(),
                u8x16_narrow_i16x8(u16x8_shr(u0, 7), u16x8_shr(u1, 7)),
            );
            v128_store(
                dp_lo.add($c).cast(),
                u8x16_narrow_i16x8(v128_and(u0, m127), v128_and(u1, m127)),
            );
        }};
    }
    unsafe {
        q16!(0);
        q16!(16);
        q16!(32);
        q16!(48);
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn rms_norm_prepare_qt_tail<const N: usize>(
    qt: &mut QuantTile,
    x: *const f32,
    wp: *const f32,
    eps: f32,
    mut t: usize,
    n: usize,
    row_ptr: *mut f32,
) {
    use core::arch::wasm32::*;
    let ng = N >> 6;
    let inv_n = 1.0f32 / (N as f32);
    while t < n {
        unsafe {
            let xp = x.add(t * N);
            let mut s0 = f32x4_splat(0.0);
            let mut s1 = f32x4_splat(0.0);
            let mut s2 = f32x4_splat(0.0);
            let mut s3 = f32x4_splat(0.0);
            for j in (0..N).step_by(16) {
                let x0 = v128_load(xp.add(j).cast());
                let x1 = v128_load(xp.add(j + 4).cast());
                let x2 = v128_load(xp.add(j + 8).cast());
                let x3 = v128_load(xp.add(j + 12).cast());
                s0 = f32x4_relaxed_madd(x0, x0, s0);
                s1 = f32x4_relaxed_madd(x1, x1, s1);
                s2 = f32x4_relaxed_madd(x2, x2, s2);
                s3 = f32x4_relaxed_madd(x3, x3, s3);
            }
            let s_sum = f32x4_add(f32x4_add(s0, s1), f32x4_add(s2, s3));
            let ss = (f32x4_extract_lane::<0>(s_sum) + f32x4_extract_lane::<1>(s_sum))
                + (f32x4_extract_lane::<2>(s_sum) + f32x4_extract_lane::<3>(s_sum));
            let inv = f32x4_splat(1.0 / (ss * inv_n + eps).sqrt());

            let mut m0 = f32x4_splat(0.0);
            let mut m1 = f32x4_splat(0.0);
            let mut m2 = f32x4_splat(0.0);
            let mut m3 = f32x4_splat(0.0);
            for j in (0..N).step_by(16) {
                let r0 = f32x4_mul(
                    f32x4_mul(v128_load(xp.add(j).cast()), inv),
                    v128_load(wp.add(j).cast()),
                );
                let r1 = f32x4_mul(
                    f32x4_mul(v128_load(xp.add(j + 4).cast()), inv),
                    v128_load(wp.add(j + 4).cast()),
                );
                let r2 = f32x4_mul(
                    f32x4_mul(v128_load(xp.add(j + 8).cast()), inv),
                    v128_load(wp.add(j + 8).cast()),
                );
                let r3 = f32x4_mul(
                    f32x4_mul(v128_load(xp.add(j + 12).cast()), inv),
                    v128_load(wp.add(j + 12).cast()),
                );
                v128_store(row_ptr.add(j).cast(), r0);
                v128_store(row_ptr.add(j + 4).cast(), r1);
                v128_store(row_ptr.add(j + 8).cast(), r2);
                v128_store(row_ptr.add(j + 12).cast(), r3);
                m0 = f32x4_max(m0, f32x4_abs(r0));
                m1 = f32x4_max(m1, f32x4_abs(r1));
                m2 = f32x4_max(m2, f32x4_abs(r2));
                m3 = f32x4_max(m3, f32x4_abs(r3));
            }
            let mv = f32x4_max(f32x4_max(m0, m1), f32x4_max(m2, m3));
            let max_abs = f32x4_extract_lane::<0>(mv)
                .max(f32x4_extract_lane::<1>(mv))
                .max(f32x4_extract_lane::<2>(mv))
                .max(f32x4_extract_lane::<3>(mv));
            let (scale, inv_s) = if max_abs > 1e-30 {
                (max_abs / 8191.0, 8191.0 / max_abs)
            } else {
                (0.0, 0.0)
            };
            *qt.scales.as_mut_ptr().add(t) = scale;
            let inv_q = f32x4_splat(inv_s);
            let vp = (qt.vals.as_mut_ptr() as *mut u8).add(t * 128);
            for g in 0..ng {
                quant64_2u7_simd(row_ptr.add(g * 64), vp.add(g * (QT_GRP_STRIDE * 2)), inv_q);
            }
        }
        t += 1;
    }
}

/// Fused RMSNorm(affine) + `QuantTile::prepare_u7` in a single L1 pass using caller-provided `row_scratch` (`gsp = 0`).
#[inline(never)]
pub fn rms_norm_prepare_qt<const N: usize>(
    qt: &mut QuantTile,
    x: &[f32],
    w: &[f32],
    eps: f32,
    n: usize,
    row_scratch: &mut [f32],
) {
    const { assert!(N % 64 == 0 && N <= 512) };
    assert!(w.len() >= N && n <= TILE && x.len() >= n * N && row_scratch.len() >= N);
    let ng = N >> 6;
    #[cfg(target_arch = "wasm32")]
    {
        use core::arch::wasm32::*;
        let wp = w.as_ptr();
        let row_ptr = row_scratch.as_mut_ptr();
        let inv_n = 1.0f32 / (N as f32);
        let mut t = 0usize;
        if N <= 128 && row_scratch.len() >= 4 * N {
            while t + 4 <= n {
                unsafe {
                    let xp0 = x.as_ptr().add(t * N);
                    let xp1 = xp0.add(N);
                    let xp2 = xp0.add(2 * N);
                    let xp3 = xp0.add(3 * N);
                    let mut s0 = f32x4_splat(0.0);
                    let mut s1 = f32x4_splat(0.0);
                    let mut s2 = f32x4_splat(0.0);
                    let mut s3 = f32x4_splat(0.0);
                    for j in (0..N).step_by(8) {
                        let a0 = v128_load(xp0.add(j).cast());
                        let a1 = v128_load(xp0.add(j + 4).cast());
                        s0 = f32x4_relaxed_madd(a0, a0, s0);
                        s0 = f32x4_relaxed_madd(a1, a1, s0);
                        let b0 = v128_load(xp1.add(j).cast());
                        let b1 = v128_load(xp1.add(j + 4).cast());
                        s1 = f32x4_relaxed_madd(b0, b0, s1);
                        s1 = f32x4_relaxed_madd(b1, b1, s1);
                        let c0 = v128_load(xp2.add(j).cast());
                        let c1 = v128_load(xp2.add(j + 4).cast());
                        s2 = f32x4_relaxed_madd(c0, c0, s2);
                        s2 = f32x4_relaxed_madd(c1, c1, s2);
                        let d0 = v128_load(xp3.add(j).cast());
                        let d1 = v128_load(xp3.add(j + 4).cast());
                        s3 = f32x4_relaxed_madd(d0, d0, s3);
                        s3 = f32x4_relaxed_madd(d1, d1, s3);
                    }
                    let ss_v = hsum4_f32x4(s0, s1, s2, s3);
                    let inv_v = f32x4_div(
                        f32x4_splat(1.0),
                        f32x4_sqrt(f32x4_relaxed_madd(
                            ss_v,
                            f32x4_splat(inv_n),
                            f32x4_splat(eps),
                        )),
                    );
                    let inv0 = i32x4_shuffle::<0, 0, 0, 0>(inv_v, inv_v);
                    let inv1 = i32x4_shuffle::<1, 1, 1, 1>(inv_v, inv_v);
                    let inv2 = i32x4_shuffle::<2, 2, 2, 2>(inv_v, inv_v);
                    let inv3 = i32x4_shuffle::<3, 3, 3, 3>(inv_v, inv_v);
                    let mut m0 = f32x4_splat(0.0);
                    let mut m1 = f32x4_splat(0.0);
                    let mut m2 = f32x4_splat(0.0);
                    let mut m3 = f32x4_splat(0.0);
                    let rp0 = row_ptr;
                    let rp1 = row_ptr.add(N);
                    let rp2 = row_ptr.add(2 * N);
                    let rp3 = row_ptr.add(3 * N);
                    for j in (0..N).step_by(4) {
                        let wv = v128_load(wp.add(j).cast());
                        let r0 = f32x4_mul(f32x4_mul(v128_load(xp0.add(j).cast()), inv0), wv);
                        let r1 = f32x4_mul(f32x4_mul(v128_load(xp1.add(j).cast()), inv1), wv);
                        let r2 = f32x4_mul(f32x4_mul(v128_load(xp2.add(j).cast()), inv2), wv);
                        let r3 = f32x4_mul(f32x4_mul(v128_load(xp3.add(j).cast()), inv3), wv);
                        v128_store(rp0.add(j).cast(), r0);
                        v128_store(rp1.add(j).cast(), r1);
                        v128_store(rp2.add(j).cast(), r2);
                        v128_store(rp3.add(j).cast(), r3);
                        m0 = f32x4_max(m0, f32x4_abs(r0));
                        m1 = f32x4_max(m1, f32x4_abs(r1));
                        m2 = f32x4_max(m2, f32x4_abs(r2));
                        m3 = f32x4_max(m3, f32x4_abs(r3));
                    }
                    let max4 = hmax4_f32x4(m0, m1, m2, m3);
                    let eps_nz = f32x4_splat(1e-30);
                    let nz = f32x4_gt(max4, eps_nz);
                    let sc4 = v128_and(f32x4_div(max4, f32x4_splat(8191.0)), nz);
                    let is4 = v128_and(f32x4_div(f32x4_splat(8191.0), f32x4_pmax(max4, eps_nz)), nz);
                    v128_store(qt.scales.as_mut_ptr().add(t).cast(), sc4);
                    let vp_base = (qt.vals.as_mut_ptr() as *mut u8).add(t * 128);
                    let mut rot_is = is4;
                    for k in 0..4 {
                        let iq_k = i32x4_shuffle::<0, 0, 0, 0>(rot_is, rot_is);
                        let rp_k = row_ptr.add(k * N);
                        let vp_k = vp_base.add(k * 128);
                        for g in 0..ng {
                            quant64_2u7_simd(
                                rp_k.add(g * 64),
                                vp_k.add(g * (QT_GRP_STRIDE * 2)),
                                iq_k,
                            );
                        }
                        rot_is = i32x4_shuffle::<1, 2, 3, 0>(rot_is, rot_is);
                    }
                }
                t += 4;
            }
        }
        if t < n {
            unsafe {
                rms_norm_prepare_qt_tail::<N>(qt, x.as_ptr(), wp, eps, t, n, row_ptr);
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let row = &mut row_scratch[..N];
        let vals_u8 = unsafe {
            core::slice::from_raw_parts_mut(qt.vals.as_mut_ptr() as *mut u8, qt.vals.len() * 2)
        };
        for t in 0..n {
            let xr = &x[t * N..(t + 1) * N];
            rms_norm_affine(xr, &w[..N], eps, row);
            let mut max_abs = 0.0f32;
            for &v in row.iter() {
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            let (scale, inv_s) = if max_abs > 1e-30 {
                (max_abs / 8191.0, 8191.0 / max_abs)
            } else {
                (0.0, 0.0)
            };
            qt.scales[t] = scale;
            for g in 0..ng {
                let dp_hi = g * (QT_GRP_STRIDE * 2) + t * 128;
                let dp_lo = dp_hi + 64;
                for c in 0..64 {
                    let q = (row[g * 64 + c] * inv_s).round_ties_even();
                    let qi = if q.is_nan() {
                        0
                    } else {
                        (q as i32).clamp(-8192, 8191)
                    };
                    let u = (qi + 8192).clamp(0, 16383) as u16;
                    vals_u8[dp_hi + c] = (u >> 7) as u8;
                    vals_u8[dp_lo + c] = (u & 127) as u8;
                }
            }
        }
    }
}

/// Fused SIMD `GELU(x)` + `QuantTile::prepare_u7` in a single L1 pass (`x` is overwritten in-place).
#[inline(never)]
pub fn gelu_prepare_qt<const N: usize>(qt: &mut QuantTile, x: &mut [f32], n: usize) {
    const { assert!(N % 64 == 0 && N <= MAX_Q8_IN) };
    assert!(n <= TILE && x.len() >= n * N);
    let ng = N >> 6;
    #[cfg(target_arch = "wasm32")]
    {
        use core::arch::wasm32::*;
        for t in 0..n {
            unsafe {
                let rp = x.as_mut_ptr().add(t * N);
                let mut m0 = f32x4_splat(0.0);
                let mut m1 = f32x4_splat(0.0);
                let mut m2 = f32x4_splat(0.0);
                let mut m3 = f32x4_splat(0.0);
                for j in (0..N).step_by(16) {
                    let r0 = gelu_x4(v128_load(rp.add(j).cast()));
                    v128_store(rp.add(j).cast(), r0);
                    m0 = f32x4_max(m0, f32x4_abs(r0));
                    let r1 = gelu_x4(v128_load(rp.add(j + 4).cast()));
                    v128_store(rp.add(j + 4).cast(), r1);
                    m1 = f32x4_max(m1, f32x4_abs(r1));
                    let r2 = gelu_x4(v128_load(rp.add(j + 8).cast()));
                    v128_store(rp.add(j + 8).cast(), r2);
                    m2 = f32x4_max(m2, f32x4_abs(r2));
                    let r3 = gelu_x4(v128_load(rp.add(j + 12).cast()));
                    v128_store(rp.add(j + 12).cast(), r3);
                    m3 = f32x4_max(m3, f32x4_abs(r3));
                }
                let mv = f32x4_max(f32x4_max(m0, m1), f32x4_max(m2, m3));
                let max_abs = f32x4_extract_lane::<0>(mv)
                    .max(f32x4_extract_lane::<1>(mv))
                    .max(f32x4_extract_lane::<2>(mv))
                    .max(f32x4_extract_lane::<3>(mv));
                let (scale, inv_s) = if max_abs > 1e-30 {
                    (max_abs / 8191.0, 8191.0 / max_abs)
                } else {
                    (0.0, 0.0)
                };
                *qt.scales.as_mut_ptr().add(t) = scale;
                let inv_q = f32x4_splat(inv_s);
                let vp = (qt.vals.as_mut_ptr() as *mut u8).add(t * 128);
                for g in 0..ng {
                    quant64_2u7_simd(rp.add(g * 64), vp.add(g * (QT_GRP_STRIDE * 2)), inv_q);
                }
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let vals_u8 = unsafe {
            core::slice::from_raw_parts_mut(qt.vals.as_mut_ptr() as *mut u8, qt.vals.len() * 2)
        };
        for t in 0..n {
            let row = &mut x[t * N..(t + 1) * N];
            let mut max_abs = 0.0f32;
            for v in row.iter_mut() {
                let g = gelu_approx(*v);
                *v = g;
                let av = g.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            let (scale, inv_s) = if max_abs > 1e-30 {
                (max_abs / 8191.0, 8191.0 / max_abs)
            } else {
                (0.0, 0.0)
            };
            qt.scales[t] = scale;
            for g in 0..ng {
                let dp_hi = g * (QT_GRP_STRIDE * 2) + t * 128;
                let dp_lo = dp_hi + 64;
                for c in 0..64 {
                    let q = (row[g * 64 + c] * inv_s).round_ties_even();
                    let qi = if q.is_nan() {
                        0
                    } else {
                        (q as i32).clamp(-8192, 8191)
                    };
                    let u = (qi + 8192).clamp(0, 16383) as u16;
                    vals_u8[dp_hi + c] = (u >> 7) as u8;
                    vals_u8[dp_lo + c] = (u & 127) as u8;
                }
            }
        }
    }
}

/// Fused RMSNorm(affine) + `QuantTile::prepare_i16` fallback.
#[inline(never)]
pub fn rms_norm_prepare_qt_i16<const N: usize>(
    qt: &mut QuantTile,
    x: &[f32],
    w: &[f32],
    eps: f32,
    n: usize,
) {
    const { assert!(N % 64 == 0 && N <= 512) };
    assert!(w.len() >= N && n <= TILE && x.len() >= n * N);
    if n == 0 {
        return;
    }
    let mut tmp = vec![0.0f32; n * N];
    for t in 0..n {
        rms_norm_affine(
            &x[t * N..(t + 1) * N],
            &w[..N],
            eps,
            &mut tmp[t * N..(t + 1) * N],
        );
    }
    qt.prepare_i16(N, &tmp, n);
}

/// Repack a contiguous `Q8_G64` matrix (`out_dim x in_dim`) into `Q8_BLK4` + `q8_sum_w`.
pub fn repack_q8_slice_to_blk4(
    src: &[u8],
    dst: &mut [u8],
    sw_dst: &mut [i16],
    out_dim: usize,
    in_dim: usize,
) {
    assert!(out_dim % 4 == 0 && in_dim % 64 == 0);
    let ng = in_dim / 64;
    let blk_bytes = ng * 264;
    let nb = out_dim / 4;
    let total_bytes = nb * blk_bytes;
    assert!(src.len() >= total_bytes && dst.len() >= total_bytes && sw_dst.len() >= nb * ng * 4);

    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let scales_bytes = out_dim * ng * 2;
        let s_src = src.as_ptr();
        let q_src = s_src.add(scales_bytes);
        let dst_ptr = dst.as_mut_ptr();
        let sw_ptr = sw_dst.as_mut_ptr();
        for rb in 0..nb {
            let r = rb * 4;
            let blk_dst = dst_ptr.add(rb * blk_bytes);
            let s_dst = blk_dst;
            let q_dst = blk_dst.add(ng * 8);
            let sw_blk = sw_ptr.add(rb * ng * 4);
            for g in 0..ng {
                let mut sc =
                    v128_load16_lane::<0>(i16x8_splat(0), s_src.add((r * ng + g) * 2).cast());
                sc = v128_load16_lane::<1>(sc, s_src.add(((r + 1) * ng + g) * 2).cast());
                sc = v128_load16_lane::<2>(sc, s_src.add(((r + 2) * ng + g) * 2).cast());
                sc = v128_load16_lane::<3>(sc, s_src.add(((r + 3) * ng + g) * 2).cast());
                *(s_dst.add(g * 8) as *mut u64) = i64x2_extract_lane::<0>(sc) as u64;
                for rs in 0..4 {
                    let sr = q_src.add((r + rs) * in_dim + g * 64);
                    let dr = q_dst.add(g * 256 + rs * 64);
                    let q0 = v128_load(sr.cast());
                    let q1 = v128_load(sr.add(16).cast());
                    let q2 = v128_load(sr.add(32).cast());
                    let q3 = v128_load(sr.add(48).cast());
                    v128_store(dr.cast(), q0);
                    v128_store(dr.add(16).cast(), q1);
                    v128_store(dr.add(32).cast(), q2);
                    v128_store(dr.add(48).cast(), q3);
                    let p01 = i16x8_add(
                        i16x8_extadd_pairwise_i8x16(q0),
                        i16x8_extadd_pairwise_i8x16(q1),
                    );
                    let p23 = i16x8_add(
                        i16x8_extadd_pairwise_i8x16(q2),
                        i16x8_extadd_pairwise_i8x16(q3),
                    );
                    let s4 = i32x4_extadd_pairwise_i16x8(i16x8_add(p01, p23));
                    let tot = (i32x4_extract_lane::<0>(s4) + i32x4_extract_lane::<1>(s4))
                        + (i32x4_extract_lane::<2>(s4) + i32x4_extract_lane::<3>(s4));
                    *sw_blk.add(g * 4 + rs) = tot as i16;
                }
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let scales_bytes = out_dim * ng * 2;
        let s_src = &src[..scales_bytes];
        let q_src = &src[scales_bytes..];
        for rb in 0..nb {
            let r = rb * 4;
            let blk_dst = &mut dst[rb * blk_bytes..(rb + 1) * blk_bytes];
            let (s_dst, q_dst) = blk_dst.split_at_mut(ng * 8);
            let sw_blk = &mut sw_dst[rb * ng * 4..(rb + 1) * ng * 4];
            for g in 0..ng {
                for rs in 0..4 {
                    let s_off = ((r + rs) * ng + g) * 2;
                    let d_off = g * 8 + rs * 2;
                    s_dst[d_off..d_off + 2].copy_from_slice(&s_src[s_off..s_off + 2]);

                    let sr = (r + rs) * in_dim + g * 64;
                    let dr = g * 256 + rs * 64;
                    q_dst[dr..dr + 64].copy_from_slice(&q_src[sr..sr + 64]);
                    let mut tot = 0i32;
                    for k in 0..64 {
                        tot += (q_src[sr + k] as i8) as i32;
                    }
                    sw_blk[g * 4 + rs] = tot as i16;
                }
            }
        }
    }
}

/// Repack a `Q8Ref` in-place inside `weights` using `scratch` (`len >= q8_blk4_bytes(rows, cols)`).
pub fn repack_q8_in_place(
    weights: &mut [u8],
    q8: Q8Ref,
    sum_w: &mut [i16],
    sw_off: usize,
    scratch: &mut [u8],
) {
    let ng = q8.cols / 64;
    assert!(q8.data_off == q8.scales_off + q8.rows * ng * 2);
    let total = crate::layout::q8_blk4_bytes(q8.rows, q8.cols);
    assert!(scratch.len() >= total);
    scratch[..total].copy_from_slice(&weights[q8.scales_off..q8.scales_off + total]);
    repack_q8_slice_to_blk4(
        &scratch[..total],
        &mut weights[q8.scales_off..q8.scales_off + total],
        &mut sum_w[sw_off..],
        q8.rows,
        q8.cols,
    );
}

/// Extract pre-decoded `f32` weight scales from a repacked `Q8_BLK4` matrix into `ws_dst`.
pub fn extract_blk4_scales_f32(weights: &[u8], q8: Q8Ref, ws_dst: &mut [f32]) {
    let ng = q8.cols / 64;
    let blk_bytes = ng * 264;
    let nb = q8.rows >> 2;
    assert!(ws_dst.len() >= nb * ng * 4);
    for rb in 0..nb {
        let blk_off = q8.scales_off + rb * blk_bytes;
        for g in 0..ng {
            let s_off = blk_off + g * 8;
            let d_off = (rb * ng + g) * 4;
            for rs in 0..4 {
                let h = u16::from_le_bytes([weights[s_off + rs * 2], weights[s_off + rs * 2 + 1]]);
                ws_dst[d_off + rs] = f16_to_f32(h);
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn q8_blk4_tile<const IN: usize, const T: usize, const ADD: bool>(
    ws_base: *const f32,
    rq_base: *const u8,
    sw_base: *const i16,
    b_ptr: *const f32,
    xp_base: *const u8,
    xsp: *const f32,
    out_dim: usize,
    yp: *mut f32,
) {
    use core::arch::wasm32::*;
    const { assert!(IN % 64 == 0 && ((T >= 1 && T <= 4) || T == 8)) };
    let ng = IN / 64;
    let limit = 64usize + (core::arch::wasm32::memory_size(0) >> 20);
    let n_pairs = T / 2;
    let mut pair = 0usize;
    unsafe {
        while pair < n_pairs {
            let t0 = pair * 2;
            let t1 = t0 + 1;
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);
            let mut ws_ptr = ws_base;
            let mut rq_ptr = rq_base;
            let mut sw_ptr = sw_base;
            let mut xp_g0 = xp_base.add(t0 * 128);
            let mut xp_g1 = xp_base.add(t1 * 128);
            for _g in 0..ng {
                let wp0 = rq_ptr;
                let wp1 = rq_ptr.add(64);
                let wp2 = rq_ptr.add(128);
                let wp3 = rq_ptr.add(192);
                let mut d00 = i32x4_splat(0);
                let mut d01 = d00;
                let mut d02 = d00;
                let mut d03 = d00;
                let mut d10 = d00;
                let mut d11 = d00;
                let mut d12 = d00;
                let mut d13 = d00;
                let mut c = 0usize;
                while c < limit {
                    let xv0 = v128_load(xp_g0.add(c).cast());
                    let xv1 = v128_load(xp_g1.add(c).cast());
                    let w0 = v128_load(wp0.add(c).cast());
                    d00 = i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv0, d00);
                    d10 = i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv1, d10);
                    let w1 = v128_load(wp1.add(c).cast());
                    d01 = i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv0, d01);
                    d11 = i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv1, d11);
                    let w2 = v128_load(wp2.add(c).cast());
                    d02 = i32x4_relaxed_dot_i8x16_i7x16_add(w2, xv0, d02);
                    d12 = i32x4_relaxed_dot_i8x16_i7x16_add(w2, xv1, d12);
                    let w3 = v128_load(wp3.add(c).cast());
                    d03 = i32x4_relaxed_dot_i8x16_i7x16_add(w3, xv0, d03);
                    d13 = i32x4_relaxed_dot_i8x16_i7x16_add(w3, xv1, d13);
                    c += 16;
                }
                d00 = i32x4_shl(d00, 7);
                d01 = i32x4_shl(d01, 7);
                d02 = i32x4_shl(d02, 7);
                d03 = i32x4_shl(d03, 7);
                d10 = i32x4_shl(d10, 7);
                d11 = i32x4_shl(d11, 7);
                d12 = i32x4_shl(d12, 7);
                d13 = i32x4_shl(d13, 7);
                let xp_lo0 = xp_g0.add(64);
                let xp_lo1 = xp_g1.add(64);
                c = 0;
                while c < limit {
                    let xv0 = v128_load(xp_lo0.add(c).cast());
                    let xv1 = v128_load(xp_lo1.add(c).cast());
                    let w0 = v128_load(wp0.add(c).cast());
                    d00 = i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv0, d00);
                    d10 = i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv1, d10);
                    let w1 = v128_load(wp1.add(c).cast());
                    d01 = i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv0, d01);
                    d11 = i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv1, d11);
                    let w2 = v128_load(wp2.add(c).cast());
                    d02 = i32x4_relaxed_dot_i8x16_i7x16_add(w2, xv0, d02);
                    d12 = i32x4_relaxed_dot_i8x16_i7x16_add(w2, xv1, d12);
                    let w3 = v128_load(wp3.add(c).cast());
                    d03 = i32x4_relaxed_dot_i8x16_i7x16_add(w3, xv0, d03);
                    d13 = i32x4_relaxed_dot_i8x16_i7x16_add(w3, xv1, d13);
                    c += 16;
                }
                let sum0 = hsum4_i32x4(d00, d01, d02, d03);
                let sum1 = hsum4_i32x4(d10, d11, d12, d13);
                let sw_bias =
                    i32x4_shl(i32x4_extend_low_i16x8(v128_load64_zero(sw_ptr.cast())), 13);
                let w_scale_v = v128_load(ws_ptr.cast());
                acc0 = f32x4_relaxed_madd(
                    f32x4_convert_i32x4(i32x4_sub(sum0, sw_bias)),
                    w_scale_v,
                    acc0,
                );
                acc1 = f32x4_relaxed_madd(
                    f32x4_convert_i32x4(i32x4_sub(sum1, sw_bias)),
                    w_scale_v,
                    acc1,
                );
                ws_ptr = ws_ptr.add(4);
                rq_ptr = rq_ptr.add(256);
                sw_ptr = sw_ptr.add(4);
                xp_g0 = xp_g0.add(QT_GRP_STRIDE * 2);
                xp_g1 = xp_g1.add(QT_GRP_STRIDE * 2);
            }
            let bias_v = v128_load(b_ptr.cast());
            let dst0 = yp.add(t0 * out_dim);
            let mut res0 = f32x4_relaxed_madd(acc0, f32x4_splat(*xsp.add(t0)), bias_v);
            if ADD {
                res0 = f32x4_add(v128_load(dst0.cast()), res0);
            }
            v128_store(dst0.cast(), res0);
            let dst1 = yp.add(t1 * out_dim);
            let mut res1 = f32x4_relaxed_madd(acc1, f32x4_splat(*xsp.add(t1)), bias_v);
            if ADD {
                res1 = f32x4_add(v128_load(dst1.cast()), res1);
            }
            v128_store(dst1.cast(), res1);
            pair += 1;
        }
        if T % 2 == 1 {
            let t = T - 1;
            let mut acc = f32x4_splat(0.0);
            let mut ws_ptr = ws_base;
            let mut rq_ptr = rq_base;
            let mut sw_ptr = sw_base;
            let mut xp_g = xp_base.add(t * 128);
            for _g in 0..ng {
                let wp0 = rq_ptr;
                let wp1 = rq_ptr.add(64);
                let wp2 = rq_ptr.add(128);
                let wp3 = rq_ptr.add(192);
                let xp_lo = xp_g.add(64);
                let mut d0 = i32x4_splat(0);
                let mut d1 = d0;
                let mut d2 = d0;
                let mut d3 = d0;
                macro_rules! c16 {
                    ($xp_p:expr, $c:expr) => {{
                        let xv = v128_load($xp_p.add($c).cast());
                        d0 = i32x4_relaxed_dot_i8x16_i7x16_add(
                            v128_load(wp0.add($c).cast()),
                            xv,
                            d0,
                        );
                        d1 = i32x4_relaxed_dot_i8x16_i7x16_add(
                            v128_load(wp1.add($c).cast()),
                            xv,
                            d1,
                        );
                        d2 = i32x4_relaxed_dot_i8x16_i7x16_add(
                            v128_load(wp2.add($c).cast()),
                            xv,
                            d2,
                        );
                        d3 = i32x4_relaxed_dot_i8x16_i7x16_add(
                            v128_load(wp3.add($c).cast()),
                            xv,
                            d3,
                        );
                    }};
                }
                c16!(xp_g, 0);
                c16!(xp_g, 16);
                c16!(xp_g, 32);
                c16!(xp_g, 48);
                d0 = i32x4_shl(d0, 7);
                d1 = i32x4_shl(d1, 7);
                d2 = i32x4_shl(d2, 7);
                d3 = i32x4_shl(d3, 7);
                c16!(xp_lo, 0);
                c16!(xp_lo, 16);
                c16!(xp_lo, 32);
                c16!(xp_lo, 48);
                let sw_bias =
                    i32x4_shl(i32x4_extend_low_i16x8(v128_load64_zero(sw_ptr.cast())), 13);
                let w_scale_v = v128_load(ws_ptr.cast());
                let dots = i32x4_sub(hsum4_i32x4(d0, d1, d2, d3), sw_bias);
                acc = f32x4_relaxed_madd(f32x4_convert_i32x4(dots), w_scale_v, acc);
                ws_ptr = ws_ptr.add(4);
                rq_ptr = rq_ptr.add(256);
                sw_ptr = sw_ptr.add(4);
                xp_g = xp_g.add(QT_GRP_STRIDE * 2);
            }
            let bias_v = v128_load(b_ptr.cast());
            let dst = yp.add(t * out_dim);
            let mut res = f32x4_relaxed_madd(acc, f32x4_splat(*xsp.add(t)), bias_v);
            if ADD {
                res = f32x4_add(v128_load(dst.cast()), res);
            }
            v128_store(dst.cast(), res);
        }
    }
}

#[inline(never)]
fn q8_blk4_mat_inner<const IN: usize, const ADD: bool>(
    w: &[u8],
    mat_off: usize,
    b_off: usize,
    sum_w: &[i16],
    w_scales: &[f32],
    sum_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 64 == 0 && IN <= MAX_Q8_IN) };
    assert!(out_dim % 4 == 0 && n <= TILE && y.len() >= n * out_dim);
    if n == 0 || out_dim == 0 {
        return;
    }
    let ng = IN / 64;
    let blk_bytes = ng * 264;
    let nb = out_dim >> 2;
    let w_slice = &w[mat_off..mat_off + nb * blk_bytes];
    let bias = read_f32_slice(w, b_off, out_dim);
    let sw_slice = &sum_w[sum_off..sum_off + nb * ng * 4];
    let ws_slice = &w_scales[sum_off..sum_off + nb * ng * 4];

    #[cfg(target_arch = "wasm32")]
    {
        let w_base = w_slice.as_ptr();
        let b_base = bias.as_ptr();
        let sw_base = sw_slice.as_ptr();
        let ws_base = ws_slice.as_ptr();
        let xp_base = qt.vals.as_ptr() as *const u8;
        let xsp_base = qt.scales.as_ptr();
        let y_base = y.as_mut_ptr();
        let t_blk = if IN >= 1024 {
            16
        } else if IN >= 512 {
            32
        } else {
            TILE
        };
        let mut t0_blk = 0;
        while t0_blk < n {
            let t1_blk = (t0_blk + t_blk).min(n);
            for rb in 0..nb {
                let r = rb * 4;
                unsafe {
                    let blk = w_base.add(rb * blk_bytes);
                    let rq_ptr = blk.add(ng * 8);
                    let sw_ptr = sw_base.add(rb * ng * 4);
                    let ws_ptr = ws_base.add(rb * ng * 4);
                    let b_ptr = b_base.add(r);
                    let mut token = t0_blk;
                    while token + 8 <= t1_blk {
                        q8_blk4_tile::<IN, 8, ADD>(
                            ws_ptr,
                            rq_ptr,
                            sw_ptr,
                            b_ptr,
                            xp_base.add(token * 128),
                            xsp_base.add(token),
                            out_dim,
                            y_base.add(token * out_dim + r),
                        );
                        token += 8;
                    }
                    while token + 4 <= t1_blk {
                        q8_blk4_tile::<IN, 4, ADD>(
                            ws_ptr,
                            rq_ptr,
                            sw_ptr,
                            b_ptr,
                            xp_base.add(token * 128),
                            xsp_base.add(token),
                            out_dim,
                            y_base.add(token * out_dim + r),
                        );
                        token += 4;
                    }
                    let rem = t1_blk - token;
                    if rem > 0 {
                        let xp = xp_base.add(token * 128);
                        let xsp = xsp_base.add(token);
                        let yp = y_base.add(token * out_dim + r);
                        match rem {
                            1 => q8_blk4_tile::<IN, 1, ADD>(ws_ptr, rq_ptr, sw_ptr, b_ptr, xp, xsp, out_dim, yp),
                            2 => q8_blk4_tile::<IN, 2, ADD>(ws_ptr, rq_ptr, sw_ptr, b_ptr, xp, xsp, out_dim, yp),
                            _ => q8_blk4_tile::<IN, 3, ADD>(ws_ptr, rq_ptr, sw_ptr, b_ptr, xp, xsp, out_dim, yp),
                        }
                    }
                }
            }
            t0_blk = t1_blk;
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let vals_u8 = unsafe {
            core::slice::from_raw_parts(qt.vals.as_ptr() as *const u8, qt.vals.len() * 2)
        };
        for rb in 0..nb {
            let r = rb * 4;
            let blk = &w_slice[rb * blk_bytes..(rb + 1) * blk_bytes];
            let rq = &blk[ng * 8..];
            let sw_blk = &sw_slice[rb * ng * 4..(rb + 1) * ng * 4];
            let ws_blk = &ws_slice[rb * ng * 4..(rb + 1) * ng * 4];
            for t in 0..n {
                let x_scale = qt.scales[t];
                for rs_idx in 0..4 {
                    let mut acc = 0.0f32;
                    for g in 0..ng {
                        let w_scale = ws_blk[g * 4 + rs_idx];
                        let sw = sw_blk[g * 4 + rs_idx] as i32;
                        let wp = &rq[g * 256 + rs_idx * 64..g * 256 + (rs_idx + 1) * 64];
                        let xp_hi = g * (QT_GRP_STRIDE * 2) + t * 128;
                        let xp_lo = xp_hi + 64;
                        let mut dots_hi = 0i32;
                        let mut dots_lo = 0i32;
                        for k in 0..64 {
                            let wq = (wp[k] as i8) as i32;
                            dots_hi += wq * (vals_u8[xp_hi + k] as i32);
                            dots_lo += wq * (vals_u8[xp_lo + k] as i32);
                        }
                        let dots = (dots_hi << 7) - (sw << 13) + dots_lo;
                        acc += (dots as f32) * w_scale;
                    }
                    let res = acc * x_scale + bias[r + rs_idx];
                    let out_idx = t * out_dim + r + rs_idx;
                    if ADD {
                        y[out_idx] += res;
                    } else {
                        y[out_idx] = res;
                    }
                }
            }
        }
    }
}

/// Q8_BLK4 (`2u7` activations) matmul with fused bias and optional residual accumulation.
#[inline(never)]
pub fn q8_blk4_mat<const IN: usize>(
    w: &[u8],
    mat_off: usize,
    b_off: usize,
    sum_w: &[i16],
    w_scales: &[f32],
    sum_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
    add_to_out: bool,
) {
    if add_to_out {
        q8_blk4_mat_inner::<IN, true>(w, mat_off, b_off, sum_w, w_scales, sum_off, out_dim, qt, n, y);
    } else {
        q8_blk4_mat_inner::<IN, false>(w, mat_off, b_off, sum_w, w_scales, sum_off, out_dim, qt, n, y);
    }
}

/// Fused single-pass K+V projection on a shared `kv_norm` `QuantTile`, writing directly to `k_out` and `v_out`.
#[inline(never)]
pub fn q8_blk4_mat_kv<const IN: usize>(
    w: &[u8],
    kv_mat_off: usize,
    kv_b_off: usize,
    sum_w: &[i16],
    w_scales: &[f32],
    kv_sum_off: usize,
    dim: usize,
    qt: &QuantTile,
    n: usize,
    k_out: &mut [f32],
    v_out: &mut [f32],
) {
    let single_bytes = crate::layout::q8_blk4_bytes(dim, IN);
    let single_sw = crate::layout::sw_len(dim, IN);
    q8_blk4_mat_inner::<IN, false>(w, kv_mat_off, kv_b_off, sum_w, w_scales, kv_sum_off, dim, qt, n, k_out);
    q8_blk4_mat_inner::<IN, false>(
        w,
        kv_mat_off + single_bytes,
        kv_b_off + dim * 4,
        sum_w,
        w_scales,
        kv_sum_off + single_sw,
        dim,
        qt,
        n,
        v_out,
    );
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn q8_blk4_tile_i16<const IN: usize, const T: usize, const ADD: bool>(
    rs_ptr: *const u8,
    rq_ptr: *const u8,
    b_ptr: *const f32,
    xp: *const i16,
    xsp: *const f32,
    out_dim: usize,
    yp: *mut f32,
) {
    use core::arch::wasm32::*;
    const { assert!(IN % 64 == 0 && T >= 1 && T <= 4) };
    let ng = IN / 64;
    let mut acc0 = f32x4_splat(0.0);
    let mut acc1 = f32x4_splat(0.0);
    let mut acc2 = f32x4_splat(0.0);
    let mut acc3 = f32x4_splat(0.0);
    unsafe {
        for g in 0..ng {
            let w_scale_v = f16x4_load_to_f32x4(rs_ptr.add(g * 8));
            let wp_g = rq_ptr.add(g * 256);
            let wp0 = wp_g;
            let wp1 = wp_g.add(64);
            let wp2 = wp_g.add(128);
            let wp3 = wp_g.add(192);
            let xp_g = xp.add(g * QT_GRP_STRIDE);
            macro_rules! do_tok_i16 {
                ($t:expr, $acc:ident) => {
                    if T > $t {
                        let xp_t = xp_g.add($t * 64);
                        let mut d0 = i32x4_splat(0);
                        let mut d1 = i32x4_splat(0);
                        let mut d2 = i32x4_splat(0);
                        let mut d3 = i32x4_splat(0);
                        macro_rules! c16_i16 {
                            ($c:expr) => {{
                                let x_lo = v128_load(xp_t.add($c).cast());
                                let x_hi = v128_load(xp_t.add($c + 8).cast());
                                let q0 = v128_load(wp0.add($c).cast());
                                d0 = i32x4_add(
                                    d0,
                                    i32x4_add(
                                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(q0), x_lo),
                                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(q0), x_hi),
                                    ),
                                );
                                let q1 = v128_load(wp1.add($c).cast());
                                d1 = i32x4_add(
                                    d1,
                                    i32x4_add(
                                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(q1), x_lo),
                                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(q1), x_hi),
                                    ),
                                );
                                let q2 = v128_load(wp2.add($c).cast());
                                d2 = i32x4_add(
                                    d2,
                                    i32x4_add(
                                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(q2), x_lo),
                                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(q2), x_hi),
                                    ),
                                );
                                let q3 = v128_load(wp3.add($c).cast());
                                d3 = i32x4_add(
                                    d3,
                                    i32x4_add(
                                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(q3), x_lo),
                                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(q3), x_hi),
                                    ),
                                );
                            }};
                        }
                        c16_i16!(0);
                        c16_i16!(16);
                        c16_i16!(32);
                        c16_i16!(48);
                        let dots = hsum4_i32x4(d0, d1, d2, d3);
                        $acc = f32x4_relaxed_madd(f32x4_convert_i32x4(dots), w_scale_v, $acc);
                    }
                };
            }
            do_tok_i16!(0, acc0);
            do_tok_i16!(1, acc1);
            do_tok_i16!(2, acc2);
            do_tok_i16!(3, acc3);
        }
        let bias_v = v128_load(b_ptr.cast());
        macro_rules! store_tok {
            ($t:expr, $acc:ident) => {
                if T > $t {
                    let mut res = f32x4_relaxed_madd($acc, f32x4_splat(*xsp.add($t)), bias_v);
                    let dst = yp.add($t * out_dim);
                    if ADD {
                        res = f32x4_add(v128_load(dst.cast()), res);
                    }
                    v128_store(dst.cast(), res);
                }
            };
        }
        store_tok!(0, acc0);
        store_tok!(1, acc1);
        store_tok!(2, acc2);
        store_tok!(3, acc3);
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn q8_blk4_tile_i16_tail<const IN: usize, const T: usize, const ADD: bool>(
    rs_ptr: *const u8,
    rq_ptr: *const u8,
    b_ptr: *const f32,
    xp: *const i16,
    xsp: *const f32,
    out_dim: usize,
    yp: *mut f32,
) {
    unsafe { q8_blk4_tile_i16::<IN, T, ADD>(rs_ptr, rq_ptr, b_ptr, xp, xsp, out_dim, yp) };
}

#[inline(never)]
fn q8_blk4_mat_i16_inner<const IN: usize, const ADD: bool>(
    w: &[u8],
    mat_off: usize,
    b_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 64 == 0 && IN <= MAX_Q8_IN) };
    assert!(out_dim % 4 == 0 && n <= TILE && y.len() >= n * out_dim);
    if n == 0 || out_dim == 0 {
        return;
    }
    let ng = IN / 64;
    let blk_bytes = ng * 264;
    let nb = out_dim >> 2;
    let w_slice = &w[mat_off..mat_off + nb * blk_bytes];
    let bias = read_f32_slice(w, b_off, out_dim);

    #[cfg(target_arch = "wasm32")]
    {
        let w_base = w_slice.as_ptr();
        let b_base = bias.as_ptr();
        let xp_base = qt.vals.as_ptr();
        let xsp_base = qt.scales.as_ptr();
        let y_base = y.as_mut_ptr();
        for rb in 0..nb {
            let r = rb * 4;
            unsafe {
                let blk = w_base.add(rb * blk_bytes);
                let rs_ptr = blk;
                let rq_ptr = blk.add(ng * 8);
                let b_ptr = b_base.add(r);
                let mut token = 0;
                while token < n {
                    let rem = n - token;
                    let xp = xp_base.add(token * 64);
                    let xsp = xsp_base.add(token);
                    let yp = y_base.add(token * out_dim + r);
                    if rem >= 4 {
                        q8_blk4_tile_i16::<IN, 4, ADD>(
                            rs_ptr, rq_ptr, b_ptr, xp, xsp, out_dim, yp,
                        );
                        token += 4;
                    } else {
                        match rem {
                            1 => q8_blk4_tile_i16_tail::<IN, 1, ADD>(
                                rs_ptr, rq_ptr, b_ptr, xp, xsp, out_dim, yp,
                            ),
                            2 => q8_blk4_tile_i16_tail::<IN, 2, ADD>(
                                rs_ptr, rq_ptr, b_ptr, xp, xsp, out_dim, yp,
                            ),
                            _ => q8_blk4_tile_i16_tail::<IN, 3, ADD>(
                                rs_ptr, rq_ptr, b_ptr, xp, xsp, out_dim, yp,
                            ),
                        }
                        break;
                    }
                }
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        for rb in 0..nb {
            let r = rb * 4;
            let blk = &w_slice[rb * blk_bytes..(rb + 1) * blk_bytes];
            let rs = &blk[..ng * 8];
            let rq = &blk[ng * 8..];
            for t in 0..n {
                let x_scale = qt.scales[t];
                for rs_idx in 0..4 {
                    let mut acc = 0.0f32;
                    for g in 0..ng {
                        let s_bytes = [rs[g * 8 + rs_idx * 2], rs[g * 8 + rs_idx * 2 + 1]];
                        let w_scale = f16_to_f32(u16::from_le_bytes(s_bytes));
                        let wp = &rq[g * 256 + rs_idx * 64..g * 256 + (rs_idx + 1) * 64];
                        let xp =
                            &qt.vals[g * QT_GRP_STRIDE + t * 64..g * QT_GRP_STRIDE + (t + 1) * 64];
                        let mut dots = 0i32;
                        for k in 0..64 {
                            dots += ((wp[k] as i8) as i32) * (xp[k] as i32);
                        }
                        acc += (dots as f32) * w_scale;
                    }
                    let res = acc * x_scale + bias[r + rs_idx];
                    let out_idx = t * out_dim + r + rs_idx;
                    if ADD {
                        y[out_idx] += res;
                    } else {
                        y[out_idx] = res;
                    }
                }
            }
        }
    }
}

/// Q8_BLK4 (`i16` activations) matmul fallback for parity-sensitive callsites.
#[inline(never)]
pub fn q8_blk4_mat_i16<const IN: usize>(
    w: &[u8],
    mat_off: usize,
    b_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
    add_to_out: bool,
) {
    if add_to_out {
        q8_blk4_mat_i16_inner::<IN, true>(w, mat_off, b_off, out_dim, qt, n, y);
    } else {
        q8_blk4_mat_i16_inner::<IN, false>(w, mat_off, b_off, out_dim, qt, n, y);
    }
}

/// On-the-fly SIMD FP16 matmul + bias (`in_dim % 16 == 0`, arbitrary `out_dim`).
#[inline(never)]
pub fn fp16_mat_bias(
    w: &[u8],
    w_off: usize,
    b_off: usize,
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    add: bool,
) {
    assert!(in_dim % 16 == 0);
    let row_bytes = in_dim * 2;
    assert!(w.len() >= w_off + out_dim * row_bytes && w.len() >= b_off + out_dim * 4);
    assert!(x.len() >= n * in_dim && y.len() >= n * out_dim);
    if n == 0 || out_dim == 0 {
        return;
    }

    #[cfg(target_arch = "wasm32")]
    {
        let w_base = unsafe { w.as_ptr().add(w_off) };
        let b_base = unsafe { w.as_ptr().add(b_off) };
        let mut token = 0;
        while token < n {
            let rem = n - token;
            unsafe {
                let xp = x.as_ptr().add(token * in_dim);
                let yp = y.as_mut_ptr().add(token * out_dim);
                if rem >= 16 {
                    fp16_tile_quads::<4>(w_base, b_base, xp, in_dim, out_dim, yp, add);
                    token += 16;
                } else if rem >= 8 {
                    fp16_tile_quads::<2>(w_base, b_base, xp, in_dim, out_dim, yp, add);
                    token += 8;
                } else if rem >= 4 {
                    fp16_tile_quads::<1>(w_base, b_base, xp, in_dim, out_dim, yp, add);
                    token += 4;
                } else {
                    match rem {
                        1 => fp16_tile_16::<1>(w_base, b_base, xp, in_dim, out_dim, yp, add),
                        2 => fp16_tile_16::<2>(w_base, b_base, xp, in_dim, out_dim, yp, add),
                        _ => fp16_tile_16::<3>(w_base, b_base, xp, in_dim, out_dim, yp, add),
                    }
                    break;
                }
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let w_u16 = read_u16_slice(w, w_off, out_dim * in_dim);
        let bias = read_f32_slice(w, b_off, out_dim);
        for t in 0..n {
            let xt = &x[t * in_dim..(t + 1) * in_dim];
            let yt = &mut y[t * out_dim..(t + 1) * out_dim];
            for r in 0..out_dim {
                let wr = &w_u16[r * in_dim..(r + 1) * in_dim];
                let mut acc = bias[r];
                for j in 0..in_dim {
                    acc += f16_to_f32(wr[j]) * xt[j];
                }
                if add {
                    yt[r] += acc;
                } else {
                    yt[r] = acc;
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn dot16_fp16_f32(
    w0: core::arch::wasm32::v128,
    w1: core::arch::wasm32::v128,
    w2: core::arch::wasm32::v128,
    w3: core::arch::wasm32::v128,
    row: *const f32,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    unsafe {
        let p0 = f32x4_mul(w0, v128_load(row.cast()));
        let p1 = f32x4_relaxed_madd(w1, v128_load(row.add(4).cast()), p0);
        let p2 = f32x4_relaxed_madd(w2, v128_load(row.add(8).cast()), p1);
        f32x4_relaxed_madd(w3, v128_load(row.add(12).cast()), p2)
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn fp16_tile_quads<const QUADS: usize>(
    w_base: *const u8,
    b_base: *const u8,
    xp: *const f32,
    in_dim: usize,
    out_dim: usize,
    yp: *mut f32,
    add: bool,
) {
    use core::arch::wasm32::*;
    let row_bytes = in_dim * 2;
    for r in 0..out_dim {
        unsafe {
            let wp = w_base.add(r * row_bytes);
            let mut acc = [f32x4_splat(0.0); QUADS];
            for j in (0..in_dim).step_by(16) {
                let w0 = f16x4_load_to_f32x4(wp.add(j * 2));
                let w1 = f16x4_load_to_f32x4(wp.add((j + 4) * 2));
                let w2 = f16x4_load_to_f32x4(wp.add((j + 8) * 2));
                let w3 = f16x4_load_to_f32x4(wp.add((j + 12) * 2));
                for qb in 0..QUADS {
                    let bt = qb * 4;
                    let s0 = dot16_fp16_f32(w0, w1, w2, w3, xp.add(bt * in_dim + j));
                    let s1 = dot16_fp16_f32(w0, w1, w2, w3, xp.add((bt + 1) * in_dim + j));
                    let s2 = dot16_fp16_f32(w0, w1, w2, w3, xp.add((bt + 2) * in_dim + j));
                    let s3 = dot16_fp16_f32(w0, w1, w2, w3, xp.add((bt + 3) * in_dim + j));
                    acc[qb] = f32x4_add(acc[qb], hsum4_f32x4(s0, s1, s2, s3));
                }
            }
            let bias = f32x4_splat(f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4])));
            if add {
                for qb in 0..QUADS {
                    let v = f32x4_add(acc[qb], bias);
                    let bt = qb * 4;
                    *yp.add(bt * out_dim + r) += f32x4_extract_lane::<0>(v);
                    *yp.add((bt + 1) * out_dim + r) += f32x4_extract_lane::<1>(v);
                    *yp.add((bt + 2) * out_dim + r) += f32x4_extract_lane::<2>(v);
                    *yp.add((bt + 3) * out_dim + r) += f32x4_extract_lane::<3>(v);
                }
            } else {
                for qb in 0..QUADS {
                    let v = f32x4_add(acc[qb], bias);
                    let bt = qb * 4;
                    *yp.add(bt * out_dim + r) = f32x4_extract_lane::<0>(v);
                    *yp.add((bt + 1) * out_dim + r) = f32x4_extract_lane::<1>(v);
                    *yp.add((bt + 2) * out_dim + r) = f32x4_extract_lane::<2>(v);
                    *yp.add((bt + 3) * out_dim + r) = f32x4_extract_lane::<3>(v);
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn fp16_tile_16<const TOKENS: usize>(
    w_base: *const u8,
    b_base: *const u8,
    xp: *const f32,
    in_dim: usize,
    out_dim: usize,
    yp: *mut f32,
    add: bool,
) {
    use core::arch::wasm32::*;
    let row_bytes = in_dim * 2;
    for r in 0..out_dim {
        unsafe {
            let wp = w_base.add(r * row_bytes);
            let mut acc = [f32x4_splat(0.0); TOKENS];
            for j in (0..in_dim).step_by(16) {
                let w0 = f16x4_load_to_f32x4(wp.add(j * 2));
                let w1 = f16x4_load_to_f32x4(wp.add((j + 4) * 2));
                let w2 = f16x4_load_to_f32x4(wp.add((j + 8) * 2));
                let w3 = f16x4_load_to_f32x4(wp.add((j + 12) * 2));
                for k in 0..TOKENS {
                    acc[k] = f32x4_add(
                        acc[k],
                        dot16_fp16_f32(w0, w1, w2, w3, xp.add(k * in_dim + j)),
                    );
                }
            }
            let bias = f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4]));
            if add {
                for k in 0..TOKENS {
                    let s = acc[k];
                    let dot = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
                        + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
                    *yp.add(k * out_dim + r) += dot + bias;
                }
            } else {
                for k in 0..TOKENS {
                    let s = acc[k];
                    let dot = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
                        + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
                    *yp.add(k * out_dim + r) = dot + bias;
                }
            }
        }
    }
}

/// Pack `[out_dim, in_dim]` FP16 weights into `ceil(out_dim / 4)` `4out` FP32 groups
/// (zero-padding unused rows when `out_dim % 4 != 0`).
pub fn pack_fp16_to_fp32_4out_padded(
    w: &[u8],
    w_off: usize,
    out_dim: usize,
    in_dim: usize,
    dst: &mut [f32],
) {
    let ng4 = (out_dim + 3) / 4;
    assert!(
        in_dim % 4 == 0
            && w.len() >= w_off + out_dim * in_dim * 2
            && dst.len() >= ng4 * in_dim * 4
    );
    let full_ng4 = out_dim / 4;
    let rem_out = out_dim % 4;

    #[cfg(target_arch = "wasm32")]
    {
        use core::arch::wasm32::*;
        let src_ptr = unsafe { w.as_ptr().add(w_off) };
        let dst_ptr = dst.as_mut_ptr();
        let row_bytes = in_dim * 2;
        for rg in 0..full_ng4 {
            let r = rg * 4;
            unsafe {
                let p0 = src_ptr.add(r * row_bytes);
                let p1 = src_ptr.add((r + 1) * row_bytes);
                let p2 = src_ptr.add((r + 2) * row_bytes);
                let p3 = src_ptr.add((r + 3) * row_bytes);
                let out_base = dst_ptr.add(rg * in_dim * 4);
                let mut j = 0;
                while j < in_dim {
                    let a0 = f16x4_load_to_f32x4(p0.add(j * 2));
                    let a1 = f16x4_load_to_f32x4(p1.add(j * 2));
                    let a2 = f16x4_load_to_f32x4(p2.add(j * 2));
                    let a3 = f16x4_load_to_f32x4(p3.add(j * 2));
                    let t0 = i32x4_shuffle::<0, 4, 1, 5>(a0, a1);
                    let t1 = i32x4_shuffle::<2, 6, 3, 7>(a0, a1);
                    let t2 = i32x4_shuffle::<0, 4, 1, 5>(a2, a3);
                    let t3 = i32x4_shuffle::<2, 6, 3, 7>(a2, a3);
                    v128_store(out_base.add(j * 4).cast(), i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                    v128_store(
                        out_base.add((j + 1) * 4).cast(),
                        i32x4_shuffle::<2, 3, 6, 7>(t0, t2),
                    );
                    v128_store(
                        out_base.add((j + 2) * 4).cast(),
                        i32x4_shuffle::<0, 1, 4, 5>(t1, t3),
                    );
                    v128_store(
                        out_base.add((j + 3) * 4).cast(),
                        i32x4_shuffle::<2, 3, 6, 7>(t1, t3),
                    );
                    j += 4;
                }
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let w_u16 = read_u16_slice(w, w_off, out_dim * in_dim);
        for rg in 0..full_ng4 {
            let r = rg * 4;
            let out_base = rg * in_dim * 4;
            for j in 0..in_dim {
                dst[out_base + j * 4] = f16_to_f32(w_u16[r * in_dim + j]);
                dst[out_base + j * 4 + 1] = f16_to_f32(w_u16[(r + 1) * in_dim + j]);
                dst[out_base + j * 4 + 2] = f16_to_f32(w_u16[(r + 2) * in_dim + j]);
                dst[out_base + j * 4 + 3] = f16_to_f32(w_u16[(r + 3) * in_dim + j]);
            }
        }
    }

    if rem_out != 0 {
        let w_u16 = read_u16_slice(w, w_off, out_dim * in_dim);
        let r = full_ng4 * 4;
        let out_base = full_ng4 * in_dim * 4;
        for j in 0..in_dim {
            for o in 0..4 {
                dst[out_base + j * 4 + o] = if o < rem_out {
                    f16_to_f32(w_u16[(r + o) * in_dim + j])
                } else {
                    0.0
                };
            }
        }
    }
}

/// Pre-decoded FP32 `4out` matmul + bias (safe for `out_dim % 4 != 0` with zero OOB reads/writes).
#[inline(never)]
pub fn f32_mat_bias_4out<const IN: usize>(
    w_4out: &[f32],
    bias: &[f32],
    out_dim: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    add: bool,
) {
    const { assert!(IN % 4 == 0) };
    let ng4_total = (out_dim + 3) / 4;
    assert!(
        w_4out.len() >= ng4_total * IN * 4
            && bias.len() >= out_dim
            && x.len() >= n * IN
            && y.len() >= n * out_dim
    );
    if out_dim == 0 || n == 0 {
        return;
    }

    let full_ng4 = out_dim >> 2;
    let rem_out = out_dim & 3;

    #[cfg(target_arch = "wasm32")]
    {
        let w_base = w_4out.as_ptr();
        let b_base = bias.as_ptr();
        let x_base = x.as_ptr();
        let y_base = y.as_mut_ptr();
        if full_ng4 > 0 {
            let blk_rg = if n <= 6 {
                full_ng4
            } else {
                const {
                    let b = 262_144 / (IN * 16);
                    if b > 1 { b } else { 1 }
                }
            };
            let mut rg_start = 0;
            while rg_start < full_ng4 {
                let rg_end = (rg_start + blk_rg).min(full_ng4);
                let mut token = 0;
                while token < n {
                    let rem = n - token;
                    let xp = unsafe { x_base.add(token * IN) };
                    let yp = unsafe { y_base.add(token * out_dim) };
                    if rem >= 6 {
                        f32_4out_tile_range::<IN, 6>(
                            w_base, b_base, xp, out_dim, yp, rg_start, rg_end, add,
                        );
                        token += 6;
                    } else if rem >= 4 {
                        f32_4out_tile_range::<IN, 4>(
                            w_base, b_base, xp, out_dim, yp, rg_start, rg_end, add,
                        );
                        token += 4;
                    } else if rem == 3 {
                        f32_4out_tile_range::<IN, 3>(
                            w_base, b_base, xp, out_dim, yp, rg_start, rg_end, add,
                        );
                        break;
                    } else if rem == 2 {
                        f32_4out_tile_range::<IN, 2>(
                            w_base, b_base, xp, out_dim, yp, rg_start, rg_end, add,
                        );
                        break;
                    } else {
                        f32_4out_tile_range::<IN, 1>(
                            w_base, b_base, xp, out_dim, yp, rg_start, rg_end, add,
                        );
                        break;
                    }
                }
                rg_start = rg_end;
            }
        }
        if rem_out != 0 {
            let r = full_ng4 * 4;
            let wp = unsafe { w_base.add(full_ng4 * IN * 4) };
            let bp = unsafe { b_base.add(r) };
            let mut token = 0;
            while token < n {
                let rem = n - token;
                let xp = unsafe { x_base.add(token * IN) };
                let yp = unsafe { y_base.add(token * out_dim + r) };
                if rem >= 6 {
                    f32_4out_tile_tail_rem::<IN, 6>(wp, bp, xp, out_dim, yp, rem_out, add);
                    token += 6;
                } else if rem >= 4 {
                    f32_4out_tile_tail_rem::<IN, 4>(wp, bp, xp, out_dim, yp, rem_out, add);
                    token += 4;
                } else if rem == 3 {
                    f32_4out_tile_tail_rem::<IN, 3>(wp, bp, xp, out_dim, yp, rem_out, add);
                    break;
                } else if rem == 2 {
                    f32_4out_tile_tail_rem::<IN, 2>(wp, bp, xp, out_dim, yp, rem_out, add);
                    break;
                } else {
                    f32_4out_tile_tail_rem::<IN, 1>(wp, bp, xp, out_dim, yp, rem_out, add);
                    break;
                }
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        for rg in 0..full_ng4 {
            let r = rg * 4;
            let w_grp = &w_4out[rg * IN * 4..(rg + 1) * IN * 4];
            for t in 0..n {
                let xt = &x[t * IN..(t + 1) * IN];
                let mut acc = [bias[r], bias[r + 1], bias[r + 2], bias[r + 3]];
                for j in 0..IN {
                    let xv = xt[j];
                    acc[0] += w_grp[j * 4] * xv;
                    acc[1] += w_grp[j * 4 + 1] * xv;
                    acc[2] += w_grp[j * 4 + 2] * xv;
                    acc[3] += w_grp[j * 4 + 3] * xv;
                }
                let base = t * out_dim + r;
                if add {
                    for o in 0..4 {
                        y[base + o] += acc[o];
                    }
                } else {
                    y[base..base + 4].copy_from_slice(&acc);
                }
            }
        }
        if rem_out != 0 {
            let r = full_ng4 * 4;
            let w_grp = &w_4out[full_ng4 * IN * 4..(full_ng4 + 1) * IN * 4];
            for t in 0..n {
                let xt = &x[t * IN..(t + 1) * IN];
                let mut acc = [0.0f32; 4];
                for o in 0..rem_out {
                    acc[o] = bias[r + o];
                }
                for j in 0..IN {
                    let xv = xt[j];
                    for o in 0..rem_out {
                        acc[o] += w_grp[j * 4 + o] * xv;
                    }
                }
                let base = t * out_dim + r;
                if add {
                    for o in 0..rem_out {
                        y[base + o] += acc[o];
                    }
                } else {
                    y[base..base + rem_out].copy_from_slice(&acc[..rem_out]);
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn f32_4out_tile_range<const IN: usize, const TOKENS: usize>(
    w_base: *const f32,
    b_ptr: *const f32,
    xp: *const f32,
    out_dim: usize,
    yp: *mut f32,
    rg_start: usize,
    rg_end: usize,
    add: bool,
) {
    use core::arch::wasm32::*;
    const { assert!(TOKENS >= 1 && TOKENS <= 6 && IN % 4 == 0) };
    let stride4 = IN * 4;
    for rg in rg_start..rg_end {
        let r = rg * 4;
        unsafe {
            let wp = w_base.add(rg * stride4);
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);
            let mut acc2 = f32x4_splat(0.0);
            let mut acc3 = f32x4_splat(0.0);
            let mut acc4 = f32x4_splat(0.0);
            let mut acc5 = f32x4_splat(0.0);
            let mut j = 0;
            while j < IN {
                let w0 = v128_load(wp.add(j * 4).cast());
                let w1 = v128_load(wp.add((j + 1) * 4).cast());
                let w2 = v128_load(wp.add((j + 2) * 4).cast());
                let w3 = v128_load(wp.add((j + 3) * 4).cast());
                macro_rules! tok_acc {
                    ($k:expr, $acc:ident) => {
                        if TOKENS > $k {
                            let xv = v128_load(xp.add($k * IN + j).cast());
                            let mut a =
                                f32x4_relaxed_madd(w0, i32x4_shuffle::<0, 0, 0, 0>(xv, xv), $acc);
                            a = f32x4_relaxed_madd(w1, i32x4_shuffle::<1, 1, 1, 1>(xv, xv), a);
                            a = f32x4_relaxed_madd(w2, i32x4_shuffle::<2, 2, 2, 2>(xv, xv), a);
                            $acc = f32x4_relaxed_madd(w3, i32x4_shuffle::<3, 3, 3, 3>(xv, xv), a);
                        }
                    };
                }
                tok_acc!(0, acc0);
                tok_acc!(1, acc1);
                tok_acc!(2, acc2);
                tok_acc!(3, acc3);
                tok_acc!(4, acc4);
                tok_acc!(5, acc5);
                j += 4;
            }
            let bias = v128_load(b_ptr.add(r).cast());
            macro_rules! store_tok {
                ($k:expr, $acc:ident, $is_add:expr) => {
                    if TOKENS > $k {
                        let sum = f32x4_add($acc, bias);
                        let dst = yp.add($k * out_dim + r);
                        if $is_add {
                            v128_store(dst.cast(), f32x4_add(v128_load(dst.cast()), sum));
                        } else {
                            v128_store(dst.cast(), sum);
                        }
                    }
                };
            }
            if add {
                store_tok!(0, acc0, true);
                store_tok!(1, acc1, true);
                store_tok!(2, acc2, true);
                store_tok!(3, acc3, true);
                store_tok!(4, acc4, true);
                store_tok!(5, acc5, true);
            } else {
                store_tok!(0, acc0, false);
                store_tok!(1, acc1, false);
                store_tok!(2, acc2, false);
                store_tok!(3, acc3, false);
                store_tok!(4, acc4, false);
                store_tok!(5, acc5, false);
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn f32_4out_tile_tail_rem<const IN: usize, const TOKENS: usize>(
    wp: *const f32,
    b_ptr: *const f32,
    xp: *const f32,
    out_dim: usize,
    yp: *mut f32,
    rem_out: usize,
    add: bool,
) {
    use core::arch::wasm32::*;
    const { assert!(TOKENS >= 1 && TOKENS <= 6 && IN % 4 == 0) };
    unsafe {
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let mut acc2 = f32x4_splat(0.0);
        let mut acc3 = f32x4_splat(0.0);
        let mut acc4 = f32x4_splat(0.0);
        let mut acc5 = f32x4_splat(0.0);
        let mut j = 0;
        while j < IN {
            let w0 = v128_load(wp.add(j * 4).cast());
            let w1 = v128_load(wp.add((j + 1) * 4).cast());
            let w2 = v128_load(wp.add((j + 2) * 4).cast());
            let w3 = v128_load(wp.add((j + 3) * 4).cast());
            macro_rules! tok_acc {
                ($k:expr, $acc:ident) => {
                    if TOKENS > $k {
                        let xv = v128_load(xp.add($k * IN + j).cast());
                        let mut a =
                            f32x4_relaxed_madd(w0, i32x4_shuffle::<0, 0, 0, 0>(xv, xv), $acc);
                        a = f32x4_relaxed_madd(w1, i32x4_shuffle::<1, 1, 1, 1>(xv, xv), a);
                        a = f32x4_relaxed_madd(w2, i32x4_shuffle::<2, 2, 2, 2>(xv, xv), a);
                        $acc = f32x4_relaxed_madd(w3, i32x4_shuffle::<3, 3, 3, 3>(xv, xv), a);
                    }
                };
            }
            tok_acc!(0, acc0);
            tok_acc!(1, acc1);
            tok_acc!(2, acc2);
            tok_acc!(3, acc3);
            tok_acc!(4, acc4);
            tok_acc!(5, acc5);
            j += 4;
        }
        let mut b_arr = [0.0f32; 4];
        for o in 0..rem_out {
            b_arr[o] = *b_ptr.add(o);
        }
        let bias = v128_load(b_arr.as_ptr().cast());
        macro_rules! store_tail {
            ($k:expr, $acc:ident) => {
                if TOKENS > $k {
                    let sum = f32x4_add($acc, bias);
                    let mut out_arr = [0.0f32; 4];
                    v128_store(out_arr.as_mut_ptr().cast(), sum);
                    let dst = yp.add($k * out_dim);
                    if add {
                        for o in 0..rem_out {
                            *dst.add(o) += out_arr[o];
                        }
                    } else {
                        for o in 0..rem_out {
                            *dst.add(o) = out_arr[o];
                        }
                    }
                }
            };
        }
        store_tail!(0, acc0);
        store_tail!(1, acc1);
        store_tail!(2, acc2);
        store_tail!(3, acc3);
        store_tail!(4, acc4);
        store_tail!(5, acc5);
    }
}

// ============================================================================
// Milestone 3 Track (d) Kernels: Head-Major QKV Copy/Norm & Compacted SDPA
// ============================================================================

#[inline(always)]
pub unsafe fn dot_simd<const D_HEAD: usize>(a: *const f32, b: *const f32) -> f32 {
    const { assert!(D_HEAD % 8 == 0) };
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let mut s0 = f32x4_splat(0.0);
        let mut s1 = f32x4_splat(0.0);
        for j in (0..D_HEAD).step_by(8) {
            s0 = f32x4_relaxed_madd(
                v128_load(a.add(j).cast()),
                v128_load(b.add(j).cast()),
                s0,
            );
            s1 = f32x4_relaxed_madd(
                v128_load(a.add(j + 4).cast()),
                v128_load(b.add(j + 4).cast()),
                s1,
            );
        }
        let s = f32x4_add(s0, s1);
        (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
            + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s))
    }
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        let mut s = 0.0f32;
        for j in 0..D_HEAD {
            s += *a.add(j) * *b.add(j);
        }
        s
    }
}

#[inline(always)]
pub unsafe fn copy_head_vec<const D_HEAD: usize>(src: *const f32, dst: *mut f32) {
    const { assert!(D_HEAD % 4 == 0) };
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        for j in (0..D_HEAD).step_by(4) {
            v128_store(dst.add(j).cast(), v128_load(src.add(j).cast()));
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, D_HEAD);
    }
}

#[inline(always)]
pub unsafe fn rms_norm_no_affine_copy_hm<const D_HEAD: usize>(
    src: *const f32,
    dst: *mut f32,
    scale_mult: f32,
) {
    const { assert!(D_HEAD % 8 == 0) };
    let ss = unsafe { dot_simd::<D_HEAD>(src, src) };
    let inv = (ss / D_HEAD as f32 + 1e-6).sqrt().recip() * scale_mult;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let inv_v = f32x4_splat(inv);
        for j in (0..D_HEAD).step_by(8) {
            v128_store(
                dst.add(j).cast(),
                f32x4_mul(v128_load(src.add(j).cast()), inv_v),
            );
            v128_store(
                dst.add(j + 4).cast(),
                f32x4_mul(v128_load(src.add(j + 4).cast()), inv_v),
            );
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        for j in 0..D_HEAD {
            *dst.add(j) = *src.add(j) * inv;
        }
    }
}

#[inline(always)]
pub unsafe fn rms_norm_rope_copy_hm_32(
    src: *const f32,
    dst: *mut f32,
    cos_h: *const f32,
    sin_h: *const f32,
    scale_mult: f32,
) {
    let ss = unsafe { dot_simd::<32>(src, src) };
    let inv = (ss / 32.0 + 1e-6).sqrt().recip() * scale_mult;
    #[cfg(target_arch = "wasm32")]
    unsafe {
        use core::arch::wasm32::*;
        let inv_v = f32x4_splat(inv);
        for j in (0..16).step_by(4) {
            let x1 = f32x4_mul(v128_load(src.add(j).cast()), inv_v);
            let x2 = f32x4_mul(v128_load(src.add(j + 16).cast()), inv_v);
            let c = v128_load(cos_h.add(j).cast());
            let s = v128_load(sin_h.add(j).cast());
            v128_store(
                dst.add(j).cast(),
                f32x4_relaxed_nmadd(x2, s, f32x4_mul(x1, c)),
            );
            v128_store(
                dst.add(j + 16).cast(),
                f32x4_relaxed_madd(x1, s, f32x4_mul(x2, c)),
            );
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        for j in 0..16 {
            let x1 = *src.add(j) * inv;
            let x2 = *src.add(j + 16) * inv;
            let c = *cos_h.add(j);
            let s = *sin_h.add(j);
            *dst.add(j) = x1 * c - x2 * s;
            *dst.add(j + 16) = x2 * c + x1 * s;
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn dot4x2_head<const D_HEAD: usize>(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k0: *const f32,
    k1: *const f32,
) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use core::arch::wasm32::*;
    const { assert!(D_HEAD == 32 || D_HEAD == 64) };
    unsafe {
        let mut a00 = f32x4_splat(0.0);
        let mut a01 = f32x4_splat(0.0);
        let mut a02 = f32x4_splat(0.0);
        let mut a03 = f32x4_splat(0.0);
        let mut a10 = f32x4_splat(0.0);
        let mut a11 = f32x4_splat(0.0);
        let mut a12 = f32x4_splat(0.0);
        let mut a13 = f32x4_splat(0.0);
        macro_rules! step4 {
            ($j:expr) => {{
                let kv0 = v128_load(k0.add($j).cast());
                let kv1 = v128_load(k1.add($j).cast());
                let qv0 = v128_load(q0.add($j).cast());
                a00 = f32x4_relaxed_madd(qv0, kv0, a00);
                a10 = f32x4_relaxed_madd(qv0, kv1, a10);
                let qv1 = v128_load(q1.add($j).cast());
                a01 = f32x4_relaxed_madd(qv1, kv0, a01);
                a11 = f32x4_relaxed_madd(qv1, kv1, a11);
                let qv2 = v128_load(q2.add($j).cast());
                a02 = f32x4_relaxed_madd(qv2, kv0, a02);
                a12 = f32x4_relaxed_madd(qv2, kv1, a12);
                let qv3 = v128_load(q3.add($j).cast());
                a03 = f32x4_relaxed_madd(qv3, kv0, a03);
                a13 = f32x4_relaxed_madd(qv3, kv1, a13);
            }};
        }
        for j in (0..D_HEAD).step_by(4) {
            step4!(j);
        }
        (
            hsum4_f32x4(a00, a01, a02, a03),
            hsum4_f32x4(a10, a11, a12, a13),
        )
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn dot4_head_v<const D_HEAD: usize>(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    kp: *const f32,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    const { assert!(D_HEAD == 32 || D_HEAD == 64) };
    unsafe {
        let mut a0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut a2 = f32x4_splat(0.0);
        let mut a3 = f32x4_splat(0.0);
        for j in (0..D_HEAD).step_by(4) {
            let kv0 = v128_load(kp.add(j).cast());
            a0 = f32x4_relaxed_madd(v128_load(q0.add(j).cast()), kv0, a0);
            a1 = f32x4_relaxed_madd(v128_load(q1.add(j).cast()), kv0, a1);
            a2 = f32x4_relaxed_madd(v128_load(q2.add(j).cast()), kv0, a2);
            a3 = f32x4_relaxed_madd(v128_load(q3.add(j).cast()), kv0, a3);
        }
        hsum4_f32x4(a0, a1, a2, a3)
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn qk_1q_4k_32(
    q_ptr: *const f32,
    k_base: *const f32,
    kv_len: usize,
    sp: *mut f32,
) -> f32 {
    use core::arch::wasm32::*;
    unsafe {
        let q0 = v128_load(q_ptr.cast());
        let q1 = v128_load(q_ptr.add(4).cast());
        let q2 = v128_load(q_ptr.add(8).cast());
        let q3 = v128_load(q_ptr.add(12).cast());
        let q4 = v128_load(q_ptr.add(16).cast());
        let q5 = v128_load(q_ptr.add(20).cast());
        let q6 = v128_load(q_ptr.add(24).cast());
        let q7 = v128_load(q_ptr.add(28).cast());
        let mut m_vec = f32x4_splat(f32::NEG_INFINITY);
        let mut k = 0;
        while k + 4 <= kv_len {
            let kp0 = k_base.add(k * 32);
            let kp1 = kp0.add(32);
            let kp2 = kp0.add(64);
            let kp3 = kp0.add(96);
            macro_rules! step_q {
                ($qi:expr, $off:expr, $init:expr) => {
                    if $init {
                        (
                            f32x4_mul($qi, v128_load(kp0.add($off).cast())),
                            f32x4_mul($qi, v128_load(kp1.add($off).cast())),
                            f32x4_mul($qi, v128_load(kp2.add($off).cast())),
                            f32x4_mul($qi, v128_load(kp3.add($off).cast())),
                        )
                    } else {
                        unreachable!()
                    }
                };
            }
            let (mut a0, mut a1, mut a2, mut a3) = step_q!(q0, 0, true);
            macro_rules! acc_q {
                ($qi:expr, $off:expr) => {{
                    a0 = f32x4_relaxed_madd($qi, v128_load(kp0.add($off).cast()), a0);
                    a1 = f32x4_relaxed_madd($qi, v128_load(kp1.add($off).cast()), a1);
                    a2 = f32x4_relaxed_madd($qi, v128_load(kp2.add($off).cast()), a2);
                    a3 = f32x4_relaxed_madd($qi, v128_load(kp3.add($off).cast()), a3);
                }};
            }
            acc_q!(q1, 4);
            acc_q!(q2, 8);
            acc_q!(q3, 12);
            acc_q!(q4, 16);
            acc_q!(q5, 20);
            acc_q!(q6, 24);
            acc_q!(q7, 28);
            let r = hsum4_f32x4(a0, a1, a2, a3);
            m_vec = f32x4_pmax(m_vec, r);
            v128_store(sp.add(k).cast(), r);
            k += 4;
        }
        let mut max_s = f32x4_extract_lane::<0>(m_vec)
            .max(f32x4_extract_lane::<1>(m_vec))
            .max(f32x4_extract_lane::<2>(m_vec))
            .max(f32x4_extract_lane::<3>(m_vec));
        while k < kv_len {
            let kp = k_base.add(k * 32);
            let mut a = f32x4_mul(q0, v128_load(kp.cast()));
            a = f32x4_relaxed_madd(q1, v128_load(kp.add(4).cast()), a);
            a = f32x4_relaxed_madd(q2, v128_load(kp.add(8).cast()), a);
            a = f32x4_relaxed_madd(q3, v128_load(kp.add(12).cast()), a);
            a = f32x4_relaxed_madd(q4, v128_load(kp.add(16).cast()), a);
            a = f32x4_relaxed_madd(q5, v128_load(kp.add(20).cast()), a);
            a = f32x4_relaxed_madd(q6, v128_load(kp.add(24).cast()), a);
            a = f32x4_relaxed_madd(q7, v128_load(kp.add(28).cast()), a);
            let sc = (f32x4_extract_lane::<0>(a) + f32x4_extract_lane::<1>(a))
                + (f32x4_extract_lane::<2>(a) + f32x4_extract_lane::<3>(a));
            *sp.add(k) = sc;
            if sc > max_s {
                max_s = sc;
            }
            k += 1;
        }
        max_s
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn qk_4q_tail_1k<const D_HEAD: usize>(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    kp: *const f32,
    sp: *mut f32,
    k: usize,
    max_rows_stride: usize,
    m_out: *mut f32,
) {
    use core::arch::wasm32::*;
    unsafe {
        let r0 = dot4_head_v::<D_HEAD>(q0, q1, q2, q3, kp);
        *sp.add(k) = f32x4_extract_lane::<0>(r0);
        *sp.add(max_rows_stride + k) = f32x4_extract_lane::<1>(r0);
        *sp.add(2 * max_rows_stride + k) = f32x4_extract_lane::<2>(r0);
        *sp.add(3 * max_rows_stride + k) = f32x4_extract_lane::<3>(r0);
        v128_store(m_out.cast(), f32x4_pmax(v128_load(m_out.cast()), r0));
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn qk_4q_hm<const D_HEAD: usize>(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k_base: *const f32,
    kv_len: usize,
    sp: *mut f32,
    max_rows_stride: usize,
    m_out: *mut f32,
) {
    use core::arch::wasm32::*;
    let mut m_vec = f32x4_splat(f32::NEG_INFINITY);
    unsafe {
        let sp0 = sp;
        let sp1 = sp.add(max_rows_stride);
        let sp2 = sp.add(2 * max_rows_stride);
        let sp3 = sp.add(3 * max_rows_stride);
        let mut k = 0;
        while k + 2 <= kv_len {
            let (r0, r1) = dot4x2_head::<D_HEAD>(
                q0,
                q1,
                q2,
                q3,
                k_base.add(k * D_HEAD),
                k_base.add((k + 1) * D_HEAD),
            );
            *sp0.add(k) = f32x4_extract_lane::<0>(r0);
            *sp0.add(k + 1) = f32x4_extract_lane::<0>(r1);
            *sp1.add(k) = f32x4_extract_lane::<1>(r0);
            *sp1.add(k + 1) = f32x4_extract_lane::<1>(r1);
            *sp2.add(k) = f32x4_extract_lane::<2>(r0);
            *sp2.add(k + 1) = f32x4_extract_lane::<2>(r1);
            *sp3.add(k) = f32x4_extract_lane::<3>(r0);
            *sp3.add(k + 1) = f32x4_extract_lane::<3>(r1);
            m_vec = f32x4_pmax(m_vec, f32x4_pmax(r0, r1));
            k += 2;
        }
        v128_store(m_out.cast(), m_vec);
        if k < kv_len {
            qk_4q_tail_1k::<D_HEAD>(
                q0,
                q1,
                q2,
                q3,
                k_base.add(k * D_HEAD),
                sp,
                k,
                max_rows_stride,
                m_out,
            );
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn accum_v_4q_8<const D_HEAD: usize>(
    ep0: *const f32,
    ep1: *const f32,
    ep2: *const f32,
    ep3: *const f32,
    vp: *const u32,
    nnz4: usize,
    nnz_tail: usize,
    off: usize,
    inv0_s: f32,
    inv1_s: f32,
    inv2_s: f32,
    inv3_s: f32,
    dst0: *mut f32,
    dst1: *mut f32,
    dst2: *mut f32,
    dst3: *mut f32,
) {
    use core::arch::wasm32::*;
    let zero = f32x4_splat(0.0);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut b0 = zero;
    let mut b1 = zero;
    let mut c0 = zero;
    let mut c1 = zero;
    let mut d0 = zero;
    let mut d1 = zero;
    unsafe {
        for g in 0..nnz4 {
            let w0 = v128_load(ep0.add(g * 4).cast());
            let w1 = v128_load(ep1.add(g * 4).cast());
            let w2 = v128_load(ep2.add(g * 4).cast());
            let w3 = v128_load(ep3.add(g * 4).cast());
            let vk_base = ((*vp.add(g) as usize) as *const f32).add(off);
            macro_rules! step_k4 {
                ($lane:expr, $vk:expr) => {{
                    let v0 = v128_load($vk.cast());
                    let v1 = v128_load($vk.add(4).cast());
                    let p0 = i32x4_shuffle::<$lane, $lane, $lane, $lane>(w0, w0);
                    a0 = f32x4_relaxed_madd(p0, v0, a0);
                    a1 = f32x4_relaxed_madd(p0, v1, a1);
                    let p1 = i32x4_shuffle::<$lane, $lane, $lane, $lane>(w1, w1);
                    b0 = f32x4_relaxed_madd(p1, v0, b0);
                    b1 = f32x4_relaxed_madd(p1, v1, b1);
                    let p2 = i32x4_shuffle::<$lane, $lane, $lane, $lane>(w2, w2);
                    c0 = f32x4_relaxed_madd(p2, v0, c0);
                    c1 = f32x4_relaxed_madd(p2, v1, c1);
                    let p3 = i32x4_shuffle::<$lane, $lane, $lane, $lane>(w3, w3);
                    d0 = f32x4_relaxed_madd(p3, v0, d0);
                    d1 = f32x4_relaxed_madd(p3, v1, d1);
                }};
            }
            step_k4!(0, vk_base);
            step_k4!(1, vk_base.add(D_HEAD));
            step_k4!(2, vk_base.add(2 * D_HEAD));
            step_k4!(3, vk_base.add(3 * D_HEAD));
        }
        for t in 0..nnz_tail {
            let idx = nnz4 * 4 + t;
            let vk = ((*vp.add(nnz4 + t) as usize) as *const f32).add(off);
            let v0 = v128_load(vk.cast());
            let v1 = v128_load(vk.add(4).cast());
            let p0 = f32x4_splat(*ep0.add(idx));
            a0 = f32x4_relaxed_madd(p0, v0, a0);
            a1 = f32x4_relaxed_madd(p0, v1, a1);
            let p1 = f32x4_splat(*ep1.add(idx));
            b0 = f32x4_relaxed_madd(p1, v0, b0);
            b1 = f32x4_relaxed_madd(p1, v1, b1);
            let p2 = f32x4_splat(*ep2.add(idx));
            c0 = f32x4_relaxed_madd(p2, v0, c0);
            c1 = f32x4_relaxed_madd(p2, v1, c1);
            let p3 = f32x4_splat(*ep3.add(idx));
            d0 = f32x4_relaxed_madd(p3, v0, d0);
            d1 = f32x4_relaxed_madd(p3, v1, d1);
        }
        let inv0 = f32x4_splat(inv0_s);
        v128_store(dst0.add(off).cast(), f32x4_mul(a0, inv0));
        v128_store(dst0.add(off + 4).cast(), f32x4_mul(a1, inv0));
        let inv1 = f32x4_splat(inv1_s);
        v128_store(dst1.add(off).cast(), f32x4_mul(b0, inv1));
        v128_store(dst1.add(off + 4).cast(), f32x4_mul(b1, inv1));
        let inv2 = f32x4_splat(inv2_s);
        v128_store(dst2.add(off).cast(), f32x4_mul(c0, inv2));
        v128_store(dst2.add(off + 4).cast(), f32x4_mul(c1, inv2));
        let inv3 = f32x4_splat(inv3_s);
        v128_store(dst3.add(off).cast(), f32x4_mul(d0, inv3));
        v128_store(dst3.add(off + 4).cast(), f32x4_mul(d1, inv3));
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn softmax_and_accum_v_4q<const D_HEAD: usize>(
    s0: &mut [f32],
    m0: f32,
    s1: &mut [f32],
    m1: f32,
    s2: &mut [f32],
    m2: f32,
    s3: &mut [f32],
    m3: f32,
    n_active: usize,
    v_base: *const f32,
    dst0: *mut f32,
    dst1: *mut f32,
    dst2: *mut f32,
    dst3: *mut f32,
    nz_vp_buf: &mut [u32],
) {
    use core::arch::wasm32::*;
    const { assert!(D_HEAD == 32 || D_HEAD == 64) };
    assert!(
        n_active <= MAX_ROWS
            && s0.len() >= n_active
            && s1.len() >= n_active
            && s2.len() >= n_active
            && s3.len() >= n_active
            && nz_vp_buf.len() >= n_active
    );
    let v_base_u32 = v_base as usize as u32;
    let vmax0 = f32x4_splat(m0);
    let vmax1 = f32x4_splat(m1);
    let vmax2 = f32x4_splat(m2);
    let vmax3 = f32x4_splat(m3);
    let zero = f32x4_splat(0.0);
    let mut sum_v0 = zero;
    let mut sum_v1 = zero;
    let mut sum_v2 = zero;
    let mut sum_v3 = zero;
    let mut nnz4 = 0usize;
    let n4 = n_active & !3;
    let shift: u32 = if D_HEAD == 32 { 7 } else { 8 };
    unsafe {
        let sp0 = s0.as_mut_ptr();
        let sp1 = s1.as_mut_ptr();
        let sp2 = s2.as_mut_ptr();
        let sp3 = s3.as_mut_ptr();
        let vp = nz_vp_buf.as_mut_ptr();
        for k in (0..n4).step_by(4) {
            let e0 = fast_exp_neg_x4(f32x4_sub(v128_load(sp0.add(k).cast()), vmax0));
            let e1 = fast_exp_neg_x4(f32x4_sub(v128_load(sp1.add(k).cast()), vmax1));
            let e2 = fast_exp_neg_x4(f32x4_sub(v128_load(sp2.add(k).cast()), vmax2));
            let e3 = fast_exp_neg_x4(f32x4_sub(v128_load(sp3.add(k).cast()), vmax3));
            sum_v0 = f32x4_add(sum_v0, e0);
            sum_v1 = f32x4_add(sum_v1, e1);
            sum_v2 = f32x4_add(sum_v2, e2);
            sum_v3 = f32x4_add(sum_v3, e3);
            let m = i32x4_bitmask(f32x4_gt(
                f32x4_pmax(f32x4_pmax(e0, e1), f32x4_pmax(e2, e3)),
                zero,
            )) as u32;
            if m != 0 {
                let d_off = nnz4 * 4;
                v128_store(sp0.add(d_off).cast(), e0);
                v128_store(sp1.add(d_off).cast(), e1);
                v128_store(sp2.add(d_off).cast(), e2);
                v128_store(sp3.add(d_off).cast(), e3);
                *vp.add(nnz4) = v_base_u32.wrapping_add((k as u32) << shift);
                nnz4 += 1;
            }
        }
    }
    let hsum = |v: v128| -> f32 {
        (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
            + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
    };
    let mut sum0 = hsum(sum_v0);
    let mut sum1 = hsum(sum_v1);
    let mut sum2 = hsum(sum_v2);
    let mut sum3 = hsum(sum_v3);
    let mut nnz_tail = 0usize;
    unsafe {
        let sp0 = s0.as_mut_ptr();
        let sp1 = s1.as_mut_ptr();
        let sp2 = s2.as_mut_ptr();
        let sp3 = s3.as_mut_ptr();
        let vp = nz_vp_buf.as_mut_ptr();
        for k in n4..n_active {
            let e0 = f32x4_extract_lane::<0>(fast_exp_neg_x4(f32x4_splat(*sp0.add(k) - m0)));
            let e1 = f32x4_extract_lane::<0>(fast_exp_neg_x4(f32x4_splat(*sp1.add(k) - m1)));
            let e2 = f32x4_extract_lane::<0>(fast_exp_neg_x4(f32x4_splat(*sp2.add(k) - m2)));
            let e3 = f32x4_extract_lane::<0>(fast_exp_neg_x4(f32x4_splat(*sp3.add(k) - m3)));
            sum0 += e0;
            sum1 += e1;
            sum2 += e2;
            sum3 += e3;
            if e0 > 0.0 || e1 > 0.0 || e2 > 0.0 || e3 > 0.0 {
                let d_off = nnz4 * 4 + nnz_tail;
                *sp0.add(d_off) = e0;
                *sp1.add(d_off) = e1;
                *sp2.add(d_off) = e2;
                *sp3.add(d_off) = e3;
                *vp.add(nnz4 + nnz_tail) = v_base_u32.wrapping_add((k as u32) << shift);
                nnz_tail += 1;
            }
        }
    }
    if (nnz4 == 0 && nnz_tail == 0) || (sum0 <= 0.0 && sum1 <= 0.0 && sum2 <= 0.0 && sum3 <= 0.0) {
        unsafe {
            for i in (0..D_HEAD).step_by(4) {
                v128_store(dst0.add(i).cast(), zero);
                v128_store(dst1.add(i).cast(), zero);
                v128_store(dst2.add(i).cast(), zero);
                v128_store(dst3.add(i).cast(), zero);
            }
        }
        return;
    }
    let inv0_s = if sum0 > 0.0 { sum0.recip() } else { 0.0 };
    let inv1_s = if sum1 > 0.0 { sum1.recip() } else { 0.0 };
    let inv2_s = if sum2 > 0.0 { sum2.recip() } else { 0.0 };
    let inv3_s = if sum3 > 0.0 { sum3.recip() } else { 0.0 };
    unsafe {
        let ep0 = s0.as_ptr();
        let ep1 = s1.as_ptr();
        let ep2 = s2.as_ptr();
        let ep3 = s3.as_ptr();
        let vp = nz_vp_buf.as_ptr();
        for oct in 0..(D_HEAD / 8) {
            accum_v_4q_8::<D_HEAD>(
                ep0,
                ep1,
                ep2,
                ep3,
                vp,
                nnz4,
                nnz_tail,
                oct * 8,
                inv0_s,
                inv1_s,
                inv2_s,
                inv3_s,
                dst0,
                dst1,
                dst2,
                dst3,
            );
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn accum_v_2q_16<const D_HEAD: usize>(
    ep0: *const f32,
    ep1: *const f32,
    vp: *const u32,
    nnz4: usize,
    nnz_tail: usize,
    off: usize,
    inv0_s: f32,
    inv1_s: f32,
    dst0: *mut f32,
    dst1: *mut f32,
) {
    use core::arch::wasm32::*;
    let zero = f32x4_splat(0.0);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut a2 = zero;
    let mut a3 = zero;
    let mut b0 = zero;
    let mut b1 = zero;
    let mut b2 = zero;
    let mut b3 = zero;
    unsafe {
        for g in 0..nnz4 {
            let w0 = v128_load(ep0.add(g * 4).cast());
            let w1 = v128_load(ep1.add(g * 4).cast());
            let vk_base = ((*vp.add(g) as usize) as *const f32).add(off);
            macro_rules! step_k {
                ($lane:expr, $vk:expr) => {{
                    let p0 = i32x4_shuffle::<$lane, $lane, $lane, $lane>(w0, w0);
                    let p1 = i32x4_shuffle::<$lane, $lane, $lane, $lane>(w1, w1);
                    let v0 = v128_load($vk.cast());
                    a0 = f32x4_relaxed_madd(p0, v0, a0);
                    b0 = f32x4_relaxed_madd(p1, v0, b0);
                    let v1 = v128_load($vk.add(4).cast());
                    a1 = f32x4_relaxed_madd(p0, v1, a1);
                    b1 = f32x4_relaxed_madd(p1, v1, b1);
                    let v2 = v128_load($vk.add(8).cast());
                    a2 = f32x4_relaxed_madd(p0, v2, a2);
                    b2 = f32x4_relaxed_madd(p1, v2, b2);
                    let v3 = v128_load($vk.add(12).cast());
                    a3 = f32x4_relaxed_madd(p0, v3, a3);
                    b3 = f32x4_relaxed_madd(p1, v3, b3);
                }};
            }
            step_k!(0, vk_base);
            step_k!(1, vk_base.add(D_HEAD));
            step_k!(2, vk_base.add(2 * D_HEAD));
            step_k!(3, vk_base.add(3 * D_HEAD));
        }
        for t in 0..nnz_tail {
            let p0 = f32x4_splat(*ep0.add(nnz4 * 4 + t));
            let p1 = f32x4_splat(*ep1.add(nnz4 * 4 + t));
            let vk = ((*vp.add(nnz4 + t) as usize) as *const f32).add(off);
            let v0 = v128_load(vk.cast());
            a0 = f32x4_relaxed_madd(p0, v0, a0);
            b0 = f32x4_relaxed_madd(p1, v0, b0);
            let v1 = v128_load(vk.add(4).cast());
            a1 = f32x4_relaxed_madd(p0, v1, a1);
            b1 = f32x4_relaxed_madd(p1, v1, b1);
            let v2 = v128_load(vk.add(8).cast());
            a2 = f32x4_relaxed_madd(p0, v2, a2);
            b2 = f32x4_relaxed_madd(p1, v2, b2);
            let v3 = v128_load(vk.add(12).cast());
            a3 = f32x4_relaxed_madd(p0, v3, a3);
            b3 = f32x4_relaxed_madd(p1, v3, b3);
        }
        let inv0 = f32x4_splat(inv0_s);
        let inv1 = f32x4_splat(inv1_s);
        v128_store(dst0.add(off).cast(), f32x4_mul(a0, inv0));
        v128_store(dst0.add(off + 4).cast(), f32x4_mul(a1, inv0));
        v128_store(dst0.add(off + 8).cast(), f32x4_mul(a2, inv0));
        v128_store(dst0.add(off + 12).cast(), f32x4_mul(a3, inv0));
        v128_store(dst1.add(off).cast(), f32x4_mul(b0, inv1));
        v128_store(dst1.add(off + 4).cast(), f32x4_mul(b1, inv1));
        v128_store(dst1.add(off + 8).cast(), f32x4_mul(b2, inv1));
        v128_store(dst1.add(off + 12).cast(), f32x4_mul(b3, inv1));
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn accum_v_1q_32(
    ep: *const f32,
    vp: *const u32,
    nnz: usize,
    off: usize,
    inv_s: f32,
    dst: *mut f32,
) {
    use core::arch::wasm32::*;
    let zero = f32x4_splat(0.0);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut a2 = zero;
    let mut a3 = zero;
    let mut a4 = zero;
    let mut a5 = zero;
    let mut a6 = zero;
    let mut a7 = zero;
    unsafe {
        let mut i = 0;
        while i + 2 <= nnz {
            let p0 = f32x4_splat(*ep.add(i));
            let p1 = f32x4_splat(*ep.add(i + 1));
            let vk0 = ((*vp.add(i) as usize) as *const f32).add(off);
            let vk1 = ((*vp.add(i + 1) as usize) as *const f32).add(off);
            a7 = f32x4_relaxed_madd(p0, v128_load(vk0.add(28).cast()), a7);
            a7 = f32x4_relaxed_madd(p1, v128_load(vk1.add(28).cast()), a7);
            a6 = f32x4_relaxed_madd(p0, v128_load(vk0.add(24).cast()), a6);
            a6 = f32x4_relaxed_madd(p1, v128_load(vk1.add(24).cast()), a6);
            a5 = f32x4_relaxed_madd(p0, v128_load(vk0.add(20).cast()), a5);
            a5 = f32x4_relaxed_madd(p1, v128_load(vk1.add(20).cast()), a5);
            a4 = f32x4_relaxed_madd(p0, v128_load(vk0.add(16).cast()), a4);
            a4 = f32x4_relaxed_madd(p1, v128_load(vk1.add(16).cast()), a4);
            a3 = f32x4_relaxed_madd(p0, v128_load(vk0.add(12).cast()), a3);
            a3 = f32x4_relaxed_madd(p1, v128_load(vk1.add(12).cast()), a3);
            a2 = f32x4_relaxed_madd(p0, v128_load(vk0.add(8).cast()), a2);
            a2 = f32x4_relaxed_madd(p1, v128_load(vk1.add(8).cast()), a2);
            a1 = f32x4_relaxed_madd(p0, v128_load(vk0.add(4).cast()), a1);
            a1 = f32x4_relaxed_madd(p1, v128_load(vk1.add(4).cast()), a1);
            a0 = f32x4_relaxed_madd(p0, v128_load(vk0.cast()), a0);
            a0 = f32x4_relaxed_madd(p1, v128_load(vk1.cast()), a0);
            i += 2;
        }
        if i < nnz {
            let p0 = f32x4_splat(*ep.add(i));
            let vk0 = ((*vp.add(i) as usize) as *const f32).add(off);
            a7 = f32x4_relaxed_madd(p0, v128_load(vk0.add(28).cast()), a7);
            a6 = f32x4_relaxed_madd(p0, v128_load(vk0.add(24).cast()), a6);
            a5 = f32x4_relaxed_madd(p0, v128_load(vk0.add(20).cast()), a5);
            a4 = f32x4_relaxed_madd(p0, v128_load(vk0.add(16).cast()), a4);
            a3 = f32x4_relaxed_madd(p0, v128_load(vk0.add(12).cast()), a3);
            a2 = f32x4_relaxed_madd(p0, v128_load(vk0.add(8).cast()), a2);
            a1 = f32x4_relaxed_madd(p0, v128_load(vk0.add(4).cast()), a1);
            a0 = f32x4_relaxed_madd(p0, v128_load(vk0.cast()), a0);
        }
        let inv = f32x4_splat(inv_s);
        v128_store(dst.add(off).cast(), f32x4_mul(a0, inv));
        v128_store(dst.add(off + 4).cast(), f32x4_mul(a1, inv));
        v128_store(dst.add(off + 8).cast(), f32x4_mul(a2, inv));
        v128_store(dst.add(off + 12).cast(), f32x4_mul(a3, inv));
        v128_store(dst.add(off + 16).cast(), f32x4_mul(a4, inv));
        v128_store(dst.add(off + 20).cast(), f32x4_mul(a5, inv));
        v128_store(dst.add(off + 24).cast(), f32x4_mul(a6, inv));
        v128_store(dst.add(off + 28).cast(), f32x4_mul(a7, inv));
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn softmax_and_accum_v_2q<const D_HEAD: usize>(
    scores0: &[f32],
    max_s0: f32,
    scores1: &[f32],
    max_s1: f32,
    n_active: usize,
    v_base: *const f32,
    dst0: *mut f32,
    dst1: *mut f32,
    nz_e0_buf: &mut [f32],
    nz_e1_buf: &mut [f32],
    nz_vp_buf: &mut [u32],
) {
    use core::arch::wasm32::*;
    const { assert!(D_HEAD == 32 || D_HEAD == 64) };
    assert!(
        n_active <= MAX_ROWS
            && scores0.len() >= n_active
            && scores1.len() >= n_active
            && nz_e0_buf.len() >= n_active
            && nz_e1_buf.len() >= n_active
            && nz_vp_buf.len() >= n_active
    );
    let v_base_u32 = v_base as usize as u32;
    let vmax0 = f32x4_splat(max_s0);
    let vmax1 = f32x4_splat(max_s1);
    let zero = f32x4_splat(0.0);
    let mut sum_v0 = zero;
    let mut sum_v1 = zero;
    let mut nnz4 = 0usize;
    let n4 = n_active & !3;
    let shift: u32 = if D_HEAD == 32 { 7 } else { 8 };
    unsafe {
        let sp0 = scores0.as_ptr();
        let sp1 = scores1.as_ptr();
        let ep0 = nz_e0_buf.as_mut_ptr();
        let ep1 = nz_e1_buf.as_mut_ptr();
        let vp = nz_vp_buf.as_mut_ptr();
        for k in (0..n4).step_by(4) {
            let e0 = fast_exp_neg_x4(f32x4_sub(v128_load(sp0.add(k).cast()), vmax0));
            let e1 = fast_exp_neg_x4(f32x4_sub(v128_load(sp1.add(k).cast()), vmax1));
            sum_v0 = f32x4_add(sum_v0, e0);
            sum_v1 = f32x4_add(sum_v1, e1);
            let m = i32x4_bitmask(f32x4_gt(f32x4_pmax(e0, e1), zero)) as u32;
            if m != 0 {
                v128_store(ep0.add(nnz4 * 4).cast(), e0);
                v128_store(ep1.add(nnz4 * 4).cast(), e1);
                *vp.add(nnz4) = v_base_u32.wrapping_add((k as u32) << shift);
                nnz4 += 1;
            }
        }
    }
    let mut sum0 = (f32x4_extract_lane::<0>(sum_v0) + f32x4_extract_lane::<1>(sum_v0))
        + (f32x4_extract_lane::<2>(sum_v0) + f32x4_extract_lane::<3>(sum_v0));
    let mut sum1 = (f32x4_extract_lane::<0>(sum_v1) + f32x4_extract_lane::<1>(sum_v1))
        + (f32x4_extract_lane::<2>(sum_v1) + f32x4_extract_lane::<3>(sum_v1));
    let mut nnz_tail = 0usize;
    unsafe {
        let sp0 = scores0.as_ptr();
        let sp1 = scores1.as_ptr();
        let ep0 = nz_e0_buf.as_mut_ptr();
        let ep1 = nz_e1_buf.as_mut_ptr();
        let vp = nz_vp_buf.as_mut_ptr();
        for k in n4..n_active {
            let e0 = f32x4_extract_lane::<0>(fast_exp_neg_x4(f32x4_splat(*sp0.add(k) - max_s0)));
            let e1 = f32x4_extract_lane::<0>(fast_exp_neg_x4(f32x4_splat(*sp1.add(k) - max_s1)));
            sum0 += e0;
            sum1 += e1;
            if e0 > 0.0 || e1 > 0.0 {
                *ep0.add(nnz4 * 4 + nnz_tail) = e0;
                *ep1.add(nnz4 * 4 + nnz_tail) = e1;
                *vp.add(nnz4 + nnz_tail) = v_base_u32.wrapping_add((k as u32) << shift);
                nnz_tail += 1;
            }
        }
    }
    if (nnz4 == 0 && nnz_tail == 0) || (sum0 <= 0.0 && sum1 <= 0.0) {
        unsafe {
            for i in (0..D_HEAD).step_by(4) {
                v128_store(dst0.add(i).cast(), zero);
                v128_store(dst1.add(i).cast(), zero);
            }
        }
        return;
    }
    let inv0_s = if sum0 > 0.0 { sum0.recip() } else { 0.0 };
    let inv1_s = if sum1 > 0.0 { sum1.recip() } else { 0.0 };
    unsafe {
        let ep0 = nz_e0_buf.as_ptr();
        let ep1 = nz_e1_buf.as_ptr();
        let vp = nz_vp_buf.as_ptr();
        for qtr in 0..(D_HEAD / 16) {
            accum_v_2q_16::<D_HEAD>(
                ep0,
                ep1,
                vp,
                nnz4,
                nnz_tail,
                qtr * 16,
                inv0_s,
                inv1_s,
                dst0,
                dst1,
            );
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn softmax_and_accum_v<const D_HEAD: usize>(
    scores: &[f32],
    max_s: f32,
    n_active: usize,
    v_base: *const f32,
    dst: *mut f32,
    nz_e_buf: &mut [f32],
    nz_vp_buf: &mut [u32],
) {
    use core::arch::wasm32::*;
    const { assert!(D_HEAD == 32 || D_HEAD == 64) };
    assert!(
        n_active <= MAX_ROWS
            && scores.len() >= n_active
            && nz_e_buf.len() >= n_active
            && nz_vp_buf.len() >= n_active
    );
    let v_base_u32 = v_base as usize as u32;
    let vmax = f32x4_splat(max_s);
    let zero = f32x4_splat(0.0);
    let mut sum_v = zero;
    let mut nnz = 0usize;
    let n4 = n_active & !3;
    let shift: u32 = if D_HEAD == 32 { 7 } else { 8 };
    let row_bytes: u32 = (D_HEAD * 4) as u32;
    unsafe {
        let sp = scores.as_ptr();
        let ep = nz_e_buf.as_mut_ptr();
        let vp = nz_vp_buf.as_mut_ptr();
        let offs = if D_HEAD == 32 {
            u32x4(0, 128, 256, 384)
        } else {
            u32x4(0, 256, 512, 768)
        };
        for k in (0..n4).step_by(4) {
            let e = fast_exp_neg_x4(f32x4_sub(v128_load(sp.add(k).cast()), vmax));
            sum_v = f32x4_add(sum_v, e);
            let m = i32x4_bitmask(f32x4_gt(e, zero)) as u32;
            let base_va = v_base_u32.wrapping_add((k as u32) << shift);
            if m == 15 {
                let va = i32x4_add(u32x4_splat(base_va), offs);
                v128_store(ep.add(nnz).cast(), e);
                v128_store(vp.add(nnz).cast(), va);
                nnz += 4;
            } else if m != 0 {
                if (m & 1) != 0 {
                    *ep.add(nnz) = f32x4_extract_lane::<0>(e);
                    *vp.add(nnz) = base_va;
                    nnz += 1;
                }
                if (m & 2) != 0 {
                    *ep.add(nnz) = f32x4_extract_lane::<1>(e);
                    *vp.add(nnz) = base_va.wrapping_add(row_bytes);
                    nnz += 1;
                }
                if (m & 4) != 0 {
                    *ep.add(nnz) = f32x4_extract_lane::<2>(e);
                    *vp.add(nnz) = base_va.wrapping_add(row_bytes * 2);
                    nnz += 1;
                }
                if (m & 8) != 0 {
                    *ep.add(nnz) = f32x4_extract_lane::<3>(e);
                    *vp.add(nnz) = base_va.wrapping_add(row_bytes * 3);
                    nnz += 1;
                }
            }
        }
    }
    let mut sum = (f32x4_extract_lane::<0>(sum_v) + f32x4_extract_lane::<1>(sum_v))
        + (f32x4_extract_lane::<2>(sum_v) + f32x4_extract_lane::<3>(sum_v));
    unsafe {
        let sp = scores.as_ptr();
        let ep = nz_e_buf.as_mut_ptr();
        let vp = nz_vp_buf.as_mut_ptr();
        for k in n4..n_active {
            let e = f32x4_extract_lane::<0>(fast_exp_neg_x4(f32x4_splat(*sp.add(k) - max_s)));
            sum += e;
            if e > 0.0 {
                *ep.add(nnz) = e;
                *vp.add(nnz) = v_base_u32.wrapping_add((k as u32) << shift);
                nnz += 1;
            }
        }
    }
    if nnz == 0 || sum <= 0.0 {
        unsafe {
            for i in (0..D_HEAD).step_by(4) {
                v128_store(dst.add(i).cast(), zero);
            }
        }
        return;
    }
    let inv_s = sum.recip();
    unsafe {
        let ep = nz_e_buf.as_ptr();
        let vp = nz_vp_buf.as_ptr();
        for half in 0..(D_HEAD / 32) {
            accum_v_1q_32(ep, vp, nnz, half * 32, inv_s, dst);
        }
    }
}

/// Multi-head SDPA from head-major `q_heads [H, q_len, D_HEAD]`, `k_heads, v_heads [H, kv_len, D_HEAD]`
/// directly into token-major `attn_out [q_len, DIM]`. Scale (1/sqrt(d_head) + LogScale) is pre-folded into `Q`.
#[inline(never)]
pub fn sdpa_heads_hm_to_tm<const DIM: usize, const NUM_HEADS: usize, const D_HEAD: usize>(
    q_heads: &[f32],
    k_heads: &[f32],
    v_heads: &[f32],
    q_len: usize,
    kv_len: usize,
    scores: &mut [f32],
    attn_out: &mut [f32],
    max_rows_stride: usize,
) {
    const { assert!(DIM == NUM_HEADS * D_HEAD && (D_HEAD == 32 || D_HEAD == 64)) };
    assert!(
        kv_len <= MAX_ROWS
            && kv_len <= max_rows_stride
            && scores.len() >= 7 * max_rows_stride
            && q_heads.len() >= NUM_HEADS * q_len * D_HEAD
            && k_heads.len() >= NUM_HEADS * kv_len * D_HEAD
            && v_heads.len() >= NUM_HEADS * kv_len * D_HEAD
            && attn_out.len() >= q_len * DIM
    );
    if q_len == 0 {
        return;
    }
    if kv_len == 0 {
        attn_out[..q_len * DIM].fill(0.0);
        return;
    }
    let q_head_stride = q_len * D_HEAD;
    let kv_head_stride = kv_len * D_HEAD;

    #[cfg(target_arch = "wasm32")]
    {
        let sp = scores.as_mut_ptr();
        for h in 0..NUM_HEADS {
            let q_head = unsafe { q_heads.as_ptr().add(h * q_head_stride) };
            let k_base = unsafe { k_heads.as_ptr().add(h * kv_head_stride) };
            let v_base = unsafe { v_heads.as_ptr().add(h * kv_head_stride) };
            let out_h = unsafe { attn_out.as_mut_ptr().add(h * D_HEAD) };
            let mut qi = 0;
            while qi + 4 <= q_len && max_rows_stride >= 2 {
                unsafe {
                    let (s_part, scratch_part) = scores.split_at_mut(4 * max_rows_stride);
                    let (s01, s23) = s_part.split_at_mut(2 * max_rows_stride);
                    let (s0, s1) = s01.split_at_mut(max_rows_stride);
                    let (s2, s3) = s23.split_at_mut(max_rows_stride);
                    let (m0, m1, m2, m3) = if D_HEAD == 32 {
                        let q0 = q_head.add(qi * 32);
                        (
                            qk_1q_4k_32(q0, k_base, kv_len, s0.as_mut_ptr()),
                            qk_1q_4k_32(q0.add(32), k_base, kv_len, s1.as_mut_ptr()),
                            qk_1q_4k_32(q0.add(64), k_base, kv_len, s2.as_mut_ptr()),
                            qk_1q_4k_32(q0.add(96), k_base, kv_len, s3.as_mut_ptr()),
                        )
                    } else {
                        let q0 = q_head.add(qi * D_HEAD);
                        let q1 = q0.add(D_HEAD);
                        let q2 = q0.add(2 * D_HEAD);
                        let q3 = q0.add(3 * D_HEAD);
                        let m_out = scratch_part.as_mut_ptr();
                        qk_4q_hm::<D_HEAD>(q0, q1, q2, q3, k_base, kv_len, sp, max_rows_stride, m_out);
                        (*m_out, *m_out.add(1), *m_out.add(2), *m_out.add(3))
                    };
                    let nz_vp_buf = core::slice::from_raw_parts_mut(
                        scratch_part.as_mut_ptr() as *mut u32,
                        max_rows_stride,
                    );
                    softmax_and_accum_v_4q::<D_HEAD>(
                        &mut s0[..kv_len],
                        m0,
                        &mut s1[..kv_len],
                        m1,
                        &mut s2[..kv_len],
                        m2,
                        &mut s3[..kv_len],
                        m3,
                        kv_len,
                        v_base,
                        out_h.add(qi * DIM),
                        out_h.add((qi + 1) * DIM),
                        out_h.add((qi + 2) * DIM),
                        out_h.add((qi + 3) * DIM),
                        nz_vp_buf,
                    );
                }
                qi += 4;
            }
            if D_HEAD == 32 && qi < q_len {
                let (s_part, scratch_part) = scores.split_at_mut(4 * max_rows_stride);
                let (nz_e0_buf, rest1) = scratch_part.split_at_mut(max_rows_stride);
                let (nz_e1_buf, nz_vp_f32) = rest1.split_at_mut(max_rows_stride);
                let nz_vp_buf = unsafe {
                    core::slice::from_raw_parts_mut(
                        nz_vp_f32.as_mut_ptr() as *mut u32,
                        max_rows_stride,
                    )
                };
                let (s01, _) = s_part.split_at_mut(2 * max_rows_stride);
                let (s0, s1) = s01.split_at_mut(max_rows_stride);
                while qi + 2 <= q_len {
                    unsafe {
                        let m0 = qk_1q_4k_32(q_head.add(qi * 32), k_base, kv_len, s0.as_mut_ptr());
                        let m1 =
                            qk_1q_4k_32(q_head.add((qi + 1) * 32), k_base, kv_len, s1.as_mut_ptr());
                        softmax_and_accum_v_2q::<D_HEAD>(
                            &s0[..kv_len],
                            m0,
                            &s1[..kv_len],
                            m1,
                            kv_len,
                            v_base,
                            out_h.add(qi * DIM),
                            out_h.add((qi + 1) * DIM),
                            nz_e0_buf,
                            nz_e1_buf,
                            nz_vp_buf,
                        );
                    }
                    qi += 2;
                }
                if qi < q_len {
                    unsafe {
                        let m0 = qk_1q_4k_32(q_head.add(qi * 32), k_base, kv_len, s0.as_mut_ptr());
                        softmax_and_accum_v::<D_HEAD>(
                            &s0[..kv_len],
                            m0,
                            kv_len,
                            v_base,
                            out_h.add(qi * DIM),
                            nz_e0_buf,
                            nz_vp_buf,
                        );
                    }
                }
                continue;
            }
            while qi < q_len {
                unsafe {
                    let qp = q_head.add(qi * D_HEAD);
                    let mut max_s = f32::NEG_INFINITY;
                    for k in 0..kv_len {
                        let sc = dot_simd::<D_HEAD>(qp, k_base.add(k * D_HEAD));
                        *sp.add(k) = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let (s_part, scratch_part) = scores.split_at_mut(4 * max_rows_stride);
                    let (nz_e_buf, rest1) = scratch_part.split_at_mut(max_rows_stride);
                    let (_, nz_vp_f32) = rest1.split_at_mut(max_rows_stride);
                    let nz_vp_buf = core::slice::from_raw_parts_mut(
                        nz_vp_f32.as_mut_ptr() as *mut u32,
                        max_rows_stride,
                    );
                    softmax_and_accum_v::<D_HEAD>(
                        &s_part[..kv_len],
                        max_s,
                        kv_len,
                        v_base,
                        out_h.add(qi * DIM),
                        nz_e_buf,
                        nz_vp_buf,
                    );
                }
                qi += 1;
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        for h in 0..NUM_HEADS {
            let q_head = &q_heads[h * q_head_stride..(h + 1) * q_head_stride];
            let k_head = &k_heads[h * kv_head_stride..(h + 1) * kv_head_stride];
            let v_head = &v_heads[h * kv_head_stride..(h + 1) * kv_head_stride];
            for qi in 0..q_len {
                let q_vec = &q_head[qi * D_HEAD..(qi + 1) * D_HEAD];
                let mut max_s = f32::NEG_INFINITY;
                for k in 0..kv_len {
                    let k_vec = &k_head[k * D_HEAD..(k + 1) * D_HEAD];
                    let mut dot = 0.0f32;
                    for d in 0..D_HEAD {
                        dot += q_vec[d] * k_vec[d];
                    }
                    scores[k] = dot;
                    if dot > max_s {
                        max_s = dot;
                    }
                }
                let mut sum_exp = 0.0f32;
                for k in 0..kv_len {
                    let e = fast_exp_neg_scalar(scores[k] - max_s);
                    scores[k] = e;
                    sum_exp += e;
                }
                let ob = qi * DIM + h * D_HEAD;
                let out_vec = &mut attn_out[ob..ob + D_HEAD];
                out_vec.fill(0.0);
                if sum_exp > 0.0 {
                    let inv = sum_exp.recip();
                    for k in 0..kv_len {
                        let e = scores[k];
                        if e > 0.0 {
                            let p = e * inv;
                            let v_vec = &v_head[k * D_HEAD..(k + 1) * D_HEAD];
                            for d in 0..D_HEAD {
                                out_vec[d] += p * v_vec[d];
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_and_edge_cases() {
        // +0.0 and -0.0
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);

        // Subnormals: smallest 2^-24 and largest subnormal
        assert!((f16_to_f32(0x0001) - 5.9604645e-8).abs() < 1e-13);
        assert_eq!(f32_to_f16(5.9604645e-8), 0x0001);
        assert!((f16_to_f32(0x03ff) - 6.097555e-5).abs() < 1e-10);
        assert_eq!(f32_to_f16(6.097555e-5), 0x03ff);

        // Normals: min normal, 1.0, -2.0, max normal (65504.0)
        assert_eq!(f16_to_f32(0x0400), 6.1035156e-5);
        assert_eq!(f32_to_f16(6.1035156e-5), 0x0400);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);

        // Infinities and overflow
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
        assert_eq!(f32_to_f16(70000.0), 0x7c00);
        assert_eq!(f32_to_f16(-70000.0), 0xfc00);

        // NaN preservation
        assert!(f16_to_f32(0x7e00).is_nan());
        assert!(f16_to_f32(0xfe01).is_nan());
        let h_nan = f32_to_f16(f32::NAN);
        assert!(f16_to_f32(h_nan).is_nan());
        assert_ne!(h_nan & 0x7fff, 0x7c00);

        // Subnormal-to-normal rounding boundary
        let min_norm_half_down = f16_to_f32(0x03ff) + 0.5 * f16_to_f32(0x0001);
        assert_eq!(f32_to_f16(min_norm_half_down), 0x0400);

        // Underflow to signed zero
        assert_eq!(f32_to_f16(1e-10), 0x0000);
        assert_eq!(f32_to_f16(-1e-10), 0x8000);

        // Exhaustive roundtrip for all finite and infinite binary16 values
        for h in (0u16..=0x7c00).chain(0x8000u16..=0xfc00) {
            let f = f16_to_f32(h);
            let h2 = f32_to_f16(f);
            assert_eq!(h2, h, "roundtrip mismatch for 0x{h:04x} (f={f})");
        }

        // Slice conversion helper roundtrip (128 elements)
        let mut src_f32 = [0.0f32; 128];
        for i in 0..124 {
            src_f32[i] = ((i as f32) - 62.0) * 0.25;
        }
        src_f32[124] = -0.0;
        src_f32[125] = 5.9604645e-8;
        src_f32[126] = f32::INFINITY;
        src_f32[127] = f32::NAN;
        let mut packed = [0u16; 128];
        let mut unpacked = [0.0f32; 128];
        f32_slice_to_f16(&src_f32, &mut packed);
        f16_slice_to_f32(&packed, &mut unpacked);
        for i in 0..127 {
            assert_eq!(unpacked[i].to_bits(), f16_to_f32(f32_to_f16(src_f32[i])).to_bits());
        }
        assert!(unpacked[127].is_nan());
    }

    #[test]
    fn gelu_exact_properties() {
        assert_eq!(gelu_exact(0.0), 0.0);
        assert!((gelu_exact(10.0) - 10.0).abs() < 1e-6);
        assert!(gelu_exact(-10.0).abs() < 1e-6);
        // Symmetry identity: GELU(x) - GELU(-x) == x * erf(x / sqrt(2))
        // and GELU(x) + GELU(-x) == x * (1 + ...)? No:
        // GELU(x) + GELU(-x) = 0.5*x*(1 + erf) - 0.5*x*(1 - erf) = x * erf(x/sqrt(2))
        // Wait: GELU(x) - GELU(-x) = 0.5*x*(1 + erf) + 0.5*x*(1 - erf) = x!
        for i in -60..=60 {
            let x = i as f32 * 0.1;
            let diff = gelu_exact(x) - gelu_exact(-x);
            assert!(
                (diff - x).abs() < 2e-6,
                "GELU(x)-GELU(-x) != x at x={x}: got {diff}"
            );
        }
        // Check known values: GELU(1) = 0.8413447, GELU(-1) = -0.15865526
        assert!((gelu_exact(1.0) - 0.84134475).abs() < 1e-6);
        assert!((gelu_exact(-1.0) + 0.15865526).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_invariants() {
        let w = [1.5f32, -0.5, 2.0, 0.25];
        let mut out = [0.0f32; 4];

        // Zero input -> zero output
        rms_norm_affine(&[0.0; 4], &w, 1e-6, &mut out);
        assert_eq!(out, [0.0; 4]);

        // Constant non-zero input -> +/- w[i] within eps
        rms_norm_affine(&[3.0; 4], &w, 1e-12, &mut out);
        for i in 0..4 {
            assert!((out[i] - w[i]).abs() < 1e-6);
        }

        // In-place without affine scales vector to unit RMS
        let mut v = [1.0f32, -2.0, 3.0, -4.0];
        rms_norm_inplace_no_affine(&mut v, 1e-6);
        let rms = (v.iter().map(|&x| x * x).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-5, "expected unit RMS, got {rms}");
    }

    #[test]
    fn linear_f16_and_q8_g64_match_f64_oracle() {
        // 4 output rows, 128 input cols (2 groups of 64)
        let rows = 4usize;
        let cols = 128usize;
        let ng = cols / 64;

        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).sin()).collect();

        // Build buffer large enough for FP16 weights + FP32 bias + Q8 scales + Q8 data
        let mut buf = vec![0u8; 4096];
        let f16_off = 0usize;
        let bias_off = 1024usize;
        let q8_scales_off = 1280usize;
        let q8_data_off = 1536usize;

        let mut w_f16_f64 = vec![0.0f64; rows * cols];
        let mut b_f64 = vec![0.0f64; rows];
        for o in 0..rows {
            let b_val = (o as f32 - 1.5) * 0.25;
            b_f64[o] = b_val as f64;
            buf[bias_off + o * 4..bias_off + (o + 1) * 4].copy_from_slice(&b_val.to_le_bytes());
            for i in 0..cols {
                let raw = ((o * 17 + i) as f32 * 0.13).cos() * 0.5;
                let h = f32_to_f16(raw);
                let idx = o * cols + i;
                buf[f16_off + idx * 2..f16_off + (idx + 1) * 2].copy_from_slice(&h.to_le_bytes());
                w_f16_f64[idx] = f16_to_f32(h) as f64;
            }
        }

        // Test linear_f16 with bias and without bias
        let mut out_nobias = vec![0.0f32; rows];
        let mut out_bias = vec![0.0f32; rows];
        linear_f16(&x, &buf, f16_off, None, rows, cols, &mut out_nobias);
        linear_f16(&x, &buf, f16_off, Some(bias_off), rows, cols, &mut out_bias);
        for o in 0..rows {
            let mut oracle = 0.0f64;
            for i in 0..cols {
                oracle += w_f16_f64[o * cols + i] * (x[i] as f64);
            }
            assert!((out_nobias[o] as f64 - oracle).abs() < 1e-5);
            assert!((out_bias[o] as f64 - (oracle + b_f64[o])).abs() < 1e-5);
        }

        // Populate Q8_G64 weights & scales
        let mut q8_oracle = vec![0.0f64; rows];
        for o in 0..rows {
            let mut acc = b_f64[o];
            for g in 0..ng {
                let s_h = f32_to_f16(0.02 * (o + g + 1) as f32);
                let s_idx = o * ng + g;
                buf[q8_scales_off + s_idx * 2..q8_scales_off + (s_idx + 1) * 2]
                    .copy_from_slice(&s_h.to_le_bytes());
                let scale = f16_to_f32(s_h) as f64;
                let mut gsum = 0.0f64;
                for k in 0..64 {
                    let q = (((o * 31 + g * 19 + k * 7) % 201) as i32 - 100) as i8;
                    let idx = o * cols + g * 64 + k;
                    buf[q8_data_off + idx] = q as u8;
                    gsum += (q as f64) * (x[g * 64 + k] as f64);
                }
                acc += gsum * scale;
            }
            q8_oracle[o] = acc;
        }

        let w_ref = Q8Ref {
            scales_off: q8_scales_off,
            data_off: q8_data_off,
            rows,
            cols,
        };
        let mut out_q8 = vec![0.0f32; rows];
        linear_q8_g64(&x, &buf, w_ref, bias_off, &mut out_q8, false);
        for o in 0..rows {
            let tol = 1e-5 * q8_oracle[o].abs().max(1.0);
            assert!(
                (out_q8[o] as f64 - q8_oracle[o]).abs() < tol,
                "q8 mismatch row {o}: got {}, oracle {}",
                out_q8[o],
                q8_oracle[o]
            );
        }

        // add_to_out = true
        linear_q8_g64(&x, &buf, w_ref, bias_off, &mut out_q8, true);
        for o in 0..rows {
            let tol = 2e-5 * q8_oracle[o].abs().max(1.0);
            assert!(
                (out_q8[o] as f64 - 2.0 * q8_oracle[o]).abs() < tol,
                "q8 add_to_out mismatch row {o}: got {}, oracle {}",
                out_q8[o],
                2.0 * q8_oracle[o]
            );
        }

        // linear_q8_g64_slice_f32 on rows 1..3
        let mut out_slice = vec![0.0f32; 2];
        linear_q8_g64_slice_f32(&x, &buf, w_ref, bias_off, 1, 2, &mut out_slice);
        assert!((out_slice[0] as f64 - q8_oracle[1]).abs() < 1e-5 * q8_oracle[1].abs().max(1.0));
        assert!((out_slice[1] as f64 - q8_oracle[2]).abs() < 1e-5 * q8_oracle[2].abs().max(1.0));
    }

    #[test]
    fn rope_precomputed_matches_analytic_and_preserves_norm() {
        let max_pos = 68usize;
        let half = 16usize;
        let num_heads = 4usize;
        let mut cos_tbl = vec![0.0f32; max_pos * half];
        let mut sin_tbl = vec![0.0f32; max_pos * half];
        for k in 0..half {
            let inv_freq = 1.0f32 / (100_000.0f32).powf((2 * k) as f32 / 32.0);
            for pos in 0..max_pos {
                let (s, c) = ((pos as f32) * inv_freq).sin_cos();
                cos_tbl[pos * half + k] = c;
                sin_tbl[pos * half + k] = s;
            }
        }

        let base_vec: Vec<f32> = (0..num_heads * 32)
            .map(|i| ((i as f32) * 0.31).sin() * 2.0)
            .collect();
        let orig_norm2: f32 = base_vec.iter().map(|&v| v * v).sum();

        for pos in 0..max_pos {
            let mut v_ref = base_vec.clone();
            let mut v_pre = base_vec.clone();
            apply_rope_split_half_32(&mut v_ref, pos, num_heads);
            apply_rope_split_half_32_precomp(
                &mut v_pre,
                &cos_tbl[pos * half..(pos + 1) * half],
                &sin_tbl[pos * half..(pos + 1) * half],
                num_heads,
            );
            if pos == 0 {
                for i in 0..base_vec.len() {
                    assert!((v_pre[i] - base_vec[i]).abs() < 1e-6);
                }
            }
            for i in 0..base_vec.len() {
                assert!(
                    (v_pre[i] - v_ref[i]).abs() < 1e-6,
                    "RoPE mismatch at pos={pos}, idx={i}"
                );
            }
            let rot_norm2: f32 = v_pre.iter().map(|&v| v * v).sum();
            assert!((rot_norm2 - orig_norm2).abs() < 1e-3);
        }
    }

    #[test]
    fn q8_blk4_repack_and_sum_w_invariants() {
        let rows = 12usize;
        let cols = 128usize;
        let ng = cols / 64;
        let nb = rows / 4;
        let scales_bytes = rows * ng * 2;
        let data_bytes = rows * cols;
        let total_bytes = scales_bytes + data_bytes;

        let mut src = vec![0u8; total_bytes];
        let mut orig_scales = vec![0u16; rows * ng];
        let mut orig_weights = vec![0i8; rows * cols];
        for r in 0..rows {
            for g in 0..ng {
                let s = f32_to_f16(0.015 * ((r + 1) as f32) + 0.003 * (g as f32));
                orig_scales[r * ng + g] = s;
                let off = (r * ng + g) * 2;
                src[off..off + 2].copy_from_slice(&s.to_le_bytes());
                for k in 0..64 {
                    let q = (((r * 37 + g * 53 + k * 11) % 255) as i32 - 127) as i8;
                    orig_weights[r * cols + g * 64 + k] = q;
                    src[scales_bytes + r * cols + g * 64 + k] = q as u8;
                }
            }
        }

        let mut dst = vec![0u8; total_bytes];
        let mut sum_w = vec![0i16; nb * ng * 4];
        repack_q8_slice_to_blk4(&src, &mut dst, &mut sum_w, rows, cols);

        assert_eq!(crate::layout::q8_blk4_bytes(rows, cols), total_bytes);
        assert_eq!(crate::layout::sw_len(rows, cols), nb * ng * 4);

        let blk_bytes = ng * 264;
        for rb in 0..nb {
            let r_base = rb * 4;
            let blk = &dst[rb * blk_bytes..(rb + 1) * blk_bytes];
            for g in 0..ng {
                for rs in 0..4 {
                    let s_got = u16::from_le_bytes([blk[g * 8 + rs * 2], blk[g * 8 + rs * 2 + 1]]);
                    assert_eq!(s_got, orig_scales[(r_base + rs) * ng + g]);
                    let mut expected_sum = 0i32;
                    for k in 0..64 {
                        let w_got = blk[ng * 8 + g * 256 + rs * 64 + k] as i8;
                        let w_exp = orig_weights[(r_base + rs) * cols + g * 64 + k];
                        assert_eq!(w_got, w_exp);
                        expected_sum += w_exp as i32;
                    }
                    assert_eq!(sum_w[rb * ng * 4 + g * 4 + rs] as i32, expected_sum);
                }
            }
        }
    }

    #[test]
    fn quant64_2u7_and_q8_blk4_match_f64_oracle() {
        let out_dim = 16usize;
        let in_dim = 128usize;
        let ng = in_dim / 64;
        let blk4_bytes = crate::layout::q8_blk4_bytes(out_dim, in_dim);

        let mut buf = vec![0u8; blk4_bytes + out_dim * 4];
        let mat_off = 0usize;
        let b_off = blk4_bytes;

        let mut w_f64 = vec![0.0f64; out_dim * in_dim];
        let mut b_f64 = vec![0.0f64; out_dim];
        for r in 0..out_dim {
            let bv = ((r as f32) - 7.5) * 0.125;
            b_f64[r] = bv as f64;
            buf[b_off + r * 4..b_off + (r + 1) * 4].copy_from_slice(&bv.to_le_bytes());
            for g in 0..ng {
                let s_h = f32_to_f16(0.01 * ((r % 5 + g + 1) as f32));
                let s_off = (r * ng + g) * 2;
                buf[s_off..s_off + 2].copy_from_slice(&s_h.to_le_bytes());
                let sc = f16_to_f32(s_h) as f64;
                for k in 0..64 {
                    let q = (((r * 41 + g * 23 + k * 13) % 255) as i32 - 127) as i8;
                    buf[out_dim * ng * 2 + r * in_dim + g * 64 + k] = q as u8;
                    w_f64[r * in_dim + g * 64 + k] = (q as f64) * sc;
                }
            }
        }

        let mut sum_w = vec![0i16; crate::layout::sw_len(out_dim, in_dim)];
        let mut stg = vec![0u8; blk4_bytes];
        repack_q8_in_place(
            &mut buf,
            Q8Ref {
                scales_off: 0,
                data_off: out_dim * ng * 2,
                rows: out_dim,
                cols: in_dim,
            },
            &mut sum_w,
            0,
            &mut stg,
        );

        let mut w_scales = vec![0.0f32; sum_w.len()];
        extract_blk4_scales_f32(
            &buf,
            Q8Ref {
                scales_off: mat_off,
                data_off: out_dim * ng * 2,
                rows: out_dim,
                cols: in_dim,
            },
            &mut w_scales,
        );

        let mut qt = QuantTile::new();
        for &n in &[1usize, 2, 3, 4, 5, 8, 17, 64, 65] {
            let mut x = vec![0.0f32; n * in_dim];
            for t in 0..n {
                if t == 1 {
                    // Explicit zero row (`max_abs = 0`)
                    continue;
                }
                for j in 0..in_dim {
                    let mut val = ((t * 19 + j) as f32 * 0.21).sin() * 2.5;
                    if j == 7 && t == 0 {
                        val *= 12.0; // outlier
                    }
                    x[t * in_dim + j] = val;
                }
            }

            let mut out_u7 = vec![0.0f32; n * out_dim];
            let mut out_i16 = vec![0.0f32; n * out_dim];
            let mut t0 = 0;
            while t0 < n {
                let chunk = (n - t0).min(TILE);
                qt.prepare_u7(in_dim, &x[t0 * in_dim..(t0 + chunk) * in_dim], chunk);
                q8_blk4_mat::<128>(
                    &buf,
                    mat_off,
                    b_off,
                    &sum_w,
                    &w_scales,
                    0,
                    out_dim,
                    &qt,
                    chunk,
                    &mut out_u7[t0 * out_dim..(t0 + chunk) * out_dim],
                    false,
                );
                qt.prepare_i16(in_dim, &x[t0 * in_dim..(t0 + chunk) * in_dim], chunk);
                q8_blk4_mat_i16::<128>(
                    &buf,
                    mat_off,
                    b_off,
                    out_dim,
                    &qt,
                    chunk,
                    &mut out_i16[t0 * out_dim..(t0 + chunk) * out_dim],
                    false,
                );
                t0 += chunk;
            }

            for t in 0..n {
                for r in 0..out_dim {
                    let mut oracle = b_f64[r];
                    for j in 0..in_dim {
                        oracle += w_f64[r * in_dim + j] * (x[t * in_dim + j] as f64);
                    }
                    let norm: f64 = (0..in_dim)
                        .map(|j| (w_f64[r * in_dim + j] * (x[t * in_dim + j] as f64)).abs())
                        .sum::<f64>()
                        .max(1.0);
                    let tol = 5e-4 * norm;
                    assert!(
                        (out_u7[t * out_dim + r] as f64 - oracle).abs() <= tol,
                        "2u7 mismatch n={n} t={t} r={r}: got={} oracle={oracle} tol={tol}",
                        out_u7[t * out_dim + r]
                    );
                    assert!(
                        (out_i16[t * out_dim + r] as f64 - oracle).abs() <= tol,
                        "i16 mismatch n={n} t={t} r={r}: got={} oracle={oracle} tol={tol}",
                        out_i16[t * out_dim + r]
                    );
                }
            }
        }

        // Test add_to_out = true + rms_norm_prepare_qt
        let norm_w: Vec<f32> = (0..in_dim).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let x_add: Vec<f32> = (0..5 * in_dim).map(|i| ((i as f32) * 0.19).cos()).collect();
        let mut y_add = vec![1.25f32; 5 * out_dim];
        let mut scratch_row = vec![0.0f32; in_dim];
        rms_norm_prepare_qt::<128>(&mut qt, &x_add, &norm_w, 1e-6, 5, &mut scratch_row);
        q8_blk4_mat::<128>(
            &buf,
            mat_off,
            b_off,
            &sum_w,
            &w_scales,
            0,
            out_dim,
            &qt,
            5,
            &mut y_add,
            true,
        );
        for t in 0..5 {
            let mut normed = vec![0.0f32; in_dim];
            rms_norm_affine(&x_add[t * in_dim..(t + 1) * in_dim], &norm_w, 1e-6, &mut normed);
            for r in 0..out_dim {
                let mut oracle = 1.25 + b_f64[r];
                for j in 0..in_dim {
                    oracle += w_f64[r * in_dim + j] * (normed[j] as f64);
                }
                let norm: f64 = (0..in_dim)
                    .map(|j| (w_f64[r * in_dim + j] * (normed[j] as f64)).abs())
                    .sum::<f64>()
                    .max(1.0);
                let tol = 5e-4 * norm;
                assert!(
                    (y_add[t * out_dim + r] as f64 - oracle).abs() <= tol,
                    "add_to_out mismatch t={t} r={r}: got={} oracle={oracle} tol={tol}",
                    y_add[t * out_dim + r]
                );
            }
        }
    }

    #[test]
    fn fp16_tile_quads_and_4out_non_div4_and_no_oob() {
        let canary = f32::from_bits(0x7f80_0001);
        for &(out_dim, in_dim) in &[(10usize, 64usize), (15usize, 32usize), (999usize, 1024usize)] {
            let mut buf = vec![0u8; out_dim * in_dim * 2 + out_dim * 4];
            let w_off = 0usize;
            let b_off = out_dim * in_dim * 2;
            let mut w_f64 = vec![0.0f64; out_dim * in_dim];
            let mut bias = vec![0.0f32; out_dim];
            for r in 0..out_dim {
                let bv = ((r % 17) as f32 - 8.0) * 0.05;
                bias[r] = bv;
                buf[b_off + r * 4..b_off + (r + 1) * 4].copy_from_slice(&bv.to_le_bytes());
                for j in 0..in_dim {
                    let h = f32_to_f16((((r * 13 + j * 7) % 97) as f32 - 48.0) * 0.01);
                    let idx = r * in_dim + j;
                    buf[idx * 2..(idx + 1) * 2].copy_from_slice(&h.to_le_bytes());
                    w_f64[idx] = f16_to_f32(h) as f64;
                }
            }

            let ng4 = (out_dim + 3) / 4;
            let mut w_4out = vec![0.0f32; ng4 * in_dim * 4];
            pack_fp16_to_fp32_4out_padded(&buf, w_off, out_dim, in_dim, &mut w_4out);

            let n_list: &[usize] = if out_dim == 999 {
                &[1, 2, 3, 5, 8]
            } else {
                &[1, 2, 3, 4, 5, 6, 7, 8, 17]
            };
            for &n in n_list {
                let x: Vec<f32> = (0..n * in_dim)
                    .map(|i| ((i as f32) * 0.07).sin() * 0.5)
                    .collect();
                let mut y_fp16 = vec![canary; n * out_dim + 16];
                let mut y_4out = vec![canary; n * out_dim + 16];

                fp16_mat_bias(
                    &buf,
                    w_off,
                    b_off,
                    in_dim,
                    out_dim,
                    &x,
                    n,
                    &mut y_fp16[..n * out_dim],
                    false,
                );
                match in_dim {
                    32 => f32_mat_bias_4out::<32>(
                        &w_4out,
                        &bias,
                        out_dim,
                        &x,
                        n,
                        &mut y_4out[..n * out_dim],
                        false,
                    ),
                    64 => f32_mat_bias_4out::<64>(
                        &w_4out,
                        &bias,
                        out_dim,
                        &x,
                        n,
                        &mut y_4out[..n * out_dim],
                        false,
                    ),
                    1024 => f32_mat_bias_4out::<1024>(
                        &w_4out,
                        &bias,
                        out_dim,
                        &x,
                        n,
                        &mut y_4out[..n * out_dim],
                        false,
                    ),
                    _ => unreachable!(),
                }

                for k in 0..16 {
                    assert_eq!(y_fp16[n * out_dim + k].to_bits(), canary.to_bits());
                    assert_eq!(y_4out[n * out_dim + k].to_bits(), canary.to_bits());
                }

                for t in 0..n {
                    for r in 0..out_dim {
                        let mut oracle = bias[r] as f64;
                        for j in 0..in_dim {
                            oracle += w_f64[r * in_dim + j] * (x[t * in_dim + j] as f64);
                        }
                        assert!(
                            (y_fp16[t * out_dim + r] as f64 - oracle).abs() < 1e-4,
                            "fp16 mismatch ({out_dim}x{in_dim}) n={n} t={t} r={r}"
                        );
                        assert!(
                            (y_4out[t * out_dim + r] as f64 - oracle).abs() < 1e-4,
                            "4out mismatch ({out_dim}x{in_dim}) n={n} t={t} r={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn f16_slice_to_f32_panics_on_len_mismatch_even_in_release() {
        let src = [0u16; 8];
        let mut dst = [0.0f32; 4];
        f16_slice_to_f32(&src, &mut dst);
    }

    #[test]
    #[should_panic]
    fn rope_precomp_panics_on_short_slice_even_in_release() {
        let mut vec = [0.0f32; 32];
        let cos_t = [1.0f32; 8];
        let sin_t = [0.0f32; 16];
        apply_rope_split_half_32_precomp(&mut vec, &cos_t, &sin_t, 1);
    }

    #[test]
    fn fast_exp_neg_matches_std_exp_and_edges() {
        assert_eq!(fast_exp_neg_scalar(0.0), 1.0);
        assert_eq!(fast_exp_neg_scalar(-87.33654), 0.0);
        assert_eq!(fast_exp_neg_scalar(-100.0), 0.0);
        assert_eq!(fast_exp_neg_scalar(f32::NEG_INFINITY), 0.0);
        assert_eq!(fast_exp_neg_scalar(f32::NAN), 0.0);
        for i in 0..=870 {
            let x = -(i as f32) * 0.1;
            let got = fast_exp_neg_scalar(x);
            let expected = x.exp();
            let rel = if expected > 0.0 {
                (got - expected).abs() / expected
            } else {
                (got - expected).abs()
            };
            assert!(
                rel < 5e-6,
                "fast_exp_neg_scalar mismatch at x={x}: got={got}, expected={expected}, rel={rel}"
            );
        }
    }

    #[test]
    fn gelu_approx_and_gelu_prepare_qt_match_oracle() {
        assert_eq!(gelu_approx(0.0), 0.0);
        assert!((gelu_approx(10.0) - 10.0).abs() < 1e-6);
        assert!(gelu_approx(-10.0).abs() < 1e-6);
        for i in -200..=200 {
            let x = (i as f32) * 0.05;
            let got = gelu_approx(x);
            let exact = gelu_exact(x);
            assert!(
                (got - exact).abs() < 1e-4,
                "gelu_approx mismatch at x={x}: got={got} exact={exact}"
            );
        }

        // Fused gelu_prepare_qt::<128> + q8_blk4_mat::<128> across odd token counts
        let in_dim = 128usize;
        let out_dim = 8usize;
        let ng = in_dim / 64;
        let blk_bytes = ng * 264;
        let mat_off = 0usize;
        let b_off = (out_dim / 4) * blk_bytes;
        let mut buf = vec![0u8; b_off + out_dim * 4];
        let mut w_f64 = vec![0.0f64; out_dim * in_dim];
        let mut b_f64 = vec![0.0f64; out_dim];
        for r in 0..out_dim {
            let bv = (r as f32 - 3.5) * 0.1;
            b_f64[r] = bv as f64;
            buf[b_off + r * 4..b_off + (r + 1) * 4].copy_from_slice(&bv.to_le_bytes());
            for g in 0..ng {
                let s = 0.01 * ((r + g + 1) as f32);
                let h = f32_to_f16(s);
                let sd = f16_to_f32(h) as f64;
                let s_off = (r * ng + g) * 2;
                buf[s_off..s_off + 2].copy_from_slice(&h.to_le_bytes());
                let d_base = out_dim * ng * 2 + r * in_dim + g * 64;
                for k in 0..64 {
                    let q = (((r * 17 + g * 11 + k * 7) % 121) as i32 - 60) as i8;
                    buf[d_base + k] = q as u8;
                    w_f64[r * in_dim + g * 64 + k] = sd * (q as f64);
                }
            }
        }
        let mut sum_w = vec![0i16; (out_dim / 4) * ng * 4];
        let mut stg = vec![0u8; b_off];
        repack_q8_in_place(
            &mut buf,
            Q8Ref {
                scales_off: mat_off,
                data_off: out_dim * ng * 2,
                rows: out_dim,
                cols: in_dim,
            },
            &mut sum_w,
            0,
            &mut stg,
        );
        let mut w_scales = vec![0.0f32; sum_w.len()];
        extract_blk4_scales_f32(
            &buf,
            Q8Ref {
                scales_off: mat_off,
                data_off: out_dim * ng * 2,
                rows: out_dim,
                cols: in_dim,
            },
            &mut w_scales,
        );

        let mut qt = QuantTile::new();
        for &n in &[1usize, 3, 5, 17, 64] {
            let x_orig: Vec<f32> = (0..n * in_dim)
                .map(|i| (((i * 11 + 5) % 83) as f32 - 41.0) * 0.08)
                .collect();
            let mut x_mut = x_orig.clone();
            let mut out = vec![0.0f32; n * out_dim];
            gelu_prepare_qt::<128>(&mut qt, &mut x_mut, n);
            for (i, &xv) in x_orig.iter().enumerate() {
                assert!(
                    (x_mut[i] - gelu_approx(xv)).abs() < 1e-6,
                    "gelu_prepare_qt did not overwrite x[{i}] in-place"
                );
            }
            q8_blk4_mat::<128>(
                &buf,
                mat_off,
                b_off,
                &sum_w,
                &w_scales,
                0,
                out_dim,
                &qt,
                n,
                &mut out,
                false,
            );
            for t in 0..n {
                for r in 0..out_dim {
                    let mut oracle = b_f64[r];
                    for j in 0..in_dim {
                        oracle += w_f64[r * in_dim + j] * (gelu_exact(x_orig[t * in_dim + j]) as f64);
                    }
                    let norm: f64 = (0..in_dim)
                        .map(|j| (w_f64[r * in_dim + j] * (gelu_exact(x_orig[t * in_dim + j]) as f64)).abs())
                        .sum::<f64>()
                        .max(1.0);
                    assert!(
                        (out[t * out_dim + r] as f64 - oracle).abs() <= 1e-3 * norm,
                        "gelu_prepare_qt matmul mismatch n={n} t={t} r={r}: got={} oracle={oracle}",
                        out[t * out_dim + r]
                    );
                }
            }
        }
    }

    #[test]
    fn tanh_approx_matches_std_and_handles_edges() {
        assert_eq!(tanh_approx(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(tanh_approx(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(tanh_approx(f32::INFINITY), 1.0);
        assert_eq!(tanh_approx(f32::NEG_INFINITY), -1.0);
        assert!(tanh_approx(f32::NAN).is_nan());
        for i in -300..=300 {
            let x = (i as f32) * 0.05;
            let got = tanh_approx(x);
            let exact = x.tanh();
            assert!(
                (got - exact).abs() < 2e-6,
                "tanh_approx mismatch at x={x}: got={got} exact={exact}"
            );
        }
        for &x in &[-0.125f32, -0.1249, -0.01, 0.01, 0.1249, 0.125] {
            assert!((tanh_approx(x) - x.tanh()).abs() < 2e-6);
        }
    }

    #[test]
    fn sincos_approx_and_cell_embed_sincos_match_std() {
        let test_vals = [
            0.0f32,
            1e-5,
            -1e-5,
            core::f32::consts::FRAC_PI_4,
            -core::f32::consts::PI,
            25.3,
            -123.45,
            8191.0,
            -8191.5,
            8500.0,
            -25000.0,
        ];
        for &x in &test_vals {
            let (s, c) = sincos_approx(x);
            let (es, ec) = ((x as f64).sin() as f32, (x as f64).cos() as f32);
            assert!(
                (s - es).abs() < 1e-5 && (c - ec).abs() < 1e-5,
                "sincos_approx mismatch at x={x}: got=({s},{c}) expected=({es},{ec})"
            );
        }

        // Test cell_embed_sincos with NaN imputation
        let x_in = [1.0f32, f32::NAN, -2.5, 4.0, 9.0, 0.25];
        let freq = [0.5f32, 1.0, 2.0, 4.0];
        let mut phi = vec![0.0f32; 3 * 8];
        cell_embed_sincos(&x_in, 2, 1, 3, 0.75, &freq, &mut phi);
        let expected_vals = [0.75f32, 4.0, 0.25];
        for r in 0..3 {
            for k in 0..4 {
                let ang = expected_vals[r] * freq[k];
                assert!((phi[r * 8 + k] - ang.sin()).abs() < 1e-5);
                assert!((phi[r * 8 + 4 + k] - ang.cos()).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn rms_norm_no_affine_and_rope_copy_hm_match_reference() {
        let mut src = [0.0f32; 32];
        for i in 0..32 {
            src[i] = ((i as f32) - 15.5) * 0.2;
        }
        let mut norm_inplace = src;
        rms_norm_inplace_no_affine(&mut norm_inplace, 1e-6);
        let scale = 1.37f32;

        let mut dst_hm = [0.0f32; 32];
        unsafe { rms_norm_no_affine_copy_hm::<32>(src.as_ptr(), dst_hm.as_mut_ptr(), scale) };
        for i in 0..32 {
            assert!((dst_hm[i] - norm_inplace[i] * scale).abs() < 1e-5);
        }

        let pos = 7usize;
        let mut cos_t = [0.0f32; 16];
        let mut sin_t = [0.0f32; 16];
        for k in 0..16 {
            let ang = (pos as f32) / (100_000.0f32).powf((2 * k) as f32 / 32.0);
            sin_t[k] = ang.sin();
            cos_t[k] = ang.cos();
        }
        let mut dst_rope = [0.0f32; 32];
        unsafe {
            rms_norm_rope_copy_hm_32(
                src.as_ptr(),
                dst_rope.as_mut_ptr(),
                cos_t.as_ptr(),
                sin_t.as_ptr(),
                scale,
            )
        };
        let mut ref_rope = dst_hm;
        apply_rope_split_half_32(&mut ref_rope, pos, 1);
        for i in 0..32 {
            assert!((dst_rope[i] - ref_rope[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn sdpa_heads_hm_to_tm_matches_f64_oracle_32_and_64() {
        fn check_case<const DIM: usize, const H: usize, const DH: usize>(
            q_len: usize,
            kv_len: usize,
            extreme_gaps: bool,
        ) {
            let mut q = vec![0.0f32; H * q_len * DH];
            let mut k = vec![0.0f32; H * kv_len * DH];
            let mut v = vec![0.0f32; H * kv_len * DH];
            for (i, x) in q.iter_mut().enumerate() {
                *x = ((i as f32) * 0.13).sin() * if extreme_gaps { 10.0 } else { 0.5 };
            }
            for h in 0..H {
                for ki in 0..kv_len {
                    for d in 0..DH {
                        let idx = (h * kv_len + ki) * DH + d;
                        let mut kv = ((idx as f32) * 0.19).cos() * 0.5;
                        if extreme_gaps && ki % 3 != 0 {
                            kv -= 25.0; // forces many exp entries to underflow to 0.0
                        }
                        k[idx] = kv;
                        v[idx] = ((idx as f32) * 0.23).sin() * 1.2;
                    }
                }
            }
            let mut scores = vec![0.0f32; 7 * MAX_ROWS];
            let mut out = vec![0.0f32; q_len * DIM];
            sdpa_heads_hm_to_tm::<DIM, H, DH>(
                &q,
                &k,
                &v,
                q_len,
                kv_len,
                &mut scores,
                &mut out,
                MAX_ROWS,
            );
            if kv_len == 0 {
                assert!(out.iter().all(|&x| x == 0.0));
                return;
            }
            for h in 0..H {
                for qi in 0..q_len {
                    let mut sc = vec![0.0f64; kv_len];
                    let mut max_s = f64::NEG_INFINITY;
                    for ki in 0..kv_len {
                        let mut dot = 0.0f64;
                        for d in 0..DH {
                            dot += (q[(h * q_len + qi) * DH + d] as f64)
                                * (k[(h * kv_len + ki) * DH + d] as f64);
                        }
                        sc[ki] = dot;
                        if dot > max_s {
                            max_s = dot;
                        }
                    }
                    let mut exps = vec![0.0f64; kv_len];
                    let mut sum = 0.0f64;
                    for ki in 0..kv_len {
                        let e = (sc[ki] - max_s).exp();
                        exps[ki] = e;
                        sum += e;
                    }
                    for d in 0..DH {
                        let mut ref_v = 0.0f64;
                        if sum > 0.0 {
                            for ki in 0..kv_len {
                                ref_v += (exps[ki] / sum) * (v[(h * kv_len + ki) * DH + d] as f64);
                            }
                        }
                        let got = out[qi * DIM + h * DH + d] as f64;
                        let tol = if extreme_gaps { 5e-4 } else { 1e-4 };
                        assert!(
                            (got - ref_v).abs() < tol,
                            "SDPA mismatch DH={DH} q={q_len} kv={kv_len} ext={extreme_gaps} h={h} qi={qi} d={d}: got={got} ref={ref_v}"
                        );
                    }
                }
            }
        }

        for &(ql, kvl) in &[(1, 0), (1, 1), (3, 5), (5, 7), (13, 19), (8, 65)] {
            check_case::<128, 4, 32>(ql, kvl, false);
            check_case::<512, 8, 64>(ql, kvl, false);
        }
        check_case::<128, 4, 32>(7, 17, true);
        check_case::<512, 8, 64>(6, 15, true);
    }
}
