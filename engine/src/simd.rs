//! Core math & SIMD128 kernels for Kumo-Tabular-Small.
//!
//! Baseline implementation: exact Gate 0 Q8_G64 (int8 weights x f32 activations)
//! with WASM SIMD128 vectorization and portable scalar fallback for `cargo test`.

use crate::layout::Q8Ref;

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

/// RMSNorm with affine weight: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i].
#[inline]
pub fn rms_norm_affine(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

/// RMSNorm in-place without affine weight: x[i] *= rsqrt(mean(x^2) + eps).
#[inline]
pub fn rms_norm_inplace_no_affine(x: &mut [f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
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
