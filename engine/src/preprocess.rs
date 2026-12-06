//! Pure-Rust implementation of Kumo-Tabular's validated `kumo_e1_min` recipe:
//!   - Numerical columns first, then categorical columns (matching `sdm.TableTensor`)
//!   - Drop constant / all-NaN columns (fit on context rows `0..r_train` only)
//!   - `Standardize(eps = 1e-6)` + `Clip(-100, 100)` + two-stage `ClipSigma(4.0, "log")` in f64
//!   - Regression target `Standardize(eps = 0.0)` in f64

use crate::layout::{MAX_COLS, MAX_ROWS};

pub const ERR_ALL_COLS_DROPPED: i32 = -10;
pub const ERR_INVALID_LABELS: i32 = -11;

pub struct PreprocessScratch {
    pub col_order: Vec<(usize, bool)>,
    pub col_vals: Vec<f64>,
    /// Column-major staging `[n_kept, r_total]` before row-major transpose into `x`.
    pub stage_cols: Vec<f32>,
    /// Row-major `[r_train + r_query, n_cols_kept]` f32 (NaN preserved).
    pub x: Vec<f32>,
    /// `[n_cols_kept]` boolean mask (`false` = numerical, `true` = categorical).
    pub cat_mask: Vec<bool>,
}

impl PreprocessScratch {
    pub fn new() -> Self {
        Self {
            col_order: vec![(0, false); MAX_COLS],
            col_vals: vec![0.0f64; MAX_ROWS],
            stage_cols: vec![0.0f32; MAX_ROWS * MAX_COLS],
            x: vec![0.0f32; MAX_ROWS * MAX_COLS],
            cat_mask: vec![false; MAX_COLS],
        }
    }
}

/// Zero-alloc preprocessing of raw `[r_total, n_cols_in]` f64 matrix into `s.x` and `s.cat_mask`.
/// Returns `n_cols_kept >= 0` on success or negative `ERR_ALL_COLS_DROPPED`.
///
/// Categorical columns must already have context values mapped to dense sorted
/// integer codes `0.0, 1.0, ...` and unseen query categories set to `f64::NAN`.
pub fn preprocess_features_into_i32(
    x_raw: &[f64],
    cat_mask_in: &[u8],
    r_train: usize,
    r_query: usize,
    n_cols_in: usize,
    s: &mut PreprocessScratch,
) -> i32 {
    assert!(n_cols_in <= MAX_COLS);
    let r_total = r_train + r_query;
    // Order columns: all numerical first, then all categorical (matching sdm.TableTensor)
    let mut ord_len = 0usize;
    for c in 0..n_cols_in {
        if cat_mask_in[c] == 0 {
            s.col_order[ord_len] = (c, false);
            ord_len += 1;
        }
    }
    for c in 0..n_cols_in {
        if cat_mask_in[c] != 0 {
            s.col_order[ord_len] = (c, true);
            ord_len += 1;
        }
    }

    let mut n_kept = 0usize;

    for ord_idx in 0..ord_len {
        let (orig_c, is_cat) = s.col_order[ord_idx];
        // Extract column and check if constant / all-NaN on context rows
        let mut first_finite: Option<f64> = None;
        let mut is_const = true;
        let mut finite_count = 0usize;
        let mut sum = 0.0f64;

        for r in 0..r_total {
            let v = x_raw[r * n_cols_in + orig_c];
            s.col_vals[r] = v;
            if r < r_train && v.is_finite() {
                finite_count += 1;
                sum += v;
                match first_finite {
                    None => first_finite = Some(v),
                    Some(f) => {
                        if v != f {
                            is_const = false;
                        }
                    }
                }
            }
        }

        if finite_count == 0 || is_const {
            continue;
        }

        // 1. Standardize(eps = 1e-6) on context rows
        let mean_c = sum / (finite_count as f64);
        let mut var_sum = 0.0f64;
        for r in 0..r_train {
            let v = s.col_vals[r];
            if v.is_finite() {
                let d = v - mean_c;
                var_sum += d * d;
            }
        }
        // Population std (matching sdm Standardize: var /= count)
        let std_c = (var_sum / (finite_count as f64)).sqrt();
        let scale_c = std_c + 1e-6;

        for r in 0..r_total {
            let v = s.col_vals[r];
            if v.is_finite() {
                s.col_vals[r] = ((v - mean_c) / scale_c).clamp(-100.0, 100.0);
            } else {
                s.col_vals[r] = f64::NAN;
            }
        }

        // 2. Two-stage ClipSigma(threshold = 4.0, method = "log")
        let mut s1_sum = 0.0f64;
        let mut n1 = 0usize;
        for r in 0..r_train {
            let v = s.col_vals[r];
            if v.is_finite() {
                s1_sum += v;
                n1 += 1;
            }
        }
        let m1 = if n1 > 0 { s1_sum / (n1 as f64) } else { 0.0 };
        let mut v1_sum = 0.0f64;
        for r in 0..r_train {
            let v = s.col_vals[r];
            if v.is_finite() {
                let d = v - m1;
                v1_sum += d * d;
            }
        }
        let s1 = if n1 > 1 {
            (v1_sum / ((n1 - 1) as f64)).sqrt().max(1e-6)
        } else {
            1e-6
        };
        let lo1 = m1 - 4.0 * s1;
        let hi1 = m1 + 4.0 * s1;

        let mut s2_sum = 0.0f64;
        let mut n2 = 0usize;
        for r in 0..r_train {
            let v = s.col_vals[r];
            if v.is_finite() && v >= lo1 && v <= hi1 {
                s2_sum += v;
                n2 += 1;
            }
        }
        let (m2, s2) = if n2 > 0 {
            let mean2 = s2_sum / (n2 as f64);
            let mut v2_sum = 0.0f64;
            for r in 0..r_train {
                let v = s.col_vals[r];
                if v.is_finite() && v >= lo1 && v <= hi1 {
                    let d = v - mean2;
                    v2_sum += d * d;
                }
            }
            let std2 = if n2 > 1 {
                (v2_sum / ((n2 - 1) as f64)).sqrt().max(1e-6)
            } else {
                1e-6
            };
            (mean2, std2)
        } else {
            (m1, s1)
        };

        let lo = m2 - 4.0 * s2;
        let hi = m2 + 4.0 * s2;

        let col_dst = &mut s.stage_cols[n_kept * r_total..(n_kept + 1) * r_total];
        for r in 0..r_total {
            let v = s.col_vals[r];
            if v.is_finite() {
                let pad = (1.0 + v.abs()).ln();
                let clipped = v.max(lo - pad).min(hi + pad);
                col_dst[r] = clipped as f32;
            } else {
                col_dst[r] = f32::NAN;
            }
        }
        s.cat_mask[n_kept] = is_cat;
        n_kept += 1;
    }

    if n_kept == 0 {
        return ERR_ALL_COLS_DROPPED;
    }

    for c in 0..n_kept {
        let col_src = &s.stage_cols[c * r_total..(c + 1) * r_total];
        for r in 0..r_total {
            s.x[r * n_kept + c] = col_src[r];
        }
    }

    n_kept as i32
}

pub fn preprocess_features_into(
    x_raw: &[f64],
    cat_mask_in: &[u8],
    r_train: usize,
    r_query: usize,
    n_cols_in: usize,
    s: &mut PreprocessScratch,
) -> Result<usize, i32> {
    let rc = preprocess_features_into_i32(x_raw, cat_mask_in, r_train, r_query, n_cols_in, s);
    if rc < 0 {
        Err(rc)
    } else {
        Ok(rc as usize)
    }
}

/// Zero-alloc standardization of regression targets in f64: writes `out_norm` (`[y_train.len()]`)
/// and returns `(y_mean, y_std)`.
#[inline(always)]
pub fn standardize_regression_y_into(y_train: &[f64], out_norm: &mut [f32]) -> (f64, f64) {
    let n = y_train.len();
    let mut max_abs = 0.0f64;
    for &v in y_train {
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 {
        out_norm[..n].fill(0.0);
        return (0.0, 1.0);
    }
    if max_abs < 1e150 {
        let mean = y_train.iter().sum::<f64>() / (n as f64);
        let var = y_train
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / (n as f64);
        let std = var.sqrt();
        let scale = if std > 0.0 { std } else { 1.0 };
        for i in 0..n {
            out_norm[i] = ((y_train[i] - mean) / scale) as f32;
        }
        (mean, scale)
    } else {
        // Scale by max_abs before summing/squaring so mean and variance never overflow f64
        let inv_max = 1.0 / max_abs;
        let mean_scaled = y_train.iter().map(|&v| v * inv_max).sum::<f64>() / (n as f64);
        let var_scaled = y_train
            .iter()
            .map(|&v| {
                let d = v * inv_max - mean_scaled;
                d * d
            })
            .sum::<f64>()
            / (n as f64);
        let std_scaled = var_scaled.sqrt();
        let mean = mean_scaled * max_abs;
        if std_scaled > 0.0 {
            let inv_std_scaled = 1.0 / std_scaled;
            for i in 0..n {
                out_norm[i] = ((y_train[i] * inv_max - mean_scaled) * inv_std_scaled) as f32;
            }
            (mean, std_scaled * max_abs)
        } else {
            out_norm[..n].fill(0.0);
            (mean, 1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oracle_col(vals: &[f64], r_train: usize) -> Vec<f32> {
        let ctx_fin: Vec<f64> = vals[..r_train].iter().copied().filter(|v| v.is_finite()).collect();
        let mean = ctx_fin.iter().sum::<f64>() / ctx_fin.len() as f64;
        let var = ctx_fin.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / ctx_fin.len() as f64;
        let scale = var.sqrt() + 1e-6;
        let std_vals: Vec<f64> = vals
            .iter()
            .map(|&v| if v.is_finite() { ((v - mean) / scale).clamp(-100.0, 100.0) } else { f64::NAN })
            .collect();

        let s1_ctx: Vec<f64> = std_vals[..r_train].iter().copied().filter(|v| v.is_finite()).collect();
        let m1 = s1_ctx.iter().sum::<f64>() / s1_ctx.len() as f64;
        let s1 = if s1_ctx.len() > 1 {
            (s1_ctx.iter().map(|v| (v - m1) * (v - m1)).sum::<f64>() / (s1_ctx.len() - 1) as f64)
                .sqrt()
                .max(1e-6)
        } else {
            1e-6
        };
        let s2_ctx: Vec<f64> = s1_ctx
            .iter()
            .copied()
            .filter(|&v| v >= m1 - 4.0 * s1 && v <= m1 + 4.0 * s1)
            .collect();
        let (m2, s2) = if !s2_ctx.is_empty() {
            let mean2 = s2_ctx.iter().sum::<f64>() / s2_ctx.len() as f64;
            let std2 = if s2_ctx.len() > 1 {
                (s2_ctx.iter().map(|v| (v - mean2) * (v - mean2)).sum::<f64>()
                    / (s2_ctx.len() - 1) as f64)
                    .sqrt()
                    .max(1e-6)
            } else {
                1e-6
            };
            (mean2, std2)
        } else {
            (m1, s1)
        };
        let lo = m2 - 4.0 * s2;
        let hi = m2 + 4.0 * s2;
        std_vals
            .into_iter()
            .map(|v| {
                if v.is_finite() {
                    let pad = (1.0 + v.abs()).ln();
                    v.max(lo - pad).min(hi + pad) as f32
                } else {
                    f32::NAN
                }
            })
            .collect()
    }

    #[test]
    fn orders_numerical_before_categorical() {
        let mut s = PreprocessScratch::new();
        // 4 cols: [cat0, num0, cat1, num1]
        let x_raw = vec![
            0.0, 10.0, 1.0, 100.0,
            1.0, 20.0, 0.0, 200.0,
            0.0, 30.0, 1.0, 300.0,
            1.0, 40.0, 0.0, 400.0,
        ];
        let cat_mask_in = [1u8, 0u8, 1u8, 0u8];
        let n_kept = preprocess_features_into(&x_raw, &cat_mask_in, 3, 1, 4, &mut s).unwrap();
        assert_eq!(n_kept, 4);
        assert_eq!(&s.cat_mask[..4], &[false, false, true, true]);

        let exp_num0 = oracle_col(&[10.0, 20.0, 30.0, 40.0], 3);
        let exp_num1 = oracle_col(&[100.0, 200.0, 300.0, 400.0], 3);
        let exp_cat0 = oracle_col(&[0.0, 1.0, 0.0, 1.0], 3);
        let exp_cat1 = oracle_col(&[1.0, 0.0, 1.0, 0.0], 3);

        for r in 0..4 {
            assert!((s.x[r * 4 + 0] - exp_num0[r]).abs() < 1e-6);
            assert!((s.x[r * 4 + 1] - exp_num1[r]).abs() < 1e-6);
            assert!((s.x[r * 4 + 2] - exp_cat0[r]).abs() < 1e-6);
            assert!((s.x[r * 4 + 3] - exp_cat1[r]).abs() < 1e-6);
        }
    }

    #[test]
    fn drops_all_nan_and_context_constant_columns() {
        let mut s = PreprocessScratch::new();
        // Col 0: all NaN in context, finite in query -> must drop
        // Col 1: constant 5.0 in context, varies in query (9.0) -> must drop
        // Col 2: varies in context -> must keep
        let x_raw = vec![
            f64::NAN, 5.0, 1.0,
            f64::NAN, 5.0, 2.0,
            f64::NAN, 5.0, 3.0,
            7.0, 9.0, 4.0,
        ];
        let cat_mask_in = [0u8, 0u8, 0u8];
        let n_kept = preprocess_features_into(&x_raw, &cat_mask_in, 3, 1, 3, &mut s).unwrap();
        assert_eq!(n_kept, 1);
        assert_eq!(&s.cat_mask[..1], &[false]);
        let exp = oracle_col(&[1.0, 2.0, 3.0, 4.0], 3);
        for r in 0..4 {
            assert!((s.x[r] - exp[r]).abs() < 1e-6);
        }
    }

    #[test]
    fn all_columns_dropped_returns_err() {
        let mut s = PreprocessScratch::new();
        let x_raw = vec![
            f64::NAN, 1.0,
            f64::NAN, 1.0,
            2.0, 3.0,
        ];
        let res = preprocess_features_into(&x_raw, &[0, 1], 2, 1, 2, &mut s);
        assert_eq!(res, Err(ERR_ALL_COLS_DROPPED));
    }

    #[test]
    fn standardize_clamp_and_two_stage_clip_sigma() {
        let mut s = PreprocessScratch::new();
        // Context has a huge 1e8 outlier + NaN, query has -1e8 outlier + NaN
        let mut col = Vec::new();
        for i in 0..20 {
            col.push(i as f64);
        }
        col[5] = f64::NAN;
        col[19] = 1e8;
        col.push(-1e8); // query row 0
        col.push(f64::NAN); // query row 1
        col.push(10.0); // query row 2

        let n_kept = preprocess_features_into(&col, &[0u8], 20, 3, 1, &mut s).unwrap();
        assert_eq!(n_kept, 1);
        let exp = oracle_col(&col, 20);
        for r in 0..col.len() {
            if exp[r].is_nan() {
                assert!(s.x[r].is_nan(), "expected NaN at row {r}");
            } else {
                assert!(
                    (s.x[r] - exp[r]).abs() < 1e-6,
                    "mismatch at row {r}: got {}, exp {}",
                    s.x[r],
                    exp[r]
                );
            }
        }
    }

    #[test]
    fn standardize_regression_y_normal_and_zero_std() {
        let mut y_norm = [0.0f32; 4];
        let (mean, scale) = standardize_regression_y_into(&[10.0, 20.0, 30.0], &mut y_norm[..3]);
        assert!((mean - 20.0).abs() < 1e-12);
        let exp_std = (200.0f64 / 3.0).sqrt();
        assert!((scale - exp_std).abs() < 1e-12);
        let sum_norm: f32 = y_norm[..3].iter().sum();
        assert!(sum_norm.abs() < 1e-6);
        assert!((y_norm[1]).abs() < 1e-6);

        // Zero-std constant targets
        let (m0, s0) = standardize_regression_y_into(&[7.0, 7.0, 7.0, 7.0], &mut y_norm);
        assert_eq!(m0, 7.0);
        assert_eq!(s0, 1.0);
        assert_eq!(y_norm, [0.0; 4]);
    }

    #[test]
    fn standardize_regression_y_large_f64_no_overflow() {
        let mut y_norm = [0.0f32; 4];
        // |y| >= 1e155 previously overflowed d*d in f64 to +inf
        let (mean, scale) =
            standardize_regression_y_into(&[1e160, 0.0, 1e160, 0.0], &mut y_norm);
        assert!(mean.is_finite() && (mean - 0.5e160).abs() / 1e160 < 1e-12);
        assert!(scale.is_finite() && (scale - 0.5e160).abs() / 1e160 < 1e-12);
        for (i, &expected) in [1.0f32, -1.0, 1.0, -1.0].iter().enumerate() {
            assert!(y_norm[i].is_finite() && (y_norm[i] - expected).abs() < 1e-5);
        }

        // Near f64::MAX must still produce finite mean, scale, and normalized values
        let (m2, s2) =
            standardize_regression_y_into(&[1e308, -1e308, 1e308, -1e308], &mut y_norm);
        assert!(m2.is_finite() && m2.abs() < 1e295);
        assert!(s2.is_finite() && (s2 - 1e308).abs() / 1e308 < 1e-12);
        for (i, &expected) in [1.0f32, -1.0, 1.0, -1.0].iter().enumerate() {
            assert!(y_norm[i].is_finite() && (y_norm[i] - expected).abs() < 1e-5);
        }
    }
}
