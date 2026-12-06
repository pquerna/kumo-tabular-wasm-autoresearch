//! Pure-Rust implementation of Kumo-Tabular's validated `kumo_e1_min` recipe:
//!   - Numerical columns first, then categorical columns (matching `sdm.TableTensor`)
//!   - Drop constant / all-NaN columns (fit on context rows `0..r_train` only)
//!   - `Standardize(eps = 1e-6)` + `Clip(-100, 100)` + two-stage `ClipSigma(4.0, "log")` in f64
//!   - Regression target `Standardize(eps = 0.0)` in f64

pub const ERR_ALL_COLS_DROPPED: i32 = -10;
pub const ERR_INVALID_LABELS: i32 = -11;

pub struct PreprocessedTable {
    pub r_train: usize,
    pub r_query: usize,
    pub n_cols: usize,
    /// Row-major `[r_train + r_query, n_cols]` f32 (NaN preserved).
    pub x: Vec<f32>,
    /// `[n_cols]` boolean mask (`false` = numerical, `true` = categorical).
    pub cat_mask: Vec<bool>,
}

/// Preprocess raw `[r_total, n_cols_in]` f64 matrix into `PreprocessedTable`.
///
/// Categorical columns must already have context values mapped to dense sorted
/// integer codes `0.0, 1.0, ...` and unseen query categories set to `f64::NAN`.
pub fn preprocess_features(
    x_raw: &[f64],
    cat_mask_in: &[u8],
    r_train: usize,
    r_query: usize,
    n_cols_in: usize,
) -> Result<PreprocessedTable, i32> {
    let r_total = r_train + r_query;
    // Order columns: all numerical first, then all categorical (matching sdm.TableTensor)
    let mut col_order = Vec::with_capacity(n_cols_in);
    for c in 0..n_cols_in {
        if cat_mask_in[c] == 0 {
            col_order.push((c, false));
        }
    }
    for c in 0..n_cols_in {
        if cat_mask_in[c] != 0 {
            col_order.push((c, true));
        }
    }

    let mut kept_cols: Vec<(Vec<f32>, bool)> = Vec::with_capacity(n_cols_in);
    let mut col_vals = vec![0.0f64; r_total];

    for (orig_c, is_cat) in col_order {
        // Extract column and check if constant / all-NaN on context rows
        let mut first_finite: Option<f64> = None;
        let mut is_const = true;
        let mut finite_count = 0usize;
        let mut sum = 0.0f64;

        for r in 0..r_total {
            let v = x_raw[r * n_cols_in + orig_c];
            col_vals[r] = v;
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
            let v = col_vals[r];
            if v.is_finite() {
                let d = v - mean_c;
                var_sum += d * d;
            }
        }
        // Population std (matching sdm Standardize: var /= count)
        let std_c = (var_sum / (finite_count as f64)).sqrt();
        let scale_c = std_c + 1e-6;

        for r in 0..r_total {
            let v = col_vals[r];
            if v.is_finite() {
                col_vals[r] = ((v - mean_c) / scale_c).clamp(-100.0, 100.0);
            } else {
                col_vals[r] = f64::NAN;
            }
        }

        // 2. Two-stage ClipSigma(threshold = 4.0, method = "log")
        let mut s1_sum = 0.0f64;
        let mut n1 = 0usize;
        for r in 0..r_train {
            let v = col_vals[r];
            if v.is_finite() {
                s1_sum += v;
                n1 += 1;
            }
        }
        let m1 = if n1 > 0 { s1_sum / (n1 as f64) } else { 0.0 };
        let mut v1_sum = 0.0f64;
        for r in 0..r_train {
            let v = col_vals[r];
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
            let v = col_vals[r];
            if v.is_finite() && v >= lo1 && v <= hi1 {
                s2_sum += v;
                n2 += 1;
            }
        }
        let (m2, s2) = if n2 > 0 {
            let mean2 = s2_sum / (n2 as f64);
            let mut v2_sum = 0.0f64;
            for r in 0..r_train {
                let v = col_vals[r];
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

        let mut out_col = vec![0.0f32; r_total];
        for r in 0..r_total {
            let v = col_vals[r];
            if v.is_finite() {
                let pad = (1.0 + v.abs()).ln();
                let clipped = v.max(lo - pad).min(hi + pad);
                out_col[r] = clipped as f32;
            } else {
                out_col[r] = f32::NAN;
            }
        }
        kept_cols.push((out_col, is_cat));
    }

    let n_cols = kept_cols.len();
    if n_cols == 0 {
        return Err(ERR_ALL_COLS_DROPPED);
    }

    let mut x = vec![0.0f32; r_total * n_cols];
    let mut cat_mask = Vec::with_capacity(n_cols);
    for (c, (col_f32, is_cat)) in kept_cols.into_iter().enumerate() {
        cat_mask.push(is_cat);
        for r in 0..r_total {
            x[r * n_cols + c] = col_f32[r];
        }
    }

    Ok(PreprocessedTable {
        r_train,
        r_query,
        n_cols,
        x,
        cat_mask,
    })
}

/// Standardize regression targets in f64: returns `(y_norm_f32, y_mean, y_std)`.
pub fn standardize_regression_y(y_train: &[f64]) -> (Vec<f32>, f64, f64) {
    let n = y_train.len();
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
    let y_norm = y_train.iter().map(|&v| ((v - mean) / scale) as f32).collect();
    (y_norm, mean, scale)
}
