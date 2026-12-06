//! WebAssembly SIMD128 entrypoint for NVIDIA Kumo-Tabular-Small.

pub mod kumo_tabular;
pub mod layout;
pub mod preprocess;
pub mod simd;

use core::cell::UnsafeCell;
use kumo_tabular::{forward_raw, Scratch};
use layout::*;
use preprocess::{preprocess_features_into_i32, PreprocessScratch};
#[cfg(all(feature = "reg", not(feature = "clf")))]
use preprocess::standardize_regression_y_into;

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}
impl<T> SyncCell<T> {
    const fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut(&self) -> &mut T {
        unsafe { &mut *self.0.get() }
    }
}

struct EngineState {
    weights: Vec<u8>,
    ready: bool,
    repacked: bool,
    x_in: Vec<f64>,
    cat_mask: Vec<u8>,
    y_in: Vec<f64>,
    out_buf: Vec<f32>,
    pre: PreprocessScratch,
    #[cfg(feature = "clf")]
    y_cls: Vec<usize>,
    #[cfg(all(feature = "reg", not(feature = "clf")))]
    y_norm: Vec<f32>,
    scratch: Scratch,
}

impl EngineState {
    fn new() -> Self {
        Self {
            weights: Vec::new(),
            ready: false,
            repacked: false,
            x_in: vec![0.0f64; MAX_ROWS * MAX_COLS],
            cat_mask: vec![0u8; MAX_COLS],
            y_in: vec![0.0f64; MAX_CTX_ROWS],
            out_buf: vec![0.0f32; MAX_QRY_ROWS * OUT_CHANNELS],
            pre: PreprocessScratch::new(),
            #[cfg(feature = "clf")]
            y_cls: vec![0usize; MAX_CTX_ROWS],
            #[cfg(all(feature = "reg", not(feature = "clf")))]
            y_norm: vec![0.0f32; MAX_CTX_ROWS],
            scratch: Scratch::new(),
        }
    }
}

static STATE: SyncCell<Option<EngineState>> = SyncCell::new(None);

#[cold]
#[inline(never)]
unsafe fn init_state_slow(slot: &'static mut Option<EngineState>) -> &'static mut EngineState {
    *slot = Some(EngineState::new());
    unsafe { slot.as_mut().unwrap_unchecked() }
}

#[inline(always)]
fn state_mut() -> &'static mut EngineState {
    unsafe {
        let slot = STATE.get_mut();
        match slot {
            Some(st) => st,
            None => init_state_slow(slot),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn artifact_bytes() -> usize {
    ARTIFACT_BYTES
}

#[unsafe(no_mangle)]
pub extern "C" fn variant_id() -> u32 {
    VARIANT_ID
}

#[unsafe(no_mangle)]
pub extern "C" fn out_channels() -> usize {
    OUT_CHANNELS
}

#[unsafe(no_mangle)]
pub extern "C" fn alloc_weights() -> *mut u8 {
    let st = state_mut();
    st.ready = false;
    st.repacked = false;
    st.scratch.invalidate_tables();
    if st.weights.len() != ARTIFACT_BYTES {
        st.weights = vec![0u8; ARTIFACT_BYTES];
    }
    st.weights.as_mut_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn finish_weights() -> i32 {
    let st = state_mut();
    if st.weights.len() != ARTIFACT_BYTES {
        return -1;
    }
    if &st.weights[0..8] != MAGIC {
        return -2;
    }
    let vid = u32::from_le_bytes([st.weights[8], st.weights[9], st.weights[10], st.weights[11]]);
    if vid != VARIANT_ID {
        return -3;
    }
    if !st.repacked {
        st.scratch.repack_and_init(&mut st.weights);
        st.repacked = true;
    }
    st.ready = true;
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn x_buf_ptr() -> *mut f64 {
    state_mut().x_in.as_mut_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn cat_mask_ptr() -> *mut u8 {
    state_mut().cat_mask.as_mut_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn y_buf_ptr() -> *mut f64 {
    state_mut().y_in.as_mut_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn out_buf_ptr() -> *const f32 {
    state_mut().out_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn peak_linear_bytes() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::memory_size(0) * 65536
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        0
    }
}

#[cfg(any(test, all(feature = "reg", not(feature = "clf"))))]
#[inline(never)]
fn sort_f32_total_cmp_heapsort(a: &mut [f32]) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    #[inline(always)]
    fn sift_down(a: &mut [f32], mut root: usize, end: usize) {
        loop {
            let child = root * 2 + 1;
            if child >= end {
                break;
            }
            let mut swap_idx = root;
            if a[swap_idx].total_cmp(&a[child]).is_lt() {
                swap_idx = child;
            }
            let right = child + 1;
            if right < end && a[swap_idx].total_cmp(&a[right]).is_lt() {
                swap_idx = right;
            }
            if swap_idx == root {
                break;
            }
            a.swap(root, swap_idx);
            root = swap_idx;
        }
    }
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down(a, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        a.swap(0, end);
        sift_down(a, 0, end);
    }
}

/// Run end-to-end preprocessing + Kumo-Tabular-Small inference.
///
/// For `clf`: `n_classes` in `2..=10`, writes `r_query * n_classes` softmax probabilities to `out_buf`.
/// For `reg`: `n_classes` is ignored (`0`), writes `r_query * 999` sorted, inverse-transformed quantiles to `out_buf`.
/// Returns `0` on success or negative error code on failure.
#[unsafe(no_mangle)]
pub extern "C" fn predict(
    r_train: usize,
    r_query: usize,
    n_cols: usize,
    n_classes: usize,
) -> i32 {
    let st = state_mut();
    if !st.ready {
        return -1;
    }
    if r_train == 0 || r_train > MAX_CTX_ROWS || r_query == 0 || r_query > MAX_QRY_ROWS {
        return -2;
    }
    if n_cols == 0 || n_cols > MAX_COLS {
        return -3;
    }
    let r_total = r_train + r_query;

    let n_cols_kept_i32 = preprocess_features_into_i32(
        &st.x_in[..r_total * n_cols],
        &st.cat_mask[..n_cols],
        r_train,
        r_query,
        n_cols,
        &mut st.pre,
    );
    if n_cols_kept_i32 < 0 {
        return n_cols_kept_i32;
    }
    let n_cols_kept = n_cols_kept_i32 as usize;

    #[cfg(feature = "clf")]
    {
        if n_classes < 2 || n_classes > OUT_CHANNELS {
            return -4;
        }
        for i in 0..r_train {
            let v = st.y_in[i];
            if !v.is_finite() || v < 0.0 || (v as usize) >= n_classes {
                return -5;
            }
            st.y_cls[i] = v as usize;
        }
        forward_raw(
            &st.weights,
            &st.pre.x[..r_total * n_cols_kept],
            &st.pre.cat_mask[..n_cols_kept],
            r_train,
            r_query,
            n_cols_kept,
            Some(&st.y_cls[..r_train]),
            None,
            &mut st.scratch,
            &mut st.out_buf[..r_query * OUT_CHANNELS],
        );
        // Slice 0..n_classes and apply softmax per query row in-place (q*n_classes + c <= q*OUT_CHANNELS + c)
        for q in 0..r_query {
            let src_off = q * OUT_CHANNELS;
            let dst_off = q * n_classes;
            let mut max_l = f32::NEG_INFINITY;
            for c in 0..n_classes {
                let v = st.out_buf[src_off + c];
                if !v.is_finite() {
                    return -6;
                }
                if v > max_l {
                    max_l = v;
                }
            }
            let mut sum = 0.0f32;
            for c in 0..n_classes {
                let e = (st.out_buf[src_off + c] - max_l).exp();
                st.out_buf[dst_off + c] = e;
                sum += e;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return -6;
            }
            let inv = 1.0 / sum;
            for c in 0..n_classes {
                st.out_buf[dst_off + c] *= inv;
            }
        }
        0
    }

    #[cfg(all(feature = "reg", not(feature = "clf")))]
    {
        let _ = n_classes;
        for i in 0..r_train {
            if !st.y_in[i].is_finite() {
                return -5;
            }
        }
        let (y_mean, y_std) =
            standardize_regression_y_into(&st.y_in[..r_train], &mut st.y_norm[..r_train]);
        forward_raw(
            &st.weights,
            &st.pre.x[..r_total * n_cols_kept],
            &st.pre.cat_mask[..n_cols_kept],
            r_train,
            r_query,
            n_cols_kept,
            None,
            Some(&st.y_norm[..r_train]),
            &mut st.scratch,
            &mut st.out_buf[..r_query * OUT_CHANNELS],
        );
        // Sort all 999 quantiles ascending (non-crossing) and invert Standardize in-place
        for q in 0..r_query {
            let dst = &mut st.out_buf[q * OUT_CHANNELS..(q + 1) * OUT_CHANNELS];
            for &v in dst.iter() {
                if !v.is_finite() {
                    return -6;
                }
            }
            sort_f32_total_cmp_heapsort(dst);
            for v in dst.iter_mut() {
                let res = ((*v as f64) * y_std + y_mean) as f32;
                if !res.is_finite() {
                    return -6;
                }
                *v = res;
            }
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kumo_tabular::test_helpers::make_synthetic_weights;
    use crate::preprocess::ERR_ALL_COLS_DROPPED;
    use std::sync::Mutex;

    static STATE_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn load_valid_weights() {
        let synth = make_synthetic_weights();
        let ptr = alloc_weights();
        unsafe {
            core::ptr::copy_nonoverlapping(synth.as_ptr(), ptr, ARTIFACT_BYTES);
        }
        assert_eq!(finish_weights(), 0);
    }

    fn write_sample_inputs(r_train: usize, r_query: usize, n_cols: usize) {
        let r_total = r_train + r_query;
        let x_ptr = x_buf_ptr();
        let cm_ptr = cat_mask_ptr();
        unsafe {
            for c in 0..n_cols {
                *cm_ptr.add(c) = if c % 2 == 1 { 1 } else { 0 };
            }
            for r in 0..r_total {
                for c in 0..n_cols {
                    *x_ptr.add(r * n_cols + c) = (r as f64) * 1.5 + (c as f64) * 0.25;
                }
            }
        }
    }

    #[test]
    fn ffi_lifecycle_and_predict_invariants() {
        let _guard = STATE_TEST_LOCK.lock().unwrap();

        // Metadata exports
        assert_eq!(artifact_bytes(), ARTIFACT_BYTES);
        assert_eq!(variant_id(), VARIANT_ID);
        assert_eq!(out_channels(), OUT_CHANNELS);

        // finish_weights() error codes
        {
            let st = state_mut();
            st.ready = false;
            st.weights.clear();
        }
        assert_eq!(finish_weights(), -1); // wrong len
        assert_eq!(predict(4, 1, 2, 2), -1); // !ready

        let ptr = alloc_weights();
        assert_eq!(predict(4, 1, 2, 2), -1); // !ready after alloc_weights
        unsafe {
            core::ptr::write_bytes(ptr, 0, ARTIFACT_BYTES);
        }
        assert_eq!(finish_weights(), -2); // bad magic

        unsafe {
            core::ptr::copy_nonoverlapping(MAGIC.as_ptr(), ptr, 8);
            let bad_vid = (VARIANT_ID ^ 0xff).to_le_bytes();
            core::ptr::copy_nonoverlapping(bad_vid.as_ptr(), ptr.add(8), 4);
        }
        assert_eq!(finish_weights(), -3); // wrong variant

        // Valid weights
        load_valid_weights();

        // predict() shape validation error codes
        assert_eq!(predict(0, 1, 2, 2), -2);
        assert_eq!(predict(MAX_CTX_ROWS + 1, 1, 2, 2), -2);
        assert_eq!(predict(4, 0, 2, 2), -2);
        assert_eq!(predict(4, MAX_QRY_ROWS + 1, 2, 2), -2);
        assert_eq!(predict(4, 1, 0, 2), -3);
        assert_eq!(predict(4, 1, MAX_COLS + 1, 2), -3);

        // All columns dropped -> ERR_ALL_COLS_DROPPED (-10)
        unsafe {
            let x_ptr = x_buf_ptr();
            let cm_ptr = cat_mask_ptr();
            *cm_ptr.add(0) = 0;
            *cm_ptr.add(1) = 0;
            for r in 0..5 {
                *x_ptr.add(r * 2) = 1.0; // constant
                *x_ptr.add(r * 2 + 1) = f64::NAN; // all NaN
            }
        }
        assert_eq!(predict(4, 1, 2, 2), ERR_ALL_COLS_DROPPED);

        // Valid input matrix for subsequent checks
        let r_train = 6usize;
        let r_query = 2usize;
        let n_cols = 3usize;
        write_sample_inputs(r_train, r_query, n_cols);

        #[cfg(feature = "clf")]
        {
            assert_eq!(predict(r_train, r_query, n_cols, 1), -4);
            assert_eq!(predict(r_train, r_query, n_cols, OUT_CHANNELS + 1), -4);

            // Invalid y_in
            unsafe {
                let y_ptr = y_buf_ptr();
                for i in 0..r_train {
                    *y_ptr.add(i) = (i % 3) as f64;
                }
                *y_ptr.add(2) = f64::NAN;
                assert_eq!(predict(r_train, r_query, n_cols, 3), -5);
                *y_ptr.add(2) = -1.0;
                assert_eq!(predict(r_train, r_query, n_cols, 3), -5);
                *y_ptr.add(2) = 3.0;
                assert_eq!(predict(r_train, r_query, n_cols, 3), -5);

                // Valid clf prediction with n_classes = 3
                *y_ptr.add(2) = 2.0;
            }
            assert_eq!(predict(r_train, r_query, n_cols, 3), 0);
            let out_ptr = out_buf_ptr();
            for q in 0..r_query {
                let mut sum = 0.0f32;
                for c in 0..3 {
                    let p = unsafe { *out_ptr.add(q * 3 + c) };
                    assert!(p.is_finite() && (0.0..=1.0).contains(&p));
                    sum += p;
                }
                assert!((sum - 1.0).abs() < 1e-5, "softmax sum != 1: {sum}");
            }
        }

        #[cfg(all(feature = "reg", not(feature = "clf")))]
        {
            // Invalid y_in
            unsafe {
                let y_ptr = y_buf_ptr();
                for i in 0..r_train {
                    *y_ptr.add(i) = (i as f64) * 10.0 + 5.0;
                }
                *y_ptr.add(1) = f64::INFINITY;
                assert_eq!(predict(r_train, r_query, n_cols, 0), -5);
            }

            // Unit-standardized y_in first to get raw sorted quantiles
            let ys = [10.0f64, 20.0, 30.0, 40.0, 50.0, 60.0];
            let y_mean = ys.iter().sum::<f64>() / ys.len() as f64;
            let y_std = (ys.iter().map(|v| (v - y_mean).powi(2)).sum::<f64>() / ys.len() as f64).sqrt();
            unsafe {
                let y_ptr = y_buf_ptr();
                for (i, &v) in ys.iter().enumerate() {
                    *y_ptr.add(i) = (v - y_mean) / y_std;
                }
            }
            assert_eq!(predict(r_train, r_query, n_cols, 0), 0);
            let mut unit_out = vec![0.0f32; r_query * OUT_CHANNELS];
            unsafe {
                core::ptr::copy_nonoverlapping(out_buf_ptr(), unit_out.as_mut_ptr(), unit_out.len());
            }

            // Unscaled y_in: must produce strictly non-crossing sorted quantiles matching unit_out * y_std + y_mean
            unsafe {
                let y_ptr = y_buf_ptr();
                for (i, &v) in ys.iter().enumerate() {
                    *y_ptr.add(i) = v;
                }
            }
            assert_eq!(predict(r_train, r_query, n_cols, 0), 0);
            let out_ptr = out_buf_ptr();
            for q in 0..r_query {
                let row = unsafe { core::slice::from_raw_parts(out_ptr.add(q * OUT_CHANNELS), OUT_CHANNELS) };
                for k in 0..OUT_CHANNELS {
                    assert!(row[k].is_finite());
                    if k + 1 < OUT_CHANNELS {
                        assert!(
                            row[k] <= row[k + 1],
                            "quantile crossing at q={q}, k={k}: {} > {}",
                            row[k],
                            row[k + 1]
                        );
                    }
                    let exp = ((unit_out[q * OUT_CHANNELS + k] as f64) * y_std + y_mean) as f32;
                    assert!(
                        (row[k] - exp).abs() < 1e-3,
                        "inverse standardization mismatch at q={q}, k={k}: got {}, exp {exp}",
                        row[k]
                    );
                }
            }
        }

        // Inject NaN into head2_b[0] -> predict() must return -6
        {
            let st = state_mut();
            st.weights[LAYOUT.head2_b..LAYOUT.head2_b + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        }
        assert_eq!(predict(r_train, r_query, n_cols, 3), -6);
    }

    #[cfg(all(feature = "reg", not(feature = "clf")))]
    #[test]
    fn reg_large_y_overflow_returns_err_neg6() {
        let _guard = STATE_TEST_LOCK.lock().unwrap();
        load_valid_weights();
        let r_train = 4usize;
        let r_query = 2usize;
        let n_cols = 4usize;
        write_sample_inputs(r_train, r_query, n_cols);

        for scale in [1e39f64, 1e160f64, 1e300f64] {
            unsafe {
                let y_ptr = y_buf_ptr();
                *y_ptr.add(0) = scale;
                *y_ptr.add(1) = -scale;
                *y_ptr.add(2) = scale;
                *y_ptr.add(3) = -scale;
            }
            let rc = predict(r_train, r_query, n_cols, 0);
            assert_eq!(
                rc, -6,
                "predict() must return -6 (not {rc}) when inverse-standardized regression output overflows f32 for scale={scale:e}"
            );
        }
    }

    #[test]
    fn finish_weights_idempotent_and_alloc_resets_repacked() {
        let _guard = STATE_TEST_LOCK.lock().unwrap();
        load_valid_weights();
        let r_train = 4usize;
        let r_query = 2usize;
        let n_cols = 4usize;
        write_sample_inputs(r_train, r_query, n_cols);
        #[cfg(feature = "clf")]
        unsafe {
            let y_ptr = y_buf_ptr();
            for i in 0..r_train {
                *y_ptr.add(i) = (i % 3) as f64;
            }
        }
        #[cfg(all(feature = "reg", not(feature = "clf")))]
        unsafe {
            let y_ptr = y_buf_ptr();
            for i in 0..r_train {
                *y_ptr.add(i) = (i as f64) * 1.5;
            }
        }
        let n_classes = if cfg!(feature = "clf") { 3 } else { 0 };
        assert_eq!(predict(r_train, r_query, n_cols, n_classes), 0);
        let out_len = r_query * if cfg!(feature = "clf") { 3 } else { OUT_CHANNELS };
        let first_out: Vec<u32> = unsafe {
            core::slice::from_raw_parts(out_buf_ptr(), out_len)
                .iter()
                .map(|x| x.to_bits())
                .collect()
        };

        // Calling finish_weights() a second time must be a no-op (not double-repack!)
        assert_eq!(finish_weights(), 0);
        assert_eq!(predict(r_train, r_query, n_cols, n_classes), 0);
        let second_out: Vec<u32> = unsafe {
            core::slice::from_raw_parts(out_buf_ptr(), out_len)
                .iter()
                .map(|x| x.to_bits())
                .collect()
        };
        assert_eq!(first_out, second_out, "second finish_weights() altered predictions");

        // alloc_weights() must reset `repacked` so freshly loaded unrepacked weights repack properly
        load_valid_weights();
        write_sample_inputs(r_train, r_query, n_cols);
        assert_eq!(predict(r_train, r_query, n_cols, n_classes), 0);
        let third_out: Vec<u32> = unsafe {
            core::slice::from_raw_parts(out_buf_ptr(), out_len)
                .iter()
                .map(|x| x.to_bits())
                .collect()
        };
        assert_eq!(first_out, third_out, "alloc_weights() + finish_weights() reload mismatch");
    }

    #[test]
    fn sort_f32_total_cmp_heapsort_matches_std_total_cmp() {
        let cases: &[Vec<f32>] = &[
            vec![],
            vec![42.0],
            vec![0.0, -0.0],
            vec![-0.0, 0.0, -0.0, 0.0],
            vec![f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1.0, -1.0],
            vec![
                f32::NAN,
                -f32::NAN,
                f32::from_bits(0x7fc0_0001),
                f32::from_bits(0xffc0_0001),
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.0,
                0.0,
                3.5,
                -3.5,
                3.5,
                -0.0,
                1e-30,
                -1e-30,
            ],
            // Odd length with duplicates and reverse order
            vec![5.0, 4.0, 3.0, 3.0, 2.0, 1.0, -1.0],
            // Even length pseudo-random + special values including 999 (OUT_CHANNELS)
            (0..999)
                .map(|i| match i % 17 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => f32::INFINITY,
                    3 => f32::NEG_INFINITY,
                    4 => f32::NAN,
                    5 => -f32::NAN,
                    _ => ((i as f32 * 1.37).sin()) * 100.0,
                })
                .collect(),
        ];

        for (idx, base) in cases.iter().enumerate() {
            let mut got = base.clone();
            let mut exp = base.clone();
            sort_f32_total_cmp_heapsort(&mut got);
            exp.sort_unstable_by(|a, b| a.total_cmp(b));
            let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            let exp_bits: Vec<u32> = exp.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_bits, exp_bits, "heapsort mismatch on case {idx} (len={})", base.len());
        }
    }
}
