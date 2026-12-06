//! WebAssembly SIMD128 entrypoint for NVIDIA Kumo-Tabular-Small.

pub mod kumo_tabular;
pub mod layout;
pub mod preprocess;
pub mod simd;

use core::cell::UnsafeCell;
use kumo_tabular::{forward_raw, Scratch};
use layout::*;
use preprocess::preprocess_features;
#[cfg(all(feature = "reg", not(feature = "clf")))]
use preprocess::standardize_regression_y;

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
    x_in: Vec<f64>,
    cat_mask: Vec<u8>,
    y_in: Vec<f64>,
    out_buf: Vec<f32>,
    scratch: Scratch,
}

impl EngineState {
    fn new() -> Self {
        Self {
            weights: Vec::new(),
            ready: false,
            x_in: vec![0.0f64; MAX_ROWS * MAX_COLS],
            cat_mask: vec![0u8; MAX_COLS],
            y_in: vec![0.0f64; MAX_CTX_ROWS],
            out_buf: vec![0.0f32; MAX_QRY_ROWS * OUT_CHANNELS],
            scratch: Scratch::new(),
        }
    }
}

static STATE: SyncCell<Option<EngineState>> = SyncCell::new(None);

fn state_mut() -> &'static mut EngineState {
    unsafe {
        let slot = STATE.get_mut();
        if slot.is_none() {
            *slot = Some(EngineState::new());
        }
        slot.as_mut().unwrap()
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

    let pre = match preprocess_features(
        &st.x_in[..r_total * n_cols],
        &st.cat_mask[..n_cols],
        r_train,
        r_query,
        n_cols,
    ) {
        Ok(p) => p,
        Err(code) => return code,
    };

    #[cfg(feature = "clf")]
    {
        if n_classes < 2 || n_classes > OUT_CHANNELS {
            return -4;
        }
        let mut y_cls = Vec::with_capacity(r_train);
        for i in 0..r_train {
            let v = st.y_in[i];
            if !v.is_finite() || v < 0.0 || (v as usize) >= n_classes {
                return -5;
            }
            y_cls.push(v as usize);
        }
        let mut raw = vec![0.0f32; r_query * OUT_CHANNELS];
        forward_raw(
            &st.weights,
            &pre.x,
            &pre.cat_mask,
            pre.r_train,
            pre.r_query,
            pre.n_cols,
            Some(&y_cls),
            None,
            &mut st.scratch,
            &mut raw,
        );
        // Slice 0..n_classes and apply softmax per query row
        for q in 0..r_query {
            let logits = &raw[q * OUT_CHANNELS..q * OUT_CHANNELS + n_classes];
            let mut max_l = f32::NEG_INFINITY;
            for &v in logits {
                if !v.is_finite() {
                    return -6;
                }
                if v > max_l {
                    max_l = v;
                }
            }
            let mut sum = 0.0f32;
            let dst = &mut st.out_buf[q * n_classes..(q + 1) * n_classes];
            for c in 0..n_classes {
                let e = (logits[c] - max_l).exp();
                dst[c] = e;
                sum += e;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return -6;
            }
            let inv = 1.0 / sum;
            for c in 0..n_classes {
                dst[c] *= inv;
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
        let (y_norm, y_mean, y_std) = standardize_regression_y(&st.y_in[..r_train]);
        let mut raw = vec![0.0f32; r_query * OUT_CHANNELS];
        forward_raw(
            &st.weights,
            &pre.x,
            &pre.cat_mask,
            pre.r_train,
            pre.r_query,
            pre.n_cols,
            None,
            Some(&y_norm),
            &mut st.scratch,
            &mut raw,
        );
        // Sort all 999 quantiles ascending (non-crossing) and invert Standardize
        for q in 0..r_query {
            let dst = &mut st.out_buf[q * OUT_CHANNELS..(q + 1) * OUT_CHANNELS];
            dst.copy_from_slice(&raw[q * OUT_CHANNELS..(q + 1) * OUT_CHANNELS]);
            for &v in dst.iter() {
                if !v.is_finite() {
                    return -6;
                }
            }
            dst.sort_unstable_by(|a, b| a.total_cmp(b));
            for v in dst.iter_mut() {
                *v = ((*v as f64) * y_std + y_mean) as f32;
            }
        }
        0
    }
}
