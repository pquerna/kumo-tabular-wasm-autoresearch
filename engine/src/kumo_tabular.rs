//! Kumo-Tabular-Small forward pass in pure Rust / WebAssembly SIMD128.
//!
//! Architecture (verified against `structured-data-models==0.3.0`):
//!   1. `CellEmbedding` (`[R, C] -> [R, 4+C, 128]`) with circular group_size=3 Fourier features + `nan_lin` + `readout_token` + target injection
//!   2. 4 interleaved `(InducedColBlock, RowBlock)` layers (`D=128, H=4, d_head=32, M=128`)
//!   3. `row_embedding.norm` + flatten `[R, 4, 128] -> [R, 512]`
//!   4. 12-layer `ICLBlock` (`D=512, H=8, d_head=64`, context-only KV, query-only final layer)
//!   5. `icl_block.norm` + 2-layer GELU head (`512 -> 1024 -> 10` clf or `999` reg)

use crate::layout::*;
use crate::simd::*;

/// Compile-time toggle for storing inter-layer `x_buf` (`[R, 4+C, 128]`) as FP16 (`u16`).
pub const FP16_X_BUF: bool = true;

#[inline(always)]
fn do_rms_norm_prepare_qt<const N: usize>(
    qt: &mut QuantTile,
    x: &[f32],
    w: &[f32],
    eps: f32,
    n: usize,
    scratch: &mut [f32],
) {
    rms_norm_prepare_qt::<N>(qt, x, w, eps, n, scratch);
}

#[inline(always)]
fn do_gelu_prepare_qt<const N: usize>(qt: &mut QuantTile, x: &mut [f32], n: usize) {
    gelu_prepare_qt::<N>(qt, x, n);
}

#[inline(always)]
fn do_prepare_qt<const N: usize>(qt: &mut QuantTile, x: &[f32], n: usize) {
    qt.prepare_u7(N, x, n);
}

#[inline(always)]
fn do_q8_mat<const IN: usize>(
    w: &[u8],
    mat_off: usize,
    b_off: usize,
    tables: &PredecodedWeights,
    sum_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
    add_to_out: bool,
) {
    q8_blk4_mat::<IN>(
        w,
        mat_off,
        b_off,
        &tables.q8_sum_w,
        &tables.w_scales_f32,
        sum_off,
        out_dim,
        qt,
        n,
        y,
        add_to_out,
    );
}

#[inline(always)]
fn do_q8_mat_kv<const IN: usize>(
    w: &[u8],
    kv_mat_off: usize,
    kv_b_off: usize,
    tables: &PredecodedWeights,
    kv_sum_off: usize,
    dim: usize,
    qt: &QuantTile,
    n: usize,
    k_out: &mut [f32],
    v_out: &mut [f32],
) {
    q8_blk4_mat_kv::<IN>(
        w,
        kv_mat_off,
        kv_b_off,
        &tables.q8_sum_w,
        &tables.w_scales_f32,
        kv_sum_off,
        dim,
        qt,
        n,
        k_out,
        v_out,
    );
}

pub const MAX_S_ROW: usize = K_READOUT + MAX_COLS;
pub const ROPE_HALF: usize = D_HEAD_EMB / 2;
pub const MAX_X_ELEMS: usize = MAX_ROWS * MAX_S_ROW * D_CELL;
pub const TILE_G: usize = 24;

pub struct XBuf {
    /// `[R, 4 + C, 128]` row-embedding state (FP32 when `!FP16_X_BUF`)
    pub f32_buf: Vec<f32>,
    /// `[R, 4 + C, 128]` row-embedding state (FP16 when `FP16_X_BUF`)
    pub f16_buf: Vec<u16>,
}

impl XBuf {
    pub fn new() -> Self {
        Self {
            f32_buf: Vec::new(),
            f16_buf: Vec::new(),
        }
    }

    pub fn ensure_max(&mut self) {
        if FP16_X_BUF {
            if self.f16_buf.len() < MAX_X_ELEMS {
                self.f16_buf.resize(MAX_X_ELEMS, 0);
            }
        } else if self.f32_buf.len() < MAX_X_ELEMS {
            self.f32_buf.resize(MAX_X_ELEMS, 0.0);
        }
    }

    #[inline(always)]
    fn load(&self, elem_off: usize, dst: &mut [f32]) {
        if FP16_X_BUF {
            f16_slice_to_f32(&self.f16_buf[elem_off..elem_off + dst.len()], dst);
        } else {
            dst.copy_from_slice(&self.f32_buf[elem_off..elem_off + dst.len()]);
        }
    }

    #[inline(always)]
    fn store(&mut self, elem_off: usize, src: &[f32]) {
        if FP16_X_BUF {
            f32_slice_to_f16(src, &mut self.f16_buf[elem_off..elem_off + src.len()]);
        } else {
            self.f32_buf[elem_off..elem_off + src.len()].copy_from_slice(src);
        }
    }
}

pub struct StateBufs {
    pub x: XBuf,
    /// `[R, 512]` ICL state
    pub z_buf: Vec<f32>,
    pub z_next: Vec<f32>,
    /// Column-block working buffers
    pub col_in: Vec<f32>,  // `[MAX_ROWS, 128]`
    pub col_h: Vec<f32>,   // `[128, 128]`
    pub col_out: Vec<f32>, // `[MAX_ROWS, 128]`
    /// Row-block working buffers
    pub row_in: Vec<f32>,  // `[MAX_S_ROW, 128]`
    pub row_out: Vec<f32>, // `[MAX_S_ROW, 128]`
}

impl StateBufs {
    pub fn new() -> Self {
        Self {
            x: XBuf::new(),
            z_buf: Vec::new(),
            z_next: Vec::new(),
            col_in: Vec::new(),
            col_h: Vec::new(),
            col_out: Vec::new(),
            row_in: Vec::new(),
            row_out: Vec::new(),
        }
    }

    pub fn ensure_max(&mut self) {
        self.x.ensure_max();
        if self.z_buf.len() < MAX_ROWS * D_ICL {
            self.z_buf.resize(MAX_ROWS * D_ICL, 0.0);
            self.z_next.resize(MAX_ROWS * D_ICL, 0.0);
        }
        if self.col_in.len() < MAX_ROWS * D_CELL {
            self.col_in.resize(MAX_ROWS * D_CELL, 0.0);
            self.col_h.resize(M_IND * D_CELL, 0.0);
            self.col_out.resize(MAX_ROWS * D_CELL, 0.0);
            self.row_in.resize(MAX_S_ROW * D_CELL, 0.0);
            self.row_out.resize(MAX_S_ROW * D_CELL, 0.0);
        }
    }
}

pub struct BlockWork {
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub scores: Vec<f32>,
    pub mlp_h: Vec<f32>,
    pub g_hid: Vec<f32>,
    pub g_out: Vec<f32>,
    pub imp_mean: Vec<f32>,
    pub y_lin_f32: Vec<f32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub qt: QuantTile,
}

impl BlockWork {
    pub fn new() -> Self {
        Self {
            q_buf: Vec::new(),
            k_buf: Vec::new(),
            v_buf: Vec::new(),
            attn_out: Vec::new(),
            scores: Vec::new(),
            mlp_h: Vec::new(),
            g_hid: Vec::new(),
            g_out: Vec::new(),
            imp_mean: Vec::new(),
            y_lin_f32: Vec::new(),
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            qt: QuantTile::new(),
        }
    }

    pub fn ensure_max(&mut self) {
        let qkv_elems = MAX_ROWS * D_ICL;
        if self.q_buf.len() < qkv_elems {
            self.q_buf.resize(qkv_elems, 0.0);
            self.k_buf.resize(qkv_elems, 0.0);
            self.v_buf.resize(qkv_elems, 0.0);
            self.attn_out.resize(qkv_elems, 0.0);
            self.scores.resize(7 * MAX_ROWS, 0.0);
            self.mlp_h.resize(TILE * 2 * D_ICL, 0.0);
            self.g_hid.resize(TILE_G * GATE_HIDDEN, 0.0);
            self.g_out.resize(TILE_G * D_HEAD_EMB, 0.0);
            self.imp_mean.resize(MAX_COLS, 0.0);
            self.y_lin_f32.resize(D_ICL, 0.0);
        }
        if self.rope_cos.len() < MAX_S_ROW * ROPE_HALF {
            self.rope_cos.resize(MAX_S_ROW * ROPE_HALF, 0.0);
            self.rope_sin.resize(MAX_S_ROW * ROPE_HALF, 0.0);
            for k in 0..ROPE_HALF {
                let inv_freq = 1.0f32 / (100_000.0f32).powf((2 * k) as f32 / D_HEAD_EMB as f32);
                for pos in 0..MAX_S_ROW {
                    let (s, c) = ((pos as f32) * inv_freq).sin_cos();
                    self.rope_cos[pos * ROPE_HALF + k] = c;
                    self.rope_sin[pos * ROPE_HALF + k] = s;
                }
            }
        }
    }
}

pub struct PredecodedWeights {
    pub num_w: Vec<f32>,
    pub cat_w: Vec<f32>,
    pub nan_w: Vec<f32>,
    pub readout_f32: Vec<f32>,
    pub inducing_pts: Vec<f32>,
    pub gate0_4out: Vec<f32>,
    pub gate2_4out: Vec<f32>,
    pub head0_4out: Vec<f32>,
    pub head2_4out: Vec<f32>,
    pub q8_sum_w: Vec<i16>,
    pub w_scales_f32: Vec<f32>,
    pub initialized: bool,
}

impl PredecodedWeights {
    pub fn new() -> Self {
        Self {
            num_w: Vec::new(),
            cat_w: Vec::new(),
            nan_w: Vec::new(),
            readout_f32: Vec::new(),
            inducing_pts: Vec::new(),
            gate0_4out: Vec::new(),
            gate2_4out: Vec::new(),
            head0_4out: Vec::new(),
            head2_4out: Vec::new(),
            q8_sum_w: Vec::new(),
            w_scales_f32: Vec::new(),
            initialized: false,
        }
    }

    pub fn init_from_weights(&mut self, weights: &[u8]) {
        let cell_4out_elems = ((D_CELL + 3) / 4) * (2 * F_FREQ) * 4;
        let g0_stride = (GATE_HIDDEN / 4) * D_HEAD_EMB * 4;
        let g2_stride = (D_HEAD_EMB / 4) * GATE_HIDDEN * 4;
        let head0_elems = ((2 * D_ICL + 3) / 4) * D_ICL * 4;
        let head2_elems = ((OUT_CHANNELS + 3) / 4) * (2 * D_ICL) * 4;
        if self.num_w.len() < cell_4out_elems {
            self.num_w.resize(cell_4out_elems, 0.0);
            self.cat_w.resize(cell_4out_elems, 0.0);
            self.nan_w.resize(G_GROUP * D_CELL, 0.0);
            self.readout_f32.resize(K_READOUT * D_CELL, 0.0);
            self.inducing_pts.resize(L_EMB * M_IND * D_CELL, 0.0);
            self.gate0_4out.resize(L_EMB * g0_stride, 0.0);
            self.gate2_4out.resize(L_EMB * g2_stride, 0.0);
            self.head0_4out.resize(head0_elems, 0.0);
            self.head2_4out.resize(head2_elems, 0.0);
        }

        pack_fp16_to_fp32_4out_padded(weights, LAYOUT.num_lin_w, D_CELL, 2 * F_FREQ, &mut self.num_w);
        pack_fp16_to_fp32_4out_padded(weights, LAYOUT.cat_lin_w, D_CELL, 2 * F_FREQ, &mut self.cat_w);

        let nan_lin_w = read_u16_slice(weights, LAYOUT.nan_lin_w, D_CELL * G_GROUP);
        for g in 0..G_GROUP {
            for d in 0..D_CELL {
                self.nan_w[g * D_CELL + d] = f16_to_f32(nan_lin_w[d * G_GROUP + g]);
            }
        }
        let readout_u16 = read_u16_slice(weights, LAYOUT.readout_token, K_READOUT * D_CELL);
        f16_slice_to_f32(readout_u16, &mut self.readout_f32);

        let ip_len = M_IND * D_CELL;
        for layer in 0..L_EMB {
            let ip_u16 = read_u16_slice(weights, LAYOUT.inducing_points[layer], ip_len);
            f16_slice_to_f32(
                ip_u16,
                &mut self.inducing_pts[layer * ip_len..(layer + 1) * ip_len],
            );
            let rb = &LAYOUT.row_blocks[layer];
            pack_fp16_to_fp32_4out_padded(
                weights,
                rb.gate0_w,
                GATE_HIDDEN,
                D_HEAD_EMB,
                &mut self.gate0_4out[layer * g0_stride..(layer + 1) * g0_stride],
            );
            pack_fp16_to_fp32_4out_padded(
                weights,
                rb.gate2_w,
                D_HEAD_EMB,
                GATE_HIDDEN,
                &mut self.gate2_4out[layer * g2_stride..(layer + 1) * g2_stride],
            );
        }

        pack_fp16_to_fp32_4out_padded(
            weights,
            LAYOUT.head0_w,
            2 * D_ICL,
            D_ICL,
            &mut self.head0_4out,
        );
        pack_fp16_to_fp32_4out_padded(
            weights,
            LAYOUT.head2_w,
            OUT_CHANNELS,
            2 * D_ICL,
            &mut self.head2_4out,
        );

        self.initialized = true;
    }
}

pub struct Scratch {
    pub bufs: StateBufs,
    pub work: BlockWork,
    pub tables: PredecodedWeights,
}

impl Scratch {
    pub fn new() -> Self {
        Self {
            bufs: StateBufs::new(),
            work: BlockWork::new(),
            tables: PredecodedWeights::new(),
        }
    }

    pub fn repack_and_init(&mut self, weights: &mut [u8]) {
        self.bufs.ensure_max();
        self.work.ensure_max();
        if self.tables.q8_sum_w.len() < SW_TOTAL {
            self.tables.q8_sum_w.resize(SW_TOTAL, 0);
            self.tables.w_scales_f32.resize(SW_TOTAL, 0.0);
        }

        // Borrow z_buf (MAX_ROWS * D_ICL * 4 = 1,179,648 B >= 811,008 B max icl.qkv_w) as temporary staging.
        let staging_u8 = unsafe {
            core::slice::from_raw_parts_mut(
                self.bufs.z_buf.as_mut_ptr() as *mut u8,
                self.bufs.z_buf.len() * 4,
            )
        };
        let sum_w = &mut self.tables.q8_sum_w;
        let ws_f32 = &mut self.tables.w_scales_f32;
        let repack_blk = |w: &mut [u8],
                          blk: &BlockOffsets,
                          sw_blk: &BlockSumOffsets,
                          sum_w: &mut [i16],
                          ws_f32: &mut [f32],
                          stg: &mut [u8]| {
            repack_q8_in_place(w, blk.qkv_w, sum_w, sw_blk.qkv_sw, stg);
            extract_blk4_scales_f32(w, blk.qkv_w, &mut ws_f32[sw_blk.qkv_sw..]);
            repack_q8_in_place(w, blk.out_w, sum_w, sw_blk.out_sw, stg);
            extract_blk4_scales_f32(w, blk.out_w, &mut ws_f32[sw_blk.out_sw..]);
            repack_q8_in_place(w, blk.mlp1_w, sum_w, sw_blk.mlp1_sw, stg);
            extract_blk4_scales_f32(w, blk.mlp1_w, &mut ws_f32[sw_blk.mlp1_sw..]);
            repack_q8_in_place(w, blk.mlp3_w, sum_w, sw_blk.mlp3_sw, stg);
            extract_blk4_scales_f32(w, blk.mlp3_w, &mut ws_f32[sw_blk.mlp3_sw..]);
        };
        for i in 0..L_EMB {
            repack_blk(
                weights,
                &LAYOUT.col_inducing[i],
                &SUM_LAYOUT.col_inducing[i],
                sum_w,
                ws_f32,
                staging_u8,
            );
            repack_blk(
                weights,
                &LAYOUT.col_output[i],
                &SUM_LAYOUT.col_output[i],
                sum_w,
                ws_f32,
                staging_u8,
            );
            repack_blk(
                weights,
                &LAYOUT.row_blocks[i],
                &SUM_LAYOUT.row_blocks[i],
                sum_w,
                ws_f32,
                staging_u8,
            );
        }
        for j in 0..L_ICL {
            repack_blk(
                weights,
                &LAYOUT.icl_layers[j],
                &SUM_LAYOUT.icl_layers[j],
                sum_w,
                ws_f32,
                staging_u8,
            );
        }

        self.tables.init_from_weights(weights);
    }

    pub fn invalidate_tables(&mut self) {
        self.tables.initialized = false;
    }
}

/// Stage 1: `CellEmbedding` + `readout_token` prepend + context target injection.
fn run_cell_embedding(
    weights: &[u8],
    x_in: &[f32],      // `[R, C]`
    cat_mask: &[bool], // `[C]`
    r_train: usize,
    r_total: usize,
    n_cols: usize,
    y_clf: Option<&[usize]>,
    y_reg: Option<&[f32]>,
    bufs: &mut StateBufs,
    work: &mut BlockWork,
    tables: &PredecodedWeights,
) {
    let s_row = K_READOUT + n_cols;

    // 1. Compute context-only column means
    for c in 0..n_cols {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for r in 0..r_train {
            let v = x_in[r * n_cols + c];
            if !v.is_nan() {
                sum += v;
                cnt += 1;
            }
        }
        work.imp_mean[c] = if cnt > 0 { sum / (cnt as f32) } else { 0.0 };
    }

    let num_freq = read_f32_slice(weights, LAYOUT.num_freq, G_GROUP * F_FREQ);
    let cat_freq = read_f32_slice(weights, LAYOUT.cat_freq, G_GROUP * F_FREQ);
    let num_lin_b = read_f32_slice(weights, LAYOUT.num_lin_b, D_CELL);
    let cat_lin_b = read_f32_slice(weights, LAYOUT.cat_lin_b, D_CELL);

    if y_reg.is_some() {
        let y_lin = read_u16_slice(weights, LAYOUT.row_y_w, D_CELL);
        f16_slice_to_f32(y_lin, &mut work.y_lin_f32[..D_CELL]);
    }
    let y_emb_f32 = if y_clf.is_some() {
        let y_emb = read_u16_slice(weights, LAYOUT.row_y_w, 10 * D_CELL);
        f16_slice_to_f32(y_emb, &mut bufs.z_next[..10 * D_CELL]);
        Some(&bufs.z_next[..10 * D_CELL])
    } else {
        None
    };

    // Prepend K=4 readout tokens for all rows
    for r in 0..r_total {
        let row_base = r * s_row * D_CELL;
        bufs.x.store(row_base, &tables.readout_f32);
    }

    const SHIFTS: [usize; 3] = [0, 1, 3];
    let phi_batch = &mut bufs.z_buf[..r_total * (2 * F_FREQ)];
    let col_emb = &mut bufs.col_out[..r_total * D_CELL];

    for c in 0..n_cols {
        for g in 0..G_GROUP {
            let idx_c = (c + SHIFTS[g]) % n_cols;
            let is_cat = cat_mask[idx_c];
            let freq = if is_cat {
                &cat_freq[g * F_FREQ..(g + 1) * F_FREQ]
            } else {
                &num_freq[g * F_FREQ..(g + 1) * F_FREQ]
            };
            let imp = work.imp_mean[idx_c];

            cell_embed_sincos(x_in, n_cols, idx_c, r_total, imp, freq, phi_batch);

            let w_mat = if is_cat { &tables.cat_w } else { &tables.num_w };
            let b_vec = if is_cat { cat_lin_b } else { num_lin_b };
            f32_mat_bias_4out::<{ 2 * F_FREQ }>(
                w_mat,
                b_vec,
                D_CELL,
                phi_batch,
                r_total,
                col_emb,
                g > 0,
            );

            // Add nan_lin(missing) for missing rows in group g
            let nan_g = &tables.nan_w[g * D_CELL..(g + 1) * D_CELL];
            for r in 0..r_total {
                if x_in[r * n_cols + idx_c].is_nan() {
                    add_slice(&mut col_emb[r * D_CELL..(r + 1) * D_CELL], nan_g);
                }
            }
        }

        // Context target injection into feature slots 4..4+C only
        if let (Some(yc), Some(y_emb)) = (y_clf, y_emb_f32) {
            for r in 0..r_train {
                let cls = yc[r];
                let emb_row = &y_emb[cls * D_CELL..(cls + 1) * D_CELL];
                add_slice(&mut col_emb[r * D_CELL..(r + 1) * D_CELL], emb_row);
            }
        } else if let Some(yr) = y_reg {
            for r in 0..r_train {
                add_scaled_slice(
                    &mut col_emb[r * D_CELL..(r + 1) * D_CELL],
                    &work.y_lin_f32[..D_CELL],
                    yr[r],
                );
            }
        }

        for r in 0..r_total {
            let dst_off = (r * s_row + K_READOUT + c) * D_CELL;
            bufs.x
                .store(dst_off, &col_emb[r * D_CELL..(r + 1) * D_CELL]);
        }
    }
}

/// Shared `KumoTabularTransformerBlock(Q, KV)` writing result to `out` (`[q_len, DIM]`).
fn run_transformer_block<const DIM: usize>(
    weights: &[u8],
    blk: &BlockOffsets,
    blk_sw: &BlockSumOffsets,
    gate0_4out: Option<&[f32]>,
    gate2_4out: Option<&[f32]>,
    q_in: &[f32],  // `[q_len, DIM]`
    kv_in: &[f32], // `[kv_len, DIM]`
    q_len: usize,
    kv_len: usize,
    num_heads: usize,
    use_rope: bool,
    out: &mut [f32], // `[q_len, DIM]`
    work: &mut BlockWork,
    tables: &PredecodedWeights,
) {
    const { assert!(DIM == D_CELL || DIM == D_ICL) };
    if DIM == D_CELL {
        assert_eq!(num_heads, H_EMB);
        run_transformer_block_impl::<D_CELL, H_EMB, D_HEAD_EMB, { 2 * D_CELL }>(
            weights, blk, blk_sw, gate0_4out, gate2_4out, q_in, None, kv_in, q_len, kv_len, use_rope, out, work, tables,
        );
    } else {
        assert_eq!(num_heads, H_ICL);
        run_transformer_block_impl::<D_ICL, H_ICL, D_HEAD_ICL, { 2 * D_ICL }>(
            weights, blk, blk_sw, gate0_4out, gate2_4out, q_in, None, kv_in, q_len, kv_len, use_rope, out, work, tables,
        );
    }
}

fn project_q_head_major<const DIM: usize, const NUM_HEADS: usize, const D_HEAD: usize>(
    weights: &[u8],
    blk: &BlockOffsets,
    blk_sw: &BlockSumOffsets,
    q_in: &[f32],
    q_len: usize,
    kv_len: usize,
    use_rope: bool,
    has_gate: bool,
    q_dst_opt: Option<&mut [f32]>,
    work: &mut BlockWork,
    tables: &PredecodedWeights,
) {
    let q_norm_w = read_f32_slice(weights, blk.query_norm, DIM);
    let att_scale = (D_HEAD as f32).sqrt().recip();
    let (scale_scalar, hs_ptr): (f32, *const f32) = if has_gate {
        (1.0f32, core::ptr::null())
    } else if blk.head_scale != 0 {
        let hs = read_f32_slice(weights, blk.head_scale, NUM_HEADS);
        let log_k = (kv_len.max(1) as f32).ln();
        (log_k * att_scale, hs.as_ptr())
    } else {
        (att_scale, core::ptr::null())
    };
    let q_dst_base = match q_dst_opt {
        Some(buf) => {
            assert!(buf.len() >= q_len * DIM);
            buf.as_mut_ptr()
        }
        None => work.q_buf.as_mut_ptr(),
    };
    let mut t0 = 0;
    while t0 < q_len {
        let t1 = (t0 + TILE).min(q_len);
        let chunk = t1 - t0;
        do_rms_norm_prepare_qt::<DIM>(
            &mut work.qt,
            &q_in[t0 * DIM..t1 * DIM],
            q_norm_w,
            f32::EPSILON,
            chunk,
            &mut work.y_lin_f32,
        );
        do_q8_mat::<DIM>(
            weights,
            blk.qkv_w.scales_off,
            blk.qkv_b,
            &tables,
            blk_sw.qkv_sw,
            DIM,
            &work.qt,
            chunk,
            &mut work.mlp_h[..chunk * DIM],
            false,
        );
        unsafe {
            let src_base = work.mlp_h.as_ptr();
            for i in t0..t1 {
                let src_tok = src_base.add((i - t0) * DIM);
                if use_rope {
                    let ro = i * ROPE_HALF;
                    let cos_p = work.rope_cos.as_ptr().add(ro);
                    let sin_p = work.rope_sin.as_ptr().add(ro);
                    for h in 0..NUM_HEADS {
                        let mult = if !hs_ptr.is_null() {
                            *hs_ptr.add(h) * scale_scalar
                        } else {
                            scale_scalar
                        };
                        rms_norm_rope_copy_hm_32(
                            src_tok.add(h * D_HEAD),
                            q_dst_base.add((h * q_len + i) * D_HEAD),
                            cos_p,
                            sin_p,
                            mult,
                        );
                    }
                } else {
                    for h in 0..NUM_HEADS {
                        let mult = if !hs_ptr.is_null() {
                            *hs_ptr.add(h) * scale_scalar
                        } else {
                            scale_scalar
                        };
                        rms_norm_no_affine_copy_hm::<D_HEAD>(
                            src_tok.add(h * D_HEAD),
                            q_dst_base.add((h * q_len + i) * D_HEAD),
                            mult,
                        );
                    }
                }
            }
        }
        t0 = t1;
    }
}

fn run_transformer_block_impl<
    const DIM: usize,
    const NUM_HEADS: usize,
    const D_HEAD: usize,
    const MLP_DIM: usize,
>(
    weights: &[u8],
    blk: &BlockOffsets,
    blk_sw: &BlockSumOffsets,
    gate0_4out: Option<&[f32]>,
    gate2_4out: Option<&[f32]>,
    q_in: &[f32],              // `[q_len, DIM]`
    q_precomputed: Option<&[f32]>, // optional precomputed head-major `[NUM_HEADS, q_len, D_HEAD]`
    kv_in: &[f32],             // `[kv_len, DIM]`
    q_len: usize,
    kv_len: usize,
    use_rope: bool,
    out: &mut [f32], // `[q_len, DIM]`
    work: &mut BlockWork,
    tables: &PredecodedWeights,
) {
    const { assert!(DIM == NUM_HEADS * D_HEAD && MLP_DIM == 2 * DIM) };
    debug_assert!(!use_rope || (D_HEAD == D_HEAD_EMB && q_len <= MAX_S_ROW && kv_len <= MAX_S_ROW));
    let kv_norm_w = read_f32_slice(weights, blk.kv_norm, DIM);
    let att_scale = (D_HEAD as f32).sqrt().recip();

    // 1 & 2. Project Q + GatedLogScale unless precomputed
    if q_precomputed.is_none() {
        project_q_head_major::<DIM, NUM_HEADS, D_HEAD>(
            weights,
            blk,
            blk_sw,
            q_in,
            q_len,
            kv_len,
            use_rope,
            gate0_4out.is_some(),
            None,
            work,
            tables,
        );

        if let (Some(g0_4out), Some(g2_4out)) = (gate0_4out, gate2_4out) {
            if blk.head_scale != 0 && q_len > 0 {
                let head_scale = read_f32_slice(weights, blk.head_scale, NUM_HEADS);
                let log_k = (kv_len.max(1) as f32).ln();
                let gate0_b = read_f32_slice(weights, blk.gate0_b, GATE_HIDDEN);
                let gate2_b = read_f32_slice(weights, blk.gate2_b, D_HEAD_EMB);
                let n_gate = NUM_HEADS * q_len;
                let mut g0 = 0;
                while g0 < n_gate {
                    let g1 = (g0 + 1024).min(n_gate);
                    let cnt = g1 - g0;
                    f32_mat_bias_4out::<D_HEAD_EMB>(
                        g0_4out,
                        gate0_b,
                        GATE_HIDDEN,
                        &work.q_buf[g0 * D_HEAD_EMB..g1 * D_HEAD_EMB],
                        cnt,
                        &mut work.mlp_h[..cnt * GATE_HIDDEN],
                        false,
                    );
                    gelu_inplace(&mut work.mlp_h[..cnt * GATE_HIDDEN]);
                    f32_mat_bias_4out::<GATE_HIDDEN>(
                        g2_4out,
                        gate2_b,
                        D_HEAD_EMB,
                        &work.mlp_h[..cnt * GATE_HIDDEN],
                        cnt,
                        &mut work.attn_out[g0 * D_HEAD_EMB..g1 * D_HEAD_EMB],
                        false,
                    );
                    g0 = g1;
                }
                for h in 0..NUM_HEADS {
                    let ls = head_scale[h] * log_k * att_scale;
                    let off = h * q_len * D_HEAD_EMB;
                    let len = q_len * D_HEAD_EMB;
                    apply_gated_log_scale_head(
                        &mut work.q_buf[off..off + len],
                        &work.attn_out[off..off + len],
                        ls,
                    );
                }
            }
        }
    }

    // 3. Fused K+V projection from single RMSNorm(kv_in) + QuantTile in TILE=64 chunks -> head-major k_buf, v_buf
    let kv_mat_off = blk.qkv_w.scales_off + q8_blk4_bytes(DIM, DIM);
    let kv_b_off = blk.qkv_b + DIM * 4;
    let kv_sw_off = blk_sw.qkv_sw + sw_len(DIM, DIM);
    let mut k0 = 0;
    while k0 < kv_len {
        let k1 = (k0 + TILE).min(kv_len);
        let chunk = k1 - k0;
        do_rms_norm_prepare_qt::<DIM>(
            &mut work.qt,
            &kv_in[k0 * DIM..k1 * DIM],
            kv_norm_w,
            f32::EPSILON,
            chunk,
            &mut work.y_lin_f32,
        );
        do_q8_mat_kv::<DIM>(
            weights,
            kv_mat_off,
            kv_b_off,
            &tables,
            kv_sw_off,
            DIM,
            &work.qt,
            chunk,
            &mut work.mlp_h[..chunk * DIM],
            &mut work.attn_out[..chunk * DIM],
        );
        unsafe {
            let k_src_base = work.mlp_h.as_ptr();
            let v_src_base = work.attn_out.as_ptr();
            let k_dst_base = work.k_buf.as_mut_ptr();
            let v_dst_base = work.v_buf.as_mut_ptr();
            for j in k0..k1 {
                let k_tok = k_src_base.add((j - k0) * DIM);
                let v_tok = v_src_base.add((j - k0) * DIM);
                if use_rope {
                    let ro = j * ROPE_HALF;
                    let cos_p = work.rope_cos.as_ptr().add(ro);
                    let sin_p = work.rope_sin.as_ptr().add(ro);
                    for h in 0..NUM_HEADS {
                        rms_norm_rope_copy_hm_32(
                            k_tok.add(h * D_HEAD),
                            k_dst_base.add((h * kv_len + j) * D_HEAD),
                            cos_p,
                            sin_p,
                            1.0,
                        );
                        copy_head_vec::<D_HEAD>(
                            v_tok.add(h * D_HEAD),
                            v_dst_base.add((h * kv_len + j) * D_HEAD),
                        );
                    }
                } else {
                    for h in 0..NUM_HEADS {
                        rms_norm_no_affine_copy_hm::<D_HEAD>(
                            k_tok.add(h * D_HEAD),
                            k_dst_base.add((h * kv_len + j) * D_HEAD),
                            1.0,
                        );
                        copy_head_vec::<D_HEAD>(
                            v_tok.add(h * D_HEAD),
                            v_dst_base.add((h * kv_len + j) * D_HEAD),
                        );
                    }
                }
            }
        }
        k0 = k1;
    }

    // 4. Head-Major Compacted/Tiled Scaled Dot-Product Attention -> token-major work.attn_out
    let q_hm = q_precomputed.unwrap_or(&work.q_buf);
    sdpa_heads_hm_to_tm::<DIM, NUM_HEADS, D_HEAD>(
        q_hm,
        &work.k_buf,
        &work.v_buf,
        q_len,
        kv_len,
        &mut work.scores,
        &mut work.attn_out,
        MAX_ROWS,
    );

    // 5. Batched Output projection + residual + MLP residual in TILE=64 chunks
    let mlp_norm_w = read_f32_slice(weights, blk.mlp_norm, DIM);
    let mut b0 = 0;
    while b0 < q_len {
        let b1 = (b0 + TILE).min(q_len);
        let chunk = b1 - b0;
        let out_chunk = &mut out[b0 * DIM..b1 * DIM];
        out_chunk.copy_from_slice(&q_in[b0 * DIM..b1 * DIM]);

        do_prepare_qt::<DIM>(&mut work.qt, &work.attn_out[b0 * DIM..b1 * DIM], chunk);
        do_q8_mat::<DIM>(
            weights,
            blk.out_w.scales_off,
            blk.out_b,
            &tables,
            blk_sw.out_sw,
            DIM,
            &work.qt,
            chunk,
            out_chunk,
            true,
        );

        do_rms_norm_prepare_qt::<DIM>(
            &mut work.qt,
            out_chunk,
            mlp_norm_w,
            f32::EPSILON,
            chunk,
            &mut work.y_lin_f32,
        );
        do_q8_mat::<DIM>(
            weights,
            blk.mlp1_w.scales_off,
            blk.mlp1_b,
            &tables,
            blk_sw.mlp1_sw,
            MLP_DIM,
            &work.qt,
            chunk,
            &mut work.mlp_h[..chunk * MLP_DIM],
            false,
        );
        do_gelu_prepare_qt::<MLP_DIM>(
            &mut work.qt,
            &mut work.mlp_h[..chunk * MLP_DIM],
            chunk,
        );
        do_q8_mat::<MLP_DIM>(
            weights,
            blk.mlp3_w.scales_off,
            blk.mlp3_b,
            &tables,
            blk_sw.mlp3_sw,
            DIM,
            &work.qt,
            chunk,
            out_chunk,
            true,
        );
        b0 = b1;
    }
}

/// Batched `RowBlock` across `B = (2304 / s_row).min(r_total - r0)` rows (`0` extra heap RAM).
fn run_row_blocks_batched(
    weights: &[u8],
    blk: &BlockOffsets,
    blk_sw: &BlockSumOffsets,
    g0_4out: &[f32],
    g2_4out: &[f32],
    row_norm_w: &[f32],
    r_total: usize,
    s_row: usize,
    is_last_emb: bool,
    bufs: &mut StateBufs,
    work: &mut BlockWork,
    tables: &PredecodedWeights,
) {
    let q_len = if is_last_emb { K_READOUT } else { s_row };
    let q_norm_w = read_f32_slice(weights, blk.query_norm, D_CELL);
    let kv_norm_w = read_f32_slice(weights, blk.kv_norm, D_CELL);
    let mlp_norm_w = read_f32_slice(weights, blk.mlp_norm, D_CELL);
    let head_scale = read_f32_slice(weights, blk.head_scale, H_EMB);
    let gate0_b = read_f32_slice(weights, blk.gate0_b, GATE_HIDDEN);
    let gate2_b = read_f32_slice(weights, blk.gate2_b, D_HEAD_EMB);
    let att_scale = (D_HEAD_EMB as f32).sqrt().recip();
    let log_k = (s_row.max(1) as f32).ln();
    let kv_mat_off = blk.qkv_w.scales_off + q8_blk4_bytes(D_CELL, D_CELL);
    let kv_b_off = blk.qkv_b + D_CELL * 4;
    let kv_sw_off = blk_sw.qkv_sw + sw_len(D_CELL, D_CELL);

    let batch_cap = if is_last_emb {
        (2304 / s_row).min(MAX_ROWS / K_READOUT).max(1)
    } else {
        (2304 / s_row).max(1)
    };
    let mut r0 = 0;
    while r0 < r_total {
        let r1 = (r0 + batch_cap).min(r_total);
        let b_rows = r1 - r0;
        let kv_tot = b_rows * s_row;
        let q_tot = b_rows * q_len;

        for b in 0..b_rows {
            let r = r0 + b;
            let row_dst = &mut bufs.z_next[b * s_row * D_CELL..(b + 1) * s_row * D_CELL];
            bufs.x.load(r * s_row * D_CELL, row_dst);
            if is_last_emb {
                bufs.col_in[b * K_READOUT * D_CELL..(b + 1) * K_READOUT * D_CELL]
                    .copy_from_slice(&row_dst[..K_READOUT * D_CELL]);
            }
        }

        // 1. Batched Q projection -> per-row head-major work.q_buf [B, 4, q_len, 32]
        let mut t0 = 0;
        let mut qb = 0usize;
        let mut q_local = 0usize;
        while t0 < q_tot {
            let t1 = (t0 + TILE).min(q_tot);
            let chunk = t1 - t0;
            let q_src = if is_last_emb {
                &bufs.col_in[t0 * D_CELL..t1 * D_CELL]
            } else {
                &bufs.z_next[t0 * D_CELL..t1 * D_CELL]
            };
            do_rms_norm_prepare_qt::<D_CELL>(
                &mut work.qt,
                q_src,
                q_norm_w,
                f32::EPSILON,
                chunk,
                &mut work.y_lin_f32,
            );
            do_q8_mat::<D_CELL>(
                weights,
                blk.qkv_w.scales_off,
                blk.qkv_b,
                &tables,
                blk_sw.qkv_sw,
                D_CELL,
                &work.qt,
                chunk,
                &mut work.mlp_h[..chunk * D_CELL],
                false,
            );
            unsafe {
                let src_base = work.mlp_h.as_ptr();
                let q_dst_base = work.q_buf.as_mut_ptr();
                for local_t in 0..chunk {
                    let src_tok = src_base.add(local_t * D_CELL);
                    let ro = q_local * ROPE_HALF;
                    let cos_p = work.rope_cos.as_ptr().add(ro);
                    let sin_p = work.rope_sin.as_ptr().add(ro);
                    let row_off = qb * (H_EMB * q_len * D_HEAD_EMB);
                    for h in 0..H_EMB {
                        rms_norm_rope_copy_hm_32(
                            src_tok.add(h * D_HEAD_EMB),
                            q_dst_base.add(row_off + (h * q_len + q_local) * D_HEAD_EMB),
                            cos_p,
                            sin_p,
                            1.0,
                        );
                    }
                    q_local += 1;
                    if q_local == q_len {
                        q_local = 0;
                        qb += 1;
                    }
                }
            }
            t0 = t1;
        }

        // 2. Batched GatedLogScale across contiguous [B * 4 * q_len, 32]
        let n_gate = b_rows * H_EMB * q_len;
        let mut g0 = 0;
        while g0 < n_gate {
            let g1 = (g0 + 1024).min(n_gate);
            let cnt = g1 - g0;
            f32_mat_bias_4out::<D_HEAD_EMB>(
                g0_4out,
                gate0_b,
                GATE_HIDDEN,
                &work.q_buf[g0 * D_HEAD_EMB..g1 * D_HEAD_EMB],
                cnt,
                &mut work.mlp_h[..cnt * GATE_HIDDEN],
                false,
            );
            gelu_inplace(&mut work.mlp_h[..cnt * GATE_HIDDEN]);
            f32_mat_bias_4out::<GATE_HIDDEN>(
                g2_4out,
                gate2_b,
                D_HEAD_EMB,
                &work.mlp_h[..cnt * GATE_HIDDEN],
                cnt,
                &mut work.attn_out[g0 * D_HEAD_EMB..g1 * D_HEAD_EMB],
                false,
            );
            g0 = g1;
        }
        let head_elems = q_len * D_HEAD_EMB;
        for b in 0..b_rows {
            for h in 0..H_EMB {
                let ls = head_scale[h] * log_k * att_scale;
                let off = (b * H_EMB + h) * head_elems;
                apply_gated_log_scale_head(
                    &mut work.q_buf[off..off + head_elems],
                    &work.attn_out[off..off + head_elems],
                    ls,
                );
            }
        }

        // 3. Batched K+V projection -> per-row head-major work.k_buf, work.v_buf [B, 4, s_row, 32]
        let mut k0 = 0;
        let mut kb = 0usize;
        let mut k_local = 0usize;
        while k0 < kv_tot {
            let k1 = (k0 + TILE).min(kv_tot);
            let chunk = k1 - k0;
            do_rms_norm_prepare_qt::<D_CELL>(
                &mut work.qt,
                &bufs.z_next[k0 * D_CELL..k1 * D_CELL],
                kv_norm_w,
                f32::EPSILON,
                chunk,
                &mut work.y_lin_f32,
            );
            do_q8_mat_kv::<D_CELL>(
                weights,
                kv_mat_off,
                kv_b_off,
                &tables,
                kv_sw_off,
                D_CELL,
                &work.qt,
                chunk,
                &mut work.mlp_h[..chunk * D_CELL],
                &mut work.attn_out[..chunk * D_CELL],
            );
            unsafe {
                let k_src_base = work.mlp_h.as_ptr();
                let v_src_base = work.attn_out.as_ptr();
                let k_dst_base = work.k_buf.as_mut_ptr();
                let v_dst_base = work.v_buf.as_mut_ptr();
                for local_t in 0..chunk {
                    let k_tok = k_src_base.add(local_t * D_CELL);
                    let v_tok = v_src_base.add(local_t * D_CELL);
                    let ro = k_local * ROPE_HALF;
                    let cos_p = work.rope_cos.as_ptr().add(ro);
                    let sin_p = work.rope_sin.as_ptr().add(ro);
                    let row_off = kb * (H_EMB * s_row * D_HEAD_EMB);
                    for h in 0..H_EMB {
                        let dst_off = row_off + (h * s_row + k_local) * D_HEAD_EMB;
                        rms_norm_rope_copy_hm_32(
                            k_tok.add(h * D_HEAD_EMB),
                            k_dst_base.add(dst_off),
                            cos_p,
                            sin_p,
                            1.0,
                        );
                        copy_head_vec::<D_HEAD_EMB>(
                            v_tok.add(h * D_HEAD_EMB),
                            v_dst_base.add(dst_off),
                        );
                    }
                    k_local += 1;
                    if k_local == s_row {
                        k_local = 0;
                        kb += 1;
                    }
                }
            }
            k0 = k1;
        }

        // 4. Per-row SDPA -> token-major work.attn_out [B * q_len, 128]
        let q_row_elems = q_len * D_CELL;
        let kv_row_elems = s_row * D_CELL;
        for b in 0..b_rows {
            sdpa_heads_hm_to_tm::<D_CELL, H_EMB, D_HEAD_EMB>(
                &work.q_buf[b * q_row_elems..(b + 1) * q_row_elems],
                &work.k_buf[b * kv_row_elems..(b + 1) * kv_row_elems],
                &work.v_buf[b * kv_row_elems..(b + 1) * kv_row_elems],
                q_len,
                s_row,
                &mut work.scores,
                &mut work.attn_out[b * q_row_elems..(b + 1) * q_row_elems],
                MAX_ROWS,
            );
        }

        // 5. Batched Out + MLP across q_tot tokens
        if is_last_emb {
            bufs.col_out[..q_tot * D_CELL].copy_from_slice(&bufs.col_in[..q_tot * D_CELL]);
        }
        let out_all = if is_last_emb {
            &mut bufs.col_out[..q_tot * D_CELL]
        } else {
            &mut bufs.z_next[..q_tot * D_CELL]
        };
        let mut b0 = 0;
        while b0 < q_tot {
            let b1 = (b0 + TILE).min(q_tot);
            let chunk = b1 - b0;
            let out_chunk = &mut out_all[b0 * D_CELL..b1 * D_CELL];
            do_prepare_qt::<D_CELL>(&mut work.qt, &work.attn_out[b0 * D_CELL..b1 * D_CELL], chunk);
            do_q8_mat::<D_CELL>(
                weights,
                blk.out_w.scales_off,
                blk.out_b,
                &tables,
                blk_sw.out_sw,
                D_CELL,
                &work.qt,
                chunk,
                out_chunk,
                true,
            );
            do_rms_norm_prepare_qt::<D_CELL>(
                &mut work.qt,
                out_chunk,
                mlp_norm_w,
                f32::EPSILON,
                chunk,
                &mut work.y_lin_f32,
            );
            do_q8_mat::<D_CELL>(
                weights,
                blk.mlp1_w.scales_off,
                blk.mlp1_b,
                &tables,
                blk_sw.mlp1_sw,
                2 * D_CELL,
                &work.qt,
                chunk,
                &mut work.mlp_h[..chunk * (2 * D_CELL)],
                false,
            );
            do_gelu_prepare_qt::<{ 2 * D_CELL }>(
                &mut work.qt,
                &mut work.mlp_h[..chunk * (2 * D_CELL)],
                chunk,
            );
            do_q8_mat::<{ 2 * D_CELL }>(
                weights,
                blk.mlp3_w.scales_off,
                blk.mlp3_b,
                &tables,
                blk_sw.mlp3_sw,
                D_CELL,
                &work.qt,
                chunk,
                out_chunk,
                true,
            );
            b0 = b1;
        }

        if is_last_emb {
            for b in 0..b_rows {
                let r = r0 + b;
                for k in 0..K_READOUT {
                    let src = &out_all[(b * K_READOUT + k) * D_CELL..(b * K_READOUT + k + 1) * D_CELL];
                    let dst = &mut bufs.z_buf[r * D_ICL + k * D_CELL..r * D_ICL + (k + 1) * D_CELL];
                    rms_norm_affine(src, row_norm_w, f32::EPSILON, dst);
                }
            }
        } else {
            for b in 0..b_rows {
                let r = r0 + b;
                bufs.x.store(
                    r * s_row * D_CELL,
                    &out_all[b * s_row * D_CELL..(b + 1) * s_row * D_CELL],
                );
            }
        }

        r0 = r1;
    }
}

/// Full forward pass for Kumo-Tabular-Small (`clf` or `reg` selected by feature).
///
/// Writes `r_query * OUT_CHANNELS` raw f32 outputs (logits for clf, 999 quantiles for reg)
/// into `raw_out`.
pub fn forward_raw(
    weights: &[u8],
    x_in: &[f32],      // `[R, C]`
    cat_mask: &[bool], // `[C]`
    r_train: usize,
    r_query: usize,
    n_cols: usize,
    y_clf: Option<&[usize]>,
    y_reg: Option<&[f32]>,
    s: &mut Scratch,
    raw_out: &mut [f32],
) {
    let r_total = r_train + r_query;
    let s_row = K_READOUT + n_cols;
    assert!(
        s.tables.initialized,
        "Scratch::repack_and_init must be called before forward_raw"
    );

    let Scratch { bufs, work, tables } = s;

    // Stage 1: CellEmbedding -> bufs.x_buf `[R, 4+C, 128]`
    run_cell_embedding(
        weights,
        x_in,
        cat_mask,
        r_train,
        r_total,
        n_cols,
        y_clf,
        y_reg,
        bufs,
        work,
        tables,
    );

    // Stage 2: 4 interleaved (InducedColBlock, RowBlock) layers
    let row_norm_w = read_f32_slice(weights, LAYOUT.row_norm, D_CELL);
    let ip_len = M_IND * D_CELL;
    let g0_stride = (GATE_HIDDEN / 4) * D_HEAD_EMB * 4;
    let g2_stride = (D_HEAD_EMB / 4) * GATE_HIDDEN * 4;

    for layer in 0..L_EMB {
        let ind_pts = &tables.inducing_pts[layer * ip_len..(layer + 1) * ip_len];

        // Precompute col_inducing head-major Q once per layer into bufs.z_buf (`64 KiB`, free during Stage 2)
        project_q_head_major::<D_CELL, H_EMB, D_HEAD_EMB>(
            weights,
            &LAYOUT.col_inducing[layer],
            &SUM_LAYOUT.col_inducing[layer],
            ind_pts,
            M_IND,
            r_train,
            false,
            false,
            Some(&mut bufs.z_buf[..ip_len]),
            work,
            tables,
        );

        // 2a. col_blocks[layer] independently per column c in 0..C
        for c in 0..n_cols {
            for r in 0..r_total {
                let src_off = (r * s_row + K_READOUT + c) * D_CELL;
                bufs.x
                    .load(src_off, &mut bufs.col_in[r * D_CELL..(r + 1) * D_CELL]);
            }
            // H = inducing_block(Q=inducing_points [128,128], KV=col_in[0..r_train])
            run_transformer_block_impl::<D_CELL, H_EMB, D_HEAD_EMB, { 2 * D_CELL }>(
                weights,
                &LAYOUT.col_inducing[layer],
                &SUM_LAYOUT.col_inducing[layer],
                None,
                None,
                ind_pts,
                Some(&bufs.z_buf[..ip_len]),
                &bufs.col_in[..r_train * D_CELL],
                M_IND,
                r_train,
                false,
                &mut bufs.col_h[..ip_len],
                work,
                tables,
            );
            // col_out = output_block(Q=col_in[0..r_total], KV=H[128,128])
            run_transformer_block::<D_CELL>(
                weights,
                &LAYOUT.col_output[layer],
                &SUM_LAYOUT.col_output[layer],
                None,
                None,
                &bufs.col_in[..r_total * D_CELL],
                &bufs.col_h[..ip_len],
                r_total,
                M_IND,
                H_EMB,
                false,
                &mut bufs.col_out[..r_total * D_CELL],
                work,
                tables,
            );
            for r in 0..r_total {
                let dst_off = (r * s_row + K_READOUT + c) * D_CELL;
                bufs.x
                    .store(dst_off, &bufs.col_out[r * D_CELL..(r + 1) * D_CELL]);
            }
        }

        // 2b. row_blocks[layer] batched across rows (0 extra RAM)
        let is_last_emb = layer == L_EMB - 1;
        let g0_slice = &tables.gate0_4out[layer * g0_stride..(layer + 1) * g0_stride];
        let g2_slice = &tables.gate2_4out[layer * g2_stride..(layer + 1) * g2_stride];
        run_row_blocks_batched(
            weights,
            &LAYOUT.row_blocks[layer],
            &SUM_LAYOUT.row_blocks[layer],
            g0_slice,
            g2_slice,
            row_norm_w,
            r_total,
            s_row,
            is_last_emb,
            bufs,
            work,
            tables,
        );
    }

    // Stage 3: ICLBlock target injection into context rows 0..r_train
    if let Some(yc) = y_clf {
        let y_emb = read_u16_slice(weights, LAYOUT.icl_y_w, 10 * D_ICL);
        f16_slice_to_f32(y_emb, &mut bufs.z_next[..10 * D_ICL]);
        for r in 0..r_train {
            let cls = yc[r];
            let emb_row = &bufs.z_next[cls * D_ICL..(cls + 1) * D_ICL];
            add_slice(&mut bufs.z_buf[r * D_ICL..(r + 1) * D_ICL], emb_row);
        }
    } else if let Some(yr) = y_reg {
        let y_lin = read_u16_slice(weights, LAYOUT.icl_y_w, D_ICL);
        f16_slice_to_f32(y_lin, &mut work.y_lin_f32[..D_ICL]);
        for r in 0..r_train {
            add_scaled_slice(
                &mut bufs.z_buf[r * D_ICL..(r + 1) * D_ICL],
                &work.y_lin_f32[..D_ICL],
                yr[r],
            );
        }
    }

    // 12 ICL layers (context-only KV; final layer computes query rows only)
    let mut cur_is_buf = true;
    let z_len = r_total * D_ICL;
    for layer in 0..L_ICL {
        let is_last = layer == L_ICL - 1;
        let (z_cur, z_nxt): (&[f32], &mut [f32]) = if cur_is_buf {
            (&bufs.z_buf[..z_len], &mut bufs.z_next[..z_len])
        } else {
            (&bufs.z_next[..z_len], &mut bufs.z_buf[..z_len])
        };
        if is_last {
            run_transformer_block::<D_ICL>(
                weights,
                &LAYOUT.icl_layers[layer],
                &SUM_LAYOUT.icl_layers[layer],
                None,
                None,
                &z_cur[r_train * D_ICL..z_len],
                &z_cur[..r_train * D_ICL],
                r_query,
                r_train,
                H_ICL,
                false,
                &mut z_nxt[..r_query * D_ICL],
                work,
                tables,
            );
        } else {
            run_transformer_block::<D_ICL>(
                weights,
                &LAYOUT.icl_layers[layer],
                &SUM_LAYOUT.icl_layers[layer],
                None,
                None,
                z_cur,
                &z_cur[..r_train * D_ICL],
                r_total,
                r_train,
                H_ICL,
                false,
                z_nxt,
                work,
                tables,
            );
            cur_is_buf = !cur_is_buf;
        }
    }

    let (z_final, scratch_head): (&[f32], &mut [f32]) = if cur_is_buf {
        (&bufs.z_next[..r_query * D_ICL], &mut bufs.z_buf[..])
    } else {
        (&bufs.z_buf[..r_query * D_ICL], &mut bufs.z_next[..])
    };

    // Stage 4: icl_block.norm + batched head (512 -> 1024 -> OUT_CHANNELS) on query rows 0..r_query
    let icl_norm_w = read_f32_slice(weights, LAYOUT.icl_norm, D_ICL);
    let (h_norm, h_mid_rest) = scratch_head.split_at_mut(r_query * D_ICL);
    let h_mid = &mut h_mid_rest[..r_query * 2 * D_ICL];
    for q in 0..r_query {
        rms_norm_affine(
            &z_final[q * D_ICL..(q + 1) * D_ICL],
            icl_norm_w,
            f32::EPSILON,
            &mut h_norm[q * D_ICL..(q + 1) * D_ICL],
        );
    }
    let head0_b = read_f32_slice(weights, LAYOUT.head0_b, 2 * D_ICL);
    f32_mat_bias_4out::<D_ICL>(
        &tables.head0_4out,
        head0_b,
        2 * D_ICL,
        h_norm,
        r_query,
        h_mid,
        false,
    );
    gelu_inplace(h_mid);
    let head2_b = read_f32_slice(weights, LAYOUT.head2_b, OUT_CHANNELS);
    f32_mat_bias_4out::<{ 2 * D_ICL }>(
        &tables.head2_4out,
        head2_b,
        OUT_CHANNELS,
        h_mid,
        r_query,
        &mut raw_out[..r_query * OUT_CHANNELS],
        false,
    );
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;

    fn write_f32s(buf: &mut [u8], off: usize, vals: &[f32]) {
        for (i, &v) in vals.iter().enumerate() {
            buf[off + i * 4..off + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    fn write_f16_const(buf: &mut [u8], off: usize, len: usize, val: f32) {
        let h = f32_to_f16(val).to_le_bytes();
        for i in 0..len {
            buf[off + i * 2..off + (i + 1) * 2].copy_from_slice(&h);
        }
    }

    fn init_block(buf: &mut [u8], blk: &BlockOffsets, dim: usize, heads: usize) {
        write_f32s(buf, blk.query_norm, &vec![1.0f32; dim]);
        write_f32s(buf, blk.kv_norm, &vec![1.0f32; dim]);
        write_f16_const(buf, blk.qkv_w.scales_off, blk.qkv_w.rows * (blk.qkv_w.cols / 64), 0.01);
        buf[blk.qkv_w.data_off..blk.qkv_w.data_off + blk.qkv_w.rows * blk.qkv_w.cols].fill(1);
        if blk.head_scale != 0 {
            write_f32s(buf, blk.head_scale, &vec![0.5f32; heads]);
        }
        if blk.gate0_w != 0 {
            write_f16_const(buf, blk.gate0_w, GATE_HIDDEN * D_HEAD_EMB, 0.01);
            write_f16_const(buf, blk.gate2_w, D_HEAD_EMB * GATE_HIDDEN, 0.01);
        }
        write_f16_const(buf, blk.out_w.scales_off, blk.out_w.rows * (blk.out_w.cols / 64), 0.01);
        buf[blk.out_w.data_off..blk.out_w.data_off + blk.out_w.rows * blk.out_w.cols].fill(1);
        write_f32s(buf, blk.mlp_norm, &vec![1.0f32; dim]);
        write_f16_const(buf, blk.mlp1_w.scales_off, blk.mlp1_w.rows * (blk.mlp1_w.cols / 64), 0.01);
        buf[blk.mlp1_w.data_off..blk.mlp1_w.data_off + blk.mlp1_w.rows * blk.mlp1_w.cols].fill(1);
        write_f16_const(buf, blk.mlp3_w.scales_off, blk.mlp3_w.rows * (blk.mlp3_w.cols / 64), 0.01);
        buf[blk.mlp3_w.data_off..blk.mlp3_w.data_off + blk.mlp3_w.rows * blk.mlp3_w.cols].fill(1);
    }

    pub fn make_synthetic_weights() -> Vec<u8> {
        let mut w = vec![0u8; ARTIFACT_BYTES];
        w[0..8].copy_from_slice(MAGIC);
        w[8..12].copy_from_slice(&VARIANT_ID.to_le_bytes());

        let freqs: Vec<f32> = (0..G_GROUP * F_FREQ).map(|i| 0.05 * ((i % 7) as f32 + 1.0)).collect();
        write_f32s(&mut w, LAYOUT.num_freq, &freqs);
        write_f32s(&mut w, LAYOUT.cat_freq, &freqs);
        write_f16_const(&mut w, LAYOUT.num_lin_w, D_CELL * 2 * F_FREQ, 0.02);
        write_f16_const(&mut w, LAYOUT.cat_lin_w, D_CELL * 2 * F_FREQ, 0.02);
        write_f16_const(&mut w, LAYOUT.nan_lin_w, D_CELL * G_GROUP, 0.01);
        write_f16_const(&mut w, LAYOUT.readout_token, K_READOUT * D_CELL, 0.05);

        let row_y_elems = if VARIANT_ID == 1 { 10 * D_CELL } else { D_CELL };
        write_f16_const(&mut w, LAYOUT.row_y_w, row_y_elems, 0.03);

        for i in 0..L_EMB {
            write_f16_const(&mut w, LAYOUT.inducing_points[i], M_IND * D_CELL, 0.02);
            init_block(&mut w, &LAYOUT.col_inducing[i], D_CELL, H_EMB);
            init_block(&mut w, &LAYOUT.col_output[i], D_CELL, H_EMB);
            init_block(&mut w, &LAYOUT.row_blocks[i], D_CELL, H_EMB);
        }
        write_f32s(&mut w, LAYOUT.row_norm, &vec![1.0f32; D_CELL]);

        let icl_y_elems = if VARIANT_ID == 1 { 10 * D_ICL } else { D_ICL };
        write_f16_const(&mut w, LAYOUT.icl_y_w, icl_y_elems, 0.03);

        for j in 0..L_ICL {
            init_block(&mut w, &LAYOUT.icl_layers[j], D_ICL, H_ICL);
        }
        write_f32s(&mut w, LAYOUT.icl_norm, &vec![1.0f32; D_ICL]);
        write_f16_const(&mut w, LAYOUT.head0_w, 2 * D_ICL * D_ICL, 0.005);
        write_f16_const(&mut w, LAYOUT.head2_w, OUT_CHANNELS * 2 * D_ICL, 0.005);

        // Non-monotonic head2_b to exercise classification logits & regression quantile sorting
        let head2_b: Vec<f32> = (0..OUT_CHANNELS)
            .map(|c| {
                let s = if c % 2 == 0 { 1.0 } else { -1.0 };
                s * ((OUT_CHANNELS - c) as f32) * 0.01
            })
            .collect();
        write_f32s(&mut w, LAYOUT.head2_b, &head2_b);
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_raw_synthetic_and_scratch_reuse() {
        let mut weights = test_helpers::make_synthetic_weights();
        let mut s = Scratch::new();
        s.repack_and_init(&mut weights);

        // First shape: r_train=6, r_query=2, n_cols=4
        let x1: Vec<f32> = (0..8 * 4).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let cm1 = [false, false, true, false];
        let mut out1_a = vec![0.0f32; 2 * OUT_CHANNELS];
        let mut out1_b = vec![0.0f32; 2 * OUT_CHANNELS];

        #[cfg(feature = "clf")]
        let (yc1, yr1) = (Some([0usize, 1, 2, 0, 1, 2].as_slice()), None);
        #[cfg(all(feature = "reg", not(feature = "clf")))]
        let (yc1, yr1) = (None, Some([-1.0f32, -0.5, 0.0, 0.5, 1.0, 1.5].as_slice()));

        forward_raw(&weights, &x1, &cm1, 6, 2, 4, yc1, yr1, &mut s, &mut out1_a);
        assert!(out1_a.iter().all(|v| v.is_finite()));

        // Second shape on same Scratch: r_train=4, r_query=1, n_cols=2
        let x2: Vec<f32> = (0..5 * 2).map(|i| (i as f32) * 0.2).collect();
        let cm2 = [false, true];
        let mut out2 = vec![0.0f32; 1 * OUT_CHANNELS];

        #[cfg(feature = "clf")]
        let (yc2, yr2) = (Some([0usize, 1, 0, 1].as_slice()), None);
        #[cfg(all(feature = "reg", not(feature = "clf")))]
        let (yc2, yr2) = (None, Some([-0.5f32, 0.0, 0.5, 1.0].as_slice()));

        forward_raw(&weights, &x2, &cm2, 4, 1, 2, yc2, yr2, &mut s, &mut out2);
        assert!(out2.iter().all(|v| v.is_finite()));

        // Repeat first shape on same Scratch: must produce bit-identical deterministic output (no stale residue)
        forward_raw(&weights, &x1, &cm1, 6, 2, 4, yc1, yr1, &mut s, &mut out1_b);
        assert_eq!(out1_a, out1_b, "Scratch reuse produced non-deterministic residue");
    }

    fn unfused_transformer_block_oracle(
        orig_weights: &[u8],
        blk: &BlockOffsets,
        q_in: &[f32],
        kv_in: &[f32],
        q_len: usize,
        kv_len: usize,
        dim: usize,
        num_heads: usize,
        use_rope: bool,
        rope_cos: &[f32],
        rope_sin: &[f32],
    ) -> Vec<f32> {
        let d_head = dim / num_heads;
        let q_norm_w = read_f32_slice(orig_weights, blk.query_norm, dim);
        let kv_norm_w = read_f32_slice(orig_weights, blk.kv_norm, dim);
        let mut norm_tmp = vec![0.0f32; dim];
        let mut q_buf = vec![0.0f32; q_len * dim];
        let mut k_buf = vec![0.0f32; kv_len * dim];
        let mut v_buf = vec![0.0f32; kv_len * dim];

        for i in 0..q_len {
            rms_norm_affine(&q_in[i * dim..(i + 1) * dim], q_norm_w, f32::EPSILON, &mut norm_tmp);
            linear_q8_g64_slice_f32(
                &norm_tmp,
                orig_weights,
                blk.qkv_w,
                blk.qkv_b,
                0,
                dim,
                &mut q_buf[i * dim..(i + 1) * dim],
            );
            if use_rope {
                let ro = i * ROPE_HALF;
                apply_rope_split_half_32_precomp(
                    &mut q_buf[i * dim..(i + 1) * dim],
                    &rope_cos[ro..ro + ROPE_HALF],
                    &rope_sin[ro..ro + ROPE_HALF],
                    num_heads,
                );
            }
            for h in 0..num_heads {
                let hb = i * dim + h * d_head;
                rms_norm_inplace_no_affine(&mut q_buf[hb..hb + d_head], 1e-6);
            }
        }

        if blk.head_scale != 0 {
            let head_scale = read_f32_slice(orig_weights, blk.head_scale, num_heads);
            let log_k = (kv_len.max(1) as f32).ln();
            if blk.gate0_w != 0 {
                let mut g_hid = vec![0.0f32; GATE_HIDDEN];
                let mut g_out = vec![0.0f32; D_HEAD_EMB];
                for i in 0..q_len {
                    for h in 0..num_heads {
                        let hb = i * dim + h * d_head;
                        let qh = &mut q_buf[hb..hb + d_head];
                        linear_f16(
                            qh,
                            orig_weights,
                            blk.gate0_w,
                            Some(blk.gate0_b),
                            GATE_HIDDEN,
                            d_head,
                            &mut g_hid,
                        );
                        for v in g_hid.iter_mut() {
                            *v = gelu_exact(*v);
                        }
                        linear_f16(
                            &g_hid,
                            orig_weights,
                            blk.gate2_w,
                            Some(blk.gate2_b),
                            d_head,
                            GATE_HIDDEN,
                            &mut g_out,
                        );
                        let ls = head_scale[h] * log_k;
                        for d in 0..d_head {
                            qh[d] = qh[d] * ls * (1.0 + g_out[d].tanh());
                        }
                    }
                }
            } else {
                for i in 0..q_len {
                    for h in 0..num_heads {
                        let ls = head_scale[h] * log_k;
                        let hb = i * dim + h * d_head;
                        for d in 0..d_head {
                            q_buf[hb + d] *= ls;
                        }
                    }
                }
            }
        }

        for j in 0..kv_len {
            rms_norm_affine(&kv_in[j * dim..(j + 1) * dim], kv_norm_w, f32::EPSILON, &mut norm_tmp);
            linear_q8_g64_slice_f32(
                &norm_tmp,
                orig_weights,
                blk.qkv_w,
                blk.qkv_b,
                dim,
                dim,
                &mut k_buf[j * dim..(j + 1) * dim],
            );
            linear_q8_g64_slice_f32(
                &norm_tmp,
                orig_weights,
                blk.qkv_w,
                blk.qkv_b,
                2 * dim,
                dim,
                &mut v_buf[j * dim..(j + 1) * dim],
            );
            if use_rope {
                let ro = j * ROPE_HALF;
                apply_rope_split_half_32_precomp(
                    &mut k_buf[j * dim..(j + 1) * dim],
                    &rope_cos[ro..ro + ROPE_HALF],
                    &rope_sin[ro..ro + ROPE_HALF],
                    num_heads,
                );
            }
            for h in 0..num_heads {
                let hb = j * dim + h * d_head;
                rms_norm_inplace_no_affine(&mut k_buf[hb..hb + d_head], 1e-6);
            }
        }

        let scale = 1.0 / (d_head as f32).sqrt();
        let mut attn_out = vec![0.0f32; q_len * dim];
        let mut scores = vec![0.0f32; kv_len];
        for i in 0..q_len {
            for h in 0..num_heads {
                let qb = i * dim + h * d_head;
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..kv_len {
                    let kb = j * dim + h * d_head;
                    let mut dot = 0.0f32;
                    for d in 0..d_head {
                        dot += q_buf[qb + d] * k_buf[kb + d];
                    }
                    let sc = dot * scale;
                    scores[j] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                for j in 0..kv_len {
                    let e = (scores[j] - max_s).exp();
                    scores[j] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp;
                let ob = i * dim + h * d_head;
                for j in 0..kv_len {
                    let p = scores[j] * inv_sum;
                    let vb = j * dim + h * d_head;
                    for d in 0..d_head {
                        attn_out[ob + d] += p * v_buf[vb + d];
                    }
                }
            }
        }

        let mlp_norm_w = read_f32_slice(orig_weights, blk.mlp_norm, dim);
        let mut mlp_h = vec![0.0f32; 2 * dim];
        let mut out = q_in.to_vec();
        for i in 0..q_len {
            let row_out = &mut out[i * dim..(i + 1) * dim];
            linear_q8_g64(&attn_out[i * dim..(i + 1) * dim], orig_weights, blk.out_w, blk.out_b, row_out, true);
            rms_norm_affine(row_out, mlp_norm_w, f32::EPSILON, &mut norm_tmp);
            linear_q8_g64(&norm_tmp, orig_weights, blk.mlp1_w, blk.mlp1_b, &mut mlp_h, false);
            for v in mlp_h.iter_mut() {
                *v = gelu_exact(*v);
            }
            linear_q8_g64(&mlp_h, orig_weights, blk.mlp3_w, blk.mlp3_b, row_out, true);
        }
        out
    }

    #[test]
    fn fused_kv_and_qkv_block_matches_unfused_oracle() {
        let mut orig_weights = test_helpers::make_synthetic_weights();
        // Make query_norm != kv_norm and non-zero biases to verify Q and KV never share QuantTile!
        for d in 0..D_CELL {
            let qn = 0.7 + (d as f32) * 0.01;
            let kvn = 1.6 - (d as f32) * 0.008;
            let rb = &LAYOUT.row_blocks[0];
            orig_weights[rb.query_norm + d * 4..rb.query_norm + (d + 1) * 4]
                .copy_from_slice(&qn.to_le_bytes());
            orig_weights[rb.kv_norm + d * 4..rb.kv_norm + (d + 1) * 4]
                .copy_from_slice(&kvn.to_le_bytes());
            let ci = &LAYOUT.col_inducing[0];
            orig_weights[ci.query_norm + d * 4..ci.query_norm + (d + 1) * 4]
                .copy_from_slice(&qn.to_le_bytes());
            orig_weights[ci.kv_norm + d * 4..ci.kv_norm + (d + 1) * 4]
                .copy_from_slice(&kvn.to_le_bytes());
        }

        let mut repacked = orig_weights.clone();
        let mut s = Scratch::new();
        s.repack_and_init(&mut repacked);

        // 1. ColBlock (q_in != kv_in, distinct query_norm & kv_norm)
        let q_col: Vec<f32> = (0..12 * D_CELL).map(|i| ((i as f32) * 0.13).sin()).collect();
        let kv_col: Vec<f32> = (0..9 * D_CELL).map(|i| ((i as f32) * 0.21).cos()).collect();
        let oracle_col = unfused_transformer_block_oracle(
            &orig_weights,
            &LAYOUT.col_inducing[0],
            &q_col,
            &kv_col,
            12,
            9,
            D_CELL,
            H_EMB,
            false,
            &s.work.rope_cos,
            &s.work.rope_sin,
        );
        let mut out_col = vec![0.0f32; 12 * D_CELL];
        run_transformer_block::<D_CELL>(
            &repacked,
            &LAYOUT.col_inducing[0],
            &SUM_LAYOUT.col_inducing[0],
            None,
            None,
            &q_col,
            &kv_col,
            12,
            9,
            H_EMB,
            false,
            &mut out_col,
            &mut s.work,
            &s.tables,
        );
        for i in 0..out_col.len() {
            assert!(
                (out_col[i] - oracle_col[i]).abs() < 2e-3,
                "ColBlock mismatch at {i}: got {} vs oracle {}",
                out_col[i],
                oracle_col[i]
            );
        }

        // 2. RowBlock with RoPE + GatedLogScale + shared input + distinct query_norm & kv_norm
        let row_in: Vec<f32> = (0..10 * D_CELL).map(|i| ((i as f32) * 0.17).sin() * 1.3).collect();
        let oracle_row = unfused_transformer_block_oracle(
            &orig_weights,
            &LAYOUT.row_blocks[0],
            &row_in,
            &row_in,
            10,
            10,
            D_CELL,
            H_EMB,
            true,
            &s.work.rope_cos,
            &s.work.rope_sin,
        );
        let g0_stride = (GATE_HIDDEN / 4) * D_HEAD_EMB * 4;
        let g2_stride = (D_HEAD_EMB / 4) * GATE_HIDDEN * 4;
        let mut out_row = vec![0.0f32; 10 * D_CELL];
        run_transformer_block::<D_CELL>(
            &repacked,
            &LAYOUT.row_blocks[0],
            &SUM_LAYOUT.row_blocks[0],
            Some(&s.tables.gate0_4out[..g0_stride]),
            Some(&s.tables.gate2_4out[..g2_stride]),
            &row_in,
            &row_in,
            10,
            10,
            H_EMB,
            true,
            &mut out_row,
            &mut s.work,
            &s.tables,
        );
        for i in 0..out_row.len() {
            assert!(
                (out_row[i] - oracle_row[i]).abs() < 2e-3,
                "RowBlock mismatch at {i}: got {} vs oracle {}",
                out_row[i],
                oracle_row[i]
            );
        }
    }

    #[test]
    fn col_inducing_q_cache_and_row_blocks_batched_match_reference() {
        let orig_weights = test_helpers::make_synthetic_weights();
        let mut repacked = orig_weights.clone();
        let mut s = Scratch::new();
        s.repack_and_init(&mut repacked);

        // 1. Precomputed col_inducing Q in z_buf matches non-precomputed run_transformer_block_impl
        let ip_len = M_IND * D_CELL;
        let ind_pts = s.tables.inducing_pts[..ip_len].to_vec();
        let kv_col: Vec<f32> = (0..11 * D_CELL).map(|i| ((i as f32) * 0.17).sin()).collect();
        let mut q_cached = vec![0.0f32; ip_len];
        project_q_head_major::<D_CELL, H_EMB, D_HEAD_EMB>(
            &repacked,
            &LAYOUT.col_inducing[0],
            &SUM_LAYOUT.col_inducing[0],
            &ind_pts,
            M_IND,
            11,
            false,
            false,
            Some(&mut q_cached),
            &mut s.work,
            &s.tables,
        );
        let mut out_cached = vec![0.0f32; ip_len];
        let mut out_uncached = vec![0.0f32; ip_len];
        run_transformer_block_impl::<D_CELL, H_EMB, D_HEAD_EMB, { 2 * D_CELL }>(
            &repacked,
            &LAYOUT.col_inducing[0],
            &SUM_LAYOUT.col_inducing[0],
            None,
            None,
            &ind_pts,
            Some(&q_cached),
            &kv_col,
            M_IND,
            11,
            false,
            &mut out_cached,
            &mut s.work,
            &s.tables,
        );
        run_transformer_block_impl::<D_CELL, H_EMB, D_HEAD_EMB, { 2 * D_CELL }>(
            &repacked,
            &LAYOUT.col_inducing[0],
            &SUM_LAYOUT.col_inducing[0],
            None,
            None,
            &ind_pts,
            None,
            &kv_col,
            M_IND,
            11,
            false,
            &mut out_uncached,
            &mut s.work,
            &s.tables,
        );
        assert_eq!(out_cached, out_uncached);

        // 2. Batched RowBlock matches per-row run_transformer_block (both non-final and is_last_emb)
        let r_total = 7usize;
        let n_cols = 5usize;
        let s_row = K_READOUT + n_cols;
        let mut x_init = vec![0.0f32; r_total * s_row * D_CELL];
        for (i, v) in x_init.iter_mut().enumerate() {
            *v = ((i as f32) * 0.07).cos() * 0.8;
        }
        let g0_stride = (GATE_HIDDEN / 4) * D_HEAD_EMB * 4;
        let g2_stride = (D_HEAD_EMB / 4) * GATE_HIDDEN * 4;
        let g0 = s.tables.gate0_4out[..g0_stride].to_vec();
        let g2 = s.tables.gate2_4out[..g2_stride].to_vec();
        let row_norm_w = read_f32_slice(&repacked, LAYOUT.row_norm, D_CELL).to_vec();

        // Non-final RowBlock
        s.bufs.x.store(0, &x_init);
        let mut x_stored = vec![0.0f32; r_total * s_row * D_CELL];
        s.bufs.x.load(0, &mut x_stored);
        run_row_blocks_batched(
            &repacked,
            &LAYOUT.row_blocks[0],
            &SUM_LAYOUT.row_blocks[0],
            &g0,
            &g2,
            &row_norm_w,
            r_total,
            s_row,
            false,
            &mut s.bufs,
            &mut s.work,
            &s.tables,
        );
        let mut got_nonfinal = vec![0.0f32; r_total * s_row * D_CELL];
        s.bufs.x.load(0, &mut got_nonfinal);
        for r in 0..r_total {
            let row_in = &x_stored[r * s_row * D_CELL..(r + 1) * s_row * D_CELL];
            let mut ref_row = vec![0.0f32; s_row * D_CELL];
            run_transformer_block::<D_CELL>(
                &repacked,
                &LAYOUT.row_blocks[0],
                &SUM_LAYOUT.row_blocks[0],
                Some(&g0),
                Some(&g2),
                row_in,
                row_in,
                s_row,
                s_row,
                H_EMB,
                true,
                &mut ref_row,
                &mut s.work,
                &s.tables,
            );
            for i in 0..s_row * D_CELL {
                let g = got_nonfinal[r * s_row * D_CELL + i];
                let e = if FP16_X_BUF {
                    f16_to_f32(f32_to_f16(ref_row[i]))
                } else {
                    ref_row[i]
                };
                assert!((g - e).abs() <= 1e-4, "RowBlock non-final r={r} i={i}: got={g} ref={e}");
            }
        }

        // Final RowBlock (is_last_emb = true -> z_buf [r_total, 512])
        s.bufs.x.store(0, &x_init);
        run_row_blocks_batched(
            &repacked,
            &LAYOUT.row_blocks[0],
            &SUM_LAYOUT.row_blocks[0],
            &g0,
            &g2,
            &row_norm_w,
            r_total,
            s_row,
            true,
            &mut s.bufs,
            &mut s.work,
            &s.tables,
        );
        for r in 0..r_total {
            let row_in = &x_stored[r * s_row * D_CELL..(r + 1) * s_row * D_CELL];
            let mut ref_q = vec![0.0f32; K_READOUT * D_CELL];
            run_transformer_block::<D_CELL>(
                &repacked,
                &LAYOUT.row_blocks[0],
                &SUM_LAYOUT.row_blocks[0],
                Some(&g0),
                Some(&g2),
                &row_in[..K_READOUT * D_CELL],
                row_in,
                K_READOUT,
                s_row,
                H_EMB,
                true,
                &mut ref_q,
                &mut s.work,
                &s.tables,
            );
            for k in 0..K_READOUT {
                let mut ref_normed = vec![0.0f32; D_CELL];
                rms_norm_affine(
                    &ref_q[k * D_CELL..(k + 1) * D_CELL],
                    &row_norm_w,
                    f32::EPSILON,
                    &mut ref_normed,
                );
                for d in 0..D_CELL {
                    let g = s.bufs.z_buf[r * D_ICL + k * D_CELL + d];
                    let e = ref_normed[d];
                    assert!((g - e).abs() < 1e-5, "RowBlock final r={r} k={k} d={d}: got={g} ref={e}");
                }
            }
        }
    }
}
