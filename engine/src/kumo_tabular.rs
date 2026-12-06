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

pub struct Scratch {
    /// `[R, 4 + C, 128]` row-embedding state
    pub x_buf: Vec<f32>,
    /// `[R, 512]` ICL state
    pub z_buf: Vec<f32>,
    /// Column-block working buffers
    pub col_in: Vec<f32>,       // `[R, 128]`
    pub col_h: Vec<f32>,        // `[128, 128]`
    pub col_out: Vec<f32>,      // `[R, 128]`
    /// Row-block working buffers
    pub row_out: Vec<f32>,      // `[68, 128]`
    /// Shared attention Q/K/V/scores buffers (sized for max(576*512, 576*128))
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub scores: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub mlp_h: Vec<f32>,
    pub norm_tmp: Vec<f32>,
    pub z_next: Vec<f32>,
}

impl Scratch {
    pub fn new() -> Self {
        Self {
            x_buf: Vec::new(),
            z_buf: Vec::new(),
            col_in: Vec::new(),
            col_h: vec![0.0f32; M_IND * D_CELL],
            col_out: Vec::new(),
            row_out: vec![0.0f32; (K_READOUT + MAX_COLS) * D_CELL],
            q_buf: Vec::new(),
            k_buf: Vec::new(),
            v_buf: Vec::new(),
            scores: Vec::new(),
            attn_out: Vec::new(),
            mlp_h: vec![0.0f32; 2 * D_ICL],
            norm_tmp: vec![0.0f32; D_ICL],
            z_next: Vec::new(),
        }
    }

    fn ensure(&mut self, r_total: usize, n_cols: usize) {
        let s_row = K_READOUT + n_cols;
        let need_x = r_total * s_row * D_CELL;
        if self.x_buf.len() < need_x {
            self.x_buf.resize(need_x, 0.0);
        }
        let need_z = r_total * D_ICL;
        if self.z_buf.len() < need_z {
            self.z_buf.resize(need_z, 0.0);
            self.z_next.resize(need_z, 0.0);
        }
        let need_col = r_total * D_CELL;
        if self.col_in.len() < need_col {
            self.col_in.resize(need_col, 0.0);
            self.col_out.resize(need_col, 0.0);
        }
        let need_qkv = r_total.max(M_IND).max(s_row) * D_ICL;
        if self.q_buf.len() < need_qkv {
            self.q_buf.resize(need_qkv, 0.0);
            self.k_buf.resize(need_qkv, 0.0);
            self.v_buf.resize(need_qkv, 0.0);
            self.attn_out.resize(need_qkv, 0.0);
        }
        let need_scores = r_total.max(M_IND).max(s_row);
        if self.scores.len() < need_scores {
            self.scores.resize(need_scores, 0.0);
        }
    }
}

/// Stage 1: `CellEmbedding` + `readout_token` prepend + context target injection.
pub fn run_cell_embedding(
    weights: &[u8],
    x_in: &[f32],      // `[R, C]`
    cat_mask: &[bool], // `[C]`
    r_train: usize,
    r_total: usize,
    n_cols: usize,
    y_clf: Option<&[usize]>,
    y_reg: Option<&[f32]>,
    x_buf: &mut [f32], // `[R, 4 + C, 128]`
) {
    let s_row = K_READOUT + n_cols;

    // 1. Compute context-only column means and imputed x + missing mask
    let mut imp_mean = [0.0f32; MAX_COLS];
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
        imp_mean[c] = if cnt > 0 { sum / (cnt as f32) } else { 0.0 };
    }

    let num_freq = read_f32_slice(weights, LAYOUT.num_freq, G_GROUP * F_FREQ);
    let cat_freq = read_f32_slice(weights, LAYOUT.cat_freq, G_GROUP * F_FREQ);
    let num_lin_w = read_u16_slice(weights, LAYOUT.num_lin_w, D_CELL * 2 * F_FREQ);
    let num_lin_b = read_f32_slice(weights, LAYOUT.num_lin_b, D_CELL);
    let cat_lin_w = read_u16_slice(weights, LAYOUT.cat_lin_w, D_CELL * 2 * F_FREQ);
    let cat_lin_b = read_f32_slice(weights, LAYOUT.cat_lin_b, D_CELL);
    let nan_lin_w = read_u16_slice(weights, LAYOUT.nan_lin_w, D_CELL * G_GROUP);
    let readout_u16 = read_u16_slice(weights, LAYOUT.readout_token, K_READOUT * D_CELL);

    // Pre-decode readout tokens
    let mut readout_f32 = [0.0f32; K_READOUT * D_CELL];
    for i in 0..(K_READOUT * D_CELL) {
        readout_f32[i] = f16_to_f32(readout_u16[i]);
    }

    // Pre-decode linear weights for CellEmbedding (tiny: 32 KB total)
    let mut num_w = vec![0.0f32; D_CELL * 2 * F_FREQ];
    let mut cat_w = vec![0.0f32; D_CELL * 2 * F_FREQ];
    let mut nan_w = [0.0f32; D_CELL * G_GROUP];
    for i in 0..(D_CELL * 2 * F_FREQ) {
        num_w[i] = f16_to_f32(num_lin_w[i]);
        cat_w[i] = f16_to_f32(cat_lin_w[i]);
    }
    for i in 0..(D_CELL * G_GROUP) {
        nan_w[i] = f16_to_f32(nan_lin_w[i]);
    }

    const SHIFTS: [usize; 3] = [0, 1, 3];
    let mut phi = [0.0f32; 2 * F_FREQ];

    for r in 0..r_total {
        // Prepend K=4 readout tokens
        let row_base = r * s_row * D_CELL;
        x_buf[row_base..row_base + K_READOUT * D_CELL].copy_from_slice(&readout_f32);

        for c in 0..n_cols {
            let dst = &mut x_buf[row_base + (K_READOUT + c) * D_CELL
                ..row_base + (K_READOUT + c + 1) * D_CELL];
            for d in 0..D_CELL {
                dst[d] = 0.0;
            }

            let mut miss_g = [0.0f32; G_GROUP];
            for g in 0..G_GROUP {
                let idx_c = (c + SHIFTS[g]) % n_cols;
                let raw_v = x_in[r * n_cols + idx_c];
                let is_miss = raw_v.is_nan();
                miss_g[g] = if is_miss { 1.0 } else { 0.0 };
                let xv = if is_miss { imp_mean[idx_c] } else { raw_v };
                let is_cat = cat_mask[idx_c];
                let freq = if is_cat {
                    &cat_freq[g * F_FREQ..(g + 1) * F_FREQ]
                } else {
                    &num_freq[g * F_FREQ..(g + 1) * F_FREQ]
                };
                for f in 0..F_FREQ {
                    let ang = xv * freq[f];
                    phi[f] = ang.sin();
                    phi[F_FREQ + f] = ang.cos();
                }
                let w_mat = if is_cat { &cat_w } else { &num_w };
                let b_vec = if is_cat { cat_lin_b } else { num_lin_b };
                for d in 0..D_CELL {
                    let w_row = &w_mat[d * (2 * F_FREQ)..(d + 1) * (2 * F_FREQ)];
                    let mut acc = b_vec[d];
                    for k in 0..(2 * F_FREQ) {
                        acc += w_row[k] * phi[k];
                    }
                    dst[d] += acc;
                }
            }
            // Add nan_lin(missing)
            for d in 0..D_CELL {
                let nb = d * G_GROUP;
                dst[d] += nan_w[nb] * miss_g[0]
                    + nan_w[nb + 1] * miss_g[1]
                    + nan_w[nb + 2] * miss_g[2];
            }
        }
    }

    // Context target injection into feature slots 4..4+C only
    if let Some(yc) = y_clf {
        let y_emb = read_u16_slice(weights, LAYOUT.row_y_w, 10 * D_CELL);
        for r in 0..r_train {
            let cls = yc[r];
            let emb_row = &y_emb[cls * D_CELL..(cls + 1) * D_CELL];
            let mut emb_f32 = [0.0f32; D_CELL];
            for d in 0..D_CELL {
                emb_f32[d] = f16_to_f32(emb_row[d]);
            }
            let row_base = r * s_row * D_CELL;
            for c in 0..n_cols {
                let dst = &mut x_buf[row_base + (K_READOUT + c) * D_CELL
                    ..row_base + (K_READOUT + c + 1) * D_CELL];
                for d in 0..D_CELL {
                    dst[d] += emb_f32[d];
                }
            }
        }
    } else if let Some(yr) = y_reg {
        let y_lin = read_u16_slice(weights, LAYOUT.row_y_w, D_CELL);
        let mut y_lin_f32 = [0.0f32; D_CELL];
        for d in 0..D_CELL {
            y_lin_f32[d] = f16_to_f32(y_lin[d]);
        }
        for r in 0..r_train {
            let yv = yr[r];
            let row_base = r * s_row * D_CELL;
            for c in 0..n_cols {
                let dst = &mut x_buf[row_base + (K_READOUT + c) * D_CELL
                    ..row_base + (K_READOUT + c + 1) * D_CELL];
                for d in 0..D_CELL {
                    dst[d] += y_lin_f32[d] * yv;
                }
            }
        }
    }
}

/// Shared `KumoTabularTransformerBlock(Q, KV)` writing result to `out` (`[q_len, dim]`).
fn run_transformer_block(
    weights: &[u8],
    blk: &BlockOffsets,
    q_in: &[f32],    // `[q_len, dim]`
    kv_in: &[f32],   // `[kv_len, dim]`
    q_len: usize,
    kv_len: usize,
    dim: usize,
    num_heads: usize,
    use_rope: bool,
    out: &mut [f32], // `[q_len, dim]`
    s: &mut Scratch,
) {
    let d_head = dim / num_heads;
    let q_norm_w = read_f32_slice(weights, blk.query_norm, dim);
    let kv_norm_w = read_f32_slice(weights, blk.kv_norm, dim);

    // 1. Project Q = qkv_lin_q(RMSNorm(q_in))
    for i in 0..q_len {
        rms_norm_affine(
            &q_in[i * dim..(i + 1) * dim],
            q_norm_w,
            f32::EPSILON,
            &mut s.norm_tmp[..dim],
        );
        linear_q8_g64_slice_f32(
            &s.norm_tmp[..dim],
            weights,
            blk.qkv_w,
            blk.qkv_b,
            0,
            dim,
            &mut s.q_buf[i * dim..(i + 1) * dim],
        );
        if use_rope {
            apply_rope_split_half_32(&mut s.q_buf[i * dim..(i + 1) * dim], i, num_heads);
        }
        // QK-norm (per-head RMSNorm, eps=1e-6, no affine)
        for h in 0..num_heads {
            let hb = i * dim + h * d_head;
            rms_norm_inplace_no_affine(&mut s.q_buf[hb..hb + d_head], 1e-6);
        }
    }

    // 2. Query scaling (`LogScale` or `GatedLogScale`)
    if blk.head_scale != 0 {
        let head_scale = read_f32_slice(weights, blk.head_scale, num_heads);
        let log_k = (kv_len.max(1) as f32).ln();
        if blk.gate0_w != 0 {
            // GatedLogScale: gate MLP takes UNSCALED q per head!
            let mut g_hid = [0.0f32; GATE_HIDDEN];
            let mut g_out = [0.0f32; D_HEAD_EMB];
            for i in 0..q_len {
                for h in 0..num_heads {
                    let hb = i * dim + h * d_head;
                    let qh = &mut s.q_buf[hb..hb + d_head];
                    linear_f16(
                        qh,
                        weights,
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
                        weights,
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
            // LogScale
            for i in 0..q_len {
                for h in 0..num_heads {
                    let ls = head_scale[h] * log_k;
                    let hb = i * dim + h * d_head;
                    for d in 0..d_head {
                        s.q_buf[hb + d] *= ls;
                    }
                }
            }
        }
    }

    // 3. Project K, V = qkv_lin_{k,v}(RMSNorm(kv_in))
    for j in 0..kv_len {
        rms_norm_affine(
            &kv_in[j * dim..(j + 1) * dim],
            kv_norm_w,
            f32::EPSILON,
            &mut s.norm_tmp[..dim],
        );
        linear_q8_g64_slice_f32(
            &s.norm_tmp[..dim],
            weights,
            blk.qkv_w,
            blk.qkv_b,
            dim,
            dim,
            &mut s.k_buf[j * dim..(j + 1) * dim],
        );
        linear_q8_g64_slice_f32(
            &s.norm_tmp[..dim],
            weights,
            blk.qkv_w,
            blk.qkv_b,
            2 * dim,
            dim,
            &mut s.v_buf[j * dim..(j + 1) * dim],
        );
        if use_rope {
            apply_rope_split_half_32(&mut s.k_buf[j * dim..(j + 1) * dim], j, num_heads);
        }
        for h in 0..num_heads {
            let hb = j * dim + h * d_head;
            rms_norm_inplace_no_affine(&mut s.k_buf[hb..hb + d_head], 1e-6);
        }
    }

    // 4. Scaled Dot-Product Attention
    let scale = 1.0 / (d_head as f32).sqrt();
    for i in 0..q_len {
        for h in 0..num_heads {
            let qb = i * dim + h * d_head;
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..kv_len {
                let kb = j * dim + h * d_head;
                let mut dot = 0.0f32;
                for d in 0..d_head {
                    dot += s.q_buf[qb + d] * s.k_buf[kb + d];
                }
                let sc = dot * scale;
                s.scores[j] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_exp = 0.0f32;
            for j in 0..kv_len {
                let e = (s.scores[j] - max_s).exp();
                s.scores[j] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            let ob = i * dim + h * d_head;
            for d in 0..d_head {
                s.attn_out[ob + d] = 0.0;
            }
            for j in 0..kv_len {
                let p = s.scores[j] * inv_sum;
                let vb = j * dim + h * d_head;
                for d in 0..d_head {
                    s.attn_out[ob + d] += p * s.v_buf[vb + d];
                }
            }
        }
    }

    // 5. Output projection + residual + MLP residual
    let mlp_norm_w = read_f32_slice(weights, blk.mlp_norm, dim);
    let mlp_dim = 2 * dim;
    for i in 0..q_len {
        let row_out = &mut out[i * dim..(i + 1) * dim];
        row_out.copy_from_slice(&q_in[i * dim..(i + 1) * dim]);
        linear_q8_g64(
            &s.attn_out[i * dim..(i + 1) * dim],
            weights,
            blk.out_w,
            blk.out_b,
            row_out,
            true,
        );
        // MLP: y = y + mlp.3(GELU(mlp.1(RMSNorm(y))))
        rms_norm_affine(row_out, mlp_norm_w, f32::EPSILON, &mut s.norm_tmp[..dim]);
        linear_q8_g64(
            &s.norm_tmp[..dim],
            weights,
            blk.mlp1_w,
            blk.mlp1_b,
            &mut s.mlp_h[..mlp_dim],
            false,
        );
        for v in s.mlp_h[..mlp_dim].iter_mut() {
            *v = gelu_exact(*v);
        }
        linear_q8_g64(
            &s.mlp_h[..mlp_dim],
            weights,
            blk.mlp3_w,
            blk.mlp3_b,
            row_out,
            true,
        );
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
    s.ensure(r_total, n_cols);

    // Stage 1: CellEmbedding -> s.x_buf `[R, 4+C, 128]`
    run_cell_embedding(
        weights,
        x_in,
        cat_mask,
        r_train,
        r_total,
        n_cols,
        y_clf,
        y_reg,
        &mut s.x_buf[..r_total * s_row * D_CELL],
    );

    // Stage 2: 4 interleaved (InducedColBlock, RowBlock) layers
    let mut ind_pts = vec![0.0f32; M_IND * D_CELL];
    let mut col_in = vec![0.0f32; r_total * D_CELL];
    let mut col_h = vec![0.0f32; M_IND * D_CELL];
    let mut col_out = vec![0.0f32; r_total * D_CELL];
    let mut row_in = vec![0.0f32; s_row * D_CELL];
    let mut row_out = vec![0.0f32; s_row * D_CELL];

    for layer in 0..L_EMB {
        // Decode inducing points [128, 128] FP16
        let ip_u16 = read_u16_slice(weights, LAYOUT.inducing_points[layer], M_IND * D_CELL);
        for i in 0..(M_IND * D_CELL) {
            ind_pts[i] = f16_to_f32(ip_u16[i]);
        }

        // 2a. col_blocks[layer] independently per column c in 0..C
        for c in 0..n_cols {
            for r in 0..r_total {
                let src = (r * s_row + K_READOUT + c) * D_CELL;
                col_in[r * D_CELL..(r + 1) * D_CELL]
                    .copy_from_slice(&s.x_buf[src..src + D_CELL]);
            }
            // H = inducing_block(Q=inducing_points [128,128], KV=col_in[0..r_train])
            run_transformer_block(
                weights,
                &LAYOUT.col_inducing[layer],
                &ind_pts,
                &col_in[..r_train * D_CELL],
                M_IND,
                r_train,
                D_CELL,
                H_EMB,
                false,
                &mut col_h,
                s,
            );
            // col_out = output_block(Q=col_in[0..r_total], KV=H[128,128])
            run_transformer_block(
                weights,
                &LAYOUT.col_output[layer],
                &col_in[..r_total * D_CELL],
                &col_h,
                r_total,
                M_IND,
                D_CELL,
                H_EMB,
                false,
                &mut col_out,
                s,
            );
            for r in 0..r_total {
                let dst = (r * s_row + K_READOUT + c) * D_CELL;
                s.x_buf[dst..dst + D_CELL]
                    .copy_from_slice(&col_out[r * D_CELL..(r + 1) * D_CELL]);
            }
        }

        // 2b. row_blocks[layer] independently per row r in 0..R
        let is_last_emb = layer == L_EMB - 1;
        let q_len = if is_last_emb { K_READOUT } else { s_row };
        for r in 0..r_total {
            let base = r * s_row * D_CELL;
            row_in.copy_from_slice(&s.x_buf[base..base + s_row * D_CELL]);
            run_transformer_block(
                weights,
                &LAYOUT.row_blocks[layer],
                &row_in[..q_len * D_CELL],
                &row_in,
                q_len,
                s_row,
                D_CELL,
                H_EMB,
                true,
                &mut row_out[..q_len * D_CELL],
                s,
            );
            s.x_buf[base..base + q_len * D_CELL]
                .copy_from_slice(&row_out[..q_len * D_CELL]);
        }
    }

    // row_embedding.norm on [R, 4, 128] -> flatten into z_buf [R, 512]
    let row_norm_w = read_f32_slice(weights, LAYOUT.row_norm, D_CELL);
    for r in 0..r_total {
        let row_base = r * s_row * D_CELL;
        for k in 0..K_READOUT {
            let src = &s.x_buf[row_base + k * D_CELL..row_base + (k + 1) * D_CELL];
            let dst = &mut s.z_buf[r * D_ICL + k * D_CELL..r * D_ICL + (k + 1) * D_CELL];
            rms_norm_affine(src, row_norm_w, f32::EPSILON, dst);
        }
    }

    // Stage 3: ICLBlock target injection into context rows 0..r_train
    if let Some(yc) = y_clf {
        let y_emb = read_u16_slice(weights, LAYOUT.icl_y_w, 10 * D_ICL);
        for r in 0..r_train {
            let cls = yc[r];
            let emb_row = &y_emb[cls * D_ICL..(cls + 1) * D_ICL];
            let dst = &mut s.z_buf[r * D_ICL..(r + 1) * D_ICL];
            for d in 0..D_ICL {
                dst[d] += f16_to_f32(emb_row[d]);
            }
        }
    } else if let Some(yr) = y_reg {
        let y_lin = read_u16_slice(weights, LAYOUT.icl_y_w, D_ICL);
        let mut y_lin_f32 = [0.0f32; D_ICL];
        for d in 0..D_ICL {
            y_lin_f32[d] = f16_to_f32(y_lin[d]);
        }
        for r in 0..r_train {
            let yv = yr[r];
            let dst = &mut s.z_buf[r * D_ICL..(r + 1) * D_ICL];
            for d in 0..D_ICL {
                dst[d] += y_lin_f32[d] * yv;
            }
        }
    }

    // 12 ICL layers (context-only KV; final layer computes query rows only)
    let mut z_cur = vec![0.0f32; r_total * D_ICL];
    let mut z_nxt = vec![0.0f32; r_total * D_ICL];
    z_cur.copy_from_slice(&s.z_buf[..r_total * D_ICL]);

    for layer in 0..L_ICL {
        let is_last = layer == L_ICL - 1;
        if is_last {
            run_transformer_block(
                weights,
                &LAYOUT.icl_layers[layer],
                &z_cur[r_train * D_ICL..r_total * D_ICL],
                &z_cur[..r_train * D_ICL],
                r_query,
                r_train,
                D_ICL,
                H_ICL,
                false,
                &mut z_nxt[..r_query * D_ICL],
                s,
            );
        } else {
            run_transformer_block(
                weights,
                &LAYOUT.icl_layers[layer],
                &z_cur,
                &z_cur[..r_train * D_ICL],
                r_total,
                r_train,
                D_ICL,
                H_ICL,
                false,
                &mut z_nxt,
                s,
            );
            core::mem::swap(&mut z_cur, &mut z_nxt);
        }
    }

    // Stage 4: icl_block.norm + head (512 -> 1024 -> OUT_CHANNELS) on query rows 0..r_query
    let icl_norm_w = read_f32_slice(weights, LAYOUT.icl_norm, D_ICL);
    let mut h_norm = [0.0f32; D_ICL];
    let mut h_mid = [0.0f32; 2 * D_ICL];
    for q in 0..r_query {
        rms_norm_affine(
            &z_nxt[q * D_ICL..(q + 1) * D_ICL],
            icl_norm_w,
            f32::EPSILON,
            &mut h_norm,
        );
        linear_f16(
            &h_norm,
            weights,
            LAYOUT.head0_w,
            Some(LAYOUT.head0_b),
            2 * D_ICL,
            D_ICL,
            &mut h_mid,
        );
        for v in h_mid.iter_mut() {
            *v = gelu_exact(*v);
        }
        linear_f16(
            &h_mid,
            weights,
            LAYOUT.head2_w,
            Some(LAYOUT.head2_b),
            OUT_CHANNELS,
            2 * D_ICL,
            &mut raw_out[q * OUT_CHANNELS..(q + 1) * OUT_CHANNELS],
        );
    }
}
