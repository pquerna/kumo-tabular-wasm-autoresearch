//! Compile-time static byte offsets for the KTEDGE01 artifact format.
//! Must match `model/pack_kumo.py` byte-for-byte.

pub const MAGIC: &[u8; 8] = b"KTEDGE01";

#[cfg(feature = "clf")]
pub const VARIANT_ID: u32 = 1;
#[cfg(feature = "clf")]
pub const OUT_CHANNELS: usize = 10;

#[cfg(all(feature = "reg", not(feature = "clf")))]
pub const VARIANT_ID: u32 = 2;
#[cfg(all(feature = "reg", not(feature = "clf")))]
pub const OUT_CHANNELS: usize = 999;

pub const D_CELL: usize = 128;
pub const H_EMB: usize = 4;
pub const D_HEAD_EMB: usize = 32;
pub const L_EMB: usize = 4;
pub const M_IND: usize = 128;
pub const G_GROUP: usize = 3;
pub const F_FREQ: usize = 32;
pub const K_READOUT: usize = 4;
pub const GATE_HIDDEN: usize = 64;

pub const D_ICL: usize = 512;
pub const H_ICL: usize = 8;
pub const D_HEAD_ICL: usize = 64;
pub const L_ICL: usize = 12;

pub const MAX_CTX_ROWS: usize = 512;
pub const MAX_QRY_ROWS: usize = 64;
pub const MAX_ROWS: usize = MAX_CTX_ROWS + MAX_QRY_ROWS;
pub const MAX_COLS: usize = 64;

#[inline]
pub const fn align16(x: usize) -> usize {
    (x + 15) & !15
}

#[derive(Clone, Copy, Debug)]
pub struct Q8Ref {
    pub scales_off: usize,
    pub data_off: usize,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct BlockOffsets {
    pub query_norm: usize,
    pub kv_norm: usize,
    pub qkv_w: Q8Ref,
    pub qkv_b: usize,
    pub head_scale: usize, // 0 if absent
    pub gate0_w: usize,    // 0 if absent (FP16 [64, 32])
    pub gate0_b: usize,    // 0 if absent (FP32 [64])
    pub gate2_w: usize,    // 0 if absent (FP16 [32, 64])
    pub gate2_b: usize,    // 0 if absent (FP32 [32])
    pub out_w: Q8Ref,
    pub out_b: usize,
    pub mlp_norm: usize,
    pub mlp1_w: Q8Ref,
    pub mlp1_b: usize,
    pub mlp3_w: Q8Ref,
    pub mlp3_b: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub num_freq: usize,
    pub cat_freq: usize,
    pub num_lin_w: usize,
    pub num_lin_b: usize,
    pub cat_lin_w: usize,
    pub cat_lin_b: usize,
    pub nan_lin_w: usize,
    pub readout_token: usize,
    pub row_y_w: usize,

    pub inducing_points: [usize; L_EMB],
    pub col_inducing: [BlockOffsets; L_EMB],
    pub col_output: [BlockOffsets; L_EMB],
    pub row_blocks: [BlockOffsets; L_EMB],
    pub row_norm: usize,

    pub icl_y_w: usize,
    pub icl_layers: [BlockOffsets; L_ICL],
    pub icl_norm: usize,
    pub head0_w: usize,
    pub head0_b: usize,
    pub head2_w: usize,
    pub head2_b: usize,
    pub total_bytes: usize,
}

const fn alloc_f32(pos: usize, count: usize) -> (usize, usize) {
    let start = align16(pos);
    (start, start + count * 4)
}

const fn alloc_f16(pos: usize, count: usize) -> (usize, usize) {
    let start = align16(pos);
    (start, start + count * 2)
}

const fn alloc_q8(pos: usize, rows: usize, cols: usize) -> (Q8Ref, usize) {
    let ng = cols / 64;
    let scales_off = align16(pos);
    let after_scales = scales_off + rows * ng * 2;
    let data_off = align16(after_scales);
    let end = data_off + rows * cols;
    (
        Q8Ref {
            scales_off,
            data_off,
            rows,
            cols,
        },
        end,
    )
}

const fn alloc_block(
    mut pos: usize,
    dim: usize,
    heads: usize,
    has_head_scale: bool,
    has_gate: bool,
) -> (BlockOffsets, usize) {
    let (query_norm, p) = alloc_f32(pos, dim);
    pos = p;
    let (kv_norm, p) = alloc_f32(pos, dim);
    pos = p;
    let (qkv_w, p) = alloc_q8(pos, 3 * dim, dim);
    pos = p;
    let (qkv_b, p) = alloc_f32(pos, 3 * dim);
    pos = p;

    let head_scale = if has_head_scale {
        let (off, p2) = alloc_f32(pos, heads);
        pos = p2;
        off
    } else {
        0
    };

    let (gate0_w, gate0_b, gate2_w, gate2_b) = if has_gate {
        let (g0w, p1) = alloc_f16(pos, GATE_HIDDEN * D_HEAD_EMB);
        let (g0b, p2) = alloc_f32(p1, GATE_HIDDEN);
        let (g2w, p3) = alloc_f16(p2, D_HEAD_EMB * GATE_HIDDEN);
        let (g2b, p4) = alloc_f32(p3, D_HEAD_EMB);
        pos = p4;
        (g0w, g0b, g2w, g2b)
    } else {
        (0, 0, 0, 0)
    };

    let (out_w, p) = alloc_q8(pos, dim, dim);
    pos = p;
    let (out_b, p) = alloc_f32(pos, dim);
    pos = p;
    let (mlp_norm, p) = alloc_f32(pos, dim);
    pos = p;
    let (mlp1_w, p) = alloc_q8(pos, 2 * dim, dim);
    pos = p;
    let (mlp1_b, p) = alloc_f32(pos, 2 * dim);
    pos = p;
    let (mlp3_w, p) = alloc_q8(pos, dim, 2 * dim);
    pos = p;
    let (mlp3_b, p) = alloc_f32(pos, dim);
    pos = p;

    (
        BlockOffsets {
            query_norm,
            kv_norm,
            qkv_w,
            qkv_b,
            head_scale,
            gate0_w,
            gate0_b,
            gate2_w,
            gate2_b,
            out_w,
            out_b,
            mlp_norm,
            mlp1_w,
            mlp1_b,
            mlp3_w,
            mlp3_b,
        },
        pos,
    )
}

const EMPTY_BLOCK: BlockOffsets = BlockOffsets {
    query_norm: 0,
    kv_norm: 0,
    qkv_w: Q8Ref {
        scales_off: 0,
        data_off: 0,
        rows: 0,
        cols: 0,
    },
    qkv_b: 0,
    head_scale: 0,
    gate0_w: 0,
    gate0_b: 0,
    gate2_w: 0,
    gate2_b: 0,
    out_w: Q8Ref {
        scales_off: 0,
        data_off: 0,
        rows: 0,
        cols: 0,
    },
    out_b: 0,
    mlp_norm: 0,
    mlp1_w: Q8Ref {
        scales_off: 0,
        data_off: 0,
        rows: 0,
        cols: 0,
    },
    mlp1_b: 0,
    mlp3_w: Q8Ref {
        scales_off: 0,
        data_off: 0,
        rows: 0,
        cols: 0,
    },
    mlp3_b: 0,
};

const fn compute_layout() -> Layout {
    let mut pos = 16; // 16-byte header
    let (num_freq, p) = alloc_f32(pos, G_GROUP * F_FREQ);
    pos = p;
    let (cat_freq, p) = alloc_f32(pos, G_GROUP * F_FREQ);
    pos = p;
    let (num_lin_w, p) = alloc_f16(pos, D_CELL * 2 * F_FREQ);
    pos = p;
    let (num_lin_b, p) = alloc_f32(pos, D_CELL);
    pos = p;
    let (cat_lin_w, p) = alloc_f16(pos, D_CELL * 2 * F_FREQ);
    pos = p;
    let (cat_lin_b, p) = alloc_f32(pos, D_CELL);
    pos = p;
    let (nan_lin_w, p) = alloc_f16(pos, D_CELL * G_GROUP);
    pos = p;
    let (readout_token, p) = alloc_f16(pos, K_READOUT * D_CELL);
    pos = p;

    let row_y_elems = if VARIANT_ID == 1 { 10 * D_CELL } else { D_CELL };
    let (row_y_w, p) = alloc_f16(pos, row_y_elems);
    pos = p;

    let mut inducing_points = [0usize; L_EMB];
    let mut col_inducing = [EMPTY_BLOCK; L_EMB];
    let mut col_output = [EMPTY_BLOCK; L_EMB];
    let mut row_blocks = [EMPTY_BLOCK; L_EMB];

    let mut i = 0;
    while i < L_EMB {
        let (ip, p1) = alloc_f16(pos, M_IND * D_CELL);
        inducing_points[i] = ip;
        let (ci, p2) = alloc_block(p1, D_CELL, H_EMB, true, false);
        col_inducing[i] = ci;
        let (co, p3) = alloc_block(p2, D_CELL, H_EMB, false, false);
        col_output[i] = co;
        let (rb, p4) = alloc_block(p3, D_CELL, H_EMB, true, true);
        row_blocks[i] = rb;
        pos = p4;
        i += 1;
    }

    let (row_norm, p) = alloc_f32(pos, D_CELL);
    pos = p;

    let icl_y_elems = if VARIANT_ID == 1 { 10 * D_ICL } else { D_ICL };
    let (icl_y_w, p) = alloc_f16(pos, icl_y_elems);
    pos = p;

    let mut icl_layers = [EMPTY_BLOCK; L_ICL];
    let mut j = 0;
    while j < L_ICL {
        let (blk, p1) = alloc_block(pos, D_ICL, H_ICL, true, false);
        icl_layers[j] = blk;
        pos = p1;
        j += 1;
    }

    let (icl_norm, p) = alloc_f32(pos, D_ICL);
    pos = p;
    let (head0_w, p) = alloc_f16(pos, 2 * D_ICL * D_ICL);
    pos = p;
    let (head0_b, p) = alloc_f32(pos, 2 * D_ICL);
    pos = p;
    let (head2_w, p) = alloc_f16(pos, OUT_CHANNELS * 2 * D_ICL);
    pos = p;
    let (head2_b, p) = alloc_f32(pos, OUT_CHANNELS);
    let total_bytes = align16(p);

    Layout {
        num_freq,
        cat_freq,
        num_lin_w,
        num_lin_b,
        cat_lin_w,
        cat_lin_b,
        nan_lin_w,
        readout_token,
        row_y_w,
        inducing_points,
        col_inducing,
        col_output,
        row_blocks,
        row_norm,
        icl_y_w,
        icl_layers,
        icl_norm,
        head0_w,
        head0_b,
        head2_w,
        head2_b,
        total_bytes,
    }
}

pub const LAYOUT: Layout = compute_layout();
pub const ARTIFACT_BYTES: usize = LAYOUT.total_bytes;

#[cfg(feature = "clf")]
const _: () = assert!(ARTIFACT_BYTES == 29_172_288);

#[cfg(all(feature = "reg", not(feature = "clf")))]
const _: () = assert!(ARTIFACT_BYTES == 31_190_192);

#[inline]
pub const fn sw_len(rows: usize, cols: usize) -> usize {
    rows * (cols / 64)
}

#[inline]
pub const fn q8_blk4_bytes(rows: usize, cols: usize) -> usize {
    (rows / 4) * (cols / 64) * 264
}

#[derive(Clone, Copy, Debug)]
pub struct BlockSumOffsets {
    pub qkv_sw: usize,
    pub out_sw: usize,
    pub mlp1_sw: usize,
    pub mlp3_sw: usize,
}

const EMPTY_BLOCK_SUM: BlockSumOffsets = BlockSumOffsets {
    qkv_sw: 0,
    out_sw: 0,
    mlp1_sw: 0,
    mlp3_sw: 0,
};

#[derive(Clone, Copy, Debug)]
pub struct SumLayout {
    pub col_inducing: [BlockSumOffsets; L_EMB],
    pub col_output: [BlockSumOffsets; L_EMB],
    pub row_blocks: [BlockSumOffsets; L_EMB],
    pub icl_layers: [BlockSumOffsets; L_ICL],
    pub total: usize,
}

const fn alloc_block_sum(mut pos: usize, dim: usize) -> (BlockSumOffsets, usize) {
    let qkv_sw = pos;
    pos += sw_len(3 * dim, dim);
    let out_sw = pos;
    pos += sw_len(dim, dim);
    let mlp1_sw = pos;
    pos += sw_len(2 * dim, dim);
    let mlp3_sw = pos;
    pos += sw_len(dim, 2 * dim);
    (
        BlockSumOffsets {
            qkv_sw,
            out_sw,
            mlp1_sw,
            mlp3_sw,
        },
        pos,
    )
}

const fn compute_sum_layout() -> SumLayout {
    let mut pos = 0usize;
    let mut col_inducing = [EMPTY_BLOCK_SUM; L_EMB];
    let mut col_output = [EMPTY_BLOCK_SUM; L_EMB];
    let mut row_blocks = [EMPTY_BLOCK_SUM; L_EMB];

    let mut i = 0;
    while i < L_EMB {
        let (ci, p1) = alloc_block_sum(pos, D_CELL);
        col_inducing[i] = ci;
        let (co, p2) = alloc_block_sum(p1, D_CELL);
        col_output[i] = co;
        let (rb, p3) = alloc_block_sum(p2, D_CELL);
        row_blocks[i] = rb;
        pos = p3;
        i += 1;
    }

    let mut icl_layers = [EMPTY_BLOCK_SUM; L_ICL];
    let mut j = 0;
    while j < L_ICL {
        let (blk, p1) = alloc_block_sum(pos, D_ICL);
        icl_layers[j] = blk;
        pos = p1;
        j += 1;
    }

    SumLayout {
        col_inducing,
        col_output,
        row_blocks,
        icl_layers,
        total: pos,
    }
}

pub const SUM_LAYOUT: SumLayout = compute_sum_layout();
pub const SW_TOTAL: usize = SUM_LAYOUT.total;
const _: () = assert!(SW_TOTAL == 417_792);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_constants_and_variant() {
        #[cfg(feature = "clf")]
        {
            assert_eq!(VARIANT_ID, 1);
            assert_eq!(OUT_CHANNELS, 10);
            assert_eq!(ARTIFACT_BYTES, 29_172_288);
        }
        #[cfg(all(feature = "reg", not(feature = "clf")))]
        {
            assert_eq!(VARIANT_ID, 2);
            assert_eq!(OUT_CHANNELS, 999);
            assert_eq!(ARTIFACT_BYTES, 31_190_192);
        }
        assert_eq!(LAYOUT.total_bytes, ARTIFACT_BYTES);
        assert_eq!(ARTIFACT_BYTES % 16, 0);
    }

    fn check_region(cursor: &mut usize, start: usize, bytes: usize, name: &str) {
        assert_eq!(start % 16, 0, "{name} not 16B aligned: {start}");
        assert!(
            start >= *cursor,
            "{name} overlaps previous region: start={start} < cursor={}",
            *cursor
        );
        let end = start + bytes;
        assert!(
            end <= ARTIFACT_BYTES,
            "{name} exceeds ARTIFACT_BYTES: end={end} > {ARTIFACT_BYTES}"
        );
        *cursor = end;
    }

    fn check_q8(cursor: &mut usize, q: &Q8Ref, exp_rows: usize, exp_cols: usize, name: &str) {
        assert_eq!(q.rows, exp_rows, "{name} rows mismatch");
        assert_eq!(q.cols, exp_cols, "{name} cols mismatch");
        assert_eq!(q.cols % 64, 0, "{name} cols not divisible by 64");
        let ng = q.cols / 64;
        check_region(cursor, q.scales_off, q.rows * ng * 2, &format!("{name}.scales"));
        check_region(cursor, q.data_off, q.rows * q.cols, &format!("{name}.data"));
    }

    fn check_block(
        cursor: &mut usize,
        blk: &BlockOffsets,
        dim: usize,
        heads: usize,
        exp_head_scale: bool,
        exp_gate: bool,
        name: &str,
    ) {
        check_region(cursor, blk.query_norm, dim * 4, &format!("{name}.query_norm"));
        check_region(cursor, blk.kv_norm, dim * 4, &format!("{name}.kv_norm"));
        check_q8(cursor, &blk.qkv_w, 3 * dim, dim, &format!("{name}.qkv_w"));
        check_region(cursor, blk.qkv_b, 3 * dim * 4, &format!("{name}.qkv_b"));
        if exp_head_scale {
            assert_ne!(blk.head_scale, 0, "{name} expected head_scale");
            check_region(cursor, blk.head_scale, heads * 4, &format!("{name}.head_scale"));
        } else {
            assert_eq!(blk.head_scale, 0, "{name} unexpected head_scale");
        }
        if exp_gate {
            assert_ne!(blk.gate0_w, 0, "{name} expected gate0_w");
            assert_ne!(blk.gate0_b, 0, "{name} expected gate0_b");
            assert_ne!(blk.gate2_w, 0, "{name} expected gate2_w");
            assert_ne!(blk.gate2_b, 0, "{name} expected gate2_b");
            check_region(cursor, blk.gate0_w, GATE_HIDDEN * D_HEAD_EMB * 2, &format!("{name}.gate0_w"));
            check_region(cursor, blk.gate0_b, GATE_HIDDEN * 4, &format!("{name}.gate0_b"));
            check_region(cursor, blk.gate2_w, D_HEAD_EMB * GATE_HIDDEN * 2, &format!("{name}.gate2_w"));
            check_region(cursor, blk.gate2_b, D_HEAD_EMB * 4, &format!("{name}.gate2_b"));
        } else {
            assert_eq!(blk.gate0_w, 0, "{name} unexpected gate0_w");
            assert_eq!(blk.gate0_b, 0, "{name} unexpected gate0_b");
            assert_eq!(blk.gate2_w, 0, "{name} unexpected gate2_w");
            assert_eq!(blk.gate2_b, 0, "{name} unexpected gate2_b");
        }
        check_q8(cursor, &blk.out_w, dim, dim, &format!("{name}.out_w"));
        check_region(cursor, blk.out_b, dim * 4, &format!("{name}.out_b"));
        check_region(cursor, blk.mlp_norm, dim * 4, &format!("{name}.mlp_norm"));
        check_q8(cursor, &blk.mlp1_w, 2 * dim, dim, &format!("{name}.mlp1_w"));
        check_region(cursor, blk.mlp1_b, 2 * dim * 4, &format!("{name}.mlp1_b"));
        check_q8(cursor, &blk.mlp3_w, dim, 2 * dim, &format!("{name}.mlp3_w"));
        check_region(cursor, blk.mlp3_b, dim * 4, &format!("{name}.mlp3_b"));
    }

    #[test]
    fn layout_all_offsets_16b_aligned_in_bounds_and_non_overlapping() {
        let mut cursor = 16usize;
        check_region(&mut cursor, LAYOUT.num_freq, G_GROUP * F_FREQ * 4, "num_freq");
        check_region(&mut cursor, LAYOUT.cat_freq, G_GROUP * F_FREQ * 4, "cat_freq");
        check_region(&mut cursor, LAYOUT.num_lin_w, D_CELL * 2 * F_FREQ * 2, "num_lin_w");
        check_region(&mut cursor, LAYOUT.num_lin_b, D_CELL * 4, "num_lin_b");
        check_region(&mut cursor, LAYOUT.cat_lin_w, D_CELL * 2 * F_FREQ * 2, "cat_lin_w");
        check_region(&mut cursor, LAYOUT.cat_lin_b, D_CELL * 4, "cat_lin_b");
        check_region(&mut cursor, LAYOUT.nan_lin_w, D_CELL * G_GROUP * 2, "nan_lin_w");
        check_region(&mut cursor, LAYOUT.readout_token, K_READOUT * D_CELL * 2, "readout_token");

        let row_y_elems = if VARIANT_ID == 1 { 10 * D_CELL } else { D_CELL };
        check_region(&mut cursor, LAYOUT.row_y_w, row_y_elems * 2, "row_y_w");

        for i in 0..L_EMB {
            check_region(&mut cursor, LAYOUT.inducing_points[i], M_IND * D_CELL * 2, &format!("inducing_points[{i}]"));
            check_block(&mut cursor, &LAYOUT.col_inducing[i], D_CELL, H_EMB, true, false, &format!("col_inducing[{i}]"));
            check_block(&mut cursor, &LAYOUT.col_output[i], D_CELL, H_EMB, false, false, &format!("col_output[{i}]"));
            check_block(&mut cursor, &LAYOUT.row_blocks[i], D_CELL, H_EMB, true, true, &format!("row_blocks[{i}]"));
        }

        check_region(&mut cursor, LAYOUT.row_norm, D_CELL * 4, "row_norm");

        let icl_y_elems = if VARIANT_ID == 1 { 10 * D_ICL } else { D_ICL };
        check_region(&mut cursor, LAYOUT.icl_y_w, icl_y_elems * 2, "icl_y_w");

        for j in 0..L_ICL {
            check_block(&mut cursor, &LAYOUT.icl_layers[j], D_ICL, H_ICL, true, false, &format!("icl_layers[{j}]"));
        }

        check_region(&mut cursor, LAYOUT.icl_norm, D_ICL * 4, "icl_norm");
        check_region(&mut cursor, LAYOUT.head0_w, 2 * D_ICL * D_ICL * 2, "head0_w");
        check_region(&mut cursor, LAYOUT.head0_b, 2 * D_ICL * 4, "head0_b");
        check_region(&mut cursor, LAYOUT.head2_w, OUT_CHANNELS * 2 * D_ICL * 2, "head2_w");
        check_region(&mut cursor, LAYOUT.head2_b, OUT_CHANNELS * 4, "head2_b");

        assert_eq!(align16(cursor), ARTIFACT_BYTES);
    }
}
