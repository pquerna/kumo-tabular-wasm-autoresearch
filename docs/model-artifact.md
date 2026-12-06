# `KTEDGE01` Binary Artifact Specification

`KTEDGE01` is a deterministic, zero-calibration, compile-time-static binary weight format for **NVIDIA `Kumo-Tabular-Small`** (`small/classifier.pt` and `small/regressor.pt`), emitted by [`model/pack_kumo.py`](../model/pack_kumo.py) and verified at compile time via `const _: () = assert!(...)` in [`engine/src/layout.rs`](../engine/src/layout.rs).

## Summary

| Variant | `variant_id` | `out_channels` | Packed Size | Source Checkpoint |
| --- | ---: | ---: | ---: | --- |
| `clf` | `1` | `10` | `29,172,288 B` (`29.17 MB`) | `small/classifier.pt` |
| `reg` | `2` | `999` | `31,190,192 B` (`31.19 MB`) | `small/regressor.pt` |

## Precision Policy (Zero 4-bit)

- **FP32:** All `RMSNorm` weights, `LogScale`/`GatedLogScale` `head_scale`, Fourier frequencies (`num_freq`, `cat_freq`), and all linear biases.
- **FP16:** `CellEmbedding` linear weights (`num_lin`, `cat_lin`, `nan_lin`), `readout_token`, `y_emb`/`y_lin`, `inducing_points`, `GatedLogScale.gate.{0,2}`, and `icl_block.head.{0,2}` (`512→1024→10` or `999`).
- **`Q8_G64` (LS-optimal symmetric int8 + FP16 scale per 64 weights):** All 2D linear weights in `RowEmbedding` (`col_blocks[0..4].{inducing_block,output_block}`, `row_blocks[0..4]`) and `ICLBlock` (`layers[0..12]`).
- **Analytic (0 bytes):** RoPE `inv_freq` (`1.0 / 100_000^(2k/32)`) is computed analytically in Rust.

## Alignment & Header

- Every tensor section begins on a 16-byte boundary (`align16(pos)`), zero-padded.
- Bytes `0..8`: ASCII magic `b"KTEDGE01"`.
- Bytes `8..12`: `variant_id` (`u32` little-endian: `1 = clf`, `2 = reg`).
- Bytes `12..16`: `flags` (`u32` little-endian: `0`).
- Each `Q8_G64` matrix `[rows, cols]` (`cols % 64 == 0`) stores:
  1. `scales`: `[rows, cols / 64]` IEEE-754 binary16 (`<f2`), aligned to 16 B.
  2. `data`: `[rows, cols]` signed `i8`, aligned to 16 B.
