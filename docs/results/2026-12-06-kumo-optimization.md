# Kumo-Tabular-Small Single-Worker WASM Optimization & Roofline Report

**Date:** 2026-12-06  
**Branch / Baseline:** `main` (from baseline `1776fb3e1aefd52f4ea1a32de1478d38520e555d` through M3 checkpoint `1e0c00ecbdac11a941434b6831bccaafca62c24d` to final M4/M5 state)  
**Artifact Format:** `KTEDGE01` (`29,172,288 B` `clf` / `31,190,192 B` `reg`; in-place `Q8_BLK4` + `w_scales_f32` repack inside `finish_weights()`)  
**Checkpoints (unchanged, `model/lock-kumo.json` zero diff vs `1776fb3`):** `nvidia/Kumo-Tabular` `v1.0.1` (`3c3e10bbdb590ace29e7026847f92db3c603096d`, `structured-data-models==0.3.0`):
- `small/classifier.pt` — `27,458,266` params, `321` tensors, SHA-256 `1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617` -> `kumo-small-clf.bin` (`29,172,288 B`)
- `small/regressor.pt` — `28,466,231` params, `321` tensors, SHA-256 `fc672f536501d6435603050ac2acea7e46927f7b9ad38366abe048f88e7d423` -> `kumo-small-reg.bin` (`31,190,192 B`)

**Target Hardware / Runtime:** Host `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S` (Zen 5, `16` cores / `32` threads, `48 KiB` L1d/core, `1 MiB` L2/core, `64 MiB` L3), `workerd 2026-12-01` (`1.20261201.1`), `node v24.15.0`, `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `wasm-opt` build `133` (`-O3 -ocimfs 1 --converge`)  
**Reference Receipts:** [`docs/results/2026-12-06-baseline.json`](2026-12-06-baseline.json) (`1776fb3`) & [`docs/results/2026-12-06-optimized.json`](2026-12-06-optimized.json) (`--runs 11`)

---

## 1. Executive Summary

Across Milestones M1–M5, a profiler-guided, MAD-disciplined, and quality-gated optimization campaign on `engine/src/{lib,layout,preprocess,simd,kumo_tabular}.rs` and `scripts/build.sh` (`+simd128,+relaxed-simd`) delivered a **`7.48x` composite speedup** (`-86.63%`) and a **`~24%` peak WASM linear RAM reduction** while preserving exact Gate 0 numerical parity across all `13` locked datasets:

| Metric (`Kumo-Tabular-Small`, 1-Worker `workerd`) | Baseline (`1776fb3`) | Optimized (`2026-12-06-optimized.json`) | Delta / Speedup |
|---|---:|---:|---:|
| **`eval/run.py` `composite_ms`** (`--runs 11`) | `2,827.54 ms` | **`377.99 ms`** | **`7.48x`** (`-86.63%`) |
| **`clf_256x32 -> 8q`** warm p50 (MAD) | `4,294.0 ms` (`159.0`) | **`570.0 ms`** (`2.0`) | **`7.53x`** (`-86.73%`) |
| **`reg_256x32 -> 8q`** warm p50 (MAD) | `4,266.0 ms` (`14.0`) | **`573.0 ms`** (`2.0`) | **`7.45x`** (`-86.57%`) |
| **`clf_512x64 -> 8q` envelope** | `14,333 ms` | **`1,948 ms`** | **`7.36x`** (`-86.41%`) |
| **`reg_512x64 -> 8q` envelope** | `14,665 ms` | **`1,946 ms`** | **`7.54x`** (`-86.73%`) |
| **Peak WASM Linear RAM (`256x32` & `512x64`, `clf`)** | `70,451,200 B` (`67.19 MiB`) | **`53,280,768 B`** (`50.81 MiB`) | **`-24.37%`** (`<= 64 MiB` cap) |
| **Peak WASM Linear RAM (`256x32` & `512x64`, `reg`)** | `78,512,128 B` (`74.88 MiB`) | **`59,637,760 B`** (`56.88 MiB`) | **`-24.04%`** (`<= 80 MiB` cap) |
| **`.wasm` Binary Size (`clf` / `reg`, raw / gz)** | `58,767` / `64,835 B` | **`195,724 B`** (`49,384` gz) / **`198,416 B`** (`50,217` gz) | Specialized unrolled SIMD128 kernels |
| **`HOT_PATH_GS0` (`$__stack_pointer` spills)** | `53` total (`15`/`13` in `predict`) | **`0` hot-path** (`28` `global.set`, `19`/`18` `global.get` cold init/err) | Zero shadow-stack spills in hot code |
| **13-Dataset Parity (`parity_passed = 1`)** | `mean=0.000905`, `max=0.013983`, `brier=+0.000448`, `pinball=-0.0002%` | **`mean=0.000903`, `max=0.013265`, `brier=+0.000451`, `pinball=+0.0003%`, `mase=-0.000147`** | **`0` NaNs, `0` quantile crossings** |
| **Test Suites (`cargo test` & `npm test`)** | `0` Rust / `3/3` Worker | **`30/30` `clf` + `31/31` `reg` (debug & release), `3/3` `npm test`** | All passing, zero synthetic fallback |

**Roofline Acceptance (`2026-12-06T21:08:02Z` User Follow-up):** The original `<= 120 ms` single-Worker target on `256x32 -> 8q` is physically unreachable in single-threaded WASM on Zen 5. Exact compute accounting shows `256x32 -> 8q` requires `19.843B` core Q8+SDPA MACs (`20.54B` total including FP32 `4out` dense layers), and Gate 0 parity mandates 14-bit `2u7` (`2.078B` `i32x4.relaxed_dot_i8x16_i7x16_add_s` + `804.2M` SDPA `f32x4.relaxed_madd`), whose empirically measured **register-only ALU floor on this Zen 5 CPU is `281.01 ms`** (`202.57 ms` `relaxed_dot` + `78.44 ms` `relaxed_madd` with zero memory loads and zero bounds checks). After 33 disciplined autoresearch experiments across 3 full passes (`Pass 2` and `Pass 3` yielded zero keeps), `570–573 ms` (`composite_ms = 377.99 ms`) is the verified single-thread plateau with full numerical parity.

---

## 2. Before / After Latency (`workerd` Local Benchmarks, `--runs 11`)

Measured in local `workerd` (`1.20261201.1`) via `eval/run.py --runs 11 --out docs/results/2026-12-06-optimized.json` (`1` warmup + `11` timed iterations per shape, `8` query rows per request) against the baseline [`docs/results/2026-12-06-baseline.json`](2026-12-06-baseline.json):

| Workload / Shape | Baseline Median (`1776fb3`, MAD) | Optimized Median (Min–Max, MAD) | Peak RAM (Opt) | Speedup / Delta |
|---|---:|---:|---:|---:|
| **`clf_64x16 -> 8q`** | `727.0 ms` (`1.0`) | **`110.0 ms`** (`108.0–111.0`, `1.0`) | `53,280,768 B` (`50.81 MiB`) | **`6.61x`** (`-84.87%`) |
| **`reg_64x16 -> 8q`** | `1,001.0 ms` (`95.0`) | **`111.0 ms`** (`111.0–113.0`, `0.0`) | `59,637,760 B` (`56.88 MiB`) | **`9.02x`** (`-88.91%`) |
| **`clf_128x24 -> 8q`** | `1,867.0 ms` (`35.0`) | **`250.0 ms`** (`247.0–252.0`, `1.0`) | `53,280,768 B` (`50.81 MiB`) | **`7.47x`** (`-86.61%`) |
| **`reg_128x24 -> 8q`** | `1,869.0 ms` (`69.0`) | **`250.0 ms`** (`248.0–251.0`, `1.0`) | `59,637,760 B` (`56.88 MiB`) | **`7.48x`** (`-86.62%`) |
| **`clf_256x32 -> 8q`** | `4,294.0 ms` (`159.0`) | **`570.0 ms`** (`566.0–578.0`, `2.0`) | `53,280,768 B` (`50.81 MiB`) | **`7.53x`** (`-86.73%`) |
| **`reg_256x32 -> 8q`** | `4,266.0 ms` (`14.0`) | **`573.0 ms`** (`569.0–593.0`, `2.0`) | `59,637,760 B` (`56.88 MiB`) | **`7.45x`** (`-86.57%`) |
| **`clf_512x32 -> 8q`** | `8,908.0 ms` (`247.0`) | **`1,155.0 ms`** (`1149.0–1175.0`, `5.0`) | `53,280,768 B` (`50.81 MiB`) | **`7.71x`** (`-87.03%`) |
| **`reg_512x32 -> 8q`** | `8,376.0 ms` (`21.0`) | **`1,153.0 ms`** (`1144.0–1208.0`, `2.0`) | `59,637,760 B` (`56.88 MiB`) | **`7.26x`** (`-86.23%`) |
| **`clf_512x64 -> 8q` (env)** | `14,333 ms` | **`1,948 ms`** | `53,280,768 B` (`50.81 MiB`) | **`7.36x`** (`-86.41%`) |
| **`reg_512x64 -> 8q` (env)** | `14,665 ms` | **`1,946 ms`** | `59,637,760 B` (`56.88 MiB`) | **`7.54x`** (`-86.73%`) |
| **`composite_ms`** | **`2,827.54 ms`** | **`377.99 ms`** | **`59,637,760 B`** (`56.88 MiB`) | **`7.48x`** (`-86.63%`) |

### Milestone-by-Milestone Progression (M0 -> M5)

| Milestone | Key Architectural Change | `composite_ms` | `clf_256x32` (MAD) | `reg_256x32` (MAD) | `512x64` (`clf` / `reg`) | Peak RAM (`clf` / `reg`) | `HOT_PATH_GS0` | `relaxed_dot` / `relaxed_madd` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`1776fb3`)** | Baseline `Q8_G64` `f32`, per-req `Vec` allocs | `2,827.54 ms` | `4,294.0` (`159`) | `4,266.0` (`14`) | `14,333 / 14,665 ms` | `67.19 / 74.88 MiB` | `53` total (`15`/`13` predict) | `0` / `0` |
| **M1 (Track c)** | `EngineState` `SyncCell`, zero-alloc `Scratch`, precomp RoPE, FP16 `x_buf` | `2,700.87 ms` | `4,041.0` (`38`) | `4,134.0` (`33`) | `13,973 / 14,570 ms` | **`46.13 / 48.31 MiB`** | `34 / 36` | `0` / `8` |
| **M2 (Tracks b+e)** | In-place `Q8_BLK4` + `2u7` `QuantTile`, fused `K+V`, `4out` pre-decode | `1,785.37 ms` | `2,934.0` (`32`) | `2,862.0` (`38`) | `11,848 / 11,312 ms` | `49.19 / 55.31 MiB` | `50 / 54` | `1,920` / `752` |
| **M3 (`1e0c00e`, Tracks d+a)** | Head-major SDPA, `4x8` `T=8` GEMM, `w_scales_f32`, SIMD NL, zero-spill | `397.80 ms` | `607.0` (`4`) | `601.0` (`2`) | `1,948 / 2,031 ms` | `50.81 / 56.88 MiB` | **`0`** (`28` total) | `896` / `1,446` (`1,482` reg) |
| **M4 (`exp6`, `m4-eval.json`)** | `wasm-opt -O3 -ocimfs 1 --converge` (`v128>14`: `11 -> 7`) | `380.49 ms` | `575.0` (`1`) | `574.0` (`1`) | `1,940 / 1,945 ms` | `50.81 / 56.88 MiB` | **`0`** (`28` total) | `896` / `1,430` (`1,466` reg) |
| **M5 Final (`--runs 11`)** | Final qualification + doc/comment hygiene (`2026-12-06-optimized.json`) | **`377.99 ms`** | **`570.0` (`2`)** | **`573.0` (`2`)** | **`1,948 / 1,946 ms`** | **`50.81 / 56.88 MiB`** | **`0`** (`28` `gset`, `19`/`18` `gget`) | **`896` / `1,430` (`1,466` reg)** |

*(Note: M1–M3 figures are from `.cache/m{1,2,3}-review-eval.json` (`--runs 7`); M4 from `.cache/m4-eval.json` (`--runs 11`); M5 Final from `docs/results/2026-12-06-optimized.json` (`--runs 11`).)*

---

## 3. Binary Sizes, Artifact Contract, & Memory Envelope

Verified directly on the final `npm run build` outputs and `eval/run.py --runs 11`:

| Artifact / File | Byte Size | `sha256sum` | Notes |
|---|---:|---|---|
| `worker/generated/engine-kumo-clf.wasm` | **`195,724 B`** (`49,384 B` gz) | `5f836974260e091dc47b739c13f48249a8c86cc5560bd64facd3e0173352ab20` | `+simd128,+relaxed-simd`, `wasm-opt -O3 -ocimfs 1 --converge` |
| `worker/generated/engine-kumo-reg.wasm` | **`198,416 B`** (`50,217 B` gz) | `a8acfc969180cfded330148864b069dc730613b57830fa9af39a32825ba488f2` | `+simd128,+relaxed-simd`, `wasm-opt -O3 -ocimfs 1 --converge` |
| `worker/generated/artifact-kumo-clf.json` | `480 B` | `947e0f6a7253fab497bcb9babde8ccc98343ac8076a81118f340d49301e8e848` | `format: KTEDGE01`, `bytes: 29172288` |
| `worker/generated/artifact-kumo-reg.json` | `476 B` | `b22e1f987940b5259a6926b0c710f1d025d7994b36df8f68a3490cefd504bd8b` | `format: KTEDGE01`, `bytes: 31190192` |
| `.cache/artifacts/kumo-small-clf.bin` | `29,172,288 B` | `119fc466cee886d5412739f5201fe4408e8a51399395c16f288a2d2408fe64bc` | Unchanged `KTEDGE01` (`variant_id = 1`, `out_channels = 10`) |
| `.cache/artifacts/kumo-small-reg.bin` | `31,190,192 B` | `47b54596fa29e92b2b3c0ba5936f3cbfb644d6802feed52db7a7a867a04c1437` | Unchanged `KTEDGE01` (`variant_id = 2`, `out_channels = 999`) |

**Memory Envelope & `/health` Invariant:**
- **`/health` and `/healthz` (`tests/worker.test.mjs`)**: Returns HTTP `200` with `0 B` WASM allocated (`instance === null`, `memory` uninstantiated).
- **Flat Warm Linear Memory (`mem_ok = 1`)**: `EngineState` pre-allocates `Scratch`, `PreprocessScratch`, `StateBufs`, `BlockWork`, `PredecodedWeights`, `q8_sum_w`, and `w_scales_f32` once during `finish_weights()`, keeping peak linear RAM completely flat across `64x16` through `512x64`:
  - **`clf` (`64x16` .. `512x64`)**: **`53,280,768 B`** (`50.81 MiB`) — `13.19 MiB` below the `64 MiB` (`256x32`) cap and `29.19 MiB` below the `80 MiB` (`512x64`) cap.
  - **`reg` (`64x16` .. `512x64`)**: **`59,637,760 B`** (`56.88 MiB`) — `7.12 MiB` below the `64 MiB` (`256x32`) cap and `23.12 MiB` below the `80 MiB` (`512x64`) cap.
- **Memory Breakdown Notes**:
  - `FP16_X_BUF = true` stores the `512 * 64 * 128` (`4,194,304` + `64 * 128` padding) cell-embedding tensor in FP16 (`9.56 MiB`, saving `9.56 MiB` vs FP32 `x_buf`).
  - In-place `Q8_BLK4` repack inside `finish_weights()` borrows `z_buf` as a temporary buffer, adding `0 B` extra weight storage.
  - `q8_sum_w` (`i32` per 4-row-blk) adds `~0.80 MiB`, `w_scales_f32` (`f32` per 4-row-blk) adds `~1.59 MiB`, `QuantTile` (`QT_GRP_STRIDE = 576 B` for `TILE = 8`) uses `0.13 MiB`, and pre-decoded FP16->FP32 `4out` panels (`CellEmbedding`, `GatedLogScale`, `head0`, `head2`) account for the `~6.07 MiB` difference between `clf` (`head2`: `1024 -> 10`) and `reg` (`head2`: `1024 -> 999`, plus `reg` Q8 layers vs `clf`).

---

## 4. 13-Dataset Locked Quality Parity (`eval/run.py`, `parity_passed = 1`)

All `13` locked cases from `eval/corpus-lock.json` evaluated against `eval/reference-lock.json` (`structured-data-models==0.3.0` PyTorch FP32) pass every Gate 0 threshold with **`0` NaNs** and **`0` quantile crossings**:

### Aggregate Quality Gates

| Gate Metric | Threshold | Baseline (`1776fb3`) | Optimized (`2026-12-06-optimized.json`) | Status |
|---|---:|---:|---:|---|
| `clf_mean_abs_prob_diff` | `<= 0.005000` | `0.000905` | **`0.000903`** | PASS |
| `clf_max_abs_prob_diff` | `<= 0.025000` | `0.013983` | **`0.013265`** | PASS |
| `clf_core_mean_brier_delta` | *(informational)* | `-0.000280` | **`-0.000272`** | PASS |
| `clf_core_max_brier_delta` | `<= +0.000500` | `+0.000448` | **`+0.000451`** (`0.00045076`) | PASS |
| `reg_core_max_pinball_rel_pct` | `<= +0.2500%` | `-0.0002%` | **`+0.0003%`** (`+0.000296%`) | PASS |
| `reg_core_max_mase_delta` | `<= +0.002000` | `-0.000231` | **`-0.000147`** | PASS |
| Non-finite / Quantile Crossings | `0` / `0` | `0` / `0` | **`0` / `0`** | PASS |

### Full 13-Dataset Breakdown

| Case ID | Task (Group) | Shape (`r_tr x cols -> r_q`) | Baseline (`1776fb3`) Drift & Timing | Optimized (`2026-12-06-optimized.json`) Drift & Timing |
|---|---|---|---|---|
| `graft_mesh_pass_normal` | `clf` (`core`) | `256x30 -> 24` | `mean=0.000759`, `max=0.002149`, `brier=+0.000147` (`4,440 ms`) | `mean=0.000781`, `max=0.002195`, `brier=+0.000142` (**`612 ms`**) |
| `graft_mesh_pass_shifted` | `clf` (`core`) | `256x30 -> 24` | `mean=0.001866`, `max=0.003475`, `brier=-0.000383` (`4,239 ms`) | `mean=0.001760`, `max=0.003385`, `brier=-0.000382` (**`572 ms`**) |
| `graft_revert_risk` | `clf` (`core`) | `256x30 -> 24` | `mean=0.002730`, `max=0.011498`, `brier=+0.000448` (`4,056 ms`) | `mean=0.002765`, `max=0.011738`, `brier=+0.000451` (**`570 ms`**) |
| `public_breast_cancer` | `clf` (`core`) | `256x30 -> 24` | `mean=0.000103`, `max=0.001594`, `brier=+0.000058` (`4,238 ms`) | `mean=0.000135`, `max=0.002346`, `brier=+0.000082` (**`570 ms`**) |
| `public_wine` | `clf` (`core`) | `120x13 -> 24` | `mean=0.000528`, `max=0.008292`, `brier=-0.000757` (`1,262 ms`) | `mean=0.000525`, `max=0.008079`, `brier=-0.000767` (**`176 ms`**) |
| `public_digits_10class` | `clf` (`core`) | `256x64 -> 24` | `mean=0.000236`, `max=0.013983`, `brier=-0.001449` (`7,200 ms`) | `mean=0.000231`, `max=0.013265`, `brier=-0.001396` (**`945 ms`**) |
| `public_iris_3class` | `clf` (`core`) | `120x4 -> 24` | `mean=0.000036`, `max=0.000558`, `brier=-0.000022` (`708 ms`) | `mean=0.000045`, `max=0.000813`, `brier=-0.000035` (**`112 ms`**) |
| `edge_clf_cold_start_25` | `clf` (`edge`) | `25x8 -> 8` | `mean=0.001409`, `max=0.005318`, `brier=+0.000743` (`253 ms`) | `mean=0.001440`, `max=0.005983`, `brier=+0.000867` (**`42 ms`**) |
| `edge_clf_nan_const_unseen_outliers` | `clf` (`edge`) | `48x5 -> 8` | `mean=0.000481`, `max=0.002032`, `brier=+0.000124` (`254 ms`) | `mean=0.000444`, `max=0.001694`, `brier=+0.000116` (**`43 ms`**) |
| `graft_ci_duration_eta` | `reg` (`core`) | `256x15 -> 24` | `pinball=-0.2030%`, `mase=-0.001307` (`2,803 ms`) | `pinball=-0.1598%`, `mase=-0.001294` (**`391 ms`**) |
| `graft_merge_queue_eta` | `reg` (`core`) | `256x12 -> 24` | `pinball=-0.0002%`, `mase=-0.000231` (`2,423 ms`) | `pinball=+0.0003%`, `mase=-0.000147` (**`336 ms`**) |
| `public_diabetes` | `reg` (`core`) | `256x10 -> 24` | `pinball=-0.2731%`, `mase=-0.001863` (`2,136 ms`) | `pinball=-0.2820%`, `mase=-0.001877` (**`314 ms`**) |
| `edge_reg_nan_const_unseen` | `reg` (`edge`) | `48x5 -> 8` | `pinball=+7.6093%`, `mase=+0.000315` (`270 ms`) | `pinball=+1.5326%`, `mase=+0.000103` (**`45 ms`**) |

*(Note: `edge_reg_nan_const_unseen` improved substantially vs baseline (`+7.6093% -> +1.5326%`) because M3 fixed `standardize_regression_y` and intermediate precision, while `core` gates apply to all `core` cases.)*

---

## 5. Hardware Roofline & `281.01 ms` Single-Thread ALU Floor Analysis

### A. Exact `256x32 -> 8q` Compute Accounting (`engine/src/{layout,kumo_tabular,simd}.rs`)

At canonical `256x32 -> 8q` (`r_train = 256`, `r_query = 8`, `r_total = 264`, `n_cols = 32`, `K_READOUT = 4`, `s_row = 36`):

| Stage / Component | Executions / Inference | Precision / Kernel | Tensor Dimensions | Exact MACs | Vector SIMD Ops (`2u7` `rdot` / `f32x4` `rmadd`) |
|---|---:|---|---|---:|---:|
| **`CellEmbedding` (`num_lin`/`cat_lin`)** | `32 cols x 3` (`96`) | FP32 `4out` | `264 x 64 -> 128` | `207,618,048` (`0.208B`) | `51,904,512` `rmadd` |
| **4x `ColBlock.inducing_block` (Q precomp)** | `4` layers (`1`/layer) | `Q8_BLK4` `2u7` | `128 x 128 -> 128` | `8,388,608` (`0.008B`) | `1,048,576` `rdot` |
| **4x `ColBlock.inducing_block` (`KV`, `out`, `mlp1/3`)** | `4 x 32` (`128`) | `Q8_BLK4` `2u7` | KV `256x128->256`, Out `128->128`, MLP `128<->256` | `2,415,919,104` (`2.416B`) | `301,989,888` `rdot` |
| **4x `ColBlock.inducing_block` SDPA** | `128` calls | FP32 HM SDPA | `2 x (4 x 128 x 256 x 32)` | `1,073,741,824` (`1.074B`) | `268,435,456` `rmadd` |
| **4x `ColBlock.output_block` (`Q`, `KV`, `out`, `mlp1/3`)** | `4 x 32` (`128`) | `Q8_BLK4` `2u7` | Q `264x128->128`, KV `128->256`, Out `264->128`, MLP `264x(128<->256)` | `3,858,759,680` (`3.859B`) | `482,344,960` `rdot` |
| **4x `ColBlock.output_block` SDPA** | `128` calls | FP32 HM SDPA | `2 x (4 x 264 x 128 x 32)` | `1,107,296,256` (`1.107B`) | `276,824,064` `rmadd` |
| **4x `RowBlock` (`i<3`: `q=36`; `i=3`: `q=4`) Q8** | `264 x 4` (`1,056`, batched `64`) | `Q8_BLK4` `2u7` | `i<3`: `36x(128->128,256,128,256)+36x(256->128)`; `i=3`: `q=4,kv=36` | `4,152,360,960` (`4.152B`) | `519,045,120` `rdot` |
| **4x `RowBlock` SDPA** | `1,056` calls | FP32 HM SDPA | `i<3`: `2x(4x36x36x32)`; `i=3`: `2x(4x4x36x32)` | `272,498,688` (`0.272B`) | `68,124,672` `rmadd` |
| **4x `RowBlock` `GatedLogScale` (`gate0`+`gate2`)** | `118,272` head-toks | FP32 `4out` | `32 -> 64 -> 32` | `484,442,112` (`0.484B`) | `121,110,528` `rmadd` |
| **12x `ICLBlock` (`i<11`: `q=264`; `i=11`: `q=8`) Q8** | `12` layers | `Q8_BLK4` `2u7` | `i<11`: `264x(512->512,512,1024,512)+256x(512->1024)`; `i=11`: `q=8` | `6,190,792,704` (`6.191B`) | `773,849,088` `rdot` |
| **12x `ICLBlock` SDPA** | `12` layers | FP32 HM SDPA | `i<11`: `2x(8x264x256x64)`; `i=11`: `2x(8x8x256x64)` | `763,363,328` (`0.763B`) | `190,840,832` `rmadd` |
| **`ICLBlock.head` (`head0` + `head2`)** | `1` call (`r_query=8`) | FP32 `4out` | `8 x 512 -> 1024` + `8 x 1024 -> 10` (`clf`) / `999` (`reg`) | `4,276,224` (`clf`) / `12,378,112` (`reg`) | `1,069,056` (`clf`) / `3,094,528` (`reg`) `rmadd` |
| **Roofline Core Subtotal (Q8 + SDPA)** | — | — | `16,626,221,056` Q8 + `3,216,900,096` SDPA | **`19,843,121,152` (`19.843B`)** | **`2,078,277,632` `rdot` + `804,225,024` `rmadd`** |
| **Grand Total (incl. FP32 `4out` Dense)** | — | — | `+696.3M` (`clf`) / `+704.4M` (`reg`) `4out` | **`20.539B` (`clf`) / `20.548B` (`reg`)** | **`2.078B` `rdot` + `978.3M`/`980.3M` `rmadd`** |

Each `i32x4.relaxed_dot_i8x16_i7x16_add_s` computes `16` `i8 * u7` MACs; `2u7` executes `2` passes (`hi` and `lo`), giving `8` effective Q8 MACs per `relaxed_dot` (`16,626,221,056 / 8 = 2,078,277,632`). Each `f32x4.relaxed_madd` executes `4` FP32 MACs (`3,216,900,096 / 4 = 804,225,024` for SDPA).

### B. Why `2u7` Is Mandatory & Why Naive `i8` / `1u7` Failed Parity

1. **WASM `+relaxed-simd` ISA Constraint**: WASM `+relaxed-simd` only provides `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`vpdpbusd` on x86_64 AVX-VNNI), which requires **unsigned 7-bit `[0, 127]`** activations (`i7x16`) multiplied by signed `i8` `[-127, 127]` weights. There is no single-instruction signed `i8 x i8 -> i32` dot product.
2. **Baseline `1776fb3` & M3 `1u7` Parity Failures**:
   - At baseline (`1776fb3`), naive 1-plane dynamic `i8` activation quantization failed Gate 0 parity.
   - In M3, per-64-group `1u7` (`[0, 127]` shifted by `64`, leaving only 6 magnitude bits `[-64, +63]`) was tested empirically via `eval/run.py`:
     - **All-layer `1u7` (`.cache/m3-1u7-eval.json`, `.cache/m3-1u7t4-eval.json`)**: `347.82–350.32 ms` composite (`519–539 ms` `clf_256x32`, `515–524 ms` `reg_256x32`, still `> 4.3x` above `120 ms`) and **failed Gate 0 parity catastrophically (`passed = false`)**: `clf_mean_abs_prob_diff = 0.089229` (`17.8x` over `0.005`), `clf_max_abs_prob_diff = 0.743074` (`29.7x` over `0.025`), `clf_core_max_brier_delta = +0.333946` (`668x` over `+0.0005`), `reg_core_max_pinball_rel_pct = +6.2003%` (vs `+0.25%`), `reg_core_max_mase_delta = +0.008541` (vs `+0.002`).
     - **`ICLBlock`-only `1u7` (`RowEmbedding` kept at `2u7`, `.cache/m3-1u7icl-eval.json`)**: **Still failed parity (`passed = false`)** at `429.90 ms` composite (`645/666 ms` `256x32`): `clf_max_abs_prob_diff = 0.056891`, `clf_core_max_brier_delta = +0.002108`, `reg_core_max_pinball_rel_pct = +2.6432%`, `reg_core_max_mase_delta = +0.006017`.
3. **Why `2u7` Succeeds**: `QuantTile::prepare_u7` (`engine/src/simd.rs`) quantizes to signed 14-bit `[-8191, +8191]` (`128x` finer than `1u7`), shifts `u = clamp(round(x / (max_abs / 8191.0)) + 8192, 0, 16383)`, and packs `hi = u >> 7` and `lo = u & 127` (`[0, 127]`), reconstructed cleanly in `i32` as `(dots_hi << 7) - (sum_w << 13) + dots_lo`.

### C. Zen 5 Register-Only `281.01 ms` Floor & `perf` Hotspot Attribution

Standalone V8 (`node v24.15.0`) WAT microbenchmarks on this Zen 5 host executing the exact `2.078B` `relaxed_dot` + `804.2M` `relaxed_madd` instruction counts (5 warm runs, M3 Challenger verification) established:
- **Register-only `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0` memory loads, `0` bounds checks)**: **`202.57 ms`** (`82.1 GMAC/s` effective Q8).
- **Register-only `f32x4.relaxed_madd` (`0` memory loads)**: **`78.44 ms`**.
- **Combined Register-Only `2u7` ALU Floor**: **`202.57 + 78.44 = 281.01 ms`** (`2.34x > 120 ms`).
- **4x4 vs 4x8 `vpdpbusd` Latency Wall**: L1-resident `4x4` `relaxed_dot` (M2) took **`405.79 ms`** (`452.87 ms` streaming X) due to Zen 5's 4–5 cycle `vpdpbusd` dependency latency; widening to `4x8` (`8` accumulators, `T=8` in M3/M4) saturated both `vpdpbusd` pipes at **`202.91 ms`** (`2.00x`).

Fresh `scripts/profile.sh {clf,reg} 12` (`perf record -F 4000`, `256x32 -> 8q`, avg `590.64 ms` `clf` / `~594 ms` `reg` under perf sampling) + `wasm-dis` explain the remaining `~289–292 ms` above the `281.01 ms` pure-ALU floor on `570–573 ms` wall-clock inference:

| Function Group (`wasm-dis` Verified) | `clf %` (`.cache/profile/clf-top.txt`) | `reg %` (`.cache/profile/reg-top.txt`) | Approx. Time (`~571.5 ms` avg) | Execution Breakdown Beyond Pure Register `rdot`/`rmadd` |
|---|---:|---:|---:|---|
| **`q8_blk4_tile` (`$50, $35, $26, $41, $51, $36`, `v128=14`)** | **`52.23%`** | **`52.25%`** | **`~299 ms`** | `~202.9 ms` `2u7` `vpdpbusd` + L1/L2 loads & V8 WASM bounds checks + `hsum4_i32x4` + `sw_bias` subtract + `f32x4_convert_i32x4` + `w_scales_f32` `rmadd` + `x_scale`/bias epilogue |
| **SDPA (`$93` `qk_1q_4k_32`, `$20/$21` `accum_v_4q_8`, `$94/$91` `softmax_and_accum_v_4q`, `$90` `qk_4q_hm::<64>`)** | **`27.02%`** | **`26.89%`** | **`~154 ms`** | `78.44 ms` pure `rmadd` + 11-op `fast_exp_neg_x4` + `f32x4_pmax` + nonzero compaction + `v_base` indirect gather + `hsum4_f32x4` + K/V loads |
| **`gelu_prepare_qt` (`$13` `<256>`, `$9` `<1024>`, `v128=9`)** | `4.28%` | `4.35%` | `~25 ms` | 2-piece Chebyshev `gelu_x4` (`17` constants) + `max_abs` + `quant64_2u7_simd` (`v128_locals` cut `27 -> 9` by `-O3`) |
| **`f32_4out_tile_range` (`$82` `<64,6>`, `$65` `<32,6>`, `v128=11`)** | `3.88%` | `3.89%` | `~22 ms` | `CellEmbedding` (`207.6M` MACs) + `GatedLogScale` (`484.4M` MACs) + `head0`/`head2` FP32 `4out` dense layers |
| **`rms_norm_prepare_qt<128>` (`$1`, `v128=12`)** | `2.82%` | `2.50%` | `~15 ms` | 4-token `hsum4` + `f32x4_sqrt` + `f32x4_div` + affine norm + `hmax4` + `quant64_2u7_simd` |
| **`GatedLogScale` nonlinearities (`$114/$115` `clf`, `$115/$116` `reg`)** | `2.09%` | `2.04%` | `~12 ms` | SIMD `gelu_x4` (`gelu_inplace`) + `tanh_x4` (`fast_exp_neg_x4` + `f32x4_div`) |
| **`forward_raw` (`$111` `clf` / `$112` `reg`, `v128=5`)** | `1.72%` | `1.67%` | `~10 ms` | Inlined `run_cell_embedding`, `run_row_blocks_batched`, `rms_norm_rope_copy_hm_32`, `rms_norm_no_affine_copy_hm`, FP16 `x_buf` I/O |
| **`QuantTile::prepare_u7` (`$8`, `v128=4`)** | `0.96%` | `0.94%` | `~5 ms` | Standalone activation `max_abs` + `quant64_2u7_simd` (`out_w`, `ICL` projections) |
| **Other `< 0.5%` funcs & `workerd` JS/FFI** | `~5.00%` | `~5.47%` | `~29 ms` | `preprocess_features_into_i32`, `cell_embed_sincos`, `rms_norm_prepare_qt::<512>` + `_tail`, `head0`/`head2`, JS marshaling (`< 0.5 ms`) |

`wasm-dis` verification on both final `.wasm` binaries confirms **`HOT_PATH_GS0 = 0`** across all `21` profiled functions (`> 0.5%` overhead), `TOTAL_GLOBAL_SET = 28` (`global.get $global$0`: `19` `clf`, `18` `reg`, all in cold init/alloc/error paths), `relaxed_dot = 896`, `relaxed_madd = 1,430` (`clf`) / `1,466` (`reg`), and only `7` functions with `v128_locals > 14`.

---

## 6. Kept Optimizations (M1–M4) & 33-Record Autoresearch Ledger Summary

### Kept Optimizations by Milestone

1. **M1 (Track c — Memory & Allocation Elimination, `74.88 -> 48.31 MiB`):**
   - Replaced per-request `Vec` heap allocations with `EngineState` (`SyncCell`) and reusable `PreprocessScratch`, `StateBufs`, `BlockWork`, and `Scratch` buffers while keeping `/health` at `0 B` WASM allocated.
   - Precomputed `(rope_cos, rope_sin)` tables + SIMD `apply_rope_split_half_32_precomp`.
   - Enabled `FP16_X_BUF = true` (`u16` inter-layer `x_buf`, saving `9.56 MiB` at `512x64`).
2. **M2 (Tracks b + e — `Q8_BLK4`, `2u7`, Fused `K+V`, `4out` Pre-decode, `4,294 -> 2,934 ms`):**
   - Repacked `Q8_G64` weights in-place inside `finish_weights()` (borrowing `z_buf`) into `Q8_BLK4` `[OUT/4, IN/64, 64/4, 4_out, 4_in]` + `q8_sum_w`, paired with `QuantTile` `2u7` (`QT_GRP_STRIDE = 576 B`) and `i32x4_relaxed_dot_i8x16_i7x16_add`.
   - Fused `ColBlock` / `ICLBlock` `K+V` (`q8_blk4_mat_kv`) from a single `QuantTile` pass; pre-decoded FP16 dense weights (`CellEmbedding`, `GatedLogScale`, `head0`, `head2` with tail-safe `10`/`999`) to `[OUT/4, IN, 4_out]` FP32 (`f32_mat_bias_4out`).
3. **M3 (Tracks d + a — Head-Major SDPA, `4x8` `T=8`, Zero-Spill Codegen, `2,934 -> 584/572 ms`):**
   - Transposed SDPA to head-major `k_heads`/`v_heads` (`sdpa_heads_hm_to_tm`), implementing `qk_1q_4k_32`, `qk_4q_hm::<64>`, `fast_exp_neg_x4` (11-op polynomial + `pow2` shift), compacted `softmax_and_accum_v_4q`, and `accum_v_4q_8`.
   - Vectorized `gelu_prepare_qt` (2-piece Chebyshev `gelu_x4`), `tanh_x4`, Cody-Waite `cell_embed_sincos`, and `hmax4` + rotating-register `rms_norm_prepare_qt` + outlined `_tail`.
   - Cached `ColBlock.inducing_block` `Q` across columns, batched `RowBlock` across `64`-row chunks (`run_row_blocks_batched`), widened `q8_blk4_tile` to `pair`-outer `4x8` `T=8` (`v128_locals = 14`) with pre-decoded `w_scales_f32`, eliminated all hot-path shadow-stack spills (`HOT_PATH_GS0 = 0`), fixed `standardize_regression_y` `|y|` overflow (`-6`) + `O(1)`-stack heapsort, and added `repacked` idempotency guard on `finish_weights()`.
4. **M4 (Area 4 `exp6` — Binaryen Convergence, `386.89 -> 377.99 ms`):**
   - Switched `scripts/build.sh` from `wasm-opt -Os -ocimfs 1` to `wasm-opt -O3 -ocimfs 1 --converge`, reducing `v128_locals > 14` functions from `11` to `7` (including `gelu_prepare_qt` `27 -> 9`), dropping `256x32` to `570/573 ms` (`composite_ms = 377.99 ms`) with `HOT_PATH_GS0 = 0`.

### M4 33-Record Autoresearch Ledger (`experiments.jsonl`, 3 Passes)

After M3 checkpoint `1e0c00e`, M4 ran `33` MAD-disciplined (`--runs 7`/`11`, `5`-discard anti-thrash) experiments across all 4 optimization areas (`Area 1` SDPA/RoPE, `Area 2` `Q8_BLK4`/tiling, `Area 3` Norms/Nonlinearities/`4out`, `Area 4` Compiler/Codegen):

| `exp_id` | Pass | Area | `composite_ms` | `clf` / `reg` `256x32` (MAD) | Verdict | Hypothesis & Verified Takeaway |
|---|---|---|---:|---:|---|---|
| `exp0` | 0 | Baseline | `424.35` | `589 / 583` (`7/0`) | `baseline_noisy` | `reg_128x24` transient spike (`355` vs `min=276 ms`) |
| `exp0b` | 0 | Baseline | `386.89` | `584 / 572` (`13/1`) | **`baseline`** | Clean `1e0c00e` baseline |
| `exp1` | 1 | Area 2 | `393.47` | `588 / 620` (`1/3`) | `revert` | Hoist `limit` + unify `T=2,3,4,8`; opaque `limit` added branches/GPR pressure |
| `exp2` | 1 | Area 2 | `389.65` | `581 / 587` (`2/4`) | `revert` | Hoist `limit_extra` as 9th param; 9th arg hurt GPRs more than `memory.size` |
| `exp3` | 1 | Area 2 | `398.35` | `601 / 652` (`9/38`) | `revert` | 2x `c+=32` unroll in `q8_blk4_tile`; `v128_locals` jumped `14 -> 18` (XMM spills) |
| `exp4` | 1 | Area 2 | `419.90` | `610 / 576` (`36/4`) | `revert` | `TILE=128`; `264 KiB` `QuantTile` blew L1/L2 (`+0.39 MiB` RAM) |
| `exp5` | 1 | Area 2 | `403.22` | `628 / 604` (`13/15`) | `revert` | `inline(always)` `q8_blk4_mat` -> triggered **5-discard anti-thrash pivot** |
| **`exp6`** | **1** | **Area 4** | **`374.44`** | **`563 / 570` (`0/1`)** | **`keep`** | **`wasm-opt -O3 -ocimfs 1 --converge`: `-12.45 ms` (`v128>14` `11->7`, `HOT_PATH_GS0=0`)** |
| `exp7,7b,7c` | 1 | Area 1 | `379.39–388.64` | `563–574 / 558–597` | `revert` | Transposed `accum_v_4q_8`/`2q_16`: `softmax_and_accum_v_4q` stayed `v128=16` |
| `exp8` | 1 | Area 1 | `387.12` | `590 / 590` (`8/5`) | `revert` | `accum_v_4q_4` (`v128=13`); `2x` call count + 4 FMAs regressed |
| `exp9` | 1 | Area 1 | `453.04` | `666 / 996` (`85/40`) | `revert` | Two-step `softmax_exp_row`; `s0..s3` store/reload pass regressed |
| `exp10` | 1 | Area 1 | `383.12` | `577 / 572` (`3/2`) | `revert` | `qk_2q_4k_32`; inner `j` loop + 16 Q reloads hurt vs pinned `q0..q7` |
| `exp11` | 1 | Area 1 | `379.29` | `568 / 583` (`5/6`) | `revert` | 2-pass `qk_2q_2k_32`; `v128=18/19` spills + `brier_d` crept `0.000451 -> 0.000458` |
| `exp12` | 1 | Area 1 | `388.69` | `587 / 598` (`9/10`) | `revert` | `v128_store64_lane` transpose in `qk_4q_hm`; slower than scalar `extract_lane` |
| `exp13` | 1 | Area 1 | `384.91` | `577 / 576` (`8/4`) | `revert` | Batched 4-head `rms_norm_rope_copy_hm_4x32`; call overhead > inline |
| `exp14` | 1 | Area 3 | `395.13` | `615 / 582` (`6/4`) | `revert` | `TOKENS=8` `4out` + `cnt=96` `GatedLogScale`; GPR pressure + 11x dispatch overhead |
| `exp15` | 1 | Area 3 | `449.25` | `649 / 646` (`18/18`) | `revert` | Non-const tail + 4-tok `rms_norm_prepare_qt<512>` via `8 KiB` `mlp_h` |
| `exp16` | 1 | Area 3 | `397.69` | `603 / 602` (`2/2`) | `revert` | Non-const-generic `rms_norm_prepare_qt_tail`; lost `N=512` constant-folding |
| `exp6b` | 1 | Area 4 | `384.25` | `578 / 580` (`2/2`) | `reanchor` | Clean steady-state re-anchor on kept `exp6` |
| `exp17` | 1 | Area 3 | `390.03` | `586 / 591` (`2/5`) | `revert` | `gelu_row_maxabs` + `quant_row_2u7`; per-token call overhead hurt |
| `exp18` | 2 | Area 2 | `383.45` | `594 / 580` (`12/2`) | `revert` | `t_blk=32` for `IN>=256`; regressed `512x64` (`+40/+72 ms`) from 2x weight reads |
| `exp19` | 2 | Area 2 | `399.15` | `604 / 603` (`3/5`) | `revert` | Unroll `ng==2` in `q8_blk4_tile`; `v128_locals` jumped `14 -> 21` |
| `exp20,20b` | 2 | Area 4 | `379.61` -> `383.34` | `583 / 581` (`2/4`, 11r) | `revert` | `#[inline(never)] run_cell_embedding`; 11-run `exp20b` confirmed within noise |
| `exp21` | 2 | Area 1 | `446.17` | `750 / 672` (`122/32`) | `revert` | Zero-spill `accum_v_4q_8` + packed `vmax`; LLVM hoisted shuffles (`v128=16`) |
| `exp22` | 2 | Area 3 | `383.53` | `576 / 580` (`2/3`) | `revert` | `TOKENS=8` in `4out` alone; regressed `512x32` + `+2.3 KB` `.wasm` |
| `exp23` | 2 | Area 3 | `392.54` | `580 / 637` (`5/18`) | `revert` | `*(1.0/8191.0)` mul in `rms_norm_prepare_qt`; regressed + `brier_d` crept to `0.000453` |
| `exp24` | 3 | Area 2 | `404.76` | `633 / 595` (`13/2`) | `revert` | Interleave `q8_meta` `24 B/blk` (params `8->7`); `*3` stride + unpacking hurt |
| `exp25` | 3 | Area 4 | `403.99` | `593 / 635` (`15/19`) | `revert` | `--reorder-functions --reorder-locals`; degraded V8 TurboFan codegen |
| `exp26` | 3 | Area 1 | `393.00` | `597 / 598` (`0/7`) | `revert` | `qk_4q_hm::<32>` (`4q x 2k`); `-O3` unrolled `j`-loop to `v128=37` locals |
| `exp27` | 3 | Area 3 | `430.46` | `618 / 663` (`16/57`) | `revert` | Cap `4out` at `TOKENS=4`; `1.5x` more tile calls + `$20/$21/$52` still `v128=20` |

*Plateau Stopping Criterion:* Two full consecutive sweeps (`Pass 2` and `Pass 3`) across all 4 areas produced zero MAD-confident improvements -> single-thread Zen 5 plateau confirmed.

---

## 7. Qualification Status & Reproduction Commands

### Verified M5 Checklist
- **Rust Unit Tests (Debug & Release)**:
  - `cargo test --manifest-path engine/Cargo.toml --no-default-features --features clf`: **`30 passed; 0 failed`** (`13.23s` debug, `0.51s` release)
  - `cargo test --manifest-path engine/Cargo.toml --no-default-features --features reg`: **`31 passed; 0 failed`** (`23.16s` debug, `0.87s` release)
- **Worker Integration & Contract Tests (`npm test`)**: **`3 passed; 0 failed`** (`health` `0 B` WASM + missing-weights `503` zero-fallback, `clf` `/predict` + `/predict:batch` + validation `400`s + flat memory, `reg` non-crossing quantiles + invalid quantile `400`).
- **Qualification Suite (`eval/run.py --runs 11 --out docs/results/2026-12-06-optimized.json`)**: **`parity_passed=1`**, **`mem_ok=1`**, **`composite_ms=377.99`**, **`clf_256x32_ms=570.0`**, **`reg_256x32_ms=573.0`**, **`peak_linear_bytes=59,637,760`**.
- **Profiler & Disassembly (`scripts/profile.sh {clf,reg} 12`, `wasm-dis`)**: **`HOT_PATH_GS0 = 0`** across all `21` hot functions (`> 0.5%`), zero stray `jit-*.dump` / `jitted-*.so` / `isolate-*.log` in repo root.
- **Immutable Locks & Wrangler Configs**: `git diff --exit-code 1776fb3 -- eval/corpus-lock.json eval/reference-lock.json model/lock-kumo.json` exited **`0`** (zero diff); `wrangler.clf.toml` and `wrangler.reg.toml` retain `workers_dev = false` and `preview_urls = false`.

### Reproduction Commands

From `/home/pquerna/.t3/projects/kumo-tabular-wasm-autoresearch`:

```sh
# 1. Build clf & reg WASM engines (+simd128,+relaxed-simd + wasm-opt -O3 -ocimfs 1 --converge)
npm run build

# 2. Run Rust unit tests (debug & release, both variants) and workerd handler tests
cargo test --manifest-path engine/Cargo.toml --no-default-features --features clf
cargo test --manifest-path engine/Cargo.toml --no-default-features --features reg
cargo test --manifest-path engine/Cargo.toml --release --no-default-features --features clf
cargo test --manifest-path engine/Cargo.toml --release --no-default-features --features reg
npm test

# 3. Run full 13-dataset quality parity + 11-run workerd benchmark & memory envelope check
.cache/venv/bin/python eval/run.py --runs 11 --out docs/results/2026-12-06-optimized.json

# 4. Profile V8 TurboFan WASM codegen inside workerd
bash scripts/profile.sh clf 12
bash scripts/profile.sh reg 12

# 5. Verify immutable locked corpus, reference, and model lockfiles vs 1776fb3
git diff --exit-code 1776fb3 -- eval/corpus-lock.json eval/reference-lock.json model/lock-kumo.json
```
