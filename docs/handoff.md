# Research Plan & Engineering Handoff: `kumo-tabular-wasm-autoresearch`

**Target Repository:** `https://github.com/pquerna/kumo-tabular-wasm-autoresearch`  
**Downstream Consumer:** `graft` / Everstem ([Intelligence RFC 0003](../../docs/rfcs/intelligence/RFC-0003-Small-ML-Inference-Platform.md), [RFC 0004](../../docs/rfcs/intelligence/RFC-0004-Tabular-Outcome-and-Risk-Prediction.md))  
**Architectural Sibling / Playbook:** [`pquerna/chronos-wasm-autoresearch`](https://github.com/pquerna/chronos-wasm-autoresearch/tree/chronos-3) (`chronos-3` branch)  
**Model Selection Evidence:** [`experiments/tabular-model-eval/README.md`](README.md) & [`results.json`](results.json) (27-split head-to-head eval selecting `Kumo-Tabular-Small` over `TabICLv2`)

---

## 1. Mission & Non-Negotiable Goal

Compile **NVIDIA `Kumo-Tabular-Small`** (`small/classifier.pt` 27.46M params + `small/regressor.pt` 28.47M params, `arXiv:2611.23001`) into a specialized, zero-dependency **Rust/WebAssembly SIMD128** inference engine running inside a single **128 MiB Cloudflare Worker** (`workerd`) with:

- **Zero GPUs, zero containers, zero Python at runtime, zero 4-bit quantization.**
- **Zero synthetic/heuristic fallback:** missing weights, invalid inputs, NaN outputs, or runtime errors MUST fail loudly with explicit HTTP 4xx/5xx errors (matching `everstem-chronos` and RFC 0003 Principle #3).
- **One unified Rust/WASM engine (`engine/src/kumo_tabular.rs`)** serving both classification (`<= 10` classes natively; optional ECOC for `> 10` in Phase 2) and regression (all **999 native quantiles** `q001..q999`, returning requested quantiles such as `[0.1, 0.5, 0.9]`).
- **Strictly bounded single-Worker memory (`<= 80 MiB` peak WASM linear RAM)** with `0 B` WASM allocated on `GET /health`.
- **Quantized numerical parity with upstream PyTorch FP32** on a locked corpus of public + `graft`-shaped SDLC tables, driven by an automated `eval/` benchmark loop identical in discipline to `chronos-wasm-autoresearch`.

---

## 2. Provenance, Pinned Checkpoints & Licensing

Do **not** redistribute model weights in git. Fetch, SHA-256 verify, and pack deterministically at build/bootstrap time via `model/pack_kumo.py` + `model/lock-kumo.json`:

| Field | Value |
| --- | --- |
| **Hugging Face Repo** | `nvidia/Kumo-Tabular` |
| **Pinned Revision** | `v1.0.1` *(pin exact commit SHA in `model/lock-kumo.json` on Day 0)* |
| **Reference Library** | `NVIDIA/structured-data-models` (`structured-data-models==0.3.0`, `sdm/models/kumo/tabular/`) |
| **Paper** | *NVIDIA Kumo Tabular: Pushing the Accuracy-Efficiency Frontier for Tabular Prediction* (`arXiv:2611.23001`) |
| **Code License** | `Apache-2.0` (`NVIDIA/structured-data-models`) |
| **Weights License** | `OpenMDW-1.1` (`nvidia/Kumo-Tabular`, commercial-permissive) |
| **Checkpoints** | `small/classifier.pt` (`27,458,266` params, `321` tensors, `109.83 MB` FP32) and `small/regressor.pt` (`28,466,231` params, `321` tensors, `113.86 MB` FP32) |

---

## 3. Exact Model Architecture & Mathematical Specification

Verified directly against `sdm/models/kumo/tabular/{model,cell_embedding,row_embedding,block,icl}.py` and `sdm/nn/{set_transformer,scaling,rms_norm,rope}.py` (`structured-data-models==0.3.0`).

### 3.1 Hyperparameters (`small`)

| Parameter | Value | Notes |
| --- | --- | --- |
| `cell_channels` (`D_cell`) | `128` | Width of `RowEmbedding` |
| `num_embedding_layers` (`L_emb`) | `4` | 4 interleaved `(col_block, row_block)` pairs |
| `num_embedding_heads` (`H_emb`) | `4` | Head dim `d_emb = 32` |
| `num_inducing_points` (`M`) | `128` | Learned inducing points `[128, 128]` per `col_block` |
| `group_size` (`G`) | `3` | Circular feature group shifts `[0, 1, 3]` (`2^g - 1`) |
| `num_frequencies` (`F`) | `32` | Learned Fourier frequencies `[3, 32]` (`2F = 64` sin+cos) |
| `num_readout_tokens` (`K`) | `4` | Prepended per row (`4 × 128 = 512` flattened) |
| `row_project` | `Identity` | `K * D_cell == icl_channels` (`512`) |
| `icl_channels` (`D_icl`) | `512` | Width of `ICLBlock` |
| `num_icl_layers` (`L_icl`) | `12` | Context-only KV cross/self attention |
| `num_icl_heads` (`H_icl`) | `8` | Head dim `d_icl = 64` |
| `num_icl_key_value_heads_for_query` | `None` | Full 8 KV heads in `small` (MHA, no GQA split) |
| `out_channels` | `10` (clf) / `999` (reg) | Classifier logits (`0..C-1`) or regression quantiles (`q001..q999`) |
| `MLP hidden` | `2 * D` | `256` in `RowEmbedding`, `1024` in `ICLBlock`, exact `GELU` (`erf`) |
| `RoPE` (row blocks only) | `split_half`, `theta = 100_000` | `rotary_channels = 32` (`d_emb`), applied **before** QK-RMSNorm |

### 3.2 Pure-Rust Preprocessing Pipeline (Validated `kumo_e1_min`)

Our head-to-head benchmark (`experiments/tabular-model-eval/results.json`) proved that **1-pass (`e = 1`) with minimal pure-Rust preprocessing** (`Standardize + ClipSigma`) matches or beats the full Python default recipe (`PowerTransform` + `RankGaussian`), eliminating sklearn/SciPy complexity from WASM:

Let `R_train` be context rows, `R_query` be query rows (`R = R_train + R_query`), and `C` be columns (`categorical_mask[c] ∈ {false, true}`):

1. **Categorical encoding (if `categorical_mask[c] == true`):**
   - Map distinct observed finite values in context rows `0..R_train` sorted deterministically to dense codes `0.0, 1.0, ..., U-1`. Unseen query categories become `NaN` (handled natively by `CellEmbedding`'s `nan_lin`!).
2. **Drop constant columns:** Drop any column `c` where all finite context values are equal (or all context values are `NaN`). If `C == 0` after dropping, fail with `400 invalid_argument` (never silently fabricate output).
3. **Numerical `Standardize(eps = 1e-6)` in `f64` (fit on context rows `0..R_train` only):**
   - `mean_c = nanmean(x_ctx[:, c])` (if all NaN, `0.0`)
   - `var_c = mean((x_finite - mean_c)^2)` (population variance, dividing by finite count; `0.0` if count == 0)
   - `scale_c = sqrt(var_c) + 1e-6`
   - `x[:, c] = clamp((x[:, c] - mean_c) / scale_c, -100.0, 100.0)` (preserving `NaN`)
4. **Two-stage `ClipSigma(threshold = 4.0, method = "log")` in `f64` (fit on context rows `0..R_train` only):**
   - Pass 1 over finite context values: `m1`, sample std `s1 = max(sqrt(sum((v-m1)^2) / max(n-1, 1)), 1e-6)`. Keep mask `k = finite & (v >= m1 - 4*s1) & (v <= m1 + 4*s1)`.
   - Pass 2 over kept values (if `count(k) > 0`): `m2`, sample std `s2 = max(sqrt(sum((v-m2)^2) / max(n_k-1, 1)), 1e-6)`; else `(m1, s1)`.
   - `lo = m2 - 4*s2`, `hi = m2 + 4*s2`.
   - Transform all rows (preserving `NaN`): `v' = min(max(v, lo - ln(1 + |v|)), hi + ln(1 + |v|))`, then cast to `f32`.
5. **Target preprocessing (fit on `y_train` `0..R_train`):**
   - **Classification:** Map sorted unique labels to `0..n_classes-1` (`2 <= n_classes <= 10`). Reject `< 2` or `> 10` (until Phase 2 ECOC) with `400`.
   - **Regression (`Standardize(eps = 0.0)` in `f64`):** `y_mean = mean(y_train)`, `y_std = sqrt(mean((y_train - y_mean)^2))` (if constant, `y_std = 1.0`). Normalized `y_norm = (y_train - y_mean) / y_std` (`f32`).
   - **Regression inverse transform on output:** Sort all 999 predicted quantiles ascending (`SortQuantiles`, guaranteeing non-crossing!), then `q_orig = q_sorted * y_std + y_mean`, then slice requested quantiles.

*(Note: Phase 2 can optionally add `RankGaussian` / `PowerTransform` + `e = 2..4` column-shuffle TTA behind `"mode": "accurate"`, mirroring `chronos-3`'s `"mode": "fast" | "accurate"` flag!)*

### 3.3 Exact Forward Pass Equations

#### Stage 1: `CellEmbedding` (`[R, C] → [R, C, 128]`)
1. Record boolean `missing[r, c] = x[r, c].is_nan()`.
2. Compute context-only column mean `imp[c] = nanmean(x[0..R_train, c])` (fallback `0.0` if all-NaN), and replace NaNs: `x_imp[r, c] = missing[r, c] ? imp[c] : x[r, c]`.
3. **Circular feature grouping (`G = 3`):** For column `c ∈ 0..C`, group indices are `idx(c, g) = (c + (2^g - 1)) % C`, i.e., `g = 0 → c`, `g = 1 → (c + 1) % C`, `g = 2 → (c + 3) % C`.
4. **Fourier projection:** For each `(r, c, g)`:
   - Let `is_cat = categorical_mask[idx(c, g)]`.
   - `freq_vec = is_cat ? cat_freq[g, 0..32] : num_freq[g, 0..32]` (NOTE: NO `2*pi` multiplier; multiply raw `x_imp[r, idx(c, g)] * freq_vec` in `f32`).
   - `phi = [sin(x * freq_vec), cos(x * freq_vec)]` (`64` floats).
   - Accumulate across `g ∈ {0, 1, 2}`:
     `out[r, c] = sum_g (W_{is_cat} @ phi_g + b_{is_cat}) + nan_lin @ [missing(r, idx(c,0)), missing(r, idx(c,1)), missing(r, idx(c,2))]`
   - *Important subtlety verified from `cell_embedding.py:130`:* `bias` is summed across all `G = 3` group members!
5. Prepend `K = 4` learned `readout_token`s (`[4, 128]`) to every row → buffer `X` of shape `[R, 4 + C, 128]`.
6. **Context target injection:** For `r ∈ 0..R_train`, add `y_emb[y[r]]` (clf) or `y_lin * y_norm[r]` (reg) to ALL `C` feature slots `X[r, 4..4+C, :]` (NOT to readout slots `0..4`).

#### Stage 2: 4 Interleaved `(InducedColBlock, RowBlock)` Layers (`D = 128, H = 4, d_head = 32`)

Shared `KumoTabularTransformerBlock(Q, KV, query_scaling, rope)`:
- Pre-norms: `qn = RMSNorm(Q, weight, eps=f32::EPSILON)`, `kvn = RMSNorm(KV, weight, eps=f32::EPSILON)`. *(Note: `torch.nn.RMSNorm(eps=None)` defaults to `f32::EPSILON ≈ 1.1920929e-7`!)*
- Projections: `q = qkv_lin_q(qn)`, `k = qkv_lin_k(kvn)`, `v = qkv_lin_v(kvn)` (split out of fused `qkv_lin: 128 → 384`, or `512 → 1536` in ICL).
- Optional `RoPE(split_half, theta=100_000)` on `q` and `k` (row blocks only), applied **before** QK-norm!
- QK-norm: `q = RMSNorm(q, eps=1e-6, no_affine)`, `k = RMSNorm(k, eps=1e-6, no_affine)`.
- Optional `query_scaling(q, key_len)`:
  - `LogScale`: `q[s, h, :] *= head_scale[h] * ln(max(key_len, 1))`
  - `GatedLogScale`: `q_s = LogScale(q, key_len); q_out = q_s * (1.0 + tanh(Linear_2(GELU(Linear_1(q)))))` *(note: gate MLP takes the **unscaled** `q`, verified in `scaling.py:240`!)*
- Standard scaled dot-product attention (`scale = 1 / sqrt(d_head)`), `out_lin`, residual add: `y = Q + out_lin(SDPA(q, k, v))`.
- MLP residual: `y = y + Linear_2(GELU(Linear_1(RMSNorm(y))))`.

For each layer `i ∈ 0..4`:
1. **`col_blocks[i]` (Induced Set Attention, independently per column `c ∈ 0..C`, over slots `X[:, 4+c, :]`):**
   - `H = inducing_block(Q = inducing_points [128, 128], KV = X[0..R_train, 4+c, :], query_scaling = LogScale(key_len = R_train), rope = None)` → `[128, 128]`.
   - `X[:, 4+c, :] = output_block(Q = X[0..R, 4+c, :], KV = H [128, 128], query_scaling = None, rope = None)` → `[R, 128]`.
   - **Memory win:** Columns `0..C` are completely independent! Process one column (or tile of 4 columns) at a time reusing one tiny scratch buffer!
2. **`row_blocks[i]` (independently per row `r ∈ 0..R`, over all `S = 4 + C` tokens `X[r, :, :]`):**
   - For `i < 3`: `Q = X[r, 0..S, :]`, `KV = X[r, 0..S, :]`, `query_scaling = GatedLogScale(key_len = S)`, `rope = split_half(100_000)`.
   - For `i == 3` (final layer): **`Q = X[r, 0..4, :]` only** (`4` readout tokens attending to `KV = X[r, 0..S, :]`)!
   - **Memory win:** Rows `0..R` are completely independent! Process one row (or small row tile) at a time!

After layer 3: Apply `row_embedding.norm` (`RMSNorm(128)`) to `[R, 4, 128]` and flatten to **`Z` of shape `[R, 512]`**.

#### Stage 3: `ICLBlock` (12 Layers, `D = 512, H = 8, d_head = 64`)
1. **Context target injection:** Add `icl_block.y_emb[y[r]]` (clf) or `icl_block.y_lin * y_norm[r]` (reg) to `Z[0..R_train, :]`.
2. For `i ∈ 0..12`:
   - `KV = Z[0..R_train, :]` (query rows **never** enter KV!).
   - `Q = (i == 11) ? Z[R_train..R, :] : Z[0..R, :]` (final layer computes query rows only!).
   - `Z_out = layers[i](Q, KV, query_scaling = LogScale(key_len = R_train), rope = None)`.
3. **Output head (query rows `0..R_query` only):**
   - `h = GELU(head_0(RMSNorm(Z_query)))` (`512 → 1024`)
   - `logits_or_q = head_2(h)` (`1024 → 10` clf, or `1024 → 999` reg)
   - Classification: slice `0..n_classes` and apply `softmax`.
   - Regression: sort all 999 quantiles ascending, invert `Standardize`, slice requested quantiles.

---

## 4. Artifact Format (`KTEDGE01`) & Memory Budget (`<= 80 MiB` Peak)

Mirror `chronos-wasm-autoresearch`'s `C3EDGE01` compile-time static layout (`const usize` offsets verified by `const _: () = assert!(...)`):

| Component | Quantization | Est. Size (Clf) | Est. Size (Reg) | Why |
| --- | --- | ---: | ---: | --- |
| Header (`16 B`: `b"KTEDGE01"` + `variant_id` + `flags`) | Raw | 16 B | 16 B | Variant `1 = small-clf`, `2 = small-reg` |
| `CellEmbedding` (`num_freq`, `cat_freq`, `num_lin`, `cat_lin`, `nan_lin`), `y_emb`/`y_lin`, `readout_token`, `inducing_points` | **FP16** weights / **FP32** freqs & biases | ~0.22 MB | ~0.22 MB | Eliminates single-row Q8 outlier (`0.239` → `<0.01`) at negligible RAM cost |
| `RowEmbedding` 4 × (`col_blocks` + `row_blocks`) linear weights (`qkv_lin`, `out_lin`, `mlp.1`, `mlp.3`, `gate`) | **`Q8_G64`** (signed int8, `f16` scale / 64 weights = `66 B/group`) | ~1.58 MB | ~1.58 MB | Zero 4-bit anywhere; closed-form LS packing |
| `ICLBlock` 12 × transformer linear weights (`qkv_lin`, `out_lin`, `mlp.1`, `mlp.3`) | **`Q8_G64`** | ~25.95 MB | ~25.95 MB | 92% of total model params |
| `ICLBlock.head` (`512→1024→10` or `512→1024→999`) | **FP16** weights / **FP32** biases | ~1.07 MB | ~3.09 MB | Preserves exact tail-quantile & probability precision |
| All `RMSNorm` weights, `LogScale` / `GatedLogScale` `head_scale`, biases | **FP32** | ~0.25 MB | ~0.26 MB | Tiny & precision-sensitive |
| **Total Static Artifact (`KTEDGE01`)** | — | **~29.1 MB** | **~31.1 MB** | Fits 128 MiB Worker with **~97 MB** headroom! |

### Activation & Scratch Arena Budget (at Max `R = 520` (`512` ctx + `8` query), `C = 64`)
- Main row-embedding tensor `X`: `520 × 68 × 128 × 4 B` = **`18.1 MB`** (and only `4.7 MB` at canonical `256 × 32`!).
  - *Optimization lever for autoresearch:* Storing `X` in `FP16` between layers cuts `X` in half (`9.0 MB` at `512×64`, `2.3 MB` at `256×32`) with negligible drift!
- `col_block` tiled scratch (1 column at a time): `520 × 128 × 4 B` + `[128 × 520]` scores = **`< 1.0 MB`**.
- `row_block` tiled scratch (1 row at a time): `68 × 128 × 4 B` + `[4 × 68 × 68]` scores = **`< 0.3 MB`**.
- `ICLBlock` state `Z`: `520 × 512 × 4 B` = **`1.06 MB`**; tiled QKV + attention scores (`[8 × 32 × 512]` for `TILE_Q = 32`) = **`< 2.0 MB`**.
- **Projected Peak WASM Linear Memory (including ~31 MB weights + ~18 MB scratch + 2 MB code/stack):**
  - Canonical `256 × 32`: **`~42–46 MiB`** (less than half the `96 MiB` RFC 0003 ceiling!)
  - Max `512 × 64`: **`~54–62 MiB`** (`~66–74 MiB` below Cloudflare's 128 MiB cap!)

---

## 5. Worker HTTP API Contract (for `graft` Integration)

Match [`workers/chronos/src/handler.mjs`](../../workers/chronos/src/handler.mjs) conventions so `graft-intelligence` and `graft-ops-*` plug in cleanly via Service Bindings (`KUMO_TABULAR_CLF` / `KUMO_TABULAR_REG`, or unified `TABULAR` binding):

- **`GET /health`, `GET /healthz`**: Liveness probe (`0 B` WASM allocated).
- **`POST /predict`**:
  ```json
  {
    "task": "classification",
    "columns": [
      { "name": "files_changed", "type": "numerical" },
      { "name": "actor_kind", "type": "categorical" }
    ],
    "context_x": [[12, "agent"], [3, "human"]],
    "context_y": [1, 0],
    "query_x": [[48, "agent"]],
    "quantiles": [0.1, 0.5, 0.9],
    "mode": "fast"
  }
  ```
  - Classification response: `{"classes": [0, 1], "probabilities": [[0.21, 0.79]], "timing_ms": ...}`
  - Regression response: `{"quantiles": [0.1, 0.5, 0.9], "values": [[84.2, 138.5, 241.0]], "timing_ms": ...}`
- **`POST /predict:batch`**: Sequential batch of up to `16` requests inside one warm isolate (eliminating per-request isolate cold-load overhead for `graft-intelligence` Queue/Cron consumers).
- **Hard input limits & fail-loud validation:**
  - `1 <= context_rows <= 512`, `1 <= query_rows <= 64`, `1 <= columns <= 64`, max request body `2 MiB`, `workers_dev = false` (internal Service Binding only).
  - Reject malformed JSON, unknown fields, non-finite `context_y`, or invalid `quantiles` with `400`; missing/corrupt R2 weights return `503` (zero fallback).

---

## 6. Repository Layout (Mirroring `chronos-wasm-autoresearch`)

```text
kumo-tabular-wasm-autoresearch/
├── README.md
├── LICENSE                       # Apache-2.0
├── rust-toolchain.toml
├── package.json                  # pack, build, test, serve, eval scripts
├── wrangler.clf.toml             # 1-Worker classifier config
├── wrangler.reg.toml             # 1-Worker regressor config
├── workerd.capnp                 # Local headless workerd harness
├── model/
│   ├── lock-kumo.json            # Pinned HF rev + SHA-256 of classifier.pt & regressor.pt
│   └── pack_kumo.py              # Deterministic KTEDGE01 packer (FP16 I/O + Q8_G64 blocks)
├── engine/
│   ├── Cargo.toml                # wasm32-unknown-unknown + simd128, zero std bloat
│   └── src/
│       ├── lib.rs                # WASM exports (init_weights, predict_clf, predict_reg)
│       ├── preprocess.rs         # Pure-Rust Standardize + ClipSigma + categorical encoding
│       ├── kumo_tabular.rs       # Compile-time KTEDGE01 offsets + full forward pass
│       └── simd.rs               # WASM SIMD128 Q8_G64 gemv/gemm, FP16 decode, RMSNorm, GELU, RoPE
├── worker/
│   ├── src/handler.mjs           # R2 BYOB streaming + SHA-256 verify + /health + /predict[:batch]
│   ├── src/index.mjs
│   └── generated/                # Packed artifact metadata JSON + compiled .wasm
├── eval/
│   ├── corpus-lock.json          # Frozen graft-shaped + public + edge-case tables
│   ├── reference-lock.json       # Frozen PyTorch FP32 reference outputs (exact parity ground truth)
│   ├── workloads.py              # 64x16, 128x24, 256x32, 512x32 timing & memory matrix
│   ├── quality.py                # Brier, ECE, Pinball, Cov80, max_abs_diff vs FP32
│   └── run.py                    # Single-command autoresearch scorer (speed + RAM + drift gate)
├── tests/                        # Unit + workerd HTTP integration tests
└── docs/
    ├── model-artifact.md         # KTEDGE01 byte layout spec
    └── results/                  # Qualification receipts (local workerd + live CF Edge)
```

---

## 7. Phased Autoresearch Execution Plan & Graduation Gates

Run in five strict, gated phases (no phase starts until the previous phase's automated gate is green):

### Phase 0 — Lock Corpus & FP32 Reference (`eval/` first, ~0.5 day)
1. Port `experiments/tabular-model-eval/datasets.py` + 10–15 additional diverse real tabular datasets (binary, multiclass up to 10 classes, skewed regression, missingness, edge cases) into `eval/corpus-lock.json`.
2. Pin `nvidia/Kumo-Tabular` exact commit SHA + SHA-256 in `model/lock-kumo.json`.
3. Generate `eval/reference-lock.json` containing **both** (a) PyTorch FP32 `kumo_e1_min` outputs (for exact WASM numerical parity) and (b) PyTorch FP32 default-recipe outputs (to track any recipe gap).
4. **Gate 0:** Verify FP16-I/O + `Q8_G64`-encoder simulated quantization in Python hits:
   - Classification: `mean_abs_prob_diff <= 0.005`, `max_abs_prob_diff <= 0.025`, `brier_delta <= +0.0005`.
   - Regression: `pinball_rel_delta <= +0.25%`, `mase_delta <= +0.002`.

### Phase 1 — Correctness-First Rust/WASM Engine (Scalar/Simple SIMD, ~1–2 days)
1. Write `model/pack_kumo.py` emitting deterministic `KTEDGE01` artifacts (`clf` + `reg`) and compile-time offset constants.
2. Implement `engine/src/{preprocess,kumo_tabular}.rs` with **layer-by-layer parity assertions** against PyTorch intermediates (`CellEmbedding`, after `col_block[0]`, after `row_block[0]`, after `RowEmbedding`, after `icl_block.layer[0]`, final logits/quantiles) in native `cargo test` first, then `wasm32-unknown-unknown` in `workerd`.
3. **Gate 1 (Numerical Parity):** `eval/run.py --quality` passes every locked dataset & edge case within Gate 0 tolerances, `0` NaNs, `0` memory leaks across 100 consecutive requests in `workerd`.

### Phase 2 — Autoresearch Performance & Memory Optimization Sprint (~2–3 days)
Turn the autoresearch loop loose against `eval/run.py` (fixed parity gate + fixed `<= 80 MiB` peak WASM RAM gate, minimizing `workerd` p50 latency on `256 × 32 → 8q` and `128 × 24 → 8q`). High-leverage optimization hypotheses to explore in order:
1. **WASM SIMD128 `Q8_G64` GEMM/GEMV micro-kernels:** Reuse `chronos-wasm-autoresearch`'s `i16x8_extmul` / `i32x4_dot_i16x8` + `f32x4` accumulators with 4-row / 8-row register blocking (huge win here because `ICLBlock` processes `R = 264` rows at once — true GEMM, not just GEMV!).
2. **Neuron-sorted GELU / FFN layout & fused RMSNorm:** Fuse `RMSNorm` + Q8 input quantization (quantize activations dynamically per 64-group to `i8` for integer `i32x4_dot_i16x8` GEMM — check parity carefully against `f32` dequantize-on-the-fly!).
3. **Tiled FlashAttention-style SDPA (`TILE_Q = 32, TILE_K = 64`)** for both `col_block` (`128 × R_train`) and `ICLBlock` (`R × R_train`) to keep scores in L1 cache and cut scratch RAM.
4. **Skip redundant query work where upstream allows:** Already built into `row_blocks[3]` (`Q = 4` readout tokens) and `icl_block.layers[11]` (`Q = R_query` only); ensure `col_blocks` computes `H` (`inducing_block`) once per column from `0..R_train` only.
5. **Fast vectorized `sin`/`cos`/`exp`/`tanh`/`erf`:** Polynomial SIMD128 approximations for `CellEmbedding` Fourier `sin/cos`, `GELU`, `GatedLogScale` `tanh`, and softmax `exp` (verified against Gate 0 parity!).
6. **FP16 inter-layer `X` buffer (`[R, 4+C, 128]`):** Halves `RowEmbedding` RAM for `512 × 64` tables.

### Phase 3 — Cloudflare Worker Packaging, Live Edge Qualification & `graft` Readiness
1. Wire `worker/src/handler.mjs` with zero-copy R2 BYOB streaming + incremental `SHA-256` verification (`128 KiB` chunks), strict input validation, and `POST /predict:batch`.
2. Benchmark on **live Cloudflare Edge** across `128×24`, `256×32`, and `512×32` (recording cold weight load ms, warm p50/p95 ms, peak WASM linear memory, and live drift receipt in `docs/results/`).
3. **Graduation Targets (RFC 0003 §6 + RFC 0004 §5):**
   - Peak WASM linear memory: **`<= 64 MiB`** at `256 × 32` (`<= 80 MiB` at `512 × 32`).
   - Warm `workerd` latency (`256 × 32 → 8q`, `e = 1`): target **`<= 120 ms` p50** (and `<= 250 ms` live Cloudflare Edge p50 — well under Worker CPU ceilings; recall PyTorch 1-thread unoptimized FP32 was `468 ms`, and `chronos-3-mini` achieved `31.7 ms` local / `147 ms` live edge in Rust SIMD128!).
   - Numerical parity: `brier_delta <= +0.0005` (clf), `pinball_rel_delta <= +0.25%` (reg), `max_abs_prob_diff <= 0.025` vs. PyTorch FP32.
   - Zero synthetic fallback; 100% offline deterministic `workerd` E2E tests green.

### Phase 4 — Optional High-Leverage Extensions (Post-V1)
- **Context KV-Cache Endpoint (`POST /context:encode` + `POST /predict:cached`):** Because Kumo's `col_blocks` (`H` `[C, 128, 128]`) and `ICLBlock` (`K, V` per layer) depend *only* on context rows, a compact cached context blob lets `graft-intelligence` score new revisions in `< 15 ms` without re-encoding the 256-row org history!
- **`"mode": "accurate"` (`e = 2..4`):** Optional column-shuffle + `RankGaussian` / `PowerTransform` ensemble pass for non-interactive batch jobs.
- **ECOC (`> 10` classes):** Only if a `graft` task needs >10 classes (current RFC 0004 tasks are all binary classification or quantile regression).

---

## 8. Immediate Day-1 Checklist to Kick Off the Repo

1. Initialize `github.com/pquerna/kumo-tabular-wasm-autoresearch` (Apache-2.0) copying the `workerd` harness & Rust WASM SIMD128 build plumbing from `chronos-wasm-autoresearch`.
2. Pin `nvidia/Kumo-Tabular` commit SHA + file SHA-256s in `model/lock-kumo.json`.
3. Run the Phase 0 `FP16-I/O + Q8_G64-encoder` check first to confirm `max_abs_prob_diff` drops from `0.239` → `<= 0.025` before writing `pack_kumo.py`.
4. Commit `eval/corpus-lock.json` and `eval/reference-lock.json` and verify `eval/run.py` runs deterministically against PyTorch before starting the Rust engine.
5. Hand this document + `eval/run.py` to the autoresearch loop to drive Phase 1 → Phase 2 → Phase 3.
