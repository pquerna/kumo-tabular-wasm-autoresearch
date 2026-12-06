# `kumo-tabular-wasm-autoresearch`

Specialized, zero-dependency **Rust/WebAssembly SIMD128** inference engine running **NVIDIA `Kumo-Tabular-Small`** (`small/classifier.pt` 27.46M params + `small/regressor.pt` 28.47M params) resident inside a single **128 MiB Cloudflare Worker** (`workerd`).

- **Zero GPUs, zero containers, zero Python at runtime, zero 4-bit quantization.**
- **Zero synthetic/heuristic fallback:** missing weights, corrupt SHA-256, invalid inputs, or non-finite outputs fail loudly with explicit HTTP 4xx/5xx errors.
- **Unified Rust engine** (`engine/src/kumo_tabular.rs`) compiled via feature flags (`--features clf` / `--features reg`) into `~191–194 KiB` (`+simd128,+relaxed-simd`) WASM binaries with compile-time verified `KTEDGE01` offsets.
- **Exact Gate 0 numerical parity** with upstream PyTorch FP32 (`structured-data-models==0.3.0`) on the locked `graft`-shaped SDLC + public + edge-case corpus (`eval/corpus-lock.json`, `eval/reference-lock.json`).

## Provenance & Licensing

- **Model:** [`nvidia/Kumo-Tabular`](https://huggingface.co/nvidia/Kumo-Tabular) pinned to `v1.0.1` (`3c3e10bbdb590ace29e7026847f92db3c603096d`) — see [`model/lock-kumo.json`](model/lock-kumo.json).
- **Code License:** Apache-2.0 (`LICENSE`).
- **Weights License:** OpenMDW-1.1 (not committed to git; fetched, SHA-256 verified, and packed deterministically via `model/pack_kumo.py`).

## Quickstart

```bash
# 1. Install local workerd
npm install

# 2. Pack deterministic KTEDGE01 artifacts (requires torch + huggingface_hub in .cache/venv)
npm run pack

# 3. Build clf & reg WASM SIMD128 engines
npm run build

# 4. Run unit & handler tests
npm test

# 5. Run locked quality parity + workerd latency & memory envelope eval
npm run eval

# 6. Profile V8 TurboFan WASM codegen inside workerd (Linux perf + V8 jitdump)
bash scripts/profile.sh clf 12
```

## HTTP API

- `GET /health`, `GET /healthz`: Liveness probe (`0 B` WASM allocated).
- `POST /predict`: Single-table in-context prediction (`classification` or 999-quantile `regression`).
- `POST /predict:batch`: Sequential batch of up to 16 requests inside one warm isolate.

See [`docs/handoff.md`](docs/handoff.md) for the full architecture specification, [`docs/model-artifact.md`](docs/model-artifact.md) for the `KTEDGE01` binary layout, and [`docs/results/2026-12-06-kumo-optimization.md`](docs/results/2026-12-06-kumo-optimization.md) for the optimization, parity, and Zen 5 hardware roofline qualification receipt.
