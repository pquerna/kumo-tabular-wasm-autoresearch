#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p worker/generated

WASM_OPT_BIN="${WASM_OPT:-}"
if [[ -z "$WASM_OPT_BIN" ]]; then
  if command -v wasm-opt >/dev/null 2>&1; then
    WASM_OPT_BIN="$(command -v wasm-opt)"
  else
    shopt -s nullglob
    candidates=("$HOME"/.cache/worker-build/wasm-opt-*/bin/wasm-opt)
    shopt -u nullglob
    if [[ ${#candidates[@]} -gt 0 ]]; then
      WASM_OPT_BIN="${candidates[-1]}"
    fi
  fi
fi

build_target() {
  local feat="$1"
  local out="$2"
  RUSTFLAGS='-C target-feature=+simd128,+relaxed-simd -C link-arg=-zstack-size=65536' \
    cargo build --manifest-path engine/Cargo.toml \
    --target wasm32-unknown-unknown --release \
    --no-default-features --features "$feat"
  cp engine/target/wasm32-unknown-unknown/release/kumo_tabular_edge.wasm "worker/generated/${out}"
  if [[ -n "$WASM_OPT_BIN" && -x "$WASM_OPT_BIN" ]]; then
    "$WASM_OPT_BIN" -O3 -ocimfs 1 --converge \
      --enable-simd --enable-relaxed-simd --enable-bulk-memory --enable-sign-ext \
      --enable-mutable-globals --enable-nontrapping-float-to-int \
      "worker/generated/${out}" -o "worker/generated/${out}.opt"
    mv "worker/generated/${out}.opt" "worker/generated/${out}"
  fi
  ls -lh "worker/generated/${out}"
}

build_target clf engine-kumo-clf.wasm
build_target reg engine-kumo-reg.wasm
