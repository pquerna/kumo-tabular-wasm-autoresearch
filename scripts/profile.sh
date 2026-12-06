#!/usr/bin/env bash
# Profile V8 TurboFan WASM codegen inside `workerd` using Linux `perf` + V8 jitdump,
# following the Chronos-3 v3 profiling methodology (PR #2).
#
# Usage:
#   bash scripts/profile.sh [clf|reg] [runs]
#
# Outputs:
#   .cache/profile/<variant>-perf.data.jitted
#   .cache/profile/<variant>-top.txt
set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT="${1:-clf}"
RUNS="${2:-12}"
PORT="${3:-18795}"
OUT_DIR=".cache/profile"
mkdir -p "$OUT_DIR"

if ! command -v perf >/dev/null 2>&1; then
  echo "error: perf not found in PATH" >&2
  exit 1
fi

CFG="$OUT_DIR/workerd.${VARIANT}.${PORT}.capnp"
DEFAULT_PORT="8787"
[[ "$VARIANT" == "reg" ]] && DEFAULT_PORT="8788"

sed \
  -e "s/127.0.0.1:${DEFAULT_PORT}/127.0.0.1:${PORT}/g" \
  -e 's|embed "worker/|embed "../../worker/|g' \
  -e 's|const config :Workerd.Config = (|const config :Workerd.Config = (\n  v8Flags = ["--perf-prof", "--perf-prof-unwinding-info"],|' \
  "workerd.${VARIANT}.capnp" > "$CFG"

PERF_RAW="$OUT_DIR/${VARIANT}-perf.data"
PERF_JIT="$OUT_DIR/${VARIANT}-perf.data.jitted"
TOP_TXT="$OUT_DIR/${VARIANT}-top.txt"

rm -f "$PERF_RAW" "$PERF_JIT" jit-*.dump jitted-*.so isolate-*-v8.log

# Launch workerd with V8 perf-prof under Linux perf record
perf record -F 4000 -k mono -o "$PERF_RAW" -- \
  ./node_modules/.bin/workerd serve "$CFG" \
  >"$OUT_DIR/${VARIANT}-workerd.log" 2>&1 &
PERF_PID=$!

cleanup() {
  kill -INT "$PERF_PID" 2>/dev/null || true
  wait "$PERF_PID" 2>/dev/null || true
  rm -f "$CFG" jit-*.dump jitted-*.so isolate-*-v8.log
}
trap cleanup EXIT

# Drive canonical 256x32 -> 8q workload
.cache/venv/bin/python - "$VARIANT" "$PORT" "$RUNS" <<'PY'
import json, sys, time, urllib.request
from eval.run import make_synthetic_workload, wait_health, http_json

variant, port, runs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
base = f"http://127.0.0.1:{port}"
wait_health(base, timeout=20.0)
task = "classification" if variant == "clf" else "regression"
req = make_synthetic_workload(task, 256, 32, 8)
# Warmup (triggers weight load + TurboFan tier-up)
http_json(f"{base}/predict", req)
http_json(f"{base}/predict", req)
t0 = time.perf_counter()
for _ in range(runs):
    http_json(f"{base}/predict", req)
dt = (time.perf_counter() - t0) * 1000.0 / runs
print(f"Profiled {runs} runs of {variant} 256x32->8q: avg {dt:.2f} ms")
PY

kill -INT "$PERF_PID" 2>/dev/null || true
wait "$PERF_PID" 2>/dev/null || true

perf inject -j -i "$PERF_RAW" -o "$PERF_JIT"
perf report -i "$PERF_JIT" --stdio --percent-limit 0.5 --no-children > "$TOP_TXT"
rm -f "$CFG" jit-*.dump jitted-*.so isolate-*-v8.log
trap - EXIT
head -n 45 "$TOP_TXT"
echo "Full report written to $TOP_TXT"
