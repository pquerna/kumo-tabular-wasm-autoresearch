#!/usr/bin/env python3
"""Single-command autoresearch scorer for kumo-tabular-wasm-autoresearch.

Spawns local `workerd` for both `clf` and `reg`, verifies:
  1. Quality & numerical parity against frozen PyTorch FP32 `eval/reference-lock.json`
  2. Peak WASM linear memory (`<= 80 MiB`) across workloads up to `512x64 -> 8q`
  3. Warm `workerd` latency (`64x16`, `128x24`, `256x32`, `512x32` -> `8q`) with MAD noise floor
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKERD = ROOT / "node_modules/.bin/workerd"
MEM_CAP_BYTES = 80 * 1024 * 1024  # 80 MiB hard gate


def http_json(url: str, payload: dict | None = None, timeout: float = 60.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"content-type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_health(base_url: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = http_json(f"{base_url}/health", timeout=2.0)
            if r.get("ok"):
                return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"workerd at {base_url} did not become healthy within {timeout}s")


def start_workerd(variant: str, port: int) -> tuple[subprocess.Popen, Path]:
    src = (ROOT / f"workerd.{variant}.capnp").read_text()
    default_port = "8787" if variant == "clf" else "8788"
    patched = src.replace(f"127.0.0.1:{default_port}", f"127.0.0.1:{port}")
    # Keep relative embed paths valid by placing temp capnp in ROOT/.cache/
    tmp_dir = ROOT / ".cache"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cfg = tmp_dir / f"workerd.{variant}.{port}.capnp"
    cfg.write_text(patched)
    # Capnp embed paths are relative to the capnp file directory; disk path is relative to cwd
    patched_rel = patched.replace('embed "worker/', 'embed "../worker/')
    cfg.write_text(patched_rel)
    proc = subprocess.Popen(
        [str(WORKERD), "serve", str(cfg)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    wait_health(f"http://127.0.0.1:{port}")
    return proc, cfg


def pinball(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    d = y_true - y_pred
    return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))


def make_synthetic_workload(task: str, r_train: int, n_cols: int, r_query: int = 8) -> dict[str, Any]:
    rng = np.random.default_rng(1000 + r_train * 31 + n_cols)
    n_cat = max(1, n_cols // 4)
    n_num = n_cols - n_cat
    columns = [{"name": f"n{i}", "type": "numerical"} for i in range(n_num)] + [
        {"name": f"c{i}", "type": "categorical"} for i in range(n_cat)
    ]
    cats = ["a", "b", "c", "d", "e"]

    def gen_rows(n: int):
        rows = []
        for _ in range(n):
            r = [round(float(rng.normal()), 4) for _ in range(n_num)]
            r.extend(cats[int(rng.integers(0, len(cats)))] for _ in range(n_cat))
            rows.append(r)
        return rows

    ctx_x = gen_rows(r_train)
    qry_x = gen_rows(r_query)
    if task == "classification":
        ctx_y = [int(ctx_x[i][0] > 0) for i in range(r_train)]
        return {
            "task": "classification",
            "columns": columns,
            "context_x": ctx_x,
            "context_y": ctx_y,
            "query_x": qry_x,
            "mode": "fast",
        }
    else:
        ctx_y = [round(float(10.0 + 3.0 * ctx_x[i][0] + rng.normal(0, 0.5)), 4) for i in range(r_train)]
        return {
            "task": "regression",
            "columns": columns,
            "context_x": ctx_x,
            "context_y": ctx_y,
            "query_x": qry_x,
            "quantiles": [0.1, 0.5, 0.9],
            "mode": "fast",
        }


def run_quality(clf_url: str, reg_url: str) -> dict[str, Any]:
    corpus = json.loads((ROOT / "eval/corpus-lock.json").read_text())["cases"]
    refs = json.loads((ROOT / "eval/reference-lock.json").read_text())["results"]

    clf_mean_diffs, clf_max_diffs, clf_core_brier = [], [], []
    reg_core_pinball_rel, reg_core_mase = [], []
    peak_mem = 0
    per_case = {}

    for case in corpus:
        cid = case["id"]
        task = case["task"]
        url = f"{clf_url}/predict" if task == "classification" else f"{reg_url}/predict"
        req = {
            "task": task,
            "columns": case["columns"],
            "context_x": case["context_x"],
            "context_y": case["context_y"],
            "query_x": case["query_x"],
            "mode": "fast",
        }
        if task == "regression":
            req["quantiles"] = [0.1, 0.5, 0.9]
        resp = http_json(url, req)
        peak_mem = max(peak_mem, int(resp.get("peak_linear_bytes", 0)))
        ref = refs[cid]["fp32_min"]

        if task == "classification":
            p_got = np.asarray(resp["probabilities"], dtype=np.float64)
            p_ref = np.asarray(ref["probabilities"], dtype=np.float64)
            assert np.isfinite(p_got).all(), f"{cid}: non-finite probabilities"
            diff = np.abs(p_got - p_ref)
            mean_d, max_d = float(diff.mean()), float(diff.max())
            y_te = np.asarray(case["query_y"], dtype=int)
            n_cls = p_ref.shape[1]
            if n_cls == 2:
                b_ref = float(np.mean((p_ref[:, 1] - y_te) ** 2))
                b_got = float(np.mean((p_got[:, 1] - y_te) ** 2))
            else:
                oh = np.eye(n_cls)[y_te]
                b_ref = float(np.mean(np.sum((p_ref - oh) ** 2, axis=1)))
                b_got = float(np.mean(np.sum((p_got - oh) ** 2, axis=1)))
            bd = b_got - b_ref
            clf_mean_diffs.append(mean_d)
            clf_max_diffs.append(max_d)
            if case["group"] == "core":
                clf_core_brier.append(bd)
            per_case[cid] = {
                "mean_abs_diff": round(mean_d, 6),
                "max_abs_diff": round(max_d, 6),
                "brier_delta": round(bd, 6),
                "timing_ms": resp["timing_ms"],
            }
            print(f"  [CLF] {cid:36s} mean_d={mean_d:.5f} max_d={max_d:.5f} brier_d={bd:+.6f} ({resp['timing_ms']:.1f} ms)")
        else:
            v_got = np.asarray(resp["values"], dtype=np.float64)
            v_ref = np.asarray(ref["values"], dtype=np.float64)
            assert np.isfinite(v_got).all(), f"{cid}: non-finite quantile values"
            # Verify non-crossing quantiles
            assert np.all(v_got[:, 0] <= v_got[:, 1] + 1e-6) and np.all(v_got[:, 1] <= v_got[:, 2] + 1e-6), f"{cid}: quantile crossing"
            y_te = np.asarray(case["query_y"], dtype=np.float64)
            y_tr = np.asarray(case["context_y"], dtype=np.float64)
            pl_ref = float(np.mean([pinball(y_te, v_ref[:, k], q) for k, q in enumerate([0.1, 0.5, 0.9])]))
            pl_got = float(np.mean([pinball(y_te, v_got[:, k], q) for k, q in enumerate([0.1, 0.5, 0.9])]))
            pl_rel = (pl_got - pl_ref) / max(pl_ref, 1e-9) * 100.0
            naive = max(float(np.mean(np.abs(y_te - np.median(y_tr)))), 1e-9)
            mase_d = (float(np.mean(np.abs(y_te - v_got[:, 1]))) - float(np.mean(np.abs(y_te - v_ref[:, 1])))) / naive
            if case["group"] == "core":
                reg_core_pinball_rel.append(pl_rel)
                reg_core_mase.append(mase_d)
            per_case[cid] = {
                "pinball_rel_pct": round(pl_rel, 4),
                "mase_delta": round(mase_d, 6),
                "timing_ms": resp["timing_ms"],
            }
            print(f"  [REG] {cid:36s} pinball_rel={pl_rel:+.4f}% mase_d={mase_d:+.6f} ({resp['timing_ms']:.1f} ms)")

    summary = {
        "clf_mean_abs_prob_diff": float(np.mean(clf_mean_diffs)),
        "clf_max_abs_prob_diff": float(np.max(clf_max_diffs)),
        "clf_core_mean_brier_delta": float(np.mean(clf_core_brier)),
        "clf_core_max_brier_delta": float(np.max(clf_core_brier)),
        "reg_core_max_pinball_rel_pct": float(np.max(reg_core_pinball_rel)),
        "reg_core_max_mase_delta": float(np.max(reg_core_mase)),
        "peak_linear_bytes": peak_mem,
        "cases": per_case,
    }
    summary["passed"] = (
        summary["clf_mean_abs_prob_diff"] <= 0.005
        and summary["clf_max_abs_prob_diff"] <= 0.025
        and summary["clf_core_max_brier_delta"] <= 0.0005
        and summary["reg_core_max_pinball_rel_pct"] <= 0.25
        and summary["reg_core_max_mase_delta"] <= 0.002
    )
    return summary


def run_benchmarks(clf_url: str, reg_url: str, runs: int) -> dict[str, Any]:
    shapes = [
        ("64x16", 64, 16, 8),
        ("128x24", 128, 24, 8),
        ("256x32", 256, 32, 8),
        ("512x32", 512, 32, 8),
    ]
    results = {}
    peak_mem = 0
    for label, r_train, n_cols, r_query in shapes:
        for task, url in [("clf", f"{clf_url}/predict"), ("reg", f"{reg_url}/predict")]:
            req = make_synthetic_workload(
                "classification" if task == "clf" else "regression",
                r_train,
                n_cols,
                r_query,
            )
            # 1 warmup
            w = http_json(url, req)
            peak_mem = max(peak_mem, int(w.get("peak_linear_bytes", 0)))
            times = []
            for _ in range(runs):
                r = http_json(url, req)
                times.append(float(r["timing_ms"]))
                peak_mem = max(peak_mem, int(r.get("peak_linear_bytes", 0)))
            med = float(statistics.median(times))
            mad = float(statistics.median([abs(t - med) for t in times]))
            key = f"{task}_{label}"
            results[key] = {
                "median_ms": round(med, 2),
                "min_ms": round(min(times), 2),
                "max_ms": round(max(times), 2),
                "mad_ms": round(mad, 2),
                "peak_linear_bytes": int(w.get("peak_linear_bytes", 0)),
            }
            print(f"  [BENCH] {key:12s} median={med:7.2f} ms (min={min(times):.2f}, mad={mad:.2f}) ram={w.get('peak_linear_bytes',0)/1e6:.2f} MB")

    # Also test max envelope 512x64 -> 8q once for peak linear RAM check
    for task, url in [("clf", f"{clf_url}/predict"), ("reg", f"{reg_url}/predict")]:
        req = make_synthetic_workload("classification" if task == "clf" else "regression", 512, 64, 8)
        r = http_json(url, req)
        mem = int(r.get("peak_linear_bytes", 0))
        peak_mem = max(peak_mem, mem)
        results[f"{task}_512x64_env"] = {
            "timing_ms": r["timing_ms"],
            "peak_linear_bytes": mem,
        }
        print(f"  [ENV]   {task}_512x64  timing={r['timing_ms']:.2f} ms ram={mem/1e6:.2f} MB")

    # Geometric mean composite_ms across the 4 primary workloads (128x24 & 256x32, clf & reg)
    primary = [
        results["clf_128x24"]["median_ms"],
        results["clf_256x32"]["median_ms"],
        results["reg_128x24"]["median_ms"],
        results["reg_256x32"]["median_ms"],
    ]
    composite_ms = math.exp(sum(math.log(max(x, 0.01)) for x in primary) / len(primary))
    return {
        "composite_ms": round(composite_ms, 2),
        "peak_linear_bytes": peak_mem,
        "mem_ok": peak_mem <= MEM_CAP_BYTES,
        "workloads": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clf-port", type=int, default=18787)
    parser.add_argument("--reg-port", type=int, default=18788)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    clf_proc, clf_cfg = start_workerd("clf", args.clf_port)
    reg_proc, reg_cfg = start_workerd("reg", args.reg_port)
    try:
        clf_url = f"http://127.0.0.1:{args.clf_port}"
        reg_url = f"http://127.0.0.1:{args.reg_port}"

        print("=== Quality & Numerical Parity vs PyTorch FP32 ===")
        q = run_quality(clf_url, reg_url)

        report: dict[str, Any] = {"quality": q}
        if not args.quality_only:
            print("\n=== Latency & Memory Envelope Benchmarks (workerd) ===")
            b = run_benchmarks(clf_url, reg_url, args.runs)
            report["bench"] = b
            print(f"\nMETRIC composite_ms={b['composite_ms']}")
            print(f"METRIC clf_256x32_ms={b['workloads']['clf_256x32']['median_ms']}")
            print(f"METRIC reg_256x32_ms={b['workloads']['reg_256x32']['median_ms']}")
            print(f"METRIC peak_linear_bytes={b['peak_linear_bytes']}")
            print(f"METRIC mem_ok={1 if b['mem_ok'] else 0}")

        print(f"METRIC parity_passed={1 if q['passed'] else 0}")
        print(f"METRIC clf_mean_abs_prob_diff={q['clf_mean_abs_prob_diff']:.6f}")
        print(f"METRIC clf_max_abs_prob_diff={q['clf_max_abs_prob_diff']:.6f}")
        print(f"METRIC reg_core_max_pinball_rel_pct={q['reg_core_max_pinball_rel_pct']:.4f}")

        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")

        if not q["passed"]:
            print("\nFAIL: Quality parity gate failed!", file=sys.stderr)
            sys.exit(1)
        if not args.quality_only and not report["bench"]["mem_ok"]:
            print(f"\nFAIL: Peak linear RAM {report['bench']['peak_linear_bytes']} > {MEM_CAP_BYTES}!", file=sys.stderr)
            sys.exit(1)
    finally:
        for p in (clf_proc, reg_proc):
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        for c in (clf_cfg, reg_cfg):
            c.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
