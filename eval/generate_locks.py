#!/usr/bin/env python3
"""Phase 0: Lock eval/corpus-lock.json, eval/reference-lock.json, and verify Gate 0.

Generates:
  1. eval/corpus-lock.json      — frozen graft-shaped, public, and edge-case tables
  2. eval/reference-lock.json   — frozen PyTorch FP32 (kumo_e1_min + default) outputs
  3. .cache/gate0-report.json   — Gate 0 simulated KTEDGE01 quantization parity check
  4. .cache/debug-ref-{clf,reg}.json — layer-by-layer FP32 intermediates for Rust unit tests
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sklearn.datasets import load_iris

import sdm
import sdm.processing as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from datasets import TabularSplit, build_benchmark_suite  # noqa: E402

LOCK = json.loads((ROOT / "model/lock-kumo.json").read_text())


def kumo_wasm_minimal_recipe() -> sp.Recipe:
    """Exact pure-Rust-friendly recipe (Standardize + Clip(-100,100) + ClipSigma)."""
    return sp.Recipe(
        features=sp.Sequential(
            sp.StypeDispatch(
                numerical=sp.Sequential(
                    sp.Cast(torch.float64),
                    sp.DropConstantColumns(),
                    sp.Standardize(eps=1e-6),
                    sp.Clip(-100.0, 100.0),
                    sp.ClipSigma(threshold=4.0, method="log"),
                ),
                categorical=sp.Sequential(
                    sp.AlignCategories(sort_by="value"),
                    sp.ToNumerical(),
                    sp.Cast(torch.float64),
                    sp.DropConstantColumns(),
                    sp.Standardize(eps=1e-6),
                    sp.Clip(-100.0, 100.0),
                    sp.ClipSigma(threshold=4.0, method="log"),
                ),
            ),
            sp.Cast(torch.float32),
        ),
        target=sp.Sequential(
            sp.StypeDispatch(
                numerical=sp.Sequential(sp.Standardize()),
                categorical=sp.Sequential(sp.AlignCategories(sort_by="value")),
            ),
        ),
        output=sp.TaskDispatch(
            classification=sp.Sequential(sp.AverageEstimators(), sp.Softmax()),
            regression=sp.Sequential(sp.SortQuantiles(), sp.AverageEstimators()),
        ),
    )


def load_kumo_model(kind: str) -> sdm.models.KumoTabular:
    entry = LOCK["models"][kind]
    ckpt_path = hf_hub_download(
        LOCK["repo"],
        filename=entry["file"],
        revision=LOCK["revision"],
        local_files_only=True,
    )
    model = sdm.models.KumoTabular(
        task=entry["task"],
        size="small",
        pretrained=False,
        device="cpu",
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.models[entry["task"]].load_state_dict(sd)
    model.eval()
    return model


def quantize_q8_g64_ls(w: torch.Tensor) -> torch.Tensor:
    """Closed-form LS-optimal symmetric Q8_G64 matching model/pack_kumo.py."""
    w64 = w.detach().cpu().numpy().astype(np.float64)
    n, m = w64.shape
    assert m % 64 == 0, f"Expected multiple of 64, got {m}"
    ng = m // 64
    wg = w64.reshape(n, ng, 64)
    scale = np.max(np.abs(wg), axis=-1, keepdims=True) / 127.0
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.rint(wg / safe), -127, 127)
    den = np.sum(q * q, axis=-1, keepdims=True)
    num = np.sum(wg * q, axis=-1, keepdims=True)
    scale = np.divide(num, den, out=scale.copy(), where=den > 0)
    scales_f16 = scale.astype(np.float16).astype(np.float32)
    deq = (q.astype(np.float32) * scales_f16).reshape(n, m)
    return torch.from_numpy(deq).to(w.dtype)


def _strip_prefix(name: str) -> str:
    for p in ("models.classification.", "models.regression."):
        if name.startswith(p):
            return name[len(p):]
    return name


def is_q8_tensor(name: str, shape: tuple[int, ...]) -> bool:
    name = _strip_prefix(name)
    if len(shape) != 2 or shape[1] % 64 != 0:
        return False
    # Keep CellEmbedding, y_emb/y_lin, readout_token, inducing_points, gate, head in FP16
    if name.startswith("row_embedding.cell_embedding."):
        return False
    if "y_emb" in name or "y_lin" in name or "readout_token" in name or "inducing_points" in name:
        return False
    if ".gate." in name or name.startswith("icl_block.head."):
        return False
    # All col_blocks, row_blocks, and icl_block.layers 2D weights -> Q8_G64
    return (
        "qkv_lin.weight" in name
        or "out_lin.weight" in name
        or ".mlp.1.weight" in name
        or ".mlp.3.weight" in name
    )


def is_fp16_tensor(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) < 2:
        return False
    if name.endswith("num_freq") or name.endswith("cat_freq"):
        return False
    if is_q8_tensor(name, shape):
        return False
    return True


def apply_ktedge01_sim(model: sdm.models.KumoTabular) -> sdm.models.KumoTabular:
    """Return a deepcopy with simulated KTEDGE01 precision (FP16 I/O + Q8_G64 blocks)."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if not p.is_floating_point():
                continue
            if is_q8_tensor(name, tuple(p.shape)):
                p.data.copy_(quantize_q8_g64_ls(p.data))
            elif is_fp16_tensor(name, tuple(p.shape)):
                p.data.copy_(p.data.to(torch.float16).to(torch.float32))
    return m


def _serialize_val(v: Any, is_cat: bool) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if math.isnan(float(v)) or math.isinf(float(v)):
            return None
        return str(v) if is_cat else round(float(v), 6)
    if isinstance(v, (int, np.integer)):
        return str(int(v)) if is_cat else int(v)
    s = str(v)
    if s.lower() == "nan":
        return None
    return s if is_cat else float(s)


def split_to_case(
    case_id: str,
    split: TabularSplit,
    max_train: int = 256,
    max_test: int = 24,
    group: str = "core",
) -> dict[str, Any]:
    task = "regression" if split.kind == "regression" else "classification"
    X_tr = split.X_train.iloc[:max_train].reset_index(drop=True)
    y_tr = split.y_train[:max_train]
    X_te = split.X_test.iloc[:max_test].reset_index(drop=True)
    y_te = split.y_test[:max_test]

    columns = [
        {"name": str(c), "type": "categorical" if c in split.cat_cols else "numerical"}
        for c in X_tr.columns
    ]
    cat_set = set(split.cat_cols)
    ctx_x = [
        [_serialize_val(row[c], c in cat_set) for c in X_tr.columns]
        for _, row in X_tr.iterrows()
    ]
    qry_x = [
        [_serialize_val(row[c], c in cat_set) for c in X_te.columns]
        for _, row in X_te.iterrows()
    ]
    if task == "classification":
        ctx_y = [int(v) for v in y_tr]
        qry_y = [int(v) for v in y_te]
    else:
        ctx_y = [round(float(v), 6) for v in y_tr]
        qry_y = [round(float(v), 6) for v in y_te]

    return {
        "id": case_id,
        "task": task,
        "domain": split.domain,
        "group": group,
        "columns": columns,
        "context_x": ctx_x,
        "context_y": ctx_y,
        "query_x": qry_x,
        "query_y": qry_y,
    }


def build_edge_cases() -> list[dict[str, Any]]:
    rng = np.random.default_rng(777)
    cases: list[dict[str, Any]] = []

    # 1. Cold start (25 rows, binary)
    X_tr = rng.normal(size=(25, 8))
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 1] > 0).astype(int)
    X_te = rng.normal(size=(8, 8))
    y_te = (X_te[:, 0] + 0.5 * X_te[:, 1] > 0).astype(int)
    cases.append({
        "id": "edge_clf_cold_start_25",
        "task": "classification",
        "domain": "edge",
        "group": "edge",
        "columns": [{"name": f"f{i}", "type": "numerical"} for i in range(8)],
        "context_x": np.round(X_tr, 6).tolist(),
        "context_y": y_tr.tolist(),
        "query_x": np.round(X_te, 6).tolist(),
        "query_y": y_te.tolist(),
    })

    # 2. All-NaN column + constant column + unseen categories + 1e8 outliers (clf)
    ctx_x = []
    ctx_y = []
    cats = ["alpha", "beta", "gamma"]
    for i in range(48):
        v0 = float(rng.normal())
        v1 = 1e8 if i == 0 else float(rng.normal())
        ctx_x.append([round(v0, 6), None, 42.0, cats[i % 3], round(v1, 6)])
        ctx_y.append(int(v0 > 0))
    qry_x = []
    qry_y = []
    for i in range(8):
        v0 = float(rng.normal())
        qry_x.append([round(v0, 6), None, 42.0, "unseen_cat" if i % 2 == 0 else "beta", -1e8 if i == 0 else round(float(rng.normal()), 6)])
        qry_y.append(int(v0 > 0))
    cases.append({
        "id": "edge_clf_nan_const_unseen_outliers",
        "task": "classification",
        "domain": "edge",
        "group": "edge",
        "columns": [
            {"name": "signal", "type": "numerical"},
            {"name": "all_nan", "type": "numerical"},
            {"name": "constant", "type": "numerical"},
            {"name": "cat_col", "type": "categorical"},
            {"name": "outlier", "type": "numerical"},
        ],
        "context_x": ctx_x,
        "context_y": ctx_y,
        "query_x": qry_x,
        "query_y": qry_y,
    })

    # 3. Iris 3-class public
    iris = load_iris(as_frame=True)
    perm = rng.permutation(len(iris.target))
    tr_idx, te_idx = perm[:120], perm[120:144]
    cases.append({
        "id": "public_iris_3class",
        "task": "classification",
        "domain": "public",
        "group": "core",
        "columns": [{"name": str(c), "type": "numerical"} for c in iris.data.columns],
        "context_x": np.round(iris.data.iloc[tr_idx].to_numpy(), 6).tolist(),
        "context_y": [int(v) for v in iris.target.iloc[tr_idx]],
        "query_x": np.round(iris.data.iloc[te_idx].to_numpy(), 6).tolist(),
        "query_y": [int(v) for v in iris.target.iloc[te_idx]],
    })

    # 4. Regression edge case: all-NaN col, constant col, unseen cat, heavy-tailed target
    r_ctx_x, r_ctx_y = [], []
    for i in range(48):
        x0 = float(rng.normal())
        r_ctx_x.append([round(x0, 6), None, 7.0, cats[i % 3], None if i % 5 == 0 else round(float(rng.normal()), 6)])
        r_ctx_y.append(round(float(np.exp(2.0 + 0.7 * x0)), 6))
    r_qry_x, r_qry_y = [], []
    for i in range(8):
        x0 = float(rng.normal())
        r_qry_x.append([round(x0, 6), None, 7.0, "brand_new" if i < 4 else "alpha", None if i == 1 else round(float(rng.normal()), 6)])
        r_qry_y.append(round(float(np.exp(2.0 + 0.7 * x0)), 6))
    cases.append({
        "id": "edge_reg_nan_const_unseen",
        "task": "regression",
        "domain": "edge",
        "group": "edge",
        "columns": [
            {"name": "x0", "type": "numerical"},
            {"name": "all_nan", "type": "numerical"},
            {"name": "const", "type": "numerical"},
            {"name": "cat", "type": "categorical"},
            {"name": "sparse_num", "type": "numerical"},
        ],
        "context_x": r_ctx_x,
        "context_y": r_ctx_y,
        "query_x": r_qry_x,
        "query_y": r_qry_y,
    })

    return cases


def case_to_tables(case: dict[str, Any]):
    cols = case["columns"]
    stypes = {c["name"]: c["type"] for c in cols}
    col_names = [c["name"] for c in cols]

    def make_df(rows):
        data = {}
        for j, c in enumerate(cols):
            vals = [r[j] for r in rows]
            if c["type"] == "categorical":
                # Preserve None as np.nan so sdm treats missing properly
                data[c["name"]] = pd.Series([np.nan if v is None else str(v) for v in vals], dtype="object")
            else:
                data[c["name"]] = pd.Series([np.nan if v is None else float(v) for v in vals], dtype="float64")
        return pd.DataFrame(data, columns=col_names)

    t_xtr = sdm.TableTensor.from_pandas(make_df(case["context_x"]), stypes=stypes, device="cpu")
    t_xte = sdm.TableTensor.from_pandas(make_df(case["query_x"]), stypes=stypes, device="cpu")
    if case["task"] == "classification":
        y_df = pd.DataFrame({"target": [str(v) for v in case["context_y"]]})
        t_ytr = sdm.TableTensor.from_pandas(y_df, stypes={"target": "categorical"}, device="cpu")
    else:
        y_df = pd.DataFrame({"target": np.asarray(case["context_y"], dtype=np.float32)})
        t_ytr = sdm.TableTensor.from_pandas(y_df, stypes={"target": "numerical"}, device="cpu")
    return t_xtr, t_ytr, t_xte


@torch.no_grad()
def run_case(model: sdm.models.KumoTabular, case: dict[str, Any], minimal: bool) -> dict[str, Any]:
    t_xtr, t_ytr, t_xte = case_to_tables(case)
    recipe = kumo_wasm_minimal_recipe() if minimal else None
    gen = torch.Generator().manual_seed(0)
    model.fit(t_xtr, t_ytr, recipe=recipe, num_estimators=1, generator=gen)
    out_df = model.predict(t_xte).to_pandas()
    if case["task"] == "classification":
        classes = sorted(set(case["context_y"]))
        probs = np.zeros((len(case["query_x"]), len(classes)), dtype=np.float64)
        for ci, cval in enumerate(classes):
            probs[:, ci] = out_df[str(cval)].to_numpy(dtype=np.float64)
        return {"classes": classes, "probabilities": np.round(probs, 7).tolist()}
    else:
        q_grid = [0.1, 0.5, 0.9]
        q_cols = ["q100", "q500", "q900"]
        preds = np.stack([out_df[c].to_numpy(dtype=np.float64) for c in q_cols], axis=1)
        return {"quantiles": q_grid, "values": np.round(preds, 6).tolist()}


def pinball(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    d = y_true - y_pred
    return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))


@torch.no_grad()
def dump_debug_intermediates(model: sdm.models.KumoTabular, kind: str, out_path: Path):
    """Capture exact layer-by-layer intermediates for a tiny deterministic table."""
    rng = np.random.default_rng(1234 if kind == "clf" else 5678)
    r_train, r_query = 12, 4
    cols = [
        {"name": "n0", "type": "numerical"},
        {"name": "n1", "type": "numerical"},
        {"name": "c0", "type": "categorical"},
        {"name": "n2", "type": "numerical"},
        {"name": "c1", "type": "categorical"},
    ]
    cats0 = ["a", "b", "c"]
    cats1 = ["x", "y"]
    ctx_x = []
    for i in range(r_train):
        ctx_x.append([
            round(float(rng.normal()), 5),
            None if i == 3 else round(float(rng.normal() * 5.0 + 10.0), 5),
            cats0[i % 3],
            round(float(rng.uniform(-2, 2)), 5),
            cats1[i % 2],
        ])
    qry_x = []
    for i in range(r_query):
        qry_x.append([
            round(float(rng.normal()), 5),
            None if i == 1 else round(float(rng.normal() * 5.0 + 10.0), 5),
            "unseen" if i == 0 else cats0[i % 3],
            round(float(rng.uniform(-2, 2)), 5),
            cats1[i % 2],
        ])
    if kind == "clf":
        ctx_y = [i % 3 for i in range(r_train)]
    else:
        ctx_y = [round(float(10.0 + 2.5 * ctx_x[i][0] + rng.normal(0, 0.3)), 5) for i in range(r_train)]

    case = {
        "id": f"debug_{kind}",
        "task": "classification" if kind == "clf" else "regression",
        "columns": cols,
        "context_x": ctx_x,
        "context_y": ctx_y,
        "query_x": qry_x,
        "query_y": [0] * r_query,
    }
    t_xtr, t_ytr, t_xte = case_to_tables(case)
    recipe = kumo_wasm_minimal_recipe()
    gen = torch.Generator().manual_seed(0)
    model.fit(t_xtr, t_ytr, recipe=recipe, num_estimators=1, generator=gen)

    # Extract exact preprocessed tensors from fitted estimator 0
    proc_x_tr = model._recipe.features.transform(t_xtr)
    proc_x_te = model._recipe.features.transform(t_xte)
    proc_y_tr = model._recipe.target.transform(t_ytr)
    # Build dense [R, C] tensor and cat_mask using sdm's internal helper
    from sdm.models.kumo.tabular.model import _pack_features  # type: ignore
    x_tr_t, cat_mask = _pack_features(proc_x_tr)
    x_te_t, _ = _pack_features(proc_x_te)
    x_all = torch.cat([x_tr_t, x_te_t], dim=0).to(torch.float32)  # [R, C]
    if kind == "clf":
        y_ctx = proc_y_tr.categorical.squeeze(-1).long()
    else:
        y_ctx = proc_y_tr.numerical.squeeze(-1).float()
    cm = cat_mask  # [C]

    # Step through forward pass manually to record intermediates
    task_name = "classification" if kind == "clf" else "regression"
    sub = model.models[task_name]
    re = sub.row_embedding
    cell_out = re.cell_embedding(x_all, cm, train_size=r_train)  # [R, C, 128]
    K = re.readout_token.size(0)
    R, C, D = cell_out.shape
    buf = torch.empty((R, K + C, D), dtype=torch.float32)
    buf[:, :K, :] = re.readout_token
    buf[:, K:, :] = cell_out
    if re.y_emb is not None:
        buf[:r_train, K:, :] += re.y_emb(y_ctx).unsqueeze(-2)
    else:
        buf[:r_train, K:, :] += re.y_lin(y_ctx.unsqueeze(-1)).unsqueeze(-2)

    col0_in = buf[:, K:, :].transpose(0, 1).contiguous()  # [C, R, D]
    col0_out = re.col_blocks[0](query=col0_in, key_value=col0_in[:, :r_train, :])
    buf[:, K:, :] = col0_out.transpose(0, 1)
    after_col0 = buf.clone()

    buf = re.row_blocks[0](query=buf, key_value=buf)
    after_row0 = buf.clone()

    # Full RowEmbedding
    z = re(x_all, y_ctx, cm)  # [R, 512]

    # ICLBlock layer 0 and full output
    icl = sub.icl_block
    z_icl = z.clone()
    if icl.y_emb is not None:
        z_icl[:r_train] += icl.y_emb(y_ctx)
    else:
        z_icl[:r_train] += icl.y_lin(y_ctx.unsqueeze(-1))
    after_icl0 = icl.layers[0](query=z_icl, key_value=z_icl[:r_train])
    raw_out = icl(z.clone(), y_ctx)  # [R_query, out_channels]

    out_df = model.predict(t_xte).to_pandas()
    if kind == "clf":
        classes = sorted(set(ctx_y))
        final_pred = np.stack([out_df[str(c)].to_numpy(dtype=np.float64) for c in classes], axis=1).tolist()
    else:
        final_pred = np.stack([out_df[c].to_numpy(dtype=np.float64) for c in ["q100", "q500", "q900"]], axis=1).tolist()

    payload = {
        "case": case,
        "x_all": x_all.tolist(),
        "cat_mask": [bool(v) for v in cm.tolist()],
        "y_ctx": y_ctx.tolist(),
        "cell_out_0_0": cell_out[0, 0].tolist(),
        "cell_out_last_0": cell_out[-1, 0].tolist(),
        "after_col0_0_4": after_col0[0, 4].tolist(),
        "after_row0_0_0": after_row0[0, 0].tolist(),
        "after_row_emb_0": z[0].tolist(),
        "after_row_emb_last": z[-1].tolist(),
        "after_icl0_0": after_icl0[0].tolist(),
        "raw_out_0": raw_out[0, :10].tolist(),
        "final_pred": final_pred,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}")


def main() -> None:
    torch.set_num_threads(4)
    splits = build_benchmark_suite(seeds=(11,))
    cases: list[dict[str, Any]] = []
    for sp_item in splits:
        cases.append(split_to_case(sp_item.name, sp_item, max_train=256, max_test=24, group="core"))
    cases.extend(build_edge_cases())

    corpus_path = ROOT / "eval/corpus-lock.json"
    corpus_path.write_text(json.dumps({"version": 1, "cases": cases}, indent=2))
    print(f"Locked {len(cases)} cases -> {corpus_path} ({corpus_path.stat().st_size / 1024:.1f} KiB)")

    print("Loading Kumo-Tabular-Small FP32 checkpoints...")
    clf_fp32 = load_kumo_model("clf")
    reg_fp32 = load_kumo_model("reg")

    print("Building simulated KTEDGE01 (FP16 I/O + Q8_G64 blocks)...")
    clf_q = apply_ktedge01_sim(clf_fp32)
    reg_q = apply_ktedge01_sim(reg_fp32)

    refs: dict[str, Any] = {}
    clf_mean_diffs, clf_max_diffs, clf_brier_deltas = [], [], []
    reg_pinball_rel_deltas, reg_mase_deltas = [], []

    for case in cases:
        cid = case["id"]
        if case["task"] == "classification":
            out_min = run_case(clf_fp32, case, minimal=True)
            out_def = run_case(clf_fp32, case, minimal=False)
            out_q = run_case(clf_q, case, minimal=True)
            refs[cid] = {"fp32_min": out_min, "fp32_default": out_def}

            p_fp = np.asarray(out_min["probabilities"], dtype=np.float64)
            p_q = np.asarray(out_q["probabilities"], dtype=np.float64)
            diff = np.abs(p_fp - p_q)
            mean_d, max_d = float(diff.mean()), float(diff.max())
            y_te = np.asarray(case["query_y"], dtype=int)
            n_cls = p_fp.shape[1]
            if n_cls == 2:
                b_fp = float(np.mean((p_fp[:, 1] - y_te) ** 2))
                b_q = float(np.mean((p_q[:, 1] - y_te) ** 2))
            else:
                oh = np.eye(n_cls)[y_te]
                b_fp = float(np.mean(np.sum((p_fp - oh) ** 2, axis=1)))
                b_q = float(np.mean(np.sum((p_q - oh) ** 2, axis=1)))
            bd = b_q - b_fp
            clf_mean_diffs.append(mean_d)
            clf_max_diffs.append(max_d)
            clf_brier_deltas.append(bd)
            print(f"  [CLF] {cid:36s} mean_diff={mean_d:.5f} max_diff={max_d:.5f} brier_delta={bd:+.6f}")
        else:
            out_min = run_case(reg_fp32, case, minimal=True)
            out_def = run_case(reg_fp32, case, minimal=False)
            out_q = run_case(reg_q, case, minimal=True)
            refs[cid] = {"fp32_min": out_min, "fp32_default": out_def}

            v_fp = np.asarray(out_min["values"], dtype=np.float64)
            v_q = np.asarray(out_q["values"], dtype=np.float64)
            y_te = np.asarray(case["query_y"], dtype=np.float64)
            y_tr = np.asarray(case["context_y"], dtype=np.float64)
            pl_fp = np.mean([pinball(y_te, v_fp[:, k], q) for k, q in enumerate([0.1, 0.5, 0.9])])
            pl_q = np.mean([pinball(y_te, v_q[:, k], q) for k, q in enumerate([0.1, 0.5, 0.9])])
            pl_rel = (pl_q - pl_fp) / max(pl_fp, 1e-9) * 100.0
            naive = max(float(np.mean(np.abs(y_te - np.median(y_tr)))), 1e-9)
            mase_fp = float(np.mean(np.abs(y_te - v_fp[:, 1]))) / naive
            mase_q = float(np.mean(np.abs(y_te - v_q[:, 1]))) / naive
            mase_d = mase_q - mase_fp
            reg_pinball_rel_deltas.append(pl_rel)
            reg_mase_deltas.append(mase_d)
            print(f"  [REG] {cid:36s} pinball_rel={pl_rel:+.4f}% mase_delta={mase_d:+.6f}")

    ref_path = ROOT / "eval/reference-lock.json"
    ref_path.write_text(json.dumps({"version": 1, "revision": LOCK["revision"], "results": refs}, indent=2))
    print(f"Locked references -> {ref_path} ({ref_path.stat().st_size / 1024:.1f} KiB)")

    gate0 = {
        "clf_mean_abs_prob_diff": float(np.mean(clf_mean_diffs)),
        "clf_max_abs_prob_diff": float(np.max(clf_max_diffs)),
        "clf_max_brier_delta": float(np.max(clf_brier_deltas)),
        "reg_max_pinball_rel_pct": float(np.max(reg_pinball_rel_deltas)),
        "reg_max_mase_delta": float(np.max(reg_mase_deltas)),
    }
    gate0["passed"] = (
        gate0["clf_mean_abs_prob_diff"] <= 0.005
        and gate0["clf_max_abs_prob_diff"] <= 0.025
        and gate0["clf_max_brier_delta"] <= 0.0005
        and gate0["reg_max_pinball_rel_pct"] <= 0.25
        and gate0["reg_max_mase_delta"] <= 0.002
    )
    print("\n=== GATE 0 SUMMARY (Simulated KTEDGE01) ===")
    print(json.dumps(gate0, indent=2))
    (ROOT / ".cache/gate0-report.json").write_text(json.dumps(gate0, indent=2))

    # Dump debug intermediates for Rust layer-by-layer unit tests
    dump_debug_intermediates(clf_fp32, "clf", ROOT / ".cache/debug-ref-clf.json")
    dump_debug_intermediates(reg_fp32, "reg", ROOT / ".cache/debug-ref-reg.json")


if __name__ == "__main__":
    main()
