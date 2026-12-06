"""Deterministic graft-shaped SDLC and public tabular benchmark datasets.

Every task models Everstem's tenant-local Worker regime (<= 256 context rows,
10-64 mixed numerical/categorical features, missing values, imbalanced binary
outcomes, and heavy-tailed latency/duration targets) alongside standard offline
scikit-learn tabular benchmarks so zero external network calls are required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.model_selection import StratifiedShuffleSplit, ShuffleSplit

TaskKind = Literal["binary", "multiclass", "regression"]


@dataclass
class TabularSplit:
    name: str
    domain: Literal["graft", "public"]
    kind: TaskKind
    seed: int
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    cat_cols: list[str]
    group_col: str | None = None  # optional grouping column for rolling-median baseline


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _make_graft_mesh_pass(
    seed: int,
    n_train: int = 256,
    n_test: int = 192,
    shifted: bool = False,
) -> TabularSplit:
    """RFC 0004 T1: Revision CI / Merge Mesh pass probability (binary, imbalanced)."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test

    actor_kinds = np.array(["human", "agent", "ci", "service"])
    actor_p = [0.40, 0.48, 0.08, 0.04] if not shifted else [0.25, 0.65, 0.06, 0.04]
    actor_idx = rng.choice(len(actor_kinds), size=n, p=actor_p)
    actor_kind = actor_kinds[actor_idx]

    runtimes = np.array(["none", "claude_code", "codex", "internal_fleet", "custom_bot"])
    runtime_idx = np.where(
        actor_kind == "agent",
        rng.choice([1, 2, 3, 4], size=n, p=[0.40, 0.35, 0.20, 0.05]),
        0,
    )
    agent_runtime = runtimes[runtime_idx]

    models = np.array(["none", "model_a", "model_b", "model_c", "model_d"])
    model_idx = np.where(
        actor_kind == "agent",
        rng.choice([1, 2, 3, 4], size=n, p=[0.45, 0.30, 0.20, 0.05]),
        0,
    )
    model_id = models[model_idx]

    components = np.array(
        ["auth", "payments", "storage", "api", "dashboard", "docs", "infra", "search"]
    )
    comp_fail_prior = np.array([0.24, 0.21, 0.19, 0.14, 0.10, 0.03, 0.17, 0.12])
    comp_revert_prior = np.array([0.08, 0.07, 0.06, 0.04, 0.03, 0.01, 0.05, 0.03])
    comp_idx = rng.choice(len(components), size=n)
    component_key = components[comp_idx]

    files_changed = np.round(np.exp(rng.normal(1.6, 0.9, size=n))).astype(float).clip(1, 250)
    behavioral_lines = np.round(np.exp(rng.normal(3.6, 1.3, size=n))).astype(float).clip(0, 8000)
    contract_lines = np.where(rng.random(n) < 0.22, np.round(np.exp(rng.normal(2.5, 1.0, size=n))), 0.0)
    generated_lines = np.where(rng.random(n) < 0.30, np.round(np.exp(rng.normal(4.8, 1.4, size=n))), 0.0)
    test_lines = np.where(rng.random(n) < 0.65, np.round(np.exp(rng.normal(3.2, 1.1, size=n))), 0.0)
    added_lines = behavioral_lines + contract_lines + generated_lines + test_lines
    deleted_lines = np.round(added_lines * rng.uniform(0.05, 0.9, size=n))
    bytes_changed = added_lines * rng.uniform(28.0, 62.0, size=n)
    stack_depth = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.50, 0.22, 0.12, 0.08, 0.05, 0.03]).astype(float)
    revision_count = rng.geometric(p=0.55, size=n).astype(float).clip(1, 15)
    touched_dirs_count = np.minimum(files_changed, np.round(1 + files_changed * rng.uniform(0.15, 0.7, size=n)))
    test_to_beh = test_lines / (behavioral_lines + 10.0)
    has_schema_migration = (rng.random(n) < 0.09).astype(float)
    has_policy_or_config = (rng.random(n) < 0.14).astype(float)
    change_unit_count = np.round(1 + np.log1p(files_changed) * rng.uniform(0.6, 1.6, size=n))
    touched_scope_count = rng.choice([1, 2, 3, 4], size=n, p=[0.55, 0.28, 0.12, 0.05]).astype(float)

    comp_fail_rate_30d = np.clip(comp_fail_prior[comp_idx] + rng.normal(0, 0.025, size=n), 0.01, 0.6)
    comp_revert_rate_30d = np.clip(comp_revert_prior[comp_idx] + rng.normal(0, 0.01, size=n), 0.0, 0.25)
    churn_pctl = rng.uniform(0.0, 1.0, size=n)
    bus_factor_min = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.22, 0.28, 0.22, 0.16, 0.12]).astype(float)
    co_change_max = rng.beta(1.5, 4.0, size=n)
    flake_rate_30d = rng.beta(1.2, 18.0, size=n)
    frontier_depth = rng.poisson(lam=4.0, size=n).astype(float)
    veto_count = (rng.random(n) < 0.07).astype(float)
    judge_fail_count = (rng.random(n) < 0.10).astype(float)
    min_judge_conf_bps = np.where(
        rng.random(n) < 0.75,
        rng.uniform(4500, 9900, size=n),
        np.nan,
    )

    # Nonlinear failure hazard (what tabular ICL should capture beyond actor prior / linear model)
    is_agent = (actor_kind == "agent").astype(float)
    weak_model = (model_id == "model_d").astype(float)
    untested_large = ((behavioral_lines > 220) & (test_to_beh < 0.12)).astype(float)
    risky_combo = is_agent * (has_schema_migration * 1.45 + has_policy_or_config * 0.85)
    contract_multi_scope = ((contract_lines > 30) & (touched_scope_count >= 3)).astype(float)
    logit_fail = (
        -2.75
        + 3.6 * comp_fail_rate_30d
        + 0.35 * np.log1p(behavioral_lines / 80.0)
        + 0.95 * untested_large
        + risky_combo
        + 1.15 * contract_multi_scope
        + 0.28 * np.maximum(0.0, stack_depth - 2.0)
        + 0.20 * np.maximum(0.0, revision_count - 3.0)
        + 0.75 * weak_model
        + 0.90 * judge_fail_count
        + 0.55 * veto_count
        + 0.50 * (co_change_max > 0.45).astype(float) * (frontier_depth > 5).astype(float)
        + 1.8 * flake_rate_30d
        - 0.45 * np.minimum(test_to_beh, 1.5)
        + (0.45 if shifted else 0.0)
        + rng.normal(0.0, 0.35, size=n)
    )
    p_fail = _sigmoid(logit_fail)
    # Target y = 1 means PASS (matching graft-mesh pass_probability_bps)
    y = (rng.random(n) >= p_fail).astype(np.int64)

    df = pd.DataFrame(
        {
            "actor_kind": actor_kind,
            "agent_runtime": agent_runtime,
            "model_id": model_id,
            "component_key": component_key,
            "files_changed": files_changed,
            "added_lines": added_lines,
            "deleted_lines": deleted_lines,
            "bytes_changed": bytes_changed,
            "stack_depth": stack_depth,
            "revision_count": revision_count,
            "touched_dirs_count": touched_dirs_count,
            "behavioral_lines": behavioral_lines,
            "contract_lines": contract_lines,
            "generated_lines": generated_lines,
            "test_lines": test_lines,
            "test_to_beh": test_to_beh,
            "has_schema_migration": has_schema_migration,
            "has_policy_or_config": has_policy_or_config,
            "change_unit_count": change_unit_count,
            "touched_scope_count": touched_scope_count,
            "comp_fail_rate_30d": comp_fail_rate_30d,
            "comp_revert_rate_30d": comp_revert_rate_30d,
            "churn_pctl": churn_pctl,
            "bus_factor_min": bus_factor_min,
            "co_change_max": co_change_max,
            "flake_rate_30d": flake_rate_30d,
            "frontier_depth": frontier_depth,
            "veto_count": veto_count,
            "judge_fail_count": judge_fail_count,
            "min_judge_conf_bps": min_judge_conf_bps,
        }
    )

    # Inject realistic missingness into optional telemetry columns
    miss_rate = 0.20 if shifted else 0.08
    for col in ["churn_pctl", "bus_factor_min", "co_change_max", "flake_rate_30d"]:
        mask = rng.random(n) < miss_rate
        df.loc[mask, col] = np.nan

    if shifted:
        # Inject unseen categories in test split to test OOD category handling
        df.loc[n_train + 5 : n_train + 15, "model_id"] = "model_new_unseen"
        df.loc[n_train + 20 : n_train + 28, "component_key"] = "new_subsystem"

    cat_cols = ["actor_kind", "agent_runtime", "model_id", "component_key"]
    return TabularSplit(
        name="graft_mesh_pass_shifted" if shifted else "graft_mesh_pass_normal",
        domain="graft",
        kind="binary",
        seed=seed,
        X_train=df.iloc[:n_train].reset_index(drop=True),
        y_train=y[:n_train],
        X_test=df.iloc[n_train:].reset_index(drop=True),
        y_test=y[n_train:],
        cat_cols=cat_cols,
        group_col="actor_kind",
    )


def _make_graft_revert_risk(seed: int, n_train: int = 256, n_test: int = 256) -> TabularSplit:
    """RFC 0004 T4: Post-land revert risk (imbalanced ~6-8% positive rate)."""
    base = _make_graft_mesh_pass(seed=seed + 100, n_train=n_train, n_test=n_test, shifted=False)
    rng = np.random.default_rng(seed + 200)
    df = pd.concat([base.X_train, base.X_test], ignore_index=True)

    n = len(df)
    beh = df["behavioral_lines"].fillna(0).to_numpy()
    t2b = df["test_to_beh"].fillna(0).to_numpy()
    rev_cnt = df["revision_count"].fillna(1).to_numpy()
    bus = df["bus_factor_min"].fillna(2.0).to_numpy()
    mig = df["has_schema_migration"].to_numpy()
    pol = df["has_policy_or_config"].to_numpy()
    comp_rev = df["comp_revert_rate_30d"].to_numpy()
    is_agent = (df["actor_kind"] == "agent").to_numpy().astype(float)

    logit_revert = (
        -4.10
        + 12.0 * comp_rev
        + 1.35 * ((beh > 300) & (t2b < 0.15)).astype(float)
        + 1.10 * ((bus <= 1.0) & (beh > 120)).astype(float)
        + 0.95 * mig
        + 0.70 * pol * is_agent
        + 0.30 * np.maximum(0.0, rev_cnt - 3.0)
        + rng.normal(0, 0.35, size=n)
    )
    y_rev = (rng.random(n) < _sigmoid(logit_revert)).astype(np.int64)
    # Ensure train has at least 8 positives for meaningful eval
    if y_rev[:n_train].sum() < 8:
        top_idx = np.argsort(-logit_revert[:n_train])[:10]
        y_rev[top_idx] = 1

    return TabularSplit(
        name="graft_revert_risk",
        domain="graft",
        kind="binary",
        seed=seed,
        X_train=df.iloc[:n_train].reset_index(drop=True),
        y_train=y_rev[:n_train],
        X_test=df.iloc[n_train:].reset_index(drop=True),
        y_test=y_rev[n_train:],
        cat_cols=base.cat_cols,
        group_col="component_key",
    )


def _make_graft_ci_duration(seed: int, n_train: int = 256, n_test: int = 192) -> TabularSplit:
    """RFC 0004 T2: Heavy-tailed CI check duration ETA (seconds, skewed + stalls)."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test

    defs = np.array(["rust-unit", "api-contract", "e2e-workerd", "sql-verify", "dashboard-build"])
    def_base = np.array([115.0, 28.0, 340.0, 42.0, 88.0])
    def_idx = rng.choice(len(defs), size=n, p=[0.30, 0.20, 0.20, 0.15, 0.15])
    definition = defs[def_idx]

    pools = np.array(["linux-32c", "linux-8c", "ephemeral-cf"])
    pool_mult = np.array([0.75, 1.45, 1.15])
    pool_idx = rng.choice(len(pools), size=n, p=[0.50, 0.30, 0.20])
    runner_pool = pools[pool_idx]

    files_changed = np.round(np.exp(rng.normal(1.5, 0.9, size=n))).clip(1, 200)
    behavioral_lines = np.round(np.exp(rng.normal(3.5, 1.2, size=n))).clip(0, 6000)
    stack_depth = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.55, 0.20, 0.12, 0.08, 0.05]).astype(float)
    touched_crates = np.round(1 + np.sqrt(files_changed) * rng.uniform(0.3, 1.1, size=n))
    cache_hit_bps = np.clip(rng.normal(7600, 1800, size=n), 0, 10000)
    def_p50_30d = def_base[def_idx] * rng.uniform(0.92, 1.08, size=n)
    def_p90_30d = def_p50_30d * rng.uniform(1.35, 1.9, size=n)
    pool_pickup_wait = np.exp(rng.normal(2.2, 0.8, size=n))
    hour_utc = rng.integers(0, 24, size=n).astype(float)
    peak_hour = ((hour_utc >= 14) & (hour_utc <= 21)).astype(float)
    frontier_depth = rng.poisson(lam=4.5, size=n).astype(float)
    has_lockfile = (rng.random(n) < 0.12).astype(float)
    has_schema = (rng.random(n) < 0.08).astype(float)

    # Nonlinear log-duration with cache misses, lockfile rebuilds, and occasional stalls
    cache_penalty = (1.0 - cache_hit_bps / 10000.0) * (0.95 if True else 0.0)
    log_dur = (
        np.log(def_base[def_idx] * pool_mult[pool_idx])
        + 0.18 * np.log1p(touched_crates)
        + 0.55 * cache_penalty * (definition != "api-contract").astype(float)
        + 0.45 * has_lockfile * (definition == "rust-unit").astype(float)
        + 0.25 * has_schema * (definition == "e2e-workerd").astype(float)
        + 0.14 * peak_hour
        + 0.03 * frontier_depth
        + rng.normal(0.0, 0.16, size=n)
    )
    # 7% intermittent slow-runner / retry stalls
    stall = np.where(rng.random(n) < 0.07, rng.uniform(1.4, 2.6, size=n), 1.0)
    duration_secs = np.clip(np.exp(log_dur) * stall + pool_pickup_wait * 0.25, 8.0, 3600.0)

    df = pd.DataFrame(
        {
            "definition": definition,
            "runner_pool": runner_pool,
            "files_changed": files_changed,
            "behavioral_lines": behavioral_lines,
            "stack_depth": stack_depth,
            "touched_crates": touched_crates,
            "cache_hit_bps": cache_hit_bps,
            "def_p50_30d": def_p50_30d,
            "def_p90_30d": def_p90_30d,
            "pool_pickup_wait": pool_pickup_wait,
            "hour_utc": hour_utc,
            "peak_hour": peak_hour,
            "frontier_depth": frontier_depth,
            "has_lockfile": has_lockfile,
            "has_schema": has_schema,
        }
    )
    for col in ["cache_hit_bps", "pool_pickup_wait"]:
        df.loc[rng.random(n) < 0.10, col] = np.nan

    return TabularSplit(
        name="graft_ci_duration_eta",
        domain="graft",
        kind="regression",
        seed=seed,
        X_train=df.iloc[:n_train].reset_index(drop=True),
        y_train=duration_secs[:n_train].astype(np.float64),
        X_test=df.iloc[n_train:].reset_index(drop=True),
        y_test=duration_secs[n_train:].astype(np.float64),
        cat_cols=["definition", "runner_pool"],
        group_col="definition",
    )


def _make_graft_queue_eta(seed: int, n_train: int = 256, n_test: int = 192) -> TabularSplit:
    """RFC 0004 T3: Merge queue landing ETA (seconds, nonlinear congestion + retries)."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test

    strategies = np.array(["nested_prefixes", "combinatorial_mesh", "batch_bisect"])
    strat_idx = rng.choice(len(strategies), size=n, p=[0.40, 0.45, 0.15])
    strategy = strategies[strat_idx]

    actor_classes = np.array(["human", "agent", "automation"])
    actor_idx = rng.choice(len(actor_classes), size=n, p=[0.45, 0.45, 0.10])
    actor_class = actor_classes[actor_idx]

    frontier_depth = rng.poisson(lam=6.0, size=n).astype(float).clip(1, 35)
    active_builds = np.minimum(frontier_depth, rng.integers(1, 10, size=n)).astype(float)
    stack_depth = rng.choice([1, 2, 3, 4], size=n, p=[0.55, 0.25, 0.12, 0.08]).astype(float)
    check_p50 = rng.uniform(60.0, 420.0, size=n)
    flake_rate = rng.beta(1.5, 16.0, size=n)
    conflict_prob = rng.beta(1.5, 9.0, size=n)
    priority_urgent = (rng.random(n) < 0.08).astype(float)
    pass_prior = rng.beta(8.0, 2.0, size=n)
    files_changed = np.round(np.exp(rng.normal(1.6, 0.9, size=n))).clip(1, 180)
    hour_utc = rng.integers(0, 24, size=n).astype(float)

    # Human WFQ priority (3:1:1), urgent jump, combinatorial bypass speedup
    wfq_factor = np.where(actor_class == "human", 0.72, 1.18)
    urgent_factor = np.where(priority_urgent > 0.5, 0.35, 1.0)
    mesh_speedup = np.where(strategy == "combinatorial_mesh", 0.70, 1.0)
    congestion = (frontier_depth / np.maximum(active_builds, 1.0)) * check_p50 * wfq_factor * mesh_speedup
    retry_overhead = (flake_rate * 2.2 + conflict_prob * 1.8 + (1.0 - pass_prior) * 1.2) * check_p50
    base_eta = (check_p50 + 0.55 * congestion + retry_overhead) * urgent_factor * (1.0 + 0.08 * (stack_depth - 1.0))
    eta_secs = np.clip(base_eta * np.exp(rng.normal(0.0, 0.18, size=n)), 20.0, 10800.0)

    df = pd.DataFrame(
        {
            "strategy": strategy,
            "actor_class": actor_class,
            "frontier_depth": frontier_depth,
            "active_builds": active_builds,
            "stack_depth": stack_depth,
            "check_p50": check_p50,
            "flake_rate": flake_rate,
            "conflict_prob": conflict_prob,
            "priority_urgent": priority_urgent,
            "pass_prior": pass_prior,
            "files_changed": files_changed,
            "hour_utc": hour_utc,
        }
    )
    return TabularSplit(
        name="graft_merge_queue_eta",
        domain="graft",
        kind="regression",
        seed=seed,
        X_train=df.iloc[:n_train].reset_index(drop=True),
        y_train=eta_secs[:n_train].astype(np.float64),
        X_test=df.iloc[n_train:].reset_index(drop=True),
        y_test=eta_secs[n_train:].astype(np.float64),
        cat_cols=["strategy", "actor_class"],
        group_col="strategy",
    )


def _public_splits(seeds: list[int]) -> list[TabularSplit]:
    out: list[TabularSplit] = []

    # 1. Breast Cancer (binary, 30 numerical)
    bc = load_breast_cancer(as_frame=True)
    for seed in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=256, test_size=200, random_state=seed)
        tr, te = next(sss.split(bc.data, bc.target))
        out.append(
            TabularSplit(
                name="public_breast_cancer",
                domain="public",
                kind="binary",
                seed=seed,
                X_train=bc.data.iloc[tr].reset_index(drop=True),
                y_train=bc.target.to_numpy()[tr].astype(np.int64),
                X_test=bc.data.iloc[te].reset_index(drop=True),
                y_test=bc.target.to_numpy()[te].astype(np.int64),
                cat_cols=[],
            )
        )

    # 2. Wine (3-class multiclass, 13 numerical)
    wine = load_wine(as_frame=True)
    for seed in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=120, test_size=58, random_state=seed)
        tr, te = next(sss.split(wine.data, wine.target))
        out.append(
            TabularSplit(
                name="public_wine",
                domain="public",
                kind="multiclass",
                seed=seed,
                X_train=wine.data.iloc[tr].reset_index(drop=True),
                y_train=wine.target.to_numpy()[tr].astype(np.int64),
                X_test=wine.data.iloc[te].reset_index(drop=True),
                y_test=wine.target.to_numpy()[te].astype(np.int64),
                cat_cols=[],
            )
        )

    # 3. Digits (10-class multiclass, 64 numerical — tests wider feature tables & 10-class head)
    digits = load_digits(as_frame=True)
    for seed in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=256, test_size=256, random_state=seed)
        tr, te = next(sss.split(digits.data, digits.target))
        out.append(
            TabularSplit(
                name="public_digits_10class",
                domain="public",
                kind="multiclass",
                seed=seed,
                X_train=digits.data.iloc[tr].reset_index(drop=True),
                y_train=digits.target.to_numpy()[tr].astype(np.int64),
                X_test=digits.data.iloc[te].reset_index(drop=True),
                y_test=digits.target.to_numpy()[te].astype(np.int64),
                cat_cols=[],
            )
        )

    # 4. Diabetes (real regression, 10 numerical)
    diab = load_diabetes(as_frame=True)
    for seed in seeds:
        ss = ShuffleSplit(n_splits=1, train_size=256, test_size=186, random_state=seed)
        tr, te = next(ss.split(diab.data))
        out.append(
            TabularSplit(
                name="public_diabetes",
                domain="public",
                kind="regression",
                seed=seed,
                X_train=diab.data.iloc[tr].reset_index(drop=True),
                y_train=diab.target.to_numpy()[tr].astype(np.float64),
                X_test=diab.data.iloc[te].reset_index(drop=True),
                y_test=diab.target.to_numpy()[te].astype(np.float64),
                cat_cols=[],
            )
        )

    return out


def build_benchmark_suite(seeds: list[int] | None = None) -> list[TabularSplit]:
    seeds = seeds or [11, 29, 47]
    splits: list[TabularSplit] = []
    for s in seeds:
        splits.append(_make_graft_mesh_pass(seed=s, shifted=False))
        splits.append(_make_graft_mesh_pass(seed=s + 1000, shifted=True))
        splits.append(_make_graft_revert_risk(seed=s))
        splits.append(_make_graft_ci_duration(seed=s))
        splits.append(_make_graft_queue_eta(seed=s))
    splits.extend(_public_splits(seeds))
    return splits
