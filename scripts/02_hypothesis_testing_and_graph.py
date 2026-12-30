"""Step 02: Statistical hypothesis testing and entity-graph analysis.

Sorts the raw unlabeled transaction dataset chronologically by UTC timestamp
(preserving original row index for artifact checks), evaluates null models for
identifier collisions and sharing, tests behavioral and structural fraud
hypotheses with exact counts, denominators, effect sizes, and Benjamini-Hochberg
FDR correction, and analyzes the user-device (and auxiliary IP/subnet) graphs
against randomized baselines.

All outputs are written to ``artifacts/hypotheses/``.
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import math
import platform
import re
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from scipy import stats

from fraud_detection.io_utils import (
    EXPECTED_COLUMNS,
    compute_file_sha256,
    ensure_dir,
    load_transactions_csv,
    load_yaml_config,
    resolve_path,
    save_csv,
    save_json,
    setup_logging,
)

PREFIX_DIGITS_RE = re.compile(r"^([A-Za-z_]+)(\d+)$")
MAD_TO_SIGMA = 0.6744897501960817
BENFORD_PROBS = np.array([math.log10(1.0 + 1.0 / d) for d in range(1, 10)], dtype=float)
EPOCH_UTC = pd.Timestamp("1970-01-01", tz="UTC")

PRIMARY = "#1F4E79"
SECONDARY = "#D95F02"
TERTIARY = "#2E8B57"
ACCENT = "#B22222"
PURPLE = "#6A4C93"
GRID = "#DCE1E5"


def _configure_plot_style() -> None:
    """Apply clean, consistent matplotlib styling for publication figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#B0B8BF",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D0D7DE",
        }
    )


def _safe_rate(count: int | float, denominator: int | float) -> float | None:
    """Return ``count / denominator`` or ``None`` when denominator is non-positive."""
    return float(count) / float(denominator) if denominator > 0 else None


def _safe_lift(obs: float | None, base: float | None) -> float | None:
    """Return ratio ``obs / base`` when both are valid and positive."""
    if obs is None or base is None or base <= 0.0:
        return None
    return float(obs) / float(base)


def _finite_or_none(val: Any) -> float | None:
    """Convert scalar to finite float or ``None``."""
    if val is None:
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _test_row(
    test_id: str,
    family: str,
    hypothesis: str,
    metric: str,
    count: int,
    denominator: int,
    test_name: str,
    statistic: float | None,
    p_value: float | None,
    *,
    observed_rate: float | None = None,
    baseline_rate: float | None = None,
    lift: float | None = None,
    effect_size_name: str | None = None,
    effect_size: float | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Build a standardized hypothesis-test result row."""
    return {
        "test_id": test_id,
        "family": family,
        "hypothesis": hypothesis,
        "metric": metric,
        "count": int(count),
        "denominator": int(denominator),
        "observed_rate": _finite_or_none(observed_rate),
        "baseline_rate": _finite_or_none(baseline_rate),
        "lift": _finite_or_none(lift),
        "effect_size_name": effect_size_name,
        "effect_size": _finite_or_none(effect_size),
        "test_name": test_name,
        "statistic": _finite_or_none(statistic),
        "p_value": _finite_or_none(p_value),
        "notes": notes,
    }


def _wilson_ci(count: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = count / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (max(0.0, center - margin), min(1.0, center + margin))


def _summarize_mc(observed: float, simulated: np.ndarray[Any, Any]) -> dict[str, Any]:
    """Summarize an observed scalar against a Monte Carlo array (Phipson-Smyth p-values)."""
    n_sim = int(simulated.size)
    mean_val = float(np.mean(simulated)) if n_sim > 0 else 0.0
    std_val = float(np.std(simulated, ddof=1)) if n_sim > 1 else 0.0
    p_up = float(1 + int(np.sum(simulated >= observed))) / float(n_sim + 1) if n_sim else None
    p_lo = float(1 + int(np.sum(simulated <= observed))) / float(n_sim + 1) if n_sim else None
    p_two = min(1.0, 2.0 * min(p_up, p_lo)) if (p_up is not None and p_lo is not None) else None
    return {
        "observed": float(observed),
        "mc_mean": mean_val,
        "mc_std": std_val,
        "mc_min": float(np.min(simulated)),
        "mc_p05": float(np.quantile(simulated, 0.05)),
        "mc_p50": float(np.quantile(simulated, 0.50)),
        "mc_p95": float(np.quantile(simulated, 0.95)),
        "mc_p99": float(np.quantile(simulated, 0.99)),
        "mc_max": float(np.max(simulated)),
        "z_score": (observed - mean_val) / std_val if std_val > 0.0 else None,
        "lift_vs_mc_mean": _safe_lift(float(observed), mean_val),
        "p_value_upper": p_up,
        "p_value_lower": p_lo,
        "p_value_two_sided": p_two,
    }


def _benjamini_hochberg(p_values: list[float | None]) -> list[float | None]:
    """Compute Benjamini-Hochberg FDR-adjusted p-values preserving ``None`` entries."""
    indexed = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if p is not None and math.isfinite(float(p))
    ]
    m = len(indexed)
    adjusted: list[float | None] = [None] * len(p_values)
    if m == 0:
        return adjusted
    indexed.sort(key=lambda pair: pair[1])
    raw_sorted = np.array([pair[1] for pair in indexed], dtype=float)
    scaled = raw_sorted * (float(m) / np.arange(1, m + 1, dtype=float))
    clipped = np.clip(np.minimum.accumulate(scaled[::-1])[::-1], 0.0, 1.0)
    for (orig_idx, _), adj_val in zip(indexed, clipped, strict=True):
        adjusted[orig_idx] = float(adj_val)
    return adjusted


def _pooled_chisquare(
    f_obs: np.ndarray[Any, Any],
    f_exp: np.ndarray[Any, Any],
    labels: list[str],
    min_expected: float = 5.0,
) -> dict[str, Any]:
    """Run Chi-square goodness-of-fit after pooling tail bins with expected < ``min_expected``."""
    obs_l = [float(x) for x in f_obs]
    exp_l = [float(x) for x in f_exp]
    lbl_l = list(labels)
    while len(exp_l) > 2 and exp_l[-1] < min_expected:
        last_obs = obs_l.pop()
        last_exp = exp_l.pop()
        obs_l[-1] += last_obs
        exp_l[-1] += last_exp
        lbl_l.pop()
        lbl_l[-1] = f"{lbl_l[-1].rstrip('+')}+"

    obs_a, exp_a = np.array(obs_l, dtype=float), np.array(exp_l, dtype=float)
    keep = exp_a > 0.0
    obs_a, exp_a = obs_a[keep], exp_a[keep]
    lbl_f = [lbl for lbl, flag in zip(lbl_l, keep, strict=True) if flag]
    if obs_a.size < 2 or exp_a.sum() <= 0.0 or obs_a.sum() <= 0.0:
        return {"statistic": None, "p_value": None, "df": 0, "num_bins": int(obs_a.size)}
    exp_norm = exp_a * (obs_a.sum() / exp_a.sum())
    res = stats.chisquare(f_obs=obs_a, f_exp=exp_norm)
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "df": int(obs_a.size - 1),
        "num_bins": int(obs_a.size),
        "min_expected_after_pooling": float(exp_norm.min()),
        "labels": lbl_f,
        "observed": obs_a.tolist(),
        "expected": exp_norm.tolist(),
    }


def _cramers_v(chi2_stat: float, n: int, rows: int, cols: int) -> float | None:
    """Compute Cramer's V effect size for a contingency table."""
    dim = min(rows - 1, cols - 1)
    return math.sqrt(chi2_stat / (float(n) * float(dim))) if n > 0 and dim > 0 else None


def _rank_biserial(u_stat: float, n1: int, n2: int) -> float | None:
    """Compute rank-biserial correlation from Mann-Whitney U statistic."""
    return 1.0 - (2.0 * u_stat) / float(n1 * n2) if n1 > 0 and n2 > 0 else None


def _binom_row(
    test_id: str,
    family: str,
    hypothesis: str,
    metric: str,
    count: int,
    denominator: int,
    base_p: float,
    alternative: str = "two-sided",
    notes: str = "",
) -> dict[str, Any]:
    """Run an exact binomial test and return a standardized result row."""
    obs_r = _safe_rate(count, denominator)
    p_c = min(max(float(base_p), 0.0), 1.0)
    p_val = (
        float(stats.binomtest(count, denominator, p_c, alternative=alternative).pvalue)
        if denominator > 0
        else None
    )
    return _test_row(
        test_id,
        family,
        hypothesis,
        metric,
        count,
        denominator,
        f"exact_binomial_{alternative}",
        float(count),
        p_val,
        observed_rate=obs_r,
        baseline_rate=p_c if denominator > 0 else None,
        lift=_safe_lift(obs_r, p_c),
        effect_size_name="rate_diff",
        effect_size=(obs_r - p_c) if obs_r is not None else None,
        notes=notes,
    )


def _fisher_row(
    test_id: str,
    family: str,
    hypothesis: str,
    metric: str,
    exp_pos: int,
    exp_tot: int,
    ctrl_pos: int,
    ctrl_tot: int,
    alternative: str = "two-sided",
    notes: str = "",
) -> dict[str, Any]:
    """Run Fisher's exact test on exposed vs. control binary counts."""
    obs_r, base_r = _safe_rate(exp_pos, exp_tot), _safe_rate(ctrl_pos, ctrl_tot)
    or_val: float | None = None
    p_val: float | None = None
    if exp_tot > 0 and ctrl_tot > 0:
        or_raw, p_raw = stats.fisher_exact(
            [[exp_pos, exp_tot - exp_pos], [ctrl_pos, ctrl_tot - ctrl_pos]],
            alternative=alternative,
        )
        or_val = _finite_or_none(or_raw)
        p_val = _finite_or_none(p_raw)
    return _test_row(
        test_id,
        family,
        hypothesis,
        metric,
        exp_pos,
        exp_tot,
        f"fisher_exact_{alternative}",
        or_val,
        p_val,
        observed_rate=obs_r,
        baseline_rate=base_r,
        lift=_safe_lift(obs_r, base_r),
        effect_size_name="odds_ratio",
        effect_size=or_val,
        notes=notes,
    )


def _infer_id_space(series: pd.Series) -> dict[str, Any]:
    """Infer integer ID space span from ``PREFIX + DIGITS`` identifier strings."""
    non_null = series.dropna().astype(str).str.strip()
    nums: list[int] = []
    d_lens: set[int] = set()
    prefixes: set[str] = set()
    non_match = 0
    for val in non_null:
        m = PREFIX_DIGITS_RE.match(val)
        if not m:
            non_match += 1
            continue
        prefixes.add(m.group(1))
        d_lens.add(len(m.group(2)))
        nums.append(int(m.group(2)))

    n_unique = int(non_null.nunique())
    if not nums or len(prefixes) != 1:
        return {
            "inferred_space_size": n_unique,
            "method": "fallback_unique_count",
            "unique_observed": n_unique,
            "non_matching_count": non_match,
        }
    lo, hi = min(nums), max(nums)
    span = hi - lo + 1
    nominal: int | None = None
    if len(d_lens) == 1:
        dl = next(iter(d_lens))
        nominal = 9 * (10 ** (dl - 1)) if (dl >= 2 and lo >= 10 ** (dl - 1)) else 10**dl
    return {
        "inferred_space_size": int(span),
        "method": "observed_numeric_span_max_minus_min_plus_1",
        "prefix": next(iter(prefixes)),
        "digit_lengths": sorted(d_lens),
        "min_num": int(lo),
        "max_num": int(hi),
        "observed_span": int(span),
        "nominal_fixed_digit_span": nominal,
        "unique_observed": n_unique,
        "non_matching_count": non_match,
    }


def _unique_targets_per_key(
    keys: np.ndarray[Any, Any],
    targets: np.ndarray[Any, Any],
    max_target_excl: int,
) -> np.ndarray[Any, Any]:
    """Return distinct ``targets`` counts for each present ``key``."""
    if keys.size == 0:
        return np.array([], dtype=np.int64)
    if (int(keys.max()) + 1) * int(max_target_excl) < (1 << 62):
        enc = keys.astype(np.int64) * np.int64(max_target_excl) + targets.astype(np.int64)
        uniq_k = np.unique(enc) // np.int64(max_target_excl)
    else:
        order = np.lexsort((targets, keys))
        ks, ts = keys[order], targets[order]
        keep = np.empty(ks.size, dtype=bool)
        keep[0] = True
        keep[1:] = (ks[1:] != ks[:-1]) | (ts[1:] != ts[:-1])
        uniq_k = ks[keep]
    counts = np.bincount(uniq_k)
    return counts[counts > 0].astype(np.int64)


def run_null_model_analysis(
    df: pd.DataFrame,
    n_sim: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Compare observed ID repetition & sharing against Poisson, Birthday & MC nulls."""
    valid = df[["user_id", "device_id"]].dropna()
    n_tx = int(valid.shape[0])
    u_space = _infer_id_space(valid["user_id"])
    d_space = _infer_id_space(valid["device_id"])
    m_u, m_d = int(u_space["inferred_space_size"]), int(d_space["inferred_space_size"])

    u_codes, u_uniques = pd.factorize(valid["user_id"], sort=False)
    d_codes, d_uniques = pd.factorize(valid["device_id"], sort=False)
    u_cnt, d_cnt = np.bincount(u_codes), np.bincount(d_codes)
    obs_upd = _unique_targets_per_key(d_codes, u_codes, len(u_uniques))
    obs_dpu = _unique_targets_per_key(u_codes, d_codes, len(d_uniques))
    obs_pair_rep = n_tx - int(np.sum(obs_upd))

    def _poisson_occ(counts: np.ndarray[Any, Any], space: int) -> dict[str, Any]:
        lam = float(n_tx) / float(space) if space > 0 else 0.0
        n_obs = int(counts.size)
        max_k = max(int(counts.max()) if n_obs else 0, 5)
        obs_h = np.bincount(counts, minlength=max_k + 1).astype(float)
        obs_h[0] = float(max(0, space - n_obs))
        ks = np.arange(max_k + 1, dtype=float)
        probs = stats.poisson.pmf(ks, lam)
        probs[-1] += max(0.0, 1.0 - float(probs.sum()))
        exp_h = probs * float(space)
        labels = [str(k) for k in range(max_k + 1)]
        p_pos = 1.0 - math.exp(-lam) if lam > 0 else 1.0
        exp_pos = (probs[1:] / p_pos) * float(n_obs)
        obs_cdf = np.cumsum(obs_h) / max(float(obs_h.sum()), 1.0)
        ks_disc = float(np.max(np.abs(obs_cdf - stats.poisson.cdf(ks, lam))))
        exp_uniq = float(space) * (1.0 - (1.0 - 1.0 / float(space)) ** n_tx)
        return {
            "space_size": space,
            "n_draws": n_tx,
            "lambda_poisson": lam,
            "expected_unique_birthday": exp_uniq,
            "expected_collisions_birthday": float(n_tx) - exp_uniq,
            "observed_unique": n_obs,
            "observed_collisions": n_tx - n_obs,
            "observed_histogram": {str(k): int(obs_h[k]) for k in range(max_k + 1)},
            "expected_poisson_histogram": {str(k): float(exp_h[k]) for k in range(max_k + 1)},
            "chi2_full_occupancy": _pooled_chisquare(obs_h, exp_h, labels),
            "chi2_truncated_positive": _pooled_chisquare(obs_h[1:], exp_pos, labels[1:]),
            "discrete_ks_stat": ks_disc,
        }

    u_poiss, d_poiss = _poisson_occ(u_cnt, m_u), _poisson_occ(d_cnt, m_d)

    rng = np.random.default_rng(seed)
    keys = (
        "unique_users",
        "unique_devices",
        "users_tx_ge_2",
        "users_tx_ge_3",
        "max_tx_per_user",
        "devices_tx_ge_2",
        "devices_tx_ge_3",
        "max_tx_per_device",
        "devices_users_ge_2",
        "devices_users_ge_3",
        "max_users_per_device",
        "users_devices_ge_2",
        "users_devices_ge_3",
        "exact_pair_repeats",
    )
    mc = {k: np.empty(n_sim, dtype=float) for k in keys}
    for i in range(n_sim):
        su = rng.integers(0, m_u, size=n_tx, dtype=np.int64)
        sd = rng.integers(0, m_d, size=n_tx, dtype=np.int64)
        uc = np.bincount(su)
        uc = uc[uc > 0]
        dc = np.bincount(sd)
        dc = dc[dc > 0]
        upd = _unique_targets_per_key(sd, su, m_u)
        dpu = _unique_targets_per_key(su, sd, m_d)
        mc["unique_users"][i], mc["unique_devices"][i] = uc.size, dc.size
        mc["users_tx_ge_2"][i], mc["users_tx_ge_3"][i] = np.sum(uc >= 2), np.sum(uc >= 3)
        mc["max_tx_per_user"][i] = uc.max()
        mc["devices_tx_ge_2"][i], mc["devices_tx_ge_3"][i] = np.sum(dc >= 2), np.sum(dc >= 3)
        mc["max_tx_per_device"][i] = dc.max()
        mc["devices_users_ge_2"][i], mc["devices_users_ge_3"][i] = (
            np.sum(upd >= 2),
            np.sum(upd >= 3),
        )
        mc["max_users_per_device"][i] = upd.max()
        mc["users_devices_ge_2"][i], mc["users_devices_ge_3"][i] = (
            np.sum(dpu >= 2),
            np.sum(dpu >= 3),
        )
        mc["exact_pair_repeats"][i] = n_tx - int(np.sum(upd))

    obs = {
        "unique_users": float(u_cnt.size),
        "unique_devices": float(d_cnt.size),
        "users_tx_ge_2": float(np.sum(u_cnt >= 2)),
        "users_tx_ge_3": float(np.sum(u_cnt >= 3)),
        "max_tx_per_user": float(u_cnt.max()),
        "devices_tx_ge_2": float(np.sum(d_cnt >= 2)),
        "devices_tx_ge_3": float(np.sum(d_cnt >= 3)),
        "max_tx_per_device": float(d_cnt.max()),
        "devices_users_ge_2": float(np.sum(obs_upd >= 2)),
        "devices_users_ge_3": float(np.sum(obs_upd >= 3)),
        "max_users_per_device": float(obs_upd.max()),
        "users_devices_ge_2": float(np.sum(obs_dpu >= 2)),
        "users_devices_ge_3": float(np.sum(obs_dpu >= 3)),
        "exact_pair_repeats": float(obs_pair_rep),
    }
    mc_sum = {k: _summarize_mc(obs[k], mc[k]) for k in keys}

    # Conditional permutation holding exact observed user/device degree marginals fixed.
    perm_rep, perm_du2 = np.empty(n_sim, dtype=float), np.empty(n_sim, dtype=float)
    for i in range(n_sim):
        upd_p = _unique_targets_per_key(rng.permutation(d_codes), u_codes, len(u_uniques))
        perm_du2[i] = np.sum(upd_p >= 2)
        perm_rep[i] = n_tx - int(np.sum(upd_p))
    perm_sum = {
        "exact_pair_repeats": _summarize_mc(float(obs_pair_rep), perm_rep),
        "devices_users_ge_2": _summarize_mc(obs["devices_users_ge_2"], perm_du2),
    }

    fam = "null_model_id_sharing"
    tests = [
        _test_row(
            "H1_01",
            fam,
            "Users with >=2 tx differ from uniform occupancy null",
            "users_tx_ge_2",
            int(obs["users_tx_ge_2"]),
            int(obs["unique_users"]),
            "mc_uniform_occupancy_two_sided",
            obs["users_tx_ge_2"],
            mc_sum["users_tx_ge_2"]["p_value_two_sided"],
            observed_rate=obs["users_tx_ge_2"] / obs["unique_users"],
            baseline_rate=mc_sum["users_tx_ge_2"]["mc_mean"] / mc_sum["unique_users"]["mc_mean"],
            lift=mc_sum["users_tx_ge_2"]["lift_vs_mc_mean"],
            effect_size_name="mc_z_score",
            effect_size=mc_sum["users_tx_ge_2"]["z_score"],
            notes=f"M_user={m_u}, N={n_tx}, n_sim={n_sim}",
        ),
        _test_row(
            "H1_02",
            fam,
            "User full occupancy matches Poisson(N/M_user)",
            "tx_per_user_chi2_full",
            u_poiss["observed_collisions"],
            n_tx,
            "chisquare_gof_pooled",
            u_poiss["chi2_full_occupancy"]["statistic"],
            u_poiss["chi2_full_occupancy"]["p_value"],
            observed_rate=u_poiss["observed_collisions"] / n_tx,
            baseline_rate=u_poiss["expected_collisions_birthday"] / n_tx,
            lift=_safe_lift(
                u_poiss["observed_collisions"], u_poiss["expected_collisions_birthday"]
            ),
            effect_size_name="discrete_ks",
            effect_size=u_poiss["discrete_ks_stat"],
            notes=f"df={u_poiss['chi2_full_occupancy']['df']}, M_user={m_u}",
        ),
        _test_row(
            "H1_03",
            fam,
            "Devices with >=2 tx differ from uniform occupancy null",
            "devices_tx_ge_2",
            int(obs["devices_tx_ge_2"]),
            int(obs["unique_devices"]),
            "mc_uniform_occupancy_two_sided",
            obs["devices_tx_ge_2"],
            mc_sum["devices_tx_ge_2"]["p_value_two_sided"],
            observed_rate=obs["devices_tx_ge_2"] / obs["unique_devices"],
            baseline_rate=(
                mc_sum["devices_tx_ge_2"]["mc_mean"] / mc_sum["unique_devices"]["mc_mean"]
            ),
            lift=mc_sum["devices_tx_ge_2"]["lift_vs_mc_mean"],
            effect_size_name="mc_z_score",
            effect_size=mc_sum["devices_tx_ge_2"]["z_score"],
            notes=f"M_device={m_d}, N={n_tx}, n_sim={n_sim}",
        ),
        _test_row(
            "H1_04",
            fam,
            "Device full occupancy matches Poisson(N/M_device)",
            "tx_per_device_chi2_full",
            d_poiss["observed_collisions"],
            n_tx,
            "chisquare_gof_pooled",
            d_poiss["chi2_full_occupancy"]["statistic"],
            d_poiss["chi2_full_occupancy"]["p_value"],
            observed_rate=d_poiss["observed_collisions"] / n_tx,
            baseline_rate=d_poiss["expected_collisions_birthday"] / n_tx,
            lift=_safe_lift(
                d_poiss["observed_collisions"], d_poiss["expected_collisions_birthday"]
            ),
            effect_size_name="discrete_ks",
            effect_size=d_poiss["discrete_ks_stat"],
            notes=f"df={d_poiss['chi2_full_occupancy']['df']}, M_device={m_d}",
        ),
        _test_row(
            "H1_05",
            fam,
            "Shared devices (>=2 unique users) differ from uniform null",
            "devices_users_ge_2",
            int(obs["devices_users_ge_2"]),
            int(obs["unique_devices"]),
            "mc_uniform_occupancy_two_sided",
            obs["devices_users_ge_2"],
            mc_sum["devices_users_ge_2"]["p_value_two_sided"],
            observed_rate=obs["devices_users_ge_2"] / obs["unique_devices"],
            baseline_rate=mc_sum["devices_users_ge_2"]["mc_mean"]
            / mc_sum["unique_devices"]["mc_mean"],
            lift=mc_sum["devices_users_ge_2"]["lift_vs_mc_mean"],
            effect_size_name="mc_z_score",
            effect_size=mc_sum["devices_users_ge_2"]["z_score"],
            notes=f"p_upper={mc_sum['devices_users_ge_2']['p_value_upper']:.6f}",
        ),
        _test_row(
            "H1_06",
            fam,
            "Shared devices (>=3 unique users) differ from uniform null",
            "devices_users_ge_3",
            int(obs["devices_users_ge_3"]),
            int(obs["unique_devices"]),
            "mc_uniform_occupancy_two_sided",
            obs["devices_users_ge_3"],
            mc_sum["devices_users_ge_3"]["p_value_two_sided"],
            observed_rate=obs["devices_users_ge_3"] / obs["unique_devices"],
            baseline_rate=mc_sum["devices_users_ge_3"]["mc_mean"]
            / mc_sum["unique_devices"]["mc_mean"],
            lift=mc_sum["devices_users_ge_3"]["lift_vs_mc_mean"],
            effect_size_name="mc_z_score",
            effect_size=mc_sum["devices_users_ge_3"]["z_score"],
            notes=f"p_upper={mc_sum['devices_users_ge_3']['p_value_upper']:.6f}",
        ),
        _test_row(
            "H1_07",
            fam,
            "Max tx per device differs from uniform occupancy null",
            "max_tx_per_device",
            int(obs["max_tx_per_device"]),
            n_tx,
            "mc_uniform_occupancy_two_sided",
            obs["max_tx_per_device"],
            mc_sum["max_tx_per_device"]["p_value_two_sided"],
            observed_rate=obs["max_tx_per_device"] / n_tx,
            baseline_rate=mc_sum["max_tx_per_device"]["mc_mean"] / n_tx,
            lift=mc_sum["max_tx_per_device"]["lift_vs_mc_mean"],
            effect_size_name="mc_z_score",
            effect_size=mc_sum["max_tx_per_device"]["z_score"],
            notes=f"mc_mean={mc_sum['max_tx_per_device']['mc_mean']:.2f}",
        ),
        _test_row(
            "H1_08",
            fam,
            "Exact (user, device) pair repeats exceed fixed-marginal permutation",
            "exact_pair_repeats_perm",
            int(obs_pair_rep),
            n_tx,
            "permutation_fixed_marginals_two_sided",
            float(obs_pair_rep),
            perm_sum["exact_pair_repeats"]["p_value_two_sided"],
            observed_rate=obs_pair_rep / n_tx,
            baseline_rate=perm_sum["exact_pair_repeats"]["mc_mean"] / n_tx,
            lift=perm_sum["exact_pair_repeats"]["lift_vs_mc_mean"],
            effect_size_name="mc_z_score",
            effect_size=perm_sum["exact_pair_repeats"]["z_score"],
            notes="Tests sticky user-device pairing given observed marginal counts",
        ),
    ]
    res = {
        "n_transactions": n_tx,
        "n_simulations": n_sim,
        "seed": seed,
        "user_id_space": u_space,
        "device_id_space": d_space,
        "user_poisson_occupancy": u_poiss,
        "device_poisson_occupancy": d_poiss,
        "monte_carlo_uniform_allocation": mc_sum,
        "monte_carlo_fixed_marginals_permutation": perm_sum,
    }
    plot_data = {
        "user_poisson": u_poiss,
        "device_poisson": d_poiss,
        "mc_dev_users_ge_2": mc["devices_users_ge_2"],
        "obs_dev_users_ge_2": obs["devices_users_ge_2"],
        "mc_max_tx_dev": mc["max_tx_per_device"],
        "obs_max_tx_dev": obs["max_tx_per_device"],
    }
    return res, tests, plot_data


def _uniform_gap_prob(sizes: np.ndarray[Any, Any], window_s: float, span_s: float) -> float:
    """Exact ``P(gap <= window_s)`` for consecutive uniform spacings on ``[0, span_s]``."""
    if span_s <= 0.0 or window_s <= 0.0:
        return 0.0
    if window_s >= span_s:
        return 1.0
    multi = sizes[sizes >= 2]
    if multi.size == 0:
        return 0.0
    weights = (multi - 1).astype(float)
    probs = 1.0 - np.power(1.0 - window_s / span_s, multi.astype(float))
    return float(np.sum(weights * probs) / np.sum(weights))


def run_velocity_analysis(
    sorted_df: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Analyze consecutive inter-arrival times for user, device, IP, and global stream."""
    span_s = float((sorted_df["timestamp"].max() - sorted_df["timestamp"].min()).total_seconds())
    windows = (("1min", 60.0), ("10min", 600.0), ("1h", 3600.0), ("6h", 21600.0), ("24h", 86400.0))

    entities: dict[str, Any] = {}
    gaps_map: dict[str, np.ndarray[Any, Any]] = {}
    tests: list[dict[str, Any]] = []
    idx = 1

    for col, label in (("user_id", "user"), ("device_id", "device"), ("ip_address", "ip")):
        arr = (
            sorted_df.groupby(col, sort=False)["timestamp"]
            .diff()
            .dt.total_seconds()
            .dropna()
            .to_numpy(dtype=float)
        )
        gaps_map[label] = arr
        n_pairs = int(arr.size)
        sizes = sorted_df.groupby(col, sort=False).size().to_numpy(dtype=np.int64)
        w_stats: dict[str, Any] = {}
        for w_name, w_sec in windows:
            cnt = int(np.sum(arr <= w_sec)) if n_pairs else 0
            obs_r = _safe_rate(cnt, n_pairs)
            base_p = _uniform_gap_prob(sizes, w_sec, span_s)
            w_stats[w_name] = {
                "window_seconds": w_sec,
                "count": cnt,
                "denominator": n_pairs,
                "observed_rate": obs_r,
                "baseline_uniform_rate": base_p,
                "lift": _safe_lift(obs_r, base_p),
            }
            if label in ("user", "device") and w_name in ("1min", "10min", "1h", "6h"):
                tests.append(
                    _binom_row(
                        f"H2_{idx:02d}",
                        "velocity",
                        f"Same-{label} consecutive gaps <= {w_name} differ from uniform null",
                        f"{label}_gap_le_{w_name}",
                        cnt,
                        n_pairs,
                        base_p,
                        notes=f"Beta(1,k) analytical null over span={span_s:.1f}s",
                    )
                )
                idx += 1
        entities[label] = {
            "num_consecutive_pairs": n_pairs,
            "num_entities_with_pairs": int(np.sum(sizes >= 2)),
            "min_seconds": float(np.min(arr)) if n_pairs else None,
            "p05_seconds": float(np.quantile(arr, 0.05)) if n_pairs else None,
            "median_seconds": float(np.median(arr)) if n_pairs else None,
            "p95_seconds": float(np.quantile(arr, 0.95)) if n_pairs else None,
            "max_seconds": float(np.max(arr)) if n_pairs else None,
            "windows": w_stats,
        }

    g_gaps = sorted_df["timestamp"].diff().dt.total_seconds().dropna().to_numpy(dtype=float)
    gaps_map["global"] = g_gaps
    mean_gap = float(np.mean(g_gaps)) if g_gaps.size else 0.0
    ks_s = ks_p = None
    if g_gaps.size >= 5 and mean_gap > 0.0:
        ks_r = stats.kstest(g_gaps, "expon", args=(0.0, mean_gap))
        ks_s, ks_p = float(ks_r.statistic), float(ks_r.pvalue)
        tests.append(
            _test_row(
                f"H2_{idx:02d}",
                "velocity",
                "Global sorted inter-arrival times follow Exponential(mean)",
                "global_interarrival_ks_expon",
                int(g_gaps.size),
                int(sorted_df.shape[0]),
                "ks_1samp_exponential",
                ks_s,
                ks_p,
                effect_size_name="ks_statistic",
                effect_size=ks_s,
                notes=f"mean_gap={mean_gap:.4f}s, zero_gaps={int(np.sum(g_gaps == 0.0))}",
            )
        )

    res = {
        "observation_span_seconds": span_s,
        "entities": entities,
        "global_interarrival": {
            "count": int(g_gaps.size),
            "mean_seconds": mean_gap if g_gaps.size else None,
            "std_seconds": float(np.std(g_gaps, ddof=1)) if g_gaps.size > 1 else None,
            "median_seconds": float(np.median(g_gaps)) if g_gaps.size else None,
            "zero_gap_count": int(np.sum(g_gaps == 0.0)),
            "ks_vs_exponential_stat": ks_s,
            "ks_vs_exponential_p": ks_p,
        },
    }
    return res, tests, {"gaps": gaps_map, "entities": entities}


def run_amount_and_card_testing(
    sorted_df: pd.DataFrame,
    robust_z_thresh: float = 3.5,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    """Evaluate small-amount card-testing sequences and high-amount tail anomalies."""
    work = sorted_df.copy()
    amt_arr = work["amount"].to_numpy(dtype=float)
    valid_m = np.isfinite(amt_arr)
    n_valid = int(np.sum(valid_m))
    amt = work.loc[valid_m, "amount"]

    small_counts: dict[str, dict[str, Any]] = {
        "lt_1": {"count": int((amt < 1.0).sum()), "denominator": n_valid},
        "lt_5": {"count": int((amt < 5.0).sum()), "denominator": n_valid},
        "lte_5": {"count": int((amt <= 5.0).sum()), "denominator": n_valid},
        "lt_10": {"count": int((amt < 10.0).sum()), "denominator": n_valid},
    }
    for item in small_counts.values():
        item["rate"] = _safe_rate(item["count"], item["denominator"])

    ts_sec = (work["timestamp"] - EPOCH_UTC).dt.total_seconds().to_numpy(dtype=float)
    windows = (("10min", 600.0), ("1h", 3600.0), ("6h", 21600.0), ("24h", 86400.0))
    followups: dict[str, Any] = {}
    tests: list[dict[str, Any]] = []
    idx = 1

    for col, label in (("user_id", "user"), ("device_id", "device")):
        e_map: dict[str, Any] = {}
        grp_idx = work.groupby(col, sort=False).indices
        for cut in (1.0, 5.0, 10.0):
            for target in (50.0, 100.0):
                for w_name, w_sec in windows:
                    s_tot = s_hit = o_tot = o_hit = 0
                    for pos in grp_idx.values():
                        if pos.size < 2:
                            continue
                        for j in range(pos.size - 1):
                            c_i, n_i = pos[j], pos[j + 1]
                            c_a, n_a = amt_arr[c_i], amt_arr[n_i]
                            if not math.isfinite(c_a):
                                continue
                            # Fixed follow-up threshold avoids mechanical confounding from 5 * c_a.
                            hit = (
                                (ts_sec[n_i] - ts_sec[c_i]) <= w_sec
                                and math.isfinite(n_a)
                                and n_a >= target
                            )
                            if c_a < cut:
                                s_tot += 1
                                s_hit += int(hit)
                            else:
                                o_tot += 1
                                o_hit += int(hit)
                    key = f"small_lt_{int(cut)}_to_ge_{int(target)}_within_{w_name}"
                    e_map[key] = {
                        "small_with_next_tx": s_tot,
                        "small_followed_by_large": s_hit,
                        "small_rate": _safe_rate(s_hit, s_tot),
                        "other_with_next_tx": o_tot,
                        "other_followed_by_large": o_hit,
                        "other_rate": _safe_rate(o_hit, o_tot),
                    }
                    if cut in (1.0, 5.0) and target == 50.0 and w_name in ("1h", "24h"):
                        tests.append(
                            _fisher_row(
                                f"H3_{idx:02d}",
                                "amount_card_testing",
                                f"Small (<${int(cut)}) more often followed in {w_name} by >=$50 "
                                f"on same {label}",
                                f"{label}_{key}",
                                s_hit,
                                s_tot,
                                o_hit,
                                o_tot,
                                alternative="greater",
                                notes="Fixed $50 target for both exposed and control groups",
                            )
                        )
                        idx += 1
        followups[label] = e_map

    g_p95, g_p99 = float(amt.quantile(0.95)), float(amt.quantile(0.99))
    work["is_high_global_p95"] = valid_m & (amt_arr > g_p95)
    work["is_high_global_p99"] = valid_m & (amt_arr > g_p99)
    work["is_small_lt_5"] = valid_m & (amt_arr < 5.0)

    cat_thresh: dict[str, Any] = {}
    c_p95 = np.zeros(work.shape[0], dtype=bool)
    c_p99 = np.zeros(work.shape[0], dtype=bool)
    c_rz = np.zeros(work.shape[0], dtype=bool)
    c_rzl = np.zeros(work.shape[0], dtype=bool)

    for cat, grp in work.groupby("merchant_category", sort=True):
        vals = grp["amount"].to_numpy(dtype=float)
        fin = np.isfinite(vals)
        vf = vals[fin]
        if vf.size == 0:
            continue
        p95, p99 = float(np.quantile(vf, 0.95)), float(np.quantile(vf, 0.99))
        med = float(np.median(vf))
        mad = float(np.median(np.abs(vf - med)))
        lv = np.log1p(np.maximum(vf, 0.0))
        lmed = float(np.median(lv))
        lmad = float(np.median(np.abs(lv - lmed)))
        rz = MAD_TO_SIGMA * (vals - med) / mad if mad > 0 else np.full_like(vals, np.nan)
        rzl = (
            MAD_TO_SIGMA * (np.log1p(np.maximum(vals, 0.0)) - lmed) / lmad
            if lmad > 0
            else np.full_like(vals, np.nan)
        )
        pos = work.index.get_indexer(grp.index)
        mp95, mp99 = fin & (vals > p95), fin & (vals > p99)
        mrz = fin & np.isfinite(rz) & (rz > robust_z_thresh)
        mrzl = fin & np.isfinite(rzl) & (rzl > robust_z_thresh)
        c_p95[pos], c_p99[pos], c_rz[pos], c_rzl[pos] = mp95, mp99, mrz, mrzl
        cat_thresh[str(cat)] = {
            "count": int(vf.size),
            "median": med,
            "mad": mad,
            "p95": p95,
            "p99": p99,
            "gt_p95_count": int(mp95.sum()),
            "gt_p99_count": int(mp99.sum()),
            "robust_z_raw_gt_thresh": int(mrz.sum()),
            "robust_z_log_gt_thresh": int(mrzl.sum()),
        }

    work["is_high_cat_p95"], work["is_high_cat_p99"] = c_p95, c_p99
    u_freq = work["user_id"].map(work["user_id"].value_counts())
    d_freq = work["device_id"].map(work["device_id"].value_counts())
    for label, rep_m in (("repeat_user", u_freq >= 2), ("repeat_device", d_freq >= 2)):
        em = valid_m & rep_m.to_numpy(dtype=bool)
        cm = valid_m & (~rep_m.to_numpy(dtype=bool))
        tests.append(
            _fisher_row(
                f"H3_{idx:02d}",
                "amount_card_testing",
                f"High-amount (>category P95) enriched in {label} transactions",
                f"high_cat_p95_given_{label}",
                int(np.sum(em & c_p95)),
                int(np.sum(em)),
                int(np.sum(cm & c_p95)),
                int(np.sum(cm)),
            )
        )
        idx += 1

    res = {
        "valid_amount_count": n_valid,
        "robust_z_threshold": robust_z_thresh,
        "small_amounts": small_counts,
        "card_testing_followups": followups,
        "high_amounts_overall": {
            "global_p95": g_p95,
            "global_p99": g_p99,
            "gt_global_p95": int(work["is_high_global_p95"].sum()),
            "gt_global_p99": int(work["is_high_global_p99"].sum()),
            "gt_cat_p95": int(c_p95.sum()),
            "gt_cat_p99": int(c_p99.sum()),
            "cat_robust_z_raw_gt_thresh": int(c_rz.sum()),
            "cat_robust_z_log_gt_thresh": int(c_rzl.sum()),
        },
        "per_category_thresholds": cat_thresh,
    }
    return res, tests, work


def run_country_switch_analysis(
    sorted_df: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Test consecutive country switches and short-window impossible travel."""
    shares = sorted_df["country"].dropna().value_counts(normalize=True).to_numpy(dtype=float)
    hhi = float(np.sum(np.square(shares)))
    rand_p = 1.0 - hhi
    res: dict[str, Any] = {
        "country_hhi": hhi,
        "random_independent_switch_prob": rand_p,
        "entities": {},
    }
    tests: list[dict[str, Any]] = []
    idx = 1

    for col, label in (("user_id", "user"), ("device_id", "device")):
        prev_c = sorted_df.groupby(col, sort=False)["country"].shift(1)
        prev_t = sorted_df.groupby(col, sort=False)["timestamp"].shift(1)
        pair_m = prev_c.notna() & sorted_df["country"].notna()
        n_pairs = int(pair_m.sum())
        sw = pair_m & (sorted_df["country"] != prev_c)
        n_sw = int(sw.sum())
        gap_s = (sorted_df["timestamp"] - prev_t).dt.total_seconds()

        by_w: dict[str, Any] = {}
        for w_name, w_sec in (("10min", 600.0), ("1h", 3600.0), ("6h", 21600.0), ("24h", 86400.0)):
            wm = pair_m & (gap_s <= w_sec)
            wn, wsw = int(wm.sum()), int((wm & sw).sum())
            by_w[w_name] = {
                "pairs_in_window": wn,
                "switches_in_window": wsw,
                "switch_rate_in_window": _safe_rate(wsw, wn),
                "share_of_all_pairs": _safe_rate(wsw, n_pairs),
            }

        res["entities"][label] = {
            "num_consecutive_pairs": n_pairs,
            "num_country_switches": n_sw,
            "switch_rate": _safe_rate(n_sw, n_pairs),
            "lift_vs_random": _safe_lift(_safe_rate(n_sw, n_pairs), rand_p),
            "min_switch_gap_seconds": float(gap_s[sw].min()) if n_sw else None,
            "median_switch_gap_seconds": float(gap_s[sw].median()) if n_sw else None,
            "by_window": by_w,
        }
        tests.append(
            _binom_row(
                f"H4_{idx:02d}",
                "country_switch",
                f"Same-{label} country-switch rate differs from random baseline",
                f"{label}_country_switch_rate",
                n_sw,
                n_pairs,
                rand_p,
                notes=f"Baseline 1 - sum(p_c^2) = {rand_p:.6f}",
            )
        )
        idx += 1
        sm, lm = pair_m & (gap_s <= 21600.0), pair_m & (gap_s > 21600.0)
        tests.append(
            _fisher_row(
                f"H4_{idx:02d}",
                "country_switch",
                f"Same-{label} switch rate differs for gaps <= 6h vs > 6h",
                f"{label}_switch_le_6h_vs_gt_6h",
                int((sm & sw).sum()),
                int(sm.sum()),
                int((lm & sw).sum()),
                int(lm.sum()),
            )
        )
        idx += 1

    return res, tests


def run_benford_and_round_amounts(
    raw_amount: pd.Series,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Test Benford's Law, cents uniformity, and round/psychological amount endings."""
    first_digits: list[int] = []
    cents_list: list[int] = []
    exact_int = mult_10 = mult_50 = mult_100 = end_99 = end_95 = end_50 = 0

    for val in raw_amount.dropna().astype(str).str.strip():
        try:
            dec = Decimal(val)
        except InvalidOperation:
            continue
        if not dec.is_finite() or dec <= 0:
            continue
        for d in dec.normalize().as_tuple().digits:
            if d != 0:
                first_digits.append(int(d))
                break
        c_dec = dec * Decimal(100)
        if c_dec == c_dec.to_integral_value():
            c_int = int(c_dec)
            rem = c_int % 100
            cents_list.append(rem)
            if rem == 0:
                exact_int += 1
                whole = c_int // 100
                mult_10 += int(whole % 10 == 0)
                mult_50 += int(whole % 50 == 0)
                mult_100 += int(whole % 100 == 0)
            elif rem == 99:
                end_99 += 1
            elif rem == 95:
                end_95 += 1
            elif rem == 50:
                end_50 += 1

    n_pos, n_cents = len(first_digits), len(cents_list)
    fd_arr = np.array(first_digits, dtype=np.int64)
    obs_c = np.array([int(np.sum(fd_arr == d)) for d in range(1, 10)], dtype=float)
    exp_c = BENFORD_PROBS * float(n_pos)
    obs_p = obs_c / max(float(n_pos), 1.0)
    mad = float(np.mean(np.abs(obs_p - BENFORD_PROBS)))
    b_chi = stats.chisquare(obs_c, f_exp=exp_c) if n_pos else None

    c_hist = np.bincount(np.array(cents_list, dtype=np.int64), minlength=100).astype(float)
    c_chi = stats.chisquare(c_hist, f_exp=np.full(100, n_cents / 100.0)) if n_cents >= 100 else None

    fam = "benford_and_digits"
    tests = [
        _test_row(
            "H5_01",
            fam,
            "First significant digit conforms to Benford's Law",
            "first_digit_benford_chi2",
            n_pos,
            n_pos,
            "chisquare_gof_benford",
            float(b_chi.statistic) if b_chi else None,
            float(b_chi.pvalue) if b_chi else None,
            effect_size_name="nigrini_mad",
            effect_size=mad,
            notes="MAD: <0.006 close, 0.006-0.012 acceptable, 0.012-0.015 marginal",
        ),
        _test_row(
            "H5_02",
            fam,
            "Cents (00..99) are uniformly distributed",
            "cents_uniformity_chi2",
            n_cents,
            n_pos,
            "chisquare_gof_uniform_100",
            float(c_chi.statistic) if c_chi else None,
            float(c_chi.pvalue) if c_chi else None,
            observed_rate=_safe_rate(n_cents, n_pos),
            baseline_rate=1.0,
            effect_size_name="chi2_per_df",
            effect_size=(float(c_chi.statistic) / 99.0) if c_chi else None,
            notes="df=99",
        ),
    ]
    round_specs = (
        ("H5_03", "exact_integer_00", exact_int, 0.01),
        ("H5_04", "multiple_of_10", mult_10, 0.001),
        ("H5_05", "multiple_of_50", mult_50, 0.0002),
        ("H5_06", "multiple_of_100", mult_100, 0.0001),
        ("H5_07", "ending_99", end_99, 0.01),
        ("H5_08", "ending_95", end_95, 0.01),
        ("H5_09", "ending_50", end_50, 0.01),
    )
    round_sum: dict[str, Any] = {}
    for tid, name, cnt, bp in round_specs:
        r_obs = _safe_rate(cnt, n_cents)
        round_sum[name] = {
            "count": cnt,
            "denominator": n_cents,
            "observed_rate": r_obs,
            "uniform_cents_baseline": bp,
            "lift": _safe_lift(r_obs, bp),
        }
        tests.append(
            _binom_row(
                tid,
                fam,
                f"Pattern '{name}' differs from uniform-cents baseline",
                name,
                cnt,
                n_cents,
                bp,
            )
        )

    res = {
        "n_positive_amounts": n_pos,
        "n_exact_two_decimal": n_cents,
        "benford": {
            "digits": [str(d) for d in range(1, 10)],
            "observed_counts": [int(x) for x in obs_c],
            "expected_counts": [float(x) for x in exp_c],
            "observed_props": [float(x) for x in obs_p],
            "expected_props": [float(x) for x in BENFORD_PROBS],
            "nigrini_mad": mad,
            "chi2_statistic": float(b_chi.statistic) if b_chi else None,
            "p_value": float(b_chi.pvalue) if b_chi else None,
        },
        "cents_uniformity": {
            "chi2_statistic": float(c_chi.statistic) if c_chi else None,
            "p_value": float(c_chi.pvalue) if c_chi else None,
            "min_bin_count": int(c_hist.min()),
            "max_bin_count": int(c_hist.max()),
        },
        "round_amounts": round_sum,
    }
    return res, tests, {"obs_props": obs_p, "round_summary": round_sum, "mad": mad}


def run_temporal_and_microsecond_analysis(
    sorted_df: pd.DataFrame,
    night_hours: set[int],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Test hourly/daily uniformity, night-vs-day shifts, local_hour, and microseconds."""
    n_rows = int(sorted_df.shape[0])
    utc_h = sorted_df["timestamp"].dt.hour.astype(int)
    loc_num = pd.to_numeric(sorted_df["local_hour"], errors="coerce")
    loc_ok = loc_num.notna() & (loc_num % 1 == 0) & loc_num.between(0, 23)
    loc_h = loc_num[loc_ok].astype(int)
    n_comp = int(loc_ok.sum())

    all_h = pd.Index(range(24))
    u_hc = utc_h.value_counts().reindex(all_h, fill_value=0).to_numpy(dtype=float)
    l_hc = loc_h.value_counts().reindex(all_h, fill_value=0).to_numpy(dtype=float)
    chi_u = stats.chisquare(u_hc, f_exp=np.full(24, u_hc.sum() / 24.0))
    chi_l = stats.chisquare(l_hc, f_exp=np.full(24, l_hc.sum() / 24.0)) if n_comp else None

    dow_c = (
        sorted_df["timestamp"]
        .dt.dayofweek.value_counts()
        .reindex(range(7), fill_value=0)
        .to_numpy(dtype=float)
    )
    chi_d = stats.chisquare(dow_c, f_exp=np.full(7, dow_c.sum() / 7.0))

    h_ser = sorted_df["timestamp"].dt.floor("h").value_counts().sort_index()
    h_full = h_ser.reindex(
        pd.date_range(h_ser.index.min(), h_ser.index.max(), freq="h"), fill_value=0
    ).to_numpy(dtype=float)
    h_mean = float(h_full.mean())
    h_var = float(h_full.var(ddof=1)) if h_full.size > 1 else 0.0

    is_night = utc_h.isin(night_hours)
    n_amt = sorted_df.loc[is_night, "amount"].dropna().to_numpy(dtype=float)
    d_amt = sorted_df.loc[~is_night, "amount"].dropna().to_numpy(dtype=float)
    mwu_n = stats.mannwhitneyu(n_amt, d_amt) if (n_amt.size >= 2 and d_amt.size >= 2) else None
    ct_nc = pd.crosstab(is_night, sorted_df["merchant_category"])
    chi_nc_s, chi_nc_p, _, _ = stats.chi2_contingency(ct_nc)
    cv_nc = _cramers_v(float(chi_nc_s), int(ct_nc.to_numpy().sum()), *ct_nc.shape)

    mis_m = pd.Series(False, index=sorted_df.index)
    mis_m.loc[loc_ok] = loc_h.to_numpy() != utc_h.loc[loc_ok].to_numpy()
    n_mis = int(mis_m.sum())
    mis_info: dict[str, Any] = {"n_mismatch": n_mis, "n_comparable": n_comp}
    if n_mis >= 2 and (n_comp - n_mis) >= 2:
        ma = sorted_df.loc[mis_m, "amount"].dropna().to_numpy(dtype=float)
        oa = sorted_df.loc[loc_ok & (~mis_m), "amount"].dropna().to_numpy(dtype=float)
        mwu_m = stats.mannwhitneyu(ma, oa)
        mis_info.update(
            {
                "mismatch_median_amount": float(np.median(ma)),
                "match_median_amount": float(np.median(oa)),
                "mwu_stat": float(mwu_m.statistic),
                "p_value": float(mwu_m.pvalue),
            }
        )

    us_s = sorted_df["timestamp"].dt.microsecond.to_numpy(dtype=np.int64)
    us_f = us_s.astype(float) / 1_000_000.0
    ks_us = stats.kstest(us_f, "uniform", args=(0.0, 1.0))
    us_dec, _ = np.histogram(us_f, bins=np.linspace(0.0, 1.0, 11))
    chi_us = stats.chisquare(us_dec, f_exp=np.full(10, n_rows / 10.0))

    raw_ord = sorted_df.sort_values("_orig_row_idx", kind="mergesort")
    us_r = raw_ord["timestamp"].dt.microsecond.to_numpy(dtype=np.int64)
    r_idx = raw_ord["_orig_row_idx"].to_numpy(dtype=np.int64)
    sp_raw = stats.spearmanr(r_idx, us_r)
    sp_srt = stats.spearmanr(np.arange(n_rows), us_s)
    us_diff_mod = np.mod(np.diff(us_r), 1_000_000)

    fam = "temporal"
    n_med = float(np.median(n_amt)) if n_amt.size else None
    d_med = float(np.median(d_amt)) if d_amt.size else None
    tests = [
        _test_row(
            "H6_01",
            fam,
            "UTC hourly volume is uniform across 0..23",
            "utc_hour_uniformity",
            n_rows,
            n_rows,
            "chisquare_gof_uniform_24",
            float(chi_u.statistic),
            float(chi_u.pvalue),
            baseline_rate=1.0 / 24.0,
            effect_size_name="chi2_per_df",
            effect_size=float(chi_u.statistic) / 23.0,
            notes=f"min={int(u_hc.min())}, max={int(u_hc.max())}",
        ),
        _test_row(
            "H6_02",
            fam,
            "Local hour volume is uniform across 0..23",
            "local_hour_uniformity",
            n_comp,
            n_rows,
            "chisquare_gof_uniform_24",
            float(chi_l.statistic) if chi_l else None,
            float(chi_l.pvalue) if chi_l else None,
            observed_rate=_safe_rate(n_comp, n_rows),
            baseline_rate=1.0 / 24.0,
            effect_size_name="chi2_per_df",
            effect_size=(float(chi_l.statistic) / 23.0) if chi_l else None,
            notes=f"min={int(l_hc.min())}, max={int(l_hc.max())}",
        ),
        _test_row(
            "H6_03",
            fam,
            "Day-of-week UTC volume is uniform",
            "dow_uniformity",
            n_rows,
            n_rows,
            "chisquare_gof_uniform_7",
            float(chi_d.statistic),
            float(chi_d.pvalue),
            baseline_rate=1.0 / 7.0,
            effect_size_name="chi2_per_df",
            effect_size=float(chi_d.statistic) / 6.0,
            notes="df=6; partial-week span can cause apparent non-uniformity",
        ),
        _test_row(
            "H6_04",
            fam,
            "Amount differs between night and day (UTC)",
            "night_vs_day_amount",
            int(n_amt.size),
            int(n_amt.size + d_amt.size),
            "mann_whitney_u",
            float(mwu_n.statistic) if mwu_n else None,
            float(mwu_n.pvalue) if mwu_n else None,
            observed_rate=n_med,
            baseline_rate=d_med,
            lift=_safe_lift(n_med, d_med),
            effect_size_name="rank_biserial",
            effect_size=(
                _rank_biserial(float(mwu_n.statistic), int(n_amt.size), int(d_amt.size))
                if mwu_n
                else None
            ),
            notes="observed_rate/baseline_rate store group medians",
        ),
        _test_row(
            "H6_05",
            fam,
            "Merchant category mix depends on night vs day (UTC)",
            "night_vs_category_chi2",
            int(is_night.sum()),
            n_rows,
            "chi2_contingency",
            float(chi_nc_s),
            float(chi_nc_p),
            observed_rate=_safe_rate(int(is_night.sum()), n_rows),
            baseline_rate=len(night_hours) / 24.0,
            lift=_safe_lift(_safe_rate(int(is_night.sum()), n_rows), len(night_hours) / 24.0),
            effect_size_name="cramers_v",
            effect_size=cv_nc,
            notes=f"night_hours={sorted(night_hours)}",
        ),
        _test_row(
            "H6_06",
            fam,
            "Timestamp microseconds follow Uniform(0, 1e6)",
            "microsecond_ks_uniform",
            len(np.unique(us_s)),
            n_rows,
            "ks_1samp_uniform",
            float(ks_us.statistic),
            float(ks_us.pvalue),
            observed_rate=_safe_rate(len(np.unique(us_s)), n_rows),
            effect_size_name="ks_statistic",
            effect_size=float(ks_us.statistic),
            notes=f"decile_chi2_p={float(chi_us.pvalue):.6g}",
        ),
        _test_row(
            "H6_07",
            fam,
            "Microseconds correlate with original CSV row index",
            "microsecond_vs_raw_row_spearman",
            n_rows,
            n_rows,
            "spearman_rank",
            float(sp_raw.statistic),
            float(sp_raw.pvalue),
            baseline_rate=0.0,
            effect_size_name="spearman_rho",
            effect_size=float(sp_raw.statistic),
            notes=f"median_raw_diff_mod_1e6={float(np.median(us_diff_mod)):.1f}us",
        ),
        _test_row(
            "H6_08",
            fam,
            "Microseconds correlate with sorted UTC order",
            "microsecond_vs_sorted_spearman",
            n_rows,
            n_rows,
            "spearman_rank",
            float(sp_srt.statistic),
            float(sp_srt.pvalue),
            baseline_rate=0.0,
            effect_size_name="spearman_rho",
            effect_size=float(sp_srt.statistic),
        ),
    ]
    if "p_value" in mis_info:
        tests.append(
            _test_row(
                "H6_09",
                fam,
                "local_hour != utc_hour rows differ in amount",
                "local_hour_mismatch_amount",
                n_mis,
                n_comp,
                "mann_whitney_u",
                mis_info["mwu_stat"],
                mis_info["p_value"],
                observed_rate=mis_info["mismatch_median_amount"],
                baseline_rate=mis_info["match_median_amount"],
                lift=_safe_lift(
                    mis_info["mismatch_median_amount"], mis_info["match_median_amount"]
                ),
                effect_size_name="mwu_u",
                effect_size=mis_info["mwu_stat"],
                notes="observed_rate/baseline_rate store group medians",
            )
        )

    res = {
        "night_hours_utc": sorted(night_hours),
        "utc_hour_counts": [int(x) for x in u_hc],
        "local_hour_counts": [int(x) for x in l_hc],
        "utc_hour_chi2": {"statistic": float(chi_u.statistic), "p_value": float(chi_u.pvalue)},
        "local_hour_chi2": (
            {"statistic": float(chi_l.statistic), "p_value": float(chi_l.pvalue)} if chi_l else None
        ),
        "dow_counts": [int(x) for x in dow_c],
        "hourly_burstiness": {
            "num_hour_buckets": int(h_full.size),
            "mean_per_hour": h_mean,
            "var_per_hour": h_var,
            "fano_factor_var_over_mean": h_var / h_mean if h_mean > 0 else None,
            "max_per_hour": int(h_full.max()),
        },
        "night_vs_day": {
            "night_count": int(n_amt.size),
            "day_count": int(d_amt.size),
            "night_median": n_med,
            "day_median": d_med,
            "mwu_p_value": float(mwu_n.pvalue) if mwu_n else None,
            "category_chi2_p": float(chi_nc_p),
            "category_cramers_v": cv_nc,
        },
        "local_hour_mismatch": mis_info,
        "microseconds": {
            "unique_count": len(np.unique(us_s)),
            "min": int(us_s.min()),
            "max": int(us_s.max()),
            "ks_uniform_stat": float(ks_us.statistic),
            "ks_uniform_p": float(ks_us.pvalue),
            "decile_chi2_p": float(chi_us.pvalue),
            "decile_counts": [int(x) for x in us_dec],
            "spearman_vs_raw_row_rho": float(sp_raw.statistic),
            "spearman_vs_raw_row_p": float(sp_raw.pvalue),
            "spearman_vs_sorted_rho": float(sp_srt.statistic),
            "spearman_vs_sorted_p": float(sp_srt.pvalue),
            "raw_order_diff_mod_1e6_median": float(np.median(us_diff_mod)),
        },
    }
    return res, tests, {"utc_h_counts": u_hc, "us_frac": us_f, "raw_idx": r_idx, "us_raw": us_r}


def _extract_ip_parts(ip_series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return Series for IPv4 last octet, /24 prefix, and /16 prefix."""
    last_o: list[str | None] = []
    p24: list[str | None] = []
    p16: list[str | None] = []
    for val in ip_series:
        if pd.isna(val):
            last_o.append(None)
            p24.append(None)
            p16.append(None)
            continue
        try:
            addr = ipaddress.ip_address(str(val).strip())
        except ValueError:
            last_o.append(None)
            p24.append(None)
            p16.append(None)
            continue
        if addr.version == 4:
            octets = addr.packed
            last_o.append(str(octets[3]))
            p24.append(f"{octets[0]}.{octets[1]}.{octets[2]}.0/24")
            p16.append(f"{octets[0]}.{octets[1]}.0.0/16")
        else:
            last_o.append(None)
            p24.append(None)
            p16.append(None)
    return (
        pd.Series(last_o, index=ip_series.index, dtype="object"),
        pd.Series(p24, index=ip_series.index, dtype="object"),
        pd.Series(p16, index=ip_series.index, dtype="object"),
    )


def run_interactions_and_structural_checks(
    work_df: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Test feature interactions across category/country and structural anomaly checks."""
    work = work_df.copy()
    work["user_gap_s"] = work.groupby("user_id", sort=False)["timestamp"].diff().dt.total_seconds()
    work["is_fast_user_6h"] = work["user_gap_s"].notna() & (work["user_gap_s"] <= 21600.0)

    tests: list[dict[str, Any]] = []
    idx = 1
    summary: dict[str, Any] = {}
    plot_rates: dict[str, list[dict[str, Any]]] = {}

    for col in ("merchant_category", "country"):
        groups = [
            g["amount"].dropna().to_numpy(dtype=float)
            for _, g in work.groupby(col, sort=True)
            if g["amount"].dropna().shape[0] >= 2
        ]
        n_tot = int(work["amount"].notna().sum())
        if len(groups) >= 2:
            kw = stats.kruskal(*groups)
            eps = (float(kw.statistic) - len(groups) + 1.0) / max(n_tot - len(groups), 1)
            tests.append(
                _test_row(
                    f"H7_{idx:02d}",
                    "interactions",
                    f"Amount differs across {col}",
                    f"amount_by_{col}_kruskal",
                    n_tot,
                    n_tot,
                    "kruskal_wallis",
                    float(kw.statistic),
                    float(kw.pvalue),
                    effect_size_name="epsilon_squared",
                    effect_size=eps,
                    notes=f"k_groups={len(groups)}",
                )
            )
            idx += 1

        g_rows: list[dict[str, Any]] = []
        for g_val, grp in work.groupby(col, sort=True):
            rest = work[work[col] != g_val]
            gn, rn = int(grp.shape[0]), int(rest.shape[0])
            hi_g = int(grp["is_high_global_p95"].sum())
            hi_r = int(rest["is_high_global_p95"].sum())
            sm_g = int(grp["is_small_lt_5"].sum())
            sm_r = int(rest["is_small_lt_5"].sum())
            ci_lo, ci_hi = _wilson_ci(hi_g, gn)
            g_rows.append(
                {
                    "group": str(g_val),
                    "count": gn,
                    "high_global_p95_count": hi_g,
                    "high_global_p95_rate": _safe_rate(hi_g, gn),
                    "high_global_p95_ci_low": ci_lo,
                    "high_global_p95_ci_high": ci_hi,
                    "small_lt_5_count": sm_g,
                    "small_lt_5_rate": _safe_rate(sm_g, gn),
                    "fast_user_6h_count": int(grp["is_fast_user_6h"].sum()),
                }
            )
            tests.append(
                _fisher_row(
                    f"H7_{idx:02d}",
                    "interactions",
                    f"{col}={g_val} differs in global >P95 amount rate",
                    f"high_p95_{col}_{g_val}",
                    hi_g,
                    gn,
                    hi_r,
                    rn,
                )
            )
            idx += 1
            tests.append(
                _fisher_row(
                    f"H7_{idx:02d}",
                    "interactions",
                    f"{col}={g_val} differs in small (<$5) amount rate",
                    f"small_lt5_{col}_{g_val}",
                    sm_g,
                    gn,
                    sm_r,
                    rn,
                )
            )
            idx += 1
        summary[col] = g_rows
        plot_rates[col] = g_rows

    ct_cc = pd.crosstab(work["merchant_category"], work["country"])
    if ct_cc.shape[0] >= 2 and ct_cc.shape[1] >= 2:
        cs, cp, _, _ = stats.chi2_contingency(ct_cc)
        tests.append(
            _test_row(
                f"H7_{idx:02d}",
                "interactions",
                "merchant_category and country are independent",
                "category_x_country_chi2",
                int(ct_cc.to_numpy().sum()),
                int(work.shape[0]),
                "chi2_contingency",
                float(cs),
                float(cp),
                effect_size_name="cramers_v",
                effect_size=_cramers_v(float(cs), int(ct_cc.to_numpy().sum()), *ct_cc.shape),
                notes=f"shape={ct_cc.shape}",
            )
        )
        idx += 1

    last_o, p24, p16 = _extract_ip_parts(work["ip_address"])
    work["ip_prefix_24"], work["ip_prefix_16"] = p24, p16
    oct_c = last_o.dropna().value_counts()
    dom_oct = str(oct_c.index[0]) if not oct_c.empty else None
    n_ipv4 = int(last_o.notna().sum())
    non_dom = int((last_o.notna() & (last_o != dom_oct)).sum())

    if non_dom >= 2 and (n_ipv4 - non_dom) >= 2:
        da = work.loc[last_o == dom_oct, "amount"].dropna().to_numpy(dtype=float)
        na = work.loc[last_o.notna() & (last_o != dom_oct), "amount"].dropna().to_numpy(dtype=float)
        mwu_o = stats.mannwhitneyu(na, da)
        tests.append(
            _test_row(
                f"H7_{idx:02d}",
                "structural_anomalies",
                f"Non-dominant IPv4 last octet (!= .{dom_oct}) differs in amount",
                "non_dominant_ip_octet_amount",
                non_dom,
                n_ipv4,
                "mann_whitney_u",
                float(mwu_o.statistic),
                float(mwu_o.pvalue),
                observed_rate=float(np.median(na)),
                baseline_rate=float(np.median(da)),
                lift=_safe_lift(float(np.median(na)), float(np.median(da))),
                effect_size_name="rank_biserial",
                effect_size=_rank_biserial(float(mwu_o.statistic), int(na.size), int(da.size)),
                notes="observed_rate/baseline_rate store group medians",
            )
        )

    id_corrs: dict[str, Any] = {}
    for col in ("user_id", "device_id"):
        nums = pd.to_numeric(work[col].astype(str).str.extract(r"(\d+)$")[0], errors="coerce")
        vm = nums.notna() & work["amount"].notna()
        if int(vm.sum()) >= 5:
            sa = stats.spearmanr(nums[vm], work.loc[vm, "amount"])
            sr = stats.spearmanr(nums[vm], work.loc[vm, "_orig_row_idx"])
            id_corrs[col] = {
                "vs_amount_rho": float(sa.statistic),
                "vs_amount_p": float(sa.pvalue),
                "vs_raw_row_rho": float(sr.statistic),
                "vs_raw_row_p": float(sr.pvalue),
            }

    ts_ep = (work["timestamp"] - EPOCH_UTC).dt.total_seconds().to_numpy(dtype=float)
    sp_ra = stats.spearmanr(work["_orig_row_idx"], work["amount"])
    sp_rt = stats.spearmanr(work["_orig_row_idx"], ts_ep)
    p24_c = work.dropna(subset=["ip_prefix_24"]).groupby("ip_prefix_24")["country"].nunique()
    p16_c = work.dropna(subset=["ip_prefix_16"]).groupby("ip_prefix_16")["country"].nunique()
    dup_trip = work.duplicated(subset=["user_id", "amount", "merchant_category"], keep=False)

    summary["structural_anomalies"] = {
        "ipv4_count": n_ipv4,
        "dominant_last_octet": dom_oct,
        "non_dominant_last_octet_count": non_dom,
        "unique_p24": int(p24.nunique(dropna=True)),
        "p24_multi_country_count": int((p24_c >= 2).sum()),
        "unique_p16": int(p16.nunique(dropna=True)),
        "p16_multi_country_count": int((p16_c >= 2).sum()),
        "duplicate_user_amount_category_rows": int(dup_trip.sum()),
        "id_correlations": id_corrs,
        "raw_row_vs_amount_spearman": {"rho": float(sp_ra.statistic), "p": float(sp_ra.pvalue)},
        "raw_row_vs_timestamp_spearman": {"rho": float(sp_rt.statistic), "p": float(sp_rt.pvalue)},
    }
    return summary, tests, {"rates": plot_rates, "ip_parts": (p24, p16)}


def _dsu_stats(
    n_nodes: int,
    u_edges: np.ndarray[Any, Any],
    v_edges: np.ndarray[Any, Any],
) -> tuple[int, int, int]:
    """Return ``(lcc_size, num_components, num_ge_3)`` using Disjoint Set Union."""
    parent = list(range(n_nodes))
    size = [1] * n_nodes

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u_r, v_r in zip(u_edges.tolist(), v_edges.tolist(), strict=True):
        ru, rv = find(u_r), find(v_r)
        if ru == rv:
            continue
        if size[ru] < size[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        size[ru] += size[rv]

    active_sizes = [size[i] for i in range(n_nodes) if parent[i] == i and size[i] >= 2]
    return (
        max(active_sizes) if active_sizes else 0,
        len(active_sizes),
        sum(1 for s in active_sizes if s >= 3),
    )


def _sample_bipartite_er(
    rng: np.random.Generator, n_u: int, n_d: int, n_edges: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Sample ``n_edges`` distinct edges uniformly from ``K_{n_u, n_d}``."""
    target = min(n_edges, n_u * n_d)
    acc: np.ndarray[Any, Any] = np.empty(0, dtype=np.int64)
    while acc.size < target:
        batch = max(int((target - acc.size) * 1.15) + 16, 64)
        u = rng.integers(0, n_u, size=batch, dtype=np.int64)
        d = rng.integers(0, n_d, size=batch, dtype=np.int64)
        enc = u * np.int64(n_d) + d
        acc = np.unique(np.concatenate([acc, enc])) if acc.size else np.unique(enc)
    if acc.size > target:
        rng.shuffle(acc)
        acc = acc[:target]
    return acc // np.int64(n_d), (acc % np.int64(n_d)) + np.int64(n_u)


def _quick_graph_stats(graph: nx.Graph) -> dict[str, Any]:
    """Return compact structural summary for an auxiliary entity graph."""
    n_nodes, n_edges = graph.number_of_nodes(), graph.number_of_edges()
    comps = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)
    return {
        "num_nodes": n_nodes,
        "num_edges": n_edges,
        "num_components": len(comps),
        "lcc_size": comps[0] if comps else 0,
        "lcc_fraction": _safe_rate(comps[0] if comps else 0, n_nodes),
        "components_ge_3": sum(1 for s in comps if s >= 3),
        "components_ge_10": sum(1 for s in comps if s >= 10),
        "top_5_component_sizes": comps[:5],
    }


def run_graph_analysis(
    sorted_df: pd.DataFrame,
    p24: pd.Series,
    p16: pd.Series,
    n_graph_sim: int,
    seed: int,
    top_n: int = 15,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """Build user-device bipartite graph, test against random nulls, and profile components."""
    valid = sorted_df.dropna(subset=["user_id", "device_id"]).copy()
    valid["ip_prefix_24"] = p24.loc[valid.index]
    valid["ip_prefix_16"] = p16.loc[valid.index]

    g_ud = nx.Graph()
    for row in valid.itertuples(index=False):
        un, dn = f"U:{row.user_id}", f"D:{row.device_id}"
        if un not in g_ud:
            g_ud.add_node(un, bipartite=0, node_type="user")
        if dn not in g_ud:
            g_ud.add_node(dn, bipartite=1, node_type="device")
        if g_ud.has_edge(un, dn):
            g_ud[un][dn]["weight"] += 1
        else:
            g_ud.add_edge(un, dn, weight=1)

    u_nodes = [n for n, d in g_ud.nodes(data=True) if d["node_type"] == "user"]
    d_nodes = [n for n, d in g_ud.nodes(data=True) if d["node_type"] == "device"]
    n_u, n_d = len(u_nodes), len(d_nodes)
    n_nodes, n_edges, n_tx = g_ud.number_of_nodes(), g_ud.number_of_edges(), int(valid.shape[0])

    comps = sorted(nx.connected_components(g_ud), key=len, reverse=True)
    c_sizes = [len(c) for c in comps]
    num_comps, lcc = len(comps), (c_sizes[0] if c_sizes else 0)
    u_deg = [int(g_ud.degree(n)) for n in u_nodes]
    d_deg = [int(g_ud.degree(n)) for n in d_nodes]

    node_comp = {node: cid for cid, comp in enumerate(comps, start=1) for node in comp}
    valid["_cid"] = valid["user_id"].map(lambda x: node_comp[f"U:{x}"])

    comp_rows: list[dict[str, Any]] = []
    for cid, comp in enumerate(comps[:top_n], start=1):
        sub = g_ud.subgraph(comp)
        cu = sorted(n[2:] for n in comp if n.startswith("U:"))
        cd = sorted(n[2:] for n in comp if n.startswith("D:"))
        ctx = valid[valid["_cid"] == cid]
        ce, cn = sub.number_of_edges(), sub.number_of_nodes()
        tmin, tmax = ctx["timestamp"].min(), ctx["timestamp"].max()
        comp_rows.append(
            {
                "component_id": cid,
                "num_nodes": cn,
                "num_users": len(cu),
                "num_devices": len(cd),
                "num_unique_edges": ce,
                "num_transactions": int(ctx.shape[0]),
                "cyclomatic_number": ce - cn + 1,
                "total_amount": float(ctx["amount"].sum()),
                "mean_amount": float(ctx["amount"].mean()),
                "median_amount": float(ctx["amount"].median()),
                "max_amount": float(ctx["amount"].max()),
                "min_timestamp_utc": tmin.isoformat() if pd.notna(tmin) else None,
                "max_timestamp_utc": tmax.isoformat() if pd.notna(tmax) else None,
                "time_span_hours": float((tmax - tmin).total_seconds() / 3600.0),
                "unique_countries": int(ctx["country"].nunique(dropna=True)),
                "unique_categories": int(ctx["merchant_category"].nunique(dropna=True)),
                "sample_users": "|".join(cu[:10]),
                "sample_devices": "|".join(cd[:10]),
                "sample_transaction_ids": "|".join(ctx["transaction_id"].astype(str).head(10)),
            }
        )

    m_u_full = int(_infer_id_space(valid["user_id"])["inferred_space_size"])
    m_d_full = int(_infer_id_space(valid["device_id"])["inferred_space_size"])
    m_total_full = m_u_full + m_d_full

    rng = np.random.default_rng(seed)
    u_stubs = np.repeat(np.arange(n_u, dtype=np.int64), np.array(u_deg, dtype=np.int64))
    d_stubs = np.repeat(np.arange(n_u, n_u + n_d, dtype=np.int64), np.array(d_deg, dtype=np.int64))
    cfg_lcc = np.empty(n_graph_sim, dtype=float)
    cfg_nc = np.empty(n_graph_sim, dtype=float)
    cfg_g3 = np.empty(n_graph_sim, dtype=float)
    er_lcc = np.empty(n_graph_sim, dtype=float)
    er_nc = np.empty(n_graph_sim, dtype=float)
    er_g3 = np.empty(n_graph_sim, dtype=float)
    for i in range(n_graph_sim):
        cfg_lcc[i], cfg_nc[i], cfg_g3[i] = _dsu_stats(n_nodes, u_stubs, rng.permutation(d_stubs))
        eu, ed = _sample_bipartite_er(rng, m_u_full, m_d_full, n_edges)
        er_lcc[i], er_nc[i], er_g3[i] = _dsu_stats(m_total_full, eu, ed)
    obs_g3 = sum(1 for s in c_sizes if s >= 3)
    cfg_ls, er_ls = _summarize_mc(float(lcc), cfg_lcc), _summarize_mc(float(lcc), er_lcc)
    cfg_3s, er_3s = _summarize_mc(float(obs_g3), cfg_g3), _summarize_mc(float(obs_g3), er_g3)

    g_ui, g_ud_ip, g_p24, g_p16 = nx.Graph(), g_ud.copy(), nx.Graph(), nx.Graph()
    for row in valid.itertuples(index=False):
        un = f"U:{row.user_id}"
        if pd.notna(row.ip_address):
            g_ui.add_edge(un, f"IP:{row.ip_address}")
            g_ud_ip.add_edge(un, f"IP:{row.ip_address}")
        if pd.notna(row.ip_prefix_24):
            g_p24.add_edge(un, f"P24:{row.ip_prefix_24}")
        if pd.notna(row.ip_prefix_16):
            g_p16.add_edge(un, f"P16:{row.ip_prefix_16}")

    fam = "graph_structure"
    tests = [
        _test_row(
            "H8_01",
            fam,
            "User-device LCC differs from bipartite Configuration Model",
            "ud_lcc_vs_config_model",
            lcc,
            n_nodes,
            "bipartite_config_model_mc",
            float(lcc),
            cfg_ls["p_value_two_sided"],
            observed_rate=_safe_rate(lcc, n_nodes),
            baseline_rate=_safe_rate(cfg_ls["mc_mean"], n_nodes),
            lift=cfg_ls["lift_vs_mc_mean"],
            effect_size_name="mc_z_score",
            effect_size=cfg_ls["z_score"],
            notes=f"n_sim={n_graph_sim}, mc_mean={cfg_ls['mc_mean']:.2f}",
        ),
        _test_row(
            "H8_02",
            fam,
            "User-device LCC differs from bipartite Erdos-Renyi G(nu,nd,m)",
            "ud_lcc_vs_erdos_renyi",
            lcc,
            n_nodes,
            "bipartite_erdos_renyi_mc",
            float(lcc),
            er_ls["p_value_two_sided"],
            observed_rate=_safe_rate(lcc, n_nodes),
            baseline_rate=_safe_rate(er_ls["mc_mean"], n_nodes),
            lift=er_ls["lift_vs_mc_mean"],
            effect_size_name="mc_z_score",
            effect_size=er_ls["z_score"],
            notes=(
                f"full_space={m_u_full}x{m_d_full}, n_sim={n_graph_sim}, "
                f"mc_mean={er_ls['mc_mean']:.2f}"
            ),
        ),
        _test_row(
            "H8_03",
            fam,
            "Components with >=3 nodes differ from bipartite ER",
            "ud_comps_ge3_vs_erdos_renyi",
            obs_g3,
            num_comps,
            "bipartite_erdos_renyi_mc",
            float(obs_g3),
            er_3s["p_value_two_sided"],
            observed_rate=_safe_rate(obs_g3, num_comps),
            baseline_rate=_safe_rate(er_3s["mc_mean"], float(np.mean(er_nc))),
            lift=er_3s["lift_vs_mc_mean"],
            effect_size_name="mc_z_score",
            effect_size=er_3s["z_score"],
            notes=f"mc_mean={er_3s['mc_mean']:.2f}",
        ),
    ]

    summary = {
        "user_device_bipartite": {
            "num_user_nodes": n_u,
            "num_device_nodes": n_d,
            "num_total_nodes": n_nodes,
            "num_unique_edges": n_edges,
            "num_transaction_edges": n_tx,
            "repeated_edges": n_tx - n_edges,
            "bipartite_density": _safe_rate(n_edges, n_u * n_d),
            "num_components": num_comps,
            "lcc_size": lcc,
            "lcc_fraction_of_nodes": _safe_rate(lcc, n_nodes),
            "components_size_2": sum(1 for s in c_sizes if s == 2),
            "components_size_ge_3": obs_g3,
            "components_size_ge_5": sum(1 for s in c_sizes if s >= 5),
            "components_size_ge_10": sum(1 for s in c_sizes if s >= 10),
            "cyclomatic_number_total": n_edges - n_nodes + num_comps,
            "component_size_distribution": {str(k): v for k, v in sorted(Counter(c_sizes).items())},
            "user_degree_distribution": {str(k): v for k, v in sorted(Counter(u_deg).items())},
            "device_degree_distribution": {str(k): v for k, v in sorted(Counter(d_deg).items())},
            "top_5_components": comp_rows[:5],
        },
        "null_models": {
            "n_graph_simulations": n_graph_sim,
            "seed": seed,
            "configuration_model": {
                "lcc_size": cfg_ls,
                "components_ge_3": cfg_3s,
                "num_components": _summarize_mc(float(num_comps), cfg_nc),
            },
            "bipartite_erdos_renyi": {
                "lcc_size": er_ls,
                "components_ge_3": er_3s,
                "num_components": _summarize_mc(float(num_comps), er_nc),
            },
        },
        "auxiliary_graphs": {
            "user_ip": _quick_graph_stats(g_ui),
            "user_device_ip": _quick_graph_stats(g_ud_ip),
            "user_prefix_24": _quick_graph_stats(g_p24),
            "user_prefix_16": _quick_graph_stats(g_p16),
        },
    }
    plot_data = {"graph": g_ud, "top": comps[:3], "lcc": lcc, "cfg": cfg_lcc, "er": er_lcc}
    return summary, pd.DataFrame(comp_rows), tests, plot_data


def _plot_null_models(data: dict[str, Any], out: Path, dpi: int) -> None:
    """Plot observed vs. Poisson occupancy and MC null histograms."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    for ax, key, title in (
        (axes[0, 0], "user_poisson", "Transactions per User (Observed vs. Poisson)"),
        (axes[0, 1], "device_poisson", "Transactions per Device (Observed vs. Poisson)"),
    ):
        po = data[key]
        ks = [k for k in sorted(int(x) for x in po["observed_histogram"]) if k >= 1]
        obs = [po["observed_histogram"][str(k)] for k in ks]
        exp = [po["expected_poisson_histogram"][str(k)] for k in ks]
        pos = np.arange(len(ks))
        ax.bar(pos - 0.19, obs, 0.38, color=PRIMARY, alpha=0.88, label="Observed")
        ax.bar(pos + 0.19, exp, 0.38, color=SECONDARY, alpha=0.82, label="Poisson Null")
        ax.set_xticks(pos)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.3)
        ax.set(title=title, xlabel="Transactions per Entity (k >= 1)", ylabel="Count (log)")
        ax.legend(loc="upper right")

    for ax, sk, ok, title, xlab in (
        (
            axes[1, 0],
            "mc_dev_users_ge_2",
            "obs_dev_users_ge_2",
            "MC Null: Shared Devices (>=2 Users)",
            "Count of Shared Devices",
        ),
        (
            axes[1, 1],
            "mc_max_tx_dev",
            "obs_max_tx_dev",
            "MC Null: Max Transactions per Device",
            "Max Transactions",
        ),
    ):
        sim, ov = data[sk], data[ok]
        bins = min(30, max(8, len(np.unique(sim))))
        ax.hist(sim, bins=bins, color=TERTIARY, edgecolor="white", alpha=0.78, label="MC Null")
        ax.axvline(ov, color=ACCENT, lw=2.0, ls="--", label=f"Observed: {ov:g}")
        ax.set(title=title, xlabel=xlab, ylabel="Simulation Count")
        ax.legend(loc="best")

    fig.suptitle(
        "Null Model Diagnostics: Occupancy & Entity Sharing", fontsize=13, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_velocity(data: dict[str, Any], out: Path, dpi: int) -> None:
    """Plot inter-arrival time distributions and observed vs. uniform window shares."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    for label, color in (("user", PRIMARY), ("device", SECONDARY)):
        pos = data["gaps"][label][data["gaps"][label] > 0]
        if pos.size:
            axes[0].hist(
                np.log10(pos),
                bins=40,
                alpha=0.55,
                color=color,
                density=True,
                label=f"{label.title()} (n={pos.size:,})",
            )
    ymax = axes[0].get_ylim()[1]
    for sec, txt in ((60, "1m"), (600, "10m"), (3600, "1h"), (21600, "6h"), (86400, "24h")):
        lx = math.log10(sec)
        axes[0].axvline(lx, color="#333333", ls=":", lw=1.0)
        axes[0].text(lx, ymax * 0.92, txt, rotation=90, va="top", ha="right", fontsize=8)
    axes[0].set(
        title="Consecutive Gap Distribution (Log10 Seconds)",
        xlabel="log10(Inter-arrival Time in Seconds)",
        ylabel="Density",
    )
    axes[0].legend(loc="upper left")

    wins = ["1min", "10min", "1h", "6h", "24h"]
    x, w = np.arange(len(wins)), 0.2
    ent = data["entities"]
    u_o = [ent["user"]["windows"][k]["observed_rate"] or 0.0 for k in wins]
    u_b = [ent["user"]["windows"][k]["baseline_uniform_rate"] for k in wins]
    d_o = [ent["device"]["windows"][k]["observed_rate"] or 0.0 for k in wins]
    d_b = [ent["device"]["windows"][k]["baseline_uniform_rate"] for k in wins]
    axes[1].bar(x - 1.5 * w, u_o, w, color=PRIMARY, label="User Obs")
    axes[1].bar(x - 0.5 * w, u_b, w, color=PRIMARY, alpha=0.4, label="User Null")
    axes[1].bar(x + 0.5 * w, d_o, w, color=SECONDARY, label="Device Obs")
    axes[1].bar(x + 1.5 * w, d_b, w, color=SECONDARY, alpha=0.4, label="Device Null")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(wins)
    axes[1].set(
        title="Share of Consecutive Pairs Within Window",
        xlabel="Time Window",
        ylabel="Proportion of Consecutive Pairs",
    )
    axes[1].legend(loc="upper left", ncol=2)

    fig.suptitle("Velocity & Inter-Arrival Analysis", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_benford_and_round(data: dict[str, Any], out: Path, dpi: int) -> None:
    """Plot Benford's Law first-digit comparison and round-amount lifts."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    digits = np.arange(1, 10)
    axes[0].bar(digits, data["obs_props"], color=PRIMARY, alpha=0.85, label="Observed")
    axes[0].plot(digits, BENFORD_PROBS, color=ACCENT, marker="o", lw=1.8, label="Benford")
    axes[0].set_xticks(digits)
    axes[0].set(
        title=f"First Significant Digit vs. Benford (MAD={data['mad']:.4f})",
        xlabel="Leading Digit",
        ylabel="Proportion",
    )
    axes[0].legend(loc="upper right")

    rs = data["round_summary"]
    names = list(rs.keys())
    lifts = [rs[k]["lift"] if rs[k]["lift"] is not None else 0.0 for k in names]
    y = np.arange(len(names))
    colors = [SECONDARY if lv > 1.5 else PRIMARY for lv in lifts]
    axes[1].barh(y, lifts, color=colors, alpha=0.88)
    axes[1].axvline(1.0, color="#111111", ls="--", lw=1.2, label="Uniform (1.0x)")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(names)
    axes[1].set(
        title="Round / Ending Lift vs. Uniform Cents",
        xlabel="Observed / Expected Ratio (Lift)",
    )
    axes[1].legend(loc="best")

    fig.suptitle("Digit & Round-Amount Diagnostics", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_temporal_diagnostics(data: dict[str, Any], out: Path, dpi: int) -> None:
    """Plot hourly uniformity, microsecond histogram, and microsecond vs. raw row index."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    cnt = data["utc_h_counts"]
    axes[0].bar(np.arange(24), cnt, color=PRIMARY, alpha=0.86)
    axes[0].axhline(cnt.mean(), color=SECONDARY, ls="--", label=f"Mean: {cnt.mean():.1f}")
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].set(title="UTC Hourly Volume vs. Uniform", xlabel="UTC Hour", ylabel="Count")
    axes[0].legend(loc="lower right")

    uf = data["us_frac"]
    axes[1].hist(uf, bins=20, color=TERTIARY, edgecolor="white", alpha=0.85)
    axes[1].axhline(len(uf) / 20.0, color=ACCENT, ls="--", label="Uniform")
    axes[1].set(title="Timestamp Microsecond Distribution", xlabel="us / 1e6", ylabel="Count")
    axes[1].legend(loc="best")

    step = max(1, len(data["raw_idx"]) // 2500)
    axes[2].scatter(
        data["raw_idx"][::step], data["us_raw"][::step] / 1000.0, s=4, alpha=0.45, c=PURPLE
    )
    axes[2].set(
        title="Microsecond vs. Original Row Index",
        xlabel="Original CSV Row Index",
        ylabel="Fractional Second (ms)",
    )

    fig.suptitle("Temporal & Microsecond Diagnostics", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_graph_components(data: dict[str, Any], out: Path, dpi: int) -> None:
    """Plot top 3 largest user-device components alongside LCC null distributions."""
    graph: nx.Graph = data["graph"]
    top_comps: list[set[str]] = data["top"]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    c_axes: list[Axes] = [axes[0, 0], axes[0, 1], axes[1, 0]]

    for i, ax in enumerate(c_axes):
        if i >= len(top_comps):
            ax.axis("off")
            continue
        comp = top_comps[i]
        full_n = len(comp)
        sub = graph.subgraph(comp)
        full_e = sub.number_of_edges()
        note = ""
        if full_n > 60:
            core = [n for n, _ in sorted(sub.degree(), key=lambda x: x[1], reverse=True)[:60]]
            sub = sub.subgraph(core)
            note = " (top-60)"
        pos = nx.spring_layout(sub, seed=42, k=1.2 / math.sqrt(max(sub.number_of_nodes(), 1)))
        un = [n for n, d in sub.nodes(data=True) if d["node_type"] == "user"]
        dn = [n for n, d in sub.nodes(data=True) if d["node_type"] == "device"]
        ns = 140 if full_n <= 25 else 55
        nx.draw_networkx_edges(sub, pos, ax=ax, edge_color="#88929B", width=1.1, alpha=0.8)
        nx.draw_networkx_nodes(
            sub, pos, nodelist=un, node_color=PRIMARY, node_size=ns, ax=ax, label="User"
        )
        nx.draw_networkx_nodes(
            sub,
            pos,
            nodelist=dn,
            node_color=SECONDARY,
            node_shape="s",
            node_size=ns,
            ax=ax,
            label="Device",
        )
        if full_n <= 20:
            nx.draw_networkx_labels(
                sub, pos, labels={n: n[2:] for n in sub.nodes()}, font_size=6.8, ax=ax
            )
        ax.set_title(f"Component #{i + 1}: {full_n} nodes, {full_e} edges{note}")
        ax.axis("off")
        ax.legend(loc="lower right", markerscale=0.75)

    axn = axes[1, 1]
    axn.hist(data["cfg"], bins=20, alpha=0.6, color=PRIMARY, label="Config Model Null")
    axn.hist(data["er"], bins=20, alpha=0.55, color=TERTIARY, label="Full-Space ER Null")
    axn.axvline(data["lcc"], color=ACCENT, ls="--", lw=2.0, label=f"Observed: {data['lcc']}")
    axn.set(title="LCC Size vs. Null Models", xlabel="LCC Node Count", ylabel="Simulation Count")
    axn.legend(loc="best")

    fig.suptitle("User-Device Bipartite Graph Analysis", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_interaction_rates(rates: dict[str, list[dict[str, Any]]], out: Path, dpi: int) -> None:
    """Plot global >P95 amount rate with 95% Wilson CI across category and country."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for ax, col, color, title in (
        (axes[0], "merchant_category", PRIMARY, ">Global P95 Rate by Merchant Category"),
        (axes[1], "country", SECONDARY, ">Global P95 Rate by Country"),
    ):
        rows = sorted(rates[col], key=lambda r: r["high_global_p95_rate"] or 0.0)
        labels = [f"{r['group']} (n={r['count']})" for r in rows]
        vals = np.array([r["high_global_p95_rate"] or 0.0 for r in rows]) * 100.0
        lo = np.array([r["high_global_p95_ci_low"] for r in rows]) * 100.0
        hi = np.array([r["high_global_p95_ci_high"] for r in rows]) * 100.0
        y = np.arange(len(rows))
        ax.barh(y, vals, color=color, alpha=0.82)
        ax.errorbar(vals, y, xerr=[vals - lo, hi - vals], fmt="none", ecolor="#111111", capsize=3)
        ax.axvline(5.0, color=ACCENT, ls="--", lw=1.2, label="Overall 5.0%")
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set(title=title, xlabel="Share Above Global P95 (%) +/- 95% Wilson CI")
        ax.legend(loc="lower right")

    fig.suptitle("High-Amount Tail Rate Across Key Groups", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _attach_fdr(tests: list[dict[str, Any]], alpha: float) -> list[dict[str, Any]]:
    """Attach global and family-wise Benjamini-Hochberg FDR-adjusted p-values."""
    g_adj = _benjamini_hochberg([t.get("p_value") for t in tests])
    for row, adj in zip(tests, g_adj, strict=True):
        row["p_value_fdr_bh"] = adj
        row["significant_fdr_0_05"] = (adj < alpha) if adj is not None else None
    for fam in sorted({str(t["family"]) for t in tests}):
        idxs = [i for i, t in enumerate(tests) if t["family"] == fam]
        f_adj = _benjamini_hochberg([tests[i].get("p_value") for i in idxs])
        for i, adj in zip(idxs, f_adj, strict=True):
            tests[i]["p_value_fdr_bh_family"] = adj
    return tests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for Step 02 hypothesis testing."""
    parser = argparse.ArgumentParser(
        description="Run statistical hypothesis testing and graph analysis on transactions."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/Snapp_Fraud_Risk_team_Task.csv",
        help="Path to input transaction CSV (default: data/raw/Snapp_Fraud_Risk_team_Task.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/hypotheses",
        help="Directory for JSON, CSV, and PNG outputs (default: artifacts/hypotheses).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Optional path to YAML config file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--mc-simulations",
        type=int,
        default=1000,
        help="Monte Carlo simulations for ID-sharing null models (default: 1000).",
    )
    parser.add_argument(
        "--graph-simulations",
        type=int,
        default=200,
        help="Random-graph simulations for LCC null models (default: 200).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed override (defaults to project.seed in config or 42).",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution DPI (default: 300).")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level: DEBUG, INFO, WARNING, ERROR (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Step 02 statistical hypothesis testing and graph analysis."""
    args = parse_args(argv)
    logger: logging.Logger = setup_logging(level=args.log_level, logger_name="hypothesis_testing")

    cfg_path = resolve_path(args.config)
    config: dict[str, Any] = load_yaml_config(cfg_path) if cfg_path.is_file() else {}
    if cfg_path.is_file():
        logger.info("Loaded config from %s", cfg_path)
    else:
        logger.warning("Config file not found at %s; using CLI defaults.", cfg_path)

    proj_cfg = config.get("project") or {}
    stats_cfg = config.get("statistics") or {}
    eda_cfg = config.get("eda") or {}
    schema_cfg = config.get("schema") or {}
    thresh_cfg = config.get("thresholds") or {}

    seed = int(args.seed if args.seed is not None else proj_cfg.get("seed", 42))
    alpha = float(stats_cfg.get("alpha", 0.05))
    night_hours = {int(h) for h in eda_cfg.get("night_hours", [0, 1, 2, 3, 4, 5])}
    rz_thresh = float(thresh_cfg.get("amount_robust_zscore", 3.5))
    expected_cols = tuple(schema_cfg.get("expected_columns", EXPECTED_COLUMNS))

    in_path = resolve_path(args.input)
    out_dir = ensure_dir(resolve_path(args.output_dir))
    loaded = load_transactions_csv(in_path, expected_columns=expected_cols)
    if loaded.missing_columns:
        raise ValueError(f"Input CSV is missing required columns: {loaded.missing_columns}")

    df = loaded.df.copy()
    df["_orig_row_idx"] = np.arange(df.shape[0], dtype=np.int64)
    sorted_df = (
        df.dropna(subset=["timestamp"])
        .sort_values(by=["timestamp", "transaction_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    logger.info("Sorted %d rows chronologically (UTC); seed=%d", sorted_df.shape[0], seed)

    all_tests: list[dict[str, Any]] = []
    logger.info("H1: Null models (n_sim=%d)", args.mc_simulations)
    h1_res, t1, h1_plot = run_null_model_analysis(sorted_df, args.mc_simulations, seed)
    all_tests.extend(t1)

    logger.info("H2: Velocity & inter-arrival analysis")
    h2_res, t2, h2_plot = run_velocity_analysis(sorted_df)
    all_tests.extend(t2)

    logger.info("H3: Small-amount card testing & high-amount tails")
    h3_res, t3, enriched = run_amount_and_card_testing(sorted_df, robust_z_thresh=rz_thresh)
    all_tests.extend(t3)

    logger.info("H4: Country switch / impossible travel")
    h4_res, t4 = run_country_switch_analysis(sorted_df)
    all_tests.extend(t4)

    logger.info("H5: Benford's Law & round amounts")
    raw_amt = loaded.raw_df.iloc[sorted_df["_orig_row_idx"].to_numpy()]["amount"]
    h5_res, t5, h5_plot = run_benford_and_round_amounts(raw_amt)
    all_tests.extend(t5)

    logger.info("H6: Temporal, local_hour & microsecond diagnostics")
    h6_res, t6, h6_plot = run_temporal_and_microsecond_analysis(sorted_df, night_hours)
    all_tests.extend(t6)

    logger.info("H7: Feature interactions & structural anomalies")
    h7_res, t7, h7_plot = run_interactions_and_structural_checks(enriched)
    all_tests.extend(t7)

    logger.info("H8: Graph analysis & random-graph nulls (n_sim=%d)", args.graph_simulations)
    p24, p16 = h7_plot["ip_parts"]
    h8_res, comp_df, t8, h8_plot = run_graph_analysis(
        sorted_df, p24, p16, args.graph_simulations, seed
    )
    all_tests.extend(t8)

    all_tests = _attach_fdr(all_tests, alpha=alpha)
    cols = [
        "test_id",
        "family",
        "hypothesis",
        "metric",
        "count",
        "denominator",
        "observed_rate",
        "baseline_rate",
        "lift",
        "effect_size_name",
        "effect_size",
        "test_name",
        "statistic",
        "p_value",
        "p_value_fdr_bh",
        "p_value_fdr_bh_family",
        "significant_fdr_0_05",
        "notes",
    ]
    save_csv(pd.DataFrame(all_tests)[cols], out_dir / "hypothesis_tests_table.csv", index=False)
    save_csv(comp_df, out_dir / "largest_components.csv", index=False)
    save_json(h8_res, out_dir / "graph_summary.json", float_precision=6)

    _configure_plot_style()
    fig_jobs: tuple[tuple[str, Any, Any], ...] = (
        ("01_null_model_entity_sharing.png", _plot_null_models, h1_plot),
        ("02_velocity_and_interarrival.png", _plot_velocity, h2_plot),
        ("03_benford_and_round_amounts.png", _plot_benford_and_round, h5_plot),
        ("04_temporal_and_microsecond_diagnostics.png", _plot_temporal_diagnostics, h6_plot),
        ("05_graph_components_and_null.png", _plot_graph_components, h8_plot),
        ("06_interaction_risk_rates.png", _plot_interaction_rates, h7_plot["rates"]),
    )
    gen_files = [
        "hypotheses_summary.json",
        "hypothesis_tests_table.csv",
        "graph_summary.json",
        "largest_components.csv",
    ]
    for fname, fn, pdata in fig_jobs:
        fn(pdata, out_dir / fname, args.dpi)
        gen_files.append(fname)
        logger.info("Saved figure: %s (%d DPI)", fname, args.dpi)

    n_valid_p = sum(1 for t in all_tests if t["p_value"] is not None)
    n_sig = sum(1 for t in all_tests if t["significant_fdr_0_05"] is True)
    payload: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(tz=UTC).isoformat(),
            "script": "scripts/02_hypothesis_testing_and_graph.py",
            "input_file": str(in_path),
            "file_size_bytes": int(in_path.stat().st_size),
            "sha256": compute_file_sha256(in_path),
            "seed": seed,
            "alpha": alpha,
            "mc_simulations": args.mc_simulations,
            "graph_simulations": args.graph_simulations,
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "networkx_version": nx.__version__,
            "total_tests_recorded": len(all_tests),
            "tests_with_valid_p_value": n_valid_p,
            "tests_significant_fdr_bh_global": n_sig,
        },
        "h1_null_model_id_sharing": h1_res,
        "h2_velocity": h2_res,
        "h3_amount_and_card_testing": h3_res,
        "h4_country_switch": h4_res,
        "h5_benford_and_round_amounts": h5_res,
        "h6_temporal_and_microseconds": h6_res,
        "h7_interactions_and_structural": h7_res,
        "h8_graph_pointer": "graph_summary.json",
        "hypothesis_tests_table": all_tests,
        "generated_files": gen_files,
    }
    save_json(payload, out_dir / "hypotheses_summary.json", float_precision=6)
    logger.info(
        "Step 02 done (%d tests, %d significant after global BH-FDR at alpha=%.3f).",
        len(all_tests),
        n_sig,
        alpha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
