"""Step 02b: Targeted deep dive into statistical anomalies from Steps 01 and 02.

Inspects exact repeated amounts (point-mass spikes such as 999.99 or sub-dollar
values), profiles extreme upper-tail and sub-dollar transactions, extracts
duplicate entity-amount tuples, decomposes .99/.00 and first-digit excesses
after removing point spikes, and runs unconfounded card-testing checks with
fixed follow-up thresholds.

All outputs are written to ``artifacts/hypotheses/deep_dive/``.
"""

from __future__ import annotations

import argparse
import logging
import math
import platform
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

EPOCH_UTC = pd.Timestamp("1970-01-01", tz="UTC")
LN2 = math.log(2.0)

PRIMARY = "#1F4E79"
SECONDARY = "#D95F02"
TERTIARY = "#2E8B57"
ACCENT = "#B22222"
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


def _safe_rate(num: int | float, den: int | float) -> float | None:
    """Return ``num / den`` or ``None`` when denominator is non-positive."""
    return float(num) / float(den) if den > 0 else None


def _safe_lift(obs: float | None, base: float | None) -> float | None:
    """Return ``obs / base`` when both values are valid and positive."""
    if obs is None or base is None or base <= 0.0:
        return None
    return float(obs) / float(base)


def _finite_or_none(val: Any) -> float | None:
    """Convert scalar to finite float or ``None``."""
    if val is None:
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _benjamini_hochberg(p_values: list[float | None]) -> list[float | None]:
    """Compute Benjamini-Hochberg FDR-adjusted p-values preserving ``None``."""
    indexed = [
        (i, float(p)) for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))
    ]
    m = len(indexed)
    adjusted: list[float | None] = [None] * len(p_values)
    if m == 0:
        return adjusted
    indexed.sort(key=lambda pair: pair[1])
    raw = np.array([pair[1] for pair in indexed], dtype=float)
    scaled = raw * (float(m) / np.arange(1, m + 1, dtype=float))
    clipped = np.clip(np.minimum.accumulate(scaled[::-1])[::-1], 0.0, 1.0)
    for (orig_i, _), adj in zip(indexed, clipped, strict=True):
        adjusted[orig_i] = float(adj)
    return adjusted


def _exp_cent_bin_prob(amount: float, scale: float) -> float:
    """Probability that ``round(Exp(scale), 2)`` lands on ``amount``."""
    if scale <= 0.0 or amount < 0.0:
        return 0.0
    lo = max(0.0, amount - 0.005)
    hi = amount + 0.005
    return float(math.exp(-lo / scale) - math.exp(-hi / scale))


def _exp_first_digit_probs(
    scale: float, seed: int = 42, n_draws: int = 1_000_000
) -> np.ndarray[Any, Any]:
    """Estimate first-significant-digit probabilities for ``round(Exp(scale), 2)``."""
    rng = np.random.default_rng(seed)
    draws = np.round(np.maximum(rng.exponential(scale=scale, size=n_draws), 0.01), 2)
    digits = np.floor(draws / np.power(10.0, np.floor(np.log10(draws)))).astype(np.int64)
    return np.array([(digits == d).mean() for d in range(1, 10)], dtype=float)


def _extract_cents_and_first_digit(raw_amount: pd.Series) -> tuple[list[int], list[int]]:
    """Return exact cents (0..99) and leading significant digits (1..9) via ``Decimal``."""
    cents: list[int] = []
    first_digits: list[int] = []
    for val in raw_amount.dropna().astype(str).str.strip():
        try:
            dec = Decimal(val)
        except InvalidOperation:
            continue
        if not dec.is_finite() or dec <= 0:
            continue
        for digit in dec.normalize().as_tuple().digits:
            if digit != 0:
                first_digits.append(int(digit))
                break
        scaled = dec * Decimal(100)
        if scaled == scaled.to_integral_value():
            cents.append(int(scaled) % 100)
    return cents, first_digits


def _analyze_amount_spikes(
    df: pd.DataFrame,
    robust_scale: float,
    top_k: int = 30,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Audit exact repeated amounts and test against a rounded Exponential baseline."""
    n_total = int(df.shape[0])
    counts = df["amount"].value_counts()
    n_unique = int(counts.shape[0])

    rows: list[dict[str, Any]] = []
    for amt_val, cnt_raw in counts.items():
        amt = float(amt_val)
        cnt = int(cnt_raw)
        p_bin = _exp_cent_bin_prob(amt, robust_scale)
        p_clamped = min(max(p_bin, 0.0), 1.0)
        exp_cnt = p_bin * float(n_total)
        p_val = (
            float(stats.binomtest(cnt, n_total, p_clamped, alternative="greater").pvalue)
            if p_clamped > 0.0
            else (0.0 if cnt > 0 else 1.0)
        )
        rows.append(
            {
                "amount": amt,
                "count": cnt,
                "share_pct": (cnt / n_total) * 100.0 if n_total > 0 else None,
                "expected_count_exp_robust": exp_cnt,
                "excess_count": cnt - exp_cnt,
                "lift_vs_exp_robust": _safe_lift(float(cnt), exp_cnt),
                "p_value_greater": p_val,
            }
        )

    all_df = pd.DataFrame(rows)
    m_tests = max(n_unique, 1)
    all_df["p_value_fdr_bh"] = _benjamini_hochberg(all_df["p_value_greater"].tolist())
    all_df["p_value_bonferroni"] = np.minimum(all_df["p_value_greater"] * float(m_tests), 1.0)
    all_df["is_significant_fdr_0_01"] = all_df["p_value_fdr_bh"] < 0.01
    all_df["is_significant_bonf_0_01"] = all_df["p_value_bonferroni"] < 0.01

    all_df = all_df.sort_values(
        by=["count", "p_value_greater", "amount"], ascending=[False, True, True]
    ).reset_index(drop=True)
    top_df = all_df.head(top_k).copy()
    sig_df = all_df[all_df["is_significant_bonf_0_01"]].copy()

    amt_s = df["amount"]
    key_regions = {
        "eq_0_01": int((amt_s == 0.01).sum()),
        "lt_0_50": int((amt_s < 0.50).sum()),
        "eq_0_99": int((amt_s == 0.99).sum()),
        "lt_1_00": int((amt_s < 1.00).sum()),
        "eq_1_00": int((amt_s == 1.00).sum()),
        "lte_5_00": int((amt_s <= 5.00).sum()),
        "gte_500_00": int((amt_s >= 500.00).sum()),
        "gte_600_00": int((amt_s >= 600.00).sum()),
        "gte_700_00": int((amt_s >= 700.00).sum()),
        "gte_900_00": int((amt_s >= 900.00).sum()),
        "gte_999_00": int((amt_s >= 999.00).sum()),
        "eq_999_99": int((amt_s == 999.99).sum()),
        "max_amount": float(amt_s.max()) if n_total > 0 else None,
        "min_amount": float(amt_s.min()) if n_total > 0 else None,
    }

    summary = {
        "n_total": n_total,
        "n_unique_amounts": n_unique,
        "robust_exp_scale_median_over_ln2": robust_scale,
        "key_regions": key_regions,
        "significant_bonferroni_0_01_count": int(sig_df.shape[0]),
        "significant_bonferroni_0_01_amounts": sig_df.to_dict(orient="records"),
        "top_repeated_amounts": top_df.to_dict(orient="records"),
    }
    return summary, top_df


def _profile_subset(full_df: pd.DataFrame, sub_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize category, country, temporal, and repetition profile of a subset."""
    n_sub = int(sub_df.shape[0])
    n_full = int(full_df.shape[0])
    if n_sub == 0:
        return {"count": 0, "share_of_total_pct": 0.0}

    user_counts = full_df["user_id"].value_counts()
    dev_counts = full_df["device_id"].value_counts()
    sub_u_rep = int((sub_df["user_id"].map(user_counts) >= 2).sum())
    sub_d_rep = int((sub_df["device_id"].map(dev_counts) >= 2).sum())

    by_cat = {str(k): int(v) for k, v in sub_df["merchant_category"].value_counts().items()}
    by_ctry = {str(k): int(v) for k, v in sub_df["country"].value_counts().items()}
    by_hour = {
        str(int(k)): int(v)
        for k, v in sub_df["timestamp"].dt.hour.value_counts().sort_index().items()
    }
    by_date = {
        str(k): int(v)
        for k, v in (
            sub_df["timestamp"].dt.strftime("%Y-%m-%d").value_counts().sort_index().items()
        )
    }
    top_vals = [
        {"amount": float(k), "count": int(v)}
        for k, v in sub_df["amount"].value_counts().head(15).items()
    ]

    return {
        "count": n_sub,
        "share_of_total_pct": (n_sub / n_full) * 100.0 if n_full > 0 else None,
        "unique_users": int(sub_df["user_id"].nunique()),
        "unique_devices": int(sub_df["device_id"].nunique()),
        "rows_with_repeat_user": sub_u_rep,
        "rows_with_repeat_device": sub_d_rep,
        "by_merchant_category": by_cat,
        "by_country": by_ctry,
        "distinct_utc_hours": len(by_hour),
        "by_utc_hour": by_hour,
        "by_utc_date": by_date,
        "raw_row_idx_min": int(sub_df["_orig_row_idx"].min()),
        "raw_row_idx_max": int(sub_df["_orig_row_idx"].max()),
        "top_exact_amounts": top_vals,
        "sample_transaction_ids": sub_df["transaction_id"].astype(str).head(25).tolist(),
    }


def _extract_duplicate_tuples(
    sorted_df: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Extract exact repeated entity-amount tuples and repeated IP rows."""
    specs: tuple[tuple[str, list[str]], ...] = (
        ("user_amount_category", ["user_id", "amount", "merchant_category"]),
        ("user_amount", ["user_id", "amount"]),
        ("device_amount_category", ["device_id", "amount", "merchant_category"]),
        ("device_amount", ["device_id", "amount"]),
        ("ip_address", ["ip_address"]),
    )
    export_cols = [
        "transaction_id",
        "user_id",
        "device_id",
        "amount",
        "currency",
        "merchant_category",
        "country",
        "ip_address",
        "timestamp",
        "local_hour",
        "_orig_row_idx",
    ]
    summary: dict[str, Any] = {}
    tables: dict[str, pd.DataFrame] = {}

    for name, cols in specs:
        mask = sorted_df.duplicated(subset=cols, keep=False)
        dup_df = sorted_df.loc[mask, export_cols].copy()
        if not dup_df.empty:
            dup_df = dup_df.sort_values(by=[*cols, "timestamp"], kind="mergesort").reset_index(
                drop=True
            )
            dup_df["gap_from_prev_in_group_seconds"] = (
                dup_df.groupby(cols, sort=False)["timestamp"].diff().dt.total_seconds()
            )
            dup_df["timestamp"] = dup_df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
            n_groups = int(dup_df.groupby(cols, sort=False).ngroups)
            top_amounts = [
                {"amount": float(k), "rows": int(v)}
                for k, v in dup_df["amount"].value_counts().head(10).items()
            ]
        else:
            dup_df["gap_from_prev_in_group_seconds"] = pd.Series(dtype=float)
            n_groups = 0
            top_amounts = []

        summary[name] = {
            "columns": cols,
            "total_rows": int(dup_df.shape[0]),
            "num_groups": n_groups,
            "top_amounts_in_duplicates": top_amounts,
        }
        tables[f"duplicate_{name}.csv"] = dup_df

    return summary, tables


def _decompose_cents_and_digits(
    df: pd.DataFrame,
    raw_amount: pd.Series,
    spike_amounts: list[float],
    robust_scale: float,
    seed: int,
) -> dict[str, Any]:
    """Re-run .99/.00, cents uniformity, and first-digit tests after removing spikes."""
    exp_fd_probs = _exp_first_digit_probs(robust_scale, seed=seed)

    variants: list[tuple[str, pd.Series]] = [
        ("all_rows", pd.Series(True, index=df.index)),
        ("excluding_999_99", df["amount"] != 999.99),
        ("excluding_999_99_and_0_99", ~df["amount"].isin([999.99, 0.99])),
    ]
    if spike_amounts:
        variants.append(("excluding_all_bonf_spikes", ~df["amount"].isin(spike_amounts)))

    results: dict[str, Any] = {
        "robust_exp_scale": robust_scale,
        "bonferroni_spike_amounts_excluded": spike_amounts,
        "variants": {},
    }
    for label, mask in variants:
        cents, fd = _extract_cents_and_first_digit(raw_amount.loc[mask])
        n_c, n_f = len(cents), len(fd)
        c_counter = Counter(cents)
        c99 = int(c_counter.get(99, 0))
        c00 = int(c_counter.get(0, 0))
        c01 = int(c_counter.get(1, 0))
        c_hist = np.array([c_counter.get(i, 0) for i in range(100)], dtype=float)
        c_chi = stats.chisquare(c_hist, f_exp=np.full(100, n_c / 100.0)) if n_c >= 100 else None

        fd_arr = np.array(fd, dtype=np.int64)
        fd_obs = np.array([int(np.sum(fd_arr == d)) for d in range(1, 10)], dtype=float)
        fd_exp = exp_fd_probs * float(n_f)
        fd_chi = stats.chisquare(fd_obs, f_exp=fd_exp) if n_f >= 50 else None

        results["variants"][label] = {
            "n_rows": int(mask.sum()),
            "cents_99_count": c99,
            "cents_99_expected": 0.01 * n_c,
            "cents_99_p_two_sided": (
                float(stats.binomtest(c99, n_c, 0.01).pvalue) if n_c > 0 else None
            ),
            "cents_00_count": c00,
            "cents_00_expected": 0.01 * n_c,
            "cents_00_p_two_sided": (
                float(stats.binomtest(c00, n_c, 0.01).pvalue) if n_c > 0 else None
            ),
            "cents_01_count": c01,
            "cents_01_expected": 0.01 * n_c,
            "cents_01_p_two_sided": (
                float(stats.binomtest(c01, n_c, 0.01).pvalue) if n_c > 0 else None
            ),
            "cents_uniformity_chi2": float(c_chi.statistic) if c_chi else None,
            "cents_uniformity_p": float(c_chi.pvalue) if c_chi else None,
            "first_digit_9_obs": int(fd_obs[8]) if n_f > 0 else 0,
            "first_digit_9_exp_vs_exp": float(fd_exp[8]) if n_f > 0 else 0.0,
            "first_digit_vs_exp_chi2": float(fd_chi.statistic) if fd_chi else None,
            "first_digit_vs_exp_p": float(fd_chi.pvalue) if fd_chi else None,
        }
    return results


def _unconfounded_card_testing(sorted_df: pd.DataFrame) -> dict[str, Any]:
    """Test whether small transactions are followed by fixed-threshold large ones."""
    amt_arr = sorted_df["amount"].to_numpy(dtype=float)
    ts_sec = (sorted_df["timestamp"] - EPOCH_UTC).dt.total_seconds().to_numpy(dtype=float)
    cuts = (0.50, 1.00, 5.00, 10.00)
    targets = (50.0, 100.0, 200.0, 500.0)
    windows = (("10min", 600.0), ("1h", 3600.0), ("6h", 21600.0), ("24h", 86400.0))

    rows: list[dict[str, Any]] = []
    for col, label in (("user_id", "user"), ("device_id", "device")):
        grp_idx = sorted_df.groupby(col, sort=False).indices
        for cut in cuts:
            for target in targets:
                for w_name, w_sec in windows:
                    s_tot = s_hit = o_tot = o_hit = 0
                    for pos in grp_idx.values():
                        if pos.size < 2:
                            continue
                        for j in range(pos.size - 1):
                            c_i, n_i = pos[j], pos[j + 1]
                            hit = (ts_sec[n_i] - ts_sec[c_i]) <= w_sec and amt_arr[n_i] >= target
                            if amt_arr[c_i] < cut:
                                s_tot += 1
                                s_hit += int(hit)
                            else:
                                o_tot += 1
                                o_hit += int(hit)
                    or_val: float | None = None
                    p_val: float | None = None
                    if s_tot > 0 and o_tot > 0:
                        raw_or, raw_p = stats.fisher_exact(
                            [[s_hit, s_tot - s_hit], [o_hit, o_tot - o_hit]],
                            alternative="greater",
                        )
                        or_val = _finite_or_none(raw_or)
                        p_val = _finite_or_none(raw_p)
                    s_rate = _safe_rate(s_hit, s_tot)
                    o_rate = _safe_rate(o_hit, o_tot)
                    rows.append(
                        {
                            "entity": label,
                            "small_lt": cut,
                            "next_gte_fixed": target,
                            "window": w_name,
                            "small_hit": s_hit,
                            "small_total": s_tot,
                            "small_rate": s_rate,
                            "other_hit": o_hit,
                            "other_total": o_tot,
                            "other_rate": o_rate,
                            "lift": _safe_lift(s_rate, o_rate),
                            "odds_ratio": or_val,
                            "p_value_greater": p_val,
                        }
                    )

    adj = _benjamini_hochberg([r["p_value_greater"] for r in rows])
    for row, p_adj in zip(rows, adj, strict=True):
        row["p_value_fdr_bh"] = p_adj

    sig_count = sum(
        1 for r in rows if r["p_value_fdr_bh"] is not None and r["p_value_fdr_bh"] < 0.05
    )
    min_p_row = min(
        (r for r in rows if r["p_value_greater"] is not None),
        key=lambda r: float(r["p_value_greater"]),
        default=None,
    )
    return {
        "total_combinations_tested": len(rows),
        "significant_fdr_0_05_count": sig_count,
        "lowest_raw_p_row": min_p_row,
        "results": rows,
    }


def _extract_fast_pairs(sorted_df: pd.DataFrame, max_gap_seconds: float = 1800.0) -> pd.DataFrame:
    """List all consecutive same-user and same-device pairs within ``max_gap_seconds``."""
    records: list[dict[str, Any]] = []
    for col, label in (("user_id", "user"), ("device_id", "device")):
        grp_idx = sorted_df.groupby(col, sort=False).indices
        for entity_id, pos in grp_idx.items():
            if pos.size < 2:
                continue
            for j in range(pos.size - 1):
                r1 = sorted_df.iloc[pos[j]]
                r2 = sorted_df.iloc[pos[j + 1]]
                gap = float((r2["timestamp"] - r1["timestamp"]).total_seconds())
                if gap <= max_gap_seconds:
                    records.append(
                        {
                            "entity_type": label,
                            "entity_id": str(entity_id),
                            "gap_seconds": gap,
                            "tx1_id": str(r1["transaction_id"]),
                            "tx2_id": str(r2["transaction_id"]),
                            "tx1_amount": float(r1["amount"]),
                            "tx2_amount": float(r2["amount"]),
                            "tx1_category": str(r1["merchant_category"]),
                            "tx2_category": str(r2["merchant_category"]),
                            "tx1_country": str(r1["country"]),
                            "tx2_country": str(r2["country"]),
                            "country_switched": str(r1["country"]) != str(r2["country"]),
                            "tx1_timestamp_utc": r1["timestamp"].isoformat(),
                            "tx2_timestamp_utc": r2["timestamp"].isoformat(),
                        }
                    )
    out = pd.DataFrame(records)
    if out.empty:
        return out
    return out.sort_values(by=["gap_seconds", "entity_type", "entity_id"]).reset_index(drop=True)


def _fit_exponential_comparison(df: pd.DataFrame, spike_amounts: list[float]) -> dict[str, Any]:
    """Compare Exponential fit before and after removing Bonferroni-significant spikes."""
    qs = [0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995, 0.999]
    out: dict[str, Any] = {}
    for label, sub in (
        ("full", df),
        ("no_bonf_spikes", df[~df["amount"].isin(spike_amounts)] if spike_amounts else df),
    ):
        vals = sub["amount"].to_numpy(dtype=float)
        n = int(vals.size)
        if n == 0:
            continue
        mle_scale = float(np.mean(vals))
        rob_scale = float(np.median(vals)) / LN2
        ks_mle = stats.kstest(vals, "expon", args=(0.0, mle_scale))
        ks_rob = stats.kstest(vals, "expon", args=(0.0, rob_scale))
        ks_100 = stats.kstest(vals, "expon", args=(0.0, 100.0))
        q_comp = {
            f"p{q * 100:g}": {
                "observed": float(np.quantile(vals, q)),
                "exp_robust": float(stats.expon.ppf(q, scale=rob_scale)),
                "exp_100": float(stats.expon.ppf(q, scale=100.0)),
            }
            for q in qs
        }
        out[label] = {
            "n": n,
            "mean_mle_scale": mle_scale,
            "median": float(np.median(vals)),
            "robust_scale_median_over_ln2": rob_scale,
            "ks_vs_mle": {"stat": float(ks_mle.statistic), "p": float(ks_mle.pvalue)},
            "ks_vs_robust": {"stat": float(ks_rob.statistic), "p": float(ks_rob.pvalue)},
            "ks_vs_exp_100": {"stat": float(ks_100.statistic), "p": float(ks_100.pvalue)},
            "quantiles": q_comp,
        }
    return out


def _plot_spikes_and_tail(
    df: pd.DataFrame,
    top_df: pd.DataFrame,
    robust_scale: float,
    out_path: Path,
    dpi: int,
) -> None:
    """Plot top 15 repeated amounts vs. expected count and upper-tail distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    show = top_df.head(15).iloc[::-1]
    y = np.arange(show.shape[0])
    labels = [f"${v:,.2f}" for v in show["amount"]]
    colors = [ACCENT if flag else PRIMARY for flag in show["is_significant_bonf_0_01"]]
    axes[0].barh(y, show["count"], color=colors, alpha=0.88, label="Observed (red=Bonf p<0.01)")
    axes[0].scatter(
        show["expected_count_exp_robust"],
        y,
        color="#111111",
        marker="D",
        s=26,
        zorder=5,
        label="Expected (Exp robust)",
    )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set(
        title="Top 15 Most Repeated Exact Amounts",
        xlabel="Transaction Count",
    )
    axes[0].legend(loc="lower right")

    tail = df.loc[df["amount"] >= 400.0, "amount"].to_numpy(dtype=float)
    bins = np.linspace(400.0, max(1005.0, float(df["amount"].max()) + 5.0), 40)
    axes[1].hist(tail, bins=bins, color=SECONDARY, edgecolor="white", alpha=0.85, label="Observed")
    bin_w = float(bins[1] - bins[0])
    centers = 0.5 * (bins[:-1] + bins[1:])
    exp_curve = df.shape[0] * bin_w * stats.expon.pdf(centers, scale=robust_scale)
    axes[1].plot(centers, exp_curve, color="#111111", lw=1.6, ls="--", label="Exp(robust) expected")
    axes[1].set(
        title=f"Upper Tail (Amount >= $400, n={tail.size})",
        xlabel="Amount ($)",
        ylabel="Transaction Count",
    )
    axes[1].legend(loc="upper right")

    fig.suptitle("Exact Amount Spikes & Upper-Tail Audit", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_micro_and_cents(
    df: pd.DataFrame,
    decomp: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    """Plot sub-$2 amount histogram and .99/.00/.01 decomposition across exclusions."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    micro = df.loc[df["amount"] <= 2.0, "amount"].to_numpy(dtype=float)
    bins = np.linspace(0.0, 2.02, 102)
    axes[0].hist(micro, bins=bins, color=TERTIARY, edgecolor="none", alpha=0.88)
    axes[0].axvline(1.0, color=ACCENT, ls="--", lw=1.2, label="$1.00")
    axes[0].set(
        title=f"Micro-Amount Distribution (<= $2.00, n={micro.size})",
        xlabel="Amount ($)",
        ylabel="Count per $0.02 bin",
    )
    axes[0].legend(loc="upper right")

    variants = decomp["variants"]
    v_names = list(variants.keys())
    x = np.arange(len(v_names))
    w = 0.25
    r99 = [
        variants[k]["cents_99_count"] / max(variants[k]["cents_99_expected"], 1.0) for k in v_names
    ]
    r00 = [
        variants[k]["cents_00_count"] / max(variants[k]["cents_00_expected"], 1.0) for k in v_names
    ]
    r01 = [
        variants[k]["cents_01_count"] / max(variants[k]["cents_01_expected"], 1.0) for k in v_names
    ]
    axes[1].bar(x - w, r99, w, color=ACCENT, alpha=0.85, label=".99")
    axes[1].bar(x, r00, w, color=PRIMARY, alpha=0.85, label=".00")
    axes[1].bar(x + w, r01, w, color=TERTIARY, alpha=0.85, label=".01")
    axes[1].axhline(1.0, color="#111111", ls="--", lw=1.2, label="Uniform (1.0x)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([n.replace("_", "\n") for n in v_names], fontsize=8)
    axes[1].set(
        title="Cent-Ending Lift Before & After Spike Removal",
        ylabel="Observed / Expected Ratio",
    )
    axes[1].legend(loc="upper right")

    fig.suptitle(
        "Micro-Amounts & Cent-Ending Decomposition", fontsize=13, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for Step 02b anomaly deep dive."""
    parser = argparse.ArgumentParser(
        description="Run targeted anomaly deep dive on the transaction dataset."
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
        default="artifacts/hypotheses/deep_dive",
        help="Directory for deep-dive outputs (default: artifacts/hypotheses/deep_dive).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Optional path to YAML config file (default: configs/config.yaml).",
    )
    parser.add_argument("--top-k", type=int, default=30, help="Top repeated amounts (default: 30).")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution DPI (default: 300).")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level: DEBUG, INFO, WARNING, ERROR (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Step 02b targeted anomaly deep dive."""
    args = parse_args(argv)
    logger: logging.Logger = setup_logging(level=args.log_level, logger_name="anomaly_deep_dive")

    cfg_path = resolve_path(args.config)
    config: dict[str, Any] = load_yaml_config(cfg_path) if cfg_path.is_file() else {}
    proj_cfg = config.get("project") or {}
    schema_cfg = config.get("schema") or {}
    seed = int(proj_cfg.get("seed", 42))
    expected_cols = tuple(schema_cfg.get("expected_columns", EXPECTED_COLUMNS))

    in_path = resolve_path(args.input)
    out_dir = ensure_dir(resolve_path(args.output_dir))
    loaded = load_transactions_csv(in_path, expected_columns=expected_cols)
    if loaded.missing_columns:
        raise ValueError(f"Input CSV is missing required columns: {loaded.missing_columns}")

    df = loaded.df.copy()
    df["_orig_row_idx"] = np.arange(df.shape[0], dtype=np.int64)
    sorted_df = (
        df.dropna(subset=["timestamp", "amount"])
        .sort_values(by=["timestamp", "transaction_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    raw_amt_sorted = loaded.raw_df.iloc[sorted_df["_orig_row_idx"].to_numpy()][
        "amount"
    ].reset_index(drop=True)

    robust_scale = float(sorted_df["amount"].median()) / LN2
    logger.info(
        "Loaded %d rows; robust Exp scale (median/ln2)=%.4f", sorted_df.shape[0], robust_scale
    )

    spikes_sum, top_df = _analyze_amount_spikes(sorted_df, robust_scale, top_k=args.top_k)
    spike_amounts = [float(r["amount"]) for r in spikes_sum["significant_bonferroni_0_01_amounts"]]
    save_csv(top_df, out_dir / "top_repeated_amounts.csv", index=False)

    sub_999 = sorted_df[sorted_df["amount"] == 999.99].copy()
    sub_500 = sorted_df[sorted_df["amount"] >= 500.0].copy()
    sub_lt1 = sorted_df[sorted_df["amount"] < 1.0].copy()
    profiles = {
        "amount_eq_999_99": _profile_subset(sorted_df, sub_999),
        "amount_gte_500_00": _profile_subset(sorted_df, sub_500),
        "amount_lt_1_00": _profile_subset(sorted_df, sub_lt1),
    }
    for fname, sub in (
        ("spike_999_99_rows.csv", sub_999),
        ("high_amount_ge_500_rows.csv", sub_500),
        ("small_amount_lt_1_rows.csv", sub_lt1),
    ):
        save_csv(sub, out_dir / fname, index=False)

    dup_sum, dup_tables = _extract_duplicate_tuples(sorted_df)
    for fname, tdf in dup_tables.items():
        if not tdf.empty:
            save_csv(tdf, out_dir / fname, index=False)

    decomp = _decompose_cents_and_digits(
        sorted_df, raw_amt_sorted, spike_amounts, robust_scale, seed
    )
    card_test = _unconfounded_card_testing(sorted_df)
    save_csv(
        pd.DataFrame(card_test["results"]),
        out_dir / "card_testing_fixed_thresholds.csv",
        index=False,
    )

    fast_pairs = _extract_fast_pairs(sorted_df, max_gap_seconds=1800.0)
    save_csv(fast_pairs, out_dir / "fast_consecutive_pairs_le_30min.csv", index=False)

    exp_fit = _fit_exponential_comparison(sorted_df, spike_amounts)

    _configure_plot_style()
    _plot_spikes_and_tail(
        sorted_df, top_df, robust_scale, out_dir / "01_amount_spikes_and_tail.png", args.dpi
    )
    _plot_micro_and_cents(
        sorted_df, decomp, out_dir / "02_micro_amount_and_cents_decomposition.png", args.dpi
    )

    payload: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(tz=UTC).isoformat(),
            "script": "scripts/02b_anomaly_deep_dive.py",
            "input_file": str(in_path),
            "sha256": compute_file_sha256(in_path),
            "seed": seed,
            "python_version": platform.python_version(),
        },
        "amount_spikes": spikes_sum,
        "subset_profiles": profiles,
        "duplicate_tuples": dup_sum,
        "cents_and_digits_decomposition": decomp,
        "unconfounded_card_testing_summary": {k: v for k, v in card_test.items() if k != "results"},
        "fast_pairs_le_30min_count": int(fast_pairs.shape[0]),
        "exponential_fit_comparison": exp_fit,
    }
    save_json(payload, out_dir / "deep_dive_summary.json", float_precision=6)
    logger.info("Step 02b completed. Outputs written to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
