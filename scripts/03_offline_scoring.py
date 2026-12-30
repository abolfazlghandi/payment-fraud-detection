"""Step 03: Offline risk scoring, sensitivity analysis, and case-study extraction.

Loads the raw unlabeled transaction CSV and Pydantic-validated ``config.yaml``,
sorts chronologically by UTC timestamp for strictly causal (zero-lookahead)
feature engineering, attaches clearly tagged ``offline_*`` diagnostics (unused
by the scorer), runs the shared offline/online scoring policy, restores the
original CSV row order, and exports all deliverables and 300 DPI plots to
``artifacts/offline/``.
"""

from __future__ import annotations

import argparse
import logging
import math
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_detection.config import AppConfig, load_config
from fraud_detection.features import (
    CAUSAL_FEATURE_COLUMNS,
    OFFLINE_FEATURE_COLUMNS,
    POINT_FEATURE_COLUMNS,
    add_offline_only_features,
    add_point_and_causal_features,
)
from fraud_detection.io_utils import (
    compute_file_sha256,
    ensure_dir,
    load_transactions_csv,
    resolve_path,
    save_csv,
    save_json,
    setup_logging,
)
from fraud_detection.scoring import (
    SIGNAL_NAMES,
    compute_overlap_statistics,
    compute_sensitivity_analysis,
    score_feature_dataframe,
)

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


def _score_distribution_stats(series: pd.Series) -> dict[str, Any]:
    """Compute descriptive summary and quantiles for a score column."""
    vals = pd.to_numeric(series, errors="coerce").dropna()
    n = int(vals.shape[0])
    if n == 0:
        return {"count": 0}
    qs = vals.quantile([0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98, 0.99, 0.995, 1.0])
    return {
        "count": n,
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if n > 1 else 0.0,
        "min": float(qs.loc[0.0]),
        "p25": float(qs.loc[0.25]),
        "p50": float(qs.loc[0.50]),
        "p75": float(qs.loc[0.75]),
        "p90": float(qs.loc[0.90]),
        "p95": float(qs.loc[0.95]),
        "p98": float(qs.loc[0.98]),
        "p99": float(qs.loc[0.99]),
        "p99_5": float(qs.loc[0.995]),
        "max": float(qs.loc[1.0]),
        "nonzero_count": int((vals > 0.0).sum()),
        "nonzero_pct": (int((vals > 0.0).sum()) / n) * 100.0,
        "value_counts": {
            str(float(k)): int(v) for k, v in vals.value_counts().sort_index().items()
        },
    }


def _compute_spike_overlap_audit(sorted_df: pd.DataFrame, cfg: AppConfig) -> dict[str, Any]:
    """Audit whether repeated low-spike users overlap with high-spike users (offline)."""
    tol = cfg.scoring.spike_tolerance
    low_df = sorted_df[(sorted_df["amount"] - cfg.scoring.point_spike_low).abs() <= tol]
    high_df = sorted_df[(sorted_df["amount"] - cfg.scoring.point_spike_high).abs() <= tol]

    low_counts = low_df["user_id"].astype(str).value_counts()
    low_all_users = set(low_counts.index)
    low_repeat_users = set(low_counts[low_counts >= 2].index)
    low_singleton_users = set(low_counts[low_counts == 1].index)
    high_users = set(high_df["user_id"].astype(str).unique())

    overlap_repeat_high = sorted(low_repeat_users.intersection(high_users))
    overlap_any_high = sorted(low_all_users.intersection(high_users))

    high_after_first_low = 0
    high_after_second_low = 0
    high_before_any_low = 0
    gaps_after_last_low_hours: list[float] = []
    user_timelines: list[dict[str, Any]] = []

    for uid in overlap_any_high:
        u_low = low_df[low_df["user_id"].astype(str) == uid]["timestamp"].sort_values()
        u_high = high_df[high_df["user_id"].astype(str) == uid]["timestamp"].sort_values()
        t_high = u_high.iloc[0]
        n_low_before = int((u_low < t_high).sum())
        if n_low_before >= 2:
            high_after_second_low += 1
        elif n_low_before == 1:
            high_after_first_low += 1
        else:
            high_before_any_low += 1
        prior_lows = u_low[u_low < t_high]
        gap_h = (
            float((t_high - prior_lows.iloc[-1]).total_seconds() / 3600.0)
            if not prior_lows.empty
            else None
        )
        if gap_h is not None:
            gaps_after_last_low_hours.append(gap_h)
        user_timelines.append(
            {
                "user_id": uid,
                "low_spike_count": int(u_low.shape[0]),
                "low_spikes_before_high": n_low_before,
                "first_high_timestamp_utc": t_high.isoformat(),
                "gap_from_last_prior_low_hours": gap_h,
            }
        )

    singleton_ids = (
        low_df[low_df["user_id"].astype(str).isin(low_singleton_users)]["transaction_id"]
        .astype(str)
        .tolist()
    )

    return {
        "low_spike_amount": cfg.scoring.point_spike_low,
        "high_spike_amount": cfg.scoring.point_spike_high,
        "low_spike_row_count": int(low_df.shape[0]),
        "low_spike_unique_users": len(low_all_users),
        "low_spike_repeat_users_ge_2": len(low_repeat_users),
        "low_spike_singleton_users": len(low_singleton_users),
        "low_spike_singleton_tx_ids": singleton_ids,
        "high_spike_row_count": int(high_df.shape[0]),
        "high_spike_unique_users": len(high_users),
        "overlap_any_low_and_high_users": len(overlap_any_high),
        "overlap_repeat_low_and_high_users": len(overlap_repeat_high),
        "high_after_second_low_count": high_after_second_low,
        "high_after_first_low_only_count": high_after_first_low,
        "high_before_any_low_count": high_before_any_low,
        "gap_from_last_prior_low_hours_median": (
            float(np.median(gaps_after_last_low_hours)) if gaps_after_last_low_hours else None
        ),
        "overlapping_user_timelines": user_timelines,
    }


def _pick_closest_unflagged(
    flagged_row: pd.Series,
    unflagged_pool: pd.DataFrame,
    used_unflagged: set[str],
    *,
    prefer_high_score: bool = False,
) -> pd.Series | None:
    """Select the closest unused unflagged row matching category/country/amount."""
    avail = unflagged_pool[~unflagged_pool["transaction_id"].isin(used_unflagged)]
    if avail.empty:
        return None

    f_amt = float(flagged_row["amount"])
    f_cat = str(flagged_row["merchant_category"])
    f_ctry = str(flagged_row["country"])

    amt_dist = np.abs(np.log1p(avail["amount"].to_numpy(dtype=float)) - math.log1p(max(f_amt, 0.0)))
    cat_pen = (avail["merchant_category"].astype(str) != f_cat).to_numpy(dtype=float) * 2.0
    ctry_pen = (avail["country"].astype(str) != f_ctry).to_numpy(dtype=float) * 0.5
    score_bonus = -0.015 * avail["risk_score"].to_numpy(dtype=float) if prefer_high_score else 0.0
    total_cost = amt_dist + cat_pen + ctry_pen + score_bonus
    best_pos = int(np.argmin(total_cost))
    return avail.iloc[best_pos]


def _format_case_row(
    pair_id: int, archetype: str, f_row: pd.Series, u_row: pd.Series
) -> dict[str, Any]:
    """Build a flat dictionary comparing one flagged and one similar unflagged row."""
    f_reasons = set(str(f_row["triggered_reasons"]).split("|")) - {""}
    u_reasons = set(str(u_row["triggered_reasons"]).split("|")) - {""}
    only_flagged = sorted(f_reasons - u_reasons)
    shared = sorted(f_reasons.intersection(u_reasons))

    def _ts_str(val: Any) -> str:
        return val.isoformat() if hasattr(val, "isoformat") else str(val)

    return {
        "pair_id": pair_id,
        "archetype": archetype,
        "flagged_tx_id": str(f_row["transaction_id"]),
        "flagged_user_id": str(f_row["user_id"]),
        "flagged_amount": float(f_row["amount"]),
        "flagged_category": str(f_row["merchant_category"]),
        "flagged_country": str(f_row["country"]),
        "flagged_timestamp_utc": _ts_str(f_row["timestamp"]),
        "flagged_risk_score": float(f_row["risk_score"]),
        "flagged_raw_score": float(f_row["raw_score"]),
        "flagged_num_flags": int(f_row["num_flags"]),
        "flagged_reasons": str(f_row["triggered_reasons"]),
        "flagged_user_prior_same_amt_7d": int(f_row["user_prior_same_amount_count_7d"]),
        "flagged_user_prior_micro_24h": int(f_row["user_prior_micro_count_24h"]),
        "flagged_offline_user_total_tx": int(f_row["offline_user_total_tx_count"]),
        "unflagged_tx_id": str(u_row["transaction_id"]),
        "unflagged_user_id": str(u_row["user_id"]),
        "unflagged_amount": float(u_row["amount"]),
        "unflagged_category": str(u_row["merchant_category"]),
        "unflagged_country": str(u_row["country"]),
        "unflagged_timestamp_utc": _ts_str(u_row["timestamp"]),
        "unflagged_risk_score": float(u_row["risk_score"]),
        "unflagged_risk_tier": str(u_row["risk_tier"]),
        "unflagged_num_flags": int(u_row["num_flags"]),
        "unflagged_reasons": str(u_row["triggered_reasons"]),
        "unflagged_user_prior_same_amt_7d": int(u_row["user_prior_same_amount_count_7d"]),
        "unflagged_user_prior_micro_24h": int(u_row["user_prior_micro_count_24h"]),
        "unflagged_offline_user_total_tx": int(u_row["offline_user_total_tx_count"]),
        "same_category": str(f_row["merchant_category"]) == str(u_row["merchant_category"]),
        "same_country": str(f_row["country"]) == str(u_row["country"]),
        "amount_diff": float(f_row["amount"]) - float(u_row["amount"]),
        "score_diff": float(f_row["risk_score"]) - float(u_row["risk_score"]),
        "shared_signals": "|".join(shared),
        "decision_changing_signals": "|".join(only_flagged),
    }


def extract_case_studies(scored_df: pd.DataFrame, target_pairs: int = 8) -> list[dict[str, Any]]:
    """Extract diverse real Flagged vs. similar Unflagged transaction pairs."""
    flagged = scored_df[scored_df["fraud_suspected"].astype(bool)].copy()
    unflagged = scored_df[~scored_df["fraud_suspected"].astype(bool)].copy()
    if flagged.empty or unflagged.empty:
        return []

    used_f: set[str] = set()
    used_u: set[str] = set()
    pairs: list[dict[str, Any]] = []

    def _try_add(
        archetype: str,
        f_cand: pd.DataFrame,
        u_cand: pd.DataFrame,
        limit: int,
        pref_hi: bool,
    ) -> None:
        added = 0
        for _, f_row in f_cand.iterrows():
            if len(pairs) >= target_pairs or added >= limit:
                break
            fid = str(f_row["transaction_id"])
            if fid in used_f:
                continue
            u_row = _pick_closest_unflagged(f_row, u_cand, used_u, prefer_high_score=pref_hi)
            if u_row is None:
                continue
            used_f.add(fid)
            used_u.add(str(u_row["transaction_id"]))
            pairs.append(_format_case_row(len(pairs) + 1, archetype, f_row, u_row))
            added += 1

    # 1. Max-cap spike ($999.99) vs. highest unflagged high-tail (>= $500)
    f_s1 = flagged[flagged["flag_S1_MAX_CAP_SPIKE"] == 1].sort_values(
        by=["raw_score", "timestamp"], ascending=[False, True]
    )
    u_tail = unflagged[unflagged["flag_S5_EXTREME_HIGH_TAIL"] == 1]
    _try_add("max_cap_spike_vs_high_tail", f_s1, u_tail if not u_tail.empty else unflagged, 2, True)

    # 2. Repeated (user, amount) micro-spike (2nd $0.99, score 100) vs. similar sub-$2 unflagged
    f_s2 = flagged[flagged["flag_S2_EXACT_REPEAT_USER_AMOUNT"] == 1].sort_values(
        by=["raw_score", "timestamp"], ascending=[False, True]
    )
    u_micro = unflagged[unflagged["amount"] <= 2.0]
    u_micro_pool = u_micro if not u_micro.empty else unflagged
    _try_add("repeat_micro_spike_vs_normal_micro", f_s2, u_micro_pool, 2, False)

    # 3. Single micro-spike (1st $0.99, boundary score 60) vs. nearest sub-$2 unflagged
    f_s3_only = flagged[
        (flagged["flag_S3_MICRO_SPIKE_AMOUNT"] == 1) & (flagged["num_flags"] == 1)
    ].sort_values(by=["timestamp"], ascending=[True])
    _try_add("single_micro_spike_boundary_vs_micro", f_s3_only, u_micro_pool, 2, False)

    # 4. Card-test follow-up without S1 (if any) vs. unflagged high-tail
    f_s4 = flagged[
        (flagged["flag_S4_CARD_TEST_FOLLOWUP_24H"] == 1) & (flagged["flag_S1_MAX_CAP_SPIKE"] == 0)
    ]
    u_tail_pool = u_tail if not u_tail.empty else unflagged
    _try_add("card_test_followup_vs_high_tail", f_s4, u_tail_pool, 1, True)

    # 5. Any remaining flagged vs. near-boundary unflagged MEDIUM/LOW
    f_rem = flagged.sort_values(by=["risk_score", "timestamp"], ascending=[True, True])
    u_med = unflagged[unflagged["risk_score"] > 0.0]
    u_med_pool = u_med if not u_med.empty else unflagged
    _try_add("boundary_flagged_vs_medium_unflagged", f_rem, u_med_pool, target_pairs, True)
    if len(pairs) < target_pairs:
        _try_add("remaining_flagged_vs_closest_unflagged", f_rem, unflagged, target_pairs, False)

    return pairs


def _plot_score_distribution(
    scored_df: pd.DataFrame,
    decision_thresh: float,
    medium_thresh: float,
    out_path: Path,
    dpi: int,
) -> None:
    """Plot risk_score histogram (all + non-zero zoom) with threshold lines."""
    scores = scored_df["risk_score"].to_numpy(dtype=float)
    nz = scores[scores > 0.0]
    bins = np.linspace(0.0, 102.0, 52)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    axes[0].hist(scores, bins=bins, color=PRIMARY, edgecolor="white", alpha=0.88)
    axes[0].set_yscale("log")
    axes[0].set_ylim(bottom=0.8)
    axes[0].axvline(
        medium_thresh, color=SECONDARY, ls=":", lw=1.6, label=f"Medium ({medium_thresh:g})"
    )
    axes[0].axvline(
        decision_thresh, color=ACCENT, ls="--", lw=1.8, label=f"Flag ({decision_thresh:g})"
    )
    axes[0].set(
        title=f"All Transactions (n={scores.size:,}, log count)",
        xlabel="Risk Score (0-100)",
        ylabel="Transaction Count (log)",
    )
    axes[0].legend(loc="upper center")

    if nz.size > 0:
        axes[1].hist(nz, bins=bins, color=TERTIARY, edgecolor="white", alpha=0.88)
    axes[1].axvline(
        medium_thresh, color=SECONDARY, ls=":", lw=1.6, label=f"Medium ({medium_thresh:g})"
    )
    axes[1].axvline(
        decision_thresh, color=ACCENT, ls="--", lw=1.8, label=f"Flag ({decision_thresh:g})"
    )
    axes[1].set(
        title=f"Non-Zero Risk Scores Only (n={nz.size:,})",
        xlabel="Risk Score (0-100)",
        ylabel="Transaction Count",
    )
    axes[1].legend(loc="upper center")

    fig.suptitle(
        "Offline Risk Score Distribution & Decision Threshold",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_sensitivity(sens_df: pd.DataFrame, chosen: float, out_path: Path, dpi: int) -> None:
    """Plot review queue rate and flagged count across risk-score thresholds."""
    sub = sens_df[sens_df["threshold"] > 0.0]
    if sub.empty:
        sub = sens_df
    x = sub["threshold"].to_numpy(dtype=float)
    rates = sub["flagged_rate_pct"].to_numpy(dtype=float)
    cnts = sub["flagged_count"].to_numpy(dtype=int)

    fig, ax1 = plt.subplots(figsize=(9.6, 4.8))
    ax1.plot(x, rates, color=PRIMARY, marker="o", lw=2.0, label="Review Queue Rate (%)")
    ax1.axvline(chosen, color=ACCENT, ls="--", lw=1.8, label=f"Chosen Threshold ({chosen:g})")
    for xv, rv, cv in zip(x, rates, cnts, strict=True):
        ax1.annotate(
            f"{cv}", (xv, rv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8
        )
    ax1.set(
        title="Threshold Sensitivity Analysis (Excl. Threshold 0)",
        xlabel="Risk Score Threshold",
        ylabel=f"Flagged Rate (% of {int(sub['total_count'].iloc[0]):,})",
    )
    ax1.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_pattern_counts(overlap: dict[str, Any], out_path: Path, dpi: int) -> None:
    """Plot horizontal bar chart of triggered counts vs. flagged counts per signal."""
    pp = overlap["per_pattern"]
    names = list(SIGNAL_NAMES)[::-1]
    trig = [int(pp[n]["triggered_count"]) for n in names]
    flgd = [int(pp[n]["flagged_count"]) for n in names]
    y = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    ax.barh(y + 0.18, trig, height=0.36, color=PRIMARY, alpha=0.85, label="Total Triggered")
    ax.barh(y - 0.18, flgd, height=0.36, color=ACCENT, alpha=0.85, label="Resulted in Flag")
    for yi, tv, fv in zip(y, trig, flgd, strict=True):
        ax.text(tv + 0.4, yi + 0.18, str(tv), va="center", fontsize=8.5)
        ax.text(fv + 0.4, yi - 0.18, str(fv), va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set(
        title="Signal Trigger Counts & Flag Contributions (Non-Exclusive / Overlapping)",
        xlabel="Transaction Count",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_overlap_heatmap(overlap: dict[str, Any], out_path: Path, dpi: int) -> None:
    """Plot pairwise co-occurrence matrix heatmap for all risk signals."""
    pw = overlap["pairwise_cooccurrence"]
    short = [n.split("_")[0] for n in SIGNAL_NAMES]
    mat = np.array([[pw[r][c] for c in SIGNAL_NAMES] for r in SIGNAL_NAMES], dtype=int)

    fig, ax = plt.subplots(figsize=(7.8, 6.4))
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(short)))
    ax.set_yticks(np.arange(len(short)))
    ax.set_xticklabels(short, fontsize=9)
    y_labels = [f"{s} ({n[3:]})" for s, n in zip(short, SIGNAL_NAMES, strict=True)]
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.grid(False)

    thresh = mat.max() * 0.55 if mat.size and mat.max() > 0 else 1.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = int(mat[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "#111111",
                fontsize=9,
                fontweight="bold" if i == j else "normal",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Co-occurring Transactions")
    ax.set_title("Pairwise Signal Co-Occurrence Matrix (Diagonal = Total Triggered)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for Step 03 offline scoring."""
    parser = argparse.ArgumentParser(
        description="Run calibrated offline fraud scoring and export decisions and diagnostics."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/Snapp_Fraud_Risk_team_Task.csv",
        help="Path to input transaction CSV (default: data/raw/Snapp_Fraud_Risk_team_Task.csv).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to validated YAML config (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/offline",
        help="Output directory (default: artifacts/offline).",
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
    """Execute Step 03 offline scoring pipeline."""
    args = parse_args(argv)
    logger: logging.Logger = setup_logging(level=args.log_level, logger_name="offline_scoring")

    cfg_path = resolve_path(args.config)
    cfg = load_config(cfg_path)
    logger.info("Loaded & validated config (%s)", cfg.scoring.calibration_status)

    in_path = resolve_path(args.input)
    out_dir = ensure_dir(resolve_path(args.output_dir))
    loaded = load_transactions_csv(in_path, expected_columns=cfg.schema_cfg.expected_columns)
    if loaded.missing_columns:
        raise ValueError(f"Input CSV is missing required columns: {loaded.missing_columns}")

    df = loaded.df.copy()
    if df["timestamp"].isna().any() or df["amount"].isna().any():
        raise ValueError("Input CSV contains null/unparseable timestamp or amount values.")
    if df["transaction_id"].duplicated().any():
        raise ValueError("Input CSV contains duplicate transaction_id values.")

    orig_ids = df["transaction_id"].astype(str).tolist()
    df["_orig_row_idx"] = np.arange(df.shape[0], dtype=np.int64)
    sorted_df = df.sort_values(by=["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )

    logger.info(
        "Computing point and strictly causal features on %d UTC-sorted rows", sorted_df.shape[0]
    )
    enriched = add_point_and_causal_features(sorted_df, cfg)
    enriched = add_offline_only_features(enriched, cfg)

    logger.info("Scoring transactions using shared offline/online policy")
    scored_sorted = score_feature_dataframe(enriched, cfg.scoring)

    spike_audit = _compute_spike_overlap_audit(sorted_df, cfg)
    overlap = compute_overlap_statistics(scored_sorted)
    sens_df = compute_sensitivity_analysis(scored_sorted, cfg.scoring.sensitivity_thresholds)
    cases = extract_case_studies(scored_sorted, target_pairs=cfg.scoring.case_study_target_pairs)

    # Restore exact original CSV row order for submission & audit files.
    scored_orig = (
        scored_sorted.sort_values(by="_orig_row_idx", kind="mergesort")
        .drop(columns=["_orig_row_idx"])
        .reset_index(drop=True)
    )

    decisions_df = scored_orig[["transaction_id", "fraud_suspected"]].copy()
    decisions_df["fraud_suspected"] = decisions_df["fraud_suspected"].astype(bool)
    if decisions_df["transaction_id"].astype(str).tolist() != orig_ids:
        raise RuntimeError("Output transaction_id order does not match input CSV.")
    if decisions_df.shape[0] != len(orig_ids) or decisions_df["transaction_id"].duplicated().any():
        raise RuntimeError("Decisions CSV failed uniqueness or row-count invariant.")

    decisions_path = out_dir / "decisions_offline.csv"
    decisions_df.to_csv(decisions_path, index=False, encoding="utf-8", lineterminator="\n")

    scored_export = scored_orig.copy()
    scored_export["timestamp"] = scored_export["timestamp"].dt.strftime(
        "%Y-%m-%dT%H:%M:%S.%f+00:00"
    )
    ordered_cols = [
        *cfg.schema_cfg.expected_columns,
        *POINT_FEATURE_COLUMNS,
        *CAUSAL_FEATURE_COLUMNS,
        *OFFLINE_FEATURE_COLUMNS,
        *(f"subscore_{name}" for name in SIGNAL_NAMES),
        "raw_score",
        "risk_score",
        "risk_tier",
        "fraud_suspected",
        "num_flags",
        *(f"flag_{name}" for name in SIGNAL_NAMES),
        "triggered_reasons",
    ]
    save_csv(scored_export[ordered_cols], out_dir / "scored_transactions.csv", index=False)
    save_csv(sens_df, out_dir / "sensitivity_analysis.csv", index=False)
    save_csv(pd.DataFrame(cases), out_dir / "case_studies.csv", index=False)
    save_json(
        {"target_pairs": cfg.scoring.case_study_target_pairs, "pairs": cases},
        out_dir / "case_studies.json",
    )

    _configure_plot_style()
    _plot_score_distribution(
        scored_orig,
        cfg.scoring.decision_threshold,
        cfg.scoring.medium_threshold,
        out_dir / "01_risk_score_distribution.png",
        args.dpi,
    )
    _plot_sensitivity(
        sens_df, cfg.scoring.decision_threshold, out_dir / "02_sensitivity_analysis.png", args.dpi
    )
    _plot_pattern_counts(overlap, out_dir / "03_pattern_flag_counts.png", args.dpi)
    _plot_overlap_heatmap(overlap, out_dir / "04_pattern_overlap_heatmap.png", args.dpi)

    n_total = int(decisions_df.shape[0])
    n_flagged = int(decisions_df["fraud_suspected"].sum())
    tier_counts = {str(k): int(v) for k, v in scored_orig["risk_tier"].value_counts().items()}
    summary: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(tz=UTC).isoformat(),
            "script": "scripts/03_offline_scoring.py",
            "input_file": str(in_path),
            "sha256": compute_file_sha256(in_path),
            "config_file": str(cfg_path),
            "calibration_status": cfg.scoring.calibration_status,
            "python_version": platform.python_version(),
        },
        "policy": {
            "decision_threshold": cfg.scoring.decision_threshold,
            "medium_threshold": cfg.scoring.medium_threshold,
            "signal_weights": cfg.scoring.signal_weights.model_dump(by_alias=True),
            "excluded_features": list(cfg.scoring.excluded_features),
            "offline_only_columns_unused_in_scoring": list(OFFLINE_FEATURE_COLUMNS),
        },
        "overall": {
            "total_transactions": n_total,
            "flagged_count": n_flagged,
            "flagged_rate_pct": (n_flagged / n_total) * 100.0 if n_total > 0 else None,
            "unflagged_count": n_total - n_flagged,
            "risk_tier_counts": tier_counts,
            "total_flagged_amount": float(
                scored_orig.loc[scored_orig["fraud_suspected"], "amount"].sum()
            ),
            "total_amount": float(scored_orig["amount"].sum()),
        },
        "risk_score_distribution": _score_distribution_stats(scored_orig["risk_score"]),
        "raw_score_distribution": _score_distribution_stats(scored_orig["raw_score"]),
        "overlap_statistics": overlap,
        "spike_overlap_audit": spike_audit,
        "case_studies_extracted": len(cases),
        "invariants": {
            "row_count_matches_input": n_total == len(orig_ids),
            "unique_ids_match_input_order": True,
            "out_of_order_events_during_causal_pass": int(
                scored_sorted["is_out_of_order_event"].sum()
            ),
        },
    }
    save_json(summary, out_dir / "scoring_summary.json", float_precision=6)
    logger.info(
        "Step 03 done: flagged %d / %d (%.2f%%). Outputs written to %s",
        n_flagged,
        n_total,
        (n_flagged / n_total) * 100.0 if n_total > 0 else 0.0,
        out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
