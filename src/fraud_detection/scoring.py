"""Explainable, offline/online-aligned risk scoring and decision policy.

Both offline batch scoring (``score_feature_dataframe``) and online streaming
call the exact same ``score_transaction_features`` function using only point
and strictly causal features. No ``offline_*`` columns are ever read here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from fraud_detection.config import ScoringConfig

ScoringProfile = Literal["baseline", "adaptive"]

SIGNAL_NAMES: tuple[str, ...] = (
    "S1_MAX_CAP_SPIKE",
    "S2_EXACT_REPEAT_USER_AMOUNT",
    "S3_MICRO_SPIKE_AMOUNT",
    "S4_CARD_TEST_FOLLOWUP_24H",
    "S5_EXTREME_HIGH_TAIL",
    "S6_BURST_VELOCITY_SWITCH",
    "S7_HIGH_RISK_CATEGORY_MODIFIER",
)

ADAPTIVE_SIGNAL_NAMES: tuple[str, ...] = (
    "S8_ONLINE_AMOUNT_ZSCORE",
    "S9_SHARED_DEVICE_OR_IP",
)

ALL_SIGNAL_NAMES: tuple[str, ...] = (*SIGNAL_NAMES, *ADAPTIVE_SIGNAL_NAMES)


def active_signal_names(profile: ScoringProfile = "baseline") -> tuple[str, ...]:
    """Return ordered signal names evaluated for the selected scoring profile."""
    return ALL_SIGNAL_NAMES if profile == "adaptive" else SIGNAL_NAMES


@dataclass(frozen=True, slots=True)
class ScoreResult:
    """Structured risk-scoring output for a single transaction."""

    raw_score: float
    risk_score: float
    risk_tier: str
    fraud_suspected: bool
    num_flags: int
    flags: dict[str, bool]
    sub_scores: dict[str, float]
    triggered_reasons: tuple[str, ...]

    @property
    def reasons_str(self) -> str:
        """Pipe-delimited string of triggered signal names (empty if none)."""
        return "|".join(self.triggered_reasons)


def _is_within_burst(gap_seconds: Any, limit_seconds: float) -> bool:
    """Return True when ``gap_seconds`` is finite and ``0 <= gap <= limit``."""
    if gap_seconds is None:
        return False
    val = float(gap_seconds)
    return math.isfinite(val) and 0.0 <= val <= limit_seconds


def score_transaction_features(
    features: Mapping[str, Any],
    cfg: ScoringConfig,
    amount: float | None = None,
    *,
    profile: ScoringProfile = "baseline",
) -> ScoreResult:
    """Evaluate all calibrated risk signals and return a ``ScoreResult``."""
    amt = float(amount) if amount is not None else float(features["amount_cents"]) / 100.0
    burst_limit = float(cfg.burst_velocity_seconds) + float(cfg.burst_velocity_tolerance_seconds)

    s1 = bool(features["is_point_spike_high"])
    s2 = int(features["user_prior_same_amount_count_7d"]) >= 1
    s3 = bool(features["is_point_spike_low"])
    s4 = (
        int(features["user_prior_micro_count_24h"]) >= 1
        and amt >= cfg.card_test_followup_min_amount
    )
    s5 = bool(features["is_extreme_tail"])

    user_burst = _is_within_burst(features.get("user_gap_seconds"), burst_limit) and bool(
        features["user_country_switched"]
    )
    device_burst = _is_within_burst(features.get("device_gap_seconds"), burst_limit) and bool(
        features["device_country_switched"]
    )
    s6 = user_burst or device_burst

    # Category modifier activates only alongside a primary high-value/tail signal
    # so ordinary electronics/jewelry/digital_goods purchases stay at score 0.
    s7 = bool(features["is_high_risk_category"]) and (s1 or s4 or s5)

    flags: dict[str, bool] = {
        "S1_MAX_CAP_SPIKE": s1,
        "S2_EXACT_REPEAT_USER_AMOUNT": s2,
        "S3_MICRO_SPIKE_AMOUNT": s3,
        "S4_CARD_TEST_FOLLOWUP_24H": s4,
        "S5_EXTREME_HIGH_TAIL": s5,
        "S6_BURST_VELOCITY_SWITCH": s6,
        "S7_HIGH_RISK_CATEGORY_MODIFIER": s7,
    }

    w = cfg.signal_weights
    weight_map: dict[str, float] = {
        "S1_MAX_CAP_SPIKE": w.s1_max_cap_spike,
        "S2_EXACT_REPEAT_USER_AMOUNT": w.s2_exact_repeat_user_amount,
        "S3_MICRO_SPIKE_AMOUNT": w.s3_micro_spike_amount,
        "S4_CARD_TEST_FOLLOWUP_24H": w.s4_card_test_followup_24h,
        "S5_EXTREME_HIGH_TAIL": w.s5_extreme_high_tail,
        "S6_BURST_VELOCITY_SWITCH": w.s6_burst_velocity_switch,
        "S7_HIGH_RISK_CATEGORY_MODIFIER": w.s7_high_risk_category_modifier,
    }

    names = SIGNAL_NAMES
    if profile == "adaptive":
        names = ALL_SIGNAL_NAMES
        ad = cfg.adaptive
        raw_z = features.get("online_amount_zscore")
        z_val = float(raw_z) if raw_z is not None else math.nan
        s8 = (
            ad.enable_s8_online_zscore
            and math.isfinite(z_val)
            and z_val >= ad.online_zscore_threshold
        )
        dev_users = int(features.get("device_distinct_users_24h") or 0)
        ip_users = int(features.get("ip_distinct_users_24h") or 0)
        min_users = ad.shared_entity_min_distinct_users
        s9 = ad.enable_s9_shared_device_or_ip and (dev_users >= min_users or ip_users >= min_users)
        flags["S8_ONLINE_AMOUNT_ZSCORE"] = s8
        flags["S9_SHARED_DEVICE_OR_IP"] = s9
        weight_map["S8_ONLINE_AMOUNT_ZSCORE"] = w.s8_online_amount_zscore
        weight_map["S9_SHARED_DEVICE_OR_IP"] = w.s9_shared_device_or_ip

    sub_scores: dict[str, float] = {
        name: (weight_map[name] if flags[name] else 0.0) for name in names
    }
    raw_score = float(sum(sub_scores.values()))
    risk_score = min(max(raw_score, cfg.score_min), cfg.score_max)

    if risk_score >= cfg.decision_threshold:
        tier = "HIGH"
        fraud_suspected = True
    elif risk_score >= cfg.medium_threshold:
        tier = "MEDIUM"
        fraud_suspected = False
    else:
        tier = "LOW"
        fraud_suspected = False

    reasons = tuple(name for name in names if flags[name])
    return ScoreResult(
        raw_score=raw_score,
        risk_score=risk_score,
        risk_tier=tier,
        fraud_suspected=fraud_suspected,
        num_flags=len(reasons),
        flags=flags,
        sub_scores=sub_scores,
        triggered_reasons=reasons,
    )


def score_feature_dataframe(df: pd.DataFrame, cfg: ScoringConfig) -> pd.DataFrame:
    """Score every row of a feature-enriched DataFrame via the shared scorer."""
    required = [
        "amount",
        "amount_cents",
        "is_point_spike_high",
        "is_point_spike_low",
        "is_extreme_tail",
        "is_high_risk_category",
        "user_prior_same_amount_count_7d",
        "user_prior_micro_count_24h",
        "user_gap_seconds",
        "user_country_switched",
        "device_gap_seconds",
        "device_country_switched",
    ]
    records = df[required].to_dict(orient="records")
    out_rows: list[dict[str, Any]] = []

    for rec in records:
        str_rec: dict[str, Any] = {str(k): v for k, v in rec.items()}
        res = score_transaction_features(str_rec, cfg, amount=float(str_rec["amount"]))
        row: dict[str, Any] = {}
        for name in SIGNAL_NAMES:
            row[f"subscore_{name}"] = res.sub_scores[name]
        row["raw_score"] = res.raw_score
        row["risk_score"] = res.risk_score
        row["risk_tier"] = res.risk_tier
        row["fraud_suspected"] = res.fraud_suspected
        row["num_flags"] = res.num_flags
        for name in SIGNAL_NAMES:
            row[f"flag_{name}"] = int(res.flags[name])
        row["triggered_reasons"] = res.reasons_str
        out_rows.append(row)

    score_df = pd.DataFrame(out_rows, index=df.index)
    score_df["fraud_suspected"] = score_df["fraud_suspected"].astype(bool)
    return pd.concat([df, score_df], axis=1)


def compute_overlap_statistics(scored_df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-pattern counts, flag-count distribution, and pairwise overlaps."""
    n_total = int(scored_df.shape[0])
    flagged_mask = scored_df["fraud_suspected"].astype(bool)
    n_flagged = int(flagged_mask.sum())

    per_pattern: dict[str, Any] = {}
    for name in SIGNAL_NAMES:
        col = f"flag_{name}"
        trig = scored_df[col].astype(int) == 1
        cnt_all = int(trig.sum())
        cnt_flagged = int((trig & flagged_mask).sum())
        per_pattern[name] = {
            "triggered_count": cnt_all,
            "triggered_rate_pct": (cnt_all / n_total) * 100.0 if n_total > 0 else None,
            "flagged_count": cnt_flagged,
            "share_of_flagged_pct": (cnt_flagged / n_flagged) * 100.0 if n_flagged > 0 else None,
        }

    num_flags = scored_df["num_flags"].astype(int)
    dist_all = {
        "0": int((num_flags == 0).sum()),
        "1": int((num_flags == 1).sum()),
        "2": int((num_flags == 2).sum()),
        "3+": int((num_flags >= 3).sum()),
    }
    nf_flagged = num_flags[flagged_mask]
    dist_flagged = {
        "1": int((nf_flagged == 1).sum()),
        "2": int((nf_flagged == 2).sum()),
        "3+": int((nf_flagged >= 3).sum()),
    }

    flag_matrix = scored_df[[f"flag_{name}" for name in SIGNAL_NAMES]].to_numpy(dtype=np.int64)
    co_mat = flag_matrix.T @ flag_matrix
    pairwise: dict[str, dict[str, int]] = {
        row_name: {col_name: int(co_mat[i, j]) for j, col_name in enumerate(SIGNAL_NAMES)}
        for i, row_name in enumerate(SIGNAL_NAMES)
    }

    combo_all = scored_df["triggered_reasons"].replace("", "<NONE>").value_counts().to_dict()
    combo_flagged = (
        scored_df.loc[flagged_mask, "triggered_reasons"]
        .replace("", "<NONE>")
        .value_counts()
        .to_dict()
    )

    return {
        "per_pattern": per_pattern,
        "flag_count_distribution_all": dist_all,
        "flag_count_distribution_flagged": dist_flagged,
        "pairwise_cooccurrence": pairwise,
        "exact_combinations_all": {str(k): int(v) for k, v in combo_all.items()},
        "exact_combinations_flagged": {str(k): int(v) for k, v in combo_flagged.items()},
    }


def compute_sensitivity_analysis(
    scored_df: pd.DataFrame,
    thresholds: Sequence[float],
) -> pd.DataFrame:
    """Evaluate flag counts, review queue rate, and flagged amount across thresholds."""
    n_total = int(scored_df.shape[0])
    scores = scored_df["risk_score"].to_numpy(dtype=float)
    amounts = scored_df["amount"].to_numpy(dtype=float)
    total_amt = float(np.sum(amounts)) if n_total > 0 else 0.0

    rows: list[dict[str, Any]] = []
    prev_cnt: int | None = None
    for thresh in sorted({float(t) for t in thresholds}):
        mask = scores >= thresh
        cnt = int(np.sum(mask))
        amt_sum = float(np.sum(amounts[mask])) if cnt > 0 else 0.0
        rows.append(
            {
                "threshold": thresh,
                "flagged_count": cnt,
                "total_count": n_total,
                "flagged_rate_pct": (cnt / n_total) * 100.0 if n_total > 0 else None,
                "delta_vs_prev_count": (cnt - prev_cnt) if prev_cnt is not None else 0,
                "total_flagged_amount": amt_sum,
                "flagged_amount_share_pct": (
                    (amt_sum / total_amt) * 100.0 if total_amt > 0 else None
                ),
            }
        )
        prev_cnt = cnt
    return pd.DataFrame(rows)
