"""Tests for risk scoring, decision policy, zero lookahead, and unseen values."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import AppConfig, load_config
from fraud_detection.features import (
    CAUSAL_FEATURE_COLUMNS,
    POINT_FEATURE_COLUMNS,
    CausalHistoryTracker,
    add_point_and_causal_features,
    extract_online_features,
)
from fraud_detection.scoring import (
    SIGNAL_NAMES,
    compute_overlap_statistics,
    compute_sensitivity_analysis,
    score_feature_dataframe,
    score_transaction_features,
)
from fraud_detection.state import StreamingStateStore

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"
EPOCH_UTC = pd.Timestamp("1970-01-01", tz="UTC")


@pytest.fixture(scope="module")
def app_cfg() -> AppConfig:
    """Load validated repository configuration once per module."""
    return load_config(CONFIG_PATH)


def _base_features(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "amount_cents": 5000,
        "is_point_spike_high": False,
        "is_point_spike_low": False,
        "is_extreme_tail": False,
        "is_high_risk_category": False,
        "user_prior_same_amount_count_7d": 0,
        "user_prior_micro_count_24h": 0,
        "user_gap_seconds": None,
        "user_country_switched": False,
        "device_gap_seconds": None,
        "device_country_switched": False,
        "device_distinct_users_24h": 1,
        "ip_distinct_users_24h": 1,
        "online_amount_zscore": None,
    }
    base.update(overrides)
    return base


def _make_sorted_df(n: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ts = datetime(2025, 8, 5, 0, 0, 12, 350000, tzinfo=UTC)
    cats = ["groceries", "jewelry", "digital_goods", "electronics"]
    ctrys = ["US", "UK", "CA", "JP"]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        ts = base_ts + timedelta(minutes=i * 30, microseconds=i)
        rows.append(
            {
                "transaction_id": f"TX{10000 + i}",
                "user_id": f"USER{1000 + int(rng.integers(0, 60))}",
                "amount": float(np.round(np.maximum(rng.exponential(95.0), 0.05), 2)),
                "currency": "USD",
                "timestamp": ts,
                "merchant_category": cats[i % len(cats)],
                "country": ctrys[i % len(ctrys)],
                "ip_address": f"10.0.{i}.1",
                "device_id": f"DEV{1000 + int(rng.integers(0, 60))}",
                "local_hour": ts.hour,
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values(by=["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )


def test_clean_transaction_scores_zero_even_in_high_risk_category(app_cfg: AppConfig) -> None:
    """S7 modifier does not activate without a primary high-value/tail signal."""
    res = score_transaction_features(
        _base_features(is_high_risk_category=True), app_cfg.scoring, amount=50.0
    )
    assert res.raw_score == 0.0
    assert res.risk_score == 0.0
    assert res.risk_tier == "LOW"
    assert res.fraud_suspected is False
    assert res.triggered_reasons == ()


def test_baseline_signals_and_decision_tiers(app_cfg: AppConfig) -> None:
    """Verify baseline signal weights, score capping, and LOW/MEDIUM/HIGH tiers."""
    sc = app_cfg.scoring

    # S1 + S5 + S7 ($999.99 in digital_goods) -> 70 + 25 + 5 = 100
    r_s1 = score_transaction_features(
        _base_features(
            amount_cents=99999,
            is_point_spike_high=True,
            is_extreme_tail=True,
            is_high_risk_category=True,
        ),
        sc,
        amount=999.99,
    )
    assert (r_s1.raw_score, r_s1.risk_score, r_s1.risk_tier, r_s1.fraud_suspected) == (
        100.0,
        100.0,
        "HIGH",
        True,
    )

    # S3 only (1st $0.99) -> exact threshold boundary 60.0 -> HIGH
    r_s3 = score_transaction_features(
        _base_features(amount_cents=99, is_point_spike_low=True), sc, amount=0.99
    )
    assert (r_s3.risk_score, r_s3.risk_tier, r_s3.fraud_suspected) == (60.0, "HIGH", True)
    assert r_s3.triggered_reasons == ("S3_MICRO_SPIKE_AMOUNT",)

    # S2 + S3 (2nd $0.99) -> raw 125.0 capped to 100.0
    r_s23 = score_transaction_features(
        _base_features(amount_cents=99, is_point_spike_low=True, user_prior_same_amount_count_7d=1),
        sc,
        amount=0.99,
    )
    assert (r_s23.raw_score, r_s23.risk_score, r_s23.fraud_suspected) == (125.0, 100.0, True)

    # S5 only ($600 groceries) -> 25.0 -> LOW
    r_s5 = score_transaction_features(
        _base_features(amount_cents=60000, is_extreme_tail=True), sc, amount=600.0
    )
    assert (r_s5.risk_score, r_s5.risk_tier, r_s5.fraud_suspected) == (25.0, "LOW", False)

    # S5 + S7 ($600 jewelry) -> 30.0 -> MEDIUM
    r_s57 = score_transaction_features(
        _base_features(amount_cents=60000, is_extreme_tail=True, is_high_risk_category=True),
        sc,
        amount=600.0,
    )
    assert (r_s57.risk_score, r_s57.risk_tier, r_s57.fraud_suspected) == (30.0, "MEDIUM", False)

    # S4 + S5 + S7 (prior micro 24h + $520 electronics) -> 65.0 -> HIGH
    r_s4 = score_transaction_features(
        _base_features(
            amount_cents=52000,
            is_extreme_tail=True,
            is_high_risk_category=True,
            user_prior_micro_count_24h=1,
        ),
        sc,
        amount=520.0,
    )
    assert (r_s4.risk_score, r_s4.risk_tier, r_s4.fraud_suspected) == (65.0, "HIGH", True)


def test_burst_velocity_switch_tolerance(app_cfg: AppConfig) -> None:
    """S6 triggers within burst_velocity_seconds + tolerance only when country switches."""
    sc = app_cfg.scoring

    # 600.012s is inside 600 + 5s tolerance -> triggers
    r_hit = score_transaction_features(
        _base_features(user_gap_seconds=600.012, user_country_switched=True), sc, amount=40.0
    )
    assert r_hit.risk_score == 20.0
    assert r_hit.triggered_reasons == ("S6_BURST_VELOCITY_SWITCH",)

    # Same gap without country switch -> 0
    r_no_sw = score_transaction_features(
        _base_features(user_gap_seconds=600.012, user_country_switched=False), sc, amount=40.0
    )
    assert r_no_sw.risk_score == 0.0

    # Outside tolerance (606s > 605s) -> 0
    r_slow = score_transaction_features(
        _base_features(device_gap_seconds=606.0, device_country_switched=True), sc, amount=40.0
    )
    assert r_slow.risk_score == 0.0


def test_adaptive_profile_signals_s8_and_s9(app_cfg: AppConfig) -> None:
    """S8 and S9 stay inactive in baseline and fire properly in adaptive profile."""
    sc = app_cfg.scoring
    feats = _base_features(online_amount_zscore=3.5, device_distinct_users_24h=2)

    r_base = score_transaction_features(feats, sc, amount=460.0, profile="baseline")
    assert r_base.risk_score == 0.0
    assert r_base.fraud_suspected is False

    r_adap = score_transaction_features(feats, sc, amount=460.0, profile="adaptive")
    assert r_adap.raw_score == 125.0
    assert r_adap.risk_score == 100.0
    assert r_adap.fraud_suspected is True
    assert set(r_adap.triggered_reasons) == {"S8_ONLINE_AMOUNT_ZSCORE", "S9_SHARED_DEVICE_OR_IP"}

    r_below_z = score_transaction_features(
        _base_features(online_amount_zscore=2.99, device_distinct_users_24h=1),
        sc,
        amount=410.0,
        profile="adaptive",
    )
    assert r_below_z.risk_score == 0.0
    assert r_below_z.fraud_suspected is False

    r_ip_only = score_transaction_features(
        _base_features(ip_distinct_users_24h=2), sc, amount=80.0, profile="adaptive"
    )
    assert r_ip_only.risk_score == 65.0
    assert r_ip_only.triggered_reasons == ("S9_SHARED_DEVICE_OR_IP",)


def test_no_lookahead_offline_batch_future_mutation_and_append(app_cfg: AppConfig) -> None:
    """Mutating or appending future rows must not change earlier causal features or scores."""
    df = _make_sorted_df(n=60, seed=11)
    cutoff = 30
    target_user = str(df.loc[5, "user_id"])
    target_dev = str(df.loc[5, "device_id"])

    orig = score_feature_dataframe(
        add_point_and_causal_features(df.copy(), app_cfg), app_cfg.scoring
    )

    # 1. Mutate future half heavily (spikes, matching user/device, country flips).
    df_mut = df.copy()
    df_mut.loc[cutoff:, "user_id"] = target_user
    df_mut.loc[cutoff:, "device_id"] = target_dev
    df_mut.loc[cutoff:, "amount"] = 999.99
    df_mut.loc[cutoff + 1 :: 2, "amount"] = 0.99
    df_mut.loc[cutoff:, "country"] = "ZZ"
    mutated = score_feature_dataframe(
        add_point_and_causal_features(df_mut, app_cfg), app_cfg.scoring
    )

    # 2. Append extra extreme future rows.
    extra = df.iloc[:15].copy()
    extra["transaction_id"] = [f"TX99{i:03d}" for i in range(15)]
    extra["timestamp"] = df["timestamp"].max() + pd.to_timedelta(np.arange(1, 16) * 10, unit="min")
    extra["user_id"] = target_user
    extra["amount"] = 0.99
    df_app = pd.concat([df, extra], ignore_index=True)
    appended = score_feature_dataframe(
        add_point_and_causal_features(df_app, app_cfg), app_cfg.scoring
    )

    check_cols = [
        *POINT_FEATURE_COLUMNS,
        *CAUSAL_FEATURE_COLUMNS,
        "raw_score",
        "risk_score",
        "risk_tier",
        "fraud_suspected",
        "triggered_reasons",
    ]
    for col in check_cols:
        base_vals = orig.loc[: cutoff - 1, col].fillna(-999999).tolist()
        assert mutated.loc[: cutoff - 1, col].fillna(-999999).tolist() == base_vals, col
        assert appended.loc[: cutoff - 1, col].fillna(-999999).tolist() == base_vals, col


def test_no_lookahead_online_streaming_prefix_invariance(app_cfg: AppConfig) -> None:
    """Streaming scores on a prefix equal scores when followed by future anomalies."""
    df = _make_sorted_df(n=60, seed=21)
    hr_cats = frozenset(app_cfg.scoring.high_risk_categories)

    def _run(frame: pd.DataFrame) -> list[tuple[float, bool, str]]:
        store = StreamingStateStore(
            medium_seconds=app_cfg.time_windows.medium_seconds,
            day_seconds=app_cfg.time_windows.day_seconds,
            long_seconds=app_cfg.time_windows.long_seconds,
            repeat_amount_window_seconds=app_cfg.scoring.repeat_user_amount_window_seconds,
            card_test_window_seconds=app_cfg.scoring.card_test_window_seconds,
            ttl_seconds=app_cfg.streaming.state_ttl_seconds,
            normalization_mode="online_welford",
            welford_min_samples=10,
        )
        out: list[tuple[float, bool, str]] = []
        for _, row in frame.iterrows():
            amt = float(row["amount"])
            ts_sec = float((row["timestamp"] - EPOCH_UTC).total_seconds())
            feats = store.observe_and_extract(
                user_id=str(row["user_id"]),
                device_id=str(row["device_id"]),
                ip_address=str(row["ip_address"]),
                merchant_category=str(row["merchant_category"]),
                amount=amt,
                amount_cents=round(amt * 100.0),
                country=str(row["country"]),
                ts_sec=ts_sec,
                is_micro_amount=amt < app_cfg.scoring.micro_amount_max,
                is_point_spike_low=abs(amt - app_cfg.scoring.point_spike_low)
                <= app_cfg.scoring.spike_tolerance,
            )
            feats["amount_cents"] = round(amt * 100.0)
            feats["is_point_spike_high"] = (
                abs(amt - app_cfg.scoring.point_spike_high) <= app_cfg.scoring.spike_tolerance
            )
            feats["is_point_spike_low"] = (
                abs(amt - app_cfg.scoring.point_spike_low) <= app_cfg.scoring.spike_tolerance
            )
            feats["is_extreme_tail"] = amt >= app_cfg.scoring.extreme_tail_amount
            feats["is_high_risk_category"] = str(row["merchant_category"]) in hr_cats
            res = score_transaction_features(feats, app_cfg.scoring, amount=amt, profile="adaptive")
            out.append((res.risk_score, res.fraud_suspected, res.reasons_str))
        return out

    prefix_out = _run(df.iloc[:30])
    full_out = _run(df)
    assert full_out[:30] == prefix_out


def test_add_point_and_causal_features_rejects_unsorted_df(app_cfg: AppConfig) -> None:
    """Passing a non-monotonically sorted DataFrame raises ValueError."""
    df = _make_sorted_df(n=5)
    unsorted = df.iloc[[0, 2, 1, 3, 4]].reset_index(drop=True)
    with pytest.raises(ValueError, match="sorted by UTC timestamp"):
        add_point_and_causal_features(unsorted, app_cfg)


def test_offline_and_online_tracker_parity(app_cfg: AppConfig) -> None:
    """Batch offline extraction and event-by-event extract_online_features match exactly."""
    df = _make_sorted_df(n=50, seed=9)
    df.loc[5, "user_id"] = "U_PARITY"
    df.loc[5, "amount"] = 0.99
    df.loc[15, "user_id"] = "U_PARITY"
    df.loc[15, "amount"] = 0.99
    df.loc[20, "user_id"] = "U_PARITY"
    df.loc[20, "amount"] = 999.99

    batch = score_feature_dataframe(add_point_and_causal_features(df, app_cfg), app_cfg.scoring)
    tracker = CausalHistoryTracker.from_config(app_cfg, bounded=False)
    nh = frozenset(app_cfg.eda.night_hours)
    hr = frozenset(app_cfg.scoring.high_risk_categories)

    exp_scores = batch["risk_score"].tolist()
    exp_flags = batch["fraud_suspected"].tolist()
    exp_reasons = batch["triggered_reasons"].tolist()
    for i, (_, row) in enumerate(df.iterrows()):
        ts_val = row["timestamp"]
        ts_sec = float((ts_val - EPOCH_UTC).total_seconds())
        rec = {str(k): v for k, v in row.to_dict().items()}
        feat = extract_online_features(
            rec, ts_sec, int(ts_val.hour), tracker, app_cfg.scoring, nh, hr
        )
        res = score_transaction_features(feat, app_cfg.scoring, amount=float(row["amount"]))
        assert res.risk_score == float(exp_scores[i])
        assert res.fraud_suspected == bool(exp_flags[i])
        assert res.reasons_str == str(exp_reasons[i])


@pytest.mark.parametrize("category", ["travel", "restaurants", "crypto_exchange"])
@pytest.mark.parametrize("country", ["ZZ", "XX", "BR"])
def test_unseen_categories_and_countries_do_not_crash(
    app_cfg: AppConfig, category: str, country: str
) -> None:
    """Unseen merchant categories and country codes fall back safely without errors."""
    df = _make_sorted_df(n=4, seed=3)
    df["merchant_category"] = category
    df["country"] = country
    df.loc[2, "amount"] = 600.0  # extreme tail, but category is unseen -> no S7

    scored = score_feature_dataframe(add_point_and_causal_features(df, app_cfg), app_cfg.scoring)
    assert not bool(scored["is_high_risk_category"].any())
    assert int(scored["flag_S7_HIGH_RISK_CATEGORY_MODIFIER"].sum()) == 0
    assert float(scored["risk_score"].tolist()[2]) == 25.0
    assert bool(scored.loc[2, "fraud_suspected"]) is False


def test_overlap_and_sensitivity_helpers(app_cfg: AppConfig) -> None:
    """Overlap and sensitivity helpers return consistent counts and monotone curves."""
    df = _make_sorted_df(n=20, seed=5)
    df.loc[2, "amount"] = 0.99
    df.loc[8, "amount"] = 999.99
    df.loc[8, "merchant_category"] = "digital_goods"

    scored = score_feature_dataframe(add_point_and_causal_features(df, app_cfg), app_cfg.scoring)
    overlap = compute_overlap_statistics(scored)
    for name in SIGNAL_NAMES:
        assert (
            overlap["pairwise_cooccurrence"][name][name]
            == (overlap["per_pattern"][name]["triggered_count"])
        )

    sens = compute_sensitivity_analysis(scored, [0.0, 30.0, 60.0, 100.0])
    counts = sens["flagged_count"].tolist()
    assert counts[0] == 20
    assert counts == sorted(counts, reverse=True)
