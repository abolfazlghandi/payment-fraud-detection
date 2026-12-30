"""Tests for bounded-memory sliding windows, TTL/LRU eviction, and Welford stats."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from fraud_detection.state import OnlineWelfordStats, StreamingStateStore


def _make_store(**overrides: Any) -> StreamingStateStore:
    defaults: dict[str, Any] = {
        "medium_seconds": 3600.0,
        "day_seconds": 86400.0,
        "long_seconds": 604800.0,
        "repeat_amount_window_seconds": 604800.0,
        "card_test_window_seconds": 86400.0,
        "ttl_seconds": 604800.0,
        "cleanup_interval_events": 1000,
        "max_entities_per_index": 1000,
        "max_events_per_entity": 50,
        "out_of_order_tolerance_seconds": 300.0,
        "track_ips": True,
        "normalization_mode": "baseline",
        "welford_min_samples": 100,
        "baseline_scale": 96.10,
    }
    defaults.update(overrides)
    return StreamingStateStore(**defaults)


def _observe(
    store: StreamingStateStore,
    *,
    user_id: str = "U1",
    device_id: str = "D1",
    ip_address: str = "10.0.0.1",
    merchant_category: str = "electronics",
    amount: float = 50.0,
    country: str = "US",
    ts_sec: float = 1000.0,
    is_micro: bool | None = None,
    is_spike_low: bool | None = None,
) -> dict[str, Any]:
    return store.observe_and_extract(
        user_id=user_id,
        device_id=device_id,
        ip_address=ip_address,
        merchant_category=merchant_category,
        amount=amount,
        amount_cents=round(amount * 100.0),
        country=country,
        ts_sec=ts_sec,
        is_micro_amount=(amount < 1.0) if is_micro is None else is_micro,
        is_point_spike_low=(abs(amount - 0.99) <= 0.0001) if is_spike_low is None else is_spike_low,
    )


def test_sliding_window_counts_and_country_switch() -> None:
    """Sliding windows count strictly prior events and expire them as time advances."""
    store = _make_store()

    f1 = _observe(store, ts_sec=0.0, country="US", amount=10.0)
    assert f1["user_prior_tx_count_1h"] == 0
    assert f1["user_prior_tx_count_24h"] == 0
    assert f1["user_prior_tx_count_7d"] == 0
    assert f1["user_gap_seconds"] is None
    assert f1["user_country_switched"] is False

    # +30 minutes, same country
    f2 = _observe(store, ts_sec=1800.0, country="US", amount=20.0)
    assert (f2["user_prior_tx_count_1h"], f2["user_prior_tx_count_24h"]) == (1, 1)
    assert f2["user_gap_seconds"] == pytest.approx(1800.0)
    assert f2["user_country_switched"] is False

    # +2 hours from start (t=0 falls outside 1h, stays in 24h), different country
    f3 = _observe(store, ts_sec=7200.0, country="UK", amount=30.0)
    assert f3["user_prior_tx_count_1h"] == 0
    assert f3["user_prior_tx_count_24h"] == 2
    assert f3["user_country_switched"] is True

    # +25 hours from start (only t=7200 is within 24h; all 3 within 7d)
    f4 = _observe(store, ts_sec=90000.0, country="UK", amount=40.0)
    assert f4["user_prior_tx_count_24h"] == 1
    assert f4["user_prior_tx_count_7d"] == 3

    # +8 days after last event -> everything expired
    f5 = _observe(store, ts_sec=90000.0 + 8 * 86400.0, country="CA", amount=50.0)
    assert f5["user_prior_tx_count_7d"] == 0


def test_same_amount_and_micro_spike_windows() -> None:
    """Repeated (user, amount) and micro-amount counters respect 24h and 7d bounds."""
    store = _make_store()

    f1 = _observe(store, ts_sec=0.0, amount=0.99)
    assert f1["user_prior_same_amount_count_7d"] == 0
    assert f1["user_prior_micro_count_24h"] == 0
    assert f1["user_prior_micro_spike_count_7d"] == 0

    # +48 hours: outside 24h, inside 7d
    f2 = _observe(store, ts_sec=2 * 86400.0, amount=0.99)
    assert f2["user_prior_same_amount_count_24h"] == 0
    assert f2["user_prior_same_amount_count_7d"] == 1
    assert f2["user_prior_micro_count_24h"] == 0
    assert f2["user_prior_micro_spike_count_7d"] == 1

    # +10 hours later: inside 24h of f2, inside 7d of both
    f3 = _observe(store, ts_sec=2 * 86400.0 + 36000.0, amount=550.0)
    assert f3["user_prior_micro_count_24h"] == 1
    assert f3["user_prior_same_amount_count_7d"] == 0

    # +9 days after f2: outside 7d
    f4 = _observe(store, ts_sec=11 * 86400.0, amount=0.99)
    assert f4["user_prior_same_amount_count_7d"] == 0


def test_ttl_eviction_removes_only_expired_entities() -> None:
    """Explicit TTL pruning evicts stale entities while keeping fresh ones."""
    store = _make_store(ttl_seconds=100.0, cleanup_interval_events=10_000)

    for i in range(20):
        _observe(
            store,
            user_id=f"OLD_U{i}",
            device_id=f"OLD_D{i}",
            ip_address=f"10.0.0.{i}",
            ts_sec=1000.0 + i,
        )
    for i in range(5):
        _observe(
            store,
            user_id=f"NEW_U{i}",
            device_id=f"NEW_D{i}",
            ip_address=f"10.0.1.{i}",
            ts_sec=2000.0 + i,
        )

    removed = store.prune_expired()
    snap = store.snapshot()
    assert removed == 60
    assert snap["cleanup_runs"] == 1
    assert snap["active_users"] == 5
    assert snap["active_devices"] == 5
    assert snap["active_ips"] == 5
    assert snap["evictions_ttl"] == {"users": 20, "devices": 20, "ips": 20, "total": 60}


def test_periodic_ttl_cleanup_runs_automatically() -> None:
    """TTL cleanup triggers automatically every cleanup_interval_events events."""
    store = _make_store(ttl_seconds=50.0, cleanup_interval_events=5)
    for i in range(4):
        _observe(
            store,
            user_id=f"U{i}",
            device_id=f"D{i}",
            ip_address=f"10.0.0.{i}",
            ts_sec=100.0 + i,
        )
    assert store.snapshot()["cleanup_runs"] == 0

    # 5th event jumps watermark forward by 1000s -> all 4 older entities expire.
    _observe(store, user_id="U_FRESH", device_id="D_FRESH", ip_address="10.0.9.9", ts_sec=1100.0)
    snap = store.snapshot()
    assert snap["cleanup_runs"] == 1
    assert snap["active_users"] == 1
    assert snap["evictions_ttl"]["users"] == 4


def test_lru_eviction_enforces_strict_upper_bound() -> None:
    """Active user/device/IP counts never exceed max_entities_per_index under load."""
    cap = 50
    total_events = 2_000
    store = _make_store(max_entities_per_index=cap, cleanup_interval_events=10_000)

    for i in range(total_events):
        _observe(
            store,
            user_id=f"U{i}",
            device_id=f"D{i}",
            ip_address=f"10.{(i >> 8) & 255}.{i & 255}.1",
            ts_sec=1000.0 + i * 0.01,
        )
        if i % 100 == 0:
            snap_mid = store.snapshot()
            assert snap_mid["active_users"] <= cap
            assert snap_mid["active_devices"] <= cap
            assert snap_mid["active_ips"] <= cap

    snap = store.snapshot()
    assert snap["active_users"] == cap
    assert snap["active_devices"] == cap
    assert snap["active_ips"] == cap
    assert snap["peak_users"] == cap
    assert snap["peak_devices"] == cap
    assert snap["peak_ips"] == cap
    assert snap["evictions_lru"]["users"] == total_events - cap
    assert snap["evictions_lru"]["total"] == 3 * (total_events - cap)


def test_lru_preserves_recently_touched_entity() -> None:
    """LRU eviction drops the least-recently-seen key, not the oldest-inserted key."""
    store = _make_store(max_entities_per_index=3, cleanup_interval_events=10_000)

    _observe(store, user_id="U0", device_id="D0", ip_address="10.0.0.0", ts_sec=10.0)
    _observe(store, user_id="U1", device_id="D1", ip_address="10.0.0.1", ts_sec=11.0)
    _observe(store, user_id="U2", device_id="D2", ip_address="10.0.0.2", ts_sec=12.0)
    # Touch U0 so U1 becomes least recently used.
    _observe(store, user_id="U0", device_id="D0", ip_address="10.0.0.0", ts_sec=13.0)
    # Inserting U3 must evict U1.
    _observe(store, user_id="U3", device_id="D3", ip_address="10.0.0.3", ts_sec=14.0)

    feat_u0 = _observe(store, user_id="U0", device_id="D0", ip_address="10.0.0.0", ts_sec=15.0)
    feat_u1 = _observe(store, user_id="U1", device_id="D1", ip_address="10.0.0.1", ts_sec=16.0)
    assert feat_u0["user_prior_tx_count_1h"] == 2
    assert feat_u1["user_prior_tx_count_1h"] == 0


def test_per_entity_event_and_amount_history_bounded() -> None:
    """Per-user deques and distinct-amount maps stay capped at max_events_per_entity."""
    limit = 10
    store = _make_store(max_events_per_entity=limit)

    for i in range(1, 35):
        _observe(store, user_id="HEAVY", amount=float(i), ts_sec=100.0 + i)

    # Oldest amount (1.00) must have been evicted from the per-user LRU amount map.
    f_old = _observe(store, user_id="HEAVY", amount=1.0, ts_sec=200.0)
    assert f_old["user_prior_tx_count_7d"] == limit
    assert f_old["user_prior_same_amount_count_7d"] == 0

    # Most recent amount (34.00) must still be tracked.
    f_new = _observe(store, user_id="HEAVY", amount=34.0, ts_sec=201.0)
    assert f_new["user_prior_same_amount_count_7d"] == 1


def test_distinct_users_per_device_and_ip_24h() -> None:
    """Distinct-user counts ignore same-user repeats and increment on new users."""
    store = _make_store()

    f1 = _observe(store, user_id="U1", device_id="D1", ip_address="10.0.0.1", ts_sec=100.0)
    assert (f1["device_prior_distinct_users_24h"], f1["device_distinct_users_24h"]) == (0, 1)
    assert (f1["ip_prior_distinct_users_24h"], f1["ip_distinct_users_24h"]) == (0, 1)

    # Same user repeating does not count as sharing.
    f2 = _observe(store, user_id="U1", device_id="D1", ip_address="10.0.0.1", ts_sec=200.0)
    assert (f2["device_prior_distinct_users_24h"], f2["device_distinct_users_24h"]) == (1, 1)
    assert (f2["ip_prior_distinct_users_24h"], f2["ip_distinct_users_24h"]) == (1, 1)

    # Second distinct user sharing device and IP.
    f3 = _observe(store, user_id="U2", device_id="D1", ip_address="10.0.0.1", ts_sec=300.0)
    assert (f3["device_prior_distinct_users_24h"], f3["device_distinct_users_24h"]) == (1, 2)
    assert (f3["ip_prior_distinct_users_24h"], f3["ip_distinct_users_24h"]) == (1, 2)

    # After 25h, previous links expire.
    f4 = _observe(
        store, user_id="U3", device_id="D1", ip_address="10.0.0.1", ts_sec=300.0 + 90000.0
    )
    assert (f4["device_prior_distinct_users_24h"], f4["device_distinct_users_24h"]) == (0, 1)


def test_out_of_order_event_and_ttl_scan_fallback() -> None:
    """Out-of-order events are flagged, avoid negative gaps, and TTL still prunes."""
    store = _make_store(ttl_seconds=100.0, out_of_order_tolerance_seconds=50.0)

    _observe(store, user_id="U1", device_id="D1", ip_address="10.0.0.1", ts_sec=1000.0)
    _observe(
        store, user_id="U1", device_id="D1", ip_address="10.0.0.1", country="UK", ts_sec=1200.0
    )

    f_ooo = _observe(
        store, user_id="U1", device_id="D1", ip_address="10.0.0.1", country="CA", ts_sec=1100.0
    )
    assert f_ooo["is_out_of_order_event"] is True
    assert f_ooo["user_gap_seconds"] is None
    assert f_ooo["user_country_switched"] is False
    # Only ts=1000.0 is <= 1100.0.
    assert f_ooo["user_prior_tx_count_1h"] == 1

    # Advance watermark via another user and confirm fallback scan evicts U1.
    _observe(store, user_id="U2", device_id="D2", ip_address="10.0.0.2", ts_sec=1500.0)
    removed = store.prune_expired()
    snap = store.snapshot()
    assert snap["out_of_order_events"] == 1
    assert snap["late_events"] == 1
    assert removed == 3
    assert snap["active_users"] == 1


def test_track_ips_disabled_keeps_ip_index_empty() -> None:
    """Disabling IP tracking prevents memory allocation in the IP index."""
    store = _make_store(track_ips=False)
    feat = _observe(store, user_id="U1", device_id="D1", ip_address="10.0.0.1", ts_sec=100.0)
    snap = store.snapshot()
    assert feat["ip_prior_tx_count_1h"] == 0
    assert feat["ip_distinct_users_24h"] == 0
    assert snap["active_ips"] == 0
    assert snap["peak_ips"] == 0


def test_online_welford_accuracy_causality_and_category_fallback() -> None:
    """Welford matches sample mean/std and produces pre-update causal z-scores."""
    vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 120.0], dtype=float)
    stats = OnlineWelfordStats()
    assert stats.z_score(50.0, min_samples=2) is None
    stats.update(10.0)
    stats.update(10.0)
    assert stats.z_score(10.0, min_samples=2) is None  # zero variance

    stats2 = OnlineWelfordStats()
    for v in vals:
        stats2.update(float(v))
    assert stats2.mean == pytest.approx(float(np.mean(vals)), rel=1e-9)
    assert stats2.std == pytest.approx(float(np.std(vals, ddof=1)), rel=1e-9)

    store = _make_store(normalization_mode="online_welford", welford_min_samples=10)
    rng = np.random.default_rng(7)
    for i in range(50):
        amt = float(rng.uniform(50.0, 150.0))
        _observe(
            store,
            user_id=f"U{i}",
            device_id=f"D{i}",
            ip_address=f"10.0.0.{i}",
            merchant_category="groceries",
            amount=amt,
            ts_sec=100.0 + i,
        )

    # First-ever observation in an unseen category falls back to global Welford stats.
    feat_unseen = _observe(
        store,
        user_id="U_OUT",
        device_id="D_OUT",
        ip_address="10.0.1.1",
        merchant_category="travel",
        amount=500.0,
        ts_sec=200.0,
    )
    assert feat_unseen["online_amount_zscore"] is not None
    assert feat_unseen["online_amount_zscore"] > 10.0
