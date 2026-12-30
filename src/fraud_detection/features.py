"""Offline and online-aligned feature engineering for fraud detection.

Features are separated into three explicit tiers:
1. **Point (transactional) features**: Computed from a single transaction only.
   Identical in offline batch and online streaming execution.
2. **Causal (historical) features**: Computed strictly from *prior* events of
   the same user/device within bounded event-time windows using
   ``CausalHistoryTracker``. Calling ``observe_and_extract`` queries past state
   before inserting the current event, guaranteeing zero lookahead.
3. **Offline-only statistical/graph features**: Prefixed with ``offline_`` and
   computed over the full dataset for audit and diagnostics only. They are
   intentionally excluded from the scoring function to preserve offline/online
   parity.

Fields shown in EDA and Step 02 to be synthetic artifacts or zero-variance
(``local_hour``, ``currency``, ``ip_address``, timestamp microseconds, and raw
row / ``transaction_id`` order) are excluded from risk features.
"""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from collections.abc import Iterable, Mapping
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from fraud_detection.config import AppConfig, ScoringConfig

EPOCH_UTC = pd.Timestamp("1970-01-01", tz="UTC")
MAD_TO_SIGMA = 0.6744897501960817

POINT_FEATURE_COLUMNS: tuple[str, ...] = (
    "amount_cents",
    "log1p_amount",
    "is_point_spike_low",
    "is_point_spike_high",
    "is_micro_amount",
    "is_extreme_tail",
    "is_high_risk_category",
    "exp_neg_log_survival",
    "utc_hour",
    "is_night_utc",
)

CAUSAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "user_prior_tx_count_1h",
    "user_prior_tx_count_24h",
    "user_prior_tx_count_7d",
    "user_gap_seconds",
    "user_country_switched",
    "user_prior_same_amount_count_24h",
    "user_prior_same_amount_count_7d",
    "user_prior_micro_count_24h",
    "user_prior_micro_spike_count_7d",
    "device_prior_tx_count_1h",
    "device_prior_tx_count_7d",
    "device_gap_seconds",
    "device_country_switched",
    "device_prior_micro_count_24h",
    "is_out_of_order_event",
)

OFFLINE_FEATURE_COLUMNS: tuple[str, ...] = (
    "offline_cat_amount_pct_rank",
    "offline_cat_robust_z_raw",
    "offline_user_total_tx_count",
    "offline_device_total_tx_count",
    "offline_ud_component_size",
    "offline_user_has_low_and_high_spike",
)


def amount_to_cents(amount: float) -> int:
    """Convert a monetary amount to exact integer cents to avoid float drift."""
    return round(float(amount) * 100.0)


def compute_point_features(
    amount: float,
    merchant_category: str,
    utc_hour: int,
    scoring_cfg: ScoringConfig,
    night_hours: frozenset[int],
    high_risk_categories: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Compute strictly single-transaction (stateless) features."""
    amt = float(amount)
    cat = str(merchant_category)
    hr_cats = (
        high_risk_categories
        if high_risk_categories is not None
        else frozenset(scoring_cfg.high_risk_categories)
    )
    tol = scoring_cfg.spike_tolerance
    return {
        "amount_cents": amount_to_cents(amt),
        "log1p_amount": math.log1p(max(amt, 0.0)),
        "is_point_spike_low": abs(amt - scoring_cfg.point_spike_low) <= tol,
        "is_point_spike_high": abs(amt - scoring_cfg.point_spike_high) <= tol,
        "is_micro_amount": amt < scoring_cfg.micro_amount_max,
        "is_extreme_tail": amt >= scoring_cfg.extreme_tail_amount,
        "is_high_risk_category": cat in hr_cats,
        "exp_neg_log_survival": amt / scoring_cfg.robust_exp_scale,
        "utc_hour": int(utc_hour),
        "is_night_utc": int(utc_hour) in night_hours,
    }


def _prune_deque(queue: deque[float], cutoff: float) -> None:
    """Drop timestamps strictly older than ``cutoff`` from the left."""
    while queue and queue[0] < cutoff:
        queue.popleft()


def _count_since(queue: deque[float], cutoff: float) -> int:
    """Count timestamps in a chronologically ordered deque that are >= ``cutoff``."""
    count = 0
    for ts in reversed(queue):
        if ts >= cutoff:
            count += 1
        else:
            break
    return count


def _count_in_window(queue: deque[float], cutoff: float, upper: float) -> int:
    """Count timestamps in a deque satisfying ``cutoff <= ts <= upper``."""
    count = 0
    for ts in reversed(queue):
        if ts < cutoff:
            break
        if ts <= upper:
            count += 1
    return count


class _UserState:
    """Compact bounded-window state retained for a single ``user_id``."""

    __slots__ = (
        "amount_times",
        "last_country",
        "last_ts",
        "micro_spike_times",
        "micro_times",
        "tx_times",
    )

    def __init__(self, ts_sec: float, country: str, max_events: int) -> None:
        self.last_ts: float = ts_sec
        self.last_country: str = country
        self.tx_times: deque[float] = deque(maxlen=max_events)
        self.micro_times: deque[float] = deque(maxlen=max_events)
        self.micro_spike_times: deque[float] = deque(maxlen=max_events)
        self.amount_times: dict[int, deque[float]] = {}

    def prune(self, long_cutoff: float, repeat_cutoff: float) -> None:
        """Evict expired timestamps from all per-user queues."""
        _prune_deque(self.tx_times, long_cutoff)
        _prune_deque(self.micro_times, long_cutoff)
        _prune_deque(self.micro_spike_times, long_cutoff)
        if self.amount_times:
            stale_keys: list[int] = []
            for cents, q in self.amount_times.items():
                _prune_deque(q, repeat_cutoff)
                if not q:
                    stale_keys.append(cents)
            for key in stale_keys:
                del self.amount_times[key]


class _DeviceState:
    """Compact bounded-window state retained for a single ``device_id``."""

    __slots__ = ("last_country", "last_ts", "micro_times", "tx_times")

    def __init__(self, ts_sec: float, country: str, max_events: int) -> None:
        self.last_ts: float = ts_sec
        self.last_country: str = country
        self.tx_times: deque[float] = deque(maxlen=max_events)
        self.micro_times: deque[float] = deque(maxlen=max_events)

    def prune(self, long_cutoff: float) -> None:
        """Evict expired timestamps from all per-device queues."""
        _prune_deque(self.tx_times, long_cutoff)
        _prune_deque(self.micro_times, long_cutoff)


class CausalHistoryTracker:
    """Leakage-free, bounded-memory event-time history tracker.

    Shared by offline batch processing (after sorting by UTC timestamp) and
    online streaming so both pipelines emit identical causal features.
    """

    def __init__(
        self,
        medium_seconds: float,
        day_seconds: float,
        long_seconds: float,
        repeat_amount_window_seconds: float,
        card_test_window_seconds: float,
        max_entities: int | None = None,
        max_events_per_entity: int = 200,
    ) -> None:
        self.medium_seconds = float(medium_seconds)
        self.day_seconds = float(day_seconds)
        self.long_seconds = float(long_seconds)
        self.repeat_amount_window_seconds = float(repeat_amount_window_seconds)
        self.card_test_window_seconds = float(card_test_window_seconds)
        self.ttl_seconds = max(
            self.long_seconds,
            self.repeat_amount_window_seconds,
            self.card_test_window_seconds,
        )
        self.max_entities = max_entities
        self.max_events_per_entity = int(max_events_per_entity)
        self._users: OrderedDict[str, _UserState] = OrderedDict()
        self._devices: OrderedDict[str, _DeviceState] = OrderedDict()
        self.events_seen: int = 0
        self.out_of_order_events: int = 0

    @classmethod
    def from_config(
        cls,
        cfg: AppConfig,
        *,
        bounded: bool = False,
    ) -> CausalHistoryTracker:
        """Construct a tracker from ``AppConfig``."""
        return cls(
            medium_seconds=cfg.time_windows.medium_seconds,
            day_seconds=cfg.time_windows.day_seconds,
            long_seconds=cfg.time_windows.long_seconds,
            repeat_amount_window_seconds=cfg.scoring.repeat_user_amount_window_seconds,
            card_test_window_seconds=cfg.scoring.card_test_window_seconds,
            max_entities=cfg.streaming.max_entities_per_index if bounded else None,
            max_events_per_entity=cfg.streaming.max_events_per_entity_window,
        )

    @property
    def num_tracked_users(self) -> int:
        """Return number of users currently held in state."""
        return len(self._users)

    @property
    def num_tracked_devices(self) -> int:
        """Return number of devices currently held in state."""
        return len(self._devices)

    def _evict_if_full(self, store: OrderedDict[str, Any]) -> None:
        if self.max_entities is not None:
            while len(store) > self.max_entities:
                store.popitem(last=False)

    def prune_expired(self, watermark_ts: float) -> int:
        """Remove entities whose latest event is older than ``watermark_ts - ttl``."""
        cutoff = watermark_ts - self.ttl_seconds
        removed = 0
        for store in (self._users, self._devices):
            stale = [key for key, state in store.items() if state.last_ts < cutoff]
            for key in stale:
                del store[key]
                removed += 1
        return removed

    def observe_and_extract(
        self,
        user_id: str,
        device_id: str,
        amount_cents: int,
        country: str,
        ts_sec: float,
        *,
        is_micro_amount: bool,
        is_point_spike_low: bool,
    ) -> dict[str, Any]:
        """Extract strictly causal features for one event, then update state."""
        self.events_seen += 1
        c_1h = ts_sec - self.medium_seconds
        c_24h = ts_sec - self.day_seconds
        c_7d = ts_sec - self.long_seconds
        c_rep = ts_sec - self.repeat_amount_window_seconds
        c_ct = ts_sec - self.card_test_window_seconds

        is_ooo = False

        # --- Query prior user state ---
        u_state = self._users.get(user_id)
        if u_state is not None:
            self._users.move_to_end(user_id)
            if ts_sec < u_state.last_ts:
                is_ooo = True
                u_gap: float | None = None
                u_sw = False
                u_1h = _count_in_window(u_state.tx_times, c_1h, ts_sec)
                u_24h = _count_in_window(u_state.tx_times, c_24h, ts_sec)
                u_7d = _count_in_window(u_state.tx_times, c_7d, ts_sec)
                u_micro_24h = _count_in_window(u_state.micro_times, c_ct, ts_sec)
                u_spike_7d = _count_in_window(u_state.micro_spike_times, c_7d, ts_sec)
                amt_q = u_state.amount_times.get(amount_cents)
                u_rep_24h = _count_in_window(amt_q, c_24h, ts_sec) if amt_q else 0
                u_rep_7d = _count_in_window(amt_q, c_rep, ts_sec) if amt_q else 0
            else:
                u_state.prune(c_7d, c_rep)
                u_gap = ts_sec - u_state.last_ts
                u_sw = country != u_state.last_country
                u_1h = _count_since(u_state.tx_times, c_1h)
                u_24h = _count_since(u_state.tx_times, c_24h)
                u_7d = len(u_state.tx_times)
                u_micro_24h = _count_since(u_state.micro_times, c_ct)
                u_spike_7d = len(u_state.micro_spike_times)
                amt_q = u_state.amount_times.get(amount_cents)
                u_rep_24h = _count_since(amt_q, c_24h) if amt_q else 0
                u_rep_7d = len(amt_q) if amt_q else 0
        else:
            u_gap = None
            u_sw = False
            u_1h = u_24h = u_7d = 0
            u_rep_24h = u_rep_7d = 0
            u_micro_24h = u_spike_7d = 0

        # --- Query prior device state ---
        d_state = self._devices.get(device_id)
        if d_state is not None:
            self._devices.move_to_end(device_id)
            if ts_sec < d_state.last_ts:
                is_ooo = True
                d_gap: float | None = None
                d_sw = False
                d_1h = _count_in_window(d_state.tx_times, c_1h, ts_sec)
                d_7d = _count_in_window(d_state.tx_times, c_7d, ts_sec)
                d_micro_24h = _count_in_window(d_state.micro_times, c_ct, ts_sec)
            else:
                d_state.prune(c_7d)
                d_gap = ts_sec - d_state.last_ts
                d_sw = country != d_state.last_country
                d_1h = _count_since(d_state.tx_times, c_1h)
                d_7d = len(d_state.tx_times)
                d_micro_24h = _count_since(d_state.micro_times, c_ct)
        else:
            d_gap = None
            d_sw = False
            d_1h = d_7d = d_micro_24h = 0

        if is_ooo:
            self.out_of_order_events += 1

        # --- Update state AFTER feature extraction ---
        if u_state is None:
            u_state = _UserState(ts_sec, country, self.max_events_per_entity)
            self._users[user_id] = u_state
            self._evict_if_full(self._users)
        elif ts_sec >= u_state.last_ts:
            u_state.last_ts = ts_sec
            u_state.last_country = country

        if not u_state.tx_times or ts_sec >= u_state.tx_times[-1]:
            u_state.tx_times.append(ts_sec)
        if is_micro_amount and (not u_state.micro_times or ts_sec >= u_state.micro_times[-1]):
            u_state.micro_times.append(ts_sec)
        if is_point_spike_low and (
            not u_state.micro_spike_times or ts_sec >= u_state.micro_spike_times[-1]
        ):
            u_state.micro_spike_times.append(ts_sec)
        q_amt = u_state.amount_times.get(amount_cents)
        if q_amt is None:
            q_amt = deque(maxlen=self.max_events_per_entity)
            u_state.amount_times[amount_cents] = q_amt
        if not q_amt or ts_sec >= q_amt[-1]:
            q_amt.append(ts_sec)

        if d_state is None:
            d_state = _DeviceState(ts_sec, country, self.max_events_per_entity)
            self._devices[device_id] = d_state
            self._evict_if_full(self._devices)
        elif ts_sec >= d_state.last_ts:
            d_state.last_ts = ts_sec
            d_state.last_country = country

        if not d_state.tx_times or ts_sec >= d_state.tx_times[-1]:
            d_state.tx_times.append(ts_sec)
        if is_micro_amount and (not d_state.micro_times or ts_sec >= d_state.micro_times[-1]):
            d_state.micro_times.append(ts_sec)

        return {
            "user_prior_tx_count_1h": u_1h,
            "user_prior_tx_count_24h": u_24h,
            "user_prior_tx_count_7d": u_7d,
            "user_gap_seconds": u_gap,
            "user_country_switched": u_sw,
            "user_prior_same_amount_count_24h": u_rep_24h,
            "user_prior_same_amount_count_7d": u_rep_7d,
            "user_prior_micro_count_24h": u_micro_24h,
            "user_prior_micro_spike_count_7d": u_spike_7d,
            "device_prior_tx_count_1h": d_1h,
            "device_prior_tx_count_7d": d_7d,
            "device_gap_seconds": d_gap,
            "device_country_switched": d_sw,
            "device_prior_micro_count_24h": d_micro_24h,
            "is_out_of_order_event": is_ooo,
        }


def extract_online_features(
    record: Mapping[str, Any],
    ts_sec: float,
    utc_hour: int,
    tracker: CausalHistoryTracker,
    scoring_cfg: ScoringConfig,
    night_hours: frozenset[int],
    high_risk_categories: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Compute combined point + causal features for a single incoming event."""
    point = compute_point_features(
        amount=float(record["amount"]),
        merchant_category=str(record["merchant_category"]),
        utc_hour=utc_hour,
        scoring_cfg=scoring_cfg,
        night_hours=night_hours,
        high_risk_categories=high_risk_categories,
    )
    causal = tracker.observe_and_extract(
        user_id=str(record["user_id"]),
        device_id=str(record["device_id"]),
        amount_cents=int(point["amount_cents"]),
        country=str(record["country"]),
        ts_sec=ts_sec,
        is_micro_amount=bool(point["is_micro_amount"]),
        is_point_spike_low=bool(point["is_point_spike_low"]),
    )
    point.update(causal)
    return point


def add_point_and_causal_features(
    sorted_df: pd.DataFrame,
    cfg: AppConfig,
) -> pd.DataFrame:
    """Attach point and strictly causal historical features to a UTC-sorted DataFrame.

    Raises:
        ValueError: If ``sorted_df["timestamp"]`` is not monotonically non-decreasing.
    """
    if not bool(sorted_df["timestamp"].is_monotonic_increasing):
        raise ValueError(
            "Input DataFrame must be sorted by UTC timestamp before causal extraction."
        )

    tracker = CausalHistoryTracker.from_config(cfg, bounded=False)
    night_hours = frozenset(cfg.eda.night_hours)
    hr_cats = frozenset(cfg.scoring.high_risk_categories)
    ts_secs = (sorted_df["timestamp"] - EPOCH_UTC).dt.total_seconds().to_numpy(dtype=float)
    utc_hours = sorted_df["timestamp"].dt.hour.to_numpy(dtype=int)

    feature_rows: list[dict[str, Any]] = []
    cols_iter: Iterable[tuple[Any, Any, Any, Any, Any]] = zip(
        sorted_df["user_id"].tolist(),
        sorted_df["device_id"].tolist(),
        sorted_df["amount"].tolist(),
        sorted_df["merchant_category"].tolist(),
        sorted_df["country"].tolist(),
        strict=True,
    )
    for (uid, did, amt, cat, ctry), ts_sec, hour in zip(
        cols_iter, ts_secs.tolist(), utc_hours.tolist(), strict=True
    ):
        point = compute_point_features(
            amount=float(amt),
            merchant_category=str(cat),
            utc_hour=int(hour),
            scoring_cfg=cfg.scoring,
            night_hours=night_hours,
            high_risk_categories=hr_cats,
        )
        causal = tracker.observe_and_extract(
            user_id=str(uid),
            device_id=str(did),
            amount_cents=int(point["amount_cents"]),
            country=str(ctry),
            ts_sec=float(ts_sec),
            is_micro_amount=bool(point["is_micro_amount"]),
            is_point_spike_low=bool(point["is_point_spike_low"]),
        )
        point.update(causal)
        feature_rows.append(point)

    feat_df = pd.DataFrame(feature_rows, index=sorted_df.index)
    return pd.concat([sorted_df, feat_df], axis=1)


def add_offline_only_features(df: pd.DataFrame, cfg: AppConfig) -> pd.DataFrame:
    """Attach full-batch statistical and graph diagnostics (prefixed ``offline_``).

    These columns are NOT consumed by ``scoring.py`` and exist strictly for
    offline auditing, report diagnostics, and case-study enrichment.
    """
    out = df.copy()
    out["offline_cat_amount_pct_rank"] = out.groupby("merchant_category")["amount"].rank(
        pct=True, method="average"
    )

    robust_z = np.full(out.shape[0], np.nan, dtype=float)
    for _, grp in out.groupby("merchant_category", sort=False):
        vals = grp["amount"].to_numpy(dtype=float)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if mad > 0.0:
            pos = out.index.get_indexer(grp.index)
            robust_z[pos] = MAD_TO_SIGMA * (vals - med) / mad
    out["offline_cat_robust_z_raw"] = robust_z

    out["offline_user_total_tx_count"] = out["user_id"].map(out["user_id"].value_counts())
    out["offline_device_total_tx_count"] = out["device_id"].map(out["device_id"].value_counts())

    graph = nx.Graph()
    for uid, did in zip(out["user_id"].tolist(), out["device_id"].tolist(), strict=True):
        graph.add_edge(f"U:{uid}", f"D:{did}")
    comp_size_map = {node: len(comp) for comp in nx.connected_components(graph) for node in comp}
    out["offline_ud_component_size"] = out["user_id"].map(lambda u: comp_size_map.get(f"U:{u}", 1))

    tol = cfg.scoring.spike_tolerance
    low_users = set(
        out.loc[(out["amount"] - cfg.scoring.point_spike_low).abs() <= tol, "user_id"].astype(str)
    )
    high_users = set(
        out.loc[(out["amount"] - cfg.scoring.point_spike_high).abs() <= tol, "user_id"].astype(str)
    )
    both_users = low_users.intersection(high_users)
    out["offline_user_has_low_and_high_spike"] = out["user_id"].astype(str).isin(both_users)
    return out
