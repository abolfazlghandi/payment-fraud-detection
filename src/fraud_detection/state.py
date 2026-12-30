"""Bounded-memory, strictly causal state management for online streaming.

This module uses exclusively the Python standard library (no pandas/numpy) so
per-event processing stays in the low-microsecond range. It tracks sliding
event-time windows with ``collections.deque`` and bounds total memory using
both periodic event-time TTL eviction and per-index LRU capacity limits via
``collections.OrderedDict``.
"""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from typing import Any


class OnlineWelfordStats:
    """Numerically stable single-pass streaming mean and variance tracker."""

    __slots__ = ("_m2", "count", "max_val", "mean", "min_val")

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self._m2: float = 0.0
        self.min_val: float | None = None
        self.max_val: float | None = None

    @property
    def variance(self) -> float:
        """Return sample variance (ddof=1), or 0.0 when fewer than 2 samples."""
        if self.count < 2:
            return 0.0
        return self._m2 / float(self.count - 1)

    @property
    def std(self) -> float:
        """Return sample standard deviation (ddof=1)."""
        return math.sqrt(self.variance)

    def z_score(self, value: float, min_samples: int = 100) -> float | None:
        """Return standardized score using *current* (pre-update) statistics."""
        if self.count < min_samples:
            return None
        sd = self.std
        if sd <= 0.0:
            return None
        return (value - self.mean) / sd

    def update(self, value: float) -> None:
        """Incorporate a new finite observation into the running statistics."""
        self.count += 1
        delta = value - self.mean
        self.mean += delta / float(self.count)
        delta2 = value - self.mean
        self._m2 += delta * delta2
        if self.min_val is None or value < self.min_val:
            self.min_val = value
        if self.max_val is None or value > self.max_val:
            self.max_val = value

    def to_dict(self) -> dict[str, Any]:
        """Serialize running statistics into a JSON-safe dictionary."""
        return {
            "count": self.count,
            "mean": round(self.mean, 6) if self.count > 0 else None,
            "std": round(self.std, 6) if self.count >= 2 else None,
            "min": self.min_val,
            "max": self.max_val,
        }


def _prune_deque(queue: deque[float], cutoff: float) -> None:
    """Drop timestamps strictly older than ``cutoff`` from the left."""
    while queue and queue[0] < cutoff:
        queue.popleft()


def _count_since(queue: deque[float], cutoff: float) -> int:
    """Count timestamps in an ordered deque satisfying ``ts >= cutoff``."""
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


def _count_prior_and_distinct_users(
    user_last_seen: OrderedDict[str, float],
    current_user: str,
    cutoff: float,
    upper: float | None,
) -> tuple[int, int]:
    """Return ``(prior_distinct_users, distinct_users_including_current)``."""
    if upper is None:
        prior = len(user_last_seen)
        return prior, prior if current_user in user_last_seen else prior + 1
    prior = sum(1 for seen_ts in user_last_seen.values() if cutoff <= seen_ts <= upper)
    self_seen = user_last_seen.get(current_user)
    self_in_win = self_seen is not None and cutoff <= self_seen <= upper
    return prior, prior if self_in_win else prior + 1


class UserState:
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
        self.amount_times: OrderedDict[int, deque[float]] = OrderedDict()

    def prune(self, long_cutoff: float, repeat_cutoff: float) -> None:
        """Evict expired timestamps from all per-user queues."""
        _prune_deque(self.tx_times, long_cutoff)
        _prune_deque(self.micro_times, long_cutoff)
        _prune_deque(self.micro_spike_times, long_cutoff)
        if self.amount_times:
            stale_keys: list[int] = []
            for cents, queue in self.amount_times.items():
                _prune_deque(queue, repeat_cutoff)
                if not queue:
                    stale_keys.append(cents)
            for key in stale_keys:
                del self.amount_times[key]


class DeviceState:
    """Compact bounded-window state retained for a single ``device_id``."""

    __slots__ = ("last_country", "last_ts", "micro_times", "tx_times", "user_last_seen")

    def __init__(self, ts_sec: float, country: str, max_events: int) -> None:
        self.last_ts: float = ts_sec
        self.last_country: str = country
        self.tx_times: deque[float] = deque(maxlen=max_events)
        self.micro_times: deque[float] = deque(maxlen=max_events)
        self.user_last_seen: OrderedDict[str, float] = OrderedDict()

    def prune(self, long_cutoff: float, day_cutoff: float) -> None:
        """Evict expired timestamps and stale user links from per-device queues."""
        _prune_deque(self.tx_times, long_cutoff)
        _prune_deque(self.micro_times, long_cutoff)
        if self.user_last_seen:
            stale = [uid for uid, seen_ts in self.user_last_seen.items() if seen_ts < day_cutoff]
            for uid in stale:
                del self.user_last_seen[uid]


class IpState:
    """Compact bounded-window state retained for a single ``ip_address``."""

    __slots__ = ("last_ts", "tx_times", "user_last_seen")

    def __init__(self, ts_sec: float, max_events: int) -> None:
        self.last_ts: float = ts_sec
        self.tx_times: deque[float] = deque(maxlen=max_events)
        self.user_last_seen: OrderedDict[str, float] = OrderedDict()

    def prune(self, day_cutoff: float) -> None:
        """Evict expired timestamps and stale user links for this IP."""
        _prune_deque(self.tx_times, day_cutoff)
        if self.user_last_seen:
            stale = [uid for uid, seen_ts in self.user_last_seen.items() if seen_ts < day_cutoff]
            for uid in stale:
                del self.user_last_seen[uid]


class StreamingStateStore:
    """Bounded-memory, strictly causal state store for users, devices, and IPs.

    Guarantees zero lookahead by querying historical counts before inserting
    the current transaction into state. Emits the exact same causal feature
    keys as ``CausalHistoryTracker`` (offline), plus optional IP-level and
    Welford online-normalization diagnostics.
    """

    def __init__(
        self,
        *,
        medium_seconds: float,
        day_seconds: float,
        long_seconds: float,
        repeat_amount_window_seconds: float,
        card_test_window_seconds: float,
        ttl_seconds: float,
        cleanup_interval_events: int = 10_000,
        max_entities_per_index: int = 500_000,
        max_events_per_entity: int = 200,
        out_of_order_tolerance_seconds: float = 300.0,
        track_ips: bool = True,
        normalization_mode: str = "baseline",
        welford_min_samples: int = 100,
        baseline_scale: float = 96.10,
    ) -> None:
        self.medium_seconds = float(medium_seconds)
        self.day_seconds = float(day_seconds)
        self.long_seconds = float(long_seconds)
        self.repeat_amount_window_seconds = float(repeat_amount_window_seconds)
        self.card_test_window_seconds = float(card_test_window_seconds)
        self.ttl_seconds = float(ttl_seconds)
        self.cleanup_interval_events = max(1, int(cleanup_interval_events))
        self.max_entities_per_index = max(1, int(max_entities_per_index))
        self.max_events_per_entity = max(1, int(max_events_per_entity))
        self.out_of_order_tolerance_seconds = float(out_of_order_tolerance_seconds)
        self.track_ips = bool(track_ips)
        self.normalization_mode = normalization_mode
        self.welford_min_samples = max(2, int(welford_min_samples))
        self.baseline_scale = float(baseline_scale)

        self._users: OrderedDict[str, UserState] = OrderedDict()
        self._devices: OrderedDict[str, DeviceState] = OrderedDict()
        self._ips: OrderedDict[str, IpState] = OrderedDict()

        self.global_amount_stats = OnlineWelfordStats()
        self.category_amount_stats: OrderedDict[str, OnlineWelfordStats] = OrderedDict()
        self._max_categories = 1_000

        self.events_seen: int = 0
        self.out_of_order_events: int = 0
        self.late_events: int = 0
        self.watermark_ts: float | None = None
        self.cleanup_runs: int = 0

        self.peak_users: int = 0
        self.peak_devices: int = 0
        self.peak_ips: int = 0

        self.users_evicted_lru: int = 0
        self.devices_evicted_lru: int = 0
        self.ips_evicted_lru: int = 0
        self.users_evicted_ttl: int = 0
        self.devices_evicted_ttl: int = 0
        self.ips_evicted_ttl: int = 0

    def _evict_lru(self, store: OrderedDict[str, Any]) -> int:
        evicted = 0
        limit = self.max_entities_per_index
        while len(store) > limit:
            store.popitem(last=False)
            evicted += 1
        return evicted

    def _prune_store_ttl(self, store: OrderedDict[str, Any], cutoff: float) -> int:
        if not store:
            return 0
        removed = 0
        if self.out_of_order_events == 0:
            # OrderedDict matches chronological order when no OOO events occurred.
            while store:
                oldest_key, oldest_state = next(iter(store.items()))
                if oldest_state.last_ts < cutoff:
                    del store[oldest_key]
                    removed += 1
                else:
                    break
            return removed

        stale = [key for key, state in store.items() if state.last_ts < cutoff]
        for key in stale:
            del store[key]
            removed += 1
        return removed

    def prune_expired(self, watermark_ts: float | None = None) -> int:
        """Evict all entities whose latest event is older than ``watermark - ttl``."""
        wm = self.watermark_ts if watermark_ts is None else watermark_ts
        if wm is None:
            return 0
        self.cleanup_runs += 1
        cutoff = wm - self.ttl_seconds
        u_rem = self._prune_store_ttl(self._users, cutoff)
        d_rem = self._prune_store_ttl(self._devices, cutoff)
        i_rem = self._prune_store_ttl(self._ips, cutoff) if self.track_ips else 0
        self.users_evicted_ttl += u_rem
        self.devices_evicted_ttl += d_rem
        self.ips_evicted_ttl += i_rem
        return u_rem + d_rem + i_rem

    def observe_and_extract(
        self,
        *,
        user_id: str,
        device_id: str,
        ip_address: str,
        merchant_category: str,
        amount: float,
        amount_cents: int,
        country: str,
        ts_sec: float,
        is_micro_amount: bool,
        is_point_spike_low: bool,
    ) -> dict[str, Any]:
        """Extract strictly causal features for one event, then update state."""
        self.events_seen += 1
        if self.watermark_ts is None or ts_sec > self.watermark_ts:
            self.watermark_ts = ts_sec
        elif ts_sec < self.watermark_ts - self.out_of_order_tolerance_seconds:
            self.late_events += 1

        c_1h = ts_sec - self.medium_seconds
        c_24h = ts_sec - self.day_seconds
        c_7d = ts_sec - self.long_seconds
        c_rep = ts_sec - self.repeat_amount_window_seconds
        c_ct = ts_sec - self.card_test_window_seconds
        max_ev = self.max_events_per_entity

        is_ooo = False

        # --- 1. Query prior user state ---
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

        # --- 2. Query prior device state ---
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
                d_prior_users_24h, d_distinct_users_24h = _count_prior_and_distinct_users(
                    d_state.user_last_seen, user_id, c_24h, ts_sec
                )
            else:
                d_state.prune(c_7d, c_24h)
                d_gap = ts_sec - d_state.last_ts
                d_sw = country != d_state.last_country
                d_1h = _count_since(d_state.tx_times, c_1h)
                d_7d = len(d_state.tx_times)
                d_micro_24h = _count_since(d_state.micro_times, c_ct)
                d_prior_users_24h, d_distinct_users_24h = _count_prior_and_distinct_users(
                    d_state.user_last_seen, user_id, c_24h, None
                )
        else:
            d_gap = None
            d_sw = False
            d_1h = d_7d = d_micro_24h = 0
            d_prior_users_24h = 0
            d_distinct_users_24h = 1

        # --- 3. Query prior IP state (optional, bounded) ---
        ip_1h = ip_24h = ip_users_24h = 0
        ip_distinct_users_24h = 1 if (self.track_ips and ip_address) else 0
        ip_state: IpState | None = None
        if self.track_ips and ip_address:
            ip_state = self._ips.get(ip_address)
            if ip_state is not None:
                self._ips.move_to_end(ip_address)
                if ts_sec < ip_state.last_ts:
                    is_ooo = True
                    ip_1h = _count_in_window(ip_state.tx_times, c_1h, ts_sec)
                    ip_24h = _count_in_window(ip_state.tx_times, c_24h, ts_sec)
                    ip_users_24h, ip_distinct_users_24h = _count_prior_and_distinct_users(
                        ip_state.user_last_seen, user_id, c_24h, ts_sec
                    )
                else:
                    ip_state.prune(c_24h)
                    ip_1h = _count_since(ip_state.tx_times, c_1h)
                    ip_24h = len(ip_state.tx_times)
                    ip_users_24h, ip_distinct_users_24h = _count_prior_and_distinct_users(
                        ip_state.user_last_seen, user_id, c_24h, None
                    )

        # --- 4. Online normalization (strictly causal pre-update z-score) ---
        online_z: float | None = None
        if self.normalization_mode == "online_welford":
            cat_stats = self.category_amount_stats.get(merchant_category)
            if cat_stats is not None:
                self.category_amount_stats.move_to_end(merchant_category)
                online_z = cat_stats.z_score(amount, self.welford_min_samples)
            if online_z is None:
                # Safe fallback to global online stats for unseen/sparse categories.
                online_z = self.global_amount_stats.z_score(amount, self.welford_min_samples)

            self.global_amount_stats.update(amount)
            if cat_stats is None:
                cat_stats = OnlineWelfordStats()
                self.category_amount_stats[merchant_category] = cat_stats
                if len(self.category_amount_stats) > self._max_categories:
                    self.category_amount_stats.popitem(last=False)
            cat_stats.update(amount)

        if is_ooo:
            self.out_of_order_events += 1

        # --- 5. Update user state AFTER extraction ---
        if u_state is None:
            u_state = UserState(ts_sec, country, max_ev)
            self._users[user_id] = u_state
            self.users_evicted_lru += self._evict_lru(self._users)
            if len(self._users) > self.peak_users:
                self.peak_users = len(self._users)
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
            q_amt = deque(maxlen=max_ev)
            u_state.amount_times[amount_cents] = q_amt
            if len(u_state.amount_times) > max_ev:
                u_state.amount_times.popitem(last=False)
        else:
            u_state.amount_times.move_to_end(amount_cents)
        if not q_amt or ts_sec >= q_amt[-1]:
            q_amt.append(ts_sec)

        # --- 6. Update device state AFTER extraction ---
        if d_state is None:
            d_state = DeviceState(ts_sec, country, max_ev)
            self._devices[device_id] = d_state
            self.devices_evicted_lru += self._evict_lru(self._devices)
            if len(self._devices) > self.peak_devices:
                self.peak_devices = len(self._devices)
        elif ts_sec >= d_state.last_ts:
            d_state.last_ts = ts_sec
            d_state.last_country = country

        if not d_state.tx_times or ts_sec >= d_state.tx_times[-1]:
            d_state.tx_times.append(ts_sec)
        if is_micro_amount and (not d_state.micro_times or ts_sec >= d_state.micro_times[-1]):
            d_state.micro_times.append(ts_sec)
        prev_dev_seen = d_state.user_last_seen.get(user_id)
        if prev_dev_seen is None or ts_sec >= prev_dev_seen:
            d_state.user_last_seen[user_id] = ts_sec
            d_state.user_last_seen.move_to_end(user_id)
            if len(d_state.user_last_seen) > max_ev:
                d_state.user_last_seen.popitem(last=False)

        # --- 7. Update IP state AFTER extraction ---
        if self.track_ips and ip_address:
            if ip_state is None:
                ip_state = IpState(ts_sec, max_ev)
                self._ips[ip_address] = ip_state
                self.ips_evicted_lru += self._evict_lru(self._ips)
                if len(self._ips) > self.peak_ips:
                    self.peak_ips = len(self._ips)
            elif ts_sec >= ip_state.last_ts:
                ip_state.last_ts = ts_sec

            if not ip_state.tx_times or ts_sec >= ip_state.tx_times[-1]:
                ip_state.tx_times.append(ts_sec)
            prev_seen = ip_state.user_last_seen.get(user_id)
            if prev_seen is None or ts_sec >= prev_seen:
                ip_state.user_last_seen[user_id] = ts_sec
                ip_state.user_last_seen.move_to_end(user_id)
                if len(ip_state.user_last_seen) > max_ev:
                    ip_state.user_last_seen.popitem(last=False)

        # --- 8. Periodic TTL eviction ---
        if self.events_seen % self.cleanup_interval_events == 0:
            self.prune_expired(self.watermark_ts)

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
            "ip_prior_tx_count_1h": ip_1h,
            "ip_prior_tx_count_24h": ip_24h,
            "device_prior_distinct_users_24h": d_prior_users_24h,
            "device_distinct_users_24h": d_distinct_users_24h,
            "ip_prior_distinct_users_24h": ip_users_24h,
            "ip_distinct_users_24h": ip_distinct_users_24h,
            "online_amount_zscore": online_z,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return bounded-state telemetry counts for metrics reporting."""
        total_ttl = self.users_evicted_ttl + self.devices_evicted_ttl + self.ips_evicted_ttl
        total_lru = self.users_evicted_lru + self.devices_evicted_lru + self.ips_evicted_lru
        return {
            "events_seen": self.events_seen,
            "out_of_order_events": self.out_of_order_events,
            "late_events": self.late_events,
            "watermark_ts_epoch": self.watermark_ts,
            "cleanup_runs": self.cleanup_runs,
            "active_users": len(self._users),
            "active_devices": len(self._devices),
            "active_ips": len(self._ips),
            "peak_users": self.peak_users,
            "peak_devices": self.peak_devices,
            "peak_ips": self.peak_ips,
            "evictions_ttl": {
                "users": self.users_evicted_ttl,
                "devices": self.devices_evicted_ttl,
                "ips": self.ips_evicted_ttl,
                "total": total_ttl,
            },
            "evictions_lru": {
                "users": self.users_evicted_lru,
                "devices": self.devices_evicted_lru,
                "ips": self.ips_evicted_lru,
                "total": total_lru,
            },
            "normalization_mode": self.normalization_mode,
            "baseline_scale": self.baseline_scale,
            "global_welford": (
                self.global_amount_stats.to_dict()
                if self.normalization_mode == "online_welford"
                else None
            ),
            "tracked_welford_categories": len(self.category_amount_stats),
        }
