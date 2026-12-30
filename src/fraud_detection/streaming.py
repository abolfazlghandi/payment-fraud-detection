"""Low-latency, bounded-memory online fraud detection engine and CLI.

Reads transaction CSV rows line-by-line from ``sys.stdin`` (or ``--input``),
computes strictly causal features using ``StreamingStateStore``, scores each
transaction via the shared ``score_transaction_features`` policy, and emits
exactly one ``transaction_id,fraud_suspected`` line (``True`` or ``False``) to
``sys.stdout`` (or ``--output``) immediately upon arrival.

All logs and EOF performance metrics are written exclusively to ``sys.stderr``
(and optionally to ``--metrics-out``) so ``stdout`` remains pure CSV.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import platform
import random
import sys
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any, TextIO

import psutil

from fraud_detection.config import AppConfig, ScoringConfig, load_config
from fraud_detection.io_utils import ensure_dir, resolve_path, setup_logging
from fraud_detection.scoring import (
    ScoreResult,
    ScoringProfile,
    active_signal_names,
    score_transaction_features,
)
from fraud_detection.state import StreamingStateStore

KNOWN_CATEGORIES: frozenset[str] = frozenset(
    {"groceries", "jewelry", "digital_goods", "electronics"}
)
KNOWN_COUNTRIES: frozenset[str] = frozenset({"US", "UK", "CA", "JP", "AU", "DE"})
KNOWN_CURRENCIES: frozenset[str] = frozenset({"USD"})
ZERO_OFFSET = timedelta(0)
MAX_TRACKED_UNSEEN_KEYS = 100
MAX_MALFORMED_LOGS = 20


def parse_utc_timestamp(raw: str) -> tuple[float, int, bool]:
    """Parse an ISO-8601 timestamp string into ``(epoch_seconds, utc_hour, has_us)``.

    Handles both microsecond (``%Y-%m-%d %H:%M:%S.%f``) and whole-second
    (``%Y-%m-%d %H:%M:%S``) formats, as well as ``Z`` and explicit offsets.
    Naive timestamps are treated as UTC.
    """
    text = raw.strip()
    if not text:
        raise ValueError("Empty timestamp string.")
    has_us = "." in text
    dt = (
        datetime.fromisoformat(f"{text[:-1]}+00:00")
        if text.endswith("Z")
        else datetime.fromisoformat(text)
    )
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    elif dt.utcoffset() != ZERO_OFFSET:
        dt = dt.astimezone(UTC)
    return dt.timestamp(), dt.hour, has_us


def _percentile_sorted(sorted_vals: list[int], q: float) -> float | None:
    """Compute linear-interpolated percentile ``q`` in ``[0, 100]`` on sorted ints."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * float(n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _current_rss_mb(proc: psutil.Process) -> float:
    """Return current process resident set size (RSS) in MiB."""
    return float(proc.memory_info().rss) / (1024.0 * 1024.0)


def _load_baseline_scale(
    cfg: AppConfig, logger: logging.Logger, normalization_mode: str
) -> tuple[float, str | None]:
    """Resolve baseline exponential scale from offline artifact or config fallback."""
    scale = float(cfg.scoring.robust_exp_scale)
    if normalization_mode != "baseline":
        return scale, None
    raw_path = cfg.streaming.baseline_stats_path
    if not raw_path:
        return scale, None
    candidate = resolve_path(raw_path)
    if not candidate.is_file():
        logger.warning(
            "Baseline artifact not found at %s; using config robust_exp_scale=%.4f.",
            candidate,
            scale,
        )
        return scale, None
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        status = str(payload.get("metadata", {}).get("calibration_status", "loaded"))
        logger.info("Verified baseline artifact %s (status=%s).", candidate, status)
        return scale, candidate.as_posix()
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(
            "Could not read baseline artifact %s (%s); using config fallback.", candidate, exc
        )
        return scale, None


def _resolve_header_indices(
    header_row: list[str], required_columns: tuple[str, ...]
) -> dict[str, int]:
    """Map canonical column names to their integer indices in the CSV header."""
    cleaned: list[str] = []
    for idx, cell in enumerate(header_row):
        name = cell.lstrip("\ufeff") if idx == 0 else cell
        cleaned.append(name.strip())
    col_map = {name: idx for idx, name in enumerate(cleaned)}
    missing = [col for col in required_columns if col not in col_map]
    if missing:
        raise ValueError(f"Input CSV header missing required columns: {missing}")
    return col_map


class LatencyReservoir:
    """Bounded-memory reservoir sampler (Algorithm R) for nanosecond latencies."""

    __slots__ = ("_rng", "capacity", "count", "max_ns", "min_ns", "samples", "sum_ns")

    def __init__(self, capacity: int = 100_000, seed: int = 42) -> None:
        self.capacity = max(1, int(capacity))
        self._rng = random.Random(seed)
        self.samples: list[int] = []
        self.count: int = 0
        self.sum_ns: int = 0
        self.min_ns: int | None = None
        self.max_ns: int | None = None

    def add(self, value_ns: int) -> None:
        """Record one latency measurement in nanoseconds."""
        self.count += 1
        self.sum_ns += value_ns
        if self.min_ns is None or value_ns < self.min_ns:
            self.min_ns = value_ns
        if self.max_ns is None or value_ns > self.max_ns:
            self.max_ns = value_ns
        if len(self.samples) < self.capacity:
            self.samples.append(value_ns)
        else:
            slot = self._rng.randint(0, self.count - 1)
            if slot < self.capacity:
                self.samples[slot] = value_ns

    def summary_us(self) -> dict[str, Any]:
        """Return latency summary percentiles in microseconds."""
        if self.count == 0:
            return {
                "total_measured": 0,
                "sample_size": 0,
                "min_us": None,
                "mean_us": None,
                "p50_us": None,
                "p95_us": None,
                "p99_us": None,
                "p99_9_us": None,
                "max_us": None,
            }
        ordered = sorted(self.samples)
        to_us = 1.0 / 1000.0
        p50 = _percentile_sorted(ordered, 50.0)
        p95 = _percentile_sorted(ordered, 95.0)
        p99 = _percentile_sorted(ordered, 99.0)
        p999 = _percentile_sorted(ordered, 99.9)
        return {
            "total_measured": self.count,
            "sample_size": len(ordered),
            "min_us": round(float(self.min_ns) * to_us, 3) if self.min_ns is not None else None,
            "mean_us": round((float(self.sum_ns) / float(self.count)) * to_us, 3),
            "p50_us": round(p50 * to_us, 3) if p50 is not None else None,
            "p95_us": round(p95 * to_us, 3) if p95 is not None else None,
            "p99_us": round(p99 * to_us, 3) if p99 is not None else None,
            "p99_9_us": round(p999 * to_us, 3) if p999 is not None else None,
            "max_us": round(float(self.max_ns) * to_us, 3) if self.max_ns is not None else None,
        }


class StreamingDetector:
    """Single-pass online fraud detector aligned with the offline scoring policy."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        scoring_cfg: ScoringConfig | None = None,
        profile: ScoringProfile | None = None,
        normalization_mode: str | None = None,
        baseline_scale: float | None = None,
        baseline_artifact: str | None = None,
        flush_every_n: int | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cfg = cfg
        self.scoring_cfg = scoring_cfg if scoring_cfg is not None else cfg.scoring
        self.logger = logger if logger is not None else logging.getLogger("fraud_streaming")

        s_cfg = cfg.streaming
        sc_cfg = self.scoring_cfg
        self.profile: ScoringProfile = profile if profile is not None else s_cfg.profile
        if normalization_mode is not None:
            self.normalization_mode = normalization_mode
            if (
                self.profile == "adaptive"
                and self.normalization_mode != "online_welford"
                and sc_cfg.adaptive.enable_s8_online_zscore
            ):
                self.logger.warning(
                    "Adaptive profile running with normalization_mode=%s; "
                    "S8_ONLINE_AMOUNT_ZSCORE requires online_welford and will stay inactive.",
                    self.normalization_mode,
                )
        elif self.profile == "adaptive":
            self.normalization_mode = "online_welford"
        else:
            self.normalization_mode = s_cfg.normalization_mode
        self.baseline_scale = (
            float(baseline_scale) if baseline_scale is not None else float(sc_cfg.robust_exp_scale)
        )
        self.baseline_artifact = baseline_artifact
        self.flush_every_n = max(
            1, int(flush_every_n if flush_every_n is not None else s_cfg.flush_every_n)
        )
        self.metrics_interval = max(0, int(s_cfg.metrics_interval_events))

        self.high_risk_categories: frozenset[str] = frozenset(sc_cfg.high_risk_categories)
        self.spike_low = float(sc_cfg.point_spike_low)
        self.spike_high = float(sc_cfg.point_spike_high)
        self.spike_tol = float(sc_cfg.spike_tolerance)
        self.micro_max = float(sc_cfg.micro_amount_max)
        self.extreme_tail = float(sc_cfg.extreme_tail_amount)

        self.state = StreamingStateStore(
            medium_seconds=cfg.time_windows.medium_seconds,
            day_seconds=cfg.time_windows.day_seconds,
            long_seconds=cfg.time_windows.long_seconds,
            repeat_amount_window_seconds=sc_cfg.repeat_user_amount_window_seconds,
            card_test_window_seconds=sc_cfg.card_test_window_seconds,
            ttl_seconds=s_cfg.state_ttl_seconds,
            cleanup_interval_events=s_cfg.cleanup_interval_events,
            max_entities_per_index=s_cfg.max_entities_per_index,
            max_events_per_entity=s_cfg.max_events_per_entity_window,
            out_of_order_tolerance_seconds=s_cfg.out_of_order_tolerance_seconds,
            track_ips=s_cfg.track_ips,
            normalization_mode=self.normalization_mode,
            welford_min_samples=s_cfg.welford_min_samples,
            baseline_scale=self.baseline_scale,
        )

        self.latency = LatencyReservoir(
            capacity=s_cfg.latency_sample_size,
            seed=cfg.project.seed,
        )
        self._proc = psutil.Process(os.getpid())
        self.rss_start_mb: float = _current_rss_mb(self._proc)
        self.rss_peak_mb: float = self.rss_start_mb

        self.decisions_produced: int = 0
        self.flagged_count: int = 0
        self.malformed_rows: int = 0
        self._malformed_logged: int = 0
        self.duplicate_header_rows: int = 0
        self.total_amount: float = 0.0
        self.total_flagged_amount: float = 0.0

        self.timestamps_with_us: int = 0
        self.timestamps_without_us: int = 0
        self.unseen_categories: Counter[str] = Counter()
        self.unseen_countries: Counter[str] = Counter()
        self.unseen_currencies: Counter[str] = Counter()
        self.unseen_category_rows: int = 0
        self.unseen_country_rows: int = 0
        self.unseen_currency_rows: int = 0

        self.per_signal_counts: dict[str, int] = dict.fromkeys(active_signal_names(self.profile), 0)
        self.risk_tier_counts: dict[str, int] = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}

    def _log_malformed(self, line_num: int, reason: str, preview: str) -> None:
        self.malformed_rows += 1
        if self._malformed_logged < MAX_MALFORMED_LOGS:
            self._malformed_logged += 1
            self.logger.warning(
                "Skipping malformed row at line %d (%s): %.120s", line_num, reason, preview
            )
            if self._malformed_logged == MAX_MALFORMED_LOGS:
                self.logger.warning("Further malformed-row warnings suppressed.")

    def score_parsed_event(
        self,
        *,
        user_id: str,
        device_id: str,
        ip_address: str,
        merchant_category: str,
        country: str,
        currency: str,
        amount: float,
        ts_sec: float,
    ) -> tuple[ScoreResult, dict[str, Any]]:
        """Update bounded state and score one validated transaction."""
        amount_cents = round(amount * 100.0)
        is_low = abs(amount - self.spike_low) <= self.spike_tol
        is_high = abs(amount - self.spike_high) <= self.spike_tol
        is_micro = amount < self.micro_max
        is_tail = amount >= self.extreme_tail
        is_hr_cat = merchant_category in self.high_risk_categories

        if merchant_category not in KNOWN_CATEGORIES:
            self.unseen_category_rows += 1
            if (
                merchant_category in self.unseen_categories
                or len(self.unseen_categories) < MAX_TRACKED_UNSEEN_KEYS
            ):
                self.unseen_categories[merchant_category] += 1
        if country not in KNOWN_COUNTRIES:
            self.unseen_country_rows += 1
            if (
                country in self.unseen_countries
                or len(self.unseen_countries) < MAX_TRACKED_UNSEEN_KEYS
            ):
                self.unseen_countries[country] += 1
        if currency not in KNOWN_CURRENCIES:
            self.unseen_currency_rows += 1
            if (
                currency in self.unseen_currencies
                or len(self.unseen_currencies) < MAX_TRACKED_UNSEEN_KEYS
            ):
                self.unseen_currencies[currency] += 1

        features = self.state.observe_and_extract(
            user_id=user_id,
            device_id=device_id,
            ip_address=ip_address,
            merchant_category=merchant_category,
            amount=amount,
            amount_cents=amount_cents,
            country=country,
            ts_sec=ts_sec,
            is_micro_amount=is_micro,
            is_point_spike_low=is_low,
        )
        features["amount_cents"] = amount_cents
        features["is_point_spike_high"] = is_high
        features["is_point_spike_low"] = is_low
        features["is_extreme_tail"] = is_tail
        features["is_high_risk_category"] = is_hr_cat

        result = score_transaction_features(
            features, self.scoring_cfg, amount=amount, profile=self.profile
        )
        return result, features

    def _sample_rss(self) -> float:
        rss = _current_rss_mb(self._proc)
        if rss > self.rss_peak_mb:
            self.rss_peak_mb = rss
        return rss

    def process_stream(
        self,
        in_stream: TextIO,
        out_stream: TextIO,
        *,
        audit_stream: TextIO | None = None,
    ) -> dict[str, Any]:
        """Read CSV rows from ``in_stream`` and emit decisions to ``out_stream``."""
        wall_start = time.perf_counter()
        first_tx_start: float | None = None
        last_tx_end: float | None = None
        broken_pipe = False

        sc = self.cfg.schema_cfg
        required = sc.expected_columns
        reader = csv.reader(iter(in_stream.readline, ""))

        header_row: list[str] | None = None
        line_num = 0
        for row in reader:
            line_num += 1
            if row and any(cell.strip() for cell in row):
                header_row = row
                break

        col_map: dict[str, int] | None = None
        if header_row is not None:
            col_map = _resolve_header_indices(header_row, required)

        out_header = f"{sc.output_columns[0]},{sc.output_columns[1]}\n"
        try:
            out_stream.write(out_header)
            out_stream.flush()
        except BrokenPipeError:
            broken_pipe = True

        if col_map is None or broken_pipe:
            wall_elapsed = time.perf_counter() - wall_start
            return self.build_metrics(
                wall_elapsed_s=wall_elapsed,
                processing_elapsed_s=0.0,
                broken_pipe=broken_pipe,
            )
        i_tx = col_map[sc.id_column]
        i_user = col_map[sc.user_column]
        i_amt = col_map[sc.amount_column]
        i_curr = col_map[sc.currency_column]
        i_ts = col_map[sc.timestamp_column]
        i_cat = col_map[sc.merchant_category_column]
        i_ctry = col_map[sc.country_column]
        i_ip = col_map[sc.ip_column]
        i_dev = col_map[sc.device_column]
        i_lh = col_map[sc.local_hour_column]
        min_cols = max(i_tx, i_user, i_amt, i_curr, i_ts, i_cat, i_ctry, i_ip, i_dev, i_lh) + 1
        id_col_name = sc.id_column

        audit_writer: Any = None
        if audit_stream is not None:
            audit_writer = csv.writer(audit_stream, lineterminator="\n")
            audit_writer.writerow(
                [
                    "transaction_id",
                    "fraud_suspected",
                    "risk_score",
                    "raw_score",
                    "risk_tier",
                    "num_flags",
                    "triggered_reasons",
                    "user_gap_seconds",
                    "user_prior_same_amount_count_7d",
                    "is_out_of_order_event",
                    "device_distinct_users_24h",
                    "ip_distinct_users_24h",
                    "online_amount_zscore",
                ]
            )

        flush_every = self.flush_every_n
        metrics_interval = self.metrics_interval
        cleanup_interval = self.state.cleanup_interval_events
        write_fn = out_stream.write
        flush_fn = out_stream.flush
        perf_ns = time.perf_counter_ns
        perf_s = time.perf_counter
        latency_add = self.latency.add

        for row in reader:
            line_num += 1
            if not row:
                continue
            t0_ns = perf_ns()
            if first_tx_start is None:
                first_tx_start = perf_s()

            if len(row) < min_cols:
                self._log_malformed(
                    line_num, f"expected >= {min_cols} cols, got {len(row)}", str(row)
                )
                continue

            tx_id = row[i_tx].strip()
            if not tx_id:
                self._log_malformed(line_num, "empty transaction_id", str(row))
                continue
            if tx_id == id_col_name:
                self.duplicate_header_rows += 1
                continue

            user_id = row[i_user].strip()
            device_id = row[i_dev].strip()
            if not user_id or not device_id:
                self._log_malformed(line_num, "empty user_id or device_id", str(row))
                continue

            try:
                amount = float(row[i_amt])
                if not math.isfinite(amount):
                    raise ValueError("non-finite amount")
                ts_sec, _utc_hour, has_us = parse_utc_timestamp(row[i_ts])
            except (ValueError, TypeError) as exc:
                self._log_malformed(line_num, str(exc), str(row))
                continue

            if has_us:
                self.timestamps_with_us += 1
            else:
                self.timestamps_without_us += 1

            result, features = self.score_parsed_event(
                user_id=user_id,
                device_id=device_id,
                ip_address=row[i_ip].strip(),
                merchant_category=row[i_cat].strip(),
                country=row[i_ctry].strip(),
                currency=row[i_curr].strip(),
                amount=amount,
                ts_sec=ts_sec,
            )

            try:
                write_fn(f"{tx_id},{result.fraud_suspected}\n")
                self.decisions_produced += 1
                if flush_every == 1 or self.decisions_produced % flush_every == 0:
                    flush_fn()
            except BrokenPipeError:
                broken_pipe = True
                break

            dt_ns = perf_ns() - t0_ns
            latency_add(dt_ns)
            last_tx_end = perf_s()

            self.total_amount += amount
            if result.fraud_suspected:
                self.flagged_count += 1
                self.total_flagged_amount += amount
            self.risk_tier_counts[result.risk_tier] = (
                self.risk_tier_counts.get(result.risk_tier, 0) + 1
            )
            for reason in result.triggered_reasons:
                self.per_signal_counts[reason] = self.per_signal_counts.get(reason, 0) + 1

            if audit_writer is not None:
                audit_writer.writerow(
                    [
                        tx_id,
                        result.fraud_suspected,
                        result.risk_score,
                        result.raw_score,
                        result.risk_tier,
                        result.num_flags,
                        result.reasons_str,
                        features.get("user_gap_seconds"),
                        features.get("user_prior_same_amount_count_7d"),
                        features.get("is_out_of_order_event"),
                        features.get("device_distinct_users_24h"),
                        features.get("ip_distinct_users_24h"),
                        features.get("online_amount_zscore"),
                    ]
                )

            if self.decisions_produced % cleanup_interval == 0:
                self._sample_rss()

            if metrics_interval > 0 and self.decisions_produced % metrics_interval == 0:
                rss_now = self._sample_rss()
                elapsed_so_far = max(perf_s() - first_tx_start, 1e-9)
                self.logger.info(
                    "Processed %d tx | flagged=%d (%.2f%%) | rate=%.1f tx/s | rss=%.1f MiB",
                    self.decisions_produced,
                    self.flagged_count,
                    (self.flagged_count / self.decisions_produced) * 100.0,
                    self.decisions_produced / elapsed_so_far,
                    rss_now,
                )

        if not broken_pipe:
            try:
                flush_fn()
            except BrokenPipeError:
                broken_pipe = True
        if audit_stream is not None:
            audit_stream.flush()

        wall_elapsed = time.perf_counter() - wall_start
        proc_elapsed = (
            max((last_tx_end - first_tx_start), 1e-9)
            if (first_tx_start is not None and last_tx_end is not None)
            else 0.0
        )
        return self.build_metrics(
            wall_elapsed_s=wall_elapsed,
            processing_elapsed_s=proc_elapsed,
            broken_pipe=broken_pipe,
        )

    def build_metrics(
        self,
        *,
        wall_elapsed_s: float,
        processing_elapsed_s: float,
        broken_pipe: bool = False,
    ) -> dict[str, Any]:
        """Assemble EOF performance, state, and schema-drift metrics."""
        rss_end = self._sample_rss()
        mem_info = self._proc.memory_info()
        raw_peak_wset = getattr(mem_info, "peak_wset", None)
        os_peak_rss_mb: float | None = (
            round(float(raw_peak_wset) / (1024.0 * 1024.0), 3)
            if raw_peak_wset is not None
            else None
        )

        n = self.decisions_produced
        flagged_rate = (self.flagged_count / n) * 100.0 if n > 0 else None
        throughput_proc = (n / processing_elapsed_s) if processing_elapsed_s > 0.0 else None
        throughput_wall = (n / wall_elapsed_s) if wall_elapsed_s > 0.0 else None

        return {
            "metadata": {
                "generated_at_utc": datetime.now(tz=UTC).isoformat(),
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "pid": os.getpid(),
                "broken_pipe": broken_pipe,
            },
            "config_summary": {
                "profile": self.profile,
                "decision_threshold": self.scoring_cfg.decision_threshold,
                "medium_threshold": self.scoring_cfg.medium_threshold,
                "normalization_mode": self.normalization_mode,
                "baseline_scale": self.baseline_scale,
                "baseline_artifact": self.baseline_artifact,
                "state_ttl_seconds": self.state.ttl_seconds,
                "cleanup_interval_events": self.state.cleanup_interval_events,
                "max_entities_per_index": self.state.max_entities_per_index,
                "max_events_per_entity": self.state.max_events_per_entity,
                "track_ips": self.state.track_ips,
                "flush_every_n": self.flush_every_n,
            },
            "throughput": {
                "decisions_produced": n,
                "flagged_count": self.flagged_count,
                "flagged_rate_pct": round(flagged_rate, 6) if flagged_rate is not None else None,
                "unflagged_count": n - self.flagged_count,
                "malformed_rows": self.malformed_rows,
                "duplicate_header_rows": self.duplicate_header_rows,
                "total_amount": round(self.total_amount, 2),
                "total_flagged_amount": round(self.total_flagged_amount, 2),
                "processing_elapsed_seconds": round(processing_elapsed_s, 6),
                "wall_elapsed_seconds": round(wall_elapsed_s, 6),
                "throughput_tps": (
                    round(throughput_proc, 3) if throughput_proc is not None else None
                ),
                "wall_throughput_tps": (
                    round(throughput_wall, 3) if throughput_wall is not None else None
                ),
            },
            "latency": self.latency.summary_us(),
            "memory_mb": {
                "rss_start_mb": round(self.rss_start_mb, 3),
                "rss_peak_sampled_mb": round(self.rss_peak_mb, 3),
                "rss_end_mb": round(rss_end, 3),
                "rss_growth_mb": round(rss_end - self.rss_start_mb, 3),
                "os_peak_wset_mb": os_peak_rss_mb,
            },
            "state": self.state.snapshot(),
            "signals": {
                "risk_tier_counts": self.risk_tier_counts,
                "per_signal_counts": self.per_signal_counts,
            },
            "schema_drift": {
                "timestamps_with_microseconds": self.timestamps_with_us,
                "timestamps_without_microseconds": self.timestamps_without_us,
                "unseen_category_rows": self.unseen_category_rows,
                "unseen_categories_top": dict(self.unseen_categories.most_common(20)),
                "unseen_country_rows": self.unseen_country_rows,
                "unseen_countries_top": dict(self.unseen_countries.most_common(20)),
                "unseen_currency_rows": self.unseen_currency_rows,
                "unseen_currencies_top": dict(self.unseen_currencies.most_common(20)),
            },
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the ``fraud-detector`` streaming entry point."""
    parser = argparse.ArgumentParser(
        prog="fraud-detector",
        description="Online streaming fraud detector reading CSV from stdin and writing to stdout.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional input CSV path (defaults to sys.stdin).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output CSV path (defaults to sys.stdout).",
    )
    parser.add_argument(
        "--metrics-out",
        type=str,
        default=None,
        help="Optional JSON file path to persist EOF performance metrics.",
    )
    parser.add_argument(
        "--audit-out",
        type=str,
        default=None,
        help="Optional CSV file path to write detailed per-transaction audit scores.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=None,
        help="Flush stdout every N decisions (default: streaming.flush_every_n in config).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=("baseline", "adaptive"),
        default=None,
        help="Scoring profile: baseline (offline parity) or adaptive (adds S8/S9).",
    )
    parser.add_argument(
        "--normalization-mode",
        type=str,
        choices=("baseline", "online_welford"),
        default=None,
        help="Override streaming.normalization_mode (baseline or online_welford).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override scoring.decision_threshold.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level for stderr (default: INFO).",
    )
    parser.add_argument(
        "--quiet-metrics",
        action="store_true",
        help="Do not print the final JSON metrics summary to stderr.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``fraud-detector``."""
    args = parse_args(argv)
    logger = setup_logging(level=args.log_level, logger_name="fraud_streaming")

    try:
        cfg = load_config(resolve_path(args.config))
    except (OSError, ValueError) as exc:
        logger.error("Failed to load config: %s", exc)
        return 2

    scoring_cfg = cfg.scoring
    if args.threshold is not None:
        scoring_cfg = scoring_cfg.model_copy(update={"decision_threshold": float(args.threshold)})

    eff_profile: ScoringProfile = (
        "adaptive"
        if (
            args.profile == "adaptive"
            or (args.profile is None and cfg.streaming.profile == "adaptive")
        )
        else "baseline"
    )
    eff_norm = (
        str(args.normalization_mode)
        if args.normalization_mode is not None
        else ("online_welford" if eff_profile == "adaptive" else cfg.streaming.normalization_mode)
    )
    baseline_scale, baseline_artifact = _load_baseline_scale(cfg, logger, eff_norm)
    detector = StreamingDetector(
        cfg,
        scoring_cfg=scoring_cfg,
        profile=eff_profile,
        normalization_mode=args.normalization_mode,
        baseline_scale=baseline_scale,
        baseline_artifact=baseline_artifact,
        flush_every_n=args.flush_every,
        logger=logger,
    )

    in_handle: TextIO | None = None
    out_handle: TextIO | None = None
    audit_handle: TextIO | None = None
    try:
        if args.input is not None:
            in_handle = resolve_path(args.input).open("r", encoding="utf-8", newline="")
            in_stream: TextIO = in_handle
        else:
            if isinstance(sys.stdin, io.TextIOWrapper):
                sys.stdin.reconfigure(encoding="utf-8", errors="replace")
            in_stream = sys.stdin

        if args.output is not None:
            out_path = resolve_path(args.output)
            ensure_dir(out_path.parent)
            out_handle = out_path.open("w", encoding="utf-8", newline="\n")
            out_stream: TextIO = out_handle
        else:
            if isinstance(sys.stdout, io.TextIOWrapper):
                sys.stdout.reconfigure(
                    encoding="utf-8",
                    newline="\n",
                    line_buffering=(detector.flush_every_n == 1),
                )
            out_stream = sys.stdout

        if args.audit_out is not None:
            audit_path = resolve_path(args.audit_out)
            ensure_dir(audit_path.parent)
            audit_handle = audit_path.open("w", encoding="utf-8", newline="\n")

        metrics = detector.process_stream(in_stream, out_stream, audit_stream=audit_handle)
    except ValueError as exc:
        logger.error("Stream schema error: %s", exc)
        return 2
    except KeyboardInterrupt:
        logger.warning("Stream interrupted by user.")
        return 130
    finally:
        if in_handle is not None:
            in_handle.close()
        if out_handle is not None:
            out_handle.close()
        if audit_handle is not None:
            audit_handle.close()

    if args.metrics_out is not None:
        m_path = resolve_path(args.metrics_out)
        ensure_dir(m_path.parent)
        with m_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(metrics, handle, indent=2, allow_nan=False, ensure_ascii=False)
            handle.write("\n")

    if not args.quiet_metrics:
        sys.stderr.write("STREAM_METRICS_JSON=" + json.dumps(metrics, allow_nan=False) + "\n")
        sys.stderr.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
