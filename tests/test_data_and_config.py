"""Tests for Pydantic configuration loading/validation and timestamp parsing."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from fraud_detection.config import (
    AppConfig,
    EdaConfig,
    ProjectConfig,
    ScoringConfig,
    ScoringWeightsConfig,
    TimeWindowsConfig,
    load_config,
)
from fraud_detection.io_utils import EXPECTED_COLUMNS, load_transactions_csv
from fraud_detection.scoring import ALL_SIGNAL_NAMES
from fraud_detection.streaming import parse_utc_timestamp

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def test_load_project_config_defaults() -> None:
    """Repository config.yaml loads cleanly into AppConfig with expected defaults."""
    cfg = load_config(CONFIG_PATH)
    assert isinstance(cfg, AppConfig)
    assert cfg.project.timezone == "UTC"
    assert cfg.scoring.score_min == 0.0
    assert cfg.scoring.score_max == 100.0
    assert cfg.scoring.decision_threshold == 60.0
    assert cfg.scoring.medium_threshold == 30.0
    assert cfg.streaming.profile == "baseline"
    assert cfg.streaming.normalization_mode == "baseline"
    assert cfg.schema_cfg.output_columns == ("transaction_id", "fraud_suspected")
    assert cfg.max_history_ttl_seconds >= cfg.time_windows.long_seconds
    assert cfg.max_history_ttl_seconds >= cfg.scoring.repeat_user_amount_window_seconds
    assert cfg.max_history_ttl_seconds >= cfg.scoring.card_test_window_seconds


def test_config_signal_weights_and_aliases() -> None:
    """All nine calibrated signal weights expose matching uppercase YAML aliases."""
    cfg = load_config(CONFIG_PATH)
    weights = cfg.scoring.signal_weights
    assert weights.s1_max_cap_spike == 70.0
    assert weights.s2_exact_repeat_user_amount == 65.0
    assert weights.s3_micro_spike_amount == 60.0
    assert weights.s8_online_amount_zscore == 60.0
    assert weights.s9_shared_device_or_ip == 65.0

    dumped = weights.model_dump(by_alias=True)
    for name in ALL_SIGNAL_NAMES:
        assert name in dumped
        assert dumped[name] >= 0.0


def test_config_models_are_frozen() -> None:
    """Validated config models forbid in-place mutation."""
    cfg = load_config(CONFIG_PATH)
    field_name = "decision_threshold"
    with pytest.raises(ValidationError, match="frozen"):
        setattr(cfg.scoring, field_name, 99.0)


def test_config_rejects_unknown_extra_keys() -> None:
    """StrictBaseModel rejects unknown keys to catch typos in YAML."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProjectConfig.model_validate({"name": "demo", "unexpected_key": 123})

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ScoringWeightsConfig.model_validate({"S99_UNKNOWN_SIGNAL": 10.0})


def test_scoring_config_rejects_invalid_bounds() -> None:
    """ScoringConfig rejects inconsistent score, threshold, and spike bounds."""
    base = load_config(CONFIG_PATH).scoring.model_dump(by_alias=True)

    bad_cases = [
        ({"score_min": 100.0, "score_max": 100.0}, "score_min must be strictly less"),
        ({"medium_threshold": 70.0, "decision_threshold": 60.0}, "medium_threshold"),
        ({"decision_threshold": 120.0}, "decision_threshold must be <="),
        ({"point_spike_low": 500.0, "point_spike_high": 500.0}, "point_spike_low"),
    ]
    for overrides, pattern in bad_cases:
        candidate = {**base, **overrides}
        with pytest.raises(ValidationError, match=pattern):
            ScoringConfig.model_validate(candidate)


def test_time_windows_rejects_unordered_durations() -> None:
    """TimeWindowsConfig enforces short <= medium <= day <= long."""
    with pytest.raises(ValidationError, match="short <= medium <= day <= long"):
        TimeWindowsConfig(
            short_seconds=7200,
            medium_seconds=3600,
            day_seconds=86400,
            long_seconds=604800,
        )


def test_eda_config_rejects_invalid_quantiles_and_hours() -> None:
    """EdaConfig enforces valid quantile ranges and hour bounds."""
    base = load_config(CONFIG_PATH).eda.model_dump()

    with pytest.raises(ValidationError, match="quantiles must not be empty"):
        EdaConfig.model_validate({**base, "quantiles": ()})

    with pytest.raises(ValidationError, match="quantile must be in"):
        EdaConfig.model_validate({**base, "quantiles": (0.5, 1.0)})

    with pytest.raises(ValidationError, match="night_hour must be in"):
        EdaConfig.model_validate({**base, "night_hours": (0, 24)})

    with pytest.raises(ValidationError, match="local_hour_min must be <="):
        EdaConfig.model_validate({**base, "local_hour_min": 20, "local_hour_max": 10})


def test_parse_utc_timestamp_with_microseconds() -> None:
    """Timestamp parser handles microsecond strings (naive and ISO-8601 UTC)."""
    expected_dt = datetime(2025, 8, 8, 9, 20, 12, 358541, tzinfo=UTC)
    expected_ts = expected_dt.timestamp()

    ts_naive, hour_naive, has_us_naive = parse_utc_timestamp("2025-08-08 09:20:12.358541")
    ts_iso, hour_iso, has_us_iso = parse_utc_timestamp("2025-08-08T09:20:12.358541+00:00")
    ts_padded, hour_padded, has_us_padded = parse_utc_timestamp("  2025-08-08 09:20:12.358541  ")

    assert (hour_naive, has_us_naive) == (9, True)
    assert (hour_iso, has_us_iso) == (9, True)
    assert (hour_padded, has_us_padded) == (9, True)
    assert ts_naive == pytest.approx(expected_ts, abs=1e-6)
    assert ts_iso == pytest.approx(expected_ts, abs=1e-6)
    assert ts_padded == pytest.approx(expected_ts, abs=1e-6)


def test_parse_utc_timestamp_without_microseconds() -> None:
    """Timestamp parser handles whole-second strings without microseconds."""
    expected_ts = datetime(2025, 8, 11, 8, 0, 0, tzinfo=UTC).timestamp()

    ts_val, hour, has_us = parse_utc_timestamp("2025-08-11 08:00:00")
    assert hour == 8
    assert has_us is False
    assert ts_val == pytest.approx(expected_ts, abs=1e-6)


@pytest.mark.parametrize(
    "raw_ts",
    [
        "2025-08-08T09:20:12Z",
        "2025-08-08T09:20:12+00:00",
        "2025-08-08T11:20:12+02:00",
        "2025-08-08T04:20:12-05:00",
        "2025-08-08 09:20:12",
    ],
)
def test_parse_utc_timestamp_z_and_timezone_offsets(raw_ts: str) -> None:
    """Equivalent timestamps with Z or UTC offsets normalize to the same UTC epoch."""
    expected_ts = datetime(2025, 8, 8, 9, 20, 12, tzinfo=UTC).timestamp()
    ts_val, hour, has_us = parse_utc_timestamp(raw_ts)
    assert hour == 9
    assert has_us is False
    assert ts_val == pytest.approx(expected_ts, abs=1e-6)


@pytest.mark.parametrize(
    "bad_ts",
    [
        "",
        "   ",
        "not-a-timestamp",
        "2025-13-45 00:00:00",
    ],
)
def test_parse_utc_timestamp_rejects_invalid_values(bad_ts: str) -> None:
    """Malformed or empty timestamp strings raise ValueError."""
    with pytest.raises(ValueError, match=r"."):
        parse_utc_timestamp(bad_ts)


def test_load_transactions_csv_mixed_timestamp_formats(tmp_path: Path) -> None:
    """Batch loader parses mixed microsecond and whole-second timestamps as UTC."""
    csv_file = tmp_path / "mixed.csv"
    csv_file.write_text(
        ",".join(EXPECTED_COLUMNS)
        + "\n"
        + "TX1,USER1,12.50,USD,2025-08-08 09:20:12.358541,electronics,US,10.0.0.1,DEV1,9\n"
        + "TX2,USER2,45.00,USD,2025-08-08 09:21:00,travel,UK,10.0.0.2,DEV2,9\n",
        encoding="utf-8",
    )
    loaded = load_transactions_csv(csv_file)
    assert loaded.missing_columns == ()
    assert loaded.column_order_exact is True
    assert loaded.df.shape[0] == 2
    assert not loaded.df["timestamp"].isna().any()
    assert str(loaded.df["timestamp"].dt.tz) == "UTC"
    assert loaded.df["amount"].tolist() == [12.5, 45.0]
