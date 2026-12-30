"""Typed Pydantic v2 configuration loader and validator."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fraud_detection.io_utils import load_yaml_config


class StrictBaseModel(BaseModel):
    """Base configuration model rejecting unknown keys to catch YAML typos."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectConfig(StrictBaseModel):
    """Global project metadata and runtime settings."""

    name: str
    seed: int = Field(default=42, ge=0)
    timezone: str = "UTC"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


class PathsConfig(StrictBaseModel):
    """Relative repository paths for data, artifacts, and reports."""

    raw_data: str = "data/raw/Snapp_Fraud_Risk_team_Task.csv"
    processed_dir: str = "data/processed"
    artifacts_dir: str = "artifacts"
    eda_dir: str = "artifacts/eda"
    hypotheses_dir: str = "artifacts/hypotheses"
    offline_dir: str = "artifacts/offline"
    decisions_dir: str = "artifacts/decisions"
    examples_dir: str = "artifacts/examples"
    figures_dir: str = "artifacts/figures"
    benchmark_dir: str = "artifacts/benchmark"
    benchmarks_dir: str = "artifacts/benchmarks"
    report_dir: str = "report"
    batch_decisions_file: str = "artifacts/offline/decisions_offline.csv"
    batch_audit_file: str = "artifacts/offline/scored_transactions.csv"


class SchemaConfig(StrictBaseModel):
    """Canonical input and output CSV column names."""

    expected_columns: tuple[str, ...]
    id_column: str = "transaction_id"
    user_column: str = "user_id"
    amount_column: str = "amount"
    currency_column: str = "currency"
    timestamp_column: str = "timestamp"
    merchant_category_column: str = "merchant_category"
    country_column: str = "country"
    ip_column: str = "ip_address"
    device_column: str = "device_id"
    local_hour_column: str = "local_hour"
    categorical_columns: tuple[str, ...]
    output_columns: tuple[str, str] = ("transaction_id", "fraud_suspected")


class EdaConfig(StrictBaseModel):
    """Parameters governing exploratory analysis and plotting."""

    expected_row_count: int = Field(default=5000, gt=0)
    top_k_categories: int = Field(default=15, gt=0)
    quantiles: tuple[float, ...]
    group_by_columns: tuple[str, ...]
    local_hour_min: int = Field(default=0, ge=0, le=23)
    local_hour_max: int = Field(default=23, ge=0, le=23)
    night_hours: tuple[int, ...]
    figure_dpi: int = Field(default=300, ge=72, le=600)
    figure_format: Literal["png", "pdf", "svg"] = "png"

    @field_validator("quantiles")
    @classmethod
    def _validate_quantiles(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if not values:
            raise ValueError("quantiles must not be empty.")
        for q in values:
            if not (0.0 < q < 1.0):
                raise ValueError(f"Each quantile must be in (0, 1), got {q}.")
        return values

    @field_validator("night_hours")
    @classmethod
    def _validate_night_hours(cls, values: tuple[int, ...]) -> tuple[int, ...]:
        for hour in values:
            if not (0 <= hour <= 23):
                raise ValueError(f"Each night_hour must be in [0, 23], got {hour}.")
        return values

    @model_validator(mode="after")
    def _validate_hour_bounds(self) -> EdaConfig:
        if self.local_hour_min > self.local_hour_max:
            raise ValueError("local_hour_min must be <= local_hour_max.")
        return self


class StatisticsConfig(StrictBaseModel):
    """Hypothesis testing significance and resampling parameters."""

    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    multiple_testing_correction: Literal["fdr_bh", "bonferroni", "holm"] = "fdr_bh"
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    bootstrap_iterations: int = Field(default=1000, gt=0)
    min_group_size: int = Field(default=10, gt=0)


class TimeWindowsConfig(StrictBaseModel):
    """Ordered rolling-window durations in seconds."""

    short_seconds: int = Field(default=600, gt=0)
    medium_seconds: int = Field(default=3600, gt=0)
    day_seconds: int = Field(default=86400, gt=0)
    long_seconds: int = Field(default=604800, gt=0)

    @model_validator(mode="after")
    def _validate_window_order(self) -> TimeWindowsConfig:
        ordered = self.short_seconds <= self.medium_seconds <= self.day_seconds <= self.long_seconds
        if not ordered:
            raise ValueError("time_windows must satisfy short <= medium <= day <= long.")
        return self


class LegacyThresholdsConfig(StrictBaseModel):
    """Threshold block retained for compatibility with Steps 01-02b scripts."""

    calibration_status: str
    amount_robust_zscore: float = Field(gt=0.0)
    amount_high_quantile: float = Field(gt=0.0, lt=1.0)
    small_amount_max: float = Field(gt=0.0)
    user_tx_count_short: int = Field(ge=1)
    user_tx_count_medium: int = Field(ge=1)
    user_distinct_countries_medium: int = Field(ge=1)
    user_distinct_countries_long: int = Field(ge=1)
    device_distinct_users_long: int = Field(ge=1)
    ip_distinct_users_long: int = Field(ge=1)
    ip_tx_count_medium: int = Field(ge=1)
    decision_score_threshold: float = Field(ge=0.0)
    signal_weights: dict[str, float]


class ScoringWeightsConfig(StrictBaseModel):
    """Non-negative additive weights for each active risk signal (0-100 scale)."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    s1_max_cap_spike: float = Field(default=70.0, alias="S1_MAX_CAP_SPIKE", ge=0.0)
    s2_exact_repeat_user_amount: float = Field(
        default=65.0, alias="S2_EXACT_REPEAT_USER_AMOUNT", ge=0.0
    )
    s3_micro_spike_amount: float = Field(default=60.0, alias="S3_MICRO_SPIKE_AMOUNT", ge=0.0)
    s4_card_test_followup_24h: float = Field(
        default=35.0, alias="S4_CARD_TEST_FOLLOWUP_24H", ge=0.0
    )
    s5_extreme_high_tail: float = Field(default=25.0, alias="S5_EXTREME_HIGH_TAIL", ge=0.0)
    s6_burst_velocity_switch: float = Field(default=20.0, alias="S6_BURST_VELOCITY_SWITCH", ge=0.0)
    s7_high_risk_category_modifier: float = Field(
        default=5.0, alias="S7_HIGH_RISK_CATEGORY_MODIFIER", ge=0.0
    )
    s8_online_amount_zscore: float = Field(default=60.0, alias="S8_ONLINE_AMOUNT_ZSCORE", ge=0.0)
    s9_shared_device_or_ip: float = Field(default=65.0, alias="S9_SHARED_DEVICE_OR_IP", ge=0.0)


class AdaptiveScoringConfig(StrictBaseModel):
    """Optional generalizable signals enabled under ``profile='adaptive'``."""

    enable_s8_online_zscore: bool = True
    enable_s9_shared_device_or_ip: bool = True
    online_zscore_threshold: float = Field(default=3.0, gt=0.0)
    shared_entity_min_distinct_users: int = Field(default=2, ge=2)


class ScoringConfig(StrictBaseModel):
    """Calibrated, offline/online-aligned risk scoring and decision policy."""

    calibration_status: str
    score_min: float = 0.0
    score_max: float = Field(default=100.0, gt=0.0)
    decision_threshold: float = Field(default=60.0, ge=0.0)
    medium_threshold: float = Field(default=30.0, ge=0.0)
    robust_exp_scale: float = Field(default=96.10, gt=0.0)
    point_spike_low: float = Field(default=0.99, gt=0.0)
    point_spike_high: float = Field(default=999.99, gt=0.0)
    spike_tolerance: float = Field(default=0.0001, ge=0.0)
    micro_amount_max: float = Field(default=1.0, gt=0.0)
    extreme_tail_amount: float = Field(default=500.0, gt=0.0)
    card_test_followup_min_amount: float = Field(default=500.0, gt=0.0)
    card_test_window_seconds: int = Field(default=86400, gt=0)
    repeat_user_amount_window_seconds: int = Field(default=604800, gt=0)
    burst_velocity_seconds: int = Field(default=600, gt=0)
    burst_velocity_tolerance_seconds: float = Field(default=5.0, ge=0.0)
    high_risk_categories: tuple[str, ...]
    excluded_features: tuple[str, ...] = ()
    signal_weights: ScoringWeightsConfig = Field(default_factory=ScoringWeightsConfig)
    adaptive: AdaptiveScoringConfig = Field(default_factory=AdaptiveScoringConfig)
    sensitivity_thresholds: tuple[float, ...]
    case_study_target_pairs: int = Field(default=8, ge=1, le=50)

    @model_validator(mode="after")
    def _validate_score_bounds(self) -> ScoringConfig:
        if self.score_min >= self.score_max:
            raise ValueError("score_min must be strictly less than score_max.")
        if not (self.score_min <= self.medium_threshold <= self.decision_threshold):
            raise ValueError("Must satisfy score_min <= medium_threshold <= decision_threshold.")
        if self.decision_threshold > self.score_max:
            raise ValueError("decision_threshold must be <= score_max.")
        if self.point_spike_low >= self.point_spike_high:
            raise ValueError("point_spike_low must be < point_spike_high.")
        return self


class GraphConfig(StrictBaseModel):
    """Offline entity-graph analysis parameters."""

    enabled: bool = True
    entity_columns: tuple[str, ...]
    min_component_size: int = Field(default=3, ge=2)


class BenchmarkDefaultsConfig(StrictBaseModel):
    """Default generator settings for streaming performance benchmarks."""

    count: int = Field(default=100000, gt=0)
    rate: int = Field(default=400, gt=0)
    memory_sample_interval_seconds: float = Field(default=0.5, gt=0.0)


class StreamingConfig(StrictBaseModel):
    """Bounded-memory streaming state and execution parameters."""

    profile: Literal["baseline", "adaptive"] = "baseline"
    state_ttl_seconds: int = Field(default=604800, gt=0)
    cleanup_interval_events: int = Field(default=10000, gt=0)
    max_entities_per_index: int = Field(default=500000, gt=0)
    max_events_per_entity_window: int = Field(default=200, gt=0)
    out_of_order_tolerance_seconds: int = Field(default=300, ge=0)
    flush_every_n: int = Field(default=1, gt=0)
    metrics_interval_events: int = Field(default=0, ge=0)
    track_ips: bool = True
    normalization_mode: Literal["baseline", "online_welford"] = "baseline"
    baseline_stats_path: str | None = "artifacts/offline/scoring_summary.json"
    welford_min_samples: int = Field(default=100, ge=2)
    latency_sample_size: int = Field(default=100000, gt=0)
    benchmark_defaults: BenchmarkDefaultsConfig = Field(default_factory=BenchmarkDefaultsConfig)


class AppConfig(StrictBaseModel):
    """Root validated application configuration."""

    project: ProjectConfig
    paths: PathsConfig
    schema_cfg: SchemaConfig = Field(alias="schema")
    eda: EdaConfig
    statistics: StatisticsConfig
    time_windows: TimeWindowsConfig
    thresholds: LegacyThresholdsConfig
    scoring: ScoringConfig
    graph: GraphConfig
    streaming: StreamingConfig

    @property
    def max_history_ttl_seconds(self) -> int:
        """Maximum lookback duration needed across all causal features."""
        return max(
            self.time_windows.long_seconds,
            self.scoring.repeat_user_amount_window_seconds,
            self.scoring.card_test_window_seconds,
        )


def load_config(config_path: str | Path = "configs/config.yaml") -> AppConfig:
    """Load and validate the YAML configuration file into ``AppConfig``."""
    raw = load_yaml_config(config_path)
    return AppConfig.model_validate(raw)
