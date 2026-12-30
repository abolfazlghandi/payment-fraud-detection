"""Cross-platform I/O, logging, configuration, and serialization helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

EXPECTED_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "user_id",
    "amount",
    "currency",
    "timestamp",
    "merchant_category",
    "country",
    "ip_address",
    "device_id",
    "local_hour",
)

# Explicit null tokens that intentionally exclude "NA" to preserve valid ISO-2
# country codes such as Namibia ("NA") when reading raw CSV files.
EXPLICIT_NA_VALUES: tuple[str, ...] = (
    "",
    "NULL",
    "null",
    "None",
    "none",
    "NaN",
    "nan",
    "N/A",
    "n/a",
)


@dataclass(frozen=True)
class LoadedTransactions:
    """Container holding both raw CSV strings and typed transaction columns.

    Attributes:
        raw_df: DataFrame read strictly as strings before coercion.
        df: Typed DataFrame preserving original row order with UTC timestamps.
        source_path: Resolved path of the input CSV file.
        missing_columns: Expected schema columns absent from the CSV.
        extra_columns: Unexpected columns present in the CSV.
        column_order_exact: Whether header order matches ``EXPECTED_COLUMNS``.
    """

    raw_df: pd.DataFrame
    df: pd.DataFrame
    source_path: Path
    missing_columns: tuple[str, ...]
    extra_columns: tuple[str, ...]
    column_order_exact: bool


def setup_logging(level: str = "INFO", logger_name: str = "fraud_detection") -> logging.Logger:
    """Configure a logger writing exclusively to stderr for stream safety.

    Args:
        level: Logging level name (e.g., ``"INFO"``, ``"DEBUG"``).
        logger_name: Name of the logger instance.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger(logger_name)
    logger.setLevel(numeric_level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stderr)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    else:
        for existing_handler in logger.handlers:
            existing_handler.setLevel(numeric_level)

    return logger


def get_project_root() -> Path:
    """Return the repository root inferred from this module's location."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to ``base_dir`` (or current working directory).

    Args:
        path: Target file or directory path.
        base_dir: Optional base directory used when ``path`` is relative.

    Returns:
        Normalized absolute ``Path``.
    """
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    anchor = base_dir if base_dir is not None else Path.cwd()
    return (anchor / candidate).resolve()


def ensure_dir(path: str | Path) -> Path:
    """Create a directory and any missing parent directories if needed."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and validate that its root is a mapping.

    Args:
        config_path: Path to the YAML file.

    Returns:
        Dictionary representing the parsed YAML content.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        ValueError: If the YAML root element is not a mapping.
    """
    resolved = resolve_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        loaded: Any = yaml.safe_load(handle)

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        type_name = type(loaded).__name__
        raise ValueError(f"Expected YAML mapping at root of {resolved}, got {type_name}")
    return {str(key): value for key, value in loaded.items()}


def compute_file_sha256(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file for reproducibility tracking."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_transactions_csv(
    csv_path: str | Path,
    expected_columns: tuple[str, ...] = EXPECTED_COLUMNS,
) -> LoadedTransactions:
    """Load transactions CSV preserving raw strings alongside typed columns.

    Rows remain in their original file order so downstream data quality checks
    can audit whether timestamps are monotonically ordered.

    Args:
        csv_path: Path to the raw CSV file.
        expected_columns: Expected column names in canonical order.

    Returns:
        ``LoadedTransactions`` instance containing raw and typed views.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
    """
    resolved = resolve_path(csv_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Input CSV file not found: {resolved}")

    raw_df = pd.read_csv(
        resolved,
        dtype=str,
        keep_default_na=False,
        na_values=list(EXPLICIT_NA_VALUES),
        encoding="utf-8",
    )

    columns = tuple(str(col) for col in raw_df.columns)
    raw_df.columns = pd.Index(columns)
    missing_columns = tuple(col for col in expected_columns if col not in columns)
    extra_columns = tuple(col for col in columns if col not in expected_columns)
    column_order_exact = columns == expected_columns

    typed_df = raw_df.copy()

    if "amount" in typed_df.columns:
        typed_df["amount"] = pd.to_numeric(typed_df["amount"], errors="coerce")

    if "timestamp" in typed_df.columns:
        typed_df["timestamp"] = pd.to_datetime(
            typed_df["timestamp"],
            utc=True,
            format="ISO8601",
            errors="coerce",
        )

    if "local_hour" in typed_df.columns:
        numeric_hour = pd.to_numeric(typed_df["local_hour"], errors="coerce")
        valid_mask = numeric_hour.notna()
        is_whole = bool((numeric_hour[valid_mask] % 1 == 0).all()) if valid_mask.any() else True
        typed_df["local_hour"] = numeric_hour.astype("Int64") if is_whole else numeric_hour

    return LoadedTransactions(
        raw_df=raw_df,
        df=typed_df,
        source_path=resolved,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        column_order_exact=column_order_exact,
    )


def to_json_safe(obj: Any, float_precision: int = 6) -> Any:
    """Recursively convert scientific Python objects into strict JSON types.

    Non-finite floats (``NaN``, ``Inf``, ``-Inf``) are mapped to ``None`` so
    serialized output remains strictly compliant with RFC 8259.
    """
    if obj is None or obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        value = float(obj)
        if not math.isfinite(value):
            return None
        return round(value, float_precision)
    if isinstance(obj, pd.Timestamp):
        if pd.isna(obj):
            return None
        return obj.isoformat()
    if isinstance(obj, datetime | date):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v, float_precision=float_precision) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [to_json_safe(item, float_precision=float_precision) for item in obj]
    if isinstance(obj, np.ndarray):
        return [to_json_safe(item, float_precision=float_precision) for item in obj.tolist()]
    if isinstance(obj, str):
        return obj
    return str(obj)


def save_json(
    data: Any,
    output_path: str | Path,
    float_precision: int = 6,
    indent: int = 2,
) -> Path:
    """Serialize data to a strictly formatted UTF-8 JSON file."""
    target = Path(output_path)
    ensure_dir(target.parent)
    sanitized = to_json_safe(data, float_precision=float_precision)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(sanitized, handle, indent=indent, allow_nan=False, ensure_ascii=False)
        handle.write("\n")
    return target


def save_csv(
    df: pd.DataFrame,
    output_path: str | Path,
    index: bool = False,
    float_precision: int = 6,
) -> Path:
    """Save a DataFrame to UTF-8 CSV with normalized line endings."""
    target = Path(output_path)
    ensure_dir(target.parent)
    df.to_csv(
        target,
        index=index,
        encoding="utf-8",
        lineterminator="\n",
        float_format=f"%.{float_precision}f",
    )
    return target
