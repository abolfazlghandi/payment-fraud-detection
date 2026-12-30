"""Step 01: Data quality audit and exploratory baseline analysis.

Reads the raw unlabeled transaction CSV, executes comprehensive data quality
and behavioral baseline checks without fabricating labels or thresholds, and
writes structured JSON/CSV summaries plus publication-ready 300 DPI figures to
``artifacts/eda/``.
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import platform
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

from fraud_detection.io_utils import (
    EXPECTED_COLUMNS,
    EXPLICIT_NA_VALUES,
    LoadedTransactions,
    compute_file_sha256,
    ensure_dir,
    load_transactions_csv,
    load_yaml_config,
    resolve_path,
    save_csv,
    save_json,
    setup_logging,
    to_json_safe,
)

PREFIX_DIGITS_RE = re.compile(r"^([A-Za-z_]+)(\d+)$")
FRACTIONAL_SECONDS_RE = re.compile(r"\.(\d+)")
DECIMAL_PLACES_RE = re.compile(r"\.(\d+)$")

PRIMARY_COLOR = "#1F4E79"
SECONDARY_COLOR = "#D95F02"
TERTIARY_COLOR = "#2E8B57"
NEUTRAL_COLOR = "#5C6B73"
GRID_COLOR = "#DCE1E5"


def _pct(numerator: int, denominator: int) -> float | None:
    """Return percentage in ``[0, 100]`` or ``None`` when denominator is zero."""
    if denominator <= 0:
        return None
    return (numerator / denominator) * 100.0


def _mpl_version_tuple() -> tuple[int, int]:
    """Return ``(major, minor)`` version tuple for installed matplotlib."""
    parts = matplotlib.__version__.split(".")
    return (int(parts[0]), int(parts[1]))


def _configure_plot_style() -> None:
    """Apply clean, consistent matplotlib styling for publication figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#B0B8BF",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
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
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D0D7DE",
        }
    )


def _horizontal_boxplot(
    ax: Axes,
    groups: list[np.ndarray[Any, Any]],
    labels: list[str],
    fill_color: str,
) -> None:
    """Draw a horizontal boxplot compatible with matplotlib 3.9 and 3.10+."""
    box_kwargs: dict[str, Any] = {
        "patch_artist": True,
        "tick_labels": labels,
        "showfliers": True,
        "widths": 0.62,
        "flierprops": {
            "marker": "o",
            "markersize": 2.5,
            "markerfacecolor": fill_color,
            "markeredgecolor": "none",
            "alpha": 0.35,
        },
        "medianprops": {"color": "#111111", "linewidth": 1.6},
        "whiskerprops": {"color": "#444444", "linewidth": 1.0},
        "capprops": {"color": "#444444", "linewidth": 1.0},
        "boxprops": {"facecolor": fill_color, "edgecolor": "#222222", "alpha": 0.65},
    }
    if _mpl_version_tuple() >= (3, 10):
        box_kwargs["orientation"] = "horizontal"
    else:
        box_kwargs["vert"] = False
    ax.boxplot(groups, **box_kwargs)


def _series_quantiles(series: pd.Series) -> dict[str, Any]:
    """Compute core descriptive statistics and quantiles for a numeric series."""
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    count = int(clean.shape[0])
    if count == 0:
        return {"count": 0}

    q = clean.quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999])
    q25 = float(q.loc[0.25])
    q75 = float(q.loc[0.75])
    return {
        "count": count,
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=1)) if count > 1 else None,
        "min": float(clean.min()),
        "p01": float(q.loc[0.01]),
        "p05": float(q.loc[0.05]),
        "p25": q25,
        "p50": float(q.loc[0.50]),
        "p75": q75,
        "iqr": q75 - q25,
        "p90": float(q.loc[0.90]),
        "p95": float(q.loc[0.95]),
        "p99": float(q.loc[0.99]),
        "p99_9": float(q.loc[0.999]),
        "max": float(clean.max()),
        "skewness": float(clean.skew()) if count >= 3 else None,
    }


def _audit_timestamp(raw_ts: pd.Series, parsed_ts: pd.Series) -> dict[str, Any]:
    """Audit timestamp parseability, UTC ordering, range, and microseconds."""
    total_rows = int(raw_ts.shape[0])
    non_null_raw = raw_ts.dropna().astype(str).str.strip()
    valid_ts = parsed_ts[parsed_ts.notna()]
    unparseable_count = int((raw_ts.notna() & parsed_ts.isna()).sum())

    if valid_ts.empty:
        return {
            "total_rows": total_rows,
            "valid_count": 0,
            "missing_count": int(raw_ts.isna().sum()),
            "unparseable_count": unparseable_count,
        }

    is_non_decreasing = bool(valid_ts.is_monotonic_increasing)
    is_strictly_increasing = bool(is_non_decreasing and valid_ts.is_unique)
    diffs_raw_order = valid_ts.diff().dt.total_seconds()
    out_of_order_pairs = int((diffs_raw_order < 0).sum())

    ts_counts = valid_ts.value_counts()
    dup_ts_keys = int((ts_counts > 1).sum())
    dup_ts_extra = int((ts_counts[ts_counts > 1] - 1).sum())

    frac_matches = non_null_raw.str.extract(FRACTIONAL_SECONDS_RE)[0]
    has_frac_count = int(frac_matches.notna().sum())
    frac_len_dist = (
        frac_matches.dropna().str.len().value_counts().sort_index().to_dict()
        if has_frac_count > 0
        else {}
    )
    nonzero_us_count = int((valid_ts.dt.microsecond != 0).sum())

    min_ts = valid_ts.min()
    max_ts = valid_ts.max()
    duration_seconds = float((max_ts - min_ts).total_seconds())

    sorted_ts = valid_ts.sort_values(kind="mergesort")
    inter_arrival = sorted_ts.diff().dt.total_seconds().dropna()

    return {
        "total_rows": total_rows,
        "valid_count": int(valid_ts.shape[0]),
        "missing_count": int(raw_ts.isna().sum()),
        "unparseable_count": unparseable_count,
        "min_utc": min_ts.isoformat(),
        "max_utc": max_ts.isoformat(),
        "duration_seconds": duration_seconds,
        "duration_hours": duration_seconds / 3600.0,
        "duration_days": duration_seconds / 86400.0,
        "is_monotonic_increasing_non_decreasing": is_non_decreasing,
        "is_strictly_increasing": is_strictly_increasing,
        "out_of_order_adjacent_pairs": out_of_order_pairs,
        "duplicate_timestamp_unique_keys": dup_ts_keys,
        "duplicate_timestamp_extra_rows": dup_ts_extra,
        "raw_has_fractional_seconds_count": has_frac_count,
        "raw_has_fractional_seconds_pct": _pct(has_frac_count, int(non_null_raw.shape[0])),
        "fractional_digit_length_distribution": {
            str(int(k)): int(v) for k, v in frac_len_dist.items()
        },
        "parsed_nonzero_microsecond_count": nonzero_us_count,
        "parsed_nonzero_microsecond_pct": _pct(nonzero_us_count, int(valid_ts.shape[0])),
        "sorted_inter_arrival_seconds": _series_quantiles(inter_arrival),
    }


def _audit_amount(raw_amount: pd.Series, typed_amount: pd.Series) -> dict[str, Any]:
    """Audit numeric validity, extreme/small values, and amount percentiles."""
    unparseable_count = int((raw_amount.notna() & typed_amount.isna()).sum())
    finite_mask = typed_amount.notna() & np.isfinite(typed_amount.to_numpy(dtype=float))
    non_finite_count = int((typed_amount.notna() & ~finite_mask).sum())
    valid = typed_amount[finite_mask]
    n_valid = int(valid.shape[0])

    non_null_raw = raw_amount.dropna().astype(str).str.strip()
    dec_matches = non_null_raw.str.extract(DECIMAL_PLACES_RE)[0]
    dec_lengths = dec_matches.fillna("").str.len().value_counts().sort_index().to_dict()

    neg_count = int((valid < 0).sum())
    zero_count = int((valid == 0).sum())
    pos_count = int((valid > 0).sum())
    lt_1 = int((valid < 1.0).sum())
    lt_5 = int((valid < 5.0).sum())
    lte_5 = int((valid <= 5.0).sum())
    lt_10 = int((valid < 10.0).sum())

    return {
        "missing_count": int(raw_amount.isna().sum()),
        "unparseable_count": unparseable_count,
        "non_finite_count": non_finite_count,
        "valid_count": n_valid,
        "negative_count": neg_count,
        "negative_pct": _pct(neg_count, n_valid),
        "zero_count": zero_count,
        "zero_pct": _pct(zero_count, n_valid),
        "positive_count": pos_count,
        "positive_pct": _pct(pos_count, n_valid),
        "lt_1_count": lt_1,
        "lt_1_pct": _pct(lt_1, n_valid),
        "lt_5_count": lt_5,
        "lt_5_pct": _pct(lt_5, n_valid),
        "lte_5_count": lte_5,
        "lte_5_pct": _pct(lte_5, n_valid),
        "lt_10_count": lt_10,
        "lt_10_pct": _pct(lt_10, n_valid),
        "decimal_places_distribution": {str(int(k)): int(v) for k, v in dec_lengths.items()},
        "summary_stats": _series_quantiles(valid),
    }


def _audit_local_hour(
    raw_local_hour: pd.Series,
    parsed_ts: pd.Series,
    country: pd.Series,
) -> dict[str, Any]:
    """Compare ``local_hour`` against the UTC hour extracted from ``timestamp``."""
    numeric_hour = pd.to_numeric(raw_local_hour, errors="coerce")
    unparseable_count = int((raw_local_hour.notna() & numeric_hour.isna()).sum())
    non_null_hour = numeric_hour.dropna()
    non_integer_count = int((non_null_hour % 1 != 0).sum())
    out_of_range_count = int(((non_null_hour < 0) | (non_null_hour > 23)).sum())

    valid_mask = (
        numeric_hour.notna()
        & (numeric_hour % 1 == 0)
        & (numeric_hour >= 0)
        & (numeric_hour <= 23)
        & parsed_ts.notna()
    )
    local_h = numeric_hour[valid_mask].astype(int)
    utc_h = parsed_ts[valid_mask].dt.hour.astype(int)
    n_comparable = int(valid_mask.sum())

    exact_match = int((local_h == utc_h).sum())
    mismatch = n_comparable - exact_match

    diff_mod_24 = ((local_h - utc_h) % 24).value_counts().sort_index().to_dict()
    signed_diff = (((local_h - utc_h + 12) % 24) - 12).value_counts().sort_index().to_dict()

    comp_df = pd.DataFrame(
        {
            "country": country[valid_mask].fillna("<MISSING>").astype(str),
            "is_mismatch": (local_h != utc_h).to_numpy(),
            "signed_offset": (((local_h - utc_h + 12) % 24) - 12).to_numpy(),
        }
    )
    by_country: dict[str, Any] = {}
    for code, grp in comp_df.groupby("country", sort=True):
        cnt = int(grp.shape[0])
        mis = int(grp["is_mismatch"].sum())
        offsets = grp["signed_offset"].value_counts().sort_index().to_dict()
        by_country[str(code)] = {
            "comparable_rows": cnt,
            "exact_match_count": cnt - mis,
            "mismatch_count": mis,
            "mismatch_pct": _pct(mis, cnt),
            "signed_offset_counts": {str(int(k)): int(v) for k, v in offsets.items()},
        }

    return {
        "missing_count": int(raw_local_hour.isna().sum()),
        "unparseable_count": unparseable_count,
        "non_integer_count": non_integer_count,
        "out_of_range_count": out_of_range_count,
        "min_observed": float(non_null_hour.min()) if not non_null_hour.empty else None,
        "max_observed": float(non_null_hour.max()) if not non_null_hour.empty else None,
        "comparable_rows": n_comparable,
        "exact_match_count": exact_match,
        "exact_match_pct": _pct(exact_match, n_comparable),
        "mismatch_count": mismatch,
        "mismatch_pct": _pct(mismatch, n_comparable),
        "diff_mod_24_counts": {str(int(k)): int(v) for k, v in diff_mod_24.items()},
        "signed_offset_counts": {str(int(k)): int(v) for k, v in signed_diff.items()},
        "by_country": by_country,
    }


def _top_counter_records(
    counter: Counter[str],
    total: int,
    top_k: int = 20,
    key_name: str = "value",
) -> list[dict[str, Any]]:
    """Convert the top-k entries of a ``Counter`` into count/percentage dicts."""
    return [
        {key_name: key, "count": int(count), "pct": _pct(int(count), total)}
        for key, count in counter.most_common(top_k)
    ]


def _audit_ip_addresses(raw_ip: pd.Series, top_k: int = 20) -> dict[str, Any]:
    """Audit IP address validity, uniqueness, last octet, and /16 & /24 prefixes."""
    missing_count = int(raw_ip.isna().sum())
    non_null = raw_ip.dropna().astype(str).str.strip()
    n_non_null = int(non_null.shape[0])

    ipv4_count = 0
    ipv6_count = 0
    invalid_samples: list[str] = []
    invalid_count = 0
    private_count = 0
    loopback_count = 0
    reserved_count = 0
    multicast_count = 0

    ip_counter: Counter[str] = Counter()
    last_octet_counter: Counter[str] = Counter()
    prefix_16_counter: Counter[str] = Counter()
    prefix_24_counter: Counter[str] = Counter()

    for value in non_null:
        try:
            addr = ipaddress.ip_address(value)
        except ValueError:
            invalid_count += 1
            if len(invalid_samples) < 10:
                invalid_samples.append(value)
            continue

        normalized = str(addr)
        ip_counter[normalized] += 1
        if addr.is_private:
            private_count += 1
        if addr.is_loopback:
            loopback_count += 1
        if addr.is_reserved:
            reserved_count += 1
        if addr.is_multicast:
            multicast_count += 1

        if addr.version == 4:
            ipv4_count += 1
            octets = addr.packed
            last_octet_counter[str(octets[3])] += 1
            prefix_16_counter[f"{octets[0]}.{octets[1]}.0.0/16"] += 1
            prefix_24_counter[f"{octets[0]}.{octets[1]}.{octets[2]}.0/24"] += 1
        else:
            ipv6_count += 1

    valid_total = ipv4_count + ipv6_count
    repeated_ips = {ip: c for ip, c in ip_counter.items() if c > 1}
    repeated_ip_counter = Counter(repeated_ips)
    shared_p16 = sum(1 for c in prefix_16_counter.values() if c > 1)
    shared_p24 = sum(1 for c in prefix_24_counter.values() if c > 1)
    ip_freq_dist = Counter(ip_counter.values())

    full_last_octets: dict[str, int] | None = None
    if len(last_octet_counter) <= 30:
        ordered_octets = sorted(last_octet_counter.items(), key=lambda item: int(item[0]))
        full_last_octets = {str(k): int(v) for k, v in ordered_octets}

    return {
        "missing_count": missing_count,
        "non_null_count": n_non_null,
        "valid_count": valid_total,
        "ipv4_count": ipv4_count,
        "ipv6_count": ipv6_count,
        "invalid_count": invalid_count,
        "invalid_samples": invalid_samples,
        "unique_valid_ips": len(ip_counter),
        "unique_ratio_pct": _pct(len(ip_counter), valid_total),
        "repeated_ip_unique_keys": len(repeated_ips),
        "repeated_ip_extra_rows": sum(c - 1 for c in repeated_ips.values()),
        "ip_frequency_distribution": {str(k): int(v) for k, v in sorted(ip_freq_dist.items())},
        "top_repeated_ips": _top_counter_records(
            repeated_ip_counter, valid_total, top_k=top_k, key_name="ip_address"
        ),
        "flags": {
            "private_count": private_count,
            "loopback_count": loopback_count,
            "reserved_count": reserved_count,
            "multicast_count": multicast_count,
        },
        "ipv4_last_octet": {
            "unique_count": len(last_octet_counter),
            "top_values": _top_counter_records(
                last_octet_counter, ipv4_count, top_k=top_k, key_name="last_octet"
            ),
            "full_counts_if_le_30": full_last_octets,
        },
        "ipv4_prefix_16": {
            "unique_count": len(prefix_16_counter),
            "shared_prefix_count": shared_p16,
            "top_prefixes": _top_counter_records(
                prefix_16_counter, ipv4_count, top_k=top_k, key_name="prefix_16"
            ),
        },
        "ipv4_prefix_24": {
            "unique_count": len(prefix_24_counter),
            "shared_prefix_count": shared_p24,
            "top_prefixes": _top_counter_records(
                prefix_24_counter, ipv4_count, top_k=top_k, key_name="prefix_24"
            ),
        },
    }


def _audit_identifier(raw_series: pd.Series) -> dict[str, Any]:
    """Audit format, prefix/digit pattern, and numeric range of an ID column."""
    missing_count = int(raw_series.isna().sum())
    non_null = raw_series.dropna().astype(str)
    n_non_null = int(non_null.shape[0])
    whitespace_padded = int((non_null != non_null.str.strip()).sum())
    stripped = non_null.str.strip()

    length_dist = stripped.str.len().value_counts().sort_index().to_dict()
    patterns = stripped.str.replace(r"\d", "D", regex=True).value_counts().head(20).to_dict()

    prefixes: Counter[str] = Counter()
    digit_lengths: Counter[int] = Counter()
    numeric_values: list[int] = []
    leading_zeros = 0
    non_match_samples: list[str] = []
    non_match_count = 0

    for value in stripped:
        match = PREFIX_DIGITS_RE.match(value)
        if not match:
            non_match_count += 1
            if len(non_match_samples) < 10:
                non_match_samples.append(value)
            continue
        prefix, digits = match.group(1), match.group(2)
        prefixes[prefix] += 1
        digit_lengths[len(digits)] += 1
        if len(digits) > 1 and digits.startswith("0"):
            leading_zeros += 1
        numeric_values.append(int(digits))

    unique_ids = sorted(stripped.unique().tolist())
    numeric_summary: dict[str, Any]
    if numeric_values:
        num_min = min(numeric_values)
        num_max = max(numeric_values)
        num_span = num_max - num_min + 1
        num_unique = len(set(numeric_values))
        numeric_summary = {
            "min": num_min,
            "max": num_max,
            "span": num_span,
            "unique_count": num_unique,
            "id_space_density": num_unique / num_span if num_span > 0 else None,
            "has_leading_zeros_count": leading_zeros,
        }
    else:
        numeric_summary = {}

    match_count = n_non_null - non_match_count
    return {
        "missing_count": missing_count,
        "non_null_count": n_non_null,
        "unique_count": len(unique_ids),
        "whitespace_padded_count": whitespace_padded,
        "length_distribution": {str(int(k)): int(v) for k, v in length_dist.items()},
        "top_structural_patterns": {str(k): int(v) for k, v in patterns.items()},
        "prefix_digits_match_count": match_count,
        "prefix_digits_match_pct": _pct(match_count, n_non_null),
        "non_match_count": non_match_count,
        "non_match_samples": non_match_samples,
        "prefixes": dict(prefixes.most_common()),
        "digit_length_distribution": {
            str(int(k)): int(v) for k, v in sorted(digit_lengths.items())
        },
        "numeric_range": numeric_summary,
        "sample_min_sorted_ids": unique_ids[:5],
        "sample_max_sorted_ids": unique_ids[-5:],
    }


def run_data_quality_audit(loaded: LoadedTransactions, top_k: int) -> dict[str, Any]:
    """Run all data quality checks on raw and typed transaction tables."""
    raw_df = loaded.raw_df
    df = loaded.df
    n_rows, n_cols = int(raw_df.shape[0]), int(raw_df.shape[1])
    total_cells = n_rows * n_cols

    missing_per_col: dict[str, Any] = {}
    for col in raw_df.columns:
        miss = int(raw_df[col].isna().sum())
        missing_per_col[str(col)] = {"count": miss, "pct": _pct(miss, n_rows)}

    total_missing = int(raw_df.isna().sum().sum())
    rows_with_missing = int(raw_df.isna().any(axis=1).sum())

    dup_row_mask_keep_first = raw_df.duplicated(keep="first")
    dup_row_mask_all = raw_df.duplicated(keep=False)

    tx_id_counts = raw_df["transaction_id"].dropna().value_counts()
    dup_tx_ids = tx_id_counts[tx_id_counts > 1]

    inferred_preview = pd.read_csv(
        loaded.source_path,
        nrows=100,
        keep_default_na=False,
        na_values=list(EXPLICIT_NA_VALUES),
        encoding="utf-8",
    )

    return {
        "shape": {
            "rows": n_rows,
            "columns": n_cols,
            "column_names": [str(c) for c in raw_df.columns],
            "expected_columns_match": (
                len(loaded.missing_columns) == 0 and len(loaded.extra_columns) == 0
            ),
            "column_order_exact": loaded.column_order_exact,
            "missing_columns": list(loaded.missing_columns),
            "extra_columns": list(loaded.extra_columns),
        },
        "dtypes": {
            "inferred_from_csv_sample": {
                str(col): str(dtype) for col, dtype in inferred_preview.dtypes.items()
            },
            "typed_dataframe": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        },
        "missing_values": {
            "total_missing_cells": total_missing,
            "total_missing_pct": _pct(total_missing, total_cells),
            "rows_with_any_missing": rows_with_missing,
            "rows_with_any_missing_pct": _pct(rows_with_missing, n_rows),
            "per_column": missing_per_col,
        },
        "duplicates": {
            "duplicate_full_rows_extra": int(dup_row_mask_keep_first.sum()),
            "duplicate_full_rows_total_involved": int(dup_row_mask_all.sum()),
            "duplicate_transaction_id_unique_keys": int(dup_tx_ids.shape[0]),
            "duplicate_transaction_id_extra_rows": int((dup_tx_ids - 1).sum()),
            "duplicate_transaction_id_samples": [str(k) for k in dup_tx_ids.head(10).index],
        },
        "timestamp": _audit_timestamp(raw_df["timestamp"], df["timestamp"]),
        "amount": _audit_amount(raw_df["amount"], df["amount"]),
        "local_hour_vs_utc": _audit_local_hour(
            raw_df["local_hour"], df["timestamp"], raw_df["country"]
        ),
        "ip_address": _audit_ip_addresses(raw_df["ip_address"], top_k=top_k),
        "identifiers": {
            "transaction_id": _audit_identifier(raw_df["transaction_id"]),
            "user_id": _audit_identifier(raw_df["user_id"]),
            "device_id": _audit_identifier(raw_df["device_id"]),
        },
    }


def _categorical_distribution(series: pd.Series) -> list[dict[str, Any]]:
    """Compute sorted count and percentage distribution including missing values."""
    total = int(series.shape[0])
    counts = series.fillna("<MISSING>").astype(str).value_counts(dropna=False)
    return [
        {"value": str(key), "count": int(cnt), "pct": _pct(int(cnt), total)}
        for key, cnt in counts.items()
    ]


def _amount_baseline_table(
    df: pd.DataFrame,
    group_col: str,
    sort_by_key: bool = False,
) -> pd.DataFrame:
    """Compute descriptive amount statistics grouped by ``group_col``."""
    work = df[[group_col, "amount"]].copy()
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work[work["amount"].notna() & np.isfinite(work["amount"].to_numpy(dtype=float))]
    total_valid = int(work.shape[0])

    if not sort_by_key:
        work[group_col] = work[group_col].fillna("<MISSING>").astype(str)
    else:
        work = work[work[group_col].notna()]

    rows: list[dict[str, Any]] = []
    for key, grp in work.groupby(group_col, dropna=False, sort=sort_by_key):
        vals = grp["amount"]
        cnt = int(vals.shape[0])
        q25 = float(vals.quantile(0.25))
        median = float(vals.quantile(0.50))
        q75 = float(vals.quantile(0.75))
        rows.append(
            {
                group_col: key,
                "count": cnt,
                "share_pct": _pct(cnt, total_valid),
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if cnt > 1 else np.nan,
                "min": float(vals.min()),
                "q25": q25,
                "median": median,
                "q75": q75,
                "iqr": q75 - q25,
                "p95": float(vals.quantile(0.95)),
                "p99": float(vals.quantile(0.99)),
                "max": float(vals.max()),
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    if sort_by_key:
        return result.sort_values(by=group_col, ascending=True).reset_index(drop=True)
    return result.sort_values(by=["count", group_col], ascending=[False, True]).reset_index(
        drop=True
    )


def _entity_cardinality_metric(
    df: pd.DataFrame,
    entity_col: str,
    target_col: str | None = None,
    top_k: int = 15,
) -> tuple[pd.Series, dict[str, Any]]:
    """Compute entity count (or distinct target count) distribution and summary."""
    subset_cols = [entity_col] if target_col is None else [entity_col, target_col]
    valid = df[subset_cols].dropna(subset=[entity_col])
    if target_col is None:
        counts = valid.groupby(entity_col).size()
    else:
        counts = valid.groupby(entity_col)[target_col].nunique(dropna=True)

    counts = counts.astype(int)
    freq_dist = counts.value_counts().sort_index().to_dict()
    top_series = counts.sort_values(ascending=False).head(top_k)

    summary: dict[str, Any] = {
        "num_entities": int(counts.shape[0]),
        "mean": float(counts.mean()) if not counts.empty else None,
        "std": float(counts.std(ddof=1)) if counts.shape[0] > 1 else None,
        "min": int(counts.min()) if not counts.empty else None,
        "p50": float(counts.quantile(0.50)) if not counts.empty else None,
        "p90": float(counts.quantile(0.90)) if not counts.empty else None,
        "p95": float(counts.quantile(0.95)) if not counts.empty else None,
        "p99": float(counts.quantile(0.99)) if not counts.empty else None,
        "max": int(counts.max()) if not counts.empty else None,
        "entities_gt_1_count": int((counts > 1).sum()),
        "entities_gt_1_pct": _pct(int((counts > 1).sum()), int(counts.shape[0])),
        "entities_gt_2_count": int((counts > 2).sum()),
        "entities_gt_2_pct": _pct(int((counts > 2).sum()), int(counts.shape[0])),
        "frequency_distribution": {str(int(k)): int(v) for k, v in freq_dist.items()},
        "top_entities": [
            {entity_col: str(idx), "value": int(val)} for idx, val in top_series.items()
        ],
    }
    return counts, summary


def run_baseline_analysis(
    df: pd.DataFrame,
    top_k: int,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, pd.Series]]:
    """Compute behavioral baselines after sorting by UTC timestamp."""
    sorted_df = df.dropna(subset=["timestamp"]).sort_values("timestamp", kind="mergesort").copy()
    sorted_df["utc_hour"] = sorted_df["timestamp"].dt.hour.astype(int)
    sorted_df["utc_date"] = sorted_df["timestamp"].dt.strftime("%Y-%m-%d")
    sorted_df["utc_dow"] = sorted_df["timestamp"].dt.day_name()
    sorted_df["utc_dow_num"] = sorted_df["timestamp"].dt.dayofweek.astype(int)

    cat_dists = {
        col: _categorical_distribution(df[col])
        for col in ("currency", "merchant_category", "country")
    }

    by_category = _amount_baseline_table(df, "merchant_category", sort_by_key=False)
    by_country = _amount_baseline_table(df, "country", sort_by_key=False)
    by_utc_hour = _amount_baseline_table(sorted_df, "utc_hour", sort_by_key=True)
    by_local_hour = _amount_baseline_table(sorted_df, "local_hour", sort_by_key=True)

    entity_specs: tuple[tuple[str, str, str | None], ...] = (
        ("tx_per_user", "user_id", None),
        ("tx_per_device", "device_id", None),
        ("tx_per_ip", "ip_address", None),
        ("unique_users_per_device", "device_id", "user_id"),
        ("unique_devices_per_user", "user_id", "device_id"),
        ("unique_countries_per_user", "user_id", "country"),
        ("unique_users_per_ip", "ip_address", "user_id"),
    )
    entity_summaries: dict[str, Any] = {}
    entity_series: dict[str, pd.Series] = {}
    entity_table_rows: list[dict[str, Any]] = []

    for metric_name, entity_col, target_col in entity_specs:
        series, summary = _entity_cardinality_metric(df, entity_col, target_col, top_k=top_k)
        entity_series[metric_name] = series
        entity_summaries[metric_name] = summary
        entity_table_rows.append(
            {
                "metric": metric_name,
                "entity_column": entity_col,
                "target_column": target_col or "<row_count>",
                "num_entities": summary["num_entities"],
                "mean": summary["mean"],
                "std": summary["std"],
                "min": summary["min"],
                "p50": summary["p50"],
                "p95": summary["p95"],
                "p99": summary["p99"],
                "max": summary["max"],
                "entities_gt_1_count": summary["entities_gt_1_count"],
                "entities_gt_1_pct": summary["entities_gt_1_pct"],
            }
        )
    entity_summary_df = pd.DataFrame(entity_table_rows)

    daily_counts = (
        sorted_df.groupby("utc_date", sort=True)
        .agg(
            transaction_count=("transaction_id", "size"),
            total_amount=("amount", "sum"),
            median_amount=("amount", "median"),
            unique_users=("user_id", "nunique"),
            unique_devices=("device_id", "nunique"),
        )
        .reset_index()
    )

    all_hours = pd.Index(range(24), name="hour")
    utc_hour_counts = sorted_df["utc_hour"].value_counts().reindex(all_hours, fill_value=0)
    raw_local = pd.to_numeric(sorted_df["local_hour"], errors="coerce").dropna()
    valid_local = raw_local[(raw_local % 1 == 0) & (raw_local >= 0) & (raw_local <= 23)].astype(int)
    local_hour_counts = valid_local.value_counts().reindex(all_hours, fill_value=0)
    n_valid_local = int(valid_local.shape[0])

    hourly_volume_df = pd.DataFrame(
        {
            "hour": all_hours.to_numpy(),
            "utc_count": utc_hour_counts.to_numpy(dtype=int),
            "utc_pct": [_pct(int(c), int(sorted_df.shape[0])) for c in utc_hour_counts],
            "local_count": local_hour_counts.to_numpy(dtype=int),
            "local_pct": [_pct(int(c), n_valid_local) for c in local_hour_counts],
        }
    )

    dow_counts = (
        sorted_df.groupby(["utc_dow_num", "utc_dow"], sort=True)
        .size()
        .reset_index(name="transaction_count")
        .sort_values("utc_dow_num")
        .reset_index(drop=True)
    )

    baseline_dict: dict[str, Any] = {
        "categorical_distributions": cat_dists,
        "amount_by_merchant_category": to_json_safe(by_category.to_dict(orient="records")),
        "amount_by_country": to_json_safe(by_country.to_dict(orient="records")),
        "amount_by_utc_hour": to_json_safe(by_utc_hour.to_dict(orient="records")),
        "amount_by_local_hour": to_json_safe(by_local_hour.to_dict(orient="records")),
        "entity_cardinality": entity_summaries,
        "temporal_volume_utc": {
            "num_distinct_days": int(daily_counts.shape[0]),
            "daily_count_stats": _series_quantiles(daily_counts["transaction_count"]),
            "daily_counts": to_json_safe(daily_counts.to_dict(orient="records")),
            "hourly_utc_count_stats": _series_quantiles(hourly_volume_df["utc_count"]),
            "hourly_counts": to_json_safe(hourly_volume_df.to_dict(orient="records")),
            "day_of_week_counts": to_json_safe(dow_counts.to_dict(orient="records")),
        },
    }

    tables: dict[str, pd.DataFrame] = {
        "baseline_by_category.csv": by_category,
        "baseline_by_country.csv": by_country,
        "baseline_by_utc_hour.csv": by_utc_hour,
        "baseline_by_local_hour.csv": by_local_hour,
        "daily_volume_utc.csv": daily_counts,
        "hourly_volume_utc.csv": hourly_volume_df,
        "entity_cardinality_summary.csv": entity_summary_df,
    }
    return baseline_dict, tables, entity_series


def _plot_amount_distribution(df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    """Plot transaction amount distributions on linear and log10 scales."""
    amounts = pd.to_numeric(df["amount"], errors="coerce").dropna()
    amounts = amounts[np.isfinite(amounts.to_numpy(dtype=float))]
    pos_amounts = amounts[amounts > 0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    if not amounts.empty:
        axes[0].hist(
            amounts, bins=60, color=PRIMARY_COLOR, edgecolor="white", linewidth=0.35, alpha=0.88
        )
        median_val = float(amounts.median())
        p95_val = float(amounts.quantile(0.95))
        p99_val = float(amounts.quantile(0.99))
        ref_lines = (
            (median_val, "#111111", "-", 1.3, f"Median: {median_val:,.2f}"),
            (p95_val, SECONDARY_COLOR, "--", 1.3, f"P95: {p95_val:,.2f}"),
            (p99_val, "#B22222", ":", 1.5, f"P99: {p99_val:,.2f}"),
        )
        for val, color, style, lw, label in ref_lines:
            axes[0].axvline(val, color=color, linestyle=style, linewidth=lw, label=label)
        axes[0].legend(loc="upper right")
    else:
        ref_lines = ()
    axes[0].set_title("Transaction Amount (Linear Scale)")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Transaction Count")

    if not pos_amounts.empty:
        log_vals = np.log10(pos_amounts.to_numpy(dtype=float))
        axes[1].hist(
            log_vals, bins=60, color=TERTIARY_COLOR, edgecolor="white", linewidth=0.35, alpha=0.88
        )
        for val, color, style, lw, _ in ref_lines:
            if val > 0:
                axes[1].axvline(np.log10(val), color=color, linestyle=style, linewidth=lw)
        axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{10**x:g}"))
    axes[1].set_title(f"Positive Amount (Log10 Scale, n={len(pos_amounts):,})")
    axes[1].set_xlabel("Amount (log10-spaced ticks)")
    axes[1].set_ylabel("Transaction Count")

    fig.suptitle("Transaction Amount Distribution", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_amount_boxplots(df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    """Plot horizontal log-scale boxplots of amount by category and country."""
    valid = df[["amount", "merchant_category", "country"]].copy()
    valid["amount"] = pd.to_numeric(valid["amount"], errors="coerce")
    valid = valid[valid["amount"].notna() & (valid["amount"] > 0)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    specs = (
        (axes[0], "merchant_category", "Amount by Merchant Category (Log Scale)", PRIMARY_COLOR),
        (axes[1], "country", "Amount by Country (Log Scale)", SECONDARY_COLOR),
    )
    for ax, col, title, color in specs:
        series_col = valid[col].fillna("<MISSING>").astype(str)
        order = (
            valid.assign(_grp=series_col)
            .groupby("_grp")["amount"]
            .median()
            .sort_values(ascending=True)
            .index.tolist()
        )
        if not order:
            continue
        groups = [valid.loc[series_col == key, "amount"].to_numpy(dtype=float) for key in order]
        labels = [f"{key} (n={len(arr):,})" for key, arr in zip(order, groups, strict=True)]
        _horizontal_boxplot(ax, groups, labels, fill_color=color)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("Amount (positive values, log scale)")

    fig.suptitle("Amount Comparison Across Key Groups", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_temporal_volume(
    daily_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    out_path: Path,
    dpi: int,
) -> None:
    """Plot daily UTC transaction volume and hourly UTC vs local volume."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    x_days = np.arange(daily_df.shape[0])
    counts = daily_df["transaction_count"].to_numpy(dtype=float)
    axes[0].bar(x_days, counts, color=PRIMARY_COLOR, alpha=0.85, width=0.75)
    mean_daily = float(np.mean(counts)) if counts.size > 0 else 0.0
    axes[0].axhline(
        mean_daily,
        color=SECONDARY_COLOR,
        linestyle="--",
        linewidth=1.3,
        label=f"Mean: {mean_daily:.1f}/day",
    )
    if daily_df.shape[0] > 0:
        step = max(1, daily_df.shape[0] // 8)
        tick_idx = x_days[::step]
        axes[0].set_xticks(tick_idx)
        axes[0].set_xticklabels(
            daily_df["utc_date"].iloc[tick_idx].tolist(), rotation=35, ha="right"
        )
    axes[0].set_title("Daily Transaction Volume (UTC)")
    axes[0].set_xlabel("Date (UTC)")
    axes[0].set_ylabel("Transaction Count")
    axes[0].legend(loc="best")

    hours = hourly_df["hour"].to_numpy(dtype=int)
    width = 0.42
    axes[1].bar(
        hours - width / 2,
        hourly_df["utc_count"].to_numpy(dtype=int),
        width=width,
        color=PRIMARY_COLOR,
        alpha=0.88,
        label="UTC Hour",
    )
    axes[1].bar(
        hours + width / 2,
        hourly_df["local_count"].to_numpy(dtype=int),
        width=width,
        color=SECONDARY_COLOR,
        alpha=0.82,
        label="Local Hour",
    )
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].set_title("Hourly Transaction Volume (0-23)")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("Transaction Count")
    axes[1].legend(loc="best")

    fig.suptitle(
        "Temporal Distribution (Sorted by UTC Timestamp)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_entity_repetition(
    entity_series: dict[str, pd.Series],
    out_path: Path,
    dpi: int,
) -> None:
    """Plot frequency distributions for core user and device repetition metrics."""
    panels = (
        ("tx_per_user", "Transactions per User", "Transactions", PRIMARY_COLOR),
        ("tx_per_device", "Transactions per Device", "Transactions", PRIMARY_COLOR),
        ("unique_users_per_device", "Unique Users per Device", "Unique Users", SECONDARY_COLOR),
        ("unique_devices_per_user", "Unique Devices per User", "Unique Devices", TERTIARY_COLOR),
        (
            "unique_countries_per_user",
            "Unique Countries per User",
            "Unique Countries",
            NEUTRAL_COLOR,
        ),
        ("unique_users_per_ip", "Unique Users per IP", "Unique Users", "#6A4C93"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    flat_axes = axes.ravel()

    for ax, (key, title, xlabel, color) in zip(flat_axes, panels, strict=True):
        series = entity_series[key]
        freq = series.value_counts().sort_index()
        x_labels = [str(int(k)) for k in freq.index]
        y_vals = freq.to_numpy(dtype=int)
        if y_vals.size == 0:
            ax.set_title(title)
            continue
        positions = np.arange(len(x_labels))
        bars = ax.bar(positions, y_vals, color=color, alpha=0.88, width=0.72)

        if len(x_labels) <= 15:
            ax.set_xticks(positions)
            ax.set_xticklabels(x_labels)
            for bar, val in zip(bars, y_vals, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val,
                    f"{val:,}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        else:
            step = max(1, len(x_labels) // 10)
            ax.set_xticks(positions[::step])
            ax.set_xticklabels(x_labels[::step], rotation=35, ha="right")

        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Entity Count (log scale)")
        ax.set_ylim(bottom=0.8, top=max(float(y_vals.max()) * 2.2, 10.0))

    fig.suptitle(
        "Entity Repetition & Sharing Distributions",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_ip_and_hour_diagnostics(dq: dict[str, Any], out_path: Path, dpi: int) -> None:
    """Plot IPv4 last-octet concentration and local-minus-UTC hour offsets."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))

    top_octets = dq["ip_address"]["ipv4_last_octet"]["top_values"][:15]
    if top_octets:
        labels = [f".{row['last_octet']}" for row in top_octets][::-1]
        counts = [int(row["count"]) for row in top_octets][::-1]
        y_pos = np.arange(len(labels))
        axes[0].barh(y_pos, counts, color=PRIMARY_COLOR, alpha=0.88)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(labels)
        axes[0].set_xlabel("Transaction Count")
        axes[0].set_title("Top IPv4 Last Octets")

    signed_offsets = dq["local_hour_vs_utc"]["signed_offset_counts"]
    if signed_offsets:
        offsets = sorted(int(k) for k in signed_offsets)
        counts = [int(signed_offsets[str(k)]) for k in offsets]
        colors = [PRIMARY_COLOR if off == 0 else SECONDARY_COLOR for off in offsets]
        axes[1].bar(offsets, counts, color=colors, alpha=0.88, width=0.72)
        axes[1].set_xticks(offsets)
        axes[1].set_xlabel("Signed Offset: (local_hour - utc_hour) in [-12, 11]")
        axes[1].set_ylabel("Transaction Count")
        axes[1].set_title("Local Hour vs. UTC Hour Offset Distribution")

    fig.suptitle(
        "Data Quality Diagnostics: IPv4 Structure & Hour Alignment",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the EDA and data quality pipeline."""
    parser = argparse.ArgumentParser(
        description="Run data quality audit and baseline EDA on the transaction dataset."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/Snapp_Fraud_Risk_team_Task.csv",
        help="Path to input transaction CSV (default: data/raw/Snapp_Fraud_Risk_team_Task.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/eda",
        help="Directory for JSON, CSV, and PNG outputs (default: artifacts/eda).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Optional path to YAML config file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output PNG resolution in DPI (default: 300).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Maximum number of top items recorded in frequency tables (default: 20).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level: DEBUG, INFO, WARNING, ERROR (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Step 01 EDA and data quality workflow."""
    args = parse_args(argv)
    logger: logging.Logger = setup_logging(level=args.log_level, logger_name="eda_and_dq")

    config_path = resolve_path(args.config)
    config: dict[str, Any] = {}
    if config_path.is_file():
        config = load_yaml_config(config_path)
        logger.info("Loaded config from %s", config_path)
    else:
        logger.warning("Config file not found at %s; proceeding with CLI defaults.", config_path)

    input_path = resolve_path(args.input)
    output_dir = ensure_dir(resolve_path(args.output_dir))
    schema_cfg = config.get("schema") or {}
    expected_cols = tuple(schema_cfg.get("expected_columns", EXPECTED_COLUMNS))

    logger.info("Loading dataset from %s", input_path)
    loaded = load_transactions_csv(input_path, expected_columns=expected_cols)
    if loaded.missing_columns:
        raise ValueError(f"Input CSV is missing required columns: {loaded.missing_columns}")

    logger.info("Running data quality audit on %d rows x %d columns", *loaded.raw_df.shape)
    dq_results = run_data_quality_audit(loaded, top_k=args.top_k)

    logger.info("Computing behavioral baselines and temporal distributions")
    baseline_results, tables, entity_series = run_baseline_analysis(loaded.df, top_k=args.top_k)

    generated_files: list[str] = []
    for filename, table_df in tables.items():
        saved_path = save_csv(table_df, output_dir / filename, index=False, float_precision=6)
        generated_files.append(saved_path.name)
        logger.info("Saved table: %s (%d rows)", saved_path.name, table_df.shape[0])

    _configure_plot_style()
    figure_jobs = (
        ("01_amount_distribution.png", lambda p: _plot_amount_distribution(loaded.df, p, args.dpi)),
        (
            "02_amount_by_category_and_country.png",
            lambda p: _plot_amount_boxplots(loaded.df, p, args.dpi),
        ),
        (
            "03_temporal_volume_utc.png",
            lambda p: _plot_temporal_volume(
                tables["daily_volume_utc.csv"], tables["hourly_volume_utc.csv"], p, args.dpi
            ),
        ),
        (
            "04_entity_repetition_distributions.png",
            lambda p: _plot_entity_repetition(entity_series, p, args.dpi),
        ),
        (
            "05_ip_and_hour_diagnostics.png",
            lambda p: _plot_ip_and_hour_diagnostics(dq_results, p, args.dpi),
        ),
    )
    for filename, plot_fn in figure_jobs:
        fig_path = output_dir / filename
        plot_fn(fig_path)
        generated_files.append(filename)
        logger.info("Saved figure: %s (%d DPI)", filename, args.dpi)

    summary_filename = "eda_summary.json"
    generated_files.insert(0, summary_filename)

    summary_payload: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(tz=UTC).isoformat(),
            "script": "scripts/01_eda_and_dq.py",
            "input_file": str(input_path),
            "file_size_bytes": int(input_path.stat().st_size),
            "sha256": compute_file_sha256(input_path),
            "config_file": str(config_path) if config_path.is_file() else None,
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
        "data_quality": dq_results,
        "baseline": baseline_results,
        "generated_files": generated_files,
    }
    summary_path = save_json(summary_payload, output_dir / summary_filename, float_precision=6)
    logger.info("Saved summary JSON: %s (%d bytes)", summary_path.name, summary_path.stat().st_size)
    logger.info("Step 01 completed successfully. All outputs written to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
