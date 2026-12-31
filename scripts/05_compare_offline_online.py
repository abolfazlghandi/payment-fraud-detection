"""Step 05: Offline-vs-online parity comparison and final decisions validation.

This script performs two verification tasks:
1. Runs the online ``StreamingDetector`` over the UTC-sorted raw dataset and
   compares its outputs against ``artifacts/offline/decisions_offline.csv``
   (agreement matrix, agreement rate, Cohen's Kappa, score/reason parity, and
   categorized discrepancies). Saves results to ``artifacts/comparison/``.
   Optionally (enabled by default when ``--profile baseline``) also runs the
   ``adaptive`` profile as a secondary diagnostic to document drift-signal
   behavior on the offline dataset.
2. Strictly validates the offline decisions file and copies it to
   ``artifacts/decisions/decisions.csv`` (configurable via ``paths.decisions_dir``
   or ``--final-decisions``, only when all strict checks pass), re-validates the
   copied file, verifies SHA-256 integrity, and prints a clear PASS/FAIL report.
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import math
import platform
import shutil
import sys
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pandas as pd

from fraud_detection.config import AppConfig, load_config
from fraud_detection.io_utils import (
    compute_file_sha256,
    ensure_dir,
    load_transactions_csv,
    resolve_path,
    save_csv,
    save_json,
    setup_logging,
)
from fraud_detection.scoring import ScoringProfile
from fraud_detection.streaming import StreamingDetector

VALID_BOOL_STRINGS: frozenset[str] = frozenset({"True", "False"})
NULL_LIKE_TOKENS: frozenset[str] = frozenset({"", "nan", "na", "null", "none", "n/a"})
UTF16_BOMS: tuple[bytes, bytes] = (b"\xff\xfe", b"\xfe\xff")
UTF8_BOM: bytes = b"\xef\xbb\xbf"

DISCREPANCY_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "user_id",
    "device_id",
    "amount",
    "merchant_category",
    "country",
    "timestamp_utc",
    "direction",
    "offline_fraud",
    "online_fraud",
    "offline_risk_score",
    "online_risk_score",
    "score_diff",
    "offline_reasons",
    "online_reasons",
    "only_offline_reasons",
    "only_online_reasons",
    "offline_user_prior_same_amt_7d",
    "online_user_prior_same_amt_7d",
    "device_distinct_users_24h",
    "ip_distinct_users_24h",
    "online_amount_zscore",
    "is_out_of_order_event",
    "primary_discrepancy_reason",
    "reason_detail",
)


def _resolve_input_path(explicit: str | None, cfg: AppConfig, logger: logging.Logger) -> Path:
    """Resolve raw CSV input path using CLI override, config, or legacy fallback."""
    if explicit is not None:
        candidate = resolve_path(explicit)
        if not candidate.is_file():
            raise FileNotFoundError(f"Input CSV not found at: {candidate}")
        return candidate

    primary = resolve_path(cfg.paths.raw_data)
    if primary.is_file():
        return primary

    fallback = resolve_path("data/Snapp_Fraud_Risk_team_Task.csv")
    if fallback.is_file():
        logger.warning("Config raw_data not found at %s; using fallback %s.", primary, fallback)
        return fallback

    raise FileNotFoundError(
        f"Input CSV not found at '{primary}' or fallback '{fallback}'. "
        "Pass --input PATH explicitly."
    )


def _compute_cohens_kappa(
    both_true: int,
    both_false: int,
    only_offline_true: int,
    only_online_true: int,
) -> tuple[float | None, float | None, float | None]:
    """Return ``(agreement_rate, expected_agreement, cohens_kappa)``."""
    n = both_true + both_false + only_offline_true + only_online_true
    if n == 0:
        return None, None, None
    nf = float(n)
    p_o = float(both_true + both_false) / nf
    p_off_t = float(both_true + only_offline_true) / nf
    p_on_t = float(both_true + only_online_true) / nf
    p_e = (p_off_t * p_on_t) + ((1.0 - p_off_t) * (1.0 - p_on_t))
    denom = 1.0 - p_e
    if abs(denom) < 1e-15:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-15 else 0.0
    else:
        kappa = max(-1.0, min(1.0, (p_o - p_e) / denom))
    return p_o, p_e, kappa


def _kappa_interpretation(kappa: float | None) -> str:
    """Return a concise Landis-Koch interpretation label for Cohen's Kappa."""
    if kappa is None:
        return "undefined"
    if kappa >= 0.999999:
        return "exact_agreement"
    if kappa > 0.80:
        return "almost_perfect"
    if kappa > 0.60:
        return "substantial"
    if kappa > 0.40:
        return "moderate"
    if kappa > 0.20:
        return "fair"
    if kappa >= 0.0:
        return "slight"
    return "poor"


def _parse_reason_set(raw: Any) -> set[str]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return set()
    text = str(raw).strip()
    if not text or text == "<NONE>":
        return set()
    return {tok.strip() for tok in text.split("|") if tok.strip()}


def _to_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _to_optional_int(val: Any) -> int | None:
    fval = _to_optional_float(val)
    return round(fval) if fval is not None else None


def _run_streaming_on_sorted(
    sorted_csv_text: str,
    cfg: AppConfig,
    profile: ScoringProfile,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run ``StreamingDetector`` in-process on UTC-sorted raw CSV text."""
    quiet_logger = logging.getLogger(f"compare_stream_{profile}")
    quiet_logger.setLevel(logging.WARNING)
    detector = StreamingDetector(
        cfg,
        profile=profile,
        flush_every_n=1,
        logger=quiet_logger,
    )
    out_buf = io.StringIO()
    audit_buf = io.StringIO()
    metrics = detector.process_stream(
        io.StringIO(sorted_csv_text),
        out_buf,
        audit_stream=audit_buf,
    )
    out_buf.seek(0)
    audit_buf.seek(0)
    dec_df = pd.read_csv(out_buf, dtype=str, keep_default_na=False)
    audit_df = pd.read_csv(audit_buf, dtype=str, keep_default_na=False)
    return dec_df, audit_df, metrics


def _classify_discrepancy(row: Mapping[str, Any], profile: ScoringProfile) -> tuple[str, str]:
    """Infer the primary cause of an offline-vs-online decision discrepancy."""
    off_set = _parse_reason_set(row.get("offline_reasons"))
    on_set = _parse_reason_set(row.get("online_reasons"))
    only_off = sorted(off_set - on_set)
    only_on = sorted(on_set - off_set)

    has_s8_on = "S8_ONLINE_AMOUNT_ZSCORE" in only_on
    has_s9_on = "S9_SHARED_DEVICE_OR_IP" in only_on
    if has_s8_on and has_s9_on:
        return (
            "adaptive_online_zscore_and_shared_entity",
            "Adaptive profile fired both S8 (Welford z-score) and S9 (shared device/IP); "
            "neither signal exists in the offline baseline.",
        )
    if has_s9_on:
        dev_u = row.get("device_distinct_users_24h")
        ip_u = row.get("ip_distinct_users_24h")
        return (
            "adaptive_shared_entity_signal_s9",
            f"Adaptive S9 fired (device_distinct_users_24h={dev_u}, "
            f"ip_distinct_users_24h={ip_u}); disabled in offline baseline due to ID collisions.",
        )
    if has_s8_on:
        z_val = row.get("online_amount_zscore")
        return (
            "adaptive_online_zscore_signal_s8",
            f"Adaptive S8 fired (online_amount_zscore={z_val}); disabled in offline baseline.",
        )

    is_ooo = str(row.get("is_out_of_order_event", "")).strip() == "True"
    if is_ooo:
        return (
            "out_of_order_event_ordering",
            "Event arrived out of chronological order in the streaming pass.",
        )

    off_rep = _to_optional_int(row.get("offline_user_prior_same_amt_7d"))
    on_rep = _to_optional_int(row.get("online_user_prior_same_amt_7d"))
    if (
        off_rep is not None
        and on_rep is not None
        and on_rep < off_rep
        and "S2_EXACT_REPEAT_USER_AMOUNT" in only_off
    ):
        return (
            "state_window_ttl_or_lru_eviction",
            f"Online prior same-amount count ({on_rep}) < offline ({off_rep}), "
            "consistent with TTL expiration or LRU/per-entity state eviction.",
        )

    if any(sig in only_off for sig in ("S4_CARD_TEST_FOLLOWUP_24H", "S6_BURST_VELOCITY_SWITCH")):
        return (
            "causal_window_or_state_divergence",
            f"Historical signal(s) missed online: {only_off}.",
        )

    if (
        profile == "adaptive"
        and _to_optional_float(row.get("online_amount_zscore")) is None
        and only_off
    ):
        return (
            "warmup_online_stats_unavailable",
            "Online Welford statistics were still in warmup (z-score unavailable).",
        )

    off_score = _to_optional_float(row.get("offline_risk_score"))
    on_score = _to_optional_float(row.get("online_risk_score"))
    if off_score is not None and on_score is not None and abs(off_score - on_score) < 1e-9:
        return (
            "threshold_or_policy_override",
            f"Identical risk_score ({off_score}) mapped to different boolean decisions.",
        )

    return (
        "signal_divergence_other",
        f"only_offline={only_off or 'none'}; only_online={only_on or 'none'}.",
    )


def _sample_discrepancies(disc_df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    """Return up to ``max_rows`` discrepancies, stratified by primary reason."""
    if disc_df.empty:
        return pd.DataFrame(columns=list(DISCREPANCY_COLUMNS))
    if disc_df.shape[0] <= max_rows:
        return disc_df[list(DISCREPANCY_COLUMNS)].reset_index(drop=True)

    buckets: list[list[int]] = []
    for _, grp in disc_df.groupby("primary_discrepancy_reason", sort=True):
        ranked = grp.assign(_abs_diff=grp["score_diff"].abs().fillna(0.0)).sort_values(
            by=["_abs_diff", "timestamp_utc", "transaction_id"],
            ascending=[False, True, True],
        )
        buckets.append(ranked.index.tolist())

    selected: list[int] = []
    cursor = 0
    while len(selected) < max_rows:
        progressed = False
        for bucket in buckets:
            if cursor < len(bucket):
                selected.append(bucket[cursor])
                progressed = True
                if len(selected) >= max_rows:
                    break
        if not progressed:
            break
        cursor += 1

    return disc_df.loc[selected, list(DISCREPANCY_COLUMNS)].reset_index(drop=True)


def compare_profile(
    *,
    raw_meta_df: pd.DataFrame,
    offline_dec_df: pd.DataFrame,
    offline_audit_df: pd.DataFrame | None,
    online_dec_df: pd.DataFrame,
    online_audit_df: pd.DataFrame,
    online_metrics: dict[str, Any],
    profile: ScoringProfile,
    max_discrepancies: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare offline decisions against online decisions for one scoring profile."""
    off_small = offline_dec_df[["transaction_id", "fraud_suspected"]].rename(
        columns={"fraud_suspected": "offline_fraud_str"}
    )
    on_small = online_dec_df[["transaction_id", "fraud_suspected"]].rename(
        columns={"fraud_suspected": "online_fraud_str"}
    )
    merged = raw_meta_df.merge(off_small, on="transaction_id", how="inner", validate="one_to_one")
    merged = merged.merge(on_small, on="transaction_id", how="inner", validate="one_to_one")

    n_matched = int(merged.shape[0])
    off_ids = set(offline_dec_df["transaction_id"])
    on_ids = set(online_dec_df["transaction_id"])

    if offline_audit_df is not None:
        keep_off = [
            c
            for c in (
                "transaction_id",
                "risk_score",
                "triggered_reasons",
                "user_prior_same_amount_count_7d",
            )
            if c in offline_audit_df.columns
        ]
        off_aud = offline_audit_df[keep_off].rename(
            columns={
                "risk_score": "offline_risk_score",
                "triggered_reasons": "offline_reasons",
                "user_prior_same_amount_count_7d": "offline_user_prior_same_amt_7d",
            }
        )
        merged = merged.merge(off_aud, on="transaction_id", how="left", validate="one_to_one")
    else:
        merged["offline_risk_score"] = None
        merged["offline_reasons"] = ""
        merged["offline_user_prior_same_amt_7d"] = None

    keep_on = [
        c
        for c in (
            "transaction_id",
            "risk_score",
            "triggered_reasons",
            "user_prior_same_amount_count_7d",
            "device_distinct_users_24h",
            "ip_distinct_users_24h",
            "online_amount_zscore",
            "is_out_of_order_event",
        )
        if c in online_audit_df.columns
    ]
    on_aud = online_audit_df[keep_on].rename(
        columns={
            "risk_score": "online_risk_score",
            "triggered_reasons": "online_reasons",
            "user_prior_same_amount_count_7d": "online_user_prior_same_amt_7d",
        }
    )
    merged = merged.merge(on_aud, on="transaction_id", how="left", validate="one_to_one")

    off_bool = merged["offline_fraud_str"] == "True"
    on_bool = merged["online_fraud_str"] == "True"
    both_true = int((off_bool & on_bool).sum())
    both_false = int((~off_bool & ~on_bool).sum())
    only_offline_true = int((off_bool & ~on_bool).sum())
    only_online_true = int((~off_bool & on_bool).sum())
    discrepancy_count = only_offline_true + only_online_true

    agreement_rate, expected_agreement, kappa = _compute_cohens_kappa(
        both_true, both_false, only_offline_true, only_online_true
    )

    off_scores = pd.to_numeric(merged["offline_risk_score"], errors="coerce")
    on_scores = pd.to_numeric(merged["online_risk_score"], errors="coerce")
    both_scores_ok = off_scores.notna() & on_scores.notna()
    if int(both_scores_ok.sum()) > 0:
        diffs = (on_scores[both_scores_ok] - off_scores[both_scores_ok]).abs()
        exact_score_matches: int | None = int((diffs < 1e-9).sum())
        max_abs_score_diff: float | None = float(diffs.max())
    else:
        exact_score_matches = None
        max_abs_score_diff = None

    exact_reasons_matches: int | None = None
    if offline_audit_df is not None and "triggered_reasons" in offline_audit_df.columns:
        off_r_str = merged["offline_reasons"].fillna("").astype(str).str.strip()
        on_r_str = merged["online_reasons"].fillna("").astype(str).str.strip()
        exact_reasons_matches = int((off_r_str == on_r_str).sum())

    disc_mask = off_bool != on_bool
    disc_records: list[dict[str, Any]] = []
    reason_counter: Counter[str] = Counter()

    if discrepancy_count > 0:
        disc_sub = merged[disc_mask].copy()
        for rec in disc_sub.to_dict(orient="records"):
            srec: dict[str, Any] = {str(k): v for k, v in rec.items()}
            off_f = srec["offline_fraud_str"] == "True"
            on_f = srec["online_fraud_str"] == "True"
            off_sc = _to_optional_float(srec.get("offline_risk_score"))
            on_sc = _to_optional_float(srec.get("online_risk_score"))
            off_set = _parse_reason_set(srec.get("offline_reasons"))
            on_set = _parse_reason_set(srec.get("online_reasons"))
            primary_reason, detail = _classify_discrepancy(srec, profile)
            reason_counter[primary_reason] += 1
            disc_records.append(
                {
                    "transaction_id": str(srec["transaction_id"]),
                    "user_id": str(srec["user_id"]),
                    "device_id": str(srec["device_id"]),
                    "amount": _to_optional_float(srec["amount"]),
                    "merchant_category": str(srec["merchant_category"]),
                    "country": str(srec["country"]),
                    "timestamp_utc": str(srec["timestamp_utc"]),
                    "direction": "only_offline_true" if off_f else "only_online_true",
                    "offline_fraud": off_f,
                    "online_fraud": on_f,
                    "offline_risk_score": off_sc,
                    "online_risk_score": on_sc,
                    "score_diff": (
                        (on_sc - off_sc) if (on_sc is not None and off_sc is not None) else None
                    ),
                    "offline_reasons": "|".join(sorted(off_set)),
                    "online_reasons": "|".join(sorted(on_set)),
                    "only_offline_reasons": "|".join(sorted(off_set - on_set)),
                    "only_online_reasons": "|".join(sorted(on_set - off_set)),
                    "offline_user_prior_same_amt_7d": _to_optional_int(
                        srec.get("offline_user_prior_same_amt_7d")
                    ),
                    "online_user_prior_same_amt_7d": _to_optional_int(
                        srec.get("online_user_prior_same_amt_7d")
                    ),
                    "device_distinct_users_24h": _to_optional_int(
                        srec.get("device_distinct_users_24h")
                    ),
                    "ip_distinct_users_24h": _to_optional_int(srec.get("ip_distinct_users_24h")),
                    "online_amount_zscore": _to_optional_float(srec.get("online_amount_zscore")),
                    "is_out_of_order_event": str(srec.get("is_out_of_order_event", "")).strip()
                    == "True",
                    "primary_discrepancy_reason": primary_reason,
                    "reason_detail": detail,
                }
            )

    disc_df = (
        pd.DataFrame(disc_records, columns=list(DISCREPANCY_COLUMNS))
        if disc_records
        else pd.DataFrame(columns=list(DISCREPANCY_COLUMNS))
    )
    sampled_df = _sample_discrepancies(disc_df, max_rows=max_discrepancies)

    tp_meta = online_metrics.get("throughput", {})
    st_meta = online_metrics.get("state", {})
    sig_meta = online_metrics.get("signals", {})
    cfg_meta = online_metrics.get("config_summary", {})

    summary: dict[str, Any] = {
        "profile": profile,
        "normalization_mode": cfg_meta.get("normalization_mode"),
        "matched_transactions": n_matched,
        "offline_row_count": int(offline_dec_df.shape[0]),
        "online_row_count": int(online_dec_df.shape[0]),
        "missing_from_online_count": len(off_ids - on_ids),
        "extra_in_online_count": len(on_ids - off_ids),
        "agreement_matrix": {
            "both_true": both_true,
            "both_false": both_false,
            "only_offline_true": only_offline_true,
            "only_online_true": only_online_true,
        },
        "offline_flagged_count": both_true + only_offline_true,
        "online_flagged_count": both_true + only_online_true,
        "discrepancy_count": discrepancy_count,
        "discrepancy_rate_pct": (
            (discrepancy_count / n_matched) * 100.0 if n_matched > 0 else None
        ),
        "agreement_rate": agreement_rate,
        "agreement_rate_pct": (agreement_rate * 100.0) if agreement_rate is not None else None,
        "expected_chance_agreement": expected_agreement,
        "cohens_kappa": kappa,
        "cohens_kappa_interpretation": _kappa_interpretation(kappa),
        "score_and_reason_parity": {
            "offline_audit_available": offline_audit_df is not None,
            "exact_risk_score_matches": exact_score_matches,
            "max_abs_risk_score_diff": max_abs_score_diff,
            "exact_triggered_reasons_matches": exact_reasons_matches,
        },
        "discrepancy_reason_counts": dict(reason_counter.most_common()),
        "discrepancies_sample_rows_saved": int(sampled_df.shape[0]),
        "online_run_summary": {
            "malformed_rows": tp_meta.get("malformed_rows"),
            "processing_elapsed_seconds": tp_meta.get("processing_elapsed_seconds"),
            "throughput_tps": tp_meta.get("throughput_tps"),
            "out_of_order_events": st_meta.get("out_of_order_events"),
            "evictions_ttl_total": st_meta.get("evictions_ttl", {}).get("total"),
            "evictions_lru_total": st_meta.get("evictions_lru", {}).get("total"),
            "per_signal_counts": sig_meta.get("per_signal_counts"),
        },
    }
    return summary, sampled_df


def validate_decisions_file(
    file_path: Path,
    expected_ids: list[str],
    expected_row_count: int,
) -> dict[str, Any]:
    """Run strict schema, encoding, uniqueness, boolean, and ID-set checks."""
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str, *, strict: bool = True) -> None:
        checks.append({"check": name, "passed": passed, "strict": strict, "detail": detail})

    if not file_path.is_file():
        _add("file_exists_and_non_empty", False, f"File does not exist: {file_path}")
        return {"file": str(file_path), "passed": False, "checks": checks, "summary": {}}

    raw_bytes = file_path.read_bytes()
    size_bytes = len(raw_bytes)
    _add(
        "file_exists_and_non_empty",
        size_bytes > 0,
        f"size_bytes={size_bytes}",
    )
    if size_bytes == 0:
        return {"file": str(file_path), "passed": False, "checks": checks, "summary": {}}

    has_utf16_bom = raw_bytes.startswith(UTF16_BOMS)
    has_utf8_bom = raw_bytes.startswith(UTF8_BOM)
    text: str | None = None
    decode_err = ""
    if not has_utf16_bom:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            decode_err = str(exc)

    utf8_ok = (not has_utf16_bom) and (not has_utf8_bom) and (text is not None)
    _add(
        "valid_utf8_no_bom",
        utf8_ok,
        (
            "Valid UTF-8 without BOM"
            if utf8_ok
            else f"utf16_bom={has_utf16_bom}, utf8_bom={has_utf8_bom}, err={decode_err}"
        ),
    )
    if text is None:
        return {"file": str(file_path), "passed": False, "checks": checks, "summary": {}}

    crlf_count = raw_bytes.count(b"\r\n")
    lf_only_count = raw_bytes.count(b"\n") - crlf_count
    if crlf_count == 0 and lf_only_count > 0:
        le_kind = "LF"
    elif lf_only_count == 0 and crlf_count > 0:
        le_kind = "CRLF"
    elif crlf_count > 0 and lf_only_count > 0:
        le_kind = "MIXED"
    else:
        le_kind = "NONE"

    raw_lines = text.splitlines()
    # Check for any empty/blank lines inside the file (excluding a single trailing newline).
    blank_line_nums = [i + 1 for i, line in enumerate(raw_lines) if line == ""]
    header_line = raw_lines[0] if raw_lines else ""
    header_ok = header_line == "transaction_id,fraud_suspected"
    _add(
        "exact_header",
        header_ok,
        f"observed={header_line!r}, expected='transaction_id,fraud_suspected'",
    )

    bad_col_rows: list[int] = []
    missing_rows: list[int] = []
    bad_bool_samples: list[str] = []
    file_ids: list[str] = []
    bool_values: list[str] = []

    data_lines = raw_lines[1:]
    for idx, line in enumerate(data_lines, start=2):
        if line == "":
            continue
        parsed = next(csv.reader([line]))
        if len(parsed) != 2:
            bad_col_rows.append(idx)
            continue
        tx_id, flag_val = parsed[0], parsed[1]
        if (
            tx_id != tx_id.strip()
            or flag_val != flag_val.strip()
            or tx_id.lower() in NULL_LIKE_TOKENS
            or flag_val.lower() in NULL_LIKE_TOKENS
        ):
            missing_rows.append(idx)
        if flag_val not in VALID_BOOL_STRINGS and len(bad_bool_samples) < 10:
            bad_bool_samples.append(f"line {idx}: {flag_val!r}")
        file_ids.append(tx_id)
        bool_values.append(flag_val)

    col_ok = (len(bad_col_rows) == 0) and (len(blank_line_nums) == 0)
    _add(
        "exact_two_columns_no_blank_lines",
        col_ok,
        f"bad_col_rows={len(bad_col_rows)} (sample={bad_col_rows[:5]}), "
        f"blank_lines={len(blank_line_nums)}",
    )

    n_rows = len(file_ids)
    target_n = len(expected_ids)
    count_ok = (n_rows == expected_row_count) and (n_rows == target_n)
    _add(
        "exact_row_count",
        count_ok,
        f"observed={n_rows}, expected_config={expected_row_count}, input_rows={target_n}",
    )

    _add(
        "no_missing_or_nan_values",
        len(missing_rows) == 0,
        f"invalid_or_whitespace_rows={len(missing_rows)} (sample={missing_rows[:5]})",
    )

    id_counts = Counter(file_ids)
    dup_ids = [tid for tid, cnt in id_counts.items() if cnt > 1]
    _add(
        "no_duplicate_transaction_ids",
        len(dup_ids) == 0,
        f"duplicate_id_count={len(dup_ids)} (sample={dup_ids[:5]})",
    )

    bad_bool_total = sum(1 for v in bool_values if v not in VALID_BOOL_STRINGS)
    _add(
        "exact_boolean_strings",
        bad_bool_total == 0,
        (
            "All values strictly in {'True', 'False'}"
            if bad_bool_total == 0
            else f"invalid_count={bad_bool_total}, sample={bad_bool_samples[:5]}"
        ),
    )

    exp_set = set(expected_ids)
    obs_set = set(file_ids)
    missing_ids = sorted(exp_set - obs_set)
    extra_ids = sorted(obs_set - exp_set)
    set_ok = (len(missing_ids) == 0) and (len(extra_ids) == 0)
    _add(
        "exact_transaction_id_set_match",
        set_ok,
        f"missing_ids={len(missing_ids)} (sample={missing_ids[:5]}), "
        f"extra_ids={len(extra_ids)} (sample={extra_ids[:5]})",
    )

    order_ok = file_ids == expected_ids
    _add(
        "matches_input_row_order",
        order_ok,
        "Exact original CSV row order preserved" if order_ok else "Row order differs from input",
        strict=False,
    )
    _add(
        "line_endings_info",
        le_kind == "LF",
        f"line_endings={le_kind} (lf_only={lf_only_count}, crlf={crlf_count})",
        strict=False,
    )

    flagged = sum(1 for v in bool_values if v == "True")
    unflagged = sum(1 for v in bool_values if v == "False")
    passed = all(c["passed"] for c in checks if c["strict"])

    return {
        "file": str(file_path),
        "passed": passed,
        "checks": checks,
        "summary": {
            "file_size_bytes": size_bytes,
            "sha256": compute_file_sha256(file_path),
            "data_rows": n_rows,
            "unique_transaction_ids": len(obs_set),
            "flagged_count": flagged,
            "unflagged_count": unflagged,
            "flagged_rate_pct": (flagged / n_rows) * 100.0 if n_rows > 0 else None,
            "line_endings": le_kind,
            "matches_input_row_order": order_ok,
        },
    }


def _print_validation_report(
    title: str, report: dict[str, Any], stream: TextIO = sys.stdout
) -> None:
    """Print a crisp PASS/FAIL validation report."""
    stream.write(f"\n=== {title} ===\n")
    stream.write(f"File: {report['file']}\n")
    for item in report["checks"]:
        if item["strict"]:
            tag = "PASS" if item["passed"] else "FAIL"
        else:
            tag = "PASS" if item["passed"] else "INFO"
        stream.write(f"  [{tag}] {item['check']}: {item['detail']}\n")
    overall = "PASS" if report["passed"] else "FAIL"
    stream.write(f"OVERALL ({title}): {overall}\n")


def _print_comparison_summary(comp: dict[str, Any], stream: TextIO = sys.stdout) -> None:
    """Print a compact summary of the offline-vs-online agreement table."""
    mat = comp["agreement_matrix"]
    agr_pct = comp["agreement_rate_pct"]
    kappa = comp["cohens_kappa"]
    agr_str = f"{agr_pct:.4f}%" if agr_pct is not None else "N/A"
    kap_str = f"{kappa:.6f}" if kappa is not None else "N/A"
    stream.write(f"\n=== Offline vs. Online Comparison (profile={comp['profile']}) ===\n")
    stream.write(
        f"  Matched: {comp['matched_transactions']} | "
        f"both_true={mat['both_true']}, both_false={mat['both_false']}, "
        f"only_offline_true={mat['only_offline_true']}, "
        f"only_online_true={mat['only_online_true']}\n"
    )
    stream.write(
        f"  Agreement: {agr_str} | Cohen's Kappa: {kap_str} "
        f"({comp['cohens_kappa_interpretation']}) | Discrepancies: {comp['discrepancy_count']}\n"
    )
    if comp["discrepancy_reason_counts"]:
        stream.write(f"  Reasons: {comp['discrepancy_reason_counts']}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Step 05 comparison and validation."""
    parser = argparse.ArgumentParser(
        description="Compare offline vs. online streaming decisions and validate decisions.csv."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to raw input CSV (default: paths.raw_data from config).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to validated YAML config (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--offline-decisions",
        type=str,
        default=None,
        help="Path to offline decisions CSV (default: paths.batch_decisions_file from config).",
    )
    parser.add_argument(
        "--offline-audit",
        type=str,
        default=None,
        help="Optional offline scored_transactions.csv (default: paths.batch_audit_file).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/comparison",
        help="Directory for comparison outputs (default: artifacts/comparison).",
    )
    parser.add_argument(
        "--final-decisions",
        type=str,
        default=None,
        help=(
            "Destination path for final validated decisions CSV "
            "(default: <paths.decisions_dir>/decisions.csv)."
        ),
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=("baseline", "adaptive"),
        default="baseline",
        help="Primary streaming profile to compare against offline (default: baseline).",
    )
    parser.add_argument(
        "--no-adaptive-diagnostic",
        action="store_true",
        help="Skip secondary adaptive-profile diagnostic when --profile is baseline.",
    )
    parser.add_argument(
        "--max-discrepancies",
        type=int,
        default=200,
        help="Maximum discrepancy rows saved to discrepancies_sample.csv (default: 200).",
    )
    parser.add_argument(
        "--expected-rows",
        type=int,
        default=None,
        help="Override expected row count for validation (default: eda.expected_row_count).",
    )
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="Do not copy offline decisions to --final-decisions; only validate existing files.",
    )
    parser.add_argument(
        "--fail-on-discrepancy",
        action="store_true",
        help="Exit with code 1 if the primary offline-vs-online comparison has any discrepancy.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Step 05 comparison and strict final-file validation."""
    args = parse_args(argv)
    logger = setup_logging(level=args.log_level, logger_name="compare_offline_online")

    cfg_path = resolve_path(args.config)
    cfg = load_config(cfg_path)
    in_path = _resolve_input_path(args.input, cfg, logger)
    off_dec_path = resolve_path(
        args.offline_decisions
        if args.offline_decisions is not None
        else cfg.paths.batch_decisions_file
    )
    off_aud_path = resolve_path(
        args.offline_audit if args.offline_audit is not None else cfg.paths.batch_audit_file
    )
    out_dir = ensure_dir(resolve_path(args.output_dir))
    final_dec_path = resolve_path(
        args.final_decisions
        if args.final_decisions is not None
        else Path(cfg.paths.decisions_dir) / "decisions.csv"
    )

    loaded = load_transactions_csv(in_path, expected_columns=cfg.schema_cfg.expected_columns)
    if loaded.missing_columns:
        raise ValueError(f"Input CSV is missing required columns: {loaded.missing_columns}")
    if loaded.df["timestamp"].isna().any():
        raise ValueError("Input CSV contains null/unparseable timestamp values.")

    expected_ids = loaded.df["transaction_id"].astype(str).tolist()
    expected_n = (
        int(args.expected_rows)
        if args.expected_rows is not None
        else int(cfg.eda.expected_row_count)
    )

    # Sort raw CSV rows identically to Step 03 (UTC timestamp, transaction_id).
    sort_order = (
        loaded.df.assign(_orig_idx=np.arange(loaded.df.shape[0], dtype=np.int64))
        .sort_values(by=["timestamp", "transaction_id"], kind="mergesort")["_orig_idx"]
        .to_numpy(dtype=np.int64)
    )
    sorted_raw_df = loaded.raw_df.iloc[sort_order].reset_index(drop=True)
    sorted_csv_buf = io.StringIO()
    sorted_raw_df.to_csv(sorted_csv_buf, index=False, lineterminator="\n")
    sorted_csv_text = sorted_csv_buf.getvalue()

    raw_meta_df = loaded.df[
        ["transaction_id", "user_id", "device_id", "amount", "merchant_category", "country"]
    ].copy()
    raw_meta_df["transaction_id"] = raw_meta_df["transaction_id"].astype(str)
    raw_meta_df["timestamp_utc"] = loaded.df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")

    # 1. Validate source offline decisions file before comparison/copy.
    source_validation = validate_decisions_file(off_dec_path, expected_ids, expected_n)
    _print_validation_report("Source Offline Decisions", source_validation)
    if not source_validation["passed"]:
        logger.error("Source offline decisions failed validation; aborting copy.")
        save_json(
            {"source_validation": source_validation, "final_validation": None},
            out_dir / "offline_vs_online.json",
        )
        return 1

    off_dec_df = pd.read_csv(off_dec_path, dtype=str, keep_default_na=False)
    off_aud_df: pd.DataFrame | None = None
    if off_aud_path.is_file():
        off_aud_df = pd.read_csv(off_aud_path, dtype=str, keep_default_na=False)
    else:
        logger.warning("Offline audit CSV not found at %s; score parity skipped.", off_aud_path)

    primary_profile: ScoringProfile = "adaptive" if args.profile == "adaptive" else "baseline"
    logger.info(
        "Running StreamingDetector (profile=%s) on %d UTC-sorted rows",
        primary_profile,
        len(expected_ids),
    )
    on_dec_df, on_aud_df, on_metrics = _run_streaming_on_sorted(
        sorted_csv_text, cfg, primary_profile
    )
    primary_comp, primary_disc_df = compare_profile(
        raw_meta_df=raw_meta_df,
        offline_dec_df=off_dec_df,
        offline_audit_df=off_aud_df,
        online_dec_df=on_dec_df,
        online_audit_df=on_aud_df,
        online_metrics=on_metrics,
        profile=primary_profile,
        max_discrepancies=args.max_discrepancies,
    )
    save_csv(primary_disc_df, out_dir / "discrepancies_sample.csv", index=False)
    _print_comparison_summary(primary_comp)

    adaptive_diag: dict[str, Any] | None = None
    if primary_profile == "baseline" and not args.no_adaptive_diagnostic:
        logger.info("Running secondary adaptive-profile diagnostic on offline dataset")
        ad_dec_df, ad_aud_df, ad_metrics = _run_streaming_on_sorted(
            sorted_csv_text, cfg, "adaptive"
        )
        adaptive_diag, ad_disc_df = compare_profile(
            raw_meta_df=raw_meta_df,
            offline_dec_df=off_dec_df,
            offline_audit_df=off_aud_df,
            online_dec_df=ad_dec_df,
            online_audit_df=ad_aud_df,
            online_metrics=ad_metrics,
            profile="adaptive",
            max_discrepancies=args.max_discrepancies,
        )
        save_csv(ad_disc_df, out_dir / "discrepancies_adaptive_sample.csv", index=False)
        _print_comparison_summary(adaptive_diag)

    # 2. Copy to final decisions.csv (unless --no-copy) and strictly validate destination.
    copied = False
    sha_match: bool | None = None
    if not args.no_copy:
        if off_dec_path.resolve() == final_dec_path.resolve():
            copied = False
            sha_match = True
            logger.info("Source and final decisions paths are identical; skipping copy.")
        else:
            ensure_dir(final_dec_path.parent)
            shutil.copyfile(off_dec_path, final_dec_path)
            copied = True
            sha_match = compute_file_sha256(off_dec_path) == compute_file_sha256(final_dec_path)
            logger.info(
                "Copied validated decisions to %s (sha256_match=%s)", final_dec_path, sha_match
            )

    final_validation: dict[str, Any] | None = None
    if final_dec_path.is_file():
        final_validation = validate_decisions_file(final_dec_path, expected_ids, expected_n)
        _print_validation_report("Final decisions.csv", final_validation)
        if copied and sha_match is False:
            final_validation["passed"] = False
            final_validation["checks"].append(
                {
                    "check": "sha256_matches_source",
                    "passed": False,
                    "strict": True,
                    "detail": "Copied decisions.csv SHA-256 differs from source.",
                }
            )
    elif not args.no_copy:
        logger.error("Expected copied file at %s, but it does not exist.", final_dec_path)
        return 1

    payload: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(tz=UTC).isoformat(),
            "script": "scripts/05_compare_offline_online.py",
            "input_file": str(in_path),
            "input_sha256": compute_file_sha256(in_path),
            "offline_decisions_file": str(off_dec_path),
            "offline_audit_file": str(off_aud_path) if off_aud_df is not None else None,
            "final_decisions_file": str(final_dec_path),
            "config_file": str(cfg_path),
            "python_version": platform.python_version(),
        },
        "primary_comparison": primary_comp,
        "adaptive_diagnostic": adaptive_diag,
        "validation": {
            "source_offline_decisions": source_validation,
            "copied_to_final": copied,
            "sha256_matches_source": sha_match,
            "final_decisions": final_validation,
        },
        "generated_files": [
            "offline_vs_online.json",
            "discrepancies_sample.csv",
            *(["discrepancies_adaptive_sample.csv"] if adaptive_diag is not None else []),
        ],
    }
    save_json(payload, out_dir / "offline_vs_online.json", float_precision=6)

    val_ok = source_validation["passed"] and (
        final_validation["passed"] if final_validation is not None else True
    )
    disc_ok = (primary_comp["discrepancy_count"] == 0) if args.fail_on_discrepancy else True
    return 0 if (val_ok and disc_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
