"""End-to-end tests for the online streaming detector (StringIO and CLI subprocess)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fraud_detection.config import AppConfig, load_config
from fraud_detection.io_utils import EXPECTED_COLUMNS
from fraud_detection.streaming import StreamingDetector

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"
HEADER = ",".join(EXPECTED_COLUMNS)


def _reject_nan_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant encountered: {token}")


@pytest.fixture(scope="module")
def app_cfg() -> AppConfig:
    """Load validated repository configuration once per module."""
    return load_config(CONFIG_PATH)


def test_streaming_stringio_decisions_and_schema_drift(app_cfg: AppConfig) -> None:
    """StreamingDetector emits exact header, True/False flags, and drift telemetry."""
    rows = [
        HEADER,
        "TX1,U1,45.00,USD,2025-08-05 10:00:00.123456,electronics,US,10.0.0.1,D1,10",
        "TX2,U2,0.99,USD,2025-08-05 10:01:00,travel,ZZ,10.0.0.2,D2,10",
        "TX3,U2,0.99,USD,2025-08-06 10:01:00,restaurants,US,10.0.0.3,D3,10",
        "TX4,U3,999.99,USD,2025-08-06 10:02:00.500000,digital_goods,UK,10.0.0.4,D4,10",
        "TX5,U4,600.00,USD,2025-08-06 10:03:00,groceries,CA,10.0.0.5,D5,10",
        "TX6,U5,12.34,EUR,2025-08-06 10:04:00Z,jewelry,DE,10.0.0.6,D6,10",
    ]
    in_buf = io.StringIO("\n".join(rows) + "\n")
    out_buf = io.StringIO()

    detector = StreamingDetector(app_cfg, flush_every_n=1)
    metrics = detector.process_stream(in_buf, out_buf)

    out_lines = out_buf.getvalue().splitlines()
    assert out_lines == [
        "transaction_id,fraud_suspected",
        "TX1,False",
        "TX2,True",
        "TX3,True",
        "TX4,True",
        "TX5,False",
        "TX6,False",
    ]
    assert metrics["throughput"]["decisions_produced"] == 6
    assert metrics["throughput"]["flagged_count"] == 3
    assert metrics["throughput"]["malformed_rows"] == 0
    assert metrics["schema_drift"]["timestamps_with_microseconds"] == 2
    assert metrics["schema_drift"]["timestamps_without_microseconds"] == 4
    assert metrics["schema_drift"]["unseen_category_rows"] == 2
    assert metrics["schema_drift"]["unseen_categories_top"] == {"travel": 1, "restaurants": 1}
    assert metrics["schema_drift"]["unseen_countries_top"] == {"ZZ": 1}
    assert metrics["schema_drift"]["unseen_currencies_top"] == {"EUR": 1}


def test_streaming_handles_malformed_rows_bom_and_duplicate_header(app_cfg: AppConfig) -> None:
    """Malformed rows are skipped without crashing while valid rows still emit."""
    messy = (
        f"\ufeff{HEADER}\n"
        "\n"
        "TX1,U1,12.50,USD,2025-08-05 10:00:00,travel,ZZ,10.0.0.1,D1,10\n"
        "short,row,only\n"
        ",U2,10.00,USD,2025-08-05 10:01:00,groceries,US,10.0.0.2,D2,10\n"
        "TX3,,10.00,USD,2025-08-05 10:02:00,groceries,US,10.0.0.3,D3,10\n"
        "TX4,U4,10.00,USD,2025-08-05 10:03:00,groceries,US,10.0.0.4,,10\n"
        "TX5,U5,abc,USD,2025-08-05 10:04:00,groceries,US,10.0.0.5,D5,10\n"
        "TX6,U6,NaN,USD,2025-08-05 10:05:00,groceries,US,10.0.0.6,D6,10\n"
        "TX7,U7,inf,USD,2025-08-05 10:06:00,groceries,US,10.0.0.7,D7,10\n"
        "TX8,U8,20.00,USD,bad_timestamp,groceries,US,10.0.0.8,D8,10\n"
        f"{HEADER}\n"
        "TX9,U9,999.99,USD,2025-08-05 10:07:00,jewelry,US,10.0.0.9,D9,10\n"
    )
    out_buf = io.StringIO()
    metrics = StreamingDetector(app_cfg).process_stream(io.StringIO(messy), out_buf)

    assert out_buf.getvalue().splitlines() == [
        "transaction_id,fraud_suspected",
        "TX1,False",
        "TX9,True",
    ]
    assert metrics["throughput"]["malformed_rows"] == 8
    assert metrics["throughput"]["duplicate_header_rows"] == 1
    assert metrics["throughput"]["decisions_produced"] == 2


def test_streaming_adaptive_profile_flags_drift_outlier_and_shared_device(
    app_cfg: AppConfig,
) -> None:
    """Adaptive profile detects unseen-category outliers and shared devices."""
    rng = np.random.default_rng(123)
    cats = ["travel", "restaurants"]
    lines = [HEADER]
    for i in range(150):
        amt = float(rng.uniform(50.0, 200.0))
        sec = i % 60
        minute = (i // 60) % 60
        lines.append(
            f"TX{i:04d},U{i},{amt:.2f},USD,2025-08-11 08:{minute:02d}:{sec:02d},"
            f"{cats[i % 2]},US,10.0.0.{i % 250},D{i},8"
        )
    # Two injected events sharing DEV_RING with extreme amounts.
    lines.append("TX_INJ1,U_A,560.00,USD,2025-08-11 08:05:00,travel,US,10.9.9.1,DEV_RING,8")
    lines.append("TX_INJ2,U_B,420.00,USD,2025-08-11 08:05:05,restaurants,US,10.9.9.1,DEV_RING,8")
    payload = "\n".join(lines) + "\n"

    out_base = io.StringIO()
    m_base = StreamingDetector(app_cfg, profile="baseline").process_stream(
        io.StringIO(payload), out_base
    )
    assert m_base["throughput"]["flagged_count"] == 0

    out_adap = io.StringIO()
    m_adap = StreamingDetector(app_cfg, profile="adaptive").process_stream(
        io.StringIO(payload), out_adap
    )
    flagged_ids = {
        line.split(",")[0]
        for line in out_adap.getvalue().splitlines()[1:]
        if line.endswith(",True")
    }
    assert flagged_ids == {"TX_INJ1", "TX_INJ2"}
    assert m_adap["config_summary"]["profile"] == "adaptive"
    assert m_adap["config_summary"]["normalization_mode"] == "online_welford"
    assert m_adap["signals"]["per_signal_counts"]["S8_ONLINE_AMOUNT_ZSCORE"] == 2
    assert m_adap["signals"]["per_signal_counts"]["S9_SHARED_DEVICE_OR_IP"] == 1


def test_streaming_empty_input_and_invalid_header(app_cfg: AppConfig) -> None:
    """Empty stream emits only header; invalid header fails before writing stdout."""
    out_empty = io.StringIO()
    metrics = StreamingDetector(app_cfg).process_stream(io.StringIO(""), out_empty)
    assert out_empty.getvalue() == "transaction_id,fraud_suspected\n"
    assert metrics["throughput"]["decisions_produced"] == 0

    out_bad = io.StringIO()
    with pytest.raises(ValueError, match="missing required columns"):
        StreamingDetector(app_cfg).process_stream(
            io.StringIO("transaction_id,amount\nTX1,10.0\n"), out_bad
        )
    assert out_bad.getvalue() == ""


def test_streaming_reordered_columns_and_audit_output(app_cfg: AppConfig) -> None:
    """Detector resolves columns by name regardless of order and populates audit CSV."""
    csv_text = (
        "amount,transaction_id,country,user_id,device_id,currency,timestamp,"
        "merchant_category,ip_address,local_hour\n"
        "999.99,TX_REV,US,U1,D1,USD,2025-08-05 12:00:00,digital_goods,10.0.0.1,12\n"
    )
    out_buf = io.StringIO()
    audit_buf = io.StringIO()
    StreamingDetector(app_cfg, profile="adaptive").process_stream(
        io.StringIO(csv_text), out_buf, audit_stream=audit_buf
    )
    assert out_buf.getvalue().splitlines() == [
        "transaction_id,fraud_suspected",
        "TX_REV,True",
    ]
    audit_lines = audit_buf.getvalue().splitlines()
    assert len(audit_lines) == 2
    assert "device_distinct_users_24h" in audit_lines[0]
    assert "online_amount_zscore" in audit_lines[0]
    assert "TX_REV,True" in audit_lines[1]


def test_streaming_cli_subprocess_pure_stdout_and_metrics_on_stderr(tmp_path: Path) -> None:
    """CLI writes pure CSV to stdout and routes logs/metrics exclusively to stderr."""
    metrics_path = tmp_path / "metrics.json"
    csv_text = (
        f"{HEADER}\n"
        "TX1,U1,25.00,USD,2025-08-05 10:00:00.100000,groceries,US,10.0.0.1,D1,10\n"
        "TX2,U2,999.99,USD,2025-08-05 10:01:00,digital_goods,UK,10.0.0.2,D2,10\n"
        "bad,malformed,row\n"
        "TX3,U3,15.50,USD,2025-08-05 10:02:00,travel,ZZ,10.0.0.3,D3,10\n"
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "fraud_detection.streaming",
            "--config",
            str(CONFIG_PATH),
            "--metrics-out",
            str(metrics_path),
            "--log-level",
            "INFO",
        ],
        input=csv_text,
        text=True,
        capture_output=True,
        check=False,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "STREAM_METRICS_JSON" not in proc.stdout
    assert "INFO" not in proc.stdout
    assert "WARNING" not in proc.stdout

    stdout_lines = proc.stdout.splitlines()
    assert stdout_lines == [
        "transaction_id,fraud_suspected",
        "TX1,False",
        "TX2,True",
        "TX3,False",
    ]

    stderr_metric_lines = [
        line for line in proc.stderr.splitlines() if line.startswith("STREAM_METRICS_JSON=")
    ]
    assert len(stderr_metric_lines) == 1
    stderr_metrics = json.loads(
        stderr_metric_lines[0].removeprefix("STREAM_METRICS_JSON="),
        parse_constant=_reject_nan_constant,
    )
    file_metrics = json.loads(
        metrics_path.read_text(encoding="utf-8"),
        parse_constant=_reject_nan_constant,
    )
    assert stderr_metrics["throughput"]["decisions_produced"] == 3
    assert stderr_metrics["throughput"]["flagged_count"] == 1
    assert stderr_metrics["throughput"]["malformed_rows"] == 1
    assert file_metrics["throughput"]["decisions_produced"] == 3


def test_streaming_cli_quiet_metrics_and_invalid_header(tmp_path: Path) -> None:
    """CLI honors --quiet-metrics and returns exit code 2 without stdout on bad header."""
    in_file = tmp_path / "in.csv"
    out_file = tmp_path / "out.csv"
    audit_file = tmp_path / "audit.csv"
    in_file.write_text(
        f"{HEADER}\nTX1,U1,10.00,USD,2025-08-05 10:00:00,electronics,US,10.0.0.1,D1,10\n",
        encoding="utf-8",
    )

    proc_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "fraud_detection.streaming",
            "--config",
            str(CONFIG_PATH),
            "--input",
            str(in_file),
            "--output",
            str(out_file),
            "--audit-out",
            str(audit_file),
            "--profile",
            "adaptive",
            "--flush-every",
            "10",
            "--log-level",
            "ERROR",
            "--quiet-metrics",
        ],
        text=True,
        capture_output=True,
        check=False,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert "STREAM_METRICS_JSON" not in proc_ok.stderr
    assert out_file.read_text(encoding="utf-8").splitlines() == [
        "transaction_id,fraud_suspected",
        "TX1,False",
    ]
    assert audit_file.is_file()
    assert "device_distinct_users_24h" in audit_file.read_text(encoding="utf-8")

    proc_bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "fraud_detection.streaming",
            "--config",
            str(CONFIG_PATH),
            "--quiet-metrics",
        ],
        input="wrong_col_1,wrong_col_2\n1,2\n",
        text=True,
        capture_output=True,
        check=False,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    assert proc_bad.returncode == 2
    assert proc_bad.stdout == ""
