"""Step 04: Streaming throughput, latency, and RSS memory benchmark harness.

Invokes the supplied transaction generator binary directly (``fraud_generator.exe``
on Windows, ``fraud_generator.out`` on Linux) and pipes its stdout directly into
the Python streaming detector via OS-level ``subprocess.Popen`` handles (avoiding
PowerShell text-pipe overhead). Samples detector RSS memory via ``psutil`` and
writes structured CSV/JSON results plus 300 DPI plots to ``artifacts/benchmark/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil

from fraud_detection.config import load_config
from fraud_detection.io_utils import ensure_dir, resolve_path, save_csv, save_json, setup_logging

PRIMARY = "#1F4E79"
SECONDARY = "#D95F02"
TERTIARY = "#2E8B57"
ACCENT = "#B22222"
PURPLE = "#6A4C93"
GRID = "#DCE1E5"


@dataclass(frozen=True)
class Scenario:
    """Single streaming benchmark scenario definition."""

    name: str
    count: int
    rate: int | None
    no_pace: bool

    @property
    def label(self) -> str:
        """Short human-readable label for plots."""
        k_str = f"{self.count // 1000}k" if self.count % 1000 == 0 else str(self.count)
        if self.no_pace or self.rate is None:
            return f"no-pace ({k_str})"
        return f"{self.rate}/s ({k_str})"


def _fmt_k(count: int) -> str:
    return f"{count // 1000}k" if count % 1000 == 0 else str(count)


def _default_scenarios(rate_400_count: int, quick: bool) -> list[Scenario]:
    if quick:
        return [
            Scenario("rate_400_n2k", count=2_000, rate=400, no_pace=False),
            Scenario("rate_1000_n5k", count=5_000, rate=1_000, no_pace=False),
            Scenario("rate_2500_n10k", count=10_000, rate=2_500, no_pace=False),
            Scenario("rate_5000_n10k", count=10_000, rate=5_000, no_pace=False),
            Scenario("nopace_n20k", count=20_000, rate=None, no_pace=True),
        ]
    return [
        Scenario(f"rate_400_n{_fmt_k(rate_400_count)}", rate_400_count, 400, False),
        Scenario("rate_1000_n50k", 50_000, 1_000, False),
        Scenario("rate_2500_n100k", 100_000, 2_500, False),
        Scenario("rate_5000_n100k", 100_000, 5_000, False),
        Scenario("nopace_n100k", 100_000, None, True),
        Scenario("nopace_n250k", 250_000, None, True),
    ]


def _detect_generator_binary(explicit: str | None) -> Path:
    """Locate the platform-appropriate generator binary."""
    if explicit is not None:
        candidate = resolve_path(explicit)
        if not candidate.is_file():
            raise FileNotFoundError(f"Generator binary not found at: {candidate}")
        return candidate

    binary_name = "fraud_generator.exe" if sys.platform == "win32" else "fraud_generator.out"
    search_paths = (
        Path("bin") / binary_name,
        Path(binary_name),
        Path("data") / binary_name,
        Path("data") / "raw" / binary_name,
    )
    for rel in search_paths:
        resolved = resolve_path(rel)
        if resolved.is_file():
            return resolved
    checked = ", ".join(str(p) for p in search_paths)
    raise FileNotFoundError(
        f"Could not find {binary_name} in [{checked}]. Pass --generator PATH explicitly."
    )


def _drain_stream(stream: IO[bytes] | None, sink: list[bytes], max_bytes: int = 200_000) -> None:
    """Drain a subprocess byte stream on a background thread to prevent pipe deadlocks."""
    if stream is None:
        return
    collected = 0
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            if collected < max_bytes:
                sink.append(chunk[: max_bytes - collected])
                collected += len(chunk)
    finally:
        stream.close()


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#B0B8BF",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": GRID,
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
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D0D7DE",
        }
    )


def run_scenario(
    scenario: Scenario,
    *,
    generator_path: Path,
    detector_base_cmd: list[str],
    config_path: Path,
    out_dir: Path,
    seed: int,
    use_seed: bool,
    profile: str | None,
    flush_every: int | None,
    normalization_mode: str | None,
    sample_interval_s: float,
    logger: logging.Logger,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Execute one generator -> detector benchmark run and collect telemetry."""
    metrics_file = out_dir / f"metrics_{scenario.name}.json"
    if metrics_file.exists():
        metrics_file.unlink()

    gen_cmd = [str(generator_path), "--count", str(scenario.count)]
    if scenario.no_pace or scenario.rate is None:
        gen_cmd.append("--no-pace")
    else:
        gen_cmd.extend(["--rate", str(scenario.rate)])
    if use_seed:
        gen_cmd.extend(["--seed", str(seed)])

    det_cmd = [
        *detector_base_cmd,
        "--config",
        str(config_path),
        "--metrics-out",
        str(metrics_file),
        "--log-level",
        "WARNING",
        "--quiet-metrics",
    ]
    if profile is not None:
        det_cmd.extend(["--profile", profile])
    if flush_every is not None:
        det_cmd.extend(["--flush-every", str(flush_every)])
    if normalization_mode is not None:
        det_cmd.extend(["--normalization-mode", normalization_mode])

    logger.info(
        "Starting scenario '%s': count=%d, mode=%s",
        scenario.name,
        scenario.count,
        "no-pace" if scenario.no_pace else f"{scenario.rate} tx/s",
    )

    counter_lock = threading.Lock()
    shared_decisions = [0]
    mem_trace: list[dict[str, Any]] = []
    stop_event = threading.Event()
    gen_err_chunks: list[bytes] = []
    det_err_chunks: list[bytes] = []

    t_launch = time.perf_counter()
    det_proc = subprocess.Popen(
        det_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    gen_proc = subprocess.Popen(
        gen_cmd,
        stdout=det_proc.stdin,
        stderr=subprocess.PIPE,
    )
    # Close parent's write handle to detector stdin so EOF propagates when generator exits.
    if det_proc.stdin is not None:
        det_proc.stdin.close()

    t_gen_err = threading.Thread(
        target=_drain_stream, args=(gen_proc.stderr, gen_err_chunks), daemon=True
    )
    t_det_err = threading.Thread(
        target=_drain_stream, args=(det_proc.stderr, det_err_chunks), daemon=True
    )
    t_gen_err.start()
    t_det_err.start()

    def _sample_memory() -> None:
        try:
            ps_proc = psutil.Process(det_proc.pid)
        except psutil.NoSuchProcess:
            return
        while not stop_event.is_set():
            try:
                rss = float(ps_proc.memory_info().rss)
                for child in ps_proc.children(recursive=True):
                    rss += float(child.memory_info().rss)
                with counter_lock:
                    dec_now = shared_decisions[0]
                mem_trace.append(
                    {
                        "elapsed_s": round(time.perf_counter() - t_launch, 3),
                        "decisions": dec_now,
                        "rss_mb": round(rss / (1024.0 * 1024.0), 3),
                    }
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            stop_event.wait(sample_interval_s)

    t_mem = threading.Thread(target=_sample_memory, daemon=True)
    t_mem.start()

    header_valid = False
    decisions = 0
    flagged = 0
    malformed_out = 0
    t_header: float | None = None
    t_first: float | None = None
    t_last: float | None = None

    assert det_proc.stdout is not None
    try:
        for raw_line in det_proc.stdout:
            now = time.perf_counter()
            if t_header is None:
                t_header = now
                clean_hdr = raw_line.rstrip(b"\r\n")
                header_valid = clean_hdr == b"transaction_id,fraud_suspected"
                continue
            if t_first is None:
                t_first = now
            t_last = now
            decisions += 1
            if raw_line.endswith((b",True\n", b",True\r\n")):
                flagged += 1
            elif not raw_line.endswith((b",False\n", b",False\r\n")):
                malformed_out += 1
            if decisions % 256 == 0:
                with counter_lock:
                    shared_decisions[0] = decisions
    finally:
        with counter_lock:
            shared_decisions[0] = decisions
        det_proc.stdout.close()
        gen_rc = gen_proc.wait()
        det_rc = det_proc.wait()
        t_end = time.perf_counter()
        stop_event.set()
        t_mem.join(timeout=2.0)
        t_gen_err.join(timeout=2.0)
        t_det_err.join(timeout=2.0)

    e2e_elapsed = max(t_end - t_launch, 1e-9)
    startup_s = (t_header - t_launch) if t_header is not None else e2e_elapsed
    steady_elapsed = (
        max(t_last - t_first, 1e-9) if (t_first is not None and t_last is not None) else e2e_elapsed
    )

    det_metrics: dict[str, Any] = {}
    if metrics_file.is_file():
        det_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))

    rss_vals = [float(pt["rss_mb"]) for pt in mem_trace]
    rss_start = rss_vals[0] if rss_vals else det_metrics.get("memory_mb", {}).get("rss_start_mb")
    rss_peak = (
        max(rss_vals) if rss_vals else det_metrics.get("memory_mb", {}).get("rss_peak_sampled_mb")
    )
    rss_end = rss_vals[-1] if rss_vals else det_metrics.get("memory_mb", {}).get("rss_end_mb")
    rss_growth = (
        round(float(rss_peak) - float(rss_start), 3)
        if (rss_peak is not None and rss_start is not None)
        else None
    )

    actual_tps = decisions / steady_elapsed
    e2e_tps = decisions / e2e_elapsed
    det_tps = det_metrics.get("throughput", {}).get("throughput_tps")
    det_elapsed = det_metrics.get("throughput", {}).get("processing_elapsed_seconds")
    rate_ratio = (
        actual_tps / float(scenario.rate)
        if (scenario.rate is not None and scenario.rate > 0 and not scenario.no_pace)
        else None
    )

    lat = det_metrics.get("latency", {})
    st = det_metrics.get("state", {})
    drift = det_metrics.get("schema_drift", {})
    gen_stderr = b"".join(gen_err_chunks).decode("utf-8", errors="replace").strip()
    det_stderr = b"".join(det_err_chunks).decode("utf-8", errors="replace").strip()

    ok = gen_rc == 0 and det_rc == 0 and header_valid and malformed_out == 0
    if not ok:
        logger.error(
            "Scenario '%s' FAILED (gen_rc=%d, det_rc=%d, header_valid=%s). gen_err=%s | det_err=%s",
            scenario.name,
            gen_rc,
            det_rc,
            header_valid,
            gen_stderr[:300],
            det_stderr[:300],
        )
    else:
        logger.info(
            "Finished '%s': decisions=%d/%d | flagged=%d (%.2f%%) | steady=%.1f tx/s | "
            "p50=%.1fus p99=%.1fus | peak_rss=%.1f MiB",
            scenario.name,
            decisions,
            scenario.count,
            flagged,
            (flagged / decisions) * 100.0 if decisions > 0 else 0.0,
            actual_tps,
            float(lat.get("p50_us") or 0.0),
            float(lat.get("p99_us") or 0.0),
            float(rss_peak or 0.0),
        )

    cfg_sum = det_metrics.get("config_summary", {})
    mem_sum = det_metrics.get("memory_mb", {})
    row: dict[str, Any] = {
        "scenario": scenario.name,
        "profile": cfg_sum.get("profile", profile or "baseline"),
        "normalization_mode": cfg_sum.get("normalization_mode"),
        "status": "ok" if ok else "failed",
        "gen_returncode": gen_rc,
        "det_returncode": det_rc,
        "requested_count": scenario.count,
        "requested_rate_tps": scenario.rate,
        "no_pace": scenario.no_pace,
        "header_valid": header_valid,
        "decisions_received": decisions,
        "flagged_count": flagged,
        "flagged_rate_pct": round((flagged / decisions) * 100.0, 6) if decisions > 0 else None,
        "malformed_output_lines": malformed_out,
        "malformed_input_rows": det_metrics.get("throughput", {}).get("malformed_rows"),
        "startup_overhead_s": round(startup_s, 4),
        "steady_state_elapsed_s": round(steady_elapsed, 4),
        "end_to_end_elapsed_s": round(e2e_elapsed, 4),
        "detector_elapsed_s": det_elapsed,
        "actual_throughput_tps": round(actual_tps, 2),
        "end_to_end_throughput_tps": round(e2e_tps, 2),
        "detector_throughput_tps": det_tps,
        "rate_ratio_actual_over_req": round(rate_ratio, 4) if rate_ratio is not None else None,
        "latency_mean_us": lat.get("mean_us"),
        "latency_p50_us": lat.get("p50_us"),
        "latency_p95_us": lat.get("p95_us"),
        "latency_p99_us": lat.get("p99_us"),
        "latency_p99_9_us": lat.get("p99_9_us"),
        "latency_max_us": lat.get("max_us"),
        "rss_start_mb": rss_start,
        "rss_peak_mb": rss_peak,
        "rss_end_mb": rss_end,
        "rss_growth_mb": rss_growth,
        "det_rss_start_mb": mem_sum.get("rss_start_mb"),
        "det_rss_growth_mb": mem_sum.get("rss_growth_mb"),
        "os_peak_wset_mb": mem_sum.get("os_peak_wset_mb"),
        "active_users_end": st.get("active_users"),
        "active_devices_end": st.get("active_devices"),
        "active_ips_end": st.get("active_ips"),
        "peak_users": st.get("peak_users"),
        "peak_devices": st.get("peak_devices"),
        "peak_ips": st.get("peak_ips"),
        "evictions_ttl_total": st.get("evictions_ttl", {}).get("total"),
        "evictions_lru_total": st.get("evictions_lru", {}).get("total"),
        "out_of_order_events": st.get("out_of_order_events"),
        "unseen_category_rows": drift.get("unseen_category_rows"),
        "unseen_country_rows": drift.get("unseen_country_rows"),
        "timestamps_without_us": drift.get("timestamps_without_microseconds"),
    }
    extra = {
        "gen_cmd": gen_cmd,
        "det_cmd": det_cmd,
        "gen_stderr": gen_stderr,
        "det_stderr": det_stderr,
        "metrics_file": metrics_file.name if metrics_file.is_file() else None,
        "detector_metrics": det_metrics,
    }
    return row, mem_trace, extra


def _plot_throughput(df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    ok_df = df[df["status"] == "ok"]
    paced = ok_df[~ok_df["no_pace"].astype(bool)].sort_values("requested_rate_tps")
    unpaced = ok_df[ok_df["no_pace"].astype(bool)].sort_values("requested_count")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    if not paced.empty:
        req = paced["requested_rate_tps"].to_numpy(dtype=float)
        act = paced["actual_throughput_tps"].to_numpy(dtype=float)
        max_r = max(float(req.max()), float(act.max())) * 1.08
        axes[0].plot(
            [0, max_r], [0, max_r], color="#555555", ls="--", lw=1.2, label="Ideal (y = x)"
        )
        axes[0].plot(req, act, color=PRIMARY, marker="o", lw=2.0, label="Actual (Steady-State)")
        for rx, ay in zip(req, act, strict=True):
            axes[0].annotate(
                f"{ay:,.0f}",
                (rx, ay),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
            )
        axes[0].set_xlim(left=0, right=max_r)
        axes[0].set_ylim(bottom=0, top=max_r)
        axes[0].legend(loc="upper left")
    axes[0].set(
        title="Paced Scenarios: Actual vs. Requested Throughput",
        xlabel="Requested Rate (tx/s)",
        ylabel="Actual Steady-State Throughput (tx/s)",
    )

    if not unpaced.empty:
        labels = [f"n={int(c):,}" for c in unpaced["requested_count"]]
        vals = unpaced["actual_throughput_tps"].to_numpy(dtype=float)
        x = np.arange(len(labels))
        bars = axes[1].bar(x, vals, color=TERTIARY, alpha=0.88, width=0.52)
        for bar, val in zip(bars, vals, strict=True):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"{val:,.0f} tx/s",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels)
        axes[1].set_ylim(top=float(vals.max()) * 1.18)
    axes[1].set(
        title="Unpaced (--no-pace) Peak Raw Throughput",
        xlabel="Transaction Count",
        ylabel="Actual Steady-State Throughput (tx/s)",
    )

    fig.suptitle("Streaming Throughput Benchmark", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_latency(df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    ok_df = df[df["status"] == "ok"]
    if ok_df.empty:
        return
    labels = ok_df["scenario"].tolist()
    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    specs = (
        ("latency_p50_us", "p50", PRIMARY, -1.5 * w),
        ("latency_p95_us", "p95", TERTIARY, -0.5 * w),
        ("latency_p99_us", "p99", SECONDARY, 0.5 * w),
        ("latency_p99_9_us", "p99.9", ACCENT, 1.5 * w),
    )
    for col, lbl, color, offset in specs:
        vals = pd.to_numeric(ok_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        ax.bar(x + offset, vals, width=w, color=color, alpha=0.88, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_yscale("log")
    ax.set(
        title="Per-Transaction Processing Latency Percentiles (Log Scale)",
        xlabel="Benchmark Scenario",
        ylabel="Latency (microseconds, log scale)",
    )
    ax.legend(loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_memory(traces: dict[str, list[dict[str, Any]]], out_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    palette = (PRIMARY, SECONDARY, TERTIARY, ACCENT, PURPLE, "#4C78A8")
    plotted = 0
    for idx, (name, pts) in enumerate(traces.items()):
        if len(pts) < 2:
            continue
        xs = [int(p["decisions"]) / 1000.0 for p in pts]
        ys = [float(p["rss_mb"]) for p in pts]
        ax.plot(xs, ys, color=palette[idx % len(palette)], lw=1.7, alpha=0.9, label=name)
        plotted += 1
    if plotted > 0:
        ax.legend(loc="best", ncol=2)
    ax.set(
        title="Detector RSS Memory Usage vs. Transactions Processed",
        xlabel="Cumulative Decisions Produced (thousands)",
        ylabel="Resident Set Size — RSS (MiB)",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Step 04 streaming benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark the online fraud detector against the supplied generator binary."
    )
    parser.add_argument(
        "--generator",
        type=str,
        default=None,
        help="Path to fraud_generator.exe (Windows) or fraud_generator.out (Linux).",
    )
    parser.add_argument(
        "--detector-cmd",
        type=str,
        default=None,
        help="Optional detector command (default: current Python -m fraud_detection.streaming).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/benchmark",
        help="Directory for benchmark outputs (default: artifacts/benchmark).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Generator seed (default: 42).")
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="Do not pass --seed to the generator binary.",
    )
    parser.add_argument(
        "--rate-400-count",
        type=int,
        default=100_000,
        help="Count for the 400 tx/s scenario (default: 100000; e.g. 20000 for faster run).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a short smoke-test suite (~20 seconds total) with reduced counts.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional subset of scenario names to execute.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=None,
        help="Optional --flush-every override passed to the detector.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=("baseline", "adaptive"),
        default=None,
        help="Optional --profile override passed to the detector (baseline or adaptive).",
    )
    parser.add_argument(
        "--normalization-mode",
        type=str,
        choices=("baseline", "online_welford"),
        default=None,
        help="Optional --normalization-mode override passed to the detector.",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=None,
        help="RSS memory sampling interval in seconds (default: from config or 0.2).",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution DPI (default: 300).")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Step 04 streaming benchmark suite."""
    args = parse_args(argv)
    logger = setup_logging(level=args.log_level, logger_name="benchmark_stream")

    cfg_path = resolve_path(args.config)
    cfg = load_config(cfg_path)
    out_dir = ensure_dir(resolve_path(args.output_dir))
    generator_path = _detect_generator_binary(args.generator)

    if args.detector_cmd is not None:
        detector_base_cmd = shlex.split(args.detector_cmd, posix=(sys.platform != "win32"))
    else:
        detector_base_cmd = [sys.executable, "-m", "fraud_detection.streaming"]

    sample_interval = (
        float(args.sample_interval)
        if args.sample_interval is not None
        else float(cfg.streaming.benchmark_defaults.memory_sample_interval_seconds)
    )

    scenarios = _default_scenarios(args.rate_400_count, quick=args.quick)
    if args.scenarios:
        wanted = set(args.scenarios)
        scenarios = [sc for sc in scenarios if sc.name in wanted]
        if not scenarios:
            raise ValueError(f"No matching scenarios found for: {args.scenarios}")

    est_paced_s = sum(sc.count / sc.rate for sc in scenarios if not sc.no_pace and sc.rate)
    logger.info(
        "Running %d scenarios against %s (estimated paced time >= %.0fs)",
        len(scenarios),
        generator_path,
        est_paced_s,
    )

    rows: list[dict[str, Any]] = []
    traces: dict[str, list[dict[str, Any]]] = {}
    details: dict[str, dict[str, Any]] = {}

    for scenario in scenarios:
        row, trace, extra = run_scenario(
            scenario,
            generator_path=generator_path,
            detector_base_cmd=detector_base_cmd,
            config_path=cfg_path,
            out_dir=out_dir,
            seed=args.seed,
            use_seed=not args.no_seed,
            profile=args.profile,
            flush_every=args.flush_every,
            normalization_mode=args.normalization_mode,
            sample_interval_s=sample_interval,
            logger=logger,
        )
        rows.append(row)
        traces[scenario.name] = trace
        details[scenario.name] = extra

    res_df = pd.DataFrame(rows)
    save_csv(res_df, out_dir / "benchmark_results.csv", index=False)

    payload: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(tz=UTC).isoformat(),
            "script": "scripts/04_benchmark_stream.py",
            "generator_path": str(generator_path),
            "detector_base_cmd": detector_base_cmd,
            "config_file": str(cfg_path),
            "profile": args.profile or cfg.streaming.profile,
            "seed": args.seed if not args.no_seed else None,
            "quick_mode": args.quick,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "total_ram_gb": round(float(psutil.virtual_memory().total) / (1024.0**3), 2),
        },
        "results": rows,
        "memory_traces": traces,
        "scenario_details": details,
    }
    save_json(payload, out_dir / "benchmark_results.json", float_precision=6)

    _configure_plot_style()
    _plot_throughput(res_df, out_dir / "01_throughput_vs_requested.png", args.dpi)
    _plot_latency(res_df, out_dir / "02_latency_percentiles_by_rate.png", args.dpi)
    _plot_memory(traces, out_dir / "03_memory_rss_trend.png", args.dpi)

    n_ok = int((res_df["status"] == "ok").sum())
    logger.info(
        "Benchmark finished: %d / %d scenarios succeeded. Outputs saved to %s",
        n_ok,
        len(rows),
        out_dir,
    )
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
