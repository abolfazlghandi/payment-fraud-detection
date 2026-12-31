# Payment Fraud & Risk Detection

End-to-end **unsupervised offline investigation** and **low-latency, bounded-state streaming detector** for unlabeled payment transactions.

## 1. Project Overview

- **Problem:** Inspect 5,000 unlabeled, unordered payment transactions to identify suspicious behavioral patterns, then deploy the same causal logic on a live CSV stream (`stdin` → `stdout`), emitting one decision per transaction as it arrives.
- **Approach:** Evidence-driven, additive risk-scoring engine (0–100 scale, `decision_threshold=60.0`) configured via YAML. Both offline batch and online streaming share the exact same strictly causal feature and scoring logic (`baseline` profile for exact parity; optional `adaptive` profile adding online Welford z-score `S8` and 24h shared device/IP `S9` for stream distribution shift).
- **Important Note:** Neither dataset contains fraud labels (`ground truth`). Any flagged percentage is a **review queue rate**, not detection accuracy or fraud prevalence.
- **Key Deliverables:**
  - [`docs/task_specification.pdf`](docs/task_specification.pdf) — Official assessment brief.
  - [`report/technical_overview.pdf`](report/technical_overview.pdf) — Standalone technical overview & analysis report.
  - [`report/main.pdf`](report/main.pdf) — Full detailed Persian technical report with all statistical tests, exact counts/denominators, and 23 figures (compiled with XeLaTeX).
  - `artifacts/decisions/decisions.csv` — Validated offline predictions (`transaction_id,fraud_suspected`, 5,000 rows, `True`/`False`).
  - `fraud-detector` — CLI streaming engine (`fraud_detection.streaming:main`) plus `Dockerfile`.

## 2. Repository Structure

```text
payment-fraud-detection/
├── .github/workflows/
│   └── ci.yaml                              # GitHub Actions: lint, type-check, pytest, Docker build
├── artifacts/
│   ├── benchmark/
│   │   ├── adaptive/                        # Benchmark CSV, metrics JSONs & 3 plots (adaptive)
│   │   └── baseline/                        # Benchmark CSV, metrics JSONs & 3 plots (baseline)
│   ├── comparison/                          # Offline vs. online parity JSON & discrepancy samples
│   ├── decisions/
│   │   └── decisions.csv                    # Final validated offline decisions (5,000 rows)
│   ├── eda/                                 # EDA/DQ summaries, baseline tables & 5 plots
│   ├── hypotheses/
│   │   └── deep_dive/                       # Spike/tail audit tables & 2 plots
│   └── offline/                             # Scoring summary, sensitivity CSV, case studies & 4 plots
├── bin/
│   ├── fraud_generator.exe                  # Supplied stream generator (Windows)
│   └── fraud_generator.out                  # Supplied stream generator (Linux x86-64)
├── configs/
│   └── config.yaml                          # Central schema, weights, thresholds & streaming config
├── data/raw/
│   └── Snapp_Fraud_Risk_team_Task.csv       # Input dataset (5,000 transactions, 10 columns; set in config.yaml)
├── docs/
│   └── task_specification.pdf               # Assessment task specification
├── report/
│   ├── main.pdf                             # Full detailed technical report (compiled)
│   ├── main.tex                             # XeLaTeX preamble & entry point (full report)
│   ├── technical_overview.pdf               # Standalone technical overview (compiled)
│   ├── technical_overview.tex               # Standalone XeLaTeX source (technical overview)
│   └── sections/                            # Modular report sections (01 through 08)
├── scripts/
│   ├── 01_eda_and_dq.py                     # Step 1: Data quality & behavioral baselines
│   ├── 02_hypothesis_testing_and_graph.py   # Step 2: 74 statistical tests (FDR) & bipartite graph
│   ├── 02b_anomaly_deep_dive.py             # Step 2b: Exact spike, tail & card-testing audit
│   ├── 03_offline_scoring.py                # Step 3: Offline causal scoring, sensitivity & cases
│   ├── 04_benchmark_stream.py               # Step 4: Multi-rate streaming throughput/latency/RSS
│   └── 05_compare_offline_online.py         # Step 5: Parity verification & decisions.csv validation
├── src/fraud_detection/
│   ├── config.py                            # Pydantic v2 configuration schemas & loader
│   ├── features.py                          # Point, strictly causal & offline-only audit features
│   ├── io_utils.py                          # Deterministic CSV/JSON I/O, hashing & logging
│   ├── scoring.py                           # Shared baseline/adaptive scoring & decision policy
│   ├── state.py                             # Stdlib-only bounded TTL/LRU state & Welford stats
│   └── streaming.py                         # Line-by-line stdin/stdout detector CLI & reservoir latency
├── tests/                                   # Unit & end-to-end pytest suite (incl. no-lookahead)
├── .dockerignore
├── .gitattributes                           # Binary rules for generator executables
├── .gitignore
├── .python-version                          # Pinned Python 3.12
├── Dockerfile                               # Multi-stage uv build (Debian Trixie, non-root)
├── pyproject.toml                           # Hatchling metadata, locked deps, ruff/mypy/pytest config
├── README.md
└── uv.lock                                  # Locked dependency graph
```

## 3. Prerequisites & Installation

- **Python:** `>=3.12, <3.13`
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (exclusively; dependencies are pinned in `uv.lock`)

```bash
git clone https://github.com/abolfazlghandi/payment-fraud-detection.git
cd payment-fraud-detection
uv sync --all-groups
```

## 4. Reproducing the Analysis (Offline)

Run the pipeline steps sequentially from the repository root:

```bash
uv run python scripts/01_eda_and_dq.py
uv run python scripts/02_hypothesis_testing_and_graph.py
uv run python scripts/02b_anomaly_deep_dive.py
uv run python scripts/03_offline_scoring.py
uv run python scripts/05_compare_offline_online.py
```

Step 5 checks exact offline-vs-online parity and writes the validated final file (UTF-8 without BOM, LF line endings, exact header, 5,000 rows matching input order, SHA-256 verified) to:

```text
artifacts/decisions/decisions.csv
```

> To also export a copy to the repository root, pass `--final-decisions decisions.csv` to Step 5.

## 5. Running the Live Stream & Benchmark

The detector reads pure CSV from `stdin`, writes `transaction_id,fraud_suspected` immediately to `stdout` (`flush_every_n=1`), and emits logs plus `STREAM_METRICS_JSON=...` exclusively to `stderr`.

### Windows (PowerShell)

> Use `--output` rather than `>` in Windows PowerShell 5.1 to avoid UTF-16 LE BOM output.

```powershell
# Baseline profile (exact offline parity) — 100,000 tx at 400 TPS
.\bin\fraud_generator.exe --count 100000 --rate 400 | uv run fraud-detector --config configs/config.yaml --output decisions_stream.csv

# Adaptive profile (adds S8 & S9) with JSON metrics saved to file
.\bin\fraud_generator.exe --count 100000 --rate 400 | uv run fraud-detector --profile adaptive --output decisions_stream.csv --metrics-out metrics.json
```

### Linux (x86-64)

```bash
chmod +x bin/fraud_generator.out

# Baseline profile — 100,000 tx at 400 TPS
./bin/fraud_generator.out --count 100000 --rate 400 | uv run fraud-detector --config configs/config.yaml > decisions_stream.csv

# Adaptive profile with JSON metrics saved to file
./bin/fraud_generator.out --count 100000 --rate 400 | uv run fraud-detector --profile adaptive --metrics-out metrics.json > decisions_stream.csv
```

> On macOS, run the supplied `fraud_generator.out` inside a Linux x86-64 container (see Docker section below).

### Multi-Rate Benchmark

```bash
uv run python scripts/04_benchmark_stream.py --profile baseline
uv run python scripts/04_benchmark_stream.py --profile adaptive
# Inspect additional options (e.g., output directory, scenarios):
uv run python scripts/04_benchmark_stream.py --help
```

## 6. Running with Docker

The multi-stage `Dockerfile` uses `python:3.12-slim-trixie` (`GLIBC 2.41`) with `libstdc++6` (`GLIBCXX_3.4.32+`) so the supplied `bin/fraud_generator.out` runs natively when mounted, executes as non-root `appuser` (`10001`), and uses `CMD` for easy command override.

```bash
# Build image
docker build -t fraud-detector:latest .

# Live stream using mounted Linux generator binary (add --platform linux/amd64 on Apple Silicon)
docker run --rm -i \
  -v "$(pwd)/bin/fraud_generator.out:/app/bin/fraud_generator.out:ro" \
  fraud-detector:latest \
  sh -c '/app/bin/fraud_generator.out --count 100000 --rate 400 | fraud-detector --config configs/config.yaml' > decisions_stream.csv

# Or pipe directly from a Linux host into the default CMD
./bin/fraud_generator.out --count 100000 --rate 400 | docker run --rm -i fraud-detector:latest > decisions_stream.csv

# Run an offline validation/pipeline script by overriding CMD
docker run --rm \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/artifacts:/app/artifacts" \
  fraud-detector:latest \
  python scripts/05_compare_offline_online.py
```

## 7. Testing & Code Quality

```bash
uv run ruff check .            # Linting (line-length=100; E, F, I, N, W, UP, B, SIM, C4, RUF)
uv run ruff format --check .   # Formatting check
uv run mypy src                # Strict static type-checking (Python 3.12)
uv run pytest -v               # Unit & E2E tests (data/config, TTL/LRU state, no-lookahead, streaming)
```

- **CI (`.github/workflows/ci.yaml`):** Runs automatically on `push`/`pull_request` to `main`/`master` and `workflow_dispatch` with two jobs on `ubuntu-latest`: `quality` (frozen `uv sync`, `ruff` lint/format, `mypy src`, `pytest -v`) and `docker` (Buildx image build verification with GHA cache, `push: false`).

## 8. Design Highlights & Artifacts

- **No-Pandas Hot Path & Bounded Memory:** `state.py` and `streaming.py` use only the Python standard library inside the event loop (`__slots__`, `OrderedDict` LRU capped at `500,000` keys/index, event-time TTL `604,800s`, `deque(maxlen=200)` per entity, Algorithm R latency reservoir of `100,000` samples), with `psutil` called only periodically for RSS telemetry.
- **Key Empirical Findings (Offline, 5,000 tx):**
  - **46 / 5,000 (`0.92%`)** flagged for review (`$15,030.54` / `$496,354.18`, `3.03%` of volume).
  - Significant anomalies concentrate in two exact spikes: **`0.99`** (31/5,000, `60.01x` vs. robust exponential) and **`999.99`** (15/5,000); all 15/15 `999.99` users also hold two `0.99` transactions.
  - The user–device bipartite graph is an acyclic forest (0 cycles, `LCC = 27`), consistent with random null models (no fraud rings detected).
  - Synthetic/constant fields (`local_hour`, `currency`, `ip_address`, `timestamp_microsecond`, `transaction_id_order`) are excluded from offline scoring.
- **Parity & Stream Performance (Windows 11, Python 3.12.16, `flush_every_n=1`):**
  - **Offline vs. Online (`baseline`):** `100.00%` exact agreement (`5,000/5,000`, Cohen's $\kappa = 1.0000$, 0 discrepancies).
  - **Paced Benchmark (`400–5,000 TPS`):** Keeps up across all rates (`401.01 TPS` steady-state at 400 TPS target; `p99` latency `197.6 µs` baseline / `203.6 µs` adaptive).
  - **Unpaced (`--no-pace`):** `35,569.32 TPS` baseline / `31,200.09 TPS` adaptive at 100k tx (`28,543.30` / `26,116.27 TPS` at 250k tx).
  - **Stream Drift:** Unseen categories (`travel`, `restaurants`) represent `~33.2%–33.4%` of live rows and are safely handled without errors.
- **Artifacts & Report:** All 23 publication-grade figures (6 `hypotheses`, 5 `eda`, 4 `offline`, 2 `deep_dive`, 3 `benchmark/baseline`, 3 `benchmark/adaptive`) and CSV/JSON tables live under `artifacts/`. For a concise, end-to-end overview, see `report/technical_overview.pdf`; for the full detailed report, see `report/main.pdf` (both compiled with `XeLaTeX`, `xepersian`, and `BNazanin`).
