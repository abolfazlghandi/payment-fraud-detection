# Snapp Cab | Fraud & Risk Team

**Which of the 5,000 transactions in `Snapp_Fraud_Risk_team_Task.csv` would you flag for review, and why?** Your analysis of this file is the main part of the assessment. Then turn your findings into an algorithm and use the generator to show how it handles a larger stream.

## What you receive

- **`Snapp_Fraud_Risk_team_Task.csv`** contains 5,000 payment transactions for your investigation.
- **The transaction generator** produces a live stream in the same CSV format for testing your algorithm at scale.

Neither input includes fraud labels or a list of suspicious patterns. Discover patterns through your own analysis. A flag means a transaction deserves review; it does not establish fraud.

### Data schema

| Field | Description |
|:------|:------------|
| `transaction_id` | Unique transaction identifier |
| `user_id` | User identifier |
| `amount` | Transaction amount |
| `currency` | Currency code for the amount |
| `timestamp` | Transaction date and time in UTC |
| `merchant_category` | Merchant category |
| `country` | Country code |
| `ip_address` | IP address |
| `device_id` | Device identifier |
| `local_hour` | Local hour of the transaction |

## 1. Investigate all 5,000 transactions

1. **Establish a baseline.** Check data quality and describe typical behavior. Choose meaningful groups to compare and explain your choices. Rows are not in chronological order, so use `timestamp` (UTC) for time-based analysis.
2. **Test your hypotheses.** Explain why each pattern might indicate fraud. Use statistical comparisons to show how often it occurs relative to your baseline. Include counts and denominators. Consider a legitimate explanation and explain what evidence supports or weakens your suspicion.
3. **Define your decision rule.** Explain how you combine signals and choose thresholds. Report how many transactions you flagged, both overall and by pattern. Account for overlapping flags.
4. **Walk through real examples.** Use transaction IDs from the file to explain a flagged case and a similar case you left unflagged. Identify what changed the decision and where your approach could be wrong.

We give the most weight to the evidence behind your decisions. Without labels, the percentage flagged measures how much work you send for review, not detection accuracy.

\newpage

## 2. Apply your algorithm to a live stream

Implement the detection logic from your analysis. The generator writes the same ten CSV columns to standard output, with one header. Read from standard input and emit one decision per transaction as it arrives, using only information available at that point. Explain any changes needed to adapt your offline analysis.

### Running the generator

From the folder containing the generator, pipe its output into your program. Replace the detector command with your own. These examples request 100,000 transactions at 400 transactions per second.

**Linux (x86-64):**

```sh
./fraud_generator.out --count 100000 --rate 400 | ./detector
```

**Windows (PowerShell):**

```powershell
.\fraud_generator.exe --count 100000 --rate 400 | .\detector.exe
```

On macOS, use a Linux x86-64 environment to run the supplied `.out` binary.

### Measuring performance

Report the number of decisions produced, elapsed time and actual throughput (decisions divided by elapsed seconds). Compare that result with the requested rate. Describe the delay between receiving a transaction and emitting its decision, what history you retain, how memory use grows and what might prevent the system from keeping up at higher rates.

## What we evaluate

- **Scientific rigor:** reproducible analysis, sound statistical tests and clear statements about uncertainty.
- **Analytical skill:** how you discover patterns, design features, detect anomalies and use payment behavior to explain your decisions.
- **MLOps:** a working pipeline that processes the stream reliably, keeps latency low and uses clean, documented code that others can run and deploy.

## What to submit

Choose the format of your submission. At a minimum, include:

- **Analysis:** a short report or notebook with your findings, supporting evidence, examples and stream test results.
- **Decisions:** a CSV with the header `transaction_id,fraud_suspected` and exactly one row per original transaction (5,000 rows). Use `True` or `False`. Emit the same format for the stream.
- **Runnable code:** dependencies and commands to reproduce the analysis, regenerate the decisions and run the stream test.

**Bonus:** Include visualizations that help explain a pattern or a decision.
