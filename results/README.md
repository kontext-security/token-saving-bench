# Reading the results

The CSV files pair the three [published result tables](https://kontext.security/blog/token-saving-tools-benchmark) with the pinned task selections. The result rows come from the article as retrieved on 17 December 2026. They are aggregate measurements from October and November 2026.

* `primary` covers the five tools plus a stock baseline for each combination of two agents and two coding modes. Claude Code used Opus 5.5 and Codex used GPT-6.1 Sol.
* `secondary` contains the separate Codex comparison with GPT-6 Astra. Keep these rows separate from the 20 primary comparisons.
* `documents_and_data` covers the 14 non-coding tasks. SWE-Pruner targets code and was excluded. Parsec's scorer timeouts make those rows unsuitable for evaluating the tool.

## Columns

In [results.csv](results.csv), positive `change_pct` means higher agent cost than the corresponding stock configuration. The interval columns contain percentage points on the same scale. Blank cells indicate an inapplicable value or one absent from the source table. A blank is never an inferred zero. The stock dollar amounts appear only for the document and data tasks.

In [tasks.csv](tasks.csv), `task_id` identifies the harness task and `upstream_id` identifies it within the source revision. The session and position fields give the order of the two five-ticket sessions.

## Pairing and measurement

The continuous coding runs used 12 single tickets and two groups of five, each repeated five times. This yields 70 trials and 110 graded attempts per configuration. The long runs used only the two sessions, giving 50 graded attempts. They added a reviewer and six-minute breaks. The document and data runs used 14 single tasks repeated five times.

The continuous analysis resamples the 14 task groups 2,000 times and keeps repetitions together. The long-session analysis uses 4,000 draws within projects. Compare agent spend alongside strict task success. Grading, simulated reviewer costs and infrastructure retries are tracked separately.

On Claude Code, one run could reuse another run's cached prompt. The continuous analysis prices the first request with the shared system prefix cached and the remaining input written at the study rate. The default counts in [claude_fair.py](../efficiency_bench/claude_fair.py) were measured for that harness. Recalibrate them for new runs. The [long-session calculation](../efficiency_bench/long_compare.py) handles cold requests after breaks separately.
