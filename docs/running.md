# Running the benchmark

Start at the repository root. Each **arm** runs one agent configuration on a set of tasks. The baseline uses the stock agent. A paired comparison keeps the model, task IDs, repetitions, grading and session settings fixed and changes one tool.

## 1. Inspect the plan offline

Use Python 3.11 or later. These commands read local files and make no model calls.

```sh
python3 -m efficiency_bench check
python3 -m efficiency_bench plan --suite suites/selection-revised.json \
  --profile iterate --model gpt-6.1-sol --method caveman-skill
python3 scripts/run-arm.py --help
python3 scripts/run-claude-arm.py --help
python3 scripts/run-proxy-arm.py --help
```

The planner estimates a matrix using [profile limits](../configs/profiles.json). Exit code 2 can mean the full matrix exceeds the profile ceiling. Check the output before proceeding. The live scripts take their own repetition counts and spending limits.

## 2. Prepare a separate Linux host

Live trials execute third-party code and can spend money on grading, model calls and compute. Use a disposable x86-64 Linux host with Docker, Git, an isolated Python environment and enough storage for the task images. Keep unrelated credentials and workloads off this host. Agent commands run unattended inside containers. Review the upstream tasks and network access before starting. Some graders and image builds require outbound access.

Choose an absolute path outside the checkout for `BENCH_DIR`. Keep inputs, key files, run logs, model responses and traces private. Use fresh directories for each experiment. Install `pyarrow` before running the coding preparation step.

```sh
: "${BENCH_DIR:?Set BENCH_DIR to a fresh absolute directory}"
mkdir -p "$BENCH_DIR/data" "$BENCH_DIR/controls"
python3 -m efficiency_bench prepare --data-root "$BENCH_DIR/data"
```

Preparation downloads [SWE-bench Verified](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified), the [SWE-bench harness](https://github.com/SWE-bench/SWE-bench), [Terminal-Bench 2](https://github.com/harbor-framework/terminal-bench-2) and [SWE-Atlas](https://github.com/scaleapi/SWE-Atlas). Check each source's terms and access requirements. Install the downloaded harness from `$BENCH_DIR/data/swe-harness` in the same Python environment before grading. The manifests record revisions and checksums. Investigate any mismatch before running trials.

For document and data tasks, use the separate [candidate manifest](../suites/candidates/noncoding-v1.json). The preparation script uses [Harbor](https://github.com/harbor-framework/harbor) adapters for AA-LCR, DABstep and SpreadsheetBench Verified. It requires pandas and PyArrow.

```sh
python3 scripts/prepare-noncoding.py --work "$BENCH_DIR/downloads" \
  --data-root "$BENCH_DIR/data"
```

## 3. Check grading and connectivity

Install the Python clients used by your providers (`requests`, `openai`, `google-genai` and `google-auth` as applicable). For SWE-Atlas rubric grading, configure Vertex AI application default credentials and set `GOOGLE_CLOUD_PROJECT` to your own project. For AA-LCR, set `EFFICIENCY_JUDGE_KEY_FILE` to the absolute path of an OpenAI key file. Keep provider keys on the host. Check the model names and rate assumptions in [providers.py](../efficiency_bench/providers.py) against your own account. Set provider-side budgets before preflight, which can call paid judges.

Run the controls once per suite. The coding arm scripts default to the revised selection, so request it explicitly here.

```sh
python3 -m efficiency_bench preflight --suite suites/selection-revised.json \
  --data-root "$BENCH_DIR/data" --run-root "$BENCH_DIR/controls"
```

Check `controls/preflight-summary.json`. Every reference solution must pass, every unchanged workspace must fail, and both grades must be complete. An interrupted or broken verifier invalidates a control. Resolve the cause and repeat in a fresh directory. Reuse the same passing summary for both arms.

The agent containers use an internal Docker bridge. On a fresh host with an unused subnet, create it once.

```sh
docker network create --internal --subnet 172.30.0.0/24 \
  --gateway 172.30.0.1 efficiency-native
```

## 4. Supply the agent and tool runtimes

Runtime builds, proxy validation reports, model weights, provider accounts and original trial traces are external inputs. The following paths refer to files you provision on the host. The scripts validate versions or file hashes where available. A vendor may have withdrawn a build or model. Record any substitutions as a new configuration.

* **Codex** uses a runtime directory with `bin/node` and `node_modules/@openai/codex/bin/codex.js`. See [the Codex configuration](../configs/compression-campaign.json) for the Node and Codex versions and tool assets.
* **Claude Code** uses a separate directory with executable `glibc/claude`, `musl/claude` and `bin/claude`. Generate the launcher text with `launcher_script()` in [native_claude.py](../efficiency_bench/native_claude.py). Its `runtime_manifest()` checks `manifest.json`, which must contain the pinned `version` and a `sha256` map from relative filenames to file digests. See [the Claude Code configuration](../configs/claude-code-campaign.json) for the model and effort settings. Supply `--node-runtime` for JavaScript hooks.

| Arm ID | Integration and additional inputs |
| --- | --- |
| `caveman-skill` | Installs the Caveman response instructions. This arm uses the skill alone. |
| `rtk` | Codex uses a pipe adapter. Supply the executable at `tools/rtk-0.51.0` under the checkout and verify it against `rtk_sha256` in the Codex configuration. Claude Code uses command rewriting and accepts `--rtk-binary`. [Generate the RTK settings](../methods/vendor/rtk-claude/README.md) before running that arm. |
| `swe-pruner` | Supply `--pruner-python` for an environment containing PyTorch and Transformers, plus `--pruner-model` for the local checkpoint. |
| `headroom` | Supply `--proxy-runtime` with paths for the Headroom Python environment, model cache and validation report. |
| `parsec` | Supply `--proxy-runtime` with the Parsec binary, model service, checkpoint, embeddings and validation report. |

For proxies, the runtime JSON has a `schema` field set to `proxy-arm-runtime/v1` and an object named after the arm. Use absolute paths for each key listed in `FIELDS` in [proxy_arm.py](../efficiency_bench/proxy_arm.py). Check `ArmRuntime` for the required build and validation evidence. Review proxy failures alongside the scores. A request can pass through unchanged if the proxy fails.

## 5. Run a paired trial

This example runs **one repetition of the entire coding suite per arm**. It can incur substantial charges. Set `CODEX_RUNTIME`, `OPENAI_KEY_FILE` and `ARM_CAP_USD` before running it. The limit applies separately to each arm's API ledger. Account for preflight, infrastructure and other charges separately.

```sh
for arm in baseline caveman-skill
do
  python3 scripts/run-arm.py --arm "$arm" --campaign-tag paired \
    --run-root "$BENCH_DIR/$arm" --data-root "$BENCH_DIR/data" \
    --controls "$BENCH_DIR/controls/preflight-summary.json" \
    --runtime "${CODEX_RUNTIME:?}" --key-file "${OPENAI_KEY_FILE:?}" \
    --api-cap-usd "${ARM_CAP_USD:?}" --concurrency 1 --repetitions 1 || break
done
```

Run one arm at a time per host. A fresh Codex baseline requires a campaign tag for the default model. To test Headroom or Parsec on Codex, run the stock baseline with `run-arm.py`, then use `run-proxy-arm.py` for the tool. Claude Code uses `run-claude-arm.py` for both arms, with the Claude runtime and an Anthropic key file. Give every arm its own run root.

* For the full comparison, use matching repetitions `1,2,3,4,5` on both sides. Inspect `progress.json`, the budget ledger and the per-trial `result.json` files. One repetition alone cannot support the full report.
* For long sessions, pass `--long-sessions` on both arms. The Codex scripts require `--reviewer-key-file` for the reviewing model. The Claude Code script uses its `--key-file` for both roles. Keep `--idle-seconds` and `--review-rounds` identical.
* For noncoding tasks, repeat preflight with `--suite suites/selection-noncoding.json` in another controls directory. Pass that suite and its file digest via `--suite-sha256` to both arm scripts. Use `sha256sum suites/selection-noncoding.json` to get the digest. This suite runs without `--long-sessions`.

## 6. Compare like runs

For the coding example above, inspect coverage and the cost of completed trials directly from the fresh runs. The summary checks for five repetitions. Expect partial coverage after the first one.

```sh
python3 - "$BENCH_DIR" <<'PY'
from pathlib import Path
import sys
from efficiency_bench.arm_run import revised_suite
from efficiency_bench.compare import collect, summarize

suite = revised_suite(Path.cwd())
for name in ("baseline", "caveman-skill"):
    root = Path(sys.argv[1]) / name / "gpt-6.1-sol"
    summary = summarize(collect([root], suite), suite)
    keys = ("completed_trials", "expected_trials", "strict_passes",
            "complete_grades", "agent_usd", "grading_usd")
    print(name, {k: summary[k] for k in keys})
PY
```

Use each script's `--help` to check the input paths. `compare-arms.py` expects **model directories** under the run roots and uses their own completed grades by default. Only supply `--baseline-report` for a Codex baseline whose grades were recomputed separately. `compare-claude-fair.py`, `compare-long.py` and `compare-noncoding.py` accept **run roots** for their respective analyses. The aggregate tables alone cannot reconstruct per-trial records.

Check strict task success alongside cost, including failed attempts. Separate incomplete grades from failed tasks. Keep cache conditions comparable and record any cache sharing or correction. Provider behavior, prices, task images and grader responses can change, so a new run may differ from the published measurements.
