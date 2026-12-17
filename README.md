# Token-saving tools in Claude Code and Codex

Does reducing token counts lower the cost of completing a task? We tested Caveman, RTK, Headroom, SWE-Pruner and Parsec on 22 coding tickets and tested four of them on 14 document and data tasks. This repository contains the benchmark harness, task selections, analysis scripts and published aggregate results.

[Why Fewer Tokens Can Cost More](https://kontext.security/blog/how-prompt-caching-works) explains the cache mechanics. [Exposing the Token Efficiency Illusion](https://kontext.security/blog/token-saving-tools-benchmark) covers the study by Hasan Demirkiran and Jens Ernstberger at Kontext.

## Start with the results

Across the 20 primary coding comparisons, five 95% intervals showed a cost increase and 15 included zero. None showed a reliable cost reduction. The document and data tasks gave a different result.

| Configuration | Change in agent cost | Tasks solved with tool | Stock agent |
| --- | ---: | ---: | ---: |
| Claude Code, Caveman, long coding sessions | +14.1% | 34/50 | 34/50 |
| Codex, Headroom, continuous coding | −6.1% | 72/110 | 75/110 |
| Codex, Headroom, documents and data | −14.1% | 65/70 | 64/70 |

The interval for Headroom on continuous coding spanned −17.5% to +4.4%. For documents and data, the reduction was significant against the same-day baseline. The sample was hand-picked and each tool used one configuration. Parsec's scorer timed out on the document and data workload, so those rows do not establish its effect.

See [all result rows](results/results.csv), [task IDs and revisions](results/tasks.csv) and [how to read the tables](results/README.md).

## Check the numbers offline

From the repository root, use Python 3.11 or newer. The first three commands use the Python standard library. The test suite also needs a Unix-like host, Bash, Node.js 22 or newer and local loopback sockets.

```sh
python3 scripts/check-results.py
python3 -m efficiency_bench check
python3 -m efficiency_bench plan --suite suites/selection-revised.json --profile iterate --model gpt-6.1-sol --method caveman-skill
python3 -m unittest discover -s tests -v
```

The first command checks the published comparisons and illustrates the cost of trimming a cached test log. In the example, removing 20,000 tokens forces a rewrite of 40,000 retained tokens. Keeping the log and cutting it cost the same after 48 requests if the prefix stays intact. The next request is the first saving.

## Run a new comparison

Start with the [setup and run guide](docs/running.md). Live trials require an isolated Linux host, task images, provider access, pinned tools and a spending limit. They can incur charges. Keep keys, traces, raw datasets and model responses outside the checkout.

| Component | Purpose |
| --- | --- |
| [Coding suite](suites/selection-revised.json) and [document suite](suites/selection-noncoding.json) | Pin the study tasks and session order |
| [Codex](scripts/run-arm.py), [Claude Code](scripts/run-claude-arm.py) and [proxy](scripts/run-proxy-arm.py) runners | Run paired trials under the same conditions |
| [Cost and success](efficiency_bench/compare.py) | Match trials, count strict passes and resample task groups |
| [Cache adjustment](efficiency_bench/claude_fair.py) and [long sessions](efficiency_bench/long_compare.py) | Account for shared cache reads, breaks and review rounds |

The aggregate tables support the headline checks. Recomputing the original confidence intervals and cache timing charts requires per-trial receipts and plotting inputs that are outside this repository. Historical prices, tool versions and prefix lengths are study parameters. Check them before using a new model or runtime.

## Third-party materials

The included [Caveman instructions](methods/vendor/caveman/SOURCE.json) retain their [Apache 2.0 license](methods/vendor/caveman/LICENSE). The [SWE-Pruner code](methods/vendor/swe-pruner/SOURCE.json) retains its [MIT license](methods/vendor/swe-pruner/LICENSE). [RTK hook files](methods/vendor/rtk-claude/README.md) are generated locally. Obtain the upstream datasets and model weights separately under their own terms.
