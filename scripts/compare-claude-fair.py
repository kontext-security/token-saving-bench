"""Compare Claude Code short-bench arms with the Claude baseline under fair first-request pricing.

Usage (run where the archived arms are synced, e.g. an analysis VM):
  compare-claude-fair.py --out fair.json --baseline runs/claude/cc-baseline,runs/claude/cc-baseline-b \
      --arm swe-pruner=runs/claude/cc-swe-pruner --arm headroom=RUN_A,RUN_B --shift headroom=-840
Each DIR is a run root holding claude-opus-5-5/; comma-separate the shards of one arm. See
efficiency_bench/claude_fair.py. Strict solves and grades come from compare-arms.py --harness claude-code.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficiency_bench.arm_run import revised_suite
from efficiency_bench.artifacts import save
from efficiency_bench.claude_fair import HEADROOM_PREFIX_SHIFT, compare, trial_costs


def pct(value):
    return '%+.1f%%' % (100 * value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True, help='Run root(s) of the Claude baseline, comma-separated')
    parser.add_argument('--arm', action='append', required=True, help='NAME=RUN_ROOT[,RUN_ROOT]')
    parser.add_argument('--shift', action='append', default=[],
                        help='NAME=TOKENS: the arm sends a shorter or longer generic prefix (headroom=%d)'
                             % HEADROOM_PREFIX_SHIFT)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    shifts = {name: int(tokens) for name, tokens in (s.split('=', 1) for s in args.shift)}
    suite = revised_suite(Path(__file__).resolve().parents[1])
    base = trial_costs(args.baseline.split(','))
    arms = {name: trial_costs(roots.split(','), shift=shifts.get(name, 0))
            for name, roots in (a.split('=', 1) for a in args.arm)}
    report = compare(base, arms, suite)
    save(args.out, {'report': report, 'baseline_trials': len(base)})
    for name, row in report.items():
        if 'all' not in row:
            print('%-14s incomplete: %d of 70 trials' % (name, row['trials']))
            continue
        a = row['all']
        print('%-14s fair $%.2f (%s [%s, %s])  as measured $%.2f (%s [%s, %s])' % (
            name, a['fair_usd'], pct(a['fair_change']), pct(a['fair_interval'][0]), pct(a['fair_interval'][1]),
            a['raw_usd'], pct(a['raw_change']), pct(a['raw_interval'][0]), pct(a['raw_interval'][1])))
        print('               by source (fair) %s' % '  '.join(
            '%s %s' % (s, pct(row[s]['fair_change'])) for s in ('swe-bench', 'terminal-bench', 'swe-atlas')))
        print('               per repetition (fair) %s' % ' '.join(pct(x) for x in row['per_repetition_fair_change']))
        print('               first-request cached tokens seen: %s' % row['first_request_cached_tokens'])


if __name__ == '__main__':
    main()
