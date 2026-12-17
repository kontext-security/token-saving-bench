"""Has the agent or provider drifted since a baseline? Compare a one-repetition rerun with the baseline's five.

Usage: drift-noncoding.py --agent claude-code|codex --suite suites/selection-noncoding.json --suite-sha256 SHA
                          --baseline RUN_ROOT --drift RUN_ROOT [--json OUT]

For each quantity (agent cost, input, cached, cache-write and output tokens, model calls, seconds per call, strict
solves) it
reports the rerun's total, the baseline's mean per repetition and the range of its five repetition totals, and for
cost a 95% bootstrap interval of rerun / baseline over the 14 units. On Claude Code it also prices every first
request fairly (claude_fair), since a rerun beside other arms reads the shared Claude Code prefix more often.
A rerun outside the range of the five repetitions, with an interval that excludes 1, is drift beyond noise.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficiency_bench import claude_fair
from efficiency_bench.compare import trial_record
from efficiency_bench.providers import OPUS, SOL

QUANTITIES = (('cost_usd', 'agent cost (USD)'), ('input', 'input tokens'), ('cached', 'cached input tokens'),
              ('write', 'cache write tokens'), ('output', 'output tokens'), ('calls', 'model calls'))


def load(root, model, unit, rep):
    trial = Path(root) / model / ('%s-r%d' % (unit, rep))
    if not (trial / 'result.json').exists():
        return None
    record = trial_record(trial)
    record['strict'] = sum(t['strict'] for t in record['tickets'])
    return record


def interval(drift, base_mean, units, draws=4000, seed=20261116):
    rng = random.Random(seed)
    ratios = []
    for _ in range(draws):
        pick = [rng.choice(units) for _ in units]
        ratios.append(sum(drift[u] for u in pick) / sum(base_mean[u] for u in pick))
    ratios.sort()
    return [ratios[int(.025 * draws)], ratios[int(.975 * draws)]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--agent', required=True, choices=('claude-code', 'codex'))
    parser.add_argument('--suite', default='suites/selection-noncoding.json')
    parser.add_argument('--suite-sha256', required=True)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--drift', required=True, type=Path)
    parser.add_argument('--drift-rep', type=int, default=1, help='repetition ID the rerun used')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    raw = (Path(__file__).resolve().parents[1] / args.suite).read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.suite_sha256:
        raise SystemExit('Suite changed: ' + args.suite)
    suite = json.loads(raw)
    model = OPUS if args.agent == 'claude-code' else SOL
    units = [t['id'] for t in suite['tasks']]
    base = {u: [load(args.baseline, model, u, r) for r in range(1, 6)] for u in units}
    drift = {u: load(args.drift, model, u, args.drift_rep) for u in units}
    missing = [u for u in units if drift[u] is None or None in base[u]]
    report = {'agent': args.agent, 'model': model, 'missing': missing}
    if missing:
        print('incomplete: ' + ', '.join(missing))
    units = [u for u in units if u not in missing]
    rows = {}
    fields = QUANTITIES + (('strict', 'strict solves'),)
    for key, name in fields:
        per_rep = [sum(base[u][r][key] for u in units) for r in range(5)]
        total = sum(drift[u][key] for u in units)
        rows[key] = {'name': name, 'rerun': total, 'baseline_mean': sum(per_rep) / 5,
                     'baseline_range': [min(per_rep), max(per_rep)],
                     'within_range': min(per_rep) <= total <= max(per_rep)}
    seconds = lambda recs: [s for r in recs for s in r['call_seconds']]
    base_seconds = seconds([r for u in units for r in base[u]])
    drift_seconds = seconds([drift[u] for u in units])
    rows['call_seconds'] = {'name': 'seconds per model call (mean)',
                            'rerun': sum(drift_seconds) / max(1, len(drift_seconds)),
                            'baseline_mean': sum(base_seconds) / max(1, len(base_seconds))}
    cost_mean = {u: sum(r['cost_usd'] for r in base[u]) / 5 for u in units}
    cost_drift = {u: drift[u]['cost_usd'] for u in units}
    rows['cost_usd']['ratio'] = sum(cost_drift.values()) / sum(cost_mean.values())
    rows['cost_usd']['ratio_interval'] = interval(cost_drift, cost_mean, units)
    if args.agent == 'claude-code':
        prefix = {}
        for name, root in (('baseline', args.baseline), ('rerun', args.drift)):
            found = {u: 0 for u in units}
            for u in units:
                for trial in Path(root, OPUS).glob(u + '-r*'):
                    receipts = sorted(trial.glob('provider/call-*.receipt.json'))
                    if receipts:
                        found[u] = max(found[u], json.loads(receipts[0].read_text())['cached_input_tokens'])
            prefix[name] = found
        fair_base = claude_fair.trial_costs([args.baseline], prefix=prefix['baseline'])
        fair_drift = claude_fair.trial_costs([args.drift], prefix=prefix['rerun'])
        fair_mean = {u: sum(fair_base['%s-r%d' % (u, r)][1] for r in range(1, 6)) / 5 for u in units}
        fair_rerun = {u: fair_drift['%s-r%d' % (u, args.drift_rep)][1] for u in units}
        per_rep = [sum(fair_base['%s-r%d' % (u, r)][1] for u in units) for r in range(1, 6)]
        rows['fair_cost_usd'] = {'name': 'fair-priced cost (USD)', 'rerun': sum(fair_rerun.values()),
                                 'baseline_mean': sum(per_rep) / 5, 'baseline_range': [min(per_rep), max(per_rep)],
                                 'within_range': min(per_rep) <= sum(fair_rerun.values()) <= max(per_rep),
                                 'ratio': sum(fair_rerun.values()) / sum(fair_mean.values()),
                                 'ratio_interval': interval(fair_rerun, fair_mean, units)}
    report['rows'] = rows
    key = 'fair_cost_usd' if 'fair_cost_usd' in rows else 'cost_usd'
    lo, hi = rows[key]['ratio_interval']
    report['drift_beyond_noise'] = (not rows[key]['within_range']) and not (lo <= 1 <= hi)
    print('%s (%s): rerun against the baseline\'s five repetitions, %d units' % (args.agent, model, len(units)))
    for key_name, row in rows.items():
        extra = ''
        if 'baseline_range' in row:
            extra = ', range %.4g-%.4g%s' % (row['baseline_range'][0], row['baseline_range'][1],
                                             '' if row['within_range'] else '  OUTSIDE')
        if 'ratio' in row:
            extra += '; ratio %.3f [%.3f, %.3f]' % (row['ratio'], *row['ratio_interval'])
        print('  %-32s rerun %.4g, baseline mean %.4g%s' % (row['name'], row['rerun'], row['baseline_mean'], extra))
    print('  drift beyond noise: %s' % ('YES' if report['drift_beyond_noise'] else 'no'))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
