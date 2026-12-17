"""Compare one agent's method arm (e.g. RTK, Headroom) with its baseline on the non-coding suite.

Usage: compare-noncoding.py --agent claude-code|codex --suite suites/selection-noncoding.json --suite-sha256 SHA
                            --baseline RUN_ROOT --arm RUN_ROOT [--label NAME] [--json OUT]

Never pools agents: run it once per agent. Reports, overall and per source:
- agent API cost from native receipts; on Claude Code also the fair
  first-request pricing (efficiency_bench/claude_fair.py), since arms on one key share the cached system prompt;
- strict solves (reward 1 in each source's own grader) with paired changes; intervals resample the 14 task units
  with all their repetitions (compare.paired_bootstrap);
- grading cost (the AA-LCR judge), which is the same kind of spend in both arms.
70 trials per arm only detect a large drop in solves; the intervals say how large.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficiency_bench import claude_fair
from efficiency_bench.compare import change, collect, paired_bootstrap, summarize
from efficiency_bench.planning import NONCODING_SOURCES
from efficiency_bench.providers import OPUS, SOL


def pct(value):
    return '-' if value is None else '%+.1f%%' % (100 * value)


def measured_prefix(model_roots, suite):
    """Each task's generic Claude Code prefix: the most first-request tokens any of its trials read from cache.

    Measure it per arm: a method that rewrites Claude Code's tools (Headroom) sends a shorter prefix."""
    found = {t['id']: 0 for t in suite['tasks']}
    for root in model_roots:
        for result in Path(root, OPUS).glob('*/result.json'):
            receipts = sorted(result.parent.glob('provider/call-*.receipt.json'))
            if receipts:
                task = result.parent.name.rsplit('-r', 1)[0]
                if task in found:
                    found[task] = max(found[task], json.loads(receipts[0].read_text())['cached_input_tokens'])
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--agent', required=True, choices=('claude-code', 'codex'))
    parser.add_argument('--suite', default='suites/selection-noncoding.json')
    parser.add_argument('--suite-sha256', required=True)
    parser.add_argument('--baseline', required=True, type=Path, help='baseline run root')
    parser.add_argument('--arm', required=True, type=Path, help='method arm run root')
    parser.add_argument('--label', default='method', help='name of the method arm in the report (e.g. rtk, headroom)')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    raw = (Path(__file__).resolve().parents[1] / args.suite).read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.suite_sha256:
        raise SystemExit('Suite changed: ' + args.suite)
    suite = json.loads(raw)
    model = OPUS if args.agent == 'claude-code' else SOL
    sources = {t['id']: t['source'] for t in suite['tasks']}
    label = args.label
    report = {'agent': args.agent, 'model': model, 'suite_sha256': args.suite_sha256, 'label': label}
    records = {}
    for name, root in (('baseline', args.baseline), (label, args.arm)):
        records[name] = collect([root / model], suite)
        summary = summarize(records[name], suite)
        by_source = {}
        for source in NONCODING_SOURCES:
            mine = {k: v for k, v in records[name].items() if sources[k.rsplit('-r', 1)[0]] == source}
            by_source[source] = {'agent_usd': sum(v['cost_usd'] for v in mine.values()),
                                 'strict': sum(t['strict'] for v in mine.values() for t in v['tickets']),
                                 'trials': len(mine)}
        summary['by_source'] = by_source
        report[name] = summary
    base, arm = report['baseline'], report[label]
    complete = base['complete'] and arm['complete']
    report['complete'] = complete
    if complete:
        report['bootstrap'] = paired_bootstrap(records['baseline'], records[label], suite)
        report['agent_cost_change'] = change(arm['agent_usd'], base['agent_usd'])
        report['strict_change'] = arm['strict_passes'] - base['strict_passes']
        report['by_source_change'] = {
            s: {'agent_cost': change(arm['by_source'][s]['agent_usd'], base['by_source'][s]['agent_usd']),
                'strict': '%d -> %d of %d' % (base['by_source'][s]['strict'], arm['by_source'][s]['strict'],
                                              base['by_source'][s]['trials'])}
            for s in NONCODING_SOURCES}
        if args.agent == 'claude-code':
            prefix = {name: measured_prefix([root], suite) for name, root in (('baseline', args.baseline),
                                                                               (label, args.arm))}
            costs = {name: claude_fair.trial_costs([root], prefix=prefix[name])
                     for name, root in (('baseline', args.baseline), (label, args.arm))}
            report['fair'] = claude_fair.compare(costs['baseline'], {label: costs[label]}, suite,
                                                 groups=NONCODING_SOURCES)[label]
            report['fair_prefix_tokens'] = prefix
    print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + '\n')


def print_report(r):
    label = r['label']
    base, arm = r['baseline'], r[label]
    print('%s (%s): %s against the baseline' % (r['agent'], r['model'], label))
    print(('  trials: baseline %d/%d, ' + label + ' %d/%d%s') % (base['completed_trials'], base['expected_trials'],
          arm['completed_trials'], arm['expected_trials'], '' if r['complete'] else '  (INCOMPLETE: no comparison)'))
    if not r['complete']:
        return
    ci = r['bootstrap']
    print('  agent cost: $%.2f -> $%.2f, %s [%s, %s]' % (
        base['agent_usd'], arm['agent_usd'], pct(r['agent_cost_change']), pct(ci['agent_cost_change_95'][0]),
        pct(ci['agent_cost_change_95'][1])))
    if 'fair' in r:
        fair = r['fair']['all']
        print('  fair first-request pricing: %s [%s, %s]' % (pct(fair['fair_change']), pct(fair['fair_interval'][0]),
                                                             pct(fair['fair_interval'][1])))
    print('  strict solves: %d -> %d of %d, change %+d [%+d, %+d]' % (
        base['strict_passes'], arm['strict_passes'], base['complete_grades'], r['strict_change'],
        ci['strict_pass_change_95'][0], ci['strict_pass_change_95'][1]))
    for source, row in r['by_source_change'].items():
        print('    %-26s cost %s, strict %s' % (source, pct(row['agent_cost']),
                                                                 row['strict']))
    if arm['hook_wrapped']:
        print('  hook: %d outputs wrapped, %d changed, %.0f KB -> %.0f KB' % (
            arm['hook_wrapped'], arm['hook_changed'], arm['hook_raw_bytes'] / 1024, arm['hook_shown_bytes'] / 1024))
    if arm['proxy_requests']:
        print('  proxy: %d requests in, %d upstream, request bytes %.1f MB -> %.1f MB, %d fail-opens' % (
            arm['proxy_requests'], arm['proxy_upstream_requests'], arm['proxy_native_bytes'] / 1e6,
            arm['proxy_upstream_bytes'] / 1e6, arm['proxy_fail_open']))
    print('  model calls %d (baseline %d); judge (AA-LCR) $%.4f baseline, $%.4f %s' % (
        arm['calls'], base['calls'], base['grading_usd'] or 0, arm['grading_usd'] or 0, label))


if __name__ == '__main__':
    main()
