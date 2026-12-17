"""Compare complete arms with the revised baseline; write JSON, CSV and Markdown tables.

Usage:
  compare-arms.py --baseline-trials DIR --baseline-report report.json --out DIR \
      --arm wrapper-off=RUN/gpt-6.1-sol --arm parsec=RUN_A/gpt-6.1-sol,RUN_B/gpt-6.1-sol ...
  compare-arms.py --harness claude-code --baseline-trials RUN/claude-opus-5-5 --out DIR --arm ...
Use --baseline-report only for a separately regraded Codex baseline. Fresh paired runs use their own grades.
Incomplete arms are listed with their coverage but get no savings or ranking.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficiency_bench.arm_run import revised_suite
from efficiency_bench.artifacts import save
from efficiency_bench.compare import (baseline_overrides, change, collect, paired_bootstrap, retired_charges,
                                      summarize)

KIND = {'caveman-skill': 'instructions (skill)', 'rtk': 'hooks only', 'wrapper-off': 'hooks only (ablation)',
        'swe-pruner': 'hooks only (SWE-Pruner, agent question)',
        'swe-pruner-task': 'hooks only (SWE-Pruner, task as question)', 'headroom': 'API proxy only', 'parsec': 'API proxy only',
        'caveman-proxy': 'API proxy only', 'caveman-proxy-mcp': 'API proxy + MCP tool'}
CLAUDE_KIND = dict(KIND, **{'rtk': 'hooks only (RTK rewrite hook + RTK.md)'})
HARNESS = {'codex': ('none (stock Codex)', 'Agent cost (Sol, incl. method calls)', KIND),
           'claude-code': ('none (stock Claude Code)', 'Agent cost (Opus 5.5 + helpers, incl. method calls)', CLAUDE_KIND)}


def pct(value):
    return '' if value is None else '%+.1f%%' % (100 * value)


def money(value):
    return '' if value is None else '$%.2f' % value


def rows(base, arms, harness='codex'):
    stock, cost_label, kinds = HARNESS[harness]
    columns = [('baseline', base)] + list(arms.items())
    def line(label, render):
        return [label] + [render(name, s) for name, s in columns]
    complete = lambda s: s['summary']['complete']
    b = base['summary']
    return [
        line('Method type', lambda n, s: stock if n == 'baseline' else kinds.get(n, '')),
        line('Coverage (trials / grades)', lambda n, s: '%d/70 · %d/110' % (s['summary']['completed_trials'], s['summary']['complete_grades'])),
        line('Measured on the wire, not estimated', lambda n, s: 'yes (native receipts)'),
        line('Strict task solves (/110)', lambda n, s: str(s['summary']['strict_passes']) if complete(s) else 'incomplete'),
        line('  SWE-bench / Terminal-Bench / SWE-Atlas', lambda n, s: ' · '.join(s['summary']['strict_by_source'].get(k, '-') for k in ('swe-bench', 'terminal-bench', 'swe-atlas')) if complete(s) else ''),
        line('  Strict passes per repetition', lambda n, s: ','.join(map(str, s['summary']['per_repetition_strict'])) if complete(s) else ''),
        line('  Full 5-ticket sessions passed (/10)', lambda n, s: str(s['summary']['full_sessions_passed']) if complete(s) else ''),
        line('  Strict-pass change, 95% paired CI', lambda n, s: '' if n == 'baseline' or not complete(s) else '%+d [%+d, %+d]' % (s['summary']['strict_passes'] - b['strict_passes'], *s['bootstrap']['strict_pass_change_95'])),
        line('Cuts output tokens', lambda n, s: '' if n == 'baseline' or not complete(s) else pct(change(s['summary']['output_tokens'], b['output_tokens']))),
        line('Cuts input tokens (raw)', lambda n, s: '' if n == 'baseline' or not complete(s) else pct(change(s['summary']['input_tokens'], b['input_tokens']))),
        line('Cuts input cost (cache-aware)', lambda n, s: '' if n == 'baseline' or not complete(s) else pct(change(s['summary']['input_cost_usd'], b['input_cost_usd']))),
        line('Cached share of input', lambda n, s: '%.1f%%' % (100 * s['summary']['cached_share']) if s['summary']['cached_share'] else ''),
        line(cost_label, lambda n, s: money(s['summary']['agent_usd']) + ('' if n == 'baseline' or not complete(s) else ' (%s)' % pct(change(s['summary']['agent_usd'], b['agent_usd'])))),
        line('  Agent cost change, 95% paired CI', lambda n, s: '' if n == 'baseline' or not complete(s) else '[%s, %s]' % tuple(pct(x) for x in s['bootstrap']['agent_cost_change_95'])),
        line('Agent cost per solved task', lambda n, s: money(s['summary']['agent_usd_per_strict_pass']) if complete(s) else ''),
        line('Flash grading cost', lambda n, s: money(s['summary']['grading_usd']) if s['summary']['grading_usd'] is not None else 'Flash regrade, see baseline report'),
        line('Retried attempts / their charges (not in agent cost)', lambda n, s: '' if n == 'baseline' else '%d / %s' % (s['summary']['retired_attempts'], money(s['summary']['retry_and_failure_upper_usd']))),
        line('Model calls', lambda n, s: str(s['summary']['calls'])),
        line('  trials whose first request was fully cached (shared)', lambda n, s: str(s['summary'].get('first_requests_fully_cached', ''))),
        line('Mean model call latency', lambda n, s: '%.2f s' % s['summary']['mean_call_seconds'] if s['summary']['mean_call_seconds'] else ''),
        line('  change vs baseline', lambda n, s: '' if n == 'baseline' or not complete(s) else '%+.2f s' % (s['summary']['mean_call_seconds'] - b['mean_call_seconds'])),
        line('Hook commands wrapped / changed', lambda n, s: '%d / %d' % (s['summary']['hook_wrapped'], s['summary']['hook_changed']) if s['summary']['hook_wrapped'] else ''),
        line('  hook output bytes shown / raw', lambda n, s: '%.1f%%' % (100 * s['summary']['hook_shown_bytes'] / s['summary']['hook_raw_bytes']) if s['summary']['hook_raw_bytes'] else ''),
        line('  mean hook overhead per wrapped command', lambda n, s: '%.0f ms' % s['summary']['hook_overhead_ms_mean'] if s['summary']['hook_overhead_ms_mean'] is not None else ''),
        line('Proxy requests / upstream calls / fail-opens', lambda n, s: '%d / %d / %d' % (s['summary']['proxy_requests'], s['summary']['proxy_upstream_requests'], s['summary']['proxy_fail_open']) if s['summary']['proxy_requests'] else ''),
        line('  request bytes sent upstream / from the agent', lambda n, s: '%.1f%%' % (100 * s['summary']['proxy_upstream_bytes'] / s['summary']['proxy_native_bytes']) if s['summary']['proxy_native_bytes'] else ''),
        line('  mean added latency per request (proxy)', lambda n, s: '%.2f s' % s['summary']['proxy_added_seconds_per_request'] if s['summary']['proxy_requests'] else ''),
        line('Sum of ticket coding wall time', lambda n, s: '%.1f h' % (s['summary']['ticket_wall_seconds'] / 3600)),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-trials', required=True, help='Model root(s), comma-separated for shards')
    parser.add_argument('--baseline-report', type=Path, help='Codex: the revised baseline report (its grades)')
    parser.add_argument('--harness', choices=sorted(HARNESS), default='codex')
    parser.add_argument('--arm', action='append', default=[])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--adjudications', type=Path,
                        help='JSON list of {arm, trial, ticket, strict, reason} for grades whose outcome is fixed')
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    suite = revised_suite(source)
    if args.harness != 'codex' and args.baseline_report:
        parser.error('--baseline-report applies only to a separately regraded Codex baseline')
    overrides = baseline_overrides(json.loads(args.baseline_report.read_text())) if args.baseline_report else None
    base_records = collect([Path(r) for r in args.baseline_trials.split(',')], suite, overrides)
    base = {'summary': summarize(base_records, suite)}
    if not base['summary']['complete']:
        raise RuntimeError('Baseline trials are incomplete: %s' % base['summary']['interrupted_trials'][:5])
    rulings = json.loads(args.adjudications.read_text()) if args.adjudications else []
    arms = {}
    for spec in args.arm:
        name, roots = spec.split('=', 1)
        records = collect([Path(r) for r in roots.split(',')], suite)
        for ruling in [r for r in rulings if r['arm'] == name]:
            ticket = records[ruling['trial']]['tickets'][ruling['ticket']]
            if ticket['complete'] or ticket['strict']:
                raise RuntimeError('Adjudication only applies to an incomplete, non-passing grade')
            ticket.update(complete=True, strict=bool(ruling['strict']), adjudicated=ruling['reason'])
        summary = summarize(records, suite)
        summary.update(retired_charges([Path(r) for r in roots.split(',')]))
        arms[name] = {'summary': summary, 'roots': roots.split(','),
                      'adjudications': [r for r in rulings if r['arm'] == name]}
        if summary['complete']:
            arms[name]['bootstrap'] = paired_bootstrap(base_records, records, suite)
    table = rows(base, arms, args.harness)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / 'comparison.json', {'baseline': base, 'arms': arms, 'table': table,
         'suite': 'suites/selection-revised.json', 'harness': args.harness,
         'baseline_report': str(args.baseline_report) if args.baseline_report else None})
    with (args.out / 'comparison.csv').open('w', newline='') as f:
        csv.writer(f).writerows([['metric', 'baseline'] + list(arms)] + table)
    md = ['| ' + ' | '.join(['metric', 'baseline'] + list(arms)) + ' |',
          '|' + '---|' * (len(arms) + 2)] + ['| ' + ' | '.join(r) + ' |' for r in table]
    (args.out / 'comparison.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
