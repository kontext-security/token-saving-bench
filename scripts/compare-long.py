"""Compare long-bench arms with their baseline (efficiency_bench/long_compare.py); write JSON, print a summary.

Usage (run where the archived arms are synced, e.g. an analysis VM):
  compare-long.py --model claude-opus-5-5 --out cclong.json \
      --arm baseline=runs/long/cc-long2-baseline --arm rtk=runs/long/cc-long2-rtk ...
Each DIR is an arm's run root (it holds the model directory). The first arm is the baseline.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficiency_bench.artifacts import save
from efficiency_bench.long_compare import compare, sessions


def pct(value):
    return '%+.1f%%' % (100 * value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='gpt-6.1-sol, gpt-6-astra or claude-opus-5-5')
    parser.add_argument('--arm', action='append', required=True, help='NAME=RUN_ROOT; the first is the baseline')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    arms = {name: sessions(root, args.model) for name, root in (a.split('=', 1) for a in args.arm)}
    report = compare(arms, args.model)
    save(args.out, {'report': report, 'sessions': arms})
    if report['incomplete']:
        print('incomplete arms (sessions):', report['incomplete'])
    for name in arms:
        r = report[name]
        print('%-15s agent $%6.2f  strict %d/%d (%d graded)  cached %.1f%%  writes %.2fM / reads %.1fM  '
              'rounds %d / changes %d  reviewer $%.2f  grading $%.2f  prefix read/wrote %d/%d' % (
                  name, r['agent'], r['strict'], r['tickets'], r['graded'], 100 * (r['cached_share'] or 0),
                  r['writes'] / 1e6, r['cached'] / 1e6, r['rounds'], r['changes'], r['reviewer'], r['grading'],
                  r['prefix_read'], r['prefix_wrote']))
        if 'change' in r:
            print('                change %s [%s, %s]  per repetition %s' % (
                pct(r['change']), pct(r['ci95'][0]), pct(r['ci95'][1]),
                ' '.join(pct(x) for x in r['per_repetition_change'])))
            if report['prefix_write_extra_usd']:
                print('                prefix-normalized %s [%s, %s]  per repetition %s' % (
                    pct(r['change_prefix_normalized']), pct(r['ci95_prefix_normalized'][0]),
                    pct(r['ci95_prefix_normalized'][1]),
                    ' '.join(pct(x) for x in r['per_repetition_change_prefix_normalized'])))
        print('                hooks %d wrapped / %d changed  audits %s  proxy %d -> %d bytes, %d fail-opens%s' % (
            r['hook_wrapped'], r['hook_changed'], json.dumps(r['audits']), r['proxy_native_bytes'],
            r['proxy_upstream_bytes'], r['proxy_fail_open'], '  rtk %s' % r['rtk_history'] if r['rtk_history'] else ''))


if __name__ == '__main__':
    main()
