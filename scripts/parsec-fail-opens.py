"""Why did a Parsec arm fail open? Break down its scorer calls from an archived run root, offline.

Usage: parsec-fail-opens.py RUN_ROOT [--suite suites/selection-noncoding.json] [--json OUT]

Per trial (RUN_ROOT/<model>/<trial>/proxy/) the scorer tap keeps scorer/brain-NNNN.timing.json (seconds, fail-open
kind) and brain-NNNN.input.bin (the request body: JSON, often gzipped, empty for GET calls), plus fail-open.jsonl
(when each failure happened), brain.log (one line per scoring answer, written when the answer is ready) and proxy.log.
Per source the report gives:
- scoring calls (POST), fail-opens by kind and the median seconds of the calls answered in time;
- the start-up block: fail-opens sent before the brain's first answer, trials whose brain first answered only after
  the agent's last request, trials whose proxy froze the full tool roster because the scorer was unavailable, and
  the delay from a failed first scoring call to the brain's first answer;
- per scoring call, the texts the brain had to embed (each node's piece, command and head, the task and system text,
  the tool schemas), less texts sent earlier in the trial, which its exact-text embedding cache already holds, and
  how often calls of each size timed out;
- the queue: the brain scores one call at a time, so a timed-out call either took over 10 s itself or waited behind an
  earlier call. Only trials whose brain answered every call before it was stopped can be matched call by call.
It reads files only and makes no network calls.
"""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re

BUCKETS = ((0, 4), (5, 16), (17, 48), (49, None))
WAITED = 1.0  # seconds in the brain's queue that count as waiting behind an earlier call


def stamp(text, fmt):
    return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp()


def request_body(path):
    """The request as JSON, or None for a GET (archived as an empty body)."""
    raw = path.read_bytes() if path.exists() else b''
    if not raw:
        return None
    return json.loads(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)


def embedded_texts(request):
    texts = []
    for node in request.get('nodes', []):
        texts += [node.get('text'), node.get('cmd'), node.get('head')]
    texts += [request.get('task_text'), request.get('sys_text')]
    texts += [tool.get('schema_text') for tool in request.get('tools', [])]
    return [t for t in texts if t]


def lines(path):
    return path.read_text(errors='replace').splitlines() if path.exists() else []


def trial(proxy):
    """One trial's scoring calls and timeline, from its proxy/ directory."""
    seen, calls = set(), []
    for timing_path in sorted((proxy / 'scorer').glob('brain-*.timing.json')):
        request = request_body(timing_path.with_name(timing_path.name.replace('.timing.json', '.input.bin')))
        if request is None:
            continue
        timing = json.loads(timing_path.read_text())
        new = set(embedded_texts(request)) - seen
        seen |= new
        calls.append({'sequence': int(re.search(r'brain-(\d+)', timing_path.name).group(1)),
                      'path': 'tools' if 'tools' in request else 'trace', 'seconds': timing['seconds'],
                      'fail_open': timing['fail_open'], 'new_texts': len(new)})
    fails = [json.loads(line) for line in lines(proxy / 'fail-open.jsonl') if line.strip()]
    answers = [stamp(line[:23], '%Y-%m-%d %H:%M:%S,%f') for line in lines(proxy / 'brain.log')
               if 'parsec_brain.app score/' in line]
    proxy_log = lines(proxy / 'proxy.log')
    served = [stamp(line[:26], '%Y-%m-%dT%H:%M:%S.%f') for line in proxy_log if 'request served' in line]
    first_answer = answers[0] if answers else None
    sends = sorted(f['at'] - f['seconds'] for f in fails)
    first_failed = bool(calls) and calls[0]['fail_open'] is not None and bool(sends)
    failed_at = {f['sequence']: f['at'] for f in fails}
    matched = len(answers) == len(calls) and all(c['sequence'] in failed_at for c in calls if c['fail_open'])
    if matched:
        previous = None
        for call, answer in zip(calls, answers):
            # The brain logs an answer when it is ready; a failed call was sent `seconds` before the tap gave up.
            sent = failed_at[call['sequence']] - call['seconds'] if call['fail_open'] else answer - call['seconds']
            call['queued'] = max(0.0, previous - sent) if previous is not None else 0.0
            call['work'] = answer - max(sent, previous if previous is not None else sent)
            previous = answer
    return {'calls': calls, 'fail_kinds': [f['kind'] for f in fails], 'queue_matched': matched,
            'before_first_answer': sum(1 for s in sends if first_answer is None or s < first_answer),
            'answered_after_last_request': first_answer is None or (bool(served) and first_answer > served[-1]),
            'roster_frozen': any('scorer unavailable at roster freeze' in line for line in proxy_log),
            'first_answer_delay': (first_answer - sends[0]) if first_failed and first_answer else None,
            'requests': len(served), 'span': served[-1] - served[0] if served else 0.0}


def quantile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))] if values else None


def summarize(trials):
    calls = [c for t in trials for c in t['calls']]
    answered = [c['seconds'] for c in calls if c['fail_open'] is None]
    delays = [t['first_answer_delay'] for t in trials if t['first_answer_delay'] is not None]
    kinds = {}
    for t in trials:
        for kind in t['fail_kinds']:
            kinds[kind] = kinds.get(kind, 0) + 1
    by_size = {}
    for lo, hi in BUCKETS:
        mine = [c for c in calls if c['new_texts'] >= lo and (hi is None or c['new_texts'] <= hi)]
        by_size['%d-%s' % (lo, hi if hi is not None else '')] = {
            'calls': len(mine), 'timed_out': sum(1 for c in mine if c['fail_open'])}
    queued = [c for t in trials if t['queue_matched'] for c in t['calls']]
    queue = {'trials': sum(t['queue_matched'] for t in trials), 'calls': len(queued),
             'timed_out': sum(1 for c in queued if c['fail_open']),
             'timed_out_waiting': sum(1 for c in queued if c['fail_open'] and c['queued'] >= WAITED),
             'work_p50': quantile([c['work'] for c in queued], .5),
             'work_p90': quantile([c['work'] for c in queued], .9),
             'work_max': quantile([c['work'] for c in queued], 1)}
    return {'trials': len(trials), 'scoring_calls': len(calls), 'queue': queue,
            'scoring_fail_opens': sum(1 for c in calls if c['fail_open']), 'fail_open_kinds': kinds,
            'answered_seconds_p50': quantile(answered, .5),
            'before_first_answer': sum(t['before_first_answer'] for t in trials),
            'answered_after_last_request': sum(t['answered_after_last_request'] for t in trials),
            'roster_frozen': sum(t['roster_frozen'] for t in trials),
            'first_answer_delay_p50': quantile(delays, .5), 'first_answer_delay_p90': quantile(delays, .9),
            'requests_per_trial': sum(t['requests'] for t in trials) / max(1, len(trials)),
            'span_p50': quantile([t['span'] for t in trials], .5),
            'new_texts': by_size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_root', type=Path)
    parser.add_argument('--suite', default='suites/selection-noncoding.json')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    suite = json.loads((Path(__file__).resolve().parents[1] / args.suite).read_text())
    sources = {t['id']: t['source'] for t in suite['tasks']}
    trials = {}
    for proxy in sorted(args.run_root.glob('*/*/proxy')):
        source = sources.get(proxy.parent.name.rsplit('-r', 1)[0], 'other')
        trials.setdefault(source, []).append(trial(proxy))
    report = {source: summarize(rows) for source, rows in trials.items()}
    report['all'] = summarize([row for rows in trials.values() for row in rows])
    print('%s: Parsec scorer calls by source' % args.run_root)
    fmt = lambda v: '-' if v is None else '%.1f' % v
    for source, r in report.items():
        print('  %-26s %2d trials, %4d scoring calls, %4d fail-opens %s, answered calls p50 %s s' % (
            source, r['trials'], r['scoring_calls'], r['scoring_fail_opens'], r['fail_open_kinds'],
            fmt(r['answered_seconds_p50'])))
        print('  %-26s start-up: %d fail-opens before the first answer, first answer after the last request in %d, '
              'roster frozen in %d, delay p50 %s s p90 %s s; %.1f requests per trial over p50 %s s' % (
                  '', r['before_first_answer'], r['answered_after_last_request'], r['roster_frozen'],
                  fmt(r['first_answer_delay_p50']), fmt(r['first_answer_delay_p90']), r['requests_per_trial'],
                  fmt(r['span_p50'])))
        print('  %-26s new texts embedded per call: %s' % ('', ', '.join(
            '%s: %d/%d timed out' % (k, v['timed_out'], v['calls']) for k, v in r['new_texts'].items())))
        qu = r['queue']
        print('  %-26s queue (%d trials answered every call): %d of %d timeouts waited behind an earlier call; '
              'brain work per call p50 %s s, p90 %s s, max %s s' % (
                  '', qu['trials'], qu['timed_out_waiting'], qu['timed_out'], fmt(qu['work_p50']),
                  fmt(qu['work_p90']), fmt(qu['work_max'])))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
