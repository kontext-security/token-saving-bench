"""Paired arm-versus-baseline comparison from saved native trial artifacts.

Every number comes from saved provider receipts, grades and method audits. The
baseline's ticket outcomes come from the revised baseline report (Flash-judged
Atlas grades); its native usage comes from the same saved provider receipts.
Arms are compared only on the identical 70-trial / 110-ticket matrix.
"""

import json
import math
from pathlib import Path
import random
import statistics

from .arm_run import units
from .providers import OPENAI_PRICES, SOL

PRICE_PER_MILLION = {'write': 2.5, 'plain': 2.0, 'read': 0.1, 'output': 10.0}


def _json(path):
    return json.loads(Path(path).read_text())


def _own(trial, paths):
    """Only the files a finished trial listed in its own inventory. Arms are archived by a sync that never
    deletes, so a retried trial's archived folder can still hold files of the attempt it replaced."""
    listing = Path(trial) / 'inventory.json'
    if not listing.exists():
        return list(paths)
    listed = {f['path'] for f in _json(listing).get('files', [])}
    return [p for p in paths if str(Path(p).relative_to(trial)) in listed]


def call_usage(provider):
    """Sum native receipts and gateway wall time for one trial's provider directory."""
    totals = {'calls': 0, 'input': 0, 'cached': 0, 'write': 0, 'output': 0, 'reasoning': 0, 'first_fully_cached': False,
              'cost_usd': 0.0, 'input_cost_usd': 0.0, 'output_cost_usd': 0.0, 'call_seconds': []}
    for receipt in _own(Path(provider).parent, sorted(Path(provider).glob('call-*.receipt.json'))):
        r = _json(receipt)
        total, cached, output = r['input_tokens'], r['cached_input_tokens'], r['output_tokens']
        write = r.get('cache_write_tokens') or 0
        factor = 2 if total > 272000 else 1
        if totals['calls'] == 0:
            # A trial's own first request can only be fully cached if another trial sent the same one.
            totals['first_fully_cached'] = total > 1024 and cached >= total - 64
        totals['calls'] += 1
        totals['input'] += total; totals['cached'] += cached; totals['write'] += write
        totals['output'] += output; totals['reasoning'] += r.get('reasoning_tokens') or 0
        totals['cost_usd'] += r['upper_usd']
        # Claude receipts price input exactly per model and cache line; Sol's are derived here.
        # Sol receipts carry no model field; Astra's do.
        plain_rate, write_rate, read_rate, _ = OPENAI_PRICES.get(r.get('model'), OPENAI_PRICES[SOL])
        input_cost = r['input_cost_usd'] if 'input_cost_usd' in r else (
            write * write_rate + (total - cached - write) * plain_rate + cached * read_rate) * factor / 1e6
        totals['input_cost_usd'] += input_cost
        totals['output_cost_usd'] += r['upper_usd'] - input_cost
        http = receipt.with_name(receipt.name.replace('.receipt.json', '.http.json'))
        if http.exists():
            seconds = _json(http).get('wall_seconds')
            if isinstance(seconds, (int, float)):
                totals['call_seconds'].append(seconds)
    return totals


def grading_usage(trial):
    cost, calls = 0.0, 0
    for receipt in _own(trial, Path(trial).glob('ticket-*/grader/judge/call-*.receipt.json')):
        cost += _json(receipt)['upper_usd']; calls += 1
    return {'grading_calls': calls, 'grading_usd': cost}


def hook_audits(trial):
    audits = [_json(p) for p in _own(trial, Path(trial).glob('native-home/method-artifacts/*/audit.json'))]
    return {'wrapped': len(audits), 'changed': sum(1 for a in audits if a.get('changed')),
            'raw_bytes': sum(a.get('raw_stdout_bytes') or 0 for a in audits),
            'shown_bytes': sum(a.get('shown_stdout_bytes') or 0 for a in audits),
            'overhead_ms': [(a.get('prepare_ms') or 0) + (a.get('formatter_ms') or 0) for a in audits]}


def proxy_events(trial):
    """Proxy requests, fail-opens, bytes and time the proxy added beyond upstream calls."""
    proxy = Path(trial) / 'proxy'
    summary = proxy / 'fail-open-summary.json'
    events = _json(summary) if summary.exists() else {}
    def counting(path):
        # Free token counts (Claude Code's own, Parsec's counterfactual probe) are not generations.
        timing = path.with_name(path.name.replace('.input.bin', '.timing.json'))
        if timing.exists() and 'path' in _json(timing):
            return _json(timing)['path'].split('?')[0].endswith('/count_tokens')
        try:
            body = json.loads(path.read_bytes() or b'{}')
        except ValueError:
            return False
        return isinstance(body, dict) and str(body.get('model', '')).startswith('claude-') and 'max_tokens' not in body
    inputs = lambda side: [p for p in _own(trial, proxy.glob(side + '-*.input.bin')) if not counting(p)]
    seconds = lambda side: sum(_json(p.with_name(p.name.replace('.input.bin', '.timing.json'))).get('total_seconds') or 0
                               for p in inputs(side) if p.with_name(p.name.replace('.input.bin', '.timing.json')).exists())
    size = lambda side: sum(p.stat().st_size for p in inputs(side))
    native = len(inputs('native'))
    return {'proxy_requests': native, 'upstream_requests': len(inputs('gateway')),
            'fail_open': events.get('total', 0) if isinstance(events, dict) else 0,
            'native_bytes': size('native'), 'upstream_bytes': size('gateway'),
            'added_seconds': seconds('native') - seconds('gateway') if native else 0.0}


def trial_record(trial):
    trial = Path(trial)
    result = _json(trial / 'result.json')
    record = {'trial_id': trial.name, 'status': result.get('status'),
              'tickets': [{'strict': bool((t.get('grade') or {}).get('strict_success')),
                           'complete': (t.get('grade') or {}).get('grade_complete') is True,
                           'wall_seconds': t.get('wall_seconds')} for t in result.get('tickets', [])]}
    record.update(call_usage(trial / 'provider'))
    record.update(grading_usage(trial))
    record['hooks'] = hook_audits(trial)
    record['proxy'] = proxy_events(trial)
    return record


def retired_charges(model_roots):
    """Charges of attempts moved aside for retry, plus conservatively booked failed calls."""
    usd, attempts, failed_calls = 0.0, 0, 0
    for root in model_roots:
        for attempt in (Path(root).parent / 'retired-attempts').glob('*'):
            attempts += 1
            usd += sum(_json(p)['upper_usd'] for p in attempt.glob('provider/call-*.receipt.json'))
            usd += sum(_json(p)['upper_usd'] for p in attempt.glob('ticket-*/grader/judge/call-*.receipt.json'))
            booked = [_json(p)['conservative_upper_usd'] for p in attempt.glob('provider/call-*.accounting.json')]
            usd += sum(booked); failed_calls += len(booked)
        for trial in Path(root).glob('*'):
            booked = [_json(p)['conservative_upper_usd'] for p in trial.glob('provider/call-*.accounting.json')]
            usd += sum(booked); failed_calls += len(booked)
    return {'retired_attempts': attempts, 'conservatively_booked_failed_calls': failed_calls,
            'retry_and_failure_upper_usd': usd}


def expected_trials(suite, repetitions=(1, 2, 3, 4, 5)):
    return {u['id'] + '-r' + str(r): u for r in repetitions for u in units(suite)}


def collect(model_roots, suite, ticket_override=None):
    """Load one arm (possibly sharded over several run roots) into per-trial records."""
    expected = expected_trials(suite)
    records = {}
    for root in model_roots:
        for trial_id in expected:
            path = Path(root) / trial_id
            if (path / 'result.json').exists():
                if trial_id in records:
                    raise ValueError('Trial appears in more than one shard: ' + trial_id)
                records[trial_id] = trial_record(path)
    if ticket_override:
        for trial_id, record in records.items():
            outcomes = [ticket_override.get('%s/ticket-%02d' % (trial_id, i))
                        for i in range(len(expected[trial_id]['ticket_ids']))]
            if None in outcomes:
                raise ValueError('Baseline grade missing for ' + trial_id)
            record['tickets'] = [dict(t, **o) for t, o in zip(
                record['tickets'] or [{}] * len(outcomes), outcomes)]
            record['status'] = 'completed'
            # Saved trial folders keep the original judge's receipts; the
            # overriding Flash regrade is accounted in the baseline report.
            record['grading_usd'], record['grading_calls'] = None, None
    return records


def baseline_overrides(report):
    rows = report['actual_source_grade_records']
    return {r['ticket']: {'strict': r['grade']['strict_success'] is True,
                          'complete': r['grade']['grade_complete'] is True} for r in rows}


def summarize(records, suite):
    expected = expected_trials(suite)
    sources = {t['id']: t['source'] for t in suite['tasks']}
    done = {k: v for k, v in records.items()
            if v['status'] == 'completed' and len(v['tickets']) == len(expected[k]['ticket_ids'])
            and all(t['complete'] for t in v['tickets'])}
    tickets = [(k, i, t) for k, v in done.items() for i, t in enumerate(v['tickets'])]
    by_source = {}
    for trial_id, index, ticket in tickets:
        source = sources[expected[trial_id]['ticket_ids'][index]]
        row = by_source.setdefault(source, [0, 0]); row[0] += ticket['strict']; row[1] += 1
    sessions = [v for k, v in done.items() if expected[k]['kind'] == 'session']
    calls = [s for v in done.values() for s in v['call_seconds']]
    hooks = [v['hooks'] for v in done.values()]
    total = lambda key: sum(v[key] for v in done.values())
    strict = sum(t['strict'] for _, _, t in tickets)
    summary = {
        'complete': len(done) == len(expected), 'completed_trials': len(done), 'expected_trials': len(expected),
        'interrupted_trials': sorted(k for k, v in records.items() if k not in done),
        'complete_grades': len(tickets), 'strict_passes': strict,
        'strict_by_source': {k: '%d/%d' % tuple(v) for k, v in sorted(by_source.items())},
        'full_sessions_passed': sum(all(t['strict'] for t in v['tickets']) for v in sessions),
        'sessions': len(sessions),
        'per_repetition_strict': [sum(t['strict'] for k, v in done.items() if k.endswith('-r%d' % r)
                                      for t in v['tickets']) for r in range(1, 6)],
        'calls': total('calls'), 'input_tokens': total('input'), 'cached_input_tokens': total('cached'),
        'first_requests_fully_cached': sum(1 for v in done.values() if v.get('first_fully_cached')),
        'cache_write_tokens': total('write'), 'output_tokens': total('output'),
        'reasoning_tokens': total('reasoning'), 'agent_usd': total('cost_usd'),
        'input_cost_usd': total('input_cost_usd'), 'output_cost_usd': total('output_cost_usd'),
        'grading_usd': None if any(v['grading_usd'] is None for v in done.values()) else total('grading_usd'),
        'mean_call_seconds': statistics.mean(calls) if calls else None,
        'median_call_seconds': statistics.median(calls) if calls else None,
        'hook_wrapped': sum(h['wrapped'] for h in hooks), 'hook_changed': sum(h['changed'] for h in hooks),
        'hook_raw_bytes': sum(h['raw_bytes'] for h in hooks), 'hook_shown_bytes': sum(h['shown_bytes'] for h in hooks),
        'hook_overhead_ms_mean': statistics.mean([x for h in hooks for x in h['overhead_ms']])
        if any(h['overhead_ms'] for h in hooks) else None,
        'proxy_requests': sum(v['proxy']['proxy_requests'] for v in done.values()),
        'proxy_fail_open': sum(v['proxy']['fail_open'] for v in done.values()),
        'proxy_upstream_requests': sum(v['proxy']['upstream_requests'] for v in done.values()),
        'proxy_native_bytes': sum(v['proxy']['native_bytes'] for v in done.values()),
        'proxy_upstream_bytes': sum(v['proxy']['upstream_bytes'] for v in done.values()),
        'proxy_added_seconds_per_request': sum(v['proxy']['added_seconds'] for v in done.values())
        / max(1, sum(v['proxy']['proxy_requests'] for v in done.values())),
        'ticket_wall_seconds': sum(t['wall_seconds'] or 0 for _, _, t in tickets),
    }
    summary['cached_share'] = summary['cached_input_tokens'] / summary['input_tokens'] if summary['input_tokens'] else None
    summary['agent_usd_per_strict_pass'] = summary['agent_usd'] / strict if strict else None
    return summary


def paired_bootstrap(baseline, arm, suite, draws=2000, seed=20261011):
    """Resample the 14 trial identities, keeping all repetitions and session tickets together."""
    identities = [u['id'] for u in units(suite)]
    def totals(records, chosen):
        cost = strict = 0
        for identity in chosen:
            for r in range(1, 6):
                v = records[identity + '-r%d' % r]
                cost += v['cost_usd']; strict += sum(t['strict'] for t in v['tickets'])
        return cost, strict
    rng = random.Random(seed)
    cost_change, strict_change = [], []
    for _ in range(draws):
        chosen = [rng.choice(identities) for _ in identities]
        (bc, bs), (ac, as_) = totals(baseline, chosen), totals(arm, chosen)
        cost_change.append(ac / bc - 1); strict_change.append(as_ - bs)
    q = lambda values, p: sorted(values)[min(len(values) - 1, int(p * len(values)))]
    return {'agent_cost_change_95': [q(cost_change, .025), q(cost_change, .975)],
            'strict_pass_change_95': [q(strict_change, .025), q(strict_change, .975)], 'draws': draws}


def change(arm, base):
    return None if not base or arm is None else arm / base - 1
