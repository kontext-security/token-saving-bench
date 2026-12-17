"""Long-bench comparison: arms against their baseline over the ten five-ticket sessions.

Each session's agent cost comes from the receipts its own inventory lists
(compare.call_usage); reviewer and grading costs are reported apart. Intervals
resample each project's sessions with replacement, separately for arm and
baseline (4,000 draws), as in the 19-20 Oct long-bench results.

On Claude Code every ticket after a 6-minute gap starts with a cold cache. Its
first big write either reads Claude Code's own system prompt and tools (the
generic prefix) from another trial's cache or writes them again, depending on
what else ran in the workspace in the last five minutes. The prefix-normalized
cost reprices those writes as reads, so arms run at different times compare on
equal terms.
"""

import collections
import json
from pathlib import Path
import random
import sqlite3

from .compare import _own, call_usage, grading_usage, hook_audits, proxy_events
from .providers import CLAUDE_PRICES

# Claude Code 2.1.296's system prompt and tools, as read from another trial's cache (18,466/18,468 tokens).
GENERIC_PREFIX_TOKENS = 18466
GENERIC_PREFIX_READ = (18000, 18600)
COLD_WRITE_TOKENS = 10000  # A write this large means the conversation's cache had expired.


def cold_starts(trial, model):
    """Claude receipts: cold starts that read the generic prefix and those that wrote it again."""
    read = wrote = 0
    for receipt in _own(trial, sorted(Path(trial).glob('provider/call-*.receipt.json'))):
        r = json.loads(receipt.read_text())
        if r.get('model') != model or (r.get('cache_write_tokens') or 0) < COLD_WRITE_TOKENS:
            continue
        if r['cached_input_tokens'] < 1000:
            wrote += 1
        elif GENERIC_PREFIX_READ[0] <= r['cached_input_tokens'] <= GENERIC_PREFIX_READ[1]:
            read += 1
    return read, wrote


def method_audits(trial):
    """Hook audit reasons, and SWE-Pruner's questioned and pruned outputs."""
    rows = [json.loads(p.read_text()) for p in _own(trial, Path(trial).glob('native-home/method-artifacts/*/audit.json'))]
    pruned = [a for a in rows if a.get('reason') == 'pruned']
    return {'reasons': dict(collections.Counter(a.get('reason') for a in rows)),
            'questioned': sum(a.get('question_source') == 'context_focus_question' for a in rows),
            'pruned': len(pruned), 'pruned_raw_bytes': sum(a.get('raw_stdout_bytes') or 0 for a in pruned),
            'pruned_shown_bytes': sum(a.get('shown_stdout_bytes') or 0 for a in pruned),
            'pruner_calls': sum(bool(a.get('prune_attempted')) for a in rows)}


def rtk_history(trial):
    """Row counts of RTK's own history.db (Claude Code RTK arm), or None."""
    db = Path(trial) / 'native-home/.local/share/rtk/history.db'
    if not db.exists():
        return None
    con = sqlite3.connect('file:%s?mode=ro' % db, uri=True)
    try:
        tables = [t for (t,) in con.execute("select name from sqlite_master where type='table'")]
        return {t: con.execute('select count(*) from "%s"' % t).fetchone()[0] for t in tables}
    finally:
        con.close()


def session(trial, model):
    trial = Path(trial)
    result = json.loads((trial / 'result.json').read_text())
    usage = call_usage(trial / 'provider')
    tickets = result['tickets']
    read, wrote = cold_starts(trial, model)
    proxy = proxy_events(trial) if (trial / 'proxy').exists() else {}
    hooks = hook_audits(trial)
    return {'trial': trial.name, 'task': trial.name.rsplit('-r', 1)[0], 'rep': int(trial.name.rsplit('-r', 1)[1]),
            'agent': usage['cost_usd'], 'input_usd': usage['input_cost_usd'], 'output_usd': usage['output_cost_usd'],
            'calls': usage['calls'], 'input_tokens': usage['input'], 'cached': usage['cached'], 'writes': usage['write'],
            'output_tokens': usage['output'], 'first_cached': usage['first_fully_cached'],
            'reviewer': sum(json.loads(p.read_text())['upper_usd']
                            for p in _own(trial, trial.glob('ticket-*/review-*/receipt.json'))),
            'grading': grading_usage(trial)['grading_usd'],
            'strict': sum(bool((t.get('grade') or {}).get('strict_success')) for t in tickets),
            'graded': sum((t.get('grade') or {}).get('grade_complete') is True for t in tickets), 'tickets': len(tickets),
            'rounds': sum(len(t['workday']['review_rounds']) for t in tickets if t.get('workday')),
            'changes': sum(t['workday']['changes_requested'] for t in tickets if t.get('workday')),
            'prefix_read': read, 'prefix_wrote': wrote,
            'hook_wrapped': hooks['wrapped'], 'hook_changed': hooks['changed'], 'audits': method_audits(trial),
            'proxy_native_bytes': proxy.get('native_bytes', 0), 'proxy_upstream_bytes': proxy.get('upstream_bytes', 0),
            'proxy_fail_open': proxy.get('fail_open', 0), 'rtk_history': rtk_history(trial)}


def sessions(run_root, model):
    """Every finished session of one arm (run_root holds the model directory)."""
    return [session(t, model) for t in sorted(Path(run_root, model).glob('session-*')) if (t / 'result.json').exists()]


def prefix_extra_usd(model):
    """What one generic-prefix write costs beyond reading it (5-minute write minus read), or 0."""
    if model not in CLAUDE_PRICES:
        return 0.0
    _, write_5m, _, read, _ = CLAUDE_PRICES[model][0]
    return GENERIC_PREFIX_TOKENS * (write_5m - read) / 1e6


def resample(rows, key, rng):
    """One draw: each project's sessions resampled with replacement, summed."""
    total = 0.0
    for task in sorted({r['task'] for r in rows}):
        pool = [r for r in rows if r['task'] == task]
        total += sum(rng.choice(pool)[key] for _ in pool)
    return total


def interval(arm, base, key, draws=4000, seed=20261020):
    rng = random.Random(seed)
    values = sorted(resample(arm, key, rng) / resample(base, key, rng) - 1 for _ in range(draws))
    return [values[int(.025 * draws)], values[int(.975 * draws) - 1]]


def totals(rows):
    s = lambda key: sum(r[key] for r in rows)
    counts = collections.Counter()
    reasons = collections.Counter()
    for r in rows:
        counts.update({k: v for k, v in r['audits'].items() if k != 'reasons'})
        reasons.update(r['audits']['reasons'])
    rtk = collections.Counter()
    for r in rows:
        rtk.update(r['rtk_history'] or {})
    return {'sessions': len(rows), 'agent': s('agent'), 'agent_prefix_normalized': s('agent_normalized'),
            'input_usd': s('input_usd'), 'output_usd': s('output_usd'), 'calls': s('calls'),
            'input_tokens': s('input_tokens'), 'cached': s('cached'), 'writes': s('writes'),
            'output_tokens': s('output_tokens'),
            'cached_share': s('cached') / s('input_tokens') if s('input_tokens') else None,
            'reviewer': s('reviewer'), 'grading': s('grading'), 'strict': s('strict'), 'graded': s('graded'),
            'tickets': s('tickets'), 'rounds': s('rounds'), 'changes': s('changes'),
            'first_cached': sum(bool(r['first_cached']) for r in rows), 'prefix_read': s('prefix_read'),
            'prefix_wrote': s('prefix_wrote'), 'hook_wrapped': s('hook_wrapped'), 'hook_changed': s('hook_changed'),
            'audits': dict(counts, reasons=dict(reasons)), 'proxy_native_bytes': s('proxy_native_bytes'),
            'proxy_upstream_bytes': s('proxy_upstream_bytes'), 'proxy_fail_open': s('proxy_fail_open'),
            'rtk_history': dict(rtk) or None}


def compare(arms, model, draws=4000, seed=20261020):
    """arms: {name: [session records]}, the baseline first. Changes only for complete (10-session) arms."""
    extra = prefix_extra_usd(model)
    arms = {name: [dict(r, agent_normalized=r['agent'] - r['prefix_wrote'] * extra) for r in rows]
            for name, rows in arms.items()}
    base_name = next(iter(arms))
    base = arms[base_name]
    report = {'model': model, 'prefix_write_extra_usd': extra,
              'incomplete': {name: len(rows) for name, rows in arms.items() if len(rows) != 10}}
    for name, rows in arms.items():
        row = report[name] = totals(rows)
        if name == base_name or len(rows) != 10 or len(base) != 10:
            continue
        per_rep = lambda rs, key, rep: sum(r[key] for r in rs if r['rep'] == rep)
        for key, label in (('agent', ''), ('agent_normalized', '_prefix_normalized')):
            row['change' + label] = row['agent' + label] / report[base_name]['agent' + label] - 1
            row['ci95' + label] = interval(rows, base, key, draws, seed)
            row['per_repetition_change' + label] = [per_rep(rows, key, rep) / per_rep(base, key, rep) - 1
                                                     for rep in range(1, 6)]
        row['per_task_change'] = {task: sum(r['agent'] for r in rows if r['task'] == task)
                                  / sum(r['agent'] for r in base if r['task'] == task) - 1
                                  for task in sorted({r['task'] for r in rows})}
    return report
