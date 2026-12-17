"""Fair first-request pricing for Claude Code arms (16 Oct 2026).

Arms that share an Anthropic workspace share its prompt cache, so a trial's
first request can read task text another trial wrote. Fair pricing charges
every trial's first request the way a user starting that task pays it: Claude
Code's own system prompt and tools (the generic prefix) read from cache, and
everything after it written at the 5-minute rate. Later calls keep their
receipts. This removes reads of task text cached by other trials and cold
starts caused by the schedule, and keeps every token a method adds. Changes
are paired over the 14 task identities (2,000 draws).
"""

import json
from pathlib import Path
import random

from .arm_run import units
from .compare import _own
from .providers import CLAUDE_PRICES, OPUS

# The generic prefix (Claude Code 2.1.296's system prompt and tools) each task's first request read on 13 Oct,
# measured across the arms that send it unchanged. Headroom's rewritten tools are 840 tokens shorter.
GENERIC_PREFIX_20261013 = {
    'session-k6-v1': 18468, 'session-scapy-v1': 18466,
    'swe-atlas-task-69391d8d1ce51c407be1e533': 18466, 'swe-atlas-task-697e7458be1623d850a88838': 18466,
    'swe-atlas-task-69d196f015a150488265afb4': 18466, 'swe-atlas-task-69d196f015a150488265afbb': 18468,
    'swe-bench-django__django-15268': 18468, 'swe-bench-pydata__xarray-4966': 18468,
    'swe-bench-pytest-dev__pytest-7205': 18468, 'swe-bench-sympy__sympy-12096': 18468,
    'terminal-bench-cancel-async-tasks': 18466, 'terminal-bench-db-wal-recovery': 18466,
    'terminal-bench-log-summary-date-ranges': 18466, 'terminal-bench-openssl-selfsigned-cert': 18466}
HEADROOM_PREFIX_SHIFT = -840


def trial_costs(run_roots, model=OPUS, prefix=GENERIC_PREFIX_20261013, shift=0):
    """{trial_id: (as measured, fair, first request's cached tokens)} for one arm, possibly over several roots."""
    _, write_5m, _, read, _ = CLAUDE_PRICES[model][0]
    costs = {}
    for root in run_roots:
        for result in sorted(Path(root, model).glob('*/result.json')):
            trial = result.parent
            receipts = [json.loads(p.read_text()) for p in _own(trial, sorted(trial.glob('provider/call-*.receipt.json')))]
            if not receipts:
                continue
            first = receipts[0]
            g = prefix[trial.name.rsplit('-r', 1)[0]] + shift
            fair_input = (min(g, first['input_tokens']) * read + max(0, first['input_tokens'] - g) * write_5m) / 1e6
            usd = sum(r['upper_usd'] for r in receipts)
            if trial.name in costs:
                raise ValueError('Trial appears in more than one root: ' + trial.name)
            costs[trial.name] = (usd, usd - first['input_cost_usd'] + fair_input, first['cached_input_tokens'])
    return costs


def paired_interval(base, arm, ids, draws=2000, seed=20261016):
    """95% interval of the arm/base cost ratio minus 1, resampling task identities (each with all repetitions)."""
    rng = random.Random(seed)
    changes = []
    for _ in range(draws):
        pick = [rng.choice(ids) for _ in ids]
        changes.append(sum(arm[i] for i in pick) / sum(base[i] for i in pick) - 1)
    changes.sort()
    return [changes[int(.025 * draws)], changes[int(.975 * draws)]]


def compare(base, arms, suite, repetitions=(1, 2, 3, 4, 5), groups=('swe-bench', 'terminal-bench', 'swe-atlas')):
    """base and arms[name]: trial_costs results. Per source and overall, as measured and fair."""
    source = {t['id']: t['source'] for t in suite['tasks']}
    identity_source = {u['id']: 'swe-atlas' if u['kind'] == 'session' else source[u['id']] for u in units(suite)}
    expected = len(identity_source) * len(repetitions)
    report = {}
    for name, costs in arms.items():
        row = report[name] = {'trials': len(costs)}
        if len(costs) != expected or len(base) != expected:
            continue
        for group in tuple(groups) + ('all',):
            ids = [i for i, s in identity_source.items() if group == 'all' or s == group]
            per_identity = lambda costs, k: {i: sum(costs['%s-r%d' % (i, r)][k] for r in repetitions) for i in ids}
            b_raw, a_raw, b_fair, a_fair = per_identity(base, 0), per_identity(costs, 0), per_identity(base, 1), per_identity(costs, 1)
            row[group] = {'raw_usd': sum(a_raw.values()), 'fair_usd': sum(a_fair.values()),
                          'raw_change': sum(a_raw.values()) / sum(b_raw.values()) - 1,
                          'fair_change': sum(a_fair.values()) / sum(b_fair.values()) - 1,
                          'raw_interval': paired_interval(b_raw, a_raw, ids),
                          'fair_interval': paired_interval(b_fair, a_fair, ids)}
        by_rep = lambda costs, k, r: sum(v[k] for t, v in costs.items() if t.endswith('-r%d' % r))
        row['per_repetition_fair_change'] = [by_rep(costs, 1, r) / by_rep(base, 1, r) - 1 for r in repetitions]
        row['first_request_cached_tokens'] = sorted({v[2] for v in costs.values()})
    return report
