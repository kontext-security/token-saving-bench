"""Long-bench comparison: session accounting from inventoried receipts, bootstrap, per-repetition and
prefix-normalized change. Synthetic trials only; no network."""

import json
from pathlib import Path
import tempfile
import unittest

from efficiency_bench import long_compare
from efficiency_bench.providers import OPUS, SOL

TASKS = {'k6': 1.0, 'scapy': 2.0}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def receipt(usd, cached, writes, model=OPUS):
    return {'model': model, 'input_tokens': cached + writes + 10, 'cached_input_tokens': cached,
            'cache_write_tokens': writes, 'output_tokens': 50, 'upper_usd': usd, 'input_cost_usd': 0.8 * usd}


def fake_session(root, model, task, rep, usd, strict=3, cold=(), stale=False):
    """One finished 5-ticket session: a warm call costing the rest of `usd`, and one cold start per entry of
    `cold` (cached tokens 0 = wrote the generic prefix, 18466 = read it), each costing 0.10."""
    trial = root / model / ('session-%s-v1-r%d' % (task, rep))
    listed = []

    def put(relative, value):
        write(trial / relative, value)
        listed.append(relative)
    put('result.json', {'status': 'completed', 'tickets': [
        {'grade': {'strict_success': i < strict, 'grade_complete': True},
         'workday': {'review_rounds': [{'decision': 'approve'}], 'changes_requested': 0}} for i in range(5)]})
    put('provider/call-0001.receipt.json', receipt(usd - 0.10 * len(cold), 50000, 500, model))
    for index, cached in enumerate(cold, 2):
        put('provider/call-%04d.receipt.json' % index, receipt(0.10, cached, 30000, model))
    put('ticket-00/review-1/receipt.json', {'upper_usd': 0.01})
    put('ticket-00/grader/judge/call-0001.receipt.json', {'upper_usd': 0.02})
    if stale:  # A replaced attempt's receipt the archive sync left behind: not in this trial's inventory.
        write(trial / 'provider/call-0099.receipt.json', receipt(5.0, 0, 0, model))
    write(trial / 'inventory.json', {'files': [{'path': p} for p in listed]})


def fake_arm(root, model, scale=1.0, cold=(), sessions=10, **extra):
    count = 0
    for task, usd in TASKS.items():
        for rep in range(1, 6):
            if count < sessions:
                fake_session(root, model, task, rep, usd * scale, cold=cold, **extra)
            count += 1
    return long_compare.sessions(root, model)


class LongCompareTests(unittest.TestCase):
    def test_costs_come_from_inventoried_receipts_and_identical_scaling_has_no_spread(self):
        with tempfile.TemporaryDirectory() as temp:
            base = fake_arm(Path(temp) / 'base', SOL)
            arm = fake_arm(Path(temp) / 'arm', SOL, scale=1.1, stale=True)
        report = long_compare.compare({'baseline': base, 'arm': arm}, SOL, draws=200)
        b, a = report['baseline'], report['arm']
        self.assertAlmostEqual(b['agent'], 5 * 1.0 + 5 * 2.0)
        self.assertAlmostEqual(a['agent'], 1.1 * 15.0)  # The stale $5 receipts are not counted.
        self.assertEqual((a['strict'], a['graded'], a['tickets'], a['rounds']), (30, 50, 50, 50))
        self.assertAlmostEqual(a['reviewer'], 0.10)
        self.assertAlmostEqual(a['grading'], 0.20)
        self.assertAlmostEqual(a['change'], 0.1)
        self.assertAlmostEqual(a['ci95'][0], 0.1)
        self.assertAlmostEqual(a['ci95'][1], 0.1)
        for value in a['per_repetition_change'] + list(a['per_task_change'].values()):
            self.assertAlmostEqual(value, 0.1)
        self.assertEqual(report['prefix_write_extra_usd'], 0.0)  # Codex: no generic-prefix normalization.
        self.assertAlmostEqual(a['change_prefix_normalized'], a['change'])

    def test_cold_starts_that_rewrite_the_generic_prefix_are_repriced_as_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            base = fake_arm(Path(temp) / 'base', OPUS, cold=(18466,))
            arm = fake_arm(Path(temp) / 'arm', OPUS, cold=(0, 18466))
        report = long_compare.compare({'baseline': base, 'arm': arm}, OPUS, draws=200)
        extra = 18466 * (5.0 - 0.20) / 1e6
        self.assertAlmostEqual(report['prefix_write_extra_usd'], extra)
        b, a = report['baseline'], report['arm']
        self.assertEqual((b['prefix_read'], b['prefix_wrote'], a['prefix_read'], a['prefix_wrote']), (10, 0, 10, 10))
        self.assertAlmostEqual(a['agent_prefix_normalized'], a['agent'] - 10 * extra)
        self.assertAlmostEqual(a['change'], 0.0)
        self.assertAlmostEqual(a['change_prefix_normalized'], -10 * extra / 15.0)
        self.assertAlmostEqual(a['per_repetition_change_prefix_normalized'][0], -2 * extra / 3.0)

    def test_incomplete_arms_get_no_change(self):
        with tempfile.TemporaryDirectory() as temp:
            base = fake_arm(Path(temp) / 'base', SOL)
            arm = fake_arm(Path(temp) / 'arm', SOL, sessions=9)
        report = long_compare.compare({'baseline': base, 'arm': arm}, SOL, draws=50)
        self.assertEqual(report['incomplete'], {'arm': 9})
        self.assertNotIn('change', report['arm'])


if __name__ == '__main__':
    unittest.main()
