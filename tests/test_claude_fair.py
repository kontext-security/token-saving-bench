"""Fair first-request pricing for Claude Code arms: the first request re-priced with the generic prefix
read and the rest written, later calls kept, changes paired over task identities. Synthetic trials; no network."""

import json
from pathlib import Path
import tempfile
import unittest

from efficiency_bench import claude_fair, compare
from efficiency_bench.arm_run import revised_suite
from efficiency_bench.providers import OPUS

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fake_arm(root, suite, first_cached=0, later_usd=0.05, trials=None):
    """Every trial: a 30,000-token first request (all written unless `first_cached`) and one later call."""
    for trial_id in list(compare.expected_trials(suite))[:trials]:
        trial = root / OPUS / trial_id
        input_cost = (first_cached * 0.20 + (30000 - first_cached) * 5.0) / 1e6
        write(trial / 'result.json', {'status': 'completed', 'tickets': []})
        write(trial / 'provider/call-0001.receipt.json', {'input_tokens': 30000, 'cached_input_tokens': first_cached,
              'upper_usd': input_cost + 0.002, 'input_cost_usd': input_cost})
        write(trial / 'provider/call-0002.receipt.json', {'input_tokens': 31000, 'cached_input_tokens': 30000,
              'upper_usd': later_usd, 'input_cost_usd': later_usd / 2})


class FairPricingTests(unittest.TestCase):
    def setUp(self):
        self.suite = revised_suite(ROOT)

    def test_first_request_reads_the_generic_prefix_and_writes_the_rest(self):
        with tempfile.TemporaryDirectory() as temp:
            fake_arm(Path(temp) / 'arm', self.suite, first_cached=22000)
            costs = claude_fair.trial_costs([Path(temp) / 'arm'])
            shifted = claude_fair.trial_costs([Path(temp) / 'arm'], shift=claude_fair.HEADROOM_PREFIX_SHIFT)
        raw, fair, cached = costs['swe-bench-sympy__sympy-12096-r1']
        g = claude_fair.GENERIC_PREFIX_20261013['swe-bench-sympy__sympy-12096']
        fair_first = (g * 0.20 + (30000 - g) * 5.0) / 1e6
        self.assertAlmostEqual(raw, (22000 * 0.20 + 8000 * 5.0) / 1e6 + 0.002 + 0.05)
        self.assertAlmostEqual(fair, fair_first + 0.002 + 0.05)  # The cross-trial read of task text is removed.
        self.assertEqual(cached, 22000)
        self.assertAlmostEqual(shifted['swe-bench-sympy__sympy-12096-r1'][1] - fair, 840 * (5.0 - 0.20) / 1e6)
        self.assertEqual(len(costs), 70)

    def test_changes_are_paired_over_identities_and_need_every_trial(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake_arm(root / 'base', self.suite)
            fake_arm(root / 'same', self.suite, first_cached=18000)
            fake_arm(root / 'dearer', self.suite, later_usd=0.10)
            fake_arm(root / 'short', self.suite, trials=69)
            base = claude_fair.trial_costs([root / 'base'])
            arms = {name: claude_fair.trial_costs([root / name]) for name in ('same', 'dearer', 'short')}
            with self.assertRaises(ValueError):
                claude_fair.trial_costs([root / 'base', root / 'base'])
        report = claude_fair.compare(base, arms, self.suite)
        same = report['same']['all']
        self.assertAlmostEqual(same['fair_change'], 0.0)  # What another trial cached no longer matters.
        self.assertLess(same['raw_change'], 0)
        for bound in same['fair_interval']:
            self.assertAlmostEqual(bound, 0.0)
        dearer = report['dearer']
        self.assertGreater(dearer['all']['fair_change'], 0)
        # Tasks differ only by two generic-prefix tokens, so every resampled mix gives almost the same change.
        self.assertAlmostEqual(dearer['all']['fair_interval'][0], dearer['all']['fair_change'], delta=1e-3)
        for value in dearer['per_repetition_fair_change']:
            self.assertAlmostEqual(value, dearer['all']['fair_change'])
        self.assertEqual(report['short'], {'trials': 69})


if __name__ == '__main__':
    unittest.main()
