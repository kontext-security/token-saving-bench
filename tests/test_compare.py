import json
from pathlib import Path
import tempfile
import unittest

from efficiency_bench import compare
from efficiency_bench.arm_run import revised_suite

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fake_arm(root, suite, input_tokens, strict, judge_usd=0.01):
    for trial_id, unit in compare.expected_trials(suite).items():
        trial = root / trial_id
        write(trial / 'result.json', {'status': 'completed', 'tickets': [
            {'wall_seconds': 10, 'grade': {'strict_success': strict, 'grade_complete': True}}
            for _ in unit['ticket_ids']]})
        write(trial / 'provider/call-0001.receipt.json', {'input_tokens': input_tokens,
              'cached_input_tokens': input_tokens // 2, 'cache_write_tokens': input_tokens // 4,
              'output_tokens': 100, 'reasoning_tokens': 10,
              'upper_usd': (input_tokens // 4 * 2.5 + input_tokens // 4 * 2 + input_tokens // 2 * .1 + 1000) / 1e6})
        write(trial / 'provider/call-0001.http.json', {'wall_seconds': 2.0})
        for index in range(len(unit['ticket_ids'])):
            write(trial / ('ticket-%02d/grader/judge/call-0001.receipt.json' % index), {'upper_usd': judge_usd})


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.suite = revised_suite(ROOT)

    def test_summary_counts_tokens_costs_and_paired_change(self):
        with tempfile.TemporaryDirectory() as temp:
            base_root, arm_root = Path(temp) / 'base', Path(temp) / 'arm'
            fake_arm(base_root, self.suite, 100000, True)
            fake_arm(arm_root, self.suite, 50000, True)
            base = compare.collect([base_root], self.suite)
            arm = compare.collect([arm_root], self.suite)
            b, a = compare.summarize(base, self.suite), compare.summarize(arm, self.suite)
            boot = compare.paired_bootstrap(base, arm, self.suite, draws=200)
        self.assertTrue(b['complete'] and a['complete'])
        self.assertEqual((b['strict_passes'], b['complete_grades'], b['full_sessions_passed']), (110, 110, 10))
        self.assertEqual(b['input_tokens'], 70 * 100000)
        self.assertAlmostEqual(compare.change(a['input_tokens'], b['input_tokens']), -0.5)
        self.assertAlmostEqual(a['grading_usd'], 1.1)
        self.assertLess(boot['agent_cost_change_95'][1], 0)
        self.assertEqual(boot['strict_pass_change_95'], [0, 0])

    def test_baseline_grades_come_from_the_report_and_missing_shards_are_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'base'
            fake_arm(root, self.suite, 1000, False)
            overrides = {'%s/ticket-%02d' % (t, i): {'strict': True, 'complete': True}
                         for t, u in compare.expected_trials(self.suite).items() for i in range(len(u['ticket_ids']))}
            records = compare.collect([root], self.suite, overrides)
            summary = compare.summarize(records, self.suite)
            self.assertEqual(summary['strict_passes'], 110)
            self.assertIsNone(summary['grading_usd'])
            first = sorted(compare.expected_trials(self.suite))[0]
            (root / first / 'result.json').unlink()
            partial = compare.summarize(compare.collect([root], self.suite), self.suite)
            self.assertFalse(partial['complete'])
            self.assertEqual(partial['completed_trials'], 69)

    def test_first_requests_read_fully_from_cache_are_counted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'arm'
            fake_arm(root, self.suite, 100000, True)
            trial = sorted(compare.expected_trials(self.suite))[0]
            # Another trial cached this exact first request: everything but the last tokens is a read.
            write(root / trial / 'provider/call-0001.receipt.json', {'input_tokens': 22530, 'cached_input_tokens': 22528,
                  'cache_write_tokens': 0, 'output_tokens': 10, 'reasoning_tokens': 0, 'upper_usd': 0.01})
            summary = compare.summarize(compare.collect([root], self.suite), self.suite)
            self.assertEqual(summary['first_requests_fully_cached'], 1)

    def test_files_an_archive_kept_from_a_replaced_attempt_are_not_counted(self):
        with tempfile.TemporaryDirectory() as temp:
            trial = Path(temp) / 'session-k6-v1-r4'
            receipt = {'input_tokens': 2000, 'cached_input_tokens': 0, 'cache_write_tokens': 0, 'output_tokens': 10,
                       'upper_usd': 0.5}
            write(trial / 'provider/call-0001.receipt.json', receipt)
            write(trial / 'provider/call-0002.receipt.json', dict(receipt, upper_usd=9.0))  # The earlier attempt's.
            write(trial / 'ticket-00/grader/judge/call-0001.receipt.json', {'upper_usd': 0.01})
            self.assertEqual(compare.call_usage(trial / 'provider')['calls'], 2)  # No inventory: every file counts.
            write(trial / 'inventory.json', {'files': [{'path': 'provider/call-0001.receipt.json'},
                                                       {'path': 'ticket-00/grader/judge/call-0001.receipt.json'}]})
            usage = compare.call_usage(trial / 'provider')
            self.assertEqual((usage['calls'], usage['cost_usd']), (1, 0.5))
            self.assertEqual(compare.grading_usage(trial)['grading_calls'], 1)

    def test_a_trial_in_two_shards_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / 'a', Path(temp) / 'b'
            fake_arm(a, self.suite, 1000, True)
            fake_arm(b, self.suite, 1000, True)
            with self.assertRaises(ValueError):
                compare.collect([a, b], self.suite)


if __name__ == '__main__':
    unittest.main()
