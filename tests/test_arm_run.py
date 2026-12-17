import json
from pathlib import Path
import tempfile
import unittest

from efficiency_bench import arm_run, grading, runner
from efficiency_bench.providers import FLASH, JUDGE

ROOT = Path(__file__).resolve().parents[1]


def write_trial(model_root, trial_id, status='completed', grades=(True,)):
    tickets = [{'agent_status': 'finished', 'grade': {'grade_complete': True, 'strict_success': passed}}
               for passed in grades]
    directory = model_root / trial_id
    directory.mkdir(parents=True)
    (directory / 'result.json').write_text(json.dumps({'trial_id': trial_id, 'status': status,
                                                       'tickets': tickets}))


class RevisedSuiteTests(unittest.TestCase):
    def test_revised_selection_swaps_only_calypso_for_scapy(self):
        suite = arm_run.revised_suite(ROOT)
        frozen = json.loads((ROOT / 'suites/selection.json').read_text())
        revised_ids = {t['id'] for t in suite['tasks']}
        frozen_ids = {t['id'] for t in frozen['tasks']}
        self.assertEqual(frozen_ids - revised_ids, {arm_run.RETIRED_TASK})
        self.assertEqual(revised_ids - frozen_ids, {arm_run.REPLACEMENT_TASK})
        self.assertEqual(suite['sessions'], frozen['sessions'])
        units = arm_run.units(suite)
        self.assertEqual(len(units), 14)
        self.assertEqual(sum(len(u['ticket_ids']) for u in units), 22)

    def test_changed_selection_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / arm_run.REVISED_SUITE_FILE
            path.parent.mkdir(parents=True)
            path.write_bytes((ROOT / arm_run.REVISED_SUITE_FILE).read_bytes() + b'\n')
            with self.assertRaises(RuntimeError):
                arm_run.revised_suite(tmp)


class FlashJudgeTests(unittest.TestCase):
    def setUp(self):
        self.saved = (grading.JUDGE, grading.grade, runner.grade)

    def tearDown(self):
        grading.JUDGE, grading.grade, runner.grade = self.saved

    def test_atlas_grades_use_flash_and_carry_baseline_labels(self):
        seen = []

        def fake(task, box, data_root, directory, ledger=None, owner=None):
            seen.append(grading.JUDGE)
            if task['source'] == 'swe-atlas':
                return {'strict_success': True, 'judge_model': grading.JUDGE}
            return {'strict_success': False}

        grading.grade = fake
        arm_run.bind_flash_judge()
        atlas = runner.grade({'source': 'swe-atlas'}, None, None, None, None, 'owner/grade-0')
        swe = runner.grade({'source': 'swe-bench'}, None, None, None, None, 'owner/grade-0')
        self.assertEqual(seen, [FLASH, FLASH])
        self.assertEqual(atlas['judge_model'], FLASH)
        self.assertEqual(atlas['judge_thinking_level'], 'MEDIUM')
        self.assertEqual(atlas['judge_protocol'], 'atlas-flash-native-v1')
        self.assertEqual(swe, {'strict_success': False})

    def test_non_flash_judge_result_is_rejected(self):
        grading.grade = lambda *args, **kwargs: {'judge_model': JUDGE}
        arm_run.bind_flash_judge()
        with self.assertRaises(RuntimeError):
            runner.grade({'source': 'swe-atlas'}, None, None, None, None, 'owner/grade-0')


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.suite = arm_run.revised_suite(ROOT)
        self.units = arm_run.units(self.suite)

    def test_complete_arm_counts_every_trial_and_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rep in [1, 2, 3, 4, 5]:
                for unit in self.units:
                    grades = [True] * len(unit['ticket_ids'])
                    write_trial(root, '%s-r%d' % (unit['id'], rep), grades=grades)
            status = arm_run.coverage(root, self.suite)
        self.assertTrue(status['complete'])
        self.assertEqual((status['completed_trials'], status['complete_grades'],
                          status['strict_passes']), (70, 110, 110))

    def test_interrupted_and_short_trials_are_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = next(u for u in self.units if u['kind'] == 'session')
            isolated = next(u for u in self.units if u['kind'] == 'isolated')
            write_trial(root, session['id'] + '-r1', grades=[True, False])
            write_trial(root, isolated['id'] + '-r1', status='interrupted')
            status = arm_run.coverage(root, self.suite)
        self.assertFalse(status['complete'])
        self.assertEqual(sorted(status['interrupted_trials']),
                         sorted([session['id'] + '-r1', isolated['id'] + '-r1']))
        self.assertEqual(status['running_or_pending'], 68)
        self.assertEqual(status['complete_grades'], 0)

    def test_retry_moves_trials_stopped_without_a_result_aside(self):
        session = next(u for u in self.units if u['kind'] == 'session')
        trial = session['id'] + '-r3'
        with tempfile.TemporaryDirectory() as temp:
            root, retired = Path(temp) / 'model', Path(temp) / 'retired'
            (root / trial / 'ticket-00').mkdir(parents=True)
            (root / trial / 'ticket-00' / 'partial.txt').write_text('kept')
            moved = arm_run.retire_interrupted(root, retired, self.suite)
            self.assertEqual([(m['trial_id'], m['stopped_without_result']) for m in moved], [(trial, True)])
            self.assertEqual((retired / (trial + '-attempt-1') / 'ticket-00' / 'partial.txt').read_text(), 'kept')

    def test_retry_moves_interrupted_attempts_aside_without_deleting(self):
        isolated = next(u for u in self.units if u['kind'] == 'isolated')
        trial = isolated['id'] + '-r2'
        with tempfile.TemporaryDirectory() as tmp:
            root, retired = Path(tmp) / 'model', Path(tmp) / 'retired'
            for attempt in [1, 2]:
                write_trial(root, trial, status='interrupted')
                moved = arm_run.retire_interrupted(root, retired, self.suite)
                self.assertEqual([m['attempt'] for m in moved], [attempt])
                self.assertFalse((root / trial).exists())
                self.assertTrue((retired / ('%s-attempt-%d' % (trial, attempt)) / 'result.json').exists())

    def test_a_retried_trial_books_under_its_own_attempt_owner(self):
        session = next(u for u in self.units if u['kind'] == 'session')
        trial = session['id'] + '-r2'
        with tempfile.TemporaryDirectory() as tmp:
            model_root = Path(tmp) / 'run' / 'gpt-6-astra'
            owner = lambda: runner.trial_owner('campaign/arm/', 'gpt-6-astra', trial, model_root)
            self.assertEqual(owner(), 'campaign/arm/gpt-6-astra/' + trial)
            for attempt in [1, 2]:
                write_trial(model_root, trial, status='interrupted')
                arm_run.retire_interrupted(model_root, model_root.parent / 'retired-attempts', self.suite)
                # Earlier attempts' charges stay on the arm prefix but not on this attempt's per-trial limit.
                self.assertEqual(owner(), 'campaign/arm/gpt-6-astra/%s/attempt-%d' % (trial, attempt + 1))
            self.assertTrue(owner().startswith('campaign/arm/'))


if __name__ == '__main__':
    unittest.main()
