"""Re-judge Atlas tickets whose saved solution has complete tests but unevaluable mandatory rubrics.

One judge-only regrade per ticket with the same Flash judge; the original grade and
its judge files are kept, and the extra judge calls are charged to the arm's ledger.
Usage: regrade-incomplete.py --run-root RUN --data-root DATA [--model claude-opus-5-5]
"""

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficiency_bench import grading
from efficiency_bench.arm_run import FLASH_LABELS, revised_suite
from efficiency_bench.artifacts import inventory, save
from efficiency_bench.campaign_budget import CampaignLedger
from efficiency_bench.providers import FLASH, SOL


def ledger_prefix(harness):
    """The ledger owner prefix the arm registered; long-session arms book under '<campaign>-long/'."""
    if harness.get('ledger_prefix'):
        return harness['ledger_prefix']
    long = '-long' if harness.get('long_sessions') else ''
    return '%s%s/%s/' % (harness['campaign'], long, harness['arm'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--model', default=SOL, help='The arm\'s agent model directory (Codex: Sol)')
    args = parser.parse_args()
    model = args.model
    source = Path(__file__).resolve().parents[1]
    suite = revised_suite(source)
    tasks = {t['id']: t for t in suite['tasks']}
    db = sqlite3.connect(str(args.run_root / 'budget.sqlite'))
    ceiling, infra = db.execute('SELECT ceiling,infrastructure FROM settings WHERE id=1').fetchone()
    db.close()
    ledger = CampaignLedger(args.run_root / 'budget.sqlite', ceiling / 1e6, infra / 1e6)
    manifest = json.loads((args.run_root / model / 'manifest.json').read_text())
    owner_prefix = ledger_prefix(manifest['native_harness'])
    grading.JUDGE = FLASH
    done = []
    for result_path in sorted((args.run_root / model).glob('*/result.json')):
        trial = json.loads(result_path.read_text())
        changed = False
        for index, ticket in enumerate(trial.get('tickets', [])):
            grade = ticket.get('grade') or {}
            guards = grade.get('guards') or {}
            if grade.get('grade_complete') is not False or guards.get('mandatory_rubrics_complete') is not False \
                    or guards.get('relevant_tests_complete') is not True:
                continue
            directory = result_path.parent / ('ticket-%02d' % index)
            attempt = 1
            if (directory / 'grader' / ('judge-regrade-%d' % attempt)).exists():
                continue
            owner = owner_prefix + model + '/' + result_path.parent.name + '/grade-%d-regrade-%d' % (index, attempt)
            new = grading.regrade_atlas_rubrics(tasks[ticket['task_id']], args.data_root, directory / 'grader',
                                                ledger, owner, attempt)
            new = dict(new, **FLASH_LABELS, regrade={'attempt': attempt, 'reason': 'unevaluable mandatory rubric',
                       'original_grade_file': 'grade-original.json', 'at': time.time()})
            save(directory / 'grade-original.json', grade)
            ticket['grade'] = new
            save(directory / 'result.json', ticket)
            changed = True
            done.append({'trial': result_path.parent.name, 'ticket': index, 'complete': new.get('grade_complete'),
                         'strict': new.get('strict_success')})
        if changed:
            trial['strict_success'] = all(t['grade']['strict_success'] for t in trial['tickets'])
            save(result_path, trial)
            inventory(result_path.parent)
    save(args.run_root / ('regrade-%d.json' % int(time.time())), {'regraded': done, 'budget': ledger.snapshot()})
    print(json.dumps(done))


if __name__ == '__main__':
    main()
