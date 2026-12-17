"""One treatment arm on the revised suite, graded like the revised baseline.

The selection retired the Calypso task on 2026-10-11 and replaced it with the
upstream Scapy OBD task. Treatment arms run against that revised selection and
use the same fixed Gemini 3.8 Flash (MEDIUM) Atlas judge as the revised
baseline. Historical controllers keep the original frozen selection.
"""

import hashlib
import json
from pathlib import Path
import shutil
import time

from . import grading, runner
from .providers import FLASH


REVISED_SUITE_FILE = 'suites/selection-revised.json'
REVISED_SUITE_SHA256 = '15c80ff664bbbe853d996c5cc9aa5222724bc9b028a8f2502a4ab30d5ca2c949'
REPLACEMENT_TASK = 'swe-atlas-task-697e7458be1623d850a88838'
RETIRED_TASK = 'swe-atlas-task-69d196f015a150488265afb5'
FLASH_LABELS = {'judge_protocol': 'atlas-flash-native-v1', 'judge_thinking_level': 'MEDIUM',
                'method': 'native Atlas tests and rubrics; fixed Gemini 3.8 Flash judge'}


def revised_suite(source):
    raw = (Path(source) / REVISED_SUITE_FILE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != REVISED_SUITE_SHA256:
        raise RuntimeError('Revised task selection changed')
    suite = json.loads(raw)
    ids = {t['id'] for t in suite['tasks']}
    if REPLACEMENT_TASK not in ids or RETIRED_TASK in ids:
        raise RuntimeError('Revised selection must contain Scapy and not Calypso')
    return suite



def load_suite(source, path=None, sha256=None):
    """The revised coding suite by default. Another manifest (the non-coding bench) runs only when the caller
    names its SHA-256, so an arm cannot silently pick up an edited task list. Returns (suite, sha256)."""
    if path is None:
        if sha256 is not None:
            raise RuntimeError('--suite-sha256 needs --suite')
        return revised_suite(source), REVISED_SUITE_SHA256
    from .planning import load_json, validate_noncoding_suite
    raw = (Path(source) / path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if sha256 != actual:
        raise RuntimeError('%s has SHA-256 %s; pass that with --suite-sha256 to run it' % (path, actual))
    suite = json.loads(raw)
    validate_noncoding_suite(load_json(Path(source) / 'configs/profiles.json'), suite)
    return suite, actual


def sessions_only(suite):
    """The long bench: only the 5-ticket sessions (their tickets carry no profile of their own)."""
    tickets = {t for session in suite['sessions'] for t in session['ticket_ids']}
    return dict(suite, tasks=[t for t in suite['tasks'] if t['id'] in tickets])

def bind_flash_judge():
    """Use the baseline revision's Flash judge for every Atlas rubric grade."""
    grading.JUDGE = FLASH
    original = grading.grade

    def grade(task, box, data_root, directory, ledger=None, owner=None):
        result = original(task, box, data_root, directory, ledger, owner)
        if 'judge_model' not in result:
            return result
        if result['judge_model'] != FLASH:
            raise RuntimeError('Atlas grade did not use the fixed Flash judge')
        return dict(result, **FLASH_LABELS)

    runner.grade = grade
    return grade


def units(suite, profile='baseline'):
    found = [{'id': t['id'], 'ticket_ids': [t['id']], 'kind': 'isolated'}
             for t in suite['tasks'] if profile in t['profiles']]
    found += [{'id': s['id'], 'ticket_ids': list(s['ticket_ids']), 'kind': 'session'}
              for s in suite['sessions'] if profile in s['profiles']]
    return found


def coverage(model_root, suite, repetitions=(1, 2, 3, 4, 5)):
    """Count finished trials and grades; interrupted work is never a pass."""
    model_root = Path(model_root)
    expected = {u['id'] + '-r' + str(r): u for r in repetitions for u in units(suite)}
    tickets = sum(len(u['ticket_ids']) for u in expected.values())
    summary = {'expected_trials': len(expected), 'expected_tickets': tickets,
               'completed_trials': 0, 'interrupted_trials': [], 'complete_grades': 0,
               'strict_passes': 0, 'running_or_pending': 0}
    for trial_id in sorted(expected):
        path = model_root / trial_id / 'result.json'
        if not path.exists():
            summary['running_or_pending'] += 1
            continue
        result = json.loads(path.read_text())
        if result.get('status') != 'completed':
            summary['interrupted_trials'].append(trial_id)
            continue
        if len(result.get('tickets', [])) != len(expected[trial_id]['ticket_ids']):
            summary['interrupted_trials'].append(trial_id)
            continue
        summary['completed_trials'] += 1
        for ticket in result['tickets']:
            graded = ticket.get('grade') or {}
            if graded.get('grade_complete') is True:
                summary['complete_grades'] += 1
                summary['strict_passes'] += graded.get('strict_success') is True
    summary['complete'] = (summary['completed_trials'] == len(expected)
                           and summary['complete_grades'] == tickets)
    return summary


def retire_interrupted(model_root, retired_root, suite, repetitions=(1, 2, 3, 4, 5)):
    """Move interrupted attempts aside so they can run again; nothing is deleted.

    Their paid requests stay in the ledger under the same trial owner, so a
    retry's spend and the failed attempt's spend are both counted.
    """
    model_root, retired_root = Path(model_root), Path(retired_root)
    moved = []
    # Trials stopped mid-run have a folder but no result; they are retried too.
    partial = [u['id'] + '-r' + str(r) for r in repetitions for u in units(suite)
               if (model_root / (u['id'] + '-r' + str(r))).is_dir()
               and not (model_root / (u['id'] + '-r' + str(r)) / 'result.json').exists()]
    for trial_id in coverage(model_root, suite, repetitions)['interrupted_trials'] + partial:
        attempt = 1
        while (retired_root / ('%s-attempt-%d' % (trial_id, attempt))).exists():
            attempt += 1
        target = retired_root / ('%s-attempt-%d' % (trial_id, attempt))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(model_root / trial_id), str(target))
        moved.append({'trial_id': trial_id, 'attempt': attempt, 'path': str(target),
                      'stopped_without_result': trial_id in partial, 'retired_at': time.time()})
    return moved
