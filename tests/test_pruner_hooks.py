"""SWE-Pruner hook contracts with a fake pruner server: marker, framing, fail-open, task file. No APIs."""

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pruner_fakes import line_pruner
from efficiency_bench.pruner_server import PrunerServer


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'methods/pruner-hooks.cjs'
NODE = shutil.which('node')
PRUNED = 'Filtered some unrelevant parts judged by your context_focus_question, good try! Filtered Output:\n'
TASK_PRUNED = 'Filtered some unrelevant parts judged by the task description. Filtered Output:\n'
ALL = 'All outputs are judged as relevent! Output:\n'
STOCK = ('Complete the task in this isolated repository. Do not modify tests or grader infrastructure. '
         'Do not seek reference solutions. When finished, give a short final answer.\n\n')
# 41 lines, 2 relevant: far above the authors' 500-character minimum.
OUTPUT = ''.join('keep%d keepline%d\n' % (i, i) if i in (5, 30) else 'noise line %d with filler text\n' % i
                 for i in range(41))


def closed_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


@unittest.skipUnless(NODE, 'Node.js is required for the pruner hook offline tests')
class PrunerHookTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.artifacts = self.root / 'artifacts'
        self.pruner = line_pruner()
        self.server = PrunerServer(self.pruner, self.root / 'pruner/requests.jsonl', bind='127.0.0.1', port=0)
        self.addCleanup(self.server.close)
        (self.root / 'out.txt').write_text(OUTPUT)

    def env(self, **extra):
        env = dict(os.environ, EFFICIENCY_METHOD_ARTIFACTS=str(self.artifacts), EFFICIENCY_METHOD_NODE=NODE,
                   EFFICIENCY_PRUNER_URL=self.server.url)
        env.update(extra)
        return env

    def call(self, mode, arm, payload, env=None):
        result = subprocess.run([NODE, str(SCRIPT), mode, arm], input=json.dumps(payload).encode(),
                                env=env or self.env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                check=True, timeout=20)
        self.assertEqual(result.stderr, b'')
        return json.loads(result.stdout)

    def evaluate(self, expression):
        code = 'const m = require(%s); process.stdout.write(JSON.stringify(%s));' % (json.dumps(str(SCRIPT)), expression)
        return json.loads(subprocess.run([NODE, '-e', code], stdout=subprocess.PIPE, check=True, timeout=20).stdout)

    def pre_tool_use(self, command):
        return dict(hook_event_name='PreToolUse', tool_name='Bash', session_id='s', turn_id='t',
                    tool_use_id='u', cwd=str(self.root), tool_input=dict(command=command))

    def run_wrapped(self, arm, command, **env):
        for old in self.artifacts.glob('*-*-*-*-*'):
            shutil.rmtree(old)
        decision = self.call('hook', arm, self.pre_tool_use(command))
        rewritten = decision['hookSpecificOutput']['updatedInput']['command']
        result = subprocess.run(['/bin/bash', '-c', rewritten], cwd=self.root, env=self.env(**env),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        [audit] = list(self.artifacts.glob('*/audit.json'))
        return result, json.loads(audit.read_text()), audit.parent

    def requests(self):
        path = self.server.log_path
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_marker_line_is_parsed_and_stripped_and_nothing_else_changes(self):
        cases = {
            'nl -ba src/a.py\n# context_focus_question: Where is the cache refreshed?':
                ['nl -ba src/a.py', 'Where is the cache refreshed?', False],
            'cat a.py |\n  grep -n def\n  #  Context_Focus_Question :  How are retries bounded?  \n\n':
                ['cat a.py |\n  grep -n def', 'How are retries bounded?', False],
            'cat a.py\r\n# context_focus_question: Which branch fails?\r\n':
                ['cat a.py\r', 'Which branch fails?', False],
            'git diff\n\n# context_focus_question: What changed?': ['git diff\n', 'What changed?', False],
            'cat a.py\n# context_focus_question:': ['cat a.py', None, False],
            'cat a.py # context_focus_question: inline?': ['cat a.py # context_focus_question: inline?', None, True],
            '# context_focus_question: first?\ncat a.py': ['# context_focus_question: first?\ncat a.py', None, True],
            'grep -rn x . \\\n# context_focus_question: continued?':
                ['grep -rn x . \\\n# context_focus_question: continued?', None, True],
            'ls -la': ['ls -la', None, False],
        }
        parsed = self.evaluate('%s.map(c => { const r = m.focus(c); return [r.command, r.question, r.marker_misplaced]; })'
                               % json.dumps(list(cases)))
        self.assertEqual(parsed, list(cases.values()))
        # The marker is removed before the safety check, so its words cannot block wrapping.
        decision = self.call('hook', 'swe-pruner', self.pre_tool_use(
            'cat out.txt\n# context_focus_question: Why does the worker exit and who kills it?'))
        rewritten = decision['hookSpecificOutput']['updatedInput']['command']
        self.assertNotIn('context_focus_question', rewritten)
        self.assertIn('\ncat out.txt\n', rewritten)
        task = self.call('hook', 'swe-pruner-task', self.pre_tool_use('cat out.txt\n# context_focus_question: q?'))
        self.assertIn('\ncat out.txt\n# context_focus_question: q?\n',
                      task['hookSpecificOutput']['updatedInput']['command'])

    def test_wrapper_rejects_unsafe_shell_commands(self):
        commands = ['exit 3', 'set -e; make test', 'sleep 30 &', 'exec bash', 'kill $$', 'nohup x',
                    'cmd 2>&1 | tail -n 5', 'a && b || c', 'echo "$HOME" > f', '', 'git log --oneline -3']
        mine = self.evaluate('%s.map(m.groupable)' % json.dumps(commands))
        self.assertEqual(mine, [False] * 6 + [True, True, True, False, True])
        for command in ['exit 3', 'sleep 30 &', 'kill $$']:
            self.assertEqual(self.call('hook', 'swe-pruner', self.pre_tool_use(command)), {})
        payload = self.pre_tool_use('ls')
        payload['tool_input']['tty'] = True
        self.assertEqual(self.call('hook', 'swe-pruner-task', payload), {})
        self.assertEqual(self.call('hook', 'fold', self.pre_tool_use('ls')), {})

    def test_question_prunes_large_output_with_authors_framing_and_audit(self):
        result, audit, directory = self.run_wrapped(
            'swe-pruner', 'cat out.txt; echo warn >&2; false\n# context_focus_question: Which lines are kept?')
        expected = self.pruner.prune({'query': 'Which lines are kept?', 'code': OUTPUT})['pruned_code']
        self.assertIn('(filtered', expected)
        self.assertEqual(result.stdout.decode(), PRUNED + expected)
        self.assertEqual((result.returncode, result.stderr), (1, b'warn\n'))
        self.assertEqual((directory / 'raw.stdout.bin').read_text(), OUTPUT)
        self.assertEqual(json.loads((directory / 'command.json').read_text())['command'], 'cat out.txt; echo warn >&2; false')
        [request] = self.requests()
        self.assertEqual((request['query_chars'], request['code_chars'], request['status']),
                         (len('Which lines are kept?'), len(OUTPUT), 200))
        self.assertTrue(audit['changed'] and audit['information_removed'] and audit['prune_attempted'])
        self.assertFalse(audit['recoverable_from_file'])
        self.assertEqual((audit['reason'], audit['framing'], audit['question_source'], audit['question']),
                         ('pruned', 'pruned', 'context_focus_question', 'Which lines are kept?'))
        self.assertEqual((audit['input_chars'], audit['kept_chars'], audit['kept_lines'], audit['total_lines']),
                         (len(OUTPUT), len(expected), 2, 41))
        self.assertLess(audit['kept_tokens'], audit['input_tokens'])
        self.assertEqual((audit['pruner_attempts'], audit['pruner_error'], audit['pruner_request_id']),
                         (1, None, request['id']))
        for field in ('pruner_ms', 'pruner_infer_ms', 'pruner_queue_ms', 'pruner_server_ms'):
            self.assertGreaterEqual(audit[field], 0)
        self.assertEqual((audit['raw_stdout_bytes'], audit['shown_stdout_bytes']),
                         (len(OUTPUT), len((PRUNED + expected).encode())))
        self.assertEqual(audit['pruner_profile']['threshold'], 0.5)
        self.assertEqual(json.loads((directory / 'pruner.json').read_text())['request']['query'], 'Which lines are kept?')

    def test_short_unquestioned_or_fully_relevant_outputs(self):
        result, audit, _ = self.run_wrapped('swe-pruner', 'echo short\n# context_focus_question: Is it short?')
        self.assertEqual(result.stdout, (ALL + 'short\n').encode())
        self.assertEqual((audit['reason'], audit['prune_attempted'], audit['information_removed']),
                         ('below_min_chars', False, False))
        result, audit, _ = self.run_wrapped('swe-pruner', 'cat out.txt')
        self.assertEqual((result.stdout.decode(), audit['reason'], audit['changed']), (OUTPUT, 'no_question', False))
        relevant = ''.join('keep%d keepmore%d\n' % (i, i) for i in range(60))
        (self.root / 'relevant.txt').write_text(relevant)
        result, audit, _ = self.run_wrapped('swe-pruner', 'cat relevant.txt\n# context_focus_question: All?')
        # The authors compare token counts; their rendering drops the final newline.
        self.assertEqual(result.stdout.decode(), PRUNED + relevant.rstrip('\n'))
        self.assertEqual((audit['reason'], audit['information_removed'], audit['kept_lines']), ('pruned', False, 60))
        self.assertEqual(len(self.requests()), 1)

    def test_pruner_failures_fail_open_with_the_authors_error_framing(self):
        command = 'cat out.txt\n# context_focus_question: Which lines are kept?'
        url = 'http://127.0.0.1:%d' % closed_port()
        result, audit, _ = self.run_wrapped('swe-pruner', command, EFFICIENCY_PRUNER_URL=url)
        shown = result.stdout.decode()
        self.assertTrue(shown.startswith('[Pruner Error]: connect ECONNREFUSED'))
        self.assertTrue(shown.endswith('\n\nOriginal Output:\n' + OUTPUT))
        self.assertEqual((audit['reason'], audit['pruner_attempts'], audit['information_removed']),
                         ('pruner_error_fail_open', 3, False))
        self.assertEqual(result.returncode, 0)

        class Broken:
            def prune(self, request):
                raise RuntimeError('model crashed')
        broken = PrunerServer(Broken(), self.root / 'broken.jsonl', bind='127.0.0.1', port=0)
        self.addCleanup(broken.close)
        result, audit, _ = self.run_wrapped('swe-pruner', command, EFFICIENCY_PRUNER_URL=broken.url)
        self.assertEqual(result.stdout.decode(), '[Pruner Error]: HTTP 500: RuntimeError: model crashed'
                         '\n\nOriginal Output:\n' + OUTPUT)
        self.assertEqual(audit['pruner_attempts'], 1)
        long_question = 'why ' * 8200
        result, audit, _ = self.run_wrapped('swe-pruner', 'cat out.txt\n# context_focus_question: ' + long_question)
        self.assertTrue(result.stdout.decode().startswith('[Pruner Error]: Query too long'))
        self.assertEqual(audit['pruner_error'][:14], 'Query too long')

    def test_task_arm_filters_against_the_saved_ticket_text(self):
        result, audit, _ = self.run_wrapped('swe-pruner-task', 'cat out.txt')
        self.assertEqual((result.stdout.decode(), audit['reason'], audit['task_file_error']),
                         (OUTPUT, 'no_question', 'ENOENT'))
        prompt = dict(hook_event_name='UserPromptSubmit', session_id='s', turn_id='t', prompt=STOCK + 'Fix the keep lines.')
        self.assertEqual(self.call('user-prompt', 'swe-pruner-task', prompt), {})
        task = self.artifacts / 'current-task.txt'
        self.assertEqual(task.read_text(), 'Fix the keep lines.')
        self.assertEqual(task.stat().st_mode & 0o777, 0o600)
        result, audit, _ = self.run_wrapped('swe-pruner-task', 'cat out.txt')
        expected = self.pruner.prune({'query': 'Fix the keep lines.', 'code': OUTPUT})['pruned_code']
        self.assertEqual(result.stdout.decode(), TASK_PRUNED + expected)
        self.assertEqual((audit['question_source'], audit['question'], audit['question_chars']),
                         ('task_prompt', None, len('Fix the keep lines.')))
        self.assertEqual(self.requests()[-1]['query_chars'], len('Fix the keep lines.'))
        result, audit, _ = self.run_wrapped('swe-pruner-task', 'echo short')
        self.assertEqual((result.stdout, audit['reason']), (b'short\n', 'below_min_chars'))
        self.assertEqual(self.call('user-prompt', 'swe-pruner-task', dict(prompt, prompt='Next ticket.')), {})
        self.assertEqual(task.read_text(), 'Next ticket.')
        self.assertEqual(sorted(p.name for p in self.artifacts.iterdir() if p.is_file()), ['current-task.txt'])
        self.assertEqual(self.call('user-prompt', 'swe-pruner', dict(prompt, prompt='Other arm.')), {})
        self.assertEqual(task.read_text(), 'Next ticket.')

    def test_instructions_are_added_once_for_the_question_arm(self):
        startup = dict(hook_event_name='SessionStart', source='startup', session_id='s')
        context = self.call('session-start', 'swe-pruner', startup)['hookSpecificOutput']['additionalContext']
        self.assertIn('# context_focus_question: <your question>', context)
        self.assertIn('MUST be a complete, self-contained question', context)
        self.assertEqual(self.call('session-start', 'swe-pruner', dict(startup, source='resume')), {})
        self.assertEqual(self.call('session-start', 'swe-pruner-task', startup), {})
        self.assertEqual(self.evaluate('m.STOCK_PREAMBLE'), STOCK)


if __name__ == '__main__':
    unittest.main()
