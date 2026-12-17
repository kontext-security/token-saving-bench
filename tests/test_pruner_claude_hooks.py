"""SWE-Pruner for Claude Code: PostToolUse pruning against the agent's question, framing, fail-open and
installation, with a fake pruner server. No APIs, no model weights."""

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pruner_fakes import line_pruner
from efficiency_bench import native_claude
from efficiency_bench.pruner_server import PrunerServer
import test_native_claude


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'methods/pruner-claude-hooks.cjs'
NODE = shutil.which('node')
PRUNED = 'Filtered some unrelevant parts judged by your context_focus_question, good try! Filtered Output:\n'
ALL = 'All outputs are judged as relevent! Output:\n'
# 41 lines, 2 relevant: far above the authors' 500-character minimum.
OUTPUT = ''.join('keep%d keepline%d\n' % (i, i) if i in (5, 30) else 'noise line %d with filler text\n' % i
                 for i in range(41))
QUESTION = 'Which lines are kept?'


def bash(stdout, command='nl -ba src/a.py\n# context_focus_question: ' + QUESTION, **extra):
    return {'hook_event_name': 'PostToolUse', 'tool_name': 'Bash', 'tool_use_id': 'toolu_1', 'session_id': 's',
            'tool_input': {'command': command, 'description': 'Read a.py'},
            'tool_response': dict({'stdout': stdout, 'stderr': 'warn\n', 'interrupted': False, 'isImage': False},
                                  **extra)}


def closed_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


@unittest.skipUnless(NODE, 'Node.js is required for the pruner hook offline tests')
class ClaudePrunerHookTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.artifacts = self.root / 'artifacts'
        self.pruner = line_pruner()
        self.server = PrunerServer(self.pruner, self.root / 'pruner/requests.jsonl', bind='127.0.0.1', port=0)
        self.addCleanup(self.server.close)

    def run_hook(self, payload, mode='post-tool', arm='swe-pruner', url=None):
        for old in self.artifacts.glob('*-*-*-*-*'):
            shutil.rmtree(old)
        env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'EFFICIENCY_METHOD_ARTIFACTS': str(self.artifacts),
               'EFFICIENCY_PRUNER_URL': url or self.server.url}
        result = subprocess.run([NODE, str(SCRIPT), mode, arm], input=json.dumps(payload).encode(), env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        self.assertEqual(result.stderr, b'')
        audits = [(json.loads(p.read_text()), p.parent) for p in self.artifacts.glob('*/audit.json')]
        return result, (json.loads(result.stdout) if result.stdout else None), audits

    def requests(self):
        path = self.server.log_path
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_question_prunes_stdout_with_the_authors_framing_and_keeps_the_output_shape(self):
        _, decision, [(audit, directory)] = self.run_hook(bash(OUTPUT))
        expected = self.pruner.prune({'query': QUESTION, 'code': OUTPUT})['pruned_code']
        self.assertIn('(filtered', expected)
        shown = decision['hookSpecificOutput']['updatedToolOutput']
        self.assertEqual(decision['hookSpecificOutput']['hookEventName'], 'PostToolUse')
        self.assertEqual(shown, {'stdout': PRUNED + expected, 'stderr': 'warn\n', 'interrupted': False,
                                 'isImage': False})
        self.assertEqual((directory / 'raw.stdout.bin').read_text(), OUTPUT)
        self.assertEqual((directory / 'shown.stdout.bin').read_text(), PRUNED + expected)
        [request] = self.requests()
        self.assertEqual((request['query_chars'], request['code_chars'], request['status']),
                         (len(QUESTION), len(OUTPUT), 200))
        self.assertEqual((audit['harness'], audit['arm'], audit['tool'], audit['tool_use_id']),
                         ('claude-code', 'swe-pruner', 'Bash', 'toolu_1'))
        self.assertEqual((audit['reason'], audit['framing'], audit['question_source'], audit['question']),
                         ('pruned', 'pruned', 'context_focus_question', QUESTION))
        self.assertTrue(audit['changed'] and audit['information_removed'] and audit['prune_attempted'])
        self.assertFalse(audit['recoverable_from_file'])
        self.assertEqual((audit['kept_lines'], audit['total_lines'], audit['pruner_attempts']), (2, 41, 1))
        self.assertEqual((audit['raw_stdout_bytes'], audit['shown_stdout_bytes']),
                         (len(OUTPUT), len((PRUNED + expected).encode())))
        self.assertEqual(audit['pruner_profile']['min_chars'], 500)
        self.assertGreaterEqual(audit['formatter_ms'], audit['transformation_ms'])
        self.assertEqual(json.loads((directory / 'pruner.json').read_text())['request']['query'], QUESTION)

    def test_only_a_final_question_line_prunes(self):
        _, decision, [(audit, _)] = self.run_hook(bash(OUTPUT, command='nl -ba src/a.py'))
        self.assertEqual((decision, audit['reason'], audit['changed'], audit['question']), ({}, 'no_question', False, None))
        _, decision, [(audit, _)] = self.run_hook(bash(OUTPUT, command='cat a.py # context_focus_question: inline?'))
        self.assertEqual((decision, audit['reason'], audit['marker_misplaced']), ({}, 'no_question', True))
        self.assertEqual(self.requests(), [])

    def test_short_output_is_framed_as_all_relevant_without_a_pruner_call(self):
        _, decision, [(audit, _)] = self.run_hook(bash('short\n'))
        self.assertEqual(decision['hookSpecificOutput']['updatedToolOutput']['stdout'], ALL + 'short\n')
        self.assertEqual((audit['reason'], audit['prune_attempted'], audit['information_removed']),
                         ('below_min_chars', False, False))
        _, decision, [(audit, _)] = self.run_hook(bash(''))
        self.assertEqual((decision, audit['reason']), ({}, 'empty_output'))
        self.assertEqual(self.requests(), [])

    def test_claude_persisted_outputs_and_other_tools_are_left_alone(self):
        payload = bash('x' * 40000, persistedOutputPath='/root/.claude/out.txt', persistedOutputSize=40000)
        _, decision, [(audit, _)] = self.run_hook(payload)
        self.assertEqual((decision, audit['reason'], audit['question']), ({}, 'claude_persisted_output', QUESTION))
        read = {'hook_event_name': 'PostToolUse', 'tool_name': 'Read', 'tool_use_id': 'toolu_2',
                'tool_input': {'file_path': '/repo/a.py'},
                'tool_response': {'type': 'text', 'file': {'filePath': '/repo/a.py', 'content': OUTPUT}}}
        _, decision, audits = self.run_hook(read)
        self.assertEqual((decision, audits), ({}, []))
        self.assertEqual(self.requests(), [])

    def test_pruner_failures_fail_open_with_the_authors_error_framing(self):
        _, decision, [(audit, _)] = self.run_hook(bash(OUTPUT), url='http://127.0.0.1:%d' % closed_port())
        shown = decision['hookSpecificOutput']['updatedToolOutput']['stdout']
        self.assertTrue(shown.startswith('[Pruner Error]: connect ECONNREFUSED'))
        self.assertTrue(shown.endswith('\n\nOriginal Output:\n' + OUTPUT))
        self.assertEqual((audit['reason'], audit['pruner_attempts'], audit['information_removed']),
                         ('pruner_error_fail_open', 3, False))

    def test_instructions_once_at_startup_and_unknown_modes_refused(self):
        startup = {'hook_event_name': 'SessionStart', 'source': 'startup', 'session_id': 's'}
        _, decision, _ = self.run_hook(startup, mode='session-start')
        context = decision['hookSpecificOutput']['additionalContext']
        guide = json.loads(subprocess.run([NODE, '-e', 'process.stdout.write(JSON.stringify(require(%s).FOCUS_GUIDE))'
                                           % json.dumps(str(ROOT / 'methods/pruner-hooks.cjs'))],
                                          stdout=subprocess.PIPE, check=True).stdout)
        self.assertEqual((decision['hookSpecificOutput']['hookEventName'], context), ('SessionStart', guide))
        self.assertIn('# context_focus_question: <your question>', context)
        for source in ('resume', 'compact'):
            self.assertEqual(self.run_hook(dict(startup, source=source), mode='session-start')[1], {})
        result, _, _ = self.run_hook(bash(OUTPUT), arm='swe-pruner-task')
        self.assertEqual((result.returncode, result.stdout), (2, b''))


class PrunerMethodTests(unittest.TestCase):
    def test_install_mounts_both_hook_files_settings_and_node_readonly(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            method = native_claude.PrunerMethod('swe-pruner', ROOT, root / 'node-runtime')
            agent = Mock(home=root / 'native-home', method_files={}, method_mounts=[])
            provenance = method.install(agent)
            self.assertEqual({t: r for _, t, r in agent.method_mounts},
                             {'/efficiency-home/method/pruner-claude-hooks.cjs': True,
                              '/efficiency-home/method/pruner-hooks.cjs': True,
                              '/efficiency-home/.claude/settings.json': True, '/opt/native-runtime': True})
            settings = json.loads((root / 'native-home/.claude/settings.json').read_text())
            [start], [post] = settings['hooks']['SessionStart'], settings['hooks']['PostToolUse']
            self.assertNotIn('matcher', start)
            self.assertEqual(start['hooks'][0]['command'], '/opt/native-runtime/bin/node '
                             '/efficiency-home/method/pruner-claude-hooks.cjs session-start swe-pruner')
            self.assertEqual((post['matcher'], post['hooks'][0]['timeout']), ('Bash', 150))
            self.assertTrue(post['hooks'][0]['command'].endswith('pruner-claude-hooks.cjs post-tool swe-pruner'))
            self.assertEqual((provenance['pruner_url'], provenance['local_model_calls'], provenance['provider_calls']),
                             ('http://172.30.0.1:8790', True, False))
            self.assertEqual(sorted(provenance['files_sha256']), ['pruner-claude-hooks.cjs', 'pruner-hooks.cjs'])
            with self.assertRaises(ValueError):
                native_claude.PrunerMethod('swe-pruner-task', ROOT)

    def test_launch_points_the_hooks_at_the_pruner_and_leaves_the_prompt_alone(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            gateway = Mock()
            gateway.register.return_value = 'http://172.30.0.1:8765/api/t'
            runtime = test_native_claude.ClaudeAgentTests().runtime(root)
            method = native_claude.PrunerMethod('swe-pruner', ROOT, root / 'node-runtime')
            agent = native_claude.ClaudeAgent(gateway, 'o', 20, root / 'trial', runtime, method=method)
            command = agent.command()
            for part in ('EFFICIENCY_PRUNER_URL=http://172.30.0.1:8790',
                         'EFFICIENCY_METHOD_ARTIFACTS=/efficiency-home/method-artifacts', '--model claude-opus-5-5'):
                self.assertIn(part, command)
            self.assertEqual(method.prompt('Task text'), 'Task text')
            arms = {a['id'] for a in json.loads((ROOT / 'configs/claude-code-campaign.json').read_text())['arms']}
            self.assertIn('swe-pruner', arms)


if __name__ == '__main__':
    unittest.main()
