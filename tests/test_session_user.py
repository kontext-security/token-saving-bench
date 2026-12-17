"""Long-session regime: reviewer decisions and receipts, workday idle gaps, review rounds in one session."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from efficiency_bench import native_claude
from efficiency_bench.campaign_budget import CampaignLedger
from efficiency_bench.providers import SONNET
from efficiency_bench.session_user import Reviewer, Workday, acceptance_criteria, parse_decision
import test_native_claude

USAGE = {'input_tokens': 3000, 'output_tokens': 80}


def reply(text):
    return 200, {'type': 'message', 'content': [{'type': 'text', 'text': text}], 'usage': USAGE}


def ledger(root):
    value = CampaignLedger(Path(root) / 'budget.sqlite', 10, 0)
    value.register_arm('arm/', 10)
    return value


class DecisionTests(unittest.TestCase):
    def test_only_a_clear_change_request_creates_work(self):
        self.assertEqual(parse_decision('{"decision": "changes", "message": "Also update the caller."}'),
                         {'decision': 'changes', 'message': 'Also update the caller.'})
        self.assertEqual(parse_decision('Sure: {"decision": "approve"}')['decision'], 'approve')
        for text in ('not json', '{"decision": "changes"}', '{"decision": "changes", "message": "  "}'):
            self.assertEqual(parse_decision(text)['decision'], 'approve', text)


class ReviewerTests(unittest.TestCase):
    def test_review_is_charged_and_recorded(self):
        with tempfile.TemporaryDirectory() as temp:
            key = Path(temp) / 'key'
            key.write_text('sk-ant-fixture')
            sent = []
            book = ledger(temp)
            reviewer = Reviewer(book, key, opener=lambda body: sent.append(body) or reply(
                '{"decision": "changes", "message": "Rename the helper as the ticket asks."}'))
            decision = reviewer.review('Ticket text', 'Done.', 'diff --git a/x b/x', Path(temp) / 'r1', 'arm/t/1', 2,
                                       criteria=['Removes the unused helper'])
            self.assertEqual(decision['decision'], 'changes')
            (body,) = sent
            self.assertEqual(body['model'], SONNET)
            self.assertNotIn('temperature', body)  # Sonnet 5.5 rejects it.
            self.assertIn('Ticket text', body['messages'][0]['content'])
            self.assertIn('## Acceptance criteria\n- Removes the unused helper', body['messages'][0]['content'])
            receipt = json.loads((Path(temp) / 'r1/receipt.json').read_text())
            self.assertAlmostEqual(receipt['upper_usd'], (3000 * 2 + 80 * 10) / 1e6)
            self.assertEqual(book.snapshot()['calls_by_state']['settled']['count'], 1)

    def test_rejections_retry_without_charge(self):
        with tempfile.TemporaryDirectory() as temp:
            key = Path(temp) / 'key'
            key.write_text('sk-ant-fixture')
            answers = [(529, {'type': 'error'}), reply('{"decision": "approve"}')]
            book = ledger(temp)
            with patch('efficiency_bench.session_user.time.sleep'):
                decision = Reviewer(book, key, opener=lambda body: answers.pop(0)).review(
                    'T', 'M', 'D', Path(temp) / 'r', 'arm/t/1', 2)
            self.assertEqual(decision['decision'], 'approve')
            self.assertAlmostEqual(book.snapshot()['model_and_grading_upper_usd'], (3000 * 2 + 80 * 10) / 1e6, places=5)


    def test_a_refused_request_is_not_billed_and_does_not_block_the_arm(self):
        with tempfile.TemporaryDirectory() as temp:
            key = Path(temp) / 'key'
            key.write_text('sk-ant-fixture')
            book = ledger(temp)
            refused = (400, {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'bad field'}})
            with self.assertRaises(RuntimeError):
                Reviewer(book, key, opener=lambda body: refused).review('T', 'M', 'D', Path(temp) / 'r', 'arm/t/1', 2)
            self.assertEqual(book.snapshot()['model_and_grading_upper_usd'], 0)
            book.reserve('arm/t/next', 'agent', 0.01, 2)
            self.assertIn('bad field', (Path(temp) / 'r/error.json').read_text())


class CriteriaTests(unittest.TestCase):
    def test_only_must_have_rubric_titles_become_criteria(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / 'tests').mkdir()
            (Path(temp) / 'tests/rubrics.json').write_text(json.dumps([
                {'id': 'a', 'title': '1.1: Moves the parser', 'annotations': {'importance': 'must have'}},
                {'id': 'b', 'title': '2.1: Nice docstring', 'annotations': {'importance': 'nice to have'}}]))
            self.assertEqual(acceptance_criteria(temp), ['1.1: Moves the parser'])
            self.assertEqual(acceptance_criteria(Path(temp) / 'missing'), [])


class WorkdayTests(unittest.TestCase):
    def test_waits_only_the_rest_of_the_idle_gap(self):
        slept, now = [], [1000.0]
        day = Workday(Mock(model=SONNET), idle_seconds=360, sleep=slept.append, clock=lambda: now[0])
        self.assertEqual(day.wait(None), 0.0)
        self.assertEqual(day.wait(900.0), 260.0)
        self.assertEqual(day.wait(500.0), 0.0)
        self.assertEqual(slept, [260.0])


class SessionTicketTests(unittest.TestCase):
    def test_review_round_resumes_the_same_session_after_an_idle_gap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            gateway = Mock()
            gateway.register.return_value = 'http://172.30.0.1:8765/api/token'
            reviewer = Mock(model=SONNET)
            reviewer.review.side_effect = [{'decision': 'changes', 'message': 'Please also update docs.'},
                                           {'decision': 'approve', 'message': ''},
                                           {'decision': 'approve', 'message': ''}]
            slept = []
            day = Workday(reviewer, idle_seconds=360, rounds=2, sleep=slept.append)
            agent = native_claude.ClaudeAgent(gateway, 'arm/t', 60, root / 'trial',
                                              test_native_claude.ClaudeAgentTests().runtime(root), workday=day)
            agent.current_base = 'abc123'
            agent.current_criteria = ['Updates the docs']
            events = ('{"type":"system","subtype":"init","session_id":"s-1"}\n'
                      '{"type":"result","result":"Refactored the parser.","num_turns":4}\n')
            box = Mock()
            box.execute.return_value = {'exit_code': 0, 'stdout': events, 'stderr': '', 'wall_seconds': 1}
            record = agent.ticket('Fix it', box, root / 'trial/ticket-00', 10800)
            scripts = [c.args[0] for c in box.execute.call_args_list]
            claude_runs = [s for s in scripts if '--model claude-opus-5-5' in s]
            self.assertEqual(len(claude_runs), 2)
            self.assertNotIn('--resume', claude_runs[0])
            self.assertIn('--resume s-1', claude_runs[1])
            self.assertTrue(any(s.startswith('git diff abc123') for s in scripts))
            self.assertEqual(reviewer.review.call_args_list[0].args[:2], ('Fix it', 'Refactored the parser.'))
            self.assertEqual(reviewer.review.call_args_list[0].kwargs['criteria'], ['Updates the docs'])
            self.assertEqual(record['workday']['changes_requested'], 1)
            self.assertEqual(len(slept), 1)
            self.assertEqual((root / 'trial/ticket-00/round-1-prompt.txt').read_text(), 'Please also update docs.')
            agent.ticket('Next', box, root / 'trial/ticket-01', 10800)
            self.assertEqual(len(slept), 2)  # The next ticket also starts after the idle gap.

    def test_codex_review_round_resumes_its_thread_after_an_idle_gap(self):
        from efficiency_bench.native_agent import NativeAgent, final_text
        from efficiency_bench.providers import SOL
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            gateway = Mock()
            gateway.register.return_value = 'http://172.30.0.1:8765/api/token'
            reviewer = Mock(model=SONNET)
            reviewer.review.side_effect = [{'decision': 'changes', 'message': 'Please also update docs.'},
                                           {'decision': 'approve', 'message': ''},
                                           {'decision': 'approve', 'message': ''}]
            slept = []
            day = Workday(reviewer, idle_seconds=360, rounds=2, sleep=slept.append)
            agent = NativeAgent(SOL, gateway, 'arm/t', 60, root / 'trial', '/runtime', [], workday=day)
            agent.current_base, agent.current_criteria = 'abc123', ['Updates the docs']
            events = ('{"type":"thread.started","thread_id":"th-1"}\n'
                      '{"type":"item.completed","item":{"type":"agent_message","text":"Draft."}}\n'
                      '{"type":"item.completed","item":{"type":"agent_message","text":"Refactored the parser."}}\n')
            self.assertEqual(final_text(events), 'Refactored the parser.')
            box = Mock()
            box.execute.return_value = {'exit_code': 0, 'stdout': events, 'stderr': '', 'wall_seconds': 1}
            record = agent.ticket('Fix it', box, root / 'trial/ticket-00', 10800)
            codex_runs = [c.args[0] for c in box.execute.call_args_list if 'codex.js' in c.args[0]]
            self.assertEqual(len(codex_runs), 2)
            self.assertNotIn(' resume ', codex_runs[0])
            self.assertIn(' resume th-1 ', codex_runs[1])
            self.assertEqual(reviewer.review.call_args_list[0].args[:2], ('Fix it', 'Refactored the parser.'))
            self.assertEqual(reviewer.review.call_args_list[0].kwargs['criteria'], ['Updates the docs'])
            self.assertEqual((record['workday']['changes_requested'], len(slept)), (1, 1))
            self.assertTrue((root / 'trial/ticket-00/native-prompt.txt').read_text().endswith('Fix it'))
            self.assertEqual((root / 'trial/ticket-00/round-1-prompt.txt').read_text(), 'Please also update docs.')
            agent.ticket('Next', box, root / 'trial/ticket-01', 10800)
            self.assertEqual(len(slept), 2)


if __name__ == '__main__':
    unittest.main()
