"""Claude Code arms: Anthropic broker path, exact receipts, runtime pinning and launch; no network."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from efficiency_bench import native_claude
from efficiency_bench.budget import Ledger
from efficiency_bench.native_gateway import NativeGateway, stream_response
from efficiency_bench.providers import HAIKU, OPUS, SONNET, claude_cost, request_upper


def sse(*events):
    return b''.join(b'event: %s\ndata: %s\n\n' % (e['type'].encode(), json.dumps(e).encode()) for e in events)


START = {'type': 'message_start', 'message': {'id': 'msg_1', 'model': OPUS, 'content': [], 'stop_reason': None,
         'usage': {'input_tokens': 12, 'cache_creation_input_tokens': 3000, 'cache_read_input_tokens': 90000,
                   'cache_creation': {'ephemeral_5m_input_tokens': 3000, 'ephemeral_1h_input_tokens': 0},
                   'output_tokens': 1}}}
DELTA = {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use'}, 'usage': {'output_tokens': 420}}
STOP = {'type': 'message_stop'}


def response(status, chunks):
    value = Mock(status_code=status, headers={'Content-Type': 'text/event-stream', 'request-id': 'req_1'})
    value.__enter__ = Mock(return_value=value)
    value.__exit__ = Mock(return_value=False)
    value.iter_content.return_value = chunks
    return value


class ClaudeReceiptTests(unittest.TestCase):
    def test_stream_usage_merges_start_and_delta(self):
        usage, message = stream_response(sse(START, DELTA, STOP), OPUS)
        self.assertEqual((usage['output_tokens'], usage['cache_read_input_tokens']), (420, 90000))
        self.assertEqual(message['stop_reason'], 'tool_use')
        with self.assertRaises(ValueError):
            stream_response(sse(START, STOP), OPUS)  # No stop reason: incomplete.
        with self.assertRaises(ValueError):
            stream_response(sse(START, {'type': 'error', 'error': {'type': 'overloaded_error'}}), OPUS)

    def test_saved_message_keeps_the_generated_blocks(self):
        blocks = [{'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
                  {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Reading '}},
                  {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'it.'}},
                  {'type': 'content_block_start', 'index': 1,
                   'content_block': {'type': 'tool_use', 'id': 'toolu_9', 'name': 'Read', 'input': {}}},
                  {'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'input_json_delta', 'partial_json': '{"file_'}},
                  {'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'input_json_delta', 'partial_json': 'path": "/a"}'}}]
        _, message = stream_response(sse(START, *blocks, DELTA, STOP), OPUS)
        self.assertEqual(message['content'], [{'type': 'text', 'text': 'Reading it.'},
                                              {'type': 'tool_use', 'id': 'toolu_9', 'name': 'Read',
                                               'input': {'file_path': '/a'}}])

    def test_prices_are_exact_per_model_and_cache_line(self):
        usage = dict(START['message']['usage'], output_tokens=420)
        receipt = claude_cost(OPUS, usage)
        expected = (12 * 4 + 3000 * 5 + 90000 * .2 + 420 * 20) / 1e6
        self.assertAlmostEqual(receipt['upper_usd'], expected)
        self.assertEqual((receipt['input_tokens'], receipt['cached_input_tokens'], receipt['cache_write_tokens']),
                         (93012, 90000, 3000))
        hour = dict(usage, cache_creation={'ephemeral_5m_input_tokens': 0, 'ephemeral_1h_input_tokens': 3000})
        self.assertAlmostEqual(claude_cost(OPUS, hour)['upper_usd'] - receipt['upper_usd'], 3000 * 3 / 1e6)
        small = claude_cost(HAIKU, {'input_tokens': 1000, 'output_tokens': 10})
        self.assertAlmostEqual(small['upper_usd'], (1000 * .1 + 10 * .5) / 1e6)
        large = claude_cost(HAIKU, {'input_tokens': 150000, 'output_tokens': 10})
        self.assertAlmostEqual(large['upper_usd'], (150000 * .5 + 10 * 2.5) / 1e6)
        self.assertAlmostEqual(claude_cost(SONNET, {'input_tokens': 10, 'output_tokens': 1})['upper_usd'], 30 / 1e6)
        for bad in ({'inference_geo': 'us'}, {'speed': 'fast'}):
            with self.assertRaises(ValueError):
                claude_cost(OPUS, dict(usage, **bad))
        receipt_upper = request_upper(OPUS, {'messages': 'x' * 1000}, 32000)
        self.assertGreater(receipt_upper, receipt['upper_usd'])


class ClaudeGatewayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.key = self.root / 'key'
        self.key.write_text('sk-ant-fixture-not-a-credential')
        self.ledger = Ledger(self.root / 'budget.sqlite', 10, 1)
        self.gateway = NativeGateway(OPUS, self.ledger, bind='127.0.0.1', port=0, key_file=self.key)
        self.endpoint = self.gateway.register('trial', 3, self.root / 'provider')
        self.gateway.ticket_limits(self.endpoint, 600, 2)

    def tearDown(self):
        self.gateway.close()
        self.temp.cleanup()

    def send(self, body, upstream, path='/v1/messages?beta=true'):
        handler = Mock(path=self.endpoint[len(self.gateway.url):] + path, command='POST',
                       headers={'x-api-key': 'controller-placeholder', 'anthropic-version': '2023-06-01',
                                'anthropic-beta': 'fixture-beta'})
        requests = types.SimpleNamespace(request=Mock(side_effect=upstream))
        with patch.dict(sys.modules, {'requests': requests}):
            self.gateway.handle(handler, json.dumps(body).encode())
        return requests.request, handler

    def body(self, model=OPUS, **extra):
        return dict(model=model, max_tokens=32000, stream=True, messages=[{'role': 'user', 'content': 'hi'}], **extra)

    def test_receipt_key_and_headers(self):
        sent, _ = self.send(self.body(), [response(200, [sse(START, DELTA, STOP)])])
        headers = sent.call_args.kwargs['headers']
        self.assertEqual(sent.call_args.args[1], 'https://api.anthropic.com/v1/messages?beta=true')
        self.assertEqual((headers['x-api-key'], headers['anthropic-beta']), ('sk-ant-fixture-not-a-credential',
                                                                               'fixture-beta'))
        receipt = json.loads((self.root / 'provider/call-0001.receipt.json').read_text())
        self.assertEqual((receipt['model'], receipt['output_tokens']), (OPUS, 420))
        captured = json.loads((self.root / 'provider/call-0001.request.json').read_text())
        self.assertNotIn('x-api-key', {k.lower() for k in captured['forwarded_headers_without_credentials']})
        for path in self.root.rglob('*'):
            if path.is_file() and path != self.key:
                self.assertNotIn(b'sk-ant-fixture', path.read_bytes(), str(path))
        self.ledger.assert_reconciled()

    def test_helper_models_are_charged_but_do_not_use_the_request_cap(self):
        upstream = [response(200, [sse(dict(START, message=dict(START['message'], model=HAIKU)), DELTA, STOP)])
                    for _ in range(3)]
        for _ in range(3):
            self.send(self.body(HAIKU), [upstream.pop()])
        self.assertEqual(len(list((self.root / 'provider').glob('*.receipt.json'))), 3)
        route = self.gateway.routes[self.endpoint.rsplit('/', 1)[-1]]
        self.assertEqual(route['ticket_requests'], 0)

    def test_refusals_before_dispatch(self):
        for body, path in ((self.body('claude-fable-5-1'), '/v1/messages'),
                           (self.body(speed='fast'), '/v1/messages'),
                           (self.body(inference_geo='us'), '/v1/messages'),
                           (self.body(tools=[{'type': 'web_search_20250305', 'name': 'web_search'}]), '/v1/messages'),
                           (self.body(), '/v1/files')):
            with self.subTest(body=body, path=path):
                sent, _ = self.send(body, [], path)
                sent.assert_not_called()
        self.assertEqual(self.ledger.snapshot()['model_and_grading_upper_usd'], 0)

    def test_overload_is_unbilled_and_its_retry_goes_upstream(self):
        overloaded = b'{"type":"error","error":{"type":"overloaded_error"}}'
        sent, _ = self.send(self.body(), [response(529, [overloaded]), response(200, [sse(START, DELTA, STOP)])])
        self.send(self.body(), [response(200, [sse(START, DELTA, STOP)])])
        self.assertTrue((self.root / 'provider/call-0001.rejected.json').exists())
        self.assertTrue((self.root / 'provider/call-0002.receipt.json').exists())
        early = sse({'type': 'error', 'error': {'type': 'overloaded_error'}})
        self.send(self.body(), [response(200, [early])])
        self.assertTrue((self.root / 'provider/call-0003.rejected.json').exists())
        receipt = json.loads((self.root / 'provider/call-0002.receipt.json').read_text())
        self.assertAlmostEqual(self.ledger.snapshot()['model_and_grading_upper_usd'], receipt['upper_usd'], places=6)

    def test_failed_mid_stream_keeps_full_exposure_without_replay(self):
        broken = sse(START, {'type': 'error', 'error': {'type': 'overloaded_error'}})
        sent, _ = self.send(self.body(), [response(200, [broken])])
        again, _ = self.send(self.body(), [])
        again.assert_not_called()
        self.assertTrue((self.root / 'provider/call-0001.accounting.json').exists())
        self.assertGreater(self.ledger.snapshot()['model_and_grading_upper_usd'], 0)


class ClaudeAgentTests(unittest.TestCase):
    def runtime(self, root):
        runtime = root / 'runtime'
        for name in ('glibc/claude', 'musl/claude'):
            (runtime / name).parent.mkdir(parents=True, exist_ok=True)
            (runtime / name).write_bytes(b'binary ' + name.encode())
        (runtime / 'bin').mkdir()
        (runtime / 'bin/claude').write_text(native_claude.launcher_script())
        names = ['glibc/claude', 'musl/claude', 'bin/claude']
        (runtime / 'manifest.json').write_text(json.dumps({'version': native_claude.VERSION, 'sha256': {
            n: hashlib.sha256((runtime / n).read_bytes()).hexdigest() for n in names}}))
        return runtime

    def test_launch_is_stock_with_transport_settings_and_resumes_one_session(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            gateway = Mock()
            gateway.register.return_value = 'http://172.30.0.1:8765/api/token'
            agent = native_claude.ClaudeAgent(gateway, 'owner', 20, root / 'trial', self.runtime(root))
            self.assertIn((root / 'runtime', native_claude.RUNTIME, True), agent.mounts)
            events = '{"type":"system","subtype":"init","session_id":"s-1"}\n{"type":"result","num_turns":3}\n'
            box = Mock()
            box.execute.return_value = {'exit_code': 0, 'stdout': events, 'stderr': '', 'wall_seconds': 1}
            record = agent.ticket('Fix it', box, root / 'trial/ticket-00', 900)
            script = box.execute.call_args.args[0]
            for part in ('--model claude-opus-5-5', '--effort medium', '--output-format stream-json',
                         '--dangerously-skip-permissions', '--disallowedTools WebSearch,WebFetch',
                         'ANTHROPIC_BASE_URL=http://172.30.0.1:8765/api/token',
                         'ANTHROPIC_API_KEY=controller-placeholder', '< /efficiency-prompt.txt'):
                self.assertIn(part, script)
            self.assertNotIn('--resume', script)
            self.assertEqual((record['session_id'], record['native_result']['num_turns']), ('s-1', 3))
            agent.ticket('Next', box, root / 'trial/ticket-01', 900)
            self.assertIn('--resume s-1', box.execute.call_args.args[0])
            box.execute.return_value = dict(box.execute.return_value,
                                            stdout='{"type":"system","subtype":"init","session_id":"s-2"}\n')
            with self.assertRaises(RuntimeError):
                agent.ticket('Again', box, root / 'trial/ticket-02', 900)

    def test_each_trial_marks_its_first_task_text_and_resumes_unmarked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            gateway = Mock()
            gateway.register.return_value = 'http://172.30.0.1:8765/api/token'
            events = '{"type":"system","subtype":"init","session_id":"s-1"}\n{"type":"result","num_turns":1}\n'
            box = Mock()
            box.execute.return_value = {'exit_code': 0, 'stdout': events, 'stderr': '', 'wall_seconds': 1}
            first = native_claude.ClaudeAgent(gateway, 'a', 20, root / 'a', self.runtime(root))
            second = native_claude.ClaudeAgent(gateway, 'b', 20, root / 'b', root / 'runtime')
            for agent in (first, second):
                agent.ticket('Fix it', box, agent.directory / 'ticket-00', 900)
            texts = [(a.directory / 'ticket-00/native-prompt.txt').read_text() for a in (first, second)]
            self.assertNotEqual(texts[0], texts[1])
            for agent, text in zip((first, second), texts):
                # The stock instruction stays a shared, cacheable prefix; the marker precedes the task.
                self.assertEqual(text, native_claude.PROMPT + 'Reference: %s\n\nFix it' % agent.cache_marker)
                launch = json.loads((agent.directory / 'ticket-00/native-launch.json').read_text())
                self.assertEqual(launch['cache_marker'], agent.cache_marker)
            first.ticket('Next', box, root / 'a/ticket-01', 900)
            self.assertEqual((root / 'a/ticket-01/native-prompt.txt').read_text(), native_claude.PROMPT + 'Next')
            plain = native_claude.ClaudeAgent(gateway, 'c', 20, root / 'c', root / 'runtime', cache_marker=False)
            plain.ticket('Fix it', box, root / 'c/ticket-00', 900)
            self.assertEqual((root / 'c/ticket-00/native-prompt.txt').read_text(), native_claude.PROMPT + 'Fix it')

    def test_changed_runtime_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = self.runtime(Path(temp))
            (runtime / 'musl/claude').write_bytes(b'other')
            with self.assertRaises(ValueError):
                native_claude.runtime_manifest(runtime)
            runtime = self.runtime(Path(temp) / 'second')
            (runtime / 'bin/claude').write_text('#!/bin/sh\nexec /bin/true\n')
            with self.assertRaises(ValueError):
                native_claude.runtime_manifest(runtime)


if __name__ == '__main__':
    unittest.main()
