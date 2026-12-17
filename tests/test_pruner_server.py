"""SWE-Pruner server and vendored line logic with a fake model. No torch, weights or network."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pruner_fakes import VENDOR, WordTokenizer, line_pruner, vendored
from efficiency_bench import native_agent, pruner_server


ROOT = Path(__file__).resolve().parents[1]


def post(url, body, raw=False):
    data = body if raw else json.dumps(body).encode()
    request = urllib.request.Request(url + '/prune', data, {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        with error:
            return error.code, json.loads(error.read())


class VendoredLineLogicTests(unittest.TestCase):
    def setUp(self):
        self.infer = vendored()

    def test_one_line_gaps_are_refilled_and_dropped_runs_are_counted(self):
        code = '\n'.join(['keep alpha', 'drop one', 'keep beta', 'drop two', 'drop three',
                          'drop four long enough to exceed the marker', 'keep gamma', '', 'drop tail line']) + '\n'
        scores = {1: 0.9, 2: 0.1, 3: 0.9, 4: 0.1, 5: 0.1, 6: 0.1, 7: 0.9, 9: 0.2}
        pruned, kept = self.infer.prune_code_lines(code, scores, 0.5)
        self.assertEqual(kept, [1, 2, 3, 7])
        self.assertEqual(pruned, 'keep alpha\ndrop one\nkeep beta\n(filtered 3 lines)\nkeep gamma\n(filtered 2 lines)')
        short, _ = self.infer.prune_code_lines('keep a\nx\ny\nkeep b\n', {1: 0.9, 4: 0.9}, 0.5)
        self.assertEqual(short, 'keep a\nx\ny\nkeep b')  # Dropped text shorter than the marker is restored.
        self.assertEqual(self.infer.prune_code_lines('a\nb\n', {1: 0.5}, 0.5)[1], [1])

    def test_line_scores_are_character_means_and_overlaps_average(self):
        code = 'ab cd\nef\n'
        tokens = [('ab', 1.0), ('cd', 0.0), ('ef', 0.4)]
        self.assertEqual(self.infer.aggregate_token_scores_to_lines(code, tokens, [(0, 2), (3, 5), (6, 8)]),
                         {1: 0.5, 2: 0.4})
        merged, offsets = self.infer.merge_token_scores_from_chunks(code, [
            ([('ab', 1.0), ('cd', 0.2)], [(0, 2), (3, 5)], 0, 5),
            ([('cd', 0.6), ('ef', 0.4)], [(0, 2), (3, 5)], 3, 8)])
        self.assertEqual(offsets, [(0, 2), (3, 5), (6, 8)])
        self.assertAlmostEqual(merged[1][1], 0.4)

    def test_chunked_pruning_matches_whole_output_and_long_queries_fail_open(self):
        lines = [('keep%d ' % i) * 8 if i % 7 == 0 else ('drop%d ' % i) * 8 for i in range(1300)]
        code = '\n'.join(line.strip() for line in lines) + '\n'
        pruner = line_pruner()
        response = pruner.prune({'query': 'Which lines are kept?', 'code': code, 'threshold': 0.5,
                                 'chunk_overlap_tokens': 50})
        self.assertGreater(response['chunks'], 1)
        self.assertEqual(len(pruner.calls), response['chunks'])
        self.assertFalse(any(pad for _, _, pad in pruner.calls))
        expected = {n: 0.9 if (n - 1) % 7 == 0 else 0.1 for n in range(1, 1301)}
        self.assertEqual(response['pruned_code'], self.infer.prune_code_lines(code, expected, 0.5)[0])
        self.assertIsNone(response['error_msg'])
        self.assertLess(response['left_token_cnt'], response['origin_token_cnt'])
        too_long = pruner.prune({'query': 'why ' * 8200, 'code': code})
        self.assertEqual((too_long['pruned_code'], too_long['chunks']), (code, 0))
        self.assertIn('Query too long', too_long['error_msg'])

    def test_padding_is_right_padding_to_8192_only_when_requested(self):
        tokenizer = WordTokenizer()
        plain = self.infer.build_input_for_llm('q', 'a b\nc', tokenizer, instruction=self.infer.INSTRUCTION)
        padded = self.infer.build_input_for_llm('q', 'a b\nc', tokenizer, instruction=self.infer.INSTRUCTION, pad=True)
        self.assertEqual(len(padded['input_ids']), 8192)
        self.assertEqual(padded['input_ids'][:len(plain['input_ids'])], plain['input_ids'])
        self.assertEqual(sum(padded['attention_mask']), len(plain['input_ids']))
        self.assertEqual((plain['doc_start'], plain['doc_end']), (padded['doc_start'], padded['doc_end']))


class PrunerServerTests(unittest.TestCase):
    def start(self, pruner, **options):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        server = pruner_server.PrunerServer(pruner, Path(self.temp.name) / 'pruner/requests.jsonl',
                                            {'weights': 'pinned'}, bind='127.0.0.1', port=0, **options)
        self.addCleanup(server.close)
        return server

    def log(self, server):
        return [json.loads(line) for line in server.log_path.read_text().splitlines()]

    def test_prune_returns_authors_fields_and_logs_sizes_not_text(self):
        server = self.start(line_pruner())
        code = 'keepme keepthis keepline\n' + 'drop that line now\n' * 30
        status, body = post(server.url, {'query': 'What is kept?', 'code': code, 'include_token_scores': False})
        self.assertEqual(status, 200)
        self.assertEqual(body['pruned_code'], 'keepme keepthis keepline\n(filtered 30 lines)')
        self.assertEqual(body['token_scores'], [])
        self.assertEqual(body['kept_frags'], [1])
        self.assertIsNone(body['error_msg'])
        for field in ('score', 'origin_token_cnt', 'left_token_cnt', 'model_input_token_cnt',
                      'request_id', 'queue_ms', 'infer_ms', 'server_ms'):
            self.assertIn(field, body)
        self.assertNotIn('line_scores', body)
        status, full = post(server.url, {'query': 'What is kept?', 'code': code})
        self.assertTrue(full['token_scores'])
        [first, second] = self.log(server)
        self.assertEqual(first['status'], 200)
        self.assertEqual(first['code_sha256'], hashlib.sha256(code.encode()).hexdigest())
        self.assertEqual((first['code_chars'], first['code_lines'], first['kept_lines']), (len(code), 31, 1))
        self.assertAlmostEqual(first['kept_ratio'], body['left_token_cnt'] / body['origin_token_cnt'])
        self.assertNotIn('keepthis', server.log_path.read_text())
        health = pruner_server.health(server.url)
        self.assertEqual((health['status'], health['weights'], health['served']), ('healthy', 'pinned', 2))

    def test_invalid_requests_and_model_failures_are_reported(self):
        class Broken:
            def prune(self, request):
                raise RuntimeError('out of memory')
        server = self.start(Broken())
        for body in ({'code': 'x'}, {'query': ' ', 'code': 'x'}, {'query': 'q', 'code': 'x', 'threshold': 2},
                     {'query': 'q', 'code': 'x', 'chunk_overlap_tokens': True}):
            with self.subTest(body=body):
                self.assertEqual(post(server.url, body)[0], 400)
        self.assertEqual(post(server.url, b'not json', raw=True)[0], 400)
        self.assertEqual(post(server.url, {'query': 'q', 'code': 'x'}), (500, {'error_msg': 'RuntimeError: out of memory'}))
        self.assertEqual([row['status'] for row in self.log(server)], [400] * 5 + [500])
        self.assertEqual(pruner_server.health(server.url)['failed'], 1)

    def test_requests_queue_for_one_model_slot_then_get_503(self):
        release, entered = threading.Event(), threading.Event()

        class Slow:
            def prune(self, request):
                entered.set()
                release.wait(10)
                return line_pruner().prune(request)
        server = self.start(Slow(), concurrency=1, max_wait_seconds=0.3)
        first = []
        worker = threading.Thread(target=lambda: first.append(post(server.url, {'query': 'q', 'code': 'keep a\n'})))
        worker.start()
        self.assertTrue(entered.wait(5))
        self.assertEqual(post(server.url, {'query': 'q', 'code': 'keep b\n'})[0], 503)
        release.set()
        worker.join(10)
        self.assertEqual(first[0][0], 200)
        rows = self.log(server)
        self.assertEqual(sorted(row['status'] for row in rows), [200, 503])
        self.assertGreaterEqual(next(r for r in rows if r['status'] == 503)['queue_ms'], 250)
        self.assertEqual(pruner_server.health(server.url)['rejected'], 1)

    def test_model_files_must_match_their_pins(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp)
            (model / 'model.safetensors').write_bytes(b'weights')
            pins = pruner_server.pins()
            pins['weights']['files'] = {'model.safetensors': {'size': 7, 'sha256': hashlib.sha256(b'weights').hexdigest()}}
            with patch.object(pruner_server, 'pins', return_value=pins):
                self.assertEqual(pruner_server.verify_model(model)['weights_sha256'],
                                 hashlib.sha256(b'weights').hexdigest())
                (model / 'model.safetensors').write_bytes(b'Weights')
                with self.assertRaises(RuntimeError):
                    pruner_server.verify_model(model)
            with self.assertRaises(RuntimeError):
                pruner_server.verify_model(model)  # Real pins: every file is missing or different.

    def test_launch_reports_a_server_that_cannot_start(self):
        with tempfile.TemporaryDirectory() as temp:
            started = time.monotonic()
            with self.assertRaises(RuntimeError):
                pruner_server.launch(sys.executable, Path(temp) / 'missing-model', Path(temp) / 'log',
                                     bind='127.0.0.1', port=0, timeout=60)
            self.assertLess(time.monotonic() - started, 60)
            self.assertIn('Pruner model file differs', (Path(temp) / 'log/server.log').read_text())

    def test_smoke_fixtures_and_kept_line_comparison(self):
        spec = importlib.util.spec_from_file_location('pruner_smoke', ROOT / 'scripts/pruner-smoke.py')
        smoke = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smoke)
        cases = smoke.fixtures()
        self.assertEqual([c['name'] for c in cases], ['source-1k', 'source-10k', 'source-30k', 'pytest-log-10k'])
        for case, (_, _, size, _) in zip(cases, smoke.FIXTURES):
            self.assertTrue(0.8 * size <= case['chars'] <= size, case['name'])
        self.assertIn('AssertionError: 0 != 2', cases[3]['text'])
        reference = {'kept': [1, 2], 'line_scores': {'1': 0.9, '2': 0.505, '3': 0.1}}
        near = smoke.compare(reference, {'kept': [1], 'line_scores': {'1': 0.9, '2': 0.49, '3': 0.1}}, 0.01)
        far = smoke.compare(reference, {'kept': [1, 2, 3], 'line_scores': {'1': 0.9, '2': 0.505, '3': 0.6}}, 0.01)
        self.assertEqual((near['flipped_lines'], near['flipped_far_from_threshold']), ([2], []))
        self.assertEqual((far['flipped_lines'], far['flipped_far_from_threshold']), ([3], [3]))
        self.assertAlmostEqual(far['max_line_score_diff'], 0.5)

    def test_pins_are_consistent_across_vendor_config_and_agent(self):
        source = json.loads((VENDOR / 'SOURCE.json').read_text())
        self.assertEqual(hashlib.sha256((VENDOR / 'LICENSE').read_bytes()).hexdigest(), source['license_sha256'])
        self.assertEqual(hashlib.sha256((VENDOR / source['base_config']['path']).read_bytes()).hexdigest(),
                         source['base_config']['sha256'])
        config = json.loads((ROOT / 'configs/compression-campaign.json').read_text())
        arms = [a for a in config['arms'] if a['id'] in native_agent.PRUNER_METHODS]
        self.assertEqual(sorted(a['id'] for a in arms), sorted(native_agent.PRUNER_METHODS))
        for arm in arms:
            self.assertEqual(arm['weights'], 'ayanami-kitasan/code-pruner@' + source['weights']['revision'])
            self.assertEqual(arm['weights_sha256'], source['weights']['files']['model.safetensors']['sha256'])
            self.assertEqual(arm['upstream_commit'], source['commit'])
        self.assertEqual(pruner_server.URL, native_agent.PRUNER_URL)


if __name__ == '__main__':
    unittest.main()


class RelayTests(unittest.TestCase):
    def test_relay_forwards_requests_to_the_remote_server(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import socket, threading, urllib.request
        from efficiency_bench import pruner_server

        class Remote(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                reply = b'echo:' + body
                self.send_response(200); self.send_header('Content-Length', str(len(reply))); self.end_headers()
                self.wfile.write(reply)

        remote = ThreadingHTTPServer(('127.0.0.1', 0), Remote)
        threading.Thread(target=remote.serve_forever, daemon=True).start()
        probe = socket.socket(); probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]; probe.close()
        relay = pruner_server.Relay('127.0.0.1', remote.server_address[1], bind='127.0.0.1', port=port)
        try:
            request = urllib.request.Request('http://127.0.0.1:%d/prune' % port, data=b'x' * 70000)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=10) as response:
                self.assertEqual(response.read(), b'echo:' + b'x' * 70000)
        finally:
            relay.close(); remote.shutdown(); remote.server_close()
