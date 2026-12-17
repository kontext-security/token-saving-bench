"""Offline transport/accounting checks; every server and receipt is a fixture."""

import copy
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import sys
import urllib.error
import urllib.request
from types import SimpleNamespace
from unittest.mock import Mock, patch

from efficiency_bench.budget import BudgetExceeded, Ledger
from efficiency_bench.native_proxy import (MethodProcess, ProxyGatewayAdapter, ProxyGuardError,
    ProxyRuntime, ScorerTap, decode_body, opener, preserve_native_settings, save, validate_scorer_response)
from efficiency_bench import native_proxy


PAYLOAD = (b'event: response.completed\ndata: {"type":"response.completed","response":'
           b'{"usage":{"input_tokens":12,"input_tokens_details":{"cached_tokens":3},'
           b'"output_tokens":2,"output_tokens_details":{"reasoning_tokens":1}}}}\n\n')
CHECKPOINT = 'a' * 64
TRACE_REQUEST = dict(contract='brain-api/v2', checkpoint_id=CHECKPOINT, nodes=[{}, {}])
TRACE_RESPONSE = dict(scores_q=[250000, 900000], tau_q=700000, checkpoint_id=CHECKPOINT)


def exchange(url, body=None, headers=None, method=None):
    request = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        response = opener().open(request, timeout=5)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        return response.status, response.read(), dict(response.headers)


def reply(handler, status, data, content_type='application/json'):
    try:
        handler.send_response(status)
        handler.send_header('Content-Type', content_type)
        handler.send_header('Content-Length', str(len(data)))
        handler.send_header('Connection', 'close'); handler.end_headers()
        handler.wfile.write(data)
    except (BrokenPipeError, ConnectionResetError):
        pass


class FixtureServer:
    def __init__(self, callback):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *unused):
                pass

            def do_POST(self):
                callback(self, self.rfile.read(int(self.headers.get('Content-Length', '0'))))

            def do_GET(self):
                callback(self, b'')

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = 'http://127.0.0.1:%d' % self.server.server_address[1]

    def close(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=5)


class FixtureGateway:
    """The authority bills mock bytes only after the proxy rewrite, never before."""
    model = 'gpt-6.1-sol'

    def __init__(self, root):
        self.ledger = Ledger(Path(root) / 'budget.sqlite')
        self.routes, self.received, self.closed = {}, [], False
        self.lock = threading.Lock()
        self.dispatched = threading.Event()
        self.release = None
        self.server = FixtureServer(self.handle)
        self.url = self.server.url

    def register(self, owner, cap, directory):
        token = 'owner-%d' % len(self.routes)
        self.routes[token] = dict(owner=owner, cap=cap, directory=Path(directory),
                                  deadline=0, max_requests=0, requests=0)
        return self.url + '/api/' + token

    def ticket_limits(self, endpoint, seconds, max_requests):
        route = self.routes[endpoint.rsplit('/', 1)[-1]]
        route.update(deadline=time.monotonic() + seconds, max_requests=max_requests, requests=0)

    def handle(self, handler, body):
        route = self.routes[handler.path.split('/')[2]]
        if handler.command == 'GET':
            reply(handler, 200, b'{"data":[]}'); return
        try:
            if time.monotonic() >= route['deadline'] or route['requests'] >= route['max_requests']:
                raise BudgetExceeded('Fixture deadline/request cap')
            identifier = self.ledger.reserve(route['owner'], 'agent', .05, route['cap'])
        except BudgetExceeded:
            reply(handler, 402, b'{"error":"Fixture admission failed"}'); return
        with self.lock:
            route['requests'] += 1
            self.received.append(dict(owner=route['owner'], raw=body,
                                      headers=dict(handler.headers), parsed=json.loads(body)))
        self.dispatched.set()
        if self.release:
            self.release.wait(5)
        self.ledger.settle(identifier, .01, dict(mock_usage=True, native_usage_available=False))
        reply(handler, 200, PAYLOAD, 'text/event-stream')

    def close(self):
        if not self.closed:
            self.server.close(); self.closed = True


class FixtureRuntime:
    method = 'headroom'
    compression_off = False
    strategy = 'compress'

    def validate(self):
        return {}, [], {}


class FixtureProcess:
    instances = []

    def __init__(self, runtime, directory, upstream):
        self.runtime, self.directory, self.upstream = runtime, Path(directory), upstream
        self.stopped, self.failed = False, False
        self.inputs, self.headers = [], []
        self.instances.append(self)

    def start(self):
        self.server = FixtureServer(self.handle)
        self.url = self.server.url

    def guard(self):
        if self.failed or self.stopped:
            raise ProxyGuardError('Fixture scorer unavailable')

    def stop(self):
        if not self.stopped:
            if hasattr(self, 'server'):
                self.server.close()
            self.stopped = True

    def handle(self, handler, raw):
        self.inputs.append(raw); self.headers.append(dict(handler.headers))
        if self.runtime.strategy == 'redirect':
            handler.send_response(302)
            handler.send_header('Location', self.upstream + handler.path)
            handler.send_header('Content-Length', '0'); handler.end_headers(); return
        if not raw:
            status, body, headers = exchange(self.upstream + handler.path, method='GET')
            reply(handler, status, body, headers.get('Content-Type', 'application/json')); return
        parsed = decode_body(raw, dict(handler.headers))[1]
        compressed = copy.deepcopy(parsed)
        if self.runtime.strategy == 'settings':
            compressed['reasoning'] = {'effort': 'low'}
        elif self.runtime.strategy == 'opaque':
            compressed['input'] = [v for v in compressed['input'] if v.get('type') != 'reasoning']
        elif self.runtime.strategy == 'scorer':
            self.failed = True
        if not self.runtime.compression_off:
            for item in compressed.get('input', []):
                if item.get('type') == 'function_call_output':
                    item['output'] = 'short'
        header = {'Content-Type': 'application/json'}
        status, body, headers = exchange(self.upstream + handler.path, json.dumps(compressed).encode(), header)
        if self.runtime.strategy == 'hidden' and status == 200:
            compressed['input'].append({'role': 'user', 'content': 'Fixture CCR restoration continuation'})
            status, body, headers = exchange(self.upstream + handler.path, json.dumps(compressed).encode(), header)
        reply(handler, status, body, headers.get('Content-Type', 'application/json'))


class NativeProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.gateway = FixtureGateway(self.root)
        self.addCleanup(self.gateway.close)
        self.runtime = FixtureRuntime()
        FixtureProcess.instances = []
        self.adapter = None

    def adapter_for(self, **kwargs):
        self.adapter = ProxyGatewayAdapter(self.gateway, self.runtime, bind='127.0.0.1',
                                           _runtime_factory=FixtureProcess, **kwargs)
        self.addCleanup(self.adapter.close)
        return self.adapter

    def register(self, owner='campaign/arm/trial-r1', cap=10):
        adapter = self.adapter or self.adapter_for()
        endpoint = adapter.register(owner, cap, self.root / owner / 'provider')
        adapter.ticket_limits(endpoint, 30, 10)
        return endpoint

    @staticmethod
    def body(output='full original tool bytes'):
        return dict(model='gpt-6.1-sol', stream=True, reasoning={'effort': 'medium'},
                    max_output_tokens=1024, service_tier='default', prompt_cache_key='trial-isolation-key',
                    input=[{'type': 'reasoning', 'encrypted_content': 'OPAQUE-NATIVE-REASONING'},
                           {'type': 'function_call_output', 'call_id': 'call1', 'output': output}])

    def test_original_wire_and_rewritten_charge_stay_separate_with_sse(self):
        endpoint = self.register()
        original = self.body('a full, untruncated output with important tail ' * 30)
        wire = gzip.compress(json.dumps(original, indent=3).encode())
        status, payload, headers = exchange(endpoint + '/v1/responses', wire,
            {'content-encoding': 'gzip', 'Authorization': 'Bearer DUMMY-ONLY', 'X-Api-Key': 'DUMMY-ONLY'})
        self.assertEqual((status, payload, headers['Content-Type']), (200, PAYLOAD, 'text/event-stream'))
        process = FixtureProcess.instances[0]
        self.assertEqual(process.inputs, [wire])
        self.assertFalse(any(k.lower() in ('authorization', 'x-api-key') for k in process.headers[0]))
        self.assertEqual(self.gateway.received[0]['parsed']['input'][-1]['output'], 'short')
        self.assertEqual(self.gateway.ledger.snapshot()['calls_by_state']['settled']['count'], 1)
        self.assertEqual(list(process.directory.glob('native-*.input.bin'))[0].read_bytes(), wire)
        self.assertEqual(list(process.directory.glob('gateway-*.input.json'))[0].read_text().count('short'), 1)
        self.assertFalse(list(process.directory.rglob('*.request.json')))

    def test_off_passthrough_has_private_owner_processes_and_no_auth(self):
        self.runtime.compression_off = True
        a, b = self.register('campaign/off/a-r1'), self.register('campaign/off/b-r1')
        self.assertNotEqual(a, b)
        raw = json.dumps(self.body()).encode()
        for endpoint in (a, b):
            self.assertEqual(exchange(endpoint + '/v1/responses', raw)[0], 200)
        self.assertEqual([r['parsed'] for r in self.gateway.received], [json.loads(raw)] * 2)
        self.assertEqual({p.directory for p in FixtureProcess.instances},
                         {self.root / 'campaign/off/a-r1/proxy', self.root / 'campaign/off/b-r1/proxy'})
        self.assertTrue(all(p.upstream.startswith(self.adapter.hop_url + '/api/') for p in FixtureProcess.instances))

    def test_hidden_generation_is_billed_to_same_owner_after_compression(self):
        self.runtime.strategy = 'hidden'
        endpoint = self.register()
        status, payload, _ = exchange(endpoint + '/v1/responses', json.dumps(self.body()).encode())
        self.assertEqual((status, payload), (200, PAYLOAD))
        self.assertEqual(len(self.gateway.received), 2)
        self.assertEqual({v['owner'] for v in self.gateway.received}, {'campaign/arm/trial-r1'})
        self.assertEqual(self.gateway.ledger.snapshot()['model_and_grading_upper_usd'], .02)
        self.assertTrue(all(v['parsed']['input'][1]['output'] == 'short' for v in self.gateway.received))

    def test_owner_cap_refuses_hidden_dispatch_without_losing_first_receipt(self):
        self.runtime.strategy = 'hidden'
        endpoint = self.register(cap=.05)
        status, _, _ = exchange(endpoint + '/v1/responses', json.dumps(self.body()).encode())
        self.assertEqual(status, 402)
        self.assertEqual(len(self.gateway.received), 1)
        self.assertEqual(self.gateway.ledger.snapshot()['model_and_grading_upper_usd'], .01)

    def test_duplicate_provider_body_is_never_redispatched(self):
        endpoint = self.register()
        raw = json.dumps(self.body()).encode()
        self.assertEqual(exchange(endpoint + '/v1/responses', raw)[0], 200)
        self.assertEqual(exchange(endpoint + '/v1/responses', raw)[0], 503)
        self.assertEqual(len(self.gateway.received), 1)
        with self.assertRaises(ProxyGuardError):
            self.adapter.ticket_limits(endpoint, 30, 10)

    def test_setting_or_opaque_mutation_and_scorer_failure_fail_before_charge(self):
        for strategy in ('settings', 'opaque', 'scorer'):
            self.runtime.strategy = strategy
            endpoint = self.register('campaign/' + strategy + '/trial-r1')
            self.assertEqual(exchange(endpoint + '/v1/responses', json.dumps(self.body()).encode())[0], 503)
        self.assertFalse(self.gateway.received)
        self.assertFalse(self.gateway.ledger.snapshot()['calls_by_state'])

    def test_no_redirect_and_no_background_generation(self):
        self.runtime.strategy = 'redirect'
        endpoint = self.register()
        self.assertEqual(exchange(endpoint + '/v1/responses', json.dumps(self.body()).encode())[0], 503)
        self.assertFalse(self.gateway.received)
        # A distinct owner is never allowed to call its hop without original ingress.
        self.runtime.strategy = 'compress'
        self.register('campaign/arm/other-r1')
        process = FixtureProcess.instances[-1]
        self.assertEqual(exchange(process.upstream + '/v1/responses', json.dumps(self.body()).encode())[0], 503)
        self.assertFalse(self.gateway.received)

    def test_admission_failure_opens_no_route_or_method(self):
        self.runtime.validate = lambda: (_ for _ in ()).throw(ProxyGuardError('Missing proof'))
        with self.assertRaises(ProxyGuardError):
            self.adapter_for()
        self.assertFalse(self.gateway.routes)
        self.assertFalse(FixtureProcess.instances)

    def test_cannot_reuse_owner_or_previous_proxy_directory(self):
        endpoint = self.register()
        with self.assertRaises(ProxyGuardError):
            self.adapter.register('campaign/arm/trial-r1', 10, self.root / 'another/provider')
        prior = self.root / 'prior/proxy'; prior.mkdir(parents=True)
        with self.assertRaises(ProxyGuardError):
            self.adapter.register('campaign/arm/new-r1', 10, self.root / 'prior/provider')
        self.assertEqual(len(self.gateway.routes), 1)
        self.assertTrue(endpoint.startswith(self.adapter.url))

    def test_close_keeps_live_and_unknown_charge_process_until_audit(self):
        endpoint = self.register()
        self.gateway.release = threading.Event()
        result = []
        thread = threading.Thread(target=lambda: result.append(exchange(endpoint + '/v1/responses',
                                  json.dumps(self.body()).encode())))
        thread.start()
        self.assertTrue(self.gateway.dispatched.wait(5))
        process = FixtureProcess.instances[0]
        with self.assertRaises(ProxyGuardError):
            self.adapter.close(timeout=.02)
        self.assertFalse(process.stopped)
        self.assertFalse(self.gateway.closed)
        self.gateway.release.set(); thread.join(5)
        self.assertEqual(result[0][0], 200)
        identifier = self.gateway.ledger.reserve('campaign/arm/trial-r1', 'agent', .1, 10)
        self.gateway.ledger.uncertain(identifier)
        with self.assertRaises(ProxyGuardError):
            self.adapter.close(timeout=.02)
        self.assertFalse(process.stopped)
        # This test audit restores the fixture row to pending, then retains the
        # full reservation. Nothing in the adapter releases a possible charge.
        with self.gateway.ledger.transaction() as db:
            db.execute("UPDATE calls SET state='pending' WHERE id=?", (identifier,))
        self.gateway.ledger.settle(identifier, .1, {'mock_full_exposure': True})
        self.adapter.close()
        self.assertTrue(process.stopped)
        self.assertTrue(self.gateway.closed)
        self.assertTrue(json.loads((process.directory / 'closed.json').read_bytes())['drained'])

    def test_ticket_limits_cannot_reset_while_generation_is_live(self):
        endpoint = self.register()
        self.gateway.release = threading.Event()
        thread = threading.Thread(target=lambda: exchange(endpoint + '/v1/responses', json.dumps(self.body()).encode()))
        thread.start()
        self.assertTrue(self.gateway.dispatched.wait(5))
        try:
            with self.assertRaises(ProxyGuardError):
                self.adapter.ticket_limits(endpoint, 30, 10, wait=.05)
        finally:
            self.gateway.release.set(); thread.join(5)

    def test_next_ticket_waits_for_a_timed_out_tickets_last_generation(self):
        endpoint = self.register()
        self.gateway.release = threading.Event()
        thread = threading.Thread(target=lambda: exchange(endpoint + '/v1/responses', json.dumps(self.body()).encode()))
        thread.start()
        self.assertTrue(self.gateway.dispatched.wait(5))
        threading.Timer(.2, self.gateway.release.set).start()
        self.adapter.ticket_limits(endpoint, 30, 10)
        thread.join(5)
        self.assertEqual(self.gateway.ledger.snapshot()['calls_by_state']['settled']['count'], 1)
        self.assertEqual(self.gateway.routes['owner-0']['requests'], 0)


def events(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


class ScorerAndEncodingTests(unittest.TestCase):
    def test_unresolved_scorer_does_not_block_dispatch_and_bytes_are_preserved(self):
        entered, release = threading.Event(), threading.Event()

        def brain(handler, body):
            entered.set(); release.wait(5); reply(handler, 200, json.dumps(TRACE_RESPONSE).encode())

        with tempfile.TemporaryDirectory() as root:
            server = FixtureServer(brain)
            tap = ScorerTap(server.url, root)
            result = []
            request = json.dumps(TRACE_REQUEST).encode()
            response = json.dumps(TRACE_RESPONSE).encode()
            thread = threading.Thread(target=lambda: result.append(exchange(tap.url + '/v1/score/trace', request)))
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                tap.guard()  # A client-abandoned step is Parsec's fail-open, not a refusal.
                release.set(); thread.join(5)
                self.assertEqual(result[0][:2], (200, response))
                self.assertEqual((Path(root) / 'brain-0001.input.bin').read_bytes(), request)
                self.assertEqual((Path(root) / 'brain-0001.response.bin').read_bytes(), response)
                self.assertTrue(json.loads((Path(root) / 'brain-0001.validation.json').read_bytes())['response_valid'])
                self.assertFalse(list(Path(root).glob('*.request.json')))
                self.assertEqual(events(Path(root) / 'fail-open.jsonl'), [])
            finally:
                release.set(); thread.join(5); tap.stop(); server.close()

    def test_tap_timeout_and_http_failure_are_recorded_fail_opens_without_latching(self):
        for timeout_case in (False, True):
            def brain(handler, body):
                if timeout_case:
                    time.sleep(.1)
                reply(handler, 500 if not timeout_case else 200, b'{"fixture":true}')

            with tempfile.TemporaryDirectory() as root:
                server = FixtureServer(brain)
                tap = ScorerTap(server.url, root, timeout=.03)
                try:
                    for _ in range(2):
                        status, payload, _ = exchange(tap.url + '/v1/score/trace', b'{"full":"original"}')
                        self.assertEqual(status, 503 if timeout_case else 500)
                        tap.guard()
                    if not timeout_case:
                        self.assertEqual(payload, b'{"fixture":true}')
                finally:
                    tap.stop(); server.close()
                timing = json.loads((Path(root) / 'brain-0002.timing.json').read_bytes())
                kind = 'parsec_scorer_timeout' if timeout_case else 'parsec_scorer_http_error'
                self.assertTrue(timing['failure'])
                self.assertEqual(timing['fail_open'], kind)
                recorded = events(Path(root) / 'fail-open.jsonl')
                self.assertEqual([e['kind'] for e in recorded], [kind, kind])
                self.assertEqual([e['sequence'] for e in recorded], [1, 2])

    def test_decode_refuses_unknown_encoding_invalid_json_and_oversized_decoding(self):
        original = json.dumps(NativeProxyTests.body()).encode()
        self.assertEqual(decode_body(gzip.compress(original), {'content-encoding': 'GZIP'})[0], original)
        for raw, headers in ((original, {'Content-Encoding': 'zstd'}), (b'[]', {}),
                             (b'{"model":"different"}', {})):
            with self.assertRaises(ProxyGuardError):
                decode_body(raw, headers)
        with patch.object(native_proxy, 'LIMIT', 100):
            with self.assertRaises(ProxyGuardError):
                decode_body(gzip.compress(original), {'Content-Encoding': 'gzip'})

    def test_opaque_repeated_items_and_settings_must_be_present_exactly(self):
        a = NativeProxyTests.body()
        b = copy.deepcopy(a)
        b['input'].append({'role': 'user', 'content': 'Proxy-owned CCR continuation'})
        preserve_native_settings(a, b)
        a['input'].append(copy.deepcopy(a['input'][0]))
        with self.assertRaises(ProxyGuardError):
            preserve_native_settings(a, b)
        a = NativeProxyTests.body(); b = copy.deepcopy(a); b.pop('max_output_tokens')
        with self.assertRaises(ProxyGuardError):
            preserve_native_settings(a, b)

    def test_method_guard_refuses_only_dead_process_or_unloaded_scorer(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = FixtureRuntime()
            process = MethodProcess(runtime, root, 'http://127.0.0.1:9000/api/owner')
            save(Path(root) / 'real-scorer.json', {'loaded': True, 'mock_scorer': False})
            process.guard()
            save(Path(root) / 'real-scorer.json', {'loaded': True, 'mock_scorer': False, 'inference_failures': 3})
            process.guard()  # Headroom passes content through on an inference error.
            for state in ({'loaded': False}, {'loaded': True, 'mock_scorer': True}):
                save(Path(root) / 'real-scorer.json', state)
                with self.assertRaises(ProxyGuardError):
                    process.guard()
            process.processes = [type('Dead', (), {'poll': lambda self: 1})()]
            runtime.compression_off = True
            with self.assertRaises(ProxyGuardError):
                process.guard()

    def test_headroom_compression_failure_is_recorded_once_and_not_fatal(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            process = MethodProcess(FixtureRuntime(), root, 'http://127.0.0.1:9000/api/owner')
            save(root / 'real-scorer.json', {'loaded': True, 'mock_scorer': False})
            log = root / 'proxy.log'
            log.write_bytes(b'/v1/responses compression passthrough reason=no_eligible_content\n')
            process.guard()
            with log.open('ab') as handle:
                handle.write(b'[r1] /v1/responses compression failed (bytes=120): TypeError\n'
                             b'Kompress inference failed 3 times consecutively')
            process.guard()
            process.guard()
            recorded = events(root / 'fail-open.jsonl')
            self.assertEqual([e['kind'] for e in recorded], ['headroom_compression_failed'])
            self.assertEqual(recorded[0]['source'], 'proxy.log')
            self.assertIn('TypeError', recorded[0]['line'])
            process.stop()  # The final scan also takes the unterminated last line.
            summary = json.loads((root / 'fail-open-summary.json').read_bytes())
            self.assertEqual(summary['by_kind'], {'headroom_compression_failed': 1,
                                                  'headroom_kompress_disabled': 1})
            self.assertEqual(summary['total'], 2)

    def test_parsec_worker_and_brain_fail_open_lines_are_recorded(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            runtime = FixtureRuntime(); runtime.method = 'parsec'
            process = MethodProcess(runtime, root, 'http://127.0.0.1:9000/api/owner')
            save(root / 'real-scorer.json', {'loaded': True, 'mock_scorer': False})
            (root / 'proxy.log').write_bytes(
                b'WARN parsec_proxy::server: fail_open_total=1 proxy fail-open (\xc2\xa78.3): responses '
                b'curation failed: brain timeout - forwarding original body verbatim\n'
                b'INFO parsec_proxy::openai: forwarding /v1/responses upstream\n')
            (root / 'brain.log').write_bytes(b'WARNING parsec_brain FAIL-OPEN embed failed fail_opens_total=1\n')
            process.guard()
            kinds = sorted(e['kind'] for e in events(root / 'fail-open.jsonl'))
            self.assertEqual(kinds, ['parsec_brain_fail_open', 'parsec_fail_open'])

    def test_caveman_byte_safe_fallbacks_and_raw_retry_are_recorded(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            runtime = FixtureRuntime(); runtime.method = 'caveman-proxy'
            process = MethodProcess(runtime, root, 'http://127.0.0.1:9000/api/owner')
            save(root / 'real-scorer.json', {'loaded': True, 'mock_scorer': False})
            (root / 'proxy.log').write_bytes(
                b'{"level":"INFO","msg":"caveman proxy listening","mode":"compress"}\n'
                b'{"level":"WARN","msg":"compress failed; forwarding the block uncompressed","path":"segment"}\n'
                b'{"level":"WARN","msg":"compress recovery store failed for block; keeping block original"}\n'
                b'{"level":"WARN","msg":"upstream rejected transformed request; retrying with original bytes",'
                b'"status":400}\n')
            process.guard()
            kinds = sorted(e['kind'] for e in events(root / 'fail-open.jsonl'))
            self.assertEqual(kinds, ['caveman_compression_failed', 'caveman_raw_retry',
                                     'caveman_recovery_store_failed'])

    def test_actual_native_gateway_owns_only_mock_provider_reservation_and_receipt(self):
        from efficiency_bench.native_gateway import NativeGateway

        class ProviderFixture:
            status_code = 200
            headers = {'Content-Type': 'text/event-stream', 'x-request-id': 'fixture-only'}

            def __enter__(self):
                return self

            def __exit__(self, *unused):
                pass

            def iter_content(self, *unused):
                yield PAYLOAD[:20]
                yield PAYLOAD[20:]

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            key = root / 'dummy.key'; key.write_text('FIXTURE-NOT-A-REAL-CREDENTIAL')
            ledger = Ledger(root / 'budget.sqlite')
            gateway = NativeGateway('gpt-6.1-sol', ledger, bind='127.0.0.1', port=0, key_file=key)
            adapter = ProxyGatewayAdapter(gateway, FixtureRuntime(), bind='127.0.0.1',
                                          _runtime_factory=FixtureProcess)
            network = SimpleNamespace(request=Mock(return_value=ProviderFixture()))
            try:
                endpoint = adapter.register('campaign/headroom/trial-r1', 10, root / 'trial/provider')
                adapter.ticket_limits(endpoint, 30, 10)
                with patch.dict(sys.modules, {'requests': network}):
                    status, payload, _ = exchange(endpoint + '/v1/responses', json.dumps(NativeProxyTests.body()).encode())
                self.assertEqual((status, payload), (200, PAYLOAD))
                self.assertEqual(network.request.call_count, 1)
                self.assertEqual(network.request.call_args.args[1], 'https://api.openai.com/v1/responses')
                request = json.loads((root / 'trial/provider/call-0001.request.json').read_bytes())
                self.assertEqual(request['request']['input'][-1]['output'], 'short')
                self.assertNotIn('Authorization', request['forwarded_headers_without_credentials'])
                self.assertTrue((root / 'trial/provider/call-0001.receipt.json').is_file())
                self.assertEqual(ledger.snapshot()['calls_by_state']['settled']['count'], 1)
            finally:
                adapter.close()


class ScorerResponseValidityTests(unittest.TestCase):
    def validate(self, response=TRACE_RESPONSE, request=TRACE_REQUEST, path='/v1/score/trace', headers=None):
        raw = request if isinstance(request, bytes) else json.dumps(request).encode()
        output = response if isinstance(response, bytes) else json.dumps(response).encode()
        return validate_scorer_response(path, raw, headers or {}, output, CHECKPOINT)

    def test_valid_quantized_trace_gzip_dev_and_empty_live_set(self):
        raw = gzip.compress(json.dumps(TRACE_REQUEST).encode())
        check = self.validate(request=raw, headers={'Content-Encoding': 'gzip'})
        self.assertEqual((check['expected_scores'], check['observed_scores']), (2, 2))
        dev = dict(contract='brain-api-dev/v0', live_gi=[2, 5])
        self.assertTrue(self.validate(request=dev)['response_valid'])
        self.assertTrue(self.validate(dict(TRACE_RESPONSE, scores_q=[]),
                                      dict(TRACE_REQUEST, nodes=[]))['response_valid'])

    def test_fast_http200_shapes_rejected_when_pinned_client_would_fail_open(self):
        missing = dict(TRACE_RESPONSE); missing.pop('tau_q')
        cases = [b'{"invalid":', b'[]', missing, dict(TRACE_RESPONSE, tau_q=None),
                 dict(TRACE_RESPONSE, tau_q=True), dict(TRACE_RESPONSE, scores_q=[12]),
                 dict(TRACE_RESPONSE, scores_q=[True, 12]), dict(TRACE_RESPONSE, scores_q=[.25, .9]),
                 dict(TRACE_RESPONSE, scores_q=[1 << 63, 2]),
                 dict(TRACE_RESPONSE, checkpoint_id='b' * 64),
                 dict(TRACE_RESPONSE, tau_q_by_kind={'read': 1}),
                 dict(TRACE_RESPONSE, doom_q=False),
                 b'{"scores_q":[NaN,1],"tau_q":1,"checkpoint_id":"' + CHECKPOINT.encode() + b'"}']
        for response in cases:
            with self.subTest(response=response), self.assertRaises((ValueError, ProxyGuardError)):
                self.validate(response)

    def test_request_count_checkpoint_and_contract_are_observed_not_repaired(self):
        for request in (dict(TRACE_REQUEST, nodes=None), dict(TRACE_REQUEST, checkpoint_id='b' * 64),
                        dict(TRACE_REQUEST, contract='brain-api/v3'), b'not JSON'):
            with self.subTest(request=request), self.assertRaises((ValueError, ProxyGuardError)):
                self.validate(request=request)

    def test_exact_pinned_bundle_health_and_auxiliary_valid_shapes(self):
        cases = [('/health', {}, dict(status='ok', fail_opens=0)),
                 ('/v1/bundle', {}, dict(checkpoint_id=CHECKPOINT, accept_gzip=True,
                    contracts=['brain-api/v2'], doom={'served': False}, tau_q=700000)),
                 ('/v1/score/tools', TRACE_REQUEST, dict(checkpoint_id=CHECKPOINT,
                    names=['exec_command'], scores_q=[123], tokens=[8])),
                 ('/v1/score/rules', TRACE_REQUEST, dict(checkpoint_id=CHECKPOINT, rules=[], tau_hint_q=500000)),
                 ('/v1/neighbors', TRACE_REQUEST, dict(checkpoint_id=CHECKPOINT,
                    nbr_cost_median=None, nbr_count=0, neighbors_active=False)),
                 ('/v1/score/gate', TRACE_REQUEST, dict(checkpoint_id=CHECKPOINT,
                    score_q=123, tau_q=500000, fire=False, fail_open=False))]
        for path, request, response in cases:
            with self.subTest(path=path):
                self.assertTrue(self.validate(response, request, path)['response_valid'])

    def test_auxiliary_decode_failure_explicit_fail_open_and_vector_mismatch_refused(self):
        cases = [('/health', dict(status='ok', fail_opens=1)),
                 ('/v1/bundle', dict(checkpoint_id=CHECKPOINT, accept_gzip='true')),
                 ('/v1/score/tools', dict(checkpoint_id=CHECKPOINT, names=['exec'], scores_q=[], tokens=[8])),
                 ('/v1/score/tools', dict(checkpoint_id=CHECKPOINT, names=[], scores_q=[], tokens=[])),
                 ('/v1/score/rules', dict(checkpoint_id=CHECKPOINT, rules=[{'eid': 'x', 'p_q': 2}])),
                 ('/v1/neighbors', dict(checkpoint_id=CHECKPOINT, nbr_cost_median=float('inf'))),
                 ('/v1/score/gate', dict(checkpoint_id=CHECKPOINT,
                    score_q=1, tau_q=1, fire=True, fail_open=True))]
        for path, response in cases:
            with self.subTest(path=path), self.assertRaises((ValueError, ProxyGuardError)):
                self.validate(response, path=path)

    def test_invalid200_is_returned_verbatim_and_recorded_without_latching(self):
        raw = b'{"scores_q":[123],"checkpoint_id":"' + CHECKPOINT.encode() + b'"}'
        received = []
        def brain(handler, body):
            received.append(body); reply(handler, 200, raw)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); server = FixtureServer(brain)
            tap = ScorerTap(server.url, root, checkpoint_id=CHECKPOINT)
            try:
                request = json.dumps(TRACE_REQUEST).encode()
                status, output, _ = exchange(tap.url + '/v1/score/trace', request)
                self.assertEqual((status, output), (200, raw))  # The pinned client decides.
                self.assertEqual((root / 'brain-0001.input.bin').read_bytes(), request)
                self.assertEqual((root / 'brain-0001.response.bin').read_bytes(), raw)
                self.assertEqual((root / 'brain-0001.output.bin').read_bytes(), output)
                failure = json.loads((root / 'brain-0001.validation-error.json').read_bytes())
                self.assertEqual(failure['response_sha256'], hashlib.sha256(raw).hexdigest())
                self.assertEqual((failure['upstream_status'], failure['provider_calls']), (200, 0))
                with tap.condition:
                    self.assertTrue(tap.condition.wait_for(lambda: tap.active == 0, timeout=5))
                timing = json.loads((root / 'brain-0001.timing.json').read_bytes())
                self.assertEqual((timing['status'], timing['upstream_status']), (200, 200))
                self.assertEqual(timing['fail_open'], 'parsec_scorer_invalid_response')
                tap.guard()
                self.assertEqual(exchange(tap.url + '/v1/score/trace', request)[0], 200)
                self.assertEqual(len(received), 2)
                self.assertEqual([e['kind'] for e in events(root / 'fail-open.jsonl')],
                                 ['parsec_scorer_invalid_response'] * 2)
                self.assertFalse(list(root.glob('*.receipt.json')))
            finally:
                tap.stop(); server.close()

    def test_valid200_gzip_request_and_response_are_retained_verbatim(self):
        raw = json.dumps(TRACE_RESPONSE, indent=3).encode()
        server = FixtureServer(lambda handler, body: reply(handler, 200, raw))
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); tap = ScorerTap(server.url, root, checkpoint_id=CHECKPOINT)
            try:
                request = gzip.compress(json.dumps(TRACE_REQUEST, indent=2).encode())
                status, output, _ = exchange(tap.url + '/v1/score/trace', request, {'Content-Encoding': 'gzip'})
                self.assertEqual((status, output), (200, raw))
                self.assertEqual((root / 'brain-0001.input.bin').read_bytes(), request)
                self.assertEqual((root / 'brain-0001.response.bin').read_bytes(), raw)
                self.assertEqual((root / 'brain-0001.output.bin').read_bytes(), raw)
                tap.guard()
            finally:
                tap.stop(); server.close()

    def test_scorer_fail_open_passthrough_is_charged_recorded_and_trial_continues(self):
        for response in (b'not JSON', dict(TRACE_RESPONSE, tau_q=None), dict(TRACE_RESPONSE, scores_q=[1])):
            raw = response if isinstance(response, bytes) else json.dumps(response).encode()
            with self.subTest(response=response), tempfile.TemporaryDirectory() as root:
                root = Path(root)
                server = FixtureServer(lambda handler, body: reply(handler, 200, raw))
                tap = ScorerTap(server.url, root / 'brain', checkpoint_id=CHECKPOINT)
                class ScorerProcess(FixtureProcess):
                    def guard(self):
                        super().guard(); tap.guard()
                    def handle(self, handler, body):
                        if body:
                            exchange(tap.url + '/v1/score/trace', json.dumps(TRACE_REQUEST).encode())
                        # Pinned Freezer's per-step fail-open: it forwards anyway.
                        super().handle(handler, body)
                gateway = FixtureGateway(root)
                adapter = ProxyGatewayAdapter(gateway, FixtureRuntime(), bind='127.0.0.1',
                                              _runtime_factory=ScorerProcess)
                try:
                    endpoint = adapter.register('campaign/parsec/trial-r1', 10, root / 'trial/provider')
                    adapter.ticket_limits(endpoint, 30, 10)
                    for turn in ('first', 'second'):
                        body = NativeProxyTests.body()
                        body['input'].append({'role': 'user', 'content': turn})
                        self.assertEqual(exchange(endpoint + '/v1/responses', json.dumps(body).encode())[0], 200)
                    self.assertEqual(len(gateway.received), 2)
                    self.assertEqual(gateway.ledger.snapshot()['calls_by_state']['settled']['count'], 2)
                    self.assertEqual([e['kind'] for e in events(root / 'brain/fail-open.jsonl')],
                                     ['parsec_scorer_invalid_response'] * 2)
                    adapter.ticket_limits(endpoint, 30, 10)  # The route was never failed.
                finally:
                    adapter.close(); tap.stop(); server.close()


class RuntimeAdmissionTests(unittest.TestCase):
    def test_runtime_requires_same_linux_adapter_assets_dependency_and_fail_closed_proof(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            python = root / 'python'; python.write_bytes(b'fixture interpreter, never executed')
            checker = root / 'checker'; checker.write_bytes(b'fixture checker, never executed')
            (root / 'source-proof.json').write_bytes(b'[]')
            (root / 'model-manifest.json').write_bytes(b'[]')
            freeze = b'fixture-package==1\n'
            sha = lambda data: hashlib.sha256(data).hexdigest()
            proof = dict(schema='proxy-native-admission/v1', method='headroom', version='0.40.0',
                source_commit=native_proxy.SOURCE_PINS['headroom'][1], model='gpt-6.1-sol',
                harness='codex-cli 0.162.0', platform='Linux', actual_paid_provider_requests=0,
                native_proxy_sha256=native_proxy.sha_file(native_proxy.__file__), proxy_entrypoint='headroom-worker',
                verified=True, linux_sandbox_routing_guard=True, compression_off_exact_passthrough=True,
                compression_exercised=True, model_settings_preserved=True, opaque_reasoning_preserved=True,
                native_usage_preserved=True, real_local_scorer=True, no_scorer_fail_open=True,
                mock_usage_excluded_from_benchmark=True, provider_retry_disabled=True,
                proxy_direct_provider_route_disabled=True, checker_sha256=native_proxy.CHECKER_SHA256,
                python_sha256=sha(python.read_bytes()), dependency_freeze_sha256=sha(freeze),
                model_manifest_sha256=sha(b'[]'), source_proof_sha256=sha(b'[]'), headroom_core_sha256='a' * 64)
            admission = root / 'admission.json'; save(admission, proof)

            def runtime():
                return ProxyRuntime('headroom', str(python), sha(python.read_bytes()), sha(freeze), str(checker),
                    str(root), sha(b'[]'), sha(b'[]'), str(admission), sha(admission.read_bytes()), 'a' * 64)

            fake_checker = SimpleNamespace(validate_assets=lambda *unused: ({'pinned': True}, [],))
            with patch.object(native_proxy.platform, 'system', return_value='Linux'), \
                    patch.object(native_proxy, 'load_checker', return_value=fake_checker), \
                    patch.object(native_proxy.subprocess, 'run', return_value=SimpleNamespace(stdout=freeze)):
                self.assertTrue(runtime().validate()[0]['pinned'])
                for key in ('no_scorer_fail_open', 'provider_retry_disabled', 'native_proxy_sha256',
                            'linux_sandbox_routing_guard', 'proxy_direct_provider_route_disabled'):
                    bad = dict(proof); bad[key] = False; save(admission, bad)
                    with self.assertRaises(ProxyGuardError):
                        runtime().validate()
                save(admission, proof)
                with patch.object(native_proxy.subprocess, 'run', return_value=SimpleNamespace(stdout=b'changed\n')):
                    with self.assertRaises(ProxyGuardError):
                        runtime().validate()
            with patch.object(native_proxy.platform, 'system', return_value='Darwin'):
                with self.assertRaises(ProxyGuardError):
                    runtime().validate()


if __name__ == '__main__':
    unittest.main()
