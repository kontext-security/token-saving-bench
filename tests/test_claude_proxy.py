"""Claude Code proxy arms: the adapter's forwarding, records and guards; no network or real proxy."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from efficiency_bench.claude_proxy import ClaudeProxyAdapter, check_upstream
from efficiency_bench.native_proxy import ProxyGuardError
from efficiency_bench.providers import HAIKU, OPUS
from test_native_proxy import FixtureServer, exchange, reply

THINKING = {'type': 'thinking', 'thinking': 'plan', 'signature': 'sig-1'}


def body(model=OPUS, **extra):
    return dict({'model': model, 'max_tokens': 128000, 'stream': True, 'thinking': {'type': 'adaptive'},
                 'output_config': {'effort': 'medium'},
                 'messages': [{'role': 'user', 'content': 'task'},
                              {'role': 'assistant', 'content': [THINKING, {'type': 'tool_use', 'id': 't1', 'name': 'Bash',
                                                                          'input': {'command': 'ls'}}]},
                              {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't1',
                                                            'content': 'x' * 5000}]}]}, **extra)


class Runtime:
    method = 'headroom'

    def validate(self):
        return {}


class Gateway:
    """Stands in for NativeGateway: one route served by a loopback fixture."""
    model = OPUS

    def __init__(self):
        self.received, self.limits = [], []
        self.server = FixtureServer(self.handle)
        self.url = self.server.url

    def handle(self, handler, raw):
        self.received.append(json.loads(raw) if raw else None)
        reply(handler, 200, b'data: {"type":"message_stop"}\n\n', 'text/event-stream')

    def register(self, owner, cap, directory):
        return self.url + '/api/route'

    def ticket_limits(self, endpoint, seconds, max_requests):
        self.limits.append((seconds, max_requests))


class Proxy:
    """A method process that shortens tool results, or (bad=True) also changes max_tokens."""
    instances = []

    def __init__(self, runtime, directory, upstream, bad=False, hold=None):
        self.upstream, self.bad, self.hold, self.stopped = upstream, bad, hold, False
        self.server = FixtureServer(self.handle)
        self.url = self.server.url
        Proxy.instances.append(self)

    def handle(self, handler, raw):
        if self.hold:
            self.hold.wait(5)
        value = json.loads(raw)
        value['messages'][-1]['content'][0]['content'] = 'short'
        if self.bad:
            value['max_tokens'] = 1000
        request = urllib.request.Request(self.upstream + handler.path, data=json.dumps(value).encode(),
                                         headers={'content-type': 'application/json'}, method='POST')
        status, data, _ = exchange(request.full_url, request.data, dict(request.header_items()))
        reply(handler, status, data, 'text/event-stream')

    def start(self):
        pass

    def guard(self):
        pass

    def stop(self):
        if not self.stopped:
            self.server.close()
            self.stopped = True


class AdapterTests(unittest.TestCase):
    def adapter(self, root, **options):
        gateway = Gateway()
        self.addCleanup(gateway.server.close)
        factory = lambda runtime, directory, upstream: Proxy(runtime, directory, upstream, **options)
        adapter = ClaudeProxyAdapter(gateway, Runtime(), factory, bind='127.0.0.1')
        endpoint = adapter.register('owner', 20, root / 'trial/provider')
        adapter.ticket_limits(endpoint, 600, 150)
        return adapter, gateway, endpoint

    def test_forwards_compressed_requests_and_records_both_sides(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapter, gateway, endpoint = self.adapter(root)
            status, data, _ = exchange(endpoint + '/v1/messages?beta=true', json.dumps(body()).encode(),
                                       {'content-type': 'application/json', 'x-api-key': 'placeholder'})
            self.assertEqual((status, data), (200, b'data: {"type":"message_stop"}\n\n'))
            (sent,) = gateway.received
            self.assertEqual(sent['messages'][-1]['content'][0]['content'], 'short')
            proxy = root / 'trial/proxy'
            self.assertEqual(len(list(proxy.glob('native-*.input.bin'))), 1)
            self.assertEqual(len(list(proxy.glob('gateway-*.input.bin'))), 1)
            self.assertTrue(list(proxy.glob('gateway-*.settings-check.json')))
            self.assertNotIn(b'placeholder', b''.join(p.read_bytes() for p in proxy.glob('*.headers.json')))
            adapter.close()
            self.assertTrue(Proxy.instances[-1].stopped)

    def test_changed_generation_setting_fails_the_route(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapter, gateway, endpoint = self.adapter(root, bad=True)
            status, _, _ = exchange(endpoint + '/v1/messages', json.dumps(body()).encode(),
                                    {'content-type': 'application/json'})
            self.assertEqual(status, 503)
            self.assertEqual(gateway.received, [])
            self.assertEqual(gateway.limits[-1], (0, 0))
            self.assertTrue(list((root / 'trial/proxy').glob('gateway-*.guard-error.json')))
            status, _, _ = exchange(endpoint + '/v1/messages', json.dumps(body()).encode(),
                                    {'content-type': 'application/json'})
            self.assertEqual(status, 503)
            adapter.close()

    def test_concurrent_native_requests_are_admitted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hold = threading.Event()
            adapter, gateway, endpoint = self.adapter(root, hold=hold)
            results = []
            threads = [threading.Thread(target=lambda m=m: results.append(exchange(
                endpoint + '/v1/messages', json.dumps(body(m)).encode(), {'content-type': 'application/json'})[0]))
                for m in (OPUS, HAIKU)]
            for thread in threads:
                thread.start()
            hold.set()
            for thread in threads:
                thread.join(10)
            self.assertEqual(sorted(results), [200, 200])
            self.assertEqual(sorted(r['model'] for r in gateway.received), sorted([OPUS, HAIKU]))
            adapter.close()

    def test_free_token_counts_need_only_an_admitted_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapter, gateway, endpoint = self.adapter(root)
            hop = adapter.hop_url + '/api/' + next(iter(adapter.routes))
            status, _, _ = exchange(hop + '/v1/messages/count_tokens',
                                    json.dumps({'model': OPUS, 'messages': [{'role': 'user', 'content': 'x'}]}).encode(),
                                    {'content-type': 'application/json'})
            self.assertEqual(status, 200)
            status, _, _ = exchange(hop + '/v1/messages/count_tokens', json.dumps({'model': 'other'}).encode(),
                                    {'content-type': 'application/json'})
            self.assertEqual(status, 503)
            adapter.close()

    def test_upstream_checks(self):
        original = body()
        self.assertIs(check_upstream([original], body()), original)
        with self.assertRaises(ProxyGuardError):
            check_upstream([], body())  # A hidden request with no live native request.
        with self.assertRaises(ProxyGuardError):
            check_upstream([original], body(HAIKU))
        dropped = body()
        dropped['messages'][1]['content'] = dropped['messages'][1]['content'][1:]
        with self.assertRaises(ProxyGuardError):
            check_upstream([original], dropped)
        with self.assertRaises(ProxyGuardError):
            check_upstream([original], dict(body(), output_config={'effort': 'low'}))
        self.assertIs(check_upstream([original], dict(body(), stream=False)), original)  # Headroom CCR buffering.


if __name__ == '__main__':
    unittest.main()
