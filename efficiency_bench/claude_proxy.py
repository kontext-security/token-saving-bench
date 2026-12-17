"""API-proxy arms (Headroom, Parsec) for Claude Code, in front of the Anthropic broker.

The Codex adapter (native_proxy.ProxyGatewayAdapter) admits one live generation
per trial. Claude Code sends overlapping requests (subagents, helper calls,
token counting), so this adapter admits several: each request the proxy sends
upstream must come while at least one native request is live, use a model
Claude Code may use, keep that request's generation settings, and keep the
signed thinking of its latest assistant turn (the API requires it). Files and
timings use the Codex adapter's names, so compare.proxy_events reads both.

One adapter and one method process per trial (proxy_arm.ArmProcess). The broker
stays the only ledger and credential authority; retries of identical requests
are the broker's decision (it serves a retained error for an ambiguous failure
and forwards a retry after an unbilled rejection).
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import uuid

from .native_gateway import CLAUDE_PATHS
from .native_proxy import LIMIT, ProxyGuardError, opener, save
from .providers import CLAUDE_MODELS


# Generation and pricing settings. `stream` is transport (as in the Codex guard): Headroom's CCR
# path sends a buffered request upstream and rebuilds the stream for the client.
SETTINGS = ('model', 'max_tokens', 'thinking', 'output_config', 'temperature', 'top_p', 'top_k',
            'tool_choice', 'speed', 'inference_geo', 'service_tier')
DROP_HEADERS = ('authorization', 'proxy-authorization', 'host', 'content-length', 'connection',
                'accept-encoding', 'transfer-encoding', 'cookie')


def latest_thinking(body):
    """Signed thinking blocks of the newest assistant turn, serialized for comparison."""
    for message in reversed(body.get('messages') or []):
        if message.get('role') == 'assistant' and isinstance(message.get('content'), list):
            return [json.dumps(b, sort_keys=True) for b in message['content']
                    if isinstance(b, dict) and b.get('type') in ('thinking', 'redacted_thinking')]
    return []


def check_upstream(originals, compressed):
    """The proxy's upstream body against the live native bodies; raises on a changed setting."""
    if compressed.get('model') not in CLAUDE_MODELS:
        raise ProxyGuardError('Proxy request names a model Claude Code does not use')
    candidates = [o for o in originals if o.get('model') == compressed.get('model')]
    if not candidates:
        raise ProxyGuardError('Proxy request has no live native request for its model')
    for original in candidates:
        if all((key in original) == (key in compressed) and original.get(key) == compressed.get(key)
               for key in SETTINGS):
            kept = json.dumps(compressed.get('messages'), sort_keys=True)
            if all(block in kept for block in latest_thinking(original)):
                return original
    raise ProxyGuardError('Proxy changed a frozen generation setting or the latest signed thinking')


class ClaudeProxyAdapter:
    """register/ticket_limits/close like NativeGateway, for one trial's proxy process."""

    def __init__(self, gateway, runtime, process_class, bind='172.30.0.1', port=0):
        if gateway.model not in CLAUDE_MODELS or bind not in ('172.30.0.1', '127.0.0.1'):
            raise ProxyGuardError('Claude broker and an isolated bridge/loopback bind required')
        self.gateway, self.runtime, self.process_class = gateway, runtime, process_class
        self.routes, self.lock = {}, threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.closing = self.closed = False
        runtime.validate()
        self.hop = self._server('127.0.0.1', 0, 'gateway')
        self.front = self._server(bind, port, 'native')
        self.url = 'http://%s:%s' % self.front.server_address
        self.hop_url = 'http://127.0.0.1:%s' % self.hop.server_address[1]

    def _server(self, bind, port, side):
        adapter = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *unused):
                pass

            def do_GET(self):
                adapter._handle(self, side)

            def do_POST(self):
                adapter._handle(self, side)

        server = ThreadingHTTPServer((bind, port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        server.worker_thread = thread
        return server

    def register(self, owner, cap, directory):
        with self.lock:
            if self.closing or self.routes:
                raise ProxyGuardError('One trial per adapter; no reuse after close')
            method_directory = Path(directory).parent / 'proxy'
            if method_directory.exists() and any(method_directory.glob('native-*')):
                raise ProxyGuardError('Preserve previous proxy attempt; no blind process replay')
            method_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            endpoint = self.gateway.register(owner, cap, directory)
            self.gateway.ticket_limits(endpoint, 0, 0)  # No dispatch during proxy startup.
            token = uuid.uuid4().hex
            process = self.process_class(self.runtime, method_directory, self.hop_url + '/api/' + token)
            route = dict(owner=owner, gateway=endpoint, directory=method_directory, process=process,
                         originals={}, active=0, sequence=0, failed=False)
            self.routes[token] = route
        started = time.monotonic()
        try:
            process.start()
        except BaseException as exc:
            route['failed'] = True
            process.stop()
            save(method_directory / 'startup-error.json', dict(type=type(exc).__name__, reason=str(exc)[:2000]))
            raise
        base = process.url[:-len('/openai')] if process.url.endswith('/openai') else process.url
        route['base'] = base.rstrip('/')
        save(method_directory / 'started.json', dict(owner=owner, startup_seconds=time.monotonic() - started,
             method=self.runtime.method, harness='claude-code', proxy_base=route['base']))
        return self.url + '/api/' + token

    def ticket_limits(self, endpoint, seconds, max_requests, wait=420):
        route = self.routes[endpoint.rsplit('/', 1)[-1]]
        with self.condition:
            self.condition.wait_for(lambda: not route['active'], timeout=wait)
            if self.closing or route['failed'] or route['active']:
                raise ProxyGuardError('Method route is stopped, failed or still busy')
        route['process'].guard()
        self.gateway.ticket_limits(route['gateway'], seconds, max_requests)

    def _reply(self, handler, status, payload, content_type='application/json'):
        try:
            handler.send_response(status)
            handler.send_header('Content-Type', content_type)
            handler.send_header('Content-Length', str(len(payload)))
            handler.send_header('Connection', 'close')
            handler.end_headers()
            handler.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle(self, handler, side):
        pieces = handler.path.split('/', 3)
        token = pieces[2] if len(pieces) == 4 and pieces[1] == 'api' else None
        path = '/' + pieces[3] if token else ''
        with self.lock:
            route = self.routes.get(token)
            if not route or path.split('?')[0] not in CLAUDE_PATHS + ('/v1/models',):
                return self._reply(handler, 404, b'{"error":"Unknown isolated route"}')
            if self.closing or route['failed'] or 'base' not in route:
                return self._reply(handler, 503, b'{"error":"Method route unavailable; no dispatch"}')
            route['active'] += 1
            route['sequence'] += 1
            stem = route['directory'] / ('%s-%04d' % (side, route['sequence']))
        started = time.monotonic()
        status, content_type, payload = 502, 'application/json', b'{"error":"Proxy capture failure"}'
        try:
            size = int(handler.headers.get('Content-Length', '0') or 0)
            if not 0 <= size <= LIMIT:
                raise ProxyGuardError('Request exceeds the capture limit')
            body = handler.rfile.read(size) if size else b''
            save(stem.with_suffix('.input.bin'), body)
            headers = {k: v for k, v in handler.headers.items() if k.lower() not in DROP_HEADERS}
            save(stem.with_suffix('.headers.json'), {k: v for k, v in headers.items() if k.lower() != 'x-api-key'})
            parsed = json.loads(body) if body else {}
            route['process'].guard()
            if side == 'native':
                if body:
                    if parsed.get('model') not in CLAUDE_MODELS:
                        raise ProxyGuardError('Native request names an unadmitted model')
                    with self.lock:
                        route['originals'][stem.name] = parsed
                target = route['base'] + path
            else:
                if body and path.split('?')[0].endswith('/count_tokens'):
                    # Token counting is free and carries no generation settings (Parsec's
                    # counterfactual probe); only the model is checked.
                    if parsed.get('model') not in CLAUDE_MODELS:
                        raise ProxyGuardError('Token count names a model Claude Code does not use')
                elif body:
                    with self.lock:
                        matched = check_upstream(list(route['originals'].values()), parsed)
                    save(stem.with_suffix('.settings-check.json'), dict(matched_model=matched.get('model'),
                         preserved=list(SETTINGS), latest_thinking_kept=True))
                headers = {k: v for k, v in headers.items() if k.lower() != 'x-api-key'}
                target = route['gateway'] + path
            request = urllib.request.Request(target, data=body if handler.command == 'POST' else None,
                                             headers=headers, method=handler.command)
            call_started = time.monotonic()
            try:
                response = opener().open(request, timeout=1800)
            except urllib.error.HTTPError as exc:
                response = exc
            with response:
                status = response.status
                content_type = response.headers.get('Content-Type', 'application/json')
                payload = response.read()
            save(stem.with_suffix('.response.bin'), payload)
            save(stem.with_suffix('.timing.json'), dict(owner=route['owner'], side=side, status=status, path=path,
                 request_bytes=size, response_bytes=len(payload), forwarding_seconds=time.monotonic() - call_started,
                 total_seconds=time.monotonic() - started))
        except BaseException as exc:
            with self.lock:
                route['failed'] = True
            self.gateway.ticket_limits(route['gateway'], 0, 0)
            save(stem.with_suffix('.guard-error.json'), dict(type=type(exc).__name__, reason=str(exc)[:2000],
                 future_dispatch_disabled=True, owner=route['owner']))
            status, content_type, payload = 503, 'application/json', b'{"error":"Method guard failed; no proxy replay"}'
        finally:
            save(stem.with_suffix('.output.bin'), payload)
            self._reply(handler, status, payload, content_type)
            with self.condition:
                route['originals'].pop(stem.name, None)
                route['active'] -= 1
                self.condition.notify_all()

    def close(self, timeout=420):
        with self.condition:
            if self.closed:
                return
            self.closing = True
            for route in self.routes.values():
                self.gateway.ticket_limits(route['gateway'], 0, 0)
            self.condition.wait_for(lambda: not any(r['active'] for r in self.routes.values()), timeout=timeout)
            if any(r['active'] for r in self.routes.values()):
                raise ProxyGuardError('Live proxy requests remain; processes were NOT stopped')
        for route in self.routes.values():
            route['process'].stop()
            save(route['directory'] / 'closed.json', dict(owner=route['owner'], drained=True))
        for server in (self.front, self.hop):
            server.shutdown()
            server.server_close()
            server.worker_thread.join(timeout=5)
        self.closed = True
