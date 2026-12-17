"""Credential broker and byte-preserving HTTP capture for stock coding CLIs.

This is transport infrastructure, not an agent loop. Each forwarded request is
admitted by the existing ledger. No credentials or cloud tokens enter containers.
There are no upstream retries. Ambiguous responses retain their full exposure.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

from .artifacts import save
from .budget import BudgetExceeded
from .providers import SOL, FLASH, CLAUDE_MODELS, OPENAI_MODELS, OPENAI_OUTPUT_RESERVE, request_upper, usage_cost

# Anthropic Messages (Claude Code arms): approved paths, server-side tools refused
# (paid and not locally executed), and upstream statuses that are rejections before
# any generation. Anthropic bills none of those, so they are released at zero and
# the client's own retry is forwarded instead of being served the retained error.
CLAUDE_PATHS = ('/v1/messages', '/v1/messages/count_tokens')
CLAUDE_SERVER_TOOLS = ('web_search', 'web_fetch', 'code_execution', 'bash_code_execution', 'mcp_toolset')
CLAUDE_UNBILLED_STATUSES = (429, 500, 502, 503, 504, 529)


class UnbilledStream(ValueError):
    """An Anthropic stream that failed before message_start: nothing was generated or billed."""


def claude_stream(payload):
    """(usage, message) from Anthropic SSE or JSON; message_delta usage updates message_start's."""
    events = []
    for line in payload.splitlines():
        if line.startswith(b'data:'):
            value = line[5:].strip()
            if value:
                events.append(json.loads(value))
    if not events:
        events = [json.loads(payload)]
    usage, message, blocks, partial = None, None, {}, {}
    for event in events:
        kind = event.get('type')
        if kind == 'error':
            if message is None:
                raise UnbilledStream('Upstream stream failed before generation started')
            raise ValueError('Upstream stream ended with an error event; raw error retained')
        if kind == 'message_start':
            message = dict(event['message'])
            usage = dict(message.get('usage') or {})
        elif kind == 'message_delta' and usage is not None:
            usage.update({k: v for k, v in (event.get('usage') or {}).items() if v is not None})
            message.update(event.get('delta') or {})
        elif kind == 'message':
            message, usage = event, dict(event.get('usage') or {})
        elif kind == 'content_block_start':
            blocks[event['index']] = dict(event['content_block'])
        elif kind == 'content_block_delta' and event.get('index') in blocks:
            # The saved message keeps the generated blocks: text, thinking and tool calls with inputs.
            block, delta = blocks[event['index']], event.get('delta') or {}
            for field, key in (('text', 'text'), ('thinking', 'thinking'), ('signature', 'signature')):
                if key in delta:
                    block[field] = block.get(field, '') + delta[key]
            if 'partial_json' in delta:
                partial[event['index']] = partial.get(event['index'], '') + delta['partial_json']
    for index, text in partial.items():
        try:
            blocks[index]['input'] = json.loads(text) if text else {}
        except ValueError:
            blocks[index]['input_unparsed'] = text
    if message is not None and blocks:
        message['content'] = [blocks[i] for i in sorted(blocks)]
    if not usage or message is None or not message.get('stop_reason'):
        raise ValueError('No complete native usage in upstream response')
    message['usage'] = usage
    return usage, message


def stream_response(payload, model):
    """Return native usage and the last event; retain the complete SSE separately."""
    if model in CLAUDE_MODELS:
        return claude_stream(payload)
    events = []
    for line in payload.splitlines():
        if line.startswith(b'data:'):
            value = line[5:].strip()
            if value and value != b'[DONE]':
                events.append(json.loads(value))
    if not events:
        value = json.loads(payload)
        events = value if isinstance(value, list) else [value]
    usage = None
    native = events[-1]
    for event in events:
        response = event.get('response', event)
        found = response.get('usage' if model in OPENAI_MODELS else 'usageMetadata')
        if found:
            usage, native = found, response
    if usage is None:
        raise ValueError('No native usage in complete upstream response')
    return usage, native


class NativeGateway:
    def __init__(self, model, ledger, bind='172.30.0.1', port=8765, key_file=None,
                 campaign_runtime_seconds=None):
        self.model, self.ledger = model, ledger
        self.key_file = key_file
        if campaign_runtime_seconds is not None and campaign_runtime_seconds <= 0:
            raise ValueError('Campaign dispatch runtime must be positive')
        self.campaign_deadline = (time.monotonic() + campaign_runtime_seconds
                                  if campaign_runtime_seconds is not None else float('inf'))
        self.routes = {}
        self.lock = threading.Lock()
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass  # Neither bearer values nor task text go to the journal.

            def do_GET(self):
                gateway.handle(self, b'')

            def do_POST(self):
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 32 * 1024 * 1024:
                    gateway.reply(self, 413, b'{"error":{"message":"Request exceeds capture limit"}}')
                    return
                gateway.handle(self, self.rfile.read(size))

        self.server = ThreadingHTTPServer((bind, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = 'http://%s:%s' % self.server.server_address

    def register(self, owner, cap, directory):
        token = uuid.uuid4().hex
        self.routes[token] = {'owner': owner, 'cap': cap, 'directory': Path(directory),
                              'sequence': 0, 'prior_output': 0, 'errors': {}}
        return self.url + '/api/' + token

    def ticket_limits(self, endpoint, seconds, max_requests):
        route = self.routes[endpoint.rsplit('/', 1)[-1]]
        route['deadline'] = time.monotonic() + seconds
        route['ticket_requests'] = 0
        route['max_requests'] = max_requests

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    @staticmethod
    def reply(handler, status, payload, content_type='application/json'):
        handler.send_response(status)
        handler.send_header('Content-Type', content_type)
        handler.send_header('Content-Length', str(len(payload)))
        handler.send_header('Connection', 'close')
        handler.end_headers()
        try:
            handler.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def destination(self, path, body):
        if self.model in CLAUDE_MODELS:
            if path.split('?')[0] not in CLAUDE_PATHS:
                raise ValueError('Unapproved Anthropic endpoint')
            if body.get('model') not in CLAUDE_MODELS:
                raise ValueError('Only the authorised Claude models are admitted')
            if body.get('speed') not in (None, 'standard') or body.get('inference_geo') not in (None, 'global'):
                raise ValueError('Only standard global pricing is admitted')
            if any(str(t.get('type', '')).startswith(CLAUDE_SERVER_TOOLS) for t in body.get('tools') or []):
                raise ValueError('Only locally executed coding tools are admitted')
            return 'https://api.anthropic.com' + path
        if self.model in OPENAI_MODELS:
            if path.split('?')[0] not in ('/v1/responses', '/v1/responses/compact', '/v1/models'):
                raise ValueError('Unapproved OpenAI endpoint')
            if body and body.get('model') != self.model:
                raise ValueError('The exact authorised OpenAI model is required')
            if body.get('service_tier', 'default') not in ('default', 'auto'):
                raise ValueError('Only standard service pricing is admitted')
            return 'https://api.openai.com' + path
        if '/models/' + FLASH + ':' not in path:
            raise ValueError('The exact authorised Flash model is required')
        action = path.split(':')[-1].split('?')[0]
        if action not in ('generateContent', 'streamGenerateContent', 'countTokens'):
            raise ValueError('Unapproved Vertex endpoint')
        suffix = '?alt=sse' if action == 'streamGenerateContent' else ''
        return ('https://aiplatform.googleapis.com/v1/projects/' + os.environ['GOOGLE_CLOUD_PROJECT'] + '/'
                'locations/global/publishers/google/models/' + FLASH + ':' + action + suffix)

    def handle(self, handler, payload):
        parts = handler.path.split('/', 3)
        if len(parts) != 4 or parts[1] != 'api' or parts[2] not in self.routes:
            self.reply(handler, 404, b'{}')
            return
        route, path = self.routes[parts[2]], '/' + parts[3]
        try:
            body = json.loads(payload) if payload else {}
            upstream = self.destination(path, body)
            # Refuse paid native web search/file tools without a verified price.
            if any(t.get('type', '').startswith(('web_search', 'file_search')) or
                   any(k in t for k in ('googleSearch', 'googleSearchRetrieval', 'urlContext'))
                   for t in body.get('tools', [])):
                raise ValueError('Only locally executed coding tools are admitted')
        except (ValueError, TypeError) as exc:
            self.reply(handler, 400, json.dumps({'error': {'message': str(exc)}}).encode())
            return
        digest = hashlib.sha256(payload).hexdigest()
        # A CLI may retry after a failed stream. Serve the retained error without
        # dispatching the same ambiguous charged request again.
        if digest in route['errors']:
            status, error = route['errors'][digest]
            self.reply(handler, status, error)
            return
        paid = handler.command == 'POST' and not path.split('?')[0].endswith((':countTokens', '/count_tokens'))
        claude = self.model in CLAUDE_MODELS
        request_model = body.get('model') if claude else self.model
        with self.lock:
            route['sequence'] += 1
            prefix = route['directory'] / ('call-%04d' % route['sequence'])
        prefix.parent.mkdir(parents=True, exist_ok=True)
        reserved, identifier, counted = None, None, False
        try:
            if paid:
                if time.monotonic() >= self.campaign_deadline:
                    raise BudgetExceeded('Funded campaign cutoff reached; no new generation dispatched')
                if time.monotonic() >= route.get('deadline', float('inf')):
                    raise BudgetExceeded('Ticket time limit reached; no new generation dispatched')
                # Claude Code's background helper calls (Haiku) are charged but do not use up
                # the agent's 150 generation requests per ticket.
                counted = request_model == self.model
                if counted and route.get('ticket_requests', 0) >= route.get('max_requests', 150):
                    raise BudgetExceeded('Ticket reached 150 generation requests; no new dispatch')
                if claude:
                    output_cap, ceiling = body.get('max_tokens'), 128000
                else:
                    openai = self.model in OPENAI_MODELS
                    output_cap = body.get('max_output_tokens') if openai else body.get('generationConfig', {}).get('maxOutputTokens')
                    output_cap = output_cap or (128000 if openai else 65536)
                    ceiling = 128000 if openai else 65536
                if not isinstance(output_cap, int) or not 1 <= output_cap <= ceiling:
                    raise ValueError('Unsupported output ceiling')
                if body.get('previous_response_id'):
                    raise ValueError('Opaque server-side history cannot be admitted without input accounting')
                reserved = request_upper(request_model, body, min(output_cap, OPENAI_OUTPUT_RESERVE.get(request_model, output_cap)),
                                         route['prior_output'])
                identifier = self.ledger.reserve(route['owner'], 'agent', reserved, route['cap'])
                route['ticket_requests'] = route.get('ticket_requests', 0) + counted
        except (BudgetExceeded, ValueError) as exc:
            save(prefix.with_suffix('.admission-error.json'), {'type': type(exc).__name__, 'message': str(exc), 'dispatched': False})
            self.reply(handler, 402, json.dumps({'error': {'message': str(exc)}}).encode())
            return
        headers = {name: value for name, value in handler.headers.items()
                   if name.lower() not in ('authorization', 'proxy-authorization', 'x-goog-api-key', 'x-api-key',
                       'host', 'content-length', 'connection', 'transfer-encoding', 'accept-encoding')}
        headers.setdefault('Content-Type', 'application/json')
        headers['Accept-Encoding'] = 'identity'
        save(prefix.with_suffix('.request.json'), {'request': body, 'upstream_url': upstream,
             'forwarded_headers_without_credentials': dict(headers),
             'reservation': identifier, 'paid': paid, 'started_at': time.time(), 'sha256': digest})
        prefix.with_suffix('.request.bin').write_bytes(payload)
        status, response_bytes, response_type = 502, b'', 'application/json'
        try:
            import requests
            if claude:
                headers['x-api-key'] = Path(self.key_file).read_text().strip()
            elif self.model in OPENAI_MODELS:
                headers['Authorization'] = 'Bearer ' + Path(self.key_file).read_text().strip()
            else:
                import google.auth
                from google.auth.transport.requests import Request
                credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
                credentials.refresh(Request())
                headers['Authorization'] = 'Bearer ' + credentials.token
                headers['X-Goog-User-Project'] = os.environ['GOOGLE_CLOUD_PROJECT']
            # A complete response is spooled before handing it back. Keeping the
            # exact SSE bytes preserves CLI protocol and avoids a broken local
            # connection erasing a successful upstream usage receipt.
            started = time.monotonic()
            with requests.request(handler.command, upstream, data=payload or None, headers=headers,
                                  timeout=(30, 300), stream=True) as response:
                status = response.status_code
                response_type = response.headers.get('Content-Type', 'application/json')
                with prefix.with_suffix('.response.bin').open('wb') as output:
                    for chunk in response.iter_content(65536):
                        output.write(chunk)
                response_bytes = prefix.with_suffix('.response.bin').read_bytes()
                save(prefix.with_suffix('.http.json'), {'status': status, 'content_type': response_type,
                     'request_id': response.headers.get('x-request-id') or response.headers.get('request-id'),
                     'wall_seconds': time.monotonic() - started})
            unbilled = claude and status in CLAUDE_UNBILLED_STATUSES
            if not unbilled and not 200 <= status < 300:
                raise ValueError('Upstream returned HTTP %s; raw error retained' % status)
            if paid and not unbilled:
                try:
                    usage, native = stream_response(response_bytes, request_model)
                except UnbilledStream:
                    unbilled = True
            if unbilled:
                # Rejected before generation: no charge, and the client's retry may go upstream.
                if identifier:
                    self.ledger.settle(identifier, 0.0, {'model': request_model, 'native_usage_available': False,
                                       'accounting': 'unbilled upstream rejection before generation',
                                       'status_code': status})
                    route['ticket_requests'] -= counted  # Not a generation request.
                save(prefix.with_suffix('.rejected.json'), {'status_code': status, 'reservation': identifier,
                     'charged_usd': 0.0, 'replay_allowed': True})
                self.reply(handler, status, response_bytes, response_type)
                return
            if paid:
                save(prefix.with_suffix('.response.json'), {'response': native, 'native_usage': usage})
                receipt = usage_cost(request_model, usage)
                save(prefix.with_suffix('.receipt.json'), receipt)
                self.ledger.settle(identifier, receipt['upper_usd'], dict(receipt, model=request_model, native_usage_available=True))
                route['prior_output'] += receipt['output_tokens']
        except BaseException as exc:
            # Never release uncertain charges or invent native token counters.
            # The socket is closed, the original error is retained, and the full
            # pre-dispatch maximum is charged conservatively. Independent tasks
            # can proceed; the identical failed request is never replayed.
            save(prefix.with_suffix('.error.json'), {'type': type(exc).__name__, 'status_code': status,
                 'reservation': identifier, 'native_usage_available': False, 'response_bytes': len(response_bytes)})
            if identifier:
                with self.ledger.transaction() as db:
                    state = db.execute('SELECT state FROM calls WHERE id=?', (identifier,)).fetchone()[0]
                if state == 'pending':
                    self.ledger.settle(identifier, reserved, {'model': request_model, 'native_usage_available': False,
                         'accounting': 'full reservation; upstream closed; no generation replay',
                         'status_code': status, 'actual_charge_unknown': True})
                    save(prefix.with_suffix('.accounting.json'), {'reservation': identifier,
                         'conservative_upper_usd': reserved, 'native_usage_available': False})
            if 200 <= status < 300 or not response_bytes:
                status, response_bytes = 502, b'{"error":{"message":"Upstream trace failed; full possible charge retained; no replay"}}'
            route['errors'][digest] = (status, response_bytes)
            response_type = 'application/json'
        self.reply(handler, status, response_bytes, response_type)
