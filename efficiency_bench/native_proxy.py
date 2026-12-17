"""Isolated native compression proxies in front of the authoritative ledger.

The model secret stays in NativeGateway. A method process can reach only its
private loopback hop, which forwards into the already registered owner route.
That hop refuses provider replay, changed model settings and dead method
processes BEFORE NativeGateway can reserve/dispatch. A product fail-open (Parsec
scorer timeout/failure, Headroom or Caveman compression failure, Caveman's raw
retry of a rejected rewrite) is the method's own
behaviour: its uncompressed request is charged like any other and the event is
recorded in the trial's proxy/fail-open.jsonl. Original CLI requests, rewritten
gateway requests and every response remain separate artifacts.
"""

from dataclasses import dataclass
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


CHECKER_SHA256 = 'e482b1d33009691f05fc0bc7e94bbf3cc71d50435377d9d975657890c1ca3041'
SOURCE_PINS = {
    'headroom': ('0.40.0', '855390d6110e0bbb199d9b97025baac16c2f5cf3'),
    'parsec': ('0.2.20', '57d14b82aa85dc7988f912bb74064e6d1614dd45'),
}
LIMIT = 32 * 1024 * 1024  # Match existing NativeGateway's capture limit.
ALLOWED_PATHS = frozenset(('/v1/responses', '/v1/responses/compact', '/v1/models'))
MODEL_SETTINGS = ('model', 'reasoning', 'max_output_tokens', 'service_tier', 'text',
                  'prompt_cache_key', 'prompt_cache_retention', 'store', 'include')
# Log lines the pinned products write when they forward content uncompressed.
FAIL_OPEN_MARKERS = {
    ('headroom', 'proxy.log'): ((b'compression failed', 'headroom_compression_failed'),
                                (b'inference failed', 'headroom_kompress_disabled')),
    ('parsec', 'proxy.log'): ((b'fail-open', 'parsec_fail_open'),
                              (b'full roster served', 'parsec_tools_fail_open')),
    ('parsec', 'brain.log'): ((b'fail-open', 'parsec_brain_fail_open'),),
    # Caveman logs JSON lines; its block warning is throttled to one per minute.
    # A raw retry is a second, charged upstream call with the original bytes.
    ('caveman-proxy', 'proxy.log'): ((b'compress failed', 'caveman_compression_failed'),
                                     (b'keeping block original', 'caveman_recovery_store_failed'),
                                     (b'compress splice failed', 'caveman_splice_failed'),
                                     (b'retrying with original bytes', 'caveman_raw_retry'),
                                     (b'forwarding original bytes', 'caveman_transform_failed')),
}


class ProxyGuardError(RuntimeError):
    pass


class FailOpens:
    """One trial's product fail-open events: counted and kept, never fatal."""
    def __init__(self, path):
        self.path, self.lock, self.counts = Path(path), threading.Lock(), {}

    def record(self, kind, **details):
        with self.lock:
            self.counts[kind] = self.counts.get(kind, 0) + 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a') as handle:
                handle.write(json.dumps(dict(details, kind=kind, at=time.time()), sort_keys=True) + '\n')

    def summary(self):
        with self.lock:
            return dict(total=sum(self.counts.values()), by_kind=dict(sorted(self.counts.items())))


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        pending.write_bytes(value if isinstance(value, bytes) else (json.dumps(value, indent=2) + '\n').encode())
        pending.chmod(0o600)
        os.replace(str(pending), str(path))
    finally:
        if pending.exists():
            pending.unlink()


def load_checker(path):
    if sha_file(path) != CHECKER_SHA256:
        raise ProxyGuardError('Unreviewed proxy checker/asset validator')
    spec = importlib.util.spec_from_file_location('efficiency_proxy_checker', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        raise ProxyGuardError('Proxy transport refuses redirects')


def opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def local_json(url, timeout=5):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != 'http' or parsed.hostname != '127.0.0.1' or not parsed.port:
        raise ProxyGuardError('Scorer and method controls must remain loopback-only')
    with opener().open(url, timeout=timeout) as response:
        return json.load(response)


def new_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def decode_body(body, headers, model='gpt-6.1-sol'):
    encoding = next((value.lower().strip() for key, value in headers.items()
                     if key.lower() == 'content-encoding'), '')
    if encoding == 'gzip':
        with gzip.GzipFile(fileobj=io.BytesIO(body)) as handle:
            decoded = handle.read(LIMIT + 1)
    elif encoding in ('', 'identity'):
        decoded = body
    else:
        raise ProxyGuardError('Unadmitted native request encoding: ' + encoding)
    if len(decoded) > LIMIT:
        raise ProxyGuardError('Decoded request exceeds unchanged native capture limit')
    parsed = json.loads(decoded)
    if not isinstance(parsed, dict) or parsed.get('model') != model:
        raise ProxyGuardError('Proxy cannot substitute a model or an invalid Responses body')
    return decoded, parsed


def encrypted_items(value):
    """Opaque native reasoning/compaction stays opaque and present downstream."""
    found = []
    if isinstance(value, dict):
        if 'encrypted_content' in value:
            found.append(json.dumps(value['encrypted_content'], sort_keys=True))
        for child in value.values():
            found.extend(encrypted_items(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(encrypted_items(child))
    return found


def preserve_native_settings(original, compressed):
    for key in MODEL_SETTINGS:
        if (key in original) != (key in compressed) or original.get(key) != compressed.get(key):
            raise ProxyGuardError('Proxy changed frozen native model setting: ' + key)
    remaining = encrypted_items(compressed.get('input', []))
    for item in encrypted_items(original.get('input', [])):
        if item not in remaining:
            raise ProxyGuardError('Proxy dropped/changed opaque native reasoning')
        remaining.remove(item)


def validate_scorer_response(path, raw_request, headers, raw_response, checkpoint_id=None):
    """Observe the pinned Parsec wire; never score, repair or change its output.

    SOURCE_PINS['parsec'] packages/proxy/src/brain.rs defines BundleInfo,
    TraceResponse and the auxiliary response structs. Its score() rejects a
    malformed HTTP200, missing tau or misaligned vector. engine/src/freeze.rs
    then deliberately renders the failed birth step in full WITHOUT raising
    an outer curation error. HTTP status/health alone therefore cannot prove
    that a scorer succeeded. The admitted worker uses brain-api/v2; v1/dev
    shapes are retained here only as explicit pinned wire variants.
    """
    def require(value, message):
        if not value:
            raise ProxyGuardError('Invalid pinned brain response: ' + message)

    def integer(value):
        return type(value) is int and -(1 << 63) <= value < (1 << 63)

    def integers(value):
        return isinstance(value, list) and all(integer(item) for item in value)

    def invalid_constant(unused):
        raise ValueError('Non-finite JSON constant')

    response = json.loads(raw_response, parse_constant=invalid_constant)
    require(isinstance(response, dict), 'JSON object required')
    if path == '/health':
        require(response.get('status') == 'ok' and type(response.get('fail_opens')) is int
                and response['fail_opens'] == 0, 'health reports a failed scorer')
        return dict(path=path, response_valid=True)
    observed = response.get('checkpoint_id')
    require(isinstance(observed, str) and len(observed) == 64
            and all(character in '0123456789abcdef' for character in observed), 'checkpoint_id')
    require(checkpoint_id is None or observed == checkpoint_id, 'pinned checkpoint changed')
    if path == '/v1/bundle':
        for name in ('tau_q', 'read_struct', 'node_struct'):
            require(name not in response or response[name] is None or integer(response[name]), name)
        require('accept_gzip' not in response or type(response['accept_gzip']) is bool, 'accept_gzip')
        require('contracts' not in response or isinstance(response['contracts'], list)
                and all(isinstance(item, str) for item in response['contracts']), 'contracts')
        require('doom' not in response or response['doom'] is None
                or isinstance(response['doom'], dict)
                and ('served' not in response['doom'] or type(response['doom']['served']) is bool), 'doom')
        require('spec_version' not in response or response['spec_version'] is None
                or isinstance(response['spec_version'], str), 'spec_version')
        return dict(path=path, response_valid=True, checkpoint_id=observed)
    encoding = next((value.lower().strip() for key, value in headers.items()
                     if key.lower() == 'content-encoding'), '')
    if encoding == 'gzip':
        with gzip.GzipFile(fileobj=io.BytesIO(raw_request)) as handle:
            decoded = handle.read(LIMIT + 1)
    else:
        require(encoding in ('', 'identity'), 'request encoding')
        decoded = raw_request
    require(len(decoded) <= LIMIT, 'decoded request exceeds capture envelope')
    request = json.loads(decoded, parse_constant=invalid_constant)
    require(isinstance(request, dict), 'request JSON object required')
    contract = request.get('contract')
    require(contract in ('brain-api-dev/v0', 'brain-api/v1', 'brain-api/v2'), 'unadmitted contract')
    if contract != 'brain-api-dev/v0':
        require(request.get('checkpoint_id') == observed, 'request/response checkpoint mismatch')
    if path == '/v1/score/trace':
        live = request.get('live_gi') if contract == 'brain-api-dev/v0' else request.get('nodes')
        require(isinstance(live, list), 'request live set')
        require(integers(response.get('scores_q')), 'scores_q must be signed integer vector')
        require(len(response['scores_q']) == len(live), 'score vector does not match request live set')
        require(integer(response.get('tau_q')), 'missing/invalid tau_q')
        require(response.get('doom_q') is None or integer(response['doom_q']), 'doom_q')
        if response.get('tau_q_by_kind') is not None:
            require(isinstance(response['tau_q_by_kind'], dict)
                    and all(integer(response['tau_q_by_kind'].get(key))
                            for key in ('read', 'other', 'grep', 'reasoning')), 'tau_q_by_kind')
        return dict(path=path, response_valid=True, checkpoint_id=observed,
                    contract=contract, expected_scores=len(live), observed_scores=len(response['scores_q']))
    if path == '/v1/score/tools':
        names = response.get('names')
        require(isinstance(names, list) and bool(names) and all(isinstance(name, str) for name in names), 'names')
        require(integers(response.get('scores_q')) and integers(response.get('tokens')), 'tool vectors')
        require(len(names) == len(response['scores_q']) == len(response['tokens']), 'tool vector alignment')
    elif path == '/v1/score/rules':
        rules = response.get('rules', [])
        require(isinstance(rules, list) and all(isinstance(rule, dict)
                and isinstance(rule.get('eid'), str) and isinstance(rule.get('text', ''), str)
                and integer(rule.get('p_q')) and integer(rule.get('fire_step')) for rule in rules), 'rules')
        require(response.get('tau_hint_q') is None or integer(response['tau_hint_q']), 'tau_hint_q')
    elif path == '/v1/neighbors':
        median = response.get('nbr_cost_median')
        require(median is None or type(median) in (int, float) and math.isfinite(median), 'nbr_cost_median')
        require('nbr_count' not in response or integer(response['nbr_count']), 'nbr_count')
        require('neighbors_active' not in response or type(response['neighbors_active']) is bool, 'neighbors_active')
    elif path == '/v1/score/gate':
        require(integer(response.get('score_q')) and integer(response.get('tau_q')), 'gate scores')
        require(type(response.get('fire')) is bool and response.get('fail_open') is False, 'gate fail-open')
    else:
        require(False, 'unadmitted scoring path')
    return dict(path=path, response_valid=True, checkpoint_id=observed, contract=contract)


class ScorerTap:
    """Capture every local brain call verbatim and record each failed one.

    Parsec's official client gives the brain ten seconds, then fails open for
    that step and serves it uncompressed. That is product behaviour: the tap
    returns the brain's own status and bytes unchanged and records timeouts,
    HTTP errors, responses the pinned client would reject and abandoned calls
    as fail-open events. The tap is loopback-only, has one fixed local
    destination and keeps all scorer bytes. It never makes a generation request.
    """
    PATHS = frozenset(('/health', '/v1/bundle', '/v1/score/trace', '/v1/score/tools',
                       '/v1/score/rules', '/v1/neighbors', '/v1/score/gate'))

    def __init__(self, upstream, directory, timeout=10, checkpoint_id=None, fail_opens=None):
        parsed = urllib.parse.urlparse(upstream)
        if (parsed.scheme != 'http' or parsed.hostname != '127.0.0.1' or not parsed.port
                or parsed.path or parsed.query or parsed.fragment or parsed.username):
            raise ProxyGuardError('Brain tap has exactly one private loopback destination')
        self.upstream, self.directory, self.timeout = upstream, Path(directory), timeout
        self.checkpoint_id = checkpoint_id
        self.fail_opens = fail_opens or FailOpens(self.directory / 'fail-open.jsonl')
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.active, self.sequence, self.closed = 0, 0, False
        tap = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *unused):
                pass

            def do_GET(self):
                tap.handle(self)

            def do_POST(self):
                tap.handle(self)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = 'http://127.0.0.1:%d' % self.server.server_address[1]

    def handle(self, handler):
        with self.lock:
            if self.closed or handler.path not in self.PATHS:
                self._reply(handler, 503, b'{"error":"Local scorer tap refused"}')
                return
            self.active += 1
            self.sequence += 1
            sequence = self.sequence
            stem = self.directory / ('brain-%04d' % sequence)
        started = time.monotonic()
        status, payload, content_type = 503, b'{"error":"Local scorer failed"}', 'application/json'
        failure, kind = None, None
        upstream_status = None
        try:
            size = int(handler.headers.get('Content-Length', '0'))
            if not 0 <= size <= LIMIT or (handler.command == 'POST' and size == 0):
                raise ProxyGuardError('Invalid brain request size')
            body = handler.rfile.read(size)
            save(stem.with_suffix('.input.bin'), body)
            if len(body) != size:
                raise ProxyGuardError('Incomplete brain request bytes')
            headers = {k: v for k, v in handler.headers.items() if k.lower() not in
                       ('host', 'content-length', 'connection', 'accept-encoding', 'transfer-encoding')}
            # This local self-host key is a dummy capability, never a provider credential.
            save(stem.with_suffix('.headers.json'), {k: v for k, v in headers.items()
                 if k.lower() not in ('authorization', 'proxy-authorization')})
            request = urllib.request.Request(self.upstream + handler.path,
                data=body if handler.command == 'POST' else None, headers=headers, method=handler.command)
            try:
                response = opener().open(request, timeout=self.timeout)
            except urllib.error.HTTPError as exc:
                response = exc
            with response:
                status, payload = response.status, response.read()
                upstream_status = status
                content_type = response.headers.get('Content-Type', 'application/json')
            save(stem.with_suffix('.response.bin'), payload)
            if not 200 <= status < 300:
                kind = 'parsec_scorer_http_error'
                raise ProxyGuardError('Brain returned HTTP %d' % status)
            if time.monotonic() - started >= self.timeout:
                raise ProxyGuardError('Brain exceeded the official client timeout')
            try:
                validation = validate_scorer_response(handler.path, body, headers, payload, self.checkpoint_id)
                if handler.path == '/v1/bundle':
                    with self.lock:
                        if self.checkpoint_id is not None and self.checkpoint_id != validation['checkpoint_id']:
                            raise ProxyGuardError('Concurrent brain bundle changed the pinned checkpoint')
                        self.checkpoint_id = validation['checkpoint_id']
            except (ValueError, TypeError, OSError, ProxyGuardError) as exc:
                kind = 'parsec_scorer_invalid_response'
                save(stem.with_suffix('.validation-error.json'), dict(type=type(exc).__name__,
                     reason=str(exc), upstream_status=upstream_status, response_bytes=len(payload),
                     response_sha256=hashlib.sha256(payload).hexdigest(), provider_calls=0))
                raise
            save(stem.with_suffix('.validation.json'), validation)
        except BaseException as exc:
            # The brain's own status and bytes go back unchanged; the pinned
            # client then decides, and fails open, exactly as it would untapped.
            failure = dict(type=type(exc).__name__, reason=str(exc))
            if time.monotonic() - started >= self.timeout:
                kind = 'parsec_scorer_timeout'
            kind = kind or 'parsec_scorer_error'
        finally:
            save(stem.with_suffix('.output.bin'), payload)
            details = dict(source='scorer-tap', path=handler.path, sequence=sequence,
                           upstream_status=upstream_status)
            if kind:  # Recorded before the client can act on the failed step.
                self.fail_opens.record(kind, seconds=time.monotonic() - started, **details, **failure)
            try:
                self._reply(handler, status, payload, content_type)
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                if not kind:
                    failure = dict(type=type(exc).__name__, reason='Brain client abandoned its response')
                    kind = 'parsec_scorer_abandoned'
                    self.fail_opens.record(kind, seconds=time.monotonic() - started, **details, **failure)
            save(stem.with_suffix('.timing.json'), dict(status=status, upstream_status=upstream_status,
                seconds=time.monotonic() - started, failure=failure, fail_open=kind,
                provider_calls=0, local_scorer=True))
            with self.condition:
                self.active -= 1
                self.condition.notify_all()

    @staticmethod
    def _reply(handler, status, payload, content_type='application/json'):
        handler.send_response(status)
        handler.send_header('Content-Type', content_type)
        handler.send_header('Content-Length', str(len(payload)))
        handler.send_header('Connection', 'close'); handler.end_headers()
        handler.wfile.write(payload)

    def guard(self):
        # A failed or still unresolved (client timed out) brain call is a
        # recorded per-step fail-open, not a reason to refuse the generation.
        if self.closed:
            raise ProxyGuardError('Brain tap is stopped; no provider dispatch')

    def stop(self):
        with self.lock:
            self.closed = True
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=5)
        with self.condition:
            self.condition.wait_for(lambda: not self.active, timeout=self.timeout)


@dataclass(frozen=True)
class ProxyRuntime:
    """Reviewed runtime fields in a method manifest, never a task-owned config.

    admission.json schema proxy-native-admission/v1 records an actual Linux
    NativeAgent sandbox on/off routing check with the SAME assets/dependencies.
    The local macOS diagnostic by itself does not satisfy this admission.
    """
    method: str
    python: str
    python_sha256: str
    dependency_freeze_sha256: str
    checker_path: str
    assets_path: str
    model_manifest_sha256: str
    source_proof_sha256: str
    admission_path: str
    admission_sha256: str
    headroom_core_sha256: str = ''
    compression_off: bool = False
    threads: int = 4

    def validate(self):
        if platform.system() != 'Linux':
            raise ProxyGuardError('Native proxy admission is Linux-only')
        if self.method not in SOURCE_PINS or self.threads != 4:
            raise ProxyGuardError('Unreviewed method or scorer thread allocation')
        for name in ('python', 'checker_path', 'assets_path', 'admission_path'):
            if not Path(getattr(self, name)).is_absolute():
                raise ProxyGuardError('Proxy runtime paths must be absolute')
        if sha_file(self.python) != self.python_sha256:
            raise ProxyGuardError('Proxy Python runtime changed')
        assets = Path(self.assets_path)
        if (sha_file(assets / 'model-manifest.json') != self.model_manifest_sha256
                or sha_file(assets / 'source-proof.json') != self.source_proof_sha256
                or sha_file(self.admission_path) != self.admission_sha256):
            raise ProxyGuardError('Proxy assets/admission changed')
        checker = load_checker(self.checker_path)
        source, models = checker.validate_assets(assets, self.method)
        proof = json.loads(Path(self.admission_path).read_bytes())
        expected = {
            'schema': 'proxy-native-admission/v1', 'method': self.method,
            'version': SOURCE_PINS[self.method][0], 'source_commit': SOURCE_PINS[self.method][1],
            'model': 'gpt-6.1-sol', 'harness': 'codex-cli 0.162.0', 'platform': 'Linux',
            'actual_paid_provider_requests': 0, 'verified': True,
            'linux_sandbox_routing_guard': True, 'compression_off_exact_passthrough': True,
            'compression_exercised': True, 'model_settings_preserved': True,
            'opaque_reasoning_preserved': True, 'native_usage_preserved': True,
            'real_local_scorer': True, 'no_scorer_fail_open': True,
            'mock_usage_excluded_from_benchmark': True, 'provider_retry_disabled': True,
            'proxy_direct_provider_route_disabled': True,
            'native_proxy_sha256': sha_file(__file__),
            'proxy_entrypoint': 'headroom-worker' if self.method == 'headroom' else 'proxy-worker',
            'checker_sha256': CHECKER_SHA256, 'python_sha256': self.python_sha256,
            'dependency_freeze_sha256': self.dependency_freeze_sha256,
            'model_manifest_sha256': self.model_manifest_sha256,
            'source_proof_sha256': self.source_proof_sha256,
        }
        if any(proof.get(key) != value for key, value in expected.items()):
            raise ProxyGuardError('Missing/mismatched Linux native proxy admission')
        if self.method == 'headroom' and (len(self.headroom_core_sha256) != 64
                or proof.get('headroom_core_sha256') != self.headroom_core_sha256):
            raise ProxyGuardError('Headroom native core provenance is missing')
        env = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'PIP_DISABLE_PIP_VERSION_CHECK': '1'}
        freeze = subprocess.run([self.python, '-m', 'pip', 'freeze', '--all'], env=env,
                                capture_output=True, check=True, timeout=30).stdout
        if hashlib.sha256(freeze).hexdigest() != self.dependency_freeze_sha256:
            raise ProxyGuardError('Installed proxy dependency lock changed')
        return source, models, proof


class MethodProcess:
    """One private proxy and (Parsec) brain per owner/trial; never shared history."""
    def __init__(self, runtime, directory, upstream):
        self.runtime, self.directory, self.upstream = runtime, Path(directory), upstream
        self.processes, self.logs = [], []
        self.brain_url = None
        self.brain_tap = None
        self.fail_opens = FailOpens(self.directory / 'fail-open.jsonl')
        self.log_offsets, self.observe_lock, self.stopped = {}, threading.Lock(), False

    def start(self):
        source, models, admission = self.runtime.validate()
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        home = self.directory / 'home'; home.mkdir(mode=0o700)
        assets = Path(self.runtime.assets_path)
        env = dict(PATH='/usr/bin:/bin', HOME=str(home), LANG='C.UTF-8', NO_COLOR='1', CI='1',
            DO_NOT_TRACK='1', HF_HOME=str(assets), HF_HUB_CACHE=str(assets / 'hub'),
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
            TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')
        port = new_port()
        config = dict(runtime=self.runtime.__dict__, source=source, models=models,
                      directory=str(self.directory), port=port, upstream=self.upstream)
        save(self.directory / 'worker-settings.json', config)
        save(self.directory / 'admission.json', admission)
        save(self.directory / 'provenance.json', dict(method=self.runtime.method,
            source_commit=SOURCE_PINS[self.runtime.method][1], model_manifest_sha256=self.runtime.model_manifest_sha256,
            dependency_freeze_sha256=self.runtime.dependency_freeze_sha256,
            checker_sha256=CHECKER_SHA256, compression_off=self.runtime.compression_off,
            history_isolation='fresh private host HOME per trial; never mounted into task',
            provider_credentials='none; authoritative NativeGateway owns the real secret',
            compression_pricing='local CPU scorer; included in campaign infrastructure accounting',
            threads_per_scorer=4, semantic_response_cache=False, provider_retry=False,
            ccr_policy='official defaults; hidden continuations use same owner ledger gate',
            worker_module_sha256=sha_file(__file__)))
        try:
            if self.runtime.method == 'headroom':
                env.update(HEADROOM_OFFLINE='1', HEADROOM_KOMPRESS_BACKEND='onnx_cpu', HEADROOM_HF_PIN='1',
                           HEADROOM_KOMPRESS_ONNX_INTRA_THREADS='4', HEADROOM_KOMPRESS_ONNX_INTER_THREADS='1')
                argv = [self.runtime.python, str(Path(__file__).resolve()), 'headroom-worker',
                        str(self.directory / 'worker-settings.json')]
                proc = self._launch(argv, env, 'proxy.log')
                self.url = 'http://127.0.0.1:%d' % port
                self._wait(self.url + '/health', proc)
            else:
                env['PYTHONPATH'] = str(Path(source['root']) / 'packages/brain/src')
                curator = next(r for r in models if r['name'] == 'curator')
                bge = next(r for r in models if r['name'] == 'bge')
                env.update(PARSEC_CKPT=curator['path'], PARSEC_EMBED_BACKEND='local',
                    PARSEC_EMBED_MODEL_DIR=str(Path(bge['path']).parent), PARSEC_EMBED_DEVICE='cpu',
                    PARSEC_TORCH_THREADS='4', PARSEC_PLATFORM_URL='', PARSEC_INSTALL_REPORT='0',
                    PARSEC_BRAIN_KEY='controller-local-scorer', PARSEC_BRAIN_CONTRACT='v2',
                    PARSEC_UPSTREAM=self.upstream, PARSEC_OPENAI_UPSTREAM=self.upstream,
                    PARSEC_CHATGPT_UPSTREAM=self.upstream, PARSEC_PROXY_PORT=str(port))
                if self.runtime.compression_off:
                    env['PARSEC_FREEZE'] = 'off'
                    env['PARSEC_BRAIN_URL'] = ''
                else:
                    brain_port = new_port()
                    self.brain_url = 'http://127.0.0.1:%d' % brain_port
                    argv = [self.runtime.python, self.runtime.checker_path, 'worker', '--method', 'parsec',
                            '--case', str(self.directory), '--port', str(brain_port), '--upstream', self.upstream]
                    brain = self._launch(argv, env, 'brain.log')
                    self._wait(self.brain_url + '/health', brain)
                    scorer = json.loads((self.directory / 'real-scorer.json').read_bytes())
                    self.brain_tap = ScorerTap(self.brain_url, self.directory / 'scorer',
                                               checkpoint_id=scorer['checkpoint_id'],
                                               fail_opens=self.fail_opens)
                    env['PARSEC_BRAIN_URL'] = self.brain_tap.url
                    env['PARSEC_BRAIN_TIMEOUT_MS'] = '10000'  # The pinned official default.
                # The official `proxy` supervisor silently fails open and
                # respawns a dead child. Own the same official worker directly
                # so a failed process never resumes a trial with fresh state.
                proc = self._launch([str(assets / 'parsec'), 'proxy-worker'], env, 'proxy.log')
                self.url = 'http://127.0.0.1:%d/openai' % port
                self._wait('http://127.0.0.1:%d/health' % port, proc)
            self.guard()
        except BaseException:
            self.stop()
            raise

    def _launch(self, argv, env, log_name):
        log = (self.directory / log_name).open('wb'); self.logs.append(log)
        proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.processes.append(proc)
        return proc

    def _wait(self, url, process):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise ProxyGuardError('Method/scorer process exited before ready')
            try:
                return local_json(url)
            except Exception:
                time.sleep(0.1)
        raise ProxyGuardError('Method/scorer exceeded its startup deadline')

    def guard(self):
        """Refuse dispatch only for a dead process or an unloaded scorer.

        Product fail-opens (Headroom compression failures, Parsec request or
        per-step scorer fail-opens) forward uncompressed content by design.
        They are recorded in fail-open.jsonl and the trial continues.
        """
        if any(p.poll() is not None for p in self.processes):
            raise ProxyGuardError('Method/scorer process died; no passthrough fallback')
        if self.runtime.compression_off:
            return
        proof = json.loads((self.directory / 'real-scorer.json').read_bytes())
        if not proof.get('loaded') or proof.get('mock_scorer'):
            raise ProxyGuardError('Real local scorer is unavailable')
        if self.brain_tap:
            self.brain_tap.guard()
        self.observe_fail_opens()

    def observe_fail_opens(self, final=False):
        """Record each new fail-open log line once; partial lines wait unless final."""
        with self.observe_lock:
            for (method, name), markers in FAIL_OPEN_MARKERS.items():
                path = self.directory / name
                if method != self.runtime.method or not path.exists():
                    continue
                start = self.log_offsets.get(name, 0)
                with path.open('rb') as handle:
                    handle.seek(start)
                    data = handle.read()
                end = len(data) if final else data.rfind(b'\n') + 1
                self.log_offsets[name] = start + end
                offset = start
                for line in data[:end].splitlines(keepends=True):
                    lowered = line.lower()
                    kind = next((label for marker, label in markers if marker in lowered), None)
                    if kind:
                        self.fail_opens.record(kind, source=name, offset=offset,
                                               line=line.decode('utf-8', 'replace').strip()[:2000])
                    offset += len(line)

    def stop(self):
        # Caller must drain ledger-owned generation requests FIRST.
        if self.stopped:
            return
        self.stopped = True
        health = None
        if self.brain_url and self.processes and self.processes[0].poll() is None:
            try:
                health = local_json(self.brain_url + '/health', timeout=2)
            except Exception as exc:
                health = dict(error=type(exc).__name__)
        for process in reversed(self.processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=5)
        for log in self.logs:
            log.close()
        if self.brain_tap:
            self.brain_tap.stop()
        self.observe_fail_opens(final=True)
        scorer = self.directory / 'real-scorer.json'
        save(self.directory / 'fail-open-summary.json', dict(self.fail_opens.summary(),
             method=self.runtime.method, brain_health=health,
             scorer=json.loads(scorer.read_bytes()) if scorer.exists() else None,
             policy='product fail-open: forwarded uncompressed, charged, counted; trial continues'))


def headroom_worker(settings_path):
    settings = json.loads(Path(settings_path).read_bytes())
    runtime = ProxyRuntime(**settings['runtime'])
    load_checker(runtime.checker_path)
    import headroom
    import headroom._core
    if sha_file(headroom._core.__file__) != runtime.headroom_core_sha256:
        raise ProxyGuardError('Installed Headroom native core changed')
    package = Path(headroom.__file__).parent
    for row in settings['source']['files']:
        p = Path(row['path'])
        if p.parts[0] == 'headroom' and p.suffix == '.py':
            if sha_file(package / Path(*p.parts[1:])) != row['sha256']:
                raise ProxyGuardError('Installed Headroom Python source changed')
    serve_headroom(settings['directory'], settings['port'], settings['upstream'], runtime.compression_off)


def serve_headroom(directory, port, upstream, compression_off):
    """Official Headroom app, mode=cache, CCR defaults, real ONNX Kompress on CPU."""
    from headroom.transforms import kompress_compressor as k
    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import create_app
    import uvicorn
    if not k.warm_kompress_model(device='cpu', allow_download=False):
        raise ProxyGuardError('Real Kompress warmup failed')
    model, tokenizer, backend = k._kompress_cache[k.HF_MODEL_ID]
    if backend != 'onnx' or model._session.get_providers() != ['CPUExecutionProvider']:
        raise ProxyGuardError('Wrong Kompress backend')
    state = dict(loaded=True, mock_scorer=False, backend=backend, inference_calls=0, inference_failures=0)
    path = Path(directory) / 'real-scorer.json'
    lock = threading.Lock()
    original = model.get_scores

    def observe(*args, **kwargs):
        # Headroom passes content through on an inference error; count it.
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            with lock:
                state.update(inference_failures=state['inference_failures'] + 1,
                             last_failure_type=type(exc).__name__)
                save(path, state)
            raise
        with lock:
            state['inference_calls'] += 1
            save(path, state)
        return result

    model.get_scores = observe
    save(path, state)
    config = ProxyConfig(host='127.0.0.1', port=port, mode='cache', offline=True,
        openai_api_url=upstream, anthropic_api_url=upstream,
        gemini_api_url=upstream, optimize=not compression_off,
        cache_enabled=False, rate_limit_enabled=False, model_router=None,
        retry_enabled=False, retry_max_attempts=1, periodic_toin_stats_enabled=False)
    uvicorn.run(create_app(config), host='127.0.0.1', port=port, log_level='info')


class ProxyGatewayAdapter:
    """NativeAgent-compatible register/ticket_limits/close around NativeGateway.

    The supplied gateway remains the sole ledger/credential authority. Defaults
    bind the capture front on the same isolated Docker bridge; no process/model
    starts until register(). close() refuses to kill a pending charged call.
    """
    def __init__(self, gateway, runtime, bind='172.30.0.1', port=0, close_gateway=True,
                 _runtime_factory=MethodProcess):
        if bind not in ('172.30.0.1', '127.0.0.1') or gateway.model not in ('gpt-6.1-sol', 'gpt-6-astra'):
            raise ProxyGuardError('Exact OpenAI gateway and isolated bridge/loopback bind required')
        self.gateway, self.runtime, self.runtime_factory = gateway, runtime, _runtime_factory
        self.close_gateway = close_gateway
        self.routes, self.lock = {}, threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.closing, self.closed = False, False
        runtime.validate()  # Admission failure does not even open the bridge port.
        self.hop = self._server('127.0.0.1', 0, 'gateway')
        try:
            self.front = self._server(bind, port, 'native')
        except BaseException:
            self.hop.shutdown(); self.hop.server_close(); self.hop.worker_thread.join(timeout=5)
            raise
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
        thread.start(); server.worker_thread = thread
        return server

    def register(self, owner, cap, directory):
        with self.lock:
            if self.closing or any(r['owner'] == owner for r in self.routes.values()):
                raise ProxyGuardError('Closed adapter or duplicate owner registration')
            token = uuid.uuid4().hex
            provider_directory = Path(directory)
            method_directory = provider_directory.parent / 'proxy'
            if method_directory.exists():
                raise ProxyGuardError('Preserve previous proxy attempt; no blind process replay')
            method_directory.mkdir(parents=True, mode=0o700)
            endpoint = self.gateway.register(owner, cap, provider_directory)
            parsed_gateway = urllib.parse.urlparse(endpoint)
            parsed_base = urllib.parse.urlparse(self.gateway.url)
            if (parsed_gateway.scheme != 'http' or parsed_gateway.netloc != parsed_base.netloc
                    or parsed_gateway.hostname not in ('172.30.0.1', '127.0.0.1')
                    or parsed_gateway.username or parsed_gateway.password or parsed_gateway.query
                    or parsed_gateway.fragment or not parsed_gateway.path.startswith('/api/')):
                raise ProxyGuardError('Registered owner gateway must be a fixed private local route')
            self.gateway.ticket_limits(endpoint, 0, 0)  # No dispatch during scorer startup.
            route = dict(owner=owner, gateway=endpoint, directory=method_directory, active=1,
                         sequence=0, seen={}, failed=False, starting=True, original=None)
            process = self.runtime_factory(self.runtime, method_directory, self.hop_url + '/api/' + token)
            route['process'] = process
            self.routes[token] = route
        started = time.monotonic()
        try:
            process.start()
            with self.lock:
                if self.closing:
                    raise ProxyGuardError('Adapter closed during scorer startup; no dispatch')
                route['starting'] = False
            save(method_directory / 'started.json', dict(owner=owner, startup_seconds=time.monotonic() - started,
                 method=self.runtime.method, no_provider_request_during_startup=True,
                 compression_off=self.runtime.compression_off))
            return self.url + '/api/' + token
        except BaseException as exc:
            route['failed'] = True
            process.stop()
            save(method_directory / 'startup-error.json', dict(type=type(exc).__name__,
                 reason=str(exc)[:2000], dispatched=False))
            raise
        finally:
            with self.condition:
                route['active'] -= 1
                self.condition.notify_all()

    def ticket_limits(self, endpoint, seconds, max_requests, wait=420):
        token = endpoint.rsplit('/', 1)[-1]
        with self.condition:
            route = self.routes[token]
            # A timed-out ticket can leave its last generation in flight. Let it
            # finish (the hop itself times out at 360s) instead of resetting under it.
            self.condition.wait_for(lambda: not (route['starting'] or route['active']), timeout=wait)
            if self.closing or route['failed']:
                raise ProxyGuardError('Method route is stopped/failed')
            if route['starting'] or route['active']:
                raise ProxyGuardError('Cannot reset native ticket limits during a live proxy request')
            route['process'].guard()
            self.gateway.ticket_limits(route['gateway'], seconds, max_requests)

    def _reply(self, handler, status, payload, content_type='application/json'):
        try:
            handler.send_response(status)
            handler.send_header('Content-Type', content_type)
            handler.send_header('Content-Length', str(len(payload)))
            handler.send_header('Connection', 'close'); handler.end_headers()
            handler.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle(self, handler, side):
        pieces = handler.path.split('/', 3)
        token = pieces[2] if len(pieces) == 4 and pieces[1] == 'api' else None
        path = '/' + pieces[3] if token else ''
        with self.lock:
            route = self.routes.get(token)
            if not route or path.split('?')[0] not in ALLOWED_PATHS:
                self._reply(handler, 404, b'{"error":"Unknown isolated route"}'); return
            if self.closing or route['failed'] or route['starting']:
                self._reply(handler, 503, b'{"error":"Method route unavailable; no dispatch"}'); return
            route['active'] += 1
            route['sequence'] += 1
            stem = route['directory'] / ('%s-%04d' % (side, route['sequence']))
        started = time.monotonic()
        owns_original = False
        status, content_type, payload = 502, 'application/json', b'{"error":"Proxy capture failure"}'
        try:
            size = int(handler.headers.get('Content-Length', '0'))
            if not 0 <= size <= LIMIT or (handler.command == 'POST' and size == 0):
                raise ProxyGuardError('Request exceeds unchanged native capture limit')
            body = handler.rfile.read(size) if size else b''
            if len(body) != size:
                raise ProxyGuardError('Incomplete native request bytes; no dispatch')
            save(stem.with_suffix('.input.bin'), body)
            headers = {k: v for k, v in handler.headers.items() if k.lower() not in
                       ('authorization', 'proxy-authorization', 'host', 'content-length', 'connection',
                       'accept-encoding', 'transfer-encoding', 'x-goog-api-key', 'x-api-key', 'api-key', 'cookie')}
            save(stem.with_suffix('.headers.json'), headers)
            if body:
                decoded, parsed = decode_body(body, headers, self.gateway.model)
                save(stem.with_suffix('.input.json'), parsed)
            else:
                decoded, parsed = body, {}
            route['process'].guard()
            if side == 'gateway':
                digest = hashlib.sha256((handler.command + path).encode() + b'\0' + decoded).hexdigest()
                with self.lock:
                    if body:
                        if route['original'] is None:
                            raise ProxyGuardError('Proxy generation has no active captured native request')
                        preserve_native_settings(route['original'], parsed)
                    if body and digest in route['seen']:
                        raise ProxyGuardError('Identical proxy provider request is never redispatched')
                    if body:
                        route['seen'][digest] = str(stem)
                body = decoded
                headers = {k: v for k, v in headers.items() if k.lower() != 'content-encoding'}
                target = route['gateway'] + path
            else:
                if body:
                    with self.lock:
                        if route['original'] is not None:
                            raise ProxyGuardError('Concurrent native generation for one trial is unadmitted')
                        route['original'] = parsed
                    owns_original = True
                bypass = getattr(route['process'], 'bypass_paths', {}).get(path.split('?')[0])
                if bypass:
                    # A route the method itself cannot serve goes unchanged through
                    # the same guarded hop; it is charged and counted, never dropped.
                    route['process'].fail_opens.record(bypass, source='native-front', path=path,
                                                       request=stem.name)
                    target = self.hop_url + '/api/' + token + path
                else:
                    target = route['process'].url + path
            # Hop target is a previously registered gateway, never derived from
            # client headers/body/URL. Native ingress targets a loopback process.
            request = urllib.request.Request(target, data=body if handler.command == 'POST' else None,
                                             headers=headers, method=handler.command)
            call_started = time.monotonic()
            try:
                response = opener().open(request, timeout=360)
            except urllib.error.HTTPError as exc:
                response = exc  # Preserve exact provider/gateway errors, not a fresh replay.
            with response:
                status = response.status
                content_type = response.headers.get('Content-Type', 'application/json')
                save(stem.with_suffix('.response-headers.json'), {
                    k: v for k, v in response.headers.items() if k.lower() not in
                    ('authorization', 'proxy-authorization', 'set-cookie')})
                payload = response.read()
            save(stem.with_suffix('.response.bin'), payload)
            save(stem.with_suffix('.timing.json'), dict(owner=route['owner'], side=side, status=status,
                 request_bytes=size, response_bytes=len(payload), request_monotonic=started,
                 forwarding_seconds=time.monotonic() - call_started,
                 total_seconds=time.monotonic() - started, compression_cost_basis='local CPU/infrastructure',
                 provider_reservations='authoritative NativeGateway after compression'))
        except BaseException as exc:
            with self.lock:
                route['failed'] = True
            # Future generations refused; already reserved calls remain owned
            # and reconciled by NativeGateway, never released here.
            self.gateway.ticket_limits(route['gateway'], 0, 0)
            save(stem.with_suffix('.guard-error.json'), dict(type=type(exc).__name__, reason=str(exc),
                 future_dispatch_disabled=True, owner=route['owner'],
                 accounting_authority='NativeGateway retains any already dispatched call'))
            status, content_type, payload = 503, 'application/json', b'{"error":"Method guard failed; no proxy replay"}'
        finally:
            save(stem.with_suffix('.output.bin'), payload)
            self._reply(handler, status, payload, content_type)
            with self.condition:
                if owns_original:
                    route['original'] = None
                route['active'] -= 1
                self.condition.notify_all()

    def _pending(self):
        owners = {r['owner'] for r in self.routes.values()}
        with self.gateway.ledger.transaction() as db:
            rows = db.execute("SELECT owner,state FROM calls WHERE state IN ('pending','unknown','overrun')").fetchall()
        return [row for row in rows if row[0] in owners]

    def close(self, timeout=30):
        with self.condition:
            if self.closed:
                return
            self.closing = True
            for route in self.routes.values():
                self.gateway.ticket_limits(route['gateway'], 0, 0)
            deadline = time.monotonic() + timeout
            while any(r['active'] for r in self.routes.values()) or self._pending():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProxyGuardError('Live/unknown charged calls retained; proxy processes were NOT killed')
                self.condition.wait(min(remaining, 0.2))
        for route in self.routes.values():
            route['process'].stop()
            save(route['directory'] / 'closed.json', dict(owner=route['owner'], drained=True,
                 pending_or_unknown_calls=0, provider_requests_not_replayed=True))
        for server in (self.front, self.hop):
            server.shutdown(); server.server_close(); server.worker_thread.join(timeout=5)
        if self.close_gateway:
            self.gateway.close()
        self.closed = True


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('headroom-worker', 'headroom-serve'):
        raise SystemExit('Internal Headroom worker only')
    if sys.argv[1] == 'headroom-worker':
        headroom_worker(sys.argv[2])
    else:
        # Arm runtime: provenance is recorded by proxy_arm.ArmRuntime, not re-pinned here.
        worker = json.loads(Path(sys.argv[2]).read_bytes())
        serve_headroom(worker['directory'], worker['port'], worker['upstream'], worker['compression_off'])
