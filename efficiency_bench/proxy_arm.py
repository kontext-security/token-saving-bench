"""API-proxy treatment arms for Headroom, Parsec and Caveman.

A VM-local runtime JSON names the Linux builds of the methods. Every named file
is hashed into the arm's start record and may not change while the arm runs; a
passing check-proxy-compression.py on/off smoke made with the same Python
environment (Caveman: the same binaries) is required. Each trial gets a fresh
ProxyGatewayAdapter and proxy (plus Parsec's brain, or caveman-mcp) in front of
the shared NativeGateway; the finalizer drains that owner's ledger rows before
the processes stop. caveman-proxy-mcp is the only arm that changes the agent:
one MCP server with one tool in the trial's Codex config.
"""

import functools
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import uuid

from . import native_proxy
from .native_agent import CAVEMAN_COMMIT, CAVEMAN_VERSION
from .native_proxy import (MethodProcess, ProxyGatewayAdapter, ProxyGuardError, ScorerTap,
                           SOURCE_PINS, new_port, save, sha_file)
from .native_proxy_agent import NativeProxyAgent
from .providers import OPENAI_MODELS


RUNTIME_SCHEMA = 'proxy-arm-runtime/v1'
CHECKER = Path(__file__).resolve().parents[1] / 'scripts/check-proxy-compression.py'
HEADROOM_REQUIREMENT = 'headroom-ai==0.40.0'
PARSEC_LINUX_SHA256 = '83cb9bc58ed25c3813d92b67fe2c2bfc1524c42d09588a8b2002f703bdfd3072'
CAVEMAN_METHODS = ('caveman-proxy', 'caveman-proxy-mcp')
PINS = dict(SOURCE_PINS, **{m: (CAVEMAN_VERSION, CAVEMAN_COMMIT) for m in CAVEMAN_METHODS})
FIELDS = {
    'headroom': {'python': 'executable', 'hf_home': 'directory', 'smoke_report': 'file'},
    'parsec': {'binary': 'executable', 'brain_python': 'executable', 'brain_source': 'directory',
               'checkpoint': 'file', 'embedding_dir': 'directory', 'smoke_report': 'file'},
    'caveman-proxy': {'binary': 'executable', 'smoke_report': 'file'},
    'caveman-proxy-mcp': {'binary': 'executable', 'mcp_binary': 'executable', 'smoke_report': 'file'},
}
BASE_ENV = dict(PATH='/usr/bin:/bin', LANG='C.UTF-8', NO_COLOR='1', CI='1', DO_NOT_TRACK='1',
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
HEADROOM_ENV = dict(HEADROOM_OFFLINE='1', HEADROOM_KOMPRESS_BACKEND='onnx_cpu', HEADROOM_HF_PIN='1',
                    HEADROOM_KOMPRESS_ONNX_INTRA_THREADS='4', HEADROOM_KOMPRESS_ONNX_INTER_THREADS='1')
# PARSEC_BRAIN_KEY is a dummy local capability: without one the worker
# silently passes everything through. The 10s timeout is the official default.
PARSEC_ENV = dict(PARSEC_EMBED_BACKEND='local', PARSEC_EMBED_DEVICE='cpu', PARSEC_TORCH_THREADS='4',
                  PARSEC_PLATFORM_URL='', PARSEC_INSTALL_REPORT='0', PARSEC_BRAIN_CONTRACT='v2',
                  PARSEC_BRAIN_KEY='controller-local-scorer', PARSEC_BRAIN_TIMEOUT_MS='10000')
# `caveman wrap codex` proxy defaults (compress, TOON best-of) on its api-key
# Codex mount. caveman-proxy never claims recovery: its agent has no
# caveman_retrieve tool, Caveman then forwards Codex's streams unchanged, and the
# smoke gate refuses it. caveman-proxy-mcp is the whole product: the same proxy
# with CAVEMAN_RECOVERY=mcp plus caveman-mcp's retrieve tool in the agent.
CAVEMAN_ENV = dict(CAVEMAN_MODE='compress', CAVE_ENGINE_TOON='best-of', CAVE_UPSTREAM_PROXY='off',
                   CAVE_SSRF_ALLOWLIST='127.0.0.1', GOMAXPROCS='4')
CAVEMAN_RECOVERY = {'caveman-proxy': '', 'caveman-proxy-mcp': 'mcp'}
CAVEMAN_ROUTE = '/w/codex'
# Caveman's OpenAI routes are an exact list without Codex's remote compaction
# (it would 404); the adapter forwards that route unchanged and counts it.
CAVEMAN_BYPASS = {'/v1/responses/compact': 'caveman_compact_bypassed'}
MCP_TOOLS = ('caveman_retrieve',)
MCP_TRANSPORT = 'streamable HTTP (JSON replies, no SSE) relay to caveman-mcp stdio on the host'
RESERVED_ENV = frozenset().union(BASE_ENV, HEADROOM_ENV, PARSEC_ENV, CAVEMAN_ENV, {
    'HOME', 'HF_HOME', 'HF_HUB_CACHE', 'PYTHONPATH', 'PARSEC_CKPT', 'PARSEC_EMBED_MODEL_DIR',
    'PARSEC_UPSTREAM', 'PARSEC_OPENAI_UPSTREAM', 'PARSEC_CHATGPT_UPSTREAM', 'PARSEC_PROXY_PORT',
    'PARSEC_BRAIN_URL'})


def proxy_method(definition):
    """The configured api-proxy arm as the trial method manifest."""
    identifier = definition.get('id')
    if identifier not in FIELDS or definition.get('type') != 'api-proxy':
        raise ProxyGuardError('Supported proxies are headroom, parsec and caveman. Unsupported proxy: %s'
                              % identifier)
    if (definition.get('version'), definition.get('commit')) != PINS[identifier]:
        raise ProxyGuardError('Configured proxy version/commit differs from the pinned product')
    return dict(id=identifier, type='api-proxy', version=definition['version'], commit=definition['commit'])


def pip_freeze(python):
    env = dict(PATH='/usr/bin:/bin', LANG='C.UTF-8', PIP_DISABLE_PIP_VERSION_CHECK='1')
    return subprocess.run([python, '-m', 'pip', 'freeze', '--all'], env=env,
                          capture_output=True, check=True, timeout=120).stdout


def caveman_identity(binary, mcp_binary=None):
    """The binaries' hashes and stamped versions; the smoke records the same bytes."""
    lines = []
    for name, path in (('caveman-proxy', binary), ('caveman-mcp', mcp_binary)):
        if path:
            out = subprocess.run([str(path), 'version', '--json'], env=dict(PATH='/usr/bin:/bin', LANG='C.UTF-8'),
                                 capture_output=True, check=True, timeout=30).stdout
            lines.append('%s sha256=%s version=%s\n' % (name, sha_file(path), json.loads(out)['version']))
    return ''.join(lines).encode()


def caveman_config(cave, port, upstream, method, off=False):
    """A private CAVEMAN_HOME whose OpenAI provider's only upstream is `upstream`; the launch env."""
    cave = Path(cave)
    cave.mkdir(mode=0o700)
    listen = '127.0.0.1:%d' % port
    # JSON is YAML. Caveman's SSRF guard admits loopback only through CAVE_SSRF_ALLOWLIST.
    save(cave / 'caveman.yaml', dict(listen=listen, upstream_proxy='off',
                                     providers=dict(openai=dict(base_url=upstream))))
    return dict(CAVEMAN_ENV, CAVEMAN_MODE='record' if off else 'compress', CAVEMAN_RECOVERY=CAVEMAN_RECOVERY[method],
                CAVEMAN_HOME=str(cave), CAVEMAN_CONFIG=str(cave / 'caveman.yaml'),
                CAVEMAN_CCR_DB=str(cave / 'ccr.db'), CAVEMAN_LISTEN=listen)


def mcp_env(env):
    """caveman-mcp opens the proxy's own store as the same user; nothing else is passed."""
    return {k: env[k] for k in ('PATH', 'LANG', 'HOME', 'CAVEMAN_HOME', 'CAVEMAN_CCR_DB')}


def mcp_block(url):
    """The whole agent change: Caveman's MCP server in the trial's Codex config."""
    return '\n[mcp_servers.caveman]\nurl = "%s"\n' % url


class CavemanMcp:
    """caveman-mcp (stdio only) on the host behind a one-tool streamable-HTTP relay.

    The recovery store never leaves the host: caveman-mcp opens the proxy's own
    0600 ccr.db as the same user, so neither the task image's uid nor its mounts
    matter. Codex reaches only POST <url>. tools/list is cut to MCP_TOOLS and any
    other tools/call is refused before the server sees it; every exchange is kept.
    """

    def __init__(self, binary, env, directory, bind, timeout=60):
        self.directory, self.timeout, self.failed = Path(directory), timeout, False
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.binary_sha256, self.server, self.sequence = sha_file(binary), None, 0
        self.lines, self.lock = queue.Queue(), threading.Lock()
        self.log = (self.directory / 'mcp.log').open('wb')
        self.proc = subprocess.Popen([str(binary)], env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.log)
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self.tools = self.exchange(dict(jsonrpc='2.0', id='efficiency-ready', method='tools/list'))['result']['tools']
            if [t.get('name') for t in self.tools] != list(MCP_TOOLS):
                raise ProxyGuardError('caveman-mcp does not serve ' + ', '.join(MCP_TOOLS))
            self.tools_sha256 = hashlib.sha256(json.dumps(self.tools, sort_keys=True).encode()).hexdigest()
            relay = self

            class Handler(BaseHTTPRequestHandler):
                protocol_version = 'HTTP/1.1'

                def log_message(self, *unused):
                    pass

                def do_POST(self):
                    relay.post(self)

                def do_GET(self):  # No server-initiated stream.
                    relay.reply(self, 405, b'')

                def do_DELETE(self):
                    relay.reply(self, 405, b'')

            self.server = ThreadingHTTPServer((bind, 0), Handler)
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            self.path = '/mcp/' + uuid.uuid4().hex
            self.url = 'http://%s:%d%s' % (bind, self.server.server_address[1], self.path)
        except BaseException:
            self.close()
            raise

    def _read(self):
        for line in iter(self.proc.stdout.readline, b''):
            self.lines.put(line)
        self.lines.put(None)

    def exchange(self, message):
        """Forward one JSON-RPC message; a request waits for its one reply line."""
        with self.lock:
            if self.failed:
                raise ProxyGuardError('caveman-mcp relay already failed')
            self.sequence += 1
            started, reply, served = time.monotonic(), None, None
            try:
                if message.get('method') == 'tools/call' and (message.get('params') or {}).get('name') not in MCP_TOOLS:
                    reply = dict(jsonrpc='2.0', id=message.get('id'),
                                 error=dict(code=-32602, message='Tool not admitted in this arm'))
                else:
                    self.proc.stdin.write(json.dumps(message, separators=(',', ':')).encode() + b'\n')
                    self.proc.stdin.flush()
                    if message.get('id') is not None:
                        line = self.lines.get(timeout=self.timeout)
                        if line is None:
                            raise ProxyGuardError('caveman-mcp exited')
                        reply = json.loads(line)
                        if message.get('method') == 'tools/list' and isinstance(reply.get('result'), dict):
                            served = [t.get('name') for t in reply['result'].get('tools', [])]
                            reply['result']['tools'] = [t for t in reply['result'].get('tools', [])
                                                        if t.get('name') in MCP_TOOLS]
            except BaseException:
                self.failed = True  # A late line would answer the wrong request.
                raise
            finally:
                save(self.directory / ('exchange-%04d.json' % self.sequence), dict(request=message, reply=reply,
                     served_tools=served, seconds=time.monotonic() - started, failed=self.failed))
            return reply

    def post(self, handler):
        if handler.path != self.path:
            return self.reply(handler, 404, b'')
        try:
            size = int(handler.headers.get('Content-Length', '0'))
            message = json.loads(handler.rfile.read(size)) if 0 < size <= native_proxy.LIMIT else None
            if not isinstance(message, dict):
                return self.reply(handler, 400, b'')
            # A client notification or response is accepted; only requests are answered.
            reply = self.exchange(message) if isinstance(message.get('method'), str) else None
        except Exception:
            return self.reply(handler, 502, b'')
        self.reply(handler, 202, b'') if reply is None else self.reply(handler, 200, json.dumps(reply).encode())

    @staticmethod
    def reply(handler, status, payload):
        try:
            handler.send_response(status)
            handler.send_header('Content-Type', 'application/json')
            handler.send_header('Content-Length', str(len(payload)))
            handler.send_header('Connection', 'close'); handler.end_headers()
            handler.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def close(self):
        if self.server is not None:
            self.server.shutdown(); self.server.server_close(); self.server = None
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.wait(timeout=5)
        for stream in (self.proc.stdin, self.proc.stdout, self.log):
            try:
                stream.close()
            except OSError:  # A dead server's stdin pipe may refuse its final flush.
                pass


def install_mcp(agent, mcp):
    """Add Caveman's MCP server to the trial's Codex config, mounted readonly like other methods."""
    config = agent.home / '.codex/config.toml'
    block = mcp_block(mcp.url)
    config.write_text(config.read_text() + block)
    agent.method_files[config] = sha_file(config)
    agent.method_mounts.append((config, '/efficiency-home/.codex/config.toml', True))
    save(agent.directory / 'method-manifest.json', dict(id='caveman-proxy-mcp', integration='codex-mcp',
         codex_config_addition=block, codex_config_sha256=agent.method_files[config],
         transport=MCP_TRANSPORT, url=mcp.url, tools=mcp.tools, tools_sha256=mcp.tools_sha256,
         mcp_binary_sha256=mcp.binary_sha256, exchanges=str(mcp.directory),
         recovery_store='host-only ccr.db shared by caveman-proxy and caveman-mcp; never mounted',
         other_agent_changes='none: same prompt, skills, hooks and launch as baseline'))


def check_smoke(path, method, freeze):
    """Require a passing on/off smoke run made with this exact Python environment or binary."""
    path = Path(path)
    summary = json.loads(path.read_bytes())
    reports = summary.get('reports') if isinstance(summary, dict) else None
    if (not isinstance(reports, list) or not all(isinstance(r, dict) for r in reports)
            or summary.get('verified') is not True or summary.get('actual_paid_provider_requests') != 0
            or sorted(r.get('compression_off') is True for r in reports) != [False, True]
            or any(r.get('method') != method or r.get('verified') is not True for r in reports)
            or not any(r.get('compression_exercised') is True for r in reports if not r['compression_off'])):
        raise ProxyGuardError('Smoke report is not a passing %s on/off check-proxy-compression run' % method)
    recorded = path.parent / (method + '-on') / 'dependencies.freeze.txt'
    if not recorded.is_file() or recorded.read_bytes() != freeze:
        raise ProxyGuardError('Smoke report was made with a different %s %s' % (
            method, 'binary' if method in CAVEMAN_METHODS else 'Python environment'))
    return dict(report=str(path), sha256=sha_file(path), verified=True, freeze_matches=True)


class ArmRuntime:
    """One method's Linux build, read from the VM's runtime JSON."""
    compression_off = False
    def __init__(self, path, method):
        if method not in FIELDS:
            raise ProxyGuardError('No proxy runtime for %s. Choose headroom, parsec or caveman.' % method)
        self.path, self.method = Path(path).resolve(), method
        raw = self.path.read_bytes()
        document = json.loads(raw)
        if not isinstance(document, dict) or document.get('schema') != RUNTIME_SCHEMA:
            raise ProxyGuardError('Proxy runtime JSON must declare schema ' + RUNTIME_SCHEMA)
        section = document.get(method)
        if not isinstance(section, dict):
            raise ProxyGuardError('Proxy runtime JSON has no %s section' % method)
        unknown = sorted(set(section) - set(FIELDS[method]) - {'env'})
        if unknown:
            raise ProxyGuardError('Unknown proxy runtime fields: ' + ', '.join(unknown))
        self.paths = {}
        for role in FIELDS[method]:
            value = section.get(role)
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ProxyGuardError('Proxy runtime %s.%s must be an absolute path' % (method, role))
            self.paths[role] = value
        env = section.get('env', {})
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                for k, v in env.items()):
            raise ProxyGuardError('Proxy runtime env must map strings to strings')
        blocked = sorted(k for k in env if k in RESERVED_ENV or k.upper().startswith('CAVE')
                         or k.upper().endswith(('_URL', '_UPSTREAM', 'PROXY', '_API_KEY')))
        if blocked:
            raise ProxyGuardError('Proxy runtime env may not set controlled or routing keys: '
                                  + ', '.join(blocked))
        self.env = dict(env)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.lock, self.description, self.stamps = threading.Lock(), None, None

    def members(self):
        found = []
        for role, kind in FIELDS[self.method].items():
            path = Path(self.paths[role])
            if kind == 'directory':
                root = path / 'hub' if role == 'hf_home' else path
                files = sorted(p for p in root.rglob('*') if p.is_file()
                               and '__pycache__' not in p.relative_to(root).parts) if root.is_dir() else []
                if not files:
                    raise ProxyGuardError('Proxy runtime %s is missing or empty: %s' % (role, root))
                found += [(role, p) for p in files]
            elif not path.is_file() or kind == 'executable' and not os.access(path, os.X_OK):
                raise ProxyGuardError('Proxy runtime %s is missing or not %s: %s'
                                      % (role, 'executable' if kind == 'executable' else 'a file', path))
            else:
                found.append((role, path))
        return found

    @staticmethod
    def stamp(path):
        try:
            status = Path(path).stat()
        except OSError:
            return None
        return status.st_size, status.st_mtime_ns

    def validate(self):
        """Hash every named file once; afterwards refuse a changed or missing method file.

        Interpreters are recorded but not watched: a venv python links to the
        system python3.12, which an OS patch may replace while the arm runs.
        """
        with self.lock:
            if self.description is None:
                members = self.members()
                stamps = {str(p): self.stamp(p) for role, p in members
                          if role not in ('python', 'brain_python')}
                self.description = self.describe(members)
                self.stamps = stamps
            changed = sorted(p for p, stamp in self.stamps.items() if self.stamp(p) != stamp)
            if changed:
                raise ProxyGuardError('Proxy runtime files changed after the arm started: ' + ', '.join(changed))
            return self.description

    def describe(self, members):
        files = [dict(role=role, path=str(p), resolved=str(p.resolve()), bytes=p.stat().st_size,
                      sha256=sha_file(p)) for role, p in members]
        if self.method == 'parsec':
            if not (Path(self.paths['brain_source']) / 'src/parsec_brain').is_dir():
                raise ProxyGuardError('Parsec brain_source must be the pinned packages/brain directory')
            binary = next(f for f in files if f['role'] == 'binary')
            if binary['sha256'] != PARSEC_LINUX_SHA256:
                raise ProxyGuardError('Parsec binary is not the v0.2.20 parsec-linux-x64 release')
        if self.method in CAVEMAN_METHODS:
            freeze = caveman_identity(self.paths['binary'], self.paths.get('mcp_binary'))
        else:
            freeze = pip_freeze(self.paths['python' if self.method == 'headroom' else 'brain_python'])
        if self.method == 'headroom' and HEADROOM_REQUIREMENT not in freeze.decode().splitlines():
            raise ProxyGuardError('Headroom environment must contain ' + HEADROOM_REQUIREMENT)
        version, commit = PINS[self.method]
        description = dict(schema=RUNTIME_SCHEMA, method=self.method, version=version, commit=commit,
                           runtime_json=str(self.path), runtime_json_sha256=self.sha256,
                           paths=self.paths, env=self.env, files=files,
                           freeze=freeze.decode().splitlines(),
                           freeze_sha256=hashlib.sha256(freeze).hexdigest(),
                           smoke=check_smoke(self.paths['smoke_report'], self.method, freeze))
        if self.method == 'parsec':
            description['brain_worker'] = dict(path=str(CHECKER), sha256=sha_file(CHECKER))
        if self.method in CAVEMAN_METHODS:
            mcp = self.method == 'caveman-proxy-mcp'
            description['caveman'] = dict(env=dict(CAVEMAN_ENV, CAVEMAN_RECOVERY=CAVEMAN_RECOVERY[self.method]),
                route=CAVEMAN_ROUTE + '/v1', bypass=CAVEMAN_BYPASS,
                recovery=MCP_TRANSPORT if mcp else 'none; agent has no caveman_retrieve MCP tool',
                agent_change=mcp_block('<per-trial relay url>') if mcp else None,
                mcp_tools=list(MCP_TOOLS) if mcp else [])
        return description


class ArmProcess(MethodProcess):
    """One Headroom, Parsec worker plus brain, or Caveman proxy (plus caveman-mcp) per trial."""

    def __init__(self, runtime, directory, upstream, mcp_bind='127.0.0.1'):
        super().__init__(runtime, directory, upstream)
        self.mcp_bind, self.mcp, self.bypass_paths = mcp_bind, None, {}

    def start(self):
        runtime, paths = self.runtime, self.runtime.paths
        description = runtime.validate()
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        home = self.directory / 'home'
        home.mkdir(mode=0o700)
        port = new_port()
        env = dict(BASE_ENV, HOME=str(home), **runtime.env)
        settings = self.directory / 'worker-settings.json'
        worker = dict(directory=str(self.directory), port=port, upstream=self.upstream,
                      compression_off=runtime.compression_off)
        provenance = dict(method=runtime.method,
             version=description['version'], commit=description['commit'],
             runtime_json=description['runtime_json'],
             runtime_json_sha256=description['runtime_json_sha256'],
             freeze_sha256=description['freeze_sha256'], smoke_sha256=description['smoke']['sha256'],
             history_isolation='fresh private HOME and process per trial; never mounted into the task',
             provider_credentials='none; NativeGateway owns the real secret',
             fail_open_policy='recorded in fail-open.jsonl; the uncompressed request is charged',
             threads_per_scorer=4, semantic_response_cache=False, provider_retry=False,
             ccr_policy='official defaults; hidden continuations use the same owner ledger gate')
        save(settings, worker)
        save(self.directory / 'provenance.json', provenance)
        try:
            if runtime.method == 'headroom':
                hf = Path(paths['hf_home'])
                env.update(HEADROOM_ENV, HF_HOME=str(hf), HF_HUB_CACHE=str(hf / 'hub'))
                # -P keeps efficiency_bench/ module names off the worker's import path.
                argv = [paths['python'], '-P', str(Path(native_proxy.__file__).resolve()),
                        'headroom-serve', str(settings)]
                proc = self._launch(argv, env, 'proxy.log')
                self.url = 'http://127.0.0.1:%d' % port
                self._wait(self.url + '/health', proc)
            elif runtime.method in CAVEMAN_METHODS:
                # The OpenAI provider's only upstream is this trial's hop.
                env.update(caveman_config(home / '.caveman', port, self.upstream, runtime.method))
                proc = self._launch([paths['binary'], 'serve'], env, 'proxy.log')
                self._wait('http://127.0.0.1:%d/health/live' % port, proc)
                # Without its CCR store Caveman serves the whole trial as record pass-through.
                if b'forcing record pass-through' in (self.directory / 'proxy.log').read_bytes():
                    raise ProxyGuardError('Caveman started in record pass-through; CCR store unavailable')
                if runtime.method == 'caveman-proxy-mcp':
                    self.mcp = CavemanMcp(paths['mcp_binary'], mcp_env(env), self.directory / 'mcp', self.mcp_bind)
                    self.processes.append(self.mcp.proc)
                save(self.directory / 'real-scorer.json', dict(loaded=True, mock_scorer=False,
                     backend='caveman engine (deterministic, in-process)',
                     recovery=self.mcp.url if self.mcp else 'none'))
                self.url = 'http://127.0.0.1:%d%s' % (port, CAVEMAN_ROUTE)
                self.bypass_paths = CAVEMAN_BYPASS
            else:
                env.update(PARSEC_ENV, PYTHONPATH=str(Path(paths['brain_source']) / 'src'),
                           PARSEC_CKPT=paths['checkpoint'], PARSEC_EMBED_MODEL_DIR=paths['embedding_dir'],
                           PARSEC_UPSTREAM=self.upstream, PARSEC_OPENAI_UPSTREAM=self.upstream,
                           PARSEC_CHATGPT_UPSTREAM=self.upstream, PARSEC_PROXY_PORT=str(port))
                brain_port = new_port()
                self.brain_url = 'http://127.0.0.1:%d' % brain_port
                argv = [paths['brain_python'], str(CHECKER), 'worker', '--method', 'parsec',
                        '--case', str(self.directory), '--port', str(brain_port), '--upstream', self.upstream]
                brain = self._launch(argv, env, 'brain.log')
                self._wait(self.brain_url + '/health', brain)
                scorer = json.loads((self.directory / 'real-scorer.json').read_bytes())
                self.brain_tap = ScorerTap(self.brain_url, self.directory / 'scorer',
                                           checkpoint_id=scorer['checkpoint_id'], fail_opens=self.fail_opens)
                env['PARSEC_BRAIN_URL'] = self.brain_tap.url
                # The `proxy` supervisor respawns a dead worker and falls back to
                # a direct upstream; own the official worker directly instead.
                proc = self._launch([paths['binary'], 'proxy-worker'], env, 'proxy.log')
                self.url = 'http://127.0.0.1:%d/openai' % port
                self._wait('http://127.0.0.1:%d/health' % port, proc)
            self.guard()
        except BaseException:
            self.stop()
            raise

    def guard(self):
        super().guard()
        if self.mcp is not None and self.mcp.failed:
            raise ProxyGuardError('caveman-mcp relay failed; elided content is unrecoverable, no dispatch')

    def stop(self):
        if self.mcp is not None:
            self.mcp.close()
        super().stop()


class ProxyArm:
    """runner.baseline agent_factory/agent_finalizer: a fresh adapter and proxy per trial."""

    def __init__(self, runtime, method, *, bind='172.30.0.1', drain_seconds=420,
                 adapter_class=ProxyGatewayAdapter, process_class=ArmProcess):
        self.runtime, self.method, self.bind = runtime, dict(method), bind
        self.drain_seconds = drain_seconds
        self.adapter_class, self.process_class = adapter_class, process_class
        self.lock, self.adapters = threading.Lock(), {}

    def agent_factory(self, model, gateway, owner, cap, directory, runtime, gemini_aliases, method=None, workday=None):
        if model not in OPENAI_MODELS or method != self.method:
            raise ProxyGuardError('Proxy arm requires an OpenAI model and its configured method')
        with self.lock:
            if owner in self.adapters:
                raise ProxyGuardError('Proxy owner already started; no replay')
            self.adapters[owner] = None
        mcp = self.method['id'] == 'caveman-proxy-mcp'
        # caveman-mcp's relay listens where the task container reaches the host.
        factory = functools.partial(self.process_class, mcp_bind=self.bind) if mcp else self.process_class
        adapter = self.adapter_class(gateway, self.runtime, bind=self.bind, close_gateway=False,
                                     _runtime_factory=factory)
        with self.lock:
            self.adapters[owner] = adapter
        # Registration starts the proxy; a failure here is finalized with agent=None.
        agent = NativeProxyAgent(model, gateway, owner, cap, directory, runtime, gemini_aliases,
                                 method=method, proxy_gateway=adapter, proxy_manifest=self.method, workday=workday)
        if mcp:
            install_mcp(agent, adapter.routes[agent.endpoint.rsplit('/', 1)[-1]]['process'].mcp)
        return agent

    def agent_finalizer(self, agent, *, owner, directory):
        with self.lock:
            adapter = self.adapters.get(owner)
        if adapter is not None:
            # Waits for in-flight and hidden (CCR) generations to settle; raises
            # and keeps the processes if a charged call is still unresolved.
            adapter.close(timeout=self.drain_seconds)
        summary = Path(directory) / 'proxy/fail-open-summary.json'
        save(Path(directory) / 'proxy-finalizer.json', dict(owner=owner, agent_created=agent is not None,
             adapter_created=adapter is not None, drained=adapter is not None, shared_gateway_closed=False,
             fail_opens=json.loads(summary.read_bytes()) if summary.exists() else None))

    def stop_retained(self):
        """After the arm: stop processes whose finalizer refused to drain them."""
        with self.lock:
            retained = [(owner, a) for owner, a in self.adapters.items() if a is not None and not a.closed]
        for _, adapter in retained:
            for route in adapter.routes.values():
                route['process'].stop()
        return [owner for owner, _ in retained]


def fail_open_totals(model_root):
    """Sum per-trial fail-open summaries for progress files and the arm report."""
    totals = dict(trials_summarized=0, trials_with_fail_opens=0, total=0, by_kind={})
    for path in sorted(Path(model_root).glob('*/proxy/fail-open-summary.json')):
        summary = json.loads(path.read_bytes())
        totals['trials_summarized'] += 1
        totals['trials_with_fail_opens'] += summary['total'] > 0
        totals['total'] += summary['total']
        for kind, count in summary.get('by_kind', {}).items():
            totals['by_kind'][kind] = totals['by_kind'].get(kind, 0) + count
    return totals
