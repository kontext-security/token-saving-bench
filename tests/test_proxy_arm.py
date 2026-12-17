"""Offline proxy-arm wiring: fake interpreters, fixture proxies, mock provider bytes."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from efficiency_bench import proxy_arm
from efficiency_bench.artifacts import save
from efficiency_bench.campaign_budget import CampaignLedger
from efficiency_bench.native_gateway import NativeGateway
from efficiency_bench.native_proxy import ProxyGuardError
from efficiency_bench.native_proxy_agent import NativeProxyAgent
from efficiency_bench.providers import SOL
from efficiency_bench.proxy_arm import ArmRuntime, ProxyArm, fail_open_totals, proxy_method
from efficiency_bench.runner import baseline
from test_native_proxy import PAYLOAD, FixtureGateway, FixtureProcess, FixtureRuntime, exchange

ROOT = Path(__file__).resolve().parents[1]
FREEZE = b'headroom-ai==0.40.0\nonnxruntime==1.31.0\n'
METHOD = dict(id='headroom', type='api-proxy', version='0.40.0',
              commit='855390d6110e0bbb199d9b97025baac16c2f5cf3')
CAVEMAN = dict(id='caveman-proxy', type='api-proxy', version='3.2.0',
               commit='e20f07e8152a0c0360f58c09e79d30ac94329991')
CAVEMAN_MCP = dict(CAVEMAN, id='caveman-proxy-mcp')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fake_python(path, freeze):
    """A stand-in interpreter that only answers `-m pip freeze --all` and counts calls."""
    (path.parent / 'freeze.txt').write_bytes(freeze)
    path.write_text('#!/bin/sh\necho call >> "%s"\ncat "%s"\n' % (path.parent / 'calls', path.parent / 'freeze.txt'))
    path.chmod(0o755)
    return path


def smoke(root, method, freeze, verified=True, exercised=True):
    reports = [dict(method=method, compression_off=True, verified=True, compression_exercised=False),
               dict(method=method, compression_off=False, verified=True, compression_exercised=exercised)]
    save(root / 'summary.json', dict(verified=verified, reports=reports, actual_paid_provider_requests=0))
    (root / (method + '-on')).mkdir(parents=True, exist_ok=True)
    (root / (method + '-on/dependencies.freeze.txt')).write_bytes(freeze)
    return root / 'summary.json'


def headroom_runtime(root, freeze=FREEZE, smoke_freeze=None):
    root = Path(root)
    (root / 'venv').mkdir()
    python = fake_python(root / 'venv/python', freeze)
    weights = root / 'assets/hub/models--chopratejas--kompress-v2-base/snapshots/rev/onnx/kompress-int8-wo.onnx'
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b'fixture weights, never loaded')
    report = smoke(root / 'smoke', 'headroom', freeze if smoke_freeze is None else smoke_freeze)
    section = dict(python=str(python), hf_home=str(root / 'assets'), smoke_report=str(report))
    path = root / 'proxy-runtime.json'
    save(path, {'schema': proxy_arm.RUNTIME_SCHEMA, 'headroom': section})
    return path


def parsec_runtime(root):
    root = Path(root)
    (root / 'venv').mkdir()
    freeze = b'parsec-brain==0.1.0\ntorch==2.2.2+cpu\n'
    python = fake_python(root / 'venv/python', freeze)
    binary = root / 'parsec'
    binary.write_bytes(b'fixture binary, never executed')
    binary.chmod(0o755)
    source = root / 'parsec-src/packages/brain'
    (source / 'src/parsec_brain').mkdir(parents=True)
    (source / 'src/parsec_brain/__init__.py').write_text('')
    (source / 'models').mkdir()
    (source / 'models/rules.json').write_text('[]')
    checkpoint = root / 'curator_v7-9_10nn_prod.pt'
    checkpoint.write_bytes(b'fixture checkpoint')
    embedding = root / 'bge'
    embedding.mkdir()
    (embedding / 'config.json').write_text('{}')
    report = smoke(root / 'smoke', 'parsec', freeze)
    path = root / 'proxy-runtime.json'
    save(path, {'schema': proxy_arm.RUNTIME_SCHEMA, 'parsec': dict(
        binary=str(binary), brain_python=str(python), brain_source=str(source),
        checkpoint=str(checkpoint), embedding_dir=str(embedding), smoke_report=str(report))})
    return path


def fake_caveman(path, version='bin-v2.1.0'):
    """A stand-in binary that only answers `version --json`; it never serves."""
    path.write_text('#!/bin/sh\necho \'{"version":"%s"}\'\n' % version)
    path.chmod(0o755)
    return path


SERVING_CAVEMAN = '''#!%s
"""Fixture for the binary's wire contract: /health/live and /w/codex/v1/* to the configured base_url."""
import json, os, sys, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
if sys.argv[1:] == ['version', '--json']:
    sys.exit(print(json.dumps({'version': 'bin-v2.1.0'})))
upstream = json.load(open(os.environ['CAVEMAN_CONFIG']))['providers']['openai']['base_url']

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind='application/json'):
        self.send_response(status); self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        self.reply(200 if self.path == '/health/live' else 404, b'{"ok":true}')

    def do_POST(self):  # Caveman's OpenAI routes are an exact list.
        if self.path != '/w/codex/v1/responses':
            return self.reply(404, b'{"error":"cave_route_not_found"}')
        body = self.rfile.read(int(self.headers['Content-Length']))
        request = urllib.request.Request(upstream + self.path[len('/w/codex'):], data=body,
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request) as response:
            self.reply(response.status, response.read(), response.headers['Content-Type'])

host, port = os.environ['CAVEMAN_LISTEN'].split(':')
ThreadingHTTPServer((host, int(port)), Handler).serve_forever()
''' % sys.executable


FAKE_MCP = '''#!%s
"""caveman-mcp's stdio contract: one JSON-RPC line in, one reply line out for requests."""
import json, sys
if sys.argv[1:] == ['version', '--json']:
    sys.exit(print(json.dumps({'version': 'bin-v2.1.0'})))
names = ['caveman_compress', 'caveman_retrieve', 'caveman_stats', 'caveman_toon_encode', 'caveman_toon_decode']
for line in iter(sys.stdin.readline, ''):
    message = json.loads(line)
    params = message.get('params') or {}
    if message.get('id') is None:
        continue
    if message['method'] == 'tools/list':
        result = {'tools': [{'name': name, 'inputSchema': {'type': 'object'}} for name in names]}
    elif message['method'] == 'tools/call':
        handle = params['arguments'].get('recovery_handle')
        if handle == 'die':
            sys.exit(3)
        result = {'content': [{'type': 'text', 'text': 'REACHED %%s ORIGINAL %%s' %% (params['name'], handle)}]}
    else:
        result = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}}
    print(json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': result}), flush=True)
''' % sys.executable


def executable(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


def serving_caveman(path):
    return executable(path, SERVING_CAVEMAN)


def caveman_runtime(root, exercised=True, smoke_binary=None, write_binary=fake_caveman, method='caveman-proxy'):
    root = Path(root)
    binary = write_binary(root / 'caveman-proxy')
    section = dict(binary=str(binary))
    if method == 'caveman-proxy-mcp':
        section['mcp_binary'] = str(executable(root / 'caveman-mcp', FAKE_MCP))
    identity = proxy_arm.caveman_identity(str(smoke_binary or binary), section.get('mcp_binary'))
    section['smoke_report'] = str(smoke(root / 'smoke', method, identity, exercised=exercised))
    path = root / 'proxy-runtime.json'
    save(path, {'schema': proxy_arm.RUNTIME_SCHEMA, method: section})
    return path


def post(url, message):
    return exchange(url, json.dumps(message).encode(), {'Content-Type': 'application/json'})


class RuntimeDescriptionTests(unittest.TestCase):
    def test_headroom_runtime_hashes_files_freeze_and_smoke_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            runtime = ArmRuntime(headroom_runtime(root), 'headroom')
            described = runtime.validate()
            self.assertIs(runtime.validate(), described)
            self.assertEqual((root / 'venv/calls').read_text().count('call'), 1)
            files = {f['role']: f for f in described['files']}
            self.assertEqual(files['python']['sha256'], sha(root / 'venv/python'))
            self.assertTrue(files['hf_home']['path'].endswith('kompress-int8-wo.onnx'))
            self.assertEqual(files['hf_home']['sha256'], sha(files['hf_home']['path']))
            self.assertEqual(files['smoke_report']['sha256'], sha(root / 'smoke/summary.json'))
            self.assertEqual(described['freeze'], ['headroom-ai==0.40.0', 'onnxruntime==1.31.0'])
            self.assertEqual(described['freeze_sha256'], hashlib.sha256(FREEZE).hexdigest())
            self.assertEqual(described['runtime_json_sha256'], sha(root / 'proxy-runtime.json'))
            self.assertTrue(described['smoke']['freeze_matches'])
            self.assertEqual((described['version'], described['commit']), (METHOD['version'], METHOD['commit']))

    def test_changed_or_missing_runtime_file_is_refused_after_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            runtime = ArmRuntime(headroom_runtime(root), 'headroom')
            runtime.validate()
            marker = root / 'assets/hub/models--chopratejas--kompress-v2-base/.no_exist/rev/extra.json'
            marker.parent.mkdir(parents=True)
            marker.write_text('')  # Cache bookkeeping a process adds is not a runtime change.
            runtime.validate()
            weights = next((root / 'assets/hub').rglob('*.onnx'))
            weights.write_bytes(b'different fixture weights')
            with self.assertRaisesRegex(ProxyGuardError, 'kompress-int8-wo.onnx'):
                runtime.validate()
            weights.unlink()
            with self.assertRaisesRegex(ProxyGuardError, 'changed after the arm started'):
                runtime.validate()

    def test_runtime_json_shape_paths_and_env_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = headroom_runtime(root)
            good = json.loads(path.read_text())
            cases = [dict(good, schema='proxy-native-admission/v1'),
                     dict(good, headroom=dict(good['headroom'], python='venv/python')),
                     dict(good, headroom=dict(good['headroom'], admission='/proof.json')),
                     dict(good, headroom=dict(good['headroom'], env={'HOME': '/root'})),
                     dict(good, headroom=dict(good['headroom'], env={'HTTPS_PROXY': 'http://x'})),
                     dict(good, headroom=dict(good['headroom'], env={'OPENAI_BASE_URL': 'http://x'})),
                     dict(good, headroom=dict(good['headroom'], env={'PARSEC_UPSTREAM': 'http://x'})),
                     dict(good, headroom=dict(good['headroom'], env={'CAVEMAN_RECOVERY': 'mcp'})),
                     dict(good, headroom=dict(good['headroom'], env={'CAVE_SSRF_ALLOWLIST': '10.0.0.1'})),
                     dict(good, headroom=dict(good['headroom'], env={'OPENAI_API_KEY': 'sk-x'})),
                     dict(good, headroom=dict(good['headroom'], env={'GOMAXPROCS': '64'})),
                     dict(good, headroom=dict(good['headroom'], env={'X': 1}))]
            for document in cases:
                with self.subTest(document=document):
                    save(path, document)
                    with self.assertRaises(ProxyGuardError):
                        ArmRuntime(path, 'headroom')
            save(path, dict(good, headroom=dict(good['headroom'], env={'MALLOC_ARENA_MAX': '2'})))
            self.assertEqual(ArmRuntime(path, 'headroom').env, {'MALLOC_ARENA_MAX': '2'})
            for method in ('parsec', 'caveman-proxy'):
                with self.subTest(method=method), self.assertRaises(ProxyGuardError):
                    ArmRuntime(path, method)

    def test_missing_or_non_executable_files_are_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = headroom_runtime(root)
            (root / 'venv/python').chmod(0o644)
            with self.assertRaisesRegex(ProxyGuardError, 'not executable'):
                ArmRuntime(path, 'headroom').validate()
            (root / 'venv/python').chmod(0o755)
            next((root / 'assets/hub').rglob('*.onnx')).unlink()
            with self.assertRaisesRegex(ProxyGuardError, 'missing or empty'):
                ArmRuntime(path, 'headroom').validate()

    def test_smoke_must_pass_with_the_same_environment_and_headroom_version(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            runtime = ArmRuntime(headroom_runtime(root, smoke_freeze=b'headroom-ai==0.40.0\n'), 'headroom')
            with self.assertRaisesRegex(ProxyGuardError, 'different headroom Python environment'):
                runtime.validate()
        for changes in (dict(verified=False), dict(exercised=False)):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as temp:
                root = Path(temp).resolve()
                path = headroom_runtime(root)
                smoke(root / 'smoke', 'headroom', FREEZE, **changes)
                with self.assertRaisesRegex(ProxyGuardError, 'not a passing'):
                    ArmRuntime(path, 'headroom').validate()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            freeze = b'headroom-ai==0.39.0\n'
            runtime = ArmRuntime(headroom_runtime(root, freeze=freeze), 'headroom')
            with self.assertRaisesRegex(ProxyGuardError, 'headroom-ai==0.40.0'):
                runtime.validate()

    def test_parsec_requires_release_binary_and_brain_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = parsec_runtime(root)
            with self.assertRaisesRegex(ProxyGuardError, 'parsec-linux-x64'):
                ArmRuntime(path, 'parsec').validate()
            cache = root / 'parsec-src/packages/brain/src/parsec_brain/__pycache__/__init__.cpython-312.pyc'
            cache.parent.mkdir()
            cache.write_bytes(b'derived bytecode')
            with patch.object(proxy_arm, 'PARSEC_LINUX_SHA256', sha(root / 'parsec')):
                described = ArmRuntime(path, 'parsec').validate()
                self.assertEqual({f['role'] for f in described['files']},
                                 {'binary', 'brain_python', 'brain_source', 'checkpoint',
                                  'embedding_dir', 'smoke_report'})
                self.assertFalse([f for f in described['files'] if '__pycache__' in f['path']])
                cache.unlink(); cache.parent.rmdir()
                self.assertEqual(described['brain_worker']['sha256'], sha(proxy_arm.CHECKER))
                (root / 'parsec-src/packages/brain/src/parsec_brain/__init__.py').unlink()
                (root / 'parsec-src/packages/brain/src/parsec_brain').rmdir()
                with self.assertRaisesRegex(ProxyGuardError, 'packages/brain'):
                    ArmRuntime(path, 'parsec').validate()

    def test_only_pinned_proxy_definitions_are_proxy_arms(self):
        config = json.loads((ROOT / 'configs/compression-campaign.json').read_text())
        arms = {a['id']: a for a in config['arms'] + config['optional_arms']}
        self.assertEqual(proxy_method(arms['headroom']), METHOD)
        self.assertEqual(proxy_method(arms['parsec'])['version'], '0.2.20')
        self.assertEqual(proxy_method(arms['caveman-proxy']), CAVEMAN)
        self.assertEqual(proxy_method(arms['caveman-proxy-mcp']), CAVEMAN_MCP)
        for name in ('caveman-proxy', 'caveman-proxy-mcp'):
            self.assertIn(arms[name], config['optional_arms'])
            self.assertNotIn(arms[name], config['arms'])
            self.assertFalse(arms[name].get('ready', False))
        for definition in (arms['caveman-skill'], arms['rtk'], dict(arms['parsec'], version='0.2.21'),
                           dict(arms['caveman-proxy'], commit='0' * 40),
                           dict(arms['caveman-proxy-mcp'], version='3.2.1')):
            with self.subTest(arm=definition['id']), self.assertRaises(ProxyGuardError):
                proxy_method(definition)

    def test_caveman_runtime_binds_the_binary_its_smoke_ran(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            runtime = ArmRuntime(caveman_runtime(root), 'caveman-proxy')
            described = runtime.validate()
            self.assertIs(runtime.validate(), described)
            self.assertEqual({f['role'] for f in described['files']}, {'binary', 'smoke_report'})
            self.assertEqual(described['freeze'], ['caveman-proxy sha256=%s version=bin-v2.1.0'
                                                   % sha(root / 'caveman-proxy')])
            self.assertEqual((described['version'], described['commit']), (CAVEMAN['version'], CAVEMAN['commit']))
            self.assertEqual(described['caveman']['env']['CAVEMAN_RECOVERY'], '')
            self.assertEqual(described['caveman']['route'], '/w/codex/v1')
            fake_caveman(root / 'caveman-proxy', version='dev')
            with self.assertRaisesRegex(ProxyGuardError, 'changed after the arm started'):
                runtime.validate()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            other = fake_caveman(root / 'other-build', version='dev')
            with self.assertRaisesRegex(ProxyGuardError, 'different caveman-proxy binary'):
                ArmRuntime(caveman_runtime(root, smoke_binary=other), 'caveman-proxy').validate()

    def test_caveman_mcp_runtime_binds_both_binaries_and_claims_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            described = ArmRuntime(caveman_runtime(root, method='caveman-proxy-mcp'), 'caveman-proxy-mcp').validate()
            self.assertEqual({f['role'] for f in described['files']}, {'binary', 'mcp_binary', 'smoke_report'})
            self.assertEqual(described['freeze'], [
                'caveman-proxy sha256=%s version=bin-v2.1.0' % sha(root / 'caveman-proxy'),
                'caveman-mcp sha256=%s version=bin-v2.1.0' % sha(root / 'caveman-mcp')])
            caveman = described['caveman']
            self.assertEqual((caveman['env']['CAVEMAN_RECOVERY'], caveman['mcp_tools']), ('mcp', ['caveman_retrieve']))
            self.assertEqual(caveman['agent_change'], '\n[mcp_servers.caveman]\nurl = "<per-trial relay url>"\n')
            self.assertEqual(caveman['bypass'], {'/v1/responses/compact': 'caveman_compact_bypassed'})

    def test_caveman_passthrough_smoke_cannot_admit_the_arm(self):
        # Without agent-side caveman_retrieve recovery Caveman forwards Codex streams
        # unchanged, so its honest on/off smoke exercises no compression.
        with tempfile.TemporaryDirectory() as temp:
            path = caveman_runtime(Path(temp).resolve(), exercised=False)
            with self.assertRaisesRegex(ProxyGuardError, 'not a passing caveman-proxy'):
                ArmRuntime(path, 'caveman-proxy').validate()


class FakeProc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code

    def terminate(self):
        self.code = -15

    def wait(self, timeout=None):
        return self.code


class LaunchSpecTests(unittest.TestCase):
    """The product argv/env the arm uses; nothing is executed."""

    def start(self, runtime, root, log=b''):
        launched = []

        def launch(process, argv, env, log_name):
            (process.directory / log_name).write_bytes(log)
            launched.append(dict(argv=argv, env=env, log=log_name))
            return FakeProc()

        def wait(process, url, proc):
            save(process.directory / 'real-scorer.json', dict(loaded=True, mock_scorer=False, checkpoint_id='c' * 64))

        process = proxy_arm.ArmProcess(runtime, root / 'trial/proxy', 'http://127.0.0.1:9/api/token')
        with patch.object(proxy_arm.ArmProcess, '_launch', launch), patch.object(proxy_arm.ArmProcess, '_wait', wait):
            process.start()
        self.addCleanup(process.stop)
        return process, launched

    def test_headroom_serves_the_official_app_offline_with_a_private_home(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            runtime = ArmRuntime(headroom_runtime(root), 'headroom')
            process, launched = self.start(runtime, root)
            (spec,) = launched
            settings = root / 'trial/proxy/worker-settings.json'
            self.assertEqual(spec['argv'], [str(root / 'venv/python'), '-P',
                             str(Path(proxy_arm.native_proxy.__file__).resolve()), 'headroom-serve', str(settings)])
            self.assertEqual(json.loads(settings.read_bytes())['upstream'], 'http://127.0.0.1:9/api/token')
            env = spec['env']
            self.assertEqual((env['HOME'], env['HF_HUB_CACHE']), (str(root / 'trial/proxy/home'), str(root / 'assets/hub')))
            self.assertEqual((env['HEADROOM_OFFLINE'], env['HEADROOM_KOMPRESS_BACKEND'], env['HF_HUB_OFFLINE']),
                             ('1', 'onnx_cpu', '1'))
            self.assertFalse([k for k in env if 'OPENAI' in k or 'API_KEY' in k])
            self.assertEqual(process.url, 'http://127.0.0.1:%d' % json.loads(settings.read_bytes())['port'])
            provenance = json.loads((root / 'trial/proxy/provenance.json').read_bytes())
            self.assertEqual(provenance['runtime_json_sha256'], sha(root / 'proxy-runtime.json'))
            process.stop()
            self.assertEqual(json.loads((root / 'trial/proxy/fail-open-summary.json').read_bytes())['total'], 0)

    def test_parsec_runs_brain_then_official_worker_through_the_scorer_tap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = parsec_runtime(root)
            with patch.object(proxy_arm, 'PARSEC_LINUX_SHA256', sha(root / 'parsec')):
                process, launched = self.start(ArmRuntime(path, 'parsec'), root)
            brain, worker = launched
            self.assertEqual(brain['argv'][:3], [str(root / 'venv/python'), str(proxy_arm.CHECKER), 'worker'])
            self.assertEqual(brain['log'], 'brain.log')
            self.assertEqual(worker['argv'], [str(root / 'parsec'), 'proxy-worker'])
            env = worker['env']
            self.assertEqual(env['PARSEC_BRAIN_URL'], process.brain_tap.url)
            self.assertNotEqual(env['PARSEC_BRAIN_URL'], process.brain_url)
            self.assertEqual({env[k] for k in ('PARSEC_UPSTREAM', 'PARSEC_OPENAI_UPSTREAM', 'PARSEC_CHATGPT_UPSTREAM')},
                             {'http://127.0.0.1:9/api/token'})
            self.assertEqual((env['PARSEC_BRAIN_KEY'], env['PARSEC_PLATFORM_URL'], env['PARSEC_BRAIN_TIMEOUT_MS']),
                             ('controller-local-scorer', '', '10000'))
            self.assertEqual(env['PYTHONPATH'], str(root / 'parsec-src/packages/brain/src'))
            self.assertEqual(env['PARSEC_CKPT'], str(root / 'curator_v7-9_10nn_prod.pt'))
            self.assertEqual(process.url.split('/')[-1], 'openai')
            self.assertEqual(process.brain_tap.checkpoint_id, 'c' * 64)
            self.assertIs(process.brain_tap.fail_opens, process.fail_opens)

    def test_caveman_serves_its_codex_route_from_a_private_home_without_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            process, launched = self.start(ArmRuntime(caveman_runtime(root), 'caveman-proxy'), root)
            (spec,) = launched
            self.assertEqual(spec['argv'], [str(root / 'caveman-proxy'), 'serve'])
            env, cave = spec['env'], root / 'trial/proxy/home/.caveman'
            self.assertEqual((env['HOME'], env['CAVEMAN_HOME'], env['CAVEMAN_CONFIG']),
                             (str(root / 'trial/proxy/home'), str(cave), str(cave / 'caveman.yaml')))
            self.assertEqual((env['CAVEMAN_MODE'], env['CAVEMAN_RECOVERY'], env['CAVE_ENGINE_TOON']),
                             ('compress', '', 'best-of'))
            self.assertEqual((env['CAVE_SSRF_ALLOWLIST'], env['CAVE_UPSTREAM_PROXY']), ('127.0.0.1', 'off'))
            self.assertFalse([k for k in env if 'OPENAI' in k or k.endswith(('_KEY', '_TOKEN'))])
            config = json.loads((cave / 'caveman.yaml').read_bytes())
            self.assertEqual(config['providers'], {'openai': {'base_url': 'http://127.0.0.1:9/api/token'}})
            self.assertEqual((config['listen'], config['upstream_proxy']), (env['CAVEMAN_LISTEN'], 'off'))
            self.assertEqual(process.url, 'http://%s/w/codex' % config['listen'])
            process.guard()
            self.assertEqual(json.loads((root / 'trial/proxy/real-scorer.json').read_bytes())['recovery'], 'none')

    def test_caveman_record_fallback_refuses_the_trial(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            log = (b'{"level":"WARN","msg":"CCR unavailable; forcing record pass-through and '
                   b'disabling native runtime"}\n')
            with self.assertRaisesRegex(ProxyGuardError, 'record pass-through'):
                self.start(ArmRuntime(caveman_runtime(root), 'caveman-proxy'), root, log)


class CavemanMcpRelayTests(unittest.TestCase):
    """The host relay in front of a fixture with caveman-mcp's stdio contract."""

    def relay(self, root):
        mcp = proxy_arm.CavemanMcp(executable(root / 'caveman-mcp', FAKE_MCP), dict(PATH='/usr/bin:/bin'),
                                   root / 'mcp', '127.0.0.1', timeout=10)
        self.addCleanup(mcp.close)
        return mcp

    def test_relay_lists_and_calls_only_the_retrieve_tool_and_keeps_every_exchange(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mcp = self.relay(root)
            self.assertEqual([t['name'] for t in mcp.tools], ['caveman_retrieve'])
            status, body, headers = post(mcp.url, dict(jsonrpc='2.0', id=0, method='initialize',
                                                       params=dict(protocolVersion='2025-06-18')))
            self.assertEqual((status, headers['Content-Type']), (200, 'application/json'))
            self.assertEqual(json.loads(body)['result']['protocolVersion'], '2024-11-05')
            self.assertEqual(post(mcp.url, dict(jsonrpc='2.0', method='notifications/initialized'))[:2], (202, b''))
            listed = json.loads(post(mcp.url, dict(jsonrpc='2.0', id=1, method='tools/list'))[1])
            self.assertEqual([t['name'] for t in listed['result']['tools']], ['caveman_retrieve'])
            refused = json.loads(post(mcp.url, dict(jsonrpc='2.0', id=2, method='tools/call',
                                  params=dict(name='caveman_compress', arguments=dict(input='x'))))[1])
            self.assertEqual(refused['error']['code'], -32602)
            called = json.loads(post(mcp.url, dict(jsonrpc='2.0', id=3, method='tools/call', params=dict(
                name='caveman_retrieve', arguments=dict(recovery_handle='ccr_' + 'a' * 32))))[1])
            self.assertEqual(called['result']['content'][0]['text'], 'REACHED caveman_retrieve ORIGINAL ccr_' + 'a' * 32)
            self.assertEqual(exchange(mcp.url)[0], 405)
            self.assertEqual(post(mcp.url.rsplit('/', 1)[0] + '/guess', dict(id=4, method='tools/list'))[0], 404)
            exchanges = [json.loads(p.read_bytes()) for p in sorted((root / 'mcp').glob('exchange-*.json'))]
            self.assertEqual([e['request'].get('id') for e in exchanges], ['efficiency-ready', 0, None, 1, 2, 3])
            self.assertEqual(exchanges[0]['served_tools'][1], 'caveman_retrieve')
            self.assertEqual(len(exchanges[0]['served_tools']), 5)
            self.assertFalse(mcp.failed)

    def test_dead_server_fails_the_relay_and_refuses_later_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            mcp = self.relay(Path(temp))
            call = dict(jsonrpc='2.0', id=1, method='tools/call',
                        params=dict(name='caveman_retrieve', arguments=dict(recovery_handle='die')))
            self.assertEqual(post(mcp.url, call)[0], 502)
            self.assertTrue(mcp.failed)
            self.assertEqual(post(mcp.url, dict(call, id=2))[0], 502)

    def test_server_without_retrieve_is_refused_at_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = executable(root / 'caveman-mcp', FAKE_MCP.replace("'caveman_retrieve', ", ''))
            with self.assertRaisesRegex(ProxyGuardError, 'caveman_retrieve'):
                proxy_arm.CavemanMcp(binary, dict(PATH='/usr/bin:/bin'), root / 'mcp', '127.0.0.1', timeout=10)


class FailingProcess(FixtureProcess):
    def start(self):
        raise ProxyGuardError('Fixture proxy exited before ready')


class ProxyArmWiringTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.gateway = FixtureGateway(self.root)
        self.addCleanup(self.gateway.close)
        FixtureProcess.instances = []

    def arm(self, runtime=None, **kwargs):
        arm = ProxyArm(runtime or FixtureRuntime(), METHOD, bind='127.0.0.1',
                       process_class=kwargs.pop('process_class', FixtureProcess), **kwargs)
        self.addCleanup(arm.stop_retained)
        return arm

    def construct(self, arm, owner='campaign/headroom/gpt-6.1-sol/task-r1'):
        # Exactly the runner's calling convention for native['agent_factory'].
        return arm.agent_factory(SOL, self.gateway, owner, 20, self.root / 'trial', '/runtime', [],
                                 method=dict(METHOD))

    def test_factory_routes_codex_through_a_private_adapter_and_finalizer_drains_it(self):
        arm, owner = self.arm(), 'campaign/headroom/gpt-6.1-sol/task-r1'
        agent = self.construct(arm, owner)
        adapter = arm.adapters[owner]
        self.assertIsInstance(agent, NativeProxyAgent)
        self.assertIs(agent.gateway, adapter)
        self.assertIsNone(agent.method)
        config = (agent.home / '.codex/config.toml').read_text()
        self.assertIn('base_url = "' + adapter.url + '/api/', config)
        box = Mock()

        def execute(script, *args, **kwargs):
            body = dict(model=SOL, stream=True, input=[{'role': 'user', 'content': 'ticket'}])
            self.assertEqual(exchange(agent.endpoint + '/v1/responses', json.dumps(body).encode())[0], 200)
            return dict(exit_code=0, stdout='{"type":"thread.started","thread_id":"t"}\n', stderr='')

        box.execute.side_effect = execute
        self.assertEqual(agent.ticket('ticket', box, agent.directory / 'ticket-00', 60)['agent_status'], 'finished')
        self.assertEqual([r['owner'] for r in self.gateway.received], [owner])
        arm.agent_finalizer(agent, owner=owner, directory=agent.directory)
        self.assertTrue(adapter.closed)
        self.assertTrue(FixtureProcess.instances[0].stopped)
        self.assertFalse(self.gateway.closed)
        record = json.loads((agent.directory / 'proxy-finalizer.json').read_bytes())
        self.assertEqual((record['drained'], record['agent_created'], record['shared_gateway_closed']),
                         (True, True, False))
        with self.assertRaisesRegex(ProxyGuardError, 'no replay'):
            self.construct(arm, owner)

    def test_constructor_failure_after_adapter_creation_is_finalized_with_no_agent(self):
        arm, owner = self.arm(process_class=FailingProcess), 'campaign/headroom/gpt-6.1-sol/task-r1'
        with self.assertRaises(ProxyGuardError):
            self.construct(arm, owner)
        adapter = arm.adapters[owner]
        self.assertFalse(adapter.closed)
        arm.agent_finalizer(None, owner=owner, directory=self.root / 'trial')
        arm.agent_finalizer(None, owner=owner, directory=self.root / 'trial')
        self.assertTrue(adapter.closed)
        self.assertTrue(FixtureProcess.instances[0].stopped)
        self.assertEqual(json.loads((self.root / 'trial/proxy/startup-error.json').read_bytes())['type'],
                         'ProxyGuardError')
        record = json.loads((self.root / 'trial/proxy-finalizer.json').read_bytes())
        self.assertEqual((record['agent_created'], record['adapter_created']), (False, True))

    def test_refused_runtime_or_method_opens_nothing_and_finalizes_cleanly(self):
        runtime = FixtureRuntime()
        runtime.validate = Mock(side_effect=ProxyGuardError('Proxy runtime files changed'))
        for arm, kwargs in ((self.arm(runtime), {}), (self.arm(), {'method': dict(METHOD, id='parsec')})):
            with self.subTest(kwargs=kwargs), self.assertRaises(ProxyGuardError):
                arm.agent_factory(SOL, self.gateway, 'campaign/headroom/x-r1', 20, self.root / 'trial',
                                  '/runtime', [], method=kwargs.get('method', dict(METHOD)))
            arm.agent_finalizer(None, owner='campaign/headroom/x-r1', directory=self.root / 'trial')
        self.assertEqual(self.gateway.routes, {})
        self.assertEqual(FixtureProcess.instances, [])

    def test_unresolved_charge_keeps_the_proxy_until_the_arm_exits(self):
        arm, owner = self.arm(drain_seconds=.05), 'campaign/headroom/gpt-6.1-sol/task-r1'
        agent = self.construct(arm, owner)
        identifier = self.gateway.ledger.reserve(owner, 'agent', .1, 20)
        self.gateway.ledger.uncertain(identifier)
        with self.assertRaises(ProxyGuardError):
            arm.agent_finalizer(agent, owner=owner, directory=agent.directory)
        self.assertFalse(FixtureProcess.instances[0].stopped)
        self.assertEqual(arm.stop_retained(), [owner])
        self.assertTrue(FixtureProcess.instances[0].stopped)

    def test_caveman_codex_route_reaches_only_its_trial_hop_and_is_charged(self):
        (self.root / 'caveman').mkdir()
        runtime = ArmRuntime(caveman_runtime(self.root / 'caveman', write_binary=serving_caveman), 'caveman-proxy')
        arm = ProxyArm(runtime, CAVEMAN, bind='127.0.0.1')
        self.addCleanup(arm.stop_retained)
        owner = 'campaign/caveman-proxy/gpt-6.1-sol/task-r1'
        agent = arm.agent_factory(SOL, self.gateway, owner, 20, self.root / 'trial', '/runtime', [],
                                  method=dict(CAVEMAN))
        agent.gateway.ticket_limits(agent.endpoint, 60, 5)
        body =json.dumps(dict(model=SOL, stream=True, input=[{'role': 'user', 'content': 'ticket'}])).encode()
        status, payload, _ = exchange(agent.endpoint + '/v1/responses', body)
        self.assertEqual((status, payload), (200, PAYLOAD))
        self.assertEqual([(r['owner'], r['raw']) for r in self.gateway.received], [(owner, body)])
        proxy = self.root / 'trial/proxy'
        self.assertEqual(json.loads((proxy / 'gateway-0002.input.json').read_bytes())['input'][0]['content'], 'ticket')
        arm.agent_finalizer(agent, owner=owner, directory=agent.directory)
        self.assertTrue(json.loads((proxy / 'closed.json').read_bytes())['drained'])
        self.assertEqual(json.loads((proxy / 'fail-open-summary.json').read_bytes())['total'], 0)

    def test_caveman_mcp_agent_gets_one_readonly_mcp_server_and_compaction_bypasses_caveman(self):
        (self.root / 'caveman').mkdir()
        path = caveman_runtime(self.root / 'caveman', write_binary=serving_caveman, method='caveman-proxy-mcp')
        arm = ProxyArm(ArmRuntime(path, 'caveman-proxy-mcp'), CAVEMAN_MCP, bind='127.0.0.1')
        self.addCleanup(arm.stop_retained)
        owner = 'campaign/caveman-proxy-mcp/gpt-6.1-sol/task-r1'
        agent = arm.agent_factory(SOL, self.gateway, owner, 20, self.root / 'trial', '/runtime', [],
                                  method=dict(CAVEMAN_MCP))
        process = arm.adapters[owner].routes[agent.endpoint.rsplit('/', 1)[-1]]['process']
        config = agent.home / '.codex/config.toml'
        self.assertTrue(config.read_text().endswith('\n[mcp_servers.caveman]\nurl = "%s"\n' % process.mcp.url))
        self.assertTrue(process.mcp.url.startswith('http://127.0.0.1:'))
        self.assertIn('[model_providers.capture]', config.read_text())
        self.assertEqual(config.read_text().count('[mcp_servers.'), 1)
        self.assertIn((config, '/efficiency-home/.codex/config.toml', True), agent.mounts)
        self.assertEqual(agent.method_files, {config: sha(config)})
        self.assertIsNone(agent.method)
        manifest = json.loads((self.root / 'trial/method-manifest.json').read_bytes())
        self.assertEqual(([t['name'] for t in manifest['tools']], manifest['mcp_binary_sha256']),
                         (['caveman_retrieve'], sha(self.root / 'caveman/caveman-mcp')))
        self.assertEqual(manifest['codex_config_sha256'], sha(config))
        self.assertNotIn('ccr.db', json.dumps([str(source) for source, _, _ in agent.mounts]))
        self.assertEqual([p.args for p in process.processes], [[str(self.root / 'caveman/caveman-proxy'), 'serve'],
                                                               [str(self.root / 'caveman/caveman-mcp')]])
        called = json.loads(post(process.mcp.url, dict(jsonrpc='2.0', id=7, method='tools/call', params=dict(
            name='caveman_retrieve', arguments=dict(recovery_handle='ccr_' + 'b' * 32))))[1])
        self.assertIn('ORIGINAL ccr_' + 'b' * 32, called['result']['content'][0]['text'])
        agent.gateway.ticket_limits(agent.endpoint, 60, 5)
        body = json.dumps(dict(model=SOL, stream=True, input=[{'role': 'user', 'content': 'compact'}])).encode()
        self.assertEqual(exchange(agent.endpoint + '/v1/responses/compact', body)[:2], (200, PAYLOAD))
        self.assertEqual([(r['owner'], r['raw']) for r in self.gateway.received], [(owner, body)])
        arm.agent_finalizer(agent, owner=owner, directory=agent.directory)
        summary = json.loads((self.root / 'trial/proxy/fail-open-summary.json').read_bytes())
        self.assertEqual(summary['by_kind'], {'caveman_compact_bypassed': 1})
        self.assertIsNotNone(process.mcp.proc.poll())

    def test_fail_open_totals_sum_trial_summaries(self):
        model = self.root / 'model'
        save(model / 'a-r1/proxy/fail-open-summary.json', dict(total=2, by_kind={'parsec_fail_open': 2}))
        save(model / 'b-r1/proxy/fail-open-summary.json', dict(total=0, by_kind={}))
        save(model / 'c-r1/proxy/fail-open-summary.json',
             dict(total=3, by_kind={'parsec_fail_open': 1, 'parsec_scorer_timeout': 2}))
        self.assertEqual(fail_open_totals(model), dict(trials_summarized=3, trials_with_fail_opens=2, total=5,
                         by_kind={'parsec_fail_open': 3, 'parsec_scorer_timeout': 2}))


class ProviderFixture:
    status_code = 200
    headers = {'Content-Type': 'text/event-stream', 'x-request-id': 'fixture-only'}

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        pass

    def iter_content(self, *unused):
        yield PAYLOAD


class RunnerProxyArmTests(unittest.TestCase):
    def test_runner_charges_every_ticket_through_its_trial_proxy_and_drains_each(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            suite = json.loads((ROOT / 'suites/selection.json').read_text())
            save(root / 'preflight-summary.json', dict(complete=True, tasks=[
                dict(task_id=task['id'], passed=True, image={}) for task in suite['tasks']]))
            key = root / 'dummy.key'
            key.write_text('FIXTURE-NOT-A-CREDENTIAL')
            prefix = 'compression-20261010/headroom/'
            ledger = CampaignLedger(root / 'budget.sqlite', 80, 0)
            ledger.register_arm(prefix, 80)
            gateway = NativeGateway(SOL, ledger, bind='127.0.0.1', port=0, key_file=key)
            self.addCleanup(gateway.close)
            arm = ProxyArm(FixtureRuntime(), METHOD, bind='127.0.0.1', process_class=FixtureProcess)

            def sandbox(**options):
                home = next(source for source, target, _ in options['mounts'] if target == '/efficiency-home')
                base = (Path(home) / '.codex/config.toml').read_text().split('base_url = "')[1].split('"')[0]
                box = Mock(workspace='/testbed')

                def execute(script, *args, **kwargs):
                    if 'codex.js' not in script:
                        return dict(exit_code=0, stdout='initial-head', stderr='')
                    prompt = Path(box.upload.call_args.args[0]).read_text()
                    body = dict(model=SOL, stream=True, input=[{'role': 'user', 'content': prompt}])
                    status = exchange(base + '/responses', json.dumps(body).encode())[0]
                    return dict(exit_code=0 if status == 200 else 1, stderr='',
                                stdout='{"type":"thread.started","thread_id":"t"}\n')

                box.execute.side_effect = execute
                return box

            network = SimpleNamespace(request=Mock(side_effect=lambda *a, **k: ProviderFixture()))
            with patch.dict(sys.modules, {'requests': network}), \
                 patch('efficiency_bench.runner.Sandbox', side_effect=sandbox), \
                 patch('efficiency_bench.runner.instruction', side_effect=lambda task, data: task['id']), \
                 patch('efficiency_bench.runner.grade', return_value={'strict_success': True, 'grade_complete': True}), \
                 patch('efficiency_bench.runner.subprocess.run'), patch('builtins.print'):
                records = baseline(ROOT, root, root, SOL, concurrency=2,
                    native=dict(gateway=gateway, runtime='/offline', gemini_aliases=[],
                                manifest={'harness': 'codex', 'method': dict(METHOD)},
                                agent_factory=arm.agent_factory, agent_finalizer=arm.agent_finalizer),
                    campaign=dict(ledger=ledger, repetition_ids=[1], owner_prefix=prefix,
                                  calibrated_arm_cap_usd=80))
            self.assertEqual(len(records), 14)
            self.assertTrue(all(r['status'] == 'completed' for r in records))
            self.assertEqual(network.request.call_count, 22)
            with ledger.transaction() as db:
                owners = dict(db.execute("SELECT owner,COUNT(*) FROM calls WHERE state='settled' GROUP BY owner"))
            self.assertEqual(sorted(owners.values()), [1] * 12 + [5] * 2)
            self.assertTrue(all(o.startswith(prefix + SOL + '/') for o in owners))
            for record in records:
                trial = root / SOL / record['trial_id']
                self.assertTrue(json.loads((trial / 'proxy-finalizer.json').read_bytes())['drained'])
                self.assertTrue(json.loads((trial / 'proxy/closed.json').read_bytes())['drained'])
                self.assertTrue(list((trial / 'proxy').glob('gateway-*.input.json')))
            self.assertEqual(arm.stop_retained(), [])


if __name__ == '__main__':
    unittest.main()
