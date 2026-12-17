"""Non-coding sources (Harbor adapters of AA-LCR, DABstep, SpreadsheetBench): no network, keys or Docker."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from efficiency_bench import grading
from efficiency_bench.arm_run import REVISED_SUITE_SHA256, load_suite
from efficiency_bench.budget import Ledger
from efficiency_bench.harbor_tasks import (JUDGE_PLACEHOLDER_KEY, JudgeRelay, agent_seconds, memory_mb,
                                           verifier_environment)
from efficiency_bench.planning import (ConfigurationError, NONCODING_SOURCES, load_json, validate_configuration,
                                       validate_noncoding_suite)
from efficiency_bench.providers import GPT5_MINI, usage_cost
from efficiency_bench.sandbox import task_directory

TOML = sys.version_info >= (3, 11)
AA_LCR_TOML = '''version = "1.0"
[verifier]
timeout_sec = 600.0
[verifier.env]
OPENAI_API_KEY = "${OPENAI_API_KEY}"
OPENAI_BASE_URL = "${OPENAI_BASE_URL}"
MODEL_NAME = "gpt-5-mini"
[agent]
timeout_sec = 3600.0
[environment]
cpus = 1
memory_mb = 4096
'''
DABSTEP_TOML = '''version = "1.0"
[verifier]
timeout_sec = 600.0
[agent]
timeout_sec = 1800.0
[environment]
cpus = 1
memory = "4G"
'''
USAGE = {'input_tokens': 300, 'input_tokens_details': {'cached_tokens': 0},
         'output_tokens': 120, 'output_tokens_details': {'reasoning_tokens': 64}}


class Upstream:
    """A local stand-in for api.openai.com that records what the relay forwarded."""

    def __init__(self, status=200):
        self.seen = []
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                upstream.seen.append({'path': self.path, 'auth': self.headers.get('Authorization'),
                                      'body': json.loads(body)})
                reply = json.dumps({'id': 'resp_1', 'output_text': 'CORRECT', 'usage': USAGE}).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = 'http://127.0.0.1:%d' % self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method='POST',
                                     headers={'Content-Type': 'application/json',
                                              'Authorization': 'Bearer ' + JUDGE_PLACEHOLDER_KEY})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        with error:
            return error.code, json.loads(error.read())


class HarborTaskTest(unittest.TestCase):
    def test_memory_forms(self):
        self.assertEqual(memory_mb({'memory_mb': 4096}), 4096)
        self.assertEqual(memory_mb({'memory': '4G'}), 4096)
        self.assertEqual(memory_mb({'memory': '512M'}), 512)
        self.assertEqual(memory_mb({}), 2048)
        with self.assertRaises(ValueError):
            memory_mb({'memory': 'lots'})

    def test_task_directories(self):
        for source in NONCODING_SOURCES + ('terminal-bench',):
            self.assertEqual(task_directory({'source': source, 'upstream_id': 'x-1'}, '/data'),
                             Path('/data') / source / 'x-1')
        self.assertEqual(task_directory({'source': 'swe-atlas', 'upstream_id': 't'}, '/data'),
                         Path('/data/swe-atlas/data/rf/t'))

    @unittest.skipUnless(TOML, 'tomllib needs Python 3.11')
    def test_agent_limits_follow_each_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'task.toml').write_text(DABSTEP_TOML)
            self.assertEqual(agent_seconds({'source': 'dabstep'}, tmp, 10800), 1800)
            self.assertEqual(agent_seconds({'source': 'terminal-bench'}, tmp, 10800), 900)
            self.assertEqual(agent_seconds({'source': 'swe-atlas'}, tmp, 10800), 10800)

    @unittest.skipUnless(TOML, 'tomllib needs Python 3.11')
    def test_verifier_environment_never_holds_the_key(self):
        class Relay:
            url, model = 'http://172.17.0.1:5000', GPT5_MINI
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'task.toml').write_text(AA_LCR_TOML)
            env = verifier_environment(tmp, Relay())
            self.assertEqual(env, {'OPENAI_API_KEY': JUDGE_PLACEHOLDER_KEY,
                                   'OPENAI_BASE_URL': 'http://172.17.0.1:5000/v1', 'MODEL_NAME': GPT5_MINI})
            with self.assertRaises(RuntimeError):
                verifier_environment(tmp, None)
            (Path(tmp) / 'task.toml').write_text(AA_LCR_TOML.replace('gpt-5-mini', 'gpt-6.1-sol'))
            with self.assertRaises(RuntimeError):
                verifier_environment(tmp, Relay())
            (Path(tmp) / 'task.toml').write_text(DABSTEP_TOML)
            self.assertEqual(verifier_environment(tmp, None), {})


class JudgeRelayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.key = self.tmp / 'openai.key'
        self.key.write_text('sk-real-test-key\n')
        self.ledger = Ledger(self.tmp / 'budget.sqlite')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def relay(self, upstream):
        return JudgeRelay(self.ledger, 'arm/trial/grade-0', self.tmp / 'judge', key_file=self.key,
                          bind='127.0.0.1', upstream=upstream.url)

    def test_forwards_with_the_real_key_and_books_the_call(self):
        upstream = Upstream()
        relay = self.relay(upstream)
        try:
            body = {'model': GPT5_MINI, 'input': 'Assess...', 'max_output_tokens': 1024,
                    'reasoning': {'effort': 'low'}}
            status, reply = post(relay.url + '/v1/responses', body)
        finally:
            relay.close()
            upstream.close()
        self.assertEqual((status, reply['output_text']), (200, 'CORRECT'))
        self.assertEqual(upstream.seen[0]['auth'], 'Bearer sk-real-test-key')
        self.assertEqual(upstream.seen[0]['body'], body)
        receipt = json.loads((self.tmp / 'judge/call-0001.receipt.json').read_text())
        self.assertAlmostEqual(receipt['upper_usd'], usage_cost(GPT5_MINI, USAGE)['upper_usd'])
        self.assertAlmostEqual(receipt['upper_usd'], (300 * 0.25 + 120 * 2.0) / 1e6)
        snapshot = self.ledger.snapshot()
        self.assertEqual(list(snapshot['calls_by_state']), ['settled'])
        self.assertNotIn('sk-real', (self.tmp / 'judge/call-0001.request.json').read_text())

    def test_refuses_other_models_paths_and_streams(self):
        upstream = Upstream()
        relay = self.relay(upstream)
        try:
            self.assertEqual(post(relay.url + '/v1/responses', {'model': 'gpt-6.1-sol', 'input': 'x'})[0], 403)
            self.assertEqual(post(relay.url + '/v1/responses', {'model': GPT5_MINI, 'input': 'x', 'stream': True})[0],
                             403)
            self.assertEqual(post(relay.url + '/v1/chat/completions', {'model': GPT5_MINI})[0], 404)
        finally:
            relay.close()
            upstream.close()
        self.assertEqual(upstream.seen, [])
        self.assertEqual(self.ledger.snapshot()['calls_by_state'], {})

    def test_failed_call_books_its_whole_reservation(self):
        upstream = Upstream(status=500)
        relay = self.relay(upstream)
        try:
            status, _ = post(relay.url + '/v1/responses', {'model': GPT5_MINI, 'input': 'x', 'max_output_tokens': 64})
        finally:
            relay.close()
            upstream.close()
        self.assertEqual(status, 502)
        states = self.ledger.snapshot()['calls_by_state']
        self.assertEqual(list(states), ['settled'])  # Never 'unknown': that would stop the arm.
        receipt = json.loads((self.tmp / 'judge/call-0001.receipt.json').read_text())
        self.assertTrue(receipt['actual_charge_unknown'])
        self.assertAlmostEqual(receipt['upper_usd'], states['settled']['upper_usd'])


class FakeBox:
    def __init__(self, reward):
        self.reward, self.calls = reward, []

    def grading_network(self):
        pass

    def upload(self, source, destination):
        self.calls.append(('upload', destination))

    def execute(self, script, prefix, timeout=180, env=None):
        self.calls.append(('execute', script, env))
        return {'exit_code': 0, 'stdout': '', 'stderr': ''}

    def download(self, source, destination):
        Path(destination).mkdir(parents=True, exist_ok=True)
        if self.reward is not None:
            (Path(destination) / 'reward.txt').write_text(self.reward)


@unittest.skipUnless(TOML, 'tomllib needs Python 3.11')
class NativeVerifierGradeTest(unittest.TestCase):
    def test_reward_is_strict_success_only_at_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = Path(tmp) / 'data/dabstep/dabstep-5'
            (task_dir / 'tests').mkdir(parents=True)
            (task_dir / 'task.toml').write_text(DABSTEP_TOML)
            task = {'source': 'dabstep', 'upstream_id': 'dabstep-5'}
            for reward, strict, complete in (('1', True, True), ('0', False, True), (None, False, False)):
                box = FakeBox(reward)
                grade = grading.grade(task, box, Path(tmp) / 'data', Path(tmp) / ('g-%s' % reward))
                self.assertEqual((grade['strict_success'], grade['grade_complete']), (strict, complete))
                self.assertEqual(grade['method'], 'pinned Harbor dabstep verifier')
                self.assertIsNone([c for c in box.calls if c[0] == 'execute'][-1][2])  # No judge, no env.


class SuiteTest(unittest.TestCase):
    def config(self):
        return load_json(ROOT / 'configs/profiles.json')

    def test_pilot_manifest_is_valid_and_pinned(self):
        suite = load_json(ROOT / 'suites/pilot-noncoding.json')
        validate_noncoding_suite(self.config(), suite)
        manifest = load_json(ROOT / 'suites/candidates/noncoding-v1.json')
        by_id = {c['id']: c for c in manifest['candidates']}
        for task in suite['tasks']:
            candidate = by_id[task['id']]
            self.assertEqual((task['source'], task['upstream_id']), (candidate['source'], candidate['upstream_id']))
            self.assertEqual(task['task_sha256'], candidate['task_sha256'])
            self.assertRegex(candidate['task_sha256'], '^[0-9a-f]{64}$')
        self.assertEqual(manifest['harbor']['revision'], suite['harbor_revision'])

    def test_coding_rules_reject_noncoding_sources(self):
        suite = load_json(ROOT / 'suites/pilot-noncoding.json')
        with self.assertRaises(ConfigurationError):
            validate_configuration(self.config(), suite)
        broken = dict(suite, tasks=suite['tasks'] + [dict(suite['tasks'][0], id='x', source='swe-bench')])
        with self.assertRaises(ConfigurationError):
            validate_noncoding_suite(self.config(), broken)

    def test_arms_run_another_suite_only_with_its_hash(self):
        raw = (ROOT / 'suites/pilot-noncoding.json').read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        suite, actual = load_suite(ROOT, 'suites/pilot-noncoding.json', digest)
        self.assertEqual((actual, suite['name']), (digest, 'noncoding-pilot-v1'))
        with self.assertRaises(RuntimeError):
            load_suite(ROOT, 'suites/pilot-noncoding.json', '0' * 64)
        with self.assertRaises(RuntimeError):
            load_suite(ROOT, None, digest)
        self.assertEqual(load_suite(ROOT)[1], REVISED_SUITE_SHA256)


if __name__ == '__main__':
    unittest.main()
