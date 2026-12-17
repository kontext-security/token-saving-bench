"""Offline lifecycle fixtures; no process namespace, Docker or provider calls."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from efficiency_bench import native_agent, native_proxy, native_proxy_agent
from efficiency_bench.artifacts import inventory, save
from efficiency_bench.budget import Ledger
from efficiency_bench.campaign_budget import CampaignLedger
from efficiency_bench.native_proxy import MethodProcess, ProxyGuardError, ProxyRuntime
from efficiency_bench.native_proxy_agent import FACTORY_SCHEMA, MANIFEST_SCHEMA, ProxyAgentFactory
from efficiency_bench.providers import SOL
from efficiency_bench.runner import baseline


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FixtureMethod:
    def __init__(self, factory, owner, directory):
        self.factory, self.owner, self.directory = factory, owner, Path(directory)
        self.events = []
        self.url = 'http://127.0.0.1:1'
        self.bad_drain = self.bad_export = False
        self.raw = bytes(range(256)) + b'\x00\xff\r\nfull raw output\n'

    def start(self):
        self.events.append('start')

    def guard(self):
        self.events.append('guard')

    def prepare_stop(self, ledger):
        self.events.append('drain')
        return dict(owner='wrong-owner' if self.bad_drain else self.owner,
                    active_native_requests=0, unresolved_owner_rows=0,
                    production_manifest_sha256=self.factory.manifest_sha256)

    def export_raw_artifacts(self, destination):
        self.events.append('export')
        destination = Path(destination)
        for category in ('proxy', 'relay', 'artifacts', 'host-control'):
            path = destination / category / 'retained.bin'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.raw)
        inventory(destination)
        location = destination / 'inventory.json'
        result = dict(artifact_inventory_path=str(location.resolve()),
                      artifact_inventory_sha256=digest(location))
        if self.bad_export:
            (destination / 'proxy/retained.bin').write_bytes(b'tampered after inventory')
        return result

    def stop(self):
        if self.events[-1] != 'export':
            raise RuntimeError('Fixture cleanup preceded stable artifact export')
        self.events.append('cleanup')


class FixtureIsolatedFactory:
    protocol_schema = FACTORY_SCHEMA

    def __init__(self):
        self.calls = []
        self.manifest_sha256 = None

    def __call__(self, runtime, directory, upstream, *, adapter, owner):
        process = FixtureMethod(self, owner, directory)
        self.calls.append(dict(owner=owner, directory=directory, upstream=upstream,
                               adapter=adapter, process=process))
        return process


class FixtureAdapter:
    instances = []
    fail_registration = False

    def __init__(self, gateway, runtime, close_gateway, _runtime_factory):
        self.gateway, self.runtime, self.close_gateway = gateway, runtime, close_gateway
        self.factory, self.process, self.closed = _runtime_factory, None, False
        self.__class__.instances.append(self)

    def register(self, owner, cap, directory):
        method_directory = Path(directory).parent / 'proxy'
        method_directory.mkdir(parents=True)
        self.process = self.factory(self.runtime, method_directory, 'http://127.0.0.1:1/api/token')
        self.process.start()
        self.gateway.register(owner, cap, directory)
        if self.fail_registration:
            raise RuntimeError('Fixture failed after creating its owned method')
        return 'http://gateway/api/opaque'

    def ticket_limits(self, endpoint, seconds, max_requests):
        self.process.guard()
        self.gateway.ticket_limits(endpoint, seconds, max_requests)

    def close(self):
        if not self.closed:
            if self.process:
                self.process.stop()
            self.closed = True
            if self.close_gateway:
                self.gateway.close()


class NativeProxyAgentTests(unittest.TestCase):
    def setUp(self):
        FixtureAdapter.instances = []
        FixtureAdapter.fail_registration = False

    def fixture(self, root):
        root = Path(root).resolve()
        factory = FixtureIsolatedFactory()
        runtime = ProxyRuntime(method='parsec', python=str(root / 'python'), python_sha256='1' * 64,
            dependency_freeze_sha256='2' * 64, checker_path=str(root / 'checker.py'),
            assets_path=str(root / 'assets'), model_manifest_sha256='3' * 64,
            source_proof_sha256='4' * 64, admission_path=str(root / 'admission.json'),
            admission_sha256='5' * 64)
        source = root / 'reviewed-source.py'
        source.write_bytes(b'# offline fixture for retained launcher/worker/host roles\n')
        paths = dict(factory=Path(__file__).resolve(), launcher=source, worker=source,
                     linux_host=source, native_proxy=Path(native_proxy.__file__).resolve(),
                     native_agent=Path(native_agent.__file__).resolve(),
                     native_proxy_agent=Path(native_proxy_agent.__file__).resolve())
        manifest = dict(schema=MANIFEST_SCHEMA, method='parsec', model=SOL,
            codex_version='0.162.0', node_version='22.20.0', isolated_linux_factory=True,
            max_live_trials=4, scorer_threads=4, fresh_uid_home_per_trial=True,
            compression_off=False,
            one_process_across_session_tickets=True, drain_export_before_cleanup=True,
            runtime_pins={field: getattr(runtime, field) for field in (
                'python_sha256', 'dependency_freeze_sha256', 'model_manifest_sha256',
                'source_proof_sha256', 'headroom_core_sha256')},
            source_files=[dict(role=role, path=str(path), sha256=digest(path))
                          for role, path in paths.items()])
        location = root / 'production-manifest.json'
        save(location, manifest)
        factory.manifest_sha256 = digest(location)
        method = dict(id='parsec', type='api-proxy',
                      version=native_proxy.SOURCE_PINS['parsec'][0],
                      commit=native_proxy.SOURCE_PINS['parsec'][1],
                      production_manifest_sha256=factory.manifest_sha256)
        proof = dict(production_runtime_manifest_sha256=factory.manifest_sha256,
                     production_factory_schema=FACTORY_SCHEMA)
        gateway = Mock(model=SOL, ledger=Ledger(root / 'ledger.sqlite'))
        gateway.register.return_value = 'http://gateway/api/opaque'
        return factory, runtime, location, method, proof, gateway

    def build(self, root):
        raw, runtime, location, method, proof, gateway = self.fixture(root)
        with patch('efficiency_bench.native_proxy_agent.platform.system', return_value='Linux'), \
             patch.object(ProxyRuntime, 'validate', return_value=({}, [], proof)):
            factory = ProxyAgentFactory(runtime, raw, location, digest(location), method,
                                        _adapter_class=FixtureAdapter)
        return factory, raw, method, gateway

    def make_agent(self, factory, method, gateway, root, owner='campaign/parsec/trial-r1'):
        with patch('efficiency_bench.native_proxy_agent.platform.system', return_value='Linux'):
            return factory(SOL, gateway, owner, 20, root / 'trial', '/runtime', [], method=method)

    def test_stock_source_config_launch_prompt_and_five_ticket_resume_are_identical(self):
        from test_native_methods import STOCK_CONFIG, STOCK_LAUNCH, STOCK_PROMPT
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            factory, raw, method, gateway = self.build(root)
            agent = self.make_agent(factory, method, gateway, root)
            box = Mock()
            box.execute.return_value = dict(exit_code=0, stdout='{"type":"thread.started","thread_id":"same-session"}\n', stderr='')
            for index in range(5):
                agent.ticket('ticket ' + str(index), box, agent.directory / ('ticket-%02d' % index), 60)
            self.assertEqual(digest(native_agent.__file__), native_proxy_agent.STOCK_NATIVE_AGENT_SHA256)
            self.assertEqual((agent.home / '.codex/config.toml').read_bytes(), STOCK_CONFIG.encode())
            self.assertEqual(box.execute.call_args_list[0].args[0], STOCK_LAUNCH)
            self.assertIn('exec resume same-session ', box.execute.call_args_list[-1].args[0])
            self.assertEqual((agent.directory / 'ticket-04/native-prompt.txt').read_bytes(),
                             (STOCK_PROMPT + 'ticket 4').encode())
            self.assertEqual(agent.mounts, [(Path('/runtime'), '/opt/native-runtime', True),
                                           (agent.home, '/efficiency-home', False)])
            self.assertIsNone(agent.method)
            self.assertEqual(len(raw.calls), 1)
            self.assertEqual(len(FixtureAdapter.instances), 1)
            factory.finalize(agent, owner='campaign/parsec/trial-r1', directory=agent.directory)
            process = raw.calls[0]['process']
            self.assertEqual(process.events[-3:], ['drain', 'export', 'cleanup'])
            retained = agent.directory / 'proxy/isolated-runtime'
            for category in ('proxy', 'relay', 'artifacts', 'host-control'):
                self.assertEqual((retained / category / 'retained.bin').read_bytes(), process.raw)
            gateway.close.assert_not_called()
            self.assertFalse(FixtureAdapter.instances[0].close_gateway)

    def test_no_host_default_candidate_runtime_or_unbound_factory_can_construct(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, runtime, path, method, proof, gateway = self.fixture(root)
            class Candidate(ProxyRuntime):
                pass
            for candidate, factory in ((runtime, MethodProcess), (runtime, lambda *a, **k: None),
                                        (Candidate(**runtime.__dict__), raw)):
                with self.subTest(candidate=type(candidate).__name__, factory=factory):
                    with self.assertRaises(ProxyGuardError):
                        ProxyAgentFactory(candidate, factory, path, digest(path), method)
            gateway.register.assert_not_called()
            self.assertEqual(FixtureAdapter.instances, [])

    def test_exact_manifest_sources_runtime_pins_and_admission_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, runtime, path, method, proof, gateway = self.fixture(root)
            original = json.loads(path.read_bytes())
            for field, value in [('fresh_uid_home_per_trial', False), ('codex_version', 'latest'),
                                  ('scorer_threads', 8), ('drain_export_before_cleanup', False)]:
                changed = dict(original, **{field: value})
                save(path, changed)
                changed_method = dict(method, production_manifest_sha256=digest(path))
                with patch('efficiency_bench.native_proxy_agent.platform.system', return_value='Linux'), \
                     self.assertRaises(ProxyGuardError):
                    ProxyAgentFactory(runtime, raw, path, digest(path), changed_method)
            save(path, original)
            with patch('efficiency_bench.native_proxy_agent.platform.system', return_value='Linux'), \
                 patch.object(ProxyRuntime, 'validate', return_value=({}, [], {})), \
                 self.assertRaises(ProxyGuardError):
                ProxyAgentFactory(runtime, raw, path, digest(path), method)
            changed = dict(original)
            changed['source_files'] = [dict(row, sha256='0' * 64) if row['role'] == 'worker' else row
                                       for row in original['source_files']]
            save(path, changed)
            with patch('efficiency_bench.native_proxy_agent.platform.system', return_value='Linux'), \
                 self.assertRaises(ProxyGuardError):
                ProxyAgentFactory(runtime, raw, path, digest(path),
                    dict(method, production_manifest_sha256=digest(path)))
            gateway.register.assert_not_called()

    def test_each_trial_has_a_new_adapter_and_duplicate_owner_is_not_replayed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            factory, raw, method, gateway = self.build(root)
            first = self.make_agent(factory, method, gateway, root)
            factory.finalize(first, owner='campaign/parsec/trial-r1', directory=first.directory)
            with self.assertRaises(ProxyGuardError):
                self.make_agent(factory, method, gateway, root)
            with patch('efficiency_bench.native_proxy_agent.platform.system', return_value='Linux'):
                with self.assertRaises(ProxyGuardError):
                    factory(SOL, gateway, 'campaign/parsec/trial-r1', 20,
                            root / 'different-directory', '/runtime', [], method=method)
                with self.assertRaises(ProxyGuardError):
                    factory(SOL, gateway, 'campaign/parsec/different-owner', 20,
                            root / 'trial', '/runtime', [], method=method)
            with patch('efficiency_bench.native_proxy_agent.platform.system', return_value='Linux'):
                second = factory(SOL, gateway, 'campaign/parsec/trial-r2', 20,
                                 root / 'trial-r2', '/runtime', [], method=method)
            self.assertEqual(len(raw.calls), 2)
            self.assertIsNot(FixtureAdapter.instances[0], FixtureAdapter.instances[1])
            factory.finalize(second, owner='campaign/parsec/trial-r2', directory=second.directory)

    def test_constructor_failure_still_finalizes_its_started_method(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            factory, raw, method, gateway = self.build(root)
            FixtureAdapter.fail_registration = True
            with self.assertRaises(RuntimeError):
                self.make_agent(factory, method, gateway, root)
            factory.finalize(None, owner='campaign/parsec/trial-r1', directory=root / 'trial')
            self.assertEqual(raw.calls[0]['process'].events[-3:], ['drain', 'export', 'cleanup'])
            factory.finalize(None, owner='campaign/parsec/trial-r1', directory=root / 'trial')
            self.assertEqual(raw.calls[0]['process'].events.count('cleanup'), 1)
            gateway.close.assert_not_called()

    def test_unknown_owner_exposure_retains_method_and_raw_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            factory, raw, method, gateway = self.build(root)
            agent = self.make_agent(factory, method, gateway, root)
            reservation = gateway.ledger.reserve('campaign/parsec/trial-r1', 'agent', 1, 20)
            gateway.ledger.uncertain(reservation)
            with self.assertRaises(ProxyGuardError):
                factory.finalize(agent, owner='campaign/parsec/trial-r1', directory=agent.directory)
            self.assertEqual(raw.calls[0]['process'].events, ['start'])
            self.assertFalse(FixtureAdapter.instances[0].closed)
            self.assertTrue((agent.directory / 'proxy-finalizer-error.json').exists())
            with gateway.ledger.transaction() as db:
                self.assertEqual(db.execute('SELECT state FROM calls WHERE id=?', (reservation,)).fetchone()[0], 'unknown')

    def test_bad_drain_or_tampered_export_cannot_cleanup_namespace(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for index, mode in enumerate(('bad_drain', 'bad_export')):
                work = root / str(index)
                work.mkdir()
                factory, raw, method, gateway = self.build(work)
                agent = self.make_agent(factory, method, gateway, work)
                setattr(raw.calls[0]['process'], mode, True)
                with self.assertRaises((ProxyGuardError, ValueError)):
                    factory.finalize(agent, owner='campaign/parsec/trial-r1', directory=agent.directory)
                self.assertNotIn('cleanup', raw.calls[0]['process'].events)
                self.assertFalse(FixtureAdapter.instances[0 if index == 0 else 1].closed)

    def test_source_change_before_a_new_trial_refuses_before_adapter_creation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            factory, raw, method, gateway = self.build(root)
            (root / 'reviewed-source.py').write_bytes(b'changed after admission')
            with self.assertRaises(ProxyGuardError):
                self.make_agent(factory, method, gateway, root)
            self.assertEqual(FixtureAdapter.instances, [])
            gateway.register.assert_not_called()


class RunnerProxySeamTests(unittest.TestCase):
    def run_fixture(self, root, factory, finalizer):
        source = Path(__file__).resolve().parents[1]
        suite = json.loads((source / 'suites/selection.json').read_text())
        save(root / 'preflight-summary.json', dict(complete=True, tasks=[
            dict(task_id=task['id'], passed=True, image={}) for task in suite['tasks']]))
        ledger = CampaignLedger(root / 'master.sqlite')
        ledger.register_arm('compression-20261010/parsec/')
        box = Mock(workspace='/testbed')
        box.execute.return_value = dict(exit_code=0, stdout='initial-head', stderr='')
        with patch('efficiency_bench.runner.Sandbox', return_value=box), \
             patch('efficiency_bench.runner.instruction', return_value='offline fixture'), \
             patch('efficiency_bench.runner.grade', return_value={'strict_success': True, 'grade_complete': True}), \
             patch('efficiency_bench.runner.subprocess.run'), patch('builtins.print'):
            return baseline(source, root, root, SOL, concurrency=2,
                native=dict(gateway=Mock(), runtime='/offline', gemini_aliases=[],
                    manifest={'harness': 'codex', 'method': {'id': 'parsec'}},
                    agent_factory=factory, agent_finalizer=finalizer),
                campaign=dict(ledger=ledger, repetition_ids=[1],
                    owner_prefix='compression-20261010/parsec/', calibrated_arm_cap_usd=80))

    @staticmethod
    def agent_factory(*args, **kwargs):
        provider = Path(args[4]) / 'provider'
        for suffix in ('request', 'response', 'receipt'):
            save(provider / ('call.' + suffix + '.json'), {'paid': True})
        agent = Mock(mounts=[])
        agent.ticket.return_value = dict(agent_status='finished')
        return agent

    def test_runner_finalizes_once_per_trial_after_all_session_tickets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            created, finalized = [], []
            def factory(*args, **kwargs):
                agent = self.agent_factory(*args, **kwargs)
                created.append(agent)
                return agent
            def finalize(agent, *, owner, directory):
                finalized.append((agent, agent.ticket.call_count))
                save(directory / 'finalized-fixture.json', dict(owner=owner))
            records = self.run_fixture(root, factory, finalize)
            self.assertEqual(len(records), 14)
            self.assertEqual(len(finalized), 14)
            self.assertEqual(sorted(count for _, count in finalized), [1] * 12 + [5] * 2)
            for record in records:
                files = json.loads((root / SOL / record['trial_id'] / 'inventory.json').read_bytes())['files']
                self.assertIn('finalized-fixture.json', [row['path'] for row in files])

    def test_runner_finalizes_constructor_failure_and_retains_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            factory = Mock(side_effect=RuntimeError('fixture constructor after owner registration'))
            finalizer = Mock()
            with self.assertRaises(RuntimeError):
                self.run_fixture(root, factory, finalizer)
            finalizer.assert_called_once()
            self.assertIsNone(finalizer.call_args.args[0])
            directory = finalizer.call_args.kwargs['directory']
            result = json.loads((directory / 'result.json').read_bytes())
            self.assertEqual(result['status'], 'interrupted')
            self.assertEqual(result['error_phase'], 'native_constructor')

    def test_runner_finalizes_ticket_failure_and_never_replays(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            agents = []
            def factory(*args, **kwargs):
                agent = self.agent_factory(*args, **kwargs)
                agent.ticket.side_effect = RuntimeError('fixture native request failed')
                agents.append(agent)
                return agent
            finalizer = Mock()
            with self.assertRaises(RuntimeError):
                self.run_fixture(root, factory, finalizer)
            self.assertEqual(len(agents), 1)
            self.assertEqual(agents[0].ticket.call_count, 1)
            finalizer.assert_called_once()

    def test_finalizer_failure_is_incomplete_even_when_native_ticket_finished(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            finalizer = Mock(side_effect=ProxyGuardError('fixture undrained owner'))
            with self.assertRaises(ProxyGuardError):
                self.run_fixture(root, self.agent_factory, finalizer)
            directory = finalizer.call_args.kwargs['directory']
            result = json.loads((directory / 'result.json').read_bytes())
            self.assertEqual(result['status'], 'interrupted')
            self.assertEqual(result['error_phase'], 'native_finalizer')
            self.assertEqual(len(result['tickets']), 1)

    def test_constructor_and_finalizer_failures_retain_both_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            constructor = Mock(side_effect=RuntimeError('fixture failed constructor'))
            finalizer = Mock(side_effect=ProxyGuardError('fixture retained live owner'))
            with self.assertRaises(ProxyGuardError):
                self.run_fixture(root, constructor, finalizer)
            directory = finalizer.call_args.kwargs['directory']
            original = json.loads((directory / 'interruption-before-native-finalizer.json').read_bytes())
            self.assertEqual(original['error_type'], 'RuntimeError')
            self.assertEqual(original['error_phase'], 'native_constructor')
            final = json.loads((directory / 'result.json').read_bytes())
            self.assertEqual(final['error_type'], 'ProxyGuardError')
            self.assertEqual(final['error_phase'], 'native_finalizer')

    def test_factory_and_finalizer_must_be_provided_together(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                baseline(root, root, root, SOL, native={'agent_factory': lambda: None})


if __name__ == '__main__':
    unittest.main()
