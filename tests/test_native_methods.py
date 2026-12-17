import hashlib
import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import Mock, patch

from efficiency_bench.artifacts import save
from efficiency_bench.campaign_budget import CampaignLedger
from efficiency_bench.native_agent import (
    CAVEMAN_COMMIT, CAVEMAN_VERSION, HOOK_METHODS, NATIVE_NODE, NATIVE_RTK, PRUNER_METHODS, PRUNER_URL,
    RTK_VERSION, RTK_CONFIG, NativeAgent, validate_native_method,
)
from efficiency_bench.providers import SOL, FLASH
from efficiency_bench.runner import baseline


STOCK_PROMPT = ('Complete the task in this isolated repository. Do not modify tests or grader infrastructure. '
                'Do not seek reference solutions. When finished, give a short final answer.\n\n')
STOCK_CONFIG = ('model = "gpt-6.1-sol"\nmodel_provider = "capture"\n'
                'model_reasoning_effort = "medium"\nweb_search = "disabled"\n'
                '[model_providers.capture]\nname = "OpenAI direct, captured transport"\n'
                'base_url = "http://gateway/api/opaque/v1"\nwire_api = "responses"\n'
                'env_key = "CODEX_API_KEY"\nrequires_openai_auth = false\n'
                'supports_websockets = false\nrequest_max_retries = 0\nstream_max_retries = 0\n')
STOCK_LAUNCH = ('HOME=/efficiency-home '
                'PATH=$PATH:/opt/native-runtime/bin:/opt/native-runtime/node_modules/.bin CI=1 NO_COLOR=1 '
                'CODEX_HOME=/efficiency-home/.codex CODEX_API_KEY=controller-placeholder '
                '/opt/native-runtime/bin/node /opt/native-runtime/node_modules/@openai/codex/bin/codex.js '
                'exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --json - '
                '< /efficiency-prompt.txt')


class NativeMethodTests(unittest.TestCase):
    def fixture(self, root, identifier='wrapper-off'):
        helper = root / 'reviewed helper.cjs'
        helper.write_bytes(b"'use strict';\n// reviewed offline fixture\n")
        method = {'id': identifier, 'type': 'hook-ablation' if identifier == 'wrapper-off' else 'hook-command-wrapper',
                'version': '1', 'integration': 'codex-hooks' if identifier in PRUNER_METHODS else 'codex-pre-tool-use',
                'helper_path': str(helper), 'helper_sha256': hashlib.sha256(helper.read_bytes()).hexdigest()}
        if identifier == 'rtk':
            binary = root / 'reviewed rtk'
            binary.write_bytes(b'#!/bin/sh\nexit 0\n')
            binary.chmod(0o700)
            method.update(version=RTK_VERSION, hook_arm='rtk-pipe', rtk_path=str(binary),
                          rtk_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
        return method

    def gateway(self):
        gateway = Mock()
        gateway.register.return_value = 'http://gateway/api/opaque'
        return gateway

    def sandbox(self):
        sandbox = Mock()
        sandbox.execute.return_value = {'exit_code': 0, 'stdout':
            '{"type":"thread.started","thread_id":"thread-1"}\n', 'stderr': ''}
        return sandbox

    def test_no_method_and_baseline_leave_native_bytes_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            for index, method in enumerate((None, {'id': 'baseline', 'type': 'stock-codex', 'ready': True})):
                with self.subTest(method=method):
                    root = Path(temp) / str(index)
                    agent = NativeAgent(SOL, self.gateway(), 'trial', 20, root, '/runtime', [], method=method)
                    box = self.sandbox()
                    agent.ticket('task instruction', box, root / 'ticket-00', 60)
                    self.assertEqual((agent.home / '.codex/config.toml').read_bytes(), STOCK_CONFIG.encode())
                    self.assertEqual((root / 'ticket-00/native-prompt.txt').read_bytes(),
                                     (STOCK_PROMPT + 'task instruction').encode())
                    self.assertEqual(box.execute.call_args.args[0], STOCK_LAUNCH)
                    launch = json.loads((root / 'ticket-00/native-launch.json').read_text())
                    self.assertEqual(launch, {'harness': 'codex', 'version': '0.162.0', 'model': SOL,
                        'resumed_session': None, 'timeout_seconds': 60,
                        'credential_policy': 'controller-only; placeholder in container',
                        'context_policy': 'stock pinned CLI history, tools and compaction; native files archived'})
                    self.assertEqual(sorted(str(p.relative_to(agent.home)) for p in agent.home.rglob('*') if p.is_file()),
                                     ['.codex/config.toml'])

    def test_hook_arms_copy_exact_bytes_use_canonical_native_hooks_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for identifier, hook_arm in HOOK_METHODS.items():
                if identifier in PRUNER_METHODS:
                    continue
                with self.subTest(identifier=identifier):
                    method = self.fixture(root, identifier)
                    agent = NativeAgent(SOL, self.gateway(), 'trial', 20, root / identifier,
                                        '/runtime', [], method=method)
                    box = self.sandbox()
                    agent.ticket('first', box, agent.directory / 'ticket-00', 60)
                    agent.ticket('next historical snapshot', box, agent.directory / 'ticket-01', 60)
                    script = box.execute.call_args.args[0]
                    self.assertIn('exec resume thread-1 ', script)
                    self.assertIn('--dangerously-bypass-hook-trust', script)
                    self.assertEqual(script.count('--dangerously-bypass-hook-trust'), 1)
                    self.assertIn('EFFICIENCY_METHOD_NODE=' + NATIVE_NODE, script)
                    self.assertIn('EFFICIENCY_METHOD_ARTIFACTS=/efficiency-home/method-artifacts', script)
                    self.assertEqual((agent.home / '.codex/config.toml').read_text(),
                                     STOCK_CONFIG + '[features]\nhooks = true\n')
                    hooks = json.loads((agent.home / '.codex/hooks.json').read_text())
                    self.assertEqual(hooks, {'hooks': {'PreToolUse': [{'matcher': 'Bash', 'hooks': [{
                        'type': 'command', 'command': shlex.join([NATIVE_NODE,
                            '/efficiency-home/method/hook-compression.cjs', 'hook', hook_arm]), 'timeout': 10}]}]}})
                    self.assertEqual((agent.home / 'method/hook-compression.cjs').read_bytes(),
                                     Path(method['helper_path']).read_bytes())
                    self.assertTrue((agent.home / 'method-artifacts').is_dir())
                    self.assertEqual((agent.directory / 'ticket-01/native-prompt.txt').read_text(),
                                     STOCK_PROMPT + 'next historical snapshot')
                    launch = json.loads((agent.directory / 'ticket-01/native-launch.json').read_text())
                    self.assertEqual(launch['method']['source_sha256'], method['helper_sha256'])
                    self.assertEqual(launch['method']['id'], identifier)
                    self.assertEqual(launch['method']['version'], RTK_VERSION if identifier == 'rtk' else '1')
                    self.assertFalse(launch['method']['provider_calls'])
                    self.assertEqual(agent.mounts[:2], [(Path('/runtime'), '/opt/native-runtime', True),
                                                       (agent.home, '/efficiency-home', False)])
                    asset_mounts = {target: (source, readonly) for source, target, readonly in agent.mounts[2:]}
                    expected_assets = {'/efficiency-home/method/hook-compression.cjs',
                        '/efficiency-home/.codex/hooks.json', '/efficiency-home/.codex/config.toml'}
                    if identifier == 'rtk':
                        expected_assets.update({NATIVE_RTK, '/efficiency-home/.config/rtk/config.toml'})
                        self.assertIn('EFFICIENCY_METHOD_RTK=' + NATIVE_RTK, script)
                        self.assertIn('RTK_TELEMETRY_DISABLED=1', script)
                        self.assertEqual((agent.home / 'method/rtk').read_bytes(), Path(method['rtk_path']).read_bytes())
                        self.assertEqual((agent.home / 'method/rtk').stat().st_mode & 0o777, 0o755)
                        self.assertEqual((agent.home / '.config/rtk/config.toml').read_text(), RTK_CONFIG)
                        formatter = launch['method']['formatter']
                        self.assertEqual(formatter['source_sha256'], method['rtk_sha256'])
                        self.assertEqual(formatter['version'], RTK_VERSION)
                        self.assertEqual(formatter['installed_path'], NATIVE_RTK)
                        self.assertEqual(formatter['label'], 'RTK v0.51 pipe hook adapter')
                    else:
                        self.assertNotIn('EFFICIENCY_METHOD_RTK=', script)
                        self.assertNotIn('RTK_TELEMETRY_DISABLED=', script)
                    self.assertNotIn('EFFICIENCY_PRUNER_URL=', script)
                    self.assertEqual(set(asset_mounts), expected_assets)
                    self.assertTrue(all(readonly for _, readonly in asset_mounts.values()))
                    self.assertNotIn('/efficiency-home/method-artifacts', asset_mounts)
                    self.assertEqual(launch['method']['readonly_assets'], [{
                        'source': str(source), 'target': target, 'readonly': True}
                        for source, target, readonly in agent.mounts[2:]])

    def test_caveman_is_only_the_pinned_skill_and_explicit_trigger(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            skill = root / 'SKILL.md'
            skill.write_bytes(b'---\nname: caveman\n---\nAll facts kept.\n')
            expected = hashlib.sha256(skill.read_bytes()).hexdigest()
            method = {'id': 'caveman-skill', 'type': 'instructions', 'version': CAVEMAN_VERSION,
                      'commit': CAVEMAN_COMMIT, 'integration': 'codex-skill',
                      'skill_path': str(skill), 'skill_sha256': expected}
            with patch('efficiency_bench.native_agent.CAVEMAN_SKILL_SHA256', expected):
                agent = NativeAgent(SOL, self.gateway(), 'trial', 20, root / 'run', '/runtime', [], method=method)
            box = self.sandbox()
            agent.ticket('first', box, agent.directory / 'ticket-00', 60)
            agent.ticket('second', box, agent.directory / 'ticket-01', 60)
            self.assertEqual((agent.home / '.codex/skills/caveman/SKILL.md').read_bytes(), skill.read_bytes())
            self.assertEqual((agent.home / '.codex/config.toml').read_text(), STOCK_CONFIG)
            self.assertFalse((agent.home / '.codex/hooks.json').exists())
            self.assertFalse((agent.home / 'method-artifacts').exists())
            script = box.execute.call_args.args[0]
            self.assertNotIn('EFFICIENCY_METHOD_', script)
            self.assertNotIn('--dangerously-bypass-hook-trust', script)
            self.assertIn('exec resume thread-1 ', script)
            for ticket, instruction in [('ticket-00', 'first'), ('ticket-01', 'second')]:
                self.assertEqual((agent.directory / ticket / 'native-prompt.txt').read_text(),
                                 '$caveman\n' + STOCK_PROMPT + instruction)
            provenance = json.loads((agent.home / 'method-manifest.json').read_text())
            self.assertEqual(provenance['source_sha256'], expected)
            self.assertEqual(provenance['commit'], CAVEMAN_COMMIT)
            self.assertEqual(provenance['version'], CAVEMAN_VERSION)
            self.assertIn((agent.home / '.codex/skills/caveman/SKILL.md',
                           '/efficiency-home/.codex/skills/caveman/SKILL.md', True), agent.mounts)

    def test_unreviewed_or_mismatched_methods_fail_before_gateway_registration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            method = self.fixture(root)
            bad_methods = [dict(method, helper_sha256='0' * 64), dict(method, hook_arm='not-supported'),
                           dict(method, integration='api-proxy'), dict(method, id='rtk'),
                           dict(method, id='headroom'), dict(method, version=None),
                           dict(method, helper_sha256=None)]
            for index, invalid in enumerate(bad_methods):
                with self.subTest(method=invalid):
                    gateway = self.gateway()
                    with self.assertRaises(ValueError):
                        NativeAgent(SOL, gateway, 'trial', 20, root / str(index), '/runtime', [], method=invalid)
                    gateway.register.assert_not_called()
            gateway = self.gateway()
            with self.assertRaises(ValueError):
                NativeAgent(FLASH, gateway, 'trial', 20, root / 'flash', '/runtime', [], method=method)
            gateway.register.assert_not_called()
            relative = dict(method, helper_path=Path(method['helper_path']).name)
            self.assertEqual(validate_native_method(relative, root)['helper_path'],
                             str(Path(method['helper_path']).resolve()))
            with self.assertRaises(ValueError):
                validate_native_method(relative)

    def test_pruner_arms_install_their_hook_events_and_host_pruner_url(self):
        expected = {'swe-pruner': {'PreToolUse': 'hook', 'SessionStart': 'session-start'},
                    'swe-pruner-task': {'PreToolUse': 'hook', 'UserPromptSubmit': 'user-prompt'}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for identifier, events in expected.items():
                with self.subTest(identifier=identifier):
                    method = self.fixture(root, identifier)
                    agent = NativeAgent(SOL, self.gateway(), 'trial', 20, root / identifier,
                                        '/runtime', [], method=method)
                    box = self.sandbox()
                    agent.ticket('first', box, agent.directory / 'ticket-00', 60)
                    agent.ticket('next historical snapshot', box, agent.directory / 'ticket-01', 60)
                    script = box.execute.call_args.args[0]
                    self.assertIn('exec resume thread-1 ', script)
                    self.assertEqual(script.count('EFFICIENCY_PRUNER_URL=' + PRUNER_URL + ' '), 1)
                    self.assertEqual((agent.home / '.codex/config.toml').read_text(),
                                     STOCK_CONFIG + '[features]\nhooks = true\n')
                    self.assertEqual((agent.directory / 'ticket-01/native-prompt.txt').read_text(),
                                     STOCK_PROMPT + 'next historical snapshot')
                    hooks = json.loads((agent.home / '.codex/hooks.json').read_text())['hooks']
                    self.assertEqual(list(hooks), list(events))
                    for event, mode in events.items():
                        entry = {'hooks': [{'type': 'command', 'timeout': 10, 'command': shlex.join([
                            NATIVE_NODE, '/efficiency-home/method/pruner-hooks.cjs', mode, identifier])}]}
                        if event == 'PreToolUse':
                            entry = {'matcher': 'Bash', **entry}
                        self.assertEqual(hooks[event], [entry])
                    self.assertEqual((agent.home / 'method/pruner-hooks.cjs').read_bytes(),
                                     Path(method['helper_path']).read_bytes())
                    launch = json.loads((agent.directory / 'ticket-01/native-launch.json').read_text())
                    self.assertEqual((launch['method']['pruner_url'], launch['method']['provider_calls']),
                                     (PRUNER_URL, False))

    def test_configured_pruner_arms_pin_the_reviewed_helper(self):
        source = Path(__file__).resolve().parents[1]
        config = json.loads((source / 'configs/compression-campaign.json').read_text())
        arms = {a['id']: a for a in config['arms'] if a['id'] in PRUNER_METHODS}
        self.assertEqual(set(arms), set(PRUNER_METHODS))
        for identifier, definition in arms.items():
            method = validate_native_method(definition, source)
            self.assertEqual(method['helper_path'], str(source / 'methods/pruner-hooks.cjs'))
            self.assertEqual((method['hook_arm'], method['integration']), (identifier, 'codex-hooks'))
            with self.assertRaises(ValueError):
                validate_native_method(dict(definition, integration='codex-pre-tool-use'), source)

    def test_changed_installed_helper_or_hook_cannot_dispatch_next_ticket(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for changed in ('method/hook-compression.cjs', '.codex/hooks.json', '.codex/config.toml'):
                with self.subTest(changed=changed):
                    gateway = self.gateway()
                    agent = NativeAgent(SOL, gateway, 'trial', 20, root / changed.split('/')[-1],
                                        '/runtime', [], method=self.fixture(root))
                    box = self.sandbox()
                    agent.ticket('first', box, agent.directory / 'ticket-00', 60)
                    (agent.home / changed).write_text('tampered')
                    with self.assertRaises(RuntimeError):
                        agent.ticket('second', box, agent.directory / 'ticket-01', 60)
                    self.assertEqual(box.execute.call_count, 1)
                    self.assertEqual(gateway.ticket_limits.call_count, 1)

    def test_rtk_missing_unreviewed_or_nonexecutable_binary_rejects_before_gateway(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            method = self.fixture(root, 'rtk')
            invalid_methods = [dict(method, rtk_path=None), dict(method, rtk_path=str(root / 'missing')),
                dict(method, rtk_sha256=None), dict(method, rtk_sha256='0' * 64),
                dict(method, version='0.50.0'), dict(method, hook_arm='off'),
                dict(method, integration='rtk-native-hook')]
            for index, invalid in enumerate(invalid_methods):
                with self.subTest(invalid=invalid):
                    gateway = self.gateway()
                    with self.assertRaises(ValueError):
                        NativeAgent(SOL, gateway, 'trial', 20, root / str(index),
                                    '/runtime', [], method=invalid)
                    gateway.register.assert_not_called()
            binary = Path(method['rtk_path'])
            original = binary.read_bytes()
            for changed, content, mode in [('tampered', b'tampered executable', 0o700),
                                            ('not-executable', original, 0o600)]:
                binary.write_bytes(content)
                binary.chmod(mode)
                gateway = self.gateway()
                with self.assertRaises(ValueError):
                    NativeAgent(SOL, gateway, 'trial', 20, root / changed, '/runtime', [], method=method)
                gateway.register.assert_not_called()
            binary.write_bytes(original)
            binary.chmod(0o700)
            relative = dict(method, helper_path=Path(method['helper_path']).name,
                            rtk_path=Path(method['rtk_path']).name)
            resolved = validate_native_method(relative, root)
            self.assertEqual(resolved['rtk_path'], str(binary.resolve()))
            self.assertEqual(resolved['hook_arm'], 'rtk-pipe')

    def test_changed_installed_rtk_binary_or_private_config_cannot_dispatch_next_ticket(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for index, change in enumerate(('binary-bytes', 'binary-missing', 'binary-mode', 'private-config')):
                with self.subTest(change=change):
                    gateway = self.gateway()
                    agent = NativeAgent(SOL, gateway, 'trial', 20, root / str(index), '/runtime', [],
                                        method=self.fixture(root, 'rtk'))
                    box = self.sandbox()
                    agent.ticket('first', box, agent.directory / 'ticket-00', 60)
                    target = agent.home / 'method/rtk'
                    if change == 'binary-bytes':
                        target.write_bytes(b'tampered')
                    elif change == 'binary-missing':
                        target.unlink()
                    elif change == 'binary-mode':
                        target.chmod(0o600)
                    else:
                        (agent.home / '.config/rtk/config.toml').write_text('[telemetry]\nenabled=true\n')
                    with self.assertRaises(RuntimeError):
                        agent.ticket('second', box, agent.directory / 'ticket-01', 60)
                    self.assertEqual(box.execute.call_count, 1)
                    self.assertEqual(gateway.ticket_limits.call_count, 1)

    def test_rtk_source_changed_during_installation_never_dispatches_a_ticket(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            method = self.fixture(root, 'rtk')
            gateway = self.gateway()
            def registered(*args):
                Path(method['rtk_path']).write_bytes(b'changed after source validation')
                return 'http://gateway/api/opaque'
            gateway.register.side_effect = registered
            with self.assertRaises(ValueError):
                NativeAgent(SOL, gateway, 'trial', 20, root / 'run', '/runtime', [], method=method)
            gateway.ticket_limits.assert_not_called()

    def test_runner_passes_admitted_manifest_method_into_every_native_trial(self):
        source = Path(__file__).resolve().parents[1]
        suite = json.loads((source / 'suites/selection.json').read_text())
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            method = self.fixture(root)
            save(root / 'preflight-summary.json', {'complete': True, 'tasks': [
                {'task_id': task['id'], 'passed': True, 'image': {}} for task in suite['tasks']]})
            ledger = CampaignLedger(root / 'master.sqlite')
            ledger.register_arm('example/wrapper-off/')
            box = Mock(workspace='/testbed')
            box.execute.return_value = {'exit_code': 0, 'stdout': 'initial-head', 'stderr': ''}
            agent = Mock(mounts=[])
            agent.ticket.side_effect = lambda *a, **k: {'agent_status': 'finished'}
            def make_agent(*args, **kwargs):
                self.assertEqual(kwargs['method'], method)
                provider = Path(args[4]) / 'provider'
                for suffix in ('request', 'response', 'receipt'):
                    save(provider / ('call.' + suffix + '.json'), {'paid': True})
                return agent
            with patch('efficiency_bench.runner.Sandbox', return_value=box), \
                 patch('efficiency_bench.native_agent.NativeAgent', side_effect=make_agent) as factory, \
                 patch('efficiency_bench.runner.instruction', return_value='offline fixture'), \
                 patch('efficiency_bench.runner.grade', return_value={'strict_success': True, 'grade_complete': True}), \
                 patch('efficiency_bench.runner.subprocess.run'), patch('efficiency_bench.runner.inventory'), \
                 patch('builtins.print'):
                records = baseline(source, root, root, SOL, concurrency=2,
                    native={'gateway': self.gateway(), 'runtime': '/offline', 'gemini_aliases': [],
                            'manifest': {'harness': 'codex', 'method': method}},
                    campaign={'ledger': ledger, 'repetition_ids': [1],
                              'owner_prefix': 'example/wrapper-off/', 'calibrated_arm_cap_usd': 80})
            self.assertEqual(factory.call_count, 14)
            self.assertEqual(agent.ticket.call_count, 22)
            self.assertEqual(len(records), 14)


if __name__ == '__main__':
    unittest.main()
