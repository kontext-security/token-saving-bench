"""Offline Docker-response fixtures; never run a container or provider."""

from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

from efficiency_bench.snapshot_handoff import (
    POLICY_ENV, SnapshotHandoff, SnapshotHandoffError, _configuration_audit,
    create_policy, load_policy)
from efficiency_bench.sandbox import Sandbox


BASE = 'sha256:' + 'a' * 64
CONFIG = {'User': '', 'Env': ['PATH=/image/bin'], 'Cmd': ['sleep', 'infinity'],
          'Entrypoint': ['/bin/bash'], 'WorkingDir': '/workspace', 'Volumes': None,
          'Labels': {'native': 'unchanged'}}


class DockerFixture:
    def __init__(self):
        self.containers = {}
        self.images = {BASE: {'Id': BASE, 'Architecture': 'amd64', 'Os': 'linux',
                             'RootFS': {'Layers': ['sha256:' + 'b' * 64]}, 'Config': CONFIG}}
        self.comments = {}
        self.calls = []
        self.commits = []
        self.commit_mode = 'success'
        self.fail_grader = False
        self.active = 0
        self.peak = 0
        self.delay = 0
        self.mutex = threading.Lock()
        self.clock_advance = None

    def container(self, number=1, name=None, image=BASE, network='efficiency-native'):
        identifier = '%064x' % number
        row = {'Id': identifier, 'Name': '/' + (name or 'efficiency-fixture-%d' % number),
               'Image': image, 'Mounts': [], 'Config': copy.deepcopy(CONFIG),
               'HostConfig': {'NetworkMode': network, 'NanoCpus': 16000000000,
                              'Memory': 17179869184, 'PidsLimit': 2048},
               'State': {'Running': True, 'Paused': False}}
        self.containers[identifier] = row
        self.containers[row['Name'].lstrip('/')] = row
        return copy.deepcopy(row)

    def _response(self, args, timeout):
        self.calls.append((list(args), timeout))
        if args[1:3] == ['image', 'inspect']:
            image = self.images.get(args[3])
            return (0, json.dumps([image]).encode(), b'') if image else (1, b'', b'No such image\n')
        if args[1] == 'inspect':
            row = self.containers.get(args[2])
            return (0, json.dumps([row]).encode(), b'') if row else (1, b'', b'No such container\n')
        if args[1] == 'pause':
            self.containers[args[2]]['State']['Paused'] = True
            return 0, args[2].encode(), b''
        if args[1] == 'history':
            return 0, json.dumps({'Comment': self.comments[args[-1]]}).encode() + b'\n', b''
        if args[1] == 'commit':
            with self.mutex:
                self.active += 1
                self.peak = max(self.peak, self.active)
            try:
                self.commits.append(list(args))
                if self.delay:
                    time.sleep(self.delay)
                comment, identifier, tag = args[3], args[4], args[5]
                if self.commit_mode != 'timeout-missing':
                    digest = 'sha256:' + hashlib.sha256(tag.encode()).hexdigest()
                    image = {'Id': digest, 'RepoTags': [tag], 'Architecture': 'amd64', 'Os': 'linux',
                             'RootFS': {'Layers': ['sha256:' + 'b' * 64, digest]},
                             'Config': copy.deepcopy(self.containers[identifier]['Config'])}
                    self.images[tag] = self.images[digest] = image
                    self.comments[digest] = comment
                if self.clock_advance:
                    self.clock_advance(timeout)
                return 0, b'deprecated warning on stdout\n' + (digest.encode() if self.commit_mode != 'timeout-missing' else b''), b'complete stderr\n'
            finally:
                with self.mutex:
                    self.active -= 1
        if args[1] == 'run':
            name = args[args.index('--name') + 1]
            network = args[args.index('--network') + 1]
            if network == 'bridge' and self.fail_grader:
                return 1, b'partial grader start\n', b'fixture failure\n'
            image = args[-3]
            row = self.container(len(self.containers) + 100, name=name, image=image, network=network)
            return 0, row['Id'].encode(), b''
        if args[1] == 'rm':
            identifier = args[-1]
            row = self.containers.pop(identifier, None)
            if row:
                self.containers.pop(row['Name'].lstrip('/'), None)
                self.containers.pop(row['Id'], None)
            return 0, b'removed\n', b''
        raise AssertionError('Unexpected fixture command: ' + repr(args))

    def run(self, args, stdout=None, stderr=None, timeout=None, check=False):
        code, out, err = self._response(args, timeout)
        if stdout is not None:
            stdout.write(out)
        if stderr is not None:
            stderr.write(err)
        if args[1] == 'commit' and self.commit_mode.startswith('timeout'):
            raise subprocess.TimeoutExpired(args, timeout)
        return types.SimpleNamespace(returncode=code)

    def command(self, args, timeout=1200):
        code, out, err = self._response(args, timeout)
        if code:
            raise subprocess.CalledProcessError(code, args, out, err)
        return out.decode()

    def grader(self, image, command):
        name = 'efficiency-grader-' + str(len(self.calls))
        row = self.container(len(self.containers) + 200, name=name, image=image, network='bridge')
        return types.SimpleNamespace(name=name)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state = self.root / 'state'
        self.state.mkdir(mode=0o700)
        self.policy = {'schema_version': 1, 'state_dir': str(self.state),
                       'deadline_epoch': time.time() + 10000, 'commit_timeout_seconds': 3600,
                       'queue_timeout_seconds': 3600, 'audit_timeout_seconds': 30}
        self.docker = DockerFixture()
        self.original = self.docker.container()

    def helper(self, number=1, **kwargs):
        original = self.original if number == 1 else self.docker.container(number)
        return SnapshotHandoff(self.policy, original, self.root / ('case-%d' % number),
                               run=self.docker.run, **kwargs)

    def test_legacy_has_no_policy_when_environment_unset(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(load_policy())

    def test_protected_policy_file_loads_without_deadline_extension(self):
        path = self.state / 'policy.json'
        path.write_text(json.dumps(self.policy))
        path.chmod(0o600)
        with patch.dict(os.environ, {POLICY_ENV: str(path)}):
            self.assertEqual(load_policy(), self.policy)

    def funded(self):
        return {'admitted': True, 'current_boot_started_at': 100,
                'current_boot_elapsed_seconds': 10, 'segment_maximum_seconds': 110,
                'runtime_seconds': 90, 'archive_margin_seconds': 10,
                'compute_cutoff_epoch': 200}

    def test_policy_creator_preserves_funded_cutoff_and_archive_margin(self):
        path = self.state / 'policy.json'
        proof = create_policy(path, state_dir=self.state, funded_runtime=self.funded(), now=150)
        self.assertEqual(proof['policy']['deadline_epoch'], 200)
        self.assertFalse(proof['deadline_extended'])
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        binding = json.loads(Path(proof['binding_path']).read_bytes())
        self.assertEqual(binding['funded_runtime']['archive_margin_seconds'], 10)
        self.assertEqual(create_policy(path, state_dir=self.state, funded_runtime=self.funded(), now=160), proof)

    def test_policy_creator_rejects_extended_unfunded_expired_or_mutated_cutoff(self):
        path = self.state / 'policy.json'
        for changed in [dict(self.funded(), compute_cutoff_epoch=201),
                        dict(self.funded(), admitted=False),
                        dict(self.funded(), allow_compute_dispatch=False)]:
            with self.assertRaises(ValueError):
                create_policy(path, state_dir=self.state, funded_runtime=changed, now=150)
        with self.assertRaises(ValueError):
            create_policy(path, state_dir=self.state, funded_runtime=self.funded(), now=201)
        proof = create_policy(path, state_dir=self.state, funded_runtime=self.funded(), now=150)
        original = path.read_bytes()
        with self.assertRaises(ValueError):
            create_policy(path, state_dir=self.state, funded_runtime=self.funded(), now=150, commit_timeout_seconds=4000)
        self.assertEqual(path.read_bytes(), original)

    def test_distinct_same_boot_policies_share_lock_without_later_cutoff(self):
        first = create_policy(self.state / 'first.json', state_dir=self.state, funded_runtime=self.funded(), now=150)
        shortened = dict(self.funded(), compute_cutoff_epoch=180, funded_compute_cutoff_epoch=200,
                         allow_compute_dispatch=True)
        second = create_policy(self.state / 'second.json', state_dir=self.state, funded_runtime=shortened, now=160)
        self.assertEqual(first['policy']['state_dir'], second['policy']['state_dir'])
        self.assertEqual(second['policy']['deadline_epoch'], 180)

    def test_readable_policy_or_state_directory_rejected(self):
        path = self.state / 'policy.json'
        path.write_text(json.dumps(self.policy))
        path.chmod(0o644)
        with patch.dict(os.environ, {POLICY_ENV: str(path)}), self.assertRaises(ValueError):
            load_policy()
        self.state.chmod(0o755)
        with self.assertRaises(ValueError):
            load_policy(self.policy)

    def test_malformed_policy_fails_closed(self):
        for key, value in [('deadline_epoch', float('nan')), ('commit_timeout_seconds', 7201),
                           ('queue_timeout_seconds', True), ('audit_timeout_seconds', 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_policy(dict(self.policy, **{key: value}))
        with self.assertRaises(ValueError):
            load_policy(dict(self.policy, new_deadline=100000000000))
        with self.assertRaises(ValueError):
            load_policy(dict(self.policy, schema_version=True))

    def test_success_preserves_full_host_streams_and_distinct_timings(self):
        helper = self.helper()
        replacement = helper.perform(self.docker.grader)
        self.assertNotIn(self.original['Id'], self.docker.containers)
        self.assertIn(replacement.name, self.docker.containers)
        self.assertEqual(len(self.docker.commits), 1)
        self.assertFalse((self.state / 'unresolved.json').exists())
        proof = json.loads((helper.directory / 'proof.json').read_text())
        self.assertTrue(proof['handoff_complete'])
        self.assertEqual(proof['latency_kind'], 'infrastructure_snapshot_handoff')
        self.assertTrue(all(key in proof for key in ('queue_seconds', 'commit_seconds', 'handoff_seconds')))
        commit = next(row for row in proof['commands'] if row['args'][1] == 'commit')
        self.assertTrue(Path(commit['stdout']['path']).read_bytes().startswith(b'deprecated warning on stdout\n'))
        self.assertEqual(Path(commit['stderr']['path']).read_bytes(), b'complete stderr\n')
        for row in proof['commands']:
            for key in ('stdout', 'stderr'):
                raw = Path(row[key]['path']).read_bytes()
                self.assertEqual(row[key]['sha256'], hashlib.sha256(raw).hexdigest())
                self.assertEqual(row[key]['bytes'], len(raw))

    def test_observed_empty_image_omissions_verify_without_rewriting_raw_metadata(self):
        self.original['Config']['Labels'] = {}
        self.docker.containers[self.original['Id']]['Config']['Labels'] = {}
        original_run = self.docker.run

        def omit_empty_image_values(args, **kwargs):
            result = original_run(args, **kwargs)
            if args[1] == 'commit':
                config = self.docker.images[args[-1]]['Config']
                for key in ('User', 'Labels', 'Volumes'):
                    config.pop(key)
            return result

        self.docker.run = omit_empty_image_values

        def matching_grader(image_id, command):
            grader = self.docker.grader(image_id, command)
            self.docker.containers[grader.name]['Config']['Labels'] = {}
            return grader

        helper = self.helper()
        helper.perform(matching_grader)
        proof = json.loads((helper.directory / 'proof.json').read_bytes())
        audit = proof['committed_image']
        self.assertTrue(audit['configuration_equivalent'])
        self.assertEqual(audit['configuration_empty_field_normalizations'], [
            {'key': 'User', 'candidate': 'omitted', 'original': ''},
            {'key': 'Labels', 'candidate': 'omitted', 'original': {}}])
        self.assertNotIn('User', audit['image']['Config'])
        self.assertNotIn('Labels', audit['image']['Config'])
        self.assertEqual(proof['original_container']['Config']['User'], '')
        self.assertEqual(proof['original_container']['Config']['Labels'], {})
        self.assertTrue(audit['history_comment_verified'])
        self.assertTrue(proof['grader_configuration_audit']['configuration_equivalent'])
        self.assertEqual(len(self.docker.commits), 1)

    def test_empty_labels_null_is_allowed_but_user_null_is_not(self):
        original = dict(CONFIG, Labels={})
        actual = dict(original, Labels=None)
        self.assertEqual(_configuration_audit(actual, original)[
            'configuration_empty_field_normalizations'], [
                {'key': 'Labels', 'candidate': 'null', 'original': {}}])
        with self.assertRaises(SnapshotHandoffError):
            _configuration_audit(dict(actual, User=None), original)

    def test_populated_user_and_label_changes_or_omissions_stay_rejected(self):
        cases = [
            (dict(CONFIG, User='root'), dict(CONFIG)),
            ({key: value for key, value in CONFIG.items() if key != 'User'}, dict(CONFIG, User='root')),
            (dict(CONFIG, User='nobody'), dict(CONFIG, User='root')),
            ({key: value for key, value in CONFIG.items() if key != 'Labels'}, dict(CONFIG)),
            (dict(CONFIG, Labels=None), dict(CONFIG)),
            (dict(CONFIG, Labels={'native': 'changed'}), dict(CONFIG)),
            (dict(CONFIG, Labels={'unexpected': 'new'}), dict(CONFIG, Labels={})),
        ]
        for actual, original in cases:
            with self.subTest(actual=actual, original=original), self.assertRaises(SnapshotHandoffError):
                _configuration_audit(actual, original)

    def test_other_configuration_fields_remain_strict(self):
        for key, value in [('Env', []), ('Cmd', ['true']), ('Entrypoint', ['/bin/sh']),
                           ('WorkingDir', '/other'), ('Volumes', {'/other': {}})]:
            with self.subTest(key=key), self.assertRaises(SnapshotHandoffError):
                _configuration_audit(dict(CONFIG, **{key: value}), CONFIG)
        for actual, original in [(None, CONFIG), ({}, None)]:
            with self.assertRaises(SnapshotHandoffError):
                _configuration_audit(actual, original)

    def test_populated_image_config_drift_retains_original_before_history_or_grader(self):
        original_run = self.docker.run

        def image_drift(args, **kwargs):
            result = original_run(args, **kwargs)
            if args[1] == 'commit':
                self.docker.images[args[-1]]['Config']['User'] = 'root'
            return result

        self.docker.run = image_drift
        helper = self.helper()
        with self.assertRaises(SnapshotHandoffError):
            helper.perform(self.docker.grader)
        self.assertIn(self.original['Id'], self.docker.containers)
        self.assertTrue(helper.marker.exists())
        self.assertFalse(any(args[1] in ('history', 'rm') for args, _ in self.docker.calls))

    def test_fresh_grader_config_drift_retains_original_and_image(self):
        def drifted_grader(image_id, command):
            grader = self.docker.grader(image_id, command)
            self.docker.containers[grader.name]['Config']['Labels'] = {'native': 'changed'}
            return grader

        helper = self.helper()
        with self.assertRaises(SnapshotHandoffError):
            helper.perform(drifted_grader)
        self.assertIn(self.original['Id'], self.docker.containers)
        self.assertTrue(helper.marker.exists())
        self.assertIn(helper.image_id, self.docker.images)
        self.assertFalse(any(args[1] == 'rm' for args, _ in self.docker.calls))

    def test_timeout_with_complete_exact_tag_audits_without_recommit(self):
        self.docker.commit_mode = 'timeout-complete'
        helper = self.helper()
        helper.perform(self.docker.grader)
        proof = json.loads((helper.directory / 'proof.json').read_text())
        self.assertFalse(proof['commit_client_completed'])
        self.assertTrue(proof['handoff_complete'])
        self.assertEqual(len(self.docker.commits), 1)
        self.assertTrue(next(row for row in proof['commands'] if row['args'][1] == 'commit')['timed_out'])

    def test_same_helper_instance_cannot_commit_twice(self):
        helper = self.helper()
        helper.perform(self.docker.grader)
        calls = len(self.docker.calls)
        with self.assertRaises(SnapshotHandoffError):
            helper.perform(self.docker.grader)
        self.assertEqual(len(self.docker.calls), calls)
        self.assertEqual(len(self.docker.commits), 1)

    def test_unfinished_daemon_commit_retains_paused_original_and_marker(self):
        self.docker.commit_mode = 'timeout-missing'
        helper = self.helper()
        with self.assertRaises(SnapshotHandoffError):
            helper.perform(self.docker.grader)
        self.assertTrue(self.docker.containers[self.original['Id']]['State']['Paused'])
        self.assertTrue((self.state / 'unresolved.json').exists())
        self.assertFalse(any(args[1] == 'rm' for args, _ in self.docker.calls))
        self.assertEqual(len(self.docker.commits), 1)

    def test_pending_missing_tag_blocks_another_snapshot_commit(self):
        self.docker.commit_mode = 'timeout-missing'
        first = self.helper()
        with self.assertRaises(SnapshotHandoffError):
            first.perform(self.docker.grader)
        self.docker.commit_mode = 'success'
        second = self.helper(2)
        with self.assertRaises(SnapshotHandoffError):
            second.perform(self.docker.grader)
        self.assertEqual(len(self.docker.commits), 1)
        self.assertTrue((self.state / 'unresolved.json').exists())

    def test_later_complete_tag_unblocks_only_snapshots_not_previous_grade(self):
        self.docker.commit_mode = 'timeout-missing'
        first = self.helper()
        with self.assertRaises(SnapshotHandoffError):
            first.perform(self.docker.grader)
        # Simulate the same daemon operation finishing after its client died.
        old_command = self.docker.commits[0]
        self.docker.commit_mode = 'success'
        self.docker._response(old_command, 1)
        self.docker.commits.pop()  # Completion is fixture state, not another dispatch.
        second = self.helper(2)
        second.perform(self.docker.grader)
        audit = json.loads((first.directory / 'commit-reconciled.json').read_text())
        self.assertFalse(audit['native_grade_completed'])
        self.assertFalse(audit['paid_attempt_replayed'])
        self.assertIn(self.original['Id'], self.docker.containers)
        self.assertEqual(len(self.docker.commits), 2)

    def test_changed_tag_provenance_blocks_new_commits(self):
        self.docker.fail_grader = False
        first = self.helper()
        def failed_grader(*args):
            raise RuntimeError('constructor failed')
        with self.assertRaises(SnapshotHandoffError):
            first.perform(failed_grader)
        self.docker.comments[first.image_id] = 'unrelated image'
        with self.assertRaises(SnapshotHandoffError):
            self.helper(2).perform(self.docker.grader)
        self.assertEqual(len(self.docker.commits), 1)
        self.assertIn(self.original['Id'], self.docker.containers)

    def test_source_identity_change_rejected_before_commit(self):
        helper = self.helper()
        self.docker.containers[self.original['Id']]['Config']['Env'] = ['PATH=/different']
        with self.assertRaises(SnapshotHandoffError):
            helper.perform(self.docker.grader)
        self.assertFalse(self.docker.commits)

    def test_grader_resource_change_preserves_original_after_commit(self):
        helper = self.helper()
        def wrong_grader(image, command):
            replacement = self.docker.grader(image, command)
            self.docker.containers[replacement.name]['HostConfig']['PidsLimit'] = 32768
            return replacement
        with self.assertRaises(SnapshotHandoffError):
            helper.perform(wrong_grader)
        self.assertIn(self.original['Id'], self.docker.containers)
        self.assertIn(helper.image_id, self.docker.images)
        self.assertFalse(any(args[1] == 'rm' for args, _ in self.docker.calls))

    def test_every_command_is_bounded_by_original_absolute_deadline(self):
        current = [100.0]
        self.policy['deadline_epoch'] = 105
        helper = self.helper(clock=lambda: current[0])
        self.docker.clock_advance = lambda bound: current.__setitem__(0, current[0] + bound)
        with self.assertRaises(SnapshotHandoffError):
            helper.perform(self.docker.grader)
        commit = next((args, bound) for args, bound in self.docker.calls if args[1] == 'commit')
        self.assertEqual(commit[1], 5)
        self.assertTrue(all(bound <= 5 for _, bound in self.docker.calls))
        self.assertTrue((self.state / 'unresolved.json').exists())
        self.assertIn(self.original['Id'], self.docker.containers)

    def test_expired_funding_never_dispatches_even_inspection(self):
        self.policy['deadline_epoch'] = 100
        helper = self.helper(clock=lambda: 101)
        with self.assertRaises(SnapshotHandoffError):
            helper.perform(self.docker.grader)
        self.assertFalse(self.docker.calls)

    def test_host_flock_serializes_concurrent_snapshot_operations(self):
        helpers = [self.helper(number) for number in (1, 2, 3)]
        self.docker.delay = 0.05
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda helper: helper.perform(self.docker.grader), helpers))
        self.assertEqual(len(results), 3)
        self.assertEqual(self.docker.peak, 1)
        self.assertGreater(sum(json.loads((h.directory / 'proof.json').read_text())['queue_seconds'] for h in helpers), 0.05)

    def test_queue_wait_is_bounded_and_does_not_commit_or_delete(self):
        current = [100.0]
        self.policy.update(deadline_epoch=102, queue_timeout_seconds=1)
        helper = self.helper(clock=lambda: current[0], sleep=lambda seconds: current.__setitem__(0, current[0] + seconds))
        lock = self.state / 'commit.lock'
        lock.touch(mode=0o600)
        with lock.open('r+') as held:
            fcntl.flock(held.fileno(), fcntl.LOCK_EX)
            with self.assertRaises(SnapshotHandoffError):
                helper.perform(self.docker.grader)
        self.assertFalse(self.docker.commits)
        self.assertFalse(any(args[1] == 'rm' for args, _ in self.docker.calls))
        self.assertTrue(self.docker.containers[self.original['Id']]['State']['Paused'])

    def test_sandbox_legacy_path_is_still_used_without_opt_in(self):
        def legacy(args, **kwargs):
            if args[1] == 'inspect':
                return '[]'
            if args[1] == 'commit':
                return 'sha256:legacy'
            return 'legacy'
        with patch.dict(os.environ, {}, clear=True), patch('efficiency_bench.sandbox.command', side_effect=legacy) as command, patch('efficiency_bench.sandbox.subprocess.run'):
            box = Sandbox(BASE, '/workspace', 16, 16384, self.root / 'legacy', pids_limit=32768)
            box.grading_network()
            box.stop()
        self.assertEqual(sum(call.args[0][1] == 'commit' for call in command.call_args_list), 1)
        self.assertFalse((self.state / 'unresolved.json').exists())
        self.assertTrue(box._grading)

    def test_opt_in_sandbox_failure_withholds_destructive_finally_cleanup(self):
        with patch('efficiency_bench.sandbox.command', side_effect=self.docker.command), patch('efficiency_bench.snapshot_handoff.subprocess.run', side_effect=self.docker.run):
            box = Sandbox(BASE, '/workspace', 16, 16384, self.root / 'sandbox', snapshot_policy=self.policy)
            original = box.name
            self.docker.commit_mode = 'timeout-missing'
            with self.assertRaises(SnapshotHandoffError):
                box.grading_network()
            box.stop()
        self.assertIn(original, self.docker.containers)
        self.assertTrue((box.log_dir / 'snapshot-handoff-preserved.json').exists())
        self.assertFalse(any(args[1] == 'rm' for args, _ in self.docker.calls))

    def test_successful_opt_in_keeps_grader_resources_and_commands_unchanged(self):
        with patch('efficiency_bench.sandbox.command', side_effect=self.docker.command), patch('efficiency_bench.snapshot_handoff.subprocess.run', side_effect=self.docker.run):
            box = Sandbox(BASE, '/workspace', 16, 16384, self.root / 'sandbox', pids_limit=32768, snapshot_policy=self.policy)
            box.grading_network()
        launches = [args for args, _ in self.docker.calls if args[1] == 'run']
        self.assertEqual(len(launches), 2)
        for args in launches:
            for option, value in [('--cpus', '16'), ('--memory', '16384m'), ('--memory-swap', '16384m'), ('--pids-limit', '32768')]:
                self.assertEqual(args[args.index(option) + 1], value)
            self.assertEqual(args[-2:], ['-c', 'sleep infinity'])
        self.assertEqual(launches[1][launches[1].index('--network') + 1], 'bridge')
        self.assertTrue(box._grading)
        self.assertFalse(box._snapshot_preserve)

    def test_grader_launch_failure_keeps_original_and_committed_image(self):
        with patch('efficiency_bench.sandbox.command', side_effect=self.docker.command), patch('efficiency_bench.snapshot_handoff.subprocess.run', side_effect=self.docker.run):
            box = Sandbox(BASE, '/workspace', 16, 16384, self.root / 'sandbox', snapshot_policy=self.policy)
            original = box.name
            self.docker.fail_grader = True
            with self.assertRaises(SnapshotHandoffError):
                box.grading_network()
            box.stop()
        self.assertIn(original, self.docker.containers)
        self.assertEqual(len(box._temporary_images), 1)
        self.assertIn(box._temporary_images[0], self.docker.images)
        self.assertFalse(any(args[1] == 'rm' for args, _ in self.docker.calls))


if __name__ == '__main__':
    unittest.main()
