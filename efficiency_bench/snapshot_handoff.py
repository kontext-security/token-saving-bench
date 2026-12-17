"""Opt-in, host-only Docker filesystem handoff; no agent or grading changes.

A timed-out Docker client does not prove its daemon operation stopped. The
private unresolved marker therefore survives failures, and a later caller may
clear it only after auditing the exact tagged image and commit provenance.
"""

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import time
import uuid

from .artifacts import save
from .campaign_phase import funded_cutoff


POLICY_ENV = 'EFFICIENCY_SNAPSHOT_HANDOFF_POLICY'
_DIGEST = re.compile(r'^sha256:[0-9a-f]{64}$')
_CONTAINER = re.compile(r'^[0-9a-f]{64}$')
_CONFIG_KEYS = ('User', 'Env', 'Cmd', 'Entrypoint', 'WorkingDir', 'Volumes', 'Labels')


class SnapshotHandoffError(RuntimeError):
    """The original filesystem must remain available for audited recovery."""


def _configuration_audit(candidate, original):
    """Compare native fields, recording only Docker's observed empty omissions.

    Docker29 image inspection can omit an empty User and empty/null Labels.
    Those two representations have the same native meaning as the source
    container's explicit empty values. Populated values and every other field
    retain the existing strict comparison; raw inspection records are untouched.
    """
    if not isinstance(candidate, dict) or not isinstance(original, dict):
        raise SnapshotHandoffError('Native container configuration is unavailable')
    normalizations = []
    for key in _CONFIG_KEYS:
        actual, expected = candidate.get(key), original.get(key)
        if key == 'User' and key not in candidate and expected == '':
            normalizations.append({'key': key, 'candidate': 'omitted', 'original': ''})
        elif key == 'Labels' and actual is None and expected == {}:
            normalizations.append({'key': key,
                'candidate': 'omitted' if key not in candidate else 'null', 'original': {}})
        elif actual != expected:
            raise SnapshotHandoffError('Native container configuration changed: ' + key)
    return {'configuration_equivalent': True,
            'configuration_empty_field_normalizations': normalizations}


def _number(value, key, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(key + ' must be a finite positive number')
    if not math.isfinite(value) or value <= 0 or (maximum is not None and value > maximum):
        raise ValueError(key + ' exceeds its permitted positive bound')
    return float(value)


def _private(path, directory=False):
    path = Path(path)
    metadata = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if path.is_symlink() or not expected(metadata.st_mode):
        raise ValueError('Snapshot controller path must have its expected real type')
    if metadata.st_uid not in (0, os.geteuid()) or metadata.st_mode & 0o077:
        raise ValueError('Snapshot controller paths must be owner-only and controller-owned')
    return path


def load_policy(value=None):
    """Explicit constructor policy, or an owner-only controller JSON file.

    The caller binds deadline_epoch to the previously funded absolute cutoff;
    this helper never computes a replacement deadline or extends it.
    """
    if value is None:
        configured = os.environ.get(POLICY_ENV)
        if not configured:
            return None
        path = Path(configured)
        if not path.is_absolute():
            raise ValueError('Snapshot controller policy must be an absolute path')
        _private(path.parent, directory=True)
        value = json.loads(_private(path).read_bytes())
    if (not isinstance(value, dict) or isinstance(value.get('schema_version'), bool)
            or value.get('schema_version') != 1):
        raise ValueError('Unknown snapshot handoff policy schema')
    allowed = {'schema_version', 'state_dir', 'deadline_epoch', 'commit_timeout_seconds',
               'queue_timeout_seconds', 'audit_timeout_seconds'}
    if set(value) != allowed:
        raise ValueError('Snapshot handoff policy has missing or unknown fields')
    result = dict(value)
    path = Path(result['state_dir'])
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError('Snapshot state directory must be an absolute controller path')
    _private(path, directory=True)
    result['state_dir'] = str(path)
    for key, maximum in [('deadline_epoch', None), ('commit_timeout_seconds', 7200),
                         ('queue_timeout_seconds', 7200), ('audit_timeout_seconds', 120)]:
        result[key] = _number(result[key], key, maximum)
    return result


def _hash(path):
    raw = Path(path).read_bytes()
    return {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def _write(path, document):
    save(path, document)
    Path(path).chmod(0o600)


def create_policy(policy_path, *, state_dir, funded_runtime, commit_timeout_seconds=3600,
                  queue_timeout_seconds=3600, audit_timeout_seconds=30, now=None):
    """Write a private immutable policy using an existing valid funded plan.

    Every phase can have a distinct policy file while using the same state_dir
    and host lock. An existing file can be reused byte-for-byte, never extended
    or overwritten. No boot funding, model time or archive allowance is added.
    """
    funded = funded_cutoff(funded_runtime)
    if funded_runtime.get('allow_compute_dispatch', funded_runtime.get('admitted')) is not True:
        raise ValueError('Snapshot infrastructure requires admitted existing compute funding')
    cutoff = funded['compute_cutoff_epoch']
    if 'funded_compute_cutoff_epoch' in funded_runtime:
        cutoff = min(cutoff, _number(funded_runtime['funded_compute_cutoff_epoch'],
                                     'funded_compute_cutoff_epoch'))
    current = time.time() if now is None else _number(now, 'now')
    if current >= cutoff:
        raise ValueError('Existing funded compute cutoff has expired')
    policy_path, state_dir = Path(policy_path), Path(state_dir)
    if (not policy_path.is_absolute() or not state_dir.is_absolute()
            or '..' in policy_path.parts or '..' in state_dir.parts):
        raise ValueError('Snapshot policy/state require absolute safe controller paths')
    policy_path.parent.mkdir(mode=0o700, exist_ok=True)
    state_dir.mkdir(mode=0o700, exist_ok=True)
    _private(policy_path.parent, directory=True)
    _private(state_dir, directory=True)
    policy = load_policy({'schema_version': 1, 'state_dir': str(state_dir),
        'deadline_epoch': cutoff, 'commit_timeout_seconds': commit_timeout_seconds,
        'queue_timeout_seconds': queue_timeout_seconds, 'audit_timeout_seconds': audit_timeout_seconds})
    payload = (json.dumps(policy, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    try:
        descriptor = os.open(str(policy_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        if _private(policy_path).read_bytes() != payload:
            raise ValueError('Existing snapshot policy is immutable; deadline/limits may not change')
    else:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    digest = hashlib.sha256(payload).hexdigest()
    binding = {'schema_version': 1, 'policy_path': str(policy_path), 'policy_sha256': digest,
               'funded_runtime': funded_runtime, 'funded_compute_cutoff_epoch': cutoff,
               'same_serialization_state_dir': str(state_dir), 'deadline_extended': False}
    binding_path = policy_path.with_name(policy_path.name + '.binding.json')
    if binding_path.exists():
        if json.loads(_private(binding_path).read_bytes()) != binding:
            raise ValueError('Existing snapshot policy funding binding changed')
    else:
        _write(binding_path, binding)
    return {'policy_path': str(policy_path), 'policy_sha256': digest, 'policy': policy,
            'binding_path': str(binding_path), 'binding_sha256': _hash(binding_path)['sha256'],
            'deadline_extended': False}


class SnapshotHandoff:
    """Freeze, serialize, audit and hand off one exact existing container.

    ``create_grader(image_id, host_command)`` must use the same Sandbox launch
    options as the legacy handoff. Its host commands use this helper's remaining
    absolute deadline and are retained in the same infrastructure audit.
    """

    def __init__(self, policy, metadata, log_dir, *, run=None, clock=None, sleep=None):
        self.policy = load_policy(policy)
        if self.policy is None:
            raise ValueError('Snapshot handoff requires an explicit policy')
        self.original = dict(metadata)
        identifier = self.original.get('Id', '')
        if not _CONTAINER.fullmatch(identifier) or not _DIGEST.fullmatch(self.original.get('Image', '')):
            raise ValueError('Snapshot source must have exact Docker container and image IDs')
        self.run = run or subprocess.run
        self.clock = clock or time.time
        self.sleep = sleep or time.sleep
        self.directory = Path(log_dir) / 'snapshot-handoff'
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.directory.chmod(0o700)
        self.state = Path(self.policy['state_dir'])
        self.marker = self.state / 'unresolved.json'
        self.image_id = None
        self.commands = []
        self._performed = False
        self.operation = uuid.uuid4().hex
        self.tag = 'efficiency-handoff-' + identifier + ':' + self.operation
        self.comment = 'efficiency snapshot operation=' + self.operation + ' container=' + identifier
        self.proof = {'schema_version': 1, 'operation': self.operation, 'original_container': self.original,
                      'tag': self.tag, 'comment': self.comment, 'policy': self.policy,
                      'started_at': self.clock(), 'agent_or_grader_commands_changed': False,
                      'latency_kind': 'infrastructure_snapshot_handoff', 'commands': self.commands,
                      'handoff_complete': False, 'preserve_original_container': True,
                      'snapshot_commit_replayed': False}
        candidate = Path(log_dir).parent / 'candidate.patch'
        if candidate.is_file():
            self.proof['candidate_patch'] = {'path': str(candidate), **_hash(candidate)}
        self._proof()

    def _proof(self):
        _write(self.directory / 'proof.json', self.proof)

    def remaining(self, cap):
        remaining = self.policy['deadline_epoch'] - self.clock()
        if remaining <= 0:
            raise SnapshotHandoffError('Funded snapshot deadline expired; original retained')
        return min(float(cap), remaining)

    def command(self, args, timeout=None):
        """Retain all host stdout/stderr bytes, including failed/timed-out calls."""
        cap = timeout if timeout is not None else self.policy['audit_timeout_seconds']
        bound = self.remaining(cap)
        index = len(self.commands)
        prefix = self.directory / ('command-%03d' % index)
        row = {'args': list(args), 'started_at': self.clock(), 'timeout_seconds': bound,
               'exit_code': None, 'timed_out': False}
        self.commands.append(row)
        error = None
        with prefix.with_suffix('.stdout.bin').open('wb') as out, prefix.with_suffix('.stderr.bin').open('wb') as err:
            try:
                result = self.run(args, stdout=out, stderr=err, timeout=bound, check=False)
                row['exit_code'] = result.returncode
                if result.returncode:
                    error = subprocess.CalledProcessError(result.returncode, args)
            except BaseException as exc:
                row['timed_out'] = isinstance(exc, subprocess.TimeoutExpired)
                row['error_type'] = type(exc).__name__
                error = exc
        for suffix, key in [('.stdout.bin', 'stdout'), ('.stderr.bin', 'stderr')]:
            path = prefix.with_suffix(suffix)
            path.chmod(0o600)
            row[key] = {'path': str(path), **_hash(path)}
        row.update(finished_at=self.clock(), wall_seconds=max(0, self.clock() - row['started_at']))
        _write(prefix.with_suffix('.json'), row)
        self._proof()
        if error:
            raise error
        return prefix.with_suffix('.stdout.bin').read_bytes().decode('utf-8')

    def _inspect(self, subject, image=False):
        args = ['docker', 'image', 'inspect', subject] if image else ['docker', 'inspect', subject]
        rows = json.loads(self.command(args))
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            raise SnapshotHandoffError('Docker inspection did not identify one exact object')
        return rows[0]

    def _same_original(self, actual):
        for key in ('Id', 'Name', 'Image', 'Mounts', 'Config', 'HostConfig'):
            if actual.get(key) != self.original.get(key):
                raise SnapshotHandoffError('Original container identity, config or mounts changed')

    def _freeze(self):
        actual = self._inspect(self.original['Id'])
        self._same_original(actual)
        state = actual.get('State', {})
        if state.get('Running') and not state.get('Paused'):
            self.command(['docker', 'pause', self.original['Id']])
        frozen = self._inspect(self.original['Id'])
        self._same_original(frozen)
        if frozen.get('State', {}).get('Running') and not frozen.get('State', {}).get('Paused'):
            raise SnapshotHandoffError('Completed agent filesystem could not be frozen')
        self.proof.update(frozen_container=frozen, frozen_at=self.clock())
        self._proof()

    def _image_audit(self, intent):
        image = self._inspect(intent['tag'], image=True)
        if not _DIGEST.fullmatch(image.get('Id', '')) or intent['tag'] not in image.get('RepoTags', []):
            raise SnapshotHandoffError('Committed image does not retain its unique requested tag')
        base_layers = intent['base_image']['RootFS']['Layers']
        layers = image.get('RootFS', {}).get('Layers')
        if not isinstance(layers, list) or layers[:len(base_layers)] != base_layers:
            raise SnapshotHandoffError('Committed image does not descend from the exact base layers')
        if image.get('Architecture') != intent['base_image'].get('Architecture') or image.get('Os') != intent['base_image'].get('Os'):
            raise SnapshotHandoffError('Committed image architecture changed')
        config_audit = _configuration_audit(image.get('Config'), intent['original_container']['Config'])
        history = self.command(['docker', 'history', '--no-trunc', '--format', '{{json .}}', image['Id']])
        first = json.loads(history.splitlines()[0]) if history.splitlines() else {}
        if first.get('Comment') != intent['comment']:
            raise SnapshotHandoffError('Committed image lacks exact operation/container provenance')
        return {'image': image, 'image_id': image['Id'], 'history_comment_verified': True,
                'audited_at': self.clock(), 'unique_tag_verified': True, **config_audit}

    def _grader_audit(self, actual, image_id):
        if (actual.get('Id') == self.original['Id'] or not _CONTAINER.fullmatch(actual.get('Id', ''))
                or actual.get('Image') != image_id
                or actual.get('HostConfig', {}).get('NetworkMode') != 'bridge'):
            raise SnapshotHandoffError('Replacement grader identity/image/network was not verified')
        for key in ('NanoCpus', 'Memory', 'MemorySwap', 'PidsLimit', 'SecurityOpt'):
            if actual.get('HostConfig', {}).get(key) != self.original.get('HostConfig', {}).get(key):
                raise SnapshotHandoffError('Replacement grader changed original native resources/security')
        return {'native_resources_security_verified': True,
                **_configuration_audit(actual.get('Config'), self.original.get('Config'))}

    def _audit_pending(self):
        if not self.marker.exists():
            return
        marker = json.loads(_private(self.marker).read_bytes())
        intent_path = Path(marker['intent_path'])
        intent = json.loads(_private(intent_path).read_bytes())
        if (_hash(intent_path)['sha256'] != marker['intent_sha256']
                or intent.get('operation') != marker.get('operation')
                or not _CONTAINER.fullmatch(intent.get('original_container', {}).get('Id', ''))):
            raise SnapshotHandoffError('Unresolved snapshot marker/provenance changed')
        audit = self._image_audit(intent)
        # Audit completion permits other snapshot operations, not model replay,
        # rescoring, original cleanup, or a claim of completed native grading.
        _write(intent_path.parent / 'commit-reconciled.json', {
            **audit, 'original_container_preserved': True, 'paid_attempt_replayed': False,
            'native_grade_completed': False, 'resolved_by_operation': self.operation})
        self.proof.setdefault('prior_commits_reconciled', []).append(marker['operation'])
        self.marker.unlink()
        self._proof()

    def _acquire(self, handle):
        start = self.clock()
        end = min(start + self.policy['queue_timeout_seconds'], self.policy['deadline_epoch'])
        while True:
            if self.clock() >= end:
                self.proof['queue_seconds'] = max(0, self.clock() - start)
                raise SnapshotHandoffError('Snapshot queue deadline expired; original retained')
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.proof['queue_seconds'] = max(0, self.clock() - start)
                self._proof()
                return
            except BlockingIOError:
                self.sleep(min(0.05, end - self.clock()))

    def perform(self, create_grader):
        if self._performed:
            raise SnapshotHandoffError('Snapshot operation was already attempted; never dispatch another commit')
        self._performed = True
        descriptor = None
        try:
            self.remaining(self.policy['audit_timeout_seconds'])
            self._freeze()
            lock_path = self.state / 'commit.lock'
            descriptor = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            _private(lock_path)
            with os.fdopen(descriptor, 'r+') as handle:
                descriptor = None
                self._acquire(handle)
                try:
                    self._audit_pending()
                    base = self._inspect(self.original['Image'], image=True)
                    if base.get('Id') != self.original['Image'] or not isinstance(base.get('RootFS', {}).get('Layers'), list):
                        raise SnapshotHandoffError('Exact original base image/layer ancestry unavailable')
                    intent = {'schema_version': 1, 'operation': self.operation, 'tag': self.tag,
                              'comment': self.comment, 'original_container': self.original,
                              'base_image': base, 'frozen_container': self.proof['frozen_container'],
                              'created_at': self.clock(), 'funded_deadline_epoch': self.policy['deadline_epoch']}
                    intent_path = self.directory / 'intent.json'
                    _write(intent_path, intent)
                    _write(self.marker, {'operation': self.operation, 'intent_path': str(intent_path.resolve()),
                                         'intent_sha256': _hash(intent_path)['sha256']})
                    commit_started = self.clock()
                    try:
                        self.command(['docker', 'commit', '--message', self.comment,
                                      self.original['Id'], self.tag], self.policy['commit_timeout_seconds'])
                        self.proof['commit_client_completed'] = True
                    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                        # Never issue another commit after an ambiguous client
                        # failure. Audit the same unique operation instead.
                        self.proof['commit_client_completed'] = False
                    self.proof['commit_seconds'] = max(0, self.clock() - commit_started)
                    audit = self._image_audit(intent)
                    self.image_id = audit['image_id']
                    self.proof['committed_image'] = audit
                    _write(self.directory / 'commit-complete.json', audit)
                    handoff_started = self.clock()
                    self.remaining(self.policy['audit_timeout_seconds'])
                    replacement = create_grader(self.image_id, self.command)
                    actual = self._inspect(replacement.name)
                    self.proof['grader_configuration_audit'] = self._grader_audit(actual, self.image_id)
                    self.proof['grader_container'] = actual
                    self.proof['original_delete_dispatched'] = True
                    self.command(['docker', 'rm', '--force', self.original['Id']])
                    self.proof['original_delete_client_completed'] = True
                    self.marker.unlink()
                    self.proof.update(handoff_complete=True, preserve_original_container=False,
                        handoff_seconds=max(0, self.clock() - handoff_started), finished_at=self.clock())
                    self._proof()
                    return replacement
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except BaseException as error:
            self.proof.update(handoff_complete=False, preserve_original_container=True,
                preserve_committed_image=True, error_type=type(error).__name__,
                error=str(error)[:1000], finished_at=self.clock(),
                original_container_presence_not_assumed=bool(self.proof.get('original_delete_dispatched')),
                unresolved_commit_marker_retained=self.marker.exists())
            self._proof()
            raise SnapshotHandoffError('Snapshot handoff unresolved; original container/images retained: '
                                       + type(error).__name__) from error
        finally:
            if descriptor is not None:
                os.close(descriptor)
