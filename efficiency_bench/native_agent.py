"""Run pinned, unmodified Codex/Gemini CLIs, preserving native sessions."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import time

from .artifacts import save
from .providers import ASTRA, OPENAI_MODELS, SOL, FLASH


VERSIONS = {SOL: ('codex', '0.162.0'), ASTRA: ('codex', '0.162.0'), FLASH: ('gemini', '0.63.0')}
HOOK_METHODS = {'wrapper-off': 'off', 'rtk': 'rtk-pipe',
                'swe-pruner': 'swe-pruner', 'swe-pruner-task': 'swe-pruner-task'}
HOOK_EVENTS = {'swe-pruner': ('PreToolUse', 'SessionStart'),
               'swe-pruner-task': ('PreToolUse', 'UserPromptSubmit')}
HOOK_MODES = {'PreToolUse': 'hook', 'SessionStart': 'session-start', 'UserPromptSubmit': 'user-prompt'}
PRUNER_METHODS = ('swe-pruner', 'swe-pruner-task')
# The VM host's pruner server (efficiency_bench/pruner_server.py) on the native bridge.
PRUNER_URL = 'http://172.30.0.1:8790'
CAVEMAN_VERSION = '3.2.0'
CAVEMAN_COMMIT = 'e20f07e8152a0c0360f58c09e79d30ac94329991'
CAVEMAN_SKILL_SHA256 = '415d43518f2b1a9498c15a445d4657117b129ee5e81b19454ce348439cc6672b'
NATIVE_NODE = '/opt/native-runtime/bin/node'
RTK_VERSION = '0.51.0'
NATIVE_RTK = '/efficiency-home/method/rtk'
RTK_CONFIG = '[telemetry]\nenabled = false\nconsent_given = false\n'


def validate_native_method(method, source_root=None):
    """Resolve an explicitly pinned, provider-free integration before admission.

    Baseline deliberately has no integration metadata, extra files, hooks or
    prompt additions. Configured hashes identify reviewed helper/skill bytes;
    this function does not make an arm ready or substitute another mechanism.
    """
    if method is None or isinstance(method, dict) and method.get('id') == 'baseline':
        return None
    if not isinstance(method, dict):
        raise ValueError('Native method must be a configured arm object')
    result = dict(method)
    identifier = result.get('id')
    if identifier in HOOK_METHODS:
        shared = _hook_helper(identifier) == 'hook-compression.cjs'
        integration = 'codex-pre-tool-use' if shared else 'codex-hooks'
        if result.get('integration') != integration or not result.get('version'):
            raise ValueError('Hook method requires a reviewed version and native integration')
        if result.get('hook_arm', HOOK_METHODS[identifier]) != HOOK_METHODS[identifier]:
            raise ValueError('Hook mode must match the admitted method')
        if identifier == 'rtk' and result.get('version') != RTK_VERSION:
            raise ValueError('RTK pipe adapter requires the reviewed 0.51.0 binary')
        result['hook_arm'] = HOOK_METHODS[identifier]
        path_field, hash_field = 'helper_path', 'helper_sha256'
    elif identifier == 'caveman-skill':
        if (result.get('integration') != 'codex-skill'
                or result.get('version') != CAVEMAN_VERSION
                or result.get('commit') != CAVEMAN_COMMIT
                or result.get('skill_sha256') != CAVEMAN_SKILL_SHA256):
            raise ValueError('Caveman requires the pinned shipped skill integration')
        path_field, hash_field = 'skill_path', 'skill_sha256'
    else:
        raise ValueError('Native method has no reviewed hook or skill integration')
    assets = [(path_field, hash_field, False)]
    if identifier == 'rtk':
        assets.append(('rtk_path', 'rtk_sha256', True))
    for path_field, hash_field, executable in assets:
        configured_path, expected = result.get(path_field), result.get(hash_field)
        if not isinstance(configured_path, str) or not configured_path:
            raise ValueError('Native method source path is missing')
        if not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{64}', expected):
            raise ValueError('Native method source SHA256 is missing or invalid')
        path = Path(configured_path)
        if not path.is_absolute():
            if source_root is None:
                raise ValueError('Native method source path has not been resolved')
            path = Path(source_root) / path
        try:
            path = path.resolve(strict=True)
            valid = path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected
            if executable:
                valid = valid and bool(path.stat().st_mode & 0o111)
        except OSError:
            valid = False
        if not valid:
            raise ValueError('Native method source differs from its reviewed SHA256 or required executable mode')
        result[path_field] = str(path)
    return result


def _hook_helper(identifier):
    if identifier in PRUNER_METHODS:
        return 'pruner-hooks.cjs'
    return 'hook-compression.cjs'


def session_id(events, model):
    for line in events.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if model in OPENAI_MODELS and row.get('type') == 'thread.started':
            return row.get('thread_id')
        if model == FLASH and row.get('type') == 'init':
            return row.get('session_id')
    return None


def final_text(events):
    """Codex's last agent message (what a reviewing user reads), or ''."""
    text = ''
    for line in events.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        item = row.get('item') if isinstance(row, dict) else None
        if row.get('type') == 'item.completed' and isinstance(item, dict) and item.get('type') == 'agent_message':
            text = item.get('text') or ''
    return text


class NativeAgent:
    def __init__(self, model, gateway, owner, cap, directory, runtime, gemini_aliases, method=None, workday=None):
        self.method = validate_native_method(method)
        if self.method is not None and model not in OPENAI_MODELS:
            raise ValueError('Reviewed native methods require pinned Codex with an OpenAI model')
        self.method_files = {}
        self.method_mounts = []
        self.method_executables = set()
        self.model, self.runtime = model, Path(runtime)
        self.gateway = gateway
        self.directory = Path(directory)
        self.home = self.directory / 'native-home'
        self.home.mkdir(parents=True, exist_ok=True)
        self.session = None
        if workday is not None and model not in OPENAI_MODELS:
            raise ValueError('Long sessions run through pinned Codex only')
        # Long-session regime (efficiency_bench/session_user.py): idle gaps and a reviewing user.
        self.workday, self.last_finished, self.current_base = workday, None, None
        self.current_criteria = None  # The ticket's acceptance criteria, shown to the reviewer.
        self.owner, self.cap = owner, cap
        endpoint = gateway.register(owner, cap, self.directory / 'provider')
        self.endpoint = endpoint
        if model in OPENAI_MODELS:
            config = ('model = "' + model + '"\nmodel_provider = "capture"\n'
                      'model_reasoning_effort = "medium"\nweb_search = "disabled"\n'
                      '[model_providers.capture]\nname = "OpenAI direct, captured transport"\n'
                      'base_url = "' + endpoint + '/v1"\nwire_api = "responses"\n'
                      'env_key = "CODEX_API_KEY"\nrequires_openai_auth = false\n'
                      'supports_websockets = false\nrequest_max_retries = 0\nstream_max_retries = 0\n')
            if self.method is not None and self.method['id'] in HOOK_METHODS:
                config += '[features]\nhooks = true\n'
            target = self.home / '.codex/config.toml'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(config)
        else:
            # Pin built-in helper/compaction aliases to the authorised model too.
            # This is supported CLI configuration, not a modified agent loop.
            settings = {'security': {'auth': {'selectedType': 'vertex-ai'}},
                        'general': {'maxAttempts': 1, 'retryFetchErrors': False,
                                    'sessionRetention': {'enabled': False}},
                        'telemetry': {'enabled': False},
                        'model': {'name': FLASH, 'maxSessionTurns': 150},
                        'modelConfigs': {'customOverrides': [
                            {'match': {'model': name}, 'modelConfig': {'model': FLASH}}
                            for name in sorted(set(gemini_aliases + [FLASH]))]}}
            save(self.home / '.gemini/settings.json', settings)
        if self.method is not None:
            self._install_method()

    def _install_method(self):
        method = self.method
        if method['id'] in HOOK_METHODS:
            source = Path(method['helper_path'])
            name = _hook_helper(method['id'])
            target = self.home / 'method' / name
            container_source = '/efficiency-home/method/' + name
            expected = method['helper_sha256']
            events = HOOK_EVENTS.get(method['hook_arm'], ('PreToolUse',))
            hooks = {'hooks': {}}
            for event in events:
                entry = {'matcher': 'Bash'} if event == 'PreToolUse' else {}
                entry['hooks'] = [{'type': 'command', 'command': shlex.join([NATIVE_NODE, container_source,
                                   HOOK_MODES[event], method['hook_arm']]), 'timeout': 10}]
                hooks['hooks'][event] = [entry]
            save(self.home / '.codex/hooks.json', hooks)
            self.method_files[self.home / '.codex/hooks.json'] = hashlib.sha256(
                (self.home / '.codex/hooks.json').read_bytes()).hexdigest()
            self.method_mounts.append((self.home / '.codex/hooks.json',
                                       '/efficiency-home/.codex/hooks.json', True))
            artifacts = self.home / 'method-artifacts'
            artifacts.mkdir(mode=0o700, exist_ok=True)
            details = {'source_path': str(source), 'source_sha256': expected,
                'installed_path': container_source, 'node': NATIVE_NODE,
                'artifact_directory': '/efficiency-home/method-artifacts',
                'hook_arm': method['hook_arm'], 'hooks': hooks,
                'provider_calls': False, 'history_rewriting': False}
            if method['id'] == 'rtk':
                details['formatter'] = self._install_rtk()
            if method['id'] in PRUNER_METHODS:
                details.update(pruner_url=PRUNER_URL, local_model_calls=True)
        else:
            source = Path(method['skill_path'])
            target = self.home / '.codex/skills/caveman/SKILL.md'
            expected = method['skill_sha256']
            details = {'source_path': str(source), 'source_sha256': expected,
                'installed_path': '/efficiency-home/.codex/skills/caveman/SKILL.md',
                'commit': method['commit'], 'prompt_trigger': '$caveman',
                'provider_calls': False, 'history_rewriting': False}
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError('Native method source changed during installation')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        self.method_files[target] = expected
        self.method_mounts.append((target, details['installed_path'], True))
        config = self.home / '.codex/config.toml'
        self.method_files[config] = hashlib.sha256(config.read_bytes()).hexdigest()
        self.method_mounts.append((config, '/efficiency-home/.codex/config.toml', True))
        details['readonly_assets'] = [{'source': str(source), 'target': destination,
                                       'readonly': readonly}
                                      for source, destination, readonly in self.method_mounts]
        self.method_provenance = {'id': method['id'], 'version': method['version'],
                                  'integration': method['integration'], **details}
        save(self.home / 'method-manifest.json', self.method_provenance)

    def _install_rtk(self):
        source = Path(self.method['rtk_path'])
        expected = self.method['rtk_sha256']
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected or not source.stat().st_mode & 0o111:
            raise ValueError('Reviewed RTK binary changed during installation')
        target = self.home / 'method/rtk'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        # Public reviewed binary, mounted readonly. Source-native task images can
        # use a non-root user; execution must not depend on controller ownership.
        target.chmod(0o755)
        self.method_files[target] = expected
        self.method_executables.add(target)
        self.method_mounts.append((target, NATIVE_RTK, True))
        config = self.home / '.config/rtk/config.toml'
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(RTK_CONFIG)
        self.method_files[config] = hashlib.sha256(config.read_bytes()).hexdigest()
        self.method_mounts.append((config, '/efficiency-home/.config/rtk/config.toml', True))
        return {'id': 'rtk', 'version': RTK_VERSION, 'label': 'RTK v0.51 pipe hook adapter',
                'source_path': str(source), 'source_sha256': expected, 'installed_path': NATIVE_RTK,
                'argv': ['pipe', '-f', '<reviewed filter>'],
                'execution_policy': 'format captured stdout only; original command is not executed by RTK',
                'telemetry_policy': 'RTK_TELEMETRY_DISABLED=1; readonly telemetry.enabled=false and consent_given=false'}

    def _verify_installed_method(self):
        for path, expected in self.method_files.items():
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Installed native method changed between tickets')
            if path in self.method_executables and not path.stat().st_mode & 0o111:
                raise RuntimeError('Installed native formatter is no longer executable')

    @property
    def mounts(self):
        return [(self.runtime, '/opt/native-runtime', True), (self.home, '/efficiency-home', False)] + self.method_mounts

    def _run(self, sandbox, text, output_dir, name, seconds):
        """One native CLI invocation in the trial's session ('native' first, then review rounds)."""
        prompt = output_dir / (name + '-prompt.txt')
        prompt.write_text(text)
        sandbox.upload(prompt, '/efficiency-prompt.txt')
        env = ['HOME=/efficiency-home',
               'PATH=$PATH:/opt/native-runtime/bin:/opt/native-runtime/node_modules/.bin',
               'CI=1', 'NO_COLOR=1']
        if self.model in OPENAI_MODELS:
            env += ['CODEX_HOME=/efficiency-home/.codex', 'CODEX_API_KEY=controller-placeholder']
            if self.method is not None and self.method['id'] in HOOK_METHODS:
                env += ['EFFICIENCY_METHOD_NODE=' + NATIVE_NODE,
                        'EFFICIENCY_METHOD_ARTIFACTS=/efficiency-home/method-artifacts']
                if self.method['id'] == 'rtk':
                    env += ['EFFICIENCY_METHOD_RTK=' + NATIVE_RTK, 'RTK_TELEMETRY_DISABLED=1']
                if self.method['id'] in PRUNER_METHODS:
                    env += ['EFFICIENCY_PRUNER_URL=' + PRUNER_URL]
            args = ['/opt/native-runtime/bin/node',
                    '/opt/native-runtime/node_modules/@openai/codex/bin/codex.js', 'exec']
            if self.session:
                args += ['resume', self.session]
            args += ['--dangerously-bypass-approvals-and-sandbox', '--skip-git-repo-check', '--json', '-']
            if self.method is not None and self.method['id'] in HOOK_METHODS:
                args.insert(-1, '--dangerously-bypass-hook-trust')
            script = ' '.join(env) + ' ' + shlex.join(args) + ' < /efficiency-prompt.txt'
        else:
            env += ['GEMINI_CLI_TRUST_WORKSPACE=true', 'GEMINI_CLI_NO_RELAUNCH=1', 'GOOGLE_GENAI_USE_VERTEXAI=true', 'GOOGLE_CLOUD_PROJECT=' + os.environ['GOOGLE_CLOUD_PROJECT'],
                    'GOOGLE_CLOUD_LOCATION=global', 'GOOGLE_API_KEY=controller-placeholder',
                    'GOOGLE_VERTEX_BASE_URL=' + shlex.quote(self.endpoint)]
            args = ['/opt/native-runtime/bin/node',
                    '/opt/native-runtime/node_modules/@google/gemini-cli/bundle/gemini.js',
                    '--model', FLASH, '--approval-mode=yolo', '--output-format=stream-json']
            if self.session:
                args += ['--resume', self.session]
            script = ' '.join(env) + ' ' + shlex.join(args) + ' --prompt "$(cat /efficiency-prompt.txt)"'
        launch = {'harness': VERSIONS[self.model][0],
             'version': VERSIONS[self.model][1], 'model': self.model, 'resumed_session': self.session,
             'timeout_seconds': seconds, 'credential_policy': 'controller-only; placeholder in container',
             'context_policy': 'stock pinned CLI history, tools and compaction; native files archived'}
        if self.method is not None:
            launch['method'] = self.method_provenance
        if self.workday is not None:
            launch['workday'] = self.workday.describe()
        save(output_dir / (name + '-launch.json'), launch)
        result = sandbox.execute(script, output_dir / (name + '-events'), timeout=seconds)
        self.last_finished = time.monotonic()
        found = session_id(result['stdout'], self.model)
        if found:
            if self.session and self.session != found:
                raise RuntimeError('Native harness replaced a session during continuation')
            self.session = found
        if not self.session and result['exit_code'] == 0:
            raise RuntimeError('Native CLI did not emit a session identity')
        return result

    def _diff(self, sandbox, output_dir, name):
        """What a reviewer sees: tracked changes against the ticket's base plus new files."""
        base = shlex.quote(self.current_base) if self.current_base else 'HEAD'
        script = ('git diff %s; for f in $(git ls-files --others --exclude-standard); do '
                  'printf "\\n--- new file %%s\\n" "$f"; head -c 20000 "$f"; done' % base)
        return sandbox.execute(script, output_dir / name, timeout=120)['stdout']

    def ticket(self, instruction, sandbox, output_dir, seconds, max_steps=150):
        self._verify_installed_method()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.gateway.ticket_limits(self.endpoint, seconds, max_steps)
        text = ('Complete the task in this isolated repository. Do not modify tests or grader infrastructure. '
                'Do not seek reference solutions. When finished, give a short final answer.\n\n'+instruction)
        if self.method is not None and self.method['id'] == 'caveman-skill':
            text = '$caveman\n' + text
        started = time.monotonic()
        waited = self.workday.wait(self.last_finished) if self.workday else 0.0
        result = self._run(sandbox, text, output_dir, 'native', seconds - waited)
        rounds = []
        if self.workday is not None:
            for number in range(1, self.workday.rounds + 1):
                if result['exit_code'] != 0:
                    break
                diff = self._diff(sandbox, output_dir, 'review-%d-diff' % number)
                decision = self.workday.reviewer.review(instruction, final_text(result['stdout']), diff,
                                                        output_dir / ('review-%d' % number), self.owner, self.cap,
                                                        criteria=self.current_criteria)
                rounds.append(decision)
                if decision['decision'] != 'changes':
                    break
                waited += self.workday.wait(self.last_finished)
                remaining = seconds - (time.monotonic() - started)
                if remaining < 120:
                    break
                result = self._run(sandbox, decision['message'], output_dir, 'round-%d' % number, remaining)
        record = {'agent_status': 'finished' if result['exit_code'] == 0 else
                  'timeout' if result['exit_code'] == 124 else 'failed',
                  'native_exit_code': result['exit_code'], 'session_id': self.session,
                  'wall_seconds': time.monotonic() - started - waited,
                  'harness': VERSIONS[self.model][0], 'harness_version': VERSIONS[self.model][1],
                  'history_policy': 'stock native CLI session; fresh filesystem per ticket',
                  'cache_isolation': 'unverified; native per-request usage is authoritative'}
        if self.workday is not None:
            record['workday'] = {'idle_waited_seconds': waited, 'review_rounds': rounds,
                                 'changes_requested': sum(r['decision'] == 'changes' for r in rounds)}
        save(output_dir / 'native-outcome.json', record)
        return record
