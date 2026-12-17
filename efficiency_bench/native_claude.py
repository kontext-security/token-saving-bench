"""Run pinned, unmodified Claude Code (Opus 5.5, medium effort) inside task containers.

The Claude Code arms mirror the Codex arms (efficiency_bench/native_agent.py):
the stock CLI runs in the task's own container against the controller's
credential broker (NativeGateway, Anthropic Messages), with a placeholder key,
a fresh filesystem per ticket and one native session resumed across a
session's tickets. Claude Code ships as a native binary (glibc and musl
builds); a read-only runtime directory holds both and a launcher picks the one
the task image can load. Settings that only change transport or telemetry are
set; everything that shapes the agent (tools, prompts, compaction, retries,
helper models) stays stock.
"""

import hashlib
import json
from pathlib import Path
import secrets
import shlex
import time

from .artifacts import save
from .native_agent import PRUNER_URL
from .providers import OPUS, HAIKU, SONNET


VERSION = '2.1.296'
EFFORT = 'medium'
RUNTIME = '/opt/claude-runtime'
LAUNCHER = RUNTIME + '/bin/claude'
HOME = '/efficiency-home'
PROMPT = ('Complete the task in this isolated repository. Do not modify tests or grader infrastructure. '
          'Do not seek reference solutions. When finished, give a short final answer.\n\n')
# Transport and privacy only. The broker buffers whole responses before replying,
# so the stream idle watchdog and request timeout must outlast a long generation.
ENV = {'HOME': HOME, 'IS_SANDBOX': '1', 'CI': '1', 'NO_COLOR': '1',
       'ANTHROPIC_API_KEY': 'controller-placeholder',
       'ANTHROPIC_DEFAULT_OPUS_MODEL': OPUS, 'ANTHROPIC_DEFAULT_HAIKU_MODEL': HAIKU,
       'ANTHROPIC_DEFAULT_SONNET_MODEL': SONNET,
       'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1', 'DISABLE_AUTOUPDATER': '1',
       'API_TIMEOUT_MS': '1800000', 'CLAUDE_STREAM_IDLE_TIMEOUT_MS': '1800000'}
# Paid server-side tools (web search/fetch) are refused by the broker; removing them keeps
# the agent offline like Codex's web_search = "disabled".
DISALLOWED_TOOLS = ('WebSearch', 'WebFetch')
HOOK_ARMS = {'wrapper-off': 'off'}
HOOK_FILES = ('methods/noop-claude.cjs',)
# The Codex arms' Node runtime (private loader, runs on every task image), mounted for hooks only.
NODE_RUNTIME = '/opt/native-runtime'
NODE = NODE_RUNTIME + '/bin/node'
METHOD_DIR = HOME + '/method'
ARTIFACTS = HOME + '/method-artifacts'


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


class HookMethod:
    """No-op control: reviewed hook files and settings, mounted read-only."""
    FILES = HOOK_FILES

    def __init__(self, identifier, source_root, node_runtime='/opt/efficiency-native-runtime'):
        if identifier not in HOOK_ARMS:
            raise ValueError('No Claude Code hook integration for ' + identifier)
        self.id, self.arm = identifier, HOOK_ARMS[identifier]
        self._load(source_root, node_runtime)
        self.env = {'EFFICIENCY_METHOD_ARTIFACTS': ARTIFACTS}

    def _load(self, source_root, node_runtime):
        self.node_runtime = Path(node_runtime)
        self.sources = {Path(name).name: Path(source_root) / name for name in self.FILES}
        self.sha256 = {name: sha_bytes(path.read_bytes()) for name, path in self.sources.items()}

    def settings(self):
        command = shlex.join([NODE, METHOD_DIR + '/noop-claude.cjs'])
        return {'hooks': {'PostToolUse': [{'matcher': 'Bash|Read', 'hooks': [
            {'type': 'command', 'command': command, 'timeout': 10}]}]}}

    def install(self, agent):
        target = agent.home / 'method'
        target.mkdir(parents=True, exist_ok=True)
        for name, source in self.sources.items():
            data = source.read_bytes()
            if sha_bytes(data) != self.sha256[name]:
                raise ValueError('Hook source changed after the arm started: ' + name)
            (target / name).write_bytes(data)
            agent.method_files[target / name] = self.sha256[name]
            agent.method_mounts.append((target / name, METHOD_DIR + '/' + name, True))
        settings = agent.home / '.claude/settings.json'
        settings.parent.mkdir(parents=True, exist_ok=True)
        settings.write_text(json.dumps(self.settings(), indent=2) + '\n')
        agent.method_files[settings] = sha_bytes(settings.read_bytes())
        agent.method_mounts += [(settings, HOME + '/.claude/settings.json', True),
                                (self.node_runtime, NODE_RUNTIME, True)]
        provenance = dict(self.provenance(), readonly_assets=[{'source': str(s), 'target': t}
                                                              for s, t, _ in agent.method_mounts])
        save(agent.home / 'method-manifest.json', provenance)
        return provenance

    def provenance(self):
        return {'id': self.id, 'integration': 'claude-code-hooks', 'hook_arm': self.arm,
                'files_sha256': self.sha256, 'settings': self.settings(), 'node': NODE,
                'artifact_directory': ARTIFACTS, 'provider_calls': False, 'history_rewriting': False}

    def prompt(self, text):
        return text


class PrunerMethod(HookMethod):
    """SWE-Pruner (agent question), the Codex `swe-pruner` arm on Claude Code hooks: the authors'
    instructions at SessionStart, and Bash stdout pruned by the VM's pruner server when the command
    ends with a context focus question (methods/pruner-claude-hooks.cjs, docs/running.md)."""
    FILES = ('methods/pruner-claude-hooks.cjs', 'methods/pruner-hooks.cjs')
    # Above the hook's 120 s pruner timeout, so a slow pruner fails open with the authors' error framing.
    TIMEOUT_SECONDS = 150

    def __init__(self, identifier, source_root, node_runtime='/opt/efficiency-native-runtime'):
        if identifier != 'swe-pruner':
            raise ValueError('No Claude Code SWE-Pruner integration for ' + identifier)
        self.id = self.arm = identifier
        self._load(source_root, node_runtime)
        self.env = {'EFFICIENCY_METHOD_ARTIFACTS': ARTIFACTS, 'EFFICIENCY_PRUNER_URL': PRUNER_URL}

    def settings(self):
        script = METHOD_DIR + '/pruner-claude-hooks.cjs'
        command = lambda mode: shlex.join([NODE, script, mode, self.arm])
        return {'hooks': {
            'SessionStart': [{'hooks': [{'type': 'command', 'command': command('session-start'), 'timeout': 10}]}],
            'PostToolUse': [{'matcher': 'Bash', 'hooks': [
                {'type': 'command', 'command': command('post-tool'), 'timeout': self.TIMEOUT_SECONDS}]}]}}

    def provenance(self):
        return dict(super().provenance(), pruner_url=PRUNER_URL, local_model_calls=True,
                    question_source='context_focus_question (final comment line of the Bash command)')


class RtkMethod:
    """RTK 0.51.0's own Claude Code install (rtk init -g): PreToolUse `rtk hook claude`,
    ~/.claude/RTK.md loaded through ~/.claude/CLAUDE.md, and rtk on PATH."""
    VERSION = '0.51.0'
    BINARY_SHA256 = 'b947215511bfd8f5f6eb12c6b6d4a9f70b72e9ce37442cfa4df2352b033cd0ea'
    FILES = {'RTK.md': 'dc37dc6afdf513200c2aae1931496e433d323f313877a49b0d5ba11992c33ac7',
             'CLAUDE.md': 'f041bf5d84479949f54517c536d98dd5980f6feb046f54c978c8baf7b609045f',
             'settings.json': '6cb751fc22078c2676e175bac6eac92f73ed8182514e8e3a01be05baffec0984'}
    CONFIG = '[telemetry]\nenabled = false\nconsent_given = false\n'

    def __init__(self, identifier, source_root, binary):
        if identifier != 'rtk':
            raise ValueError('No Claude Code RTK integration for ' + identifier)
        self.id, self.binary = identifier, Path(binary)
        self.vendor = Path(source_root) / 'methods/vendor/rtk-claude'
        if not all((self.vendor / name).is_file() for name in self.FILES):
            raise FileNotFoundError('Generate RTK hook files first. See methods/vendor/rtk-claude/README.md')
        self.sha256 = {name: sha_bytes((self.vendor / name).read_bytes()) for name in self.FILES}
        self.sha256['rtk'] = sha_bytes(self.binary.read_bytes())
        if self.sha256 != dict(self.FILES, rtk=self.BINARY_SHA256):
            raise ValueError('RTK binary or generated Claude Code files differ from the reviewed 0.51.0 install')
        self.env = {'RTK_TELEMETRY_DISABLED': '1'}
        self.path_prefix = METHOD_DIR + '/bin'

    def install(self, agent):
        def place(data, host, target, expected, mode=0o644):
            host.parent.mkdir(parents=True, exist_ok=True)
            host.write_bytes(data)
            host.chmod(mode)
            agent.method_files[host] = expected
            agent.method_mounts.append((host, target, True))
        binary = self.binary.read_bytes()
        if sha_bytes(binary) != self.BINARY_SHA256:
            raise ValueError('RTK binary changed after the arm started')
        place(binary, agent.home / 'method/bin/rtk', METHOD_DIR + '/bin/rtk', self.BINARY_SHA256, 0o755)
        for name in self.FILES:
            data = (self.vendor / name).read_bytes()
            place(data, agent.home / '.claude' / name, HOME + '/.claude/' + name, self.FILES[name])
        config = self.CONFIG.encode()
        place(config, agent.home / '.config/rtk/config.toml', HOME + '/.config/rtk/config.toml', sha_bytes(config))
        provenance = {'id': self.id, 'integration': 'claude-code-pre-tool-use (rtk init -g)', 'version': self.VERSION,
                      'files_sha256': self.sha256, 'path_prefix': self.path_prefix,
                      'telemetry': 'RTK_TELEMETRY_DISABLED=1 and readonly config telemetry.enabled=false',
                      'savings_history': HOME + '/.local/share/rtk/history.db',
                      'provider_calls': False, 'history_rewriting': False}
        save(agent.home / 'method-manifest.json', provenance)
        return provenance

    def prompt(self, text):
        return text


class SkillMethod:
    """Caveman 3.2.0 as a Claude Code user skill, triggered like the Codex arm's $caveman."""
    SKILL = 'methods/vendor/caveman/SKILL.md'
    SHA256 = '415d43518f2b1a9498c15a445d4657117b129ee5e81b19454ce348439cc6672b'

    def __init__(self, identifier, source_root):
        if identifier != 'caveman-skill':
            raise ValueError('No Claude Code skill integration for ' + identifier)
        self.id, self.source = identifier, Path(source_root) / self.SKILL
        self.sha256 = {'SKILL.md': sha_bytes(self.source.read_bytes())}
        if self.sha256['SKILL.md'] != self.SHA256:
            raise ValueError('Caveman skill differs from the reviewed 3.2.0 file')
        self.env = {}

    def install(self, agent):
        data = self.source.read_bytes()
        if sha_bytes(data) != self.SHA256:
            raise ValueError('Caveman skill changed after the arm started')
        target = agent.home / '.claude/skills/caveman/SKILL.md'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        agent.method_files[target] = self.SHA256
        agent.method_mounts.append((target, HOME + '/.claude/skills/caveman/SKILL.md', True))
        provenance = {'id': self.id, 'integration': 'claude-code-skill', 'version': '3.2.0',
                      'commit': 'e20f07e8152a0c0360f58c09e79d30ac94329991', 'files_sha256': self.sha256,
                      'installed_path': HOME + '/.claude/skills/caveman/SKILL.md', 'prompt_trigger': '/caveman',
                      'provider_calls': False, 'history_rewriting': False}
        save(agent.home / 'method-manifest.json', provenance)
        return provenance

    def prompt(self, text):
        # Claude Code runs the skill as a slash command; the task follows as its arguments.
        return '/caveman\n' + text


def launcher_script():
    """Pick the build the image can load: glibc when its loader exists, else musl."""
    return ('#!/bin/sh\n'
            '# Claude Code %s: glibc build when the image has the glibc loader, musl build otherwise.\n'
            'if [ -e /lib64/ld-linux-x86-64.so.2 ] || [ -e /lib/x86_64-linux-gnu/libc.so.6 ]; then\n'
            '  exec %s/glibc/claude "$@"\n'
            'fi\n'
            'exec %s/musl/claude "$@"\n' % (VERSION, RUNTIME, RUNTIME))


def runtime_manifest(runtime):
    """Hashes of the read-only runtime; refused if the launcher or a build changed."""
    runtime = Path(runtime)
    manifest = json.loads((runtime / 'manifest.json').read_text())
    if manifest.get('version') != VERSION:
        raise ValueError('Claude Code runtime is not the pinned %s' % VERSION)
    for name, expected in manifest['sha256'].items():
        if hashlib.sha256((runtime / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Claude Code runtime file changed: ' + name)
    if (runtime / 'bin/claude').read_text() != launcher_script():
        raise ValueError('Claude Code launcher differs from the reviewed script')
    return manifest


def session_id(events):
    for line in events.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get('type') == 'system' and row.get('subtype') == 'init':
            return row.get('session_id')
    return None


def final_text(events):
    """The agent's closing message in a stream-json run (what a reviewing user would read)."""
    text = ''
    for line in events.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get('type') == 'result' and isinstance(row.get('result'), str):
            text = row['result']
    return text


def final_result(events):
    """Claude Code's own closing summary (its cost is an estimate; receipts are authoritative)."""
    found = None
    for line in events.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get('type') == 'result':
            found = row
    if found is None:
        return None
    return {k: found.get(k) for k in ('subtype', 'is_error', 'num_turns', 'duration_ms', 'duration_api_ms',
                                      'total_cost_usd', 'usage', 'modelUsage', 'stop_reason')}


class ClaudeAgent:
    """One trial's Claude Code session; runner.baseline's native agent interface."""

    def __init__(self, gateway, owner, cap, directory, runtime, method=None, workday=None, cache_marker=True):
        self.method = method
        # Arms that send identical requests share the workspace's prompt cache. A per-trial marker
        # before the task text keeps the stock system prompt and tools cacheable but makes the task
        # text unique, so no trial reads another trial's cached first request.
        self.cache_marker = secrets.token_hex(8) if cache_marker else None
        self.owner, self.cap = owner, cap
        # Long-session regime (efficiency_bench/session_user.py): idle gaps and a reviewing user.
        self.workday, self.last_finished, self.current_base = workday, None, None
        self.current_criteria = None  # The ticket's acceptance criteria, shown to the reviewer.
        self.runtime = Path(runtime)
        self.runtime_manifest = runtime_manifest(self.runtime)
        self.gateway = gateway
        self.directory = Path(directory)
        self.home = self.directory / 'native-home'
        self.home.mkdir(parents=True, exist_ok=True)
        self.session = None
        self.method_files, self.method_mounts = {}, []
        self.method_env = {}
        self.method_provenance = None
        self.endpoint = gateway.register(owner, cap, self.directory / 'provider')
        if method is not None:
            self.method_provenance = method.install(self)

    @property
    def mounts(self):
        return [(self.runtime, RUNTIME, True), (self.home, HOME, False)] + self.method_mounts

    def _verify_installed_method(self):
        for path, expected in self.method_files.items():
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Installed native method changed between tickets')

    def command(self):
        env = dict(ENV, ANTHROPIC_BASE_URL=self.endpoint)
        prefix = ''
        if self.method is not None:
            env.update(self.method.env)
            env.update(self.method_env)
            if getattr(self.method, 'path_prefix', None):
                prefix = 'PATH=%s:"$PATH" ' % shlex.quote(self.method.path_prefix)
        args = [LAUNCHER, '-p', '--model', OPUS, '--effort', EFFORT, '--output-format', 'stream-json',
                '--verbose', '--dangerously-skip-permissions', '--disallowedTools', ','.join(DISALLOWED_TOOLS)]
        if self.session:
            args += ['--resume', self.session]
        return prefix + ' '.join('%s=%s' % (k, shlex.quote(v)) for k, v in sorted(env.items())) + ' ' + shlex.join(args)

    def _run(self, sandbox, text, output_dir, name, seconds):
        """One `claude -p` invocation in the trial's session; returns the sandbox result."""
        prompt = output_dir / (name + '-prompt.txt')
        prompt.write_text(text)
        sandbox.upload(prompt, '/efficiency-prompt.txt')
        script = self.command() + ' < /efficiency-prompt.txt'
        launch = {'harness': 'claude-code', 'version': VERSION, 'model': OPUS, 'effort': EFFORT,
                  'resumed_session': self.session, 'timeout_seconds': seconds,
                  'runtime': self.runtime_manifest, 'disallowed_tools': list(DISALLOWED_TOOLS),
                  'environment': {k: v for k, v in ENV.items() if k != 'ANTHROPIC_API_KEY'},
                  'credential_policy': 'controller-only; placeholder in container',
                  'context_policy': 'stock Claude Code history, tools, helpers and compaction; native files archived'}
        if self.method_provenance is not None:
            launch['method'] = self.method_provenance
        if self.workday is not None:
            launch['workday'] = self.workday.describe()
        if self.cache_marker is not None and self.session is None:
            launch['cache_marker'] = self.cache_marker
        save(output_dir / (name + '-launch.json'), launch)
        result = sandbox.execute(script, output_dir / (name + '-events'), timeout=seconds)
        self.last_finished = time.monotonic()
        found = session_id(result['stdout'])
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
        marker = self.cache_marker if self.session is None else None
        text = PROMPT + ('Reference: %s\n\n' % marker if marker else '') + instruction
        if self.method is not None:
            text = self.method.prompt(text)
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
                  'harness': 'claude-code', 'harness_version': VERSION,
                  'native_result': final_result(result['stdout']),
                  'history_policy': 'stock native CLI session; fresh filesystem per ticket',
                  'cache_isolation': ('per-trial marker before the first task text; receipts show any shared read'
                                      if self.cache_marker else 'none; native per-request usage is authoritative')}
        if self.workday is not None:
            record['workday'] = {'idle_waited_seconds': waited, 'review_rounds': rounds,
                                 'changes_requested': sum(r['decision'] == 'changes' for r in rounds)}
        save(output_dir / 'native-outcome.json', record)
        return record
