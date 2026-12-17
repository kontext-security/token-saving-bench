"""Deterministic hook transform/capture contracts; no APIs or paid sandboxes."""

import base64
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'methods/hook-compression.cjs'
NODE = shutil.which('node')


@unittest.skipUnless(NODE, 'Node.js is required for the hook adapter offline tests')
class HookCompressionTests(unittest.TestCase):
    def node(self, source, payload):
        result = subprocess.run([NODE, '-e', source, str(SCRIPT)],
            input=json.dumps(payload).encode(), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=True, timeout=20)
        self.assertEqual(result.stderr, b'')
        return json.loads(result.stdout)

    def transformed(self, raw, arm, command, code=0, stderr_bytes=0):
        if isinstance(raw, str):
            raw = raw.encode()
        source = """const fs=require('node:fs'); const m=require(process.argv[1]);
const p=JSON.parse(fs.readFileSync(0,'utf8'));
const r=m.transform(Buffer.from(p.raw,'base64'),p.arm,p.command,p.code,p.stderr);
process.stdout.write(JSON.stringify({raw:r.bytes.toString('base64'),audit:r.audit}));"""
        result = self.node(source, dict(raw=base64.b64encode(raw).decode(), arm=arm,
            command=command, code=code, stderr=stderr_bytes))
        return base64.b64decode(result['raw']), result['audit']

    def test_codex_control_keeps_exact_bytes(self):
        for raw in [b"raw output", b"\x00\xff", b""]:
            shown, audit = self.transformed(raw, 'off', 'rg -n needle .')
            self.assertEqual(shown, raw)
            self.assertFalse(audit['changed'])

    def test_claude_control_measures_bytes_without_rewriting_output(self):
        with tempfile.TemporaryDirectory() as root:
            data = "example log π"
            payload = dict(hook_event_name='PostToolUse', tool_name='Bash',
                           tool_response=dict(stdout=data))
            result = subprocess.run([NODE, str(SCRIPT.with_name('noop-claude.cjs'))],
                env=dict(os.environ, EFFICIENCY_METHOD_ARTIFACTS=root),
                input=json.dumps(payload).encode(), stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, check=True, timeout=10)
            self.assertEqual(json.loads(result.stdout), {})
            audit = json.loads(next(Path(root).glob('*/audit.json')).read_text())
            self.assertFalse(audit['changed'])
            self.assertEqual(audit['shown_stdout_bytes'], len(data.encode()))
            self.assertNotIn(data, audit.values())

    def capture(self, command, arm='off', root=None, login=False, stdin=b'',
                env=None, cwd=None, prefix=''):
        payload = dict(version=2, arm=arm, command=command,
            session_id='test-session', original_input=dict(command=command))
        # Simulate the actual canonical hook: no original shell/login fields are
        # present. The existing native outer shell owns those choices.
        source = """const fs=require('node:fs'); const m=require(process.argv[1]);
const p=JSON.parse(fs.readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(m.wrapperCommand(p.payload,p.script,p.node)));"""
        command_text = self.node(source, dict(payload=payload, script=str(SCRIPT), node=NODE))
        native_env = (env or os.environ).copy()
        native_env['EFFICIENCY_METHOD_ARTIFACTS'] = str(root)
        return subprocess.run(['/bin/bash', '-lc' if login else '-c', prefix + command_text],
            input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
            env=native_env, cwd=cwd)

    def audit(self, root):
        directories = [entry for entry in Path(root).iterdir() if entry.is_dir()]
        self.assertEqual(len(directories), 1)
        directory = directories[0]
        record = json.loads((directory / 'audit.json').read_text())
        raw = (directory / 'raw.stdout.bin').read_bytes()
        stderr = (directory / 'raw.stderr.bin').read_bytes()
        shown = (directory / 'shown.stdout.bin').read_bytes()
        self.assertEqual(record['raw_stdout_sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(record['raw_stderr_sha256'], hashlib.sha256(stderr).hexdigest())
        self.assertEqual(record['shown_stdout_sha256'], hashlib.sha256(shown).hexdigest())
        self.assertEqual(record['raw_stdout_bytes'], len(raw))
        self.assertEqual(record['raw_stderr_bytes'], len(stderr))
        self.assertEqual(record['shown_stdout_bytes'], len(shown))
        self.assertIsNone(record['wrapper_original_command_executions'])
        self.assertTrue(record['native_group_entry_verified'])
        self.assertEqual(record['native_group_entry_count'], 1)
        self.assertIsNone(record['external_program_execution_count'])
        self.assertIn('no original command replay', record['original_command_execution_policy'])
        self.assertTrue(record['raw_capture_complete'])
        self.assertIsNone(record['archive_error'])
        self.assertIsNone(record['output_pipe_error'])
        for entry in directory.iterdir():
            self.assertEqual(entry.stat().st_mode & 0o777, 0o600)
        self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
        return record, raw, stderr, shown

    def fake_rtk(self, root, body):
        executable = Path(root) / 'rtk'
        executable.write_text('#!' + NODE + '\n'
            "const fs=require('node:fs'); const input=fs.readFileSync(0);\n" + body + '\n')
        executable.chmod(0o700)
        return executable

    def formatted_rtk(self, raw, executable, directory, timeout=5000, code=0,
                      stderr_bytes=0, command='rg -n value .'):
        source = """const fs=require('node:fs'); const m=require(process.argv[1]);
const p=JSON.parse(fs.readFileSync(0,'utf8')); process.env.EFFICIENCY_METHOD_RTK=p.executable;
m.formatRtk(Buffer.from(p.raw,'base64'),p.command,p.code,p.stderr,p.directory,{timeoutMs:p.timeout})
.then(r=>process.stdout.write(JSON.stringify({raw:r.bytes.toString('base64'),audit:r.audit})));"""
        result = self.node(source, dict(raw=base64.b64encode(raw).decode(),
            executable=str(executable), directory=str(directory), timeout=timeout,
            code=code, stderr=stderr_bytes, command=command))
        return base64.b64decode(result['raw']), result['audit']

    def formatter_audit(self, directory):
        status = json.loads((directory / 'formatter.status.json').read_text())
        for stream in ('stdout', 'stderr'):
            raw = (directory / ('formatter.' + stream + '.bin')).read_bytes()
            self.assertEqual(status[stream + '_bytes'], len(raw))
            self.assertEqual(status[stream + '_sha256'], hashlib.sha256(raw).hexdigest())
        self.assertGreaterEqual(status['wall_ms'], 0)
        return status

    def test_hook_updates_only_command_preserves_tool_metadata_and_safe_quoting(self):
        original = "rg -n 'literal;quoted|pattern' src"
        payload = dict(hook_event_name='PreToolUse', tool_name='Bash',
            session_id='same-session', cwd='/original/cwd',
            tool_input=dict(command=original, shell='/bin/bash', login=False,
                yield_time_ms=1000, max_output_tokens=100, opaque=dict(value='unchanged')))
        result = subprocess.run([NODE, str(SCRIPT), 'hook', 'off'],
            input=json.dumps(payload).encode(), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=True)
        self.assertEqual(result.stderr, b'')
        output = json.loads(result.stdout)['hookSpecificOutput']
        self.assertEqual(output['permissionDecision'], 'allow')
        self.assertEqual(output['hookEventName'], 'PreToolUse')
        updated = output['updatedInput']
        self.assertEqual({k:v for k,v in updated.items() if k != 'command'},
                         {k:v for k,v in payload['tool_input'].items() if k != 'command'})
        rewritten = updated['command']
        self.assertIn("'" + str(SCRIPT) + "' prepare ", rewritten)
        self.assertIn("'" + str(SCRIPT) + "' finish ", rewritten)
        self.assertNotIn(' capture ', rewritten)
        self.assertNotIn('/bin/bash', rewritten.split('prepare', 1)[0])
        match = re.search(r"prepare '([A-Za-z0-9+/=]+)'", rewritten)
        self.assertIsNotNone(match)
        capture = json.loads(base64.b64decode(match.group(1)))
        self.assertEqual(capture['command'], original)
        self.assertEqual(capture['version'], 2)
        self.assertNotIn('shell', capture)
        self.assertNotIn('login', capture)
        self.assertFalse(capture['original_input']['login'])
        self.assertEqual(capture['session_id'], 'same-session')
        self.assertEqual(rewritten.count(original), 2)  # Mutually exclusive native-shell branches.

    def test_unknown_malformed_and_mutating_hooks_fail_open(self):
        source = """const fs=require('node:fs'); const m=require(process.argv[1]);
const p=JSON.parse(fs.readFileSync(0,'utf8')); process.stdout.write(JSON.stringify(m.hook(p.event,p.arm)));"""
        base = dict(hook_event_name='PreToolUse', tool_name='Bash', tool_input=dict(command='rg -n x .'))
        for event, arm in [
            ({**base, 'hook_event_name':'PostToolUse'}, 'off'),
            ({**base, 'tool_name':'apply_patch'}, 'off'),
            ({**base, 'tool_input':{'command':'git add -A'}}, 'off'),
            ({**base, 'tool_input':{'command':'find . -exec rm {} ;'}}, 'off'),
            ({**base, 'tool_input':{'command':'fd . --exec touch changed'}}, 'off'),
            ({**base, 'tool_input':{'command':'rg x .; touch changed'}}, 'off'),
            ({**base, 'tool_input':{'command':'rg x $(touch changed)'}}, 'off'),
            ({**base, 'tool_input':{'command':'rg x . > changed'}}, 'off'),
            ({**base, 'tool_input':{'command':'rg x .', 'tty':True}}, 'off'),
            (base, 'unregistered'),
        ]:
            with self.subTest(event=event, arm=arm):
                self.assertEqual(self.node(source, dict(event=event, arm=arm)), {})
        result = subprocess.run([NODE, str(SCRIPT), 'hook', 'off'], input=b'not json',
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        self.assertEqual(json.loads(result.stdout), {})
        self.assertEqual(result.stderr, b'')

    def test_rtk_mapping_is_narrow_and_json_mutators_and_unknown_tools_are_skipped(self):
        commands = ['rg -n x .', 'grep -Hn x a', 'rg --files .', 'find . -type f',
            'fd --type f', 'git diff', 'pytest -v', 'python3 -m pytest -q',
            'cargo test', 'go test -json ./...', 'rg x .', 'ls -1', 'jq . file.json',
            'git status', 'find . -delete', 'rg -n x .; touch changed']
        source = """const fs=require('node:fs'); const m=require(process.argv[1]);
const p=JSON.parse(fs.readFileSync(0,'utf8')); process.stdout.write(JSON.stringify(p.map(m.rtkFormat)));"""
        self.assertEqual(self.node(source, commands), ['rg', 'rg', 'find', 'find', 'find',
            'git-diff', 'pytest', 'pytest', 'cargo-test', 'go-test'] + [None] * 6)
        hook_source = """const fs=require('node:fs'); const m=require(process.argv[1]);
const p=JSON.parse(fs.readFileSync(0,'utf8')); process.stdout.write(JSON.stringify(m.hook(p,'rtk-pipe')));"""
        for command in commands[10:]:
            self.assertEqual(self.node(hook_source, dict(hook_event_name='PreToolUse',
                tool_name='Bash', tool_input=dict(command=command))), {})

    def test_rtk_formatter_runs_after_original_once_and_captures_exact_input_and_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = ('very/long/module/path.py:1:value\n' * 100).encode()
            marker = root / 'original-executions'
            tool = root / 'rg'
            tool.write_text('#!/bin/bash\nprintf once >> ' + shlex.quote(str(marker))
                + '\nprintf %s ' + shlex.quote(raw.decode()) + '\n')
            tool.chmod(0o700)
            executable = self.fake_rtk(root, "if(JSON.stringify(process.argv.slice(2))!==JSON.stringify(['pipe','-f','rg']))process.exit(9);\n"
                "if(process.env.DO_NOT_TRACK!=='1')process.exit(8);\n"
                "process.stdout.write('100 matching rows\\n');")
            result = self.capture(shlex.quote(str(tool)) + ' -n value .', 'rtk-pipe',
                root / 'artifacts', env={**os.environ, 'EFFICIENCY_METHOD_RTK':str(executable)})
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stderr, b'')
            self.assertEqual(marker.read_text(), 'once')
            audit, captured, _, shown = self.audit(root / 'artifacts')
            directory = next((root / 'artifacts').iterdir())
            status = self.formatter_audit(directory)
            self.assertTrue(audit['changed'])
            self.assertEqual(audit['transform'], 'rtk_pipe_rg')
            self.assertEqual(captured, raw)
            self.assertEqual(shown, result.stdout)
            self.assertIn(b'RTK v0.51 pipe hook adapter', shown)
            self.assertIn(b'100 matching rows', shown)
            self.assertEqual(status['input_sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual(status['input_bytes'], len(raw))
            self.assertEqual(status['executable_sha256'], hashlib.sha256(executable.read_bytes()).hexdigest())
            self.assertEqual(status['exit_code'], 0)
            self.assertEqual(status['argv'], ['pipe', '-f', 'rg'])
            self.assertTrue(status['observed_output_capture_complete'])

    def test_rtk_warning_failure_binary_empty_and_no_saving_fail_open(self):
        cases = [
            ("process.stdout.write('compact'); process.stderr.write('warning');", 'formatter_stderr_fail_open', 0),
            ("process.stdout.write('compact'); process.exitCode=42;", 'formatter_nonzero_fail_open', 42),
            ("process.stdout.write(Buffer.from([255,254]));", 'invalid_formatter_output', 0),
            ("process.stdout.write(Buffer.from([0,65]));", 'invalid_formatter_output', 0),
            ("process.stdout.write('');", 'invalid_formatter_output', 0),
            ("process.stdout.write(input);", 'insufficient_net_saving', 0),
        ]
        raw = b'long/module/file.py:1:original full value\n' * 100
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, (body, reason, status_code) in enumerate(cases):
                with self.subTest(reason=reason, body=body):
                    case = root / str(i)
                    case.mkdir()
                    executable = self.fake_rtk(case, body)
                    directory = case / 'artifacts'
                    directory.mkdir()
                    shown, audit = self.formatted_rtk(raw, executable, directory)
                    self.assertEqual(shown, raw)
                    self.assertFalse(audit['changed'])
                    self.assertEqual(audit['reason'], reason)
                    status = self.formatter_audit(directory)
                    self.assertEqual(status['exit_code'], status_code)

    def test_rtk_timeout_output_growth_and_missing_binary_preserve_raw(self):
        raw = b'original long path.py:1:value\n' * 100
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, body, timeout, reason in [
                ('timeout', "setTimeout(()=>process.stdout.write('late'),1000);", 50, 'formatter_timeout_fail_open'),
                ('growth', "process.stdout.write(Buffer.alloc(2*1024*1024+1,65));", 5000, 'formatter_output_limit_fail_open'),
            ]:
                with self.subTest(name=name):
                    case = root / name
                    case.mkdir()
                    executable = self.fake_rtk(case, body)
                    directory = case / 'artifacts'
                    directory.mkdir()
                    shown, audit = self.formatted_rtk(raw, executable, directory, timeout=timeout)
                    self.assertEqual(shown, raw)
                    self.assertEqual(audit['reason'], reason)
                    status = self.formatter_audit(directory)
                    self.assertEqual(status['exit_signal'], 'SIGKILL')
                    self.assertTrue(status['observed_output_capture_complete'])
                    if name == 'timeout':
                        self.assertTrue(status['timed_out'])
                    else:
                        self.assertTrue(status['output_limit_exceeded'])
                        self.assertGreater(status['stdout_bytes'], 2*1024*1024)
            missing = root / 'missing'
            missing.mkdir()
            shown, audit = self.formatted_rtk(raw, root / 'not-an-executable', missing)
            self.assertEqual(shown, raw)
            self.assertEqual(audit['reason'], 'formatter_error_fail_open')
            self.assertFalse(audit['formatter']['executed'])

    def test_rtk_is_never_invoked_on_original_errors_binary_or_oversized_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / 'formatter-executions'
            executable = self.fake_rtk(root, 'fs.appendFileSync(' + json.dumps(str(marker))
                + ", 'executed'); process.stdout.write('compact');")
            for i, (raw, code, stderr_bytes, command) in enumerate([
                (b'original\n' * 100, 7, 0, 'rg -n x .'),
                (b'original\n' * 100, 0, 1, 'rg -n x .'),
                (b'\xff\xfe' * 100, 0, 0, 'rg -n x .'),
                (b'\0original' * 100, 0, 0, 'rg -n x .'),
                (b'x' * (2*1024*1024+1), 0, 0, 'rg -n x .'),
                (b'original\n' * 100, 0, 0, 'jq . file.json'),
            ]):
                directory = root / str(i)
                directory.mkdir()
                shown, _ = self.formatted_rtk(raw, executable, directory, code=code,
                    stderr_bytes=stderr_bytes, command=command)
                self.assertEqual(shown, raw)
                self.assertEqual(list(directory.iterdir()), [])
            self.assertFalse(marker.exists())

    def test_capture_runs_original_once_preserves_stdin_stderr_cwd_and_failure_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / 'executions'
            command = "printf 'executed\\n' >> " + shlex.quote(str(marker)) + "; cat; printf 'error\\n' >&2; (exit 7)"
            result = self.capture(command, root=root / 'artifacts', stdin=b'input bytes\x00\xff\n')
            self.assertEqual(result.returncode, 7)
            self.assertEqual(result.stdout, b'input bytes\x00\xff\n')
            self.assertEqual(result.stderr, b'error\n')
            self.assertEqual(marker.read_text(), 'executed\n')
            audit, raw, stderr, shown = self.audit(root / 'artifacts')
            self.assertEqual((raw, stderr, shown), (result.stdout, result.stderr, result.stdout))
            self.assertEqual(audit['exit_code'], 7)

    def test_capture_large_stream_is_complete_and_untransformed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = b'x' * (2 * 1024 * 1024 + 31)
            source = root / 'large.bin'
            source.write_bytes(raw)
            result = self.capture('cat ' + shlex.quote(str(source)), 'off', root / 'artifacts')
            self.assertEqual(result.stdout, raw)
            audit, captured, _, shown = self.audit(root / 'artifacts')
            self.assertEqual(captured, raw)
            self.assertEqual(shown, raw)
            self.assertEqual(audit['reason'], 'capture_limit_streaming')

    def test_native_outer_login_environment_cwd_and_unexported_function_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            function = "rg() { printf '%s\\n' \"$PWD\" \"$HOOK_OFFLINE_MARKER\" \"$SHLVL\"; shopt -q login_shell; };\n"
            original_env = {**os.environ, 'HOOK_OFFLINE_MARKER':'environment retained'}
            for login in (False, True):
                with self.subTest(login=login):
                    arm_root = root / ('login' if login else 'nonlogin')
                    expected = subprocess.run(['/bin/bash', '-lc' if login else '-c', function + 'rg'],
                        cwd=root, env=original_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    actual = self.capture('rg', root=arm_root, env=original_env,
                        login=login, cwd=root, prefix=function)
                    self.assertEqual((actual.stdout, actual.stderr, actual.returncode),
                                     (expected.stdout, expected.stderr, expected.returncode))
                    audit, _, _, _ = self.audit(arm_root)
                    self.assertTrue(audit['native_shell_context_preserved'])
                    command = json.loads(next(arm_root.iterdir()).joinpath('command.json').read_text())
                    self.assertEqual(command['native_cwd'], str(root.resolve()))
                    self.assertIn('no additional shell', command['shell_policy'])
                    self.assertNotIn('shell', command)

    def test_native_shell_startup_is_not_run_twice(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / 'shell-startups'
            startup = root / 'bash-env'
            startup.write_text("printf startup >> " + shlex.quote(str(marker)) + "\n"
                "rg() { printf '%s\\n' 'original outer function'; }\n")
            env = {**os.environ, 'BASH_ENV':str(startup)}
            result = self.capture('rg -n anything .', root=root / 'artifacts', env=env)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b'original outer function\n')
            self.assertEqual(result.stderr, b'')
            self.assertEqual(marker.read_text(), 'startup')
            self.audit(root / 'artifacts')

    def test_native_outer_alias_and_stdin_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prefix = "shopt -s expand_aliases\nalias rg='cat'\n"
            result = self.capture('rg', root=root / 'artifacts', prefix=prefix, stdin=b'unchanged stdin\n')
            self.assertEqual(result.stdout, b'unchanged stdin\n')
            self.assertEqual(result.stderr, b'')
            self.assertEqual(result.returncode, 0)
            self.audit(root / 'artifacts')

    def test_delayed_output_is_complete_without_extra_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            function = "rg() { printf first; sleep 0.05; printf second; };\n"
            result = self.capture('rg', root=root / 'artifacts', prefix=function)
            self.assertEqual(result.stdout, b'firstsecond')
            self.assertEqual(result.returncode, 0)
            self.audit(root / 'artifacts')

    def test_formatter_setup_failure_emits_raw_once_and_preserves_native_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # The original tool creates a conflicting shown artifact, making the
            # formatter's exclusive open fail. Its raw output must still be sent
            # exactly once, and its original status must survive that failure.
            command = "printf original; : > \"$" + "PLACEHOLDER_dir/shown.stdout.bin\"; (exit 7)"
            source = """const fs=require('node:fs'); const m=require(process.argv[1]);
const p=JSON.parse(fs.readFileSync(0,'utf8'));
const w=m.wrapperCommand(p.payload,p.script,p.node); const name=w.match(/^if (__eff_[a-f0-9]+)_dir=/)[1];
process.stdout.write(JSON.stringify(w.replaceAll('PLACEHOLDER',name)));"""
            payload = dict(version=2, arm='off', command=command)
            rewritten = self.node(source, dict(payload=payload, script=str(SCRIPT), node=NODE))
            result = subprocess.run(['/bin/bash', '-c', rewritten],
                env={**os.environ, 'EFFICIENCY_METHOD_ARTIFACTS':str(root / 'artifacts')},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
            self.assertEqual((result.stdout, result.stderr, result.returncode), (b'original', b'', 7))
            audit = json.loads(next((root / 'artifacts').iterdir()).joinpath('audit.json').read_text())
            self.assertFalse(audit['raw_capture_complete'])
            self.assertEqual(audit['archive_error'], 'EEXIST')
            self.assertEqual(audit['raw_stdout_bytes'], 8)
            self.assertEqual(audit['shown_stdout_bytes'], 8)
            self.assertIsNone(audit['wrapper_original_command_executions'])
            self.assertTrue(audit['native_group_entry_verified'])

    def test_raw_redirection_failure_never_claims_execution_or_replays_original(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            executed = root / 'executed'
            original = 'printf once > ' + shlex.quote(str(executed))
            source = """const fs=require('node:fs'); const m=require(process.argv[1]);
const p=JSON.parse(fs.readFileSync(0,'utf8'));
const w=m.wrapperCommand(p.payload,p.script,p.node); const n=w.match(/^if (__eff_[a-f0-9]+)_dir=/)[1];
const block='rm "$'+n+'_dir/raw.stderr.bin"\\nmkdir "$'+n+'_dir/raw.stderr.bin"\\n';
process.stdout.write(JSON.stringify(w.replace('; then\\n','; then\\n'+block)));"""
            rewritten = self.node(source, dict(payload=dict(version=2, arm='off', command=original),
                script=str(SCRIPT), node=NODE))
            result = subprocess.run(['/bin/bash', '-c', rewritten],
                env={**os.environ, 'EFFICIENCY_METHOD_ARTIFACTS':str(root / 'artifacts')},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
            self.assertEqual(result.returncode, 1)
            self.assertFalse(executed.exists())
            self.assertEqual(result.stdout, b'')
            self.assertIn(b'Is a directory', result.stderr)
            directory = next((root / 'artifacts').iterdir())
            audit = json.loads((directory / 'audit.json').read_text())
            self.assertFalse(audit['raw_capture_complete'])
            self.assertFalse(audit['native_group_entry_verified'])
            self.assertIsNone(audit['native_group_entry_count'])
            self.assertIsNone(audit['wrapper_original_command_executions'])
            self.assertIsNone(audit['external_program_execution_count'])
            self.assertEqual(audit['reason'], 'group_entry_unverified_fail_open')
            self.assertEqual((directory / 'group.started.bin').read_bytes(), b'')

    def test_artifact_setup_failure_is_fail_open_without_reexecution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            not_directory = root / 'blocked'
            not_directory.write_text('cannot create child artifacts here')
            marker = root / 'executions'
            result = self.capture("printf once >> " + shlex.quote(str(marker)) + "; printf 'original\\n'", root=not_directory, prefix='set -e\n')
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b'original\n')
            self.assertEqual(result.stderr, b'')
            self.assertEqual(marker.read_text(), 'once')


if __name__ == '__main__':
    unittest.main()
