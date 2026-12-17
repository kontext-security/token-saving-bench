#!/usr/bin/env python3
"""Exercise pinned Codex against a loopback mock provider, with zero model calls.

This is an explicit integration diagnostic, not part of the unit-test suite.
Each case gets an empty private HOME, a dummy credential, and a provider whose
only address is this script's loopback HTTP server. Mock usage must never enter
the benchmark's ledger. The original hook payload, replacement decision, CLI
events and actual subsequent provider request are preserved for review.
"""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time


EXPECTED_CODEX_VERSION = "codex-cli 0.162.0"
HOOK_ARMS = {"off", "rtk-pipe"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tool_feedback(request, call_id="call_offline"):
    rows = [row for row in request.get("input", [])
            if row.get("type") == "function_call_output" and row.get("call_id") == call_id]
    if len(rows) != 1 or not isinstance(rows[0].get("output"), str):
        raise ValueError("Expected exactly one real native function_call_output for " + call_id)
    return rows[0]["output"]


def verify_capture(case, arm, events, decisions, requests, expected_stdout,
                   expected_stderr, expect_change=True, delayed=False):
    """Reject a hook that ran without complete captured and actually sent bytes."""
    pre = [e for e in events if e.get("hook_event_name") == "PreToolUse"]
    if not pre or pre[0].get("tool_name") != "Bash":
        raise ValueError("Native exec_command did not reach canonical Bash PreToolUse")
    if not decisions:
        raise ValueError("Native PreToolUse produced no retained decision")
    first = decisions[0].get("hookSpecificOutput", {})
    if (first.get("hookEventName") != "PreToolUse"
            or first.get("permissionDecision") != "allow"
            or not isinstance(first.get("updatedInput", {}).get("command"), str)):
        raise ValueError("Native hook did not admit the rewritten command")
    roots = list((case / "tool-artifacts").glob("*/audit.json"))
    if len(roots) != 1:
        raise ValueError("Expected one finished raw/shown capture audit")
    audit_path = roots[0]
    audit = json.loads(audit_path.read_bytes())
    root = audit_path.parent
    stdout = (root / "raw.stdout.bin").read_bytes()
    stderr = (root / "raw.stderr.bin").read_bytes()
    shown = (root / "shown.stdout.bin").read_bytes()
    for field, data in (("raw_stdout", stdout), ("raw_stderr", stderr), ("shown_stdout", shown)):
        if audit.get(field + "_bytes") != len(data) or audit.get(field + "_sha256") != digest(data):
            raise ValueError("Incomplete or inconsistent " + field + " capture")
    if (not audit.get("raw_capture_complete") or not audit.get("native_group_entry_verified")
            or audit.get("native_group_entry_count") != 1):
        raise ValueError("Native shell group entry or raw archive was not verified exactly once")
    executions = (case / "fixture.executions.bin").read_bytes()
    if executions != b"run\n":
        raise ValueError("Fixture program was not independently observed executing exactly once")
    if stdout != expected_stdout or stderr != expected_stderr:
        raise ValueError("Wrapper changed original command streams or shell environment")
    if arm == "off" or not expect_change:
        if audit.get("changed") or shown != stdout:
            raise ValueError("Pass-through arm unexpectedly changed tool stdout")
    elif not audit.get("changed") or len(shown) >= len(stdout):
        raise ValueError("Eligible compressed fixture did not exercise a saving")
    feedback = tool_feedback(requests[-1], "call_wait" if delayed else "call_offline")
    if shown.decode("utf-8") not in feedback or stderr.decode("utf-8") not in feedback:
        raise ValueError("Actual subsequent provider request lost shown stdout or stderr")
    if not delayed:
        post = [e for e in events if e.get("hook_event_name") == "PostToolUse"]
        if len(post) != 1 or post[0].get("tool_response") != shown.decode("utf-8") + stderr.decode("utf-8"):
            raise ValueError("Native PostToolUse did not retain the complete shown tool response")
    return dict(raw_stdout_bytes=len(stdout), raw_stderr_bytes=len(stderr),
                shown_stdout_bytes=len(shown), raw_stdout_sha256=digest(stdout),
                raw_stderr_sha256=digest(stderr), shown_stdout_sha256=digest(shown),
                raw_capture_verified=True, actual_sent_feedback_verified=True,
                native_canonical_input_keys=sorted(pre[0]["tool_input"]),
                transformation_changed=bool(audit.get("changed")),
                native_group_entry_verified=True, native_group_entry_count=1,
                independently_observed_fixture_executions=1, audit=str(audit_path))


def verify_rtk(case, events, decisions, request, expected_stdout, compression_off=False):
    pre = [e for e in events if e.get("hook_event_name") == "PreToolUse"]
    post = [e for e in events if e.get("hook_event_name") == "PostToolUse"]
    if len(pre) != 1 or len(post) != 1 or pre[0].get("tool_name") != "Bash":
        raise ValueError("RTK did not run through the native canonical hook protocol")
    shown = post[0].get("tool_response")
    if not isinstance(shown, str) or shown not in tool_feedback(request):
        raise ValueError("RTK native shown output was lost from subsequent provider input")
    decision = decisions[0] if len(decisions) == 1 else None
    if compression_off:
        specifics = (decision or {}).get("hookSpecificOutput", {})
        if (specifics.get("permissionDecision") != "allow"
                or not specifics.get("updatedInput", {}).get("command", "").startswith("rtk proxy ")
                or shown.encode() != expected_stdout):
            raise ValueError("Official RTK proxy compression-off control changed tool output")
        return dict(official_rtk_proxy_compression_off=True, actual_sent_feedback_verified=True,
                    raw_stdout_sha256=digest(expected_stdout), shown_stdout_bytes=len(shown.encode()))
    specifics = (decision or {}).get("hookSpecificOutput", {})
    if (specifics.get("permissionDecision") != "allow"
            or not specifics.get("updatedInput", {}).get("command", "").startswith("rtk ")):
        raise ValueError("RTK native hook did not rewrite the eligible command")
    raw = list((case / "rtk-raw").glob("*.log"))
    if len(raw) != 1 or raw[0].read_bytes() != expected_stdout:
        raise ValueError("RTK tee_on_success did not archive the complete original UTF-8 fixture")
    if len(shown.encode()) >= len(expected_stdout) or str(raw[0]) not in shown:
        raise ValueError("RTK fixture did not exercise compression and raw-output retrieval")
    save(case / "rtk-shown.stdout.bin", shown.encode())
    return dict(native_rewrite_verified=True, raw_stdout_bytes=len(expected_stdout),
                raw_stdout_sha256=digest(expected_stdout), shown_stdout_bytes=len(shown.encode()),
                shown_stdout_sha256=digest(shown.encode()), raw_output_retrieval_verified=True,
                actual_sent_feedback_verified=True, raw_capture_scope="this UTF-8 stdout fixture only",
                raw_stdout=str(raw[0]))


def verify_rtk_formatter(case, expected_stdout, rtk):
    audits = list((case / "tool-artifacts").glob("*/audit.json"))
    if len(audits) != 1:
        raise ValueError("Expected one RTK pipe adapter tool capture")
    root = audits[0].parent
    audit = json.loads(audits[0].read_bytes())
    formatter = audit.get("formatter")
    if not isinstance(formatter, dict) or formatter.get("label") != "RTK v0.51 pipe hook adapter":
        raise ValueError("RTK formatter identity was not retained")
    if (formatter.get("executable_sha256") != digest(rtk.read_bytes())
            or formatter.get("input_bytes") != len(expected_stdout)
            or formatter.get("input_sha256") != digest(expected_stdout)
            or formatter.get("argv", [])[:2] != ["pipe", "-f"]):
        raise ValueError("RTK pipe formatter did not consume the exact archived raw stdout")
    for field in ("stdout", "stderr"):
        data = (root / ("formatter." + field + ".bin")).read_bytes()
        if formatter.get(field + "_bytes") != len(data) or formatter.get(field + "_sha256") != digest(data):
            raise ValueError("Incomplete formatter " + field + " artifact")
    if (json.loads((root / "formatter.status.json").read_bytes()) != formatter
            or not formatter.get("observed_output_capture_complete")
            or formatter.get("exit_code") != 0 or formatter.get("stderr_bytes") != 0
            or any(formatter.get(field) for field in ("exit_signal", "timed_out", "output_limit_exceeded",
                "spawn_error", "stdin_error", "archive_error"))):
        raise ValueError("RTK pipe formatter was not successful and completely archived")
    return dict(label=formatter["label"], argv=formatter["argv"],
                executable_sha256=formatter["executable_sha256"],
                exact_raw_formatter_input_verified=True, formatter_artifacts_verified=True)


def make_fixture(workspace, arm, fixture):
    if fixture == "auto":
        fixture = "paths"
    extra_path = workspace / "fixture-bin"
    extra_path.mkdir(mode=0o700)
    counter = workspace.parent / "fixture.executions.bin"
    record = ("fd=os.open(" + repr(str(counter)) + ",os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o600)\n"
              "os.write(fd,b'run\\n')\nos.close(fd)\n")
    if fixture == "paths":
        source = workspace / "long" / "component" / "directory" / "module.py"
        source.parent.mkdir(parents=True)
        source.write_text("".join("matching value %d\n" % i for i in range(100)))
        executable, real = "rg", shutil.which("rg")
        producer = extra_path / executable
        command = shlex.quote(str(producer)) + " -n matching long"
        producer.write_text("#!" + sys.executable + "\nimport os,sys\n" + record
                            + "os.execv(" + repr(real) + ",[" + repr(real) + "]+sys.argv[1:])\n")
        producer.chmod(0o700)
    elif fixture == "json":
        source = workspace / "fixture.json"
        source.write_text(json.dumps({"records": [{"name": "value %d" % i, "count": i} for i in range(100)]}))
        producer = extra_path / "python3"
        command = shlex.quote(str(producer)) + " -m json.tool fixture.json"
        producer.write_text("#!" + sys.executable + "\nimport os,sys\n" + record
                            + "os.execv(" + repr(sys.executable) + ",[" + repr(sys.executable) + "]+sys.argv[1:])\n")
        producer.chmod(0o700)
    else:
        if fixture == "tests":
            data = ("============================= test session starts ==============================\n"
                    "platform offline -- Python mock\n" + "".join("test_fixture.py::test_%d PASSED [%3d%%]\n" % (i, i + 1)
                    for i in range(100)) + "============================= 100 passed in 0.01s ===============================\n")
            executable, command = "pytest", "pytest -vv"
        else:
            data = ("diff --git a/fixture.py b/fixture.py\n--- a/fixture.py\n+++ b/fixture.py\n@@ -1,81 +1,81 @@\n"
                    + "".join(" before %d\n" % i for i in range(40)) + "-old\n+new\n"
                    + "".join(" after %d\n" % i for i in range(40)))
            executable, command = "git", "git diff"
        payload = workspace / "fixture.producer.stdout.bin"
        payload.write_bytes(data.encode())
        producer = extra_path / executable
        command = shlex.quote(str(producer)) + (" -vv" if executable == "pytest" else " diff")
        source = "#!" + sys.executable + "\nimport os,pathlib,sys\n"
        if executable == "git":
            real = shutil.which("git")
            source += "if sys.argv[1:]!=['diff']:os.execv(" + repr(real) + ",[" + repr(real) + "]+sys.argv[1:])\n"
        source += record + "sys.stdout.buffer.write(pathlib.Path(" + repr(str(payload)) + ").read_bytes())\n"
        producer.write_text(source)
        producer.chmod(0o700)
    return fixture, command, extra_path


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, bytes):
        data = (json.dumps(data, indent=2) + "\n").encode()
    path.write_bytes(data)
    path.chmod(0o600)


def stream(items, index):
    """Native Responses SSE, including real tool item completion semantics."""
    response = dict(id="resp_offline_%d" % index, object="response", created_at=0,
                    status="completed", model="gpt-6.1-sol", output=items,
                    usage=dict(input_tokens=10, output_tokens=2, total_tokens=12))
    events = [dict(type="response.created", response=dict(response,
                   status="in_progress", output=[]))]
    for output_index, item in enumerate(items):
        events.append(dict(type="response.output_item.added", output_index=output_index,
                           item=dict(item, status="in_progress")))
        if item["type"] == "function_call":
            events.append(dict(type="response.function_call_arguments.delta",
                               item_id=item["id"], output_index=output_index,
                               delta=item["arguments"]))
            events.append(dict(type="response.function_call_arguments.done",
                               item_id=item["id"], output_index=output_index,
                               arguments=item["arguments"]))
        elif item["type"] == "message":
            events.append(dict(type="response.output_text.delta", item_id=item["id"],
                               output_index=output_index, content_index=0,
                               delta=item["content"][0]["text"]))
        events.append(dict(type="response.output_item.done", output_index=output_index,
                           item=item))
    events.append(dict(type="response.completed", response=response))
    return b"".join(b"event: " + row["type"].encode() + b"\ndata: " +
                    json.dumps(row).encode() + b"\n\n" for row in events)


def mock_items(command, index, tool_name="exec_command", delayed=False, request=None):
    if index == 1:
        return [dict(type="function_call", id="fc_offline", call_id="call_offline",
                     name=tool_name, arguments=json.dumps(dict(cmd=command,
                     login=False, shell="/bin/bash", yield_time_ms=1000, max_output_tokens=10000)),
                     status="completed")]
    if delayed and index == 2:
        feedback = tool_feedback(request)
        match = re.search(r"Process running with session ID (\d+)", feedback)
        if not match:
            raise ValueError("Delayed fixture did not exercise native write_stdin continuation")
        return [dict(type="function_call", id="fc_wait", call_id="call_wait", name="write_stdin",
                     arguments=json.dumps(dict(session_id=int(match.group(1)), chars="",
                     yield_time_ms=10000, max_output_tokens=10000)), status="completed")]
    return [dict(id="msg_offline", type="message", role="assistant", status="completed",
                 content=[dict(type="output_text", text="OFFLINE_OK", annotations=[])])]


def provider_request_json(raw):
    if raw[:4] == b"\x28\xb5\x2f\xfd":
        raise ValueError("Mock diagnostic requires uncompressed provider input")
    return json.loads(raw)


def run_case(codex, node, output, arm, hook_script, rtk=None, skill=None,
             tool_name="exec_command", fixture="auto", shell_function=False, delayed=False):
    case = output / arm
    if case.exists():
        raise ValueError("Preserve existing diagnostic; choose a fresh output directory")
    case.mkdir(parents=True, mode=0o700)
    home, workspace = case / "home", case / "workspace"
    home.mkdir(mode=0o700)
    workspace.mkdir(mode=0o700)
    codex_home = home / ".codex"
    codex_home.mkdir(mode=0o700)
    fixture, command, fixture_bin = make_fixture(workspace, arm, fixture)
    env = dict(PATH=str(fixture_bin) + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin"),
               HOME=str(home), CODEX_HOME=str(codex_home), CODEX_API_KEY="offline-placeholder",
               CI="1", NO_COLOR="1", LANG="en_US.UTF-8", DO_NOT_TRACK="1",
               EFFICIENCY_METHOD_ARTIFACTS=str(case / "tool-artifacts"),
               EFFICIENCY_METHOD_NODE=str(node))
    if shell_function or delayed:
        if fixture != "paths":
            raise ValueError("Shell-environment and delayed fixture require --fixture paths")
        shell_init = case / "native-shell-init.sh"
        command = "rg -n matching long"
        shell_source = ('if [ "${EFFICIENCY_OUTER_SHELL_SEEN:-}" != "1" ]; then\n'
                        'export EFFICIENCY_OUTER_SHELL_SEEN=1\nrg() {\n')
        shell_source += "printf '%s\\n' run >> " + shlex.quote(str(case / "fixture.executions.bin")) + "\n"
        if delayed:
            shell_source += "sleep 3\n"
        if shell_function:
            shell_source += "printf '%s\\n' 'native-outer-shell-function-retained' >&2\n"
        shell_source += 'command ' + shlex.quote(shutil.which("rg")) + ' "$@"\n}\nfi\n'
        save(shell_init, shell_source.encode())
        env["BASH_ENV"] = str(shell_init)
    if rtk:
        env["PATH"] = str(rtk.parent) + os.pathsep + env["PATH"]
        env["RTK_TEE_DIR"] = str(case / "rtk-raw")
        env["EFFICIENCY_METHOD_RTK"] = str(rtk)
        config_root = home / "Library" / "Application Support" / "rtk" if sys.platform == "darwin" else home / ".config" / "rtk"
        save(config_root / "config.toml", b'[telemetry]\nenabled = false\n[retriever]\nmode = "tee"\ntee_on_success = true\n')
    baseline = subprocess.run(["/bin/bash", "-c", command], cwd=workspace, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    save(case / "fixture.raw.stdout.bin", baseline.stdout)
    save(case / "fixture.raw.stderr.bin", baseline.stderr)
    # The direct fixture reference is separate from the actual native tool run.
    save(case / "fixture.executions.bin", b"")
    requests = []
    errors = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                if self.path != "/v1/responses":
                    raise ValueError("Unexpected endpoint " + self.path)
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                parsed = provider_request_json(raw)
                requests.append(parsed)
                index = len(requests)
                if index > (3 if delayed else 2):
                    raise ValueError("Offline mock exceeded admitted requests")
                save(case / ("request-%02d.json" % index), parsed)
                save(case / ("request-%02d.bin" % index), raw)
                payload = stream(mock_items(command, index, tool_name, delayed, parsed), index)
                save(case / ("response-%02d.bin" % index), payload)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                errors.append(type(exc).__name__ + ": " + str(exc))
                self.send_error(400, "Offline diagnostic error")

        def do_GET(self):
            # Do not proxy anything. A pinned custom provider needs no remote
            # model metadata for this two-response protocol check.
            self.send_error(404, "No model metadata in offline mock")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = "http://127.0.0.1:%d/v1" % server.server_address[1]
    hook_enabled = arm not in ("baseline", "caveman-skill")
    config = ('model = "gpt-6.1-sol"\nmodel_provider = "offline"\n'
              'model_reasoning_effort = "medium"\nweb_search = "disabled"\n'
              + ('[features]\nhooks = true\n' if hook_enabled else '') +
              '[model_providers.offline]\nname = "Loopback offline mock"\n'
              'base_url = ' + json.dumps(endpoint) + '\nwire_api = "responses"\n'
              'env_key = "CODEX_API_KEY"\nrequires_openai_auth = false\n'
              'supports_websockets = false\nrequest_max_retries = 0\nstream_max_retries = 0\n')
    save(codex_home / "config.toml", config.encode())
    observer = case / "observe-hook.py"
    observer_source = '''import json,os,pathlib,subprocess,sys
p=json.load(sys.stdin)
root=pathlib.Path(__file__).parent
with (root/'hook-events.jsonl').open('a') as out:out.write(json.dumps(p)+'\\n')
mode=sys.argv[1]
decision={}
if p.get('hook_event_name')=='PreToolUse':
 if mode in ['off','rtk-pipe']:
  r=subprocess.run([os.environ['EFFICIENCY_METHOD_NODE'],sys.argv[2],'hook',mode],input=json.dumps(p).encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
  decision=json.loads(r.stdout)
 elif mode in ['rtk','rtk-proxy-off']:
  r=subprocess.run([sys.argv[2],'hook','codex'],input=json.dumps(p).encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
  decision=json.loads(r.stdout or '{}')
  if mode=='rtk-proxy-off' and decision.get('hookSpecificOutput',{}).get('updatedInput'):
   decision['hookSpecificOutput']['updatedInput']['command']='rtk proxy '+p['tool_input']['command']
   decision['hookSpecificOutput']['permissionDecisionReason']='Official RTK proxy compression-off ablation'
 with (root/'hook-decisions.jsonl').open('a') as out:out.write(json.dumps(decision)+'\\n')
print(json.dumps(decision))
'''
    save(observer, observer_source.encode())
    if hook_enabled:
        runner = rtk if arm in ("rtk", "rtk-proxy-off") else hook_script
        hook_command = shlex.join([sys.executable, str(observer), arm, str(runner)])
        hooks = {"hooks": {event: [{"matcher": "Bash", "hooks": [dict(type="command",
                       command=hook_command, timeout=10)]}]
                 for event in ("PreToolUse", "PostToolUse")}}
        save(codex_home / "hooks.json", hooks)
    prompt = "This is an offline protocol diagnostic. Use the supplied shell tool once, then reply OFFLINE_OK."
    if arm == "caveman-skill":
        if skill is None:
            raise ValueError("Caveman requires --caveman-skill pointing at pinned shipped SKILL.md")
        target = codex_home / "skills" / "caveman" / "SKILL.md"
        save(target, Path(skill).read_bytes())
        prompt = "$caveman\n" + prompt
    args = [str(codex), "exec", "--dangerously-bypass-approvals-and-sandbox"]
    if hook_enabled:
        args.append("--dangerously-bypass-hook-trust")
    args.extend(["--skip-git-repo-check", "--json", "-"])
    started = time.monotonic()
    try:
        try:
            proc = subprocess.run(args, input=prompt.encode(), cwd=workspace, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
        except subprocess.TimeoutExpired as exc:
            proc = subprocess.CompletedProcess(args, 124, exc.stdout or b"", exc.stderr or b"")
            errors.append("Native diagnostic exceeded its 90 second process deadline")
        save(case / "native-events.stdout.bin", proc.stdout)
        save(case / "native-events.stderr.bin", proc.stderr)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    event_file = case / "hook-events.jsonl"
    events = [json.loads(row) for row in event_file.read_text().splitlines()] if event_file.exists() else []
    decision_file = case / "hook-decisions.jsonl"
    decisions = [json.loads(row) for row in decision_file.read_text().splitlines()] if decision_file.exists() else []
    result = dict(arm=arm, native_exit_code=proc.returncode, mock_requests=len(requests),
                  actual_provider_requests=0, mock_usage_excluded_from_benchmark=True,
                  hook_events=events, hook_decisions=decisions, server_errors=errors,
                  wall_seconds=time.monotonic() - started,
                  fixture=fixture, shell_function=shell_function, delayed=delayed,
                  fixture_stdout_sha256=digest(baseline.stdout),
                  subsequent_request=str(case / ("request-%02d.json" % len(requests))))
    verification_errors = []
    try:
        if proc.returncode != 0 or len(requests) != (3 if delayed else 2) or errors:
            raise ValueError("Native process or mock provider protocol failed")
        if (case / "fixture.executions.bin").read_bytes() != b"run\n":
            raise ValueError("Native fixture program did not execute exactly once")
        result["independently_observed_fixture_executions"] = 1
        if arm in HOOK_ARMS:
            result["capture_verification"] = verify_capture(case, arm,
                events, decisions, requests, baseline.stdout, baseline.stderr,
                expect_change=not shell_function, delayed=delayed)
            if arm == "rtk-pipe" and not shell_function:
                result["rtk_formatter_verification"] = verify_rtk_formatter(case, baseline.stdout, rtk)
        elif arm in ("baseline", "caveman-skill"):
            feedback = tool_feedback(requests[-1], "call_wait" if delayed else "call_offline")
            if baseline.stdout.decode() not in feedback or baseline.stderr.decode() not in feedback:
                raise ValueError("Baseline native request lost original tool streams")
            result["baseline_actual_sent_feedback_verified"] = True
            if events or decisions or (codex_home / "hooks.json").exists():
                raise ValueError("Baseline or skill-only case unexpectedly installed native hooks")
        elif arm in ("rtk", "rtk-proxy-off"):
            if rtk is None or shell_function or delayed:
                raise ValueError("RTK requires a pinned binary and the synchronous fixture")
            result["rtk_verification"] = verify_rtk(case, events, decisions, requests[-1],
                                                     baseline.stdout, arm == "rtk-proxy-off")
        if arm == "caveman-skill":
            skill_text = Path(skill).read_text()
            skill_body = skill_text.split("---", 2)[-1].strip() if skill_text.startswith("---") else skill_text.strip()
            if skill_body not in json.dumps(requests[0], ensure_ascii=False):
                # Compare decoded content rather than escaped JSON source.
                texts = [part.get("text", "") for row in requests[0].get("input", [])
                         for part in row.get("content", []) if isinstance(part, dict)]
                if not any(skill_body in text for text in texts):
                    raise ValueError("Pinned Caveman skill body was not loaded into native provider request")
            result["caveman_skill_body_loaded"] = True
    except (ValueError, KeyError, OSError, UnicodeError) as exc:
        verification_errors.append(type(exc).__name__ + ": " + str(exc))
    result["verification_errors"] = verification_errors
    result["verified"] = not verification_errors
    save(case / "proof.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", type=Path, required=True)
    parser.add_argument("--node", type=Path, default=Path(shutil.which("node") or "node"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=sorted(HOOK_ARMS | {"baseline", "caveman-skill", "rtk", "rtk-proxy-off"}),
                        default=["baseline", "off"])
    parser.add_argument("--rtk", type=Path)
    parser.add_argument("--caveman-skill", type=Path)
    parser.add_argument("--tool-name", default="exec_command")
    parser.add_argument("--fixture", choices=["auto", "paths", "json", "tests", "diff"], default="auto")
    parser.add_argument("--shell-function", action="store_true")
    parser.add_argument("--delayed", action="store_true")
    args = parser.parse_args()
    if any(arm in {"rtk", "rtk-proxy-off", "rtk-pipe"} for arm in args.arms) and args.rtk is None:
        raise SystemExit("RTK diagnostic arms require an independently pinned --rtk binary")
    if args.rtk and subprocess.check_output([str(args.rtk), "--version"], text=True).strip() != "rtk 0.51.0":
        raise SystemExit("Expected exact RTK 0.51.0")
    version = subprocess.check_output([str(args.codex), "--version"], text=True).strip()
    if version != EXPECTED_CODEX_VERSION:
        raise SystemExit("Expected exact %s; got %s" % (EXPECTED_CODEX_VERSION, version))
    if not shutil.which("rg"):
        raise SystemExit("Offline fixture requires ripgrep")
    hook_script = Path(__file__).resolve().parents[1] / "methods" / "hook-compression.cjs"
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Agents can update the working copy while a diagnostic runs. Execute and
    # identify an immutable private source copy instead of hashing a later edit.
    source_root = args.output / "sources"
    source_root.mkdir(mode=0o700)
    protocol_source = Path(__file__).read_bytes()
    hook_source = hook_script.read_bytes()
    save(source_root / Path(__file__).name, protocol_source)
    hook_script = source_root / hook_script.name
    save(hook_script, hook_source)
    results = [run_case(args.codex, args.node, args.output, arm, hook_script,
                        args.rtk, args.caveman_skill, args.tool_name, args.fixture,
                        args.shell_function, args.delayed) for arm in args.arms]
    save(args.output / "proof.json", dict(codex_version=version, codex_binary_sha256=digest(args.codex.read_bytes()),
         hook_source_sha256=digest(hook_source), protocol_script_sha256=digest(protocol_source),
         platform=dict(system=platform.system(), machine=platform.machine(), release=platform.release()),
         rtk_binary_sha256=digest(args.rtk.read_bytes()) if args.rtk else None,
         caveman_skill_sha256=digest(args.caveman_skill.read_bytes()) if args.caveman_skill else None,
         actual_provider_requests=0, mock_usage_excluded_from_benchmark=True, cases=results))
    print(json.dumps([dict(arm=r["arm"], fixture=r["fixture"], verified=r["verified"],
         native_exit_code=r["native_exit_code"], mock_requests=r["mock_requests"],
         actual_provider_requests=0, verification_errors=r["verification_errors"],
         capture_verification=r.get("capture_verification"), rtk_verification=r.get("rtk_verification"))
         for r in results], indent=2))
    if any(not r["verified"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
