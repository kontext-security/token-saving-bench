"""Admission proof validation; these tests never invoke a model or Codex."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location(
    "check_codex_compression_hooks",
    Path(__file__).resolve().parents[1] / "scripts" / "check-codex-compression-hooks.py")
PROTOCOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROTOCOL)


class HookProtocolAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.case = Path(self.temp.name)
        self.raw = b"long/component/file.py:1:value\n" * 10
        self.shown = b"@file long/component/file.py\n1:value\n"
        self.stderr = b""
        self.root = self.case / "tool-artifacts" / "fixture"
        self.root.mkdir(parents=True)
        self.audit = dict(raw_capture_complete=True, native_group_entry_verified=True,
                          native_group_entry_count=1, changed=True)
        (self.case / "fixture.executions.bin").write_bytes(b"run\n")
        for field, filename, data in (
                ("raw_stdout", "raw.stdout.bin", self.raw),
                ("raw_stderr", "raw.stderr.bin", self.stderr),
                ("shown_stdout", "shown.stdout.bin", self.shown)):
            (self.root / filename).write_bytes(data)
            self.audit[field + "_bytes"] = len(data)
            self.audit[field + "_sha256"] = PROTOCOL.digest(data)
        self.write_audit()
        self.events = [dict(hook_event_name="PreToolUse", tool_name="Bash",
                            tool_input=dict(command="rg -n value long")),
                       dict(hook_event_name="PostToolUse", tool_name="Bash",
                            tool_response=self.shown.decode())]
        self.decisions = [dict(hookSpecificOutput=dict(hookEventName="PreToolUse",
                              permissionDecision="allow", updatedInput=dict(command="capture fixture")))]
        self.requests = [dict(input=[]), dict(input=[dict(type="function_call_output",
                         call_id="call_offline", output="Output:\n" + self.shown.decode())])]

    def write_audit(self):
        (self.root / "audit.json").write_text(json.dumps(self.audit))

    def verify(self):
        return PROTOCOL.verify_capture(self.case, "rtk-pipe", self.events,
                                       self.decisions, self.requests, self.raw, self.stderr)

    def test_complete_bytes_in_actual_provider_feedback_are_admitted(self):
        proof = self.verify()
        self.assertTrue(proof["raw_capture_verified"])
        self.assertTrue(proof["actual_sent_feedback_verified"])
        # Native canonical Bash hooks omit original exec shell/login/yield metadata.
        self.assertEqual(["command"], proof["native_canonical_input_keys"])

    def test_hook_event_without_native_update_is_rejected(self):
        self.decisions[0] = {}
        with self.assertRaisesRegex(ValueError, "admit the rewritten"):
            self.verify()

    def test_truncated_raw_artifact_is_rejected(self):
        (self.root / "raw.stdout.bin").write_bytes(self.raw[:-1])
        with self.assertRaisesRegex(ValueError, "inconsistent raw_stdout"):
            self.verify()

    def test_successful_local_capture_does_not_establish_provider_fidelity(self):
        self.requests[-1]["input"][0]["output"] = "Output:\n" + self.shown[:-1].decode()
        with self.assertRaisesRegex(ValueError, "Actual subsequent provider request"):
            self.verify()

    def test_native_post_hook_truncation_is_rejected(self):
        self.events[-1]["tool_response"] = self.shown[:-1].decode()
        with self.assertRaisesRegex(ValueError, "PostToolUse"):
            self.verify()

    def test_second_execution_is_rejected_even_with_matching_bytes(self):
        (self.case / "fixture.executions.bin").write_bytes(b"run\nrun\n")
        with self.assertRaisesRegex(ValueError, "exactly once"):
            self.verify()

    def test_unverified_shell_group_is_rejected(self):
        self.audit["native_group_entry_verified"] = False
        self.write_audit()
        with self.assertRaisesRegex(ValueError, "group entry"):
            self.verify()

    def test_recorded_hashes_cannot_hide_changed_shell_environment(self):
        altered = self.raw + b"unexpected profile output\n"
        (self.root / "raw.stdout.bin").write_bytes(altered)
        self.audit["raw_stdout_bytes"] = len(altered)
        self.audit["raw_stdout_sha256"] = PROTOCOL.digest(altered)
        self.write_audit()
        with self.assertRaisesRegex(ValueError, "shell environment"):
            self.verify()

    def test_duplicate_or_missing_tool_feedback_is_rejected(self):
        row = self.requests[-1]["input"][0]
        for rows in ([], [row, row]):
            with self.subTest(rows=len(rows)):
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    PROTOCOL.tool_feedback(dict(input=rows))


if __name__ == "__main__":
    unittest.main()
