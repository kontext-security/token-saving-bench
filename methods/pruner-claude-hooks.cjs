#!/usr/bin/env node
'use strict';

// SWE-Pruner (agent question) for native Claude Code: the Codex `swe-pruner` arm
// (pruner-hooks.cjs; Ayanami1314/swe-pruner@96171b5, weights ayanami-kitasan/code-pruner@863cee3)
// on Claude Code's hooks. No provider calls or history rewriting. SessionStart adds the
// authors' context-focus-question instructions once per session. When a Bash command
// ends with `# context_focus_question: ...`, PostToolUse sends its stdout to the pinned
// model served on the VM host (EFFICIENCY_PRUNER_URL) and `updatedToolOutput` shows the
// result with the authors' framing, before the model first sees it. Claude Code runs
// the command itself (the comment line is inert in bash), so no command wrapper is
// needed. Stderr, the exit status, other tools and outputs Claude Code already saved to
// a file (over its 30,000-character limit) are unchanged. Pruned lines are not
// recoverable by the agent; the raw stdout stays in method-artifacts for audit.
// Question parsing, framing, pruner calls and fail-open are pruner-hooks.cjs's.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const crypto = require('node:crypto');
const { PROFILE, focus, sessionStart, transform } = require('./pruner-hooks.cjs');

const ARM = 'swe-pruner';
const MAX_HOOK_BYTES = 8 * 1024 * 1024;

function sha(bytes) { return crypto.createHash('sha256').update(bytes).digest('hex'); }

function artifactsRoot() {
  return path.resolve(process.env.EFFICIENCY_METHOD_ARTIFACTS
    || path.join(process.env.HOME || os.homedir(), 'method-artifacts'));
}

function privateWrite(filename, data) {
  fs.writeFileSync(filename, data, { mode: 0o600 });
}

// Returns [updated tool response or null, audit].
async function postTool(payload, root = artifactsRoot()) {
  const started = process.hrtime.bigint();
  const name = payload && payload.tool_name, response = payload && payload.tool_response;
  const input = (payload && payload.tool_input) || {};
  const audit = { version: 1, harness: 'claude-code', arm: ARM, tool: name, tool_use_id: payload && payload.tool_use_id,
    changed: false, reason: null, raw_stdout_bytes: 0, shown_stdout_bytes: 0, prepare_ms: 0, transformation_ms: 0,
    pruner_profile: PROFILE };
  let updated = null, directory = null;
  try {
    if (name !== 'Bash' || !response || typeof response.stdout !== 'string' || typeof input.command !== 'string') {
      audit.reason = 'unsupported_tool_output';
    } else {
      const raw = Buffer.from(response.stdout);
      const parsed = focus(input.command);
      Object.assign(audit, { raw_stdout_bytes: raw.length, shown_stdout_bytes: raw.length, raw_stdout_sha256: sha(raw),
        command_sha256: sha(Buffer.from(input.command)), question: parsed.question,
        question_source: parsed.question === null ? null : 'context_focus_question',
        marker_misplaced: parsed.marker_misplaced });
      fs.mkdirSync(root, { recursive: true, mode: 0o700 });
      directory = path.join(root, crypto.randomUUID());
      fs.mkdirSync(directory, { mode: 0o700 });
      privateWrite(path.join(directory, 'raw.stdout.bin'), raw);
      if (response.persistedOutputPath) {
        audit.reason = 'claude_persisted_output';
      } else {
        const transformStarted = process.hrtime.bigint();
        const result = await transform(raw, { arm: ARM, question: parsed.question,
          marker_misplaced: parsed.marker_misplaced }, directory);
        audit.transformation_ms = Number(process.hrtime.bigint() - transformStarted) / 1e6;
        Object.assign(audit, result.audit, { shown_stdout_bytes: result.bytes.length });
        if (result.audit.changed) {
          updated = { ...response, stdout: result.bytes.toString('utf8') };
          privateWrite(path.join(directory, 'shown.stdout.bin'), result.bytes);
          audit.shown_stdout_sha256 = sha(result.bytes);
        }
      }
    }
  } catch (error) {
    updated = null;
    Object.assign(audit, { changed: false, reason: 'hook_error_fail_open', error: error.code || error.name });
    audit.shown_stdout_bytes = audit.raw_stdout_bytes;
  }
  audit.formatter_ms = Number(process.hrtime.bigint() - started) / 1e6;
  try {
    if (directory) privateWrite(path.join(directory, 'audit.json'), JSON.stringify(audit, null, 2) + '\n');
  } catch (_) { /* Audit is best effort. */ }
  return [updated, audit];
}

async function main() {
  const mode = process.argv[2], arm = process.argv[3];
  if (!['post-tool', 'session-start'].includes(mode) || arm !== ARM) { process.exitCode = 2; return; }
  const chunks = [];
  let size = 0;
  for await (const chunk of process.stdin) {
    chunks.push(chunk);
    size += chunk.length;
    if (size > MAX_HOOK_BYTES) { process.stdout.write('{}\n'); return; }
  }
  let decision = {};
  try {
    const payload = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    if (mode === 'session-start') decision = sessionStart(payload, arm);
    else if (payload.hook_event_name === 'PostToolUse') {
      const [updated] = await postTool(payload);
      if (updated) decision = { hookSpecificOutput: { hookEventName: 'PostToolUse', updatedToolOutput: updated } };
    }
  } catch (_) { /* Unsupported hook inputs leave the session untouched. */ }
  process.stdout.write(JSON.stringify(decision) + '\n');
}

module.exports = { ARM, postTool };
if (require.main === module) main().catch(() => { process.stdout.write('{}\n'); });
