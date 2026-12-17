#!/usr/bin/env node
'use strict';

// SWE-Pruner arms for native Codex (Ayanami1314/swe-pruner@96171b5, weights
// ayanami-kitasan/code-pruner@863cee3). No provider calls or history rewriting.
// Shell stdout is captured once in the native shell and, before Codex sees it,
// filtered by the pinned pruner model served on the VM host (EFFICIENCY_PRUNER_URL).
// `swe-pruner` follows the authors' mini-swe-agent integration: SessionStart asks for
// an optional context focus question, given as a final comment line of the command.
// `swe-pruner-task` needs no agent cooperation: UserPromptSubmit saves the ticket text
// and every large output is filtered against it. Pruned lines are not recoverable by
// the agent; the raw output stays in method-artifacts for audit.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const http = require('node:http');
const crypto = require('node:crypto');
const { TextDecoder } = require('node:util');

const ARMS = new Set(['swe-pruner', 'swe-pruner-task']);
const MAX_HOOK_BYTES = 1024 * 1024;
const MAX_TRANSFORM_BYTES = 2 * 1024 * 1024;
const MAX_RESPONSE_BYTES = 8 * 1024 * 1024;
// The authors' templates/pruner.yaml client settings: outputs of at most min_chars
// characters are never sent. max_chars bounds CPU inference (not in the original).
const PROFILE = { threshold: 0.5, min_chars: 500, max_chars: 65536, chunk_overlap_tokens: 50,
  timeout_ms: 120000, attempts: 3 };
const TASK_FILE = 'current-task.txt';
// NativeAgent's fixed ticket preamble carries no task information.
const STOCK_PREAMBLE = 'Complete the task in this isolated repository. Do not modify tests or grader infrastructure. '
  + 'Do not seek reference solutions. When finished, give a short final answer.\n\n';
const MARKER = /^[ \t]*#[ \t]*context_focus_question[ \t]*:(.*)$/i;
// The authors' observation framing (mini-swe-agent agents/default.py _apply_pruner).
const FRAMING = {
  error: message => '[Pruner Error]: ' + message + '\n\nOriginal Output:\n',
  all: 'All outputs are judged as relevent! Output:\n',
  pruned: 'Filtered some unrelevant parts judged by your context_focus_question, good try! Filtered Output:\n',
  task_pruned: 'Filtered some unrelevant parts judged by the task description. Filtered Output:\n',
};
// templates/pruner.yaml instructions, adapted from a <context_focus_question> block
// after the bash block to a final comment line of the Codex shell command.
const FOCUS_GUIDE = [
  'Context focus question (optional): large shell outputs can be filtered by a code model before you see',
  'them, keeping only the parts relevant to a question you give. To give one, end the shell command with a',
  'final comment line:',
  '# context_focus_question: <your question>',
  'The command itself runs unchanged. Outputs over 500 characters are then filtered; omit the line when you',
  'want to see the full output (e.g. `ls` or other short outputs).',
  'Question requirements:',
  '- The question MUST be a complete, self-contained question (not keywords or phrases).',
  '- It should be specific enough to filter effectively.',
  '- It should NOT contain file-level info (e.g. filenames, line numbers), as the filter model only processes',
  '  direct command output. For such info, use tools like grep/sed and leave the question out.',
  'Examples of a good context_focus_question:',
  '- Find where the [some logic] is implemented in the [some class/function]?',
  '- Given [some background], [some problem]?',
  '- Locate the [some logic]?',
  '- How can the code implement [some feature]?',
  '- [some combination of the above, like background + origin problem + current purpose + specific attention area]',
  'Examples of a bad context_focus_question:',
  '- load_raw function (too vague)',
  '- lines 50-100 of data_loader.py (contains file-level info)',
  '- fix the bug in rwkv6.py (too vague)',
  'Giving some context for the question is better for more effective filtering.',
  'Since the filter is enabled, prefer reading files fully instead of using grep/find first. Filtered output',
  'might miss some details, so it is highly recommended to use `cat -n` or `nl -ba` with a context focus',
  'question, so you can see the line numbers. If you looked at the filtered output and need more context, you',
  'can always use `sed` without a context focus question to read more lines before/after the relevant lines.',
  'Example:',
  'nl -ba src/package/loader.py',
  '# context_focus_question: Given that cached entries are sometimes served after expiry, where does the loader decide an entry is stale and refresh it?',
].join('\n');

function sha(bytes) { return crypto.createHash('sha256').update(bytes).digest('hex'); }
function quote(text) { return "'" + text.replace(/'/g, "'\\''") + "'"; }
function codePoints(text) { let count = 0; for (const _ of text) count++; return count; }

// Compound commands are wrapped as one native-shell group. Skip anything that
// could leave the shell, background output past the group, or need a terminal.
function groupable(command) {
  if (typeof command !== 'string' || !command.trim() || command.includes('\0')) return false;
  if (/(^|[^\w-])(exit|exec|logout|trap|wait|disown|fg|bg|nohup|setsid)([^\w-]|$)/.test(command)) return false;
  if (/(^|[^\w-])set\s+(-\w*e|-o\s+errexit)/.test(command)) return false;
  if (/(^|[^&>|])&(?![&>])/.test(command.replace(/[0-9]?>&[0-9-]/g, ''))) return false;
  if (/\$\$|\bkill\b/.test(command)) return false;
  return true;
}

// The question is the command's last nonblank line `# context_focus_question: ...`.
// That line and any blank lines after it are removed before the command runs; the
// rest is a byte-identical prefix. A marker right after a backslash continuation is
// left in place (removing it would join the wrapper's next line) and treated as absent.
function focus(command) {
  const none = { command, question: null, marker_misplaced: /context_focus_question/i.test(command || '') };
  if (typeof command !== 'string') return none;
  const lines = command.split('\n');
  let last = lines.length - 1;
  while (last >= 0 && !lines[last].trim()) last--;
  const match = last >= 0 ? MARKER.exec(lines[last].replace(/\r$/, '')) : null;
  if (!match) return none;
  const stripped = lines.slice(0, last).join('\n');
  if (/\\$/.test(stripped)) return none;
  return { command: stripped, question: match[1].trim() || null,
    marker_misplaced: /context_focus_question/i.test(stripped) };
}

function hook(payload, arm, script = __filename, node = process.execPath) {
  if (!ARMS.has(arm) || !payload || payload.hook_event_name !== 'PreToolUse'
      || !['Bash', 'exec_command'].includes(payload.tool_name)) return {};
  const input = payload.tool_input;
  if (!input || typeof input !== 'object' || Array.isArray(input)
      || typeof input.command !== 'string' || input.tty === true || input.interactive === true) return {};
  const parsed = arm === 'swe-pruner' ? focus(input.command)
    : { command: input.command, question: null, marker_misplaced: false };
  if (!groupable(parsed.command)) return {};
  const capture = { version: 2, arm, command: parsed.command, question: parsed.question,
    marker_misplaced: parsed.marker_misplaced, session_id: payload.session_id || null,
    turn_id: payload.turn_id || null, tool_use_id: payload.tool_use_id || null, cwd: payload.cwd || null,
    original_input: input };
  return { hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision: 'allow',
    updatedInput: { ...input, command: wrapperCommand(capture, script, node) } } };
}

function sessionStart(payload, arm) {
  // Resumed session tickets already carry the instructions in their history.
  if (arm !== 'swe-pruner' || !payload || payload.hook_event_name !== 'SessionStart'
      || payload.source !== 'startup') return {};
  return { hookSpecificOutput: { hookEventName: 'SessionStart', additionalContext: FOCUS_GUIDE } };
}

function artifactRoot() {
  return path.resolve(process.env.EFFICIENCY_METHOD_ARTIFACTS
    || path.join(process.env.HOME || os.homedir(), 'method-artifacts'));
}

function privateJson(filename, value) {
  fs.writeFileSync(filename, JSON.stringify(value, null, 2) + '\n', { mode: 0o600 });
  fs.chmodSync(filename, 0o600);
}

// Each ticket's prompt replaces the saved task text; the model never sees this file.
function userPrompt(payload, arm) {
  if (arm !== 'swe-pruner-task' || !payload || payload.hook_event_name !== 'UserPromptSubmit'
      || typeof payload.prompt !== 'string') return {};
  const task = payload.prompt.startsWith(STOCK_PREAMBLE) ? payload.prompt.slice(STOCK_PREAMBLE.length) : payload.prompt;
  const root = artifactRoot();
  fs.mkdirSync(root, { recursive: true, mode: 0o700 });
  const temporary = path.join(root, '.' + TASK_FILE + '.' + crypto.randomUUID());
  fs.writeFileSync(temporary, task, { mode: 0o600 });
  fs.renameSync(temporary, path.join(root, TASK_FILE));
  return {};
}

function wrapperCommand(payload, script = __filename, node = process.execPath) {
  // The native runner has already chosen/initialized its shell. A command group
  // runs inside that same shell: no extra login, env reset, cwd change or stdin
  // consumption. Exactly one branch invokes the original command. The formatter
  // only reads captured files; it can never replay the command.
  const prefix = '__eff_' + crypto.randomUUID().replace(/-/g, '');
  const encoded = Buffer.from(JSON.stringify({ ...payload, group_entry_token: prefix })).toString('base64');
  const prepare = quote(node) + ' ' + quote(script) + ' prepare ' + quote(encoded);
  const finish = quote(node) + ' ' + quote(script) + ' finish';
  return 'if ' + prefix + '_dir="$(' + prepare + ')"; then\n'
    + '  {\n'
    + "command printf '%s\\n' " + quote(prefix) + ' > "$' + prefix + '_dir/group.started.bin"\n'
    + payload.command + '\n'
    + '  } > "$' + prefix + '_dir/raw.stdout.bin" 2> "$' + prefix + '_dir/raw.stderr.bin"\n'
    + '  ' + prefix + '_exit=$?\n'
    + '  ' + finish + ' "$' + prefix + '_dir" "$' + prefix + '_exit"\n'
    + 'else\n' + payload.command + '\nfi';
}

function prepare(encoded) {
  const started = process.hrtime.bigint();
  let payload;
  try { payload = JSON.parse(Buffer.from(encoded, 'base64').toString('utf8')); } catch (_) { return null; }
  if (!payload || payload.version !== 2 || !ARMS.has(payload.arm)
      || typeof payload.command !== 'string' || payload.command.includes('\0')
      || !(payload.question === null || typeof payload.question === 'string')
      || !/^__eff_[a-f0-9]{32}$/.test(payload.group_entry_token)) return null;
  // Preparing files never reads stdin or starts a shell/tool. A failure lets the
  // native shell run its original command once, without claiming capture proof.
  try {
    const root = artifactRoot();
    fs.mkdirSync(root, { recursive: true, mode: 0o700 });
    fs.chmodSync(root, 0o700);
    const invocation = crypto.randomUUID(), directory = path.join(root, invocation);
    fs.mkdirSync(directory, { mode: 0o700 });
    for (const name of ['raw.stdout.bin', 'raw.stderr.bin', 'group.started.bin']) {
      fs.closeSync(fs.openSync(path.join(directory, name), 'wx', 0o600));
    }
    privateJson(path.join(directory, 'command.json'), { ...payload, invocation,
      shell_policy: 'native outer-shell command group; no additional shell or login initialization',
      stdin_policy: 'original native-shell stdin; prepare/finish never read stdin',
      command_sha256: sha(Buffer.from(payload.command)), native_cwd: process.cwd(),
      started_hrtime_ns: started.toString(), prepare_ms: Number(process.hrtime.bigint() - started) / 1e6 });
    return directory;
  } catch (_) { return null; }
}

// One POST to the pruner; resolves, never rejects. Only refused/reset connections
// and 503 (queue full) are retried: a timed-out request may still be running.
function post(url, body, timeoutMs) {
  return new Promise(resolve => {
    let settled = false, timer;
    const done = value => { if (!settled) { settled = true; clearTimeout(timer); resolve(value); } };
    let request;
    try {
      request = http.request(new URL('/prune', url), { method: 'POST', agent: false,
        headers: { 'Content-Type': 'application/json', 'Content-Length': body.length } }, response => {
        const chunks = [];
        let size = 0;
        response.on('data', chunk => { size += chunk.length; if (size <= MAX_RESPONSE_BYTES) chunks.push(chunk); });
        response.on('end', () => done({ status: response.statusCode, body: Buffer.concat(chunks),
          oversize: size > MAX_RESPONSE_BYTES }));
        response.on('error', error => done({ error: error.message, retry: true }));
      });
    } catch (error) { done({ error: error.message, retry: false }); return; }
    timer = setTimeout(() => {
      done({ error: 'Pruner request timed out after ' + timeoutMs + ' ms', retry: false });
      request.destroy();
    }, timeoutMs);
    request.on('error', error => done({ error: error.message,
      retry: ['ECONNREFUSED', 'ECONNRESET', 'EHOSTUNREACH', 'ENETUNREACH', 'EPIPE'].includes(error.code) }));
    request.end(body);
  });
}

async function callPruner(question, text) {
  const url = process.env.EFFICIENCY_PRUNER_URL;
  const started = process.hrtime.bigint();
  const elapsed = () => Number(process.hrtime.bigint() - started) / 1e6;
  if (!url) return { error: 'EFFICIENCY_PRUNER_URL is not set', attempts: 0, ms: 0 };
  const body = Buffer.from(JSON.stringify({ query: question, code: text, threshold: PROFILE.threshold,
    always_keep_first_frags: false, chunk_overlap_tokens: PROFILE.chunk_overlap_tokens, include_token_scores: false }));
  let error = null;
  for (let attempt = 1; attempt <= PROFILE.attempts; attempt++) {
    const result = await post(url, body, PROFILE.timeout_ms);
    let response = null;
    if (result.status === 200 && !result.oversize) {
      try { response = JSON.parse(result.body.toString('utf8')); } catch (_) { response = null; }
      const valid = response && typeof response === 'object' && typeof response.pruned_code === 'string'
        && Number.isInteger(response.origin_token_cnt) && Number.isInteger(response.left_token_cnt)
        && (response.error_msg === null || response.error_msg === undefined || typeof response.error_msg === 'string');
      if (valid) return { response, attempts: attempt, ms: elapsed() };
      return { error: 'Invalid pruner response', attempts: attempt, ms: elapsed() };
    }
    if (result.status !== undefined) {
      let detail = '';
      try { detail = JSON.parse(result.body.toString('utf8')).error_msg || ''; } catch (_) { /* Non-JSON body. */ }
      error = 'HTTP ' + result.status + (detail ? ': ' + detail : '');
      if (result.status !== 503) return { error, attempts: attempt, ms: elapsed() };
    } else {
      error = result.error;
      if (!result.retry) return { error, attempts: attempt, ms: elapsed() };
    }
  }
  return { error, attempts: PROFILE.attempts, ms: elapsed() };
}

function readTask(directory) {
  try { return { question: fs.readFileSync(path.join(path.dirname(directory), TASK_FILE), 'utf8') }; }
  catch (error) { return { question: null, task_file_error: error.code || error.name }; }
}

async function transform(raw, payload, directory) {
  const bytes = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
  const arm = payload.arm;
  const faithful = arm === 'swe-pruner';
  let question = null, details = {};
  if (faithful) question = payload.question || null;
  else ({ question, ...details } = readTask(directory));
  if (question !== null && !question.trim()) question = null;
  const base = { arm, question_source: question === null ? null : faithful ? 'context_focus_question' : 'task_prompt',
    question_chars: question === null ? 0 : codePoints(question),
    question_sha256: question === null ? null : sha(Buffer.from(question)),
    question: faithful ? question : null, marker_misplaced: Boolean(payload.marker_misplaced), ...details,
    prune_attempted: false, information_removed: false, recoverable_from_file: false };
  const result = (shown, audit) => ({ bytes: shown, audit: { ...base, ...audit,
    changed: !shown.equals(bytes), raw_bytes: bytes.length, shown_bytes: shown.length } });
  const unchanged = (reason, audit = {}) => result(bytes, { reason, ...audit });
  if (!bytes.length) return unchanged('empty_output');
  if (question === null) return unchanged('no_question');
  if (bytes.length > MAX_TRANSFORM_BYTES) return unchanged('capture_limit');
  if (bytes.includes(0)) return unchanged('binary_nul');
  let text;
  try { text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes); }
  catch (_) { return unchanged('invalid_utf8'); }
  if (!Buffer.from(text).equals(bytes)) return unchanged('nonroundtrip_utf8');
  const chars = codePoints(text);
  // The authors' client skips outputs of at most min_chars; their agent still
  // frames them as fully relevant when a question was given.
  if (chars <= PROFILE.min_chars) {
    return faithful ? result(Buffer.from(FRAMING.all + text), { reason: 'below_min_chars', input_chars: chars,
      framing: 'all_relevant' }) : unchanged('below_min_chars', { input_chars: chars });
  }
  if (chars > PROFILE.max_chars) return unchanged('above_max_chars', { input_chars: chars });
  const call = await callPruner(question, text);
  const response = call.response || {};
  const metrics = { prune_attempted: true, input_chars: chars, pruner_ms: call.ms, pruner_attempts: call.attempts,
    pruner_error: call.error || response.error_msg || null, pruner_request_id: response.request_id || null,
    pruner_queue_ms: response.queue_ms ?? null, pruner_infer_ms: response.infer_ms ?? null,
    pruner_server_ms: response.server_ms ?? null, input_tokens: response.origin_token_cnt ?? null,
    kept_tokens: response.left_token_cnt ?? null, model_input_tokens: response.model_input_token_cnt ?? null,
    relevance_score: response.score ?? null, chunks: response.chunks ?? null,
    total_lines: text.split('\n').length - (text.endsWith('\n') ? 1 : 0),
    kept_lines: Array.isArray(response.kept_frags) ? response.kept_frags.length : null };
  try {
    privateJson(path.join(directory, 'pruner.json'), { request: { query: question, code_file: 'raw.stdout.bin',
      code_sha256: sha(bytes), threshold: PROFILE.threshold, always_keep_first_frags: false,
      chunk_overlap_tokens: PROFILE.chunk_overlap_tokens }, response: call.response || null, error: call.error || null });
  } catch (_) { /* The audit still records the call. */ }
  if (metrics.pruner_error) {
    return result(Buffer.from(FRAMING.error(metrics.pruner_error) + text), { ...metrics,
      reason: 'pruner_error_fail_open', framing: 'pruner_error' });
  }
  if (response.left_token_cnt === response.origin_token_cnt) {
    return faithful ? result(Buffer.from(FRAMING.all + text), { ...metrics, reason: 'all_relevant',
      framing: 'all_relevant', kept_chars: chars }) : unchanged('all_relevant', { ...metrics, kept_chars: chars });
  }
  // The authors' renderer drops the final newline, so equal token counts are rare.
  const shown = Buffer.from((faithful ? FRAMING.pruned : FRAMING.task_pruned) + response.pruned_code);
  return result(shown, { ...metrics, reason: 'pruned', framing: 'pruned',
    information_removed: response.pruned_code !== text.replace(/\n$/, ''),
    kept_chars: codePoints(response.pruned_code), acceptance_unit: 'pruner_tokens_not_native_tokens' });
}

function writeAll(fd, bytes) {
  let offset = 0;
  while (offset < bytes.length) {
    const written = fs.writeSync(fd, bytes, offset, bytes.length - offset);
    if (!written) throw new Error('Incomplete artifact write');
    offset += written;
  }
}

async function finish(directory, exitCode) {
  // A formatter failure must not cause another command execution. Keep the native
  // exit status, capture exact bytes where possible, and fail open to raw stdout.
  if (typeof directory !== 'string' || !path.isAbsolute(directory)
      || !Number.isInteger(exitCode) || exitCode < 0 || exitCode > 255) return 2;
  const formatStarted = process.hrtime.bigint();
  const filenames = name => path.join(directory, name);
  let payload, archiveError = null, pipeError = null, shownFd, groupEntryVerified = false;
  let rawStdoutBytes = 0, rawStderrBytes = 0, shownBytes = 0;
  const stdoutHash = crypto.createHash('sha256'), stderrHash = crypto.createHash('sha256');
  const shownHash = crypto.createHash('sha256');
  let transformationMs = 0, result = { audit: { changed: false, reason: 'formatter_error_fail_open' } };
  const errorName = error => error.code || error.name;
  process.stdout.on('error', error => { pipeError = errorName(error); });
  process.stderr.on('error', error => { pipeError = errorName(error); });
  async function emit(stream, bytes) {
    if (pipeError) return;
    await new Promise(resolve => stream.write(bytes, error => {
      if (error) pipeError = errorName(error);
      resolve();
    }));
  }
  async function show(bytes) {
    shownHash.update(bytes); shownBytes += bytes.length;
    if (shownFd !== undefined) {
      try { writeAll(shownFd, bytes); } catch (error) { archiveError = archiveError || errorName(error); }
    }
    await emit(process.stdout, bytes);
  }
  // Fixed-size reads keep passthrough bounded even for arbitrarily large output.
  async function readFile(name, consume) {
    let fd;
    try {
      fd = fs.openSync(filenames(name), 'r');
      const buffer = Buffer.alloc(64 * 1024);
      for (;;) {
        const count = fs.readSync(fd, buffer, 0, buffer.length, null);
        if (!count) break;
        await consume(buffer.subarray(0, count));
      }
      fs.fsyncSync(fd);
    } catch (error) { archiveError = archiveError || errorName(error); }
    finally { if (fd !== undefined) fs.closeSync(fd); }
  }
  try {
    payload = JSON.parse(fs.readFileSync(filenames('command.json'), 'utf8'));
    if (!payload || payload.version !== 2 || !ARMS.has(payload.arm)
        || typeof payload.command !== 'string') throw new Error('Invalid prepared command');
    try {
      const marker = fs.readFileSync(filenames('group.started.bin'));
      groupEntryVerified = typeof payload.group_entry_token === 'string'
        && marker.equals(Buffer.from(payload.group_entry_token + '\n'));
    } catch (_) { /* A missing marker never proves original command execution. */ }
    if (!groupEntryVerified) archiveError = 'native_group_entry_unverified';
    rawStderrBytes = fs.statSync(filenames('raw.stderr.bin')).size;
    const stdoutSize = fs.statSync(filenames('raw.stdout.bin')).size;
    shownFd = fs.openSync(filenames('shown.stdout.bin'), 'wx', 0o600);
    if (stdoutSize <= MAX_TRANSFORM_BYTES) {
      const raw = fs.readFileSync(filenames('raw.stdout.bin'));
      stdoutHash.update(raw); rawStdoutBytes = raw.length;
      const transformStarted = process.hrtime.bigint();
      try { result = !groupEntryVerified
        ? { bytes: raw, audit: { arm: payload.arm, changed: false, reason: 'group_entry_unverified_fail_open' } }
        : await transform(raw, payload, directory); }
      catch (_) { result = { bytes: raw, audit: { arm: payload.arm, changed: false, reason: 'transform_exception_fail_open' } }; }
      transformationMs = Number(process.hrtime.bigint() - transformStarted) / 1e6;
      await show(result.bytes);
    } else {
      result = { audit: { arm: payload.arm, changed: false, reason: 'capture_limit_streaming' } };
      await readFile('raw.stdout.bin', async bytes => {
        stdoutHash.update(bytes); rawStdoutBytes += bytes.length; await show(bytes);
      });
    }
  } catch (error) {
    archiveError = archiveError || errorName(error);
    // Setup failed before any bytes were emitted. Never replay a partly emitted
    // stream; this fallback is only raw file delivery, not original tool replay.
    if (rawStdoutBytes === 0 && shownBytes === 0) {
      await readFile('raw.stdout.bin', async bytes => {
        stdoutHash.update(bytes); rawStdoutBytes += bytes.length; await show(bytes);
      });
    }
  }
  let observedStderrBytes = 0;
  await readFile('raw.stderr.bin', async bytes => {
    stderrHash.update(bytes); observedStderrBytes += bytes.length; await emit(process.stderr, bytes);
  });
  rawStderrBytes = observedStderrBytes;
  if (shownFd !== undefined) {
    try { fs.fsyncSync(shownFd); fs.closeSync(shownFd); }
    catch (error) { archiveError = archiveError || errorName(error); }
  }
  // Sync original native-shell output files after command completion, including
  // small outputs handled above. They were written directly by that same shell.
  for (const name of ['raw.stdout.bin', 'raw.stderr.bin']) {
    let fd;
    try { fd = fs.openSync(filenames(name), 'r'); fs.fsyncSync(fd); }
    catch (error) { archiveError = archiveError || errorName(error); }
    finally { if (fd !== undefined) fs.closeSync(fd); }
  }
  const formatFinished = process.hrtime.bigint();
  let started;
  try { started = BigInt(payload.started_hrtime_ns); } catch (_) { started = formatStarted; }
  const audit = { version: 2, invocation: payload ? payload.invocation : null, ...result.audit,
    exit_code: exitCode, exit_signal: null, native_shell_context_preserved: true,
    raw_stdout_bytes: rawStdoutBytes, raw_stderr_bytes: rawStderrBytes, shown_stdout_bytes: shownBytes,
    raw_stdout_sha256: stdoutHash.digest('hex'), raw_stderr_sha256: stderrHash.digest('hex'),
    shown_stdout_sha256: shownHash.digest('hex'), raw_capture_complete: !archiveError,
    archive_error: archiveError, output_pipe_error: pipeError, spawn_error: null,
    transformation_ms: transformationMs, prepare_ms: payload ? payload.prepare_ms : null,
    formatter_ms: Number(formatFinished - formatStarted) / 1e6,
    wall_ms: Number(formatFinished - started) / 1e6,
    max_transform_bytes: MAX_TRANSFORM_BYTES, pruner_profile: PROFILE,
    native_group_entry_verified: groupEntryVerified,
    native_group_entry_count: groupEntryVerified ? 1 : null,
    original_command_execution_policy: 'one mutually exclusive branch; no original command replay after prepare',
    wrapper_original_command_executions: null, external_program_execution_count: null };
  try { privateJson(filenames('audit.json'), audit); } catch (_) { /* No command replay on capture failure. */ }
  return exitCode;
}

async function main() {
  const mode = process.argv[2];
  if (mode === 'prepare') {
    const directory = prepare(process.argv[3] || '');
    if (directory === null) process.exitCode = 1;
    else process.stdout.write(directory + '\n');
    return;
  }
  if (mode === 'finish') { process.exitCode = await finish(process.argv[3], Number(process.argv[4])); return; }
  if (!['hook', 'session-start', 'user-prompt'].includes(mode)) { process.exitCode = 2; return; }
  // Hook failures fail open with an empty decision, without printing user data.
  let bytes = [];
  for await (const chunk of process.stdin) {
    bytes.push(chunk);
    if (bytes.reduce((sum, value) => sum + value.length, 0) > MAX_HOOK_BYTES) { process.stdout.write('{}\n'); return; }
  }
  let decision = {};
  try {
    const payload = JSON.parse(Buffer.concat(bytes).toString('utf8'));
    const arm = process.argv[3] || process.env.EFFICIENCY_COMPRESSION_ARM;
    decision = mode === 'hook' ? hook(payload, arm, __filename, process.env.EFFICIENCY_METHOD_NODE || process.execPath)
      : mode === 'session-start' ? sessionStart(payload, arm) : userPrompt(payload, arm);
  } catch (_) { /* Unsupported hook inputs leave the session untouched. */ }
  process.stdout.write(JSON.stringify(decision) + '\n');
}

module.exports = { ARMS, PROFILE, FRAMING, FOCUS_GUIDE, STOCK_PREAMBLE, TASK_FILE, groupable, focus, hook,
  sessionStart, userPrompt, wrapperCommand, prepare, transform, finish, callPruner };
if (require.main === module) main().catch(() => { process.exitCode = 2; });
