#!/usr/bin/env node
'use strict';

// Hook-only experiment adapter. No provider calls, history rewriting or learned
// compressor. Each arm changes only the visible output of eligible local tools.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const crypto = require('node:crypto');
const childProcess = require('node:child_process');
const { TextDecoder } = require('node:util');

const ARMS = new Set(['off', 'rtk-pipe']);
const MAX_HOOK_BYTES = 1024 * 1024;
const MAX_TRANSFORM_BYTES = 2 * 1024 * 1024;
const MIN_SAVING_BYTES = 64;
const MIN_SAVING_RATIO = 0.05;
const FORMATTER_TIMEOUT_MS = 5000;
const RTK_NOTE = '[RTK v0.51 pipe hook adapter: compact tool-output preview; full original stdout/stderr retained locally.]\n';

function sha(bytes) { return crypto.createHash('sha256').update(bytes).digest('hex'); }
function quote(text) { return "'" + text.replace(/'/g, "'\\''") + "'"; }
function simpleWords(command) {
  if (typeof command !== 'string' || !command.trim() || command.includes('\0')) return null;
  let words = [], word = '', active = false, quoted = null;
  for (let i = 0; i < command.length; i++) {
    const c = command[i];
    if (quoted === "'") {
      if (c === "'") quoted = null;
      else word += c;
      continue;
    }
    if (quoted === '"') {
      // Expansions can execute code; do not wrap these commands.
      if (c === '$' || c === '`') return null;
      if (c === '"') quoted = null;
      else if (c === '\\') {
        if (++i === command.length) return null;
        word += command[i];
      } else word += c;
      continue;
    }
    if (c === "'" || c === '"') { active = true; quoted = c; continue; }
    if (';&|<>`$\n\r(){}'.includes(c)) return null;
    if (c === '\\') {
      if (++i === command.length || command[i] === '\n') return null;
      active = true; word += command[i]; continue;
    }
    if (/\s/.test(c)) {
      if (active) { words.push(word); word = ''; active = false; }
    } else { active = true; word += c; }
  }
  if (quoted) return null;
  if (active) words.push(word);
  return words.length ? words : null;
}

function family(command) {
  const words = simpleWords(command);
  if (!words) return null;
  const executable = path.basename(words[0]);
  const args = words.slice(1);
  if (['rg', 'grep', 'find', 'fd', 'ls'].includes(executable)) {
    if (args.some(x => ['-exec', '-execdir', '-ok', '-okdir', '-delete', '-fprint', '-fprint0', '-fprintf', '-fls',
      '--pre', '--pre-glob', '-x', '-X', '--exec', '--exec-batch'].includes(x)
        || /^(?:--pre|--pre-glob|--exec|--exec-batch)=/.test(x)
        || /^-[xX].+/.test(x))) return null;
    return 'paths';
  }
  if (executable === 'git' && args[0] === 'diff') {
    if (args.some(x => x === '--output' || x.startsWith('--output='))) return null;
    return 'diff';
  }
  if (executable === 'jq') return 'json';
  if (/^python(?:[23](?:\.\d+)?)?$/.test(executable) && args[0] === '-m') {
    if (args[1] === 'json.tool' && args.length > 2) return 'json';
    if (args[1] === 'pytest') return 'tests';
  }
  if (['pytest', 'py.test'].includes(executable)
      || (['go', 'cargo'].includes(executable) && args[0] === 'test')) return 'tests';
  return null;
}

function enabledFor(arm, kind) {
  return arm === 'off' || (arm === 'rtk-pipe' && ['paths', 'diff', 'tests'].includes(kind));
}

function rtkFormat(command) {
  if (!family(command)) return null;
  const words = simpleWords(command), executable = path.basename(words[0]), args = words.slice(1);
  if (['rg', 'grep'].includes(executable)) {
    if (executable === 'rg' && args.includes('--files')) return 'find';
    if (args.some(word => word === '--line-number' || /^-[A-Za-z]*n[A-Za-z]*$/.test(word))) return 'rg';
    return null;
  }
  if (['find', 'fd'].includes(executable)) return 'find';
  if (executable === 'git' && args[0] === 'diff') return 'git-diff';
  if (['pytest', 'py.test'].includes(executable)
      || (/^python(?:[23](?:\.\d+)?)?$/.test(executable) && args[0] === '-m' && args[1] === 'pytest')) return 'pytest';
  if (['cargo', 'go'].includes(executable) && args[0] === 'test') return executable + '-test';
  return null;
}

function transform(raw, arm, command, exitCode = 0, stderrBytes = 0) {
  const bytes = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
  const unchanged = reason => ({ bytes, audit: { arm, changed: false, reason, raw_bytes: bytes.length, shown_bytes: bytes.length } });
  if (!ARMS.has(arm)) return unchanged('unknown_arm');
  if (arm === 'off') return unchanged('compression_off');
  if (exitCode !== 0 || stderrBytes !== 0) return unchanged('nonzero_exit_or_stderr');
  if (bytes.length > MAX_TRANSFORM_BYTES) return unchanged('capture_limit');
  if (bytes.includes(0)) return unchanged('binary_nul');
  let text;
  try { text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes); }
  catch (_) { return unchanged('invalid_utf8'); }
  if (!Buffer.from(text).equals(bytes)) return unchanged('nonroundtrip_utf8');
  const kind = family(command);
  if (!kind || !enabledFor(arm, kind)) return unchanged('ineligible_command');
  return unchanged('external_formatter_required');
}

async function formatRtk(raw, command, exitCode, stderrBytes, directory, options = {}) {
  const unchanged = (reason, formatter = null) => ({ bytes: raw, audit: { arm: 'rtk-pipe', changed: false,
    reason, raw_bytes: raw.length, shown_bytes: raw.length, formatter } });
  if (exitCode !== 0 || stderrBytes !== 0) return unchanged('nonzero_exit_or_stderr');
  if (raw.length > MAX_TRANSFORM_BYTES) return unchanged('capture_limit');
  if (raw.includes(0)) return unchanged('binary_nul');
  let text;
  try { text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(raw); }
  catch (_) { return unchanged('invalid_utf8'); }
  if (!Buffer.from(text).equals(raw)) return unchanged('nonroundtrip_utf8');
  const filter = rtkFormat(command), executable = process.env.EFFICIENCY_METHOD_RTK;
  if (!filter) return unchanged('ineligible_rtk_filter');
  if (!executable || !path.isAbsolute(executable)) return unchanged('pinned_formatter_not_configured');
  const started = process.hrtime.bigint(), timeoutMs = options.timeoutMs || FORMATTER_TIMEOUT_MS;
  let stdoutFd, stderrFd, archiveError = null, spawnError = null, stdinError = null;
  let stdoutBytes = 0, formatterStderrBytes = 0, outputLimit = false, timedOut = false;
  const stdoutHash = crypto.createHash('sha256'), stderrHash = crypto.createHash('sha256');
  let chunks = [], code = null, signal = null, binaryHash = null;
  try {
    // The runner supplies an independently reviewed/pinned absolute binary. It
    // is only a formatter: no shell, original argv, provider or tool execution.
    const stat = fs.statSync(executable);
    if (!stat.isFile() || !(stat.mode & 0o111)) return unchanged('invalid_pinned_formatter');
    binaryHash = sha(fs.readFileSync(executable));
    stdoutFd = fs.openSync(path.join(directory, 'formatter.stdout.bin'), 'wx', 0o600);
    stderrFd = fs.openSync(path.join(directory, 'formatter.stderr.bin'), 'wx', 0o600);
  } catch (error) { archiveError = error.code || error.name; }
  let child, timer;
  if (!archiveError) {
    try {
      child = childProcess.spawn(executable, ['pipe', '-f', filter],
        { shell: false, cwd: process.cwd(), env: { ...process.env, DO_NOT_TRACK: '1' }, stdio: ['pipe', 'pipe', 'pipe'] });
    } catch (error) { spawnError = error.code || error.name; }
  }
  if (child) {
    child.stdout.on('data', bytes => {
      stdoutHash.update(bytes); stdoutBytes += bytes.length;
      try { writeAll(stdoutFd, bytes); } catch (error) { archiveError = archiveError || error.code || error.name; }
      if (stdoutBytes <= MAX_TRANSFORM_BYTES && !outputLimit) chunks.push(bytes);
      else { chunks = []; outputLimit = true; child.kill('SIGKILL'); }
    });
    child.stderr.on('data', bytes => {
      stderrHash.update(bytes); formatterStderrBytes += bytes.length;
      try { writeAll(stderrFd, bytes); } catch (error) { archiveError = archiveError || error.code || error.name; }
      if (formatterStderrBytes > MAX_TRANSFORM_BYTES) { outputLimit = true; child.kill('SIGKILL'); }
    });
    child.stdin.on('error', error => { stdinError = error.code || error.name; });
    timer = setTimeout(() => { timedOut = true; child.kill('SIGKILL'); }, timeoutMs);
    await new Promise(resolve => {
      child.once('error', error => { spawnError = error.code || error.name; });
      child.once('close', (exit, exitSignal) => { code = exit; signal = exitSignal; resolve(); });
      child.stdin.end(raw);
    });
    clearTimeout(timer);
  }
  for (const fd of [stdoutFd, stderrFd]) if (fd !== undefined) {
    try { fs.fsyncSync(fd); fs.closeSync(fd); }
    catch (error) { archiveError = archiveError || error.code || error.name; }
  }
  const formatter = { label: 'RTK v0.51 pipe hook adapter', executed: Boolean(child),
    executable, executable_sha256: binaryHash, argv: ['pipe', '-f', filter], do_not_track: true,
    input_bytes: raw.length, input_sha256: sha(raw), stdout_bytes: stdoutBytes,
    stderr_bytes: formatterStderrBytes, stdout_sha256: stdoutHash.digest('hex'), stderr_sha256: stderrHash.digest('hex'),
    exit_code: code, exit_signal: signal, timed_out: timedOut, timeout_ms: timeoutMs,
    output_limit_exceeded: outputLimit, output_limit_bytes: MAX_TRANSFORM_BYTES,
    spawn_error: spawnError, stdin_error: stdinError, archive_error: archiveError,
    observed_output_capture_complete: !archiveError && !spawnError,
    wall_ms: Number(process.hrtime.bigint() - started) / 1e6 };
  try { privateJson(path.join(directory, 'formatter.status.json'), formatter); }
  catch (error) { formatter.archive_error = formatter.archive_error || error.code || error.name;
    formatter.observed_output_capture_complete = false; }
  if (formatter.archive_error || spawnError || stdinError) return unchanged('formatter_error_fail_open', formatter);
  if (timedOut) return unchanged('formatter_timeout_fail_open', formatter);
  if (outputLimit) return unchanged('formatter_output_limit_fail_open', formatter);
  if (code !== 0 || signal) return unchanged('formatter_nonzero_fail_open', formatter);
  if (formatterStderrBytes !== 0) return unchanged('formatter_stderr_fail_open', formatter);
  const output = Buffer.concat(chunks);
  if (!output.length || output.includes(0)) return unchanged('invalid_formatter_output', formatter);
  try {
    const decoded = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(output);
    if (!Buffer.from(decoded).equals(output)) return unchanged('invalid_formatter_output', formatter);
  } catch (_) { return unchanged('invalid_formatter_output', formatter); }
  const shown = Buffer.concat([Buffer.from(RTK_NOTE), output]), saving = raw.length - shown.length;
  if (saving < MIN_SAVING_BYTES || saving / raw.length < MIN_SAVING_RATIO) return unchanged('insufficient_net_saving', formatter);
  return { bytes: shown, audit: { arm: 'rtk-pipe', changed: true, transform: 'rtk_pipe_' + filter,
    information_removed: true, raw_bytes: raw.length, shown_bytes: shown.length, saved_bytes: saving,
    acceptance_unit: 'bytes_not_native_tokens', decoding_notes_included: true, formatter } };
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

function hook(payload, arm, script = __filename, node = process.execPath) {
  if (!ARMS.has(arm) || !payload || payload.hook_event_name !== 'PreToolUse'
      || !['Bash', 'exec_command'].includes(payload.tool_name)) return {};
  const input = payload.tool_input;
  if (!input || typeof input !== 'object' || Array.isArray(input)
      || typeof input.command !== 'string' || input.tty === true || input.interactive === true) return {};
  const kind = family(input.command);
  if (!kind || !enabledFor(arm, kind)) return {};
  if (arm === 'rtk-pipe' && !rtkFormat(input.command)) return {};
  const capture = { version: 2, arm, command: input.command,
    session_id: payload.session_id || null, turn_id: payload.turn_id || null,
    tool_use_id: payload.tool_use_id || null, cwd: payload.cwd || null, original_input: input };
  return { hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision: 'allow',
    updatedInput: { ...input, command: wrapperCommand(capture, script, node) } } };
}

function privateJson(filename, value) {
  fs.writeFileSync(filename, JSON.stringify(value, null, 2) + '\n', { mode: 0o600 });
  fs.chmodSync(filename, 0o600);
}

function prepare(encoded) {
  const started = process.hrtime.bigint();
  let payload;
  try { payload = JSON.parse(Buffer.from(encoded, 'base64').toString('utf8')); } catch (_) { return null; }
  if (!payload || payload.version !== 2 || !ARMS.has(payload.arm)
      || typeof payload.command !== 'string' || payload.command.includes('\0')
      || !/^__eff_[a-f0-9]{32}$/.test(payload.group_entry_token)) return null;
  // Preparing files never reads stdin or starts a shell/tool. A failure lets the
  // native shell run its original command once, without claiming capture proof.
  try {
    const root = path.resolve(process.env.EFFICIENCY_METHOD_ARTIFACTS
      || path.join(process.env.HOME || os.homedir(), 'method-artifacts'));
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
        : payload.arm === 'rtk-pipe'
          ? await formatRtk(raw, payload.command, exitCode, rawStderrBytes, directory)
          : transform(raw, payload.arm, payload.command, exitCode, rawStderrBytes); }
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
    max_transform_bytes: MAX_TRANSFORM_BYTES, minimum_saving_bytes: MIN_SAVING_BYTES,
    minimum_saving_ratio: MIN_SAVING_RATIO, native_group_entry_verified: groupEntryVerified,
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
  if (mode !== 'hook') { process.exitCode = 2; return; }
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
    decision = hook(payload, arm, __filename, process.env.EFFICIENCY_METHOD_NODE || process.execPath);
  } catch (_) { /* Unsupported hook inputs leave the original tool untouched. */ }
  process.stdout.write(JSON.stringify(decision) + '\n');
}

module.exports = { ARMS, MAX_TRANSFORM_BYTES, RTK_NOTE, simpleWords, family, rtkFormat, hook,
  transform, formatRtk, wrapperCommand, prepare, finish };
if (require.main === module) main().catch(() => { process.exitCode = 2; });
