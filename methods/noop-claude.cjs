#!/usr/bin/env node
'use strict';

// Control for Claude Code. Record the size of Bash and Read results without
// returning a replacement result or copying tool content into the audit.
const fs = require('node:fs');
const path = require('node:path');

async function observe() {
  const started = process.hrtime.bigint();
  const chunks = [];
  let size = 0;
  for await (const chunk of process.stdin) {
    size += chunk.length;
    if (size > 1024 * 1024) return;
    chunks.push(chunk);
  }
  const input = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  const root = process.env.EFFICIENCY_METHOD_ARTIFACTS;
  if (!root || input.hook_event_name !== 'PostToolUse') return;
  const tool = input.tool_name;
  const result = input.tool_response;
  const text = tool === 'Bash' ? result?.stdout : tool === 'Read' ? result?.file?.content : null;
  if (typeof text !== 'string') return;
  const bytes = Buffer.byteLength(text);
  fs.mkdirSync(root, {recursive: true, mode: 0o700});
  const directory = fs.mkdtempSync(path.join(root, 'control-'));
  const audit = {version: 1, harness: 'claude-code', arm: 'off', tool, tool_use_id: input.tool_use_id,
    changed: false, reason: 'compression_off', raw_stdout_bytes: bytes, shown_stdout_bytes: bytes,
    prepare_ms: 0, formatter_ms: Number(process.hrtime.bigint() - started) / 1e6};
  fs.writeFileSync(path.join(directory, 'audit.json'), JSON.stringify(audit), {mode: 0o600});
}

observe().catch(() => {}).finally(() => process.stdout.write('{}\n'));
