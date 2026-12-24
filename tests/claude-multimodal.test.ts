import assert from 'node:assert/strict';
import { chmodSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { runClaudeStreamTurn } from '../src/providers/claude-driver.js';
import type {
  AttachmentStoreLike,
  GenerateOptions,
  ImageBlock,
  RequestMessage,
  StreamChunk,
  ToolCallBlock,
  ToolSchema,
} from '../src/providers/dsh-llm-types.js';
import { CliSessionManager } from '../src/providers/session-manager.js';
import { StreamChunkChannel } from '../src/providers/stream-emitter.js';

interface LoggedEvent {
  readonly type: 'spawn' | 'user' | 'mcp_tool_result';
  readonly pid: number;
  readonly sessionId?: string;
  readonly contentType?: string;
  readonly content?: unknown;
  readonly callId?: string;
  readonly toolName?: string;
  readonly mcpContent?: unknown;
  readonly isError?: boolean;
}

const SAMPLE_PNG_BYTES = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
  'base64',
);

const SAMPLE_JPEG_BYTES = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0xff, 0xd9]);

const SCREENSHOT_TOOL: ToolSchema = {
  name: 'capture_screen',
  description: 'Capture screenshot image',
  parameters: { type: 'object', properties: { target: { type: 'string' } }, required: ['target'] },
};

async function drainChannel(channel: StreamChunkChannel): Promise<StreamChunk[]> {
  const chunks: StreamChunk[] = [];
  for await (const chunk of channel) {
    chunks.push(chunk);
  }
  return chunks;
}

function collectText(chunks: readonly StreamChunk[]): string {
  return chunks
    .filter((c): c is Extract<StreamChunk, { type: 'text-delta' }> => c.type === 'text-delta')
    .map((c) => c.text)
    .join('');
}

function collectToolCalls(chunks: readonly StreamChunk[]): ToolCallBlock[] {
  return chunks
    .filter(
      (c): c is Extract<StreamChunk, { type: 'block-end' }> & { block: ToolCallBlock } =>
        c.type === 'block-end' && c.block.type === 'tool-call',
    )
    .map((c) => c.block);
}

async function readEventLog(logPath: string): Promise<LoggedEvent[]> {
  const raw = await readFile(logPath, 'utf8');
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as LoggedEvent);
}

async function createMultimodalMockClaude(dir: string, logPath: string): Promise<string> {
  const scriptPath = join(dir, 'mock-claude-multimodal.mjs');
  const script = `#!/usr/bin/env node
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

if (process.argv.includes('--version')) {
  console.log('2.1.11-mock (Claude Code)');
  process.exit(0);
}

const logPath = ${JSON.stringify(logPath)};
const pid = process.pid;
const remoteSessionId = 'claude_mm_' + pid;
let rpcSeq = 1;
let reqSeq = 1;

function log(event) {
  appendFileSync(logPath, JSON.stringify({ pid, ...event }) + '\\n', 'utf8');
}

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + '\\n');
}

function parseMcpBridge(argv) {
  const idx = argv.indexOf('--mcp-config');
  if (idx === -1 || !argv[idx + 1]) return null;
  try {
    const parsed = JSON.parse(argv[idx + 1]);
    const srv = parsed?.mcpServers?.dsh_bridge;
    if (!srv?.url) return null;
    return {
      url: srv.url,
      token: (srv.headers?.Authorization || '').replace(/^Bearer\\s+/i, ''),
    };
  } catch {
    return null;
  }
}

const mcp = parseMcpBridge(process.argv.slice(2));
const pendingPermissions = new Map();

function askCanUseTool(toolName, toolUseId, input) {
  const requestId = 'perm_' + (reqSeq++);
  return new Promise((resolve) => {
    pendingPermissions.set(requestId, resolve);
    send({
      type: 'control_request',
      request_id: requestId,
      request: {
        subtype: 'can_use_tool',
        tool_name: toolName,
        tool_use_id: toolUseId,
        input,
      },
    });
  });
}

async function callBridgeTool(bridgeToolName, toolUseId, args) {
  const decision = await askCanUseTool('mcp__dsh_bridge__' + bridgeToolName, toolUseId, args);
  if (decision?.behavior !== 'allow') {
    throw new Error('Tool denied: ' + bridgeToolName);
  }
  const resp = await fetch(mcp.url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: 'Bearer ' + mcp.token,
    },
    body: JSON.stringify({
      jsonrpc: '2.0',
      id: rpcSeq++,
      method: 'tools/call',
      params: {
        name: bridgeToolName,
        arguments: args,
        _meta: { 'claudecode/toolUseId': toolUseId },
      },
    }),
  });
  const json = await resp.json();
  const res = json?.result ?? {};
  log({
    type: 'mcp_tool_result',
    callId: toolUseId,
    toolName: bridgeToolName,
    mcpContent: res.content,
    isError: Boolean(res.isError),
  });
  return res;
}

function extractText(content) {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .filter((item) => item && item.type === 'text' && typeof item.text === 'string')
      .map((item) => item.text)
      .join(' ');
  }
  return '';
}

log({ type: 'spawn' });

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on('line', (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);

  if (msg.type === 'control_request') {
    const subtype = msg.request?.subtype;
    if (subtype === 'initialize') {
      send({
        type: 'control_response',
        response: {
          subtype: 'success',
          request_id: msg.request_id,
          response: {
            models: [
              { value: 'claude-sonnet-4-6', displayName: 'Claude Sonnet 4.6' },
              { value: 'claude-haiku-4-5', displayName: 'Claude Haiku 4.5' },
            ],
          },
        },
      });
      return;
    }
    if (subtype === 'interrupt') {
      send({
        type: 'control_response',
        response: { subtype: 'success', request_id: msg.request_id, response: {} },
      });
      return;
    }
  }

  if (msg.type === 'control_response') {
    const reqId = msg.response?.request_id;
    const resolver = reqId ? pendingPermissions.get(reqId) : undefined;
    if (resolver) {
      pendingPermissions.delete(reqId);
      resolver(msg.response?.response);
    }
    return;
  }

  if (msg.type === 'user') {
    const rawContent = msg.message?.content;
    log({
      type: 'user',
      sessionId: msg.session_id,
      contentType: Array.isArray(rawContent) ? 'array' : typeof rawContent,
      content: rawContent,
    });
    send({ type: 'system', subtype: 'init', session_id: remoteSessionId });

    const flatText = extractText(rawContent);

    if (flatText.includes('[EMIT_RATE_LIMIT]')) {
      send({
        type: 'rate_limit_event',
        session_id: remoteSessionId,
        rate_limit_info: {
          status: 'allowed_warning',
          utilization: 0.82,
          resetsAt: 1799999999,
          rateLimitType: 'five_hour',
        },
      });
    }

    if (flatText.includes('[SCENARIO:TOOL_IMAGE]')) {
      void (async () => {
        send({
          type: 'assistant',
          session_id: remoteSessionId,
          message: {
            content: [
              {
                type: 'tool_use',
                id: 'toolu_img_1',
                name: 'mcp__dsh_bridge__capture_screen',
                input: { target: 'main' },
              },
            ],
          },
        });
        const res = await callBridgeTool('capture_screen', 'toolu_img_1', { target: 'main' });
        if (flatText.includes('[EMIT_RATE_LIMIT_ON_RESUME]')) {
          send({
            type: 'rate_limit_event',
            session_id: remoteSessionId,
            rate_limit_info: {
              status: 'allowed',
              utilization: 0.45,
              resetsAt: 1800000123,
              rateLimitType: 'seven_day',
            },
          });
        }
        const imageItems = Array.isArray(res.content)
          ? res.content.filter((c) => c.type === 'image')
          : [];
        const reply = 'tool_images=' + imageItems.length + ';mime=' + (imageItems[0]?.mimeType || 'none');
        send({
          type: 'stream_event',
          session_id: remoteSessionId,
          event: { type: 'content_block_delta', delta: { type: 'text_delta', text: reply } },
        });
        send({
          type: 'result',
          subtype: 'success',
          is_error: false,
          session_id: remoteSessionId,
          result: reply,
          usage: { input_tokens: 30, output_tokens: 12 },
        });
      })().catch(() => {});
      return;
    }

    const reply = Array.isArray(rawContent)
      ? 'blocks=' + rawContent.map((b) => b.type).join(',')
      : 'plain=' + rawContent;
    send({
      type: 'stream_event',
      session_id: remoteSessionId,
      event: { type: 'content_block_delta', delta: { type: 'text_delta', text: reply } },
    });
    send({
      type: 'result',
      subtype: 'success',
      is_error: false,
      session_id: remoteSessionId,
      result: reply,
      usage: { input_tokens: 25, output_tokens: 10 },
    });
  }
});
`;
  await writeFile(scriptPath, script, 'utf8');
  chmodSync(scriptPath, 0o755);
  return scriptPath;
}

test('Claude driver sends ordered text-image-text base64 blocks via AttachmentStore and keeps plain string for text-only turns', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-claude-mm-user-'));
  const logPath = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();

  try {
    const claudeScript = await createMultimodalMockClaude(dir, logPath);
    const requestedRefs: Array<NonNullable<ImageBlock['attachment']>> = [];
    const attachments: AttachmentStoreLike = {
      async readImageRequest(ref) {
        requestedRefs.push(ref);
        return {
          data: new Uint8Array(SAMPLE_PNG_BYTES),
          mediaType: 'image/png',
        };
      },
    };

    // 1. Ephemeral path: text -> image -> text
    const ephemeralCh = new StreamChunkChannel();
    const ephemeralOptions: GenerateOptions = {
      provider: 'claude-cli',
      model: 'claude-sonnet-4-6',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Before image.' },
            {
              type: 'image',
              attachment: { id: 'att-ephemeral-1', filename: 'green.png', mediaType: 'image/png' },
            },
            { type: 'text', text: 'After image.' },
          ],
        },
      ],
    };
    await runClaudeStreamTurn(ephemeralOptions, claudeScript, 15_000, ephemeralCh, { attachments });
    const ephemeralChunks = await drainChannel(ephemeralCh);
    assert.equal(collectText(ephemeralChunks), 'blocks=text,image,text');
    assert.deepEqual(ephemeralChunks.at(-1), { type: 'finish', reason: { kind: 'stop' } });

    // 2. Persistent path Turn 1: text-only must stay plain string
    const plainCh = new StreamChunkChannel();
    await runClaudeStreamTurn(
      {
        provider: 'claude-cli',
        model: 'claude-sonnet-4-6',
        sessionId: 'sess-mm-1',
        messages: [{ role: 'user', content: 'Hello plain text only.' }],
      },
      claudeScript,
      15_000,
      plainCh,
      { sessionManager: manager, attachments },
    );
    const plainChunks = await drainChannel(plainCh);
    const plainReply = collectText(plainChunks);
    assert.equal(plainReply, 'plain=Hello plain text only.');

    // 3. Persistent path Turn 2 (continuation): text -> image -> text
    const mmCh = new StreamChunkChannel();
    await runClaudeStreamTurn(
      {
        provider: 'claude-cli',
        model: 'claude-sonnet-4-6',
        sessionId: 'sess-mm-1',
        messages: [
          { role: 'user', content: 'Hello plain text only.' },
          { role: 'assistant', content: plainReply },
          {
            role: 'user',
            content: [
              { type: 'text', text: 'Inspect this:' },
              {
                type: 'image',
                attachment: { id: 'att-persist-2', filename: 'chart.png', mediaType: 'image/png' },
              },
              { type: 'text', text: 'What color is it?' },
            ],
          },
        ],
      },
      claudeScript,
      15_000,
      mmCh,
      { sessionManager: manager, attachments },
    );
    const mmChunks = await drainChannel(mmCh);
    assert.equal(collectText(mmChunks), 'blocks=text,image,text');

    assert.deepEqual(
      requestedRefs.map((r) => r.id),
      ['att-ephemeral-1', 'att-persist-2'],
    );

    const events = await readEventLog(logPath);
    const userEvents = events.filter((e) => e.type === 'user');
    assert.equal(userEvents.length, 3);

    // Ephemeral user message: ordered text -> image -> text
    assert.equal(userEvents[0].contentType, 'array');
    assert.deepEqual(userEvents[0].content, [
      { type: 'text', text: 'Before image.' },
      {
        type: 'image',
        source: {
          type: 'base64',
          media_type: 'image/png',
          data: SAMPLE_PNG_BYTES.toString('base64'),
        },
      },
      { type: 'text', text: 'After image.' },
    ]);

    // Persistent turn 1: plain text string
    assert.equal(userEvents[1].contentType, 'string');
    assert.equal(userEvents[1].content, 'Hello plain text only.');

    // Persistent turn 2: ordered text -> image -> text on same PID
    assert.equal(userEvents[2].pid, userEvents[1].pid);
    assert.equal(userEvents[2].contentType, 'array');
    assert.deepEqual(userEvents[2].content, [
      { type: 'text', text: 'Inspect this:' },
      {
        type: 'image',
        source: {
          type: 'base64',
          media_type: 'image/png',
          data: SAMPLE_PNG_BYTES.toString('base64'),
        },
      },
      { type: 'text', text: 'What color is it?' },
    ]);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('Claude deferred MCP tool-resume loads images via AttachmentStore and returns MCP image content', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-claude-mm-tool-'));
  const logPath = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();

  try {
    const claudeScript = await createMultimodalMockClaude(dir, logPath);
    const requestedIds: string[] = [];
    const rateLimits: Record<string, unknown>[] = [];
    const attachments: AttachmentStoreLike = {
      async readImageRequest(ref) {
        requestedIds.push(ref.id ?? '');
        return {
          data: new Uint8Array(SAMPLE_JPEG_BYTES),
          mediaType: 'image/jpeg',
        };
      },
    };

    const userMsg: RequestMessage = {
      role: 'user',
      content: '[SCENARIO:TOOL_IMAGE] [EMIT_RATE_LIMIT_ON_RESUME] Capture the main window.',
    };

    // Turn 1: suspend on MCP tool call
    const ch1 = new StreamChunkChannel();
    await runClaudeStreamTurn(
      {
        provider: 'claude-cli',
        model: 'claude-sonnet-4-6',
        sessionId: 'sess-mm-tool-1',
        tools: [SCREENSHOT_TOOL],
        messages: [userMsg],
      },
      claudeScript,
      15_000,
      ch1,
      { sessionManager: manager, attachments },
    );
    const chunks1 = await drainChannel(ch1);
    const toolCalls = collectToolCalls(chunks1);
    assert.equal(toolCalls.length, 1);
    assert.equal(toolCalls[0].id, 'toolu_img_1');
    assert.equal(toolCalls[0].name, 'capture_screen');
    assert.deepEqual(chunks1.at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });

    // Turn 2: resume with tool result containing an AttachmentStore image + an offloaded image
    const ch2 = new StreamChunkChannel();
    await runClaudeStreamTurn(
      {
        provider: 'claude-cli',
        model: 'claude-sonnet-4-6',
        sessionId: 'sess-mm-tool-1',
        tools: [SCREENSHOT_TOOL],
        messages: [
          userMsg,
          { role: 'assistant', content: [toolCalls[0]] },
          {
            role: 'tool',
            toolCallId: 'toolu_img_1',
            content: [
              { type: 'text', text: 'Screenshot captured.' },
              {
                type: 'image',
                attachment: { id: 'tool-shot-1', filename: 'shot.jpg', mediaType: 'image/jpeg' },
              },
              {
                type: 'image',
                offloaded: true,
                attachment: { id: 'tool-shot-offloaded', filename: 'old.png', mediaType: 'image/png' },
              },
            ],
          },
        ],
      },
      claudeScript,
      15_000,
      ch2,
      {
        sessionManager: manager,
        attachments,
        onClaudeRateLimit: (ev) => rateLimits.push(ev),
      },
    );
    const chunks2 = await drainChannel(ch2);
    assert.equal(collectText(chunks2), 'tool_images=1;mime=image/jpeg');
    assert.deepEqual(chunks2.at(-1), { type: 'finish', reason: { kind: 'stop' } });

    // Only the non-offloaded attachment was read via AttachmentStore
    assert.deepEqual(requestedIds, ['tool-shot-1']);

    // Verify MCP payload received by Claude contains { type: 'image', data, mimeType }
    const events = await readEventLog(logPath);
    const toolResults = events.filter((e) => e.type === 'mcp_tool_result');
    assert.equal(toolResults.length, 1);
    assert.deepEqual(toolResults[0].mcpContent, [
      { type: 'text', text: 'Screenshot captured.' },
      {
        type: 'image',
        data: SAMPLE_JPEG_BYTES.toString('base64'),
        mimeType: 'image/jpeg',
      },
    ]);

    // Verify rate_limit_event during tool-resume was also forwarded
    assert.equal(rateLimits.length, 1);
    assert.equal(rateLimits[0].type, 'rate_limit_event');
    assert.equal((rateLimits[0].rate_limit_info as Record<string, unknown>)?.utilization, 0.45);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('Claude driver forwards rate_limit_event safely and isolates observer errors', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-claude-ratelimit-'));
  const logPath = join(dir, 'events.jsonl');

  try {
    const claudeScript = await createMultimodalMockClaude(dir, logPath);
    const observed: Record<string, unknown>[] = [];

    const ch1 = new StreamChunkChannel();
    await runClaudeStreamTurn(
      {
        provider: 'claude-cli',
        model: 'claude-sonnet-4-6',
        messages: [{ role: 'user', content: '[EMIT_RATE_LIMIT] Check status' }],
      },
      claudeScript,
      15_000,
      ch1,
      {
        onClaudeRateLimit: (event) => {
          observed.push(event);
          throw new Error('observer boom should be swallowed');
        },
      },
    );
    const chunks = await drainChannel(ch1);
    assert.equal(observed.length, 1);
    assert.equal(observed[0].type, 'rate_limit_event');
    assert.deepEqual(observed[0].rate_limit_info, {
      status: 'allowed_warning',
      utilization: 0.82,
      resetsAt: 1799999999,
      rateLimitType: 'five_hour',
    });
    assert.equal(collectText(chunks), 'plain=[EMIT_RATE_LIMIT] Check status');
    assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('Claude driver skips AttachmentStore.readImageRequest for offloaded images and falls back to plain string', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-claude-offloaded-'));
  const logPath = join(dir, 'events.jsonl');

  try {
    const claudeScript = await createMultimodalMockClaude(dir, logPath);
    let readCalls = 0;
    const attachments: AttachmentStoreLike = {
      async readImageRequest() {
        readCalls += 1;
        return { data: new Uint8Array(SAMPLE_PNG_BYTES), mediaType: 'image/png' };
      },
    };

    const ch = new StreamChunkChannel();
    await runClaudeStreamTurn(
      {
        provider: 'claude-cli',
        model: 'claude-sonnet-4-6',
        messages: [
          {
            role: 'user',
            content: [
              { type: 'text', text: 'Earlier screenshot:' },
              {
                type: 'image',
                offloaded: true,
                attachment: { id: 'offloaded-1', filename: 'old.png', mediaType: 'image/png' },
              },
              { type: 'text', text: 'Summarize.' },
            ],
          },
        ],
      },
      claudeScript,
      15_000,
      ch,
      { attachments },
    );
    const chunks = await drainChannel(ch);
    assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } });
    assert.equal(readCalls, 0, 'offloaded images must never trigger readImageRequest');

    const events = await readEventLog(logPath);
    const userEvents = events.filter((e) => e.type === 'user');
    assert.equal(userEvents.length, 1);
    assert.equal(userEvents[0].contentType, 'string');
    assert.equal(
      userEvents[0].content,
      'Earlier screenshot:\n[Image attachment: old.png (image/png, offloaded)]\nSummarize.',
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
