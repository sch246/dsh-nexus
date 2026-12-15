import assert from 'node:assert/strict';
import { chmodSync, existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  DEFAULT_AGY_CONTEXT_WINDOW,
  probeAgyCli,
  runAgyStreamTurn,
  type AgyAcpPromptBlock,
} from '../src/providers/agy-driver.js';
import type {
  AttachmentStoreLike,
  RequestMessage,
  StreamChunk,
  ToolCallBlock,
  ToolSchema,
} from '../src/providers/dsh-llm-types.js';
import { CliSessionManager } from '../src/providers/session-manager.js';
import { StreamChunkChannel } from '../src/providers/stream-emitter.js';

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

async function createMockScript(dir: string, filename: string, body: string): Promise<string> {
  const fullPath = join(dir, filename);
  await writeFile(fullPath, `#!/usr/bin/env node\n${body.trimStart()}`, 'utf8');
  chmodSync(fullPath, 0o755);
  return fullPath;
}

interface MockMultimodalLog {
  pid: number;
  event: string;
  sessionId?: string;
  prompt?: AgyAcpPromptBlock[];
  toolName?: string;
  mcpResult?: {
    content?: Array<{ type: string; text?: string; data?: string; mimeType?: string }>;
    isError?: boolean;
  };
}

async function readEventLogs(logFile: string): Promise<MockMultimodalLog[]> {
  if (!existsSync(logFile)) return [];
  const raw = await readFile(logFile, 'utf8');
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as MockMultimodalLog);
}

function buildMockAgyMultimodalScript(logFile: string): string {
  return `
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

if (process.argv.includes('--version')) {
  console.log('agy 1.5.28-mock');
  process.exit(0);
}

const logFile = ${JSON.stringify(logFile)};
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

let sessionCounter = 0;
let currentSessionId = '';
let bridgeUrl = '';
let bridgeToken = '';

function logEvent(entry) {
  appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...entry }) + '\\n', 'utf8');
}

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + '\\n');
}

async function callMcpTool(rpcId, name, args) {
  const res = await fetch(bridgeUrl, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: 'Bearer ' + bridgeToken,
    },
    body: JSON.stringify({
      jsonrpc: '2.0',
      id: rpcId,
      method: 'tools/call',
      params: { name, arguments: args },
    }),
  });
  const body = await res.json();
  logEvent({
    event: 'mcp_tool_response',
    sessionId: currentSessionId,
    toolName: name,
    mcpResult: body.result,
  });
  return body.result;
}

rl.on('line', (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);

  if (msg.method === 'initialize') {
    const imageCapMode = process.env.MOCK_IMAGE_CAP || 'true';
    const agentCapabilities =
      imageCapMode === 'omit'
        ? { sessionCapabilities: {} }
        : {
            promptCapabilities: { image: imageCapMode === 'true' },
            sessionCapabilities: {},
          };
    logEvent({ event: 'initialize' });
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities,
      },
    });
    return;
  }

  if (msg.method === 'session/new') {
    sessionCounter += 1;
    currentSessionId = 'acp_mm_' + process.pid + '_' + sessionCounter;
    const srv = (msg.params?.mcpServers || [])[0];
    if (srv) {
      bridgeUrl = srv.url;
      bridgeToken = (srv.headers?.[0]?.value || '').replace(/^Bearer\\s+/i, '');
    }
    logEvent({ event: 'session/new', sessionId: currentSessionId });

    const usageSize = Number(process.env.MOCK_USAGE_UPDATE_SIZE || '0');
    if (Number.isFinite(usageSize) && usageSize > 0) {
      send({
        jsonrpc: '2.0',
        method: 'session/update',
        params: {
          update: {
            sessionUpdate: 'usage_update',
            used: 0,
            size: usageSize,
          },
        },
      });
    }

    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        sessionId: currentSessionId,
        configOptions: [
          {
            id: 'model',
            category: 'model',
            currentValue: 'gemini-3-flash',
            options: [
              { value: 'gemini-3-flash', name: 'Gemini 3 Flash' },
              { value: 'gemini-3-pro', name: 'Gemini 3 Pro' },
            ],
          },
        ],
      },
    });
    return;
  }

  if (msg.method === 'session/prompt') {
    const promptBlocks = Array.isArray(msg.params?.prompt) ? msg.params.prompt : [];
    logEvent({
      event: 'session/prompt',
      sessionId: msg.params?.sessionId,
      prompt: promptBlocks,
    });

    const combinedText = promptBlocks
      .filter((b) => b && b.type === 'text' && typeof b.text === 'string')
      .map((b) => b.text)
      .join('\\n');

    void (async () => {
      try {
        if (combinedText.includes('[CALL_SCREENSHOT_TOOL]')) {
          const mcpResult = await callMcpTool(101, 'take_screenshot', { target: 'viewport' });
          const imageBlocks = (mcpResult?.content || []).filter((c) => c.type === 'image');
          const summary =
            'tool-images='
            + imageBlocks.length
            + ':'
            + imageBlocks.map((b) => b.mimeType + '@' + (b.data || '').length).join(',');
          send({
            jsonrpc: '2.0',
            method: 'session/update',
            params: {
              update: {
                sessionUpdate: 'agent_message_chunk',
                content: { text: summary },
              },
            },
          });
          send({
            jsonrpc: '2.0',
            id: msg.id,
            result: { stopReason: 'end_turn' },
          });
          return;
        }

        const imageCount = promptBlocks.filter((b) => b && b.type === 'image').length;
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: {
            update: {
              sessionUpdate: 'agent_message_chunk',
              content: { text: 'received-blocks=' + promptBlocks.length + ';images=' + imageCount },
            },
          },
        });
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: { stopReason: 'end_turn' },
        });
      } catch (err) {
        send({
          jsonrpc: '2.0',
          id: msg.id,
          error: { code: -32000, message: err instanceof Error ? err.message : String(err) },
        });
      }
    })();
    return;
  }
});
`;
}

test('probeAgyCli parses promptCapabilities.image (true/false/omitted) and usage_update.size with 1M default fallback', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-mm-probe-'));
  const logFile = join(dir, 'events.jsonl');
  try {
    const mockAgy = await createMockScript(dir, 'mock-agy.mjs', buildMockAgyMultimodalScript(logFile));

    // Case 1: image=true + explicit usage_update.size=2_097_152
    const probeWithUsage = await probeAgyCli(
      mockAgy,
      JSON.stringify({ MOCK_IMAGE_CAP: 'true', MOCK_USAGE_UPDATE_SIZE: '2097152' }),
    );
    assert.equal(probeWithUsage.installed, true);
    assert.equal(probeWithUsage.supportsImageInput, true);
    assert.equal(probeWithUsage.defaultContextWindow, 2_097_152);
    assert.ok(probeWithUsage.models.length >= 2);

    // Case 2: image=false + no usage_update -> falls back to 1_048_576
    const probeFalse = await probeAgyCli(
      mockAgy,
      JSON.stringify({ MOCK_IMAGE_CAP: 'false' }),
    );
    assert.equal(probeFalse.installed, true);
    assert.equal(probeFalse.supportsImageInput, false);
    assert.equal(probeFalse.defaultContextWindow, DEFAULT_AGY_CONTEXT_WINDOW);
    assert.equal(probeFalse.defaultContextWindow, 1_048_576);

    // Case 3: promptCapabilities omitted -> supportsImageInput is false, defaultContextWindow is 1_048_576
    const probeOmitted = await probeAgyCli(
      mockAgy,
      JSON.stringify({ MOCK_IMAGE_CAP: 'omit' }),
    );
    assert.equal(probeOmitted.installed, true);
    assert.equal(probeOmitted.supportsImageInput, false);
    assert.equal(probeOmitted.defaultContextWindow, 1_048_576);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('runAgyStreamTurn preserves text-image-text order via AttachmentStore across cold, continue, and ephemeral turns', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-mm-order-'));
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  try {
    const mockAgy = await createMockScript(dir, 'mock-agy.mjs', buildMockAgyMultimodalScript(logFile));
    const pngBytes = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x01, 0x02]);
    const jpgBytes = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46]);

    const readCalls: string[] = [];
    const attachments: AttachmentStoreLike = {
      async readImageRequest(ref) {
        readCalls.push(ref.id ?? ref.attachmentId ?? 'unknown');
        if (ref.id === 'img-1') {
          return { data: new Uint8Array(pngBytes), mediaType: 'image/png' };
        }
        if (ref.id === 'img-2') {
          return { data: new Uint8Array(jpgBytes), mediaType: 'image/jpg' };
        }
        throw new Error(`Unexpected attachment id: ${ref.id}`);
      },
    };

    const sessionId = 'sess-agy-mm-1';
    const turn1Msg: RequestMessage = {
      role: 'user',
      content: [
        { type: 'text', text: 'Before first image' },
        { type: 'image', attachment: { id: 'img-1', filename: 'blue.png', mediaType: 'image/png' } },
        { type: 'text', text: 'After first image' },
      ],
    };

    // Cold turn on persistent session with systemPrompt
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy',
        model: 'gemini-3-flash',
        sessionId,
        system: 'Be concise and inspect images.',
        messages: [turn1Msg],
      },
      mockAgy,
      '',
      10_000,
      ch1,
      { sessionManager: manager, attachments },
    );
    const chunks1 = await drainChannel(ch1);
    assert.equal(collectText(chunks1), 'received-blocks=4;images=1');

    // Continue turn on the same persistent session: must NOT resend [System Instructions]
    const turn2Msg: RequestMessage = {
      role: 'user',
      content: [
        { type: 'text', text: 'Second turn before' },
        { type: 'image', attachment: { id: 'img-2', filename: 'photo.jpg', mediaType: 'image/jpeg' } },
        { type: 'text', text: 'Second turn after' },
      ],
    };

    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy',
        model: 'gemini-3-flash',
        sessionId,
        system: 'Be concise and inspect images.',
        messages: [
          turn1Msg,
          { role: 'assistant', content: 'received-blocks=4;images=1' },
          turn2Msg,
        ],
      },
      mockAgy,
      '',
      10_000,
      ch2,
      { sessionManager: manager, attachments },
    );
    const chunks2 = await drainChannel(ch2);
    assert.equal(collectText(chunks2), 'received-blocks=3;images=1');

    // Ephemeral turn (no sessionManager) without systemPrompt
    const ch3 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy',
        model: 'gemini-3-flash',
        messages: [turn1Msg],
      },
      mockAgy,
      '',
      10_000,
      ch3,
      { attachments },
    );
    const chunks3 = await drainChannel(ch3);
    assert.equal(collectText(chunks3), 'received-blocks=3;images=1');

    const logs = await readEventLogs(logFile);
    const prompts = logs.filter((e) => e.event === 'session/prompt');
    assert.equal(prompts.length, 3);

    // Cold turn prompt: [System Instructions prefix, text, image, text]
    assert.deepEqual(prompts[0].prompt, [
      { type: 'text', text: '[System Instructions]\nBe concise and inspect images.\n\n[Conversation]' },
      { type: 'text', text: 'Before first image' },
      { type: 'image', data: pngBytes.toString('base64'), mimeType: 'image/png' },
      { type: 'text', text: 'After first image' },
    ]);

    // Continue turn reused same process & session and omitted system instructions
    assert.equal(prompts[1].pid, prompts[0].pid);
    assert.equal(prompts[1].sessionId, prompts[0].sessionId);
    assert.deepEqual(prompts[1].prompt, [
      { type: 'text', text: 'Second turn before' },
      { type: 'image', data: jpgBytes.toString('base64'), mimeType: 'image/jpeg' },
      { type: 'text', text: 'Second turn after' },
    ]);

    // Ephemeral turn without systemPrompt: exact [text, image, text]
    assert.deepEqual(prompts[2].prompt, [
      { type: 'text', text: 'Before first image' },
      { type: 'image', data: pngBytes.toString('base64'), mimeType: 'image/png' },
      { type: 'text', text: 'After first image' },
    ]);

    assert.deepEqual(readCalls, ['img-1', 'img-2', 'img-1']);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('deferred MCP tool result images load via AttachmentStore and return ACP/MCP image blocks to Agy', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-mm-tool-'));
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  try {
    const mockAgy = await createMockScript(dir, 'mock-agy.mjs', buildMockAgyMultimodalScript(logFile));
    const webpBytes = Buffer.from('RIFF\x00\x00\x00\x00WEBPfake-image-payload', 'binary');

    const loadedToolRefs: string[] = [];
    const attachments: AttachmentStoreLike = {
      async readImageRequest(ref) {
        loadedToolRefs.push(ref.id ?? 'unknown');
        assert.equal(ref.id, 'tool-shot-1');
        return { data: new Uint8Array(webpBytes), mediaType: 'image/webp' };
      },
    };

    const tools: ToolSchema[] = [
      {
        name: 'take_screenshot',
        description: 'Capture viewport screenshot',
        parameters: { type: 'object', properties: { target: { type: 'string' } } },
      },
    ];

    const sessionId = 'sess-agy-mm-tool-1';
    const userMsg: RequestMessage = {
      role: 'user',
      content: 'Please capture viewport [CALL_SCREENSHOT_TOOL]',
    };

    // Turn 1A: Agy calls MCP tool and suspends
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy',
        model: 'gemini-3-flash',
        sessionId,
        tools,
        messages: [userMsg],
      },
      mockAgy,
      '',
      10_000,
      ch1,
      { sessionManager: manager, attachments },
    );
    const chunks1 = await drainChannel(ch1);
    const toolCalls = collectToolCalls(chunks1);
    assert.equal(toolCalls.length, 1);
    assert.equal(toolCalls[0].name, 'take_screenshot');

    // Turn 1B: Resume tool call with an AttachmentStore-backed image + an offloaded image
    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy',
        model: 'gemini-3-flash',
        sessionId,
        tools,
        messages: [
          userMsg,
          { role: 'assistant', content: [toolCalls[0]] },
          {
            role: 'tool',
            toolCallId: toolCalls[0].id,
            content: [
              { type: 'text', text: 'Screenshot captured.' },
              { type: 'image', attachment: { id: 'tool-shot-1', filename: 'shot.webp' } },
              {
                type: 'image',
                offloaded: true,
                attachment: { id: 'tool-shot-offloaded', filename: 'old.png', mediaType: 'image/png' },
              },
            ],
          },
        ],
      },
      mockAgy,
      '',
      10_000,
      ch2,
      { sessionManager: manager, attachments },
    );
    const chunks2 = await drainChannel(ch2);
    assert.equal(
      collectText(chunks2),
      `tool-images=1:image/webp@${webpBytes.toString('base64').length}`,
    );

    // Offloaded image must never invoke readImageRequest
    assert.deepEqual(loadedToolRefs, ['tool-shot-1']);

    const logs = await readEventLogs(logFile);
    const mcpResponses = logs.filter((e) => e.event === 'mcp_tool_response');
    assert.equal(mcpResponses.length, 1);
    assert.deepEqual(mcpResponses[0].mcpResult, {
      content: [
        { type: 'text', text: 'Screenshot captured.' },
        { type: 'image', data: webpBytes.toString('base64'), mimeType: 'image/webp' },
      ],
      isError: false,
    });
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('offloaded user images do not invoke AttachmentStore.readImageRequest and fall back to text placeholder', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-mm-offload-'));
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  try {
    const mockAgy = await createMockScript(dir, 'mock-agy.mjs', buildMockAgyMultimodalScript(logFile));

    let readRequestCount = 0;
    let readImageCount = 0;
    const attachments: AttachmentStoreLike = {
      async readImageRequest() {
        readRequestCount += 1;
        throw new Error('readImageRequest must not be called for offloaded images');
      },
      async readImage() {
        readImageCount += 1;
        throw new Error('readImage must not be called for offloaded images');
      },
    };

    const ch = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy',
        model: 'gemini-3-flash',
        sessionId: 'sess-agy-mm-offload',
        system: 'System prompt.',
        messages: [
          {
            role: 'user',
            content: [
              { type: 'text', text: 'Look at this old image' },
              {
                type: 'image',
                offloaded: true,
                attachment: { id: 'offloaded-1', filename: 'archived.png', mediaType: 'image/png' },
              },
            ],
          },
        ],
      },
      mockAgy,
      '',
      10_000,
      ch,
      { sessionManager: manager, attachments },
    );
    const chunks = await drainChannel(ch);
    assert.equal(collectText(chunks), 'received-blocks=1;images=0');
    assert.equal(readRequestCount, 0);
    assert.equal(readImageCount, 0);

    const logs = await readEventLogs(logFile);
    const prompts = logs.filter((e) => e.event === 'session/prompt');
    assert.equal(prompts.length, 1);
    assert.equal(prompts[0].prompt?.length, 1);
    assert.equal(prompts[0].prompt?.[0].type, 'text');
    assert.match((prompts[0].prompt?.[0] as { type: 'text'; text: string }).text, /\[System Instructions\]\nSystem prompt\./);
    assert.match((prompts[0].prompt?.[0] as { type: 'text'; text: string }).text, /archived\.png/);
    assert.match((prompts[0].prompt?.[0] as { type: 'text'; text: string }).text, /offloaded/);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

function assertOversize(chunks: readonly StreamChunk[]): void {
  assert.equal(chunks.length, 1);
  const last = chunks[0];
  assert.ok(last.type === 'finish' && last.reason.kind === 'error');
  assert.equal(last.reason.failure.code, 'INVALID_REQUEST');
  assert.match(last.reason.failure.message, /192000.*压缩历史/);
  assert.doesNotMatch(last.reason.failure.message, /PRIVATE/);
}

test('AGY checks UTF-8 bytes of the actual delta and keeps the previous turn after a rejected continuation', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-limit-'));
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  try {
    const mock = await createMockScript(dir, 'mock.mjs', buildMockAgyMultimodalScript(logFile));
    const run = async (messages: RequestMessage[], reasoningEffort?: string) => {
      const channel = new StreamChunkChannel();
      await runAgyStreamTurn(
        { provider: 'agy-cli', model: 'gemini-3-flash', sessionId: 'limit', messages, reasoningEffort },
        mock, '', 10_000, channel, { sessionManager: manager },
      );
      return drainChannel(channel);
    };
    const first: RequestMessage = { role: 'user', content: '中'.repeat(64_000) };
    const reply = collectText(await run([first], 'high'));
    assert.equal(reply, 'received-blocks=1;images=0');
    const history: RequestMessage[] = [first, { role: 'assistant', content: reply }];
    assertOversize(await run([...history, { role: 'user', content: '中'.repeat(64_000) + 'x' }]));
    assert.equal(collectText(await run([...history, { role: 'user', content: 'short' }])), reply);
    const prompts = (await readEventLogs(logFile)).filter((entry) => entry.event === 'session/prompt');
    assert.equal(prompts.length, 2);
    assert.equal(prompts[0].sessionId, prompts[1].sessionId);
    assert.deepEqual(prompts[1].prompt, [{ type: 'text', text: 'short' }]);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY blocks oversized cold replay, system instructions and ephemeral multimodal text before ACP prompt', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-limit-'));
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  try {
    const mock = await createMockScript(dir, 'mock.mjs', buildMockAgyMultimodalScript(logFile));
    const attachments: AttachmentStoreLike = {
      async readImageRequest() { return { data: new Uint8Array(200_000), mediaType: 'image/png' }; },
    };
    const run = async (messages: RequestMessage[], system?: string, sessionId?: string) => {
      const channel = new StreamChunkChannel();
      await runAgyStreamTurn(
        { provider: 'agy-cli', model: 'gemini-3-flash', messages, sessionId, system },
        mock, '', 10_000, channel, { sessionManager: manager, attachments },
      );
      return drainChannel(channel);
    };
    assertOversize(await run([
      { role: 'user', content: 'a'.repeat(150_000) },
      { role: 'assistant', content: 'b'.repeat(150_000) },
      { role: 'user', content: 'PRIVATE follow-up' },
    ], undefined, 'cold'));
    assertOversize(await run([{ role: 'user', content: 'c'.repeat(191_999) }], 'PRIVATE', 'system'));
    const image = { type: 'image' as const, attachment: { id: 'large' } };
    assertOversize(await run([{ role: 'user', content: [
      { type: 'text', text: '中'.repeat(32_000) }, image, { type: 'text', text: '文'.repeat(32_000) },
    ] }]));
    const ok = await run([{ role: 'user', content: [image, { type: 'text', text: 'short' }] }]);
    assert.equal(collectText(ok), 'received-blocks=2;images=1');
    const prompts = (await readEventLogs(logFile)).filter((entry) => entry.event === 'session/prompt');
    assert.equal(prompts.length, 1);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY checks trailing instructions together with MCP output and never replays rejected tools', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-limit-'));
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  try {
    const mock = await createMockScript(dir, 'mock.mjs', buildMockAgyMultimodalScript(logFile));
    const run = async (messages: RequestMessage[]) => {
      const channel = new StreamChunkChannel();
      await runAgyStreamTurn({
        provider: 'agy-cli', model: 'gemini-3-flash', sessionId: 'tool-limit', messages,
        tools: [{ name: 'take_screenshot', description: 'Capture', parameters: { type: 'object' } }],
      }, mock, '', 10_000, channel, { sessionManager: manager });
      return drainChannel(channel);
    };
    const user: RequestMessage = { role: 'user', content: '[CALL_SCREENSHOT_TOOL]' };
    const [call] = collectToolCalls(await run([user]));
    assert.ok(call);
    const result: RequestMessage[] = [
      user, { role: 'assistant', content: [call] },
      { role: 'tool', toolCallId: call.id, content: 't'.repeat(191_999) },
      { role: 'user', content: 'PRIVATE' },
    ];
    assertOversize(await run(result));
    const retry = (await run(result)).at(-1);
    assert.ok(retry?.type === 'finish' && retry.reason.kind === 'error');
    const logs = await readEventLogs(logFile);
    assert.equal(logs.filter((entry) => entry.event === 'session/new').length, 1);
    assert.equal(logs.filter((entry) => entry.event === 'session/prompt').length, 1);
    assert.ok(!logs.some((entry) => entry.mcpResult?.content?.some((item) => item.text?.includes('PRIVATE'))));
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});
