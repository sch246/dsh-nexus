import assert from 'node:assert/strict';
import { chmodSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  parseCodexModelList,
  runCodexStreamTurn,
} from '../src/providers/codex-driver.js';
import type {
  AttachmentStoreLike,
  RequestMessage,
  StreamChunk,
  ToolCallBlock,
} from '../src/providers/dsh-llm-types.js';
import { CliSessionManager } from '../src/providers/session-manager.js';
import { StreamChunkChannel } from '../src/providers/stream-emitter.js';

const TINY_PNG_BYTES = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
);
const TINY_WEBP_BYTES = Buffer.from('UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQ//73v/+BiOh/AAA=', 'base64');

interface RecordedCodexEvent {
  readonly event: string;
  readonly input?: readonly Record<string, unknown>[];
  readonly rpcId?: string | number;
  readonly result?: {
    readonly success?: boolean;
    readonly contentItems?: readonly Record<string, unknown>[];
  };
}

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
    .filter((c): c is Extract<StreamChunk, { type: 'block-end' }> => c.type === 'block-end' && c.block.type === 'tool-call')
    .map((c) => c.block as ToolCallBlock);
}

async function readEventLog(logFile: string): Promise<RecordedCodexEvent[]> {
  const raw = await readFile(logFile, 'utf8');
  return raw
    .split(/\r?\n/)
    .filter((line) => line.trim().length > 0)
    .map((line) => JSON.parse(line) as RecordedCodexEvent);
}

async function createMockMultimodalCodexScript(dir: string, logFile: string): Promise<string> {
  const fullPath = join(dir, 'mock-codex-multimodal.mjs');
  const script = `#!/usr/bin/env node
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

if (process.argv.includes('--version')) {
  console.log('codex-cli 0.105.0-mock');
  process.exit(0);
}

const logFile = ${JSON.stringify(logFile)};
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

let turnSeq = 0;
let serverReqId = 100;
let activeThreadId = '';
let pendingToolTurn = null;

function logEvent(entry) {
  appendFileSync(logFile, JSON.stringify(entry) + '\\n', 'utf8');
}

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + '\\n');
}

function finishTurn(threadId, turnId, text) {
  if (text) {
    send({
      jsonrpc: '2.0',
      method: 'item/agentMessage/delta',
      params: { threadId, turnId, itemId: 'item_' + turnId, delta: text },
    });
  }
  send({
    jsonrpc: '2.0',
    method: 'turn/completed',
    params: { threadId, turn: { id: turnId, status: 'completed' } },
  });
}

rl.on('line', (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);

  if (msg.id !== undefined && msg.method === undefined) {
    logEvent({ event: 'tool/reply', rpcId: msg.id, result: msg.result });
    if (pendingToolTurn && pendingToolTurn.rpcId === msg.id) {
      const turn = pendingToolTurn;
      pendingToolTurn = null;
      const items = Array.isArray(msg.result?.contentItems) ? msg.result.contentItems : [];
      const textItem = items.find((i) => i.type === 'inputText');
      const imgItems = items.filter((i) => i.type === 'inputImage');
      finishTurn(
        turn.threadId,
        turn.turnId,
        'tool-ok:' + (textItem?.text || '') + '|images=' + imgItems.length,
      );
    }
    return;
  }

  if (msg.method === 'initialize') {
    send({ jsonrpc: '2.0', id: msg.id, result: { serverInfo: { name: 'codex-multimodal-mock' } } });
    return;
  }

  if (msg.method === 'model/list') {
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        data: [
          {
            id: 'gpt-5.4',
            displayName: 'GPT-5.4',
            isDefault: true,
            inputModalities: ['text', 'IMAGE', 'audio', 'text'],
            supportedReasoningEfforts: ['low', 'medium', 'high'],
          },
          {
            id: 'gpt-5-text-only',
            displayName: 'GPT-5 Text Only',
            input_modalities: ['text'],
          },
          {
            id: 'gpt-5-default-mod',
            displayName: 'GPT-5 Default Modalities',
          },
        ],
      },
    });
    return;
  }

  if (msg.method === 'thread/start') {
    activeThreadId = 'thr_mm_1';
    send({ jsonrpc: '2.0', id: msg.id, result: { thread: { id: activeThreadId }, model: msg.params?.model } });
    return;
  }

  if (msg.method === 'turn/start') {
    const turnId = 'turn_' + (++turnSeq);
    const input = Array.isArray(msg.params?.input) ? msg.params.input : [];
    logEvent({ event: 'turn/start', input });
    send({ jsonrpc: '2.0', id: msg.id, result: { turn: { id: turnId } } });
    send({ jsonrpc: '2.0', method: 'turn/started', params: { threadId: activeThreadId, turn: { id: turnId } } });

    const joinedText = input
      .filter((part) => part.type === 'text')
      .map((part) => part.text || '')
      .join(' ');

    if (joinedText.includes('[TRIGGER_TOOL_IMAGE]')) {
      const rpcId = serverReqId++;
      pendingToolTurn = { threadId: activeThreadId, turnId, rpcId };
      send({
        jsonrpc: '2.0',
        id: rpcId,
        method: 'item/tool/call',
        params: {
          threadId: activeThreadId,
          turnId,
          callId: 'call_capture_1',
          namespace: null,
          tool: 'capture_screen',
          arguments: { region: 'header' },
        },
      });
      return;
    }

    const summary = input.map((p) => p.type).join(',');
    finishTurn(activeThreadId, turnId, 'ack:' + summary);
    return;
  }

  if (msg.method === 'turn/interrupt') {
    send({ jsonrpc: '2.0', id: msg.id, result: {} });
  }
});
`;
  await writeFile(fullPath, script, 'utf8');
  chmodSync(fullPath, 0o755);
  return fullPath;
}

test('parseCodexModelList filters and normalizes inputModalities', () => {
  const parsed = parseCodexModelList([
    { id: 'm1', inputModalities: ['image', 'audio', 'TEXT', 123] },
    { id: 'm2', input_modalities: ['text'] },
    { id: 'm3', input_modalities: ['audio'] },
  ]);
  assert.deepEqual(parsed[0].inputModalities, ['image', 'text']);
  assert.deepEqual(parsed[1].inputModalities, ['text']);
  assert.equal(parsed[2].inputModalities, undefined);
});

test('runCodexStreamTurn preserves text-image-text ordering via AttachmentStore in both persistent and ephemeral paths', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-codex-mm-order-'));
  const sessionManager = new CliSessionManager();
  try {
    const logFile = join(dir, 'events.jsonl');
    const codexScript = await createMockMultimodalCodexScript(dir, logFile);

    const requestedIds: string[] = [];
    const attachments: AttachmentStoreLike = {
      async readImageRequest(ref) {
        requestedIds.push(ref.id ?? ref.attachmentId ?? 'unknown');
        return {
          data: new Uint8Array(TINY_PNG_BYTES),
          mediaType: 'image/png',
        };
      },
    };

    const multimodalUserMessage: RequestMessage = {
      role: 'user',
      content: [
        { type: 'text', text: 'Before image.' },
        {
          type: 'image',
          attachment: { id: 'att_red_1', filename: 'red.png', mediaType: 'image/png' },
        },
        { type: 'text', text: 'After image.' },
      ],
    };

    // 1. Persistent session path
    const chPersistent = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'sess-mm-1',
        messages: [multimodalUserMessage],
      },
      codexScript,
      15_000,
      chPersistent,
      { sessionManager, attachments },
    );
    const chunksPersistent = await drainChannel(chPersistent);
    assert.equal(collectText(chunksPersistent), 'ack:text,image,text');
    assert.deepEqual(chunksPersistent.at(-1), { type: 'finish', reason: { kind: 'stop' } });

    // 2. Plain text continuation remains 100% compatible with single text item
    const chPlain = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'sess-mm-1',
        messages: [
          multimodalUserMessage,
          { role: 'assistant', content: [{ type: 'text', text: 'ack:text,image,text' }] },
          { role: 'user', content: 'Plain follow-up.' },
        ],
      },
      codexScript,
      15_000,
      chPlain,
      { sessionManager, attachments },
    );
    const chunksPlain = await drainChannel(chPlain);
    assert.equal(collectText(chunksPlain), 'ack:text');

    // 3. Ephemeral path (no sessionManager)
    const chEphemeral = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        messages: [multimodalUserMessage],
      },
      codexScript,
      15_000,
      chEphemeral,
      { attachments },
    );
    const chunksEphemeral = await drainChannel(chEphemeral);
    assert.equal(collectText(chunksEphemeral), 'ack:text,image,text');

    const expectedDataUrl = `data:image/png;base64,${TINY_PNG_BYTES.toString('base64')}`;
    const events = await readEventLog(logFile);
    const turnStarts = events.filter((e) => e.event === 'turn/start');
    assert.equal(turnStarts.length, 3);

    assert.deepEqual(turnStarts[0].input, [
      { type: 'text', text: 'Before image.' },
      { type: 'image', url: expectedDataUrl },
      { type: 'text', text: 'After image.' },
    ]);
    assert.deepEqual(turnStarts[1].input, [{ type: 'text', text: 'Plain follow-up.' }]);
    assert.deepEqual(turnStarts[2].input, [
      { type: 'text', text: 'Before image.' },
      { type: 'image', url: expectedDataUrl },
      { type: 'text', text: 'After image.' },
    ]);
    assert.deepEqual(requestedIds, ['att_red_1', 'att_red_1']);
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('item/tool/call resumes with inputImage loaded from AttachmentStore', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-codex-mm-tool-'));
  const sessionManager = new CliSessionManager();
  try {
    const logFile = join(dir, 'events.jsonl');
    const codexScript = await createMockMultimodalCodexScript(dir, logFile);

    const requestedRefs: string[] = [];
    const attachments: AttachmentStoreLike = {
      async readImageRequest(ref) {
        requestedRefs.push(ref.id ?? 'missing');
        return {
          data: new Uint8Array(TINY_WEBP_BYTES),
          mediaType: 'image/webp',
        };
      },
    };

    const tools = [
      {
        name: 'capture_screen',
        description: 'Capture a screenshot',
        parameters: { type: 'object', properties: { region: { type: 'string' } } },
      },
    ];

    const u1: RequestMessage = { role: 'user', content: '[TRIGGER_TOOL_IMAGE] take screenshot' };
    const ch1 = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'sess-mm-tool-1',
        tools,
        messages: [u1],
      },
      codexScript,
      15_000,
      ch1,
      { sessionManager, attachments },
    );
    const chunks1 = await drainChannel(ch1);
    const toolCalls = collectToolCalls(chunks1);
    assert.equal(toolCalls.length, 1);
    assert.equal(toolCalls[0].id, 'call_capture_1');
    assert.equal(toolCalls[0].name, 'capture_screen');
    assert.deepEqual(chunks1.at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });

    const a1: RequestMessage = { role: 'assistant', content: [toolCalls[0]] };
    const t1: RequestMessage = {
      role: 'tool',
      toolCallId: 'call_capture_1',
      content: [
        { type: 'text', text: 'Captured header screenshot.' },
        {
          type: 'image',
          attachment: { id: 'att_tool_shot_1', filename: 'header.webp', mediaType: 'image/webp' },
        },
        {
          type: 'image',
          offloaded: true,
          attachment: { id: 'att_tool_offloaded', filename: 'old.png', mediaType: 'image/png' },
        },
      ],
    };

    const ch2 = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'sess-mm-tool-1',
        tools,
        messages: [u1, a1, t1],
      },
      codexScript,
      15_000,
      ch2,
      { sessionManager, attachments },
    );
    const chunks2 = await drainChannel(ch2);
    assert.equal(collectText(chunks2), 'tool-ok:Captured header screenshot.|images=1');
    assert.deepEqual(chunks2.at(-1), { type: 'finish', reason: { kind: 'stop' } });

    assert.deepEqual(requestedRefs, ['att_tool_shot_1']);
    const events = await readEventLog(logFile);
    const toolReply = events.find((e) => e.event === 'tool/reply');
    assert.ok(toolReply, 'expected tool/reply event');
    assert.equal(toolReply.result?.success, true);
    assert.deepEqual(toolReply.result?.contentItems, [
      { type: 'inputText', text: 'Captured header screenshot.' },
      {
        type: 'inputImage',
        imageUrl: `data:image/webp;base64,${TINY_WEBP_BYTES.toString('base64')}`,
      },
    ]);
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('offloaded image skips AttachmentStore.readImageRequest and falls back to text placeholder', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-codex-mm-offload-'));
  try {
    const logFile = join(dir, 'events.jsonl');
    const codexScript = await createMockMultimodalCodexScript(dir, logFile);

    let readCalls = 0;
    const attachments: AttachmentStoreLike = {
      async readImageRequest() {
        readCalls += 1;
        return {
          data: new Uint8Array(TINY_PNG_BYTES),
          mediaType: 'image/png',
        };
      },
    };

    const ch = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        messages: [
          {
            role: 'user',
            content: [
              { type: 'text', text: 'Check earlier image:' },
              {
                type: 'image',
                offloaded: true,
                attachment: { id: 'att_offloaded_1', filename: 'archived.png', mediaType: 'image/png' },
              },
              { type: 'text', text: 'Please summarize.' },
            ],
          },
        ],
      },
      codexScript,
      15_000,
      ch,
      { attachments },
    );
    const chunks = await drainChannel(ch);
    assert.equal(collectText(chunks), 'ack:text');
    assert.equal(readCalls, 0);

    const events = await readEventLog(logFile);
    const turnStart = events.find((e) => e.event === 'turn/start');
    assert.ok(turnStart);
    assert.equal(turnStart.input?.length, 1);
    assert.equal(turnStart.input?.[0].type, 'text');
    const sentText = String(turnStart.input?.[0].text ?? '');
    assert.match(sentText, /Check earlier image:/);
    assert.match(sentText, /\[Image attachment: archived\.png \(image\/png, offloaded\)\]/);
    assert.match(sentText, /Please summarize\./);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
