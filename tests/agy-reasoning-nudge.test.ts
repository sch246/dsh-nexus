import assert from 'node:assert/strict';
import { chmodSync, existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { runAgyStreamTurn } from '../src/providers/agy-driver.js';
import type { StreamChunk, ToolCallBlock } from '../src/providers/dsh-llm-types.js';
import { CliSessionManager } from '../src/providers/session-manager.js';
import { StreamChunkChannel } from '../src/providers/stream-emitter.js';

interface LoggedEvent {
  readonly pid: number;
  readonly sessionId?: string;
  readonly event: string;
  readonly prompt?: string;
  readonly promptIndex?: number;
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

function collectReasoning(chunks: readonly StreamChunk[]): string {
  return chunks
    .filter((c): c is Extract<StreamChunk, { type: 'reasoning-delta' }> => c.type === 'reasoning-delta')
    .map((c) => c.text)
    .join('');
}

async function readLoggedEvents(logFile: string): Promise<LoggedEvent[]> {
  if (!existsSync(logFile)) return [];
  const raw = await readFile(logFile, 'utf8');
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as LoggedEvent);
}

async function createMockAgyScript(dir: string, logFile: string): Promise<string> {
  const scriptPath = join(dir, 'mock-agy-nudge.mjs');
  const script = `#!/usr/bin/env node
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

const logFile = ${JSON.stringify(logFile)};
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

let sessionCounter = 0;
let currentSessionId = '';
let bridgeUrl = '';
let bridgeToken = '';
let promptIndex = 0;
let phase = 'idle';
let lastToolText = '';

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
  return body.result;
}

rl.on('line', (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);

  if (msg.method === 'initialize') {
    logEvent({ event: 'initialize' });
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: { promptCapabilities: { image: true }, sessionCapabilities: {} },
      },
    });
    return;
  }

  if (msg.method === 'session/new') {
    sessionCounter += 1;
    currentSessionId = 'acp_nudge_' + process.pid + '_' + sessionCounter;
    const srv = (msg.params?.mcpServers || [])[0];
    if (srv) {
      bridgeUrl = srv.url;
      bridgeToken = (srv.headers?.[0]?.value || '').replace(/^Bearer\\s+/i, '');
    }
    logEvent({ event: 'session/new', sessionId: currentSessionId });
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
            options: [{ value: 'gemini-3-flash', name: 'Gemini 3 Flash' }],
          },
        ],
      },
    });
    return;
  }

  if (msg.method === 'session/set_config_option') {
    send({ jsonrpc: '2.0', id: msg.id, result: { configOptions: [] } });
    return;
  }

  if (msg.method === 'session/cancel') {
    logEvent({ event: 'session/cancel', sessionId: msg.params?.sessionId });
    return;
  }

  if (msg.method === 'session/prompt') {
    promptIndex += 1;
    const text = msg.params?.prompt?.[0]?.text || '';
    logEvent({
      event: 'session/prompt',
      sessionId: msg.params?.sessionId,
      prompt: text,
      promptIndex,
    });

    void (async () => {
      if (text.includes('[NUDGE_TEXT]')) {
        phase = 'awaiting_text_nudge';
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_thought_chunk', content: { text: 'initial-thought;' } } },
        });
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            stopReason: 'end_turn',
            usage: { inputTokens: 10, outputTokens: 2, thoughtTokens: 2, totalTokens: 12 },
          },
        });
        return;
      }

      if (phase === 'awaiting_text_nudge') {
        phase = 'idle';
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_thought_chunk', content: { text: 'followup-thought;' } } },
        });
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_message_chunk', content: { text: 'NUDGED_FINAL_TEXT' } } },
        });
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            stopReason: 'end_turn',
            usage: { inputTokens: 5, outputTokens: 8, thoughtTokens: 3, totalTokens: 13 },
          },
        });
        return;
      }

      if (text.includes('[NUDGE_TOOL_AND_POST]')) {
        phase = 'awaiting_tool_nudge';
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_thought_chunk', content: { text: 'pre-tool-thought;' } } },
        });
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            stopReason: 'end_turn',
            usage: { inputTokens: 10, outputTokens: 1, thoughtTokens: 1, totalTokens: 11 },
          },
        });
        return;
      }

      if (phase === 'awaiting_tool_nudge') {
        phase = 'awaiting_post_tool_nudge';
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_thought_chunk', content: { text: 'calling-tool-now;' } } },
        });
        const mcpRes = await callMcpTool(201, 'lookup', { q: 'hello' });
        lastToolText = mcpRes?.content?.[0]?.text || '';
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_thought_chunk', content: { text: 'post-tool-thought;' } } },
        });
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            stopReason: 'end_turn',
            usage: { inputTokens: 6, outputTokens: 2, thoughtTokens: 2, totalTokens: 8 },
          },
        });
        return;
      }

      if (phase === 'awaiting_post_tool_nudge') {
        phase = 'idle';
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_message_chunk', content: { text: 'POST_TOOL_FINAL:' + lastToolText } } },
        });
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            stopReason: 'end_turn',
            usage: { inputTokens: 4, outputTokens: 5, totalTokens: 9 },
          },
        });
        return;
      }

      if (text.includes('[ALWAYS_REASONING_ONLY]') || phase === 'always_reasoning') {
        phase = 'always_reasoning';
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_thought_chunk', content: { text: 'loop-thought-' + promptIndex + ';' } } },
        });
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: {
            stopReason: 'end_turn',
            usage: { inputTokens: 3, outputTokens: 1, thoughtTokens: 1, totalTokens: 4 },
          },
        });
        return;
      }

      if (text.includes('[TURN2_NORMAL]')) {
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_message_chunk', content: { text: 'TURN2_PID=' + process.pid } } },
        });
        send({
          jsonrpc: '2.0',
          id: msg.id,
          result: { stopReason: 'end_turn', usage: { inputTokens: 2, outputTokens: 3, totalTokens: 5 } },
        });
        return;
      }

      send({
        jsonrpc: '2.0',
        id: msg.id,
        result: { stopReason: 'end_turn' },
      });
    })().catch((err) => {
      process.stderr.write(String(err) + '\\n');
    });
  }
});
`;
  await writeFile(scriptPath, script, { encoding: 'utf8', mode: 0o755 });
  chmodSync(scriptPath, 0o755);
  return scriptPath;
}

test('StreamChunkChannel.finishStop rejects reasoning-only and whitespace-only turns as EMPTY_RESPONSE', async () => {
  const reasoningOnly = new StreamChunkChannel();
  reasoningOnly.pushReasoningDelta('internal step');
  reasoningOnly.setUsage({ inputTokens: 5, outputTokens: 2, reasoningTokens: 2 });
  reasoningOnly.finishStop();

  const chunks1 = await drainChannel(reasoningOnly);
  assert.deepEqual(
    chunks1.find((c) => c.type === 'block-end'),
    { type: 'block-end', index: 0, block: { type: 'reasoning', text: 'internal step' } },
  );
  assert.deepEqual(chunks1[chunks1.length - 1], {
    type: 'finish',
    reason: {
      kind: 'error',
      failure: {
        code: 'EMPTY_RESPONSE',
        message: 'CLI model completed after reasoning with no text output or tool calls',
      },
    },
  });

  const whitespaceOnly = new StreamChunkChannel();
  whitespaceOnly.pushTextDelta('   \n\t  ');
  whitespaceOnly.finishStop();

  const chunks2 = await drainChannel(whitespaceOnly);
  assert.deepEqual(chunks2[chunks2.length - 1], {
    type: 'finish',
    reason: {
      kind: 'error',
      failure: {
        code: 'EMPTY_RESPONSE',
        message: 'CLI model completed with no output content',
      },
    },
  });
});

test('AGY persistent turn recovers from reasoning-only stop via 1x same-session nudge, merges usage, and reuses PID', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-agy-nudge-persist-'));
  const sessionManager = new CliSessionManager();
  try {
    const logFile = join(dir, 'agy.log');
    const agyBin = await createMockAgyScript(dir, logFile);

    const emitter1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-nudge-text',
        messages: [{ role: 'user', content: '[NUDGE_TEXT] Please respond cleanly' }],
      },
      agyBin,
      '',
      10_000,
      emitter1,
      { sessionManager },
    );

    const chunks1 = await drainChannel(emitter1);
    assert.equal(collectText(chunks1), 'NUDGED_FINAL_TEXT');
    assert.equal(collectReasoning(chunks1), 'initial-thought;followup-thought;');
    assert.deepEqual(chunks1[chunks1.length - 1], { type: 'finish', reason: { kind: 'stop' } });
    assert.deepEqual(emitter1.finalUsage, {
      inputTokens: 15,
      outputTokens: 10,
      totalTokens: 25,
      reasoningTokens: 5,
    });

    const events1 = await readLoggedEvents(logFile);
    const prompts1 = events1.filter((e) => e.event === 'session/prompt');
    assert.equal(prompts1.length, 2);
    assert.equal(prompts1[0]!.sessionId, prompts1[1]!.sessionId);
    assert.equal(prompts1[0]!.pid, prompts1[1]!.pid);
    const firstPid = prompts1[0]!.pid;

    const emitter2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-nudge-text',
        messages: [
          { role: 'user', content: '[NUDGE_TEXT] Please respond cleanly' },
          { role: 'assistant', content: 'NUDGED_FINAL_TEXT' },
          { role: 'user', content: '[TURN2_NORMAL]' },
        ],
      },
      agyBin,
      '',
      10_000,
      emitter2,
      { sessionManager },
    );

    const chunks2 = await drainChannel(emitter2);
    assert.equal(collectText(chunks2), `TURN2_PID=${firstPid}`);
    assert.deepEqual(chunks2[chunks2.length - 1], { type: 'finish', reason: { kind: 'stop' } });
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY persistent turn nudges into MCP tool call and also recovers post-tool reasoning-only stop', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-agy-nudge-tool-'));
  const sessionManager = new CliSessionManager();
  try {
    const logFile = join(dir, 'agy.log');
    const agyBin = await createMockAgyScript(dir, logFile);
    const tools = [
      {
        name: 'lookup',
        description: 'Look up a value',
        inputSchema: { type: 'object', properties: { q: { type: 'string' } } },
      },
    ];

    const emitter1A = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-nudge-tool',
        tools,
        messages: [{ role: 'user', content: '[NUDGE_TOOL_AND_POST] lookup hello' }],
      },
      agyBin,
      '',
      10_000,
      emitter1A,
      { sessionManager },
    );

    const chunks1A = await drainChannel(emitter1A);
    assert.deepEqual(chunks1A[chunks1A.length - 1], { type: 'finish', reason: { kind: 'tool-calls' } });
    const toolBlocks = chunks1A
      .filter((c): c is Extract<StreamChunk, { type: 'block-end' }> => c.type === 'block-end' && c.block.type === 'tool-call')
      .map((c) => c.block as ToolCallBlock);
    assert.equal(toolBlocks.length, 1);
    assert.equal(toolBlocks[0]!.name, 'lookup');

    const emitter1B = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-nudge-tool',
        tools,
        messages: [
          { role: 'user', content: '[NUDGE_TOOL_AND_POST] lookup hello' },
          { role: 'assistant', content: toolBlocks },
          { role: 'tool', source: { callId: toolBlocks[0]!.id }, content: 'RESULT_WORLD' },
        ],
      },
      agyBin,
      '',
      10_000,
      emitter1B,
      { sessionManager },
    );

    const chunks1B = await drainChannel(emitter1B);
    assert.equal(collectText(chunks1B), 'POST_TOOL_FINAL:RESULT_WORLD');
    assert.deepEqual(chunks1B[chunks1B.length - 1], { type: 'finish', reason: { kind: 'stop' } });

    const events = await readLoggedEvents(logFile);
    const spawns = events.filter((e) => e.event === 'session/new');
    const prompts = events.filter((e) => e.event === 'session/prompt');
    assert.equal(spawns.length, 1);
    assert.equal(prompts.length, 3);
    assert.equal(new Set(prompts.map((p) => p.sessionId)).size, 1);
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY persistent turn stops after 1x nudge when still reasoning-only and disposes dirty session', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-agy-nudge-fail-'));
  const sessionManager = new CliSessionManager();
  try {
    const logFile = join(dir, 'agy.log');
    const agyBin = await createMockAgyScript(dir, logFile);

    const emitter1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-nudge-fail',
        messages: [{ role: 'user', content: '[ALWAYS_REASONING_ONLY]' }],
      },
      agyBin,
      '',
      10_000,
      emitter1,
      { sessionManager },
    );

    const chunks1 = await drainChannel(emitter1);
    assert.equal(collectReasoning(chunks1), 'loop-thought-1;loop-thought-2;');
    assert.equal(collectText(chunks1), '');
    assert.deepEqual(chunks1[chunks1.length - 1], {
      type: 'finish',
      reason: {
        kind: 'error',
        failure: {
          code: 'EMPTY_RESPONSE',
          message: 'CLI model completed after reasoning with no text output or tool calls',
        },
      },
    });

    const eventsBeforeSecond = await readLoggedEvents(logFile);
    const promptsBeforeSecond = eventsBeforeSecond.filter((e) => e.event === 'session/prompt');
    assert.equal(promptsBeforeSecond.length, 2);
    const dirtyPid = promptsBeforeSecond[0]!.pid;

    const emitter2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-nudge-fail',
        messages: [{ role: 'user', content: '[TURN2_NORMAL]' }],
      },
      agyBin,
      '',
      10_000,
      emitter2,
      { sessionManager },
    );

    const chunks2 = await drainChannel(emitter2);
    assert.deepEqual(chunks2[chunks2.length - 1], { type: 'finish', reason: { kind: 'stop' } });
    assert.ok(collectText(chunks2).startsWith('TURN2_PID='));
    assert.notEqual(collectText(chunks2), `TURN2_PID=${dirtyPid}`);
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY ephemeral turn handles 1x nudge recovery and 2x reasoning-only EMPTY_RESPONSE failure', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-agy-nudge-ephemeral-'));
  try {
    const logFile = join(dir, 'agy.log');
    const agyBin = await createMockAgyScript(dir, logFile);

    const okEmitter = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        messages: [{ role: 'user', content: '[NUDGE_TEXT]' }],
      },
      agyBin,
      '',
      10_000,
      okEmitter,
    );
    const okChunks = await drainChannel(okEmitter);
    assert.equal(collectText(okChunks), 'NUDGED_FINAL_TEXT');
    assert.deepEqual(okChunks[okChunks.length - 1], { type: 'finish', reason: { kind: 'stop' } });

    const failEmitter = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        messages: [{ role: 'user', content: '[ALWAYS_REASONING_ONLY]' }],
      },
      agyBin,
      '',
      10_000,
      failEmitter,
    );
    const failChunks = await drainChannel(failEmitter);
    assert.deepEqual(failChunks[failChunks.length - 1], {
      type: 'finish',
      reason: {
        kind: 'error',
        failure: {
          code: 'EMPTY_RESPONSE',
          message: 'CLI model completed after reasoning with no text output or tool calls',
        },
      },
    });

    const events = await readLoggedEvents(logFile);
    assert.equal(events.filter((e) => e.event === 'session/prompt').length, 4);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
