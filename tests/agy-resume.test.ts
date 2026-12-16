import assert from 'node:assert/strict';
import { chmodSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { runAgyStreamTurn } from '../src/providers/agy-driver.js';
import { AgyResumeStore } from '../src/providers/agy-resume-store.js';
import type { StreamChunk } from '../src/providers/dsh-llm-types.js';
import { CliSessionManager } from '../src/providers/session-manager.js';
import { StreamChunkChannel } from '../src/providers/stream-emitter.js';

async function drainChannel(channel: StreamChunkChannel): Promise<StreamChunk[]> {
  const chunks: StreamChunk[] = [];
  for await (const chunk of channel) chunks.push(chunk);
  return chunks;
}

function collectText(chunks: readonly StreamChunk[]): string {
  return chunks
    .filter((c): c is Extract<StreamChunk, { type: 'text-delta' }> => c.type === 'text-delta')
    .map((c) => c.text)
    .join('');
}

interface LoggedEvent {
  pid: number;
  event: string;
  sessionId?: string;
  prompt?: string;
  model?: string;
  effort?: string;
}

async function readLogs(logFile: string): Promise<LoggedEvent[]> {
  const raw = await readFile(logFile, 'utf8').catch(() => '');
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as LoggedEvent);
}

async function createMockAgyScript(dir: string, logFile: string, failFlagFile?: string): Promise<string> {
  const fullPath = join(dir, 'mock-agy-resume.mjs');
  const script = `#!/usr/bin/env node
import { appendFileSync, existsSync } from 'node:fs';
import { createInterface } from 'node:readline';

const logFile = ${JSON.stringify(logFile)};
const failFlagFile = ${JSON.stringify(failFlagFile ?? '')};
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

let sessionCounter = 0;
let currentSessionId = '';
let activeModel = 'gemini-3-flash';
let activeEffort = 'medium';

function logEvent(entry) {
  appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...entry }) + '\\n', 'utf8');
}

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + '\\n');
}

function buildConfigOptions(model, effort) {
  return [
    {
      id: 'model',
      category: 'model',
      currentValue: model,
      options: [
        { value: 'gemini-3-flash', name: 'Gemini 3 Flash' },
        { value: 'gemini-3-pro', name: 'Gemini 3 Pro' },
      ],
    },
    {
      id: 'thought_level',
      category: 'thought_level',
      currentValue: effort,
      options: [
        { value: 'low', name: 'Low' },
        { value: 'medium', name: 'Medium' },
        { value: 'high', name: 'High' },
      ],
    },
  ];
}

rl.on('line', (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);

  if (msg.method === 'initialize') {
    const mode = process.env.MOCK_CAP_MODE || 'resume';
    const sessionCapabilities = mode === 'resume'
      ? { resume: {}, load: {} }
      : mode === 'load-only'
        ? { load: {} }
        : {};
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: {
          loadSession: mode === 'resume' || mode === 'load-only',
          promptCapabilities: { image: true },
          sessionCapabilities,
        },
      },
    });
    return;
  }

  if (msg.method === 'session/new') {
    sessionCounter += 1;
    currentSessionId = 'agy_' + process.pid + '_' + sessionCounter;
    logEvent({ event: 'session/new', sessionId: currentSessionId });
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: { sessionId: currentSessionId, configOptions: buildConfigOptions(activeModel, activeEffort) },
    });
    return;
  }

  if (msg.method === 'session/resume' || msg.method === 'session/load') {
    logEvent({ event: msg.method, sessionId: msg.params?.sessionId });
    if (process.env.MOCK_FAIL_RESUME === '1' || (failFlagFile && existsSync(failFlagFile))) {
      send({ jsonrpc: '2.0', id: msg.id, error: { code: -32000, message: 'session not found' } });
      return;
    }
    currentSessionId = msg.params?.sessionId || '';
    if (msg.method === 'session/load') {
      // Simulate historical replay notifications during session/load; must be ignored by caller
      send({
        jsonrpc: '2.0',
        method: 'session/update',
        params: {
          sessionId: currentSessionId,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'STALE_REPLAY' } },
        },
      });
    }
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        // Deliberately omit sessionId on load to test fallback to requested remoteSessionId
        ...(msg.method === 'session/resume' ? { sessionId: currentSessionId } : {}),
        configOptions: buildConfigOptions(activeModel, activeEffort),
      },
    });
    return;
  }

  if (msg.method === 'session/set_config_option') {
    if (msg.params?.configId === 'model') activeModel = msg.params.value;
    if (msg.params?.configId === 'thought_level') activeEffort = msg.params.value;
    send({ jsonrpc: '2.0', id: msg.id, result: { configOptions: buildConfigOptions(activeModel, activeEffort) } });
    return;
  }

  if (msg.method === 'session/prompt') {
    const promptText = Array.isArray(msg.params?.prompt)
      ? msg.params.prompt.filter((b) => b.type === 'text').map((b) => b.text).join('\\n')
      : String(msg.params?.prompt || '');
    logEvent({ event: 'session/prompt', sessionId: msg.params?.sessionId, prompt: promptText, model: activeModel, effort: activeEffort });
    if (promptText.includes('[FAIL]')) {
      send({ jsonrpc: '2.0', id: msg.id, error: { code: -32000, message: 'simulated failure' } });
      return;
    }
    const reply = 'ack:' + activeModel + ':' + activeEffort + ':' + promptText.slice(0, 32);
    send({
      jsonrpc: '2.0',
      method: 'session/update',
      params: {
        sessionId: msg.params?.sessionId,
        update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: reply } },
      },
    });
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: { stopReason: 'end_turn', usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 } },
    });
  }
});
`;
  await writeFile(fullPath, script, 'utf8');
  chmodSync(fullPath, 0o755);
  return fullPath;
}

test('AgyResumeStore persists across instances, enforces TTL and maxEntries', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-resume-store-'));
  const filePath = join(dir, 'agy-sessions.json');
  let now = 1_000;
  try {
    const store1 = new AgyResumeStore({ filePath, maxEntries: 2, ttlMs: 10_000, now: () => now });
    await store1.set('agy-cli::s1', {
      remoteSessionId: 'r1',
      sessionSignature: 'sig1',
      committedInputFingerprints: ['fp1'],
      lastAssistantOutput: { text: 'a1', toolCallIds: [] },
      updatedAt: 1_000,
    });
    now = 2_000;
    await store1.set('agy-cli::s2', {
      remoteSessionId: 'r2',
      sessionSignature: 'sig2',
      committedInputFingerprints: ['fp2'],
      updatedAt: 2_000,
    });
    now = 3_000;
    await store1.set('agy-cli::s3', {
      remoteSessionId: 'r3',
      sessionSignature: 'sig3',
      committedInputFingerprints: ['fp3'],
      updatedAt: 3_000,
    });
    await store1.flush();

    // Reload in fresh instance: s1 evicted by maxEntries=2
    const store2 = new AgyResumeStore({ filePath, maxEntries: 2, ttlMs: 10_000, now: () => now });
    assert.equal(await store2.get('agy-cli::s1'), undefined);
    assert.equal((await store2.get('agy-cli::s2'))?.remoteSessionId, 'r2');
    assert.equal((await store2.get('agy-cli::s3'))?.remoteSessionId, 'r3');

    // TTL expiration
    now = 12_500;
    assert.equal(await store2.get('agy-cli::s2'), undefined);
    assert.equal((await store2.get('agy-cli::s3'))?.remoteSessionId, 'r3');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY resumes across idle TTL eviction and service restart without replaying oversized history', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-resume-'));
  const logFile = join(dir, 'events.jsonl');
  const storePath = join(dir, 'agy-sessions.json');
  const script = await createMockAgyScript(dir, logFile);
  let now = 10_000;
  const traces: string[] = [];

  const manager1 = new CliSessionManager({
    idleTtlMs: 5_000,
    sweepIntervalMs: 60_000,
    now: () => now,
    agyResumeStorePath: storePath,
  });

  const bigChunk = 'x'.repeat(110_000);
  const bigHistoryTurn1Assistant = 'y'.repeat(110_000);

  try {
    // Turn 1: cold start
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        reasoningEffort: 'medium',
        sessionId: 'sess-resume-1',
        system: 'system rules',
        messages: [{ role: 'user', content: bigChunk }],
      },
      script,
      '',
      15_000,
      ch1,
      { sessionManager: manager1, logSession: (l) => traces.push(l) },
    );
    const reply1 = collectText(await drainChannel(ch1));
    assert.match(reply1, /^ack:gemini-3-flash:medium:/);

    // Expire hot process via idle TTL sweep
    now += 10_000;
    assert.equal(await manager1.sweepIdleSessions(), 1);
    assert.equal(manager1.getStats().activeSessions, 0);

    // Turn 2 after idle eviction + model/effort change: must use session/resume and send only delta
    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-pro',
        reasoningEffort: 'high',
        sessionId: 'sess-resume-1',
        system: 'system rules',
        messages: [
          { role: 'user', content: bigChunk },
          { role: 'assistant', content: reply1 },
          { role: 'user', content: 'turn 2 after ttl' },
        ],
      },
      script,
      '',
      15_000,
      ch2,
      { sessionManager: manager1, logSession: (l) => traces.push(l) },
    );
    const reply2 = collectText(await drainChannel(ch2));
    assert.equal(reply2, 'ack:gemini-3-pro:high:turn 2 after ttl');
    assert.equal(JSON.parse(traces.at(-1)!).mode, 'resume');

    // Simulate full DSH restart: dispose manager1 (keeps persisted store), create fresh manager2
    await manager1.disposeAll();

    // Even if total history exceeds 192KB (bigChunk + bigHistoryTurn1Assistant > 220KB),
    // wait: use actual reply2 and another huge turn? Here simulate a third turn on manager2
    // after restart where Turn 1 + Turn 2 + Turn 3 combined > 200KB if cold-replayed!
    const manager2 = new CliSessionManager({
      idleTtlMs: 5_000,
      sweepIntervalMs: 60_000,
      now: () => now,
      agyResumeStorePath: storePath,
    });
    try {
      const ch3 = new StreamChunkChannel();
      await runAgyStreamTurn(
        {
          provider: 'agy-cli',
          model: 'gemini-3-pro',
          reasoningEffort: 'high',
          sessionId: 'sess-resume-1',
          system: 'system rules',
          messages: [
            { role: 'user', content: bigChunk },
            { role: 'assistant', content: reply1 },
            { role: 'user', content: 'turn 2 after ttl' },
            { role: 'assistant', content: reply2 },
            { role: 'user', content: bigHistoryTurn1Assistant },
          ],
        },
        script,
        '',
        15_000,
        ch3,
        { sessionManager: manager2, logSession: (l) => traces.push(l) },
      );
      const chunks3 = await drainChannel(ch3);
      assert.deepEqual(chunks3.at(-1), { type: 'finish', reason: { kind: 'stop' } });
      assert.equal(JSON.parse(traces.at(-1)!).mode, 'resume');

      const logs = await readLogs(logFile);
      const newLogs = logs.filter((e) => e.event === 'session/new');
      const resumeLogs = logs.filter((e) => e.event === 'session/resume');
      const promptLogs = logs.filter((e) => e.event === 'session/prompt');
      assert.equal(newLogs.length, 1, 'session/new must be called only once across TTL + restart');
      assert.equal(resumeLogs.length, 2, 'both TTL eviction and restart must recover via session/resume');
      assert.equal(resumeLogs[0].sessionId, newLogs[0].sessionId);
      assert.equal(resumeLogs[1].sessionId, newLogs[0].sessionId);
      assert.equal(promptLogs[1].prompt, 'turn 2 after ttl');
      assert.equal(promptLogs[2].prompt, bigHistoryTurn1Assistant);
    } finally {
      await manager2.disposeAll();
    }
  } finally {
    await manager1.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY falls back to session/load without leaking replay chunks, and falls back to cold when resume fails or history changes', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-load-'));
  const logFile = join(dir, 'events.jsonl');
  const failFlagFile = join(dir, 'fail-resume.flag');
  const script = await createMockAgyScript(dir, logFile, failFlagFile);
  let now = 1_000;
  const manager = new CliSessionManager({ idleTtlMs: 2_000, sweepIntervalMs: 60_000, now: () => now });

  try {
    // 1. Load-only capability fallback (must ignore STALE_REPLAY notification)
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-load',
        messages: [{ role: 'user', content: 'hello load' }],
      },
      script,
      JSON.stringify({ MOCK_CAP_MODE: 'load-only' }),
      15_000,
      ch1,
      { sessionManager: manager },
    );
    const r1 = collectText(await drainChannel(ch1));

    now += 5_000;
    await manager.sweepIdleSessions();

    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-load',
        messages: [
          { role: 'user', content: 'hello load' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'follow up' },
        ],
      },
      script,
      JSON.stringify({ MOCK_CAP_MODE: 'load-only' }),
      15_000,
      ch2,
      { sessionManager: manager },
    );
    const r2 = collectText(await drainChannel(ch2));
    assert.equal(r2, 'ack:gemini-3-flash:medium:follow up');
    assert.doesNotMatch(r2, /STALE_REPLAY/);

    // 2. When remote resume fails, gracefully fall back to cold start and delete stale record
    now += 5_000;
    await manager.sweepIdleSessions();
    await writeFile(failFlagFile, '1', 'utf8');

    const ch3 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-load',
        messages: [
          { role: 'user', content: 'hello load' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'follow up' },
          { role: 'assistant', content: r2 },
          { role: 'user', content: 'after remote vanished' },
        ],
      },
      script,
      JSON.stringify({ MOCK_CAP_MODE: 'load-only' }),
      15_000,
      ch3,
      { sessionManager: manager },
    );
    const chunks3 = await drainChannel(ch3);
    assert.deepEqual(chunks3.at(-1), { type: 'finish', reason: { kind: 'stop' } });

    const logs = await readLogs(logFile);
    assert.equal(logs.filter((e) => e.event === 'session/load').length, 2);
    assert.equal(logs.filter((e) => e.event === 'session/new').length, 2);

    // 3. Rewritten history must NOT invoke session/load even when persisted record exists
    await rm(failFlagFile, { force: true });
    now += 5_000;
    await manager.sweepIdleSessions();

    const ch4 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-load',
        messages: [
          { role: 'user', content: 'EDITED first message' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'new branch' },
        ],
      },
      script,
      JSON.stringify({ MOCK_CAP_MODE: 'load-only' }),
      15_000,
      ch4,
      { sessionManager: manager },
    );
    assert.deepEqual((await drainChannel(ch4)).at(-1), { type: 'finish', reason: { kind: 'stop' } });
    const logsAfterEdit = await readLogs(logFile);
    assert.equal(logsAfterEdit.filter((e) => e.event === 'session/load').length, 2);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY clears persisted resume state after dirty turn failure', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-dirty-resume-'));
  const logFile = join(dir, 'events.jsonl');
  const script = await createMockAgyScript(dir, logFile);
  const manager = new CliSessionManager();

  try {
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-dirty',
        messages: [{ role: 'user', content: 'ok turn' }],
      },
      script,
      '',
      15_000,
      ch1,
      { sessionManager: manager },
    );
    const r1 = collectText(await drainChannel(ch1));
    assert.ok(await manager.agyResumeStore.get('agy-cli::sess-dirty'));

    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-dirty',
        messages: [
          { role: 'user', content: 'ok turn' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: '[FAIL]' },
        ],
      },
      script,
      '',
      15_000,
      ch2,
      { sessionManager: manager },
    );
    const chunks2 = await drainChannel(ch2);
    assert.equal(chunks2.at(-1)?.type, 'finish');
    assert.equal(await manager.agyResumeStore.get('agy-cli::sess-dirty'), undefined);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});
