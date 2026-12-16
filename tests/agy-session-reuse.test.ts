import assert from 'node:assert/strict';
import { chmodSync, existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { extractAgyUsage, runAgyStreamTurn } from '../src/providers/agy-driver.js';
import type { StreamChunk } from '../src/providers/dsh-llm-types.js';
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

async function createMockScript(dir: string, filename: string, body: string): Promise<string> {
  const fullPath = join(dir, filename);
  await writeFile(fullPath, `#!/usr/bin/env node\n${body.trimStart()}`, 'utf8');
  chmodSync(fullPath, 0o755);
  return fullPath;
}

function isPidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function waitForProcessExit(pid: number, timeoutMs = 2_000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!isPidAlive(pid)) return true;
    await new Promise((r) => setTimeout(r, 30));
  }
  return !isPidAlive(pid);
}

interface MockEventLog {
  pid: number;
  sessionId?: string;
  event: string;
  cwd?: string;
  hooksDir?: string;
  prompt?: string;
  configId?: string;
  value?: string;
}

async function readEventLogs(logFile: string): Promise<MockEventLog[]> {
  if (!existsSync(logFile)) return [];
  const raw = await readFile(logFile, 'utf8');
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as MockEventLog);
}

function buildMockAgyReuseScript(logFile: string): string {
  return `
import { appendFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { createInterface } from 'node:readline';

const logFile = ${JSON.stringify(logFile)};
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

let sessionCounter = 0;
let currentSessionId = '';
let activeModel = 'gemini-3-flash';
let activeEffort = 'medium';
let promptCount = 0;
let bridgeUrl = '';
let bridgeToken = '';
let pendingAbortPromptId = null;

function logEvent(entry) {
  appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...entry }) + '\\n', 'utf8');
}

function send(obj) {
  process.stdout.write(JSON.stringify(obj) + '\\n');
}

function buildConfigOptions(model, effort) {
  const efforts = model === 'gemini-3-pro'
    ? [{ value: 'low', name: 'Low' }, { value: 'high', name: 'High' }]
    : [{ value: 'low', name: 'Low' }, { value: 'medium', name: 'Medium' }, { value: 'high', name: 'High' }];
  const currentEffort = efforts.some((e) => e.value === effort) ? effort : efforts[0].value;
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
      currentValue: currentEffort,
      options: efforts,
    },
  ];
}

rl.on('line', async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);

  if (msg.method === 'initialize') {
    logEvent({ event: 'initialize', cwd: process.cwd(), hooksDir: dirname(process.env.AGY_HOOKS_FILE || '') });
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: {
          promptCapabilities: { image: true },
          sessionCapabilities: process.env.MOCK_FORK ? { fork: {} } : {},
        },
        _meta: { antigravity: { systemPrompt: { append: true } } },
      },
    });
    return;
  }

  if (msg.method === 'session/fork') {
    const snapshot = msg.params.sessionId === currentSessionId;
    const id = 'fork_' + process.pid + '_' + (++sessionCounter);
    logEvent({ event: snapshot ? 'snapshot' : 'fork', sessionId: msg.params.sessionId, value: id });
    if (!snapshot && process.env.MOCK_FORK === 'reject') {
      send({ jsonrpc: '2.0', id: msg.id, error: { code: -32000, message: 'fork unsupported' } });
      return;
    }
    if (!snapshot) currentSessionId = id;
    send({ jsonrpc: '2.0', id: msg.id, result: {
      sessionId: id, configOptions: buildConfigOptions(activeModel, activeEffort),
    } });
    return;
  }
  if (msg.method === 'session/new') {
    sessionCounter += 1;
    currentSessionId = 'acp_' + process.pid + '_' + sessionCounter;
    const srv = (msg.params?.mcpServers || [])[0];
    if (srv) {
      bridgeUrl = srv.url;
      bridgeToken = (srv.headers?.[0]?.value || '').replace(/^Bearer\\s+/i, '');
    }
    const noConfig = process.env.MOCK_NO_CONFIG_OPTIONS === '1';
    logEvent({
      event: 'session/new',
      sessionId: currentSessionId,
      cwd: msg.params?.cwd || process.cwd(),
      hooksDir: dirname(process.env.AGY_HOOKS_FILE || ''),
    });
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: noConfig
        ? { sessionId: currentSessionId, model: msg.params?.model || activeModel }
        : { sessionId: currentSessionId, configOptions: buildConfigOptions(activeModel, activeEffort) },
    });
    return;
  }

  if (msg.method === 'session/set_config_option') {
    logEvent({
      event: 'session/set_config_option',
      sessionId: msg.params?.sessionId,
      configId: msg.params?.configId,
      value: msg.params?.value,
    });
    if (process.env.MOCK_REJECT_MODEL || (process.env.MOCK_FAIL_SET_CONFIG === '1' && promptCount >= 1)) {
      send({ jsonrpc: '2.0', id: msg.id, error: { code: -32000, message: 'hot switch rejected by mock' } });
      return;
    }
    if (msg.params?.configId === 'model') {
      activeModel = msg.params.value;
      // Mirror real ACP behavior: switching model resets thought_level to the new model default
      activeEffort = activeModel === 'gemini-3-pro' ? 'low' : 'medium';
    } else if (msg.params?.configId === 'thought_level') {
      activeEffort = msg.params.value;
    }
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: { configOptions: buildConfigOptions(activeModel, activeEffort) },
    });
    return;
  }

  if (msg.method === 'session/cancel') {
    logEvent({ event: 'session/cancel', sessionId: msg.params?.sessionId });
    if (pendingAbortPromptId !== null) {
      const idToFinish = pendingAbortPromptId;
      pendingAbortPromptId = null;
      send({ jsonrpc: '2.0', id: idToFinish, result: { stopReason: 'cancelled' } });
    }
    return;
  }

  if (msg.method === 'session/prompt') {
    promptCount += 1;
    const text = msg.params?.prompt?.[0]?.text || '';
    logEvent({ event: 'session/prompt', sessionId: msg.params?.sessionId, prompt: text });

    if (text.includes('[TRIGGER_ERROR]')) {
      send({ jsonrpc: '2.0', id: msg.id, error: { code: -32001, message: 'HTTP 429 rate limit exceeded' } });
      return;
    }

    if (text.includes('[WAIT_FOR_USAGE]')) {
      for (const [sessionId, used] of [['other', 99], [currentSessionId, -1], [currentSessionId, 50], [currentSessionId, 50], [currentSessionId, 0]]) {
        send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId, update: { sessionUpdate: 'usage_update', used, size: 500 } } });
      }
      return; // The parent must receive the samples before it can cancel this unfinished RPC.
    }
    if (text.includes('[TRIGGER_ABORT]')) {
      pendingAbortPromptId = msg.id;
      send({
        jsonrpc: '2.0',
        method: 'session/update',
        params: { update: { sessionUpdate: 'agent_message_chunk', content: { text: 'partial-before-abort' } } },
      });
      return;
    }

    if (text.includes('[TRIGGER_STOP_SEQ]')) {
      send({
        jsonrpc: '2.0',
        method: 'session/update',
        params: { update: { sessionUpdate: 'agent_message_chunk', content: { text: 'hello###STOP###ignored-tail' } } },
      });
      return;
    }

    if (text.includes('[TRIGGER_TOOL_HANDOFF]')) {
      const headers = { 'Content-Type': 'application/json', Authorization: 'Bearer ' + bridgeToken };
      await fetch(bridgeUrl, {
        method: 'POST',
        headers,
        body: JSON.stringify({ jsonrpc: '2.0', id: 99, method: 'tools/call', params: { name: 'lookup', arguments: { q: 'abc' } } }),
      });
      return;
    }

    send({
      jsonrpc: '2.0',
      method: 'session/update',
      params: { update: { sessionUpdate: 'usage_update', used: 200 * promptCount, size: 1000000 } },
    });
    send({
      jsonrpc: '2.0',
      method: 'session/update',
      params: { update: { sessionUpdate: 'agent_thought_chunk', content: { text: 'thinking-' + promptCount } } },
    });
    const reply = 'pid=' + process.pid + ';sid=' + currentSessionId + ';turn=' + promptCount + ';model=' + activeModel + ';effort=' + activeEffort;
    send({
      jsonrpc: '2.0',
      method: 'session/update',
      params: { update: { sessionUpdate: 'agent_message_chunk', content: { text: reply } } },
    });

    const usage = promptCount === 1
      ? {
          inputTokens: 150,
          outputTokens: 30,
          cachedReadTokens: 0,
          cachedWriteTokens: 120,
          thoughtTokens: 12,
          totalTokens: 192,
        }
      : {
          inputTokens: 40,
          outputTokens: 25,
          cachedReadTokens: 140,
          cachedWriteTokens: 10,
          thoughtTokens: 8,
          totalTokens: 223,
        };

    send({ jsonrpc: '2.0', id: msg.id, result: { stopReason: 'end_turn', usage } });
  }
});
`;
}

for (const fork of ['yes', 'reject']) {
  test('AGY edits fork only the longest confirmed prefix, fallback once: ' + fork, async () => {
    const dir = await mkdtemp(join(tmpdir(), 'nexus-branch-'));
    const log = join(dir, 'events');
    const manager = new CliSessionManager();
    const traces: string[] = [];
    const script = await createMockScript(dir, 'mock.mjs', buildMockAgyReuseScript(log));
    const chat = async (texts: string[], sessionId = 'private-id', system = 'secret-system') => {
      const channel = new StreamChunkChannel();
      await runAgyStreamTurn({
        provider: 'agy-cli', model: 'gemini-3-flash', system, sessionId,
        messages: texts.map((content, i) => ({ role: i % 2 ? 'assistant' : 'user', content })),
      }, script, JSON.stringify({ MOCK_FORK: fork }), 8000, channel, {
        sessionManager: manager, logSession: (line) => traces.push(line),
      });
      const chunks = await drainChannel(channel);
      assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } });
      return collectText(chunks);
    };
    try {
      const a = await chat(['private-A']);
      const b = await chat(['private-A', a, 'B']);
      const ab = ['private-A', a, 'B', b];
      await chat([...ab, 'C']);
      await chat([...ab, 'D']);
      let events = await readEventLogs(log);
      const snapshots = events.filter(e => e.event === 'snapshot');
      assert.equal(snapshots.length, 2);
      assert.equal(events.find(e => e.event === 'fork')?.sessionId, snapshots[1].value);
      const prompts = events.filter(e => e.event === 'session/prompt');
      assert.equal(prompts.length, 4);
      if (fork === 'yes') assert.equal(prompts[3].prompt, 'D');
      else assert.match(prompts[3].prompt!, /private-A/);
      const d = JSON.parse(traces.at(-1)!);
      assert.equal(d.mode, fork === 'yes' ? 'fork' : 'cold');
      assert.equal(d.matchedMessages, fork === 'yes' ? 4 : 0);
      assert.equal(d.usage.inputTokens, 150);
      assert.doesNotMatch(traces.join(''), /private-A|secret-system|private-id|acp_|fork_[0-9]/);
      // Cross-session read-only fork reuses verified prefix under identical system/tools;
      // changed system instructions must never fork.
      await chat([...ab, 'E'], 'different');
      await chat([...ab, 'F'], 'private-id', 'changed');
      events = await readEventLogs(log);
      if (fork === 'yes') {
        assert.equal(events.filter(e => e.event === 'fork').length, 2);
        assert.equal(events.filter(e => e.event === 'fork').at(-1)?.sessionId, snapshots[1].value);
        assert.equal(events.filter(e => e.event === 'session/prompt')[4].prompt, 'E');
        assert.match(events.filter(e => e.event === 'session/prompt')[5].prompt!, /changed/);
      } else {
        assert.equal(events.filter(e => e.event === 'fork').length, 2);
        assert.match(events.filter(e => e.event === 'session/prompt')[5].prompt!, /changed/);
      }
      await chat(['private-A', a, 'G']);
      events = await readEventLogs(log);
      if (fork === 'yes') {
        assert.equal(events.filter(e => e.event === 'fork').at(-1)?.sessionId, snapshots[0].value);
      }
    } finally {
      await manager.disposeAll();
      await rm(dir, { recursive: true, force: true });
    }
  });
}

test('AGY never prompts the default model when selection is rejected', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-model-'));
  const log = join(dir, 'events');
  const manager = new CliSessionManager();
  try {
    const script = await createMockScript(dir, 'mock.mjs', buildMockAgyReuseScript(log));
    const channel = new StreamChunkChannel();
    await runAgyStreamTurn({
      provider: 'agy-cli', model: 'gemini-3-pro', sessionId: 's',
      messages: [{ role: 'user', content: 'do not send' }],
    }, script, JSON.stringify({ MOCK_REJECT_MODEL: '1' }), 8000, channel, { sessionManager: manager });
    const last = (await drainChannel(channel)).at(-1);
    assert.ok(last?.type === 'finish' && last.reason.kind === 'error');
    assert.ok(!(await readEventLogs(log)).some(e => e.event === 'session/prompt'));
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('extractAgyUsage maps ACP real usage fields and stays compatible with legacy field names', () => {
  assert.deepEqual(
    extractAgyUsage({
      usage: {
        inputTokens: 50,
        outputTokens: 20,
        cachedReadTokens: 1200,
        cachedWriteTokens: 300,
        thoughtTokens: 45,
        totalTokens: 1615,
      },
    }),
    {
      inputTokens: 50,
      outputTokens: 20,
      totalTokens: 1615,
      cacheReadTokens: 1200,
      cacheWriteTokens: 300,
      reasoningTokens: 45,
    },
  );

  assert.deepEqual(
    extractAgyUsage({
      usage: {
        inputTokens: 10,
        outputTokens: 5,
        cacheReadTokens: 80,
        cacheWriteTokens: 20,
        reasoningTokens: 7,
      },
    }),
    {
      inputTokens: 10,
      outputTokens: 5,
      cacheReadTokens: 80,
      cacheWriteTokens: 20,
      reasoningTokens: 7,
    },
  );

  assert.equal(extractAgyUsage({}), undefined);
});

test('Agy persistent session reuses same PID & acpSessionId across turns, sends delta-only prompt without system instructions, maps usage, hot-switches effort/model, and cleans up on disposeAll', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-agy-reuse-'));
  const logFile = join(dir, 'events.jsonl');
  const sessionManager = new CliSessionManager();

  try {
    const agyScript = await createMockScript(dir, 'mock-agy-reuse.mjs', buildMockAgyReuseScript(logFile));
    const systemPrompt = 'You are a concise test assistant. Remember all user facts.';

    // Turn 1: cold start
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        reasoningEffort: 'low',
        sessionId: 'sess-main-1',
        system: systemPrompt,
        messages: [{ role: 'user', content: 'Remember secret token ZEBRA-77.' }],
      },
      agyScript,
      '',
      15_000,
      ch1,
      { sessionManager },
    );
    const chunks1 = await drainChannel(ch1);
    const text1 = collectText(chunks1);
    assert.match(text1, /turn=1;model=gemini-3-flash;effort=low/);
    assert.deepEqual(chunks1.find((c) => c.type === 'usage' && !c.contextOnly), {
      type: 'usage',
      contextOccupancy: { used: 200, size: 1000000 },
      usage: {
        inputTokens: 150,
        outputTokens: 30,
        totalTokens: 192,
        cacheReadTokens: 0,
        cacheWriteTokens: 120,
        reasoningTokens: 12,
      },
    });
    assert.deepEqual(chunks1.at(-1), { type: 'finish', reason: { kind: 'stop' } });

    // Turn 2: continuation + hot-switch reasoningEffort to high
    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        reasoningEffort: 'high',
        sessionId: 'sess-main-1',
        system: systemPrompt,
        messages: [
          { role: 'user', content: 'Remember secret token ZEBRA-77.' },
          { role: 'assistant', content: text1 },
          { role: 'user', content: 'What was the secret token?' },
        ],
      },
      agyScript,
      '',
      15_000,
      ch2,
      { sessionManager },
    );
    const chunks2 = await drainChannel(ch2);
    const text2 = collectText(chunks2);
    assert.match(text2, /turn=2;model=gemini-3-flash;effort=high/);
    assert.deepEqual(chunks2.find((c) => c.type === 'usage' && !c.contextOnly), {
      type: 'usage',
      contextOccupancy: { used: 400, size: 1000000 },
      usage: {
        inputTokens: 40,
        outputTokens: 25,
        totalTokens: 223,
        cacheReadTokens: 140,
        cacheWriteTokens: 10,
        reasoningTokens: 8,
      },
    });
    assert.deepEqual(chunks2.at(-1), { type: 'finish', reason: { kind: 'stop' } });

    // Turn 3: continuation + hot-switch model to gemini-3-pro AND effort to high
    const ch3 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-pro',
        reasoningEffort: 'high',
        sessionId: 'sess-main-1',
        system: systemPrompt,
        messages: [
          { role: 'user', content: 'Remember secret token ZEBRA-77.' },
          { role: 'assistant', content: text1 },
          { role: 'user', content: 'What was the secret token?' },
          { role: 'assistant', content: text2 },
          { role: 'user', content: 'Confirm again on pro model.' },
        ],
      },
      agyScript,
      '',
      15_000,
      ch3,
      { sessionManager },
    );
    const chunks3 = await drainChannel(ch3);
    const text3 = collectText(chunks3);
    assert.match(text3, /turn=3;model=gemini-3-pro;effort=high/);

    // Verify protocol logs
    const logs = await readEventLogs(logFile);
    const sessionNewLogs = logs.filter((e) => e.event === 'session/new');
    assert.equal(sessionNewLogs.length, 1, 'session/new should be called exactly once');

    const promptLogs = logs.filter((e) => e.event === 'session/prompt');
    assert.equal(promptLogs.length, 3);

    const pid1 = promptLogs[0].pid;
    const sid1 = promptLogs[0].sessionId;
    assert.equal(promptLogs[1].pid, pid1, 'turn 2 should reuse same process PID');
    assert.equal(promptLogs[1].sessionId, sid1, 'turn 2 should reuse same acpSessionId');
    assert.equal(promptLogs[2].pid, pid1, 'turn 3 should reuse same process PID');
    assert.equal(promptLogs[2].sessionId, sid1, 'turn 3 should reuse same acpSessionId');

    assert.match(promptLogs[0].prompt ?? '', /\[System Instructions\]/);
    assert.match(promptLogs[0].prompt ?? '', /ZEBRA-77/);
    assert.equal(promptLogs[1].prompt, 'What was the secret token?');
    assert.ok(!(promptLogs[1].prompt ?? '').includes('[System Instructions]'), 'turn 2 must not resend system prompt');
    assert.equal(promptLogs[2].prompt, 'Confirm again on pro model.');
    assert.ok(!(promptLogs[2].prompt ?? '').includes('[System Instructions]'), 'turn 3 must not resend system prompt');

    const setConfigLogs = logs.filter((e) => e.event === 'session/set_config_option');
    assert.ok(
      setConfigLogs.some((e) => e.configId === 'thought_level' && e.value === 'high'),
      'should hot-switch thought_level via session/set_config_option',
    );
    const modelSwitchIdx = setConfigLogs.findIndex((e) => e.configId === 'model' && e.value === 'gemini-3-pro');
    assert.ok(modelSwitchIdx >= 0, 'should hot-switch model via session/set_config_option');
    assert.ok(
      setConfigLogs.slice(modelSwitchIdx + 1).some((e) => e.configId === 'thought_level' && e.value === 'high'),
      'should re-apply thought_level after model switch using updated configOptions',
    );

    const stats = sessionManager.getStats();
    assert.equal(stats.coldStarts, 1);
    assert.equal(stats.hits, 2);
    assert.equal(stats.activeSessions, 1);
    assert.equal(stats.byKind.agy, 1);

    const sessionTempDir = sessionNewLogs[0].cwd!;
    assert.ok(existsSync(sessionTempDir), 'session tempDir should exist while session is hot');
    assert.equal(isPidAlive(pid1), true, 'child process should remain alive while session is hot');

    // Dispose all sessions and verify process & tempDir cleanup
    await sessionManager.disposeAll();
    assert.equal(sessionManager.getStats().activeSessions, 0);
    assert.equal(await waitForProcessExit(pid1), true, 'child process should exit after disposeAll');
    assert.equal(existsSync(sessionTempDir), false, 'session tempDir should be deleted after disposeAll');
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('Agy session isolates purpose=compaction, rebuilds on history rewrite, and rebuilds when hot-switch is unsupported or fails', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-agy-isolation-'));
  const logFile = join(dir, 'events.jsonl');
  const sessionManager = new CliSessionManager();

  try {
    const agyScript = await createMockScript(dir, 'mock-agy-iso.mjs', buildMockAgyReuseScript(logFile));

    // Turn 1: create hot session
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-iso-1',
        messages: [{ role: 'user', content: 'first message' }],
      },
      agyScript,
      '',
      15_000,
      ch1,
      { sessionManager },
    );
    const text1 = collectText(await drainChannel(ch1));

    // Compaction run with same sessionId must be isolated and leave hot session intact
    const chComp = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-iso-1',
        purpose: 'compaction',
        messages: [{ role: 'user', content: 'summarize conversation' }],
      },
      agyScript,
      '',
      15_000,
      chComp,
      { sessionManager },
    );
    const compChunks = await drainChannel(chComp);
    assert.deepEqual(compChunks.at(-1), { type: 'finish', reason: { kind: 'stop' } });
    assert.equal(sessionManager.getStats().isolatedRuns, 1);

    // Turn 2 on original sessionId should still hit the original hot session
    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-iso-1',
        messages: [
          { role: 'user', content: 'first message' },
          { role: 'assistant', content: text1 },
          { role: 'user', content: 'second message' },
        ],
      },
      agyScript,
      '',
      15_000,
      ch2,
      { sessionManager },
    );
    const text2 = collectText(await drainChannel(ch2));
    assert.match(text2, /turn=2;/);

    const logsBeforeRewrite = await readEventLogs(logFile);
    const promptLogsBefore = logsBeforeRewrite.filter((e) => e.event === 'session/prompt');
    assert.equal(promptLogsBefore.length, 3);
    const mainPid = promptLogsBefore[0].pid;
    const compactionPid = promptLogsBefore[1].pid;
    assert.notEqual(compactionPid, mainPid, 'compaction run must use isolated process');
    assert.equal(promptLogsBefore[2].pid, mainPid, 'subsequent turn must still hit original hot session');
    assert.equal(await waitForProcessExit(compactionPid), true, 'isolated compaction process must exit immediately');

    // History rewrite must rebuild session (new PID & full history sent)
    const ch3 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-iso-1',
        messages: [
          { role: 'user', content: 'REWRITTEN first message' },
          { role: 'assistant', content: text1 },
          { role: 'user', content: 'third message' },
        ],
      },
      agyScript,
      '',
      15_000,
      ch3,
      { sessionManager },
    );
    const text3 = collectText(await drainChannel(ch3));
    assert.match(text3, /turn=1;/);
    assert.equal(sessionManager.getStats().rebuilds, 1);

    const logsAfterRewrite = await readEventLogs(logFile);
    const promptLogsAfter = logsAfterRewrite.filter((e) => e.event === 'session/prompt');
    const rebuiltPid = promptLogsAfter[3].pid;
    assert.notEqual(rebuiltPid, mainPid, 'history rewrite must spawn new process');
    assert.match(promptLogsAfter[3].prompt ?? '', /REWRITTEN first message/);
    assert.equal(await waitForProcessExit(mainPid), true, 'replaced session process must be disposed');

    // Hot-switch failure must fall back to rebuilding session cleanly
    const chFail1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        reasoningEffort: 'low',
        sessionId: 'sess-hotswitch-fail',
        messages: [{ role: 'user', content: 'start with low' }],
      },
      agyScript,
      JSON.stringify({ MOCK_FAIL_SET_CONFIG: '1' }),
      15_000,
      chFail1,
      { sessionManager },
    );
    const failText1 = collectText(await drainChannel(chFail1));

    const chFail2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        reasoningEffort: 'high',
        sessionId: 'sess-hotswitch-fail',
        messages: [
          { role: 'user', content: 'start with low' },
          { role: 'assistant', content: failText1 },
          { role: 'user', content: 'switch effort to high' },
        ],
      },
      agyScript,
      JSON.stringify({ MOCK_FAIL_SET_CONFIG: '1' }),
      15_000,
      chFail2,
      { sessionManager },
    );
    const failChunks2 = await drainChannel(chFail2);
    const failText2 = collectText(failChunks2);
    assert.match(failText2, /turn=1;model=gemini-3-flash;effort=high/);
    assert.deepEqual(failChunks2.at(-1), { type: 'finish', reason: { kind: 'stop' } });

    // Session without configOptions must also rebuild when model changes
    const chNoCfg1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-no-cfg',
        messages: [{ role: 'user', content: 'turn on no-config session' }],
      },
      agyScript,
      JSON.stringify({ MOCK_NO_CONFIG_OPTIONS: '1' }),
      15_000,
      chNoCfg1,
      { sessionManager },
    );
    const noCfgText1 = collectText(await drainChannel(chNoCfg1));
    assert.match(noCfgText1, /turn=1;/);

    const chNoCfg2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-pro',
        sessionId: 'sess-no-cfg',
        messages: [
          { role: 'user', content: 'turn on no-config session' },
          { role: 'assistant', content: noCfgText1 },
          { role: 'user', content: 'switch model without configOptions' },
        ],
      },
      agyScript,
      JSON.stringify({ MOCK_NO_CONFIG_OPTIONS: '1' }),
      15_000,
      chNoCfg2,
      { sessionManager },
    );
    const noCfgChunks2 = await drainChannel(chNoCfg2);
    const noCfgText2 = collectText(noCfgChunks2);
    assert.match(noCfgText2, /turn=1;/);
    assert.deepEqual(noCfgChunks2.at(-1), { type: 'finish', reason: { kind: 'stop' } });
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('Agy session destroys dirty sessions on error, abort, stopSequence truncation, and tool handoff', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-agy-dirty-'));
  const logFile = join(dir, 'events.jsonl');
  const sessionManager = new CliSessionManager();

  try {
    const agyScript = await createMockScript(dir, 'mock-agy-dirty.mjs', buildMockAgyReuseScript(logFile));

    // 1. Error destroys existing hot session
    const chOk = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-err',
        messages: [{ role: 'user', content: 'hello' }],
      },
      agyScript,
      '',
      15_000,
      chOk,
      { sessionManager },
    );
    const okText = collectText(await drainChannel(chOk));
    assert.equal(sessionManager.getStats().activeSessions, 1);

    const logs1 = await readEventLogs(logFile);
    const errSessionPid = logs1.find((e) => e.event === 'session/new')!.pid;
    const errSessionDir = logs1.find((e) => e.event === 'session/new')!.cwd!;

    const chErr = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-err',
        messages: [
          { role: 'user', content: 'hello' },
          { role: 'assistant', content: okText },
          { role: 'user', content: '[TRIGGER_ERROR]' },
        ],
      },
      agyScript,
      '',
      15_000,
      chErr,
      { sessionManager },
    );
    const errChunks = await drainChannel(chErr);
    assert.equal(errChunks.at(-1)?.type, 'finish');
    assert.equal((errChunks.at(-1) as { reason: { kind: string; failure?: { code: string } } }).reason.kind, 'error');
    assert.equal((errChunks.at(-1) as { reason: { failure?: { code: string } } }).reason.failure?.code, 'RATE_LIMIT');
    assert.equal(sessionManager.getStats().activeSessions, 0);
    assert.equal(await waitForProcessExit(errSessionPid), true);
    assert.equal(existsSync(errSessionDir), false);

    // 2. Abort destroys session
    const ac = new AbortController();
    const chAbort = new StreamChunkChannel();
    const abortTurn = runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-abort',
        messages: [{ role: 'user', content: '[TRIGGER_ABORT]' }],
        signal: ac.signal,
      },
      agyScript,
      '',
      15_000,
      chAbort,
      { sessionManager },
    );
    setTimeout(() => ac.abort(), 80);
    await abortTurn;
    const abortChunks = await drainChannel(chAbort);
    assert.equal((abortChunks.at(-1) as { reason: { kind: string } }).reason.kind, 'aborted');
    assert.equal(sessionManager.getStats().activeSessions, 0);

    // 3. Stop sequence truncation destroys session
    const chStop = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-stop',
        stop: ['###STOP###'],
        messages: [{ role: 'user', content: '[TRIGGER_STOP_SEQ]' }],
      },
      agyScript,
      '',
      15_000,
      chStop,
      { sessionManager },
    );
    const stopChunks = await drainChannel(chStop);
    assert.equal(collectText(stopChunks), 'hello');
    assert.deepEqual(stopChunks.at(-1), { type: 'finish', reason: { kind: 'stop' } });
    assert.equal(sessionManager.getStats().activeSessions, 0);

    // 4. Tool call suspends persistent session in P2 (no session/cancel) until resumed or disposed
    const chTool = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-tool',
        messages: [{ role: 'user', content: '[TRIGGER_TOOL_HANDOFF]' }],
        tools: [{ name: 'lookup', description: 'lookup', parameters: { type: 'object', properties: {} } }],
      },
      agyScript,
      '',
      15_000,
      chTool,
      { sessionManager },
    );
    const toolChunks = await drainChannel(chTool);
    assert.deepEqual(toolChunks.at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });
    assert.equal(sessionManager.getStats().activeSessions, 1);

    const logsBeforeDispose = await readEventLogs(logFile);
    const toolPromptLog = logsBeforeDispose.find((e) => e.event === 'session/prompt' && (e.prompt ?? '').includes('[TRIGGER_TOOL_HANDOFF]'));
    assert.ok(toolPromptLog?.sessionId, 'tool prompt session should be logged');
    assert.equal(
      logsBeforeDispose.some((e) => e.event === 'session/cancel' && e.sessionId === toolPromptLog.sessionId),
      false,
      'P2 deferred tool suspension must not send session/cancel',
    );
    const toolSessionDir = logsBeforeDispose.find((e) => e.event === 'session/new' && e.sessionId === toolPromptLog.sessionId)!.cwd!;

    await sessionManager.disposeAll();
    assert.equal(sessionManager.getStats().activeSessions, 0);
    assert.equal(await waitForProcessExit(toolPromptLog.pid), true);
    assert.equal(existsSync(toolSessionDir), false);
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

for (const persistent of [true, false]) {
  test(`agy streams distinct context readings before RPC settlement (persistent=${persistent})`, async () => {
    const dir = await mkdtemp(join(tmpdir(), 'nexus-live-'));
    const manager = new CliSessionManager();
    const controller = new AbortController();
    const channel = new StreamChunkChannel();
    const script = await createMockScript(dir, 'mock.mjs', buildMockAgyReuseScript(join(dir, 'log')));
    const timeout = setTimeout(() => controller.abort(), 5000);
    const run = runAgyStreamTurn({
      provider: 'agy-cli', model: 'gemini-3-flash', signal: controller.signal,
      ...(persistent ? { sessionId: 'live' } : {}),
      messages: [{ role: 'user', content: '[WAIT_FOR_USAGE]' }],
    }, script, '', 8000, channel, { sessionManager: manager });
    try {
      const it = channel[Symbol.asyncIterator]();
      for (const used of [50, 0]) {
        assert.deepEqual((await it.next()).value, {
          type: 'usage', contextOnly: true, contextOccupancy: { used, size: 500 },
          usage: { inputTokens: 0, outputTokens: 0 },
        });
        assert.equal(channel.hasEnded, false);
      }
    } finally {
      clearTimeout(timeout);
      controller.abort();
      await run;
      await manager.disposeAll();
      await rm(dir, { recursive: true, force: true });
    }
  });
}
