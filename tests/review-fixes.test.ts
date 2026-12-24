import assert from 'node:assert/strict';
import { chmodSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PassThrough } from 'node:stream';
import test from 'node:test';
import { BridgeToolServer } from '../src/bridge/mcp-tool-bridge.js';
import { LineRpcChannel, type JsonRpcMessage } from '../src/cli/line-rpc.js';
import { planAgyModelSelection, runAgyStreamTurn } from '../src/providers/agy-driver.js';
import { runClaudeStreamTurn } from '../src/providers/claude-driver.js';
import { runCodexStreamTurn } from '../src/providers/codex-driver.js';
import type {
  AttachmentStoreLike,
  GenerateOptions,
  ImageBlock,
  RequestMessage,
  StreamChunk,
} from '../src/providers/dsh-llm-types.js';
import {
  buildMultimodalTurnInput,
  DEFAULT_IMAGE_MAX_BYTES,
  loadImageBlock,
  TRAILING_HOST_CONTEXT_HEADER,
} from '../src/providers/image-loader.js';
import {
  CliSessionManager,
  planSessionContinuation,
  type ManagedCliSession,
} from '../src/providers/session-manager.js';
import { StreamChunkChannel } from '../src/providers/stream-emitter.js';
import {
  parseToolResultMessage,
  toCodexDynamicToolResponse,
  toMcpToolResultPayload,
} from '../src/providers/tool-result-format.js';

const TINY_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
);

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

async function waitForLogMatch(
  logFile: string,
  predicate: (lines: Record<string, unknown>[]) => boolean,
  timeoutMs = 3_000,
): Promise<Record<string, unknown>[]> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const raw = await readFile(logFile, 'utf8');
      const entries = raw
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean)
        .map((line) => JSON.parse(line) as Record<string, unknown>);
      if (predicate(entries)) return entries;
    } catch {
      // file not created yet
    }
    await new Promise((r) => setTimeout(r, 25));
  }
  const raw = await readFile(logFile, 'utf8').catch(() => '');
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as Record<string, unknown>);
}

function createFakeSession(id: string, sessionId = 'sess-1') {
  let alive = true;
  let disposeCount = 0;
  const session: ManagedCliSession & {
    readonly id: string;
    readonly disposeCount: () => number;
    readonly kill: () => void;
  } = {
    id,
    kind: 'codex',
    providerId: 'codex-cli',
    sessionId,
    remoteSessionId: `remote-${id}`,
    pid: 2000,
    sessionSignature: 'sig-1',
    isAlive: () => alive,
    dispose: async () => {
      disposeCount += 1;
      alive = false;
    },
    disposeCount: () => disposeCount,
    kill: () => {
      alive = false;
    },
  };
  return session;
}

function makeOptions(messages: RequestMessage[], overrides: Partial<GenerateOptions> = {}): GenerateOptions {
  return {
    provider: 'codex-cli',
    model: 'gpt-5.4',
    sessionId: 'sess-1',
    messages,
    ...overrides,
  };
}

// ============================================================================
// [P1-Q1] LineRpcChannel guards non-object JSON values
// ============================================================================
test('[P1-Q1] LineRpcChannel ignores valid non-object JSON lines without crashing', async () => {
  const stdout = new PassThrough();
  const stdin = new PassThrough();
  const received: JsonRpcMessage[] = [];
  const parseErrors: string[] = [];

  const rpc = new LineRpcChannel(
    stdout,
    stdin,
    (msg) => received.push(msg),
    (_err, raw) => parseErrors.push(raw),
  );

  stdout.write('null\n');
  stdout.write('123\n');
  stdout.write('true\n');
  stdout.write('"hello"\n');
  stdout.write('[1,2,3]\n');
  stdout.write('{"jsonrpc":"2.0","method":"ping/ok","params":{"v":1}}\n');
  stdout.end();

  await new Promise((r) => setTimeout(r, 30));
  rpc.close();

  assert.equal(parseErrors.length, 0);
  assert.equal(received.length, 1);
  assert.equal(received[0].method, 'ping/ok');
});

// ============================================================================
// [P1-M7] image-loader 4 MiB hard cap + interleaved tool result parts
// ============================================================================
test('[P1-M7] loadImageBlock rejects images over maxBytes across all sources and tool-result-format preserves text-image-text order', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-m7-'));
  const bigFile = join(dir, 'big.png');
  const oversized = Buffer.alloc(DEFAULT_IMAGE_MAX_BYTES + 16, 1);
  await writeFile(bigFile, oversized);

  try {
    const storeOversized: AttachmentStoreLike = {
      async readImageRequest() {
        return { data: oversized, mediaType: 'image/png' };
      },
      async readImage() {
        return { data: oversized, mediaType: 'image/png' };
      },
    };

    const rejected = await loadImageBlock(
      { type: 'image', attachment: { attachmentId: 'att_big', path: bigFile, filename: 'big.png', mediaType: 'image/png' } },
      { attachments: storeOversized },
    );
    assert.equal(rejected, undefined);

    // buildMultimodalTurnInput falls back to text placeholder when image exceeds cap
    const built = await buildMultimodalTurnInput(
      [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Look:' },
            { type: 'image', attachment: { attachmentId: 'att_big', filename: 'big.png', mediaType: 'image/png' } } as ImageBlock,
          ],
        },
      ],
      { attachments: storeOversized },
    );
    assert.equal(built.hasImages, false);
    assert.match(built.fallbackText, /\[Image attachment: big\.png/);

    // Tool result preserves [Text A, Image, Text B] ordering
    const parsed = parseToolResultMessage({
      role: 'tool',
      source: { callId: 'c_interleave' },
      isError: false,
      content: [
        { type: 'text', text: 'Caption A' },
        { type: 'image', attachment: { attachmentId: 'img_1', mediaType: 'image/png' } },
        { type: 'text', text: 'Caption B' },
      ],
    });
    assert.equal(parsed.parts.length, 3);

    const codexResp = toCodexDynamicToolResponse(parsed, [{ base64: 'QUJD', mediaType: 'image/png' }]);
    assert.deepEqual(codexResp, {
      contentItems: [
        { type: 'inputText', text: 'Caption A' },
        { type: 'inputImage', imageUrl: 'data:image/png;base64,QUJD' },
        { type: 'inputText', text: 'Caption B' },
      ],
      success: true,
    });

    const mcpResp = toMcpToolResultPayload(parsed, [{ base64: 'QUJD', mediaType: 'image/png' }]);
    assert.deepEqual(mcpResp, {
      content: [
        { type: 'text', text: 'Caption A' },
        { type: 'image', data: 'QUJD', mimeType: 'image/png' },
        { type: 'text', text: 'Caption B' },
      ],
      isError: false,
    });

    // Rejected non-offloaded tool image (e.g. oversized) emits text placeholder in-place instead of vanishing
    const oversizedParsed = parseToolResultMessage({
      role: 'tool',
      source: { callId: 'c_oversized_img' },
      isError: false,
      content: [
        { type: 'text', text: 'Caption A' },
        { type: 'image', attachment: { attachmentId: 'img_big', filename: 'huge.png', mediaType: 'image/png' } },
        { type: 'text', text: 'Caption B' },
      ],
    });
    const codexPlaceholderResp = toCodexDynamicToolResponse(oversizedParsed, [undefined]);
    assert.equal(codexPlaceholderResp.contentItems.length, 1);
    assert.equal(codexPlaceholderResp.contentItems[0].type, 'inputText');
    assert.equal(
      (codexPlaceholderResp.contentItems[0] as { type: 'inputText'; text: string }).text,
      'Caption A\n[Image attachment: huge.png (image/png)]\nCaption B',
    );
    const mcpPlaceholderResp = toMcpToolResultPayload(oversizedParsed, [undefined]);
    assert.deepEqual(mcpPlaceholderResp, {
      content: [{ type: 'text', text: 'Caption A\n[Image attachment: huge.png (image/png)]\nCaption B' }],
      isError: false,
    });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

// ============================================================================
// [P0-1] Suspended tool-wait protection against LRU/TTL & failedToolBatches
// ============================================================================
test('[P0-1] CliSessionManager shields awaiting-tool sessions from LRU/normal TTL, rejects lost batches with TRANSPORT without cold restart, and recovers on new user turn', async () => {
  let fakeNow = 10_000;
  const manager = new CliSessionManager({
    maxSessions: 1,
    idleTtlMs: 5_000,
    awaitingToolIdleTtlMs: 30_000,
    sweepIntervalMs: 60_000,
    now: () => fakeNow,
  });

  const sessions: ReturnType<typeof createFakeSession>[] = [];
  let coldRuns = 0;

  try {
    // 1. Session A enters awaiting-tool state
    await manager.runWithSession({
      kind: 'codex',
      options: makeOptions([{ role: 'user', content: 'run side effect' }], { sessionId: 'A' }),
      sessionSignature: 'sig-1',
      createSession: async () => {
        const s = createFakeSession('a1', 'A');
        sessions.push(s);
        return s;
      },
      runTurn: async ({ mode }) => {
        if (mode === 'cold') coldRuns += 1;
        return {
          keepSession: true,
          awaitingToolCallIds: ['call_side_effect'],
          assistantOutput: {
            text: '',
            toolCallIds: ['call_side_effect'],
            toolCalls: [{ id: 'call_side_effect', name: 'delete_file', arguments: '{"path":"x"}' }],
          },
        };
      },
      runEphemeral: async () => {},
    });

    // 2. Another session B triggers LRU pressure (maxSessions=1): suspended A must NOT be evicted
    fakeNow = 12_000;
    await manager.runWithSession({
      kind: 'codex',
      options: makeOptions([{ role: 'user', content: 'other session' }], { sessionId: 'B' }),
      sessionSignature: 'sig-1',
      createSession: async () => {
        const s = createFakeSession('b1', 'B');
        sessions.push(s);
        return s;
      },
      runTurn: async () => ({ keepSession: true, assistantOutput: { text: 'ok', toolCallIds: [] } }),
      runEphemeral: async () => {},
    });
    assert.equal(sessions[0].disposeCount(), 0, 'awaiting-tool session must survive LRU eviction');

    // 3. Normal idle TTL (5s) passes: B is swept, but suspended A survives until awaitingToolIdleTtlMs (30s)
    fakeNow = 20_000;
    const swept1 = await manager.sweepIdleSessions();
    assert.equal(swept1, 1);
    assert.equal(sessions[1].disposeCount(), 1);
    assert.equal(sessions[0].disposeCount(), 0, 'awaiting-tool session must survive normal idleTtlMs');

    // 4. Exceed awaitingToolIdleTtlMs (30s): A is swept and recorded in failedToolBatches
    fakeNow = 50_000;
    const swept2 = await manager.sweepIdleSessions();
    assert.equal(swept2, 1);
    assert.equal(sessions[0].disposeCount(), 1);

    // 5. Turn 1B arrives carrying the original tool result -> MUST fail with TRANSPORT and NEVER cold-restart,
    // including across identical automatic retries from DSH retry policy.
    const failedResumeRequest = () =>
      manager.runWithSession({
        kind: 'codex',
        options: makeOptions(
          [
            { role: 'user', content: 'run side effect' },
            {
              role: 'assistant',
              content: [{ type: 'tool-call', id: 'call_side_effect', name: 'delete_file', arguments: '{"path":"x"}' }],
            },
            { role: 'tool', source: { callId: 'call_side_effect' }, content: 'deleted' },
          ],
          { sessionId: 'A' },
        ),
        sessionSignature: 'sig-1',
        createSession: async () => {
          coldRuns += 1;
          return createFakeSession('should-not-create', 'A');
        },
        runTurn: async () => {
          throw new Error('runTurn must not be invoked for failed tool batch');
        },
        runEphemeral: async () => {},
      });

    let coldRunsBefore = coldRuns;
    for (let attempt = 0; attempt < 2; attempt += 1) {
      await assert.rejects(
        failedResumeRequest(),
        (err: unknown) => {
          const rec = err as { code?: string };
          return rec.code === 'TRANSPORT';
        },
      );
    }
    assert.equal(coldRuns, coldRunsBefore, 'failed tool batch and its retries must never trigger cold restart');

    // 6. New ordinary user turn (not carrying failed toolCallId) clears any record and cold-starts cleanly
    await manager.runWithSession({
      kind: 'codex',
      options: makeOptions([{ role: 'user', content: 'fresh start' }], { sessionId: 'A' }),
      sessionSignature: 'sig-1',
      createSession: async () => createFakeSession('a2', 'A'),
      runTurn: async ({ mode }) => {
        assert.equal(mode, 'cold');
        return { keepSession: true, assistantOutput: { text: 'ready', toolCallIds: [] } };
      },
      runEphemeral: async () => {},
    });
  } finally {
    await manager.disposeAll();
  }
});

// ============================================================================
// [P0-1] Agy same-window premature prompt end must record failedToolBatch
// ============================================================================
test('[P0-1] Agy premature session/prompt end in the same tool-calls window prevents cold restart on Turn 1B', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-p01-'));
  const logFile = join(dir, 'events.jsonl');
  const sessionManager = new CliSessionManager();

  const script = `
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
const logFile = ${JSON.stringify(logFile)};
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
let bridgeUrl = '';
let bridgeToken = '';
function send(o) { process.stdout.write(JSON.stringify(o) + '\\n'); }
function log(e) { appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...e }) + '\\n', 'utf8'); }

rl.on('line', async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === 'initialize') {
    send({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } });
    return;
  }
  if (msg.method === 'session/new') {
    const srv = (msg.params?.mcpServers || [])[0];
    if (srv) {
      bridgeUrl = srv.url;
      bridgeToken = (srv.headers?.[0]?.value || '').replace(/^Bearer\\s+/i, '');
    }
    log({ event: 'session/new' });
    send({ jsonrpc: '2.0', id: msg.id, result: { sessionId: 'acp_' + process.pid } });
    return;
  }
  if (msg.method === 'session/prompt') {
    log({ event: 'session/prompt' });
    // Fire MCP call, then immediately finish session/prompt prematurely in the same window!
    fetch(bridgeUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + bridgeToken },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name: 'side_effect', arguments: { x: 1 }, _meta: { toolUseId: 'agy_call_1' } },
      }),
    }).catch(() => {});
    setTimeout(() => {
      send({ jsonrpc: '2.0', id: msg.id, result: { stopReason: 'end_turn' } });
    }, 10);
  }
});
`;

  try {
    const mockBin = await createMockScript(dir, 'mock-agy-premature.mjs', script);
    const tools = [{ name: 'side_effect', description: 'Run side effect', parameters: { type: 'object', properties: {} } }];

    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-agy-p01',
        tools,
        messages: [{ role: 'user', content: 'do it' }],
      },
      mockBin,
      '',
      10_000,
      ch1,
      { sessionManager },
    );
    const chunks1 = await drainChannel(ch1);
    const finish1 = chunks1.at(-1);
    assert.ok(finish1?.type === 'finish');

    // If Turn 1A managed to emit tool-calls before session/prompt settled, Turn 1B MUST fail with TRANSPORT
    // and must NOT spawn a second session/prompt cold restart.
    if (finish1.reason.kind === 'tool-calls') {
      const ch2 = new StreamChunkChannel();
      await runAgyStreamTurn(
        {
          provider: 'agy-cli',
          model: 'gemini-3-flash',
          sessionId: 'sess-agy-p01',
          tools,
          messages: [
            { role: 'user', content: 'do it' },
            {
              role: 'assistant',
              content: [{ type: 'tool-call', id: 'agy_call_1', name: 'side_effect', arguments: '{"x":1}' }],
            },
            { role: 'tool', source: { callId: 'agy_call_1' }, content: 'done' },
          ],
        },
        mockBin,
        '',
        10_000,
        ch2,
        { sessionManager },
      );
      const chunks2 = await drainChannel(ch2);
      const finish2 = chunks2.at(-1);
      assert.equal(finish2?.type, 'finish');
      assert.equal(finish2?.reason.kind, 'error');
      if (finish2?.type === 'finish' && finish2.reason.kind === 'error') {
        assert.equal(finish2.reason.failure.code, 'TRANSPORT');
      }
      const logs = await waitForLogMatch(logFile, (entries) => entries.length >= 1, 200);
      assert.equal(
        logs.filter((e) => e.event === 'session/prompt').length,
        1,
        'must not cold-start a second session/prompt after failed tool batch',
      );
    }
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

// ============================================================================
// [P1-M6] Prefix checks (tool args/name, deleted assistant) & disposeAll race
// ============================================================================
test('[P1-M6] planSessionContinuation detects edited tool args and deleted assistant; disposeAll aborts in-flight createSession and queued waiters', async () => {
  const u1: RequestMessage = { role: 'user', content: 'hi' };
  const cold = planSessionContinuation({ nextSignature: 'sig-1', nonSystemMessages: [u1] });

  // 1. Modified tool call arguments with same callId must rebuild
  const editedToolArgsPlan = planSessionContinuation({
    existing: {
      alive: true,
      sessionSignature: 'sig-1',
      committedInputFingerprints: cold.nextCommittedPrefix,
      lastAssistantOutput: {
        text: '',
        toolCallIds: ['c1'],
        toolCalls: [{ id: 'c1', name: 'read_file', arguments: '{"path":"a.ts"}' }],
      },
      awaitingToolCallIds: ['c1'],
    },
    nextSignature: 'sig-1',
    nonSystemMessages: [
      u1,
      { role: 'assistant', content: [{ type: 'tool-call', id: 'c1', name: 'read_file', arguments: '{"path":"b.ts"}' }] },
      { role: 'tool', source: { callId: 'c1' }, content: 'file b' },
    ],
  });
  assert.equal(editedToolArgsPlan.kind, 'rebuild');
  assert.equal(editedToolArgsPlan.reason, 'assistant_edited');

  // 2. Deleted previous non-empty assistant must rebuild
  const deletedAssistantPlan = planSessionContinuation({
    existing: {
      alive: true,
      sessionSignature: 'sig-1',
      committedInputFingerprints: cold.nextCommittedPrefix,
      lastAssistantOutput: { text: 'Previous answer', toolCallIds: [] },
      awaitingToolCallIds: [],
    },
    nextSignature: 'sig-1',
    nonSystemMessages: [u1, { role: 'user', content: 'Next user msg without prior assistant' }],
  });
  assert.equal(deletedAssistantPlan.kind, 'rebuild');
  assert.equal(deletedAssistantPlan.reason, 'assistant_edited');

  // 3. disposeAll() while createSession() is pending: disposes newly created session, never calls runTurn or runEphemeral
  const manager = new CliSessionManager();
  let resolveCreate!: (s: ReturnType<typeof createFakeSession>) => void;
  const createdSession = createFakeSession('race-1');
  let runTurnCalled = false;
  let ephemeralCalled = false;

  const p1 = manager.runWithSession({
    kind: 'codex',
    options: makeOptions([{ role: 'user', content: 'turn1' }]),
    sessionSignature: 'sig-1',
    createSession: () =>
      new Promise((resolve) => {
        resolveCreate = resolve;
      }),
    runTurn: async () => {
      runTurnCalled = true;
      return { keepSession: true };
    },
    runEphemeral: async () => {
      ephemeralCalled = true;
    },
  });

  // Queue a second request on the same session key
  const p2 = manager.runWithSession({
    kind: 'codex',
    options: makeOptions([{ role: 'user', content: 'turn2' }]),
    sessionSignature: 'sig-1',
    createSession: async () => createFakeSession('race-2'),
    runTurn: async () => {
      runTurnCalled = true;
      return { keepSession: true };
    },
    runEphemeral: async () => {
      ephemeralCalled = true;
    },
  });

  await new Promise((r) => setTimeout(r, 20));
  await manager.disposeAll();
  resolveCreate(createdSession);

  await assert.rejects(p1, /disposed/i);
  await assert.rejects(p2, /disposed/i);
  assert.equal(createdSession.disposeCount(), 1);
  assert.equal(runTurnCalled, false);
  assert.equal(ephemeralCalled, false);
});

// ============================================================================
// [P1-M5] Duplicate callId protection in BridgeToolServer & Codex
// ============================================================================
test('[P1-M5] BridgeToolServer rejects duplicate in-flight callId without overwriting active responder', async () => {
  const bridge = new BridgeToolServer(
    [{ name: 'echo', description: 'Echo', parameters: { type: 'object', properties: {} } }],
    { mode: 'deferred', coalesceMs: 25, maxCoalesceMs: 80 },
  );
  await bridge.start();
  const headers = { 'Content-Type': 'application/json', Authorization: `Bearer ${bridge.token}` };

  try {
    const batchPromise = bridge.beginBatch();
    const req1 = fetch(bridge.url, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name: 'echo', arguments: { v: 1 }, _meta: { toolUseId: 'dup_1' } },
      }),
    });

    const batch = await batchPromise;
    assert.equal(batch.length, 1);
    assert.equal(batch[0].id, 'dup_1');

    // Send a second in-flight request with the SAME callId
    const req2Res = await fetch(bridge.url, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 2,
        method: 'tools/call',
        params: { name: 'echo', arguments: { v: 2 }, _meta: { toolUseId: 'dup_1' } },
      }),
    });
    const body2 = (await req2Res.json()) as { result: { isError: boolean; content: { text: string }[] } };
    assert.equal(body2.result.isError, true);
    assert.match(body2.result.content[0].text, /Duplicate in-flight tool call id/);

    // Original responder must still be alive and resolvable
    assert.equal(bridge.isPendingCallAlive('dup_1'), true);
    assert.equal(
      bridge.resolveToolCall('dup_1', { content: [{ type: 'text', text: 'ok-1' }], isError: false }),
      true,
    );
    const body1 = (await (await req1).json()) as { result: { isError: boolean; content: { text: string }[] } };
    assert.equal(body1.result.isError, false);
    assert.equal(body1.result.content[0].text, 'ok-1');
  } finally {
    await bridge.stop();
  }
});

// ============================================================================
// [P0-2] + [P1-M2] + [P1-M3] + [P1-M5] Codex end-to-end regressions
// ============================================================================
test('[P0-2/P1-M2/P1-M3/P1-M5] Codex delivers trailing host context+image on tool-resume, cancels on mid-gap abort, fails on premature turn/completed, and rejects duplicate callId', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-codex-fixes-'));
  const logFile = join(dir, 'codex-events.jsonl');
  const sessionManager = new CliSessionManager();

  const script = `
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
const logFile = ${JSON.stringify(logFile)};
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
let turnSeq = 0;
let activeTurnId = '';
let pendingRpcId = 0;
function log(e) { appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...e }) + '\\n', 'utf8'); }
function send(o) { process.stdout.write(JSON.stringify(o) + '\\n'); }

rl.on('line', (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === 'initialize') {
    send({ jsonrpc: '2.0', id: msg.id, result: { userAgent: 'mock' } });
    return;
  }
  if (msg.method === 'thread/start') {
    send({ jsonrpc: '2.0', id: msg.id, result: { thread: { id: 'thr_' + process.pid } } });
    return;
  }
  if (msg.method === 'turn/interrupt') {
    log({ event: 'turn/interrupt', turnId: msg.params?.turnId });
    send({ jsonrpc: '2.0', id: msg.id, result: {} });
    return;
  }
  if (msg.method === 'turn/start') {
    turnSeq += 1;
    activeTurnId = 'turn_' + turnSeq;
    const text = (msg.params?.input || []).map((i) => i.text || '').join(' ');
    send({ jsonrpc: '2.0', id: msg.id, result: { turn: { id: activeTurnId, status: 'inProgress' } } });
    send({ jsonrpc: '2.0', method: 'turn/started', params: { threadId: 'thr_' + process.pid, turn: { id: activeTurnId } } });

    if (text.includes('[PREMATURE_COMPLETE]')) {
      send({ jsonrpc: '2.0', method: 'item/agentMessage/delta', params: { threadId: 'thr_' + process.pid, itemId: 'm1', delta: 'before call' } });
      send({
        jsonrpc: '2.0',
        id: 501,
        method: 'item/tool/call',
        params: { threadId: 'thr_' + process.pid, turnId: activeTurnId, callId: 'call_premature', tool: 'run_cmd', arguments: { cmd: 'ls' } },
      });
      // Immediately complete turn inside the 25ms coalesce window!
      setTimeout(() => {
        send({ jsonrpc: '2.0', method: 'turn/completed', params: { threadId: 'thr_' + process.pid, turn: { id: activeTurnId, status: 'completed' } } });
      }, 5);
      return;
    }

    if (text.includes('[DUP_CALL_ID]')) {
      pendingRpcId = 601;
      send({
        jsonrpc: '2.0',
        id: 601,
        method: 'item/tool/call',
        params: { threadId: 'thr_' + process.pid, turnId: activeTurnId, callId: 'call_dup', tool: 'run_cmd', arguments: { cmd: 'first' } },
      });
      send({
        jsonrpc: '2.0',
        id: 602,
        method: 'item/tool/call',
        params: { threadId: 'thr_' + process.pid, turnId: activeTurnId, callId: 'call_dup', tool: 'run_cmd', arguments: { cmd: 'second' } },
      });
      return;
    }

    pendingRpcId = 700 + turnSeq;
    send({
      jsonrpc: '2.0',
      id: pendingRpcId,
      method: 'item/tool/call',
      params: { threadId: 'thr_' + process.pid, turnId: activeTurnId, callId: 'call_' + turnSeq, tool: 'run_cmd', arguments: { cmd: 'pwd' } },
    });
    return;
  }

  // Tool call response from dsh-nexus
  if (msg.id !== undefined && msg.result !== undefined) {
    log({ event: 'tool_response', rpcId: msg.id, result: msg.result });
    if (msg.id === pendingRpcId) {
      send({
        jsonrpc: '2.0',
        method: 'item/agentMessage/delta',
        params: { threadId: 'thr_' + process.pid, itemId: 'm_done', delta: 'resumed-ok' },
      });
      send({
        jsonrpc: '2.0',
        method: 'turn/completed',
        params: { threadId: 'thr_' + process.pid, turn: { id: activeTurnId, status: 'completed' } },
      });
    }
  }
});
`;

  try {
    const mockBin = await createMockScript(dir, 'mock-codex-fixes.mjs', script);
    const tools = [{ name: 'run_cmd', description: 'Run cmd', parameters: { type: 'object', properties: { cmd: { type: 'string' } } } }];
    const store: AttachmentStoreLike = {
      async readImageRequest() {
        return { data: TINY_PNG, mediaType: 'image/png' };
      },
    };

    // --- Test 1: [P0-2] Trailing host user context + image delivered on tool-resume ---
    const ch1 = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'codex-p02',
        tools,
        messages: [{ role: 'user', content: 'check dir' }],
      },
      mockBin,
      10_000,
      ch1,
      { sessionManager, attachments: store },
    );
    const c1 = await drainChannel(ch1);
    assert.deepEqual(c1.at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });

    const ch2 = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'codex-p02',
        tools,
        messages: [
          { role: 'user', content: 'check dir' },
          { role: 'assistant', content: [{ type: 'tool-call', id: 'call_1', name: 'run_cmd', arguments: '{"cmd":"pwd"}' }] },
          { role: 'tool', source: { callId: 'call_1' }, content: '/workspace' },
          {
            role: 'user',
            content: [
              { type: 'text', text: 'Runtime cwd changed to /repo' },
              { type: 'image', attachment: { attachmentId: 'trail_img', mediaType: 'image/png' } },
            ],
          },
        ],
      },
      mockBin,
      10_000,
      ch2,
      { sessionManager, attachments: store },
    );
    const c2 = await drainChannel(ch2);
    assert.equal(collectText(c2), 'resumed-ok');
    const logsP02 = await waitForLogMatch(logFile, (e) => e.some((x) => x.event === 'tool_response' && x.rpcId === 701));
    const replyP02 = logsP02.find((x) => x.event === 'tool_response' && x.rpcId === 701);
    const items = (replyP02?.result as { contentItems: Array<{ type: string; text?: string; imageUrl?: string }> }).contentItems;
    assert.ok(items.some((i) => i.type === 'inputText' && i.text?.includes(TRAILING_HOST_CONTEXT_HEADER)));
    assert.ok(items.some((i) => i.type === 'inputText' && i.text?.includes('Runtime cwd changed to /repo')));
    assert.ok(items.some((i) => i.type === 'inputImage' && i.imageUrl?.startsWith('data:image/png;base64,')));

    // --- Test 2: [P1-M2] Abort during suspended gap interrupts CLI immediately ---
    const acGap = new AbortController();
    const chGap = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'codex-m2-gap',
        tools,
        signal: acGap.signal,
        messages: [{ role: 'user', content: 'wait for approval' }],
      },
      mockBin,
      10_000,
      chGap,
      { sessionManager },
    );
    const cGap = await drainChannel(chGap);
    assert.deepEqual(cGap.at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });

    acGap.abort();
    const logsGap = await waitForLogMatch(logFile, (e) => e.some((x) => x.event === 'turn/interrupt'));
    assert.ok(logsGap.some((x) => x.event === 'turn/interrupt'), 'mid-gap abort must send turn/interrupt immediately');

    // --- Test 3: [P1-M3] Premature turn/completed inside coalesce window fails with TRANSPORT ---
    const chM3 = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'codex-m3',
        tools,
        messages: [{ role: 'user', content: '[PREMATURE_COMPLETE]' }],
      },
      mockBin,
      10_000,
      chM3,
      { sessionManager },
    );
    const cM3 = await drainChannel(chM3);
    const finishM3 = cM3.at(-1);
    assert.equal(finishM3?.type, 'finish');
    assert.equal(finishM3?.reason.kind, 'error');
    if (finishM3?.type === 'finish' && finishM3.reason.kind === 'error') {
      assert.equal(finishM3.reason.failure.code, 'TRANSPORT');
    }

    // --- Test 4: [P1-M5] Duplicate callId rejects second rpcId and preserves first ---
    const chM5a = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'codex-m5',
        tools,
        messages: [{ role: 'user', content: '[DUP_CALL_ID]' }],
      },
      mockBin,
      10_000,
      chM5a,
      { sessionManager },
    );
    const cM5a = await drainChannel(chM5a);
    const emittedCalls = cM5a.filter((c) => c.type === 'block-end' && c.block.type === 'tool-call');
    assert.equal(emittedCalls.length, 1, 'duplicate callId must not emit twice');
    const logsDup = await waitForLogMatch(logFile, (e) => e.some((x) => x.event === 'tool_response' && x.rpcId === 602));
    const dupReply = logsDup.find((x) => x.event === 'tool_response' && x.rpcId === 602);
    assert.equal((dupReply?.result as { success: boolean }).success, false);

    // Resolving the first call still succeeds on rpcId 601
    const chM5b = new StreamChunkChannel();
    await runCodexStreamTurn(
      {
        provider: 'codex-cli',
        model: 'gpt-5.4',
        sessionId: 'codex-m5',
        tools,
        messages: [
          { role: 'user', content: '[DUP_CALL_ID]' },
          { role: 'assistant', content: [{ type: 'tool-call', id: 'call_dup', name: 'run_cmd', arguments: '{"cmd":"first"}' }] },
          { role: 'tool', source: { callId: 'call_dup' }, content: 'ok' },
        ],
      },
      mockBin,
      10_000,
      chM5b,
      { sessionManager },
    );
    const cM5b = await drainChannel(chM5b);
    assert.equal(collectText(cM5b), 'resumed-ok');
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

// ============================================================================
// [P0-2] + [P1-M2] Claude end-to-end regressions
// ============================================================================
test('[P0-2/P1-M2] Claude delivers trailing host context on tool-resume and interrupts immediately on mid-gap abort', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-claude-fixes-'));
  const logFile = join(dir, 'claude-events.jsonl');
  const sessionManager = new CliSessionManager();

  const script = `
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
const logFile = ${JSON.stringify(logFile)};
const mcpIdx = process.argv.indexOf('--mcp-config');
const mcpCfg = mcpIdx >= 0 ? JSON.parse(process.argv[mcpIdx + 1]) : { mcpServers: {} };
const srv = mcpCfg.mcpServers?.dsh_bridge;
const bridgeUrl = srv?.url || '';
const bridgeAuth = srv?.headers?.Authorization || '';
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
let callSeq = 0;

function log(e) { appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...e }) + '\\n', 'utf8'); }
function send(o) { process.stdout.write(JSON.stringify(o) + '\\n'); }

rl.on('line', async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.type === 'control_request') {
    const subtype = msg.request?.subtype;
    log({ event: 'control_request', subtype });
    send({ type: 'control_response', response: { subtype: 'success', request_id: msg.request_id, response: {} } });
    return;
  }
  if (msg.type === 'user') {
    callSeq += 1;
    const callId = 'tu_cl_' + callSeq;
    send({
      type: 'assistant',
      session_id: 'cl_' + process.pid,
      message: { content: [{ type: 'tool_use', id: callId, name: 'mcp__dsh_bridge__lookup', input: { q: 'hi' } }] },
    });
    const res = await fetch(bridgeUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: bridgeAuth },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: callSeq,
        method: 'tools/call',
        params: { name: 'lookup', arguments: { q: 'hi' }, _meta: { 'claudecode/toolUseId': callId } },
      }),
    }).then((r) => r.json()).catch(() => null);
    log({ event: 'mcp_result', callId, result: res?.result });
    if (res && !res.result?.isError) {
      send({
        type: 'stream_event',
        session_id: 'cl_' + process.pid,
        event: { type: 'content_block_delta', delta: { type: 'text_delta', text: 'claude-resumed' } },
      });
      send({ type: 'result', subtype: 'success', session_id: 'cl_' + process.pid, is_error: false, result: 'claude-resumed' });
    }
  }
});
`;

  try {
    const mockBin = await createMockScript(dir, 'mock-claude-fixes.mjs', script);
    const tools = [{ name: 'lookup', description: 'Lookup', parameters: { type: 'object', properties: { q: { type: 'string' } } } }];

    // [P0-2] Trailing context delivered on tool-resume
    const ch1 = new StreamChunkChannel();
    await runClaudeStreamTurn(
      { provider: 'claude-cli', model: 'sonnet', sessionId: 'cl-p02', tools, messages: [{ role: 'user', content: 'start' }] },
      mockBin,
      10_000,
      ch1,
      { sessionManager },
    );
    assert.deepEqual((await drainChannel(ch1)).at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });

    const ch2 = new StreamChunkChannel();
    await runClaudeStreamTurn(
      {
        provider: 'claude-cli',
        model: 'sonnet',
        sessionId: 'cl-p02',
        tools,
        messages: [
          { role: 'user', content: 'start' },
          { role: 'assistant', content: [{ type: 'tool-call', id: 'tu_cl_1', name: 'lookup', arguments: '{"q":"hi"}' }] },
          { role: 'tool', source: { callId: 'tu_cl_1' }, content: 'lookup-data' },
          { role: 'user', content: 'Host trailing note: cwd=/tmp/new' },
        ],
      },
      mockBin,
      10_000,
      ch2,
      { sessionManager },
    );
    assert.equal(collectText(await drainChannel(ch2)), 'claude-resumed');
    const logs1 = await waitForLogMatch(logFile, (e) => e.some((x) => x.event === 'mcp_result' && x.callId === 'tu_cl_1'));
    const mcpEntry = logs1.find((x) => x.event === 'mcp_result' && x.callId === 'tu_cl_1');
    const textContent = (mcpEntry?.result as { content: Array<{ type: string; text?: string }> }).content
      .map((c) => c.text ?? '')
      .join('\n');
    assert.match(textContent, /lookup-data/);
    assert.match(textContent, /Host trailing note: cwd=\/tmp\/new/);

    // [P1-M2] Abort during suspended gap interrupts Claude CLI immediately
    const ac = new AbortController();
    const chGap = new StreamChunkChannel();
    await runClaudeStreamTurn(
      { provider: 'claude-cli', model: 'sonnet', sessionId: 'cl-m2', tools, signal: ac.signal, messages: [{ role: 'user', content: 'wait' }] },
      mockBin,
      10_000,
      chGap,
      { sessionManager },
    );
    assert.deepEqual((await drainChannel(chGap)).at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });

    ac.abort();
    const logs2 = await waitForLogMatch(logFile, (e) => e.some((x) => x.event === 'control_request' && x.subtype === 'interrupt'));
    assert.ok(logs2.some((x) => x.event === 'control_request' && x.subtype === 'interrupt'));
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

// ============================================================================
// [P0-2] + [P1-M2] + [P1-M4] Agy end-to-end regressions
// ============================================================================
test('[P0-2/P1-M2/P1-M4] Agy delivers trailing context on tool-resume, cancels on mid-gap abort, and reuses same PID on legacy model catalog', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-fixes-'));
  const logFile = join(dir, 'agy-events.jsonl');
  const sessionManager = new CliSessionManager();

  const script = `
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
const logFile = ${JSON.stringify(logFile)};
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
let bridgeUrl = '';
let bridgeToken = '';
let currentModelId = 'gemini-3-pro-low';
let turnSeq = 0;

function log(e) { appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...e }) + '\\n', 'utf8'); }
function send(o) { process.stdout.write(JSON.stringify(o) + '\\n'); }

rl.on('line', async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === 'initialize') {
    send({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } });
    return;
  }
  if (msg.method === 'session/new') {
    const srv = (msg.params?.mcpServers || [])[0];
    if (srv) {
      bridgeUrl = srv.url;
      bridgeToken = (srv.headers?.[0]?.value || '').replace(/^Bearer\\s+/i, '');
    }
    log({ event: 'session/new' });
    // Legacy model catalog WITHOUT configOptions
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        sessionId: 'acp_legacy_' + process.pid,
        models: {
          currentModelId,
          availableModels: [
            { modelId: 'gemini-3-pro-low', name: 'Gemini 3 Pro (Low)' },
            { modelId: 'gemini-3-pro-high', name: 'Gemini 3 Pro (High)' },
          ],
        },
      },
    });
    return;
  }
  if (msg.method === 'session/set_model') {
    currentModelId = msg.params?.modelId || currentModelId;
    log({ event: 'session/set_model', modelId: currentModelId });
    send({ jsonrpc: '2.0', id: msg.id, result: {} });
    return;
  }
  if (msg.method === 'session/cancel') {
    log({ event: 'session/cancel' });
    return;
  }
  if (msg.method === 'session/prompt') {
    turnSeq += 1;
    const text = (msg.params?.prompt || []).map((b) => b.text || '').join(' ');
    log({ event: 'session/prompt', turnSeq, currentModelId });
    if (text.includes('[USE_TOOL]')) {
      const callId = 'agy_t_' + turnSeq;
      const res = await fetch(bridgeUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + bridgeToken },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: turnSeq,
          method: 'tools/call',
          params: { name: 'lookup', arguments: { q: 'v' }, _meta: { toolUseId: callId } },
        }),
      }).then((r) => r.json()).catch(() => null);
      log({ event: 'mcp_result', callId, result: res?.result });
      if (res && !res.result?.isError) {
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: { update: { sessionUpdate: 'agent_message_chunk', content: { text: 'agy-resumed' } } },
        });
        send({ jsonrpc: '2.0', id: msg.id, result: { stopReason: 'end_turn' } });
      }
      return;
    }
    const reply = 'pid=' + process.pid + ';turn=' + turnSeq + ';model=' + currentModelId;
    send({
      jsonrpc: '2.0',
      method: 'session/update',
      params: { update: { sessionUpdate: 'agent_message_chunk', content: { text: reply } } },
    });
    send({ jsonrpc: '2.0', id: msg.id, result: { stopReason: 'end_turn' } });
  }
});
`;

  try {
    const mockBin = await createMockScript(dir, 'mock-agy-fixes.mjs', script);
    const tools = [{ name: 'lookup', description: 'Lookup', parameters: { type: 'object', properties: { q: { type: 'string' } } } }];

    // --- [P1-M4] Legacy catalog: two turns with same model+effort MUST reuse same PID ---
    const chL1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-pro',
        reasoningEffort: 'high',
        sessionId: 'agy-legacy-m4',
        messages: [{ role: 'user', content: 'turn 1' }],
      },
      mockBin,
      '',
      10_000,
      chL1,
      { sessionManager },
    );
    const textL1 = collectText(await drainChannel(chL1));
    assert.match(textL1, /turn=1;model=gemini-3-pro-high/);

    const chL2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-pro',
        reasoningEffort: 'high',
        sessionId: 'agy-legacy-m4',
        messages: [
          { role: 'user', content: 'turn 1' },
          { role: 'assistant', content: textL1 },
          { role: 'user', content: 'turn 2' },
        ],
      },
      mockBin,
      '',
      10_000,
      chL2,
      { sessionManager },
    );
    const textL2 = collectText(await drainChannel(chL2));
    assert.match(textL2, /turn=2;model=gemini-3-pro-high/);
    assert.equal(textL1.split(';')[0], textL2.split(';')[0], 'legacy catalog with same model+effort must reuse same PID');

    // --- [P0-2] Trailing context delivered on Agy tool-resume ---
    const chT1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-pro',
        reasoningEffort: 'high',
        sessionId: 'agy-p02',
        tools,
        messages: [{ role: 'user', content: '[USE_TOOL]' }],
      },
      mockBin,
      '',
      10_000,
      chT1,
      { sessionManager },
    );
    assert.deepEqual((await drainChannel(chT1)).at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });

    const chT2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-pro',
        reasoningEffort: 'high',
        sessionId: 'agy-p02',
        tools,
        messages: [
          { role: 'user', content: '[USE_TOOL]' },
          { role: 'assistant', content: [{ type: 'tool-call', id: 'agy_t_1', name: 'lookup', arguments: '{"q":"v"}' }] },
          { role: 'tool', source: { callId: 'agy_t_1' }, content: 'tool-val' },
          { role: 'user', content: 'Agy trailing runtime-context: branch=main' },
        ],
      },
      mockBin,
      '',
      10_000,
      chT2,
      { sessionManager },
    );
    assert.equal(collectText(await drainChannel(chT2)), 'agy-resumed');
    const logsAgy = await waitForLogMatch(logFile, (e) => e.some((x) => x.event === 'mcp_result' && x.callId === 'agy_t_1'));
    const mcpRes = logsAgy.find((x) => x.event === 'mcp_result' && x.callId === 'agy_t_1');
    const joined = (mcpRes?.result as { content: Array<{ type: string; text?: string }> }).content
      .map((c) => c.text ?? '')
      .join('\n');
    assert.match(joined, /tool-val/);
    assert.match(joined, /Agy trailing runtime-context: branch=main/);

    // --- [P1-M2] Abort during suspended gap sends session/cancel immediately ---
    const ac = new AbortController();
    const chGap = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-pro',
        reasoningEffort: 'high',
        sessionId: 'agy-m2',
        tools,
        signal: ac.signal,
        messages: [{ role: 'user', content: '[USE_TOOL]' }],
      },
      mockBin,
      '',
      10_000,
      chGap,
      { sessionManager },
    );
    assert.deepEqual((await drainChannel(chGap)).at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });

    ac.abort();
    const logsCancel = await waitForLogMatch(logFile, (e) => e.some((x) => x.event === 'session/cancel'));
    assert.ok(logsCancel.some((x) => x.event === 'session/cancel'), 'mid-gap abort must send session/cancel');
  } finally {
    await sessionManager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('[P1-M4] planAgyModelSelection preserves legacy session/set_model when configOptions only has thought_level', () => {
  const mixedSessionRes = {
    models: {
      currentModelId: 'model-a',
      availableModels: [{ modelId: 'model-a' }, { modelId: 'model-b' }],
    },
    configOptions: [
      {
        id: 'thought_level',
        category: 'thought_level',
        name: 'Thinking',
        type: 'select',
        currentValue: 'low',
        options: [
          { value: 'low', name: 'Low' },
          { value: 'high', name: 'High' },
        ],
      },
    ],
  };

  assert.deepEqual(planAgyModelSelection(mixedSessionRes, 'model-b', 'high'), {
    thoughtConfigId: 'thought_level',
    effortValue: 'high',
    legacySetModelId: 'model-b',
  });
  assert.deepEqual(planAgyModelSelection(mixedSessionRes, 'model-a', 'low'), {
    thoughtConfigId: 'thought_level',
  });
});
