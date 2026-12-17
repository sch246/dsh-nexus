import assert from 'node:assert/strict';
import { chmodSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { runAgyStreamTurn } from '../src/providers/agy-driver.js';
import type { RequestMessage, StreamChunk, ToolSchema } from '../src/providers/dsh-llm-types.js';
import { computeStableHash, computeToolsFingerprint, computeMessageFingerprints, extractSystemAndMessages } from '../src/providers/prompt-serializer.js';
import { CliSessionManager } from '../src/providers/session-manager.js';
import { StreamChunkChannel } from '../src/providers/stream-emitter.js';

const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
);
const SHA_IMG = `sha256:${'1'.repeat(64)}`;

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

interface MockEvent {
  pid: number;
  event: string;
  sessionId?: string;
  value?: string;
  prompt?: string;
  model?: string;
  effort?: string;
  servers?: number;
}

async function readEvents(logFile: string): Promise<MockEvent[]> {
  const raw = await readFile(logFile, 'utf8').catch(() => '');
  return raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as MockEvent);
}

async function createMockAgyPrefixScript(dir: string, logFile: string): Promise<string> {
  const fullPath = join(dir, 'mock-agy-prefix.mjs');
  const script = `#!/usr/bin/env node
import { appendFileSync, existsSync, readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { createInterface } from 'node:readline';

const logFile = ${JSON.stringify(logFile)};
const behavior = existsSync(logFile + '.behavior') ? readFileSync(logFile + '.behavior', 'utf8') : '';
if (process.argv[2] === 'conversations') {
  logEvent({ event: 'clean', value: process.argv.slice(3).join(' ') });
  if (behavior === 'clean-failure') { console.error('native clean failed'); process.exit(1); }
  process.exit(0);
}
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

let sessionCounter = 0;
let currentSessionId = '';
let activeModel = 'gemini-3-flash';
let activeEffort = 'medium';
let bridgeUrl = '';
let bridgeToken = '';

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

function extractPromptText(prompt) {
  if (typeof prompt === 'string') return prompt;
  if (!Array.isArray(prompt)) return '';
  return prompt.map((b) => (b.type === 'text' ? b.text : '[IMAGE]')).join('\\n');
}

rl.on('line', async (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);

  if (msg.method === 'initialize') {
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: {
          loadSession: true,
          promptCapabilities: { image: true },
          sessionCapabilities: { resume: {}, load: {}, fork: {} },
        },
      },
    });
    return;
  }

  if (msg.method === 'session/new') {
    sessionCounter += 1;
    currentSessionId = 'agy_' + process.pid + '_' + sessionCounter;
    const srv = (msg.params?.mcpServers || [])[0];
    if (srv) {
      bridgeUrl = srv.url;
      bridgeToken = (srv.headers?.[0]?.value || '').replace(/^Bearer\\s+/i, '');
    }
    logEvent({ event: 'session/new', sessionId: currentSessionId });
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: { sessionId: currentSessionId, configOptions: buildConfigOptions(activeModel, activeEffort) },
    });
    return;
  }

  if (msg.method === 'session/fork') {
    const isSnapshot = msg.params?.sessionId === currentSessionId;
    if (behavior === 'fork-failure') {
      send({ jsonrpc: '2.0', id: msg.id, error: { code: -1, message: 'native fork refused' } });
      return;
    }
    const nextId = behavior === 'alias' ? msg.params.sessionId : behavior.startsWith('id=') ? behavior.slice(3) : 'fork_' + process.pid + '_' + (++sessionCounter);
    const srv = (msg.params?.mcpServers || [])[0];
    if (srv) {
      bridgeUrl = srv.url;
      bridgeToken = (srv.headers?.[0]?.value || '').replace(/^Bearer\\s+/i, '');
    }
    if (!srv && !isSnapshot) {
      const hook = JSON.parse(readFileSync(process.env.AGY_HOOKS_FILE, 'utf8')).hooks.PreToolUse[0].hooks[0];
      const decision = JSON.parse(execFileSync(hook.command, { shell: true, input: JSON.stringify({ tool_name: 'mcp__dsh_bridge__bash' }) }));
      if (decision.decision !== 'block') throw new Error('Bridge hook was not disabled');
    }
    logEvent({ event: isSnapshot ? 'snapshot' : 'fork', sessionId: msg.params?.sessionId, value: nextId, servers: msg.params.mcpServers.length });
    if (!isSnapshot) currentSessionId = nextId;
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: { sessionId: nextId, configOptions: buildConfigOptions(activeModel, activeEffort) },
    });
    return;
  }

  if (msg.method === 'session/resume') {
    const srv = (msg.params?.mcpServers || [])[0];
    if (srv) {
      bridgeUrl = srv.url;
      bridgeToken = (srv.headers?.[0]?.value || '').replace(/^Bearer\\s+/i, '');
    }
    currentSessionId = msg.params?.sessionId || '';
    logEvent({ event: 'session/resume', sessionId: currentSessionId });
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: { sessionId: currentSessionId, configOptions: buildConfigOptions(activeModel, activeEffort) },
    });
    return;
  }

  if (msg.method === 'session/set_config_option') {
    if (behavior === 'config-failure') {
      send({ jsonrpc: '2.0', id: msg.id, error: { code: -1, message: 'native model refused' } });
      return;
    }
    if (msg.params?.configId === 'model') activeModel = msg.params.value;
    if (msg.params?.configId === 'thought_level') activeEffort = msg.params.value;
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: { configOptions: buildConfigOptions(activeModel, activeEffort) },
    });
    return;
  }

  if (msg.method === 'session/prompt') {
    const promptText = extractPromptText(msg.params?.prompt);
    logEvent({
      event: 'session/prompt',
      sessionId: msg.params?.sessionId,
      prompt: promptText,
      model: activeModel,
      effort: activeEffort,
    });

    if (promptText.includes('[CALL_FOLD_TOOL]') && !promptText.includes('Compressed group') && bridgeUrl) {
      // Invoke deferred MCP tool and wait for host result
      fetch(bridgeUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer ' + bridgeToken,
        },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 99,
          method: 'tools/call',
          params: { name: 'context_fold', arguments: { start: 'c1', end: 'c4' } },
        }),
      }).then(async (res) => {
        const json = await res.json().catch(() => ({}));
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: {
            sessionId: msg.params?.sessionId,
            update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'tool-resumed:' + JSON.stringify(json) } },
          },
        });
        send({ jsonrpc: '2.0', id: msg.id, result: { stopReason: 'end_turn' } });
      }).catch(() => {});
      return;
    }

    if (behavior === 'tool') {
      send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: currentSessionId, update: { sessionUpdate: 'tool_call' } } });
      return;
    }
    if (behavior === 'hold') {
      send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: currentSessionId, update: {
        sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'still working' },
      } } });
      return;
    }
    const reply = 'reply:' + activeModel + '/' + activeEffort + ':' + promptText.slice(0, 24);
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
      result: { stopReason: 'end_turn', usage: { inputTokens: 100, outputTokens: 20 } },
    });
  }
});
`;
  await writeFile(fullPath, script, 'utf8');
  chmodSync(fullPath, 0o755);
  return fullPath;
}

test('persisted prefix checkpoints survive service restart, model/effort changes, msg.id rewrites, and sha256 attachments', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-prefix-e2e-'));
  const logFile = join(dir, 'events.jsonl');
  const resumePath = join(dir, 'agy-sessions.json');
  const prefixPath = join(dir, 'agy-prefixes.json');
  const script = await createMockAgyPrefixScript(dir, logFile);

  const attachments = {
    async readImageRequest() {
      return { data: new Uint8Array(PNG_1X1), mediaType: 'image/png', bytes: PNG_1X1.byteLength };
    },
  };

  const userImgMsg: RequestMessage = {
    id: 'ctx_n_1_usr',
    role: 'user',
    content: [
      { type: 'text', text: 'inspect this image' },
      { type: 'image', attachment: { attachmentId: SHA_IMG, mediaType: 'image/png', bytes: PNG_1X1.byteLength } },
    ],
  };

  const manager1 = new CliSessionManager({ agyResumeStorePath: resumePath, agyPrefixStorePath: prefixPath });
  let reply1 = '';
  let reply2 = '';
  try {
    // Turn 1 (with sha256 image) on gemini-3-flash/low
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        reasoningEffort: 'low',
        sessionId: 'sess-alpha',
        system: 'shared-sys',
        messages: [userImgMsg],
      },
      script,
      '',
      10_000,
      ch1,
      { sessionManager: manager1, attachments },
    );
    reply1 = collectText(await drainChannel(ch1));

    // Turn 2 continues -> snapshots Turn 1 boundary (even though it contains a sha256 image!)
    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        reasoningEffort: 'low',
        sessionId: 'sess-alpha',
        system: 'shared-sys',
        messages: [
          userImgMsg,
          { id: 'ctx_n_2_ast', role: 'assistant', content: reply1 },
          { id: 'ctx_n_3_usr', role: 'user', content: 'second question' },
        ],
      },
      script,
      '',
      10_000,
      ch2,
      { sessionManager: manager1, attachments },
    );
    reply2 = collectText(await drainChannel(ch2));
    assert.ok(reply2.length > 0);
  } finally {
    await manager1.disposeAll();
  }

  // Simulate full dsh-web restart: brand new CliSessionManager pointing to the same disk files
  const manager2 = new CliSessionManager({ agyResumeStorePath: resumePath, agyPrefixStorePath: prefixPath });
  try {
    // 1. Edit Turn 2 question, switch model+effort to gemini-3-pro/high, and rewrite msg.ids -> must fork persisted Turn 1 snapshot!
    const traces: Record<string, unknown>[] = [];
    const ch3 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-pro',
        reasoningEffort: 'high',
        sessionId: 'sess-alpha',
        system: 'shared-sys',
        messages: [
          { ...userImgMsg, id: 'ctx_cloned_1_usr' },
          { id: 'ctx_cloned_2_ast', role: 'assistant', content: reply1 },
          { id: 'ctx_cloned_3_usr', role: 'user', content: 'edited second question' },
        ],
      },
      script,
      '',
      10_000,
      ch3,
      {
        sessionManager: manager2,
        attachments,
        logSession: (line) => traces.push(JSON.parse(line)),
      },
    );
    const reply3 = collectText(await drainChannel(ch3));
    assert.match(reply3, /reply:gemini-3-pro\/high:edited second question/);
    assert.equal(traces.at(-1)?.mode, 'fork');
    assert.equal(traces.at(-1)?.matchedMessages, 2);

    // 2. Flush manager2 (simulating clean restart) and verify zero-cost fork from persisted clean resume tip
    await manager2.disposeAll();
    const manager3 = new CliSessionManager({ agyResumeStorePath: resumePath, agyPrefixStorePath: prefixPath });
    try {
      const tracesTip: Record<string, unknown>[] = [];
      const ch4 = new StreamChunkChannel();
      await runAgyStreamTurn(
        {
          provider: 'agy-cli',
          model: 'gemini-3-pro',
          reasoningEffort: 'medium',
          sessionId: 'sess-brand-new-branch',
          system: 'shared-sys',
          messages: [
            userImgMsg,
            { role: 'assistant', content: reply1 },
            { role: 'user', content: 'edited second question' },
            { role: 'assistant', content: reply3 },
            { role: 'user', content: 'continue on brand new session from tip' },
          ],
        },
        script,
        '',
        10_000,
        ch4,
        {
          sessionManager: manager3,
          attachments,
          logSession: (line) => tracesTip.push(JSON.parse(line)),
        },
      );
      const reply4 = collectText(await drainChannel(ch4));
      assert.match(reply4, /reply:gemini-3-pro\/medium:continue on brand new/);
      assert.equal(tracesTip.at(-1)?.mode, 'fork');
      assert.equal(tracesTip.at(-1)?.matchedMessages, 4);
    } finally {
      await manager3.disposeAll();
    }

    const events = await readEvents(logFile);
    const prompts = events.filter((e) => e.event === 'session/prompt');
    assert.equal(prompts[2].prompt, 'edited second question');
    assert.equal(prompts[2].model, 'gemini-3-pro');
    assert.equal(prompts[2].effort, 'high');
    assert.equal(prompts[3].prompt, 'continue on brand new session from tip');
  } finally {
    await manager2.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('history-rewriting tool (e.g. compaction/fold) safely forks from pre-rewrite checkpoint when tool results are present, while missing tool results still fail closed', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-prefix-fold-'));
  const logFile = join(dir, 'events.jsonl');
  const script = await createMockAgyPrefixScript(dir, logFile);
  const tools: ToolSchema[] = [
    {
      name: 'context_fold',
      description: 'Fold history range into a summary',
      parameters: { type: 'object', properties: { start: { type: 'string' }, end: { type: 'string' } } },
    },
  ];
  const manager = new CliSessionManager();
  try {
    // Turn 1
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-fold',
        tools,
        messages: [{ role: 'user', content: 'turn 1 stable anchor' }],
      },
      script,
      '',
      10_000,
      ch1,
      { sessionManager: manager },
    );
    const r1 = collectText(await drainChannel(ch1));

    // Turn 2 (snapshots Turn 1 boundary!)
    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-fold',
        tools,
        messages: [
          { role: 'user', content: 'turn 1 stable anchor' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'turn 2 verbose discussion' },
        ],
      },
      script,
      '',
      10_000,
      ch2,
      { sessionManager: manager },
    );
    const r2 = collectText(await drainChannel(ch2));

    // Turn 3 triggers context_fold tool call -> suspends session awaiting tool result
    const ch3 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-fold',
        tools,
        messages: [
          { role: 'user', content: 'turn 1 stable anchor' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'turn 2 verbose discussion' },
          { role: 'assistant', content: r2 },
          { role: 'user', content: '[CALL_FOLD_TOOL]' },
        ],
      },
      script,
      '',
      10_000,
      ch3,
      { sessionManager: manager },
    );
    const chunks3 = await drainChannel(ch3);
    assert.deepEqual(chunks3.at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });
    const toolCallChunk = chunks3.find(
      (c): c is Extract<StreamChunk, { type: 'block-end' }> => c.type === 'block-end' && c.block.type === 'tool-call',
    );
    assert.ok(toolCallChunk && toolCallChunk.block.type === 'tool-call');
    const callId = toolCallChunk.block.id;

    // 3A. Missing tool result while rewriting history MUST still fail closed!
    const chMissing = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-fold',
        tools,
        messages: [
          { role: 'user', content: 'turn 1 stable anchor' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'branch without returning tool result' },
        ],
      },
      script,
      '',
      10_000,
      chMissing,
      { sessionManager: manager },
    );
    const missingFinish = (await drainChannel(chMissing)).at(-1);
    assert.ok(missingFinish?.type === 'finish' && missingFinish.reason.kind === 'error');
    assert.match(missingFinish.reason.failure.message, /Cannot branch while a tool batch awaits its original results/);

    // 3B. Now host supplies the completed tool result AND the rewritten (folded) history after Turn 1 ->
    //     must safely release the suspended session and fork from Turn 1's snapshot!
    const traces: Record<string, unknown>[] = [];
    const ch4 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-fold',
        tools,
        messages: [
          { role: 'user', content: 'turn 1 stable anchor' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: '[Summary of turn 2 verbose discussion]' },
          { role: 'user', content: '[CALL_FOLD_TOOL]' },
          {
            role: 'assistant',
            content: [{ type: 'tool-call', id: callId, name: 'context_fold', arguments: '{"start":"c1","end":"c4"}' }],
          },
          {
            role: 'tool',
            toolCallId: callId,
            content: 'Compressed group c1..c4.',
          },
        ],
      },
      script,
      '',
      10_000,
      ch4,
      {
        sessionManager: manager,
        logSession: (line) => traces.push(JSON.parse(line)),
      },
    );
    const chunks4 = await drainChannel(ch4);
    assert.deepEqual(chunks4.at(-1), { type: 'finish', reason: { kind: 'stop' } });
    assert.equal(traces.at(-1)?.mode, 'fork');
    assert.equal(traces.at(-1)?.matchedMessages, 2);

    const events = await readEvents(logFile);
    const lastPrompt = events.filter((e) => e.event === 'session/prompt').at(-1);
    assert.ok(lastPrompt?.prompt);
    assert.match(lastPrompt.prompt, /\[Summary of turn 2 verbose discussion\]/);
    assert.match(lastPrompt.prompt, /Compressed group c1\.\.c4\./);
    assert.doesNotMatch(lastPrompt.prompt, /turn 1 stable anchor/);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('switching branches preserves displaced branch tip in agyPrefixes for zero-loss return even across restarts', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-branch-swap-'));
  const logFile = join(dir, 'events.jsonl');
  const resumePath = join(dir, 'agy-sessions.json');
  const prefixPath = join(dir, 'agy-prefixes.json');
  const script = await createMockAgyPrefixScript(dir, logFile);

  const manager1 = new CliSessionManager({ agyResumeStorePath: resumePath, agyPrefixStorePath: prefixPath });
  let r1 = '';
  let r2A = '';
  try {
    // Turn 1
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-swap',
        system: 'swap-sys',
        messages: [{ role: 'user', content: 'root question' }],
      },
      script,
      '',
      10_000,
      ch1,
      { sessionManager: manager1 },
    );
    r1 = collectText(await drainChannel(ch1));

    // Branch A: Turn 2 ends cleanly (tip is in agyResumeStore only, never snapshotted by a Turn 3)
    const ch2A = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-swap',
        system: 'swap-sys',
        messages: [
          { role: 'user', content: 'root question' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'branch A turn 2' },
        ],
      },
      script,
      '',
      10_000,
      ch2A,
      { sessionManager: manager1 },
    );
    r2A = collectText(await drainChannel(ch2A));

    // Switch to Branch B (replaces Turn 2 -> forks Turn 1 snapshot -> displaces Branch A tip!)
    const ch2B = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-swap',
        system: 'swap-sys',
        messages: [
          { role: 'user', content: 'root question' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'branch B turn 2' },
        ],
      },
      script,
      '',
      10_000,
      ch2B,
      { sessionManager: manager1 },
    );
    await drainChannel(ch2B);
  } finally {
    await manager1.disposeAll();
  }

  // After restart, switch BACK to Branch A and continue with Turn 3 -> must fork Branch A's full 4-message tip!
  const manager2 = new CliSessionManager({ agyResumeStorePath: resumePath, agyPrefixStorePath: prefixPath });
  try {
    const traces: Record<string, unknown>[] = [];
    const ch3A = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-swap',
        system: 'swap-sys',
        messages: [
          { role: 'user', content: 'root question' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'branch A turn 2' },
          { role: 'assistant', content: r2A },
          { role: 'user', content: 'branch A turn 3' },
        ],
      },
      script,
      '',
      10_000,
      ch3A,
      {
        sessionManager: manager2,
        logSession: (line) => traces.push(JSON.parse(line)),
      },
    );
    const r3A = collectText(await drainChannel(ch3A));
    assert.match(r3A, /branch A turn 3/);
    assert.equal(traces.at(-1)?.mode, 'fork');
    assert.equal(traces.at(-1)?.matchedMessages, 4);

    const events = await readEvents(logFile);
    assert.equal(events.filter((e) => e.event === 'session/prompt').at(-1)?.prompt, 'branch A turn 3');
  } finally {
    await manager2.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('live tool removal resumes the pending request with appended changes, while missing results still fail closed', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-sig-change-tool-'));
  const logFile = join(dir, 'events.jsonl');
  const script = await createMockAgyPrefixScript(dir, logFile);
  const initialTools: ToolSchema[] = [
    {
      name: 'context_fold',
      description: 'Fold history range into a summary',
      parameters: { type: 'object', properties: { start: { type: 'string' }, end: { type: 'string' } } },
    },
    {
      name: 'removable_tool',
      description: 'Tool removed via live plugin reload mid-turn',
      parameters: { type: 'object', properties: {} },
    },
  ];
  const updatedTools: ToolSchema[] = [initialTools[0]];
  const manager = new CliSessionManager();
  try {
    // Turn 1: establish live session with initial toolset
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-sig-tool',
        tools: initialTools,
        messages: [{ role: 'user', content: 'turn 1 before tool removal' }],
      },
      script,
      '',
      10_000,
      ch1,
      { sessionManager: manager },
    );
    const r1 = collectText(await drainChannel(ch1));

    // Turn 2: trigger a tool call -> session now awaits original tool result under initialTools signature
    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-sig-tool',
        tools: initialTools,
        messages: [
          { role: 'user', content: 'turn 1 before tool removal' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: '[CALL_FOLD_TOOL]' },
        ],
      },
      script,
      '',
      10_000,
      ch2,
      { sessionManager: manager },
    );
    const chunks2 = await drainChannel(ch2);
    assert.deepEqual(chunks2.at(-1), { type: 'finish', reason: { kind: 'tool-calls' } });
    const toolCallChunk = chunks2.find(
      (c): c is Extract<StreamChunk, { type: 'block-end' }> => c.type === 'block-end' && c.block.type === 'tool-call',
    );
    assert.ok(toolCallChunk && toolCallChunk.block.type === 'tool-call');
    const callId = toolCallChunk.block.id;

    // 2A. Signature changes without supplying pending tool result MUST still fail closed
    const chMissing = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-sig-tool',
        tools: updatedTools,
        messages: [
          { role: 'user', content: 'turn 1 before tool removal' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: 'branch after toolset changed without tool result' },
        ],
      },
      script,
      '',
      10_000,
      chMissing,
      { sessionManager: manager },
    );
    const missingFinish = (await drainChannel(chMissing)).at(-1);
    assert.ok(missingFinish?.type === 'finish' && missingFinish.reason.kind === 'error');
    assert.match(missingFinish.reason.failure.message, /Cannot branch while a tool batch awaits its original results/);

    // 2B. Host supplies the completed tool result plus trailing notice under updatedTools ->
    //     must deliver the change to the suspended request exactly once
    const traces: Record<string, unknown>[] = [];
    const ch3 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-sig-tool',
        tools: updatedTools,
        messages: [
          { role: 'user', content: 'turn 1 before tool removal' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: '[CALL_FOLD_TOOL]' },
          {
            role: 'assistant',
            content: [{ type: 'tool-call', id: callId, name: 'context_fold', arguments: '{"start":"c1","end":"c4"}' }],
          },
          {
            role: 'tool',
            toolCallId: callId,
            content: 'Compressed group c1..c4; tool finished right before plugin reload.',
          },
          {
            role: 'user',
            content: 'background job finished: removable_tool unloaded',
          },
        ],
      },
      script,
      '',
      10_000,
      ch3,
      {
        sessionManager: manager,
        logSession: (line) => traces.push(JSON.parse(line)),
      },
    );
    const chunks3 = await drainChannel(ch3);
    assert.deepEqual(chunks3.at(-1), { type: 'finish', reason: { kind: 'stop' } });
    const r3 = collectText(chunks3);
    assert.equal(traces.at(-1)?.mode, 'tool-resume');
    assert.match(r3, /tool-resumed:/);
    assert.match(r3, /background job finished: removable_tool unloaded/);
    assert.match(r3, /Tool disabled: removable_tool/);
    const prompts = (await readEvents(logFile)).filter((e) => e.event === 'session/prompt');
    assert.equal(prompts.length, 2);
    assert.equal(prompts[0].pid, prompts[1].pid);

    // The same native session remains usable after handoff.
    const ch4 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        sessionId: 'sess-sig-tool',
        tools: updatedTools,
        messages: [
          { role: 'user', content: 'turn 1 before tool removal' },
          { role: 'assistant', content: r1 },
          { role: 'user', content: '[CALL_FOLD_TOOL]' },
          {
            role: 'assistant',
            content: [{ type: 'tool-call', id: callId, name: 'context_fold', arguments: '{"start":"c1","end":"c4"}' }],
          },
          {
            role: 'tool',
            toolCallId: callId,
            content: 'Compressed group c1..c4; tool finished right before plugin reload.',
          },
          {
            role: 'user',
            content: 'background job finished: removable_tool unloaded',
          },
          { role: 'assistant', content: r3 },
          { role: 'user', content: 'follow-up after removal' },
        ],
      },
      script,
      '',
      10_000,
      ch4,
      {
        sessionManager: manager,
        logSession: (line) => traces.push(JSON.parse(line)),
      },
    );
    const chunks4 = await drainChannel(ch4);
    assert.deepEqual(chunks4.at(-1), { type: 'finish', reason: { kind: 'stop' } });
    assert.equal(traces.at(-1)?.mode, 'continue');
    const eventsAfterFollowup = await readEvents(logFile);
    assert.equal(eventsAfterFollowup.filter((e) => e.event === 'session/prompt').at(-1)?.pid, prompts[0].pid);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('empty, added, edited and removed tools stay on one native conversation across restart', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-tool-updates-'));
  const log = join(dir, 'events.jsonl');
  const script = await createMockAgyPrefixScript(dir, log);
  const store = { agyResumeStorePath: join(dir, 'resume.json'), agyPrefixStorePath: join(dir, 'prefix.json') };
  let manager = new CliSessionManager(store);
  const messages: RequestMessage[] = [];
  const turn = async (content: string, tools: ToolSchema[]) => {
    messages.push({ role: 'user', content });
    const stream = new StreamChunkChannel();
    await runAgyStreamTurn({ provider: 'agy-cli', sessionId: 'catalog', model: 'gemini-3-flash', messages, tools },
      script, '', 10000, stream, { sessionManager: manager });
    const chunks = await drainChannel(stream);
    assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } });
    messages.push({ role: 'assistant', content: collectText(chunks) });
  };
  const tool = { name: 'search', description: 'search v1', parameters: { type: 'object' } };
  const changed = { ...tool, description: 'search v2', parameters: { type: 'object', required: ['needle'] } };
  try {
    await turn('first message', []);
    await turn('second', [tool]);
    await manager.disposeAll();
    manager = new CliSessionManager(store);
    await turn('third', [changed]);
    await turn('fourth', [changed]);
    await turn('fifth', []);
    const events = await readEvents(log);
    const prompts = events.filter(e => e.event === 'session/prompt');
    assert.equal(events.filter(e => e.event === 'session/new').length, 1);
    assert.equal(events.filter(e => e.event === 'session/resume').length, 1);
    assert.equal(new Set(prompts.map(e => e.sessionId)).size, 1);
    assert.match(prompts[1].prompt!, /search v1/);
    assert.match(prompts[2].prompt!, /search v2.*needle/);
    assert.equal(prompts[3].prompt, 'fourth');
    assert.match(prompts[4].prompt!, /Tool disabled: search/);
    for (const e of prompts.slice(1)) assert.doesNotMatch(e.prompt!, /first message/);
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('v1 recovery verifies the original system and appends only changed tool definitions', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-tool-v1-'));
  const log = join(dir, 'events.jsonl');
  const script = await createMockAgyPrefixScript(dir, log);
  const oldHome = process.env.DSH_HOME;
  process.env.DSH_HOME = dir;
  const manager = new CliSessionManager();
  try {
    const tool = { name: 'plan', description: 'old description', parameters: {} };
    const fingerprint = computeToolsFingerprint([tool]);
    await writeFile(join(dir, 'dsh-nexus-agy-legacy-tools.json'), JSON.stringify({
      version: 1, catalogs: [{ fingerprint, tools: { plan: fingerprint } }],
    }));
    const history: RequestMessage[] = [{ role: 'user', content: 'previous question' }];
    const options = { provider: 'agy-cli', model: 'gemini-3-flash', system: 'original', messages: history, tools: [tool] };
    const sessionSignature = computeStableHash({ driver: 'agy-acp-v1', binPath: script, env: {},
      systemPromptHash: computeStableHash(extractSystemAndMessages(options, { toolDirectiveMode: 'native' }).systemPrompt),
      toolsFingerprint: fingerprint });
    for (const system of ['original', 'different']) {
      await manager.agyResumeStore.set(CliSessionManager.makeSessionKey('agy-cli', system), {
        sessionSignature, remoteSessionId: 'old-' + system, updatedAt: Date.now(),
        committedInputFingerprints: computeMessageFingerprints(history), lastAssistantOutput: { text: 'answer', toolCallIds: [] },
      });
      const stream = new StreamChunkChannel();
      await runAgyStreamTurn({ ...options, system, sessionId: system, tools: [{ ...tool, description: 'new description' }],
        messages: [...history, { role: 'assistant', content: 'answer' }, { role: 'user', content: 'next' }],
      }, script, '', 10000, stream, { sessionManager: manager });
      assert.deepEqual((await drainChannel(stream)).at(-1), { type: 'finish', reason: { kind: 'stop' } });
      const request = (await readEvents(log)).filter(e => e.event === 'session/prompt').at(-1)!;
      if (system === 'original') {
        assert.equal(request.sessionId, 'old-original');
        assert.match(request.prompt!, /new description/);
        assert.doesNotMatch(request.prompt!, /previous question/);
      } else {
        assert.notEqual(request.sessionId, 'old-different');
        assert.match(request.prompt!, /previous question/);
      }
    }
  } finally {
    if (oldHome === undefined) delete process.env.DSH_HOME;
    else process.env.DSH_HOME = oldHome;
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('isolated AGY forks only the specified source, leaves indexes untouched and cleans only its child', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-isolated-'));
  const log = join(dir, 'events');
  const script = await createMockAgyPrefixScript(dir, log);
  const resume = join(dir, 'resume.json');
  const prefixes = join(dir, 'prefixes.json');
  const manager = new CliSessionManager({ agyResumeStorePath: resume, agyPrefixStorePath: prefixes });
  t.after(async () => {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  });
  const base = { provider: 'agy-cli', model: 'gemini-3-flash', sessionId: 'main', system: 'original-system' };
  const user = (content: string): RequestMessage => ({ role: 'user', content });
  const history = [user('first-secret')];
  const turn = async (opts: import('../src/providers/dsh-llm-types.js').GenerateOptions) => {
    const out = new StreamChunkChannel();
    await runAgyStreamTurn(opts, script, '', 5000, out, { sessionManager: manager });
    return drainChannel(out);
  };
  const first = collectText(await turn({ ...base, messages: history }));
  assert.ok(first);
  history.push({ role: 'assistant', content: first });
  const main = (await readEvents(log)).find(e => e.event === 'session/new')!.sessionId;
  let seq = 0;
  const isolated = () => ({ ...base, sessionId: `once-${seq++}`, tools: [], messages: [...history, user('task-only')],
    execution: { mode: 'isolated' as const, sourceSessionId: 'main' } });
  const indexes = async () => {
    await Promise.all([manager.agyResumeStore.flush(), manager.agyPrefixes.flush()]);
    return Promise.all([resume, prefixes].map(file => readFile(file, 'utf8').catch(() => undefined)));
  };
  const before = await indexes();
  assert.match(collectText(await turn(isolated())), /task-only/);
  const events = await readEvents(log);
  const [fork, prompt, clean] = events.slice(-3);
  assert.equal(fork.event, 'fork');
  assert.equal(fork.sessionId, main);
  assert.equal(fork.servers, 0);
  assert.equal(prompt.sessionId, fork.value);
  assert.doesNotMatch(prompt.prompt!, /first-secret|original-system|dsh_dispatch/);
  assert.equal(clean.value, `clean --yes ${fork.value}`);
  assert.deepEqual(await indexes(), before);
  await writeFile(log + '.behavior', 'hold');
  const abort = new AbortController();
  const pending = new StreamChunkChannel();
  const running = runAgyStreamTurn({ ...isolated(), signal: abort.signal }, script, '', 5000, pending, { sessionManager: manager });
  const stream = pending[Symbol.asyncIterator]();
  assert.equal((await stream.next()).value.type, 'block-start');
  const heldId = (await readEvents(log)).at(-1)?.sessionId;
  await writeFile(log + '.behavior', '');
  const second = await turn({ ...base, messages: [...history, user('next-main')] });
  assert.equal(pending.hasEnded, false, 'source turn must not wait for isolated prompt');
  assert.ok(collectText(second));
  const continued = await readEvents(log);
  assert.equal(continued.at(-1)?.sessionId, main);
  abort.abort();
  await running;
  assert.equal(pending.getEmittedSummary().finishKind, 'aborted');
  assert.equal((await readEvents(log)).at(-1)?.value, `clean --yes ${heldId}`);
  const snapshot = continued.find(e => e.event === 'snapshot')!.value;
  const saved = await indexes();
  assert.ok(collectText(await turn({ ...isolated(), messages: [...history, user('new suffix'), user('task-only')] })));
  const branch = (await readEvents(log)).slice(-3);
  assert.equal(branch[0].sessionId, snapshot);
  assert.match(branch[1].prompt!, /new suffix/);
  assert.doesNotMatch(branch[1].prompt!, /first-secret/);
  const count = (await readEvents(log)).length;
  for (const bad of [
    { ...isolated(), sessionId: 'main' }, { ...isolated(), system: 'changed' },
    { ...isolated(), execution: { mode: 'isolated' as const, sourceSessionId: 'someone-else' } },
    { ...isolated(), messages: history }, { ...isolated(), messages: [user('changed'), history[1], user('task')] },
    { ...isolated(), tools: [{ name: 'bash', description: 'test', parameters: {} }] },
  ]) {
    const finish = (await turn(bad)).at(-1);
    assert.ok(finish?.type === 'finish' && finish.reason.kind === 'error');
  }
  assert.equal((await readEvents(log)).length, count);
  for (const [mode, reason, cleaned] of [
    ['fork-failure', /native fork refused/, false], ['alias', /sessionId/, false],
    [`id=${main}`, /protected/, false], ['id=--all', /unsafe/, false],
    ['config-failure', /native model refused/, true], ['tool', /Tool call forbidden/, true],
    ['clean-failure', /native clean failed/, true],
  ] as const) {
    await writeFile(log + '.behavior', mode);
    const start = (await readEvents(log)).length;
    const chunks = await turn({ ...isolated(), model: 'gemini-3-pro' });
    const finish = chunks.at(-1);
    assert.ok(finish?.type === 'finish' && finish.reason.kind === 'error', mode);
    assert.match(finish.reason.failure.message, reason);
    const calls = (await readEvents(log)).slice(start);
    assert.equal(calls.some(e => e.event === 'session/new' || e.event === 'session/resume'), false);
    assert.deepEqual(calls.filter(e => e.event === 'clean').map(e => e.value), cleaned ? [`clean --yes ${calls[0].value}`] : []);
    if (!cleaned) assert.equal(calls.some(e => e.event === 'session/prompt'), false);
  }
  assert.deepEqual(await indexes(), saved);
});
