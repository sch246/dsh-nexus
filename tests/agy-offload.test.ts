import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { chmod, mkdir, mkdtemp, readFile, rm, stat, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runAgyStreamTurn } from '../src/providers/agy-driver.js';
import {
  AGY_OFFLOAD_TRIGGER_BYTES,
  AGY_TEXT_LIMIT_BYTES,
  buildOffloadedMcpToolResult,
  findFileReadTool,
  measureAgyTextBytes,
  offloadAgyPromptIfNeeded,
  pruneOffloadDir,
  sliceUtf8Head,
  sliceUtf8Tail,
  writeOffloadText,
} from '../src/providers/agy-offload.js';
import { serializeMessagesDelta } from '../src/providers/prompt-serializer.js';
import { parseToolResultMessage } from '../src/providers/tool-result-format.js';
import { CliSessionManager } from '../src/providers/session-manager.js';
import { StreamChunkChannel } from '../src/providers/stream-emitter.js';
import type { AttachmentStoreLike, RequestMessage, StreamChunk, ToolSchema } from '../src/providers/dsh-llm-types.js';

const READ_TOOL: ToolSchema = {
  name: 'read',
  description: 'Read a local file with optional line offset and limit',
  parameters: {
    type: 'object',
    properties: {
      file_path: { type: 'string' },
      offset: { type: 'number' },
      limit: { type: 'number' },
    },
    required: ['file_path'],
  },
};

const DUMMY_TOOL: ToolSchema = {
  name: 'take_screenshot',
  description: 'Capture a screenshot',
  parameters: { type: 'object', properties: {} },
};

async function createMockScript(dir: string, filename: string, content: string): Promise<string> {
  const jsPath = join(dir, filename);
  await writeFile(jsPath, content, 'utf8');
  if (process.platform === 'win32') {
    const cmdPath = join(dir, filename.replace(/\.mjs$/, '.cmd'));
    await writeFile(cmdPath, `@echo off\r\n"${process.execPath}" "${jsPath}" %*\r\n`, 'utf8');
    return cmdPath;
  }
  const shPath = join(dir, filename.replace(/\.mjs$/, '.sh'));
  await writeFile(shPath, `#!/usr/bin/env bash\nexec "${process.execPath}" "${jsPath}" "$@"\n`, 'utf8');
  await chmod(shPath, 0o755);
  return shPath;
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

function collectToolCalls(chunks: readonly StreamChunk[]): Array<{ type: 'tool-call'; id: string; name: string; arguments: string }> {
  const calls: Array<{ type: 'tool-call'; id: string; name: string; arguments: string }> = [];
  for (const chunk of chunks) {
    if (chunk.type === 'block-end' && chunk.block.type === 'tool-call') {
      calls.push({
        type: 'tool-call',
        id: chunk.block.id,
        name: chunk.block.name,
        arguments: chunk.block.arguments,
      });
    }
  }
  return calls;
}

interface LoggedAgyEvent {
  event: string;
  sessionId?: string;
  prompt?: Array<{ type: string; text?: string; mimeType?: string; data?: string }>;
  mcpResult?: { content?: Array<{ type: string; text?: string; mimeType?: string; data?: string }>; isError?: boolean };
}

async function readEventLogs(logPath: string): Promise<LoggedAgyEvent[]> {
  const raw = await readFile(logPath, 'utf8').catch(() => '');
  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as LoggedAgyEvent);
}

function extractOffloadPath(text: string): string | undefined {
  const match = text.match(/^File:\s*(.+)$/m);
  return match?.[1]?.trim();
}

function buildMockAgyOffloadScript(logPath: string): string {
  return `
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';

const logPath = ${JSON.stringify(logPath)};
const log = (obj) => appendFileSync(logPath, JSON.stringify(obj) + '\\n', 'utf8');
const send = (obj) => process.stdout.write(JSON.stringify(obj) + '\\n');

let sessionCounter = 0;
let bridgeConfig = null;

async function callMcpTool(name, args) {
  if (!bridgeConfig) throw new Error('missing bridge config');
  const headers = { 'Content-Type': 'application/json' };
  for (const h of bridgeConfig.headers || []) {
    headers[h.name] = h.value;
  }
  const resp = await fetch(bridgeConfig.url, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      jsonrpc: '2.0',
      id: 100 + Math.floor(Math.random() * 10000),
      method: 'tools/call',
      params: { name, arguments: args },
    }),
  });
  const data = await resp.json();
  return data.result || {};
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let msg;
  try {
    msg = JSON.parse(trimmed);
  } catch {
    return;
  }
  const { id, method, params } = msg;

  if (method === 'initialize') {
    send({
      jsonrpc: '2.0',
      id,
      result: {
        protocolVersion: 1,
        agentCapabilities: {
          promptCapabilities: { image: true },
          sessionCapabilities: { fork: {}, resume: {} },
        },
      },
    });
    return;
  }

  if (method === 'session/new' || method === 'session/fork' || method === 'session/resume') {
    const servers = params?.mcpServers || [];
    if (servers.length > 0) {
      bridgeConfig = servers[0];
    }
    const sid = method === 'session/resume' && params?.sessionId
      ? params.sessionId
      : 'agy-offload-sess-' + (++sessionCounter);
    log({ event: method, sessionId: sid });
    send({
      jsonrpc: '2.0',
      id,
      result: {
        sessionId: sid,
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

  if (method === 'session/set_config_option') {
    send({ jsonrpc: '2.0', id, result: { configOptions: [] } });
    return;
  }

  if (method === 'session/prompt') {
    const prompt = Array.isArray(params?.prompt) ? params.prompt : [];
    log({ event: 'session/prompt', sessionId: params?.sessionId, prompt });
    const fullText = prompt.filter((b) => b.type === 'text').map((b) => b.text).join('\\n');

    if (fullText.includes('[CALL_BIG_TOOL]')) {
      const mcpResult = await callMcpTool('take_screenshot', { note: 'big' });
      log({ event: 'mcp_result', sessionId: params?.sessionId, mcpResult });
      const resultText = (mcpResult.content || []).filter((b) => b.type === 'text').map((b) => b.text).join('\\n');
      const fileMatch = resultText.match(/^File:\\s*(.+)$/m);
      if (fileMatch && fullText.includes('[THEN_READ_OFFLOAD]')) {
        const readResult = await callMcpTool('read', { file_path: fileMatch[1].trim(), offset: 1, limit: 50 });
        log({ event: 'mcp_read_result', sessionId: params?.sessionId, mcpResult: readResult });
        const readText = (readResult.content || []).filter((b) => b.type === 'text').map((b) => b.text).join('\\n');
        send({
          jsonrpc: '2.0',
          method: 'session/update',
          params: {
            sessionId: params.sessionId,
            update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'read-ok:' + readText.slice(0, 40) } },
          },
        });
        send({ jsonrpc: '2.0', id, result: { stopReason: 'end_turn' } });
        return;
      }

      const imageCount = (mcpResult.content || []).filter((b) => b.type === 'image').length;
      send({
        jsonrpc: '2.0',
        method: 'session/update',
        params: {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: 'tool-resumed:images=' + imageCount + ';offloaded=' + Boolean(fileMatch) },
          },
        },
      });
      send({ jsonrpc: '2.0', id, result: { stopReason: 'end_turn' } });
      return;
    }

    const imageCount = prompt.filter((b) => b.type === 'image').length;
    send({
      jsonrpc: '2.0',
      method: 'session/update',
      params: {
        sessionId: params.sessionId,
        update: {
          sessionUpdate: 'agent_message_chunk',
          content: { type: 'text', text: 'ok:blocks=' + prompt.length + ';images=' + imageCount },
        },
      },
    });
    send({ jsonrpc: '2.0', id, result: { stopReason: 'end_turn' } });
  }
});
`;
}

async function withOffloadEnv<T>(offloadDir: string, fn: () => Promise<T>): Promise<T> {
  const prev = process.env.DSH_NEXUS_AGY_OFFLOAD_DIR;
  process.env.DSH_NEXUS_AGY_OFFLOAD_DIR = offloadDir;
  try {
    return await fn();
  } finally {
    if (prev === undefined) {
      delete process.env.DSH_NEXUS_AGY_OFFLOAD_DIR;
    } else {
      process.env.DSH_NEXUS_AGY_OFFLOAD_DIR = prev;
    }
  }
}

test('sliceUtf8Head and sliceUtf8Tail never corrupt multi-byte UTF-8 characters or astral emoji', () => {
  const sample = `${'喵🌟测试行\n'.repeat(1000)}END_MARKER_🚀`;
  for (const budget of [1, 2, 3, 4, 5, 7, 13, 31, 64, 255, 1024]) {
    const head = sliceUtf8Head(sample, budget);
    const tail = sliceUtf8Tail(sample, budget);
    assert.ok(Buffer.byteLength(head, 'utf8') <= budget, `head exceeded ${budget}`);
    assert.ok(Buffer.byteLength(tail, 'utf8') <= budget, `tail exceeded ${budget}`);
    assert.ok(!head.includes('\uFFFD'), `head contained replacement char for budget ${budget}`);
    assert.ok(!tail.includes('\uFFFD'), `tail contained replacement char for budget ${budget}`);
  }
  assert.equal(findFileReadTool([DUMMY_TOOL]), undefined);
  assert.deepEqual(findFileReadTool([DUMMY_TOOL, READ_TOOL]), {
    name: 'read',
    pathArgName: 'file_path',
    supportsPaging: true,
  });
});

test('AGY offloads oversized cold-start history to /tmp while keeping system prompt and latest user message inline', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-offload-cold-'));
  const offloadDir = join(dir, 'offload');
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  try {
    const mock = await createMockScript(dir, 'mock.mjs', buildMockAgyOffloadScript(logFile));
    await withOffloadEnv(offloadDir, async () => {
      const historyMessages: RequestMessage[] = [
        { role: 'user', content: `HIST_START\n${'a'.repeat(130_000)}\nHIST_MID` },
        { role: 'assistant', content: `HIST_ASSISTANT\n${'b'.repeat(130_000)}\nHIST_END` },
        { role: 'user', content: 'LATEST_USER_QUESTION: summarize the error at the end' },
      ];
      const ch = new StreamChunkChannel();
      const sessionLogs: string[] = [];
      await runAgyStreamTurn(
        {
          provider: 'agy-cli',
          model: 'gemini-3-flash',
          sessionId: 'cold-history-1',
          system: 'CORE_SYSTEM_RULES_MUST_STAY_INLINE',
          tools: [READ_TOOL],
          messages: historyMessages,
        },
        mock,
        '',
        10_000,
        ch,
        { sessionManager: manager, logSession: (msg) => sessionLogs.push(msg) },
      );
      const chunks = await drainChannel(ch);
      assert.match(collectText(chunks), /^ok:/);
      assert.equal(
        chunks.some((c) => c.type === 'reasoning-delta' && (c.text.includes('DSH-Nexus') || c.text.includes(offloadDir))),
        false,
        'offload diagnostics must not pollute model reasoning-delta stream',
      );
      assert.ok(
        sessionLogs.some((l) => l.includes('"event":"agy.offloaded"') && l.includes(offloadDir)),
        'offload event should be logged via logSession',
      );

      const prompts = (await readEventLogs(logFile)).filter((e) => e.event === 'session/prompt');
      assert.equal(prompts.length, 1);
      const sentBlocks = prompts[0].prompt ?? [];
      const sentText = sentBlocks.filter((b) => b.type === 'text').map((b) => b.text ?? '').join('\n');
      const sentBytes = measureAgyTextBytes(sentBlocks as Array<{ type: 'text'; text: string }>);

      assert.ok(sentBytes < AGY_OFFLOAD_TRIGGER_BYTES, `expected offloaded prompt < ${AGY_OFFLOAD_TRIGGER_BYTES}, got ${sentBytes}`);
      assert.match(sentText, /CORE_SYSTEM_RULES_MUST_STAY_INLINE/);
      assert.match(sentText, /LATEST_USER_QUESTION: summarize the error at the end/);
      assert.match(sentText, /DSH Offloaded Conversation History/);
      assert.match(sentText, /`read`/);

      const offloadedPath = extractOffloadPath(sentText);
      assert.ok(offloadedPath, 'expected offloaded history path in prompt');
      assert.ok(offloadedPath.startsWith(offloadDir), `expected path inside ${offloadDir}, got ${offloadedPath}`);

      const persisted = await readFile(offloadedPath, 'utf8');
      assert.match(persisted, /HIST_START/);
      assert.match(persisted, /HIST_END/);
      assert.ok(Buffer.byteLength(persisted, 'utf8') > 260_000);
      assert.doesNotMatch(persisted, /LATEST_USER_QUESTION/);

      if (process.platform !== 'win32') {
        const fileStat = await stat(offloadedPath);
        const dirStat = await stat(offloadDir);
        assert.equal(fileStat.mode & 0o777, 0o600);
        assert.equal(dirStat.mode & 0o777, 0o700);
      }
    });
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY offloads oversized single user message with images while preserving hot continuation, resume, and prefix fingerprints', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-offload-user-'));
  const offloadDir = join(dir, 'offload');
  const logFile = join(dir, 'events.jsonl');
  const resumeStorePath = join(dir, 'resume.json');
  const prefixStorePath = join(dir, 'prefix.json');
  const manager = new CliSessionManager({ agyResumeStorePath: resumeStorePath, agyPrefixStorePath: prefixStorePath });
  const attachments: AttachmentStoreLike = {
    async readImageRequest() {
      return { data: new Uint8Array([137, 80, 78, 71, 1, 2, 3]), mediaType: 'image/png' };
    },
  };
  try {
    const mock = await createMockScript(dir, 'mock.mjs', buildMockAgyOffloadScript(logFile));
    await withOffloadEnv(offloadDir, async () => {
      const run = async (messages: RequestMessage[], sessionId = 'cont-1') => {
        const ch = new StreamChunkChannel();
        await runAgyStreamTurn(
          {
            provider: 'agy-cli',
            model: 'gemini-3-flash',
            sessionId,
            tools: [READ_TOOL],
            messages,
          },
          mock,
          '',
          10_000,
          ch,
          { sessionManager: manager, attachments },
        );
        return drainChannel(ch);
      };

      // Turn 1: normal small user turn
      const m1: RequestMessage = { role: 'user', content: 'Turn 1 hello' };
      const r1 = collectText(await run([m1]));
      assert.equal(r1, 'ok:blocks=1;images=0');

      // Turn 2: oversized single user message (> 220KB UTF-8) interleaved with an image
      const shaImg = `sha256:${'1'.repeat(64)}`;
      const bigText = `HEAD_TOKEN_2026\n${'中'.repeat(75_000)}\nTAIL_TOKEN_2026`;
      const m2: RequestMessage = {
        role: 'user',
        content: [
          { type: 'text', text: bigText },
          { type: 'image', attachment: { attachmentId: shaImg, filename: 'diagram.png', mediaType: 'image/png' } },
        ],
      };
      const r2 = collectText(await run([m1, { role: 'assistant', content: r1 }, m2]));
      assert.equal(r2, 'ok:blocks=2;images=1');

      // Turn 3: follow-up turn must hit hot session continuation (same sessionId, no rebuild)
      const m3: RequestMessage = { role: 'user', content: 'Turn 3 short follow-up' };
      const r3 = collectText(await run([m1, { role: 'assistant', content: r1 }, m2, { role: 'assistant', content: r2 }, m3]));
      assert.equal(r3, 'ok:blocks=1;images=0');

      const logs = await readEventLogs(logFile);
      const newSessions = logs.filter((e) => e.event === 'session/new');
      const prompts = logs.filter((e) => e.event === 'session/prompt');
      assert.equal(newSessions.length, 1, 'should reuse single hot ACP session without rebuilding');
      assert.equal(prompts.length, 3);
      assert.equal(prompts[0].sessionId, prompts[1].sessionId);
      assert.equal(prompts[1].sessionId, prompts[2].sessionId);

      // Verify Turn 2 prompt was offloaded and image block remained intact
      const turn2Prompt = prompts[1].prompt ?? [];
      assert.equal(turn2Prompt.filter((b) => b.type === 'image').length, 1);
      const turn2Text = turn2Prompt.filter((b) => b.type === 'text').map((b) => b.text ?? '').join('\n');
      assert.ok(Buffer.byteLength(turn2Text, 'utf8') < AGY_OFFLOAD_TRIGGER_BYTES);
      assert.match(turn2Text, /HEAD_TOKEN_2026/);
      assert.match(turn2Text, /TAIL_TOKEN_2026/);
      const offloadedPath = extractOffloadPath(turn2Text);
      assert.ok(offloadedPath);
      assert.equal(await readFile(offloadedPath, 'utf8'), bigText);

      // Verify Turn 3 sent only incremental text
      assert.deepEqual(prompts[2].prompt, [{ type: 'text', text: 'Turn 3 short follow-up' }]);

      // Verify prefix checkpoint was saved and offload file survives session disposal for future resume/read
      await manager.agyResumeStore.flush();
      await manager.agyPrefixes.flush();
      const savedTip = await manager.agyResumeStore.get('agy-cli::cont-1');
      assert.ok(savedTip, 'resume store tip must remain valid after offloaded turn');
      assert.equal(savedTip.committedInputFingerprints.length, 5);

      await manager.disposeAll();
      // Offloaded file must still exist on disk after session disposal (TTL-managed, not tied to session.tempDir)
      assert.equal(await readFile(offloadedPath, 'utf8'), bigText);
    });
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY offloads oversized MCP tool result while keeping trailing user message and images inline, and supports follow-up read', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-offload-tool-'));
  const offloadDir = join(dir, 'offload');
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  const attachments: AttachmentStoreLike = {
    async readImageRequest() {
      return { data: new Uint8Array([137, 80, 78, 71, 9, 9]), mediaType: 'image/png' };
    },
  };
  try {
    const mock = await createMockScript(dir, 'mock.mjs', buildMockAgyOffloadScript(logFile));
    await withOffloadEnv(offloadDir, async () => {
      const run = async (messages: RequestMessage[]) => {
        const ch = new StreamChunkChannel();
        await runAgyStreamTurn(
          {
            provider: 'agy-cli',
            model: 'gemini-3-flash',
            sessionId: 'tool-offload-1',
            tools: [DUMMY_TOOL, READ_TOOL],
            messages,
          },
          mock,
          '',
          10_000,
          ch,
          { sessionManager: manager, attachments },
        );
        return drainChannel(ch);
      };

      const user1: RequestMessage = { role: 'user', content: '[CALL_BIG_TOOL] [THEN_READ_OFFLOAD]' };
      const turn1Chunks = await run([user1]);
      const [call1] = collectToolCalls(turn1Chunks);
      assert.ok(call1);
      assert.equal(call1.name, 'take_screenshot');

      const hugeToolOutput = `TOOL_HEAD_LINE\n${'x'.repeat(240_000)}\nTOOL_TAIL_LINE`;
      const messagesAfterTool1: RequestMessage[] = [
        user1,
        { role: 'assistant', content: [call1] },
        {
          role: 'tool',
          toolCallId: call1.id,
          content: [
            { type: 'text', text: hugeToolOutput },
            { type: 'image', attachment: { id: 'tool-img-1', filename: 'snap.png', mediaType: 'image/png' } },
          ],
        },
        { role: 'user', source: { kind: 'user' }, content: 'URGENT_TRAILING_USER_UPDATE' },
      ];

      // Turn 1B: AGY receives offloaded tool result + inline trailing message + inline image,
      // then invokes DSH `read` on the offloaded file!
      const turn2Chunks = await run(messagesAfterTool1);
      const [readCall] = collectToolCalls(turn2Chunks);
      assert.ok(readCall, 'expected model to call DSH read tool on offloaded file');
      assert.equal(readCall.name, 'read');
      const readArgs = JSON.parse(readCall.arguments) as { file_path: string; offset: number; limit: number };
      assert.ok(readArgs.file_path.startsWith(offloadDir));

      const diskContent = await readFile(readArgs.file_path, 'utf8');
      assert.equal(diskContent, hugeToolOutput);

      // Verify MCP result delivered to AGY preserved trailing user message and image inline
      const logs = await readEventLogs(logFile);
      const mcpLog = logs.find((e) => e.event === 'mcp_result');
      assert.ok(mcpLog?.mcpResult?.content);
      const deliveredText = mcpLog.mcpResult.content.filter((b) => b.type === 'text').map((b) => b.text ?? '').join('\n');
      assert.ok(Buffer.byteLength(deliveredText, 'utf8') < AGY_OFFLOAD_TRIGGER_BYTES);
      assert.match(deliveredText, /DSH Offloaded Tool Output/);
      assert.match(deliveredText, /TOOL_HEAD_LINE/);
      assert.match(deliveredText, /TOOL_TAIL_LINE/);
      assert.match(deliveredText, /URGENT_TRAILING_USER_UPDATE/);
      assert.equal(mcpLog.mcpResult.content.filter((b) => b.type === 'image').length, 1);

      // Turn 1C: DSH returns bounded chunk read from the offloaded file, completing the turn
      const turn3Chunks = await run([
        ...messagesAfterTool1,
        { role: 'assistant', content: [readCall] },
        { role: 'tool', toolCallId: readCall.id, content: diskContent.slice(0, 64) },
      ]);
      assert.match(collectText(turn3Chunks), /^read-ok:TOOL_HEAD_LINE/);
    });
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY degrades cleanly to INVALID_REQUEST without writing files when no read tool is available', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-offload-noread-'));
  const offloadDir = join(dir, 'offload');
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  try {
    const mock = await createMockScript(dir, 'mock.mjs', buildMockAgyOffloadScript(logFile));
    await withOffloadEnv(offloadDir, async () => {
      // 1. Pure chat mode (no tools at all)
      const ch1 = new StreamChunkChannel();
      await runAgyStreamTurn(
        {
          provider: 'agy-cli',
          model: 'gemini-3-flash',
          sessionId: 'no-tools',
          messages: [{ role: 'user', content: 'z'.repeat(AGY_TEXT_LIMIT_BYTES + 100) }],
        },
        mock,
        '',
        10_000,
        ch1,
        { sessionManager: manager },
      );
      const chunks1 = await drainChannel(ch1);
      const last1 = chunks1.at(-1);
      assert.ok(last1?.type === 'finish' && last1.reason.kind === 'error');
      assert.equal(last1.reason.failure.code, 'INVALID_REQUEST');

      // 2. Tools present, but none is a file-read tool (only take_screenshot)
      const ch2 = new StreamChunkChannel();
      await runAgyStreamTurn(
        {
          provider: 'agy-cli',
          model: 'gemini-3-flash',
          sessionId: 'only-dummy-tool',
          tools: [DUMMY_TOOL],
          messages: [{ role: 'user', content: 'z'.repeat(AGY_TEXT_LIMIT_BYTES + 100) }],
        },
        mock,
        '',
        10_000,
        ch2,
        { sessionManager: manager },
      );
      const chunks2 = await drainChannel(ch2);
      const last2 = chunks2.at(-1);
      assert.ok(last2?.type === 'finish' && last2.reason.kind === 'error');
      assert.equal(last2.reason.failure.code, 'INVALID_REQUEST');

      // Ensure nothing was offloaded to disk
      await assert.rejects(() => stat(offloadDir));
    });
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY offloads oversized system prompt when read tool is available', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-offload-sys-'));
  const offloadDir = join(dir, 'offload');
  const logFile = join(dir, 'events.jsonl');
  const manager = new CliSessionManager();
  try {
    const mock = await createMockScript(dir, 'mock.mjs', buildMockAgyOffloadScript(logFile));
    await withOffloadEnv(offloadDir, async () => {
      const hugeSystem = `SYS_HEAD_RULE\n${'s'.repeat(210_000)}\nSYS_TAIL_RULE`;
      const ch = new StreamChunkChannel();
      await runAgyStreamTurn(
        {
          provider: 'agy-cli',
          model: 'gemini-3-flash',
          sessionId: 'huge-sys-1',
          system: hugeSystem,
          tools: [READ_TOOL],
          messages: [{ role: 'user', content: 'USER_SHORT_TASK' }],
        },
        mock,
        '',
        10_000,
        ch,
        { sessionManager: manager },
      );
      const chunks = await drainChannel(ch);
      assert.match(collectText(chunks), /^ok:/);

      const prompts = (await readEventLogs(logFile)).filter((e) => e.event === 'session/prompt');
      assert.equal(prompts.length, 1);
      const sentBlocks = prompts[0].prompt ?? [];
      const sentText = sentBlocks.filter((b) => b.type === 'text').map((b) => b.text ?? '').join('\n');
      assert.ok(measureAgyTextBytes(sentBlocks as Array<{ type: 'text'; text: string }>) < AGY_OFFLOAD_TRIGGER_BYTES);
      assert.match(sentText, /SYS_HEAD_RULE/);
      assert.match(sentText, /SYS_TAIL_RULE/);
      assert.match(sentText, /USER_SHORT_TASK/);
      const offloadedPath = extractOffloadPath(sentText);
      assert.ok(offloadedPath);
      const savedSys = await readFile(offloadedPath, 'utf8');
      assert.ok(savedSys.startsWith(hugeSystem));
      assert.match(savedSys, /\[DSH Runtime Tools\]/);
    });
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});

test('pruneOffloadDir enforces TTL, file count cap, total byte cap, and protects active files', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-offload-prune-'));
  try {
    let fakeNow = 1_700_000_000_000;
    const f1 = await writeOffloadText('alpha'.repeat(1000), 'input', { baseDir: dir, now: () => fakeNow });
    fakeNow += 1_000;
    const f2 = await writeOffloadText('beta-'.repeat(1000), 'history', { baseDir: dir, now: () => fakeNow });
    fakeNow += 1_000;
    const f3 = await writeOffloadText('gamma'.repeat(1000), 'tool', { baseDir: dir, now: () => fakeNow });

    // Make f1 older than TTL, protect f2 even if expired
    const ancient = new Date(fakeNow - 20_000);
    await utimes(f1.path, ancient, ancient);
    await utimes(f2.path, ancient, ancient);

    const ttlRes = await pruneOffloadDir({
      baseDir: dir,
      ttlMs: 10_000,
      now: () => fakeNow,
      protectPaths: [f2.path],
    });
    assert.equal(ttlRes.removedFiles, 1);
    assert.equal(ttlRes.remainingFiles, 2);
    await assert.rejects(() => stat(f1.path));
    assert.ok((await stat(f2.path)).isFile());
    assert.ok((await stat(f3.path)).isFile());

    // Enforce maxFiles=1 (evicts oldest unprotected f2, keeps newest f3)
    const capRes = await pruneOffloadDir({
      baseDir: dir,
      ttlMs: 1_000_000,
      maxFiles: 1,
      now: () => fakeNow,
    });
    assert.equal(capRes.removedFiles, 1);
    assert.equal(capRes.remainingFiles, 1);
    await assert.rejects(() => stat(f2.path));
    assert.ok((await stat(f3.path)).isFile());
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('offloadAgyPromptIfNeeded and buildOffloadedMcpToolResult stay atomic and expose error when 2nd write fails', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-offload-atomic-'));
  const offloadDir = join(dir, 'offload');
  await mkdir(offloadDir, { recursive: true, mode: 0o700 });
  try {
    const readTool = findFileReadTool([READ_TOOL])!;

    // 1. Prompt offload: step 1 (history) succeeds, step 2 (system) fails with EISDIR.
    const hugeSystem = `SYS_BEGIN\n${'s'.repeat(12_000)}\nSYS_END`;
    const sysShaPrefix = createHash('sha256').update(hugeSystem, 'utf8').digest('hex').slice(0, 16);
    await mkdir(join(offloadDir, `agy-offload-system-${sysShaPrefix}.txt`));

    const deltaMessages: RequestMessage[] = [
      { role: 'user', content: `H1\n${'a'.repeat(6_000)}` },
      { role: 'assistant', content: `H2\n${'b'.repeat(6_000)}` },
      { role: 'user', content: 'short tail' },
    ];
    const initialBlocks = [
      {
        type: 'text' as const,
        text: `[System Instructions]\n${hugeSystem}\n\n[Conversation]\n${serializeMessagesDelta(deltaMessages)}`,
      },
    ];
    const promptRes = await offloadAgyPromptIfNeeded({
      blocks: initialBlocks,
      mode: 'cold',
      deltaMessages,
      systemPrompt: hugeSystem,
      readTool,
      storage: { baseDir: offloadDir, triggerBytes: 8_000 },
    });
    assert.deepEqual(promptRes.blocks, initialBlocks);
    assert.deepEqual(promptRes.offloadedFiles, []);
    assert.ok(promptRes.error, 'expected explicit error when 2nd offload file fails');

    // 2. Tool result offload: step 1 (tool) succeeds, step 2 (trailing) fails with EISDIR.
    const hugeTrailing = `TRAIL_BEGIN\n${'t'.repeat(12_000)}\nTRAIL_END`;
    const trailShaPrefix = createHash('sha256').update(hugeTrailing, 'utf8').digest('hex').slice(0, 16);
    await mkdir(join(offloadDir, `agy-offload-trailing-${trailShaPrefix}.txt`));

    const parsed = parseToolResultMessage({
      role: 'tool',
      toolCallId: 'call_atomic',
      content: `TOOL_BEGIN\n${'x'.repeat(12_000)}\nTOOL_END`,
    });
    const toolRes = await buildOffloadedMcpToolResult({
      parsed,
      images: [],
      trailingParts: [{ type: 'text', text: hugeTrailing }],
      readTool,
      storage: { baseDir: offloadDir, triggerBytes: 8_000 },
    });
    assert.equal(toolRes.payload.content[0].type, 'text');
    assert.match((toolRes.payload.content[0] as { type: 'text'; text: string }).text, /^TOOL_BEGIN/);
    assert.deepEqual(toolRes.offloadedFiles, []);
    assert.ok(toolRes.error, 'expected explicit error when trailing offload file fails');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('AGY preserves original RPC error on model rejection and logs thought_level fallback warning', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-agy-rpc-err-'));
  const manager = new CliSessionManager();
  try {
    const script = `
import { createInterface } from 'node:readline';
const send = (obj) => process.stdout.write(JSON.stringify(obj) + '\\n');
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === 'initialize') {
    send({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } });
    return;
  }
  if (msg.method === 'session/new') {
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        sessionId: 'sess-rpc-err',
        configOptions: [
          {
            id: 'model',
            category: 'model',
            currentValue: 'gemini-3-flash',
            options: [
              { value: 'gemini-3-flash', name: 'Flash' },
              { value: 'forbidden-model', name: 'Forbidden' },
            ],
          },
          {
            id: 'thought_level',
            category: 'thought_level',
            currentValue: 'low',
            options: [
              { value: 'low', name: 'Low' },
              { value: 'high', name: 'High' },
            ],
          },
        ],
      },
    });
    return;
  }
  if (msg.method === 'session/set_config_option') {
    if (msg.params?.configId === 'model' && msg.params?.value === 'forbidden-model') {
      send({ jsonrpc: '2.0', id: msg.id, error: { code: -32001, message: 'model quota tier locked' } });
      return;
    }
    if (msg.params?.configId === 'thought_level' && msg.params?.value === 'high') {
      send({ jsonrpc: '2.0', id: msg.id, error: { code: -32602, message: 'thought_level unsupported on tier' } });
      return;
    }
    send({ jsonrpc: '2.0', id: msg.id, result: { configOptions: [] } });
    return;
  }
  if (msg.method === 'session/prompt') {
    send({
      jsonrpc: '2.0',
      method: 'session/update',
      params: { sessionId: msg.params?.sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ok' } } },
    });
    send({ jsonrpc: '2.0', id: msg.id, result: { stopReason: 'end_turn' } });
  }
});
`;
    const mock = await createMockScript(dir, 'mock-err.mjs', script);

    // 1. Model rejection preserves RPC detail
    const ch1 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'forbidden-model',
        sessionId: 'rpc-err-1',
        messages: [{ role: 'user', content: 'hi' }],
      },
      mock,
      '',
      10_000,
      ch1,
      { sessionManager: manager },
    );
    const chunks1 = await drainChannel(ch1);
    const finish1 = chunks1.at(-1);
    assert.ok(finish1?.type === 'finish' && finish1.reason.kind === 'error');
    assert.match(finish1.reason.failure.message, /model quota tier locked/);

    // 2. thought_level failure emits observable warning
    const warnings: string[] = [];
    const ch2 = new StreamChunkChannel();
    await runAgyStreamTurn(
      {
        provider: 'agy-cli',
        model: 'gemini-3-flash',
        reasoningEffort: 'high',
        sessionId: 'rpc-err-2',
        messages: [{ role: 'user', content: 'hi' }],
      },
      mock,
      '',
      10_000,
      ch2,
      { sessionManager: manager, logWarn: (msg) => warnings.push(msg) },
    );
    const chunks2 = await drainChannel(ch2);
    assert.equal(collectText(chunks2), 'ok');
    assert.ok(
      warnings.some((w) => w.includes('agy.thought_level_failed') && w.includes('thought_level unsupported on tier')),
      `expected thought_level warning, got: ${JSON.stringify(warnings)}`,
    );
  } finally {
    await manager.disposeAll();
    await rm(dir, { recursive: true, force: true });
  }
});
