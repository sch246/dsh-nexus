import assert from 'node:assert/strict';
import test from 'node:test';
import { BridgeToolServer } from '../src/bridge/mcp-tool-bridge.js';
import {
  buildCodexDynamicToolSpecs,
  parseToolResultMessage,
  toCodexDynamicToolResponse,
  toMcpToolResultPayload,
} from '../src/providers/tool-result-format.js';

test('BridgeToolServer deferred mode supports multi-batch suspended calls, native toolUseId, out-of-order resolution, and image results', async () => {
  const disconnectedIds: string[] = [];
  const bridge = new BridgeToolServer(
    [
      { name: 'read_file', description: 'Read file', parameters: { type: 'object', properties: { path: { type: 'string' } } } },
      { name: 'take_screenshot', description: 'Take screenshot', parameters: { type: 'object', properties: {} } },
    ],
    {
      mode: 'deferred',
      coalesceMs: 30,
      maxCoalesceMs: 100,
      onClientDisconnect: (id) => disconnectedIds.push(id),
    },
  );
  await bridge.start();
  const headers = {
    'Content-Type': 'application/json',
    Authorization: `Bearer ${bridge.token}`,
  };

  try {
    // Batch 1: two parallel calls with Claude native _meta toolUseId, settled immediately via expectedCallIds
    const batch1Promise = bridge.beginBatch({ expectedCallIds: ['tu_1', 'tu_2'] });
    const req1Promise = fetch(bridge.url, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 10,
        method: 'tools/call',
        params: {
          name: 'read_file',
          arguments: { path: 'a.ts' },
          _meta: { 'claudecode/toolUseId': 'tu_1' },
        },
      }),
    });
    const req2Promise = fetch(bridge.url, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 11,
        method: 'tools/call',
        params: {
          name: 'take_screenshot',
          arguments: {},
          _meta: { 'claudecode/toolUseId': 'tu_2' },
        },
      }),
    });

    const batch1 = await batch1Promise;
    assert.deepEqual(
      batch1.map((c) => c.id).sort(),
      ['tu_1', 'tu_2'],
    );
    assert.equal(bridge.hasPendingCalls(), true);
    assert.equal(bridge.isPendingCallAlive('tu_1'), true);
    assert.equal(bridge.isPendingCallAlive('tu_2'), true);

    // Resolve in reverse order (tu_2 first with image, then tu_1 with text)
    assert.equal(
      bridge.resolveToolCall('tu_2', {
        content: [
          { type: 'text', text: 'captured' },
          { type: 'image', data: 'AAAA', mimeType: 'image/png' },
        ],
        isError: false,
      }),
      true,
    );
    assert.equal(
      bridge.resolveToolCall('tu_1', {
        content: [{ type: 'text', text: 'const x = 1;' }],
        isError: false,
      }),
      true,
    );

    const [res1, res2] = await Promise.all([
      req1Promise.then((r) => r.json() as Promise<Record<string, unknown>>),
      req2Promise.then((r) => r.json() as Promise<Record<string, unknown>>),
    ]);
    assert.deepEqual(res1.result, {
      content: [{ type: 'text', text: 'const x = 1;' }],
      isError: false,
    });
    assert.deepEqual(res2.result, {
      content: [
        { type: 'text', text: 'captured' },
        { type: 'image', data: 'AAAA', mimeType: 'image/png' },
      ],
      isError: false,
    });
    assert.equal(bridge.hasPendingCalls(), false);

    // Batch 2 on the SAME persistent BridgeToolServer instance
    const batch2Promise = bridge.beginBatch();
    const req3Promise = fetch(bridge.url, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 12,
        method: 'tools/call',
        params: { name: 'read_file', arguments: { path: 'missing.ts' } },
      }),
    });
    const batch2 = await batch2Promise;
    assert.equal(batch2.length, 1);
    assert.equal(batch2[0].name, 'read_file');

    assert.equal(
      bridge.resolveToolCall(batch2[0].id, {
        content: [{ type: 'text', text: 'ENOENT' }],
        isError: true,
      }),
      true,
    );
    const res3 = (await (await req3Promise).json()) as Record<string, unknown>;
    assert.deepEqual(res3.result, {
      content: [{ type: 'text', text: 'ENOENT' }],
      isError: true,
    });

    // Client abort/disconnect triggers onClientDisconnect
    const batch3Promise = bridge.beginBatch();
    const ac = new AbortController();
    const req4Promise = fetch(bridge.url, {
      method: 'POST',
      headers,
      signal: ac.signal,
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 13,
        method: 'tools/call',
        params: { name: 'read_file', arguments: { path: 'slow.ts' }, _meta: { toolUseId: 'tu_drop' } },
      }),
    }).catch(() => {});

    const batch3 = await batch3Promise;
    assert.equal(batch3[0].id, 'tu_drop');
    ac.abort();
    await req4Promise;
    await new Promise((r) => setTimeout(r, 40));
    assert.deepEqual(disconnectedIds, ['tu_drop']);
    assert.equal(bridge.isPendingCallAlive('tu_drop'), false);
    assert.equal(
      bridge.resolveToolCall('tu_drop', { content: [{ type: 'text', text: 'late' }], isError: false }),
      false,
    );
  } finally {
    await bridge.stop();
  }
});

test('replaceTools preserves pending calls and supports clients with a cached AGY dispatcher', { timeout: 5000 }, async () => {
  const bridge = new BridgeToolServer([], { mode: 'deferred', dynamicTools: true });
  await bridge.start();
  const url = bridge.url;
  const headers = { Authorization: `Bearer ${bridge.token}`, 'Content-Type': 'application/json' };
  async function rpc(method: string, params = {}) {
    const response = await fetch(url, {
      method: 'POST', headers, body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params }),
    });
    return await response.json() as { result: { tools: { name: string }[] }; error?: { code: number } };
  }
  const tool = (name: string) => ({ name, description: name, parameters: { type: 'object' } });
  const payload = { content: [{ type: 'text' as const, text: 'done' }], isError: false };
  try {
    const cached = (await rpc('tools/list')).result.tools;
    assert.deepEqual(cached.map((t) => t.name), ['dsh_dispatch']);
    const dispatch = (name: string, arguments_json = '{}') => rpc('tools/call', {
      name: `mcp__dsh_bridge__${cached[0].name}`, arguments: { name, arguments_json }, _meta: { toolUseId: 'new' },
    });
    bridge.replaceTools([tool('old')]);
    const first = bridge.beginBatch({ expectedCallIds: ['old'] });
    const pending = rpc('tools/call', { name: 'old', _meta: { toolUseId: 'old' } });
    assert.equal((await first)[0].name, 'old');

    const second = bridge.beginBatch({ expectedCallIds: ['new'] });
    bridge.replaceTools([tool('ns.new/v2')]);
    assert.equal(bridge.isPendingCallAlive('old'), true);
    assert.equal((await rpc('tools/call', { name: 'old' })).error?.code, -32602);
    assert.equal((await dispatch('old')).error?.code, -32602);
    assert.equal((await dispatch('ns.new/v2', '[]')).error?.code, -32602);
    assert.equal((await dispatch('ns.new/v2', '{')).error?.code, -32602);
    const current = dispatch('ns.new/v2', '{ "path": "a" }');
    assert.deepEqual(await second, [{ id: 'new', name: 'ns.new/v2', arguments: '{"path":"a"}' }]);
    const listed = (await rpc('tools/list')).result.tools;
    assert.deepEqual(listed[0], cached[0]);
    assert.equal(listed.length, 2);
    assert.equal(bridge.resolveOriginalToolName(listed[1].name), 'ns.new/v2');
    bridge.replaceTools([]);
    assert.equal(bridge.resolveOriginalToolName(listed[1].name), undefined);
    assert.equal(bridge.resolveToolCall('new', payload), true);
    assert.equal(bridge.resolveToolCall('old', payload), true);
    assert.deepEqual((await current).result, payload);
    assert.deepEqual((await pending).result, payload);
  } finally {
    await bridge.stop();
  }
});

test('replaceTools never reassigns a cached alias and leaves dispatch opt-in', () => {
  const tool = (name: string) => ({ name, description: name, parameters: {} });
  const bridge = new BridgeToolServer([tool('a.b')]);
  assert.equal(bridge.resolveOriginalToolName('tool_0_a_b'), 'a.b');
  bridge.replaceTools([tool('added'), tool('a.b')]);
  assert.equal(bridge.resolveOriginalToolName('tool_0_a_b'), 'a.b');
  bridge.replaceTools([tool('a/b'), tool('added')]);
  assert.equal(bridge.resolveOriginalToolName('tool_0_a_b'), undefined);
  assert.equal(bridge.resolveOriginalToolName('dsh_dispatch'), undefined);
  assert.deepEqual(bridge.recordExternalCapture([
    { name: 'tool_0_a_b', arguments: {} },
    { id: 'ok', name: 'added', arguments: {} },
  ]), [{ id: 'ok', name: 'added', arguments: '{}' }]);
});

test('tool-result-format maps DSH tool results to Codex dynamicTools and MCP payloads', () => {
  const { specs, dynamicToOriginal } = buildCodexDynamicToolSpecs([
    { name: 'ns:read.file', description: 'Read file', parameters: { properties: { p: { type: 'string' } } } },
    { name: 'run_code', description: 'Run code', parameters: { type: 'object', properties: {} }, deferLoading: true },
  ]);
  assert.equal(specs.length, 2);
  assert.equal(specs[0].type, 'function');
  assert.equal(specs[0].inputSchema.type, 'object');
  assert.equal(dynamicToOriginal.get(specs[0].name), 'ns:read.file');
  assert.equal(specs[1].name, 'run_code');
  assert.equal(specs[1].deferLoading, true);

  const parsed = parseToolResultMessage({
    role: 'tool',
    source: { callId: 'call_42' },
    isError: false,
    content: [
      { type: 'text', text: 'Result OK' },
      { type: 'image', attachment: { id: 'img-1', mediaType: 'image/png' } },
    ],
  });
  assert.equal(parsed.callId, 'call_42');
  assert.equal(parsed.isError, false);
  assert.equal(parsed.text, 'Result OK');
  assert.equal(parsed.images.length, 1);

  const codexResp = toCodexDynamicToolResponse(parsed, [{ base64: 'QUJD', mediaType: 'image/png' }]);
  assert.deepEqual(codexResp, {
    contentItems: [
      { type: 'inputText', text: 'Result OK' },
      { type: 'inputImage', imageUrl: 'data:image/png;base64,QUJD' },
    ],
    success: true,
  });

  const mcpResp = toMcpToolResultPayload(parsed, [{ base64: 'QUJD', mediaType: 'image/png' }]);
  assert.deepEqual(mcpResp, {
    content: [
      { type: 'text', text: 'Result OK' },
      { type: 'image', data: 'QUJD', mimeType: 'image/png' },
    ],
    isError: false,
  });
});
