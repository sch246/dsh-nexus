import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { ConfigStore } from '../src/host/config-store.js';
import { createNexusHttpHandler } from '../src/host/http-api.js';
import { CliProviderRegistry, toResolvedModelInfo } from '../src/providers/cli-llm-adapter.js';
import { ProviderQuotaService } from '../src/providers/quota-service.js';
import type { LlmAdapterLike, LlmRuntimeLike } from '../src/providers/dsh-llm-types.js';
import {
  DEFAULT_PROVIDERS_CONFIG,
  type NexusQuotaResponse,
  type NexusStatusResponse,
  type SmokeTestResponse,
} from '../src/shared/types.js';

function createFakeLlmRuntime() {
  const registered = new Map<string, LlmAdapterLike>();
  const registerCalls: string[][] = [];
  const replaceCalls: string[][] = [];
  let disposed = false;

  const llm: LlmRuntimeLike = {
    registerAdapter(providers, adapter) {
      assert.ok(providers.length > 0, 'registerAdapter must never be called with empty providers');
      registerCalls.push([...providers]);
      for (const p of providers) {
        const info = adapter.providerInfo(p);
        assert.equal(info.id, p);
        assert.ok(info.name.length > 0);
        registered.set(p, adapter);
      }
      const handle = (() => {
        disposed = true;
        registered.clear();
      }) as ReturnType<LlmRuntimeLike['registerAdapter']>;
      handle.replace = (nextProviders: string[]) => {
        assert.equal(disposed, false);
        replaceCalls.push([...nextProviders]);
        registered.clear();
        for (const p of nextProviders) {
          registered.set(p, adapter);
        }
      };
      return handle;
    },
  };

  return { llm, registered, registerCalls, replaceCalls, isDisposed: () => disposed };
}

test('CliProviderRegistry gates availability, handles zero-installed startup, hot-swaps routes, and persists ConfigStore atomically', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-reg-'));
  try {
    const configPath = join(dir, 'dsh-nexus-providers.json');
    const store = new ConfigStore(configPath);
    const fakeLlm = createFakeLlmRuntime();

    let codexInstalled = false;
    let claudeInstalled = false;
    let agyInstalled = false;

    const registry = new CliProviderRegistry({
      llm: fakeLlm.llm,
      configStore: store,
      drivers: {
        probeCodex: async () =>
          codexInstalled
            ? {
                installed: true,
                version: 'codex 1.0.0',
                executable: '/usr/bin/codex',
                models: [{ id: 'gpt-5.4', name: 'GPT-5.4', reasoningEfforts: ['low', 'high'], defaultReasoningEffort: 'high' }],
              }
            : { installed: false, error: 'codex missing', models: [] },
        probeClaude: async () =>
          claudeInstalled
            ? {
                installed: true,
                version: 'claude 2.0.0',
                executable: '/usr/bin/claude',
                models: [{ id: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6' }],
              }
            : { installed: false, error: 'claude missing', models: [] },
        probeAgy: async () =>
          agyInstalled
            ? {
                installed: true,
                version: 'agy 1.7.0',
                executable: '/opt/agy',
                models: [{ id: 'gemini-3-pro', name: 'Gemini 3 Pro' }],
              }
            : { installed: false, error: 'agy missing', models: [] },
      },
    });

    // Zero installed at boot -> must NOT call registerAdapter([])
    await registry.initialize();
    assert.equal(fakeLlm.registerCalls.length, 0);
    assert.deepEqual(registry.getRegisteredProviders(), []);

    // Install codex & agy -> refresh() registers ['codex-cli', 'agy-cli']
    codexInstalled = true;
    agyInstalled = true;
    await registry.refresh();
    assert.deepEqual(fakeLlm.registerCalls, [['codex-cli', 'agy-cli']]);
    assert.deepEqual(registry.getRegisteredProviders(), ['codex-cli', 'agy-cli']);

    // Disable agy via updateConfig -> calls replace(['codex-cli']) and persists JSON
    const updatedCfg = structuredClone(DEFAULT_PROVIDERS_CONFIG);
    updatedCfg.providers.agy.enabled = false;
    updatedCfg.providers.codex.binPath = '/custom/codex';
    await registry.updateConfig(updatedCfg);

    assert.deepEqual(fakeLlm.replaceCalls.at(-1), ['codex-cli']);
    assert.deepEqual(registry.getRegisteredProviders(), ['codex-cli']);

    // Reload from disk verifies persistence
    const reloaded = await store.load();
    assert.equal(reloaded.providers.agy.enabled, false);
    assert.equal(reloaded.providers.codex.binPath, '/custom/codex');

    // Disable all -> replace([]) (legal on handle.replace)
    updatedCfg.providers.codex.enabled = false;
    await registry.updateConfig(updatedCfg);
    assert.deepEqual(fakeLlm.replaceCalls.at(-1), []);
    assert.deepEqual(registry.getRegisteredProviders(), []);

    registry.dispose();
    assert.equal(fakeLlm.isDisposed(), true);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('toResolvedModelInfo obeys DSH normalizeModelInfo invariants', () => {
  const info = toResolvedModelInfo('codex-cli', 'gpt-5.4', {
    id: 'gpt-5.4',
    name: '  ',
    contextWindow: -10,
    reasoningEffortOptions: [
      { id: 'low', name: '' },
      { id: 'low', name: 'Duplicate Low' },
      { id: 'xhigh' },
    ],
    defaultReasoningEffort: 'nonexistent-effort',
  });

  assert.equal(info.id, 'gpt-5.4');
  assert.equal(info.name, 'gpt-5.4');
  assert.equal(info.context?.contextWindow, 200_000);
  assert.deepEqual(info.reasoning?.efforts, [
    { id: 'low', name: 'Low' },
    { id: 'xhigh', name: 'XHigh' },
  ]);
  assert.equal(info.reasoning?.defaultEffort, undefined);
});

test('Host HTTP API serves status, config updates, refresh, smoke test, and 400 validation errors', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-http-'));
  try {
    const store = new ConfigStore(join(dir, 'config.json'));
    const fakeLlm = createFakeLlmRuntime();
    const registry = new CliProviderRegistry({
      llm: fakeLlm.llm,
      configStore: store,
      drivers: {
        probeCodex: async () => ({
          installed: true,
          version: 'codex 1.0',
          executable: 'codex',
          models: [{ id: 'gpt-5.4', name: 'GPT-5.4', isDefault: true }],
        }),
        probeClaude: async () => ({ installed: false, error: 'not found', models: [] }),
        probeAgy: async () => ({ installed: false, error: 'not found', models: [] }),
        runCodexTurn: async (_opts, _bin, _timeout, emitter) => {
          emitter.pushTextDelta('OK');
          emitter.finishStop();
        },
      },
    });
    await registry.initialize();

    const handler = createNexusHttpHandler(registry);
    const srv = createServer((req: IncomingMessage, res: ServerResponse) => {
      void handler(req, res);
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
    const addr = srv.address() as { port: number };
    const base = `http://127.0.0.1:${addr.port}/api/dsh-nexus`;

    try {
      const statusRes = await fetch(`${base}/status`);
      assert.equal(statusRes.status, 200);
      const statusJson = (await statusRes.json()) as NexusStatusResponse;
      assert.equal(statusJson.providers.find((p) => p.providerId === 'codex-cli')?.registered, true);

      const badCfg = await fetch(`${base}/config`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: '{invalid',
      });
      assert.equal(badCfg.status, 400);

      const testRes = await fetch(`${base}/test`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ providerId: 'codex-cli', model: 'gpt-5.4' }),
      });
      assert.equal(testRes.status, 200);
      const testJson = (await testRes.json()) as SmokeTestResponse;
      assert.equal(testJson.ok, true);
      assert.equal(testJson.replyPreview, 'OK');
    } finally {
      await new Promise<void>((resolve) => srv.close(() => resolve()));
      registry.dispose();
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('Host HTTP API serves GET /api/dsh-nexus/quota without blocking initialize/status and validates providerId', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-http-quota-'));
  try {
    const store = new ConfigStore(join(dir, 'config.json'));
    const fakeLlm = createFakeLlmRuntime();
    let agyQuotaCalls = 0;
    let codexQuotaCalls = 0;

    const quotaService = new ProviderQuotaService({
      runners: {
        runAgyUsage: async () => {
          agyQuotaCalls += 1;
          return {
            stdout: JSON.stringify({
              status: 'SUCCESS',
              command: {
                name: 'usage',
                data: {
                  groups: [
                    {
                      name: 'Gemini Models',
                      buckets: [
                        {
                          id: 'gemini-weekly',
                          name: 'Weekly Limit Remaining',
                          window: 'weekly',
                          remaining_fraction: agyQuotaCalls === 1 ? 0.4 : 0.9,
                          reset_time: '2026-12-13T02:06:31Z',
                        },
                      ],
                    },
                  ],
                },
              },
            }),
            stderr: '',
            exitCode: 0,
          };
        },
        runCodexAccountQuery: async () => {
          codexQuotaCalls += 1;
          return {
            accountResult: { account: { type: 'apiKey' }, requiresOpenaiAuth: false },
            rateLimitsResult: null,
          };
        },
      },
    });

    const registry = new CliProviderRegistry({
      llm: fakeLlm.llm,
      configStore: store,
      quotaService,
      drivers: {
        probeCodex: async () => ({
          installed: true,
          version: 'codex 1.0',
          executable: 'codex',
          models: [{ id: 'gpt-5.4', name: 'GPT-5.4', isDefault: true }],
        }),
        probeClaude: async () => ({ installed: true, version: 'claude 2.0', executable: 'claude', models: [] }),
        probeAgy: async () => ({ installed: true, version: 'agy 1.7', executable: 'agy', models: [] }),
      },
    });

    // initialize() must NOT invoke any quota queries
    await registry.initialize();
    assert.equal(agyQuotaCalls, 0);
    assert.equal(codexQuotaCalls, 0);

    const handler = createNexusHttpHandler(registry);
    const srv = createServer((req: IncomingMessage, res: ServerResponse) => {
      void handler(req, res);
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
    const addr = srv.address() as { port: number };
    const base = `http://127.0.0.1:${addr.port}/api/dsh-nexus`;

    try {
      // GET /status must NOT invoke quota queries
      const statusRes = await fetch(`${base}/status`);
      assert.equal(statusRes.status, 200);
      assert.equal(agyQuotaCalls, 0);
      assert.equal(codexQuotaCalls, 0);

      // Invalid providerId -> 400
      const badRes = await fetch(`${base}/quota?providerId=invalid-cli`);
      assert.equal(badRes.status, 400);

      // Single provider query + cache + refresh=1
      const agyRes1 = await fetch(`${base}/quota?providerId=agy-cli`);
      assert.equal(agyRes1.status, 200);
      const agyJson1 = (await agyRes1.json()) as NexusQuotaResponse;
      assert.equal(agyJson1.providers.length, 1);
      assert.equal(agyJson1.providers[0]!.status, 'ok');
      assert.equal(agyJson1.providers[0]!.groups[0]!.buckets[0]!.remainingPercent, 40);
      assert.equal(agyQuotaCalls, 1);

      const agyResCached = await fetch(`${base}/quota?providerId=agy-cli`);
      const agyJsonCached = (await agyResCached.json()) as NexusQuotaResponse;
      assert.equal(agyJsonCached.providers[0]!.cached, true);
      assert.equal(agyQuotaCalls, 1);

      const agyResRefreshed = await fetch(`${base}/quota?providerId=agy-cli&refresh=1`);
      const agyJsonRefreshed = (await agyResRefreshed.json()) as NexusQuotaResponse;
      assert.equal(agyJsonRefreshed.providers[0]!.groups[0]!.buckets[0]!.remainingPercent, 90);
      assert.equal(agyQuotaCalls, 2);

      // Record Claude observation and fetch all providers
      registry.recordClaudeRateLimitObservation({
        type: 'rate_limit_event',
        rate_limit_info: {
          rateLimitType: 'five_hour',
          utilization: 0.25,
        },
      });
      const allRes = await fetch(`${base}/quota`);
      assert.equal(allRes.status, 200);
      const allJson = (await allRes.json()) as NexusQuotaResponse;
      assert.equal(allJson.providers.length, 3);
      assert.equal(allJson.providers.find((p) => p.providerId === 'codex-cli')?.status, 'unsupported');
      assert.equal(allJson.providers.find((p) => p.providerId === 'claude-cli')?.status, 'ok');
      assert.equal(allJson.providers.find((p) => p.providerId === 'agy-cli')?.status, 'ok');

      // Updating Claude config clears stale Claude rate-limit observation
      const nextCfg = registry.getConfigSnapshot();
      nextCfg.providers.claude.binPath = '/custom/claude';
      await registry.updateConfig(nextCfg);
      const claudeAfterCfgRes = await fetch(`${base}/quota?providerId=claude-cli`);
      assert.equal(claudeAfterCfgRes.status, 200);
      const claudeAfterCfgJson = (await claudeAfterCfgRes.json()) as NexusQuotaResponse;
      assert.equal(claudeAfterCfgJson.providers[0]!.status, 'unavailable');
    } finally {
      await new Promise<void>((resolve) => srv.close(() => resolve()));
      registry.dispose();
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('CliProviderRegistry.dispatchTurn forwards onClaudeRateLimit to quotaService and disposeAsync clears observation', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-claude-ratelimit-'));
  try {
    const store = new ConfigStore(join(dir, 'config.json'));
    const fakeLlm = createFakeLlmRuntime();
    const quotaService = new ProviderQuotaService();
    const forwardedEvents: Record<string, unknown>[] = [];
    const rateLimitPayload = {
      type: 'rate_limit_event',
      session_id: 'claude-sess-1',
      rate_limit_info: {
        rateLimitType: 'five_hour',
        utilization: 0.25,
        resetsAt: 1_800_000_000,
      },
    };

    const registry = new CliProviderRegistry({
      llm: fakeLlm.llm,
      configStore: store,
      quotaService,
      onClaudeRateLimit: (event) => {
        forwardedEvents.push(event);
      },
      drivers: {
        probeCodex: async () => ({ installed: false, executable: 'codex', models: [] }),
        probeClaude: async () => ({
          installed: true,
          version: 'claude 2.0',
          executable: 'claude',
          models: [{ id: 'sonnet', name: 'Claude Sonnet', isDefault: true }],
        }),
        probeAgy: async () => ({ installed: false, executable: 'agy', models: [] }),
        runClaudeTurn: async (_options, _binPath, _timeoutMs, emitter, turnContext) => {
          turnContext?.onClaudeRateLimit?.(rateLimitPayload);
          emitter.pushTextDelta('OK');
          emitter.finishStop();
        },
      },
    });

    await registry.initialize();

    const initialQuota = await registry.getQuota('claude-cli');
    assert.equal(initialQuota.providers[0]!.status, 'unavailable');

    const claudeAdapter = fakeLlm.registered.get('claude-cli');
    assert.ok(claudeAdapter);
    const stream = claudeAdapter.stream({
      provider: 'claude-cli',
      model: 'sonnet',
      messages: [{ role: 'user', content: 'hi' }],
    });
    for await (const _chunk of stream) {
      // drain
    }

    assert.equal(forwardedEvents.length, 1);
    assert.deepEqual(forwardedEvents[0], rateLimitPayload);

    const updatedQuota = await registry.getQuota('claude-cli');
    assert.equal(updatedQuota.providers[0]!.status, 'ok');
    assert.equal(updatedQuota.providers[0]!.groups[0]!.buckets[0]!.id, 'five_hour');
    assert.equal(updatedQuota.providers[0]!.groups[0]!.buckets[0]!.remainingPercent, 75);

    await registry.disposeAsync();
    const afterDispose = await quotaService.getProviderQuota('claude');
    assert.equal(afterDispose.status, 'unavailable');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
