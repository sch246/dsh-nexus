import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PassThrough } from 'node:stream';
import test from 'node:test';
import { LineRpcChannel } from '../src/cli/line-rpc.js';
import {
  ProviderQuotaService,
  executeAgyUsageCli,
  executeCodexAccountQuery,
  parseAgyUsagePayload,
  parseClaudeRateLimitObservation,
  parseCodexAccountQuota,
  sanitizeQuotaErrorMessage,
} from '../src/providers/quota-service.js';

test('parseAgyUsagePayload parses grouped buckets, omits empty reset_time, sorts windows, and handles auth_required', () => {
  const payload = {
    status: 'SUCCESS',
    command: {
      name: 'usage',
      data: {
        description: 'Usage summary',
        groups: [
          {
            name: 'Gemini Models',
            description: 'Gemini family quota',
            buckets: [
              {
                id: 'gemini-weekly',
                name: 'Weekly Limit Remaining',
                window: 'weekly',
                remaining_fraction: 0.2815,
                reset_time: '2026-12-13T02:06:31Z',
              },
              {
                id: 'gemini-5h',
                name: '5h Burst Remaining',
                window: '5h',
                remaining_fraction: 1,
                reset_time: '',
              },
            ],
          },
        ],
      },
    },
  };

  const snap = parseAgyUsagePayload(JSON.stringify(payload), '', 0, 1_700_000_000_000);
  assert.equal(snap.providerId, 'agy-cli');
  assert.equal(snap.status, 'ok');
  assert.equal(snap.groups.length, 1);
  assert.equal(snap.groups[0]!.name, 'Gemini Models');
  assert.equal(snap.groups[0]!.buckets.length, 2);

  // Shorter window (5h) comes before weekly
  const first = snap.groups[0]!.buckets[0]!;
  assert.equal(first.id, 'gemini-5h');
  assert.equal(first.remainingPercent, 100);
  assert.equal(first.usedPercent, 0);
  assert.equal(first.windowDurationMins, 300);
  assert.equal(first.resetTime, undefined);
  assert.equal(first.resetsAtMs, undefined);

  const second = snap.groups[0]!.buckets[1]!;
  assert.equal(second.id, 'gemini-weekly');
  assert.equal(second.remainingPercent, 28.15);
  assert.equal(second.usedPercent, 71.85);
  assert.equal(second.windowDurationMins, 10_080);
  assert.equal(second.resetTime, '2026-12-13T02:06:31.000Z');
  assert.equal(second.resetsAtMs, Date.parse('2026-12-13T02:06:31Z'));

  const authSnap = parseAgyUsagePayload('', 'Error: authentication required', 1, 1_700_000_000_000);
  assert.equal(authSnap.status, 'auth_required');
  assert.equal(authSnap.groups.length, 0);
});

test('ProviderQuotaService enforces 60s cache, in-flight dedup, forceRefresh bust, BROWSER=/usr/bin/false, and error non-caching', async () => {
  let fakeNow = 1_700_000_000_000;
  let calls = 0;
  let seenBrowserEnv: string | undefined;
  let seenCustomEnv: string | undefined;
  let shouldFail = false;

  let releaseInFlight!: () => void;
  let blockFirst = true;

  const service = new ProviderQuotaService({
    cacheTtlMs: 60_000,
    now: () => fakeNow,
    runners: {
      runAgyUsage: async (_cmd, env) => {
        calls += 1;
        seenBrowserEnv = env.BROWSER;
        seenCustomEnv = env.CUSTOM_FLAG;
        if (blockFirst) {
          blockFirst = false;
          await new Promise<void>((resolve) => {
            releaseInFlight = resolve;
          });
        }
        if (shouldFail) {
          throw new Error('temporary timeout');
        }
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
                        remaining_fraction: calls === 1 ? 0.5 : 0.75,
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
    },
  });

  // Concurrent requests coalesce into 1 CLI invocation
  const target = { envJson: '{"CUSTOM_FLAG":"ok"}' };
  const p1 = service.getProviderQuota('agy', target);
  const p2 = service.getProviderQuota('agy', target);
  releaseInFlight();
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(calls, 1);
  assert.equal(seenBrowserEnv, '/usr/bin/false');
  assert.equal(seenCustomEnv, 'ok');
  assert.equal(r1.status, 'ok');
  assert.equal(r1.groups[0]!.buckets[0]!.remainingPercent, 50);
  assert.equal(r2.groups[0]!.buckets[0]!.remainingPercent, 50);

  // Within 60s TTL -> hits memory cache
  fakeNow += 30_000;
  const cachedRes = await service.getProviderQuota('agy', target);
  assert.equal(calls, 1);
  assert.equal(cachedRes.cached, true);
  assert.equal(cachedRes.groups[0]!.buckets[0]!.remainingPercent, 50);

  // forceRefresh busts cache immediately
  const forcedRes = await service.getProviderQuota('agy', target, { forceRefresh: true });
  assert.equal(calls, 2);
  assert.equal(forcedRes.cached, false);
  assert.equal(forcedRes.groups[0]!.buckets[0]!.remainingPercent, 75);

  // Beyond 60s TTL -> refreshes automatically
  fakeNow += 61_000;
  const expiredRes = await service.getProviderQuota('agy', target);
  assert.equal(calls, 3);
  assert.equal(expiredRes.cached, false);

  // Transient error does not poison cache for 60s
  fakeNow += 61_000;
  shouldFail = true;
  const errRes = await service.getProviderQuota('agy', target);
  assert.equal(errRes.status, 'error');
  assert.equal(calls, 4);

  shouldFail = false;
  const recovered = await service.getProviderQuota('agy', target);
  assert.equal(recovered.status, 'ok');
  assert.equal(calls, 5);
});

test('parseCodexAccountQuota handles chatgpt multi-limit buckets, apiKey unsupported downgrade, and auth_required', () => {
  // 1. chatgpt account with default + extra metered bucket + credits
  const chatgptSnap = parseCodexAccountQuota(
    {
      account: { type: 'chatgpt', planType: 'Pro' },
      requiresOpenaiAuth: false,
    },
    {
      rateLimits: {
        limitId: 'codex',
        limitName: 'Codex',
        credits: { hasCredits: true, balance: '42.50' },
        primary: {
          usedPercent: 32.5,
          windowDurationMins: 300,
          resetsAt: 1_797_120_000,
        },
        secondary: {
          usedPercent: 80,
          windowDurationMins: 10_080,
          resetsAt: 1_797_500_000,
        },
      },
      rateLimitsByLimitId: {
        codex: {
          limitId: 'codex',
          limitName: 'Codex',
        },
        spark: {
          limitId: 'spark',
          limitName: 'Spark Pool',
          primary: {
            usedPercent: 10,
            windowDurationMins: 1_440,
            resetsAt: 1_797_200_000,
          },
        },
      },
    },
    1_700_000_000_000,
  );

  assert.equal(chatgptSnap.providerId, 'codex-cli');
  assert.equal(chatgptSnap.status, 'ok');
  assert.equal(chatgptSnap.authType, 'chatgpt');
  assert.equal(chatgptSnap.plan, 'Pro');
  assert.deepEqual(chatgptSnap.credits, { hasCredits: true, balance: '42.50' });
  assert.equal(chatgptSnap.groups.length, 2);

  assert.equal(chatgptSnap.groups[0]!.name, 'Codex');
  assert.equal(chatgptSnap.groups[0]!.buckets.length, 2);
  assert.equal(chatgptSnap.groups[0]!.buckets[0]!.usedPercent, 32.5);
  assert.equal(chatgptSnap.groups[0]!.buckets[0]!.remainingPercent, 67.5);
  assert.equal(chatgptSnap.groups[0]!.buckets[0]!.window, '5h');
  assert.equal(chatgptSnap.groups[0]!.buckets[0]!.resetsAtMs, 1_797_120_000 * 1000);

  assert.equal(chatgptSnap.groups[0]!.buckets[1]!.usedPercent, 80);
  assert.equal(chatgptSnap.groups[0]!.buckets[1]!.remainingPercent, 20);
  assert.equal(chatgptSnap.groups[0]!.buckets[1]!.window, 'weekly');

  assert.equal(chatgptSnap.groups[1]!.name, 'Spark Pool');
  assert.equal(chatgptSnap.groups[1]!.buckets.length, 1);
  assert.equal(chatgptSnap.groups[1]!.buckets[0]!.remainingPercent, 90);

  // 2. apiKey mode degrades gracefully to unsupported
  const apiKeySnap = parseCodexAccountQuota(
    { account: { type: 'apiKey' }, requiresOpenaiAuth: false },
    null,
    1_700_000_000_000,
  );
  assert.equal(apiKeySnap.status, 'unsupported');
  assert.equal(apiKeySnap.authType, 'apiKey');
  assert.match(apiKeySnap.message ?? '', /API key/i);
  assert.equal(apiKeySnap.groups.length, 0);

  // 3. unauthenticated
  const unauthSnap = parseCodexAccountQuota(
    { account: null, requiresOpenaiAuth: true },
    null,
    1_700_000_000_000,
  );
  assert.equal(unauthSnap.status, 'auth_required');
});

test('executeCodexAccountQuery skips account/rateLimits/read for apiKey accounts and calls it for chatgpt accounts', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-codex-quota-'));
  try {
    const fakeScript = join(dir, 'fake-codex.mjs');
    await writeFile(
      fakeScript,
      `
import { createInterface } from 'node:readline';
const mode = process.env.FAKE_CODEX_AUTH_MODE || 'apiKey';
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === 'initialize') {
    process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { userAgent: 'fake' } }) + '\\n');
    return;
  }
  if (msg.method === 'account/read') {
    const account = mode === 'chatgpt' ? { type: 'chatgpt', planType: 'Plus' } : { type: 'apiKey' };
    process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { account, requiresOpenaiAuth: false } }) + '\\n');
    return;
  }
  if (msg.method === 'account/rateLimits/read') {
    if (mode !== 'chatgpt') {
      process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: msg.id, error: { code: -32600, message: 'chatgpt auth required' } }) + '\\n');
      return;
    }
    process.stdout.write(JSON.stringify({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        rateLimits: {
          limitId: 'codex',
          primary: { usedPercent: 25, windowDurationMins: 300, resetsAt: 1797120000 }
        }
      }
    }) + '\\n');
  }
});
`.trimStart(),
      'utf8',
    );

    const runnerWrapper = join(dir, 'fake-codex-bin.sh');
    await writeFile(
      runnerWrapper,
      `#!/usr/bin/env sh\nexec "${process.execPath}" "${fakeScript}" "$@"\n`,
      { mode: 0o755 },
    );

    const apiKeyQuery = await executeCodexAccountQuery(
      runnerWrapper,
      { ...process.env, FAKE_CODEX_AUTH_MODE: 'apiKey' },
      5_000,
    );
    assert.equal(apiKeyQuery.rateLimitsResult, null);
    const apiKeySnap = parseCodexAccountQuota(apiKeyQuery.accountResult, apiKeyQuery.rateLimitsResult);
    assert.equal(apiKeySnap.status, 'unsupported');

    const chatgptQuery = await executeCodexAccountQuery(
      runnerWrapper,
      { ...process.env, FAKE_CODEX_AUTH_MODE: 'chatgpt' },
      5_000,
    );
    assert.notEqual(chatgptQuery.rateLimitsResult, null);
    const chatgptSnap = parseCodexAccountQuota(chatgptQuery.accountResult, chatgptQuery.rateLimitsResult);
    assert.equal(chatgptSnap.status, 'ok');
    assert.equal(chatgptSnap.plan, 'Plus');
    assert.equal(chatgptSnap.groups[0]!.buckets[0]!.remainingPercent, 75);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('executeAgyUsageCli injects BROWSER=/usr/bin/false and collects JSON output cleanly', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-agy-quota-'));
  try {
    const fakeAgy = join(dir, 'fake-agy.sh');
    await writeFile(
      fakeAgy,
      `#!/usr/bin/env sh
if [ "$1" = "usage" ] && [ "$2" = "--json" ]; then
  printf '{"status":"SUCCESS","command":{"name":"usage","data":{"groups":[{"name":"Test","buckets":[{"id":"b1","name":"Window","window":"daily","remaining_fraction":0.6}]}]}},"browser":"%s"}\\n' "$BROWSER"
  exit 0
fi
exit 1
`,
      { mode: 0o755 },
    );

    const res = await executeAgyUsageCli(fakeAgy, { ...process.env, BROWSER: '/usr/bin/open' }, 5_000);
    assert.equal(res.exitCode, 0);
    const parsedJson = JSON.parse(res.stdout) as { browser: string };
    assert.equal(parsedJson.browser, '/usr/bin/false');

    const snap = parseAgyUsagePayload(res.stdout, res.stderr, res.exitCode);
    assert.equal(snap.status, 'ok');
    assert.equal(snap.groups[0]!.buckets[0]!.remainingPercent, 60);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('ProviderQuotaService returns unavailable for Claude by default and stores in-stream rate limit observations', async () => {
  const service = new ProviderQuotaService({ now: () => 1_700_000_000_000 });

  const initial = await service.getProviderQuota('claude');
  assert.equal(initial.providerId, 'claude-cli');
  assert.equal(initial.status, 'unavailable');
  assert.match(initial.message ?? '', /\/usage/);
  assert.equal(initial.groups.length, 0);

  const recorded = service.recordClaudeRateLimitObservation({
    observedAt: 1_700_000_123_000,
    unifiedWindows: [
      {
        id: 'five_hour',
        window: '5h',
        utilization: 0.42,
        resetsAt: 1_797_120_000,
      },
      {
        id: 'seven_day',
        window: 'weekly',
        usedPercent: 15,
        resetsAt: '2026-12-15T00:00:00Z',
      },
    ],
  });
  assert.equal(recorded.status, 'ok');
  assert.equal(recorded.fetchedAt, 1_700_000_123_000);
  assert.equal(recorded.groups[0]!.buckets.length, 2);
  assert.equal(recorded.groups[0]!.buckets[0]!.usedPercent, 42);
  assert.equal(recorded.groups[0]!.buckets[0]!.remainingPercent, 58);
  assert.equal(recorded.groups[0]!.buckets[0]!.resetsAtMs, 1_797_120_000 * 1000);
  assert.equal(recorded.groups[0]!.buckets[1]!.remainingPercent, 85);

  const fetched = await service.getProviderQuota('claude');
  assert.equal(fetched.status, 'ok');
  assert.equal(fetched.cached, true);
  assert.equal(fetched.groups[0]!.buckets[0]!.remainingPercent, 58);
});

test('LineRpcChannel ignores non-object JSON primitives (null, number, array) without crashing', async () => {
  const stdout = new PassThrough();
  const stdin = new PassThrough();
  const receivedMessages: unknown[] = [];
  const parseErrors: string[] = [];

  const rpc = new LineRpcChannel(
    stdout,
    stdin,
    (msg) => receivedMessages.push(msg),
    (_err, raw) => parseErrors.push(raw),
  );

  try {
    const reqPromise = rpc.request<{ ok: boolean }>('account/read', {}, 2_000);
    // Feed valid JSON non-object lines before the real JSON-RPC response
    stdout.write('null\n');
    stdout.write('123\n');
    stdout.write('[]\n');
    stdout.write('"plain-string"\n');
    stdout.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'notify/ping', params: { ok: true } })}\n`);
    stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: 1, result: { ok: true } })}\n`);

    const result = await reqPromise;
    assert.deepEqual(result, { ok: true });
    assert.equal(parseErrors.length, 0);
    assert.equal(receivedMessages.length, 1);
  } finally {
    rpc.close();
    stdout.destroy();
    stdin.destroy();
  }
});

test('ProviderQuotaService prevents stale in-flight query from overwriting forceRefresh cache and isolates signatures', async () => {
  const makeAgyStdout = (fraction: number) =>
    JSON.stringify({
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
                  remaining_fraction: fraction,
                },
              ],
            },
          ],
        },
      },
    });

  let callIndex = 0;
  const resolvers: Array<() => void> = [];
  const fractions = [0.2, 0.8, 0.95, 0.35];

  const service = new ProviderQuotaService({
    cacheTtlMs: 60_000,
    now: () => 1_700_000_000_000,
    runners: {
      runAgyUsage: async () => {
        const idx = callIndex;
        callIndex += 1;
        await new Promise<void>((resolve) => {
          resolvers[idx] = resolve;
        });
        return {
          stdout: makeAgyStdout(fractions[idx]!),
          stderr: '',
          exitCode: 0,
        };
      },
    },
  });

  const targetA = { binPath: '/bin/agy-a' };
  const targetB = { binPath: '/bin/agy-b' };

  // 1. Normal query A is in-flight (will return 20%)
  const queryA = service.getProviderQuota('agy', targetA);
  // 2. Force refresh B starts while A is still in-flight (will return 80%)
  const forceB = service.getProviderQuota('agy', targetA, { forceRefresh: true });
  // 3. Another normal query C for the same config reuses in-flight forceRefresh B
  const queryC = service.getProviderQuota('agy', targetA);

  assert.equal(callIndex, 2);

  // Force refresh B settles first (80%)
  resolvers[1]!();
  const [resB, resC] = await Promise.all([forceB, queryC]);
  assert.equal(resB.groups[0]!.buckets[0]!.remainingPercent, 80);
  assert.equal(resC.groups[0]!.buckets[0]!.remainingPercent, 80);

  // Stale normal query A settles later (20%) — must NOT overwrite cache
  resolvers[0]!();
  const resA = await queryA;
  assert.equal(resA.groups[0]!.buckets[0]!.remainingPercent, 20);

  // Subsequent cache read must still see 80%
  const cachedAfterRace = await service.getProviderQuota('agy', targetA);
  assert.equal(cachedAfterRace.cached, true);
  assert.equal(cachedAfterRace.groups[0]!.buckets[0]!.remainingPercent, 80);
  assert.equal(callIndex, 2);

  // 4. Even with valid cache (80%), a normal query while forceRefresh E is in-flight reuses E (95%)
  const forceE = service.getProviderQuota('agy', targetA, { forceRefresh: true });
  const queryF = service.getProviderQuota('agy', targetA);
  assert.equal(callIndex, 3);
  resolvers[2]!();
  const [resE, resF] = await Promise.all([forceE, queryF]);
  assert.equal(resE.groups[0]!.buckets[0]!.remainingPercent, 95);
  assert.equal(resF.groups[0]!.buckets[0]!.remainingPercent, 95);

  // 5. Different config signature has its own isolated cache slot
  const queryOther = service.getProviderQuota('agy', targetB);
  assert.equal(callIndex, 4);
  resolvers[3]!();
  const resOther = await queryOther;
  assert.equal(resOther.groups[0]!.buckets[0]!.remainingPercent, 35);

  const cachedA = await service.getProviderQuota('agy', targetA);
  const cachedB = await service.getProviderQuota('agy', targetB);
  assert.equal(cachedA.cached, true);
  assert.equal(cachedA.groups[0]!.buckets[0]!.remainingPercent, 95);
  assert.equal(cachedB.cached, true);
  assert.equal(cachedB.groups[0]!.buckets[0]!.remainingPercent, 35);
  assert.equal(callIndex, 4);
});

test('parseAgyUsagePayload rejects non-zero exit code, signal termination, non-usage JSON, and redacts credentials', async () => {
  const validUsageStdout = JSON.stringify({
    status: 'SUCCESS',
    command: {
      name: 'usage',
      data: {
        groups: [
          {
            name: 'Gemini Models',
            buckets: [{ id: 'b1', window: '5h', remaining_fraction: 0.7 }],
          },
        ],
      },
    },
  });

  // Exit code 1 must NOT be marked ok even when stdout has bucket JSON
  const nonZero = parseAgyUsagePayload(
    validUsageStdout,
    'request failed: Authorization: Bearer eyJhbGciOi.secret.tok via http://alice:topsecret@proxy.example.com:8080?api_key=my_api_key_123&token=tok_456',
    1,
    1_700_000_000_000,
    null,
  );
  assert.equal(nonZero.status, 'error');
  assert.equal(nonZero.groups.length, 0);
  assert.doesNotMatch(nonZero.message ?? '', /eyJhbGciOi|topsecret|my_api_key_123|tok_456/);
  assert.match(nonZero.message ?? '', /Bearer \[REDACTED\]/);
  assert.match(nonZero.message ?? '', /http:\/\/\[REDACTED\]@proxy\.example\.com:8080/);
  assert.match(nonZero.message ?? '', /api_key=\[REDACTED\]/);
  assert.match(nonZero.message ?? '', /token=\[REDACTED\]/);

  // Signal termination (code=null, signal='SIGTERM') must NOT be treated as exitCode 0
  const signaled = parseAgyUsagePayload(validUsageStdout, '', null, 1_700_000_000_000, 'SIGTERM');
  assert.equal(signaled.status, 'error');
  assert.equal(signaled.groups.length, 0);
  assert.match(signaled.message ?? '', /SIGTERM/);

  // Stray top-level groups JSON without command.data.groups must NOT be marked ok
  const nonUsageJson = parseAgyUsagePayload(
    JSON.stringify({ groups: [{ name: 'Log', buckets: [{ id: 'x', remaining_fraction: 0.5 }] }] }),
    '',
    0,
    1_700_000_000_000,
  );
  assert.equal(nonUsageJson.status, 'unavailable');
  assert.equal(nonUsageJson.groups.length, 0);

  // Overlong stderr is truncated within 300 chars and JSON-quoted secrets are redacted
  const longMessage = sanitizeQuotaErrorMessage(`fatal: ${'x'.repeat(500)} token=secret_val`);
  assert.ok(longMessage.length <= 300);
  assert.doesNotMatch(longMessage, /secret_val/);

  const jsonSecretMsg = sanitizeQuotaErrorMessage(
    '{"error":"denied","access_token":"tok_json_secret_999","password":"pw_json_secret_888"}',
  );
  assert.doesNotMatch(jsonSecretMsg, /tok_json_secret_999|pw_json_secret_888/);
  assert.match(jsonSecretMsg, /"access_token":\[REDACTED\]/);
  assert.match(jsonSecretMsg, /"password":\[REDACTED\]/);

  // Non-zero, signaled, and auth_required failures must NOT be cached by ProviderQuotaService
  let calls = 0;
  const service = new ProviderQuotaService({
    cacheTtlMs: 60_000,
    runners: {
      runAgyUsage: async () => {
        calls += 1;
        if (calls === 1) {
          return { stdout: validUsageStdout, stderr: 'boom', exitCode: 1, signal: null };
        }
        if (calls === 2) {
          return { stdout: validUsageStdout, stderr: '', exitCode: null, signal: 'SIGTERM' };
        }
        if (calls === 3) {
          return { stdout: '', stderr: 'Error: authentication required', exitCode: 1, signal: null };
        }
        return { stdout: validUsageStdout, stderr: '', exitCode: 0, signal: null };
      },
    },
  });

  const first = await service.getProviderQuota('agy');
  assert.equal(first.status, 'error');
  const second = await service.getProviderQuota('agy');
  assert.equal(second.status, 'error');
  const third = await service.getProviderQuota('agy');
  assert.equal(third.status, 'auth_required');
  const fourth = await service.getProviderQuota('agy');
  assert.equal(fourth.status, 'ok');
  assert.equal(calls, 4);
});

test('executeAgyUsageCli destroys stdio pipes cleanly on timeout without hanging', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-test-agy-timeout-'));
  try {
    const slowAgy = join(dir, 'slow-agy.sh');
    await writeFile(
      slowAgy,
      `#!/usr/bin/env sh
sleep 5
`,
      { mode: 0o755 },
    );

    const start = Date.now();
    await assert.rejects(
      () => executeAgyUsageCli(slowAgy, { ...process.env }, 150),
      /查询超时/,
    );
    assert.ok(Date.now() - start < 2_500, 'timeout cleanup should return promptly');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('parseClaudeRateLimitObservation supports nested rate_limit_info and rejects out-of-order older observations', async () => {
  const nestedSnap = parseClaudeRateLimitObservation(
    {
      type: 'rate_limit_event',
      session_id: 'sess-123',
      observedAt: 1_700_000_200_000,
      rate_limit_info: {
        status: 'allowed_warning',
        utilization: 0.82,
        resetsAt: 1_799_999_999,
        rateLimitType: 'five_hour',
      },
    },
    1_700_000_000_000,
  );
  assert.equal(nestedSnap.status, 'ok');
  assert.equal(nestedSnap.fetchedAt, 1_700_000_200_000);
  assert.equal(nestedSnap.groups.length, 1);
  assert.equal(nestedSnap.groups[0]!.buckets[0]!.id, 'five_hour');
  assert.equal(nestedSnap.groups[0]!.buckets[0]!.windowDurationMins, 300);
  assert.equal(nestedSnap.groups[0]!.buckets[0]!.usedPercent, 82);
  assert.equal(nestedSnap.groups[0]!.buckets[0]!.remainingPercent, 18);
  assert.equal(nestedSnap.groups[0]!.buckets[0]!.resetsAtMs, 1_799_999_999 * 1000);

  const service = new ProviderQuotaService({ now: () => 1_700_000_250_000 });
  service.recordClaudeRateLimitObservation({
    type: 'rate_limit_event',
    observedAt: 1_700_000_200_000,
    rate_limit_info: {
      utilization: 0.82,
      rateLimitType: 'five_hour',
    },
  });

  // Out-of-order older event must NOT overwrite newer observation
  const ignored = service.recordClaudeRateLimitObservation({
    type: 'rate_limit_event',
    observedAt: 1_700_000_100_000,
    rate_limit_info: {
      utilization: 0.1,
      rateLimitType: 'five_hour',
    },
  });
  assert.equal(ignored.fetchedAt, 1_700_000_200_000);
  assert.equal(ignored.groups[0]!.buckets[0]!.remainingPercent, 18);

  const current = await service.getProviderQuota('claude');
  assert.equal(current.fetchedAt, 1_700_000_200_000);
  assert.equal(current.groups[0]!.buckets[0]!.remainingPercent, 18);

  // Newer observation updates normally
  service.recordClaudeRateLimitObservation({
    type: 'rate_limit_event',
    observedAt: 1_700_000_300_000,
    rate_limit_info: {
      utilization: 0.5,
      rateLimitType: 'seven_day',
    },
  });
  const updated = await service.getProviderQuota('claude');
  assert.equal(updated.fetchedAt, 1_700_000_300_000);
  assert.equal(updated.groups[0]!.buckets[0]!.remainingPercent, 50);
});
