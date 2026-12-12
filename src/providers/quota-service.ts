import { tmpdir } from 'node:os';
import type { Readable } from 'node:stream';
import { spawnCli } from '../cli/cli-spawn.js';
import { LineRpcChannel, TailRingBuffer } from '../cli/line-rpc.js';
import {
  getCatalogEntryByKind,
  parseEnvJsonOverride,
  type ClaudeRateLimitObservation,
  type CliKind,
  type ProviderQuotaSnapshot,
  type QuotaBucket,
  type QuotaCreditsInfo,
  type QuotaGroup,
} from '../shared/types.js';
import { resolveAgyCommand } from './agy-driver.js';
import { resolveCodexCommand } from './codex-driver.js';
import { asRecord, pickPositiveInt, pickStr, terminateChildProcess } from './driver-types.js';

export const DEFAULT_QUOTA_CACHE_TTL_MS = 60_000;
export const DEFAULT_AGY_QUOTA_TIMEOUT_MS = 25_000;
export const DEFAULT_CODEX_QUOTA_TIMEOUT_MS = 15_000;

const MAX_USAGE_STDOUT_BYTES = 512 * 1024;
const MAX_USAGE_STDERR_BYTES = 64 * 1024;
const MAX_ERROR_SUMMARY_LENGTH = 300;
const AUTH_ERROR_RE =
  /authentication required|not logged in|not signed in|auth_required|unauthorized|invalid_grant|sign in|login required/i;

export interface AgyUsageExecResult {
  readonly stdout: string;
  readonly stderr: string;
  readonly exitCode?: number | null;
  readonly signal?: NodeJS.Signals | null;
}

export interface CodexAccountQueryResult {
  readonly accountResult: unknown;
  readonly rateLimitsResult: unknown | null;
}

export interface QuotaCommandRunners {
  runAgyUsage(command: string, env: NodeJS.ProcessEnv, timeoutMs: number): Promise<AgyUsageExecResult>;
  runCodexAccountQuery(command: string, env: NodeJS.ProcessEnv, timeoutMs: number): Promise<CodexAccountQueryResult>;
}

export interface QuotaQueryTarget {
  readonly binPath?: string;
  readonly envJson?: string;
}

export interface ProviderQuotaServiceOptions {
  readonly runners?: Partial<QuotaCommandRunners>;
  readonly cacheTtlMs?: number;
  readonly agyTimeoutMs?: number;
  readonly codexTimeoutMs?: number;
  readonly now?: () => number;
}

interface CachedQuotaEntry {
  readonly kind: CliKind;
  readonly signature: string;
  readonly storedAt: number;
  readonly snapshot: ProviderQuotaSnapshot;
}

interface InFlightQuotaEntry {
  readonly kind: CliKind;
  readonly forceRefresh: boolean;
  readonly generation: number;
  readonly promise: Promise<ProviderQuotaSnapshot>;
}

const DEFAULT_RUNNERS: QuotaCommandRunners = {
  runAgyUsage: executeAgyUsageCli,
  runCodexAccountQuery: executeCodexAccountQuery,
};

export class ProviderQuotaService {
  private readonly runners: QuotaCommandRunners;
  private readonly cacheTtlMs: number;
  private readonly agyTimeoutMs: number;
  private readonly codexTimeoutMs: number;
  private readonly now: () => number;

  private nextGeneration = 0;
  private readonly cache = new Map<string, CachedQuotaEntry>();
  private readonly latestGeneration = new Map<string, number>();
  private readonly kindInvalidatedAt = new Map<CliKind, number>();
  private readonly inFlight = new Map<string, InFlightQuotaEntry>();
  private claudeObservation: ProviderQuotaSnapshot | undefined;

  constructor(options: ProviderQuotaServiceOptions = {}) {
    this.runners = { ...DEFAULT_RUNNERS, ...options.runners };
    this.cacheTtlMs = options.cacheTtlMs ?? DEFAULT_QUOTA_CACHE_TTL_MS;
    this.agyTimeoutMs = options.agyTimeoutMs ?? DEFAULT_AGY_QUOTA_TIMEOUT_MS;
    this.codexTimeoutMs = options.codexTimeoutMs ?? DEFAULT_CODEX_QUOTA_TIMEOUT_MS;
    this.now = options.now ?? (() => Date.now());
  }

  recordClaudeRateLimitObservation(observation: ClaudeRateLimitObservation): ProviderQuotaSnapshot {
    const snapshot = parseClaudeRateLimitObservation(observation, this.now());
    if (this.claudeObservation && snapshot.fetchedAt < this.claudeObservation.fetchedAt) {
      return cloneSnapshot(this.claudeObservation);
    }
    this.claudeObservation = snapshot;
    return cloneSnapshot(snapshot);
  }

  clearClaudeObservation(): void {
    this.claudeObservation = undefined;
  }

  clearCache(kind?: CliKind): void {
    const invalidatedAt = ++this.nextGeneration;
    if (kind) {
      this.kindInvalidatedAt.set(kind, invalidatedAt);
      for (const [key, entry] of this.cache) {
        if (entry.kind === kind) {
          this.cache.delete(key);
        }
      }
      for (const [key, entry] of this.inFlight) {
        if (entry.kind === kind) {
          this.inFlight.delete(key);
        }
      }
      return;
    }
    this.kindInvalidatedAt.set('codex', invalidatedAt);
    this.kindInvalidatedAt.set('claude', invalidatedAt);
    this.kindInvalidatedAt.set('agy', invalidatedAt);
    this.cache.clear();
    this.inFlight.clear();
  }

  async getProviderQuota(
    kind: CliKind,
    target: QuotaQueryTarget = {},
    options: { forceRefresh?: boolean } = {},
  ): Promise<ProviderQuotaSnapshot> {
    if (kind === 'claude') {
      return this.getClaudeQuotaSnapshot();
    }

    const forceRefresh = Boolean(options.forceRefresh);
    const signature = signatureForTarget(kind, target);
    const cacheKey = `${kind}:${signature}`;

    if (!forceRefresh) {
      const existing = this.inFlight.get(cacheKey);
      if (existing?.forceRefresh) {
        return cloneSnapshot(await existing.promise);
      }

      const cached = this.cache.get(cacheKey);
      if (cached && this.now() - cached.storedAt < this.cacheTtlMs) {
        return {
          ...cloneSnapshot(cached.snapshot),
          cached: true,
        };
      }

      if (existing) {
        return cloneSnapshot(await existing.promise);
      }
    } else {
      const existing = this.inFlight.get(cacheKey);
      if (existing?.forceRefresh) {
        return cloneSnapshot(await existing.promise);
      }
    }

    const generation = ++this.nextGeneration;
    this.latestGeneration.set(cacheKey, generation);

    const queryPromise = (async (): Promise<ProviderQuotaSnapshot> => {
      const snapshot =
        kind === 'agy'
          ? await this.queryAgyQuota(target)
          : await this.queryCodexQuota(target);
      const invalidatedAt = this.kindInvalidatedAt.get(kind) ?? 0;
      if (
        snapshot.status !== 'error'
        && snapshot.status !== 'auth_required'
        && this.latestGeneration.get(cacheKey) === generation
        && generation > invalidatedAt
      ) {
        this.cache.set(cacheKey, {
          kind,
          signature,
          storedAt: this.now(),
          snapshot: cloneSnapshot(snapshot),
        });
      }
      return snapshot;
    })();

    const entry: InFlightQuotaEntry = { kind, forceRefresh, generation, promise: queryPromise };
    this.inFlight.set(cacheKey, entry);

    try {
      return cloneSnapshot(await queryPromise);
    } finally {
      if (this.inFlight.get(cacheKey) === entry) {
        this.inFlight.delete(cacheKey);
      }
    }
  }

  private getClaudeQuotaSnapshot(): ProviderQuotaSnapshot {
    if (this.claudeObservation) {
      return {
        ...cloneSnapshot(this.claudeObservation),
        cached: true,
      };
    }
    return {
      providerId: 'claude-cli',
      kind: 'claude',
      status: 'unavailable',
      message: '暂未观测到本会话额度事件，可使用 Claude Code 内置 /usage 查看。',
      groups: [],
      fetchedAt: this.now(),
      cached: false,
    };
  }

  private async queryAgyQuota(target: QuotaQueryTarget): Promise<ProviderQuotaSnapshot> {
    const fetchedAt = this.now();
    const envCheck = parseEnvJsonOverride(target.envJson ?? '');
    if (!envCheck.ok) {
      return {
        providerId: 'agy-cli',
        kind: 'agy',
        status: 'error',
        message: envCheck.error,
        groups: [],
        fetchedAt,
        cached: false,
      };
    }

    const command = resolveAgyCommand(target.binPath);
    const env: NodeJS.ProcessEnv = {
      ...process.env,
      ...envCheck.env,
      BROWSER: '/usr/bin/false',
    };

    try {
      const res = await this.runners.runAgyUsage(command, env, this.agyTimeoutMs);
      const exitCode = res.exitCode === undefined ? 0 : res.exitCode;
      return parseAgyUsagePayload(res.stdout, res.stderr, exitCode, this.now(), res.signal ?? null);
    } catch (err) {
      if (isCommandNotFoundError(err)) {
        return {
          providerId: 'agy-cli',
          kind: 'agy',
          status: 'unavailable',
          message: '未检测到可用的 Antigravity CLI 可执行文件。',
          groups: [],
          fetchedAt: this.now(),
          cached: false,
        };
      }
      const rawErr = err instanceof Error ? err.message : String(err);
      return {
        providerId: 'agy-cli',
        kind: 'agy',
        status: 'error',
        message: `查询 Antigravity 配额失败：${sanitizeQuotaErrorMessage(rawErr)}`,
        groups: [],
        fetchedAt: this.now(),
        cached: false,
      };
    }
  }

  private async queryCodexQuota(target: QuotaQueryTarget): Promise<ProviderQuotaSnapshot> {
    const command = resolveCodexCommand(target.binPath);
    const env: NodeJS.ProcessEnv = { ...process.env };

    try {
      const res = await this.runners.runCodexAccountQuery(command, env, this.codexTimeoutMs);
      return parseCodexAccountQuota(res.accountResult, res.rateLimitsResult, this.now());
    } catch (err) {
      if (isCommandNotFoundError(err)) {
        return {
          providerId: 'codex-cli',
          kind: 'codex',
          status: 'unavailable',
          message: '未检测到可用的 Codex CLI 可执行文件。',
          groups: [],
          fetchedAt: this.now(),
          cached: false,
        };
      }
      const rawErr = err instanceof Error ? err.message : String(err);
      return {
        providerId: 'codex-cli',
        kind: 'codex',
        status: 'error',
        message: `查询 Codex 配额失败：${sanitizeQuotaErrorMessage(rawErr)}`,
        groups: [],
        fetchedAt: this.now(),
        cached: false,
      };
    }
  }
}

export async function executeAgyUsageCli(
  command: string,
  env: NodeJS.ProcessEnv,
  timeoutMs: number,
): Promise<AgyUsageExecResult> {
  const safeEnv: NodeJS.ProcessEnv = {
    ...env,
    BROWSER: '/usr/bin/false',
  };
  const { child } = spawnCli(command, ['usage', '--json'], {
    cwd: tmpdir(),
    env: safeEnv,
  });

  if (!child.stdout) {
    await terminateChildProcess(child);
    throw new Error('agy usage 未提供标准输出流。');
  }

  child.stdin?.on('error', () => {});
  child.stdout.on('error', () => {});
  child.stderr?.on('error', () => {});
  child.stdin?.end();

  let timedOut = false;
  let failed = false;
  let timer: NodeJS.Timeout | undefined;

  const exitPromise = new Promise<{ exitCode: number | null; signal: NodeJS.Signals | null }>((resolve, reject) => {
    child.once('error', reject);
    child.once('exit', (code, signal) => resolve({ exitCode: code, signal }));
  });

  const timeoutPromise = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => {
      timedOut = true;
      reject(new Error(`agy usage --json 查询超时 (${Math.round(timeoutMs / 1000)}s)`));
    }, timeoutMs);
    timer.unref?.();
  });

  const stdoutPromise = collectStreamText(child.stdout, MAX_USAGE_STDOUT_BYTES);
  const stderrPromise = collectStreamText(child.stderr, MAX_USAGE_STDERR_BYTES);

  try {
    const [stdout, stderr, exit] = await Promise.race([
      Promise.all([stdoutPromise, stderrPromise, exitPromise]),
      timeoutPromise,
    ]);
    return { stdout, stderr, exitCode: exit.exitCode, signal: exit.signal };
  } catch (err) {
    failed = true;
    throw err;
  } finally {
    if (timer) clearTimeout(timer);
    if (timedOut || failed) {
      child.stdout?.destroy();
      child.stderr?.destroy();
    }
    if (timedOut || failed || (child.exitCode === null && child.signalCode === null)) {
      await terminateChildProcess(child);
    }
    stdoutPromise.catch(() => {});
    stderrPromise.catch(() => {});
    exitPromise.catch(() => {});
  }
}

export async function executeCodexAccountQuery(
  command: string,
  env: NodeJS.ProcessEnv,
  timeoutMs: number,
): Promise<CodexAccountQueryResult> {
  const args = [
    'app-server',
    '--stdio',
    '-c',
    'features.multi_agent=false',
    '-c',
    'features.multi_agent_v2=false',
  ];
  const { child } = spawnCli(command, args, {
    cwd: tmpdir(),
    env,
  });

  if (!child.stdin || !child.stdout) {
    await terminateChildProcess(child);
    throw new Error('codex app-server 未提供标准输入输出流。');
  }

  const stderrTail = new TailRingBuffer(20);
  child.stderr?.on('data', (chunk) => stderrTail.pushChunk(chunk));
  child.stdin.on('error', () => {});

  let rpc: LineRpcChannel | undefined;
  let onError: ((err: Error) => void) | undefined;
  let onExit: ((code: number | null, signal: NodeJS.Signals | null) => void) | undefined;
  let timer: NodeJS.Timeout | undefined;

  const deadline = Date.now() + timeoutMs;
  const remainingMs = () => Math.max(1_000, deadline - Date.now());

  try {
    const earlyExit = new Promise<never>((_resolve, reject) => {
      onError = (err) => reject(err);
      onExit = (code, signal) => {
        const tail = stderrTail.summary();
        reject(
          new Error(
            `codex app-server 在完成账户查询前退出 (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `\n${tail}` : ''}`,
          ),
        );
      };
      child.once('error', onError);
      child.once('exit', onExit);
    });
    earlyExit.catch(() => {});

    const totalTimeout = new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => {
        reject(new Error(`codex app-server 账户配额查询超时 (${Math.round(timeoutMs / 1000)}s)`));
      }, timeoutMs);
      timer.unref?.();
    });
    totalTimeout.catch(() => {});

    rpc = new LineRpcChannel(child.stdout, child.stdin, () => {}, () => {});

    await Promise.race([
      rpc.request(
        'initialize',
        {
          clientInfo: { name: 'dsh-nexus', title: 'DSH Nexus Providers', version: '0.1.1' },
          capabilities: { experimentalApi: true },
        },
        remainingMs(),
      ),
      earlyExit,
      totalTimeout,
    ]);
    rpc.notify('initialized', {});

    const accountResult = await Promise.race([
      rpc.request('account/read', { refreshToken: false }, remainingMs()),
      earlyExit,
      totalTimeout,
    ]);

    const accountRec = asRecord(asRecord(accountResult).account);
    if (accountRec.type !== 'chatgpt') {
      return { accountResult, rateLimitsResult: null };
    }

    const rateLimitsResult = await Promise.race([
      rpc.request('account/rateLimits/read', {}, remainingMs()),
      earlyExit,
      totalTimeout,
    ]);

    return { accountResult, rateLimitsResult };
  } finally {
    if (timer) clearTimeout(timer);
    if (onError) child.removeListener('error', onError);
    if (onExit) child.removeListener('exit', onExit);
    rpc?.close();
    await terminateChildProcess(child);
  }
}

export function parseAgyUsagePayload(
  stdout: string,
  stderr = '',
  exitCode: number | null = 0,
  fetchedAt = Date.now(),
  signal: NodeJS.Signals | null = null,
): ProviderQuotaSnapshot {
  const rawPayload = parseAgyJsonPayload(stdout);
  const payload = asRecord(rawPayload);
  const commandRec = asRecord(payload.command);
  const commandData = asRecord(commandRec.data);
  const statusText = `${pickStr(payload.status) ?? ''} ${pickStr(payload.error, commandData.error) ?? ''}`;

  if (!signal && (AUTH_ERROR_RE.test(stderr) || AUTH_ERROR_RE.test(stdout) || AUTH_ERROR_RE.test(statusText))) {
    return {
      providerId: 'agy-cli',
      kind: 'agy',
      status: 'auth_required',
      message: 'Antigravity CLI 需要重新登录认证，请先完成登录后再刷新配额。',
      groups: [],
      fetchedAt,
      cached: false,
    };
  }

  const plan = pickStr(payload.plan_tier, commandData.plan_tier, commandData.tier);

  if (exitCode !== 0 || signal) {
    const rawDetail =
      pickStr(payload.error, commandData.error, firstNonEmptyLine(stderr), firstNonEmptyLine(stdout))
      ?? (signal ? `terminated by signal ${signal}` : `exit code ${exitCode ?? 'null'}`);
    const exitInfo = signal ? `signal=${signal}` : `exitCode=${exitCode ?? 'null'}`;
    const detail = sanitizeQuotaErrorMessage(rawDetail);
    const message = detail.includes(exitInfo) || (signal && detail.includes(signal))
      ? `agy usage --json 执行失败：${detail}`
      : `agy usage --json 执行失败 (${exitInfo})：${detail}`;
    return {
      providerId: 'agy-cli',
      kind: 'agy',
      status: 'error',
      message,
      ...(plan ? { plan } : {}),
      groups: [],
      fetchedAt,
      cached: false,
    };
  }

  if (!rawPayload) {
    return {
      providerId: 'agy-cli',
      kind: 'agy',
      status: 'unavailable',
      message: 'Antigravity CLI 未返回可解析的配额数据。',
      groups: [],
      fetchedAt,
      cached: false,
    };
  }

  const topStatus = pickStr(payload.status)?.toUpperCase();
  if (topStatus && topStatus !== 'SUCCESS' && topStatus !== 'OK') {
    const rawErrMsg = pickStr(payload.error, commandData.error, firstNonEmptyLine(stderr))
      ?? `status=${topStatus}`;
    return {
      providerId: 'agy-cli',
      kind: 'agy',
      status: 'error',
      message: `Antigravity 配额查询未成功：${sanitizeQuotaErrorMessage(rawErrMsg)}`,
      ...(plan ? { plan } : {}),
      groups: [],
      fetchedAt,
      cached: false,
    };
  }

  const commandName = pickStr(commandRec.name);
  const rawGroups: readonly unknown[] =
    Array.isArray(commandData.groups) && (!commandName || commandName === 'usage')
      ? commandData.groups
      : [];

  const groups: QuotaGroup[] = [];
  let bucketCount = 0;

  for (let gi = 0; gi < rawGroups.length; gi += 1) {
    const gRec = asRecord(rawGroups[gi]);
    const rawBuckets = Array.isArray(gRec.buckets) ? [...gRec.buckets] : [];
    const decorated = rawBuckets.map((raw, idx) => ({
      raw,
      idx,
      mins: parseWindowDurationMins(asRecord(raw).window) ?? Number.MAX_SAFE_INTEGER,
    }));
    decorated.sort((a, b) => (a.mins !== b.mins ? a.mins - b.mins : a.idx - b.idx));

    const buckets: QuotaBucket[] = [];
    for (const item of decorated) {
      if (bucketCount >= 32) break;
      const bRec = asRecord(item.raw);
      const frac = bRec.remaining_fraction;
      if (typeof frac !== 'number' || !Number.isFinite(frac) || frac < 0 || frac > 1) {
        continue;
      }
      const remainingPercent = roundPercent(clamp(frac * 100, 0, 100));
      const usedPercent = roundPercent(clamp(100 - remainingPercent, 0, 100));
      const id = pickStr(bRec.id) ?? `bucket-${gi}-${buckets.length}`;
      const window = pickStr(bRec.window);
      const windowDurationMins = parseWindowDurationMins(window);
      const name = pickStr(bRec.name) ?? formatWindowTitle(window, windowDurationMins) ?? id;
      const description = pickStr(bRec.description);
      const resetParsed = parseResetTimestamp(bRec.reset_time);

      buckets.push({
        id,
        name,
        ...(description ? { description } : {}),
        ...(window ? { window } : {}),
        ...(windowDurationMins !== undefined ? { windowDurationMins } : {}),
        remainingPercent,
        usedPercent,
        ...(resetParsed ? { resetTime: resetParsed.iso, resetsAtMs: resetParsed.ms } : {}),
      });
      bucketCount += 1;
    }

    if (buckets.length > 0) {
      const groupName = pickStr(gRec.name) ?? `Group ${gi + 1}`;
      const groupDesc = pickStr(gRec.description);
      groups.push({
        id: slugifyId(groupName, `group-${gi}`),
        name: groupName,
        ...(groupDesc ? { description: groupDesc } : {}),
        buckets,
      });
    }
  }

  if (groups.length === 0) {
    return {
      providerId: 'agy-cli',
      kind: 'agy',
      status: 'unavailable',
      message: '当前账户未返回配额桶信息。',
      ...(plan ? { plan } : {}),
      groups: [],
      fetchedAt,
      cached: false,
    };
  }

  return {
    providerId: 'agy-cli',
    kind: 'agy',
    status: 'ok',
    ...(plan ? { plan } : {}),
    groups,
    fetchedAt,
    cached: false,
  };
}

export function parseCodexAccountQuota(
  accountResult: unknown,
  rateLimitsResult: unknown | null,
  fetchedAt = Date.now(),
): ProviderQuotaSnapshot {
  const result = asRecord(accountResult);
  if (result.account === null && result.requiresOpenaiAuth === true) {
    return {
      providerId: 'codex-cli',
      kind: 'codex',
      status: 'auth_required',
      message: 'Codex CLI 尚未登录，请先执行 codex login 完成认证。',
      groups: [],
      fetchedAt,
      cached: false,
    };
  }

  const account = asRecord(result.account);
  const authType = pickStr(account.type);
  if (authType !== 'chatgpt') {
    const message =
      authType === 'apiKey'
        ? 'API key authentication does not expose subscription rate limits.'
        : `Authentication mode "${authType ?? 'unknown'}" does not expose subscription rate limits.`;
    return {
      providerId: 'codex-cli',
      kind: 'codex',
      status: 'unsupported',
      ...(authType ? { authType } : {}),
      message,
      groups: [],
      fetchedAt,
      cached: false,
    };
  }

  const plan = pickStr(account.planType);
  const response = asRecord(rateLimitsResult);
  const limits = asRecord(response.rateLimits);
  const byLimitId = asRecord(response.rateLimitsByLimitId);

  const defaultId = pickStr(limits.limitId) ?? 'codex';
  const metered = asRecord(
    byLimitId[defaultId]
      ?? Object.values(byLimitId).find((entry) => pickStr(asRecord(entry).limitId) === defaultId),
  );

  const credits = parseCodexCredits(limits.credits ?? metered.credits);
  const groups: QuotaGroup[] = [];

  const primaryGroupName = pickStr(limits.limitName, metered.limitName) ?? 'Codex';
  const defaultBuckets = parseCodexSnapshotBuckets(
    defaultId,
    {
      primary: limits.primary ?? metered.primary,
      secondary: limits.secondary ?? metered.secondary,
    },
  );
  if (defaultBuckets.length > 0) {
    groups.push({
      id: defaultId,
      name: primaryGroupName,
      buckets: defaultBuckets,
    });
  }

  const seenIds = new Set<string>([defaultId]);
  for (const key of Object.keys(byLimitId).sort()) {
    const snapshot = asRecord(byLimitId[key]);
    const meterId = pickStr(snapshot.limitId) ?? key;
    if (seenIds.has(key) || seenIds.has(meterId)) continue;
    seenIds.add(key);
    seenIds.add(meterId);

    const buckets = parseCodexSnapshotBuckets(meterId, snapshot);
    if (buckets.length === 0) continue;
    groups.push({
      id: meterId,
      name: pickStr(snapshot.limitName) ?? meterId,
      buckets,
    });
  }

  if (groups.length === 0 && !credits) {
    return {
      providerId: 'codex-cli',
      kind: 'codex',
      status: 'unavailable',
      authType: 'chatgpt',
      ...(plan ? { plan } : {}),
      message: '已通过 ChatGPT 登录，但暂未返回限额窗口数据。',
      groups: [],
      fetchedAt,
      cached: false,
    };
  }

  return {
    providerId: 'codex-cli',
    kind: 'codex',
    status: 'ok',
    authType: 'chatgpt',
    ...(plan ? { plan } : {}),
    ...(credits ? { credits } : {}),
    groups,
    fetchedAt,
    cached: false,
  };
}

export function parseClaudeRateLimitObservation(
  observation: ClaudeRateLimitObservation,
  nowMs = Date.now(),
): ProviderQuotaSnapshot {
  const root = asRecord(observation);
  const nested = asRecord(root.rate_limit_info);
  const source = Object.keys(nested).length > 0 ? nested : root;

  const observedAt =
    pickValidTimestampMs(root.observedAt, nested.observedAt, root.observed_at, nested.observed_at)
    ?? nowMs;

  const buckets: QuotaBucket[] = [];

  const appendWindow = (rawWin: unknown, idx: number) => {
    const win = asRecord(rawWin);
    const percents = resolvePercentPair(
      asFiniteNumber(win.utilization),
      asFiniteNumber(win.usedPercent ?? win.used_percent),
      asFiniteNumber(win.remainingPercent ?? win.remaining_percent),
    );
    if (!percents) return;
    const rawWindow = pickStr(win.window);
    const windowDurationMins =
      pickPositiveInt(win.windowDurationMins, win.window_duration_mins)
      ?? parseWindowDurationMins(rawWindow);
    const window = rawWindow ?? formatMinutesAsWindow(windowDurationMins);
    const id = pickStr(win.id) ?? window ?? `window-${idx}`;
    const name = pickStr(win.name) ?? formatWindowTitle(window, windowDurationMins) ?? `Rate Limit ${idx + 1}`;
    const resetParsed = parseResetTimestamp(win.resetsAt ?? win.resets_at);
    buckets.push({
      id,
      name,
      ...(window ? { window } : {}),
      ...(windowDurationMins !== undefined ? { windowDurationMins } : {}),
      remainingPercent: percents.remainingPercent,
      usedPercent: percents.usedPercent,
      ...(resetParsed ? { resetTime: resetParsed.iso, resetsAtMs: resetParsed.ms } : {}),
    });
  };

  const unifiedWindows = Array.isArray(source.unifiedWindows)
    ? source.unifiedWindows
    : Array.isArray(source.unified_windows)
      ? source.unified_windows
      : Array.isArray(root.unifiedWindows)
        ? root.unifiedWindows
        : Array.isArray(root.unified_windows)
          ? root.unified_windows
          : undefined;

  if (unifiedWindows && unifiedWindows.length > 0) {
    unifiedWindows.forEach((win, idx) => appendWindow(win, idx));
  } else {
    const rateLimitType = pickStr(
      source.rateLimitType,
      source.rate_limit_type,
      root.rateLimitType,
      root.rate_limit_type,
    );
    appendWindow(
      {
        id: rateLimitType ?? 'session',
        name: formatClaudeRateLimitName(rateLimitType),
        window: rateLimitType,
        windowDurationMins:
          source.windowDurationMins
          ?? source.window_duration_mins
          ?? root.windowDurationMins
          ?? root.window_duration_mins,
        utilization: source.utilization ?? root.utilization,
        usedPercent: source.usedPercent ?? source.used_percent ?? root.usedPercent ?? root.used_percent,
        remainingPercent:
          source.remainingPercent
          ?? source.remaining_percent
          ?? root.remainingPercent
          ?? root.remaining_percent,
        resetsAt: source.resetsAt ?? source.resets_at ?? root.resetsAt ?? root.resets_at,
      },
      0,
    );
  }

  const groups: QuotaGroup[] =
    buckets.length > 0
      ? [
          {
            id: 'claude-observed',
            name: '会话观测额度',
            buckets,
          },
        ]
      : [];

  const status = groups.length > 0 ? 'ok' : 'unavailable';
  const defaultMsg =
    groups.length > 0
      ? '来自最近一次会话内 rate_limit_event 观测快照。'
      : '已收到会话限流事件，但未包含可用百分比窗口；可使用 Claude Code 内置 /usage 查看。';

  return {
    providerId: 'claude-cli',
    kind: 'claude',
    status,
    message: pickStr(source.message, root.message) ?? defaultMsg,
    groups,
    fetchedAt: observedAt,
    cached: false,
  };
}

function parseCodexSnapshotBuckets(limitId: string, snapshot: Record<string, unknown>): QuotaBucket[] {
  const buckets: QuotaBucket[] = [];
  for (const period of ['primary', 'secondary'] as const) {
    const rec = asRecord(snapshot[period]);
    const usedRaw = rec.usedPercent;
    if (typeof usedRaw !== 'number' || !Number.isFinite(usedRaw) || usedRaw < 0 || usedRaw > 100) {
      continue;
    }
    const usedPercent = roundPercent(clamp(usedRaw, 0, 100));
    const remainingPercent = roundPercent(clamp(100 - usedPercent, 0, 100));
    const windowDurationMins = pickPositiveInt(rec.windowDurationMins);
    const window = formatMinutesAsWindow(windowDurationMins) ?? period;
    const name = formatWindowTitle(window, windowDurationMins)
      ?? (period === 'primary' ? 'Primary Limit' : 'Secondary Limit');
    const resetParsed = parseResetTimestamp(rec.resetsAt);

    buckets.push({
      id: `${limitId}:${period}`,
      name,
      window,
      ...(windowDurationMins !== undefined ? { windowDurationMins } : {}),
      remainingPercent,
      usedPercent,
      ...(resetParsed ? { resetTime: resetParsed.iso, resetsAtMs: resetParsed.ms } : {}),
    });
  }
  return buckets;
}

function parseCodexCredits(raw: unknown): QuotaCreditsInfo | undefined {
  const rec = asRecord(raw);
  if (rec.unlimited === true) {
    return { unlimited: true, hasCredits: true };
  }
  if (rec.hasCredits !== true) {
    return undefined;
  }
  const balance = typeof rec.balance === 'string' && /^\d{1,20}(?:\.\d{1,12})?$/.test(rec.balance.trim())
    ? rec.balance.trim()
    : undefined;
  return {
    hasCredits: true,
    ...(balance ? { balance } : {}),
  };
}

function resolvePercentPair(
  utilization?: number,
  usedPercent?: number,
  remainingPercent?: number,
): { usedPercent: number; remainingPercent: number } | undefined {
  if (typeof usedPercent === 'number' && Number.isFinite(usedPercent) && usedPercent >= 0 && usedPercent <= 100) {
    const used = roundPercent(usedPercent);
    return { usedPercent: used, remainingPercent: roundPercent(clamp(100 - used, 0, 100)) };
  }
  if (typeof utilization === 'number' && Number.isFinite(utilization) && utilization >= 0) {
    const usedRaw = utilization <= 1 ? utilization * 100 : utilization;
    if (usedRaw <= 100) {
      const used = roundPercent(usedRaw);
      return { usedPercent: used, remainingPercent: roundPercent(clamp(100 - used, 0, 100)) };
    }
  }
  if (
    typeof remainingPercent === 'number'
    && Number.isFinite(remainingPercent)
    && remainingPercent >= 0
    && remainingPercent <= 100
  ) {
    const rem = roundPercent(remainingPercent);
    return { usedPercent: roundPercent(clamp(100 - rem, 0, 100)), remainingPercent: rem };
  }
  return undefined;
}

function parseResetTimestamp(value: unknown): { ms: number; iso: string } | undefined {
  if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
    // Heuristic: values <= 1e11 are Unix seconds; larger values are already milliseconds.
    const ms = value < 1e11 ? Math.round(value * 1000) : Math.round(value);
    if (ms > 86_400_000 && ms <= 8.64e15) {
      return { ms, iso: new Date(ms).toISOString() };
    }
    return undefined;
  }
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (!trimmed) return undefined;
    if (/^\d+$/.test(trimmed)) {
      return parseResetTimestamp(Number(trimmed));
    }
    const ms = Date.parse(trimmed);
    if (Number.isFinite(ms) && ms > 86_400_000) {
      return { ms, iso: new Date(ms).toISOString() };
    }
  }
  return undefined;
}

function parseWindowDurationMins(value: unknown): number | undefined {
  if (typeof value !== 'string') return undefined;
  const raw = value.trim().toLowerCase();
  if (!raw) return undefined;
  if (raw === 'weekly' || raw === '7d' || raw === 'seven_day') return 10_080;
  if (raw === 'daily' || raw === '1d') return 1_440;
  if (raw === 'five_hour') return 300;
  const days = /^(\d+)d$/.exec(raw);
  if (days) return Number(days[1]) * 1_440;
  const hours = /^(\d+)h$/.exec(raw);
  if (hours) return Number(hours[1]) * 60;
  const mins = /^(\d+)m$/.exec(raw);
  if (mins) return Number(mins[1]);
  return undefined;
}

function formatMinutesAsWindow(mins?: number): string | undefined {
  if (mins === undefined || !Number.isFinite(mins) || mins <= 0) return undefined;
  if (mins === 10_080) return 'weekly';
  if (mins === 1_440) return 'daily';
  if (mins % 1_440 === 0) return `${mins / 1_440}d`;
  if (mins % 60 === 0) return `${mins / 60}h`;
  return `${mins}m`;
}

function formatWindowTitle(window?: string, mins?: number): string | undefined {
  const raw = window?.trim().toLowerCase();
  if (raw === 'weekly' || raw === '7d' || raw === 'seven_day' || mins === 10_080) return '7 天周期额度';
  if (raw === 'daily' || raw === '1d' || mins === 1_440) return '24 小时额度';
  if (raw === 'five_hour' || raw === '5h' || mins === 300) return '5 小时窗口额度';
  if (mins !== undefined && mins > 0) {
    if (mins % 1_440 === 0) return `${mins / 1_440} 天窗口额度`;
    if (mins % 60 === 0) return `${mins / 60} 小时窗口额度`;
    return `${mins} 分钟窗口额度`;
  }
  return undefined;
}

function formatClaudeRateLimitName(rateLimitType?: string): string | undefined {
  if (!rateLimitType) return undefined;
  const title = formatWindowTitle(rateLimitType, parseWindowDurationMins(rateLimitType));
  if (title) return title;
  return rateLimitType.trim() || undefined;
}

export function sanitizeQuotaErrorMessage(
  raw: string,
  maxLength = MAX_ERROR_SUMMARY_LENGTH,
): string {
  const sanitized = raw
    .replace(/\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+/gi, '$1 [REDACTED]')
    .replace(/([a-z][a-z0-9+.-]*:\/\/)([^@\s/]+)@/gi, '$1[REDACTED]@')
    .replace(
      /(["']?)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token|auth[_-]?token|token|secret|password|passwd)\b\1(\s*[=:]\s*)(?:"[^"]*"|'[^']*'|[^\s,&;'"}\]]+)/gi,
      '$1$2$1$3[REDACTED]',
    )
    .replace(/\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,})\b/g, '[REDACTED]')
    .replace(/\s+/g, ' ')
    .trim();

  if (sanitized.length <= maxLength) {
    return sanitized;
  }
  return `${sanitized.slice(0, Math.max(1, maxLength - 1)).trimEnd()}…`;
}

function asFiniteNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function pickValidTimestampMs(...values: unknown[]): number | undefined {
  for (const value of values) {
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
      return value;
    }
  }
  return undefined;
}

function parseAgyJsonPayload(stdout: string): unknown | null {
  const trimmed = stdout.trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed);
  } catch {
    const lines = trimmed.split(/\r?\n/).reverse();
    let fallback: unknown | null = null;
    for (const line of lines) {
      const candidate = line.trim();
      if (!candidate.startsWith('{')) continue;
      try {
        const parsed = JSON.parse(candidate);
        const rec = asRecord(parsed);
        const cmd = asRecord(rec.command);
        const data = asRecord(cmd.data);
        if (Array.isArray(data.groups)) {
          return parsed;
        }
        if (fallback === null) {
          fallback = parsed;
        }
      } catch {
        // continue scanning
      }
    }
    return fallback;
  }
}

async function collectStreamText(stream: Readable | null | undefined, maxBytes: number): Promise<string> {
  if (!stream) return '';
  stream.setEncoding('utf8');
  let bytes = 0;
  let out = '';
  for await (const chunk of stream) {
    const text = String(chunk);
    bytes += Buffer.byteLength(text, 'utf8');
    if (bytes > maxBytes) {
      throw new Error('Quota CLI output exceeded size limit');
    }
    out += text;
  }
  return out;
}

function firstNonEmptyLine(text: string): string | undefined {
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (trimmed) return trimmed;
  }
  return undefined;
}

function isCommandNotFoundError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const code = (err as { code?: unknown }).code;
  if (code === 'ENOENT') return true;
  const msg = err instanceof Error ? err.message : String(err);
  return /\bENOENT\b/i.test(msg);
}

function signatureForTarget(kind: CliKind, target: QuotaQueryTarget): string {
  if (kind === 'agy') {
    return JSON.stringify([target.binPath?.trim() ?? '', target.envJson?.trim() ?? '']);
  }
  return JSON.stringify([target.binPath?.trim() ?? '']);
}

function roundPercent(value: number): number {
  return Math.round(value * 100) / 100;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function slugifyId(text: string, fallback: string): string {
  const slug = text
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return slug || fallback;
}

function cloneSnapshot(snapshot: ProviderQuotaSnapshot): ProviderQuotaSnapshot {
  return structuredClone(snapshot);
}

export function createUnavailableQuotaSnapshot(
  kind: CliKind,
  message: string,
  fetchedAt = Date.now(),
): ProviderQuotaSnapshot {
  const entry = getCatalogEntryByKind(kind);
  return {
    providerId: entry.providerId,
    kind,
    status: 'unavailable',
    message,
    groups: [],
    fetchedAt,
    cached: false,
  };
}
