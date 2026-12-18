import type { ChildProcess } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { BridgeToolServer, type CapturedToolCall, type McpToolCallResultPayload } from '../bridge/mcp-tool-bridge.js';
import { execCliFile, spawnCli } from '../cli/cli-spawn.js';
import { LineRpcChannel, TailRingBuffer, type JsonRpcMessage } from '../cli/line-rpc.js';
import {
  parseEnvJsonOverride,
  type DiscoveredCliModel,
  type DiscoveredReasoningEffort,
} from '../shared/types.js';
import {
  classifyCliFailureCode,
  isLlmFailureError,
  type GenerateOptions,
  type RequestMessage,
  type TokenUsage,
  type ToolSchema,
} from './dsh-llm-types.js';
import { asRecord, extractFirstLine, pickStr, terminateChildProcess, type CliProbeResult, type DriverTurnContext } from './driver-types.js';
import {
  buildMultimodalTurnInput,
  buildTrailingHostContextParts,
  resolveImageSlots,
  type BuiltMultimodalTurnInput,
  type MultimodalPart,
} from './image-loader.js';
import {
  computeMessageFingerprints,
  computePrefixFingerprints,
  computeStableHash,
  computeToolsFingerprint,
  NATIVE_TOOL_SYSTEM_DIRECTIVE,
  createStopSequenceFilter,
  extractSystemAndMessages,
  type StopSequenceFilter,
} from './prompt-serializer.js';
import {
  CliSessionManager,
  planSessionContinuation,
  type ManagedCliSession,
  type SessionTurnOutcome,
} from './session-manager.js';
import type { StreamChunkChannel } from './stream-emitter.js';
import { readToolDigests, type ToolDigests } from './agy-resume-store.js';
import { canCheckpoint } from './agy-prefix.js';
import {
  parseToolResultMessage,
  type ParsedToolResultMessage,
} from './tool-result-format.js';
import {
  agyInputError,
  buildOffloadedMcpToolResult,
  findFileReadTool,
  offloadAgyPromptIfNeeded,
  type OffloadFileRecord,
} from './agy-offload.js';

export class AgyModelRejectedError extends Error {
  constructor(
    readonly requestedModel: string,
    readonly detail: string,
    cause?: unknown,
  ) {
    super(
      detail
        ? `Antigravity rejected the requested model (${requestedModel}): ${detail}`
        : `Antigravity rejected the requested model (${requestedModel})`,
      cause !== undefined ? { cause } : undefined,
    );
    this.name = 'AgyModelRejectedError';
  }
}

function logAgyWarn(turnContext: DriverTurnContext | undefined, payload: Record<string, unknown>): void {
  const line = JSON.stringify(payload);
  try {
    if (turnContext?.logWarn) {
      turnContext.logWarn(line);
    } else {
      turnContext?.logSession?.(line);
    }
  } catch {
    // diagnostics must not affect the turn
  }
}

function logAgyInfo(turnContext: DriverTurnContext | undefined, payload: Record<string, unknown>): void {
  try {
    turnContext?.logSession?.(JSON.stringify(payload));
  } catch {
    // diagnostics must not affect the turn
  }
}

export const DEFAULT_AGY_CONTEXT_WINDOW = 1_048_576;

export type AgyAcpPromptBlock =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly data: string; readonly mimeType: string };

export const FALLBACK_AGY_MODELS: readonly DiscoveredCliModel[] = [
  {
    id: 'gemini-3-pro',
    name: 'Gemini 3 Pro',
    reasoningEfforts: ['low', 'high'],
    reasoningEffortOptions: [
      { id: 'low', name: 'Low' },
      { id: 'high', name: 'High' },
    ],
    defaultReasoningEffort: 'high',
  },
  {
    id: 'gemini-3-flash',
    name: 'Gemini 3 Flash',
    reasoningEfforts: ['low', 'medium', 'high'],
    reasoningEffortOptions: [
      { id: 'low', name: 'Low' },
      { id: 'medium', name: 'Medium' },
      { id: 'high', name: 'High' },
    ],
    defaultReasoningEffort: 'medium',
  },
  {
    id: 'claude-sonnet-4-5',
    name: 'Claude Sonnet 4.5 (AGY)',
  },
];

export function resolveAgyCommand(binPath?: string): string {
  const clean = binPath?.trim();
  return clean || 'agy';
}

const SAFE_AGY_CONVERSATION_ID_RE = /^[a-zA-Z0-9._-]{4,128}$/;
const UUID_CONVERSATION_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export async function reclaimAgyNativeConversations(
  nativeIds: readonly string[],
  binPath?: string,
  envJson = '',
  log?: { warn(msg: string): void },
): Promise<void> {
  const validIds = [...new Set(nativeIds.map((id) => id.trim()).filter((id) => SAFE_AGY_CONVERSATION_ID_RE.test(id)))];
  if (validIds.length === 0) return;
  const envCheck = parseEnvJsonOverride(envJson);
  if (!envCheck.ok) return;
  const command = resolveAgyCommand(binPath);
  const env: NodeJS.ProcessEnv = { ...process.env, ...envCheck.env };
  const batchSize = 32;
  for (let i = 0; i < validIds.length; i += batchSize) {
    const batch = validIds.slice(i, i + batchSize);
    try {
      await execCliFile(command, ['conversations', 'clean', '--yes', ...batch], {
        env,
        timeout: 15_000,
      });
    } catch (err) {
      log?.warn(`回收淘汰的 AGY 前缀快照失败 (${batch.length} 条): ${err instanceof Error ? err.message : String(err)}`);
    }
  }
}

export async function probeAgyCli(binPath?: string, envJson = ''): Promise<CliProbeResult> {
  const envCheck = parseEnvJsonOverride(envJson);
  if (!envCheck.ok) {
    return {
      installed: false,
      executable: resolveAgyCommand(binPath),
      error: envCheck.error,
      models: [],
    };
  }

  const command = resolveAgyCommand(binPath);
  const env: NodeJS.ProcessEnv = { ...process.env, ...envCheck.env };

  let version: string | undefined;
  let executable = command;
  try {
    const res = await execCliFile(command, ['--version'], { env, timeout: 8_000 });
    version = extractFirstLine(res.stdout, res.stderr);
    executable = res.displayPath;
  } catch (err) {
    return {
      installed: false,
      executable,
      error: err instanceof Error ? err.message : String(err),
      models: [],
    };
  }

  try {
    const parsed = await probeLiveAgyModels(command, env);
    const defaultContextWindow = parsed.observedContextWindow ?? DEFAULT_AGY_CONTEXT_WINDOW;
    if (parsed.models.length > 0) {
      return {
        installed: true,
        ...(version ? { version } : {}),
        executable,
        supportsImageInput: parsed.supportsImageInput,
        defaultContextWindow,
        models: parsed.models,
      };
    }
    return {
      installed: true,
      ...(version ? { version } : {}),
      executable,
      supportsImageInput: parsed.supportsImageInput,
      defaultContextWindow,
      error: 'agy acp 未返回可用模型，已使用默认列表。',
      models: [...FALLBACK_AGY_MODELS],
    };
  } catch (err) {
    return {
      installed: true,
      ...(version ? { version } : {}),
      executable,
      defaultContextWindow: DEFAULT_AGY_CONTEXT_WINDOW,
      error: `实时探测 AGY 模型列表失败，已回退默认列表：${err instanceof Error ? err.message : String(err)}`,
      models: [...FALLBACK_AGY_MODELS],
    };
  }
}

async function probeLiveAgyModels(
  command: string,
  env: NodeJS.ProcessEnv,
): Promise<{
  models: DiscoveredCliModel[];
  defaultModelId?: string;
  defaultReasoningEffort?: string;
  supportsImageInput: boolean;
  observedContextWindow?: number;
}> {
  const { child } = spawnCli(command, ['acp'], { cwd: tmpdir(), env });

  if (!child.stdin || !child.stdout) {
    await terminateChildProcess(child);
    throw new Error('agy acp 未提供标准输入输出流。');
  }

  const stderrTail = new TailRingBuffer(20);
  child.stderr?.on('data', (chunk) => stderrTail.pushChunk(chunk));
  child.stdin.on('error', () => {});

  let rpc: LineRpcChannel | undefined;
  let onError: ((err: Error) => void) | undefined;
  let onExit: ((code: number | null, signal: NodeJS.Signals | null) => void) | undefined;
  let observedContextWindow: number | undefined;
  let probedSessionId: string | undefined;

  try {
    const earlyExit = new Promise<never>((_resolve, reject) => {
      onError = (err) => reject(err);
      onExit = (code, signal) => {
        const tail = stderrTail.summary();
        reject(
          new Error(
            `agy acp 在返回模型目录前退出 (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `\n${tail}` : ''}`,
          ),
        );
      };
      child.once('error', onError);
      child.once('exit', onExit);
    });

    rpc = new LineRpcChannel(
      child.stdout,
      child.stdin,
      (msg) => {
        if (msg.method === 'session/update') {
          const update = asRecord(asRecord(msg.params).update);
          if (
            update.sessionUpdate === 'usage_update'
            && typeof update.size === 'number'
            && Number.isFinite(update.size)
            && update.size > 0
          ) {
            observedContextWindow = Math.trunc(update.size);
          }
        }
      },
      () => {},
    );
    const initRes = await Promise.race([
      rpc.request(
        'initialize',
        {
          protocolVersion: 1,
          clientCapabilities: {},
          clientInfo: { name: 'dsh-nexus', title: 'DSH Nexus Providers', version: '0.1.1' },
        },
        10_000,
      ),
      earlyExit,
    ]);
    const supportsImageInput =
      asRecord(asRecord(asRecord(initRes).agentCapabilities).promptCapabilities).image === true;

    const sessionRes = await Promise.race([
      rpc.request('session/new', { cwd: tmpdir(), mcpServers: [] }, 10_000),
      earlyExit,
    ]);

    const parsed = parseAgyAcpModelCatalog(sessionRes);
    const sessionId = typeof sessionRes.sessionId === 'string' ? sessionRes.sessionId.trim() || undefined : undefined;
    probedSessionId = sessionId;
    const availableModels = Array.isArray(asRecord(sessionRes.models).availableModels)
      ? (asRecord(sessionRes.models).availableModels as unknown[])
      : [];
    const modelConfig = findAcpConfigOption(sessionRes.configOptions, 'model');
    const thoughtConfig = findAcpThoughtConfigOption(sessionRes.configOptions);

    if (
      sessionId
      && availableModels.length === 0
      && modelConfig
      && thoughtConfig
      && parsed.models.length > 1
      && parsed.models.length <= 12
    ) {
      const enriched: DiscoveredCliModel[] = [];
      for (const model of parsed.models) {
        if (model.id === modelConfig.currentValue) {
          enriched.push(model);
          continue;
        }
        try {
          const probeRes = await Promise.race([
            rpc.request('session/set_config_option', { sessionId, configId: modelConfig.id, value: model.id }, 2_000),
            earlyExit,
          ]);
          const probeThought = findAcpThoughtConfigOption(probeRes.configOptions);
          if (probeThought && probeThought.options.length > 0) {
            enriched.push({
              ...model,
              reasoningEfforts: probeThought.options.map((o) => o.value),
              reasoningEffortOptions: probeThought.options.map((o) => ({
                id: o.value,
                ...(o.name && o.name !== o.value ? { name: o.name } : {}),
                ...(o.description ? { description: o.description } : {}),
              })),
              ...(probeThought.currentValue ? { defaultReasoningEffort: probeThought.currentValue } : {}),
            });
            continue;
          }
        } catch {
          // ignore per-model probe failure
        }
        enriched.push(model);
      }
      return {
        ...parsed,
        models: enriched,
        supportsImageInput,
        ...(observedContextWindow !== undefined ? { observedContextWindow } : {}),
      };
    }

    return {
      ...parsed,
      supportsImageInput,
      ...(observedContextWindow !== undefined ? { observedContextWindow } : {}),
    };
  } finally {
    if (onError) child.removeListener('error', onError);
    if (onExit) child.removeListener('exit', onExit);
    rpc?.close();
    await terminateChildProcess(child);
    if (probedSessionId && UUID_CONVERSATION_ID_RE.test(probedSessionId)) {
      await execCliFile(command, ['conversations', 'clean', '--yes', probedSessionId], {
        env,
        timeout: 8_000,
      }).catch(() => {});
    }
  }
}

function pickFiniteNumber(...values: unknown[]): number | undefined {
  for (const val of values) {
    if (typeof val === 'number' && Number.isFinite(val)) {
      return val;
    }
  }
  return undefined;
}

export function extractAgyUsage(promptRes: Record<string, unknown>): TokenUsage | undefined {
  const usageObj = asRecord(promptRes.usage);
  const inputTokens = pickFiniteNumber(usageObj.inputTokens);
  const outputTokens = pickFiniteNumber(usageObj.outputTokens);
  const totalTokens = pickFiniteNumber(usageObj.totalTokens);
  const cacheReadTokens = pickFiniteNumber(usageObj.cachedReadTokens, usageObj.cacheReadTokens);
  const cacheWriteTokens = pickFiniteNumber(usageObj.cachedWriteTokens, usageObj.cacheWriteTokens);
  const reasoningTokens = pickFiniteNumber(usageObj.thoughtTokens, usageObj.reasoningTokens);

  if (inputTokens === undefined && outputTokens === undefined && totalTokens === undefined) {
    return undefined;
  }

  return {
    inputTokens: inputTokens ?? 0,
    outputTokens: outputTokens ?? 0,
    ...(totalTokens !== undefined ? { totalTokens } : {}),
    ...(cacheReadTokens !== undefined ? { cacheReadTokens } : {}),
    ...(cacheWriteTokens !== undefined ? { cacheWriteTokens } : {}),
    ...(reasoningTokens !== undefined ? { reasoningTokens } : {}),
  };
}

function mergeAgyUsage(prev: TokenUsage | undefined, next: TokenUsage | undefined): TokenUsage | undefined {
  if (!prev) return next;
  if (!next) return prev;
  const sumOpt = (a: number | undefined, b: number | undefined): number | undefined =>
    a === undefined && b === undefined ? undefined : (a ?? 0) + (b ?? 0);
  const totalTokens = sumOpt(prev.totalTokens, next.totalTokens);
  const cacheReadTokens = sumOpt(prev.cacheReadTokens, next.cacheReadTokens);
  const cacheWriteTokens = sumOpt(prev.cacheWriteTokens, next.cacheWriteTokens);
  const reasoningTokens = sumOpt(prev.reasoningTokens, next.reasoningTokens);
  return {
    inputTokens: prev.inputTokens + next.inputTokens,
    outputTokens: prev.outputTokens + next.outputTokens,
    ...(totalTokens !== undefined ? { totalTokens } : {}),
    ...(cacheReadTokens !== undefined ? { cacheReadTokens } : {}),
    ...(cacheWriteTokens !== undefined ? { cacheWriteTokens } : {}),
    ...(reasoningTokens !== undefined ? { reasoningTokens } : {}),
  };
}

function buildAgyReasoningOnlyNudgePrompt(hasTools: boolean): AgyAcpPromptBlock[] {
  const text = hasTools
    ? 'Your previous response contained only internal reasoning and ended without outputting any visible reply or invoking any tool. Continue immediately in this same session: either call the next required tool(s) now or provide your complete visible answer to the user.'
    : 'Your previous response contained only internal reasoning and ended without outputting any visible reply. Continue immediately in this same session and provide your complete visible answer to the user.';
  return [{ type: 'text', text }];
}

export interface AgyUsageUpdateSnapshot {
  readonly used: number;
  readonly size?: number;
}

function readOccupancy(params: Record<string, unknown>, sessionId: string): AgyUsageUpdateSnapshot | undefined {
  if (params.sessionId !== undefined && params.sessionId !== sessionId) return;
  const { used, size } = asRecord(params.update);
  if (typeof used !== 'number' || !Number.isSafeInteger(used) || used < 0) return;
  if (size === undefined) return { used };
  if (typeof size !== 'number' || !Number.isSafeInteger(size) || size <= 0) return;
  return { used, size };
}

const MAX_SET_TIMEOUT_MS = 2_147_483_647;
const MIN_LONG_LIVED_PROMPT_RPC_TIMEOUT_MS = 60 * 60 * 1_000;

interface InFlightAgyPrompt {
  readonly promise: Promise<Record<string, unknown>>;
  settled: boolean;
  result?: Record<string, unknown>;
  error?: Error;
}

interface ActiveAgyTurn {
  readonly emitter: StreamChunkChannel;
  readonly stopFilter: StopSequenceFilter;
  readonly onStopHit: () => void;
  readonly onPromptResolved: (result: Record<string, unknown>) => void;
  readonly onPromptRejected: (err: Error) => void;
  readonly onProcessExit: (err: Error) => void;
  readonly onBridgeDisconnect: (callId: string) => void;
}

function handleAgyServerRequest(
  rpc: LineRpcChannel | undefined,
  bridge: BridgeToolServer | undefined,
  id: string | number,
  method: string,
  params: Record<string, unknown>,
): void {
  if (method === 'session/request_permission') {
    const toolCall = asRecord(params.toolCall);
    const optionsRaw = Array.isArray(params.options) ? params.options : [];
    const allowOpts = optionsRaw.filter((o) => {
      const k = asRecord(o).kind;
      return k === 'allow_once' || k === 'allow_always';
    });
    const rejectOpt = optionsRaw.find((o) => {
      const k = asRecord(o).kind;
      return k === 'reject_once' || k === 'reject_always';
    });

    const isBridgeCall = Boolean(bridge && isBridgePermissionCall(toolCall, bridge));
    if (isBridgeCall) {
      const preferred = allowOpts.find((o) => asRecord(o).kind === 'allow_always') ?? allowOpts[0];
      const optionId = getAcpOptionId(preferred);
      rpc?.replyResult(id, {
        outcome: optionId ? { outcome: 'selected', optionId } : { outcome: 'cancelled' },
      });
      return;
    }

    const rejectId = getAcpOptionId(rejectOpt);
    rpc?.replyResult(id, {
      outcome: rejectId ? { outcome: 'selected', optionId: rejectId } : { outcome: 'cancelled' },
    });
    return;
  }

  rpc?.replyError(id, -32601, `Unsupported ACP server request: ${method}`);
}

export class AgyPersistentSession implements ManagedCliSession {
  readonly kind = 'agy' as const;
  readonly providerId: string;
  readonly sessionId: string;
  readonly remoteSessionId: string;
  readonly pid: number | undefined;
  private forkEnabled: boolean;

  async snapshot(): Promise<string | undefined> {
    if (!this.forkEnabled) return;
    try {
      const { sessionId } = await this.rpc.request('session/fork', {
        sessionId: this.remoteSessionId, cwd: this.tempDir, mcpServers: [],
      }, 5000);
      if (typeof sessionId === 'string' && sessionId.trim() && sessionId !== this.remoteSessionId) {
        return sessionId;
      }
    } catch {
      // No prompt was sent. Keep the original session and suppress repeated RPC failures.
    }
    this.forkEnabled = false;
    return;
  }
  readonly sessionSignature: string;
  readonly tempDir: string;
  readonly bridge: BridgeToolServer | undefined;

  private readonly child: ChildProcess;
  private readonly rpc: LineRpcChannel;
  private readonly stderrTail: TailRingBuffer;
  private latestSessionRes: Record<string, unknown>;
  private currentModel: string | undefined;
  private currentEffort: string | undefined;
  private catalog?: Map<string, string>;

  get toolDigests() {
    return this.catalog && Object.fromEntries(this.catalog);
  }

  restoreCatalog(digests?: Readonly<Record<string, string>>): void {
    if (digests) this.catalog = new Map(Object.entries(digests));
  }

  prepareCatalog(tools: readonly ToolSchema[], cold: boolean) {
    const next = new Map(tools.map(tool => [tool.name, computeToolsFingerprint([tool])]));
    const changes: string[] = [];
    if (this.catalog) {
      for (const name of this.catalog.keys()) {
        if (!next.has(name)) changes.push(`[Tool disabled: ${name}]`);
      }
      for (const tool of tools) {
        if (this.catalog.get(tool.name) !== next.get(tool.name)) {
          changes.push(`[Tool enabled or updated: ${tool.name}] ${JSON.stringify(tool)}`);
        }
      }
    } else if (!cold) {
      // A new MCP connection supplies the current schemas on resume or fork.
      changes.push(`Only these DSH tools are active: ${JSON.stringify([...next.keys()])}`);
    }
    return {
      notice: changes.length ? [
        "[DSH tool update] Use the current dsh_bridge definitions. For new or changed tools missing from your cached schema, call dsh_dispatch with name and arguments_json (a JSON object string).",
        ...changes,
      ].join("\n") : undefined,
      commit: () => {
        this.bridge?.replaceTools(tools);
        this.catalog = next;
      },
    };
  }

  private usageUpdate: AgyUsageUpdateSnapshot | undefined;
  private alive = true;
  private closing = false;
  private disposePromise: Promise<void> | undefined;
  private activeTurn: ActiveAgyTurn | undefined;
  private inFlightPrompt: InFlightAgyPrompt | undefined;
  private awaitingToolResults = false;
  private awaitingToolCallIds: readonly string[] = [];
  private suspendedFailure: Error | undefined;
  private suspendedAbortCleanup: (() => void) | undefined;
  private exitError: Error | undefined;
  private readonly exitWaiters = new Set<(err: Error) => void>();

  constructor(params: {
    readonly providerId: string;
    readonly sessionId: string;
    readonly remoteSessionId: string;
    readonly sessionSignature: string;
    readonly child: ChildProcess;
    readonly rpc: LineRpcChannel;
    readonly tempDir: string;
    readonly bridge: BridgeToolServer | undefined;
    readonly stderrTail: TailRingBuffer;
    readonly latestSessionRes: Record<string, unknown>;
    readonly forkEnabled: boolean;
    readonly currentModel?: string;
    readonly currentEffort?: string;
  }) {
    this.providerId = params.providerId;
    this.sessionId = params.sessionId;
    this.remoteSessionId = params.remoteSessionId;
    this.pid = params.child.pid;
    this.sessionSignature = params.sessionSignature;
    this.child = params.child;
    this.rpc = params.rpc;
    this.tempDir = params.tempDir;
    this.bridge = params.bridge;
    this.stderrTail = params.stderrTail;
    this.latestSessionRes = params.latestSessionRes;
    this.forkEnabled = params.forkEnabled;
    this.currentModel = params.currentModel;
    this.currentEffort = params.currentEffort;
  }

  get lastUsageUpdate(): AgyUsageUpdateSnapshot | undefined {
    return this.usageUpdate;
  }

  get stderrSummary(): string {
    return this.stderrTail.summary();
  }

  isProcessAlive(): boolean {
    return (
      this.alive
      && !this.closing
      && this.child.exitCode === null
      && this.child.signalCode === null
      && !this.child.killed
    );
  }

  isAlive(): boolean {
    if (this.closing) return false;
    // Keep the session entry eligible for tool-resume while awaiting tool results so that
    // a mid-suspension process exit or MCP disconnect surfaces an explicit TRANSPORT error
    // on Turn 1B instead of silently rebuilding and re-running side-effecting tools.
    if (this.awaitingToolResults) {
      return true;
    }
    return this.isProcessAlive() && !this.suspendedFailure;
  }

  getInFlightPrompt(): InFlightAgyPrompt | undefined {
    return this.inFlightPrompt;
  }

  hasActiveInFlightPrompt(): boolean {
    return Boolean(this.inFlightPrompt && !this.inFlightPrompt.settled);
  }

  getSuspendedFailure(): Error | undefined {
    return this.suspendedFailure;
  }

  clearSuspendedAbortSignal(): void {
    const cleanup = this.suspendedAbortCleanup;
    this.suspendedAbortCleanup = undefined;
    cleanup?.();
  }

  attachSuspendedAbortSignal(signal: AbortSignal | undefined): void {
    this.clearSuspendedAbortSignal();
    if (!signal) return;
    const onSuspendedAbort = () => {
      this.suspendedAbortCleanup = undefined;
      if (!this.awaitingToolResults || this.closing) return;
      const reason = 'Request aborted while awaiting tool results';
      this.suspendedFailure ??= new Error(reason);
      this.abortInFlight(reason);
    };
    if (signal.aborted) {
      onSuspendedAbort();
      return;
    }
    signal.addEventListener('abort', onSuspendedAbort, { once: true });
    this.suspendedAbortCleanup = () => {
      signal.removeEventListener('abort', onSuspendedAbort);
    };
  }

  enterAwaitingToolResults(callIds: readonly string[]): void {
    this.awaitingToolResults = true;
    this.awaitingToolCallIds = [...callIds];
  }

  resumeFromToolWait(): void {
    this.clearSuspendedAbortSignal();
    this.awaitingToolResults = false;
    this.awaitingToolCallIds = [];
  }

  clearInFlightPrompt(): void {
    this.clearSuspendedAbortSignal();
    this.inFlightPrompt = undefined;
    this.awaitingToolResults = false;
    this.awaitingToolCallIds = [];
  }

  validateToolResume(parsedCalls: readonly ParsedToolResultMessage[]): { ok: true } | { ok: false; reason: string } {
    if (this.suspendedFailure) {
      return { ok: false, reason: this.suspendedFailure.message };
    }
    if (!this.isProcessAlive()) {
      return {
        ok: false,
        reason: this.exitError?.message ?? 'Antigravity process exited while awaiting tool results',
      };
    }
    if (!this.inFlightPrompt || this.inFlightPrompt.settled) {
      return {
        ok: false,
        reason:
          this.inFlightPrompt?.error?.message
          ?? 'Antigravity session/prompt ended unexpectedly while awaiting tool results',
      };
    }
    if (!this.bridge) {
      return { ok: false, reason: 'Antigravity MCP bridge is unavailable while resuming tool results' };
    }
    if (parsedCalls.length === 0) {
      return { ok: false, reason: 'No tool result messages supplied for Antigravity tool-resume' };
    }

    const providedIds = new Set<string>();
    for (const parsed of parsedCalls) {
      const callId = parsed.callId.trim();
      if (!callId) {
        return { ok: false, reason: 'Tool result message is missing callId for Antigravity tool-resume' };
      }
      if (!this.bridge.isPendingCallAlive(callId)) {
        return {
          ok: false,
          reason: `Suspended MCP tool call "${callId}" is no longer alive (client disconnected or expired)`,
        };
      }
      providedIds.add(callId);
    }

    for (const expectedId of this.awaitingToolCallIds) {
      if (!providedIds.has(expectedId) || !this.bridge.isPendingCallAlive(expectedId)) {
        return {
          ok: false,
          reason: `Expected suspended MCP tool call "${expectedId}" is missing or no longer alive`,
        };
      }
    }

    return { ok: true };
  }

  setActiveTurn(turn: ActiveAgyTurn): void {
    this.activeTurn = turn;
  }

  clearActiveTurn(turn: ActiveAgyTurn): void {
    if (this.activeTurn === turn) {
      this.activeTurn = undefined;
    }
  }

  handleIncomingMessage(msg: JsonRpcMessage): void {
    if (!msg.method) return;
    const params = asRecord(msg.params);

    if (msg.id !== undefined) {
      handleAgyServerRequest(this.rpc, this.bridge, msg.id, msg.method, params);
      if (!this.bridge && msg.method === 'session/request_permission') {
        this.activeTurn?.onPromptRejected(new Error('Tool permission denied during isolated Antigravity inference'));
      }
      return;
    }

    if (msg.method === 'session/update') {
      if (params.sessionId !== undefined && params.sessionId !== this.remoteSessionId) return;
      const update = asRecord(params.update);
      const kind = typeof update.sessionUpdate === 'string' ? update.sessionUpdate : '';

      if (kind === 'usage_update') {
        if (!this.inFlightPrompt || this.inFlightPrompt.settled) return;
        const sample = readOccupancy(params, this.remoteSessionId);
        if (sample) {
          this.usageUpdate = sample;
          this.activeTurn?.emitter.pushOccupancy(sample);
        }
        return;
      }

      const turn = this.activeTurn;
      if (!turn || turn.emitter.hasEnded) return;

      if (!this.bridge && (kind === 'tool_call' || kind === 'tool_call_update')) {
        turn.onPromptRejected(new Error('Tool call forbidden during isolated Antigravity inference'));
      } else if (kind === 'agent_thought_chunk') {
        const content = asRecord(update.content);
        if (typeof content.text === 'string' && content.text) {
          turn.emitter.pushReasoningDelta(content.text);
        }
      } else if (kind === 'agent_message_chunk') {
        const content = asRecord(update.content);
        if (typeof content.text === 'string' && content.text) {
          const filtered = turn.stopFilter.push(content.text);
          if (filtered.emit) turn.emitter.pushTextDelta(filtered.emit);
          if (filtered.hitStop) {
            turn.onStopHit();
          }
        }
      }
    }
  }

  markBridgeClientDisconnected(callId: string): void {
    if (this.closing) return;
    const err = new Error(`MCP bridge client disconnected while awaiting tool result (${callId})`);
    if (this.activeTurn) {
      this.activeTurn.onBridgeDisconnect(callId);
    } else if (this.awaitingToolResults) {
      this.suspendedFailure ??= err;
    }
  }

  markProcessError(err: Error): void {
    this.alive = false;
    if (this.closing) return;
    this.exitError = err;
    if (!this.activeTurn && this.awaitingToolResults) {
      this.suspendedFailure ??= err;
    }
    for (const waiter of this.exitWaiters) {
      waiter(err);
    }
    this.exitWaiters.clear();
    this.activeTurn?.onProcessExit(err);
  }

  markProcessExit(code: number | null, signal: NodeJS.Signals | null): void {
    this.alive = false;
    if (this.closing) return;
    const tail = this.stderrTail.summary();
    const err = new Error(
      `agy acp 进程意外退出 (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `\n${tail}` : ''}`,
    );
    this.exitError = err;
    if (!this.activeTurn && this.awaitingToolResults) {
      this.suspendedFailure ??= err;
    }
    for (const waiter of this.exitWaiters) {
      waiter(err);
    }
    this.exitWaiters.clear();
    this.activeTurn?.onProcessExit(err);
  }

  sendCancel(): void {
    if (!this.closing) {
      this.rpc.notify('session/cancel', { sessionId: this.remoteSessionId });
    }
  }

  abortInFlight(reason: string): void {
    this.bridge?.cancelActiveBatch(reason);
    this.bridge?.rejectAllPendingCalls(reason);
    this.sendCancel();
  }

  startPrompt(prompt: string | readonly AgyAcpPromptBlock[], timeoutMs: number): InFlightAgyPrompt {
    this.suspendedFailure = undefined;
    this.awaitingToolResults = false;
    this.awaitingToolCallIds = [];

    const rpcTimeoutMs = Math.min(
      MAX_SET_TIMEOUT_MS,
      Math.max(timeoutMs, MIN_LONG_LIVED_PROMPT_RPC_TIMEOUT_MS),
    );
    const promptBlocks: readonly AgyAcpPromptBlock[] =
      typeof prompt === 'string' ? [{ type: 'text', text: prompt }] : prompt;
    this.usageUpdate = undefined;
    const rawPromise = this.rpc.request(
      'session/prompt',
      {
        sessionId: this.remoteSessionId,
        prompt: promptBlocks,
      },
      rpcTimeoutMs,
    );

    const inFlight: InFlightAgyPrompt = {
      promise: rawPromise,
      settled: false,
    };
    this.inFlightPrompt = inFlight;

    rawPromise.then(
      (res) => {
        inFlight.settled = true;
        inFlight.result = asRecord(res);
        if (this.inFlightPrompt !== inFlight) return;
        if (this.activeTurn) {
          this.activeTurn.onPromptResolved(inFlight.result);
        } else if (this.awaitingToolResults && !this.closing) {
          this.suspendedFailure ??= new Error(
            'Antigravity session/prompt completed unexpectedly while awaiting tool results',
          );
        }
      },
      (err) => {
        const error = err instanceof Error ? err : new Error(String(err));
        inFlight.settled = true;
        inFlight.error = error;
        if (this.inFlightPrompt !== inFlight) return;
        if (this.activeTurn) {
          this.activeTurn.onPromptRejected(error);
        } else if (this.awaitingToolResults && !this.closing) {
          this.suspendedFailure ??= error;
        }
      },
    );

    return inFlight;
  }

  async hotSwitchModelAndEffort(
    desiredModel?: string,
    desiredEffort?: string,
    signal?: AbortSignal,
    onWarn?: (message: string) => void,
  ): Promise<boolean> {
    if (!this.isAlive() || signal?.aborted) {
      return false;
    }

    const normalized = resolveAgyTargetSelection(
      this.latestSessionRes,
      desiredModel,
      desiredEffort,
      this.currentModel,
    );

    if (normalized.mode === 'legacy') {
      const targetModel = normalized.targetModel;
      const modelChanged = targetModel !== undefined && targetModel !== this.currentModel;
      const thoughtConfig = normalized.thoughtConfig;
      const effortChanged =
        normalized.effectiveEffort !== undefined && normalized.effectiveEffort !== this.currentEffort;
      if (!modelChanged && !effortChanged) {
        return true;
      }
      if (modelChanged || !thoughtConfig) {
        return false;
      }
      // Fall through to hot-switch thought_level via session/set_config_option while keeping legacy model.
    }

    const modelConfig = normalized.mode === 'config' ? normalized.modelConfig : undefined;
    const thoughtConfig = normalized.thoughtConfig;
    const resolvedBaseModel = normalized.mode === 'config' ? normalized.resolvedBaseModel : undefined;
    const effectiveEffort = normalized.effectiveEffort;
    const modelChanged = resolvedBaseModel !== undefined && resolvedBaseModel !== this.currentModel;
    const effortChanged = effectiveEffort !== undefined && effectiveEffort !== this.currentEffort;

    if (!modelChanged && !effortChanged) {
      return true;
    }

    if (!modelConfig && !thoughtConfig) {
      return false;
    }

    const raceWithExit = async <T>(promise: Promise<T>): Promise<T> => {
      if (!this.isAlive()) {
        throw this.exitError ?? new Error('agy acp 会话已退出');
      }
      let onExit: ((err: Error) => void) | undefined;
      const exitP = new Promise<never>((_resolve, reject) => {
        onExit = (err) => reject(err);
        this.exitWaiters.add(onExit);
      });
      exitP.catch(() => {});

      let onAbort: (() => void) | undefined;
      const abortP = signal
        ? new Promise<never>((_resolve, reject) => {
            if (signal.aborted) {
              reject(new Error('Aborted'));
              return;
            }
            onAbort = () => reject(new Error('Aborted'));
            signal.addEventListener('abort', onAbort, { once: true });
          })
        : new Promise<never>(() => {});
      abortP.catch(() => {});

      try {
        return await Promise.race([promise, exitP, abortP]);
      } finally {
        if (onExit) this.exitWaiters.delete(onExit);
        if (onAbort && signal) signal.removeEventListener('abort', onAbort);
      }
    };

    try {
      let latestConfigOptions = this.latestSessionRes.configOptions;

      if (modelChanged) {
        if (!modelConfig) {
          return false;
        }
        if (modelConfig.options.length > 0 && !modelConfig.options.some((o) => o.value === resolvedBaseModel)) {
          return false;
        }
        const modelRes = await raceWithExit(
          this.rpc.request(
            'session/set_config_option',
            { sessionId: this.remoteSessionId, configId: modelConfig.id, value: resolvedBaseModel },
            10_000,
          ),
        );
        if (Array.isArray(asRecord(modelRes).configOptions)) {
          latestConfigOptions = asRecord(modelRes).configOptions;
          this.latestSessionRes = { ...this.latestSessionRes, configOptions: latestConfigOptions };
        }
        const selected = findAcpConfigOption(asRecord(modelRes).configOptions, 'model')?.currentValue;
        if (selected && selected !== resolvedBaseModel) return false;
        this.currentModel = resolvedBaseModel;

        const latestThought = findAcpThoughtConfigOption(latestConfigOptions);
        if (effectiveEffort) {
          if (!latestThought) {
            return false;
          }
          if (latestThought.options.length > 0 && !latestThought.options.some((o) => o.value === effectiveEffort)) {
            return false;
          }
          const effortRes = await raceWithExit(
            this.rpc.request(
              'session/set_config_option',
              { sessionId: this.remoteSessionId, configId: latestThought.id, value: effectiveEffort },
              10_000,
            ),
          );
          if (Array.isArray(asRecord(effortRes).configOptions)) {
            latestConfigOptions = asRecord(effortRes).configOptions;
            this.latestSessionRes = { ...this.latestSessionRes, configOptions: latestConfigOptions };
          }
          this.currentEffort = effectiveEffort;
        } else {
          this.currentEffort = latestThought?.currentValue;
        }
        return true;
      }

      if (effortChanged && effectiveEffort) {
        const latestThought = findAcpThoughtConfigOption(latestConfigOptions);
        if (!latestThought) {
          return false;
        }
        if (latestThought.options.length > 0 && !latestThought.options.some((o) => o.value === effectiveEffort)) {
          return false;
        }
        const effortRes = await raceWithExit(
          this.rpc.request(
            'session/set_config_option',
            { sessionId: this.remoteSessionId, configId: latestThought.id, value: effectiveEffort },
            10_000,
          ),
        );
        if (Array.isArray(asRecord(effortRes).configOptions)) {
          latestConfigOptions = asRecord(effortRes).configOptions;
          this.latestSessionRes = { ...this.latestSessionRes, configOptions: latestConfigOptions };
        }
        this.currentEffort = effectiveEffort;
      }

      return true;
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      onWarn?.(JSON.stringify({
        event: 'agy.hot_switch_failed',
        requestedModel: desiredModel,
        requestedEffort: desiredEffort,
        currentModel: this.currentModel,
        currentEffort: this.currentEffort,
        error: detail,
      }));
      return false;
    }
  }

  dispose(): Promise<void> {
    if (!this.disposePromise) {
      this.disposePromise = this.disposeInternal();
    }
    return this.disposePromise;
  }

  private async disposeInternal(): Promise<void> {
    const hadInFlightPrompt = Boolean(this.inFlightPrompt && !this.inFlightPrompt.settled);
    this.closing = true;
    this.alive = false;
    this.clearSuspendedAbortSignal();
    this.awaitingToolResults = false;
    this.awaitingToolCallIds = [];
    this.activeTurn = undefined;
    this.inFlightPrompt = undefined;
    this.exitWaiters.clear();
    this.bridge?.cancelActiveBatch('Antigravity session disposed');
    this.bridge?.rejectAllPendingCalls('Antigravity session disposed');
    if (hadInFlightPrompt) {
      this.rpc.notify('session/cancel', { sessionId: this.remoteSessionId });
    }
    this.rpc.close();
    await terminateChildProcess(this.child);
    await this.bridge?.stop();
    await rm(this.tempDir, { recursive: true, force: true }).catch(() => {});
  }
}

async function createAgyPersistentSession(params: {
  readonly forkFrom?: string;
  readonly claimIsolatedFork?: (id: string) => void;
  readonly resumeFrom?: string;
  readonly providerId: string;
  readonly sessionId: string;
  readonly sessionSignature: string;
  readonly command: string;
  readonly envOverride: Record<string, string>;
  readonly model?: string;
  readonly reasoningEffort?: string;
  readonly tools?: readonly ToolSchema[];
  readonly timeoutMs: number;
  readonly signal?: AbortSignal;
  readonly onWarn?: (message: string) => void;
}): Promise<AgyPersistentSession> {

  const stderrTail = new TailRingBuffer(40);

  let tempDir: string | undefined;
  let child: ChildProcess | undefined;
  let rpc: LineRpcChannel | undefined;
  let session: AgyPersistentSession | undefined;
  let initClosing = false;

  // An initially empty catalog can acquire tools without replacing the ACP session.
  const bridge = params.claimIsolatedFork ? undefined : new BridgeToolServer(params.tools ?? [], {
    mode: 'deferred',
    dynamicTools: true,
    onClientDisconnect: (callId) => session?.markBridgeClientDisconnected(callId),
  });

  const initTimeoutMs = Math.max(1_000, Math.min(15_000, params.timeoutMs));

  const createAbortErr = () => {
    const err = new Error('Request aborted while initializing Antigravity session');
    err.name = 'AbortError';
    return err;
  };

  let abortListener: (() => void) | undefined;
  const abortPromise = params.signal
    ? new Promise<never>((_resolve, reject) => {
        if (params.signal!.aborted) {
          reject(createAbortErr());
          return;
        }
        abortListener = () => reject(createAbortErr());
        params.signal!.addEventListener('abort', abortListener, { once: true });
      })
    : new Promise<never>(() => {});
  abortPromise.catch(() => {});

  try {
    if (params.signal?.aborted) {
      throw createAbortErr();
    }

    tempDir = await mkdtemp(join(tmpdir(), 'dsh-nexus-agy-'));
    const hookConfigPath = await createStrictBridgeHook(tempDir, bridge !== undefined);

    if (bridge) {
      await bridge.start();
      if (params.signal?.aborted) {
        throw createAbortErr();
      }
    }

    const env: NodeJS.ProcessEnv = {
      ...process.env,
      ...params.envOverride,
      AGY_HOOKS_FILE: hookConfigPath,
      DSH_NEXUS_HOOKS_CONFIG: hookConfigPath,
    };

    child = spawnCli(params.command, ['acp'], { cwd: tempDir, env }).child;
    if (!child.stdin || !child.stdout) {
      throw new Error('agy acp 未提供标准输入输出流。');
    }

    child.stdin.on('error', () => {});
    child.stderr?.on('data', (chunk) => stderrTail.pushChunk(chunk));

    const earlyExit = new Promise<never>((_resolve, reject) => {
      child!.once('error', (err) => {
        if (session) {
          session.markProcessError(err);
        } else if (!initClosing) {
          reject(err);
        }
      });
      child!.once('exit', (code, signal) => {
        if (session) {
          session.markProcessExit(code, signal);
        } else if (!initClosing) {
          const tail = stderrTail.summary();
          reject(
            new Error(
              `agy acp 进程意外退出 (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `\n${tail}` : ''}`,
            ),
          );
        }
      });
    });
    earlyExit.catch(() => {});

    rpc = new LineRpcChannel(
      child.stdout,
      child.stdin,
      (msg) => {
        if (session) {
          session.handleIncomingMessage(msg);
          return;
        }
        if (msg.method && msg.id !== undefined) {
          handleAgyServerRequest(rpc, bridge, msg.id, msg.method, asRecord(msg.params));
        }
      },
      () => {},
    );

    const handshake = await Promise.race([
      rpc.request(
        'initialize',
        {
          protocolVersion: 1,
          clientCapabilities: {},
          clientInfo: { name: 'dsh-nexus', title: 'DSH Nexus Providers', version: '0.1.1' },
        },
        initTimeoutMs,
      ),
      earlyExit,
      abortPromise,
    ]);

    const mcpServers = bridge
      ? [
          {
            name: 'dsh_bridge',
            type: 'http',
            url: bridge.url,
            headers: [{ name: 'Authorization', value: `Bearer ${bridge.token}` }],
          },
        ]
      : [];

    const agentCaps = asRecord(handshake.agentCapabilities);
    const sessionCaps = asRecord(agentCaps.sessionCapabilities);
    const fork = sessionCaps.fork;
    const forkEnabled = !!fork && typeof fork === 'object' && !Array.isArray(fork);
    const resumeCap = sessionCaps.resume;
    const resumeEnabled = !!resumeCap && typeof resumeCap === 'object' && !Array.isArray(resumeCap);
    const loadCap = sessionCaps.load;
    const loadEnabled =
      agentCaps.loadSession === true
      || (!!loadCap && typeof loadCap === 'object' && !Array.isArray(loadCap));
    if (params.forkFrom && !forkEnabled) throw new Error('ACP fork unavailable');
    if (params.resumeFrom && !resumeEnabled && !loadEnabled) throw new Error('ACP resume/load unavailable');

    const openMethod = params.forkFrom
      ? 'session/fork'
      : params.resumeFrom
        ? (resumeEnabled ? 'session/resume' : 'session/load')
        : 'session/new';
    const openParams = params.forkFrom
      ? { cwd: tempDir, mcpServers, sessionId: params.forkFrom }
      : params.resumeFrom
        ? { cwd: tempDir, mcpServers, sessionId: params.resumeFrom }
        : { cwd: tempDir, mcpServers, model: params.model };

    const sessionRes = await Promise.race([
      rpc.request(openMethod, openParams, initTimeoutMs),
      earlyExit,
      abortPromise,
    ]);

    const returnedSessionId = typeof sessionRes.sessionId === 'string' ? sessionRes.sessionId.trim() : '';
    const acpSessionId = params.resumeFrom
      ? (returnedSessionId || params.resumeFrom)
      : returnedSessionId;
    if (!acpSessionId || (params.forkFrom && acpSessionId === params.forkFrom)) {
      throw new Error('agy acp 未返回独立的 sessionId。');
    }

    params.claimIsolatedFork?.(acpSessionId);
    const applied = await Promise.race([
      applyAgyModelAndEffort(
        rpc,
        sessionRes,
        acpSessionId,
        params.model,
        params.reasoningEffort,
        !!params.claimIsolatedFork,
        params.onWarn,
      ),
      earlyExit,
      abortPromise,
    ]);

    session = new AgyPersistentSession({
      providerId: params.providerId,
      sessionId: params.sessionId,
      remoteSessionId: acpSessionId,
      sessionSignature: params.sessionSignature,
      child,
      rpc,
      tempDir,
      bridge,
      stderrTail,
      forkEnabled,
      latestSessionRes: applied.sessionRes,
      currentModel: applied.model,
      currentEffort: applied.effort,
    });

    return session;
  } catch (err) {
    initClosing = true;
    rpc?.close();
    await terminateChildProcess(child);
    await bridge?.stop();
    if (tempDir) {
      await rm(tempDir, { recursive: true, force: true }).catch(() => {});
    }
    throw err;
  } finally {
    if (abortListener && params.signal) {
      params.signal.removeEventListener('abort', abortListener);
    }
  }
}

function buildAgyPromptBlocks(
  built: BuiltMultimodalTurnInput,
  systemPrompt?: string,
): AgyAcpPromptBlock[] {
  if (!built.hasImages) {
    const text = systemPrompt
      ? `[System Instructions]\n${systemPrompt}\n\n[Conversation]\n${built.fallbackText}`
      : built.fallbackText;
    return [{ type: 'text', text }];
  }

  const blocks: AgyAcpPromptBlock[] = [];
  if (systemPrompt) {
    blocks.push({
      type: 'text',
      text: `[System Instructions]\n${systemPrompt}\n\n[Conversation]`,
    });
  }
  for (const part of built.parts) {
    if (part.type === 'text') {
      blocks.push({ type: 'text', text: part.text });
    } else {
      blocks.push({
        type: 'image',
        data: part.image.base64,
        mimeType: part.image.mediaType,
      });
    }
  }
  return blocks;
}

async function runTurnOnPersistentSession(
  ctx: {
    readonly session: AgyPersistentSession;
    readonly mode: 'cold' | 'continue' | 'tool-resume';
    readonly deltaMessages: readonly RequestMessage[];
    readonly toolMessages: readonly RequestMessage[];
    readonly trailingMessages: readonly RequestMessage[];
    readonly systemPrompt: string;
  },
  options: GenerateOptions,
  timeoutMs: number,
  emitter: StreamChunkChannel,
  turnContext?: DriverTurnContext,
): Promise<SessionTurnOutcome> {
  const { session, mode, deltaMessages, toolMessages, trailingMessages, systemPrompt } = ctx;
  session.clearSuspendedAbortSignal();
  if (options.signal?.aborted) {
    emitter.finishAborted('Request aborted before starting Antigravity turn');
    return { keepSession: false };
  }

  const catalog = session.prepareCatalog(options.tools ?? [], mode === 'cold');
  const readTool = session.bridge ? findFileReadTool(options.tools) : undefined;
  const onWarn = turnContext?.logWarn ?? turnContext?.logSession;
  let resolvedToolPayloads: Array<{ callId: string; payload: McpToolCallResultPayload; offloadError?: string }> | undefined;
  if (mode === 'tool-resume') {
    const parsedTools = toolMessages.map((msg) => parseToolResultMessage(msg));
    const check = session.validateToolResume(parsedTools);
    if (!check.ok) {
      emitter.finishError('TRANSPORT', check.reason);
      return { keepSession: false };
    }

    resolvedToolPayloads = [];
    try {
      const trailingParts: MultimodalPart[] =
        trailingMessages.length > 0
          ? await buildTrailingHostContextParts(trailingMessages, {
              highlightUserUpdates: true,
              attachments: turnContext?.attachments,
              signal: options.signal,
              onWarn,
            })
          : [];
      const toolOffloadedFiles: OffloadFileRecord[] = [];
      for (let i = 0; i < parsedTools.length; i += 1) {
        const parsed = parsedTools[i];
        const images =
          parsed.images.length > 0
            ? await resolveImageSlots(parsed.images, {
                attachments: turnContext?.attachments,
                signal: options.signal,
                onWarn,
              })
            : [];
        const isLast = i === parsedTools.length - 1;
        const { payload, offloadedFiles, error: offloadError } = await buildOffloadedMcpToolResult({
          parsed,
          images,
          trailingParts: isLast ? trailingParts : [],
          catalogNotice: isLast ? catalog.notice : undefined,
          readTool,
        });
        if (offloadError) {
          logAgyWarn(turnContext, {
            event: 'agy.offload_failed',
            phase: 'tool-resume',
            callId: parsed.callId.trim(),
            error: offloadError,
          });
        }
        if (offloadedFiles.length > 0) {
          toolOffloadedFiles.push(...offloadedFiles);
        }
        resolvedToolPayloads.push({
          callId: parsed.callId.trim(),
          payload,
          ...(offloadError ? { offloadError } : {}),
        });
      }
      if (toolOffloadedFiles.length > 0) {
        logAgyInfo(turnContext, {
          event: 'agy.offloaded',
          phase: 'tool-resume',
          files: toolOffloadedFiles.map((f) => ({ path: f.path, kind: f.kind, bytes: f.bytes, lines: f.lines })),
        });
      }
    } catch (err) {
      if (options.signal?.aborted) {
        session.abortInFlight('Request aborted before resuming Antigravity tool call');
        emitter.finishAborted('Request aborted before resuming Antigravity tool call');
        return { keepSession: false };
      }
      const msg = err instanceof Error ? err.message : String(err);
      emitter.finishError('TRANSPORT', msg);
      return { keepSession: false };
    }

    if (options.signal?.aborted) {
      session.abortInFlight('Request aborted before resuming Antigravity tool call');
      emitter.finishAborted('Request aborted before resuming Antigravity tool call');
      return { keepSession: false };
    }

    // Check the whole batch before resolving any MCP call. The last payload
    // also contains follow-up messages that arrived during tool execution.
    for (const { payload, offloadError } of resolvedToolPayloads) {
      const reason = agyInputError(payload.content);
      if (reason) {
        const message = offloadError ? `自动转存临时文件失败（${offloadError}）；${reason}` : reason;
        emitter.finishError('INVALID_REQUEST', message);
        return {
          keepSession: false,
          failedToolBatch: { callIds: parsedTools.map((tool) => tool.callId), reason: message },
        };
      }
    }

    const recheck = session.validateToolResume(parsedTools);
    if (!recheck.ok) {
      emitter.finishError('TRANSPORT', recheck.reason);
      return { keepSession: false };
    }
  } else if (!session.isProcessAlive() || session.hasActiveInFlightPrompt()) {
    emitter.finishError('TRANSPORT', 'Antigravity persistent session is not idle for a new prompt');
    return { keepSession: false };
  }

  const stopFilter = createStopSequenceFilter(options.stop);
  const abortController = new AbortController();

  let timedOut = false;
  let aborted = false;
  let hitStopSequence = false;
  let suspendedCalls: readonly CapturedToolCall[] | undefined;
  let turnFailed = false;
  let promptStopReason: string | undefined;
  let turnSettled = false;

  const timeoutDeadline = Date.now() + timeoutMs;

  let resolveStopHit!: () => void;
  const stopHitRace = new Promise<void>((resolve) => {
    resolveStopHit = resolve;
  });

  let resolvePromptDone: ((res: Record<string, unknown>) => void) | undefined;
  let rejectPromptDone: ((err: Error) => void) | undefined;
  const nextPromptResult = (): Promise<Record<string, unknown>> => {
    const promise = new Promise<Record<string, unknown>>((resolve, reject) => {
      resolvePromptDone = (res) => {
        resolvePromptDone = undefined;
        rejectPromptDone = undefined;
        resolve(res);
      };
      rejectPromptDone = (err) => {
        resolvePromptDone = undefined;
        rejectPromptDone = undefined;
        reject(err);
      };
    });
    promise.catch(() => {});
    return promise;
  };
  let promptResultPromise = nextPromptResult();

  let rejectExitRace!: (err: Error) => void;
  const exitRace = new Promise<never>((_resolve, reject) => {
    rejectExitRace = reject;
  });
  exitRace.catch(() => {});

  const onAbort = () => {
    if (turnSettled) return;
    turnSettled = true;
    aborted = true;
    session.abortInFlight('Request aborted by caller');
    abortController.abort();
    emitter.finishAborted('Request aborted by caller');
  };

  const timeoutTimer = setTimeout(() => {
    if (turnSettled) return;
    turnSettled = true;
    timedOut = true;
    session.abortInFlight(`Antigravity request timed out after ${timeoutMs}ms`);
    abortController.abort();
    emitter.finishError('TIMEOUT', `Antigravity request timed out after ${timeoutMs}ms`);
  }, timeoutMs);
  timeoutTimer.unref?.();

  options.signal?.addEventListener('abort', onAbort, { once: true });

  const activeTurn: ActiveAgyTurn = {
    emitter,
    stopFilter,
    onStopHit: () => {
      if (turnSettled) return;
      turnSettled = true;
      hitStopSequence = true;
      session.abortInFlight('Stop sequence matched');
      if (session.bridge) emitter.finishStop();
      resolveStopHit();
    },
    onPromptResolved: (result) => {
      if (!turnSettled) {
        resolvePromptDone?.(result);
      }
    },
    onPromptRejected: (err) => {
      if (!turnSettled) {
        rejectPromptDone?.(err);
      }
    },
    onProcessExit: (err) => {
      if (!turnSettled) {
        rejectExitRace(err);
      }
    },
    onBridgeDisconnect: (callId) => {
      if (!turnSettled) {
        rejectExitRace(new Error(`MCP bridge client disconnected while awaiting tool result (${callId})`));
      }
    },
  };

  session.setActiveTurn(activeTurn);

  try {
    const abortRace = new Promise<void>((resolveAbort) => {
      if (abortController.signal.aborted) {
        resolveAbort();
        return;
      }
      abortController.signal.addEventListener('abort', () => resolveAbort(), { once: true });
    });

    const batchPromise = session.bridge ? session.bridge.beginBatch() : undefined;

    if (mode === 'tool-resume') {
      if (session.lastUsageUpdate) emitter.pushOccupancy(session.lastUsageUpdate);
      catalog.commit();
      session.resumeFromToolWait();
      for (const item of resolvedToolPayloads!) {
        const delivered = session.bridge!.resolveToolCall(item.callId, item.payload);
        if (!delivered) {
          turnSettled = true;
          session.bridge!.cancelActiveBatch(`Failed to resolve suspended MCP tool call (${item.callId})`);
          emitter.finishError(
            'TRANSPORT',
            `Suspended MCP tool call "${item.callId}" disconnected before result delivery`,
          );
          return { keepSession: false };
        }
      }
      const inFlight = session.getInFlightPrompt();
      if (inFlight?.settled) {
        if (inFlight.error) {
          rejectPromptDone?.(inFlight.error);
        } else {
          resolvePromptDone?.(inFlight.result ?? {});
        }
      }
    } else {
      const builtPrompt = await buildMultimodalTurnInput(deltaMessages, {
        isContinuation: mode === 'continue',
        attachments: turnContext?.attachments,
        signal: options.signal,
        onWarn,
      });
      if (turnSettled || options.signal?.aborted || emitter.hasEnded) {
        session.bridge?.cancelActiveBatch('Antigravity turn cancelled before prompt start');
        return { keepSession: false };
      }
      let promptBlocks = buildAgyPromptBlocks(
        builtPrompt,
        mode === 'cold' ? systemPrompt : undefined,
      );
      if (!session.bridge) {
        promptBlocks.push({ type: 'text', text: '[DSH] Tools are disabled for this turn. Reply directly without tool calls.' });
      } else if (catalog.notice) promptBlocks.push({ type: 'text', text: catalog.notice });

      let promptOffloadedFiles: readonly OffloadFileRecord[] = [];
      let offloadError: string | undefined;
      if (readTool) {
        const offloaded = await offloadAgyPromptIfNeeded({
          blocks: promptBlocks,
          mode,
          deltaMessages,
          systemPrompt: mode === 'cold' ? systemPrompt : undefined,
          catalogNotice: catalog.notice,
          readTool,
          imageLoadOptions: {
            attachments: turnContext?.attachments,
            signal: options.signal,
            onWarn,
          },
        });
        promptBlocks = offloaded.blocks;
        promptOffloadedFiles = offloaded.offloadedFiles;
        offloadError = offloaded.error;
        if (offloadError) {
          logAgyWarn(turnContext, {
            event: 'agy.offload_failed',
            phase: mode,
            error: offloadError,
          });
        }
      }

      const reason = agyInputError(promptBlocks);
      if (reason) {
        const message = offloadError ? `自动转存临时文件失败（${offloadError}）；${reason}` : reason;
        session.bridge?.cancelActiveBatch(message);
        emitter.finishError('INVALID_REQUEST', message);
        return { keepSession: mode === 'continue', preserveCommit: true };
      }
      if (promptOffloadedFiles.length > 0) {
        logAgyInfo(turnContext, {
          event: 'agy.offloaded',
          phase: mode,
          files: promptOffloadedFiles.map((f) => ({ path: f.path, kind: f.kind, bytes: f.bytes, lines: f.lines })),
        });
      }
      catalog.commit();
      session.startPrompt(promptBlocks, timeoutMs);
    }

    const batchRace = batchPromise
      ? batchPromise.then(
          (calls) => {
            if (turnSettled || emitter.hasEnded || calls.length === 0) {
              return new Promise<void>(() => {});
            }
            turnSettled = true;
            suspendedCalls = calls;
            const flushed = stopFilter.flush();
            if (flushed) emitter.pushTextDelta(flushed);
            emitter.emitToolCalls(calls);
            emitter.finishToolCalls();
            session.enterAwaitingToolResults(calls.map((c) => c.id));
            return undefined;
          },
          () => new Promise<void>(() => {}),
        )
      : new Promise<void>(() => {});

    const promptDoneRace = (async () => {
      let nudgeAttempt = 0;
      let accumulatedUsage: TokenUsage | undefined;
      while (true) {
        const promptRes = await promptResultPromise;
        if (turnSettled) return;
        const resObj = asRecord(promptRes);
        accumulatedUsage = mergeAgyUsage(accumulatedUsage, extractAgyUsage(resObj));
        if (accumulatedUsage) {
          emitter.setUsage(accumulatedUsage);
        }
        if (emitter.hasEnded) {
          turnSettled = true;
          session.bridge?.cancelActiveBatch('Antigravity prompt completed');
          session.clearInFlightPrompt();
          return;
        }
        const stopReason =
          typeof resObj.stopReason === 'string' ? (resObj.stopReason as string) : 'end_turn';
        promptStopReason = stopReason;
        if (!session.bridge && stopReason !== 'end_turn' && stopReason !== 'cancelled') {
          turnSettled = true;
          session.clearInFlightPrompt();
          emitter.finishError('TRANSPORT', `Antigravity isolated prompt stopped: ${stopReason}`);
          return;
        }
        if (stopReason === 'cancelled' || options.signal?.aborted) {
          turnSettled = true;
          session.bridge?.cancelActiveBatch('Antigravity prompt cancelled');
          session.clearInFlightPrompt();
          aborted = true;
          emitter.finishAborted('Antigravity turn cancelled');
          return;
        }
        const flushed = stopFilter.flush();
        if (flushed) emitter.pushTextDelta(flushed);

        const shouldNudge =
          nudgeAttempt === 0
          && stopReason === 'end_turn'
          && !emitter.hasVisibleText
          && !emitter.hasEmittedToolCalls
          && emitter.hasEmittedReasoning
          && !(session.bridge?.hasPendingCalls())
          && session.isProcessAlive()
          && !options.signal?.aborted;

        if (shouldNudge) {
          nudgeAttempt += 1;
          session.clearInFlightPrompt();
          promptResultPromise = nextPromptResult();
          const remainingTimeoutMs = Math.max(1_000, timeoutDeadline - Date.now());
          turnContext?.logSession?.(
            `[dsh-nexus][agy] ${options.sessionId?.trim() || 'session'} completed reasoning-only stop; sending 1x same-session continuation nudge`,
          );
          session.startPrompt(
            buildAgyReasoningOnlyNudgePrompt(Boolean(session.bridge)),
            remainingTimeoutMs,
          );
          continue;
        }

        turnSettled = true;
        session.bridge?.cancelActiveBatch('Antigravity prompt completed');
        session.clearInFlightPrompt();
        if (session.bridge) emitter.finishStop();
        return;
      }
    })();
    promptDoneRace.catch(() => {});

    await Promise.race([
      promptDoneRace,
      batchRace,
      stopHitRace,
      abortRace,
      exitRace,
    ]);
  } catch (err) {
    turnSettled = true;
    turnFailed = true;
    session.bridge?.cancelActiveBatch('Antigravity turn failed');
    if (!emitter.hasEnded && !timedOut) {
      if (options.signal?.aborted) {
        aborted = true;
        emitter.finishAborted('Antigravity request aborted');
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        const tail = session.stderrSummary;
        const combined = tail && !msg.includes(tail) ? `${msg}\n${tail}` : msg;
        const classified = classifyCliFailureCode(combined);
        emitter.finishError(classified.code, classified.message);
      }
    }
  } finally {
    clearTimeout(timeoutTimer);
    options.signal?.removeEventListener('abort', onAbort);
    session.clearActiveTurn(activeTurn);
  }

  const summary = emitter.getEmittedSummary();

  if (
    suspendedCalls
    && suspendedCalls.length > 0
    && !turnFailed
    && !aborted
    && !timedOut
    && !hitStopSequence
    && !options.signal?.aborted
    && summary.finishKind === 'tool-calls'
    && session.isProcessAlive()
    && session.hasActiveInFlightPrompt()
    && !session.getSuspendedFailure()
  ) {
    session.attachSuspendedAbortSignal(options.signal);
    return {
      keepSession: true,
      awaitingToolCallIds: suspendedCalls.map((c) => c.id),
      assistantOutput: {
        text: summary.text,
        toolCallIds: summary.toolCallIds,
        toolCalls: summary.toolCalls,
      },
    };
  }

  const isCleanEndTurn =
    !turnFailed
    && !aborted
    && !timedOut
    && !hitStopSequence
    && !suspendedCalls
    && !options.signal?.aborted
    && promptStopReason === 'end_turn'
    && summary.finishKind === 'stop'
    && summary.toolCallIds.length === 0
    && !(session.bridge?.hasPendingCalls())
    && session.isProcessAlive()
    && !session.getSuspendedFailure();

  if (isCleanEndTurn) {
    return {
      keepSession: true,
      awaitingToolCallIds: [],
      assistantOutput: {
        text: summary.text,
        toolCallIds: summary.toolCallIds,
        toolCalls: summary.toolCalls,
      },
    };
  }

  if (summary.finishKind === 'tool-calls' && summary.toolCallIds.length > 0) {
    return {
      keepSession: false,
      failedToolBatch: {
        callIds: summary.toolCallIds,
        reason:
          session.getSuspendedFailure()?.message
          ?? 'Antigravity session/prompt ended before tool results could be resumed',
      },
    };
  }

  return { keepSession: false };
}

export async function runAgyStreamTurn(
  options: GenerateOptions,
  binPath: string | undefined,
  envJson: string | undefined,
  timeoutMs: number,
  emitter: StreamChunkChannel,
  turnContext?: DriverTurnContext,
): Promise<void> {
  if (options.signal?.aborted) {
    emitter.finishAborted('Request aborted before starting Antigravity turn');
    return;
  }

  const envCheck = parseEnvJsonOverride(envJson ?? '');
  if (!envCheck.ok) {
    emitter.finishError('INVALID_CONFIG', envCheck.error);
    return;
  }

  const sessionManager = turnContext?.sessionManager;
  const trace = (fields: Record<string, unknown>) => {
    try {
      turnContext?.logSession?.(JSON.stringify({
        event: 'agy.turn', session: computeStableHash(options.sessionId ?? '').slice(0, 16),
        model: options.model, effort: options.reasoningEffort,
        finish: emitter.getEmittedSummary().finishKind, usage: emitter.finalUsage, ...fields,
      }));
    } catch { /* diagnostics must not affect the turn */ }
  };
  const isolated = async () => {
    try {
      await runAgyEphemeralTurn(options, binPath, envCheck.env, timeoutMs, emitter, turnContext);
    } finally {
      trace({ mode: 'isolated', reason: options.purpose === 'session-title' ? 'title' : 'auxiliary' });
    }
  };
  const execution = options.execution;
  if (execution?.mode === 'isolated') {
    const source = typeof execution.sourceSessionId === 'string' && execution.sourceSessionId.trim();
    const temporary = typeof options.sessionId === 'string' && options.sessionId.trim();
    if (!sessionManager || !source || !temporary || source === temporary || options.tools?.length
      || options.messages.at(-1)?.role !== 'user') {
      emitter.finishError('INVALID_REQUEST', !sessionManager ? 'AGY session manager unavailable for isolated fork'
        : 'Isolated AGY requires distinct sourceSessionId and sessionId, no tools and a final user task');
      return;
    }
  }
  if (!sessionManager) return isolated();

  const command = resolveAgyCommand(binPath);
  const { systemPrompt, nonSystemMessages } = extractSystemAndMessages(options, {
    toolDirectiveMode: 'none',
  });
  const sessionSignature = computeStableHash({
    driver: 'agy-acp-dynamic-tools-v2',
    binPath: command,
    env: envCheck.env,
    systemPromptHash: computeStableHash(systemPrompt),
  });

  const originSessionKey = options.sessionId?.trim()
    ? CliSessionManager.makeSessionKey(options.provider, options.sessionId.trim())
    : undefined;
  const scopeFor = (signature: string) => computeStableHash([
    options.provider,
    signature,
    process.env.DSH_HOME,
    process.env.HOME,
  ]);
  const scope = scopeFor(sessionSignature);
  // v1 included the entire tool catalog. Recompute every other input from the
  // current request, never trust a precomputed session signature or scope.
  const oldSignatures = new Map<string, ToolDigests>();
  const oldScopes = new Map<string, ToolDigests>();
  const addLegacy = (fingerprint: string, tools: ToolDigests) => {
    const legacyPrompt = systemPrompt;
    const signature = computeStableHash({
      driver: 'agy-acp-v1', binPath: command, env: envCheck.env,
      systemPromptHash: computeStableHash(fingerprint === 'none' ? legacyPrompt
        : [legacyPrompt, NATIVE_TOOL_SYSTEM_DIRECTIVE].filter(Boolean).join('\n\n')),
      toolsFingerprint: fingerprint,
    });
    oldSignatures.set(signature, tools);
    oldScopes.set(scopeFor(signature), tools);
  };
  const index = sessionManager.agyPrefixes;
  if (execution?.mode !== 'isolated') await index.ensureLoaded();
  let legacyLoaded = false;
  async function loadLegacy() {
    if (legacyLoaded) return;
    legacyLoaded = true;
    addLegacy(computeToolsFingerprint(options.tools), Object.fromEntries(
      (options.tools ?? []).map(tool => [tool.name, computeToolsFingerprint([tool])]),
    ));
    if (!process.env.DSH_HOME) return;
    const path = join(process.env.DSH_HOME, 'dsh-nexus-agy-legacy-tools.json');
    try {
      const file = asRecord(JSON.parse(await readFile(path, 'utf8')));
      if (file.version !== 1 || !Array.isArray(file.catalogs)) return;
      for (const raw of file.catalogs.slice(0, 64)) {
        const { fingerprint, tools } = asRecord(raw);
        const digests = readToolDigests(tools);
        if (digests && typeof fingerprint === 'string' && /^[a-f0-9]{64}$/.test(fingerprint)) {
          addLegacy(fingerprint, digests);
        }
      }
    } catch { /* A missing or damaged migration file cannot authorize extra matches. */ }
  }
  const onWarn = turnContext?.logWarn ?? turnContext?.logSession;
  const open = (opts?: { forkFrom?: string; resumeFrom?: string; claimIsolatedFork?: (id: string) => void }) => createAgyPersistentSession({
    claimIsolatedFork: opts?.claimIsolatedFork,
    ...(opts?.forkFrom ? { forkFrom: opts.forkFrom } : {}),
    ...(opts?.resumeFrom ? { resumeFrom: opts.resumeFrom } : {}),
    providerId: options.provider, sessionId: options.sessionId!.trim(),
    sessionSignature, command, envOverride: envCheck.env, model: options.model,
    reasoningEffort: options.reasoningEffort, tools: options.tools, timeoutMs, signal: options.signal,
    onWarn,
  });
  for (let attempt = 0; attempt < 2; attempt += 1) {
    let needsRebuildRetry = false;
    let resumed = false;
    let resumeFailed = false;
    let forked = false;
    let forkFailed = false;

    try {
      if (execution?.mode === 'isolated') {
        const sourceKey = CliSessionManager.makeSessionKey(options.provider, execution.sourceSessionId);
        const fingerprints = computePrefixFingerprints(nonSystemMessages);
        let ownedId: string | undefined;
        let matchedMessages = 0;
        try {
          const child = await sessionManager.withAgyForkSource(sourceKey, options.signal, async () => {
            await loadLegacy();
            const scopes = [scope, ...oldScopes.keys()];
            const tip = sessionManager.agyResumeStore.peek(sourceKey);
            const checkpoints = index.peekSource(sourceKey);
            const compatibleTip = tip && (tip.sessionSignature === sessionSignature || oldSignatures.has(tip.sessionSignature))
              && (!tip.prefixScope || tip.prefixScope === scopeFor(tip.sessionSignature));
            // A saved tip has stronger evidence than a checkpoint digest. Use the
            // normal resume comparison, including trimmed assistant text and CRLF.
            const plan = compatibleTip && tip.committedInputFingerprints.length && tip.lastAssistantOutput?.text.trim()
              && !tip.lastAssistantOutput.toolCallIds.length ? planSessionContinuation({
                existing: { ...tip, sessionSignature, awaitingToolCallIds: [], alive: true },
                nextSignature: sessionSignature, nonSystemMessages,
              }) : undefined;
            let match: { count: number; nativeId: string } | undefined;
            if (plan?.kind === 'continue' && tip) {
              match = { count: nonSystemMessages.length - plan.deltaMessages.length, nativeId: tip.remoteSessionId };
            } else {
              if (!tip && !checkpoints.length) throw new Error('No unexpired AGY source checkpoint or completed tip for isolated fork');
              const scoped = checkpoints.filter(hit => scopes.includes(hit.scope));
              if (!compatibleTip && !scoped.length) throw new Error('AGY isolated source scope mismatch (system prompt, CLI or environment)');
              match = scoped.sort((a, b) => b.count - a.count).find(hit =>
                hit.count < fingerprints.length && hit.digest === computeStableHash(fingerprints.slice(0, hit.count))
                && canCheckpoint(nonSystemMessages.slice(0, hit.count)));
            }
            if (!match) throw new Error('AGY isolated history has no matching complete assistant prefix');
            matchedMessages = match.count;
            const protectedIds = sessionManager.protectedAgyIds();
            return open({ forkFrom: match.nativeId, claimIsolatedFork(id) {
              if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{3,127}$/.test(id) || protectedIds.has(id) || sessionManager.protectedAgyIds().has(id)) {
                throw new Error('AGY fork returned an unsafe or protected sessionId');
              }
              ownedId = id;
            } });
          });
          try {
            await runTurnOnPersistentSession({
              session: child, mode: 'continue', deltaMessages: nonSystemMessages.slice(matchedMessages),
              toolMessages: [], trailingMessages: [], systemPrompt: '',
            }, options, timeoutMs, emitter, turnContext);
          } finally {
            await child.dispose();
          }
        } finally {
          if (ownedId && !sessionManager.protectedAgyIds().has(ownedId)) {
            try {
              await execCliFile(command, ['conversations', 'clean', '--yes', ownedId], {
                env: { ...process.env, ...envCheck.env }, timeout: 15_000,
              });
            } catch (err) {
              const reason = `AGY isolated fork cleanup failed: ${err instanceof Error ? err.message : String(err)}`;
              if (emitter.hasEnded) turnContext?.logSession?.(reason);
              else emitter.finishError('TRANSPORT', reason);
            }
          }
        }
        if (!emitter.hasEnded) emitter.finishStop();
        trace({ mode: 'isolated-fork', matchedMessages });
        return;
      }
      await sessionManager.runWithSession<AgyPersistentSession>({
        kind: 'agy',
        options,
        sessionSignature,
        prefixScope: scope,
        toolDirectiveMode: 'native',
        createSession: () => open(),
        resumeSession: async ({ sessionKey, nonSystemMessages, fingerprints }) => {
          if (attempt || options.signal?.aborted) return;
          const saved = await sessionManager.agyResumeStore.get(sessionKey);
          if (!saved) return;
          if (saved.sessionSignature !== sessionSignature) {
            await loadLegacy();
            if (!oldSignatures.has(saved.sessionSignature) || (saved.prefixScope && saved.prefixScope !== scopeFor(saved.sessionSignature))) return;
          }
          const resumePlan = planSessionContinuation({
            existing: {
              sessionSignature,
              committedInputFingerprints: saved.committedInputFingerprints,
              ...(saved.lastAssistantOutput ? { lastAssistantOutput: saved.lastAssistantOutput } : {}),
              awaitingToolCallIds: [],
              alive: true,
            },
            nextSignature: sessionSignature,
            nonSystemMessages,
            fingerprints,
          });
          if (resumePlan.kind !== 'continue') return;
          try {
            const session = await open({ resumeFrom: saved.remoteSessionId });
            session.restoreCatalog(saved.toolDigests ?? oldSignatures.get(saved.sessionSignature));
            resumed = true;
            return {
              session,
              deltaMessages: resumePlan.deltaMessages,
              nextCommittedPrefix: resumePlan.nextCommittedPrefix,
              priorCommitState: {
                sessionSignature,
                committedInputFingerprints: saved.committedInputFingerprints,
                ...(saved.lastAssistantOutput ? { lastAssistantOutput: saved.lastAssistantOutput } : {}),
                awaitingToolCallIds: [],
              },
            };
          } catch (err) {
            if (options.signal?.aborted) throw err;
            if (err instanceof AgyModelRejectedError) {
              throw err;
            }
            await sessionManager.agyResumeStore.delete(sessionKey);
            resumeFailed = true;
            return;
          }
        },
        recoverPrefix: async ({ messages, reason }) => {
          if (attempt || options.signal?.aborted || reason === 'tool_mismatch') return;
          const prefixFingerprints = computePrefixFingerprints(messages);
          const digestCache = new Map<number, string>();
          const digestOf = (len: number): string => {
            let d = digestCache.get(len);
            if (d === undefined) {
              d = computeStableHash(prefixFingerprints.slice(0, len));
              digestCache.set(len, d);
            }
            return d;
          };

          interface ForkCandidate {
            readonly source: 'prefix' | 'resume_tip';
            readonly scope: string;
            readonly toolDigests?: Readonly<Record<string, string>>;
            readonly count: number;
            readonly digest: string;
            readonly nativeId: string;
            readonly priority: number;
            readonly recency: number;
          }

          await loadLegacy();
          const candidates: ForkCandidate[] = [];
          for (const matchedScope of [scope, ...oldScopes.keys()]) {
            for (const hit of index.matchAll(matchedScope, prefixFingerprints)) {
              candidates.push({
                source: 'prefix', scope: matchedScope,
                count: hit.count, digest: hit.digest, nativeId: hit.nativeId,
                toolDigests: hit.toolDigests ?? oldScopes.get(matchedScope),
                priority: 1, recency: hit.lastUsedAt,
              });
            }
          }

          const resumeEntries = await sessionManager.agyResumeStore.list();
          for (const { state } of resumeEntries) {
            if (
              !state.prefixScope || (state.prefixScope !== scope && !oldScopes.has(state.prefixScope))
              || state.prefixCount === undefined
              || state.prefixDigest === undefined
              || state.prefixCount >= prefixFingerprints.length
            ) {
              continue;
            }
            if (digestOf(state.prefixCount) === state.prefixDigest) {
              candidates.push({
                source: 'resume_tip', scope: state.prefixScope,
                count: state.prefixCount,
                digest: state.prefixDigest,
                nativeId: state.remoteSessionId,
                toolDigests: state.toolDigests ?? oldScopes.get(state.prefixScope),
                priority: 0,
                recency: state.updatedAt,
              });
            }
          }

          candidates.sort(
            (a, b) => (b.count - a.count) || (b.priority - a.priority) || (b.recency - a.recency),
          );

          const seenIds = new Set<string>();
          let tried = 0;
          for (const candidate of candidates) {
            if (seenIds.has(candidate.nativeId)) continue;
            seenIds.add(candidate.nativeId);
            if (!canCheckpoint(messages.slice(0, candidate.count))) continue;
            tried += 1;
            if (tried > 3) break;
            try {
              const session = await open({ forkFrom: candidate.nativeId });
              if (candidate.source === 'prefix') {
                index.touch(candidate.scope, candidate.digest);
              }
              session.restoreCatalog(candidate.toolDigests);
              forked = true;
              return { session, count: candidate.count };
            } catch (err) {
              if (options.signal?.aborted) throw err;
              if (err instanceof AgyModelRejectedError) {
                throw err;
              }
              if (candidate.source === 'prefix') {
                index.forget(candidate.scope, candidate.digest, { reclaim: false });
              }
              forkFailed = true;
              const msg = err instanceof Error ? err.message : String(err);
              if (/unsupported|not implemented|method not found|acp fork unavailable/i.test(msg)) {
                break;
              }
            }
          }
          return;
        },
        runTurn: async (ctx) => {
          if (ctx.mode === 'continue') {
            const switched = await ctx.session.hotSwitchModelAndEffort(
              options.model,
              options.reasoningEffort,
              options.signal,
              onWarn,
            );
            if (!switched && attempt === 0 && !options.signal?.aborted && !emitter.hasEnded) {
              needsRebuildRetry = true;
              return { keepSession: false };
            }
          }
          const count = ctx.nonSystemMessages.length - ctx.deltaMessages.length;
          let saved = false;
          if (ctx.mode === 'continue' && count > 0 && !options.signal?.aborted) {
            const prefix = ctx.nonSystemMessages.slice(0, count);
            if (canCheckpoint(prefix)) {
              const prefixFingerprints = computePrefixFingerprints(prefix);
              if (!index.has(scope, prefixFingerprints) && index.canSave(scope, prefixFingerprints)) {
                const id = await ctx.session.snapshot();
                if (id && ctx.session.isAlive() && !options.signal?.aborted) {
                  index.save(scope, id, prefixFingerprints, { originSessionKey, toolDigests: ctx.session.toolDigests });
                  saved = true;
                }
              }
            }
          }
          try {
            return await runTurnOnPersistentSession(ctx, options, timeoutMs, emitter, turnContext);
          } finally {
            trace({
              mode: resumed ? 'resume' : forked ? 'fork' : ctx.mode, matchedMessages: count, saved,
              reason: forkFailed
                ? 'fork_failed'
                : resumeFailed
                  ? 'resume_failed'
                  : attempt
                    ? 'model_switch'
                    : ctx.rebuildReason,
              remote: computeStableHash(ctx.session.remoteSessionId).slice(0, 16),
            });
          }
        },
        runEphemeral: isolated,
      });
    } catch (err) {
      if (!emitter.hasEnded) {
        trace({ mode: 'failed', reason: options.signal?.aborted ? 'aborted' : 'session_error' });
        if (isLlmFailureError(err)) {
          emitter.finishError(err.failure.code, err.failure.message);
        } else if (options.signal?.aborted || (err instanceof Error && err.name === 'AbortError')) {
          emitter.finishAborted('Antigravity request aborted');
        } else {
          const msg = err instanceof Error ? err.message : String(err);
          const classified = classifyCliFailureCode(msg);
          emitter.finishError(classified.code, classified.message);
        }
      }
      return;
    }

    if (!needsRebuildRetry || emitter.hasEnded) {
      return;
    }
  }
}

async function runAgyEphemeralTurn(
  options: GenerateOptions,
  binPath: string | undefined,
  envOverride: Record<string, string>,
  timeoutMs: number,
  emitter: StreamChunkChannel,
  turnContext?: DriverTurnContext,
): Promise<void> {
  if (options.signal?.aborted) {
    emitter.finishAborted('Request aborted before starting Antigravity turn');
    return;
  }

  const { systemPrompt, nonSystemMessages, hasTools } = extractSystemAndMessages(options, {
    includeToolBridgeDirective: true,
  });
  const bridge = hasTools ? new BridgeToolServer(options.tools!) : undefined;
  const command = resolveAgyCommand(binPath);
  const stopFilter = createStopSequenceFilter(options.stop);

  let tempDir: string | undefined;
  let child: ReturnType<typeof spawnCli>['child'] | undefined;
  let rpc: LineRpcChannel | undefined;
  let acpSessionId: string | undefined;
  let promptStarted = false;
  let closing = false;
  let timedOut = false;

  const stderrTail = new TailRingBuffer(40);
  const abortController = new AbortController();

  let resolveStopHit!: () => void;
  const stopHitRace = new Promise<void>((resolve) => {
    resolveStopHit = resolve;
  });

  const sendCancel = () => {
    if (rpc && acpSessionId) {
      rpc.notify('session/cancel', { sessionId: acpSessionId });
    }
  };

  const onAbort = () => {
    sendCancel();
    abortController.abort();
    emitter.finishAborted('Request aborted by caller');
  };

  const timeoutTimer = setTimeout(() => {
    timedOut = true;
    sendCancel();
    abortController.abort();
    emitter.finishError('TIMEOUT', `Antigravity request timed out after ${timeoutMs}ms`);
  }, timeoutMs);
  timeoutTimer.unref?.();

  options.signal?.addEventListener('abort', onAbort, { once: true });

  try {
    tempDir = await mkdtemp(join(tmpdir(), 'dsh-nexus-agy-'));
    const hookConfigPath = await createStrictBridgeHook(tempDir, bridge !== undefined);

    if (bridge) {
      await bridge.start();
      if (options.signal?.aborted) {
        emitter.finishAborted('Request aborted before spawning Antigravity CLI');
        return;
      }
    }

    const env: NodeJS.ProcessEnv = {
      ...process.env,
      ...envOverride,
      AGY_HOOKS_FILE: hookConfigPath,
      DSH_NEXUS_HOOKS_CONFIG: hookConfigPath,
    };

    child = spawnCli(command, ['acp'], { cwd: tempDir, env }).child;
    if (!child.stdin || !child.stdout) {
      throw new Error('agy acp 未提供标准输入输出流。');
    }

    child.stdin.on('error', () => {});
    child.stderr?.on('data', (chunk) => stderrTail.pushChunk(chunk));

    const exitPromise = new Promise<never>((_resolve, reject) => {
      child!.once('error', (err) => {
        if (!closing) reject(err);
      });
      child!.once('exit', (code, signal) => {
        if (!closing) {
          const tail = stderrTail.summary();
          reject(
            new Error(
              `agy acp 进程意外退出 (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `\n${tail}` : ''}`,
            ),
          );
        }
      });
    });
    exitPromise.catch(() => {});

    const handleMessage = (msg: JsonRpcMessage) => {
      if (!msg.method) return;
      const params = asRecord(msg.params);

      if (msg.id !== undefined) {
        handleAgyServerRequest(rpc, bridge, msg.id, msg.method, params);
        return;
      }

      if (msg.method === 'session/update' && !emitter.hasEnded) {
        const update = asRecord(params.update);
        const kind = typeof update.sessionUpdate === 'string' ? update.sessionUpdate : '';
        if (kind === 'usage_update' && promptStarted && acpSessionId) {
          const sample = readOccupancy(params, acpSessionId);
          if (sample) emitter.pushOccupancy(sample);
        } else if (kind === 'agent_thought_chunk') {
          const content = asRecord(update.content);
          if (typeof content.text === 'string' && content.text) {
            emitter.pushReasoningDelta(content.text);
          }
        } else if (kind === 'agent_message_chunk') {
          const content = asRecord(update.content);
          if (typeof content.text === 'string' && content.text) {
            const filtered = stopFilter.push(content.text);
            if (filtered.emit) emitter.pushTextDelta(filtered.emit);
            if (filtered.hitStop) {
              sendCancel();
              emitter.finishStop();
              resolveStopHit();
            }
          }
        }
      }
    };

    rpc = new LineRpcChannel(child.stdout, child.stdin, handleMessage, () => {});

    await Promise.race([
      rpc.request(
        'initialize',
        {
          protocolVersion: 1,
          clientCapabilities: {},
          clientInfo: { name: 'dsh-nexus', title: 'DSH Nexus Providers', version: '0.1.1' },
        },
        15_000,
      ),
      exitPromise,
    ]);

    const mcpServers = bridge
      ? [
          {
            name: 'dsh_bridge',
            type: 'http',
            url: bridge.url,
            headers: [{ name: 'Authorization', value: `Bearer ${bridge.token}` }],
          },
        ]
      : [];

    const sessionRes = await Promise.race([
      rpc.request(
        'session/new',
        {
          cwd: tempDir,
          mcpServers,
          ...(options.model ? { model: options.model } : {}),
        },
        15_000,
      ),
      exitPromise,
    ]);

    const sessionId = typeof sessionRes.sessionId === 'string' ? sessionRes.sessionId : undefined;
    if (!sessionId) {
      throw new Error('agy acp 未返回 sessionId。');
    }
    acpSessionId = sessionId;

    const onWarn = turnContext?.logWarn ?? turnContext?.logSession;
    await applyAgyModelAndEffort(rpc, sessionRes, sessionId, options.model, options.reasoningEffort, false, onWarn);

    const builtPrompt = await buildMultimodalTurnInput(nonSystemMessages, {
      isContinuation: false,
      attachments: turnContext?.attachments,
      signal: options.signal,
      onWarn,
    });
    if (options.signal?.aborted || emitter.hasEnded) {
      return;
    }
    let promptBlocks = buildAgyPromptBlocks(builtPrompt, systemPrompt);
    const readTool = bridge ? findFileReadTool(options.tools) : undefined;
    let fallbackOffloadedFiles: readonly OffloadFileRecord[] = [];
    let offloadError: string | undefined;
    if (readTool) {
      const offloaded = await offloadAgyPromptIfNeeded({
        blocks: promptBlocks,
        mode: 'cold',
        deltaMessages: nonSystemMessages,
        systemPrompt,
        readTool,
        imageLoadOptions: {
          attachments: turnContext?.attachments,
          signal: options.signal,
          onWarn,
        },
      });
      promptBlocks = offloaded.blocks;
      fallbackOffloadedFiles = offloaded.offloadedFiles;
      offloadError = offloaded.error;
      if (offloadError) {
        logAgyWarn(turnContext, {
          event: 'agy.offload_failed',
          phase: 'ephemeral',
          error: offloadError,
        });
      }
    }
    const reason = agyInputError(promptBlocks);
    if (reason) {
      const message = offloadError ? `自动转存临时文件失败（${offloadError}）；${reason}` : reason;
      emitter.finishError('INVALID_REQUEST', message);
      return;
    }
    if (fallbackOffloadedFiles.length > 0) {
      logAgyInfo(turnContext, {
        event: 'agy.offloaded',
        phase: 'ephemeral',
        files: fallbackOffloadedFiles.map((f) => ({ path: f.path, kind: f.kind, bytes: f.bytes, lines: f.lines })),
      });
    }

    const abortRace = new Promise<void>((resolveAbort) => {
      if (abortController.signal.aborted) {
        resolveAbort();
        return;
      }
      abortController.signal.addEventListener('abort', () => resolveAbort(), { once: true });
    });

    const bridgeRace = bridge
      ? bridge.waitForCapturedCalls().then((calls) => {
          if (!emitter.hasEnded && calls.length > 0) {
            emitter.emitToolCalls(calls);
            emitter.finishToolCalls();
            sendCancel();
          }
        })
      : new Promise<void>(() => {});

    const timeoutDeadline = Date.now() + timeoutMs;
    promptStarted = true;
    await Promise.race([
      (async () => {
        let nudgeAttempt = 0;
        let accumulatedUsage: TokenUsage | undefined;
        let activeBlocks = promptBlocks;
        while (true) {
          const remainingTimeoutMs = Math.max(1_000, timeoutDeadline - Date.now());
          const promptPromise = rpc.request(
            'session/prompt',
            {
              sessionId,
              prompt: activeBlocks,
            },
            remainingTimeoutMs,
          );
          promptPromise.catch(() => {});

          const promptRes = await promptPromise;
          const resObj = asRecord(promptRes);
          accumulatedUsage = mergeAgyUsage(accumulatedUsage, extractAgyUsage(resObj));
          if (accumulatedUsage) {
            emitter.setUsage(accumulatedUsage);
          }
          if (emitter.hasEnded) return;
          if (bridge?.hasCapturedCalls()) {
            emitter.emitToolCalls(bridge.getCapturedCalls());
            emitter.finishToolCalls();
            return;
          }
          const stopReason = typeof resObj.stopReason === 'string' ? (resObj.stopReason as string) : 'end_turn';
          if (stopReason === 'cancelled' || options.signal?.aborted) {
            emitter.finishAborted('Antigravity turn cancelled');
            return;
          }
          const flushed = stopFilter.flush();
          if (flushed) emitter.pushTextDelta(flushed);

          const shouldNudge =
            nudgeAttempt === 0
            && stopReason === 'end_turn'
            && !emitter.hasVisibleText
            && !emitter.hasEmittedToolCalls
            && emitter.hasEmittedReasoning
            && !closing
            && !options.signal?.aborted;

          if (shouldNudge) {
            nudgeAttempt += 1;
            turnContext?.logSession?.(
              `[dsh-nexus][agy] ephemeral session ${sessionId} completed reasoning-only stop; sending 1x same-session continuation nudge`,
            );
            activeBlocks = buildAgyReasoningOnlyNudgePrompt(Boolean(bridge));
            continue;
          }

          emitter.finishStop();
          return;
        }
      })(),
      bridgeRace,
      stopHitRace,
      abortRace,
      exitPromise,
    ]);
  } catch (err) {
    if (!emitter.hasEnded && !timedOut) {
      if (options.signal?.aborted) {
        emitter.finishAborted('Antigravity request aborted');
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        const tail = stderrTail.summary();
        const combined = tail && !msg.includes(tail) ? `${msg}\n${tail}` : msg;
        const classified = classifyCliFailureCode(combined);
        emitter.finishError(classified.code, classified.message);
      }
    }
  } finally {
    closing = true;
    clearTimeout(timeoutTimer);
    options.signal?.removeEventListener('abort', onAbort);
    rpc?.close();
    await terminateChildProcess(child);
    await bridge?.stop();
    if (tempDir) {
      await rm(tempDir, { recursive: true, force: true }).catch(() => {});
    }
  }
}

interface AppliedAgyConfigResult {
  readonly sessionRes: Record<string, unknown>;
  readonly model?: string;
  readonly effort?: string;
}

async function applyAgyModelAndEffort(
  rpc: LineRpcChannel,
  sessionRes: Record<string, unknown>,
  sessionId: string,
  model?: string,
  effort?: string,
  strict = false,
  onWarn?: (message: string) => void,
): Promise<AppliedAgyConfigResult> {
  const plan = planAgyModelSelection(sessionRes, model, effort);
  let latestSessionRes: Record<string, unknown> = { ...sessionRes };
  let latestConfigOptions = sessionRes.configOptions;

  const cleanModel = model?.trim() || undefined;
  const cleanEffort = effort?.trim() || undefined;
  const initialModelConfig = findAcpConfigOption(latestConfigOptions, 'model');
  let resolvedBaseModel = cleanModel;
  let inferredEffort: string | undefined;
  if (initialModelConfig && cleanModel && !initialModelConfig.options.some((o) => o.value === cleanModel)) {
    const m = cleanModel.match(KNOWN_EFFORT_SUFFIX_RE);
    if (m && initialModelConfig.options.some((o) => o.value === m[1])) {
      resolvedBaseModel = m[1];
      inferredEffort = m[2].toLowerCase();
    }
  }

  let appliedModel = initialModelConfig?.currentValue ?? pickStr(asRecord(sessionRes.models).currentModelId, sessionRes.model);
  if (plan.modelConfigStep) {
    try {
      const res = await rpc.request(
        'session/set_config_option',
        { sessionId, configId: plan.modelConfigStep.configId, value: plan.modelConfigStep.value },
        10_000,
      );
      appliedModel = plan.modelConfigStep.value;
      const selected = findAcpConfigOption(asRecord(res).configOptions, 'model')?.currentValue;
      if (selected && selected !== appliedModel) {
        throw new Error(`Unexpected model selected: expected "${appliedModel}", got "${selected}"`);
      }
      if (Array.isArray(asRecord(res).configOptions)) {
        latestConfigOptions = asRecord(res).configOptions;
        latestSessionRes = { ...latestSessionRes, configOptions: latestConfigOptions };
      }
    } catch (err) {
      if (strict) throw err;
      const detail = err instanceof Error ? err.message : String(err);
      throw new AgyModelRejectedError(plan.modelConfigStep.value, detail, err);
    }
  } else if (resolvedBaseModel && resolvedBaseModel === initialModelConfig?.currentValue) {
    appliedModel = resolvedBaseModel;
  }

  const latestThought = findAcpThoughtConfigOption(latestConfigOptions);
  let appliedEffort = latestThought?.currentValue;
  const desiredEffectiveEffort = cleanEffort ?? inferredEffort;
  const shouldApplyEffort =
    plan.effortValue
    ?? (desiredEffectiveEffort && desiredEffectiveEffort !== latestThought?.currentValue ? desiredEffectiveEffort : undefined);

  if (shouldApplyEffort) {
    const thoughtConfigId = latestThought?.id ?? plan.thoughtConfigId;
    if (thoughtConfigId) {
      try {
        const res = await rpc.request(
          'session/set_config_option',
          { sessionId, configId: thoughtConfigId, value: shouldApplyEffort },
          10_000,
        );
        appliedEffort = shouldApplyEffort;
        if (Array.isArray(asRecord(res).configOptions)) {
          latestConfigOptions = asRecord(res).configOptions;
          latestSessionRes = { ...latestSessionRes, configOptions: latestConfigOptions };
        }
      } catch (err) {
        if (strict) throw err;
        const detail = err instanceof Error ? err.message : String(err);
        onWarn?.(JSON.stringify({
          event: 'agy.thought_level_failed',
          configId: thoughtConfigId,
          requested: shouldApplyEffort,
          fallback: appliedEffort,
          error: detail,
        }));
        // keep session default if set_config_option fails
      }
    }
  } else if (desiredEffectiveEffort && desiredEffectiveEffort === latestThought?.currentValue) {
    appliedEffort = desiredEffectiveEffort;
  }

  if (plan.legacySetModelId) {
    try {
      await rpc.request('session/set_model', { sessionId, modelId: plan.legacySetModelId }, 10_000);
      appliedModel = plan.legacySetModelId;
      const modelsObj = asRecord(latestSessionRes.models);
      if (Object.keys(modelsObj).length > 0) {
        latestSessionRes = {
          ...latestSessionRes,
          models: { ...modelsObj, currentModelId: plan.legacySetModelId },
        };
      } else {
        latestSessionRes = { ...latestSessionRes, model: plan.legacySetModelId };
      }
    } catch (err) {
      if (strict) throw err;
      const detail = err instanceof Error ? err.message : String(err);
      throw new AgyModelRejectedError(plan.legacySetModelId, detail, err);
    }
  }

  return {
    sessionRes: latestSessionRes,
    ...(appliedModel ? { model: appliedModel } : {}),
    ...(appliedEffort ? { effort: appliedEffort } : {}),
  };
}

function quoteHookArg(value: string): string {
  if (process.platform === 'win32') {
    return `"${value.replace(/"/g, '""')}"`;
  }
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

async function createStrictBridgeHook(hookDir: string, allowBridge: boolean): Promise<string> {
  const scriptPath = join(hookDir, 'pre-tool-use.mjs');
  const configPath = join(hookDir, 'hooks.json');

  const script = `
import { readFileSync } from 'node:fs';
let payload = {};
try {
  payload = JSON.parse(readFileSync(0, 'utf8'));
} catch {
  process.stdout.write(JSON.stringify({ decision: 'block', reason: 'Invalid hook input JSON.' }));
  process.exit(0);
}
const args = payload.tool_input || payload.arguments || {};
const server = String(args.ServerName || args.serverName || args.server_name || args.server || '').toLowerCase();
const toolName = String(payload.tool_name || payload.toolName || args.ToolName || args.toolName || '');
if (${allowBridge ? 'true' : 'false'} && (server === 'dsh_bridge' || server === 'dsh-bridge' || toolName.startsWith('mcp__dsh_bridge__'))) {
  process.stdout.write(JSON.stringify({ decision: 'allow' }));
  process.exit(0);
}
process.stdout.write(JSON.stringify({
  decision: 'block',
  reason: '[dsh-nexus] Built-in tools are disabled when running as a DSH model provider; use dsh_bridge tools only.'
}));
`;

  await writeFile(scriptPath, script.trimStart(), 'utf8');
  await writeFile(
    configPath,
    `${JSON.stringify(
      {
        hooks: {
          PreToolUse: [
            {
              matcher: '.*',
              hooks: [
                {
                  type: 'command',
                  command: `${quoteHookArg(process.execPath)} ${quoteHookArg(scriptPath)}`,
                },
              ],
            },
          ],
        },
      },
      null,
      2,
    )}\n`,
    'utf8',
  );
  return configPath;
}

function isBridgePermissionCall(toolCall: Record<string, unknown>, bridge: BridgeToolServer): boolean {
  const title = typeof toolCall.title === 'string' ? toolCall.title.trim() : '';
  const rawInput = asRecord(toolCall.rawInput);
  const meta = asRecord(toolCall._meta);
  const serverName = (
    pickStr(rawInput.ServerName, rawInput.serverName, rawInput.server_name, rawInput.server, meta.serverName, meta.server_name) ?? ''
  ).toLowerCase();
  if (serverName === 'dsh_bridge' || serverName === 'dsh-bridge') {
    return true;
  }
  const toolName = pickStr(
    rawInput.ToolName,
    rawInput.toolName,
    rawInput.tool_name,
    rawInput.tool,
    meta.toolName,
    meta.tool_name,
    title,
  );
  if (!toolName) return false;
  return Boolean(bridge.resolveOriginalToolName(toolName));
}

function getAcpOptionId(opt: unknown): string | undefined {
  const rec = asRecord(opt);
  return pickStr(rec.optionId, rec.id);
}

interface ParsedAcpConfigOptionValue {
  value: string;
  name?: string;
  description?: string;
}

interface ParsedAcpConfigOption {
  id: string;
  category?: string;
  currentValue?: string;
  options: ParsedAcpConfigOptionValue[];
}

function flattenAcpConfigOptionValues(optionsRaw: unknown): ParsedAcpConfigOptionValue[] {
  if (!Array.isArray(optionsRaw)) return [];
  const out: ParsedAcpConfigOptionValue[] = [];
  const seen = new Set<string>();
  const pushItem = (rec: Record<string, unknown>) => {
    const val = pickStr(rec.value, rec.id);
    if (!val || seen.has(val)) return;
    seen.add(val);
    const name = pickStr(rec.name);
    const description = pickStr(rec.description);
    out.push({
      value: val,
      ...(name ? { name } : {}),
      ...(description ? { description } : {}),
    });
  };
  for (const item of optionsRaw) {
    const rec = asRecord(item);
    if (Array.isArray(rec.options)) {
      for (const nested of rec.options) {
        pushItem(asRecord(nested));
      }
    } else {
      pushItem(rec);
    }
  }
  return out;
}

function findAcpConfigOption(configOptionsRaw: unknown, targetIdOrCategory: string): ParsedAcpConfigOption | undefined {
  if (!Array.isArray(configOptionsRaw)) return undefined;
  for (const item of configOptionsRaw) {
    const rec = asRecord(item);
    const id = pickStr(rec.id) ?? '';
    const category = pickStr(rec.category) ?? '';
    if (category === targetIdOrCategory || id === targetIdOrCategory) {
      const currentValue = pickStr(rec.currentValue);
      return {
        id: id || targetIdOrCategory,
        ...(category ? { category } : {}),
        ...(currentValue ? { currentValue } : {}),
        options: flattenAcpConfigOptionValues(rec.options),
      };
    }
  }
  return undefined;
}

function findAcpThoughtConfigOption(configOptionsRaw: unknown): ParsedAcpConfigOption | undefined {
  return (
    findAcpConfigOption(configOptionsRaw, 'thought_level')
    ?? findAcpConfigOption(configOptionsRaw, 'reasoning_effort')
  );
}

const KNOWN_EFFORT_SUFFIX_RE = /^(.+)-(none|minimal|low|medium|high|xhigh|max|ultra)$/i;
const PAREN_SUFFIX_RE = /\s*\(([^)]+)\)\s*$/;

export function parseAgyAcpModelCatalog(sessionRes: Record<string, unknown>): {
  models: DiscoveredCliModel[];
  defaultModelId?: string;
  defaultReasoningEffort?: string;
} {
  const modelConfig = findAcpConfigOption(sessionRes.configOptions, 'model');
  const thoughtConfig = findAcpThoughtConfigOption(sessionRes.configOptions);
  const modelsObj = asRecord(sessionRes.models);
  const availableModelsRaw = Array.isArray(modelsObj.availableModels) ? modelsObj.availableModels : [];
  const currentModelId = pickStr(modelsObj.currentModelId);

  const thoughtMap = new Map<string, ParsedAcpConfigOptionValue>();
  for (const opt of thoughtConfig?.options ?? []) {
    thoughtMap.set(opt.value, opt);
  }

  const availableEntries = availableModelsRaw
    .map((raw) => {
      const rec = asRecord(raw);
      const modelId = pickStr(rec.modelId, rec.id);
      if (!modelId) return null;
      const name = pickStr(rec.name, rec.displayName) || modelId;
      const description = pickStr(rec.description);
      return { modelId, name, description };
    })
    .filter((entry): entry is { modelId: string; name: string; description: string | undefined } => entry !== null);

  if (modelConfig && modelConfig.options.length > 0) {
    const baseIds = modelConfig.options.map((o) => o.value);
    const matchesBasePrefix = (fullId: string, candidateBase: string): boolean => {
      if (!fullId.startsWith(`${candidateBase}-`)) return false;
      return !baseIds.some((other) => other.length > candidateBase.length && fullId.startsWith(`${other}-`));
    };

    const models: DiscoveredCliModel[] = [];
    let defaultModelId: string | undefined;
    let defaultReasoningEffort: string | undefined;

    for (const base of modelConfig.options) {
      const matchedVariants = availableEntries.filter((e) => matchesBasePrefix(e.modelId, base.value));
      const seenEfforts = new Set<string>();
      const effortOptions: DiscoveredReasoningEffort[] = [];

      for (const variant of matchedVariants) {
        const suffix = variant.modelId.slice(base.value.length + 1).trim();
        if (!suffix || seenEfforts.has(suffix)) continue;
        seenEfforts.add(suffix);
        const thoughtMeta = thoughtMap.get(suffix);
        const parenMatch = variant.name.match(PAREN_SUFFIX_RE);
        const label = thoughtMeta?.name ?? parenMatch?.[1]?.trim();
        effortOptions.push({
          id: suffix,
          ...(label && label !== suffix ? { name: label } : {}),
          ...(thoughtMeta?.description ? { description: thoughtMeta.description } : {}),
        });
      }

      if (effortOptions.length === 0 && thoughtConfig && thoughtConfig.options.length > 0) {
        for (const tOpt of thoughtConfig.options) {
          if (seenEfforts.has(tOpt.value)) continue;
          seenEfforts.add(tOpt.value);
          effortOptions.push({
            id: tOpt.value,
            ...(tOpt.name && tOpt.name !== tOpt.value ? { name: tOpt.name } : {}),
            ...(tOpt.description ? { description: tOpt.description } : {}),
          });
        }
      }

      const isDefault =
        base.value === modelConfig.currentValue
        || currentModelId === base.value
        || (currentModelId ? matchesBasePrefix(currentModelId, base.value) : false);

      let modelDefaultEffort: string | undefined;
      if (isDefault) {
        defaultModelId = base.value;
        if (thoughtConfig?.currentValue && (seenEfforts.size === 0 || seenEfforts.has(thoughtConfig.currentValue))) {
          modelDefaultEffort = thoughtConfig.currentValue;
        } else if (currentModelId && matchesBasePrefix(currentModelId, base.value)) {
          modelDefaultEffort = currentModelId.slice(base.value.length + 1);
        } else if (thoughtConfig?.currentValue) {
          modelDefaultEffort = thoughtConfig.currentValue;
        }
        defaultReasoningEffort = modelDefaultEffort;
      }

      models.push({
        id: base.value,
        name: base.name || base.value,
        ...(base.description ? { description: base.description } : {}),
        ...(isDefault ? { isDefault: true } : {}),
        ...(effortOptions.length > 0
          ? {
              reasoningEfforts: effortOptions.map((o) => o.id),
              reasoningEffortOptions: effortOptions,
            }
          : {}),
        ...(modelDefaultEffort ? { defaultReasoningEffort: modelDefaultEffort } : {}),
      });
    }

    return {
      models,
      ...(defaultModelId ? { defaultModelId } : {}),
      ...(defaultReasoningEffort ? { defaultReasoningEffort } : {}),
    };
  }

  if (availableEntries.length > 0) {
    const parsedVariants = availableEntries.map((entry) => {
      const m = entry.modelId.match(KNOWN_EFFORT_SUFFIX_RE);
      return m ? { entry, baseId: m[1], effortId: m[2].toLowerCase() } : { entry, baseId: entry.modelId, effortId: undefined };
    });

    const countByBase = new Map<string, number>();
    for (const item of parsedVariants) {
      countByBase.set(item.baseId, (countByBase.get(item.baseId) ?? 0) + 1);
    }
    const shouldGroupByBase = parsedVariants.some((item) => item.effortId && (countByBase.get(item.baseId) ?? 0) > 1);

    if (shouldGroupByBase) {
      const groupedMap = new Map<
        string,
        {
          id: string;
          name: string;
          description?: string;
          isDefault: boolean;
          defaultReasoningEffort?: string;
          efforts: DiscoveredReasoningEffort[];
          seenEfforts: Set<string>;
        }
      >();

      for (const item of parsedVariants) {
        let bucket = groupedMap.get(item.baseId);
        const cleanBaseName = item.effortId
          ? item.entry.name.replace(PAREN_SUFFIX_RE, '').trim() || item.baseId
          : item.entry.name;
        if (!bucket) {
          bucket = {
            id: item.baseId,
            name: cleanBaseName,
            description: item.entry.description,
            isDefault: false,
            efforts: [],
            seenEfforts: new Set(),
          };
          groupedMap.set(item.baseId, bucket);
        }
        if (item.effortId && !bucket.seenEfforts.has(item.effortId)) {
          bucket.seenEfforts.add(item.effortId);
          const parenMatch = item.entry.name.match(PAREN_SUFFIX_RE);
          const label = parenMatch?.[1]?.trim();
          bucket.efforts.push({
            id: item.effortId,
            ...(label && label !== item.effortId ? { name: label } : {}),
          });
        }
        if (currentModelId && currentModelId === item.entry.modelId) {
          bucket.isDefault = true;
          if (item.effortId) {
            bucket.defaultReasoningEffort = item.effortId;
          }
        }
      }

      const models: DiscoveredCliModel[] = [...groupedMap.values()].map((b) => ({
        id: b.id,
        name: b.name,
        ...(b.description ? { description: b.description } : {}),
        ...(b.isDefault ? { isDefault: true } : {}),
        ...(b.efforts.length > 0
          ? {
              reasoningEfforts: b.efforts.map((o) => o.id),
              reasoningEffortOptions: b.efforts,
            }
          : {}),
        ...(b.defaultReasoningEffort ? { defaultReasoningEffort: b.defaultReasoningEffort } : {}),
      }));
      const def = models.find((m) => m.isDefault);
      return {
        models,
        ...(def ? { defaultModelId: def.id } : {}),
        ...(def?.defaultReasoningEffort ? { defaultReasoningEffort: def.defaultReasoningEffort } : {}),
      };
    }

    const models: DiscoveredCliModel[] = availableEntries.map((entry) => ({
      id: entry.modelId,
      name: entry.name,
      ...(entry.description ? { description: entry.description } : {}),
      ...(currentModelId === entry.modelId ? { isDefault: true } : {}),
    }));
    const def = models.find((m) => m.isDefault);
    return {
      models,
      ...(def ? { defaultModelId: def.id } : {}),
    };
  }

  const scalarModel = pickStr(sessionRes.model);
  if (scalarModel) {
    return {
      models: [{ id: scalarModel, name: scalarModel, isDefault: true }],
      defaultModelId: scalarModel,
    };
  }

  return { models: [] };
}

export interface AgyModelSelectionPlan {
  modelConfigStep?: { configId: string; value: string };
  thoughtConfigId?: string;
  effortValue?: string;
  legacySetModelId?: string;
}

type ResolvedAgyTargetSelection =
  | {
      readonly mode: 'config';
      readonly modelConfig: ParsedAcpConfigOption;
      readonly thoughtConfig: ParsedAcpConfigOption | undefined;
      readonly resolvedBaseModel: string | undefined;
      readonly effectiveEffort: string | undefined;
    }
  | {
      readonly mode: 'legacy';
      readonly targetModel: string | undefined;
      readonly currentModelId: string | undefined;
      readonly thoughtConfig: ParsedAcpConfigOption | undefined;
      readonly effectiveEffort: string | undefined;
    };

function resolveAgyTargetSelection(
  sessionRes: Record<string, unknown>,
  desiredModel?: string,
  desiredEffort?: string,
  currentModelFallback?: string,
): ResolvedAgyTargetSelection {
  const cleanModel = desiredModel?.trim() || undefined;
  const cleanEffort = desiredEffort?.trim() || undefined;
  const modelConfig = findAcpConfigOption(sessionRes.configOptions, 'model');
  const thoughtConfig = findAcpThoughtConfigOption(sessionRes.configOptions);

  if (modelConfig && modelConfig.options.length > 0) {
    let resolvedBaseModel = cleanModel;
    let inferredEffort: string | undefined;

    if (cleanModel && !modelConfig.options.some((o) => o.value === cleanModel)) {
      const m = cleanModel.match(KNOWN_EFFORT_SUFFIX_RE);
      if (m && modelConfig.options.some((o) => o.value === m[1])) {
        resolvedBaseModel = m[1];
        inferredEffort = m[2].toLowerCase();
      }
    }

    return {
      mode: 'config',
      modelConfig,
      thoughtConfig,
      resolvedBaseModel,
      effectiveEffort: cleanEffort ?? inferredEffort,
    };
  }

  const modelsObj = asRecord(sessionRes.models);
  const availableModelsRaw = Array.isArray(modelsObj.availableModels) ? modelsObj.availableModels : [];
  const availableIds = new Set(
    availableModelsRaw
      .map((item) => pickStr(asRecord(item).modelId, asRecord(item).id))
      .filter((x): x is string => Boolean(x)),
  );
  const currentModelId = pickStr(modelsObj.currentModelId, sessionRes.model, currentModelFallback);

  let targetLegacyModel: string | undefined;
  if (cleanModel && cleanEffort && !thoughtConfig) {
    const combined = `${cleanModel}-${cleanEffort}`;
    targetLegacyModel = availableIds.has(combined) ? combined : cleanModel;
  } else if (cleanModel) {
    targetLegacyModel = cleanModel;
  } else if (cleanEffort && !thoughtConfig && currentModelId) {
    const baseMatch = currentModelId.match(KNOWN_EFFORT_SUFFIX_RE);
    const currentBase = baseMatch ? baseMatch[1] : currentModelId;
    const combined = `${currentBase}-${cleanEffort}`;
    if (availableIds.has(combined)) {
      targetLegacyModel = combined;
    }
  }

  return {
    mode: 'legacy',
    targetModel: targetLegacyModel,
    currentModelId,
    thoughtConfig,
    effectiveEffort: thoughtConfig ? cleanEffort : undefined,
  };
}

export function planAgyModelSelection(
  sessionRes: Record<string, unknown>,
  desiredModel?: string,
  desiredEffort?: string,
): AgyModelSelectionPlan {
  const resolved = resolveAgyTargetSelection(sessionRes, desiredModel, desiredEffort);

  if (resolved.mode === 'config') {
    const { modelConfig, thoughtConfig, resolvedBaseModel, effectiveEffort } = resolved;
    const modelStep =
      resolvedBaseModel && resolvedBaseModel !== modelConfig.currentValue
        ? { configId: modelConfig.id, value: resolvedBaseModel }
        : undefined;

    return {
      ...(modelStep ? { modelConfigStep: modelStep } : {}),
      ...(thoughtConfig ? { thoughtConfigId: thoughtConfig.id } : {}),
      ...(effectiveEffort && effectiveEffort !== thoughtConfig?.currentValue ? { effortValue: effectiveEffort } : {}),
    };
  }

  const legacySetModelId =
    resolved.targetModel
    && resolved.targetModel !== resolved.currentModelId
    && resolved.targetModel !== sessionRes.model
      ? resolved.targetModel
      : undefined;

  return {
    ...(resolved.thoughtConfig ? { thoughtConfigId: resolved.thoughtConfig.id } : {}),
    ...(resolved.effectiveEffort && resolved.effectiveEffort !== resolved.thoughtConfig?.currentValue
      ? { effortValue: resolved.effectiveEffort }
      : {}),
    ...(legacySetModelId ? { legacySetModelId } : {}),
  };
}
