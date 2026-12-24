import type { ChildProcess } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { tmpdir } from 'node:os';
import { BridgeToolServer, type CapturedToolCall } from '../bridge/mcp-tool-bridge.js';
import { execCliFile, spawnCli } from '../cli/cli-spawn.js';
import { LineRpcChannel, TailRingBuffer, type JsonRpcMessage } from '../cli/line-rpc.js';
import type { DiscoveredCliModel, DiscoveredReasoningEffort } from '../shared/types.js';
import {
  classifyCliFailureCode,
  isLlmFailureError,
  type AttachmentStoreLike,
  type GenerateOptions,
  type RequestMessage,
  type ToolSchema,
} from './dsh-llm-types.js';
import { asRecord, extractFirstLine, pickPositiveInt, pickStr, terminateChildProcess, type CliProbeResult, type DriverTurnContext } from './driver-types.js';
import {
  buildMultimodalTurnInput,
  buildTrailingHostContextParts,
  resolveImageSlots,
  type BuiltMultimodalTurnInput,
  type MultimodalPart,
} from './image-loader.js';
import {
  computeStableHash,
  computeToolsFingerprint,
  createStopSequenceFilter,
  extractSystemAndMessages,
} from './prompt-serializer.js';
import { CliSessionManager, type ManagedCliSession, type SessionTurnOutcome } from './session-manager.js';
import type { StreamChunkChannel } from './stream-emitter.js';
import {
  buildCodexDynamicToolSpecs,
  parseToolResultMessage,
  toCodexDynamicToolResponse,
  type CodexDynamicToolResponse,
} from './tool-result-format.js';

export const FALLBACK_CODEX_MODELS: readonly DiscoveredCliModel[] = [
  {
    id: 'gpt-5.4',
    name: 'GPT-5.4',
    reasoningEfforts: ['low', 'medium', 'high', 'xhigh'],
    reasoningEffortOptions: [
      { id: 'low', name: 'Low' },
      { id: 'medium', name: 'Medium' },
      { id: 'high', name: 'High' },
      { id: 'xhigh', name: 'XHigh' },
    ],
    defaultReasoningEffort: 'medium',
  },
  {
    id: 'gpt-5.3-codex',
    name: 'GPT-5.3 Codex',
    reasoningEfforts: ['low', 'medium', 'high', 'xhigh'],
    reasoningEffortOptions: [
      { id: 'low', name: 'Low' },
      { id: 'medium', name: 'Medium' },
      { id: 'high', name: 'High' },
      { id: 'xhigh', name: 'XHigh' },
    ],
    defaultReasoningEffort: 'medium',
  },
  {
    id: 'gpt-5-codex',
    name: 'GPT-5 Codex',
    reasoningEfforts: ['low', 'medium', 'high'],
    reasoningEffortOptions: [
      { id: 'low', name: 'Low' },
      { id: 'medium', name: 'Medium' },
      { id: 'high', name: 'High' },
    ],
    defaultReasoningEffort: 'medium',
  },
];

export function resolveCodexCommand(binPath?: string): string {
  const clean = binPath?.trim();
  return clean || 'codex';
}

export async function probeCodexCli(binPath?: string): Promise<CliProbeResult> {
  const command = resolveCodexCommand(binPath);
  let version: string | undefined;
  let executable = command;
  try {
    const res = await execCliFile(command, ['--version'], { env: process.env, timeout: 8_000 });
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
    const items = await probeLiveCodexModels(command);
    const models = parseCodexModelList(items);
    if (models.length > 0) {
      return {
        installed: true,
        ...(version ? { version } : {}),
        executable,
        supportsImageInput: true,
        models,
      };
    }
    return {
      installed: true,
      ...(version ? { version } : {}),
      executable,
      supportsImageInput: true,
      error: 'codex app-server model/list 未返回模型，已使用默认列表。',
      models: [...FALLBACK_CODEX_MODELS],
    };
  } catch (err) {
    return {
      installed: true,
      ...(version ? { version } : {}),
      executable,
      supportsImageInput: true,
      error: `实时探测 Codex 模型列表失败，已回退默认列表：${err instanceof Error ? err.message : String(err)}`,
      models: [...FALLBACK_CODEX_MODELS],
    };
  }
}

async function probeLiveCodexModels(command: string): Promise<unknown[]> {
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
    env: process.env,
  });

  if (!child.stdin || !child.stdout) {
    await terminateChildProcess(child);
    throw new Error('codex app-server 未提供标准输入输出流。');
  }

  const stderrTail = new TailRingBuffer(20);
  child.stderr?.on('data', (chunk) => stderrTail.pushChunk(chunk));
  child.stdin.on('error', () => {});

  let rpc: LineRpcChannel | undefined;
  let onExit: ((code: number | null, signal: NodeJS.Signals | null) => void) | undefined;
  let onError: ((err: Error) => void) | undefined;

  try {
    const earlyExit = new Promise<never>((_resolve, reject) => {
      onError = (err) => reject(err);
      onExit = (code, signal) => {
        const tail = stderrTail.summary();
        reject(
          new Error(
            `codex app-server 在返回 model/list 前退出 (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `\n${tail}` : ''}`,
          ),
        );
      };
      child.once('error', onError);
      child.once('exit', onExit);
    });

    rpc = new LineRpcChannel(child.stdout, child.stdin, () => {}, () => {});

    await Promise.race([
      rpc.request(
        'initialize',
        {
          clientInfo: { name: 'dsh-nexus', title: 'DSH Nexus Providers', version: '0.1.1' },
          capabilities: { experimentalApi: true },
        },
        8_000,
      ),
      earlyExit,
    ]);
    rpc.notify('initialized', {});

    const allItems: unknown[] = [];
    let cursor: string | undefined;
    for (let page = 0; page < 5; page += 1) {
      const res = await Promise.race([
        rpc.request('model/list', { limit: 100, ...(cursor ? { cursor } : {}) }, 8_000),
        earlyExit,
      ]);
      const rec = asRecord(res);
      const batch = Array.isArray(rec.data)
        ? rec.data
        : Array.isArray(rec.models)
          ? rec.models
          : [];
      allItems.push(...batch);
      const next = typeof rec.nextCursor === 'string' && rec.nextCursor.trim() ? rec.nextCursor.trim() : undefined;
      if (!next || batch.length === 0) break;
      cursor = next;
    }

    return allItems;
  } finally {
    if (onError) child.removeListener('error', onError);
    if (onExit) child.removeListener('exit', onExit);
    rpc?.close();
    await terminateChildProcess(child);
  }
}

const CODEX_APP_SERVER_ARGS = [
  'app-server',
  '--stdio',
  '-c',
  'features.multi_agent=false',
  '-c',
  'features.multi_agent_v2=false',
] as const;

const DYNAMIC_TOOL_COALESCE_MS = 25;
const DYNAMIC_TOOL_MAX_COALESCE_MS = 100;

export type CodexTurnInputItem =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly url: string };

function toCodexTurnInput(built: BuiltMultimodalTurnInput): CodexTurnInputItem[] {
  if (built.parts.length === 0) {
    return [{ type: 'text', text: built.fallbackText }];
  }
  return built.parts.map((part): CodexTurnInputItem => {
    if (part.type === 'text') {
      return { type: 'text', text: part.text };
    }
    return {
      type: 'image',
      url: `data:${part.image.mediaType};base64,${part.image.base64}`,
    };
  });
}

function serializeDynamicToolArguments(raw: unknown): string {
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    return trimmed || '{}';
  }
  if (raw === undefined || raw === null) {
    return '{}';
  }
  try {
    return JSON.stringify(raw);
  } catch {
    return '{}';
  }
}

interface PendingDynamicToolCall {
  readonly rpcId: string | number;
  readonly call: CapturedToolCall;
  readonly turnId?: string;
}

interface PreparedDynamicToolReply {
  readonly callId: string;
  readonly rpcId: string | number;
  readonly response: CodexDynamicToolResponse;
}

interface CodexActiveTurnHandler {
  onNotification(method: string, params: Record<string, unknown>): void;
  onBridgeToolCalls(calls: readonly CapturedToolCall[]): void;
  onDynamicToolCalls(calls: readonly CapturedToolCall[]): void;
  onProcessError(err: Error): void;
  onProcessExit(code: number | null, signal: NodeJS.Signals | null): void;
}

export function buildCodexSessionSignature(params: {
  readonly binPath?: string;
  readonly model: string;
  readonly systemPrompt: string;
  readonly tools?: readonly ToolSchema[];
}): string {
  return computeStableHash({
    kind: 'codex',
    binPath: resolveCodexCommand(params.binPath),
    model: params.model,
    systemHash: computeStableHash(params.systemPrompt),
    toolsFingerprint: computeToolsFingerprint(params.tools),
  });
}

function handleCodexServerRequest(
  rpc: LineRpcChannel,
  id: string | number,
  method: string,
  params: Record<string, unknown>,
): void {
  if (
    method === 'item/commandExecution/requestApproval'
    || method === 'item/fileChange/requestApproval'
  ) {
    rpc.replyResult(id, { decision: 'decline' });
    return;
  }
  if (method === 'item/permissions/requestApproval') {
    rpc.replyResult(id, { permissions: {}, scope: 'turn' });
    return;
  }
  if (method === 'mcpServer/elicitation/request') {
    const serverName = typeof params.serverName === 'string' ? params.serverName : '';
    rpc.replyResult(id, {
      action: serverName === 'dsh_bridge' || serverName === 'dsh-bridge' ? 'accept' : 'decline',
    });
    return;
  }
  rpc.replyError(id, -32601, `Unsupported server request: ${method}`);
}

export type CodexSessionToolMode = 'bridge' | 'native';

export interface CreateCodexSessionParams {
  readonly providerId: string;
  readonly sessionId: string;
  readonly sessionSignature: string;
  readonly binPath?: string;
  readonly model: string;
  readonly systemPrompt: string;
  readonly tools?: readonly ToolSchema[];
  readonly toolMode?: CodexSessionToolMode;
  readonly reasoningEffort?: string;
  readonly includeThreadReasoningEffort?: boolean;
  readonly startupTimeoutMs: number;
  readonly signal?: AbortSignal;
}

export interface CodexRunTurnParams {
  readonly options: GenerateOptions;
  readonly promptText?: string;
  readonly input?: readonly CodexTurnInputItem[];
  readonly timeoutMs: number;
  readonly emitter: StreamChunkChannel;
}

export interface CodexResumeToolTurnParams {
  readonly options: GenerateOptions;
  readonly toolMessages: readonly RequestMessage[];
  readonly trailingMessages?: readonly RequestMessage[];
  readonly attachments?: AttachmentStoreLike;
  readonly timeoutMs: number;
  readonly emitter: StreamChunkChannel;
  readonly onWarn?: (message: string) => void;
}

export class CodexPersistentSession implements ManagedCliSession {
  readonly kind = 'codex' as const;
  readonly providerId: string;
  readonly sessionId: string;
  readonly remoteSessionId: string;
  readonly pid: number | undefined;
  readonly sessionSignature: string;

  private readonly child: ChildProcess;
  private readonly rpc: LineRpcChannel;
  private readonly bridge: BridgeToolServer | undefined;
  private readonly toolMode: CodexSessionToolMode;
  private readonly dynamicToOriginal: ReadonlyMap<string, string>;
  private readonly stderrTail: TailRingBuffer;

  private readonly pendingDynamicCalls = new Map<string, PendingDynamicToolCall>();
  private readonly queuedDynamicCalls: CapturedToolCall[] = [];
  private batchCoalesceTimer: NodeJS.Timeout | undefined;
  private batchFirstArrivalAt = 0;

  private activeTurnId: string | undefined;
  private interruptSentForTurnId: string | undefined;
  private pendingInterruptPromise: Promise<unknown> | undefined;
  private awaitingToolResults = false;
  private dirty = false;
  private suspendedFailureReason: string | undefined;
  private suspendedAbortCleanup: (() => void) | undefined;

  private activeTurnHandler: CodexActiveTurnHandler | undefined;
  private disposed = false;
  private exited = false;
  private rpcClosed = false;
  private disposePromise: Promise<void> | undefined;

  private constructor(params: {
    providerId: string;
    sessionId: string;
    remoteSessionId: string;
    sessionSignature: string;
    child: ChildProcess;
    rpc: LineRpcChannel;
    bridge: BridgeToolServer | undefined;
    toolMode: CodexSessionToolMode;
    dynamicToOriginal: ReadonlyMap<string, string>;
    stderrTail: TailRingBuffer;
  }) {
    this.providerId = params.providerId;
    this.sessionId = params.sessionId;
    this.remoteSessionId = params.remoteSessionId;
    this.pid = params.child.pid;
    this.sessionSignature = params.sessionSignature;
    this.child = params.child;
    this.rpc = params.rpc;
    this.bridge = params.bridge;
    this.toolMode = params.toolMode;
    this.dynamicToOriginal = params.dynamicToOriginal;
    this.stderrTail = params.stderrTail;

    this.child.stdout?.once('close', () => {
      this.rpcClosed = true;
      if (this.awaitingToolResults && !this.activeTurnHandler) {
        this.markSuspendedSessionBroken('Codex CLI stdout closed while awaiting tool results');
      }
    });
    this.child.on('error', (err) => {
      this.exited = true;
      if (this.activeTurnHandler) {
        this.activeTurnHandler.onProcessError(err);
      } else if (this.awaitingToolResults) {
        const tail = this.stderrTail.summary();
        this.markSuspendedSessionBroken(
          `Codex CLI process error while awaiting tool results: ${err.message}${tail ? `\n${tail}` : ''}`,
        );
      }
    });
    this.child.on('exit', (code, signal) => {
      this.exited = true;
      if (this.activeTurnHandler) {
        this.activeTurnHandler.onProcessExit(code, signal);
      } else if (this.awaitingToolResults) {
        const tail = this.stderrTail.summary();
        this.markSuspendedSessionBroken(
          `Codex CLI exited while awaiting tool results (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `\n${tail}` : ''}`,
        );
      }
    });

    if (this.bridge) {
      this.bridge
        .waitForCapturedCalls()
        .then((calls) => {
          this.activeTurnHandler?.onBridgeToolCalls(calls);
        })
        .catch(() => {});
    }
  }

  static async create(params: CreateCodexSessionParams): Promise<CodexPersistentSession> {
    if (params.signal?.aborted) {
      const err = new Error('Request aborted before spawning Codex CLI');
      err.name = 'AbortError';
      throw err;
    }

    const command = resolveCodexCommand(params.binPath);
    const toolMode: CodexSessionToolMode = params.toolMode ?? 'bridge';
    const hasTools = Boolean(params.tools && params.tools.length > 0);
    const bridge = toolMode === 'bridge' && hasTools ? new BridgeToolServer(params.tools!) : undefined;
    const dynamicTools = toolMode === 'native' && hasTools ? buildCodexDynamicToolSpecs(params.tools!) : undefined;
    const stderrTail = new TailRingBuffer(40);
    const rpcTimeoutMs = Math.max(100, Math.min(15_000, params.startupTimeoutMs));

    let child: ChildProcess | undefined;
    let rpc: LineRpcChannel | undefined;
    let sessionRef: CodexPersistentSession | undefined;
    let onAbort: (() => void) | undefined;
    let onStartupError: ((err: Error) => void) | undefined;
    let onStartupExit: ((code: number | null, signal: NodeJS.Signals | null) => void) | undefined;

    try {
      if (bridge) {
        await bridge.start();
        if (params.signal?.aborted) {
          const err = new Error('Request aborted before spawning Codex CLI');
          err.name = 'AbortError';
          throw err;
        }
      }

      child = spawnCli(command, [...CODEX_APP_SERVER_ARGS], { cwd: tmpdir(), env: process.env }).child;
      if (!child.stdin || !child.stdout) {
        throw new Error('codex app-server 未提供标准输入输出流。');
      }

      child.stdin.on('error', () => {});
      child.stderr?.on('data', (chunk) => stderrTail.pushChunk(chunk));

      const startupInterrupt = new Promise<never>((_resolve, reject) => {
        onStartupError = (err) => {
          const tail = stderrTail.summary();
          reject(new Error(`Codex CLI 启动失败: ${err.message}${tail ? `\n${tail}` : ''}`));
        };
        onStartupExit = (code, signal) => {
          const tail = stderrTail.summary();
          reject(
            new Error(
              `Codex CLI 意外退出 (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `\n${tail}` : ''}`,
            ),
          );
        };
        onAbort = () => {
          const err = new Error('Request aborted while starting Codex session');
          err.name = 'AbortError';
          reject(err);
        };
        child!.once('error', onStartupError);
        child!.once('exit', onStartupExit);
        params.signal?.addEventListener('abort', onAbort, { once: true });
      });
      startupInterrupt.catch(() => {});

      rpc = new LineRpcChannel(
        child.stdout,
        child.stdin,
        (msg) => {
          if (sessionRef) {
            sessionRef.handleRpcMessage(msg);
            return;
          }
          if (msg.method && msg.id !== undefined && rpc) {
            handleCodexServerRequest(rpc, msg.id, msg.method, asRecord(msg.params));
          }
        },
        () => {},
      );

      await Promise.race([
        rpc.request(
          'initialize',
          {
            clientInfo: { name: 'dsh-nexus', title: 'DSH Nexus Providers', version: '0.1.1' },
            capabilities: { experimentalApi: true },
          },
          rpcTimeoutMs,
        ),
        startupInterrupt,
      ]);
      rpc.notify('initialized', {});

      const threadConfig: Record<string, unknown> = {
        ...(bridge
          ? {
              mcp_servers: {
                dsh_bridge: {
                  url: bridge.url,
                  http_headers: { Authorization: `Bearer ${bridge.token}` },
                  enabled: true,
                },
              },
            }
          : {}),
        ...(params.includeThreadReasoningEffort && params.reasoningEffort
          ? { model_reasoning_effort: params.reasoningEffort }
          : {}),
      };

      const threadRes = await Promise.race([
        rpc.request(
          'thread/start',
          {
            ephemeral: true,
            threadSource: 'user',
            cwd: tmpdir(),
            approvalPolicy: 'on-request',
            sandbox: 'read-only',
            model: params.model,
            ...(params.systemPrompt ? { developerInstructions: params.systemPrompt } : {}),
            ...(dynamicTools && dynamicTools.specs.length > 0 ? { dynamicTools: dynamicTools.specs } : {}),
            config: threadConfig,
          },
          rpcTimeoutMs,
        ),
        startupInterrupt,
      ]);

      const threadObj = asRecord(asRecord(threadRes).thread);
      const threadId = typeof threadObj.id === 'string' ? threadObj.id : undefined;
      if (!threadId) {
        throw new Error('codex app-server 未返回 thread.id。');
      }

      if (onStartupError) child.removeListener('error', onStartupError);
      if (onStartupExit) child.removeListener('exit', onStartupExit);
      if (onAbort) params.signal?.removeEventListener('abort', onAbort);

      sessionRef = new CodexPersistentSession({
        providerId: params.providerId,
        sessionId: params.sessionId,
        remoteSessionId: threadId,
        sessionSignature: params.sessionSignature,
        child,
        rpc,
        bridge,
        toolMode,
        dynamicToOriginal: dynamicTools?.dynamicToOriginal ?? new Map<string, string>(),
        stderrTail,
      });
      return sessionRef;
    } catch (err) {
      if (child && onStartupError) child.removeListener('error', onStartupError);
      if (child && onStartupExit) child.removeListener('exit', onStartupExit);
      if (onAbort) params.signal?.removeEventListener('abort', onAbort);
      rpc?.close();
      await terminateChildProcess(child);
      await bridge?.stop();
      throw err;
    }
  }

  private isProcessAlive(): boolean {
    return (
      !this.disposed
      && !this.exited
      && !this.rpcClosed
      && this.child.exitCode === null
      && this.child.signalCode === null
      && !this.child.killed
    );
  }

  isAlive(): boolean {
    if (this.disposed) return false;
    // Keep a suspended tool-wait session discoverable as a tombstone so tool-resume
    // surfaces an explicit TRANSPORT error instead of silently rebuilding & re-running tools.
    if (this.awaitingToolResults) return true;
    return this.isProcessAlive() && !this.dirty;
  }

  dispose(): Promise<void> {
    if (!this.disposePromise) {
      this.disposed = true;
      this.clearSuspendedAbortSignal();
      this.awaitingToolResults = false;
      this.activeTurnHandler = undefined;
      this.clearBatchCoalesceTimer();

      const turnIdToInterrupt = this.activeTurnId;
      const pendingInterrupt = this.pendingInterruptPromise;
      const shouldInterrupt =
        !pendingInterrupt
        && Boolean(turnIdToInterrupt)
        && this.interruptSentForTurnId !== turnIdToInterrupt
        && (this.pendingDynamicCalls.size > 0 || this.queuedDynamicCalls.length > 0)
        && !this.exited
        && !this.rpcClosed;

      this.activeTurnId = undefined;
      this.pendingInterruptPromise = undefined;
      this.pendingDynamicCalls.clear();
      this.queuedDynamicCalls.length = 0;

      this.disposePromise = (async () => {
        if (pendingInterrupt && !this.exited && !this.rpcClosed) {
          await Promise.race([
            pendingInterrupt,
            new Promise<void>((resolve) => {
              const t = setTimeout(resolve, 500);
              t.unref?.();
            }),
          ]);
        } else if (shouldInterrupt && turnIdToInterrupt) {
          this.interruptSentForTurnId = turnIdToInterrupt;
          try {
            await this.rpc.request(
              'turn/interrupt',
              { threadId: this.remoteSessionId, turnId: turnIdToInterrupt },
              500,
            );
          } catch {
            // ignore interrupt failure during shutdown
          }
        }
        this.rpc.close();
        await terminateChildProcess(this.child);
        await this.bridge?.stop();
      })();
    }
    return this.disposePromise;
  }

  private clearBatchCoalesceTimer(): void {
    if (this.batchCoalesceTimer) {
      clearTimeout(this.batchCoalesceTimer);
      this.batchCoalesceTimer = undefined;
    }
    this.batchFirstArrivalAt = 0;
  }

  private clearSuspendedAbortSignal(): void {
    const cleanup = this.suspendedAbortCleanup;
    this.suspendedAbortCleanup = undefined;
    cleanup?.();
  }

  private attachSuspendedAbortSignal(signal: AbortSignal | undefined): void {
    this.clearSuspendedAbortSignal();
    if (!signal) return;
    const onSuspendedAbort = () => {
      this.suspendedAbortCleanup = undefined;
      if (!this.awaitingToolResults || this.disposed) return;
      const turnId = this.activeTurnId;
      if (turnId && this.interruptSentForTurnId !== turnId && !this.exited && !this.rpcClosed) {
        this.interruptSentForTurnId = turnId;
        this.pendingInterruptPromise = this.rpc
          .request('turn/interrupt', { threadId: this.remoteSessionId, turnId }, 1_000)
          .catch(() => {});
      }
      if (!this.exited && !this.rpcClosed) {
        for (const pending of this.pendingDynamicCalls.values()) {
          this.rpc.replyResult(pending.rpcId, {
            contentItems: [{ type: 'inputText', text: '[dsh-nexus] Tool call aborted by caller.' }],
            success: false,
          });
        }
      }
      this.markSuspendedSessionBroken('Request aborted while awaiting tool results');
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

  private markSuspendedSessionBroken(reason: string): void {
    this.clearSuspendedAbortSignal();
    this.dirty = true;
    this.activeTurnId = undefined;
    this.clearBatchCoalesceTimer();
    this.pendingDynamicCalls.clear();
    this.queuedDynamicCalls.length = 0;
    if (!this.suspendedFailureReason) {
      this.suspendedFailureReason = reason;
    }
  }

  private scheduleDynamicToolBatchFlush(): void {
    if (this.queuedDynamicCalls.length === 0 || !this.activeTurnHandler) return;
    const now = Date.now();
    if (this.batchFirstArrivalAt === 0) {
      this.batchFirstArrivalAt = now;
    }
    const elapsed = now - this.batchFirstArrivalAt;
    const remainingCap = Math.max(0, DYNAMIC_TOOL_MAX_COALESCE_MS - elapsed);
    const delay = Math.min(DYNAMIC_TOOL_COALESCE_MS, remainingCap);

    if (this.batchCoalesceTimer) {
      clearTimeout(this.batchCoalesceTimer);
      this.batchCoalesceTimer = undefined;
    }

    if (delay === 0) {
      this.flushDynamicToolBatch();
      return;
    }

    this.batchCoalesceTimer = setTimeout(() => {
      this.batchCoalesceTimer = undefined;
      this.flushDynamicToolBatch();
    }, delay);
    this.batchCoalesceTimer.unref?.();
  }

  private flushDynamicToolBatch(): void {
    this.clearBatchCoalesceTimer();
    if (this.queuedDynamicCalls.length === 0 || !this.activeTurnHandler) return;
    const batch = this.queuedDynamicCalls.splice(0, this.queuedDynamicCalls.length);
    this.activeTurnHandler.onDynamicToolCalls(batch);
  }

  private handleDynamicToolCallRequest(id: string | number, params: Record<string, unknown>): void {
    if (typeof params.threadId === 'string' && this.remoteSessionId && params.threadId !== this.remoteSessionId) {
      this.rpc.replyError(id, -32602, `Unexpected threadId for item/tool/call: ${params.threadId}`);
      return;
    }

    const rawToolName = pickStr(params.tool, params.name) ?? '';
    const originalName = this.toolMode === 'native' ? this.dynamicToOriginal.get(rawToolName) : undefined;
    if (!originalName) {
      this.rpc.replyResult(id, {
        contentItems: [{ type: 'inputText', text: 'Unknown tool' }],
        success: false,
      });
      return;
    }

    if (this.disposed || this.exited) {
      return;
    }

    const rawCallId = pickStr(params.callId, params.call_id);
    const callId = rawCallId || `call_${String(id)}_${randomUUID().slice(0, 8)}`;
    const turnId = pickStr(params.turnId, params.turn_id);
    if (turnId && !this.activeTurnId) {
      this.activeTurnId = turnId;
    }

    const call: CapturedToolCall = {
      id: callId,
      name: originalName,
      arguments: serializeDynamicToolArguments(params.arguments),
    };

    if (this.pendingDynamicCalls.has(callId)) {
      this.rpc.replyResult(id, {
        contentItems: [
          {
            type: 'inputText',
            text: `Duplicate in-flight dynamic tool call id: ${callId}`,
          },
        ],
        success: false,
      });
      return;
    }

    this.pendingDynamicCalls.set(callId, {
      rpcId: id,
      call,
      ...(turnId ? { turnId } : {}),
    });
    this.queuedDynamicCalls.push(call);

    if (this.activeTurnHandler) {
      this.scheduleDynamicToolBatchFlush();
    }
  }

  private handleRpcMessage(msg: JsonRpcMessage): void {
    if (!msg.method) return;
    const params = asRecord(msg.params);

    if (msg.id !== undefined) {
      if (msg.method === 'item/tool/call') {
        this.handleDynamicToolCallRequest(msg.id, params);
        return;
      }
      handleCodexServerRequest(this.rpc, msg.id, msg.method, params);
      return;
    }

    if (typeof params.threadId === 'string' && this.remoteSessionId && params.threadId !== this.remoteSessionId) {
      return;
    }

    if (this.activeTurnHandler) {
      this.activeTurnHandler.onNotification(msg.method, params);
      return;
    }

    if (msg.method === 'turn/completed' && this.awaitingToolResults) {
      const turn = asRecord(params.turn);
      const status = typeof turn.status === 'string' ? turn.status : 'completed';
      const errMsg = typeof asRecord(turn.error).message === 'string'
        ? (asRecord(turn.error).message as string)
        : undefined;
      this.markSuspendedSessionBroken(
        errMsg
          ? `Codex turn ended prematurely while awaiting tool results (status=${status}): ${errMsg}`
          : `Codex turn ended prematurely while awaiting tool results (status=${status})`,
      );
    }
  }

  async runTurn(params: CodexRunTurnParams): Promise<SessionTurnOutcome> {
    const { options, promptText, input, timeoutMs, emitter } = params;
    if (options.signal?.aborted) {
      emitter.finishAborted('Request aborted before starting Codex turn');
      return { keepSession: false };
    }
    if (!this.isProcessAlive() || this.dirty || this.awaitingToolResults || this.activeTurnId) {
      emitter.finishError('TRANSPORT', 'Codex persistent session is no longer alive');
      return { keepSession: false };
    }

    const turnInput: readonly CodexTurnInputItem[] =
      input && input.length > 0
        ? input
        : [{ type: 'text', text: promptText ?? '' }];

    return this.executeActiveTurn({
      kind: 'start',
      options,
      turnInput,
      timeoutMs,
      emitter,
    });
  }

  async resumeToolTurn(params: CodexResumeToolTurnParams): Promise<SessionTurnOutcome> {
    const { options, toolMessages, trailingMessages, attachments, timeoutMs, emitter, onWarn } = params;
    this.clearSuspendedAbortSignal();
    if (options.signal?.aborted) {
      this.awaitingToolResults = false;
      emitter.finishAborted('Request aborted before resuming Codex tool turn');
      return { keepSession: false };
    }
    if (!this.isProcessAlive()) {
      this.awaitingToolResults = false;
      emitter.finishError(
        'TRANSPORT',
        this.suspendedFailureReason || 'Codex persistent session exited while awaiting tool results',
      );
      return { keepSession: false };
    }
    if (this.dirty || !this.awaitingToolResults) {
      this.awaitingToolResults = false;
      emitter.finishError(
        'TRANSPORT',
        this.suspendedFailureReason || 'Codex turn is no longer awaiting tool results',
      );
      return { keepSession: false };
    }
    if (toolMessages.length === 0) {
      this.awaitingToolResults = false;
      emitter.finishError('TRANSPORT', 'Codex tool-resume called without tool result messages');
      return { keepSession: false };
    }

    const preparedReplies: PreparedDynamicToolReply[] = [];
    const seenCallIds = new Set<string>();
    let trailingParts: MultimodalPart[] = [];
    if (trailingMessages && trailingMessages.length > 0) {
      try {
        trailingParts = await buildTrailingHostContextParts(trailingMessages, {
          attachments,
          signal: options.signal,
          onWarn,
        });
      } catch (err) {
        this.awaitingToolResults = false;
        if (options.signal?.aborted) {
          emitter.finishAborted('Request aborted while preparing Codex tool results');
        } else {
          const msg = err instanceof Error ? err.message : String(err);
          const classified = classifyCliFailureCode(msg);
          emitter.finishError(classified.code, classified.message);
        }
        return { keepSession: false };
      }
    }

    for (let i = 0; i < toolMessages.length; i += 1) {
      const msg = toolMessages[i];
      const parsed = parseToolResultMessage(msg);
      if (!parsed.callId || seenCallIds.has(parsed.callId)) {
        this.awaitingToolResults = false;
        emitter.finishError(
          'TRANSPORT',
          parsed.callId
            ? `Duplicate Codex dynamic tool result for callId=${parsed.callId}`
            : 'Missing callId on tool result message during Codex tool-resume',
        );
        return { keepSession: false };
      }
      const pending = this.pendingDynamicCalls.get(parsed.callId);
      if (!pending) {
        this.awaitingToolResults = false;
        emitter.finishError(
          'TRANSPORT',
          `No pending Codex dynamic tool call found for callId=${parsed.callId}`,
        );
        return { keepSession: false };
      }
      seenCallIds.add(parsed.callId);
      let resolvedImages: Awaited<ReturnType<typeof resolveImageSlots>>;
      try {
        resolvedImages = await resolveImageSlots(parsed.images, {
          attachments,
          signal: options.signal,
          onWarn,
        });
      } catch (err) {
        this.awaitingToolResults = false;
        if (options.signal?.aborted) {
          emitter.finishAborted('Request aborted while preparing Codex tool results');
        } else {
          const msg = err instanceof Error ? err.message : String(err);
          const classified = classifyCliFailureCode(msg);
          emitter.finishError(classified.code, classified.message);
        }
        return { keepSession: false };
      }
      const isLast = i === toolMessages.length - 1;
      preparedReplies.push({
        callId: parsed.callId,
        rpcId: pending.rpcId,
        response: toCodexDynamicToolResponse(parsed, resolvedImages, isLast ? trailingParts : []),
      });
    }

    if (options.signal?.aborted) {
      this.awaitingToolResults = false;
      emitter.finishAborted('Request aborted while preparing Codex tool results');
      return { keepSession: false };
    }
    if (!this.isProcessAlive() || this.dirty) {
      this.awaitingToolResults = false;
      emitter.finishError(
        'TRANSPORT',
        this.suspendedFailureReason || 'Codex persistent session terminated before tool results could be sent',
      );
      return { keepSession: false };
    }
    for (const reply of preparedReplies) {
      if (!this.pendingDynamicCalls.has(reply.callId)) {
        this.awaitingToolResults = false;
        emitter.finishError(
          'TRANSPORT',
          `Pending Codex dynamic tool call vanished before resume for callId=${reply.callId}`,
        );
        return { keepSession: false };
      }
    }

    return this.executeActiveTurn({
      kind: 'resume',
      options,
      preparedReplies,
      timeoutMs,
      emitter,
    });
  }

  private async executeActiveTurn(
    phase:
      | {
          readonly kind: 'start';
          readonly options: GenerateOptions;
          readonly turnInput: readonly CodexTurnInputItem[];
          readonly timeoutMs: number;
          readonly emitter: StreamChunkChannel;
        }
      | {
          readonly kind: 'resume';
          readonly options: GenerateOptions;
          readonly preparedReplies: readonly PreparedDynamicToolReply[];
          readonly timeoutMs: number;
          readonly emitter: StreamChunkChannel;
        },
  ): Promise<SessionTurnOutcome> {
    const { options, timeoutMs, emitter } = phase;
    const stopFilter = createStopSequenceFilter(options.stop);

    let timedOut = false;
    let hitStopSequence = false;
    let hitBridgeToolHandoff = false;
    let suspendedForDynamicTools = false;
    let suspendedToolCallIds: string[] = [];
    let hitErrorOrAbort = false;
    let completedCleanly = false;
    let lastAgentItemId: string | undefined;
    let hasTextInCurrentItem = false;
    let lastAgentTailChar = '';

    let resolveTurnDone!: () => void;
    let rejectTurnDone!: (err: Error) => void;
    const turnDone = new Promise<void>((resolve, reject) => {
      resolveTurnDone = resolve;
      rejectTurnDone = reject;
    });
    turnDone.catch(() => {});

    const sendInterrupt = () => {
      const turnId = this.activeTurnId;
      if (!turnId || this.interruptSentForTurnId === turnId) return;
      this.interruptSentForTurnId = turnId;
      this.pendingInterruptPromise = this.rpc
        .request('turn/interrupt', { threadId: this.remoteSessionId, turnId }, 1_000)
        .catch(() => {});
    };

    const onAbort = () => {
      hitErrorOrAbort = true;
      this.clearBatchCoalesceTimer();
      sendInterrupt();
      emitter.finishAborted('Request aborted by caller');
      rejectTurnDone(new Error('ABORTED'));
    };

    const timeoutTimer = setTimeout(() => {
      timedOut = true;
      hitErrorOrAbort = true;
      this.clearBatchCoalesceTimer();
      sendInterrupt();
      emitter.finishError('TIMEOUT', `Codex request timed out after ${timeoutMs}ms`);
      rejectTurnDone(new Error('TIMEOUT'));
    }, timeoutMs);
    timeoutTimer.unref?.();

    options.signal?.addEventListener('abort', onAbort, { once: true });

    const handler: CodexActiveTurnHandler = {
      onNotification: (method, notifParams) => {
        switch (method) {
          case 'turn/started': {
            const turn = asRecord(notifParams.turn);
            if (typeof turn.id === 'string') {
              this.activeTurnId = turn.id;
              this.interruptSentForTurnId = undefined;
              this.pendingInterruptPromise = undefined;
            }
            return;
          }
          case 'item/reasoning/summaryTextDelta':
          case 'item/reasoning/textDelta': {
            const delta = typeof notifParams.delta === 'string' ? notifParams.delta : '';
            if (delta) emitter.pushReasoningDelta(delta);
            return;
          }
          case 'item/agentMessage/delta': {
            const delta = typeof notifParams.delta === 'string' ? notifParams.delta : '';
            if (!delta) return;
            const itemId = pickStr(notifParams.itemId, notifParams.item_id);
            let chunk = delta;
            if (itemId && lastAgentItemId && itemId !== lastAgentItemId && hasTextInCurrentItem) {
              if (lastAgentTailChar !== '\n' && !delta.startsWith('\n')) {
                chunk = `\n${delta}`;
              }
            }
            if (itemId && itemId !== lastAgentItemId) {
              lastAgentItemId = itemId;
              hasTextInCurrentItem = false;
            }
            hasTextInCurrentItem = true;
            lastAgentTailChar = delta[delta.length - 1];

            const filtered = stopFilter.push(chunk);
            if (filtered.emit) emitter.pushTextDelta(filtered.emit);
            if (filtered.hitStop && !emitter.hasEnded) {
              hitStopSequence = true;
              this.clearBatchCoalesceTimer();
              sendInterrupt();
              emitter.finishStop();
              resolveTurnDone();
            }
            return;
          }
          case 'thread/tokenUsage/updated': {
            const last = asRecord(asRecord(notifParams.tokenUsage).last);
            const rawInput = typeof last.inputTokens === 'number' ? last.inputTokens : 0;
            const cached = typeof last.cachedInputTokens === 'number' ? last.cachedInputTokens : undefined;
            const output = typeof last.outputTokens === 'number' ? last.outputTokens : 0;
            const reasoning = typeof last.reasoningOutputTokens === 'number' ? last.reasoningOutputTokens : undefined;
            const uncachedInput = cached !== undefined ? Math.max(0, rawInput - cached) : rawInput;
            emitter.setUsage({
              inputTokens: uncachedInput,
              outputTokens: output,
              ...(cached !== undefined ? { cacheReadTokens: cached } : {}),
              ...(reasoning !== undefined ? { reasoningTokens: reasoning } : {}),
            });
            return;
          }
          case 'turn/completed': {
            const hasUnresolvedDynamicCalls =
              this.pendingDynamicCalls.size > 0 || this.queuedDynamicCalls.length > 0;
            this.activeTurnId = undefined;
            this.clearBatchCoalesceTimer();
            this.pendingDynamicCalls.clear();
            this.queuedDynamicCalls.length = 0;
            if (emitter.hasEnded) {
              resolveTurnDone();
              return;
            }
            if (this.bridge?.hasCapturedCalls()) {
              hitBridgeToolHandoff = true;
              emitter.emitToolCalls(this.bridge.getCapturedCalls());
              emitter.finishToolCalls();
              resolveTurnDone();
              return;
            }
            const turn = asRecord(notifParams.turn);
            const status = typeof turn.status === 'string' ? turn.status : 'completed';
            if (status === 'interrupted' || options.signal?.aborted) {
              hitErrorOrAbort = true;
              emitter.finishAborted('Codex turn interrupted');
              resolveTurnDone();
              return;
            }
            if (status !== 'completed') {
              hitErrorOrAbort = true;
              const errMsg = typeof asRecord(turn.error).message === 'string'
                ? (asRecord(turn.error).message as string)
                : 'Codex turn failed';
              const classified = classifyCliFailureCode(errMsg);
              emitter.finishError(classified.code, classified.message);
              resolveTurnDone();
              return;
            }
            if (hasUnresolvedDynamicCalls) {
              hitErrorOrAbort = true;
              this.dirty = true;
              emitter.finishError(
                'TRANSPORT',
                'Codex turn completed before pending dynamic tool calls were resolved',
              );
              resolveTurnDone();
              return;
            }
            const flushed = stopFilter.flush();
            if (flushed) emitter.pushTextDelta(flushed);
            emitter.finishStop();
            completedCleanly = true;
            resolveTurnDone();
            return;
          }
          case 'error': {
            const errRec = asRecord(notifParams.error);
            const errMsg = typeof errRec.message === 'string' ? errRec.message : '';
            if (errMsg && !emitter.hasEnded) {
              const classified = classifyCliFailureCode(errMsg);
              if (classified.code !== 'TRANSPORT') {
                hitErrorOrAbort = true;
                this.clearBatchCoalesceTimer();
                emitter.finishError(classified.code, classified.message);
                resolveTurnDone();
              }
            }
            return;
          }
        }
      },
      onBridgeToolCalls: (calls) => {
        if (!emitter.hasEnded && calls.length > 0) {
          hitBridgeToolHandoff = true;
          emitter.emitToolCalls(calls);
          emitter.finishToolCalls();
          sendInterrupt();
          resolveTurnDone();
        }
      },
      onDynamicToolCalls: (calls) => {
        if (emitter.hasEnded || calls.length === 0) return;
        const flushed = stopFilter.flush();
        if (flushed) emitter.pushTextDelta(flushed);
        suspendedForDynamicTools = true;
        suspendedToolCallIds = calls.map((c) => c.id);
        emitter.emitToolCalls(calls);
        emitter.finishToolCalls();
        resolveTurnDone();
      },
      onProcessError: (err) => {
        hitErrorOrAbort = true;
        this.activeTurnId = undefined;
        this.clearBatchCoalesceTimer();
        this.pendingDynamicCalls.clear();
        this.queuedDynamicCalls.length = 0;
        if (!this.disposed && !emitter.hasEnded) {
          const tail = this.stderrTail.summary();
          const detail = `Codex CLI 启动失败: ${err.message}${tail ? `\n${tail}` : ''}`;
          const classified = classifyCliFailureCode(detail);
          emitter.finishError(classified.code, classified.message);
          rejectTurnDone(err);
        }
      },
      onProcessExit: (code, signal) => {
        hitErrorOrAbort = true;
        this.activeTurnId = undefined;
        this.clearBatchCoalesceTimer();
        this.pendingDynamicCalls.clear();
        this.queuedDynamicCalls.length = 0;
        if (!this.disposed && !emitter.hasEnded) {
          const tail = this.stderrTail.summary();
          const detail = `Codex CLI 意外退出 (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `\n${tail}` : ''}`;
          const classified = classifyCliFailureCode(detail);
          emitter.finishError(classified.code, classified.message);
          rejectTurnDone(new Error(detail));
        }
      },
    };

    this.activeTurnHandler = handler;
    this.awaitingToolResults = false;

    try {
      if (phase.kind === 'start') {
        const turnStartTimeoutMs = Math.max(100, Math.min(15_000, timeoutMs));
        const turnStartPromise = this.rpc.request(
          'turn/start',
          {
            threadId: this.remoteSessionId,
            input: phase.turnInput,
            ...(options.reasoningEffort ? { effort: options.reasoningEffort } : {}),
          },
          turnStartTimeoutMs,
        );
        turnStartPromise
          .then((res) => {
            const turnObj = asRecord(asRecord(res).turn);
            if (!this.activeTurnId && typeof turnObj.id === 'string') {
              this.activeTurnId = turnObj.id;
            }
          })
          .catch(() => {});

        const first = await Promise.race([
          turnStartPromise.then((res) => ({ kind: 'started' as const, res })),
          turnDone.then(() => ({ kind: 'done' as const })),
        ]);

        if (first.kind === 'started') {
          const turnObj = asRecord(asRecord(first.res).turn);
          if (!this.activeTurnId && typeof turnObj.id === 'string') {
            this.activeTurnId = turnObj.id;
          }
          await turnDone;
        }
      } else {
        for (const reply of phase.preparedReplies) {
          this.pendingDynamicCalls.delete(reply.callId);
          this.rpc.replyResult(reply.rpcId, reply.response);
        }
        if (this.queuedDynamicCalls.length > 0) {
          this.scheduleDynamicToolBatchFlush();
        }
        await turnDone;
      }
    } catch (err) {
      hitErrorOrAbort = true;
      if (!emitter.hasEnded && !timedOut) {
        if (options.signal?.aborted) {
          emitter.finishAborted('Codex request aborted');
        } else {
          const msg = err instanceof Error ? err.message : String(err);
          const tail = this.stderrTail.summary();
          const combined = tail && !msg.includes(tail) ? `${msg}\n${tail}` : msg;
          const classified = classifyCliFailureCode(combined);
          emitter.finishError(classified.code, classified.message);
        }
      }
    } finally {
      clearTimeout(timeoutTimer);
      this.clearBatchCoalesceTimer();
      options.signal?.removeEventListener('abort', onAbort);
      if (this.activeTurnHandler === handler) {
        this.activeTurnHandler = undefined;
      }
    }

    const summary = emitter.getEmittedSummary();

    const keepSuspended =
      suspendedForDynamicTools
      && suspendedToolCallIds.length > 0
      && !hitStopSequence
      && !hitBridgeToolHandoff
      && !hitErrorOrAbort
      && !timedOut
      && !options.signal?.aborted
      && this.isProcessAlive()
      && !this.dirty
      && summary.finishKind === 'tool-calls';

    if (keepSuspended) {
      this.awaitingToolResults = true;
      this.attachSuspendedAbortSignal(options.signal);
      return {
        keepSession: true,
        awaitingToolCallIds: suspendedToolCallIds,
        assistantOutput: {
          text: summary.text,
          toolCallIds: summary.toolCallIds,
          toolCalls: summary.toolCalls,
        },
      };
    }

    const keepCompleted =
      completedCleanly
      && !suspendedForDynamicTools
      && !hitStopSequence
      && !hitBridgeToolHandoff
      && !hitErrorOrAbort
      && !timedOut
      && !options.signal?.aborted
      && this.isProcessAlive()
      && !this.dirty
      && summary.finishKind === 'stop';

    if (keepCompleted) {
      this.awaitingToolResults = false;
      this.activeTurnId = undefined;
      this.pendingDynamicCalls.clear();
      this.queuedDynamicCalls.length = 0;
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

    const failedReason = this.suspendedFailureReason;
    this.awaitingToolResults = false;
    if (this.toolMode === 'native' && summary.finishKind === 'tool-calls' && summary.toolCallIds.length > 0) {
      return {
        keepSession: false,
        failedToolBatch: {
          callIds: summary.toolCallIds,
          reason: failedReason || 'Codex session ended before tool results could be resumed',
        },
      };
    }
    return { keepSession: false };
  }
}

async function runCodexEphemeralTurn(
  options: GenerateOptions,
  binPath: string | undefined,
  timeoutMs: number,
  emitter: StreamChunkChannel,
  turnContext?: DriverTurnContext,
): Promise<void> {
  if (options.signal?.aborted) {
    emitter.finishAborted('Request aborted before starting Codex turn');
    return;
  }

  const extracted = extractSystemAndMessages(options, { includeToolBridgeDirective: true });
  let session: CodexPersistentSession | undefined;
  try {
    const onWarn = turnContext?.logWarn ?? turnContext?.logSession;
    const built = await buildMultimodalTurnInput(extracted.nonSystemMessages, {
      isContinuation: false,
      attachments: turnContext?.attachments,
      signal: options.signal,
      onWarn,
    });
    if (options.signal?.aborted) {
      emitter.finishAborted('Codex request aborted');
      return;
    }

    session = await CodexPersistentSession.create({
      providerId: options.provider,
      sessionId: options.sessionId?.trim() || 'ephemeral',
      sessionSignature: 'ephemeral',
      binPath,
      model: options.model,
      systemPrompt: extracted.systemPrompt,
      tools: extracted.hasTools ? options.tools : undefined,
      toolMode: 'bridge',
      reasoningEffort: options.reasoningEffort,
      includeThreadReasoningEffort: true,
      startupTimeoutMs: timeoutMs,
      signal: options.signal,
    });
    await session.runTurn({
      options,
      input: toCodexTurnInput(built),
      timeoutMs,
      emitter,
    });
  } catch (err) {
    if (!emitter.hasEnded) {
      if (options.signal?.aborted || (err instanceof Error && err.name === 'AbortError')) {
        emitter.finishAborted('Codex request aborted');
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        const classified = classifyCliFailureCode(msg);
        emitter.finishError(classified.code, classified.message);
      }
    }
  } finally {
    await session?.dispose();
  }
}

export async function runCodexStreamTurn(
  options: GenerateOptions,
  binPath: string | undefined,
  timeoutMs: number,
  emitter: StreamChunkChannel,
  turnContext?: DriverTurnContext,
): Promise<void> {
  if (options.signal?.aborted) {
    emitter.finishAborted('Request aborted before starting Codex turn');
    return;
  }

  const isolated = options.execution?.mode === 'isolated';
  if (isolated) options = { ...options, tools: [] };
  const sessionManager = isolated ? undefined : turnContext?.sessionManager;
  if (!sessionManager) {
    await runCodexEphemeralTurn(options, binPath, timeoutMs, emitter, turnContext);
    return;
  }

  if (CliSessionManager.shouldIsolate(options)) {
    await sessionManager.runWithSession<CodexPersistentSession>({
      kind: 'codex',
      options,
      sessionSignature: 'isolated',
      createSession: async () => {
        throw new Error('Isolated Codex turn should not create a persistent session');
      },
      runTurn: async () => ({ keepSession: false }),
      runEphemeral: () => runCodexEphemeralTurn(options, binPath, timeoutMs, emitter, turnContext),
    });
    return;
  }

  const extracted = extractSystemAndMessages(options, { toolDirectiveMode: 'native' });
  const sessionSignature = buildCodexSessionSignature({
    binPath,
    model: options.model,
    systemPrompt: extracted.systemPrompt,
    tools: extracted.hasTools ? options.tools : undefined,
  });

  try {
    await sessionManager.runWithSession<CodexPersistentSession>({
      kind: 'codex',
      options,
      sessionSignature,
      toolDirectiveMode: 'native',
      createSession: () =>
        CodexPersistentSession.create({
          providerId: options.provider,
          sessionId: options.sessionId!.trim(),
          sessionSignature,
          binPath,
          model: options.model,
          systemPrompt: extracted.systemPrompt,
          tools: extracted.hasTools ? options.tools : undefined,
          toolMode: 'native',
          includeThreadReasoningEffort: false,
          startupTimeoutMs: timeoutMs,
          signal: options.signal,
        }),
      runTurn: async ({ session, mode, deltaMessages, toolMessages, trailingMessages }) => {
        const onWarn = turnContext?.logWarn ?? turnContext?.logSession;
        if (mode === 'tool-resume') {
          return session.resumeToolTurn({
            options,
            toolMessages,
            trailingMessages,
            attachments: turnContext?.attachments,
            timeoutMs,
            emitter,
            onWarn,
          });
        }
        const built = await buildMultimodalTurnInput(deltaMessages, {
          isContinuation: mode !== 'cold',
          attachments: turnContext?.attachments,
          signal: options.signal,
          onWarn,
        });
        return session.runTurn({
          options,
          input: toCodexTurnInput(built),
          timeoutMs,
          emitter,
        });
      },
      runEphemeral: () => runCodexEphemeralTurn(options, binPath, timeoutMs, emitter, turnContext),
    });
  } catch (err) {
    if (!emitter.hasEnded) {
      if (isLlmFailureError(err)) {
        emitter.finishError(err.failure.code, err.failure.message);
      } else if (options.signal?.aborted || (err instanceof Error && err.name === 'AbortError')) {
        emitter.finishAborted('Codex request aborted');
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        const classified = classifyCliFailureCode(msg);
        emitter.finishError(classified.code, classified.message);
      }
    }
  }
}

export function parseCodexModelList(items: readonly unknown[]): DiscoveredCliModel[] {
  const seen = new Set<string>();
  const models: DiscoveredCliModel[] = [];

  for (const raw of items) {
    const rec = asRecord(raw);
    if (rec.hidden === true) continue;
    const id = pickStr(rec.id, rec.model);
    if (!id || seen.has(id)) continue;
    seen.add(id);

    const name = pickStr(rec.displayName, rec.name, id) ?? id;
    const description = pickStr(rec.description);
    const isDefault = Boolean(rec.isDefault);
    const defaultReasoningEffort = pickStr(rec.defaultReasoningEffort);
    const contextWindow = pickPositiveInt(rec.contextWindow, rec.maxContextTokens, rec.context_window);

    const rawModalities = Array.isArray(rec.inputModalities)
      ? rec.inputModalities
      : Array.isArray(rec.input_modalities)
        ? rec.input_modalities
        : undefined;
    let inputModalities: ('text' | 'image')[] | undefined;
    if (rawModalities) {
      const parsedModalities: ('text' | 'image')[] = [];
      for (const entry of rawModalities) {
        if (typeof entry !== 'string') continue;
        const normalized = entry.trim().toLowerCase();
        if ((normalized === 'text' || normalized === 'image') && !parsedModalities.includes(normalized)) {
          parsedModalities.push(normalized);
        }
      }
      if (parsedModalities.length > 0) {
        inputModalities = parsedModalities;
      }
    }

    const effortsRaw = Array.isArray(rec.supportedReasoningEfforts)
      ? rec.supportedReasoningEfforts
      : Array.isArray(rec.reasoningEfforts)
        ? rec.reasoningEfforts
        : [];
    const seenEfforts = new Set<string>();
    const reasoningEffortOptions: DiscoveredReasoningEffort[] = [];
    for (const effortEntry of effortsRaw) {
      if (typeof effortEntry === 'string' && effortEntry.trim()) {
        const eid = effortEntry.trim();
        if (!seenEfforts.has(eid)) {
          seenEfforts.add(eid);
          reasoningEffortOptions.push({ id: eid });
        }
        continue;
      }
      const eRec = asRecord(effortEntry);
      const eid = pickStr(eRec.reasoningEffort, eRec.effort, eRec.id);
      if (!eid || seenEfforts.has(eid)) continue;
      seenEfforts.add(eid);
      const ename = pickStr(eRec.displayName, eRec.name);
      const edesc = pickStr(eRec.description);
      reasoningEffortOptions.push({
        id: eid,
        ...(ename ? { name: ename } : {}),
        ...(edesc ? { description: edesc } : {}),
      });
    }

    models.push({
      id,
      name,
      ...(description ? { description } : {}),
      ...(isDefault ? { isDefault: true } : {}),
      ...(contextWindow !== undefined ? { contextWindow } : {}),
      ...(inputModalities ? { inputModalities } : {}),
      ...(reasoningEffortOptions.length > 0
        ? {
            reasoningEfforts: reasoningEffortOptions.map((o) => o.id),
            reasoningEffortOptions,
          }
        : {}),
      ...(defaultReasoningEffort ? { defaultReasoningEffort } : {}),
    });
  }

  return models;
}
