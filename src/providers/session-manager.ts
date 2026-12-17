import type { CliKind } from '../shared/types.js';
import { AgyPrefixIndex, canCheckpoint } from './agy-prefix.js';
import { AgyResumeStore } from './agy-resume-store.js';
import { createLlmFailureError, type GenerateOptions, type RequestMessage } from './dsh-llm-types.js';
import {
  computeMessageFingerprints,
  computePrefixFingerprints,
  computeStableHash,
  extractAssistantSummaryFromMessage,
  extractSystemAndMessages,
  getToolMessageCallId,
  normalizeToolCallArguments,
  type AssistantMessageSummary,
} from './prompt-serializer.js';

export const DEFAULT_MAX_HOT_SESSIONS = 12;
export const DEFAULT_SESSION_IDLE_TTL_MS = 30 * 60_000;
export const DEFAULT_AWAITING_TOOL_IDLE_TTL_MS = 60 * 60_000;
const DEFAULT_SWEEP_INTERVAL_MS = 60_000;

export interface ManagedCliSession {
  readonly kind: CliKind;
  readonly providerId: string;
  readonly sessionId: string;
  readonly remoteSessionId?: string;
  readonly toolDigests?: Readonly<Record<string, string>>;
  readonly pid?: number;
  readonly sessionSignature: string;
  isAlive(): boolean;
  dispose(): Promise<void>;
}

export interface SessionCommitState {
  readonly sessionSignature: string;
  readonly committedInputFingerprints: readonly string[];
  readonly lastAssistantOutput?: AssistantMessageSummary;
  readonly awaitingToolCallIds: readonly string[];
}

export type SessionRebuildReason =
  | 'dead'
  | 'signature_changed'
  | 'history_rewritten'
  | 'assistant_edited'
  | 'tool_mismatch'
  | 'no_delta';

export type ContinuationPlan =
  | {
      readonly kind: 'cold';
      readonly deltaMessages: readonly RequestMessage[];
      readonly nextCommittedPrefix: readonly string[];
    }
  | {
      readonly kind: 'rebuild';
      readonly reason: SessionRebuildReason;
      readonly deltaMessages: readonly RequestMessage[];
      readonly nextCommittedPrefix: readonly string[];
    }
  | {
      readonly kind: 'continue';
      readonly deltaMessages: readonly RequestMessage[];
      readonly nextCommittedPrefix: readonly string[];
    }
  | {
      readonly kind: 'tool-resume';
      readonly toolMessages: readonly RequestMessage[];
      readonly trailingMessages: readonly RequestMessage[];
      readonly deltaMessages: readonly RequestMessage[];
      readonly nextCommittedPrefix: readonly string[];
    };

export function planSessionContinuation(params: {
  readonly existing?: SessionCommitState & { readonly alive: boolean };
  readonly nextSignature: string;
  readonly nonSystemMessages: readonly RequestMessage[];
  readonly fingerprints?: readonly string[];
}): ContinuationPlan {
  const fingerprints = params.fingerprints ?? computeMessageFingerprints(params.nonSystemMessages);
  const existing = params.existing;

  if (!existing) {
    return {
      kind: 'cold',
      deltaMessages: params.nonSystemMessages,
      nextCommittedPrefix: fingerprints,
    };
  }

  if (!existing.alive) {
    return {
      kind: 'rebuild',
      reason: 'dead',
      deltaMessages: params.nonSystemMessages,
      nextCommittedPrefix: fingerprints,
    };
  }

  if (existing.sessionSignature !== params.nextSignature) {
    return {
      kind: 'rebuild',
      reason: 'signature_changed',
      deltaMessages: params.nonSystemMessages,
      nextCommittedPrefix: fingerprints,
    };
  }

  const prevLen = existing.committedInputFingerprints.length;
  if (fingerprints.length <= prevLen) {
    return {
      kind: 'rebuild',
      reason: 'history_rewritten',
      deltaMessages: params.nonSystemMessages,
      nextCommittedPrefix: fingerprints,
    };
  }

  for (let i = 0; i < prevLen; i += 1) {
    if (fingerprints[i] !== existing.committedInputFingerprints[i]) {
      return {
        kind: 'rebuild',
        reason: 'history_rewritten',
        deltaMessages: params.nonSystemMessages,
        nextCommittedPrefix: fingerprints,
      };
    }
  }

  let cursor = prevLen;
  const nextMsg = params.nonSystemMessages[cursor];
  const expectedHasAssistantOutput = Boolean(
    existing.lastAssistantOutput
    && (normalizeComparableText(existing.lastAssistantOutput.text).length > 0
      || existing.lastAssistantOutput.toolCallIds.length > 0),
  );

  if (nextMsg?.role === 'assistant') {
    if (!existing.lastAssistantOutput) {
      return {
        kind: 'rebuild',
        reason: 'assistant_edited',
        deltaMessages: params.nonSystemMessages,
        nextCommittedPrefix: fingerprints,
      };
    }
    const observed = extractAssistantSummaryFromMessage(nextMsg);
    if (!assistantSummaryMatches(existing.lastAssistantOutput, observed)) {
      return {
        kind: 'rebuild',
        reason: 'assistant_edited',
        deltaMessages: params.nonSystemMessages,
        nextCommittedPrefix: fingerprints,
      };
    }
    cursor += 1;
  } else if (existing.awaitingToolCallIds.length > 0) {
    // Expected the assistant message holding the pending tool calls before tool results
    return {
      kind: 'rebuild',
      reason: 'tool_mismatch',
      deltaMessages: params.nonSystemMessages,
      nextCommittedPrefix: fingerprints,
    };
  } else if (expectedHasAssistantOutput) {
    return {
      kind: 'rebuild',
      reason: 'assistant_edited',
      deltaMessages: params.nonSystemMessages,
      nextCommittedPrefix: fingerprints,
    };
  }

  const remaining = params.nonSystemMessages.slice(cursor);
  if (remaining.length === 0) {
    return {
      kind: 'rebuild',
      reason: 'no_delta',
      deltaMessages: params.nonSystemMessages,
      nextCommittedPrefix: fingerprints,
    };
  }

  if (existing.awaitingToolCallIds.length > 0) {
    const toolMessages: RequestMessage[] = [];
    const seenToolIds = new Set<string>();
    let idx = 0;
    while (idx < remaining.length && remaining[idx].role === 'tool') {
      const msg = remaining[idx];
      toolMessages.push(msg);
      const callId = getToolMessageCallId(msg);
      if (callId) seenToolIds.add(callId);
      idx += 1;
    }
    const trailingMessages = remaining.slice(idx);

    const expectedSet = new Set(existing.awaitingToolCallIds);
    const allExpectedPresent =
      toolMessages.length > 0
      && expectedSet.size === seenToolIds.size
      && [...expectedSet].every((id) => seenToolIds.has(id));

    if (!allExpectedPresent) {
      return {
        kind: 'rebuild',
        reason: 'tool_mismatch',
        deltaMessages: params.nonSystemMessages,
        nextCommittedPrefix: fingerprints,
      };
    }

    return {
      kind: 'tool-resume',
      toolMessages,
      trailingMessages,
      deltaMessages: remaining,
      nextCommittedPrefix: fingerprints,
    };
  }

  return {
    kind: 'continue',
    deltaMessages: remaining,
    nextCommittedPrefix: fingerprints,
  };
}

function normalizeComparableText(text: string): string {
  return text.replace(/\r\n/g, '\n').trim();
}

function assistantSummaryMatches(
  expected: AssistantMessageSummary,
  observed: AssistantMessageSummary,
): boolean {
  if (expected.toolCallIds.length !== observed.toolCallIds.length) {
    return false;
  }
  for (let i = 0; i < expected.toolCallIds.length; i += 1) {
    if (expected.toolCallIds[i] !== observed.toolCallIds[i]) {
      return false;
    }
  }
  if (expected.toolCalls && observed.toolCalls) {
    if (expected.toolCalls.length !== observed.toolCalls.length) {
      return false;
    }
    for (let i = 0; i < expected.toolCalls.length; i += 1) {
      const exp = expected.toolCalls[i];
      const obs = observed.toolCalls[i];
      if (
        exp.id !== obs.id
        || exp.name !== obs.name
        || normalizeToolCallArguments(exp.arguments) !== normalizeToolCallArguments(obs.arguments)
      ) {
        return false;
      }
    }
  }
  return normalizeComparableText(expected.text) === normalizeComparableText(observed.text);
}

export interface FailedToolBatchInfo {
  readonly callIds: readonly string[];
  readonly reason: string;
}

export interface SessionTurnOutcome {
  /** An unsent continuation may leave the previous, already committed turn intact. */
  readonly preserveCommit?: boolean;
  readonly keepSession: boolean;
  readonly assistantOutput?: AssistantMessageSummary;
  readonly awaitingToolCallIds?: readonly string[];
  readonly failedToolBatch?: FailedToolBatchInfo;
}

export interface RunWithSessionParams<TSession extends ManagedCliSession> {
  readonly kind: CliKind;
  readonly options: GenerateOptions;
  readonly sessionSignature: string;
  /** Optional model-visible prefix scope persisted on clean AGY tips for zero-cost read-only fork. */
  readonly prefixScope?: string;
  readonly toolDirectiveMode?: 'handoff' | 'native' | 'none';
  readonly createSession: () => Promise<TSession>;
  /** Called under the session lock when no live hot session exists, before recoverPrefix / createSession. */
  readonly resumeSession?: (input: {
    readonly sessionKey: string;
    readonly sessionSignature: string;
    readonly nonSystemMessages: readonly RequestMessage[];
    readonly fingerprints: readonly string[];
    readonly reason?: SessionRebuildReason;
  }) => Promise<{
    readonly session: TSession;
    readonly deltaMessages: readonly RequestMessage[];
    readonly nextCommittedPrefix: readonly string[];
    readonly priorCommitState: SessionCommitState;
  } | undefined>;
  /** Called under the session lock, before a cold start. */
  readonly recoverPrefix?: (input: {
    readonly fingerprints: readonly string[];
    readonly messages: readonly RequestMessage[];
    readonly reason?: SessionRebuildReason;
  }) => Promise<{ session: TSession; count: number } | undefined>;
  readonly runTurn: (ctx: {
    readonly session: TSession;
    readonly mode: 'cold' | 'continue' | 'tool-resume';
    readonly rebuildReason?: SessionRebuildReason;
    readonly deltaMessages: readonly RequestMessage[];
    readonly toolMessages: readonly RequestMessage[];
    readonly trailingMessages: readonly RequestMessage[];
    readonly nonSystemMessages: readonly RequestMessage[];
    readonly systemPrompt: string;
    readonly hasTools: boolean;
  }) => Promise<SessionTurnOutcome>;
  readonly runEphemeral: () => Promise<void>;
}

export interface CliSessionManagerOptions {
  readonly maxSessions?: number;
  readonly idleTtlMs?: number;
  readonly awaitingToolIdleTtlMs?: number;
  readonly sweepIntervalMs?: number;
  readonly now?: () => number;
  readonly agyResumeStorePath?: string;
  readonly agyPrefixStorePath?: string;
  readonly onReclaimAgyNativeSessions?: (nativeIds: readonly string[]) => void;
  readonly log?: { warn(msg: string): void };
}

export interface CliSessionManagerStats {
  readonly activeSessions: number;
  readonly inFlightSessions: number;
  readonly byKind: Record<CliKind, number>;
  readonly hits: number;
  readonly toolResumes: number;
  readonly coldStarts: number;
  readonly rebuilds: number;
  readonly isolatedRuns: number;
  readonly evictions: number;
}

interface SessionPoolEntry {
  session: ManagedCliSession;
  commitState: SessionCommitState;
  lastUsedAt: number;
  inFlight: boolean;
}

interface FailedToolBatchRecord {
  readonly callIds: ReadonlySet<string>;
  readonly reason: string;
}

export class CliSessionManager {
  readonly agyPrefixes: AgyPrefixIndex;
  readonly agyResumeStore: AgyResumeStore;
  private reclaimAgyNativeSessions: ((nativeIds: readonly string[]) => void) | undefined;
  private readonly maxSessions: number;
  private readonly idleTtlMs: number;
  private readonly awaitingToolIdleTtlMs: number;
  private readonly now: () => number;
  private readonly entries = new Map<string, SessionPoolEntry>();
  private readonly failedToolBatches = new Map<string, FailedToolBatchRecord>();
  private readonly locks = new Map<string, Promise<void>>();
  private sweepTimer: NodeJS.Timeout | undefined;
  private disposed = false;

  private hits = 0;
  private toolResumes = 0;
  private coldStarts = 0;
  private rebuilds = 0;
  private isolatedRuns = 0;
  private evictions = 0;

  constructor(options: CliSessionManagerOptions = {}) {
    this.maxSessions = Math.max(1, options.maxSessions ?? DEFAULT_MAX_HOT_SESSIONS);
    this.idleTtlMs = Math.max(1_000, options.idleTtlMs ?? DEFAULT_SESSION_IDLE_TTL_MS);
    this.awaitingToolIdleTtlMs = Math.max(
      this.idleTtlMs,
      options.awaitingToolIdleTtlMs ?? DEFAULT_AWAITING_TOOL_IDLE_TTL_MS,
    );
    this.now = options.now ?? (() => Date.now());
    this.reclaimAgyNativeSessions = options.onReclaimAgyNativeSessions;
    this.agyResumeStore = new AgyResumeStore({
      filePath: options.agyResumeStorePath,
      now: this.now,
      log: options.log,
    });
    this.agyPrefixes = new AgyPrefixIndex({
      filePath: options.agyPrefixStorePath,
      now: this.now,
      log: options.log,
      onReclaim: (ids) => this.handleAgyReclaim(ids),
    });

    const interval = Math.max(
      1_000,
      options.sweepIntervalMs ?? Math.min(DEFAULT_SWEEP_INTERVAL_MS, Math.max(1_000, Math.floor(this.idleTtlMs / 2))),
    );
    this.sweepTimer = setInterval(() => {
      void this.sweepIdleSessions();
    }, interval);
    this.sweepTimer.unref?.();
  }

  setAgyReclaimHandler(handler: ((nativeIds: readonly string[]) => void) | undefined): void {
    this.reclaimAgyNativeSessions = handler;
  }

  private async preserveDisplacedAgyTip(key: string, currentRemoteSessionId?: string): Promise<void> {
    const previous = await this.agyResumeStore.get(key);
    if (
      !previous
      || !previous.prefixScope
      || !previous.prefixDigest
      || previous.prefixCount === undefined
    ) {
      return;
    }
    if (currentRemoteSessionId && previous.remoteSessionId === currentRemoteSessionId) {
      return;
    }
    await this.agyPrefixes.ensureLoaded();
    this.agyPrefixes.saveDigest(
      previous.prefixScope,
      previous.remoteSessionId,
      previous.prefixDigest,
      previous.prefixCount,
      { originSessionKey: key, toolDigests: previous.toolDigests },
    );
  }

  protectedAgyIds(): ReadonlySet<string> {
    const protectedIds = new Set<string>(this.agyResumeStore.allRemoteSessionIds());
    for (const id of this.agyPrefixes.allNativeIds()) {
      protectedIds.add(id);
    }
    for (const entry of this.entries.values()) {
      if (entry.session.kind === 'agy' && entry.session.remoteSessionId) {
        protectedIds.add(entry.session.remoteSessionId);
      }
    }
    return protectedIds;
  }

  private handleAgyReclaim(candidateIds: readonly string[]): void {
    if (!this.reclaimAgyNativeSessions || candidateIds.length === 0) return;
    const protectedIds = this.protectedAgyIds();
    const orphans = candidateIds.filter((id) => id && !protectedIds.has(id));
    if (orphans.length === 0) return;
    try {
      this.reclaimAgyNativeSessions(orphans);
    } catch {
      // Best-effort cleanup must never disrupt normal turns.
    }
  }

  // Serialize selection and fork with writes to the mutable source tip only.
  async withAgyForkSource<T>(key: string, signal: AbortSignal | undefined, fork: () => Promise<T>): Promise<T> {
    return this.withKeyLock(key, signal, async () => {
      if (this.disposed) throw createDisposedError();
      await Promise.all([this.agyResumeStore.ensureLoaded(), this.agyPrefixes.ensureLoaded(true)]);
      return fork();
    });
  }

  static makeSessionKey(providerId: string, sessionId: string): string {
    return `${providerId}::${sessionId.trim()}`;
  }

  static shouldIsolate(options: GenerateOptions): boolean {
    if (!options.sessionId || !options.sessionId.trim()) {
      return true;
    }
    if (options.purpose !== undefined) {
      return true;
    }
    return false;
  }

  async runWithSession<TSession extends ManagedCliSession>(
    params: RunWithSessionParams<TSession>,
  ): Promise<void> {
    if (this.disposed) {
      throw createDisposedError();
    }
    if (CliSessionManager.shouldIsolate(params.options)) {
      this.isolatedRuns += 1;
      await params.runEphemeral();
      return;
    }

    const sessionId = params.options.sessionId!.trim();
    const key = CliSessionManager.makeSessionKey(params.options.provider, sessionId);

    await this.withKeyLock(key, params.options.signal, async () => {
      if (this.disposed) {
        throw createDisposedError();
      }

      const { systemPrompt, nonSystemMessages, hasTools } = extractSystemAndMessages(params.options, {
        toolDirectiveMode: params.toolDirectiveMode ?? 'handoff',
      });
      const fingerprints = computeMessageFingerprints(nonSystemMessages);

      let existingEntry = this.entries.get(key);
      if (
        existingEntry
        && existingEntry.commitState.awaitingToolCallIds.length > 0
        && !existingEntry.session.isAlive()
      ) {
        this.recordFailedToolBatch(
          key,
          existingEntry.commitState.awaitingToolCallIds,
          'CLI session exited while awaiting tool results',
        );
        this.entries.delete(key);
        await safeDispose(existingEntry.session);
        existingEntry = undefined;
      }

      const failedBatch = this.failedToolBatches.get(key);
      if (failedBatch) {
        if (matchesPendingFailedToolBatch(nonSystemMessages, failedBatch.callIds)) {
          // Keep the failure tombstone armed across DSH automatic retries of the
          // exact same failed tool batch so retries cannot cold-restart tools.
          if (existingEntry) {
            this.entries.delete(key);
            await safeDispose(existingEntry.session);
          }
          throw createLlmFailureError('TRANSPORT', failedBatch.reason);
        }
        this.failedToolBatches.delete(key);
      }

      const plan = planSessionContinuation({
        existing: existingEntry
          ? {
              ...existingEntry.commitState,
              alive: existingEntry.session.isAlive(),
            }
          : undefined,
        nextSignature: params.sessionSignature,
        nonSystemMessages,
        fingerprints,
      });

      let session: TSession;
      let mode: 'cold' | 'continue' | 'tool-resume';
      let rebuildReason: SessionRebuildReason | undefined;
      let deltaMessages = plan.deltaMessages;
      let nextCommittedPrefix = plan.nextCommittedPrefix;
      let resumedFromStore = false;

      if (plan.kind === 'continue' || plan.kind === 'tool-resume') {
        if (!existingEntry) {
          throw new Error('Unexpected missing session entry for continuation');
        }
        session = existingEntry.session as TSession;
        existingEntry.inFlight = true;
        existingEntry.lastUsedAt = this.now();
        mode = plan.kind;
        if (plan.kind === 'continue') {
          this.hits += 1;
        } else {
          this.toolResumes += 1;
        }
      } else {
        const pending = existingEntry?.commitState.awaitingToolCallIds ?? [];
        const canRebuildWithCompletedToolResults =
          pending.length > 0
          && plan.kind === 'rebuild'
          && (plan.reason === 'history_rewritten' || plan.reason === 'signature_changed')
          && tailContainsAllToolResults(nonSystemMessages, pending);
        if (pending.length > 0 && params.recoverPrefix && !canRebuildWithCompletedToolResults) {
          throw createLlmFailureError('TRANSPORT', 'Cannot branch while a tool batch awaits its original results');
        }
        if (existingEntry) {
          this.entries.delete(key);
          await safeDispose(existingEntry.session);
        }
        await this.evictIfNeeded(key);
        rebuildReason = plan.kind === 'rebuild' ? plan.reason : undefined;

        const canTryResume = plan.kind === 'cold' || (plan.kind === 'rebuild' && plan.reason === 'dead');
        const resumed = canTryResume
          ? await params.resumeSession?.({
              sessionKey: key,
              sessionSignature: params.sessionSignature,
              nonSystemMessages,
              fingerprints,
              reason: rebuildReason,
            })
          : undefined;

        let initialCommitState: SessionCommitState = {
          sessionSignature: params.sessionSignature,
          committedInputFingerprints: [],
          awaitingToolCallIds: [],
        };

        if (resumed) {
          resumedFromStore = true;
          this.hits += 1;
          session = resumed.session;
          deltaMessages = resumed.deltaMessages;
          nextCommittedPrefix = resumed.nextCommittedPrefix;
          initialCommitState = resumed.priorCommitState;
          mode = 'continue';
        } else {
          const restored = await params.recoverPrefix?.({
            fingerprints, messages: nonSystemMessages, reason: rebuildReason,
          });
          if (restored) {
            this.hits += 1;
            deltaMessages = nonSystemMessages.slice(restored.count);
          } else if (plan.kind === 'rebuild') {
            this.rebuilds += 1;
          } else {
            this.coldStarts += 1;
          }
          session = restored?.session ?? await params.createSession();
          mode = restored ? 'continue' : 'cold';
        }
        if (this.disposed) {
          await safeDispose(session);
          throw createDisposedError();
        }
        this.entries.set(key, {
          session,
          commitState: initialCommitState,
          lastUsedAt: this.now(),
          inFlight: true,
        });
      }

      const activeEntry = this.entries.get(key);
      let outcome: SessionTurnOutcome | undefined;
      let turnErr: unknown;
      try {
        outcome = await params.runTurn({
          session,
          mode,
          ...(rebuildReason ? { rebuildReason } : {}),
          deltaMessages,
          toolMessages: plan.kind === 'tool-resume' ? plan.toolMessages : [],
          trailingMessages: plan.kind === 'tool-resume' ? plan.trailingMessages : [],
          nonSystemMessages,
          systemPrompt,
          hasTools,
        });
      } catch (err) {
        turnErr = err;
      } finally {
        if (activeEntry && activeEntry.session === session) {
          activeEntry.inFlight = false;
          activeEntry.lastUsedAt = this.now();
        }
      }

      const canKeep =
        turnErr === undefined
        && !this.disposed
        && Boolean(outcome?.keepSession)
        && session.isAlive()
        && this.entries.get(key)?.session === session;

      if (canKeep && outcome?.preserveCommit && (plan.kind === 'continue' || resumedFromStore)) {
        return;
      }
      if (canKeep && activeEntry && !outcome?.preserveCommit) {
        const nextCommitState: SessionCommitState = {
          sessionSignature: session.sessionSignature,
          committedInputFingerprints: nextCommittedPrefix,
          ...(outcome?.assistantOutput ? { lastAssistantOutput: outcome.assistantOutput } : {}),
          awaitingToolCallIds: outcome?.awaitingToolCallIds ? [...outcome.awaitingToolCallIds] : [],
        };
        activeEntry.commitState = nextCommitState;
        activeEntry.lastUsedAt = this.now();
        if (session.kind === 'agy' && session.remoteSessionId) {
          await this.preserveDisplacedAgyTip(key, session.remoteSessionId);
          if (nextCommitState.awaitingToolCallIds.length === 0) {
            let prefixTip: { prefixScope: string; prefixDigest: string; prefixCount: number } | undefined;
            if (
              params.prefixScope
              && nextCommitState.lastAssistantOutput
              && nextCommitState.lastAssistantOutput.toolCallIds.length === 0
              && nextCommitState.lastAssistantOutput.text.length > 0
            ) {
              const completedMessages: RequestMessage[] = [
                ...nonSystemMessages,
                { role: 'assistant', content: nextCommitState.lastAssistantOutput.text },
              ];
              if (canCheckpoint(completedMessages)) {
                const tipFingerprints = computePrefixFingerprints(completedMessages);
                prefixTip = {
                  prefixScope: params.prefixScope,
                  prefixDigest: computeStableHash(tipFingerprints),
                  prefixCount: tipFingerprints.length,
                };
              }
            }
            await this.agyResumeStore.set(key, {
              remoteSessionId: session.remoteSessionId,
              toolDigests: session.toolDigests,
              sessionSignature: nextCommitState.sessionSignature,
              committedInputFingerprints: nextCommitState.committedInputFingerprints,
              ...(nextCommitState.lastAssistantOutput ? { lastAssistantOutput: nextCommitState.lastAssistantOutput } : {}),
              ...(prefixTip ?? {}),
              updatedAt: this.now(),
            });
          } else {
            await this.agyResumeStore.delete(key);
          }
        }
        await this.evictIfNeeded(key);
      } else {
        if (!this.disposed) {
          if (session.kind === 'agy' && !outcome?.preserveCommit) {
            await this.preserveDisplacedAgyTip(key, session.remoteSessionId);
            await this.agyResumeStore.delete(key);
          }
          if (outcome?.failedToolBatch && outcome.failedToolBatch.callIds.length > 0) {
            this.recordFailedToolBatch(key, outcome.failedToolBatch.callIds, outcome.failedToolBatch.reason);
          } else if (outcome?.awaitingToolCallIds && outcome.awaitingToolCallIds.length > 0) {
            this.recordFailedToolBatch(
              key,
              outcome.awaitingToolCallIds,
              'CLI session terminated before tool results could be resumed',
            );
          }
        }
        if (this.entries.get(key)?.session === session) {
          this.entries.delete(key);
        }
        await safeDispose(session);
      }

      if (turnErr !== undefined) {
        throw turnErr;
      }
    });
  }

  async invalidateByKind(kind: CliKind): Promise<void> {
    if (kind === 'agy') {
      await this.agyResumeStore.clear();
      this.agyPrefixes.clear({ reclaim: true });
    }
    const victims: ManagedCliSession[] = [];
    for (const [key, entry] of this.entries.entries()) {
      if (entry.session.kind === kind) {
        if (entry.commitState.awaitingToolCallIds.length > 0) {
          this.recordFailedToolBatch(
            key,
            entry.commitState.awaitingToolCallIds,
            'CLI session was invalidated while awaiting tool results',
          );
        }
        this.entries.delete(key);
        victims.push(entry.session);
      }
    }
    await Promise.all(victims.map((session) => safeDispose(session)));
  }

  async invalidateSession(providerId: string, sessionId: string): Promise<void> {
    const key = CliSessionManager.makeSessionKey(providerId, sessionId);
    if (providerId === 'agy-cli') {
      await this.agyResumeStore.delete(key);
      this.agyPrefixes.deleteByOriginSession(key);
    }
    const entry = this.entries.get(key);
    if (!entry) return;
    if (entry.commitState.awaitingToolCallIds.length > 0) {
      this.recordFailedToolBatch(
        key,
        entry.commitState.awaitingToolCallIds,
        'CLI session was invalidated while awaiting tool results',
      );
    }
    this.entries.delete(key);
    await safeDispose(entry.session);
  }

  async sweepIdleSessions(): Promise<number> {
    const now = this.now();
    const idleCutoff = now - this.idleTtlMs;
    const awaitingCutoff = now - this.awaitingToolIdleTtlMs;
    const victims: ManagedCliSession[] = [];
    for (const [key, entry] of this.entries.entries()) {
      if (entry.inFlight) continue;
      const isAwaitingTools = entry.commitState.awaitingToolCallIds.length > 0;
      const isDead = !entry.session.isAlive();
      const isExpired = isAwaitingTools
        ? entry.lastUsedAt <= awaitingCutoff
        : entry.lastUsedAt <= idleCutoff;
      if (isDead || isExpired) {
        if (isAwaitingTools) {
          this.recordFailedToolBatch(
            key,
            entry.commitState.awaitingToolCallIds,
            isDead
              ? 'CLI session exited while awaiting tool results'
              : 'Suspended CLI session expired while awaiting tool results',
          );
        }
        this.entries.delete(key);
        victims.push(entry.session);
      }
    }
    if (victims.length > 0) {
      this.evictions += victims.length;
      await Promise.all(victims.map((session) => safeDispose(session)));
    }
    return victims.length;
  }

  async disposeAll(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    if (this.sweepTimer) {
      clearInterval(this.sweepTimer);
      this.sweepTimer = undefined;
    }
    this.failedToolBatches.clear();
    const all = [...this.entries.values()].map((entry) => entry.session);
    this.entries.clear();
    await Promise.all(all.map((session) => safeDispose(session)));
    await Promise.all([this.agyResumeStore.flush(), this.agyPrefixes.flush()]);
  }

  getStats(): CliSessionManagerStats {
    const byKind: Record<CliKind, number> = { codex: 0, claude: 0, agy: 0 };
    let inFlightSessions = 0;
    for (const entry of this.entries.values()) {
      byKind[entry.session.kind] += 1;
      if (entry.inFlight) inFlightSessions += 1;
    }
    return {
      activeSessions: this.entries.size,
      inFlightSessions,
      byKind,
      hits: this.hits,
      toolResumes: this.toolResumes,
      coldStarts: this.coldStarts,
      rebuilds: this.rebuilds,
      isolatedRuns: this.isolatedRuns,
      evictions: this.evictions,
    };
  }

  private recordFailedToolBatch(key: string, callIds: readonly string[], reason: string): void {
    const cleaned = callIds.map((id) => id.trim()).filter(Boolean);
    if (cleaned.length === 0) return;
    this.failedToolBatches.set(key, {
      callIds: new Set(cleaned),
      reason,
    });
  }

  private async evictIfNeeded(protectedKey?: string): Promise<void> {
    if (this.entries.size < this.maxSessions && protectedKey !== undefined && !this.entries.has(protectedKey)) {
      return;
    }
    const targetLimit =
      protectedKey !== undefined && !this.entries.has(protectedKey)
        ? this.maxSessions - 1
        : this.maxSessions;

    while (this.entries.size > Math.max(0, targetLimit)) {
      let oldestKey: string | undefined;
      let oldestTime = Infinity;
      for (const [key, entry] of this.entries.entries()) {
        if (key === protectedKey || entry.inFlight || entry.commitState.awaitingToolCallIds.length > 0) {
          continue;
        }
        if (entry.lastUsedAt < oldestTime) {
          oldestTime = entry.lastUsedAt;
          oldestKey = key;
        }
      }
      if (!oldestKey) {
        break;
      }
      const victim = this.entries.get(oldestKey);
      this.entries.delete(oldestKey);
      if (victim) {
        this.evictions += 1;
        await safeDispose(victim.session);
      }
    }
  }

  private async withKeyLock<T>(
    key: string,
    signal: AbortSignal | undefined,
    fn: () => Promise<T>,
  ): Promise<T> {
    const prev = this.locks.get(key) ?? Promise.resolve();
    let release!: () => void;
    const nextTail = new Promise<void>((resolve) => {
      release = resolve;
    });
    const chained = prev.then(() => nextTail);
    this.locks.set(key, chained);

    let acquired = false;
    try {
      await waitWithAbort(prev, signal);
      acquired = true;
      if (signal?.aborted) {
        throw createAbortError();
      }
      return await fn();
    } finally {
      if (acquired) {
        release();
        if (this.locks.get(key) === chained) {
          this.locks.delete(key);
        }
      } else {
        // Release our slot once predecessor finishes so subsequent waiters are never deadlocked
        void prev.finally(() => {
          release();
          if (this.locks.get(key) === chained) {
            this.locks.delete(key);
          }
        });
      }
    }
  }
}

async function safeDispose(session: ManagedCliSession): Promise<void> {
  try {
    await session.dispose();
  } catch {
    // ignore disposal errors during teardown
  }
}

function tailContainsAllToolResults(
  nonSystemMessages: readonly RequestMessage[],
  expectedCallIds: readonly string[],
): boolean {
  if (expectedCallIds.length === 0 || nonSystemMessages.length === 0) return false;
  let lastAssistantIdx = -1;
  for (let i = nonSystemMessages.length - 1; i >= 0; i -= 1) {
    if (nonSystemMessages[i].role === 'assistant') {
      lastAssistantIdx = i;
      break;
    }
  }
  if (lastAssistantIdx < 0) return false;
  const assistantToolIds = new Set(extractAssistantSummaryFromMessage(nonSystemMessages[lastAssistantIdx]).toolCallIds);
  for (const id of expectedCallIds) {
    if (!assistantToolIds.has(id)) return false;
  }
  const seenToolIds = new Set<string>();
  for (let i = lastAssistantIdx + 1; i < nonSystemMessages.length; i += 1) {
    const msg = nonSystemMessages[i];
    if (msg.role !== 'tool') continue;
    const callId = getToolMessageCallId(msg);
    if (callId) seenToolIds.add(callId);
  }
  return expectedCallIds.every((id) => seenToolIds.has(id));
}

function matchesPendingFailedToolBatch(
  nonSystemMessages: readonly RequestMessage[],
  failedCallIds: ReadonlySet<string>,
): boolean {
  if (failedCallIds.size === 0 || nonSystemMessages.length === 0) return false;
  let lastAssistantIdx = -1;
  for (let i = nonSystemMessages.length - 1; i >= 0; i -= 1) {
    if (nonSystemMessages[i].role === 'assistant') {
      lastAssistantIdx = i;
      break;
    }
  }
  for (let i = lastAssistantIdx + 1; i < nonSystemMessages.length; i += 1) {
    const msg = nonSystemMessages[i];
    if (msg.role !== 'tool') continue;
    const callId = getToolMessageCallId(msg);
    if (callId && failedCallIds.has(callId)) {
      return true;
    }
  }
  return false;
}

function createDisposedError(): Error {
  const err = new Error('CLI session manager has been disposed');
  err.name = 'AbortError';
  return err;
}

function createAbortError(): Error {
  const err = new Error('Request aborted while waiting for session lock');
  err.name = 'AbortError';
  return err;
}

function waitWithAbort(promise: Promise<void>, signal?: AbortSignal): Promise<void> {
  if (!signal) return promise;
  if (signal.aborted) {
    return Promise.reject(createAbortError());
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      reject(createAbortError());
    };
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      () => {
        signal.removeEventListener('abort', onAbort);
        resolve();
      },
      (err) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      },
    );
  });
}
