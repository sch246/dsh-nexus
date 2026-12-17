import { randomUUID } from 'node:crypto';
import { mkdir, open, readFile, rename, rm } from 'node:fs/promises';
import { dirname } from 'node:path';
import type { AssistantMessageSummary, AssistantToolCallSummary } from './prompt-serializer.js';

const RETRYABLE_RENAME_CODES = new Set(['EPERM', 'EBUSY', 'EACCES']);
const DEFAULT_MAX_PERSISTED_SESSIONS = 256;
const DEFAULT_PERSISTED_TTL_MS = 30 * 24 * 60 * 60_000;

export type ToolDigests = Readonly<Record<string, string>>;

export function readToolDigests(value: unknown): ToolDigests | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return;
  if (Object.values(value).every(v => typeof v === 'string')) return value as ToolDigests;
}

export interface AgyResumableState {
  readonly toolDigests?: ToolDigests;
  readonly remoteSessionId: string;
  readonly sessionSignature: string;
  readonly committedInputFingerprints: readonly string[];
  readonly lastAssistantOutput?: AssistantMessageSummary;
  readonly prefixScope?: string;
  readonly prefixDigest?: string;
  readonly prefixCount?: number;
  readonly updatedAt: number;
}

export interface AgyResumeStoreOptions {
  readonly filePath?: string;
  readonly maxEntries?: number;
  readonly ttlMs?: number;
  readonly now?: () => number;
  readonly log?: { warn(msg: string): void };
}

interface PersistedFileShape {
  readonly version: 1;
  readonly sessions: Record<string, AgyResumableState>;
}

export class AgyResumeStore {
  private readonly filePath: string | undefined;
  private readonly maxEntries: number;
  private readonly ttlMs: number;
  private readonly now: () => number;
  private readonly log: { warn(msg: string): void };
  private readonly entries = new Map<string, AgyResumableState>();
  private loadPromise: Promise<void> | undefined;
  private loaded = false;
  private writeLock: Promise<void> = Promise.resolve();

  constructor(options: AgyResumeStoreOptions = {}) {
    this.filePath = options.filePath?.trim() || undefined;
    this.maxEntries = Math.max(1, options.maxEntries ?? DEFAULT_MAX_PERSISTED_SESSIONS);
    this.ttlMs = Math.max(1_000, options.ttlMs ?? DEFAULT_PERSISTED_TTL_MS);
    this.now = options.now ?? (() => Date.now());
    this.log = options.log ?? {
      warn: (msg) => console.warn(`[dsh-nexus][agy-resume] ${msg}`),
    };
  }

  async ensureLoaded(): Promise<void> {
    if (this.loaded) return;
    if (!this.filePath) {
      this.loaded = true;
      return;
    }
    if (!this.loadPromise) {
      this.loadPromise = this.loadFromDisk().finally(() => {
        this.loaded = true;
      });
    }
    await this.loadPromise;
  }

  peek(key: string): AgyResumableState | undefined {
    const state = this.entries.get(key);
    return state && state.updatedAt > this.now() - this.ttlMs ? state : undefined;
  }

  async get(key: string): Promise<AgyResumableState | undefined> {
    await this.ensureLoaded();
    this.pruneInMemory();
    return this.entries.get(key);
  }

  async list(): Promise<readonly { readonly key: string; readonly state: AgyResumableState }[]> {
    await this.ensureLoaded();
    this.pruneInMemory();
    return [...this.entries.entries()].map(([key, state]) => ({ key, state }));
  }

  allRemoteSessionIds(): ReadonlySet<string> {
    const ids = new Set<string>();
    for (const entry of this.entries.values()) {
      ids.add(entry.remoteSessionId);
    }
    return ids;
  }

  async set(key: string, state: AgyResumableState): Promise<void> {
    await this.ensureLoaded();
    const remoteSessionId = state.remoteSessionId.trim();
    if (!remoteSessionId) return;
    const prefixScope = state.prefixScope?.trim() || undefined;
    const prefixDigest = state.prefixDigest?.trim() || undefined;
    const prefixCount =
      typeof state.prefixCount === 'number' && Number.isSafeInteger(state.prefixCount) && state.prefixCount > 0
        ? state.prefixCount
        : undefined;
    this.entries.set(key, {
      remoteSessionId,
      sessionSignature: state.sessionSignature,
      toolDigests: state.toolDigests,
      committedInputFingerprints: [...state.committedInputFingerprints],
      ...(state.lastAssistantOutput ? { lastAssistantOutput: cloneAssistantSummary(state.lastAssistantOutput) } : {}),
      ...(prefixScope && prefixDigest && prefixCount !== undefined ? { prefixScope, prefixDigest, prefixCount } : {}),
      updatedAt: Number.isFinite(state.updatedAt) ? state.updatedAt : this.now(),
    });
    this.pruneInMemory();
    this.schedulePersist();
  }

  async delete(key: string): Promise<void> {
    await this.ensureLoaded();
    if (!this.entries.delete(key)) return;
    this.schedulePersist();
  }

  async clear(): Promise<void> {
    await this.ensureLoaded();
    if (this.entries.size === 0) return;
    this.entries.clear();
    this.schedulePersist();
  }

  async flush(): Promise<void> {
    if (this.loadPromise) {
      await this.loadPromise;
    }
    await this.writeLock;
  }

  size(): number {
    this.pruneInMemory();
    return this.entries.size;
  }

  private pruneInMemory(): void {
    const cutoff = this.now() - this.ttlMs;
    for (const [key, entry] of this.entries.entries()) {
      if (entry.updatedAt <= cutoff) {
        this.entries.delete(key);
      }
    }
    if (this.entries.size <= this.maxEntries) return;
    const sorted = [...this.entries.entries()].sort((a, b) => a[1].updatedAt - b[1].updatedAt);
    const excess = this.entries.size - this.maxEntries;
    for (let i = 0; i < excess; i += 1) {
      this.entries.delete(sorted[i][0]);
    }
  }

  private async loadFromDisk(): Promise<void> {
    if (!this.filePath) return;
    let raw: string;
    try {
      raw = await readFile(this.filePath, 'utf8');
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
        return;
      }
      this.log.warn(`读取 AGY 会话恢复索引失败 (${this.filePath}): ${String(err)}`);
      return;
    }

    try {
      const parsed = JSON.parse(raw) as unknown;
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return;
      const sessionsObj = (parsed as Record<string, unknown>).sessions;
      if (!sessionsObj || typeof sessionsObj !== 'object' || Array.isArray(sessionsObj)) return;
      for (const [key, value] of Object.entries(sessionsObj as Record<string, unknown>)) {
        const normalized = normalizePersistedState(value);
        if (normalized) {
          this.entries.set(key, normalized);
        }
      }
      this.pruneInMemory();
    } catch (err) {
      this.log.warn(`AGY 会话恢复索引格式无效 (${this.filePath})，已忽略: ${String(err)}`);
    }
  }

  private schedulePersist(): void {
    if (!this.filePath) return;
    const targetPath = this.filePath;
    const run = this.writeLock
      .catch(() => undefined)
      .then(async () => {
        this.pruneInMemory();
        const sessions: Record<string, AgyResumableState> = {};
        for (const [key, entry] of this.entries.entries()) {
          sessions[key] = entry;
        }
        const doc: PersistedFileShape = { version: 1, sessions };
        await mkdir(dirname(targetPath), { recursive: true });
        const tmpPath = `${targetPath}.tmp-${process.pid}-${randomUUID()}`;
        const payload = `${JSON.stringify(doc, null, 2)}\n`;
        const handle = await open(tmpPath, 'w', 0o600);
        try {
          await handle.writeFile(payload, 'utf8');
          await handle.sync();
        } finally {
          await handle.close();
        }
        try {
          await renameWithRetry(tmpPath, targetPath);
        } catch (err) {
          await rm(tmpPath, { force: true }).catch(() => {});
          throw err;
        }
      })
      .catch((err) => {
        this.log.warn(`保存 AGY 会话恢复索引失败 (${targetPath}): ${String(err)}`);
      });
    this.writeLock = run;
  }
}

function cloneAssistantSummary(summary: AssistantMessageSummary): AssistantMessageSummary {
  return {
    text: summary.text,
    toolCallIds: [...summary.toolCallIds],
    ...(summary.toolCalls
      ? {
          toolCalls: summary.toolCalls.map((call) => ({
            id: call.id,
            name: call.name,
            arguments: call.arguments,
          })),
        }
      : {}),
  };
}

function normalizePersistedState(raw: unknown): AgyResumableState | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const rec = raw as Record<string, unknown>;
  const remoteSessionId = typeof rec.remoteSessionId === 'string' ? rec.remoteSessionId.trim() : '';
  const sessionSignature = typeof rec.sessionSignature === 'string' ? rec.sessionSignature : '';
  const updatedAt = typeof rec.updatedAt === 'number' && Number.isFinite(rec.updatedAt) ? rec.updatedAt : undefined;
  if (!remoteSessionId || !sessionSignature || updatedAt === undefined) return undefined;
  if (!Array.isArray(rec.committedInputFingerprints) || !rec.committedInputFingerprints.every((v) => typeof v === 'string')) {
    return undefined;
  }
  const lastAssistantOutput = normalizeAssistantSummary(rec.lastAssistantOutput);
  const prefixScope = typeof rec.prefixScope === 'string' && rec.prefixScope.trim() ? rec.prefixScope.trim() : undefined;
  const prefixDigest = typeof rec.prefixDigest === 'string' && rec.prefixDigest.trim() ? rec.prefixDigest.trim() : undefined;
  const prefixCount =
    typeof rec.prefixCount === 'number' && Number.isSafeInteger(rec.prefixCount) && rec.prefixCount > 0
      ? rec.prefixCount
      : undefined;
  return {
    remoteSessionId,
    sessionSignature,
    toolDigests: readToolDigests(rec.toolDigests),
    committedInputFingerprints: [...(rec.committedInputFingerprints as string[])],
    ...(lastAssistantOutput ? { lastAssistantOutput } : {}),
    ...(prefixScope && prefixDigest && prefixCount !== undefined ? { prefixScope, prefixDigest, prefixCount } : {}),
    updatedAt,
  };
}

function normalizeAssistantSummary(raw: unknown): AssistantMessageSummary | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const rec = raw as Record<string, unknown>;
  if (typeof rec.text !== 'string') return undefined;
  if (!Array.isArray(rec.toolCallIds) || !rec.toolCallIds.every((v) => typeof v === 'string')) {
    return undefined;
  }
  let toolCalls: AssistantToolCallSummary[] | undefined;
  if (Array.isArray(rec.toolCalls)) {
    toolCalls = [];
    for (const item of rec.toolCalls) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) return undefined;
      const call = item as Record<string, unknown>;
      if (typeof call.id !== 'string' || typeof call.name !== 'string' || typeof call.arguments !== 'string') {
        return undefined;
      }
      toolCalls.push({ id: call.id, name: call.name, arguments: call.arguments });
    }
  }
  return {
    text: rec.text,
    toolCallIds: [...(rec.toolCallIds as string[])],
    ...(toolCalls ? { toolCalls } : {}),
  };
}

async function renameWithRetry(src: string, dest: string): Promise<void> {
  let attempt = 0;
  while (true) {
    try {
      await rename(src, dest);
      return;
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code;
      if (!code || !RETRYABLE_RENAME_CODES.has(code) || attempt >= 4) {
        throw err;
      }
      attempt += 1;
      await new Promise((resolve) => setTimeout(resolve, 25 * attempt));
    }
  }
}
