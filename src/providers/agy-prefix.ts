import { readToolDigests, type ToolDigests } from './agy-resume-store.js';
import { randomUUID } from 'node:crypto';
import { mkdir, open, readFile, rename, rm } from 'node:fs/promises';
import { dirname } from 'node:path';
import type { KnownContentBlock, RequestMessage } from './dsh-llm-types.js';
import {
  computeStableHash,
  extractAssistantSummaryFromMessage,
  isContentAddressedAttachmentId,
} from './prompt-serializer.js';

const RETRYABLE_RENAME_CODES = new Set(['EPERM', 'EBUSY', 'EACCES']);
const DEFAULT_MAX_ENTRIES = 128;
const DEFAULT_MAX_PER_BUCKET = 16;
const DEFAULT_RECENT_DENSE_COUNT = 6;
const DEFAULT_TTL_MS = 7 * 24 * 60 * 60 * 1000;

export interface PrefixCheckpoint {
  readonly scope: string;
  readonly count: number;
  readonly digest: string;
  readonly nativeId: string;
  readonly createdAt: number;
  lastUsedAt: number;
  readonly toolDigests?: ToolDigests;
  readonly originSessionKey?: string;
}

export interface AgyPrefixIndexOptions {
  readonly filePath?: string;
  readonly maxEntries?: number;
  readonly maxPerBucket?: number;
  readonly recentDenseCount?: number;
  readonly ttlMs?: number;
  readonly now?: () => number;
  readonly onReclaim?: (nativeIds: readonly string[]) => void;
  readonly log?: { warn(msg: string): void };
}

interface PersistedPrefixFileShape {
  readonly version: 1;
  readonly entries: readonly PrefixCheckpoint[];
}

// ACP fork copies a conversation tip. Only index a tip once it is immutable.
export class AgyPrefixIndex {
  private readonly filePath: string | undefined;
  private readonly maxEntries: number;
  private readonly maxPerBucket: number;
  private readonly recentDenseCount: number;
  private readonly ttlMs: number;
  private readonly now: () => number;
  private readonly log: { warn(msg: string): void };
  private onReclaimCallback: ((nativeIds: readonly string[]) => void) | undefined;

  private readonly entries = new Map<string, PrefixCheckpoint>();
  private loadPromise: Promise<void> | undefined;
  private loaded = false;
  private writeLock: Promise<void> = Promise.resolve();

  constructor(optionsOrNow: AgyPrefixIndexOptions | (() => number) = {}) {
    const opts: AgyPrefixIndexOptions = typeof optionsOrNow === 'function' ? { now: optionsOrNow } : optionsOrNow;
    this.filePath = opts.filePath?.trim() || undefined;
    this.maxEntries = Math.max(1, opts.maxEntries ?? DEFAULT_MAX_ENTRIES);
    this.maxPerBucket = Math.max(1, opts.maxPerBucket ?? DEFAULT_MAX_PER_BUCKET);
    this.recentDenseCount = Math.max(0, Math.min(this.maxPerBucket, opts.recentDenseCount ?? DEFAULT_RECENT_DENSE_COUNT));
    this.ttlMs = Math.max(1_000, opts.ttlMs ?? DEFAULT_TTL_MS);
    this.now = opts.now ?? Date.now;
    this.onReclaimCallback = opts.onReclaim;
    this.log = opts.log ?? {
      warn: (msg) => console.warn(`[dsh-nexus][agy-prefix] ${msg}`),
    };
  }

  setReclaimHandler(handler: ((nativeIds: readonly string[]) => void) | undefined): void {
    this.onReclaimCallback = handler;
  }

  async ensureLoaded(readOnly = false): Promise<void> {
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
    if (!readOnly) this.prune();
  }

  async flush(): Promise<void> {
    if (this.loadPromise) {
      await this.loadPromise;
    }
    await this.writeLock;
  }

  size(): number {
    this.prune();
    return this.entries.size;
  }

  allNativeIds(): ReadonlySet<string> {
    const ids = new Set<string>();
    for (const entry of this.entries.values()) {
      ids.add(entry.nativeId);
    }
    return ids;
  }

  has(scope: string, fingerprints: readonly string[]): boolean {
    this.prune();
    const digest = computeStableHash(fingerprints);
    return this.entries.has(makeEntryKey(scope, digest));
  }

  canSave(scope: string, fingerprints?: readonly string[]): boolean {
    this.prune();
    if (fingerprints && this.entries.has(makeEntryKey(scope, computeStableHash(fingerprints)))) {
      return false;
    }
    return this.maxEntries > 0 && this.maxPerBucket > 0;
  }

  save(
    scope: string,
    nativeId: string,
    fingerprints: readonly string[],
    opts?: { readonly originSessionKey?: string; readonly toolDigests?: ToolDigests },
  ): void {
    if (fingerprints.length === 0) return;
    this.saveDigest(scope, nativeId, computeStableHash(fingerprints), fingerprints.length, opts);
  }

  saveDigest(
    scope: string,
    nativeId: string,
    digest: string,
    count: number,
    opts?: { readonly originSessionKey?: string; readonly toolDigests?: ToolDigests },
  ): void {
    const cleanScope = scope.trim();
    const cleanId = nativeId.trim();
    const cleanDigest = digest.trim();
    if (!cleanScope || !cleanId || !cleanDigest || !Number.isSafeInteger(count) || count <= 0) return;

    const removed = this.pruneInternal();
    const now = this.now();
    const key = makeEntryKey(cleanScope, cleanDigest);
    const existing = this.entries.get(key);
    if (existing) {
      existing.lastUsedAt = now;
      if (existing.nativeId !== cleanId) {
        removed.push(existing.nativeId);
        this.entries.set(key, {
          scope: cleanScope,
          count,
          digest: cleanDigest,
          nativeId: cleanId,
          ...(opts?.toolDigests ? { toolDigests: opts.toolDigests } : {}),
          createdAt: now,
          lastUsedAt: now,
          ...(opts?.originSessionKey?.trim() ? { originSessionKey: opts.originSessionKey.trim() } : {}),
        });
      }
      this.emitReclaim(removed);
      this.schedulePersist();
      return;
    }

    const originSessionKey = opts?.originSessionKey?.trim() || undefined;
    this.entries.set(key, {
      scope: cleanScope,
      count,
      digest: cleanDigest,
      nativeId: cleanId,
      ...(opts?.toolDigests ? { toolDigests: opts.toolDigests } : {}),
      createdAt: now,
      lastUsedAt: now,
      ...(originSessionKey ? { originSessionKey } : {}),
    });

    const bucketKey = originSessionKey ?? cleanScope;
    this.enforceBucketCap(bucketKey, key, removed);
    this.enforceGlobalCap(key, removed);
    this.emitReclaim(removed);
    this.schedulePersist();
  }

  peekSource(key: string): readonly PrefixCheckpoint[] {
    const cutoff = this.now() - this.ttlMs;
    return [...this.entries.values()].filter(entry => entry.originSessionKey === key
      && Math.max(entry.createdAt, entry.lastUsedAt) > cutoff);
  }

  matchAll(scope: string, fingerprints: readonly string[]): readonly PrefixCheckpoint[] {
    const removed = this.pruneInternal();
    if (removed.length > 0) {
      this.emitReclaim(removed);
      this.schedulePersist();
    }

    const digestCache = new Map<number, string>();
    const matches: PrefixCheckpoint[] = [];
    for (const entry of this.entries.values()) {
      if (entry.scope !== scope || entry.count >= fingerprints.length) continue;
      let candidateDigest = digestCache.get(entry.count);
      if (candidateDigest === undefined) {
        candidateDigest = computeStableHash(fingerprints.slice(0, entry.count));
        digestCache.set(entry.count, candidateDigest);
      }
      if (entry.digest === candidateDigest) {
        matches.push(entry);
      }
    }

    matches.sort((a, b) => (b.count - a.count) || (b.lastUsedAt - a.lastUsedAt) || (b.createdAt - a.createdAt));
    return matches;
  }

  match(scope: string, fingerprints: readonly string[]): PrefixCheckpoint | undefined {
    const hit = this.matchAll(scope, fingerprints)[0];
    if (hit) {
      hit.lastUsedAt = this.now();
    }
    return hit;
  }

  touch(scope: string, digest: string): void {
    const entry = this.entries.get(makeEntryKey(scope, digest));
    if (!entry) return;
    entry.lastUsedAt = this.now();
    this.schedulePersist();
  }

  forget(scope: string, digest: string, opts?: { readonly reclaim?: boolean }): void {
    const key = makeEntryKey(scope, digest);
    const entry = this.entries.get(key);
    if (!entry) return;
    this.entries.delete(key);
    if (opts?.reclaim !== false) {
      this.emitReclaim([entry.nativeId]);
    }
    this.schedulePersist();
  }

  deleteByOriginSession(originSessionKey: string): void {
    const removed: string[] = [];
    for (const [key, entry] of this.entries.entries()) {
      if (entry.originSessionKey === originSessionKey) {
        this.entries.delete(key);
        removed.push(entry.nativeId);
      }
    }
    if (removed.length === 0) return;
    this.emitReclaim(removed);
    this.schedulePersist();
  }

  clear(opts?: { readonly reclaim?: boolean }): void {
    if (this.entries.size === 0) return;
    const removed = [...this.entries.values()].map((entry) => entry.nativeId);
    this.entries.clear();
    if (opts?.reclaim) {
      this.emitReclaim(removed);
    }
    this.schedulePersist();
  }

  private prune(): void {
    const removed = this.pruneInternal();
    if (removed.length > 0) {
      this.emitReclaim(removed);
      this.schedulePersist();
    }
  }

  private pruneInternal(): string[] {
    const cutoff = this.now() - this.ttlMs;
    const removed: string[] = [];
    for (const [key, entry] of this.entries.entries()) {
      const activityAt = Math.max(entry.createdAt, entry.lastUsedAt);
      if (activityAt <= cutoff) {
        this.entries.delete(key);
        removed.push(entry.nativeId);
      }
    }
    return removed;
  }

  /**
   * Near-dense, far-sparse retention per bucket:
   * - Protect the newly added key and the `recentDenseCount` most recently created checkpoints.
   * - Protect the earliest anchor (smallest `count`) for mid-history compaction/folding.
   * - Evict the densest interior older checkpoint (smallest distance to neighbors in `count`).
   */
  private enforceBucketCap(bucketKey: string, protectedKey: string, removed: string[]): void {
    const collectBucket = () =>
      [...this.entries.entries()].filter(
        ([, entry]) => (entry.originSessionKey ?? entry.scope) === bucketKey,
      );

    let bucket = collectBucket();
    while (bucket.length > this.maxPerBucket) {
      const recentProtected = new Set<string>([protectedKey]);
      if (this.recentDenseCount > 0) {
        const byRecent = [...bucket].sort(
          (a, b) => (b[1].createdAt - a[1].createdAt) || (b[1].count - a[1].count),
        );
        for (const [k] of byRecent.slice(0, this.recentDenseCount)) {
          recentProtected.add(k);
        }
      }

      const byCount = [...bucket].sort(
        (a, b) => (a[1].count - b[1].count) || (a[1].createdAt - b[1].createdAt),
      );
      const earliestKey = byCount[0]?.[0];

      let victimKey: string | undefined;
      let victimScore = Infinity;
      let victimLastUsed = Infinity;

      for (let i = 0; i < byCount.length; i += 1) {
        const [k, entry] = byCount[i];
        if (recentProtected.has(k)) continue;
        // Prefer keeping the earliest anchor unless every other candidate is protected
        if (k === earliestKey && byCount.length - recentProtected.size > 1) continue;

        const prevCount = i > 0 ? byCount[i - 1][1].count : undefined;
        const nextCount = i + 1 < byCount.length ? byCount[i + 1][1].count : undefined;
        // Distance to nearest neighbor measures local redundancy; smaller = denser = evict first.
        const gap =
          prevCount !== undefined && nextCount !== undefined
            ? Math.min(entry.count - prevCount, nextCount - entry.count)
            : prevCount !== undefined
              ? entry.count - prevCount
              : nextCount !== undefined
                ? nextCount - entry.count
                : Infinity;

        if (gap < victimScore || (gap === victimScore && entry.lastUsedAt < victimLastUsed)) {
          victimScore = gap;
          victimLastUsed = entry.lastUsedAt;
          victimKey = k;
        }
      }

      if (!victimKey) {
        // Fallback: evict oldest non-protected entry by lastUsedAt
        const fallback = [...bucket]
          .filter(([k]) => k !== protectedKey)
          .sort((a, b) => (a[1].lastUsedAt - b[1].lastUsedAt) || (a[1].createdAt - b[1].createdAt))[0];
        victimKey = fallback?.[0];
      }

      if (!victimKey) break;
      const victim = this.entries.get(victimKey);
      this.entries.delete(victimKey);
      if (victim) removed.push(victim.nativeId);
      bucket = collectBucket();
    }
  }

  private enforceGlobalCap(protectedKey: string, removed: string[]): void {
    while (this.entries.size > this.maxEntries) {
      let oldestKey: string | undefined;
      let oldestTime = Infinity;
      for (const [key, entry] of this.entries.entries()) {
        if (key === protectedKey) continue;
        if (entry.lastUsedAt < oldestTime) {
          oldestTime = entry.lastUsedAt;
          oldestKey = key;
        }
      }
      if (!oldestKey) break;
      const victim = this.entries.get(oldestKey);
      this.entries.delete(oldestKey);
      if (victim) removed.push(victim.nativeId);
    }
  }

  private emitReclaim(candidateIds: readonly string[]): void {
    if (!this.onReclaimCallback || candidateIds.length === 0) return;
    const stillActive = this.allNativeIds();
    const unique: string[] = [];
    const seen = new Set<string>();
    for (const id of candidateIds) {
      if (!id || seen.has(id) || stillActive.has(id)) continue;
      seen.add(id);
      unique.push(id);
    }
    if (unique.length === 0) return;
    try {
      this.onReclaimCallback(unique);
    } catch {
      // Reclamation is best-effort and must never disrupt the turn.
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
      this.log.warn(`读取 AGY 前缀索引失败 (${this.filePath}): ${String(err)}`);
      return;
    }

    try {
      const parsed = JSON.parse(raw) as unknown;
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return;
      const rawEntries = (parsed as Record<string, unknown>).entries;
      if (!Array.isArray(rawEntries)) return;
      for (const item of rawEntries) {
        const normalized = normalizeCheckpoint(item);
        if (normalized) {
          this.entries.set(makeEntryKey(normalized.scope, normalized.digest), normalized);
        }
      }
    } catch (err) {
      this.log.warn(`AGY 前缀索引格式无效 (${this.filePath})，已忽略: ${String(err)}`);
    }
  }

  private schedulePersist(): void {
    if (!this.filePath) return;
    const targetPath = this.filePath;
    const run = this.writeLock
      .catch(() => undefined)
      .then(async () => {
        const doc: PersistedPrefixFileShape = {
          version: 1,
          entries: [...this.entries.values()],
        };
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
        this.log.warn(`保存 AGY 前缀索引失败 (${targetPath}): ${String(err)}`);
      });
    this.writeLock = run;
  }
}

function makeEntryKey(scope: string, digest: string): string {
  return `${scope}:${digest}`;
}

function normalizeCheckpoint(raw: unknown): PrefixCheckpoint | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const rec = raw as Record<string, unknown>;
  const scope = typeof rec.scope === 'string' ? rec.scope.trim() : '';
  const digest = typeof rec.digest === 'string' ? rec.digest.trim() : '';
  const nativeId = typeof rec.nativeId === 'string' ? rec.nativeId.trim() : '';
  const count = typeof rec.count === 'number' && Number.isSafeInteger(rec.count) && rec.count > 0 ? rec.count : undefined;
  const createdAt = typeof rec.createdAt === 'number' && Number.isFinite(rec.createdAt) ? rec.createdAt : undefined;
  const lastUsedAt = typeof rec.lastUsedAt === 'number' && Number.isFinite(rec.lastUsedAt) ? rec.lastUsedAt : createdAt;
  const originSessionKey =
    typeof rec.originSessionKey === 'string' && rec.originSessionKey.trim()
      ? rec.originSessionKey.trim()
      : undefined;
  if (!scope || !digest || !nativeId || count === undefined || createdAt === undefined || lastUsedAt === undefined) {
    return undefined;
  }
  return {
    scope,
    count,
    digest,
    nativeId,
    toolDigests: readToolDigests(rec.toolDigests),
    createdAt,
    lastUsedAt,
    ...(originSessionKey ? { originSessionKey } : {}),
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

function isDeterministicCheckpointBlock(rawBlock: unknown): boolean {
  if (!rawBlock || typeof rawBlock !== 'object') return false;
  const block = rawBlock as KnownContentBlock;
  if (
    block.type === 'text'
    || block.type === 'reasoning'
    || block.type === 'tool-call'
    || block.type === 'tool-addition'
    || block.type === 'tool-removal'
  ) {
    return true;
  }
  if (block.type === 'image') {
    return Boolean(block.offloaded) || isContentAddressedAttachmentId(block.attachment?.attachmentId);
  }
  if (block.type === 'file') {
    return isContentAddressedAttachmentId(block.attachment?.attachmentId);
  }
  return false;
}

/**
 * Only checkpoint clean assistant boundaries where all preceding content is deterministic:
 * - ends on an assistant message with visible text and no pending tool calls
 * - any image/file attachments must be content-addressed (`sha256:<64hex>`) or offloaded
 */
export function canCheckpoint(messages: readonly RequestMessage[]): boolean {
  const last = messages.at(-1);
  if (!last || last.role !== 'assistant') return false;
  const summary = extractAssistantSummaryFromMessage(last);
  if (summary.text.length === 0 || summary.toolCallIds.length > 0) return false;
  return messages.every((m) =>
    typeof m.content === 'string'
    || (Array.isArray(m.content) && m.content.every((b) => isDeterministicCheckpointBlock(b))),
  );
}
