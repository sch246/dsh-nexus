import type { RequestMessage } from './dsh-llm-types.js';
import { computeStableHash, extractAssistantSummaryFromMessage } from './prompt-serializer.js';

interface Checkpoint {
  readonly scope: string;
  readonly count: number;
  readonly digest: string;
  readonly nativeId: string;
  readonly createdAt: number;
}

// ACP fork copies a conversation tip. Only index a tip once it is immutable.
export class AgyPrefixIndex {
  private readonly entries = new Map<string, Checkpoint>();
  // An expired reference doesn't reclaim a native conversation.
  private created = 0;
  private readonly limit = 64;
  private readonly perSession = 8;
  private readonly ttl = 24 * 60 * 60 * 1000;

  constructor(private readonly now: () => number = Date.now) {}

  private prune(): void {
    const cutoff = this.now() - this.ttl;
    for (const [id, entry] of this.entries) {
      if (entry.createdAt <= cutoff) this.entries.delete(id);
    }
  }

  canSave(scope: string): boolean {
    this.prune();
    return this.created < this.limit && this.entries.size < this.limit
      && [...this.entries.values()].filter((entry) => entry.scope === scope).length < this.perSession;
  }

  save(scope: string, nativeId: string, fingerprints: readonly string[]): void {
    if (!this.canSave(scope)) return;
    this.created++;
    const digest = computeStableHash(fingerprints);
    this.entries.set(scope + digest, {
      scope, count: fingerprints.length, digest, nativeId, createdAt: this.now(),
    });
  }

  match(scope: string, fingerprints: readonly string[]): Checkpoint | undefined {
    this.prune();
    let best: Checkpoint | undefined;
    for (const entry of this.entries.values()) {
      if (entry.scope !== scope || entry.count >= fingerprints.length || entry.count <= (best?.count ?? 0)) continue;
      if (entry.digest === computeStableHash(fingerprints.slice(0, entry.count))) best = entry;
    }
    return best;
  }

  forget(scope: string, digest: string): void {
    this.entries.delete(scope + digest);
  }

  clear(): void {
    this.entries.clear();
  }
}

// Do not infer identical attachment contents from paths, IDs or file sizes.
export function canCheckpoint(messages: readonly RequestMessage[]): boolean {
  const last = messages.at(-1);
  return last?.role === 'assistant'
    && extractAssistantSummaryFromMessage(last).text.length > 0
    && messages.every((m) => typeof m.content === 'string'
      || m.content.every((b) => ['text', 'reasoning', 'tool-call'].includes(String(b.type))));
}
