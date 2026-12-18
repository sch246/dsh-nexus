import type { CapturedToolCall } from '../bridge/mcp-tool-bridge.js';
import type { FinishReason, ReasoningBlock, StreamChunk, TextBlock, TokenUsage, ToolCallBlock } from './dsh-llm-types.js';

export interface EmittedTurnSummary {
  readonly finishKind: FinishReason['kind'] | undefined;
  readonly text: string;
  readonly toolCallIds: readonly string[];
  readonly toolCalls: readonly CapturedToolCall[];
}

type ActiveTextualBlock =
  | { index: number; blockType: 'text'; text: string }
  | { index: number; blockType: 'reasoning'; text: string };

/**
 * Push-to-pull StreamChunk AsyncIterable adhering strictly to DSH BlockAssembler invariants:
 * - balanced block-start -> deltas -> block-end
 * - live occupancy samples are independent of the optional final billing usage
 * - idempotent terminal finish (at most once)
 * - automatic EMPTY_RESPONSE guard if finishStop() sees zero emitted blocks
 */
export class StreamChunkChannel implements AsyncIterable<StreamChunk> {
  private readonly queue: StreamChunk[] = [];
  private waiter: (() => void) | undefined;
  private ended = false;
  private nextIndex = 0;
  private activeBlock: ActiveTextualBlock | undefined;
  private emittedBlockCount = 0;
  private pendingUsage: TokenUsage | undefined;
  private billedUsage?: TokenUsage;

  get finalUsage(): TokenUsage | undefined {
    return this.billedUsage;
  }
  private emittedToolCallCount = 0;
  private emittedReasoningCount = 0;
  private readonly emittedTexts: string[] = [];
  private readonly emittedToolCalls: CapturedToolCall[] = [];
  private finishKind: FinishReason['kind'] | undefined;

  get hasEmittedToolCalls(): boolean {
    return this.emittedToolCallCount > 0;
  }

  get hasVisibleText(): boolean {
    if (this.activeBlock?.blockType === 'text' && this.activeBlock.text.trim().length > 0) {
      return true;
    }
    return this.emittedTexts.some((t) => t.trim().length > 0);
  }

  get hasEmittedReasoning(): boolean {
    if (this.activeBlock?.blockType === 'reasoning' && this.activeBlock.text.length > 0) {
      return true;
    }
    return this.emittedReasoningCount > 0;
  }

  get hasEnded(): boolean {
    return this.ended;
  }

  getEmittedSummary(): EmittedTurnSummary {
    const activeText = this.activeBlock?.blockType === 'text' ? this.activeBlock.text : '';
    const texts = activeText ? [...this.emittedTexts, activeText] : this.emittedTexts;
    return {
      finishKind: this.finishKind,
      text: texts.join('\n').trim(),
      toolCallIds: this.emittedToolCalls.map((c) => c.id),
      toolCalls: [...this.emittedToolCalls],
    };
  }

  pushReasoningDelta(text: string): void {
    if (this.ended || !text) return;
    if (this.activeBlock && this.activeBlock.blockType !== 'reasoning') {
      this.closeActiveBlock();
    }
    if (!this.activeBlock) {
      const index = this.nextIndex++;
      this.activeBlock = { index, blockType: 'reasoning', text: '' };
      this.enqueue({ type: 'block-start', index, blockType: 'reasoning' });
    }
    this.activeBlock.text += text;
    this.enqueue({ type: 'reasoning-delta', index: this.activeBlock.index, text });
  }

  pushTextDelta(text: string): void {
    if (this.ended || !text) return;
    if (this.activeBlock && this.activeBlock.blockType !== 'text') {
      this.closeActiveBlock();
    }
    if (!this.activeBlock) {
      const index = this.nextIndex++;
      this.activeBlock = { index, blockType: 'text', text: '' };
      this.enqueue({ type: 'block-start', index, blockType: 'text' });
    }
    this.activeBlock.text += text;
    this.enqueue({ type: 'text-delta', index: this.activeBlock.index, text });
  }

  emitToolCalls(calls: readonly CapturedToolCall[]): void {
    if (this.ended || calls.length === 0) return;
    this.closeActiveBlock();
    for (const call of calls) {
      const index = this.nextIndex++;
      const block: ToolCallBlock = {
        type: 'tool-call',
        id: call.id,
        name: call.name,
        arguments: call.arguments,
      };
      this.enqueue({ type: 'block-start', index, blockType: 'tool-call' });
      this.enqueue({
        type: 'tool-call-delta',
        index,
        id: call.id,
        name: call.name,
        argumentsDelta: call.arguments,
      });
      this.enqueue({ type: 'block-end', index, block });
      this.emittedBlockCount += 1;
      this.emittedToolCallCount += 1;
      this.emittedToolCalls.push({ id: call.id, name: call.name, arguments: call.arguments });
    }
  }

  private occupancy?: { used: number; size?: number };

  /** Forward absolute window readings without adding them to the billing totals. */
  pushOccupancy(sample: { used: number; size?: number }): void {
    if (this.ended || (this.occupancy?.used === sample.used && this.occupancy.size === sample.size)) return;
    this.occupancy = sample;
    this.enqueue({ type: 'usage', contextOnly: true, contextOccupancy: sample, usage: { inputTokens: 0, outputTokens: 0 } });
  }

  setUsage(usage: TokenUsage): void {
    if (this.ended) return;
    this.pendingUsage = {
      inputTokens: Math.max(0, Math.trunc(usage.inputTokens)),
      outputTokens: Math.max(0, Math.trunc(usage.outputTokens)),
      ...(usage.totalTokens !== undefined ? { totalTokens: Math.max(0, Math.trunc(usage.totalTokens)) } : {}),
      ...(usage.cacheReadTokens !== undefined
        ? { cacheReadTokens: Math.max(0, Math.trunc(usage.cacheReadTokens)) }
        : {}),
      ...(usage.cacheWriteTokens !== undefined
        ? { cacheWriteTokens: Math.max(0, Math.trunc(usage.cacheWriteTokens)) }
        : {}),
      ...(usage.reasoningTokens !== undefined
        ? { reasoningTokens: Math.max(0, Math.trunc(usage.reasoningTokens)) }
        : {}),
    };
  }

  finishStop(): void {
    if (this.ended) return;
    this.closeActiveBlock();
    if (!this.hasVisibleText && this.emittedToolCallCount === 0) {
      this.finishError(
        'EMPTY_RESPONSE',
        this.hasEmittedReasoning
          ? 'CLI model completed after reasoning with no text output or tool calls'
          : 'CLI model completed with no output content',
      );
      return;
    }
    this.flushUsage();
    this.ended = true;
    this.finishKind = 'stop';
    this.enqueue({ type: 'finish', reason: { kind: 'stop' } });
  }

  finishToolCalls(): void {
    if (this.ended) return;
    this.closeActiveBlock();
    if (this.emittedToolCallCount === 0) {
      this.finishError('EMPTY_RESPONSE', 'finishToolCalls called without any emitted tool calls');
      return;
    }
    this.flushUsage();
    this.ended = true;
    this.finishKind = 'tool-calls';
    this.enqueue({ type: 'finish', reason: { kind: 'tool-calls' } });
  }

  finishAborted(message = 'Request aborted by caller'): void {
    if (this.ended) return;
    this.closeActiveBlock();
    this.flushUsage();
    this.ended = true;
    this.finishKind = 'aborted';
    this.enqueue({
      type: 'finish',
      reason: {
        kind: 'aborted',
        failure: Object.freeze({ code: 'ABORTED', message: message.trim() || 'Request aborted by caller' }),
      },
    });
  }

  finishError(code: string, message: string): void {
    if (this.ended) return;
    this.closeActiveBlock();
    this.flushUsage();
    this.ended = true;
    this.finishKind = 'error';
    this.enqueue({
      type: 'finish',
      reason: {
        kind: 'error',
        failure: Object.freeze({
          code: code.trim() || 'UNKNOWN',
          message: message.trim() || 'CLI model request failed',
        }),
      },
    });
  }

  private closeActiveBlock(): void {
    if (!this.activeBlock) return;
    const { index, blockType, text } = this.activeBlock;
    this.activeBlock = undefined;
    if (blockType === 'text' && text.length > 0) {
      this.emittedTexts.push(text);
    } else if (blockType === 'reasoning' && text.length > 0) {
      this.emittedReasoningCount += 1;
    }
    const block: TextBlock | ReasoningBlock = { type: blockType, text };
    this.enqueue({ type: 'block-end', index, block });
    this.emittedBlockCount += 1;
  }

  private flushUsage(): void {
    if (!this.pendingUsage) return;
    const usage = this.pendingUsage;
    this.billedUsage = usage;
    this.pendingUsage = undefined;
    this.enqueue({ type: 'usage', usage, ...(this.occupancy ? { contextOccupancy: this.occupancy } : {}) });
  }

  private enqueue(chunk: StreamChunk): void {
    this.queue.push(chunk);
    const wake = this.waiter;
    this.waiter = undefined;
    wake?.();
  }

  async *[Symbol.asyncIterator](): AsyncIterator<StreamChunk> {
    while (true) {
      while (this.queue.length > 0) {
        const next = this.queue.shift()!;
        yield next;
        if (next.type === 'finish') {
          return;
        }
      }
      if (this.ended) {
        return;
      }
      await new Promise<void>((resolveWait) => {
        this.waiter = resolveWait;
      });
    }
  }
}
