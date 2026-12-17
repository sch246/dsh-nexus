export interface LlmFailure {
  readonly message: string;
  readonly code: string;
  readonly status?: number;
  readonly providerRetryAfterMs?: number;
  readonly requestId?: string;
  readonly offloadImages?: number;
}

export interface LlmProviderInfo {
  id: string;
  name: string;
}

export type ModelModality = 'text' | 'image';

export interface LlmModelBadge {
  text: string | Record<string, string>;
  tone: 'neutral' | 'info' | 'success' | 'warning';
}

export interface LlmModelInfo {
  provider: string;
  id: string;
  name: string;
  description?: string;
  inputModalities?: readonly ModelModality[];
  badge?: LlmModelBadge;
}

export interface LlmModelContext {
  contextWindow: number;
}

export interface LlmReasoningEffortInfo {
  id: string;
  name: string;
  description?: string;
}

export interface LlmModelReasoningInfo {
  efforts: readonly LlmReasoningEffortInfo[];
  defaultEffort?: string;
}

export interface LlmResolvedModelInfo extends LlmModelInfo {
  context?: LlmModelContext;
  defaultMaxTokens?: number;
  reasoning?: LlmModelReasoningInfo;
  systemPromptUpdate?: 'in-history';
  toolUpdate?: 'in-history' | 'addition-only';
}

export interface TextBlock {
  type: 'text';
  text: string;
}

export interface ReasoningBlock {
  type: 'reasoning';
  text: string;
}

export interface ImageBlock {
  type: 'image';
  attachment?: {
    id?: string;
    attachmentId?: string;
    path?: string;
    filePath?: string;
    filename?: string;
    name?: string;
    mediaType?: string;
    mimeType?: string;
    bytes?: number;
    width?: number;
    height?: number;
  };
  offloaded?: true;
}

export interface ImageRequestTargetLike {
  readonly width: number;
  readonly height: number;
  readonly maxBytes?: number;
  readonly maxImageBytes?: number;
  readonly imageTargetBytes?: number;
}

export interface RequestImageAttachmentLike {
  readonly data: Uint8Array;
  readonly mediaType?: string;
  readonly bytes?: number;
  readonly width?: number;
  readonly height?: number;
  readonly ref?: {
    readonly mediaType?: string;
  };
}

export interface AttachmentStoreLike {
  readImageRequest?(
    ref: NonNullable<ImageBlock['attachment']>,
    target: ImageRequestTargetLike,
    signal?: AbortSignal,
  ): Promise<RequestImageAttachmentLike>;
  readImage?(
    ref: NonNullable<ImageBlock['attachment']>,
    signal?: AbortSignal,
  ): Promise<RequestImageAttachmentLike>;
}

export interface FileBlock {
  type: 'file';
  attachment?: {
    id?: string;
    attachmentId?: string;
    path?: string;
    filePath?: string;
    filename?: string;
    name?: string;
    mediaType?: string;
    bytes?: number;
    size?: number;
  };
}

export interface ToolCallBlock {
  type: 'tool-call';
  id: string;
  name: string;
  arguments: string;
}

export interface ToolAdditionBlock {
  type: 'tool-addition';
  toolName: string;
}

export interface ToolRemovalBlock {
  type: 'tool-removal';
  toolName: string;
}

export type KnownContentBlock =
  | TextBlock
  | ReasoningBlock
  | ImageBlock
  | FileBlock
  | ToolCallBlock
  | ToolAdditionBlock
  | ToolRemovalBlock;

export interface ToolSchema {
  deferLoading?: true;
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

export interface RequestMessage {
  readonly role: 'system' | 'developer' | 'user' | 'assistant' | 'tool';
  readonly content: string | readonly (KnownContentBlock | Record<string, unknown>)[];
  readonly id?: string;
  readonly source?: {
    readonly kind?: string;
    readonly callId?: string;
    readonly [key: string]: unknown;
  };
  readonly toolCallId?: string;
  readonly isError?: boolean;
}

export interface ToolHistory {
  readonly tools: readonly ToolSchema[];
  readonly updates: readonly {
    readonly messageId: string;
    readonly additions: readonly ToolSchema[];
  }[];
}

export interface GenerateOptions {
  provider: string;
  model: string;
  reasoningEffort?: string;
  messages: RequestMessage[];
  system?: string;
  tools?: ToolSchema[];
  toolHistory?: ToolHistory;
  temperature?: number;
  maxTokens?: number;
  stop?: string[];
  signal?: AbortSignal;
  sessionId?: string;
  purpose?: string;
  execution?: { readonly mode: 'isolated'; readonly sourceSessionId: string };
}

export interface TokenUsage {
  inputTokens: number;
  outputTokens: number;
  totalTokens?: number;
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
  reasoningTokens?: number;
}

export type FinishReason =
  | { kind: 'stop' }
  | { kind: 'tool-calls' }
  | { kind: 'max-tokens' }
  | { kind: 'aborted'; failure: LlmFailure }
  | { kind: 'error'; failure: LlmFailure };

export type StreamChunk =
  | { type: 'block-start'; index: number; blockType: 'text' | 'reasoning' | 'tool-call' }
  | { type: 'text-delta'; index: number; text: string }
  | { type: 'reasoning-delta'; index: number; text: string }
  | { type: 'tool-call-delta'; index: number; id: string; name?: string; argumentsDelta: string }
  | { type: 'block-end'; index: number; block: TextBlock | ReasoningBlock | ToolCallBlock }
  | { type: 'usage'; usage: TokenUsage; contextOnly?: true; contextOccupancy?: { used: number; size?: number } }
  | {
      type: 'finish';
      reason: FinishReason;
      replayState?: { response: unknown; blocks?: readonly unknown[] };
    };

export interface PreparedAdapterCall {
  readonly model: LlmResolvedModelInfo;
  stream(options: GenerateOptions): AsyncIterable<StreamChunk>;
}

export interface LlmAdapterLike {
  providerInfo(provider: string): LlmProviderInfo;
  providerRetryPolicy(provider: string): undefined;
  imageRequestPricing(provider: string, model: string): undefined;
  imageRequestTarget(
    provider: string,
    model: string,
    image: { width: number; height: number; bytes: number },
  ): { width: number; height: number; maxBytes: number; maxImageBytes: number; imageTargetBytes: number };
  listModels(provider: string): Promise<readonly LlmModelInfo[]>;
  resolveModel(provider: string, model: string, signal?: AbortSignal): Promise<LlmResolvedModelInfo>;
  prepareCall(provider: string, model: string, signal?: AbortSignal): Promise<PreparedAdapterCall>;
  stream(options: GenerateOptions): AsyncIterable<StreamChunk>;
}

export interface AdapterRegistrationHandle {
  (): void;
  replace(providers: string[]): void;
}

export interface LlmRuntimeLike {
  registerAdapter(providers: string[], adapter: LlmAdapterLike): AdapterRegistrationHandle;
  listProviders?(): LlmProviderInfo[];
  listModels?(provider: string): Promise<readonly LlmModelInfo[]>;
  resolveModelInfo?(provider: string, model: string, signal?: AbortSignal): Promise<LlmResolvedModelInfo>;
}

export function createLlmFailureError(
  code: string,
  message: string,
  options?: { cause?: unknown; status?: number },
): Error & { code: string; failure: LlmFailure } {
  const safeMessage = message.trim() || 'CLI model provider failed';
  const err = new Error(safeMessage, options?.cause !== undefined ? { cause: options.cause } : undefined) as Error & {
    code: string;
    failure: LlmFailure;
  };
  const failure: LlmFailure = Object.freeze({
    message: safeMessage,
    code,
    ...(options?.status !== undefined ? { status: options.status } : {}),
  });
  Object.defineProperty(err, 'code', {
    value: code,
    enumerable: true,
    configurable: true,
    writable: true,
  });
  Object.defineProperty(err, 'failure', {
    value: failure,
    enumerable: true,
    configurable: true,
    writable: true,
  });
  return err;
}

export function isLlmFailureError(
  err: unknown,
): err is Error & { code: string; failure: LlmFailure } {
  if (!(err instanceof Error)) return false;
  const rec = err as unknown as Record<string, unknown>;
  const failure = rec.failure as Record<string, unknown> | undefined;
  return (
    typeof rec.code === 'string'
    && Boolean(failure)
    && typeof failure?.code === 'string'
    && typeof failure?.message === 'string'
  );
}

export function classifyCliFailureCode(detail: string): { code: string; message: string } {
  const text = detail.trim() || 'CLI model request failed';
  if (/\b(?:abort(?:ed)?|cancel(?:led)?|interrupted)\b/i.test(text)) {
    return { code: 'ABORTED', message: text };
  }
  if (/\b(?:timed?\s*out|timeout)\b/i.test(text)) {
    return { code: 'TIMEOUT', message: text };
  }
  if (
    /\b(?:unauthori[sz]ed|invalid[_\s-]?api[_\s-]?key|authentication|not\s+logged\s+in|login\s+required|401|403|forbidden)\b/i.test(
      text,
    )
  ) {
    return { code: 'AUTH', message: text };
  }
  if (/\b(?:rate[_\s-]?limit|too\s+many\s+requests|429)\b/i.test(text)) {
    return { code: 'RATE_LIMIT', message: text };
  }
  if (
    /(?:context[\s_-](?:length|window)[\s_-](?:exceed(?:ed|s)?|overflow(?:ed)?|limit)|too\s+(?:long|large)\s+for\s+(?:this|the)\s+model)/i.test(
      text,
    )
  ) {
    return { code: 'CONTEXT_WINDOW_EXCEEDED', message: text };
  }
  if (/\b(?:insufficient[\s_-]+(?:quota|balance|credits?)|quota[\s_-]+(?:exceeded|exhausted)|out[\s_-]+of[\s_-]+credits)\b/i.test(text)) {
    return { code: 'QUOTA', message: text };
  }
  return { code: 'TRANSPORT', message: text };
}
