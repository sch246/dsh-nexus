import { createHash } from 'node:crypto';
import type { GenerateOptions, KnownContentBlock, RequestMessage, ToolSchema } from './dsh-llm-types.js';

export interface SerializedPrompt {
  readonly systemPrompt: string;
  readonly userPrompt: string;
  readonly hasTools: boolean;
}

export interface ExtractedSystemAndMessages {
  readonly systemPrompt: string;
  readonly nonSystemMessages: readonly RequestMessage[];
  readonly hasTools: boolean;
}

export interface AssistantToolCallSummary {
  readonly id: string;
  readonly name: string;
  readonly arguments: string;
}

export interface AssistantMessageSummary {
  readonly text: string;
  readonly toolCallIds: readonly string[];
  readonly toolCalls?: readonly AssistantToolCallSummary[];
}

const TOOL_BRIDGE_SYSTEM_DIRECTIVE = [
  '[DSH Runtime Tool Bridge]',
  '- You are serving as the model backend for DeepSeek Harness (DSH).',
  '- When you need to inspect files, run code, or execute actions, call ONLY the tools provided by the `dsh_bridge` MCP server.',
  '- NEVER invoke any built-in shell, file, search, or subagent tools native to the local CLI.',
  '- Calling a `dsh_bridge` tool immediately hands the call back to DSH; wait for the host to return the tool result on the next turn.',
].join('\n');

export const NATIVE_TOOL_SYSTEM_DIRECTIVE = [
  '[DSH Runtime Tools]',
  '- You are serving as the model backend for DeepSeek Harness (DSH).',
  '- When you need to inspect files, run code, or execute actions, call ONLY the tools provided by DSH (or the `dsh_bridge` MCP server).',
  '- NEVER invoke any built-in shell, file, search, or subagent tools native to the local CLI.',
].join('\n');

export function extractSystemAndMessages(
  options: GenerateOptions,
  opts?: { includeToolBridgeDirective?: boolean; toolDirectiveMode?: 'handoff' | 'native' | 'none' },
): ExtractedSystemAndMessages {
  const systemParts: string[] = [];
  if (typeof options.system === 'string' && options.system.trim()) {
    systemParts.push(options.system.trim());
  }

  const nonSystemMessages: RequestMessage[] = [];
  for (const msg of options.messages) {
    if (msg.role === 'system') {
      const rendered = renderMessageContent(msg.content, { skipReasoning: true });
      if (rendered.trim()) {
        systemParts.push(rendered.trim());
      }
      continue;
    }
    nonSystemMessages.push(msg);
  }

  const hasTools = Array.isArray(options.tools) && options.tools.length > 0;
  const directiveMode =
    opts?.toolDirectiveMode
    ?? (opts?.includeToolBridgeDirective === false ? 'none' : 'handoff');
  if (hasTools && directiveMode === 'handoff') {
    systemParts.push(TOOL_BRIDGE_SYSTEM_DIRECTIVE);
  } else if (hasTools && directiveMode === 'native') {
    systemParts.push(NATIVE_TOOL_SYSTEM_DIRECTIVE);
  }

  return {
    systemPrompt: systemParts.join('\n\n'),
    nonSystemMessages,
    hasTools,
  };
}

export function serializeMessagesDelta(
  messages: readonly RequestMessage[],
  opts?: { isContinuation?: boolean },
): string {
  if (messages.length === 0) {
    return '';
  }

  if (messages.length === 1 && messages[0].role === 'user') {
    return renderMessageContent(messages[0].content, { skipReasoning: true }).trim();
  }

  const transcriptParts: string[] = [];
  for (const msg of messages) {
    if (msg.role === 'developer') {
      const body = renderMessageContent(msg.content, { skipReasoning: true }).trim();
      if (body) {
        transcriptParts.push(`<developer>\n${body}\n</developer>`);
      }
      continue;
    }

    if (msg.role === 'user') {
      const body = renderMessageContent(msg.content, { skipReasoning: true }).trim();
      if (body) {
        transcriptParts.push(`<user>\n${body}\n</user>`);
      }
      continue;
    }

    if (msg.role === 'assistant') {
      const body = renderMessageContent(msg.content, { skipReasoning: true }).trim();
      if (body) {
        transcriptParts.push(`<assistant>\n${body}\n</assistant>`);
      }
      continue;
    }

    if (msg.role === 'tool') {
      const callId = getToolMessageCallId(msg);
      const isError = Boolean(msg.isError || msg.source?.isError);
      const body = renderMessageContent(msg.content, { skipReasoning: true }).trim();
      transcriptParts.push(
        `<tool_result${callId ? ` call_id="${escapeAttr(callId)}"` : ''} is_error="${isError ? 'true' : 'false'}">\n${body || '(empty output)'}\n</tool_result>`,
      );
    }
  }

  if (transcriptParts.length > 0 && !opts?.isContinuation) {
    transcriptParts.push('Continue as the assistant responding to the latest user message or tool result above.');
  } else if (transcriptParts.length > 0 && opts?.isContinuation) {
    // Only append continuation cue if the delta includes non-user wrapper tags
    transcriptParts.push('Continue as the assistant responding to the latest message or tool result above.');
  }

  return transcriptParts.join('\n\n');
}

export function serializeGenerateOptions(options: GenerateOptions): SerializedPrompt {
  const { systemPrompt, nonSystemMessages, hasTools } = extractSystemAndMessages(options, {
    includeToolBridgeDirective: true,
  });

  return {
    systemPrompt,
    userPrompt: serializeMessagesDelta(nonSystemMessages, { isContinuation: false }),
    hasTools,
  };
}

export function getToolMessageCallId(msg: RequestMessage): string {
  return (
    (typeof msg.source?.callId === 'string' && msg.source.callId)
    || (typeof msg.toolCallId === 'string' && msg.toolCallId)
    || ''
  );
}

export function normalizeToolCallArguments(raw: unknown): string {
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed) return '{}';
    try {
      return stableStringify(JSON.parse(trimmed));
    } catch {
      return trimmed;
    }
  }
  return stableStringify(raw ?? {});
}

export function extractAssistantSummaryFromMessage(msg: RequestMessage): AssistantMessageSummary {
  if (typeof msg.content === 'string') {
    return { text: msg.content.trim(), toolCallIds: [], toolCalls: [] };
  }
  if (!Array.isArray(msg.content)) {
    return { text: '', toolCallIds: [], toolCalls: [] };
  }
  const textParts: string[] = [];
  const toolCallIds: string[] = [];
  const toolCalls: AssistantToolCallSummary[] = [];
  for (const rawBlock of msg.content) {
    if (!rawBlock || typeof rawBlock !== 'object') continue;
    const block = rawBlock as KnownContentBlock;
    if (block.type === 'text' && typeof block.text === 'string' && block.text.length > 0) {
      textParts.push(block.text);
    } else if (block.type === 'tool-call' && typeof block.id === 'string' && block.id.trim()) {
      const id = block.id.trim();
      toolCallIds.push(id);
      toolCalls.push({
        id,
        name: typeof block.name === 'string' ? block.name.trim() : '',
        arguments: normalizeToolCallArguments(block.arguments),
      });
    }
  }
  return {
    text: textParts.join('\n').trim(),
    toolCallIds,
    toolCalls,
  };
}

export function computeStableHash(value: unknown): string {
  return createHash('sha256').update(stableStringify(value)).digest('hex');
}

const CONTENT_ADDRESSED_ATTACHMENT_ID_RE = /^sha256:[0-9a-f]{64}$/i;

export function isContentAddressedAttachmentId(value: unknown): value is string {
  return typeof value === 'string' && CONTENT_ADDRESSED_ATTACHMENT_ID_RE.test(value.trim());
}

export function computeMessageFingerprints(messages: readonly RequestMessage[]): readonly string[] {
  return messages.map((msg) =>
    computeStableHash({
      role: msg.role,
      id: msg.id ?? null,
      toolCallId: getToolMessageCallId(msg) || null,
      isError: Boolean(msg.isError || msg.source?.isError),
      content: normalizeMessageContentForFingerprint(msg.content),
    }),
  );
}

/**
 * Model-visible message fingerprints used for read-only prefix matching (ACP fork).
 * Intentionally excludes host-only message IDs (`msg.id`), normalizes string vs single-text-block
 * representations, normalizes tool-call argument JSON key order, and includes file `attachmentId`.
 */
export function computePrefixFingerprints(messages: readonly RequestMessage[]): readonly string[] {
  return messages.map((msg) =>
    computeStableHash({
      role: msg.role,
      toolCallId: getToolMessageCallId(msg) || null,
      isError: Boolean(msg.isError || msg.source?.isError),
      content: normalizeMessageContentForPrefixFingerprint(msg.content),
    }),
  );
}

export function computeToolsFingerprint(tools: readonly ToolSchema[] | undefined): string {
  if (!tools || tools.length === 0) return 'none';
  return computeStableHash(
    tools.map((tool) => ({
      name: tool.name,
      description: tool.description,
      deferLoading: Boolean(tool.deferLoading),
      parameters: tool.parameters,
    })),
  );
}

function normalizeMessageContentForPrefixFingerprint(content: RequestMessage['content']): unknown {
  if (typeof content === 'string') {
    return content.length > 0 ? [{ type: 'text', text: content }] : [];
  }
  if (!Array.isArray(content)) {
    return [];
  }
  const blocks: unknown[] = [];
  for (const rawBlock of content) {
    if (!rawBlock || typeof rawBlock !== 'object') continue;
    const block = rawBlock as KnownContentBlock;
    if (block.type === 'reasoning') continue;
    if (block.type === 'text') {
      if (typeof block.text === 'string' && block.text.length > 0) {
        blocks.push({ type: 'text', text: block.text });
      }
      continue;
    }
    if (block.type === 'image') {
      blocks.push({
        type: 'image',
        offloaded: Boolean(block.offloaded),
        attachment: block.attachment
          ? {
              id: block.attachment.id ?? null,
              attachmentId: block.attachment.attachmentId ?? null,
              path: block.attachment.path ?? block.attachment.filePath ?? null,
              filename: block.attachment.filename ?? block.attachment.name ?? null,
              mediaType: block.attachment.mediaType ?? block.attachment.mimeType ?? null,
              bytes: block.attachment.bytes ?? null,
            }
          : null,
      });
      continue;
    }
    if (block.type === 'file') {
      blocks.push({
        type: 'file',
        attachment: block.attachment
          ? {
              id: block.attachment.id ?? null,
              attachmentId: block.attachment.attachmentId ?? null,
              path: block.attachment.path ?? block.attachment.filePath ?? null,
              filename: block.attachment.filename ?? block.attachment.name ?? null,
              mediaType: block.attachment.mediaType ?? null,
              bytes: block.attachment.bytes ?? block.attachment.size ?? null,
            }
          : null,
      });
      continue;
    }
    if (block.type === 'tool-call') {
      blocks.push({
        type: 'tool-call',
        id: block.id,
        name: block.name,
        arguments: normalizeToolCallArguments(block.arguments),
      });
      continue;
    }
    blocks.push(rawBlock);
  }
  return blocks;
}

function normalizeMessageContentForFingerprint(content: RequestMessage['content']): unknown {
  if (typeof content === 'string') {
    return content;
  }
  if (!Array.isArray(content)) {
    return '';
  }
  const blocks: unknown[] = [];
  for (const rawBlock of content) {
    if (!rawBlock || typeof rawBlock !== 'object') continue;
    const block = rawBlock as KnownContentBlock;
    // Skip reasoning blocks since DSH history replay may omit or re-project prior reasoning
    if (block.type === 'reasoning') continue;
    if (block.type === 'image') {
      blocks.push({
        type: 'image',
        offloaded: Boolean(block.offloaded),
        attachment: block.attachment
          ? {
              id: block.attachment.id ?? null,
              attachmentId: block.attachment.attachmentId ?? null,
              path: block.attachment.path ?? block.attachment.filePath ?? null,
              filename: block.attachment.filename ?? block.attachment.name ?? null,
              mediaType: block.attachment.mediaType ?? block.attachment.mimeType ?? null,
              bytes: block.attachment.bytes ?? null,
            }
          : null,
      });
      continue;
    }
    if (block.type === 'file') {
      blocks.push({
        type: 'file',
        attachment: block.attachment
          ? {
              id: block.attachment.id ?? null,
              path: block.attachment.path ?? block.attachment.filePath ?? null,
              filename: block.attachment.filename ?? block.attachment.name ?? null,
              mediaType: block.attachment.mediaType ?? null,
              bytes: block.attachment.bytes ?? block.attachment.size ?? null,
            }
          : null,
      });
      continue;
    }
    if (block.type === 'tool-call') {
      blocks.push({
        type: 'tool-call',
        id: block.id,
        name: block.name,
        arguments: typeof block.arguments === 'string' ? block.arguments : stableStringify(block.arguments ?? {}),
      });
      continue;
    }
    blocks.push(rawBlock);
  }
  return blocks;
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => (item === undefined ? 'null' : stableStringify(item))).join(',')}]`;
  }
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([, v]) => v !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${stableStringify(v)}`).join(',')}}`;
}

function renderMessageContent(
  content: RequestMessage['content'],
  opts: { skipReasoning: boolean },
): string {
  if (typeof content === 'string') {
    return content;
  }
  if (!Array.isArray(content)) {
    return '';
  }

  const parts: string[] = [];
  for (const rawBlock of content) {
    if (!rawBlock || typeof rawBlock !== 'object') continue;
    const block = rawBlock as KnownContentBlock;
    switch (block.type) {
      case 'reasoning': {
        if (!opts.skipReasoning && typeof block.text === 'string' && block.text.trim()) {
          parts.push(`<reasoning>\n${block.text.trim()}\n</reasoning>`);
        }
        break;
      }
      case 'text': {
        if (typeof block.text === 'string' && block.text.length > 0) {
          parts.push(block.text);
        }
        break;
      }
      case 'tool-call': {
        const idAttr = typeof block.id === 'string' && block.id ? ` id="${escapeAttr(block.id)}"` : '';
        const nameAttr = typeof block.name === 'string' && block.name ? ` name="${escapeAttr(block.name)}"` : '';
        const args = typeof block.arguments === 'string' ? block.arguments : JSON.stringify(block.arguments ?? {});
        parts.push(`<tool_call${idAttr}${nameAttr}>${args}</tool_call>`);
        break;
      }
      case 'tool-addition': {
        if (typeof block.toolName === 'string' && block.toolName) {
          parts.push(`[Tool enabled: ${block.toolName}]`);
        }
        break;
      }
      case 'tool-removal': {
        if (typeof block.toolName === 'string' && block.toolName) {
          parts.push(`[Tool disabled: ${block.toolName}]`);
        }
        break;
      }
      case 'image': {
        const att = block.attachment;
        const name = att?.filename || att?.name || 'image';
        const path = att?.path || att?.filePath;
        const media = att?.mediaType || att?.mimeType;
        const meta = [media, path ? `path=${path}` : undefined, block.offloaded ? 'offloaded' : undefined]
          .filter(Boolean)
          .join(', ');
        parts.push(`[Image attachment: ${name}${meta ? ` (${meta})` : ''}]`);
        break;
      }
      case 'file': {
        const att = block.attachment;
        const name = att?.filename || att?.name || 'file';
        const path = att?.path || att?.filePath;
        const bytes = att?.bytes ?? att?.size;
        const meta = [bytes !== undefined ? `${bytes} bytes` : undefined, path ? `path=${path}` : undefined]
          .filter(Boolean)
          .join(', ');
        parts.push(`[File attachment: ${name}${meta ? ` (${meta})` : ''}]`);
        break;
      }
      default: {
        const rec = rawBlock as Record<string, unknown>;
        if (typeof rec.text === 'string' && rec.text) {
          parts.push(rec.text);
        }
        break;
      }
    }
  }
  return parts.join('\n');
}

function escapeAttr(value: string): string {
  return value.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
}

export function applyStopSequences(
  text: string,
  stopSequences: readonly string[] | undefined,
): { truncated: boolean; text: string; matchedStop?: string } {
  if (!stopSequences || stopSequences.length === 0 || !text) {
    return { truncated: false, text };
  }
  let earliestIndex = -1;
  let matchedStop: string | undefined;
  for (const seq of stopSequences) {
    if (!seq) continue;
    const idx = text.indexOf(seq);
    if (idx !== -1 && (earliestIndex === -1 || idx < earliestIndex)) {
      earliestIndex = idx;
      matchedStop = seq;
    }
  }
  if (earliestIndex === -1) {
    return { truncated: false, text };
  }
  return {
    truncated: true,
    text: text.slice(0, earliestIndex),
    matchedStop,
  };
}

export interface StopSequenceFilter {
  push(chunk: string): { emit: string; hitStop: boolean };
  flush(): string;
}

export function createStopSequenceFilter(stopSequences: readonly string[] | undefined): StopSequenceFilter {
  const stops = (stopSequences ?? []).filter((s) => s.length > 0);
  if (stops.length === 0) {
    return {
      push: (chunk: string) => ({ emit: chunk, hitStop: false }),
      flush: () => '',
    };
  }
  const maxKeep = stops.reduce((max, s) => Math.max(max, s.length - 1), 0);
  let pending = '';
  let stopped = false;

  return {
    push(chunk: string) {
      if (stopped || !chunk) {
        return { emit: '', hitStop: stopped };
      }
      pending += chunk;
      const check = applyStopSequences(pending, stops);
      if (check.truncated) {
        stopped = true;
        pending = '';
        return { emit: check.text, hitStop: true };
      }
      if (maxKeep === 0) {
        const out = pending;
        pending = '';
        return { emit: out, hitStop: false };
      }
      if (pending.length > maxKeep) {
        const cut = pending.length - maxKeep;
        const out = pending.slice(0, cut);
        pending = pending.slice(cut);
        return { emit: out, hitStop: false };
      }
      return { emit: '', hitStop: false };
    },
    flush() {
      if (stopped || !pending) return '';
      const out = pending;
      pending = '';
      return out;
    },
  };
}
