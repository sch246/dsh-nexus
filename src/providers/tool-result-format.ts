import type { McpToolCallResultPayload, McpToolResultContent } from '../bridge/mcp-tool-bridge.js';
import type { ImageBlock, KnownContentBlock, RequestMessage, ToolSchema } from './dsh-llm-types.js';
import { formatImagePlaceholder, type MultimodalPart, type ResolvedImageSlot } from './image-loader.js';
import { getToolMessageCallId } from './prompt-serializer.js';

export interface ResolvedImageData {
  readonly base64: string;
  readonly mediaType: string;
}

export type ResolvedImageInput = ResolvedImageData | ResolvedImageSlot | undefined;

function unpackImageSlot(slot: ResolvedImageInput): ResolvedImageSlot {
  if (!slot) return {};
  if ('base64' in slot) return { image: slot };
  return slot;
}

export type ParsedToolResultPart =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly block: ImageBlock };

export interface ParsedToolResultMessage {
  readonly callId: string;
  readonly isError: boolean;
  readonly text: string;
  readonly images: readonly ImageBlock[];
  readonly parts: readonly ParsedToolResultPart[];
}

export type CodexDynamicToolContentItem =
  | { readonly type: 'inputText'; readonly text: string }
  | { readonly type: 'inputImage'; readonly imageUrl: string };

export interface CodexDynamicToolResponse {
  readonly contentItems: readonly CodexDynamicToolContentItem[];
  readonly success: boolean;
}

export interface CodexDynamicToolSpec {
  readonly type: 'function';
  readonly name: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
  readonly deferLoading?: boolean;
}

export interface MappedCodexDynamicTools {
  readonly specs: readonly CodexDynamicToolSpec[];
  readonly dynamicToOriginal: ReadonlyMap<string, string>;
}

const SAFE_DYNAMIC_TOOL_NAME_RE = /^[a-zA-Z0-9_-]{1,64}$/;

export function buildCodexDynamicToolSpecs(tools: readonly ToolSchema[]): MappedCodexDynamicTools {
  const specs: CodexDynamicToolSpec[] = [];
  const dynamicToOriginal = new Map<string, string>();
  const usedNames = new Set<string>();

  for (let i = 0; i < tools.length; i += 1) {
    const tool = tools[i];
    let candidate = SAFE_DYNAMIC_TOOL_NAME_RE.test(tool.name)
      ? tool.name
      : `tool_${i}_${tool.name.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 48)}`;
    if (!candidate) candidate = `tool_${i}`;
    let suffix = 1;
    while (usedNames.has(candidate)) {
      const tag = `_${suffix++}`;
      candidate = `${candidate.slice(0, Math.max(1, 64 - tag.length))}${tag}`;
    }
    usedNames.add(candidate);
    dynamicToOriginal.set(candidate, tool.name);

    const rawSchema = tool.parameters;
    const inputSchema =
      rawSchema && typeof rawSchema === 'object' && !Array.isArray(rawSchema)
        ? (rawSchema.type ? rawSchema : { type: 'object', properties: {}, ...rawSchema })
        : { type: 'object', properties: {} };

    specs.push({
      type: 'function',
      name: candidate,
      description: tool.description || tool.name,
      inputSchema,
      ...(tool.deferLoading ? { deferLoading: true } : {}),
    });
  }

  return { specs, dynamicToOriginal };
}

export function parseToolResultMessage(msg: RequestMessage): ParsedToolResultMessage {
  const callId = getToolMessageCallId(msg);
  const isError = Boolean(msg.isError || msg.source?.isError);
  const images: ImageBlock[] = [];
  const textParts: string[] = [];
  const parts: ParsedToolResultPart[] = [];

  const pushText = (text: string) => {
    textParts.push(text);
    const prev = parts[parts.length - 1];
    if (prev && prev.type === 'text') {
      parts[parts.length - 1] = { type: 'text', text: `${prev.text}\n${text}` };
    } else {
      parts.push({ type: 'text', text });
    }
  };

  if (typeof msg.content === 'string') {
    if (msg.content.length > 0) {
      pushText(msg.content);
    }
  } else if (Array.isArray(msg.content)) {
    for (const rawBlock of msg.content) {
      if (!rawBlock || typeof rawBlock !== 'object') continue;
      const block = rawBlock as KnownContentBlock;
      if (block.type === 'text' && typeof block.text === 'string' && block.text.length > 0) {
        pushText(block.text);
      } else if (block.type === 'image') {
        images.push(block);
        parts.push({ type: 'image', block });
      } else if (block.type === 'file') {
        const att = block.attachment;
        const name = att?.filename || att?.name || 'file';
        const path = att?.path || att?.filePath;
        pushText(`[File attachment: ${name}${path ? ` (path=${path})` : ''}]`);
      } else {
        const rec = rawBlock as Record<string, unknown>;
        if (typeof rec.text === 'string' && rec.text.length > 0) {
          pushText(rec.text);
        }
      }
    }
  }

  return {
    callId,
    isError,
    text: textParts.join('\n').trim(),
    images,
    parts,
  };
}

export function toCodexDynamicToolResponse(
  parsed: ParsedToolResultMessage,
  resolvedImages: readonly ResolvedImageInput[] = [],
  trailingParts: readonly MultimodalPart[] = [],
): CodexDynamicToolResponse {
  const contentItems: CodexDynamicToolContentItem[] = [];
  const pushTextItem = (text: string, sep = '\n') => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const prev = contentItems[contentItems.length - 1];
    if (prev && prev.type === 'inputText') {
      contentItems[contentItems.length - 1] = { type: 'inputText', text: `${prev.text}${sep}${trimmed}` };
    } else {
      contentItems.push({ type: 'inputText', text: trimmed });
    }
  };

  if (Array.isArray(parsed.parts) && parsed.parts.length > 0) {
    let imageIdx = 0;
    for (const part of parsed.parts) {
      if (part.type === 'text') {
        pushTextItem(part.text);
        continue;
      }
      const { image: img, reason } = unpackImageSlot(resolvedImages[imageIdx++]);
      if (img) {
        contentItems.push({
          type: 'inputImage',
          imageUrl: `data:${img.mediaType};base64,${img.base64}`,
        });
      } else if (!part.block.offloaded) {
        pushTextItem(formatImagePlaceholder(part.block, reason));
      }
    }
  } else {
    if (parsed.text) {
      contentItems.push({ type: 'inputText', text: parsed.text });
    }
    for (const slot of resolvedImages) {
      const { image: img } = unpackImageSlot(slot);
      if (!img) continue;
      contentItems.push({
        type: 'inputImage',
        imageUrl: `data:${img.mediaType};base64,${img.base64}`,
      });
    }
  }

  if (contentItems.length === 0) {
    contentItems.push({
      type: 'inputText',
      text: parsed.isError ? '(tool error with empty output)' : '(empty output)',
    });
  }

  for (let i = 0; i < trailingParts.length; i += 1) {
    const part = trailingParts[i];
    if (part.type === 'text') {
      pushTextItem(part.text, i === 0 ? '\n\n' : '\n');
    } else {
      contentItems.push({
        type: 'inputImage',
        imageUrl: `data:${part.image.mediaType};base64,${part.image.base64}`,
      });
    }
  }

  return {
    contentItems,
    success: !parsed.isError,
  };
}

export function toMcpToolResultPayload(
  parsed: ParsedToolResultMessage,
  resolvedImages: readonly ResolvedImageInput[] = [],
  trailingParts: readonly MultimodalPart[] = [],
): McpToolCallResultPayload {
  const content: McpToolResultContent[] = [];
  const pushTextItem = (text: string, sep = '\n') => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const prev = content[content.length - 1];
    if (prev && prev.type === 'text') {
      content[content.length - 1] = { type: 'text', text: `${prev.text}${sep}${trimmed}` };
    } else {
      content.push({ type: 'text', text: trimmed });
    }
  };

  if (Array.isArray(parsed.parts) && parsed.parts.length > 0) {
    let imageIdx = 0;
    for (const part of parsed.parts) {
      if (part.type === 'text') {
        pushTextItem(part.text);
        continue;
      }
      const { image: img, reason } = unpackImageSlot(resolvedImages[imageIdx++]);
      if (img) {
        content.push({
          type: 'image',
          data: img.base64,
          mimeType: img.mediaType,
        });
      } else if (!part.block.offloaded) {
        pushTextItem(formatImagePlaceholder(part.block, reason));
      }
    }
  } else {
    if (parsed.text) {
      content.push({ type: 'text', text: parsed.text });
    }
    for (const slot of resolvedImages) {
      const { image: img } = unpackImageSlot(slot);
      if (!img) continue;
      content.push({
        type: 'image',
        data: img.base64,
        mimeType: img.mediaType,
      });
    }
  }

  if (content.length === 0) {
    content.push({
      type: 'text',
      text: parsed.isError ? '(tool error with empty output)' : '(empty output)',
    });
  }

  for (let i = 0; i < trailingParts.length; i += 1) {
    const part = trailingParts[i];
    if (part.type === 'text') {
      pushTextItem(part.text, i === 0 ? '\n\n' : '\n');
    } else {
      content.push({
        type: 'image',
        data: part.image.base64,
        mimeType: part.image.mediaType,
      });
    }
  }

  return {
    content,
    isError: parsed.isError,
  };
}
