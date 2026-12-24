import { readFile, stat } from 'node:fs/promises';
import { extname } from 'node:path';
import type {
  AttachmentStoreLike,
  ImageBlock,
  ImageRequestTargetLike,
  KnownContentBlock,
  RequestMessage,
} from './dsh-llm-types.js';
import { getToolMessageCallId, serializeMessagesDelta } from './prompt-serializer.js';
import type { ResolvedImageData } from './tool-result-format.js';

export const DEFAULT_IMAGE_MAX_DIMENSION = 2048;
export const DEFAULT_IMAGE_MAX_BYTES = 4 * 1024 * 1024;

function resolveTargetMaxBytes(target: ImageRequestTargetLike): number {
  const candidate = target.maxBytes ?? target.maxImageBytes ?? target.imageTargetBytes ?? DEFAULT_IMAGE_MAX_BYTES;
  return typeof candidate === 'number' && Number.isFinite(candidate) && candidate > 0
    ? Math.floor(candidate)
    : DEFAULT_IMAGE_MAX_BYTES;
}

export const DEFAULT_IMAGE_REQUEST_TARGET: ImageRequestTargetLike = Object.freeze({
  width: DEFAULT_IMAGE_MAX_DIMENSION,
  height: DEFAULT_IMAGE_MAX_DIMENSION,
  maxBytes: DEFAULT_IMAGE_MAX_BYTES,
  maxImageBytes: DEFAULT_IMAGE_MAX_BYTES,
  imageTargetBytes: DEFAULT_IMAGE_MAX_BYTES,
});

export type MultimodalPart =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly image: ResolvedImageData };

export interface BuiltMultimodalTurnInput {
  readonly hasImages: boolean;
  readonly fallbackText: string;
  readonly parts: readonly MultimodalPart[];
}

export interface LoadImageOptions {
  readonly attachments?: AttachmentStoreLike;
  readonly signal?: AbortSignal;
  readonly target?: ImageRequestTargetLike;
  readonly onWarn?: (message: string) => void;
}

interface LoadImageAttemptResult {
  readonly image?: ResolvedImageData;
  readonly reason?: string;
}

function describeImageRef(att: NonNullable<ImageBlock['attachment']>): string {
  return att.filename || att.name || att.attachmentId || att.id || att.path || att.filePath || 'image';
}

async function loadImageBlockWithReason(
  block: ImageBlock,
  options: LoadImageOptions = {},
): Promise<LoadImageAttemptResult> {
  if (block.offloaded) {
    return {};
  }
  const att = block.attachment;
  if (!att) {
    return { reason: 'missing attachment metadata' };
  }

  options.signal?.throwIfAborted?.();

  const target = options.target ?? DEFAULT_IMAGE_REQUEST_TARGET;
  const maxBytes = resolveTargetMaxBytes(target);
  const label = describeImageRef(att);
  const warn = (reason: string) => {
    options.onWarn?.(`Image "${label}" skipped: ${reason}`);
  };
  let lastReason: string | undefined;

  // 1. Prefer DSH AttachmentStore.readImageRequest (normalized size/bytes)
  if (options.attachments?.readImageRequest) {
    try {
      const loaded = await options.attachments.readImageRequest(att, target, options.signal);
      if (loaded?.data) {
        if (loaded.data.byteLength > maxBytes) {
          const reason = `exceeded ${maxBytes} byte limit (${loaded.data.byteLength} bytes)`;
          warn(reason);
          // Do not fall through to unresized readImage or local file for the same oversized image.
          return { reason };
        }
        if (loaded.data.byteLength > 0) {
          const mediaType = normalizeImageMediaType(
            loaded.mediaType ?? loaded.ref?.mediaType ?? att.mediaType ?? att.mimeType,
          );
          return {
            image: {
              base64: Buffer.from(loaded.data).toString('base64'),
              mediaType,
            },
          };
        }
        lastReason = 'readImageRequest returned empty data';
      } else {
        lastReason = 'readImageRequest returned no data';
      }
    } catch (err) {
      if (options.signal?.aborted) throw err;
      const msg = err instanceof Error ? err.message : String(err);
      lastReason = `readImageRequest failed: ${msg}`;
      options.onWarn?.(`Image "${label}" readImageRequest failed: ${msg}`);
      // Fall through to readImage or local path fallback when available
    }
  }

  // 2. Secondary DSH AttachmentStore.readImage
  if (options.attachments?.readImage) {
    try {
      const loaded = await options.attachments.readImage(att, options.signal);
      if (loaded?.data) {
        if (loaded.data.byteLength > maxBytes) {
          const reason = `exceeded ${maxBytes} byte limit (${loaded.data.byteLength} bytes)`;
          warn(reason);
          // Do not fall through to local file for the same oversized image.
          return { reason };
        }
        if (loaded.data.byteLength > 0) {
          const mediaType = normalizeImageMediaType(
            loaded.mediaType ?? loaded.ref?.mediaType ?? att.mediaType ?? att.mimeType,
          );
          return {
            image: {
              base64: Buffer.from(loaded.data).toString('base64'),
              mediaType,
            },
          };
        }
        lastReason = 'readImage returned empty data';
      } else {
        lastReason = 'readImage returned no data';
      }
    } catch (err) {
      if (options.signal?.aborted) throw err;
      const msg = err instanceof Error ? err.message : String(err);
      lastReason = `readImage failed: ${msg}`;
      options.onWarn?.(`Image "${label}" readImage failed: ${msg}`);
    }
  }

  // 3. Local file path fallback (primarily for tests or direct local attachments)
  const localPath = att.path || att.filePath;
  if (localPath) {
    try {
      const info = await stat(localPath);
      if (!info.isFile()) {
        const reason = 'local path is not a file';
        warn(reason);
        return { reason };
      }
      if (info.size <= 0) {
        const reason = 'local image file is empty';
        warn(reason);
        return { reason };
      }
      if (info.size > maxBytes) {
        const reason = `exceeded ${maxBytes} byte limit (${info.size} bytes)`;
        warn(reason);
        return { reason };
      }
      const data = await readFile(localPath);
      if (data.byteLength <= 0) {
        const reason = 'local image file is empty';
        warn(reason);
        return { reason };
      }
      if (data.byteLength > maxBytes) {
        const reason = `exceeded ${maxBytes} byte limit (${data.byteLength} bytes)`;
        warn(reason);
        return { reason };
      }
      const mediaType = normalizeImageMediaType(att.mediaType ?? att.mimeType ?? inferMediaTypeFromPath(localPath));
      return {
        image: {
          base64: data.toString('base64'),
          mediaType,
        },
      };
    } catch (err) {
      if (options.signal?.aborted) throw err;
      const msg = err instanceof Error ? err.message : String(err);
      const reason = `local read failed: ${msg}`;
      warn(reason);
      return { reason };
    }
  }

  if (lastReason) {
    warn(lastReason);
    return { reason: lastReason };
  }
  const reason = 'no image source available';
  warn(reason);
  return { reason };
}

export async function loadImageBlock(
  block: ImageBlock,
  options: LoadImageOptions = {},
): Promise<ResolvedImageData | undefined> {
  return (await loadImageBlockWithReason(block, options)).image;
}

export async function resolveImageBlocks(
  blocks: readonly ImageBlock[],
  options: LoadImageOptions = {},
): Promise<ResolvedImageData[]> {
  const resolved: ResolvedImageData[] = [];
  for (const block of blocks) {
    const img = await loadImageBlock(block, options);
    if (img) {
      resolved.push(img);
    }
  }
  return resolved;
}

export interface ResolvedImageSlot {
  readonly image?: ResolvedImageData;
  readonly reason?: string;
}

export async function resolveImageSlots(
  blocks: readonly ImageBlock[],
  options: LoadImageOptions = {},
): Promise<ResolvedImageSlot[]> {
  const resolved: ResolvedImageSlot[] = [];
  for (const block of blocks) {
    resolved.push(await loadImageBlockWithReason(block, options));
  }
  return resolved;
}

export function messagesContainLoadableImage(messages: readonly RequestMessage[]): boolean {
  for (const msg of messages) {
    if (!Array.isArray(msg.content)) continue;
    for (const rawBlock of msg.content) {
      if (!rawBlock || typeof rawBlock !== 'object') continue;
      const block = rawBlock as KnownContentBlock;
      if (block.type === 'image' && !block.offloaded && block.attachment) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Converts a delta message batch into ordered text/image parts preserving text-image-text
 * interleaving. When no loadable image exists, returns identical text output to
 * serializeMessagesDelta() for 100% backward compatibility.
 */
export async function buildMultimodalTurnInput(
  messages: readonly RequestMessage[],
  options: LoadImageOptions & { readonly isContinuation?: boolean } = {},
): Promise<BuiltMultimodalTurnInput> {
  const fallbackText = serializeMessagesDelta(messages, { isContinuation: options.isContinuation });
  if (!messagesContainLoadableImage(messages)) {
    return {
      hasImages: false,
      fallbackText,
      parts: fallbackText ? [{ type: 'text', text: fallbackText }] : [],
    };
  }

  const parts: MultimodalPart[] = [];
  let loadedImageCount = 0;
  let failedImageCount = 0;

  const pushText = (text: string) => {
    if (!text) return;
    const prev = parts[parts.length - 1];
    if (prev && prev.type === 'text') {
      parts[parts.length - 1] = { type: 'text', text: `${prev.text}${text}` };
    } else {
      parts.push({ type: 'text', text });
    }
  };

  // Single user message: preserve exact block ordering without XML wrappers
  if (messages.length === 1 && messages[0].role === 'user') {
    const content = messages[0].content;
    if (typeof content === 'string') {
      if (content.trim()) pushText(content.trim());
    } else if (Array.isArray(content)) {
      let needsSep = false;
      for (const rawBlock of content) {
        if (!rawBlock || typeof rawBlock !== 'object') continue;
        const block = rawBlock as KnownContentBlock;
        if (block.type === 'image') {
          const loaded = await loadImageBlockWithReason(block, options);
          if (loaded.image) {
            parts.push({ type: 'image', image: loaded.image });
            loadedImageCount += 1;
            needsSep = false;
          } else {
            if (loaded.reason) failedImageCount += 1;
            const placeholder = formatImagePlaceholder(block, loaded.reason);
            pushText(needsSep ? `\n${placeholder}` : placeholder);
            needsSep = true;
          }
          continue;
        }
        const rendered = renderNonImageBlock(block);
        if (rendered) {
          pushText(needsSep ? `\n${rendered}` : rendered);
          needsSep = true;
        }
      }
    }

    if (loadedImageCount === 0) {
      if (failedImageCount > 0) {
        const renderedFallback = parts.map((p) => (p.type === 'text' ? p.text : '')).join('');
        return {
          hasImages: false,
          fallbackText: renderedFallback,
          parts: renderedFallback ? [{ type: 'text', text: renderedFallback }] : [],
        };
      }
      return {
        hasImages: false,
        fallbackText,
        parts: fallbackText ? [{ type: 'text', text: fallbackText }] : [],
      };
    }

    return {
      hasImages: true,
      fallbackText,
      parts,
    };
  }

  // Multi-message batch: render message tags while interleaving images in exact order
  for (let i = 0; i < messages.length; i += 1) {
    const msg = messages[i];
    if (i > 0) pushText('\n\n');

    const { openTag, closeTag } = getMessageTags(msg);
    pushText(`${openTag}\n`);

    if (typeof msg.content === 'string') {
      pushText(msg.content.trim());
    } else if (Array.isArray(msg.content)) {
      let needsSep = false;
      for (const rawBlock of msg.content) {
        if (!rawBlock || typeof rawBlock !== 'object') continue;
        const block = rawBlock as KnownContentBlock;
        if (block.type === 'image') {
          const loaded = await loadImageBlockWithReason(block, options);
          if (loaded.image) {
            parts.push({ type: 'image', image: loaded.image });
            loadedImageCount += 1;
            needsSep = false;
          } else {
            if (loaded.reason) failedImageCount += 1;
            const placeholder = formatImagePlaceholder(block, loaded.reason);
            pushText(needsSep ? `\n${placeholder}` : placeholder);
            needsSep = true;
          }
          continue;
        }
        const rendered = renderNonImageBlock(block);
        if (rendered) {
          pushText(needsSep ? `\n${rendered}` : rendered);
          needsSep = true;
        }
      }
    }

    pushText(`\n${closeTag}`);
  }

  if (messages.length > 0) {
    pushText(
      options.isContinuation
        ? '\n\nContinue as the assistant responding to the latest message or tool result above.'
        : '\n\nContinue as the assistant responding to the latest user message or tool result above.',
    );
  }

  if (loadedImageCount === 0) {
    if (failedImageCount > 0) {
      const renderedFallback = parts.map((p) => (p.type === 'text' ? p.text : '')).join('');
      return {
        hasImages: false,
        fallbackText: renderedFallback,
        parts: renderedFallback ? [{ type: 'text', text: renderedFallback }] : [],
      };
    }
    return {
      hasImages: false,
      fallbackText,
      parts: fallbackText ? [{ type: 'text', text: fallbackText }] : [],
    };
  }

  return {
    hasImages: true,
    fallbackText,
    parts,
  };
}

export const TRAILING_HOST_CONTEXT_HEADER = '[Additional host message received after tool execution]';

/**
 * Renders non-tool trailing messages appended by DSH after tool results (e.g. runtime-context
 * updates, cwd changes, or user follow-up messages) into ordered text/image parts so tool-resume
 * can deliver them without dropping context.
 */
export async function buildTrailingHostContextParts(
  messages: readonly RequestMessage[],
  options: LoadImageOptions & { readonly highlightUserUpdates?: boolean } = {},
): Promise<MultimodalPart[]> {
  if (messages.length === 0) {
    return [];
  }

  // DSH also uses the user role for runtime context and agent notifications.
  const fromUser = (msg: RequestMessage) => msg.role === 'user' && msg.source?.kind === 'user';
  const highlight = options.highlightUserUpdates && messages.some(fromUser);
  const header = !highlight ? TRAILING_HOST_CONTEXT_HEADER
    : messages.length === 1 ? '[NEW USER MESSAGE - consider before next action]'
    : '[DSH updates - consider USER input before acting]';
  const parts: MultimodalPart[] = [];
  const pushText = (text: string) => {
    if (!text) return;
    const prev = parts[parts.length - 1];
    if (prev && prev.type === 'text') {
      parts[parts.length - 1] = { type: 'text', text: `${prev.text}${text}` };
    } else {
      parts.push({ type: 'text', text });
    }
  };

  const renderMessageBlocks = async (msg: RequestMessage): Promise<void> => {
    if (typeof msg.content === 'string') {
      const trimmed = msg.content.trim();
      if (trimmed) pushText(trimmed);
      return;
    }
    if (!Array.isArray(msg.content)) return;

    let needsSep = false;
    for (const rawBlock of msg.content) {
      if (!rawBlock || typeof rawBlock !== 'object') continue;
      const block = rawBlock as KnownContentBlock;
      if (block.type === 'image') {
        const loaded = await loadImageBlockWithReason(block, options);
        if (loaded.image) {
          parts.push({ type: 'image', image: loaded.image });
          needsSep = false;
        } else {
          const placeholder = formatImagePlaceholder(block, loaded.reason);
          pushText(needsSep ? `\n${placeholder}` : placeholder);
          needsSep = true;
        }
        continue;
      }
      const rendered = renderNonImageBlock(block);
      if (rendered) {
        pushText(needsSep ? `\n${rendered}` : rendered);
        needsSep = true;
      }
    }
  };

  if (messages.length === 1 && messages[0].role === 'user') {
    await renderMessageBlocks(messages[0]);
  } else {
    for (let i = 0; i < messages.length; i += 1) {
      const msg = messages[i];
      if (i > 0) pushText('\n\n');
      const { openTag, closeTag } = highlight && msg.role === 'user'
        ? fromUser(msg) ? { openTag: '<USER>', closeTag: '</USER>' } : { openTag: '<host>', closeTag: '</host>' }
        : getMessageTags(msg);
      pushText(`${openTag}\n`);
      await renderMessageBlocks(msg);
      pushText(`\n${closeTag}`);
    }
  }

  if (parts.length === 0) {
    return [];
  }

  if (parts[0].type === 'text') {
    parts[0] = {
      type: 'text',
      text: `${header}\n${parts[0].text}`,
    };
  } else {
    parts.unshift({ type: 'text', text: header });
  }

  return parts;
}

function getMessageTags(msg: RequestMessage): { openTag: string; closeTag: string } {
  if (msg.role === 'developer') return { openTag: '<developer>', closeTag: '</developer>' };
  if (msg.role === 'user') return { openTag: '<user>', closeTag: '</user>' };
  if (msg.role === 'assistant') return { openTag: '<assistant>', closeTag: '</assistant>' };
  const callId = getToolMessageCallId(msg);
  const isError = Boolean(msg.isError || msg.source?.isError);
  const escapedId = callId.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
  return {
    openTag: `<tool_result${callId ? ` call_id="${escapedId}"` : ''} is_error="${isError ? 'true' : 'false'}">`,
    closeTag: '</tool_result>',
  };
}

function renderNonImageBlock(block: KnownContentBlock): string {
  switch (block.type) {
    case 'reasoning':
      return '';
    case 'text':
      return typeof block.text === 'string' ? block.text : '';
    case 'tool-call': {
      const idAttr = typeof block.id === 'string' && block.id ? ` id="${block.id.replace(/"/g, '&quot;')}"` : '';
      const nameAttr = typeof block.name === 'string' && block.name ? ` name="${block.name.replace(/"/g, '&quot;')}"` : '';
      const args = typeof block.arguments === 'string' ? block.arguments : JSON.stringify(block.arguments ?? {});
      return `<tool_call${idAttr}${nameAttr}>${args}</tool_call>`;
    }
    case 'tool-addition':
      return block.toolName ? `[Tool enabled: ${block.toolName}]` : '';
    case 'tool-removal':
      return block.toolName ? `[Tool disabled: ${block.toolName}]` : '';
    case 'file': {
      const att = block.attachment;
      const name = att?.filename || att?.name || 'file';
      const path = att?.path || att?.filePath;
      const bytes = att?.bytes ?? att?.size;
      const meta = [bytes !== undefined ? `${bytes} bytes` : undefined, path ? `path=${path}` : undefined]
        .filter(Boolean)
        .join(', ');
      return `[File attachment: ${name}${meta ? ` (${meta})` : ''}]`;
    }
    default: {
      const rec = block as unknown as Record<string, unknown>;
      return typeof rec.text === 'string' ? rec.text : '';
    }
  }
}

export function formatImagePlaceholder(block: ImageBlock, reason?: string): string {
  const att = block.attachment;
  const name = att?.filename || att?.name || 'image';
  const path = att?.path || att?.filePath;
  const media = att?.mediaType || att?.mimeType;
  const meta = [
    media,
    path ? `path=${path}` : undefined,
    block.offloaded ? 'offloaded' : undefined,
    !block.offloaded && reason ? reason : undefined,
  ]
    .filter(Boolean)
    .join(', ');
  return `[Image attachment: ${name}${meta ? ` (${meta})` : ''}]`;
}

function normalizeImageMediaType(raw: string | undefined): string {
  const trimmed = raw?.trim().toLowerCase();
  if (trimmed && trimmed.startsWith('image/')) {
    return trimmed === 'image/jpg' ? 'image/jpeg' : trimmed;
  }
  return 'image/png';
}

function inferMediaTypeFromPath(filePath: string): string {
  const ext = extname(filePath).toLowerCase();
  if (ext === '.jpg' || ext === '.jpeg') return 'image/jpeg';
  if (ext === '.webp') return 'image/webp';
  if (ext === '.gif') return 'image/gif';
  return 'image/png';
}
