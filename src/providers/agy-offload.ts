import { createHash, randomUUID } from 'node:crypto';
import { mkdir, readdir, rename, rm, stat, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import type { McpToolCallResultPayload, McpToolResultContent } from '../bridge/mcp-tool-bridge.js';
import type { RequestMessage, ToolSchema } from './dsh-llm-types.js';
import {
  buildMultimodalTurnInput,
  type BuiltMultimodalTurnInput,
  type LoadImageOptions,
  type MultimodalPart,
} from './image-loader.js';
import { serializeMessagesDelta } from './prompt-serializer.js';
import {
  toMcpToolResultPayload,
  type ParsedToolResultMessage,
  type ResolvedImageInput,
} from './tool-result-format.js';

// AGY transcripts have shown truncation after 192,000 UTF-8 bytes. This is a
// conservative per-input hard guard, independent of the model's token window.
export const AGY_TEXT_LIMIT_BYTES = 192_000;

// Trigger /tmp file offloading earlier when a DSH file-read tool is available,
// leaving generous headroom for wrapper markup and metadata so AGY never nears
// the 192KB truncation cliff.
export const AGY_OFFLOAD_TRIGGER_BYTES = 160_000;

export const DEFAULT_OFFLOAD_TTL_MS = 6 * 60 * 60 * 1_000;
export const DEFAULT_OFFLOAD_MAX_FILES = 200;
export const DEFAULT_OFFLOAD_MAX_TOTAL_BYTES = 256 * 1024 * 1024;
const DEFAULT_PRUNE_INTERVAL_MS = 60_000;

const DEFAULT_HEAD_PREVIEW_BYTES = 4_000;
const DEFAULT_TAIL_PREVIEW_BYTES = 4_000;
const SYSTEM_HEAD_PREVIEW_BYTES = 16_000;
const SYSTEM_TAIL_PREVIEW_BYTES = 16_000;

const OFFLOAD_FILE_PREFIX = 'agy-offload-';
const OFFLOAD_FILE_SUFFIX = '.txt';

export type AgyOffloadPromptBlock =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly data: string; readonly mimeType: string };

export type OffloadKind = 'history' | 'input' | 'tool' | 'trailing' | 'system';

export interface FileReadToolInfo {
  readonly name: string;
  readonly pathArgName?: string;
  readonly supportsPaging: boolean;
}

export interface OffloadFileRecord {
  readonly path: string;
  readonly kind: OffloadKind;
  readonly bytes: number;
  readonly lines: number;
  readonly sha256: string;
}

export interface OffloadStorageOptions {
  readonly baseDir?: string;
  readonly ttlMs?: number;
  readonly maxFiles?: number;
  readonly maxTotalBytes?: number;
  readonly now?: () => number;
  readonly triggerBytes?: number;
}

const lastPruneAtByDir = new Map<string, number>();

export function measureAgyTextBytes(
  blocks: readonly (AgyOffloadPromptBlock | McpToolResultContent)[],
): number {
  let bytes = 0;
  let textBlocks = 0;
  for (const block of blocks) {
    if (block.type !== 'text') continue;
    if (textBlocks++ > 0) bytes += 1; // Reserve a newline between text blocks.
    bytes += Buffer.byteLength(block.text, 'utf8');
  }
  return bytes;
}

export function agyInputError(
  blocks: readonly (AgyOffloadPromptBlock | McpToolResultContent)[],
): string | undefined {
  const bytes = measureAgyTextBytes(blocks);
  if (bytes <= AGY_TEXT_LIMIT_BYTES) return;
  return `AGY 本次输入的文本共 ${bytes} 字节，超过 ${AGY_TEXT_LIMIT_BYTES} 字节的安全上限。为避免末尾指令被截断，已停止发送。请缩短输入或工具输出、手动压缩历史，或切换到其他提供方后重试。`;
}

export function findFileReadTool(tools: readonly ToolSchema[] | undefined): FileReadToolInfo | undefined {
  if (!tools || tools.length === 0) return undefined;
  const preferred =
    tools.find((t) => t.name === 'read')
    ?? tools.find((t) => t.name === 'read_file');
  if (!preferred) return undefined;

  const props =
    preferred.parameters
    && typeof preferred.parameters === 'object'
    && !Array.isArray(preferred.parameters)
    && preferred.parameters.properties
    && typeof preferred.parameters.properties === 'object'
    && !Array.isArray(preferred.parameters.properties)
      ? (preferred.parameters.properties as Record<string, unknown>)
      : undefined;

  let pathArgName: string | undefined;
  if (props) {
    for (const candidate of ['file_path', 'path', 'Path', 'filepath', 'filePath']) {
      if (candidate in props) {
        pathArgName = candidate;
        break;
      }
    }
  }

  const supportsPaging = Boolean(
    props
    && (
      'offset' in props
      || 'limit' in props
      || 'start_line' in props
      || 'StartLine' in props
      || 'line_offset' in props
    ),
  );

  return {
    name: preferred.name,
    ...(pathArgName ? { pathArgName } : {}),
    supportsPaging,
  };
}

export function resolveOffloadDir(overrideDir?: string): string {
  const explicit = overrideDir?.trim() || process.env.DSH_NEXUS_AGY_OFFLOAD_DIR?.trim();
  if (explicit) return resolve(explicit);
  return join(tmpdir(), 'dsh-nexus-agy-offload');
}

export function countLines(text: string): number {
  if (!text) return 0;
  let count = 1;
  for (let i = 0; i < text.length; i += 1) {
    if (text.charCodeAt(i) === 10) count += 1;
  }
  return count;
}

/**
 * Slice up to `maxBytes` UTF-8 bytes from the start of `text` without splitting
 * multi-byte UTF-8 sequences (including CJK and astral emoji). Prefers ending on
 * a newline when one sits near the boundary.
 */
export function sliceUtf8Head(text: string, maxBytes: number): string {
  if (!text || maxBytes <= 0) return '';
  const buf = Buffer.from(text, 'utf8');
  if (buf.byteLength <= maxBytes) return text;

  let end = maxBytes;
  // Move back past any trailing incomplete UTF-8 lead/continuation sequence.
  // If buf[end] is a continuation byte (10xxxxxx), step back to the lead byte.
  while (end > 0 && (buf[end] & 0xc0) === 0x80) {
    end -= 1;
  }
  if (end <= 0) return '';

  // Prefer breaking on a newline if it keeps at least 70% of the budget.
  const minLineBreak = Math.floor(end * 0.7);
  for (let i = end - 1; i >= minLineBreak; i -= 1) {
    if (buf[i] === 0x0a) {
      end = i;
      break;
    }
  }
  return buf.subarray(0, end).toString('utf8');
}

/**
 * Slice up to `maxBytes` UTF-8 bytes from the end of `text` without splitting
 * multi-byte UTF-8 sequences. Prefers starting right after a newline when one
 * sits near the boundary.
 */
export function sliceUtf8Tail(text: string, maxBytes: number): string {
  if (!text || maxBytes <= 0) return '';
  const buf = Buffer.from(text, 'utf8');
  if (buf.byteLength <= maxBytes) return text;

  let start = buf.byteLength - maxBytes;
  // Advance past any UTF-8 continuation bytes so `start` lands on a character boundary.
  while (start < buf.byteLength && (buf[start] & 0xc0) === 0x80) {
    start += 1;
  }
  if (start >= buf.byteLength) return '';

  // Prefer starting on a fresh line if it keeps at least 70% of the budget.
  const maxLineSkip = start + Math.floor((buf.byteLength - start) * 0.3);
  for (let i = start; i < maxLineSkip; i += 1) {
    if (buf[i] === 0x0a) {
      start = i + 1;
      break;
    }
  }
  return buf.subarray(start).toString('utf8');
}

export async function writeOffloadText(
  text: string,
  kind: OffloadKind,
  options: OffloadStorageOptions = {},
): Promise<OffloadFileRecord> {
  const dir = resolveOffloadDir(options.baseDir);
  await mkdir(dir, { recursive: true, mode: 0o700 });

  const buf = Buffer.from(text, 'utf8');
  const sha256 = createHash('sha256').update(buf).digest('hex');
  const fileName = `${OFFLOAD_FILE_PREFIX}${kind}-${sha256.slice(0, 16)}${OFFLOAD_FILE_SUFFIX}`;
  const filePath = join(dir, fileName);
  const nowMs = (options.now ?? Date.now)();

  let existed = false;
  try {
    const info = await stat(filePath);
    if (info.isFile() && info.size === buf.byteLength) {
      existed = true;
      const ts = new Date(nowMs);
      await utimes(filePath, ts, ts).catch(() => {});
    }
  } catch {
    // File does not exist yet.
  }

  if (!existed) {
    const tmpPath = join(dir, `.tmp-${process.pid}-${randomUUID()}`);
    try {
      await writeFile(tmpPath, buf, { mode: 0o600 });
      await rename(tmpPath, filePath);
      if (options.now) {
        const ts = new Date(nowMs);
        await utimes(filePath, ts, ts).catch(() => {});
      }
    } catch (err) {
      await rm(tmpPath, { force: true }).catch(() => {});
      throw err;
    }
  }

  // Opportunistic throttled background cleanup; never delete the file just written.
  const lastPrune = lastPruneAtByDir.get(dir) ?? 0;
  if (nowMs - lastPrune >= DEFAULT_PRUNE_INTERVAL_MS) {
    lastPruneAtByDir.set(dir, nowMs);
    void pruneOffloadDir({
      ...options,
      baseDir: dir,
      protectPaths: [filePath],
    }).catch(() => {});
  }

  return {
    path: filePath,
    kind,
    bytes: buf.byteLength,
    lines: countLines(text),
    sha256,
  };
}

export async function pruneOffloadDir(
  options: OffloadStorageOptions & { readonly protectPaths?: readonly string[] } = {},
): Promise<{ removedFiles: number; remainingFiles: number }> {
  const dir = resolveOffloadDir(options.baseDir);
  const ttlMs = Math.max(1_000, options.ttlMs ?? DEFAULT_OFFLOAD_TTL_MS);
  const maxFiles = Math.max(1, options.maxFiles ?? DEFAULT_OFFLOAD_MAX_FILES);
  const maxTotalBytes = Math.max(1_024, options.maxTotalBytes ?? DEFAULT_OFFLOAD_MAX_TOTAL_BYTES);
  const nowMs = (options.now ?? Date.now)();
  const cutoff = nowMs - ttlMs;
  const protectedSet = new Set((options.protectPaths ?? []).map((p) => resolve(p)));

  let names: string[];
  try {
    names = await readdir(dir);
  } catch {
    return { removedFiles: 0, remainingFiles: 0 };
  }

  const entries: Array<{ path: string; size: number; mtimeMs: number; protected: boolean }> = [];
  for (const name of names) {
    if (!name.startsWith(OFFLOAD_FILE_PREFIX) || !name.endsWith(OFFLOAD_FILE_SUFFIX)) {
      continue;
    }
    const fullPath = resolve(join(dir, name));
    try {
      const info = await stat(fullPath);
      if (!info.isFile()) continue;
      entries.push({
        path: fullPath,
        size: info.size,
        mtimeMs: info.mtimeMs,
        protected: protectedSet.has(fullPath),
      });
    } catch {
      // Ignore vanished files.
    }
  }

  let removedFiles = 0;
  const survivors: typeof entries = [];
  for (const entry of entries) {
    if (!entry.protected && entry.mtimeMs <= cutoff) {
      await rm(entry.path, { force: true }).catch(() => {});
      removedFiles += 1;
    } else {
      survivors.push(entry);
    }
  }

  // Enforce file count and total byte caps by evicting oldest unprotected files first.
  survivors.sort((a, b) => a.mtimeMs - b.mtimeMs);
  let totalBytes = survivors.reduce((sum, item) => sum + item.size, 0);
  let remaining = survivors.length;

  for (const entry of survivors) {
    if (remaining <= maxFiles && totalBytes <= maxTotalBytes) break;
    if (entry.protected) continue;
    await rm(entry.path, { force: true }).catch(() => {});
    removedFiles += 1;
    remaining -= 1;
    totalBytes -= entry.size;
  }

  return { removedFiles, remainingFiles: remaining };
}

export function formatOffloadStub(params: {
  readonly record: OffloadFileRecord;
  readonly fullText: string;
  readonly readTool: FileReadToolInfo;
  readonly title: string;
  readonly extraMeta?: readonly string[];
  readonly headBytes?: number;
  readonly tailBytes?: number;
  readonly imperativeReadHint?: string;
}): string {
  const { record, fullText, readTool, title } = params;
  const headBudget = params.headBytes ?? DEFAULT_HEAD_PREVIEW_BYTES;
  const tailBudget = params.tailBytes ?? DEFAULT_TAIL_PREVIEW_BYTES;
  const head = sliceUtf8Head(fullText, headBudget);
  const tail = sliceUtf8Tail(fullText, tailBudget);
  const headBytesActual = Buffer.byteLength(head, 'utf8');
  const tailBytesActual = Buffer.byteLength(tail, 'utf8');
  const omittedBytes = Math.max(0, record.bytes - headBytesActual - tailBytesActual);

  const argHint = readTool.pathArgName ? ` with ${readTool.pathArgName}="${record.path}"` : ` on "${record.path}"`;
  const pagingHint = readTool.supportsPaging
    ? ' in bounded chunks (use offset/limit, e.g. 200-400 lines per call; do not read the entire file in one call)'
    : ' in bounded chunks as needed';
  const readInstruction =
    params.imperativeReadHint
    ?? `Use the DSH \`${readTool.name}\` tool${argHint}${pagingHint} to inspect the full content on demand.`;

  const metaLines = [
    `[${title}]`,
    `File: ${record.path}`,
    `Size: ${record.bytes} UTF-8 bytes (${record.lines} lines)`,
    ...(params.extraMeta ?? []),
    `Note: Content exceeded Antigravity's safe single-message size and was offloaded to a private local temp file to avoid ~192KB truncation.`,
    `Action: ${readInstruction}`,
  ];

  if (omittedBytes === 0) {
    return `${metaLines.join('\n')}\n\n--- Preview ---\n${head}`;
  }

  return [
    metaLines.join('\n'),
    '',
    `--- Head Preview (first ${headBytesActual} bytes) ---`,
    head,
    '',
    `... [${omittedBytes} bytes omitted; read full content from ${record.path}] ...`,
    '',
    `--- Tail Preview (last ${tailBytesActual} bytes) ---`,
    tail,
  ].join('\n');
}

function buildPromptBlocksWithSystem(
  built: BuiltMultimodalTurnInput,
  systemPrompt?: string,
): AgyOffloadPromptBlock[] {
  if (!built.hasImages) {
    const text = systemPrompt
      ? `[System Instructions]\n${systemPrompt}\n\n[Conversation]\n${built.fallbackText}`
      : built.fallbackText;
    return [{ type: 'text', text }];
  }

  const blocks: AgyOffloadPromptBlock[] = [];
  if (systemPrompt) {
    blocks.push({
      type: 'text',
      text: `[System Instructions]\n${systemPrompt}\n\n[Conversation]`,
    });
  }
  for (const part of built.parts) {
    if (part.type === 'text') {
      blocks.push({ type: 'text', text: part.text });
    } else {
      blocks.push({
        type: 'image',
        data: part.image.base64,
        mimeType: part.image.mediaType,
      });
    }
  }
  return blocks;
}

export interface OffloadPromptResult {
  readonly blocks: AgyOffloadPromptBlock[];
  readonly offloadedFiles: readonly OffloadFileRecord[];
  readonly error?: string;
}

/**
 * Offloads oversized prompt text to private /tmp files when a DSH file-read tool
 * is available. Preserves images, system instructions (unless systemPrompt itself
 * exceeds budget), latest user turn on multi-message cold replay, and catalog notices.
 *
 * When `readTool` is undefined or total bytes are within `triggerBytes`, returns
 * the original blocks untouched.
 */
export async function offloadAgyPromptIfNeeded(params: {
  readonly blocks: readonly AgyOffloadPromptBlock[];
  readonly mode: 'cold' | 'continue';
  readonly deltaMessages: readonly RequestMessage[];
  readonly systemPrompt?: string;
  readonly catalogNotice?: string;
  readonly readTool?: FileReadToolInfo;
  readonly imageLoadOptions?: LoadImageOptions;
  readonly storage?: OffloadStorageOptions;
}): Promise<OffloadPromptResult> {
  const triggerBytes = params.storage?.triggerBytes ?? AGY_OFFLOAD_TRIGGER_BYTES;
  const initialBlocks: AgyOffloadPromptBlock[] = [...params.blocks];
  if (!params.readTool || measureAgyTextBytes(initialBlocks) <= triggerBytes) {
    return { blocks: initialBlocks, offloadedFiles: [] };
  }

  const readTool = params.readTool;
  const offloadedFiles: OffloadFileRecord[] = [];

  try {
    let workingSystem = params.mode === 'cold' ? (params.systemPrompt || undefined) : undefined;
    const noticeBlock: AgyOffloadPromptBlock | undefined = params.catalogNotice
      ? { type: 'text', text: params.catalogNotice }
      : undefined;

    // 1. Multi-message batch (typically cold history replay or multi-message rebuild):
    //    offload prior history first so the latest message stays inline whenever possible.
    let candidateBlocks: AgyOffloadPromptBlock[] | undefined;
    if (params.deltaMessages.length > 1) {
      const priorMessages = params.deltaMessages.slice(0, -1);
      const latestMessage = params.deltaMessages[params.deltaMessages.length - 1];
      const priorTranscript = serializeMessagesDelta(priorMessages, {
        isContinuation: params.mode === 'continue',
      });

      if (Buffer.byteLength(priorTranscript, 'utf8') > 4_096) {
        const historyRecord = await writeOffloadText(priorTranscript, 'history', params.storage);
        offloadedFiles.push(historyRecord);

        const historyStub = formatOffloadStub({
          record: historyRecord,
          fullText: priorTranscript,
          readTool,
          title: 'DSH Offloaded Conversation History',
          extraMeta: [`Messages: ${priorMessages.length} prior conversation message(s)`],
        });

        const latestBuilt = await buildMultimodalTurnInput([latestMessage], {
          ...params.imageLoadOptions,
          isContinuation: params.mode === 'continue',
        });

        const blocks: AgyOffloadPromptBlock[] = [];
        if (workingSystem) {
          blocks.push({ type: 'text', text: `[System Instructions]\n${workingSystem}\n\n[Conversation]` });
        }
        blocks.push({ type: 'text', text: historyStub });
        if (latestBuilt.hasImages) {
          blocks.push({ type: 'text', text: '[Latest Message]' });
          for (const part of latestBuilt.parts) {
            if (part.type === 'text') {
              blocks.push({ type: 'text', text: part.text });
            } else {
              blocks.push({
                type: 'image',
                data: part.image.base64,
                mimeType: part.image.mediaType,
              });
            }
          }
        } else if (latestBuilt.fallbackText) {
          const latestHeading = latestMessage.role === 'user' ? '[Latest User Message]' : '[Latest Message]';
          blocks.push({ type: 'text', text: `${latestHeading}\n${latestBuilt.fallbackText}` });
        }
        if (noticeBlock) blocks.push(noticeBlock);
        candidateBlocks = blocks;

        if (measureAgyTextBytes(candidateBlocks) <= triggerBytes) {
          return { blocks: candidateBlocks, offloadedFiles };
        }
      }
    }

    // 2. Re-check system prompt if systemPrompt itself dominates the budget.
    const baseBlocks = candidateBlocks ?? initialBlocks;
    if (workingSystem && Buffer.byteLength(workingSystem, 'utf8') > Math.floor(triggerBytes * 0.6)) {
      const sysRecord = await writeOffloadText(workingSystem, 'system', params.storage);
      offloadedFiles.push(sysRecord);
      const sysStub = formatOffloadStub({
        record: sysRecord,
        fullText: workingSystem,
        readTool,
        title: 'DSH Offloaded System Instructions',
        headBytes: SYSTEM_HEAD_PREVIEW_BYTES,
        tailBytes: SYSTEM_TAIL_PREVIEW_BYTES,
        imperativeReadHint: `Before acting on complex requirements, read the full instructions from "${sysRecord.path}" using the DSH \`${readTool.name}\` tool in bounded chunks.`,
      });
      workingSystem = sysStub;

      // Replace the system instruction text in the first text block if present.
      const prefix = `[System Instructions]\n${params.systemPrompt}\n\n[Conversation]`;
      const replaced = baseBlocks.map((block, idx) => {
        if (idx === 0 && block.type === 'text' && block.text.startsWith(prefix)) {
          return {
            type: 'text' as const,
            text: `[System Instructions]\n${sysStub}\n\n[Conversation]${block.text.slice(prefix.length)}`,
          };
        }
        return block;
      });
      if (measureAgyTextBytes(replaced) <= triggerBytes) {
        return { blocks: replaced, offloadedFiles };
      }
      candidateBlocks = replaced;
    }

    // 3. Offload individual oversized non-notice text blocks (preserving images and order).
    const blocksToTrim = [...(candidateBlocks ?? initialBlocks)];
    const noticeIndex =
      noticeBlock
      && blocksToTrim.length > 0
      && blocksToTrim[blocksToTrim.length - 1].type === 'text'
      && (blocksToTrim[blocksToTrim.length - 1] as { type: 'text'; text: string }).text === noticeBlock.text
        ? blocksToTrim.length - 1
        : -1;

    // If single text block has `[System Instructions]...\n\n[Conversation]\n<body>`, split
    // off the conversation body so system instructions stay intact inline.
    if (
      workingSystem
      && blocksToTrim.length >= 1
      && blocksToTrim[0].type === 'text'
    ) {
      const marker = `\n\n[Conversation]\n`;
      const headerPrefix = `[System Instructions]\n${workingSystem}${marker}`;
      if (blocksToTrim[0].text.startsWith(headerPrefix)) {
        const body = blocksToTrim[0].text.slice(headerPrefix.length);
        blocksToTrim.splice(
          0,
          1,
          { type: 'text', text: `[System Instructions]\n${workingSystem}\n\n[Conversation]` },
          { type: 'text', text: body },
        );
      }
    }

    const updatedNoticeIndex =
      noticeBlock
      && blocksToTrim.length > 0
      && blocksToTrim[blocksToTrim.length - 1].type === 'text'
      && (blocksToTrim[blocksToTrim.length - 1] as { type: 'text'; text: string }).text === noticeBlock.text
        ? blocksToTrim.length - 1
        : noticeIndex;

    const systemHeaderIdx =
      workingSystem
      && blocksToTrim.length > 0
      && blocksToTrim[0].type === 'text'
      && blocksToTrim[0].text.startsWith('[System Instructions]\n')
        ? 0
        : -1;

    // Sort candidate text block indices by byte length descending so we offload the largest blocks first.
    const rankedIndices = blocksToTrim
      .map((block, idx) => ({
        idx,
        bytes: block.type === 'text' ? Buffer.byteLength(block.text, 'utf8') : 0,
      }))
      .filter(
        ({ idx, bytes }) =>
          idx !== updatedNoticeIndex
          && idx !== systemHeaderIdx
          && bytes > 4_096,
      )
      .sort((a, b) => b.bytes - a.bytes);

    for (const candidate of rankedIndices) {
      if (measureAgyTextBytes(blocksToTrim) <= triggerBytes) break;
      const block = blocksToTrim[candidate.idx];
      if (block.type !== 'text') continue;

      const record = await writeOffloadText(block.text, 'input', params.storage);
      offloadedFiles.push(record);
      const stub = formatOffloadStub({
        record,
        fullText: block.text,
        readTool,
        title: 'DSH Offloaded Long Input',
      });
      blocksToTrim[candidate.idx] = { type: 'text', text: stub };
    }

    return { blocks: blocksToTrim, offloadedFiles };
  } catch (err) {
    if (params.imageLoadOptions?.signal?.aborted) throw err;
    // Storage failure: degrade atomically to the original blocks with empty offloadedFiles
    // so callers never report files that were not actually substituted into the prompt.
    const message = err instanceof Error ? err.message : String(err);
    return { blocks: initialBlocks, offloadedFiles: [], error: message };
  }
}

export interface OffloadToolResultOutcome {
  readonly payload: McpToolCallResultPayload;
  readonly offloadedFiles: readonly OffloadFileRecord[];
  readonly error?: string;
}

/**
 * Builds an MCP tool result payload, automatically offloading oversized tool output
 * (and, if needed, oversized trailing host/user context) to private /tmp files when
 * a DSH file-read tool is available.
 *
 * Crucially, trailing user updates, catalog notices, and image blocks are kept inline
 * when only the tool output is oversized.
 */
export async function buildOffloadedMcpToolResult(params: {
  readonly parsed: ParsedToolResultMessage;
  readonly images: readonly ResolvedImageInput[];
  readonly trailingParts?: readonly MultimodalPart[];
  readonly catalogNotice?: string;
  readonly readTool?: FileReadToolInfo;
  readonly storage?: OffloadStorageOptions;
}): Promise<OffloadToolResultOutcome> {
  const triggerBytes = params.storage?.triggerBytes ?? AGY_OFFLOAD_TRIGGER_BYTES;
  const trailingParts = params.trailingParts ?? [];
  const allTrailing: MultimodalPart[] = [
    ...trailingParts,
    ...(params.catalogNotice ? [{ type: 'text' as const, text: params.catalogNotice }] : []),
  ];

  const initialPayload = toMcpToolResultPayload(params.parsed, params.images, allTrailing);
  if (!params.readTool || measureAgyTextBytes(initialPayload.content) <= triggerBytes) {
    return { payload: initialPayload, offloadedFiles: [] };
  }

  const readTool = params.readTool;
  const offloadedFiles: OffloadFileRecord[] = [];

  try {
    let workingParsed = params.parsed;
    let workingTrailing: MultimodalPart[] = [...trailingParts];

    // 1. Offload the tool output text first while keeping images, trailing updates, and catalogNotice inline.
    const toolText = workingParsed.text;
    if (Buffer.byteLength(toolText, 'utf8') > 4_096) {
      const record = await writeOffloadText(toolText, 'tool', params.storage);
      offloadedFiles.push(record);
      const stub = formatOffloadStub({
        record,
        fullText: toolText,
        readTool,
        title: 'DSH Offloaded Tool Output',
        extraMeta: [
          ...(workingParsed.callId ? [`Tool Call ID: ${workingParsed.callId}`] : []),
          `Is Error: ${workingParsed.isError ? 'true' : 'false'}`,
        ],
      });

      // Preserve any image parts from the original tool output alongside the single offloaded stub.
      const replacedParts: ParsedToolResultMessage['parts'] = [
        { type: 'text', text: stub },
        ...workingParsed.parts.filter((part) => part.type === 'image'),
      ];
      workingParsed = {
        ...workingParsed,
        text: stub,
        parts: replacedParts,
      };
    }

    let nextPayload = toMcpToolResultPayload(workingParsed, params.images, [
      ...workingTrailing,
      ...(params.catalogNotice ? [{ type: 'text' as const, text: params.catalogNotice }] : []),
    ]);

    if (measureAgyTextBytes(nextPayload.content) <= triggerBytes) {
      return { payload: nextPayload, offloadedFiles };
    }

    // 2. If trailing user/host context is itself still oversized, offload oversized trailing text parts.
    const nextTrailing: MultimodalPart[] = [];
    for (const part of workingTrailing) {
      if (part.type === 'text' && Buffer.byteLength(part.text, 'utf8') > 4_096) {
        const record = await writeOffloadText(part.text, 'trailing', params.storage);
        offloadedFiles.push(record);
        const firstNewline = part.text.indexOf('\n');
        const maybeHeader =
          firstNewline > 0 && part.text.startsWith('[') && firstNewline <= 160
            ? part.text.slice(0, firstNewline)
            : undefined;
        const stub = formatOffloadStub({
          record,
          fullText: part.text,
          readTool,
          title: 'DSH Offloaded Follow-up Message',
          ...(maybeHeader ? { extraMeta: [`Header: ${maybeHeader}`] } : {}),
        });
        nextTrailing.push({
          type: 'text',
          text: maybeHeader ? `${maybeHeader}\n${stub}` : stub,
        });
      } else {
        nextTrailing.push(part);
      }
    }
    workingTrailing = nextTrailing;

    nextPayload = toMcpToolResultPayload(workingParsed, params.images, [
      ...workingTrailing,
      ...(params.catalogNotice ? [{ type: 'text' as const, text: params.catalogNotice }] : []),
    ]);

    return { payload: nextPayload, offloadedFiles };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { payload: initialPayload, offloadedFiles: [], error: message };
  }
}

const OFFLOAD_KIND_LABELS: Record<OffloadKind, string> = {
  history: '历史上下文',
  input: '长输入文本',
  tool: '工具返回',
  trailing: '附带消息',
  system: '系统指令',
};

function formatCompactBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${bytes} B`;
}

/**
 * Format a compact, user-visible notice when oversized AGY payloads are
 * externalized to `/tmp` files so DSH Web UI users can tell offloading occurred.
 */
export function formatAgyOffloadNotice(files: readonly OffloadFileRecord[]): string | undefined {
  if (files.length === 0) return undefined;
  const items = files.map(
    (file) => `${OFFLOAD_KIND_LABELS[file.kind] ?? file.kind} (${formatCompactBytes(file.bytes)}, ${file.path})`,
  );
  return `[DSH-Nexus] 已将超长内容转存临时文件交给 AGY 读取：${items.join('；')}`;
}

export { buildPromptBlocksWithSystem };
