import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { toResolvedModelInfo } from '../src/providers/cli-llm-adapter.js';
import type { AttachmentStoreLike, ImageBlock, RequestMessage } from '../src/providers/dsh-llm-types.js';
import {
  buildMultimodalTurnInput,
  loadImageBlock,
  resolveImageBlocks,
  resolveImageSlots,
} from '../src/providers/image-loader.js';
import {
  parseToolResultMessage,
  toCodexDynamicToolResponse,
  toMcpToolResultPayload,
} from '../src/providers/tool-result-format.js';

const TINY_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
);

test('loadImageBlock prefers AttachmentStore.readImageRequest, skips offloaded, and falls back to local file', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-img-test-'));
  const localFile = join(dir, 'sample.png');
  await writeFile(localFile, TINY_PNG);

  try {
    let seenTarget: unknown;
    const store: AttachmentStoreLike = {
      async readImageRequest(ref, target) {
        seenTarget = target;
        assert.equal(ref.attachmentId, 'att_123');
        return {
          data: new Uint8Array([1, 2, 3, 4]),
          mediaType: 'image/webp',
        };
      },
    };

    const fromStore = await loadImageBlock(
      { type: 'image', attachment: { attachmentId: 'att_123', mediaType: 'image/png' } },
      { attachments: store },
    );
    assert.deepEqual(fromStore, {
      base64: Buffer.from([1, 2, 3, 4]).toString('base64'),
      mediaType: 'image/webp',
    });
    assert.ok(seenTarget && typeof seenTarget === 'object');

    // Offloaded image must NOT be loaded
    const offloaded = await loadImageBlock(
      { type: 'image', offloaded: true, attachment: { attachmentId: 'att_123', path: localFile } },
      { attachments: store },
    );
    assert.equal(offloaded, undefined);

    // Local file fallback when no AttachmentStore is provided
    const fromLocal = await loadImageBlock({
      type: 'image',
      attachment: { path: localFile },
    });
    assert.deepEqual(fromLocal, {
      base64: TINY_PNG.toString('base64'),
      mediaType: 'image/png',
    });

    const batch = await resolveImageBlocks(
      [
        { type: 'image', attachment: { path: localFile } },
        { type: 'image', offloaded: true, attachment: { path: localFile } },
      ],
    );
    assert.equal(batch.length, 1);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('buildMultimodalTurnInput preserves exact text-image-text interleaving and pure-text compatibility', async () => {
  const store: AttachmentStoreLike = {
    async readImageRequest(ref) {
      if (ref.attachmentId === 'img_a') {
        return { data: new Uint8Array([10, 20]), mediaType: 'image/png' };
      }
      throw new Error('missing');
    },
  };

  // Pure text path stays identical
  const plain = await buildMultimodalTurnInput([{ role: 'user', content: 'Hello plain world' }]);
  assert.equal(plain.hasImages, false);
  assert.equal(plain.fallbackText, 'Hello plain world');
  assert.deepEqual(plain.parts, [{ type: 'text', text: 'Hello plain world' }]);

  // Interleaved text -> image -> text
  const interleavedMsg: RequestMessage = {
    role: 'user',
    content: [
      { type: 'text', text: 'Before image' },
      { type: 'image', attachment: { attachmentId: 'img_a', mediaType: 'image/png' } } as ImageBlock,
      { type: 'text', text: 'After image' },
    ],
  };
  const built = await buildMultimodalTurnInput([interleavedMsg], { attachments: store });
  assert.equal(built.hasImages, true);
  assert.deepEqual(built.parts, [
    { type: 'text', text: 'Before image' },
    { type: 'image', image: { base64: Buffer.from([10, 20]).toString('base64'), mediaType: 'image/png' } },
    { type: 'text', text: 'After image' },
  ]);
});

test('toResolvedModelInfo reflects probed image modality and default contextWindow', () => {
  const agyInfo = toResolvedModelInfo(
    'agy-cli',
    'gemini-4-neon',
    { id: 'gemini-4-neon', name: 'Gemini 4 Neon' },
    { supportsImageInput: true, defaultContextWindow: 1_048_576 },
  );
  assert.deepEqual(agyInfo.inputModalities, ['text', 'image']);
  assert.equal(agyInfo.context?.contextWindow, 1_048_576);

  const textOnly = toResolvedModelInfo(
    'codex-cli',
    'text-only-model',
    { id: 'text-only-model', name: 'Text Only', inputModalities: ['text'] },
    { supportsImageInput: true },
  );
  assert.deepEqual(textOnly.inputModalities, ['text']);
});

test('loadImageBlock short-circuits oversized readImageRequest without redundant fallbacks and reports reason', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-img-oversized-'));
  const localFile = join(dir, 'huge.png');
  const oversized = Buffer.alloc(1024, 1);
  await writeFile(localFile, oversized);

  try {
    let readImageRequestCalls = 0;
    let readImageCalls = 0;
    const warnings: string[] = [];
    const store: AttachmentStoreLike = {
      async readImageRequest() {
        readImageRequestCalls += 1;
        return { data: oversized, mediaType: 'image/png' };
      },
      async readImage() {
        readImageCalls += 1;
        return { data: oversized, mediaType: 'image/png' };
      },
    };

    const built = await buildMultimodalTurnInput(
      [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Check:' },
            {
              type: 'image',
              attachment: { attachmentId: 'att_huge', path: localFile, filename: 'huge.png', mediaType: 'image/png' },
            } as ImageBlock,
          ],
        },
      ],
      {
        attachments: store,
        target: { width: 1024, height: 1024, maxBytes: 256 },
        onWarn: (msg) => warnings.push(msg),
      },
    );

    assert.equal(readImageRequestCalls, 1);
    assert.equal(readImageCalls, 0, 'oversized readImageRequest must not fall through to readImage');
    assert.equal(built.hasImages, false);
    assert.match(built.fallbackText, /exceeded 256 byte limit \(1024 bytes\)/);
    assert.ok(warnings.some((w) => w.includes('exceeded 256 byte limit')));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('resolveImageSlots preserves failure reasons into Codex and MCP tool result placeholders and emits onWarn', async () => {
  const warnings: string[] = [];
  const store: AttachmentStoreLike = {
    async readImageRequest(ref) {
      if (ref.attachmentId === 'img_ok') {
        return { data: new Uint8Array([1, 2, 3]), mediaType: 'image/png' };
      }
      if (ref.attachmentId === 'img_big') {
        return { data: new Uint8Array(512), mediaType: 'image/png' };
      }
      throw new Error('storage offline');
    },
  };

  const parsed = parseToolResultMessage({
    role: 'tool',
    source: { callId: 'call_slots' },
    isError: false,
    content: [
      { type: 'text', text: 'Start' },
      { type: 'image', attachment: { attachmentId: 'img_ok', filename: 'ok.png', mediaType: 'image/png' } },
      { type: 'image', attachment: { attachmentId: 'img_big', filename: 'big.png', mediaType: 'image/png' } },
      { type: 'image', attachment: { attachmentId: 'img_err', filename: 'err.png', mediaType: 'image/png' } },
      { type: 'text', text: 'End' },
    ],
  });

  const slots = await resolveImageSlots(parsed.images, {
    attachments: store,
    target: { width: 1024, height: 1024, maxBytes: 128 },
    onWarn: (msg) => warnings.push(msg),
  });

  assert.ok(slots[0]?.image);
  assert.equal(slots[1]?.image, undefined);
  assert.match(slots[1]?.reason ?? '', /exceeded 128 byte limit \(512 bytes\)/);
  assert.equal(slots[2]?.image, undefined);
  assert.match(slots[2]?.reason ?? '', /storage offline/);

  const codexResp = toCodexDynamicToolResponse(parsed, slots);
  const codexText = codexResp.contentItems
    .filter((i): i is Extract<typeof i, { type: 'inputText' }> => i.type === 'inputText')
    .map((i) => i.text)
    .join('\n');
  assert.match(codexText, /\[Image attachment: big\.png \(image\/png, exceeded 128 byte limit \(512 bytes\)\)\]/);
  assert.match(codexText, /\[Image attachment: err\.png \(image\/png, readImageRequest failed: storage offline\)\]/);

  const mcpResp = toMcpToolResultPayload(parsed, slots);
  const mcpText = mcpResp.content
    .filter((c): c is Extract<typeof c, { type: 'text' }> => c.type === 'text')
    .map((c) => c.text)
    .join('\n');
  assert.match(mcpText, /\[Image attachment: big\.png \(image\/png, exceeded 128 byte limit \(512 bytes\)\)\]/);
  assert.match(mcpText, /\[Image attachment: err\.png \(image\/png, readImageRequest failed: storage offline\)\]/);

  assert.ok(warnings.some((w) => w.includes('big.png') && w.includes('exceeded 128 byte limit')));
  assert.ok(warnings.some((w) => w.includes('err.png') && w.includes('storage offline')));
});
