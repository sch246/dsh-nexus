import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { AgyPrefixIndex, canCheckpoint } from '../src/providers/agy-prefix.js';
import { computePrefixFingerprints } from '../src/providers/prompt-serializer.js';

const VALID_SHA256_ID = `sha256:${'a'.repeat(64)}`;
const VALID_SHA256_ID_2 = `sha256:${'b'.repeat(64)}`;

test('prefix index matches strict ancestors, preserves near-dense/far-sparse pyramid, reclaims evicted IDs, and expires entries', () => {
  let now = 1_000;
  const reclaimed: string[] = [];
  const index = new AgyPrefixIndex({
    now: () => now,
    maxPerBucket: 6,
    recentDenseCount: 3,
    maxEntries: 12,
    ttlMs: 86_400_000,
    onReclaim: (ids) => reclaimed.push(...ids),
  });

  // Save 10 sequential boundaries: counts 2, 4, 6, ..., 20
  const history: string[] = [];
  for (let turn = 1; turn <= 10; turn += 1) {
    history.push(`u${turn}`, `a${turn}`);
    now += 100;
    index.save('scope', `snap_${turn}`, [...history], { originSessionKey: 'agy-cli::s1' });
  }

  // Capped at maxPerBucket = 6, with 4 evicted and reclaimed
  assert.equal(index.size(), 6);
  assert.equal(reclaimed.length, 4);

  // Earliest anchor (turn 1) and latest 3 dense turns (8, 9, 10) must be preserved
  const all = index.matchAll('scope', [...history, 'u11']);
  const keptIds = new Set(all.map((entry) => entry.nativeId));
  assert.equal(keptIds.has('snap_1'), true, 'earliest anchor should survive sparse thinning');
  assert.equal(keptIds.has('snap_8'), true, 'recent dense turn 8 should survive');
  assert.equal(keptIds.has('snap_9'), true, 'recent dense turn 9 should survive');
  assert.equal(keptIds.has('snap_10'), true, 'recent dense turn 10 should survive');

  // Strict ancestor only (equal length must not match; other scope must not match)
  assert.equal(index.match('scope', history.slice(0, 2)), undefined);
  assert.equal(index.match('other', [...history, 'u11']), undefined);
  assert.equal(index.match('scope', [...history, 'u11'])?.nativeId, 'snap_10');

  // Expire after TTL and reclaim remaining entries
  now += 86_400_001;
  assert.equal(index.match('scope', [...history, 'u11']), undefined);
  assert.equal(index.size(), 0);
  assert.equal(reclaimed.length, 10);
});

test('prefix index persists atomically across instances', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'nexus-prefix-store-'));
  const filePath = join(dir, 'dsh-nexus-agy-prefixes.json');
  try {
    let now = 5_000;
    const store1 = new AgyPrefixIndex({ filePath, now: () => now });
    await store1.ensureLoaded();
    store1.save('scope-a', 'native-1', ['f1', 'f2'], { originSessionKey: 'agy-cli::s1' });
    now += 50;
    store1.save('scope-a', 'native-2', ['f1', 'f2', 'f3', 'f4'], { originSessionKey: 'agy-cli::s1' });
    await store1.flush();

    const store2 = new AgyPrefixIndex({ filePath, now: () => now + 100 });
    await store2.ensureLoaded();
    assert.equal(store2.size(), 2);
    assert.equal(store2.match('scope-a', ['f1', 'f2', 'f3', 'f4', 'f5'])?.nativeId, 'native-2');
    assert.equal(store2.match('scope-a', ['f1', 'f2', 'x'])?.nativeId, 'native-1');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('canCheckpoint allows content-addressed attachments and rejects unverified attachments or pending tools', () => {
  const answer = { role: 'assistant', content: 'done' } as const;
  // Unverified bare image / local path without sha256 attachmentId -> rejected
  assert.equal(canCheckpoint([{ role: 'user', content: [{ type: 'image' }] }, answer]), false);
  assert.equal(
    canCheckpoint([{ role: 'user', content: [{ type: 'image', attachment: { path: '/tmp/a.png' } }] }, answer]),
    false,
  );
  assert.equal(
    canCheckpoint([{ role: 'user', content: [{ type: 'file', attachment: { path: '/tmp/a.txt', bytes: 10 } }] }, answer]),
    false,
  );
  // Content-addressed sha256 image, offloaded image, content-addressed file, and tool-addition -> allowed
  assert.equal(
    canCheckpoint([
      {
        role: 'user',
        content: [
          { type: 'text', text: 'check these' },
          { type: 'image', attachment: { attachmentId: VALID_SHA256_ID, mediaType: 'image/png', bytes: 123 } },
          { type: 'image', offloaded: true, attachment: { name: 'old.png' } },
          { type: 'file', attachment: { attachmentId: VALID_SHA256_ID_2, name: 'spec.md', bytes: 456 } },
          { type: 'tool-addition', toolName: 'search' },
        ],
      },
      answer,
    ]),
    true,
  );
  // Pending tool calls or non-assistant tail -> rejected
  assert.equal(canCheckpoint([{ role: 'tool', content: 'pending' }]), false);
  assert.equal(
    canCheckpoint([
      { role: 'user', content: 'run tool' },
      { role: 'assistant', content: [{ type: 'text', text: 'ok' }, { type: 'tool-call', id: 'c1', name: 't', arguments: '{}' }] },
    ]),
    false,
  );
  assert.equal(canCheckpoint([{ role: 'user', content: 'request' }, answer]), true);
});

test('computePrefixFingerprints ignores host msg.id, normalizes tool-call args and string/text blocks, and distinguishes file attachmentId', () => {
  const fpA = computePrefixFingerprints([
    { id: 'ctx_n_1_usr', role: 'user', content: 'hello' },
    {
      id: 'ctx_n_2_ast',
      role: 'assistant',
      content: [{ type: 'tool-call', id: 'call_1', name: 'read', arguments: '{"b":2,"a":1}' }],
    },
  ]);
  const fpB = computePrefixFingerprints([
    { id: 'ctx_n_999_usr', role: 'user', content: [{ type: 'text', text: 'hello' }] },
    {
      id: 'ctx_n_888_ast',
      role: 'assistant',
      content: [{ type: 'tool-call', id: 'call_1', name: 'read', arguments: '{"a": 1, "b": 2}' }],
    },
  ]);
  assert.deepEqual(fpA, fpB);

  const fpFile1 = computePrefixFingerprints([
    { role: 'user', content: [{ type: 'file', attachment: { attachmentId: VALID_SHA256_ID, name: 'a.txt', bytes: 10 } }] },
  ]);
  const fpFile2 = computePrefixFingerprints([
    { role: 'user', content: [{ type: 'file', attachment: { attachmentId: VALID_SHA256_ID_2, name: 'a.txt', bytes: 10 } }] },
  ]);
  assert.notDeepEqual(fpFile1, fpFile2);
});
