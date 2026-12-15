import assert from 'node:assert/strict';
import test from 'node:test';
import { AgyPrefixIndex, canCheckpoint } from '../src/providers/agy-prefix.js';

test('prefix index only matches strict ancestors, bounds snapshots and expires them', () => {
  let now = 0;
  const index = new AgyPrefixIndex(() => now);
  for (let i = 0; i < 8; i++) index.save('scope', String(i), ['a', String(i)]);
  assert.equal(index.canSave('scope'), false);
  assert.equal(index.match('scope', ['a', '1']), undefined);
  assert.equal(index.match('other', ['a', '1', 'x']), undefined);
  assert.equal(index.match('scope', ['a', '1', 'x'])?.nativeId, '1');
  now += 86400000;
  assert.equal(index.match('scope', ['a', '1', 'x']), undefined);
  assert.equal(index.canSave('scope'), true);
});

test('attachments and unsettled tools never form a checkpoint', () => {
  const answer = { role: 'assistant', content: 'done' } as const;
  assert.equal(canCheckpoint([{role: 'user', content: [{type: 'image'}]}, answer]), false);
  assert.equal(canCheckpoint([{role: 'tool', content: 'pending'}]), false);
  assert.equal(canCheckpoint([{role: 'user', content: 'request'}, answer]), true);
});
