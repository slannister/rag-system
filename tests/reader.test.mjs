import test from 'node:test';
import assert from 'node:assert/strict';
import { findPassages, splitDocument } from '../web/app/reader.ts';

test('identify a paragraph in a local file and preserve its reference', () => {
  const data = splitDocument('meeting.md', '第一段\r\n\r\n場地預約時間為七天前。\n會議地點在高雄');
  assert.deepEqual(findPassages('預約時間', data), [
    {text:'場地預約時間為七天前。', source:'meeting.md', id:'§2'},
  ]);
  assert.deepEqual(findPassages('餐費', data), []);
  assert.equal(findPassages('GALLERY', splitDocument('a.txt','Gallery info')).length, 1);
});
test('reject binary, empty and excessive input', () => {
  for (const value of ['\0', '  ', 'a\n'.repeat(1501)]) {
    assert.throws(() => splitDocument('my.txt', value));
  }
  assert.equal(splitDocument('my.txt', '字'.repeat(361)).length, 2);
});
