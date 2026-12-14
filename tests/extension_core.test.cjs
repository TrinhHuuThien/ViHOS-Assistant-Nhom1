let test;
const queued = [];
try {
  test = require('node:test');
} catch {
  test = (name, fn) => queued.push([name, fn]);
}
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const {apiBase, textSegments} = require('../extension/core.js');
test('Unicode offsets match Python even after emoji; HTML remains literal text', () => {
  const parts = textSegments('😍 đồ ngu <script>', [{start: 2, end: 8}]);
  assert.equal(parts.find(p => p.hos).text, 'đồ ngu');
  assert.equal(parts.map(p => p.text).join(''), '😍 đồ ngu <script>');
  assert.throws(() => textSegments('abc', [{start: 0, end: 9}]));
});
test('only HTTPS remote and HTTP loopback roots are accepted', () => {
  assert.equal(apiBase('http://127.0.0.1:8000/'), 'http://127.0.0.1:8000');
  assert.equal(apiBase('https://example.org'), 'https://example.org');
  for (const url of ['http://remote.org', 'https://user:pass@example.org', 'https://example.org/api', 'javascript:alert(1)']) assert.throws(() => apiBase(url));
});
test('right click hands exact selected text to a unique result tab', async () => {
  let installed, clicked, saved, opened;
  const chrome = {
    runtime: {onInstalled: {addListener(f) {installed=f;}}, getURL: p => 'chrome-extension://test/' + p},
    contextMenus: {removeAll: f => f(), create: o => assert.deepEqual(Array.from(o.contexts), ['selection']), onClicked: {addListener(f) {clicked=f;}}},
    storage: {session: {set: async o => {saved=o;}}}, tabs: {create: async o => {opened=o;}}
  };
  vm.runInNewContext(fs.readFileSync(require.resolve('../extension/service-worker.js'), 'utf8'), {chrome, crypto: {randomUUID: () => 'selection-1'}});
  installed();
  await clicked({menuItemId:'vihos', selectionText:'Mày có mang tiền không cho tao vay với'});
  assert.equal(saved['selection-1'], 'Mày có mang tiền không cho tao vay với');
  assert.equal(opened.url, 'chrome-extension://test/panel.html?id=selection-1');
});

if (queued.length) {
  (async () => {
    for (const [name, fn] of queued) {
      await fn();
      console.log(`ok - ${name}`);
    }
    console.log(`# passed ${queued.length}/${queued.length}`);
  })().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
