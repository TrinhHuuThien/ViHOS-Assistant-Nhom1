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
const {
  apiBase,
  textSegments,
  normalizeCommentText,
  clampThreshold,
  classifyHosSeverity
} = require('../extension/core.js');
test('Unicode offsets match Python even after emoji; HTML remains literal text', () => {
  const parts = textSegments('😍 đồ ngu <script>', [{start: 2, end: 8}]);
  assert.equal(parts.find(p => p.hos).text, 'đồ ngu');
  assert.equal(parts.map(p => p.text).join(''), '😍 đồ ngu <script>');
  assert.throws(() => textSegments('abc', [{start: 0, end: 9}]));
});
test('normalizeCommentText trims and clips by Unicode code points', () => {
  assert.equal(normalizeCommentText('   \n\t  '), '');
  assert.equal(normalizeCommentText('  😍abcd  ', 3), '😍ab');
});
test('classifyHosSeverity separates clean, warn, and high thresholds', () => {
  assert.equal(clampThreshold(1.5), 0.95);
  assert.equal(clampThreshold(0.1), 0.3);
  assert.equal(classifyHosSeverity({sentence_label: 'CLEAN', max_hos_score: 0.9}), 'clean');
  assert.equal(classifyHosSeverity({sentence_label: 'HOS', max_hos_score: 0.45}), 'warn');
  assert.equal(classifyHosSeverity({sentence_label: 'HOS', max_hos_score: 0.75}), 'high');
  assert.equal(classifyHosSeverity({sentence_label: 'HOS'}), 'high');
});
test('only HTTPS remote and HTTP loopback roots are accepted', () => {
  assert.equal(apiBase('http://127.0.0.1:8000/'), 'http://127.0.0.1:8000');
  assert.equal(apiBase('https://example.org'), 'https://example.org');
  for (const url of ['http://remote.org', 'https://user:pass@example.org', 'https://example.org/api', 'javascript:alert(1)']) assert.throws(() => apiBase(url));
});
test('service worker handles VIHOS_PREDICT_BATCH and selects visobert_context_final when ready', async () => {
  let onMessage;
  const requests = [];
  const chrome = {
    runtime: {
      onMessage: {addListener(f) {onMessage = f;}},
    },
    storage: {
      local: {get: async () => ({api: 'http://127.0.0.1:8000'})},
    },
  };
  const fetchMock = async (url, init) => {
    requests.push({url, body: init?.body ? JSON.parse(init.body) : null});
    if (url.endsWith('/api/health')) {
      return {ok: true, json: async () => ({available_models: ['crf_bio', 'visobert_context_final']})};
    }
    return {ok: true, json: async () => ({model: 'visobert_context_final', results: [{sentence_label: 'HOS', max_hos_score: 0.9, spans: []}]})};
  };
  vm.runInNewContext(
    fs.readFileSync(require.resolve('../extension/service-worker.js'), 'utf8'),
    {chrome, fetch: fetchMock, AbortController, setTimeout, clearTimeout}
  );
  const response = await new Promise((resolve) => {
    const keepOpen = onMessage({type: 'VIHOS_PREDICT_BATCH', texts: ['test'], model: 'auto'}, {}, resolve);
    assert.equal(keepOpen, true);
  });
  assert.equal(response.ok, true);
  assert.equal(response.data.model, 'visobert_context_final');
  assert.equal(requests[1].body.model, 'visobert_context_final');
});
test('service worker falls back to crf_bio when visobert_context_final is unavailable', async () => {
  let onMessage;
  const requests = [];
  const chrome = {
    runtime: {
      onMessage: {addListener(f) {onMessage = f;}},
    },
    storage: {
      local: {get: async () => ({api: 'http://127.0.0.1:8000'})},
    },
  };
  const fetchMock = async (url, init) => {
    requests.push({url, body: init?.body ? JSON.parse(init.body) : null});
    if (url.endsWith('/api/health')) {
      return {ok: true, json: async () => ({available_models: ['crf_bio']})};
    }
    return {ok: true, json: async () => ({model: 'crf_bio', results: [{sentence_label: 'CLEAN', spans: []}]})};
  };
  vm.runInNewContext(
    fs.readFileSync(require.resolve('../extension/service-worker.js'), 'utf8'),
    {chrome, fetch: fetchMock, AbortController, setTimeout, clearTimeout}
  );
  const response = await new Promise((resolve) => {
    onMessage({type: 'VIHOS_PREDICT_BATCH', texts: ['xin chào'], model: 'auto'}, {}, resolve);
  });
  assert.equal(response.ok, true);
  assert.equal(response.data.model, 'crf_bio');
  assert.equal(requests[1].body.model, 'crf_bio');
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
