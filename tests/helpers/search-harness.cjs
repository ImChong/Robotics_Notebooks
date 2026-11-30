// Execute the production search block with controlled network, timers and DOM adapters.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const vm = require('node:vm');
const flush = () => new Promise(setImmediate);
const response = (data) => ({ ok: true, status: 200, json: async () => data });
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
};
function element() {
  return {
    value: '', innerHTML: '', handlers: {},
    addEventListener(name, fn) { this.handlers[name] = fn; },
    replaceChildren() { this.innerHTML = ''; },
    querySelectorAll() { return []; }, focus() {}, scrollIntoView() {},
  };
}
// fetchIndex 默认同时服务轻量索引（search-index-lite.json）与全文索引（search-index.json）；
// 需要区分两层时传 options.fetchFull
function searchHarness(fetchIndex, fetchCommunity = async () => response({ nodes: [] }), options = {}) {
  const timers = new Map();
  const idleCallbacks = [];
  let timerId = 0;
  function setMockTimeout(fn, delay) {
    const id = ++timerId;
    timers.set(id, { fn, delay });
    return id;
  }
  function clearMockTimeout(id) {
    timers.delete(id);
  }
  const MockAbortSignal = {
    timeout(ms) {
      const ac = new AbortController();
      const tid = setMockTimeout(() => {
        timers.delete(tid);
        const err = new Error('The operation timed out.');
        err.name = 'TimeoutError';
        ac.abort(err);
      }, ms);
      ac.signal._mockTimeoutId = tid;
      return ac.signal;
    },
  };
  const context = vm.createContext({
    AbortController, AbortSignal: MockAbortSignal, URLSearchParams, Map, console,
    searchInput: element(), searchResults: element(), communityFilter: element(),
    document: { addEventListener() {}, getElementById() { return null; } },
    window: {
      location: { hash: options.hash || '', search: options.search || '' },
      requestIdleCallback(fn) { idleCallbacks.push(fn); },
      // 社区下拉经 main.js 的共享 link-graph 加载器取数（与首页 mini-graph 同一份）
      RNLinkGraph: { ensure: () => fetchCommunity().then((r) => r.json()) },
    },
    setTimeout: setMockTimeout,
    clearTimeout: clearMockTimeout,
    fetch(url, fetchOptions) {
      const tid = fetchOptions && fetchOptions.signal && fetchOptions.signal._mockTimeoutId;
      const p = url === 'search-index-lite.json'
        ? fetchIndex(fetchOptions)
        : url === 'search-index.json'
          ? (options.fetchFull || fetchIndex)(fetchOptions)
          : fetchCommunity(fetchOptions);
      if (!tid) return p;
      return Promise.resolve(p).finally(() => clearMockTimeout(tid));
    },
    escapeHtml: (s) => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;'),
    isRoadmapPageId: () => false, wikiTypeLabel: () => '概念',
    // 结果卡片健康度小条（main.js renderHealthMetaHtml）：无分数输出空串，有分数标出得分
    renderHealthMetaHtml: (meta) => (typeof meta.health_score === 'number'
      ? '<span class="node-health" data-score="' + meta.health_score + '"></span>' : ''),
    renderUpdatesItemRepoStar: (meta) => (meta.has_repo ? '<span class="updates-item-opensource">⭐️</span>' : ''),
    focusSearchFromJump: (input) => input.focus(),
  });
  const source = readFileSync(resolve(__dirname, '../../docs/main.js'), 'utf8');
  const start = source.indexOf('    var _selectedIndex = -1;');
  const end = source.indexOf('\n  }\n\n  function updateRecentVisits', start);
  assert.ok(start >= 0 && end > start, 'search entry block is located');
  vm.runInContext(source.slice(start, end), context);
  context.runIdle = () => {
    for (const fn of idleCallbacks.splice(0)) fn();
  };
  context.expire = (delay) => {
    for (const [id, timer] of [...timers]) {
      if (timer.delay === delay) { timers.delete(id); timer.fn(); }
    }
  };
  return context;
}
const indexData = { docs: [
  { id: 'ppo', title: 'PPO', path: 'wiki/ppo.md', tokens: { ppo: 1 } },
  { id: 'slam', title: 'SLAM', path: 'wiki/slam.md', tokens: { slam: 1 } },
] };
module.exports = { searchHarness, indexData, deferred, flush, response };
