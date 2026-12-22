const assert = require('node:assert/strict');
const { readFileSync, readdirSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');
const { RNDepthFilters: filters } = require('../docs/depth-filters.js');

const root = resolve(__dirname, '..');
const read = file => readFileSync(resolve(root, file), 'utf8');
const source = read('docs/main.js');
const files = readdirSync(resolve(root, 'roadmap')).filter(file => /^depth-.*\.md$/.test(file));
const keys = filters.DEPTH_ORDER.filter(key => key !== 'motion-control');
const ids = keys.map(key => 'roadmap-depth-' + key);

function section(first, next) {
  const start = source.indexOf(first);
  const end = source.indexOf(next, start);
  assert.ok(start >= 0 && end > start, first);
  return source.slice(start, end);
}

function home(t) {
  const { window: w } = new JSDOM(read('docs/index.html'), {
    url: 'https://example.test/', runScripts: 'outside-only',
  });
  t.after(() => w.close());
  w.matchMedia = query => ({ matches: query.includes('reduced-motion') });
  w.eval(section('  var heroStatsCountUpEnabled', '  function detailHref('));
  return w;
}

test('homepage counts the actual routes, then falls back to graph metadata or the deployed number', t => {
  const w = home(t);
  const links = w.document.getElementById('homeRouteLinks');
  const count = w.document.getElementById('heroDepthRouteCount');
  const check = expected => {
    w.initHeroStatCountUp();
    w.renderHomeStats(null);
    assert.equal(count.textContent, String(expected));
  };
  assert.equal(files.length, 38);
  assert.deepEqual([...links.querySelectorAll('a')].map(a => new URL(a.href).searchParams.get('id')), ids);
  count.dataset.fallback = '99';
  check(files.length);
  w.RNDepthFilters = filters;
  links.firstElementChild.remove();
  check(files.length - 1);
  links.remove();
  check(files.length);
  delete w.RNDepthFilters;
  check(99);
});

test('all roadmap headings are searchable in both languages without changing the short button labels', t => {
  const w = home(t);
  const d = w.document;
  const input = d.getElementById('homeRouteSearch');
  const links = [...d.querySelectorAll('#homeRouteLinks a')];
  const labels = links.map(a => [a.firstChild.data, a.querySelector('.route-en').textContent.slice(1, -1)]);
  w.eval(read('docs/home-i18n.js'));
  w.eval(read('docs/org-route-order.js'));
  w.eval(section('  // ── 首页路线预览', '  // ── 首页入口卡指针光斑'));
  function search(key, query) {
    input.value = query;
    input.dispatchEvent(new w.Event('input'));
    assert.equal(links[keys.indexOf(key)].hidden, false, query);
  }
  for (const lang of [0, 1]) {
    if (lang) d.getElementById('homeLanguageToggle').click();
    keys.forEach((key, i) => {
      const title = read(filters.depthHubPath(key)).split('\n')[0].slice(2);
      const [, zh, en] = /^(.+)（(.+)）$/.exec(title);
      for (const query of [zh, en, title]) search(key, query);
      assert.equal(links[i].textContent, labels[i][lang]);
    });
  }
  search('vla', 'Vision-Language-Action');
  search('wam', 'World Action Models');
  search('rl-locomotion', 'reinforcement learning');
});

test('the main map lists all graph hubs despite truncated related items, without expanding depth pages', t => {
  const { window: w } = new JSDOM(read('docs/roadmap.html'), { runScripts: 'outside-only' });
  t.after(() => w.close());
  w.RNDepthFilters = filters;
  w.eval(section('  function orderedDepthKeys(', '  function homeDepthRouteCount('));
  w.eval(section('  function collectDepthBranchRoadmaps(', '  var ROADMAP_LTREE_MAX_KIDS'));
  const pages = {};
  for (const key of keys) {
    const id = 'roadmap/depth-' + key + '.md';
    assert.equal(filters.depthHubPath(key), id);
    assert.ok(filters.depthsForNode({ id }).includes(key), key);
    pages['roadmap-depth-' + key] = { type: 'roadmap_page', path: id };
  }
  assert.deepEqual(Object.values(pages).map(page => page.path).sort(), files.map(file => 'roadmap/' + file).sort());
  const page = {
    stages: [{ id: 'L1' }, { id: 'L2' }],
    related_items: [ids[1], ids[1], 'roadmap-motion-control', 'roadmap-depth-unknown', 'wiki-sample'],
  };
  w.formatRoadmapStageBadge = w.slugifyHeading = text => text;
  let columns;
  w.renderRoadmapLearningTree = result => { columns = result; };
  function branches(id = 'roadmap-motion-control') {
    w.renderRoadmapKnowledgeMap(page, id, pages);
    return [...(columns.find(col => col.href === '#depth-optional-index')?.items || [])];
  }
  assert.deepEqual(branches(), ids);
  assert.deepEqual(branches(ids[0]), []);
  delete pages[ids[0]];
  pages[ids[2]].type = 'wiki_page';
  assert.deepEqual(branches(), ids.filter((_, i) => i !== 0 && i !== 2));
  delete w.RNDepthFilters;
  assert.deepEqual(branches(), [ids[1]]);
});
