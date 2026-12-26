const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const root = resolve(__dirname, '..');
const read = path => readFileSync(resolve(root, path), 'utf8');
const data = JSON.parse(read('docs/lab-roadmaps.json'));
const sorted = [...data.labs].sort((a, b) => a.founded_year - b.founded_year);

test('homepage sorts shuffled labs within each region before choosing up to five visible entries per region', () => {
  const dom = new JSDOM(read('docs/index.html'), { runScripts: 'outside-only' });
  const w = dom.window;
  const links = w.document.getElementById('homeLabLinks');
  const keyOf = link => new URL(link.getAttribute('href'), 'https://example.test/').searchParams.get('id');
  const labLinks = [...links.children];
  const regions = new Map(labLinks.map(link => [keyOf(link), link.dataset.group]));
  const expectedGroups = ['domestic', 'overseas'].map(region =>
    sorted.filter(lab => regions.get(lab.key) === region).map(lab => lab.key),
  );
  labLinks.reverse().forEach((link, index) => {
    link.hidden = index >= 4;
    link.toggleAttribute('data-lab-extra', index >= 4);
    links.appendChild(link);
  });
  const source = read('docs/main.js');
  const start = source.indexOf('  // ── 首页路线预览');
  const end = source.indexOf('  // ── 首页入口卡指针光斑', start);
  assert.ok(start >= 0 && end > start, 'home preview slice markers missing');
  w.eval(read('docs/org-route-order.js'));
  w.eval(source.slice(start, end));
  const groupedKeys = () => [...links.querySelectorAll('.directory-items')].map(list =>
    [...list.querySelectorAll('a')].map(keyOf),
  );
  const visibleKeys = () => [...links.querySelectorAll('a:not([hidden])')].map(keyOf);
  const expectedPreview = expectedGroups.flatMap(group => group.slice(0, 5));
  assert.deepEqual(groupedKeys(), expectedGroups);
  assert.deepEqual(visibleKeys(), expectedPreview);
  const toggle = w.document.getElementById('homeLabToggle');
  assert.equal(toggle.hidden, expectedPreview.length === sorted.length);
  if (!toggle.hidden) {
    toggle.click();
    assert.deepEqual(visibleKeys(), expectedGroups.flat());
    toggle.click();
    assert.deepEqual(visibleKeys(), expectedPreview);
  }
  assert.deepEqual(groupedKeys(), expectedGroups);
  dom.window.close();
});

async function renderPage(kind, data, query = '') {
  const dom = new JSDOM(`<div id="${kind}"></div>`, {
    url: 'https://example.test/' + query, runScripts: 'outside-only',
  });
  dom.window.fetch = async () => ({ ok: true, json: async () => data });
  dom.window.eval(read('docs/org-route-order.js'));
  dom.window.eval(read('docs/company-roadmap.js'));
  await new Promise(setImmediate);
  return dom;
}

test('lab switcher, default selection and pager use founding order with shuffled data', async () => {
  const shuffled = { ...data, labs: [...data.labs].reverse() };
  const dom = await renderPage('labRoadmapPage', shuffled);
  const d = dom.window.document;
  assert.equal(d.getElementById('coName').textContent, sorted[0].name);
  assert.deepEqual([...d.querySelectorAll('.co-tab')].map(link => link.getAttribute('href')), sorted.map(lab => 'lab.html?id=' + lab.key));
  const pager = d.querySelectorAll('.co-pager a');
  assert.equal(pager[0].getAttribute('href'), 'lab.html?id=' + sorted.at(-1).key);
  assert.equal(pager[2].getAttribute('href'), 'lab.html?id=' + sorted[1].key);
  assert.deepEqual(shuffled.labs.map(lab => lab.key), [...data.labs].reverse().map(lab => lab.key));
  dom.window.close();
});

test('company pages also sort by founding year', async () => {
  const companies = [{ key: 'later', name: 'Later', founded_year: 2024 }, { key: 'earlier', name: 'Earlier', founded_year: 2010 }];
  const dom = await renderPage('companyRoadmapPage', { companies });
  assert.equal(dom.window.document.getElementById('coName').textContent, 'Earlier');
  dom.window.close();
});
