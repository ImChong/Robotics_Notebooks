const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const read = name => readFileSync(resolve(__dirname, '../docs', name), 'utf8');
const source = read('main.js');
const start = source.indexOf('  function renderHomeHubList(');
const end = source.indexOf('  // ── 首页知识节点活跃度热力图', start);
assert.ok(start >= 0 && end > start);

function page(url) {
  const { window } = new JSDOM(read(url.split('?')[0]), {
    url: 'https://example.org/' + url, runScripts: 'outside-only',
  });
  Object.assign(window, {
    escapeHtml: text => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;'),
    wikiTypeLabel: () => '节点', renderHealthBar: () => '',
    renderUpdatesItemRepoStar: () => '', renderUpdatesItemCommunityCat: () => '',
    isRoadmapPageId: id => id.startsWith('roadmap-'),
    roadmapHref: id => 'roadmap.html?id=' + id,
    detailHref: id => 'detail.html?id=' + id,
  });
  window.eval(source.slice(start, end));
  return window;
}

const all = [
  { detail_id: 'a', label: 'A', degree: 24, community_label: '控制 社区' },
  { detail_id: 'b', label: 'B', degree: 22 },
  { detail_id: 'roadmap-c', label: 'C', degree: 10, type: 'roadmap_page' },
];
const institution = { id: 'example', label: '示例（Example）', size: 2, degree: 34, members: [0, 2] };
const author = { id: "rené d'angelo", label: "René D'Angelo", size: 2, degree: 46, members: [0, 1] };
const rankings = {
  all, paper: [all[1]], communities: [{ id: 'control', label: '控制 社区', size: 1 }],
  institutions: [institution], authors: [author],
};

test('both homepage tabs link separately to members and the complete rankings', () => {
  const w = page('index.html');
  w.renderHomeHubs({
    top_hubs: all, top_paper_hubs: rankings.paper,
    top_community_hubs: [{ ...rankings.communities[0], hubs: [all[0]] }],
    top_institution_hubs: [institution], top_author_hubs: [author],
  });
  const d = w.document;
  for (const [tab, group] of [['Institution', institution], ['Author', author]]) {
    const key = tab.toLowerCase();
    d.getElementById('homeHubTab' + tab).click();
    const panel = d.querySelector('.home-hub-panel:not([hidden])');
    assert.equal(panel.id, 'homeHubPanel' + tab);
    assert.equal(panel.querySelector('a').textContent, group.label);
    assert.equal(new URL(panel.querySelector('a').href).searchParams.get(key), group.id);
    assert.equal(panel.querySelector('.hub-node-count').textContent, '2 个节点');
    assert.equal(panel.querySelector('.home-hub-row-degree').textContent, '互链 ' + group.degree);
    assert.equal(d.getElementById('homeHubMoreLink').search, '?tab=' + key);
  }
  for (const [tab, query] of [['Community', '?community=control'], ['Paper', '?tab=paper'], ['All', '']]) {
    d.getElementById('homeHubTab' + tab).click();
    assert.equal(d.getElementById('homeHubMoreLink').search, query);
  }
  w.close();
});

test('direct links show only ranked member nodes, with links back to the right list', () => {
  for (const [tab, group, href] of [
    ['institution', institution, 'roadmap.html?id=roadmap-c'], ['author', author, 'detail.html?id=b'],
  ]) {
    const w = page('hubs.html?' + tab + '=' + encodeURIComponent(group.id));
    w.renderHubsPage(rankings);
    const d = w.document;
    assert.equal(d.getElementById('hubs-heading').textContent, group.label);
    assert.equal(d.querySelector('#hubsDescription a').search, '?tab=' + tab);
    assert.ok(d.getElementById('hubsMeta').textContent.includes('互链总数 ' + group.degree));
    assert.deepEqual([...d.querySelectorAll('.home-hub-row a')].map(a => a.getAttribute('href')),
      ['detail.html?id=a', href]);
    d.getElementById('hubsTabCommunity').click();
    assert.equal(w.location.search, '?community=control');
    assert.equal(d.querySelector('#hubsPanelCommunity a').textContent, 'A');
    w.close();
  }
});

test('both complete rankings expand and filter without renumbering results', () => {
  for (const tab of ['author', 'institution']) {
    const w = page('hubs.html?tab=' + tab);
    const groups = Array.from({ length: 64 }, (_, i) => ({
      id: 'entry-' + i, label: 'Entry ' + i, members: [0], size: 1, degree: 24,
    }));
    w.renderHubsPage({ ...rankings, [tab + 's']: groups });
    const d = w.document;
    const count = () => d.querySelectorAll('.hub-group-list li').length;
    assert.equal(count(), 30);
    d.querySelector('.hubs-list-more').click();
    assert.equal(count(), 60);
    d.querySelector('.hubs-list-show-all').click();
    assert.equal(count(), 64);
    d.querySelector('.hubs-list-collapse').click();
    assert.equal(count(), 30);
    const search = d.getElementById('hubsSearch');
    search.value = 'entry 63';
    search.dispatchEvent(new w.Event('input'));
    assert.equal(count(), 1);
    assert.equal(d.querySelector('.home-hub-row-rank').textContent, '64');
    w.close();
  }
});

test('old exports keep the existing hubs usable', () => {
  const w = page('hubs.html?tab=author');
  w.renderHubsPage({ all });
  assert.ok(w.document.getElementById('hubsTabAuthor').hidden);
  assert.ok(!w.document.getElementById('hubsPanelAll').hidden);
  assert.equal(w.document.querySelectorAll('.home-hub-row').length, 3);
  w.close();
});

test('both group tabs use the node-count top ten and carry the metric into each link', () => {
  for (const [tab, caption] of [['Institution', '机构'], ['Author', '个人']]) {
    const w = page('index.html');
    const d = w.document;
    const key = tab.toLowerCase();
    const larger = { ...institution, id: 'big', label: 'Larger', size: 3 };
    w.renderHomeHubs({
      ['top_' + key + '_hubs']: [author],
      ['top_' + key + '_hubs_by_nodes']: [larger],
    });
    const button = d.getElementById('homeHubTab' + tab);
    assert.equal(button.textContent, caption);
    button.click();
    const first = () => d.querySelector('#homeHubPanel' + tab + ' a');
    assert.equal(first().textContent, 'Larger');
    assert.equal(first().search, '?' + key + '=big');
    d.querySelector('[data-hub-sort="connections"]').click();
    assert.equal(first().textContent, author.label);
    assert.equal(new URL(first().href).searchParams.get('sort'), 'connections');
    assert.equal(d.getElementById('homeHubMoreLink').search, '?tab=' + key + '&sort=connections');
    d.getElementById('homeHubTabAll').click();
    assert.ok(d.getElementById('homeHubSort').hidden);
    assert.equal(d.getElementById('homeHubMoreLink').search, '');
    w.close();
  }
});

test('metric switches keep searches and global ranks, member pages retain connection order', () => {
  for (const tab of ['institution', 'author']) {
    const larger = { id: 'large', label: 'Larger', size: 3, degree: 30, members: [0, 1, 2] };
    const data = { ...rankings, [tab + 's']: [author, institution, larger] };
    const w = page('hubs.html?tab=' + tab);
    w.renderHubsPage(data);
    const d = w.document;
    const labels = () => [...d.querySelectorAll('.hub-group-list a')].map(a => a.textContent);
    assert.deepEqual(labels(), [larger.label, author.label, institution.label]);
    const search = d.getElementById('hubsSearch');
    search.value = 'larger';
    search.dispatchEvent(new w.Event('input'));
    d.querySelector('[data-hub-sort="connections"]').click();
    assert.deepEqual(labels(), [larger.label]);
    assert.equal(d.querySelector('.home-hub-row-rank').textContent, '3');
    assert.equal(w.location.search, '?tab=' + tab + '&sort=connections');
    const href = d.querySelector('.hub-group-list a').getAttribute('href');
    const member = page(href);
    member.renderHubsPage(data);
    assert.ok(member.document.getElementById('hubsSort').hidden);
    assert.equal(member.document.querySelector('#hubsDescription a').search, w.location.search);
    assert.deepEqual([...member.document.querySelectorAll('.home-hub-row a')].map(a => a.textContent),
      ['A', 'B', 'C']);
    member.close();
    d.querySelector('[data-hub-sort="nodes"]').click();
    assert.equal(w.location.search, '?tab=' + tab);
    assert.equal(d.querySelector('.home-hub-row-rank').textContent, '1');
    w.close();
  }
});
