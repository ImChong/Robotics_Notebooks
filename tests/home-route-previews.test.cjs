const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const read = path => readFileSync(resolve(__dirname, '..', path), 'utf8');
const source = read('docs/main.js');
const start = source.indexOf('  // ── 首页路线预览');
const end = source.indexOf('  // ── 首页入口卡指针光斑', start);
assert.ok(start >= 0 && end > start);

function home(extraLabs = 0, width = 1280) {
  const dom = new JSDOM(read('docs/index.html'), {
    url: 'https://example.test/', runScripts: 'outside-only',
  });
  const w = dom.window;
  const listeners = [];
  const previewMedia = {
    matches: width <= 860,
    addEventListener(type, listener) { if (type === 'change') listeners.push(listener); },
  };
  w.matchMedia = query => query === '(max-width: 860px)' ? previewMedia : { matches: false };
  dom.resizePreview = nextWidth => {
    previewMedia.matches = nextWidth <= 860;
    listeners.forEach(listener => listener(previewMedia));
  };
  const labs = w.document.getElementById('homeLabLinks');
  for (let i = 0; i < extraLabs; i++) {
    const link = w.document.createElement('a');
    link.href = 'lab.html?id=future-' + i;
    link.textContent = 'Future lab ' + i;
    link.className = 'btn-secondary';
    link.setAttribute('data-founded-year', String(2030 + i));
    labs.prepend(link);
  }
  w.eval(read('docs/org-route-order.js'));
  w.eval(source.slice(start, end));
  return dom;
}

const visible = links => [...links.children].filter(link => !link.hidden);

test('navigation distinguishes adjacent cards and selects hubs at the end of a tall viewport', () => {
  const dom = home();
  const w = dom.window;
  const d = w.document;
  const navStart = source.indexOf('  const subnavLinks =');
  const navEnd = source.indexOf('  const matchHtmlRegExp', navStart);
  assert.ok(navStart >= 0 && navEnd > navStart);
  const tops = [-780, -180, 82, 82, 590, 910, 1400];
  const links = [...d.querySelectorAll('.main-nav a[href^="#"]')];
  for (const [index, link] of links.entries()) {
    d.querySelector(link.hash).getBoundingClientRect = () => ({ top: tops[index] });
  }
  w.eval(source.slice(navStart, navEnd));
  const expectSection = hash => {
    w.history.replaceState(null, '', hash);
    w.dispatchEvent(new w.Event('hashchange'));
    for (const menu of ['.main-nav', '.mobile-nav-sheet']) {
      assert.equal(d.querySelector(menu + ' a.active').hash, hash);
    }
  };
  expectSection('#home-more-routes');
  expectSection('#home-org-routes');
  tops.splice(0, tops.length, -2000, -1400, -1100, -1100, -600, -160, 198);
  w.innerHeight = 1080;
  w.scrollY = 2000;
  Object.defineProperty(d.documentElement, 'scrollHeight', { value: 3080 });
  expectSection('#home-hub-section');
  dom.window.close();
});

for (const width of [1280, 860, 390, 320]) test(`route and company previews respect ${width}px and restore their order and scroll`, () => {
  const dom = home(0, width);
  const count = width <= 860 ? 4 : 8;
  for (const kind of ['Route', 'Company']) {
    const d = dom.window.document;
    const links = d.getElementById('home' + kind + 'Links');
    const toggle = d.getElementById('home' + kind + 'Toggle');
    const all = [...links.children];
    const preview = visible(links);
    assert.equal(preview.length, count);
    assert.deepEqual(preview, kind === 'Route' ? all.slice(-count) : all.slice(0, count));
    assert.equal(toggle.hidden, false);
    toggle.click();
    assert.equal(visible(links).length, all.length);
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.equal(links.classList.contains('is-expanded'), true);
    links.scrollTop = 200;
    toggle.click();
    assert.deepEqual(visible(links), preview);
    assert.deepEqual([...links.children], all);
    assert.equal(links.scrollTop, 0);
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
  }
  dom.window.close();
});

test('mobile labs preview four and can expand and collapse in English', async () => {
  const dom = home(0, 390);
  const d = dom.window.document;
  const labs = d.getElementById('homeLabLinks');
  const toggle = d.getElementById('homeLabToggle');
  const totalLabs = labs.children.length;
  assert.equal(visible(labs).length, 4);
  assert.equal(toggle.hidden, false);
  dom.window.eval(read('docs/home-i18n.js'));
  d.getElementById('homeOrgTabLab').click();
  d.getElementById('homeLanguageToggle').click();
  assert.equal(toggle.textContent, `Show all ${totalLabs} labs ↓`);
  toggle.click();
  await new Promise(setImmediate);
  assert.equal(visible(labs).length, totalLabs);
  assert.equal(toggle.textContent, 'Collapse labs ↑');
  toggle.click();
  await new Promise(setImmediate);
  assert.equal(visible(labs).length, 4);
  assert.equal(toggle.textContent, `Show all ${totalLabs} labs ↓`);
  dom.window.close();
});

test('crossing the mobile breakpoint updates previews while preserving expanded lists', () => {
  const dom = home();
  const d = dom.window.document;
  const routes = d.getElementById('homeRouteLinks');
  const companies = d.getElementById('homeCompanyLinks');
  const labs = d.getElementById('homeLabLinks');
  const labToggle = d.getElementById('homeLabToggle');
  const routePreview = visible(routes);
  const companyPreview = visible(companies);
  dom.resizePreview(860);
  assert.deepEqual(visible(routes), routePreview.slice(-4));
  assert.deepEqual(visible(companies), companyPreview.slice(0, 4));
  assert.equal(visible(labs).length, 4);
  assert.equal(labToggle.hidden, false);
  for (const kind of ['Route', 'Company', 'Lab']) d.getElementById('home' + kind + 'Toggle').click();
  for (const width of [861, 390]) {
    dom.resizePreview(width);
    for (const links of [routes, companies, labs]) {
      assert.equal(visible(links).length, links.children.length);
    }
    assert.equal(labToggle.hidden, width > 860);
  }
  for (const kind of ['Route', 'Company', 'Lab']) d.getElementById('home' + kind + 'Toggle').click();
  assert.equal(visible(routes).length, 4);
  assert.equal(visible(companies).length, 4);
  assert.equal(visible(labs).length, 4);
  dom.resizePreview(861);
  assert.deepEqual(visible(routes), routePreview);
  assert.deepEqual(visible(companies), companyPreview);
  assert.equal(visible(labs).length, Math.min(labs.children.length, 8));
  assert.equal(labToggle.hidden, labs.children.length <= 8);
  dom.window.close();
});

test('short lab lists are fully visible and tab changes retain the company expansion', () => {
  const dom = home();
  const d = dom.window.document;
  const labs = d.getElementById('homeLabLinks');
  assert.equal(visible(labs).length, labs.children.length);
  assert.equal(d.getElementById('homeLabToggle').hidden, true);
  d.getElementById('homeCompanyToggle').click();
  const companyTab = d.getElementById('homeOrgTabCompany');
  companyTab.focus();
  companyTab.dispatchEvent(new dom.window.KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
  assert.equal(d.getElementById('home-company-routes').hidden, true);
  assert.equal(d.getElementById('home-lab-routes').hidden, false);
  assert.equal(d.getElementById('homeOrgTabLab').getAttribute('aria-selected'), 'true');
  assert.equal(d.activeElement.id, 'homeOrgTabLab');
  d.activeElement.dispatchEvent(new dom.window.KeyboardEvent('keydown', { key: 'Home', bubbles: true }));
  assert.equal(d.activeElement, companyTab);
  assert.equal(d.getElementById('home-lab-routes').hidden, true);
  assert.equal(d.getElementById('homeCompanyToggle').getAttribute('aria-expanded'), 'true');
  assert.equal(visible(d.getElementById('homeCompanyLinks')).length,
    d.getElementById('homeCompanyLinks').children.length);
  dom.window.close();
});

test('labs beyond eight remain expandable and English controls update after toggling', async () => {
  const dom = home(3);
  const w = dom.window;
  const d = w.document;
  const labs = d.getElementById('homeLabLinks');
  const toggle = d.getElementById('homeLabToggle');
  const totalLabs = labs.children.length;
  assert.ok(totalLabs > 8);
  assert.equal(visible(labs).length, 8);
  assert.equal(labs.lastElementChild.textContent, 'Future lab 2');
  assert.equal(toggle.hidden, false);
  w.eval(read('docs/home-i18n.js'));
  d.getElementById('homeOrgTabLab').click();
  d.getElementById('homeLanguageToggle').click();
  assert.equal(toggle.textContent, `Show all ${totalLabs} labs ↓`);
  toggle.click();
  await new Promise(setImmediate);
  assert.equal(visible(labs).length, totalLabs);
  assert.equal(toggle.textContent, 'Collapse labs ↑');
  toggle.click();
  await new Promise(setImmediate);
  assert.equal(visible(labs).length, 8);
  assert.equal(toggle.textContent, `Show all ${totalLabs} labs ↓`);
  d.getElementById('homeLanguageToggle').click();
  assert.equal(toggle.textContent, `展开全部 ${totalLabs} 个实验室 ↓`);
  dom.window.close();
});

for (const width of [1440, 390]) test(`grouped homepage at ${width}px keeps filters, regions and legacy ordering`, () => {
  const dom = home(0, width);
  const w = dom.window;
  const d = w.document;
  const byId = id => d.getElementById(id);
  const routes = byId('homeRouteLinks');
  const companies = byId('homeCompanyLinks');
  const labs = byId('homeLabLinks');
  const sourceOrder = [...routes.children];
  const switchStyle = ui => {
    d.documentElement.dataset.ui = ui;
    w.dispatchEvent(new w.Event('rn:uichange'));
  };
  const filter = (name, value) => {
    const input = byId('home' + name + 'Search');
    input.value = value;
    input.dispatchEvent(new w.Event('input'));
  };
  switchStyle('tech');
  const shown = list => [...list.querySelectorAll('a:not([hidden])')];
  assert.equal(routes.children.length, 5);
  for (const group of routes.children) assert.equal(shown(group).length, width > 860 ? 3 : 2);
  assert.ok(sourceOrder.every(a => a.dataset.note && a.dataset.group && routes.contains(a)));
  byId('homeRouteToggle').click();
  assert.equal(shown(routes).length, sourceOrder.length);
  filter('Route', 'VLA');
  assert.equal(routes.querySelectorAll('.directory-group:not([hidden])').length, 1);
  const [vla] = shown(routes);
  assert.equal(vla.getAttribute('href'), 'roadmap.html?id=roadmap-depth-vla');
  vla.focus();
  assert.equal(byId('homeRouteNote').textContent, '视觉-语言-动作模型 — ' + vla.dataset.note);
  d.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Escape' }));
  assert.equal(byId('homeRouteNote').hidden, true);
  filter('Route', 'no-match-123');
  assert.equal(byId('homeRouteSearchEmpty').hidden, false);
  filter('Route', '');
  assert.equal(shown(routes).length, sourceOrder.length);
  byId('homeRouteToggle').click();
  assert.equal(shown(routes).length, width > 860 ? 15 : 10);
  for (const list of [companies, labs]) {
    assert.equal(list.children.length, 2);
    for (const group of list.children) {
      const years = [...group.querySelectorAll('a')].map(link => {
        assert.equal(link.querySelector('.org-year').textContent, link.dataset.foundedYear);
        return Number(link.dataset.foundedYear);
      });
      assert.deepEqual(years, [...years].sort((a, b) => a - b));
    }
  }
  filter('Org', 'nvidia');
  assert.equal(shown(companies)[0].dataset.group, 'overseas');
  byId('homeOrgTabLab').click();
  assert.equal(byId('homeOrgSearch').value, '');
  filter('Org', 'OpenDriveLab');
  assert.equal(shown(labs)[0].dataset.group, 'domestic');
  filter('Org', '');
  assert.equal(labs.querySelectorAll('.directory-group:not([hidden])').length, 2);
  switchStyle('classic');
  assert.deepEqual([...routes.children], sourceOrder);
  assert.equal(d.querySelector('.org-year'), null);
  dom.window.close();
});

test('every route has localized pointer and keyboard previews, including after a saved English start', () => {
  const dom = home();
  const w = dom.window;
  const d = w.document;
  const byId = id => d.getElementById(id);
  const toggle = byId('homeLanguageToggle');
  const tip = byId('homeRouteNote');
  const routes = [...byId('homeRouteLinks').querySelectorAll('a')];
  const titles = routes.map(a => [a.firstChild.data, a.querySelector('.route-en').textContent.slice(1, -1)]);
  const hrefs = routes.map(a => a.href);
  w.localStorage.setItem('robotics-home-language', 'en');
  w.eval(read('docs/home-i18n.js'));
  d.documentElement.dataset.ui = 'tech';
  w.dispatchEvent(new w.Event('rn:uichange'));
  byId('homeRouteToggle').click();
  for (const en of [true, false, true]) {
    assert.equal(d.documentElement.lang, en ? 'en' : 'zh-CN');
    assert.equal(tip.hidden, true);
    assert.equal(d.querySelector('[aria-describedby="homeRouteNote"]'), null);
    routes.forEach((a, i) => {
      const title = titles[i][Number(en)];
      assert.equal(a.textContent, title);
      assert.equal(a.href, hrefs[i]);
      assert.match(a.dataset.note, /[\u4e00-\u9fff]/);
      assert.doesNotMatch(a.dataset.noteEn, /[\u4e00-\u9fff]/);
      for (const kind of ['pointerover', 'focusin']) {
        a.dispatchEvent(new w.Event(kind, { bubbles: true }));
        assert.equal(tip.hidden, false);
        assert.equal(tip.closest('[lang]').lang, d.documentElement.lang);
        assert.equal(tip.textContent, title + ' — ' + (en ? a.dataset.noteEn : a.dataset.note));
        assert.equal(a.getAttribute('aria-describedby'), tip.id);
        d.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Escape' }));
        assert.equal(tip.hidden, true);
      }
    });
    const input = byId('homeRouteSearch');
    input.value = en ? '视觉-语言-动作模型' : 'VLA';
    input.dispatchEvent(new w.Event('input'));
    const [vla] = routes.filter(a => !a.hidden);
    assert.equal(vla.textContent, en ? 'VLA' : '视觉-语言-动作模型');
    input.value = '';
    input.dispatchEvent(new w.Event('input'));
    routes[0].dispatchEvent(new w.Event('pointerover', { bubbles: true }));
    toggle.click();
  }
  dom.window.close();
});

test('organization labels switch without losing aliases, years, filters or distinct HKU labs', () => {
  const dom = home(0, 390);
  const w = dom.window;
  const d = w.document;
  const byId = id => d.getElementById(id);
  w.eval(read('docs/home-i18n.js'));
  d.documentElement.dataset.ui = 'tech';
  w.dispatchEvent(new w.Event('rn:uichange'));
  const filter = byId('homeOrgSearch');
  filter.value = '英伟达';
  filter.dispatchEvent(new w.Event('input'));
  byId('homeLanguageToggle').click();
  filter.dispatchEvent(new w.Event('input'));
  const nvidia = d.querySelector('#homeCompanyLinks a:not([hidden])');
  assert.equal(nvidia.firstChild.data, 'NVIDIA');
  assert.equal(nvidia.querySelector('.org-year').textContent, '1993');
  assert.doesNotMatch(byId('homeCompanyLinks').textContent + byId('homeLabLinks').textContent, /[\u4e00-\u9fff]/);
  byId('homeOrgTabLab').click();
  assert.equal(filter.placeholder, 'Search lab roadmaps…');
  const labs = [...d.querySelectorAll('#homeLabLinks a')];
  assert.equal(new Set(labs.map(a => a.firstChild.data)).size, labs.length);
  d.documentElement.dataset.ui = 'classic';
  w.dispatchEvent(new w.Event('rn:uichange'));
  assert.equal(nvidia.textContent, 'NVIDIA');
  byId('homeLanguageToggle').click();
  assert.equal(nvidia.textContent, '英伟达');
  assert.equal(filter.placeholder, '搜索实验室路线…');
  assert.equal(new Set(labs.map(a => a.firstChild.data)).size, labs.length);
  dom.window.close();
});

test('async homepage UI and accessibility hints follow language, leaving node content intact', async () => {
  const dom = home();
  const w = dom.window;
  const d = w.document;
  const byId = id => d.getElementById(id);
  w.eval(read('docs/home-i18n.js'));
  byId('homeLanguageToggle').click();
  w.RNHomeI18n.registerCommunities([{ label: '世界模型（World Models） 社区' }]);
  byId('wikiCommunityFilter').innerHTML = '<option value="wm">世界模型（World Models） 社区 (12)</option>';
  byId('homeHubCommunitySelect').innerHTML = '<option value="wm">世界模型 · 12</option>';
  byId('wikiHotTopics').innerHTML = '<button data-wiki-tag="世界模型" title="世界模型 社区 · 12 个节点">世界模型</button>';
  byId('themeToggle').title = '切换到黑夜模式 (Ctrl+Shift+L)';
  byId('homeHubPanelAll').innerHTML = '<span class="home-hub-row-main"><a>世界模型</a>' +
    '<span class="updates-item-cat">世界模型</span></span>' +
    '<span class="node-health" data-health-tip="健康度 2/3\n阅读骨架（1/1）" aria-label="健康度 2/3；阅读骨架（1/1）"></span>';
  await new Promise(setImmediate);
  const chip = byId('wikiHotTopics').firstChild;
  const bar = d.querySelector('.node-health');
  assert.equal(chip.textContent, 'World Models');
  assert.equal(chip.title, 'World Models community · 12 nodes');
  assert.equal(byId('themeToggle').title, 'Switch to dark mode (Ctrl+Shift+L)');
  assert.equal(byId('wikiCommunityFilter').textContent, 'World Models (12)');
  assert.equal(byId('homeHubCommunitySelect').textContent, 'World Models · 12');
  assert.equal(d.querySelector('.updates-item-cat').textContent, 'World Models');
  assert.equal(d.querySelector('.home-hub-row-main a').textContent, '世界模型');
  assert.equal(bar.dataset.healthTip, 'Health 2/3\nReading structure (1/1)');
  assert.equal(bar.getAttribute('aria-label'), 'Health 2/3, Reading structure (1/1)');
  byId('homeLanguageToggle').click();
  assert.equal(chip.title, '世界模型 社区 · 12 个节点');
  assert.equal(byId('wikiCommunityFilter').textContent, '世界模型 (12)');
  assert.equal(byId('wikiCommunityFilter').value, 'wm');
  assert.equal(bar.dataset.healthTip, '健康度 2/3\n阅读骨架（1/1）');
  dom.window.close();
});

for (const ui of ['tech', 'classic']) test(`desktop ${ui} toggles all lists from either side without changing labels`, async () => {
  // Six extra labs exceed the grouped desktop limit of five in a single region.
  const dom = home(6, 1440);
  const w = dom.window;
  const d = w.document;
  d.documentElement.dataset.ui = ui;
  w.dispatchEvent(new w.Event('rn:uichange'));
  w.eval(read('docs/home-i18n.js'));
  const byId = id => d.getElementById(id);
  const toggles = ['Route', 'Company', 'Lab'].map(kind => byId('home' + kind + 'Toggle'));
  const lists = ['Route', 'Company', 'Lab'].map(kind => byId('home' + kind + 'Links'));
  const preview = lists.map(list => [...list.querySelectorAll('a:not([hidden])')]);
  const labels = toggles.map(btn => btn.textContent);
  const check = expanded => {
    toggles.forEach((btn, i) => {
      assert.equal(btn.getAttribute('aria-expanded'), String(expanded));
      assert.equal(btn.getAttribute('aria-controls'), lists.map(list => list.id).join(' '));
      assert.equal(lists[i].classList.contains('is-expanded'), expanded);
      assert.deepEqual([...lists[i].querySelectorAll('a:not([hidden])')],
        expanded ? [...lists[i].querySelectorAll('a')] : preview[i]);
    });
  };
  check(false);
  toggles[0].click();
  check(true);
  assert.deepEqual(toggles.map(btn => btn.textContent), ['收起纵深路线 ↑', '收起公司列表 ↑', '收起实验室列表 ↑']);
  toggles[1].click();
  check(false);
  assert.deepEqual(toggles.map(btn => btn.textContent), labels);
  lists[0].dispatchEvent(new w.Event('beforematch', { bubbles: true }));
  check(true);
  toggles[0].click();
  toggles[1].click();
  byId('homeOrgTabLab').click();
  check(true);
  assert.equal(toggles[2].hidden, false);
  toggles[2].click();
  check(false);
  byId('homeLanguageToggle').click();
  toggles[2].click();
  await new Promise(setImmediate);
  check(true);
  assert.deepEqual(toggles.map(btn => btn.textContent), ['Collapse roadmaps ↑', 'Collapse companies ↑', 'Collapse labs ↑']);
  toggles[0].click();
  byId('homeOrgTabCompany').click();
  await new Promise(setImmediate);
  check(false);
  assert.equal(toggles[0].textContent, `Show all ${lists[0].querySelectorAll('a').length} roadmaps ↓`);
  assert.equal(toggles[1].textContent, `Show all ${lists[1].querySelectorAll('a').length} companies ↓`);
  dom.window.close();
});

test('linked toggles preserve independent filters, including inactive organization queries', () => {
  const dom = home(0, 861);
  const w = dom.window;
  const d = w.document;
  const byId = id => d.getElementById(id);
  const filter = (name, value) => {
    const input = byId('home' + name + 'Search');
    input.value = value;
    input.dispatchEvent(new w.Event('input'));
  };
  filter('Route', 'VLA');
  byId('homeCompanyToggle').click();
  assert.equal(byId('homeRouteToggle').hidden, true);
  assert.equal(visible(byId('homeRouteLinks')).length, 1);
  filter('Route', '');
  assert.equal(visible(byId('homeRouteLinks')).length, byId('homeRouteLinks').children.length);
  filter('Org', 'nvidia');
  byId('homeOrgTabLab').click();
  filter('Org', 'OpenDriveLab');
  byId('homeRouteToggle').click();
  assert.equal(visible(byId('homeLabLinks')).length, 1);
  assert.match(visible(byId('homeCompanyLinks'))[0].href, /id=nvidia$/);
  byId('homeOrgTabCompany').click();
  assert.equal(byId('homeOrgSearch').value, 'nvidia');
  filter('Org', '');
  assert.equal(visible(byId('homeCompanyLinks')).length, 8);
  assert.equal(byId('homeCompanyToggle').getAttribute('aria-expanded'), 'false');
  dom.window.close();
});

test('mobile lists stay independent and a partially expanded layout synchronizes on desktop', () => {
  const dom = home(0, 860);
  const d = dom.window.document;
  const toggles = ['Route', 'Company', 'Lab'].map(kind => d.getElementById('home' + kind + 'Toggle'));
  const states = () => toggles.map(btn => btn.getAttribute('aria-expanded') === 'true');
  toggles[0].click();
  assert.deepEqual(states(), [true, false, false]);
  toggles[1].click();
  toggles[0].click();
  assert.deepEqual(states(), [false, true, false]);
  dom.resizePreview(861);
  assert.deepEqual(states(), [true, true, true]);
  toggles[0].click();
  dom.resizePreview(860);
  d.getElementById('homeOrgTabLab').click();
  toggles[2].click();
  assert.deepEqual(states(), [false, false, true]);
  assert.deepEqual(toggles.map(btn => btn.getAttribute('aria-controls')), ['homeRouteLinks', 'homeCompanyLinks', 'homeLabLinks']);
  dom.window.close();
});
