const assert = require('node:assert/strict');
const { existsSync, readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const ROOT_DIR = resolve(__dirname, '..');
const DOCS_DIR = resolve(ROOT_DIR, 'docs');
const readDoc = (file) => readFileSync(resolve(DOCS_DIR, file), 'utf8');

const EXPECTED_URLS = [
  'https://huggingface.co/papers',
  'https://www.visionforrobotics.com/robotics-digest/',
  'https://aimap.page/en/learn/papers/',
  'https://www.alphaxiv.org/',
  'https://arxiv.org/list/cs.RO/recent',
  'https://trendingai.today/papers/',
  'https://github.com/trending?since=daily',
  'https://github.com/topics/robotics',
  'https://huggingface.co/models?pipeline_tag=robotics&sort=trending',
  'https://huggingface.co/datasets?task_categories=robotics&sort=trending',
  'https://upstar.dev/t/robotics?p=day',
  'https://upstar.dev/t/robotics',
];

const LEADERBOARDS = {
  'manipulation': [
    'https://robodojo-benchmark.com/leaderboard',
    'https://robotwin-platform.github.io/leaderboard',
    'https://robocasa.ai/leaderboard.html',
    'https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html',
  ],
  'real-world': [
    'https://robo-arena.github.io/',
    'https://robochallenge.ai/leaderboard',
    'https://robocolosseum.ai/leaderboard',
  ],
  'simulation': [
    'https://robocoliseum.ai/leaderboard',
    'https://huggingface.co/spaces/behavior-1k/2026-challenge-leaderboard',
  ],
  'dexterity': [
    'https://bench2dex.github.io/Bench2Dex-Leaderboard/',
  ],
  'vla': [
    'https://studio.evomind-tech.com/',
    'https://studio.evomind-tech.com/benchmarks/libero',
    'https://studio.evomind-tech.com/benchmarks/calvin',
    'https://vla-arena.github.io/#leaderboard',
  ],
  'agents': [
    'https://leaderboard.ieai.cc/',
    'https://ruabench.github.io/leaderboard/',
    'https://robo-bench.github.io/#leaderboard',
    'https://robomemarena.github.io/leaderboard.html',
  ],
  'humanoid': [
    'https://egalahad.github.io/sim2real/leaderboard/',
    'https://humanoidworld.github.io/leaderboard.html',
    'https://bigym2.github.io/#board',
  ],
  'world-models': [
    'https://huggingface.co/spaces/WorldArena/WorldArena2.0',
  ],
  'navigation': [
    'https://xvinavbench.xvirobotics.com/leaderboard/',
  ],
};

function createDiscoveryDom(options = {}) {
  const html = readDoc('discovery.html');
  const dom = new JSDOM(html, {
    url: 'https://imchong.github.io/Robotics_Notebooks/discovery.html',
    runScripts: 'outside-only',
  });
  const w = dom.window;
  const storage = new Map(Object.entries(options.storage || {}));
  Object.defineProperty(w, 'localStorage', {
    configurable: true,
    value: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
    },
  });

  const sourcesJson = options.sourcesJson ?? JSON.parse(readDoc('discovery-sources.json'));
  w.fetch = async (url) => {
    if (String(url).includes('discovery-sources.json')) {
      if (options.failSources) throw new Error('sources fetch failed');
      return { ok: true, status: 200, json: async () => sourcesJson };
    }
    throw new Error(`unexpected fetch: ${url}`);
  };

  w.eval(readDoc('home-i18n.js'));
  w.eval(readDoc('ui-icons.js'));
  w.__rnDiscoveryManualInit = true;
  w.RNDiscovery = null;
  w.eval(readDoc('discovery.js'));

  return { dom, w, storage };
}

test('discovery-sources.json lists the 35 recommended links across 5 categories without DailyArxiv', () => {
  const sources = JSON.parse(readDoc('discovery-sources.json'));
  assert.equal(sources.schema_version, 1);
  assert.deepEqual(
    sources.categories.map((c) => c.id),
    ['papers', 'projects', 'models', 'datasets', 'leaderboards'],
  );
  assert.equal(sources.sites.length, 35);
  assert.equal(new Set(sources.sites.map((s) => s.id)).size, sources.sites.length);
  assert.equal(new Set(sources.sites.map((s) => s.url)).size, sources.sites.length);
  const directions = sources.categories.find((c) => c.id === 'leaderboards').directions;
  assert.deepEqual(directions.map((d) => d.id), Object.keys(LEADERBOARDS));
  for (const direction of directions) {
    assert.ok(direction.label_zh && direction.label_en);
    const boards = sources.sites.filter((s) => s.category === 'leaderboards' && s.direction === direction.id);
    assert.deepEqual(boards.map((s) => s.url), LEADERBOARDS[direction.id]);
  }

  const urls = sources.sites.map((s) => s.url);
  for (const expectedUrl of EXPECTED_URLS) {
    assert.ok(urls.includes(expectedUrl), `missing recommended site URL: ${expectedUrl}`);
  }
  assert.equal(
    urls.some((u) => /DailyArxiv/i.test(u)),
    false,
    'DailyArxiv should not be listed',
  );

  for (const site of sources.sites) {
    assert.ok(site.kind_badge_zh && site.kind_badge_en, `${site.id} has bilingual badges`);
    assert.ok(site.name_zh && site.name_en, `${site.id} has bilingual names`);
    assert.ok(site.summary_zh && site.summary_en, `${site.id} has bilingual summaries`);
    assert.ok(site.best_for_zh && site.best_for_en, `${site.id} has best_for descriptions`);
    assert.ok(site.cadence_zh && site.cadence_en, `${site.id} has cadence descriptions`);
  }
});

test('curated picks artifacts and DailyArxiv references are removed from discovery', () => {
  assert.equal(existsSync(resolve(DOCS_DIR, 'discovery-picks.json')), false);
  assert.equal(existsSync(resolve(ROOT_DIR, 'scripts/generate_discovery_picks.py')), false);
  assert.equal(existsSync(resolve(ROOT_DIR, '.github/workflows/discovery-daily.yml')), false);
  const html = readDoc('discovery.html');
  const js = readDoc('discovery.js');
  const swJs = readDoc('sw.js');
  assert.equal(html.includes('discovery-picks'), false);
  assert.equal(js.includes('discovery-picks.json'), false);
  assert.equal(swJs.includes('discovery-picks.json'), false);
});

test('homepage anchors and discovery links preserve mobile navigation, i18n, SW, and narrow-screen header CSS', () => {
  const indexDom = new JSDOM(readDoc('index.html'));
  const discoveryDom = new JSDOM(readDoc('discovery.html'));
  const indexDoc = indexDom.window.document;
  const discoveryDoc = discoveryDom.window.document;

  function navLinks(doc, selector) {
    return Array.from(doc.querySelectorAll(selector), (link) => ({
      label: link.textContent.trim(),
      href: link.getAttribute('href').replace(/^#/, 'index.html#'),
    }));
  }
  for (const selector of ['.site-header .main-nav a', '#mobileNavSheet a', '.site-title', '.github-link']) {
    assert.deepEqual(navLinks(discoveryDoc, selector), navLinks(indexDoc, selector), selector);
  }
  assert.ok(discoveryDoc.querySelector('#mobileNavSheet a[href="discovery.html"][aria-current="page"]'));
  assert.ok(discoveryDoc.querySelector('script[src="home-i18n.js"]'));
  assert.ok(discoveryDoc.querySelector('#mobileNavSheet #homeMobileTools'));
  assert.ok(discoveryDoc.querySelector('.header-right #homeLanguageToggle'));

  for (const [label, doc] of [['index.html', indexDoc], ['discovery.html', discoveryDoc]]) {
    const sheet = doc.getElementById('mobileNavSheet');
    assert.equal(doc.getElementById('uiStyleToggle'), null, `${label} removes #uiStyleToggle`);
    assert.equal(doc.getElementById('mobileUiStyleToggle'), null, `${label} removes #mobileUiStyleToggle`);
    assert.equal(sheet.textContent.includes('旧版样式'), false, `${label} mobile drawer omits 旧版样式`);
  }

  assert.equal(
    indexDoc.querySelector('#home-start .band-aside a[href="discovery.html"]')?.textContent.trim(),
    '研究发现',
  );
  assert.equal(discoveryDoc.getElementById('discovery-heading')?.textContent.trim(), '研究发现');

  indexDom.window.close();
  discoveryDom.window.close();

  const homeI18n = readDoc('home-i18n.js');
  assert.ok(homeI18n.includes("'入口': 'Gateways'"));
  assert.ok(homeI18n.includes("'研究发现': 'Discovery'"));
  assert.ok(homeI18n.includes("'发现': 'Discovery'"));
  assert.ok(homeI18n.includes("'枢纽': 'Hubs'"));
  assert.ok(homeI18n.includes("'趋势': 'Trends'"));
  assert.ok(homeI18n.includes("'图谱': 'Graph'"));

  const swJs = readDoc('sw.js');
  for (const asset of ['discovery.html', 'discovery.js', 'discovery-sources.json']) {
    assert.ok(swJs.includes(`'${asset}'`), `sw.js includes ${asset}`);
  }

  const styleCss = readDoc('style.css');
  assert.match(styleCss, /:root\[data-ui="tech"\]\s+\.header-start\s*\+\s*\.header-spacer\s*\{\s*display:\s*none;\s*\}/);
  assert.match(styleCss, /\.discovery-row-anchor\s*\{[\s\S]*?grid-template-columns:\s*34px\s+minmax\(0,\s*1fr\)\s+\d+px\s+\d+px\s+18px;/);
});

test('sources load failure displays graceful fallback banner', async () => {
  const { dom, w } = createDiscoveryDom({ failSources: true });
  const app = w.RNDiscovery.initDiscoveryPage(w.document, w);
  await app.ready;

  assert.equal(w.document.querySelectorAll('.discovery-row').length, 0);
  const banner = w.document.querySelector('#discoverySourcesMount .discovery-banner--error');
  assert.ok(banner);
  assert.match(banner.textContent, /加载失败/);
  dom.window.close();
});

test('ledger rows, hover/focus detail popover, inline drawer, category filters, and bilingual toggle work cleanly', async () => {
  const { dom, w, storage } = createDiscoveryDom();
  const app = w.RNDiscovery.initDiscoveryPage(w.document, w);
  await app.ready;

  assert.equal(w.document.getElementById('discoveryStatSources').textContent, '35');
  assert.equal(w.document.getElementById('discoveryStatBoards').textContent, '23');
  assert.equal(w.document.getElementById('discoveryStatAreas').textContent, '9');
  assert.equal(w.document.getElementById('discoveryStatPapers').textContent, '6');
  assert.equal(w.document.getElementById('discoveryStatProjects').textContent, '4');
  assert.equal(w.document.getElementById('discoveryStatHubs').textContent, '2');
  assert.equal(w.document.querySelectorAll('.discovery-row').length, 35);

  const popover = w.document.getElementById('discoveryDetailPopover');
  assert.equal(popover.hidden, true);
  assert.equal(popover.getAttribute('aria-hidden'), 'true');

  const firstAnchor = w.document.querySelector('.discovery-row-anchor[data-site-id="hf-daily-papers"]');
  assert.ok(firstAnchor);
  firstAnchor.dispatchEvent(new w.MouseEvent('mouseover', { bubbles: true, clientX: 260 }));
  assert.equal(popover.hidden, false);
  assert.equal(popover.getAttribute('aria-hidden'), 'false');
  assert.equal(popover.classList.contains('is-visible'), true);
  assert.equal(firstAnchor.getAttribute('aria-describedby'), 'discoveryDetailPopover');
  assert.equal(firstAnchor.closest('.discovery-row').classList.contains('is-hovered'), true);
  assert.ok(popover.textContent.includes('Hugging Face 社区每日论文聚集地'));
  assert.ok(popover.textContent.includes('https://huggingface.co/papers'));
  assert.ok(popover.textContent.includes('每日精选 · 社区投票'));

  w.document.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  assert.equal(popover.hidden, true);
  assert.equal(popover.getAttribute('aria-hidden'), 'true');
  assert.equal(firstAnchor.hasAttribute('aria-describedby'), false);

  firstAnchor.dispatchEvent(new w.FocusEvent('focusin', { bubbles: true }));
  assert.equal(popover.hidden, false);
  w.document.getElementById('discoverySourcesMount').dispatchEvent(
    new w.FocusEvent('focusout', { bubbles: true, relatedTarget: w.document.getElementById('homeLanguageToggle') }),
  );
  assert.equal(popover.hidden, true);

  firstAnchor.dispatchEvent(new w.MouseEvent('mouseover', { bubbles: true, clientX: 240 }));
  assert.equal(popover.hidden, false);
  w.document.getElementById('discoverySourcesMount').dispatchEvent(new w.MouseEvent('mouseleave', { bubbles: false }));
  assert.equal(popover.hidden, true);

  const firstInfoBtn = w.document.querySelector('.discovery-row-info-btn[data-site-id="hf-daily-papers"]');
  const firstInlineDrawer = w.document.getElementById('discovery-inline-hf-daily-papers');
  assert.equal(firstInlineDrawer.hidden, true);
  assert.equal(firstInfoBtn.getAttribute('aria-expanded'), 'false');
  firstInfoBtn.click();
  assert.equal(firstInlineDrawer.hidden, false);
  assert.equal(firstInfoBtn.getAttribute('aria-expanded'), 'true');
  firstInfoBtn.click();
  assert.equal(firstInlineDrawer.hidden, true);

  w.document.querySelector('#discoveryCategoryTabs button[data-category="projects"]').click();
  assert.equal(w.document.querySelectorAll('.discovery-row').length, 4);

  w.document.querySelector('#discoveryCategoryTabs button[data-category="papers"]').click();
  assert.equal(w.document.querySelectorAll('.discovery-row').length, 6);

  w.document.querySelector('#discoveryCategoryTabs button[data-category="models"]').click();
  assert.equal(w.document.querySelectorAll('.discovery-row').length, 1);

  w.document.querySelector('#discoveryCategoryTabs button[data-category="all"]').click();
  assert.equal(w.document.querySelectorAll('.discovery-row').length, 35);

  const langBtn = w.document.getElementById('homeLanguageToggle');
  langBtn.click();
  assert.equal(storage.get('robotics-home-language'), 'en');
  assert.equal(w.document.documentElement.lang, 'en');
  assert.equal(w.document.getElementById('discovery-sources-heading').textContent, 'Recommended Websites');
  assert.equal(w.document.getElementById('themeToggle').getAttribute('aria-label'), 'Toggle light / dark mode');
  assert.deepEqual(
    Array.from(w.document.querySelectorAll('.site-header .main-nav a')).map((a) => a.textContent.trim()),
    ['Overview', 'Gateways', 'Research', 'Organizations', 'Search', 'Latest', 'Hubs'],
  );
  assert.match(w.document.querySelector('footer.footer').textContent, /Chong Liu/);
  dom.window.close();
});

test('leaderboards filter by area, preserve the selection across languages and reset with the category', async () => {
  const { dom, w } = createDiscoveryDom();
  const doc = w.document;
  await w.RNDiscovery.initDiscoveryPage(doc, w).ready;
  const visibleBoards = () => Array.from(
    doc.querySelectorAll('.discovery-area:not([hidden]) .discovery-row-anchor'), (link) => link.href,
  );

  doc.querySelector('button[data-category="leaderboards"]').click();
  assert.equal(doc.querySelectorAll('.discovery-row').length, 23);
  assert.equal(doc.querySelectorAll('.discovery-area').length, 9);
  assert.equal(visibleBoards().length, 23);
  for (const [area, links] of Object.entries(LEADERBOARDS)) {
    const button = doc.querySelector(`button[data-direction="${area}"]`);
    assert.equal(button.querySelector('span').textContent, String(links.length));
    button.click();
    assert.equal(button.getAttribute('aria-pressed'), 'true');
    assert.equal(doc.querySelectorAll('[data-direction][aria-pressed="true"]').length, 1);
    assert.deepEqual(visibleBoards(), links);
  }

  doc.querySelector('button[data-direction="vla"]').click();
  assert.match(doc.querySelector('#discovery-inline-libero').textContent, /社区汇总/);
  doc.getElementById('homeLanguageToggle').click();
  assert.deepEqual(visibleBoards(), LEADERBOARDS.vla);
  assert.equal(doc.querySelector('[data-direction][aria-pressed="true"]').dataset.direction, 'vla');
  assert.equal(doc.querySelector('.discovery-area:not([hidden]) h4').textContent, 'VLA benchmarks');
  doc.querySelector('.discovery-row-info-btn[data-site-id="libero"]').click();
  assert.equal(doc.querySelector('#discovery-inline-libero').hidden, false);
  assert.match(doc.querySelector('#discovery-inline-libero').textContent, /Community/);

  doc.querySelector('button[data-direction="all"]').click();
  assert.equal(visibleBoards().length, 23);
  doc.querySelector('button[data-direction="real-world"]').click();
  doc.querySelector('button[data-category="projects"]').click();
  assert.equal(doc.querySelector('.discovery-area-filters'), null);
  doc.querySelector('button[data-category="all"]').click();
  assert.equal(visibleBoards().length, 23);
  dom.window.close();
});
