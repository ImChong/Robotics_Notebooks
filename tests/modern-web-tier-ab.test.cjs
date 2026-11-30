// Modern Web Guidance Tier A (#8-#13) & Tier B (#14-#18) 回归测试
const assert = require('node:assert/strict');
const { existsSync, readdirSync, readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');
const { JSDOM } = require('jsdom');

const DOCS_DIR = resolve(__dirname, '../docs');
const readDoc = (file) => readFileSync(resolve(DOCS_DIR, file), 'utf8');

const ALL_HTML_PAGES = [
  '404.html',
  'change-log.html',
  'company.html',
  'detail.html',
  'discovery.html',
  'graph.html',
  'hubs.html',
  'index.html',
  'lab.html',
  'references.html',
  'roadmap.html',
  'star-history.html',
];

const mainSource = readDoc('main.js');
const chatSource = readDoc('kb-chat.js');
const styleSource = readDoc('style.css');
const graphHtml = readDoc('graph.html');
const graphPageSource = readDoc('graph-page.js');
const graph3dSource = readDoc('graph-3d.js');
const sponsorSource = readDoc('sponsor.js');
const indexHtml = readDoc('index.html');

test('#8 hidden="until-found" and beforematch auto-expand hidden homepage sections', () => {
  assert.match(indexHtml, /data-route-extra hidden="until-found">/);
  assert.match(indexHtml, /data-company-extra hidden="until-found">/);
  assert.match(indexHtml, /id="home-lab-routes"[^>]*hidden="until-found"/);

  // CSS never hides [hidden="until-found"] with display:none or visibility:hidden
  assert.match(styleSource, /\.home-org-panel\[hidden\]:not\(\[hidden="until-found"\]\)\s*\{\s*display:\s*none;/);
  assert.match(styleSource, /\.home-entry-route-links a\[hidden\]:not\(\[hidden="until-found"\]\)\s*\{\s*display:\s*none;/);
  const untilFoundBlocks = styleSource.match(/(?<!:not\()\[hidden="until-found"\]\s*\{[^}]*\}/g) || [];
  assert.ok(untilFoundBlocks.length >= 2);
  for (const blk of untilFoundBlocks) {
    assert.doesNotMatch(blk, /display:\s*none/i);
    assert.doesNotMatch(blk, /visibility:\s*hidden/i);
  }

  // Test live beforematch behavior in main.js home preview slice
  const dom = new JSDOM(indexHtml, { url: 'https://example.test/', runScripts: 'outside-only' });
  const w = dom.window;
  w.eval(readDoc('org-route-order.js'));
  const start = mainSource.indexOf('  // ── 首页路线预览');
  const end = mainSource.indexOf('  // ── 首页入口卡指针光斑');
  assert.ok(start >= 0 && end > start);
  w.eval(mainSource.slice(start, end));

  const extraRoute = w.document.querySelector('#homeRouteLinks [data-route-extra]');
  assert.equal(extraRoute.getAttribute('hidden'), 'until-found');
  w.document.getElementById('homeRouteLinks').dispatchEvent(new w.Event('beforematch', { bubbles: true }));
  assert.equal(w.document.getElementById('homeRouteToggle').getAttribute('aria-expanded'), 'true');
  assert.equal(extraRoute.hasAttribute('hidden'), false);

  const labPanel = w.document.getElementById('home-lab-routes');
  assert.equal(labPanel.getAttribute('hidden'), 'until-found');
  labPanel.dispatchEvent(new w.Event('beforematch', { bubbles: true }));
  assert.equal(labPanel.hasAttribute('hidden'), false);
  assert.equal(w.document.getElementById('homeOrgTabLab').getAttribute('aria-selected'), 'true');
  dom.window.close();
});

test('#9 mobile text-scale meta, enterkeyhint, and PWA maskable icons + id', () => {
  for (const file of ALL_HTML_PAGES) {
    const html = readDoc(file);
    assert.match(
      html,
      /<meta\s+name="text-scale"\s+content="scale"\s*\/?>/i,
      `${file} includes text-scale meta`,
    );
  }

  for (const id of ['homeRouteSearch', 'homeOrgSearch', 'wikiSearchInput']) {
    const m = indexHtml.match(new RegExp(`<input[^>]*id="${id}"[^>]*>`));
    assert.ok(m && /enterkeyhint="search"/.test(m[0]), `index.html #${id} has enterkeyhint="search"`);
  }
  assert.match(graphHtml, /<input[^>]*id="graph-search"[^>]*enterkeyhint="search"/);
  assert.match(chatSource, /inputEl\.setAttribute\('enterkeyhint',\s*'send'\)/);

  const manifest = JSON.parse(readDoc('manifest.json'));
  assert.equal(manifest.id, '/Robotics_Notebooks/');
  const maskables = manifest.icons.filter((ic) => ic.purpose === 'maskable');
  assert.equal(maskables.length, 2);
  for (const ic of maskables) {
    assert.ok(existsSync(resolve(DOCS_DIR, ic.src)), `maskable icon exists: ${ic.src}`);
  }
});

test('#10 modals migrate to native <dialog closedby="any"> with top-layer transitions and scroll containment', () => {
  assert.match(sponsorSource, /document\.createElement\('dialog'\)/);
  assert.match(sponsorSource, /setAttribute\('closedby',\s*'any'\)/);
  assert.match(sponsorSource, /dialog\.showModal\(\)/);
  assert.doesNotMatch(sponsorSource, /sponsor-dialog-backdrop|sponsor-dialog-open/);

  assert.match(mainSource, /mermaidLightboxEl\s*=\s*document\.createElement\('dialog'\)/);
  assert.match(mainSource, /mermaidLightboxEl\.setAttribute\('closedby',\s*'any'\)/);
  assert.doesNotMatch(mainSource, /mermaid-lightbox-backdrop|mermaid-lightbox-open/);

  assert.match(mainSource, /var mapEl\s*=\s*document\.createElement\('dialog'\)/);
  assert.match(mainSource, /mapEl\.setAttribute\('closedby',\s*'any'\)/);
  assert.doesNotMatch(mainSource, /roadmap-ltree-map-backdrop|roadmap-ltree-map-open/);
  assert.match(mainSource, /function restoreMapTooltip\(/);

  assert.match(styleSource, /dialog:modal\s*\{[^}]*overscroll-behavior:\s*contain;/);
  assert.match(styleSource, /dialog::backdrop\s*\{[^}]*overflow:\s*hidden;[^}]*overscroll-behavior:\s*contain;/);
  assert.match(styleSource, /transition-behavior:\s*allow-discrete;/);
  assert.doesNotMatch(styleSource, /transition:[^;]*allow-discrete/);
  assert.match(styleSource, /@starting-style\s*\{/);
  for (const cls of ['.sponsor-dialog', '.mermaid-lightbox', '.roadmap-ltree-map']) {
    const openRule = new RegExp(`${cls.replace('.', '\\.')}\\[open\\]\\s*\\{[^}]*display:\\s*flex`);
    assert.match(styleSource, openRule, `${cls} scopes flex display to [open]`);
  }
});

test('#11 decorative CSS content uses / "" fallback and forced-colors media styles exist', () => {
  const decorativeStrings = [
    '点击放大 · 滚轮/双指缩放 · 拖拽平移',
    '轻触放大流程图',
    '点击放大',
    '·',
    '：',
    ': ',
  ];
  for (const s of decorativeStrings) {
    assert.ok(styleSource.includes(`/ ''`) || styleSource.includes(`/ ""`), 'style.css silences decorative content');
    assert.ok(styleSource.includes(s), `style.css retains ${s}`);
  }
  assert.match(graphHtml, /content:\s*'▾';\s*\n\s*content:\s*'▾'\s*\/\s*''/);
  assert.match(graphHtml, /content:\s*'·';\s*\n\s*content:\s*'·'\s*\/\s*''/);
  assert.match(styleSource, /@media\s*\(forced-colors:\s*active\)/);
  assert.match(graphHtml, /@media\s*\(forced-colors:\s*active\)/);
});

test('#12 scroll progress ring uses Scroll-Driven Animations with runtime guard', () => {
  assert.match(styleSource, /@property\s+--btt-progress\s*\{/);
  assert.match(styleSource, /@keyframes\s+rn-scroll-progress\s*\{/);
  assert.match(styleSource, /@supports\s*\(animation-timeline:\s*scroll\(\)\)/);
  assert.match(styleSource, /animation-timeline:\s*scroll\(root block\);/);
  assert.match(mainSource, /function usesCssScrollProgress\(\)/);
  assert.match(mainSource, /window\.ScrollTimeline/);
});

test('#13 zero deterministic legacy-scan patterns remain in non-vendor docs files', () => {
  const jsFiles = readdirSync(DOCS_DIR).filter((f) => f.endsWith('.js'));
  for (const file of [...jsFiles, ...ALL_HTML_PAGES]) {
    const src = readDoc(file);
    assert.equal(/\.slice\(\)\s*\.sort\s*\(/.test(src), false, `${file} must use .toSorted() instead of .slice().sort()`);
    assert.equal(/\.innerHTML\s*=\s*['"]['"]/.test(src), false, `${file} must use .replaceChildren() instead of innerHTML = ""`);
    assert.equal(/while\s*\([^)]*\.firstChild\)\s*\{[^}]*\.removeChild\(/.test(src), false, `${file} must use .replaceChildren() instead of removeChild loop`);
    assert.equal(/new AbortController\s*\(/.test(src), false, `${file} must use AbortSignal.timeout() instead of AbortController`);
  }
});

test('#14 chunked async loops in main.js and kb-chat.js yield without starving search/chat', async () => {
  assert.match(mainSource, /scheduler\.yield/);
  assert.match(mainSource, /if \(i > 0 && \(i & 255\) === 0 && getNow\(\) >= deadline\)/);
  assert.match(chatSource, /async function rankCandidateDocsWithMetaAsync\(/);
  assert.match(chatSource, /scheduler\.yield/);

  // Exercise search yield across >256 docs + stale generation cancellation
  const { searchHarness, flush, response } = require('./helpers/search-harness.cjs');
  const docs = Array.from({ length: 600 }, (_, i) => ({
    id: `doc-${i}`,
    title: i === 550 ? 'Quadruped Control' : `Item ${i}`,
    path: `wiki/doc-${i}.md`,
    tokens: i === 550 ? { quadruped: 2, control: 1 } : { item: 1 },
  }));
  let yields = 0;
  let nowTick = 0;
  const h = searchHarness(async () => response({ docs }));
  h.nowMs = () => (nowTick += 25); // exceeds 50ms budget every 2 checks
  h.yieldToMain = async () => { yields += 1; };

  h.searchInput.value = 'quadruped';
  h.triggerSearch();
  await flush();
  await flush();
  assert.ok(yields >= 1, `search loop yielded (${yields} times) across 600 docs`);
  assert.match(h.searchResults.innerHTML, /Quadruped Control/);
});

test('#15 responsive tables emit thead/tbody/scope="col"/region attributes and sticky/shadow CSS', () => {
  const dom = new JSDOM('<!doctype html><html><body></body></html>', { runScripts: 'outside-only' });
  const w = dom.window;
  const ctx = vm.createContext({
    RegExp, Array, Object, String, Number, Math, Set, Map,
    window: w,
    document: w.document,
    DETAIL_CONTENT_SKIP_SECTIONS: [],
  });
  vm.runInContext(
    [
      'function escapeHtml(s){return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");}',
      'function normalizeCodeLang(l){return l||"";}',
      'function highlightCodeLine(l){return escapeHtml(l);}',
      'function slugifyHeading(t){return String(t).toLowerCase().replace(/[^a-z0-9]+/g,"-");}',
      'function collectMarkdownHeadings(){return [];}',
      'function renderMathBlocks(s){return s;}',
      'function applyMathBlocksInHtmlFragment(s){return s;}',
      'function convertMermaidFencesInHtmlFragment(s){return s;}',
      'function renderInlineMarkdown(s){return escapeHtml(s);}',
      'function parseMarkdownImageToken(){return null;}',
    ].join('\n'),
    ctx,
  );
  const stripStart = mainSource.indexOf('  function stripYamlFrontmatter(');
  const stripEnd = mainSource.indexOf('  // 详情页正文与独立 UI', stripStart);
  const splitStart = mainSource.indexOf('  function splitMarkdownTableCells(');
  const splitEnd = mainSource.indexOf('  function renderCodeBlock(', splitStart);
  const mdStart = mainSource.indexOf('  const RE_HR =');
  const mdEnd = mainSource.indexOf('  function renderChipList(', mdStart);
  assert.ok(stripStart >= 0 && stripEnd > stripStart);
  assert.ok(splitStart >= 0 && splitEnd > splitStart);
  assert.ok(mdStart >= 0 && mdEnd > mdStart);
  vm.runInContext(mainSource.slice(stripStart, stripEnd), ctx);
  vm.runInContext(mainSource.slice(splitStart, splitEnd), ctx);
  vm.runInContext(mainSource.slice(mdStart, mdEnd), ctx);

  const html = ctx.renderMarkdownContent('| 算法 | FPS |\n| --- | --- |\n| MPC | 1000 |\n| WBC | 500 |');
  const frag = JSDOM.fragment(html);
  const region = frag.querySelector('.table-scroll');
  assert.equal(region.getAttribute('tabindex'), '0');
  assert.equal(region.getAttribute('role'), 'region');
  assert.equal(region.getAttribute('aria-label'), '可滚动数据表格');
  const ths = frag.querySelectorAll('thead th[scope="col"]');
  assert.equal(ths.length, 2);
  assert.equal(frag.querySelectorAll('tbody tr').length, 2);

  assert.match(chatSource, /tableWrap\.tabIndex = 0;/);
  assert.match(chatSource, /tableWrap\.setAttribute\('role', 'region'\)/);
  assert.match(chatSource, /th\.scope = 'col';/);
  assert.match(styleSource, /\.detail-markdown-body \.table-scroll thead th\s*\{[^}]*position:\s*sticky;[^}]*top:\s*0;/);
  assert.match(styleSource, /\.kb-chat-md-table thead th\s*\{[^}]*position:\s*sticky;[^}]*top:\s*0;/);
  assert.match(styleSource, /background-attachment:\s*local, local, scroll, scroll;/);
  dom.window.close();
});

test('#16 graph filter accordions use native <details name>, aria-disabled, and safe ::details-content transitions', () => {
  assert.match(graphHtml, /<details id="filter-degree-section"[^>]*name="graph-filter-topn"/);
  assert.match(graphHtml, /<details id="filter-recency-section"[^>]*name="graph-filter-topn"/);
  assert.match(graphHtml, /<details class="filter-depth-section" id="filter-dimension-section" name="graph-filter-sections" open>/);
  assert.match(graphHtml, /<details class="filter-depth-section" id="filter-depth-section" name="graph-filter-sections">/);
  assert.match(graphHtml, /<details class="filter-depth-section" id="filter-institution-section" name="graph-filter-sections">/);
  assert.match(graphHtml, /aria-disabled="true"/);
  assert.match(graphHtml, /@supports\s*\(interpolate-size:\s*allow-keywords\)/);
  assert.match(graphHtml, /::details-content/);
  assert.doesNotMatch(graphHtml, /#filter-dimension-section::details-content|#filter-institution-section::details-content/);
  assert.match(graphPageSource, /supportsDetailsName/);
  assert.match(graphPageSource, /aria-disabled/);
});

test('#17 graph-3d.js pauses render loop on visibilitychange and contentvisibilityautostatechange', () => {
  assert.match(graph3dSource, /visibilitychange/);
  assert.match(graph3dSource, /contentvisibilityautostatechange/);
  assert.match(graph3dSource, /IntersectionObserver/);
  assert.match(graph3dSource, /isBackgroundPaused\(/);

  // Verify pause on tab hidden & cleanup on destroy with lightweight mock
  const listeners = new Map();
  let pausedCalls = 0;
  let resumeCalls = 0;
  const mockGraphBase = {
    pauseAnimation() { pausedCalls += 1; },
    resumeAnimation() { resumeCalls += 1; },
    enablePointerInteraction() {},
    d3Force: () => null,
    getGraphBbox: () => null,
    cameraPosition() { return this; },
    renderer: () => ({ setPixelRatio() {}, domElement: { addEventListener() {}, width: 400, height: 300 }, info: { render: {} } }),
    camera: () => ({ fov: 50, position: { x: 0, y: 0, z: 200 }, layers: { enable() {} } }),
    controls: () => ({ addEventListener() {}, target: { x: 0, y: 0, z: 0 } }),
    scene: () => ({}),
  };
  const mockGraph = new Proxy(mockGraphBase, {
    get(target, prop) {
      if (Object.prototype.hasOwnProperty.call(target, prop)) return target[prop];
      return () => mockGraph;
    },
  });
  const ctx = vm.createContext({
    Set, Map, Math, Object, Array, Number, String, JSON,
    performance: { now: () => 100 },
    Float32Array,
    window: {
      devicePixelRatio: 1,
      addEventListener() {},
      removeEventListener() {},
      setTimeout: () => 1,
      clearTimeout() {},
      requestAnimationFrame: () => 1,
      cancelAnimationFrame() {},
      ForceGraph3D: () => () => mockGraph,
    },
    document: {
      visibilityState: 'visible',
      documentElement: { getAttribute: () => 'dark' },
      addEventListener(type, fn) { listeners.set(type, fn); },
      removeEventListener(type) { listeners.delete(type); },
      createElement: () => ({ style: {}, setAttribute() {}, className: '', appendChild() {}, replaceChildren() {}, querySelectorAll: () => [] }),
    },
  });
  ctx.window.document = ctx.document;
  vm.runInContext(graph3dSource, ctx);

  const containerListeners = new Map();
  const container = {
    hidden: false,
    clientWidth: 800,
    clientHeight: 600,
    style: {},
    oncontentvisibilityautostatechange: null,
    addEventListener(type, fn) { containerListeners.set(type, fn); },
    removeEventListener(type) { containerListeners.delete(type); },
    appendChild() {},
    replaceChildren() {},
    querySelectorAll: () => [],
  };
  const ctrl = ctx.window.RNGraph3D.create({
    container,
    nodes: [{ id: 'a', community: 'c' }],
    edges: [],
    communityOrder: ['c'],
    getNodeColor: () => '#fff',
    isNodeVisible: () => true,
  });
  ctrl.show();
  const pausedBefore = pausedCalls;
  ctx.document.visibilityState = 'hidden';
  listeners.get('visibilitychange')();
  assert.ok(pausedCalls > pausedBefore, 'visibilitychange hidden pauses render loop');

  const pausedAfterVis = pausedCalls;
  containerListeners.get('contentvisibilityautostatechange')({ skipped: true });
  assert.ok(pausedCalls > pausedAfterVis, 'contentvisibilityautostatechange skipped pauses render loop');

  ctrl.destroy();
  assert.equal(listeners.has('visibilitychange'), false, 'destroy cleans up document visibilitychange');
  assert.equal(containerListeners.has('contentvisibilityautostatechange'), false, 'destroy cleans up contentvisibilityautostatechange');
  void resumeCalls;
});

test('#18 CSP removes inline scripts & unsafe-inline and html-sanitizer neutralizes XSS payloads', () => {
  for (const file of ALL_HTML_PAGES) {
    const html = readDoc(file);
    assert.equal(/<script(?![^>]*\bsrc=)[^>]*>/i.test(html), false, `${file} has zero inline <script> tags`);
    const cspMatch = html.match(/http-equiv="Content-Security-Policy"\s+content="([^"]+)"/i);
    assert.ok(cspMatch, `${file} declares CSP meta`);
    const csp = cspMatch[1];
    assert.match(csp, /script-src[^;]*'inline-speculation-rules'/);
    assert.doesNotMatch(csp, /script-src[^;]*'unsafe-inline'/);
    assert.match(csp, file === '404.html' ? /base-uri 'self'/ : /base-uri 'none'/);
    assert.ok(html.includes('html-sanitizer.js') || file === 'references.html', `${file} loads html-sanitizer.js`);
  }

  // Test DOMParser sanitizer fallback against malicious payloads & valid Markdown HTML
  const dom = new JSDOM('<!doctype html><html><body><div id="target"></div></body></html>', { runScripts: 'outside-only' });
  const w = dom.window;
  let policyCreated = null;
  w.trustedTypes = {
    createPolicy(name, rules) {
      policyCreated = { name, rules };
      return rules;
    },
  };
  w.eval(readDoc('html-sanitizer.js'));
  assert.equal(policyCreated && policyCreated.name, 'rn-html');

  const target = w.document.getElementById('target');
  const dirty = [
    '<h2 id="intro">Title</h2>',
    '<script>window.__pwned = 1;</script>',
    '<img src="https://example.test/a.png" onerror="alert(1)" alt="ok" />',
    '<svg onload="alert(2)"><circle cx="5" cy="5" r="5" /></svg>',
    '<iframe src="https://evil.example"></iframe>',
    '<a href="javascript:alert(3)" target="_blank">Bad</a>',
    '<a href="detail.html?id=ppo" target="_blank" data-inline-id="ppo">Good</a>',
    '<details open><summary>Ref</summary><div class="skip-to-buttons" style="color:red">Box</div></details>',
    '<video controls preload="metadata"><source src="assets/demo.mp4" type="video/mp4" /></video>',
    '<ul><li class="task-list-item"><label><input type="checkbox" checked disabled /> Done</label></li></ul>',
    '<input type="password" name="secret" />',
  ].join('');

  w.RNSanitize.setMarkdownHtml(target, dirty);
  assert.equal(target.querySelector('script'), null, '<script> stripped');
  assert.equal(target.querySelector('iframe'), null, '<iframe> stripped');
  assert.equal(target.querySelector('svg'), null, '<svg onload> stripped');
  const img = target.querySelector('img');
  assert.ok(img && img.getAttribute('alt') === 'ok' && !img.hasAttribute('onerror'), '<img> kept without onerror');
  const links = target.querySelectorAll('a');
  assert.equal(links.length, 2);
  assert.equal(links[0].hasAttribute('href'), false, 'javascript: href stripped');
  assert.equal(links[1].getAttribute('href'), 'detail.html?id=ppo');
  assert.equal(links[1].getAttribute('data-inline-id'), 'ppo');
  assert.match(links[1].getAttribute('rel') || '', /\bnoopener\b/);
  assert.ok(target.querySelector('details summary'), '<details><summary> preserved');
  assert.equal(target.querySelector('.skip-to-buttons').hasAttribute('style'), false, 'inline style= stripped');
  assert.ok(target.querySelector('video source[src="assets/demo.mp4"]'), '<video><source> preserved');
  assert.equal(target.querySelectorAll('input[type="checkbox"]').length, 1, 'checkbox preserved');
  assert.equal(target.querySelector('input[type="password"]'), null, 'non-checkbox <input> stripped');
  dom.window.close();
});
