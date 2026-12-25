// 详情/路线页按内容加载 KaTeX 与 Mermaid：没有公式、没有图表就不请求组件（编号 9）
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');
const { JSDOM } = require('jsdom');

const source = readFileSync(resolve(__dirname, '../docs/main.js'), 'utf8');
const themeStart = source.indexOf('  var MERMAID_FONT_SIZE_PX =');
const themeEnd = source.indexOf('  window.RNMath =');
const currencyStart = source.indexOf('  function isCurrencyDollarPair(');
const currencyEnd = source.indexOf('  function renderInlineMarkdown(');
const loaderStart = source.indexOf('  // ── 公式与图表组件按内容加载（编号 9）──');
const loaderEnd = source.indexOf('  var mermaidLightboxEl = null;');
const mathStart = source.indexOf('  function renderDetailMath(container) {');
const mathEnd = source.indexOf('  function slugifyHeading(text) {');
assert.ok(loaderStart >= 0 && loaderEnd > loaderStart, 'on-demand loader block is located');
assert.ok(mathStart >= 0 && mathEnd > mathStart, 'math renderer is located');

const KATEX_CSS = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css';
const KATEX_JS = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js';
const KATEX_AUTO = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js';
const MERMAID_VERSION = require('../package.json').devDependencies.mermaid;
const MERMAID_JS = 'https://cdn.jsdelivr.net/npm/mermaid@' + MERMAID_VERSION + '/dist/mermaid.min.js';
const flush = () => new Promise(setImmediate);

function harness(options = {}) {
  const failing = new Set(options.failing || []);
  const appended = [];
  const configs = [];
  const runs = [];
  const head = {
    appendChild(el) {
      const url = el.href || el.src;
      appended.push(url);
      setImmediate(() => {
        if (failing.has(url)) { el.onerror(); return; }
        if (url === MERMAID_JS) context.window.mermaid = {
          initialize: (config) => configs.push(config),
          run: (arg) => { runs.push(arg); return Promise.resolve(); },
        };
        if (url === KATEX_AUTO) context.window.renderMathInElement = (el2, opts) => runs.push({ math: el2, opts });
        el.onload();
      });
      el.parentNode = head;
    },
    removeChild() {},
  };
  const context = vm.createContext({
    Promise, Array, console: { warn() {} },
    window: {
      MathMLElement: options.legacyMath ? undefined : function MathMLElement() {},
      getComputedStyle: () => ({ fontFamily: 'Geist, "Noto Sans SC", sans-serif' }),
    },
    document: {
      documentElement: { getAttribute: () => 'dark' },
      createElement: () => ({ onload: null, onerror: null, parentNode: null }),
      head,
      body: { appendChild() {}, removeChild() {} },
    },
    enhanceMermaidZoomTargets() {},
    bindMermaidZoom() {},
  });
  vm.runInContext(source.slice(currencyStart, currencyEnd), context);
  vm.runInContext(source.slice(themeStart, themeEnd), context);
  vm.runInContext(source.slice(loaderStart, loaderEnd), context);
  vm.runInContext(source.slice(mathStart, mathEnd), context);
  return { context, appended, configs, runs };
}

const plain = () => ({ textContent: '纯文字页面，没有公式', querySelectorAll: () => [] });
const withMath = () => ({ textContent: '推导：$$a^2 + b^2 = c^2$$', querySelectorAll: () => [] });
function mermaidNode(textContent = 'graph TD; A-->B') {
  const attributes = new Map();
  return {
    getAttribute: (name) => attributes.get(name) ?? null,
    setAttribute: (name, value) => attributes.set(name, value),
    removeAttribute: (name) => attributes.delete(name),
    querySelector: () => null,
    textContent,
  };
}
const withDiagram = (node) => ({
  textContent: '流程图',
  querySelectorAll: (selector) => (selector === 'div.mermaid' ? [node] : []),
});

test('a page with neither formulas nor diagrams downloads neither component', async () => {
  const h = harness();
  await h.context.renderDetailMath(plain());
  await h.context.renderDetailMermaid(plain());
  await flush();
  assert.deepEqual(h.appended, []);
});

test('formula content loads KaTeX in dependency order and only once', async () => {
  const h = harness();
  await h.context.renderDetailMath(withMath());
  assert.deepEqual(h.appended, [KATEX_CSS, KATEX_JS, KATEX_AUTO]);
  assert.equal(h.runs.length, 1, 'math is rendered after the component arrives');
  await h.context.renderDetailMath(withMath());
  assert.equal(h.appended.length, 3, 'an already loaded component is not requested again');
});

test('diagram content loads mermaid once and then renders the nodes', async () => {
  const h = harness();
  const node = mermaidNode();
  await h.context.renderDetailMermaid(withDiagram(node));
  assert.deepEqual(h.appended, [MERMAID_JS]);
  assert.equal(h.runs.length, 1);
  assert.equal(h.runs[0].nodes[0], node, 'the existing .mermaid nodes are handed to the renderer');
  await h.context.renderDetailMermaid(withDiagram(node));
  assert.equal(h.appended.length, 1);
  assert.equal(h.runs.length, 2, 'rendering continues with the loaded component');
});

test('Mermaid measures with the resolved page font and scales the wrap width with preview text', async () => {
  const { context, configs } = harness();
  let ready;
  context.document.fonts = { ready: new Promise(resolve => { ready = resolve; }) };
  const render = context.renderDetailMermaid(withDiagram(mermaidNode()));
  await flush();
  assert.equal(configs.length, 0, 'wait for the page font before measuring labels');
  ready();
  await render;
  await context.runThemedMermaid([mermaidNode()], 25);
  context.window.matchMedia = () => ({ matches: true });
  await context.renderDetailMermaid(withDiagram(mermaidNode()));
  await context.runThemedMermaid([mermaidNode()], 21);
  assert.deepEqual(configs.map(c => [c.themeVariables.fontSize, c.flowchart.wrappingWidth]),
    [['14px', 220], ['25px', 393], ['12px', 180], ['21px', 315]]);
  for (const config of configs) {
    assert.equal(config.fontFamily, 'Geist, "Noto Sans SC", sans-serif', 'Canvas rejects a size followed by inherit');
    assert.equal(config.fontFamily, config.themeVariables.fontFamily);
  }
});

test('Mermaid normalizes formula labels before layout and preserves the source for previews', async () => {
  const h = harness();
  const diagram = [
    'flowchart LR',
    '  A["**输入** $\\bar{q}_{1:T}$ + $p_t$"] -->|"$$r^{lm}$$"| B["\\(x\\) + \\[\\frac{a}{b}\\]"]',
    '  D["$t_{\\text{left}}>0$ 和 $$x<y$$"]',
    '  C["预算 $20–$50，路径 $HOME 与 $PATH，转义 \\$5"]',
    '  %% 注释中的 $z$',
  ];
  const original = diagram.join('\n');
  const expected = [
    diagram[0],
    '  A["<b>输入</b> $$\\bar{q}_{1:T}$$ + $$p_t$$"] -->|"$$r^{lm}$$"| B["$$x$$ + $$\\frac{a}{b}$$"]',
    '  D["$$t_{\\text{left}}\\gt 0$$ 和 $$x\\lt y$$"]',
    ...diagram.slice(3),
  ].join('\n');
  const inline = mermaidNode(original);
  await h.context.renderDetailMermaid(withDiagram(inline));
  assert.equal(inline.textContent, expected);
  assert.equal(inline.getAttribute('data-mermaid-source'), original);
  assert.deepEqual(h.appended, [MERMAID_JS], 'native MathML needs no separate KaTeX assets');
  assert.equal(h.configs[0].securityLevel, 'strict');
  assert.ok(!h.configs[0].forceLegacyMathML, 'prefer native MathML when the browser supports it');

  const preview = mermaidNode();
  preview.setAttribute('data-mermaid-source', inline.getAttribute('data-mermaid-source'));
  await h.context.runThemedMermaid([preview], 25);
  assert.equal(preview.textContent, expected);
  assert.equal(h.configs[1].themeVariables.fontSize, '25px');
});

test('Mermaid only loads the KaTeX stylesheet for formula diagrams without native MathML', async () => {
  const h = harness({ legacyMath: true });
  await h.context.renderDetailMermaid(withDiagram(mermaidNode()));
  assert.deepEqual(h.appended, [MERMAID_JS]);

  await h.context.renderDetailMermaid(withDiagram(mermaidNode('flowchart LR\n  A["$x_t$"]')));
  assert.deepEqual(h.appended, [MERMAID_JS, KATEX_CSS]);
  assert.equal(h.configs.at(-1).legacyMathML, true);
});

test('a wide horizontal flow uses the narrower layout in the article and preview, keeping its source', async (t) => {
  const { context } = harness();
  const { window } = new JSDOM('<article><div class="mermaid"></div></article>');
  t.after(() => window.close());
  context.document = window.document;
  const host = window.document.querySelector('.mermaid');
  Object.defineProperty(host, 'clientWidth', { value: 800 });
  const original = '%% diagram\nflowchart LR\n  A["LR"] --> B\n  B -->|反馈| A';
  host.textContent = original;
  const calls = [];
  context.window.mermaid = {
    initialize() {},
    async run({ nodes: [node] }) {
      calls.push(node.textContent);
      const vertical = node.textContent.includes('flowchart TB');
      node.innerHTML = '<svg class="mermaid mermaid-flowchart" viewBox="0 0 ' + (vertical ? '600 720' : '1600 250') + '">' +
        '<g class="node"><rect class="basic" width="120" height="48"/>' +
        '<foreignObject width="88" height="24"><div>LR</div></foreignObject></g></svg>';
    },
  };
  await context.renderDetailMermaid(host.parentElement);
  assert.equal(host.getAttribute('data-mermaid-source'), original);
  assert.equal(host.children.length, 1);
  assert.equal(host.firstChild.viewBox.baseVal.width, 600);
  assert.equal(host.querySelector('rect').getAttribute('width'), '120', 'do not expand boxes over routed arrows');
  assert.equal(host.querySelector('foreignObject').getAttribute('width'), '88');

  vm.runInContext(source.slice(source.indexOf('  function getMermaidSvgLayoutSize('),
    source.indexOf('  function revealMermaidLightboxStage(')), context);
  const preview = await context.renderMermaidSvgForLightbox(host);
  const topDown = original.replace('flowchart LR', 'flowchart TB');
  assert.deepEqual(calls, [original, topDown, topDown]);
  assert.equal(preview.getAttribute('width'), '600');
  assert.equal(host.getAttribute('data-mermaid-source'), original);
});

test('lightbox fits the untransformed SVG and lets wide diagrams zoom back to fit', (t) => {
  const { context } = harness();
  vm.runInContext(source.slice(loaderEnd, source.indexOf('  function bindMermaidLightboxWheel(')), context);
  vm.runInContext(source.slice(source.indexOf('  function getMermaidSvgLayoutSize('),
    source.indexOf('  function cloneMermaidSvgForLightbox(')), context);
  const { window } = new JSDOM('<div><svg viewBox="0 0 2500 500"></svg></div>');
  t.after(() => window.close());
  const stage = window.document.querySelector('div');
  stage.querySelector('svg').getBoundingClientRect = () => ({ width: 2462.5, height: 492.5 });
  const body = { clientWidth: 324, clientHeight: 660 };
  context.fitMermaidLightboxToView(stage, body);
  assert.equal(context.mermaidLightboxZoom, 0.12);
  assert.equal(context.mermaidLightboxPanX, 12);
  assert.equal(context.mermaidLightboxPanY, 300);
  context.zoomMermaidLightboxAt(stage, body, 1.12);
  assert.equal(context.mermaidLightboxZoom, 0.12 * 1.12);
  context.zoomMermaidLightboxAt(stage, body, 0.5);
  assert.equal(context.mermaidLightboxZoom, 0.12);
  context.fitMermaidLightboxToView(stage, { clientWidth: 1274, clientHeight: 600 });
  assert.equal(context.mermaidLightboxZoom, 0.5);
  assert.equal(context.clampMermaidLightboxZoom(0.1), 0.35);
});

test('fitting diagrams keep their direction and wide diagrams retain readable dimensions on fallback', async (t) => {
  const { context } = harness();
  const { window } = new JSDOM('<div class="mermaid"></div>');
  t.after(() => window.close());
  context.document = window.document;
  const host = window.document.querySelector('.mermaid');
  Object.defineProperty(host, 'clientWidth', { value: 320 });
  let attempts = 0;
  context.window.mermaid = {
    async run({ nodes: [probe] }) {
      if (++attempts === 1) throw new Error('layout failed');
      probe.innerHTML = '<svg class="flowchart" viewBox="0 0 1800 600"></svg>';
    },
  };
  async function fit(text, dimensions, role = 'flowchart-v2') {
    host.innerHTML = '<svg aria-roledescription="' + role + '" viewBox="0 0 ' + dimensions + '"></svg>';
    const original = host.firstChild;
    await context.fitMermaidDiagram(host, text);
    assert.equal(host.children.length, 1);
    assert.equal(host.firstChild, original);
    return original.style.minWidth;
  }
  await fit('flowchart LR\nA --> B', '300 110');
  await fit('flowchart TB\nsubgraph X\ndirection LR\nA --> B\nend', '1600 300');
  assert.equal(await fit('sequenceDiagram\nA->>B: start', '1200 400', 'sequence'), '900px');
  assert.equal(attempts, 0);
  assert.equal(await fit('graph LR; A --> B', '1600 300'), '1360px');
  assert.equal(await fit('flowchart LR\nA --> B', '1600 300'), '1360px');
  assert.equal(attempts, 2);
});

test('scrollable top-down flows start on the nodes and leave feedback margins reachable', async (t) => {
  const { context } = harness();
  const { window } = new JSDOM('<div class="mermaid"><svg viewBox="0 0 800 900"><g class="nodes"/></svg></div>');
  t.after(() => window.close());
  const host = window.document.querySelector('.mermaid');
  Object.defineProperties(host, { clientWidth: { value: 320 }, scrollWidth: { value: 680 } });
  host.querySelector('svg').getBoundingClientRect = () => ({ left: 40 });
  host.querySelector('g').getBoundingClientRect = () => ({ left: 280, width: 240 });
  await context.fitMermaidDiagram(host, 'flowchart TD\nA --> B');
  assert.ok(host.classList.contains('mermaid-scrollable'));
  assert.equal(host.scrollLeft, 200);
  host.scrollLeft = 0;
  await context.fitMermaidDiagram(host, 'flowchart LR\nA --> B');
  assert.equal(host.scrollLeft, 0);
});

test('in-flight diagrams retry with the current theme before the next render starts', async () => {
  const { context } = harness();
  const themes = [];
  let theme = 'light';
  context.document.documentElement.getAttribute = (name) => name === 'data-theme' ? theme : 'tech';
  context.initializeMermaidRenderer = (fontSize) => themes.push([theme, fontSize]);
  let finishFirstRun;
  const firstRun = new Promise((resolve) => { finishFirstRun = resolve; });
  const inline = mermaidNode();
  const preview = mermaidNode();
  const calls = [];
  context.window.mermaid = {
    run({ nodes }) {
      for (const node of nodes) {
        calls.push(node.textContent);
        node.textContent = 'rendered SVG';
      }
      return calls.length === 1 ? firstRun : Promise.resolve();
    },
  };

  const inlineRender = context.renderDetailMermaid(withDiagram(inline));
  await flush();
  const previewRender = context.runThemedMermaid([preview], 25);
  await flush();
  assert.deepEqual(themes, [['light', 14]]);
  theme = 'dark';
  finishFirstRun();
  await Promise.all([inlineRender, previewRender]);
  assert.deepEqual(themes, [['light', 14], ['dark', 14], ['dark', 25]]);
  assert.deepEqual(calls, Array(3).fill('graph TD; A-->B'));
});

test('Mermaid HTML labels inherit the layout wrap mode in the page and the lightbox', () => {
  const css = readFileSync(resolve(__dirname, '../docs/style.css'), 'utf8');
  const diagram = (whiteSpace) => `<svg>
    <foreignObject>
      <div style="white-space: ${whiteSpace}"><p>(c) Contact-conditioned RL</p></div>
    </foreignObject>
  </svg>`;
  const { window } = new JSDOM(`<style>${css}</style>
    <p>Article text</p>
    <div class="mermaid">${diagram('nowrap')}</div>
    <div class="mermaid-lightbox-body">${diagram('break-spaces')}</div>`);
  try {
    const paragraphs = [...window.document.querySelectorAll('p')];
    const modes = paragraphs.map((p) => window.getComputedStyle(p).getPropertyValue('text-wrap'));
    assert.deepEqual(modes, ['pretty', 'nowrap', 'wrap']);
    for (const box of window.document.querySelectorAll('foreignObject')) {
      assert.equal(window.getComputedStyle(box).overflow, 'visible');
    }
  } finally {
    window.close();
  }
});

test('sequence backgrounds are tinted in dark mode, including in the lightbox', () => {
  const css = readFileSync(resolve(__dirname, '../docs/style.css'), 'utf8');
  const diagram = (type) => `<svg aria-roledescription="${type}">
    <rect class="rect" fill="rgb(240, 245, 255)"></rect>
  </svg>`;
  const { window } = new JSDOM(`<style>${css}</style>
    <article class="detail-markdown-body"><div class="mermaid">${diagram('sequence')}</div></article>
    <div class="mermaid-lightbox-body">${diagram('sequence')}</div>
    <div class="mermaid">${diagram('flowchart-v2')}</div>`);
  try {
    const { document } = window;
    const rectangles = [...document.querySelectorAll('rect')];
    const opacity = () => rectangles.map((rect) =>
      Number(window.getComputedStyle(rect).getPropertyValue('fill-opacity')));
    document.documentElement.dataset.theme = 'dark';
    const [inline, preview, flowchart] = opacity();
    assert.ok(inline > 0 && inline <= 0.2);
    assert.equal(preview, inline);
    assert.equal(flowchart, 1);
    document.documentElement.dataset.theme = 'light';
    assert.deepEqual(opacity(), [1, 1, 1]);
  } finally {
    window.close();
  }
});

test('a failed component load degrades quietly and is retried on the next render', async () => {
  const h = harness({ failing: [MERMAID_JS] });
  await h.context.renderDetailMermaid(withDiagram(mermaidNode()));
  assert.deepEqual(h.appended, [MERMAID_JS]);
  assert.equal(h.runs.length, 0);
  h.context.window.mermaid = undefined;
  const retried = harness();
  await retried.context.renderDetailMermaid(withDiagram(mermaidNode()));
  assert.equal(retried.runs.length, 1);
});

// 视口外的图先不画：滚近（IntersectionObserver 触发）才渲染，且每批最多 3 张
function lazyHarness(positions) {
  const h = harness();
  const observed = [];
  let callback = null;
  h.context.IntersectionObserver = class {
    constructor(cb) { callback = cb; }
    observe(node) { observed.push(node); }
    unobserve(node) { const i = observed.indexOf(node); if (i >= 0) observed.splice(i, 1); }
  };
  h.context.window.innerHeight = 900;
  h.context.window.setTimeout = (fn) => setImmediate(fn);
  h.context.WeakMap = WeakMap;
  const nodes = positions.map((top) => ({
    ...mermaidNode(),
    getBoundingClientRect: () => ({ top, bottom: top + 200, width: 600, height: 200 }),
  }));
  const container = withDiagram(null);
  container.querySelectorAll = (selector) => (selector === 'div.mermaid' ? nodes : []);
  const fire = (targets) => callback(targets.map((target) => ({ target, isIntersecting: true })));
  return { h, nodes, container, observed, fire };
}

test('diagrams far below the viewport wait until they scroll near', async () => {
  const { h, nodes, container, observed, fire } = lazyHarness([100, 400, 3000, 6000]);
  await h.context.renderDetailMermaid(container);
  await flush();
  assert.equal(h.runs.length, 1);
  // runs 里的数组来自 vm 作用域（另一 realm），逐项比较引用
  assert.deepEqual([...h.runs[0].nodes], [nodes[0], nodes[1]], 'only the two near-viewport diagrams render at once');
  assert.deepEqual(observed, [nodes[2], nodes[3]], 'the far ones are observed instead');
  fire([nodes[2]]);
  await flush();
  assert.equal(h.runs.length, 2);
  assert.deepEqual([...h.runs[1].nodes], [nodes[2]]);
  assert.deepEqual(observed, [nodes[3]], 'a rendered diagram is no longer observed');
});

test('initial auto-run cannot consume the source of a deferred mission-readiness diagram', async () => {
  const { h, nodes, container, observed, fire } = lazyHarness([100, 5000]);
  const paper = readFileSync(resolve(__dirname, '../wiki/entities/paper-legged-robots-mission-readiness.md'), 'utf8');
  const original = paper.match(/\x60\x60\x60mermaid\s*\n([\s\S]*?)\x60\x60\x60/)[1].trim();
  nodes[1].textContent = original;
  const pending = h.context.renderDetailMermaid(container);
  // The CDN bundle may scan all .mermaid elements before its onload promise.
  // This deliberately models it replacing each unguarded host with SVG labels.
  for (const node of nodes) {
    if (node.getAttribute('data-processed') === null) node.textContent = '使命目标场景任务规划';
  }
  await pending;
  assert.equal(nodes[1].getAttribute('data-mermaid-source'), original);
  assert.equal(nodes[1].textContent, original);
  assert.ok(observed.includes(nodes[1]));
  fire([nodes[1]]);
  await flush();
  assert.equal(nodes[1].textContent, original, 'scroll renders valid source, not concatenated SVG labels');
  // A subsequent theme change uses the source even after the rendered labels replace it.
  nodes[1].textContent = '使命目标场景任务规划';
  nodes[1].getBoundingClientRect = () => ({ top: 100, bottom: 300, width: 600, height: 200 });
  await h.context.renderDetailMermaid(container);
  assert.equal(nodes[1].textContent, original);
});

test('an SVG with class mermaid is not a source host and a rendered host with no source is not overwritten', async (t) => {
  const { context, runs } = harness();
  const { window } = new JSDOM('<article><div class="mermaid"><svg class="mermaid"><text>rendered labels</text></svg></div></article>');
  t.after(() => window.close());
  const article = window.document.querySelector('article');
  const host = article.querySelector('div.mermaid');
  await context.renderDetailMermaid(article);
  assert.equal(runs.length, 0, 'no source means no reparsing of rendered labels');
  assert.equal(host.getAttribute('data-mermaid-source'), null);
  assert.ok(host.querySelector('svg'));
});

test('a collapsed (display:none) diagram is deferred, not rendered blind', async () => {
  const { h, nodes, container, observed } = lazyHarness([0]);
  nodes[0].getBoundingClientRect = () => ({ top: 0, bottom: 0, width: 0, height: 0 });
  await h.context.renderDetailMermaid(container);
  await flush();
  assert.equal(h.runs.length, 0);
  assert.deepEqual(observed, [nodes[0]]);
});

test('many diagrams scrolling into view at once render in batches of three', async () => {
  const { h, container, fire, nodes } = lazyHarness([5000, 5300, 5600, 5900, 6200]);
  await h.context.renderDetailMermaid(container);
  await flush();
  assert.equal(h.runs.length, 0, 'nothing is near the viewport yet');
  fire(nodes);
  for (let i = 0; i < 6; i++) await flush();
  assert.equal(h.runs.length, 2);
  assert.equal(h.runs[0].nodes.length, 3);
  assert.equal(h.runs[1].nodes.length, 2);
});

test('without IntersectionObserver every diagram still renders immediately', async () => {
  const h = harness();
  const nodes = [0, 5000].map((top) => ({
    ...mermaidNode(),
    getBoundingClientRect: () => ({ top, bottom: top + 200, width: 600, height: 200 }),
  }));
  const container = withDiagram(null);
  container.querySelectorAll = (selector) => (selector === 'div.mermaid' ? nodes : []);
  await h.context.renderDetailMermaid(container);
  assert.equal(h.runs.length, 1);
  assert.deepEqual([...h.runs[0].nodes], nodes);
});

test('the page shells no longer ship KaTeX or Mermaid unconditionally', () => {
  for (const page of ['../docs/detail.html', '../docs/roadmap.html']) {
    const html = readFileSync(resolve(__dirname, page), 'utf8');
    assert.ok(!/katex/i.test(html), `${page} must not preload KaTeX`);
    assert.ok(!/cdn\.jsdelivr\.net.*mermaid/i.test(html), `${page} must not preload Mermaid`);
  }
});
