const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const DOCS_DIR = resolve(__dirname, '../docs');
const readDoc = (file) => readFileSync(resolve(DOCS_DIR, file), 'utf8');

const EXPECTED_EN_NAV = ['Gateways', 'Search', 'Latest', 'Hubs', 'Graph', 'Trends', 'Discovery'];

function extractSetupMobileNavSheet(mainJs) {
  const start = mainJs.indexOf('  // ── 移动端全屏导航抽屉（首页 tech 模式） ──');
  const end = mainJs.indexOf('\n  const subnavLinks = document.querySelectorAll(', start);
  assert.ok(start >= 0 && end > start, 'setupMobileNavSheet slice located in docs/main.js');
  return mainJs.slice(start, end);
}

test('style.css defines English compact tier, title ellipsis, and intrinsic collapse rules', () => {
  const styleCss = readDoc('style.css');

  assert.match(
    styleCss,
    /@media\s*\(max-width:\s*1420px\)\s*\{[\s\S]*?:root\[lang="en"\]:not\(\[data-ui="classic"\]\)\s+\.kbd-hint\s*\{\s*display:\s*none;\s*\}[\s\S]*?:root\[lang="en"\]:not\(\[data-ui="classic"\]\)\s+\.main-nav\s+a\s*\{[\s\S]*?padding:\s*0\s+7px;/,
  );
  assert.match(
    styleCss,
    /@media\s*\(max-width:\s*1320px\)\s*\{[\s\S]*?:root\[lang="en"\]:not\(\[data-ui="classic"\]\)\s+\.site-title\s*\{[\s\S]*?text-overflow:\s*ellipsis;/,
  );
  assert.match(
    styleCss,
    /@media\s*\(min-width:\s*1321px\)\s*\{[\s\S]*?:root\[lang="en"\]:not\(\[data-ui="classic"\]\)\s+\.site-header:not\(\.is-nav-collapsed\)\s*~\s*\.mobile-nav-sheet/,
  );
  assert.match(
    styleCss,
    /@media\s*\(min-width:\s*1121px\)\s*\{[\s\S]*?:root:not\(\[lang="en"\]\):not\(\[data-ui="classic"\]\)\s+\.site-header:not\(\.is-nav-collapsed\)\s*~\s*\.mobile-nav-sheet/,
  );
  assert.match(
    styleCss,
    /:root:not\(\[data-ui="classic"\]\)\s+\.site-header\.is-nav-measuring\s*\*\s*\{\s*transition:\s*none\s*!important;\s*\}/,
  );
  assert.match(
    styleCss,
    /:root:not\(\[data-ui="classic"\]\)\s+\.site-header\.is-nav-collapsed\s+\.main-nav\s*\{\s*display:\s*none;\s*\}/,
  );
  assert.match(
    styleCss,
    /:root:not\(\[data-ui="classic"\]\)\s+\.site-header\.is-nav-collapsed\s+\.mobile-menu-toggle\s*\{\s*display:\s*inline-flex;\s*\}/,
  );
  assert.match(
    styleCss,
    /:root:not\(\[data-ui="classic"\]\)\s+\.site-header\.is-nav-collapsed\s+\.site-title\s*\{[\s\S]*?text-overflow:\s*ellipsis;/,
  );
});

test('homepage and discovery render 7 single-word English nav links', async () => {
  const indexDom = new JSDOM(readDoc('index.html'), {
    url: 'https://imchong.github.io/Robotics_Notebooks/index.html',
    runScripts: 'outside-only',
  });
  indexDom.window.localStorage.setItem('robotics-home-language', 'en');
  indexDom.window.eval(readDoc('home-i18n.js'));

  const indexNav = Array.from(indexDom.window.document.querySelectorAll('.site-header .main-nav a')).map((a) =>
    a.textContent.trim(),
  );
  assert.deepEqual(indexNav, ['Overview', 'Gateways', 'Research', 'Organizations', 'Search', 'Latest', 'Hubs']);
  for (const label of indexNav) {
    assert.equal(/\s/.test(label), false, `homepage English nav label "${label}" stays single-word`);
  }
  indexDom.window.close();

  const discoveryDom = new JSDOM(readDoc('discovery.html'), {
    url: 'https://imchong.github.io/Robotics_Notebooks/discovery.html',
    runScripts: 'outside-only',
  });
  const dw = discoveryDom.window;
  dw.localStorage.setItem('robotics-home-language', 'en');
  dw.fetch = async () => ({
    ok: true,
    status: 200,
    json: async () => JSON.parse(readDoc('discovery-sources.json')),
  });
  dw.eval(readDoc('ui-icons.js'));
  dw.__rnDiscoveryManualInit = true;
  dw.RNDiscovery = null;
  dw.eval(readDoc('discovery.js'));
  const app = dw.RNDiscovery.initDiscoveryPage(dw.document, dw);
  await app.ready;

  const discoveryNav = Array.from(dw.document.querySelectorAll('.site-header .main-nav a')).map((a) =>
    a.textContent.trim(),
  );
  assert.deepEqual(discoveryNav, EXPECTED_EN_NAV);
  discoveryDom.window.close();
});

test('setupMobileNavSheet collapses on nav overflow/collision, closes drawer on expand, and reacts to UI/lang/DOM changes', async () => {
  const html = readDoc('index.html');
  const mainJs = readDoc('main.js');
  const slice = extractSetupMobileNavSheet(mainJs);

  const dom = new JSDOM(html, {
    url: 'https://imchong.github.io/Robotics_Notebooks/index.html',
    runScripts: 'outside-only',
  });
  const w = dom.window;
  const doc = w.document;

  const styleEl = doc.createElement('style');
  styleEl.textContent = `
    .mobile-menu-toggle { display: none; }
    .site-header.is-nav-collapsed .main-nav { display: none; }
    .site-header.is-nav-collapsed .mobile-menu-toggle { display: inline-flex; }
  `;
  doc.head.appendChild(styleEl);

  const metrics = {
    innerClientW: 1180,
    innerScrollW: 1180,
    startClientW: 820,
    startScrollW: 820,
    navClientW: 440,
    navScrollW: 440,
    lastNavRight: 800,
    rightLeft: 840,
  };

  const header = doc.querySelector('.site-header');
  const headerInner = header.querySelector('.header-inner');
  const headerStart = header.querySelector('.header-start');
  const mainNav = header.querySelector('.main-nav');
  const headerRight = header.querySelector('.header-right');
  const lastNavLink = mainNav.lastElementChild;
  const toggle = doc.getElementById('mobileMenuToggle');
  const sheet = doc.getElementById('mobileNavSheet');

  Object.defineProperty(headerInner, 'clientWidth', { configurable: true, get: () => metrics.innerClientW });
  Object.defineProperty(headerInner, 'scrollWidth', { configurable: true, get: () => metrics.innerScrollW });
  Object.defineProperty(headerStart, 'clientWidth', { configurable: true, get: () => metrics.startClientW });
  Object.defineProperty(headerStart, 'scrollWidth', { configurable: true, get: () => metrics.startScrollW });
  Object.defineProperty(mainNav, 'clientWidth', { configurable: true, get: () => metrics.navClientW });
  Object.defineProperty(mainNav, 'scrollWidth', { configurable: true, get: () => metrics.navScrollW });

  lastNavLink.getBoundingClientRect = () => ({
    left: metrics.lastNavRight - 80,
    right: metrics.lastNavRight,
    width: 80,
    height: 36,
    top: 14,
    bottom: 50,
  });
  headerRight.getBoundingClientRect = () => ({
    left: metrics.rightLeft,
    right: metrics.rightLeft + 300,
    width: 300,
    height: 36,
    top: 14,
    bottom: 50,
  });

  const resizeObservers = [];
  w.ResizeObserver = class {
    constructor(cb) {
      this.cb = cb;
      this.targets = [];
      resizeObservers.push(this);
    }
    observe(target) {
      this.targets.push(target);
    }
    trigger() {
      this.cb(this.targets.map((target) => ({ target })));
    }
  };
  w.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  w.cancelAnimationFrame = (id) => clearTimeout(id);

  // Scenario 1: overflowing scrollWidth triggers collapse immediately on init
  metrics.navClientW = 400;
  metrics.navScrollW = 480;
  w.eval(slice);
  assert.equal(resizeObservers.length, 1);
  assert.deepEqual(resizeObservers[0].targets, [headerInner], 'ResizeObserver observes only .header-inner');
  assert.equal(header.classList.contains('is-nav-collapsed'), true);

  await new Promise((r) => setTimeout(r, 10));
  assert.equal(header.classList.contains('is-nav-measuring'), false);

  // Open mobile drawer while collapsed, then shrink slightly: anti-thrash keeps collapsed
  toggle.click();
  assert.equal(sheet.classList.contains('is-open'), true);
  assert.equal(doc.body.style.overflow, 'hidden');
  metrics.innerClientW = 1140;
  resizeObservers[0].trigger();
  assert.equal(header.classList.contains('is-nav-collapsed'), true);
  assert.equal(sheet.classList.contains('is-open'), true);

  // Scenario 2: expand header so links fit -> uncollapses and closes open drawer
  metrics.innerClientW = 1280;
  metrics.navClientW = 440;
  metrics.navScrollW = 440;
  metrics.lastNavRight = 800;
  metrics.rightLeft = 840;
  resizeObservers[0].trigger();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(header.classList.contains('is-nav-collapsed'), false);
  assert.equal(sheet.classList.contains('is-open'), false);
  assert.equal(sheet.hidden, true);
  assert.equal(doc.body.style.overflow, '');

  // Scenario 3: rect collision (gap < 12px) collapses even when scrollWidth == clientWidth
  metrics.lastNavRight = 835;
  metrics.rightLeft = 840;
  metrics.innerClientW = 1260;
  resizeObservers[0].trigger();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(header.classList.contains('is-nav-collapsed'), true);

  // Scenario 4: switching to classic UI clears collapse state
  doc.documentElement.setAttribute('data-ui', 'classic');
  w.dispatchEvent(new w.CustomEvent('rn:uichange', { detail: { ui: 'classic' } }));
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(header.classList.contains('is-nav-collapsed'), false);

  // Restore tech UI and fitting geometry, then simulate lang change & async sponsorToggle mount
  doc.documentElement.setAttribute('data-ui', 'tech');
  metrics.lastNavRight = 800;
  metrics.rightLeft = 840;
  w.dispatchEvent(new w.CustomEvent('rn:uichange', { detail: { ui: 'tech' } }));
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(header.classList.contains('is-nav-collapsed'), false);

  // Appending #sponsorToggle shifts .header-right left edge within 12px of Discovery
  metrics.lastNavRight = 832;
  const sponsorBtn = doc.createElement('button');
  sponsorBtn.id = 'sponsorToggle';
  headerRight.appendChild(sponsorBtn);
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(header.classList.contains('is-nav-collapsed'), true);

  // Changing html[lang] re-evaluates collapse state
  metrics.lastNavRight = 760;
  doc.documentElement.setAttribute('lang', 'zh-CN');
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(header.classList.contains('is-nav-collapsed'), false);

  dom.window.close();
});
