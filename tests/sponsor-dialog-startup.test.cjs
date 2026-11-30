const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const DOCS_DIR = resolve(__dirname, '../docs');
const indexHtml = readFileSync(resolve(DOCS_DIR, 'index.html'), 'utf8');
const sponsorSource = readFileSync(resolve(DOCS_DIR, 'sponsor.js'), 'utf8');
const homeI18nSource = readFileSync(resolve(DOCS_DIR, 'home-i18n.js'), 'utf8');
const mainSource = readFileSync(resolve(DOCS_DIR, 'main.js'), 'utf8');

function createSponsorDom(options = {}) {
  const dom = new JSDOM(indexHtml, {
    url: 'https://imchong.github.io/Robotics_Notebooks/index.html',
    runScripts: 'outside-only',
  });
  const w = dom.window;
  let showModalCalls = 0;
  let closeCalls = 0;

  if (options.mockNativeDialog !== false) {
    Object.defineProperty(w.HTMLDialogElement.prototype, 'open', {
      configurable: true,
      get() {
        return this.hasAttribute('open');
      },
    });
    w.HTMLDialogElement.prototype.showModal = function () {
      showModalCalls += 1;
      this.setAttribute('open', '');
    };
    w.HTMLDialogElement.prototype.close = function () {
      closeCalls += 1;
      this.removeAttribute('open');
      this.dispatchEvent(new w.Event('close'));
    };
  }

  return {
    dom,
    w,
    getCounts: () => ({ showModalCalls, closeCalls }),
  };
}

function flushMicrotasks() {
  return new Promise((resolveFn) => setImmediate(resolveFn));
}

test('sponsor.js does not mount #sponsorDialog on startup and mounts lazily with QR src on toggle click', () => {
  const { dom, w, getCounts } = createSponsorDom();
  w.eval(sponsorSource);

  const toggle = w.document.getElementById('sponsorToggle');
  assert.ok(toggle, '#sponsorToggle mounted');
  assert.ok(w.document.querySelector('.header-right #sponsorToggle'), '#sponsorToggle inside .header-right');
  assert.equal(w.document.getElementById('sponsorDialog'), null, '#sponsorDialog must not exist before click');

  toggle.click();

  const dialog = w.document.getElementById('sponsorDialog');
  assert.ok(dialog, '#sponsorDialog lazily created on click');
  assert.equal(dialog.tagName, 'DIALOG');
  assert.equal(dialog.className, 'sponsor-dialog');
  assert.equal(dialog.getAttribute('closedby'), 'any');
  assert.equal(dialog.hidden, false);
  assert.equal(dialog.open, true);
  assert.equal(getCounts().showModalCalls, 1);

  const qr = dialog.querySelector('.sponsor-qr');
  assert.ok(qr);
  assert.equal(qr.getAttribute('src'), 'https://imchong.github.io/Robotics_Notebooks/sponsor/wechat-pay.png');
  dom.window.close();
});

test('syncClosedHidden hides immediately without animations and waits for running exit animations safely', async () => {
  const { dom, w } = createSponsorDom();
  w.eval(sponsorSource);

  const toggle = w.document.getElementById('sponsorToggle');
  toggle.click();
  const dialog = w.document.getElementById('sponsorDialog');
  const closeBtn = dialog.querySelector('.sponsor-dialog-close');

  // 1. No running animations -> hidden becomes true immediately on close
  closeBtn.click();
  assert.equal(dialog.open, false);
  assert.equal(dialog.hidden, true);

  // 2. Running animation -> hidden stays false until animation finishes
  let finishFirst;
  let activeAnims = [];
  dialog.getAnimations = () => activeAnims;
  toggle.click();
  assert.equal(dialog.hidden, false);
  activeAnims = [{ finished: new Promise((r) => { finishFirst = r; }) }];
  closeBtn.click();
  assert.equal(dialog.open, false);
  assert.equal(dialog.hidden, false, 'keeps dialog visible while exit transition runs');
  activeAnims = [];
  finishFirst();
  await flushMicrotasks();
  assert.equal(dialog.hidden, true, 'sets hidden = true once exit transition finishes');

  // 3. Reopening before the exit animation finishes prevents hiding the reopened dialog
  let finishSecond;
  toggle.click();
  activeAnims = [{ finished: new Promise((r) => { finishSecond = r; }) }];
  closeBtn.click();
  assert.equal(dialog.hidden, false);
  toggle.click();
  assert.equal(dialog.open, true);
  activeAnims = [];
  finishSecond();
  await flushMicrotasks();
  assert.equal(dialog.open, true);
  assert.equal(dialog.hidden, false, 'reopened dialog stays visible after old animation settles');

  dom.window.close();
});

test('light-dismiss fallback closes only when both pointerdown and pointerup are outside dialog rect', () => {
  const { dom, w } = createSponsorDom();
  w.eval(sponsorSource);

  const toggle = w.document.getElementById('sponsorToggle');
  toggle.click();
  const dialog = w.document.getElementById('sponsorDialog');
  assert.equal('closedBy' in dialog, false);

  dialog.getBoundingClientRect = () => ({ left: 100, right: 440, top: 100, bottom: 520, width: 340, height: 420 });

  // Inside pointerdown -> outside pointerup must NOT close
  dialog.dispatchEvent(new w.MouseEvent('pointerdown', { bubbles: true, clientX: 200, clientY: 200 }));
  dialog.dispatchEvent(new w.MouseEvent('pointerup', { bubbles: true, clientX: 20, clientY: 20 }));
  assert.equal(dialog.open, true, 'drag from inside to outside must not dismiss');

  // Outside pointerdown -> outside pointerup closes
  dialog.dispatchEvent(new w.MouseEvent('pointerdown', { bubbles: true, clientX: 20, clientY: 20 }));
  dialog.dispatchEvent(new w.MouseEvent('pointerup', { bubbles: true, clientX: 24, clientY: 24 }));
  assert.equal(dialog.open, false);
  assert.equal(dialog.hidden, true);

  dom.window.close();
});

test('home-i18n.js translates lazy-mounted sponsor toggle and dialog via rn:i18n-refresh', () => {
  const { dom, w } = createSponsorDom();
  w.eval(homeI18nSource);
  w.document.getElementById('homeLanguageToggle').click();

  w.eval(sponsorSource);
  const toggle = w.document.getElementById('sponsorToggle');
  assert.equal(toggle.getAttribute('aria-label'), 'Support my work');
  assert.equal(toggle.getAttribute('title'), 'Support my work');

  toggle.click();
  const dialog = w.document.getElementById('sponsorDialog');
  assert.equal(dialog.querySelector('#sponsorDialogTitle').textContent, 'Support my work');
  assert.equal(dialog.querySelector('.sponsor-dialog-hint').textContent, 'Scan with WeChat to support the author');
  assert.equal(dialog.querySelector('.sponsor-dialog-close').textContent, 'Close');
  assert.equal(dialog.querySelector('.sponsor-qr').getAttribute('alt'), 'WeChat payment QR code');

  // Toggling back to Chinese restores Chinese copy
  w.document.getElementById('homeLanguageToggle').click();
  assert.equal(toggle.getAttribute('aria-label'), '赞助我');
  assert.equal(dialog.querySelector('#sponsorDialogTitle').textContent, '赞助我');
  assert.equal(dialog.querySelector('.sponsor-dialog-close').textContent, '关闭');

  dom.window.close();
});

test('main.js initializes mapEl and mermaidLightboxEl with hidden = true and hides closed dialogs', () => {
  assert.match(mainSource, /var mapEl\s*=\s*document\.createElement\('dialog'\)[\s\S]*?mapEl\.hidden\s*=\s*true;/);
  assert.match(mainSource, /mermaidLightboxEl\s*=\s*document\.createElement\('dialog'\)[\s\S]*?mermaidLightboxEl\.hidden\s*=\s*true;/);
  assert.match(mainSource, /function hideClosedDialog\(/);
  assert.match(mainSource, /hideClosedDialog\(mermaidLightboxEl\)/);
  assert.match(mainSource, /hideClosedDialog\(mapEl\)/);
});
