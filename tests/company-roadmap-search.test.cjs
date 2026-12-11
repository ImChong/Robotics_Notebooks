const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const readDoc = (file) => readFileSync(resolve(__dirname, '../docs', file), 'utf8');

const SAMPLE_COMPANIES = {
  lenses: {
    wam: '世界 / 动作模型',
    humanoid: '通用人形整机',
    wbc: '强全身控制',
  },
  companies: [
    {
      key: 'nvidia',
      name: '英伟达（NVIDIA）',
      founded_year: 1993,
      lenses: ['humanoid', 'wbc'],
      summary: 'NVIDIA 平台路线',
      nodes: [
        { date: '2025-03', title: 'GR00T N1', track: '通用人形基础模型', desc: '双系统 VLA' },
      ],
    },
    {
      key: 'alibaba',
      name: '阿里巴巴（Alibaba）',
      founded_year: 1999,
      lenses: ['wam'],
      summary: '阿里巴巴多团队路线',
      nodes: [
        { date: '2019-05', title: 'MNN', track: '端侧推理引擎', desc: '轻量推理' },
        { date: '2026-10', title: 'RynnUnify', track: 'VLM + 生成统一 / BCPO', desc: '16B MoT' },
      ],
    },
    {
      key: 'unitree',
      name: '宇树（Unitree）',
      founded_year: 2016,
      lenses: ['humanoid', 'wbc'],
      summary: '宇树路线',
      nodes: [
        { date: '2024-05', title: 'G1', track: '人形整机', desc: 'G1 平台' },
      ],
    },
  ],
};

async function mountPage(mountId, payload, query = '') {
  const page = mountId === 'labRoadmapPage' ? 'lab.html' : 'company.html';
  const dom = new JSDOM(`<div id="${mountId}" class="data-loading" aria-live="polite"></div>`, {
    url: `https://example.test/${page}${query}`,
    runScripts: 'outside-only',
  });
  const w = dom.window;
  w.fetch = async () => ({ ok: true, json: async () => payload });
  w.eval(readDoc('org-route-order.js'));
  w.eval(readDoc('company-roadmap.js'));
  await new Promise(setImmediate);
  await new Promise(setImmediate);
  return dom;
}

test('company switcher exposes accessible search landmark, input hints, and removes mount aria-live', async () => {
  const dom = await mountPage('companyRoadmapPage', SAMPLE_COMPANIES, '?id=nvidia');
  const d = dom.window.document;
  const mount = d.getElementById('companyRoadmapPage');
  assert.equal(mount.getAttribute('aria-live'), null);
  assert.ok(mount.querySelector('.co-controls search.co-search'));

  const input = d.getElementById('coOrgSearch');
  const label = mount.querySelector('label[for="coOrgSearch"]');
  assert.ok(input);
  assert.ok(label && label.classList.contains('visually-hidden'));
  assert.equal(input.getAttribute('type'), 'search');
  assert.equal(input.getAttribute('autocomplete'), 'off');
  assert.equal(input.getAttribute('autocorrect'), 'off');
  assert.equal(input.getAttribute('autocapitalize'), 'none');
  assert.equal(input.getAttribute('spellcheck'), 'false');
  assert.equal(input.getAttribute('enterkeyhint'), 'search');

  const empty = d.getElementById('coOrgSearchEmpty');
  assert.ok(empty && empty.hidden && empty.getAttribute('role') === 'status');
  dom.window.close();
});

test('company search filters by name, key, node title/track, and multi-token AND, and Escape resets', async () => {
  const dom = await mountPage('companyRoadmapPage', SAMPLE_COMPANIES, '?id=nvidia');
  const w = dom.window;
  const d = w.document;
  const input = d.getElementById('coOrgSearch');
  const visibleKeys = () => [...d.querySelectorAll('.co-tab')]
    .filter((el) => !el.hidden)
    .map((el) => el.getAttribute('href'));

  const type = (value) => {
    input.value = value;
    input.dispatchEvent(new w.Event('input', { bubbles: true }));
  };

  // Match Chinese org name (active non-matching nvidia must hide during search)
  type('阿里');
  assert.deepEqual(visibleKeys(), ['company.html?id=alibaba']);

  // Match key
  type('nvidia');
  assert.deepEqual(visibleKeys(), ['company.html?id=nvidia']);

  // Match node title and node track
  type('RynnUnify');
  assert.deepEqual(visibleKeys(), ['company.html?id=alibaba']);
  type('端侧推理引擎');
  assert.deepEqual(visibleKeys(), ['company.html?id=alibaba']);
  type('GR00T');
  assert.deepEqual(visibleKeys(), ['company.html?id=nvidia']);

  // Multi-token AND across org + node
  type('alibaba rynn');
  assert.deepEqual(visibleKeys(), ['company.html?id=alibaba']);
  type('alibaba unitree');
  assert.deepEqual(visibleKeys(), []);
  assert.equal(d.querySelector('.co-tabs').hidden, true);
  assert.equal(d.getElementById('coOrgSearchEmpty').hidden, false);

  // Escape clears and restores chips
  input.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
  assert.equal(input.value, '');
  assert.equal(d.querySelector('.co-tabs').hidden, false);
  assert.equal(d.getElementById('coOrgSearchEmpty').hidden, true);
  assert.deepEqual(visibleKeys(), ['company.html?id=nvidia', 'company.html?id=alibaba', 'company.html?id=unitree']);
  dom.window.close();
});

test('company search coordinates with reading lens filters and differentiates cross-lens empty hint', async () => {
  const dom = await mountPage('companyRoadmapPage', SAMPLE_COMPANIES, '?id=nvidia');
  const w = dom.window;
  const d = w.document;
  const input = d.getElementById('coOrgSearch');
  const empty = d.getElementById('coOrgSearchEmpty');
  const wamBtn = d.querySelector('[data-lens="wam"]');
  const allBtn = d.querySelector('[data-lens=""]');

  // Lens-only filter keeps currently active nvidia visible even though nvidia is not wam
  wamBtn.click();
  const visibleAfterLens = [...d.querySelectorAll('.co-tab')]
    .filter((el) => !el.hidden)
    .map((el) => el.getAttribute('href'));
  assert.deepEqual(visibleAfterLens, ['company.html?id=nvidia', 'company.html?id=alibaba']);

  // Filtering text inside wam that only matches non-wam nvidia shows lens-specific empty guidance
  input.value = 'nvidia';
  input.dispatchEvent(new w.Event('input', { bubbles: true }));
  assert.equal(d.querySelector('.co-tabs').hidden, true);
  assert.equal(empty.hidden, false);
  assert.match(empty.textContent, /当前视角下未找到匹配的公司路线/);

  // Non-existent query shows generic empty hint
  input.value = 'does-not-exist-xyz';
  input.dispatchEvent(new w.Event('input', { bubbles: true }));
  assert.equal(empty.textContent, '未找到匹配的公司路线');

  // Switching back to 全部 with nvidia query finds nvidia again
  input.value = 'nvidia';
  allBtn.click();
  assert.equal(d.querySelector('.co-tabs').hidden, false);
  assert.equal(empty.hidden, true);
  assert.deepEqual(
    [...d.querySelectorAll('.co-tab')].filter((el) => !el.hidden).map((el) => el.getAttribute('href')),
    ['company.html?id=nvidia'],
  );
  dom.window.close();
});

test('IME-safe Enter jumps to first non-active match and ignores composing or keyCode 229', async () => {
  const dom = await mountPage('companyRoadmapPage', SAMPLE_COMPANIES, '?id=nvidia');
  const w = dom.window;
  const d = w.document;
  const input = d.getElementById('coOrgSearch');
  const clicked = [];
  d.querySelectorAll('.co-tab').forEach((chip) => {
    chip.addEventListener('click', (event) => {
      event.preventDefault();
      clicked.push(chip.getAttribute('href'));
    });
  });

  // Match non-active alibaba
  input.value = '阿里';
  input.dispatchEvent(new w.Event('input', { bubbles: true }));

  // IME composing must not navigate
  input.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Enter', isComposing: true, bubbles: true, cancelable: true }));
  const safari229 = new w.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true });
  Object.defineProperty(safari229, 'keyCode', { value: 229 });
  input.dispatchEvent(safari229);
  assert.deepEqual(clicked, []);

  // Plain Enter clicks first non-active visible match
  input.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
  assert.deepEqual(clicked, ['company.html?id=alibaba']);

  // When first visible match is already active, Enter does not re-click it
  clicked.length = 0;
  input.value = 'nvidia';
  input.dispatchEvent(new w.Event('input', { bubbles: true }));
  input.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
  assert.deepEqual(clicked, []);
  dom.window.close();
});

test('labRoadmapPage renders top search even without multi-lens filters', async () => {
  const labsPayload = {
    labs: [
      {
        key: 'eth-rsl',
        name: 'ETH RSL',
        founded_year: 2015,
        nodes: [{ date: '2016-10', title: 'ANYmal', track: '四足控制', desc: 'ANYmal' }],
      },
      {
        key: 'lecar',
        name: 'CMU LeCAR',
        founded_year: 2023,
        nodes: [{ date: '2024-03', title: 'HumanPlus', track: '人形全身遥操', desc: 'HumanPlus' }],
      },
    ],
  };
  const dom = await mountPage('labRoadmapPage', labsPayload, '?id=eth-rsl');
  const w = dom.window;
  const d = w.document;
  assert.equal(d.querySelector('.co-lens-filter'), null);
  const input = d.getElementById('coOrgSearch');
  assert.ok(input);

  input.value = 'humanplus';
  input.dispatchEvent(new w.Event('input', { bubbles: true }));
  const visible = [...d.querySelectorAll('.co-tab')].filter((el) => !el.hidden);
  assert.deepEqual(visible.map((el) => el.getAttribute('href')), ['lab.html?id=lecar']);
  dom.window.close();
});
