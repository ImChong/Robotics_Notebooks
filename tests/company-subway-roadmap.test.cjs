const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const readDoc = (file) => readFileSync(resolve(__dirname, '../docs', file), 'utf8');

function buildSampleOrg(overrides = {}) {
  return {
    lenses: { wam: '世界 / 动作模型', wbc: '强全身控制' },
    companies: [
      {
        key: 'sample-org',
        name: 'Sample Org',
        founded_year: 2024,
        lenses: ['wam', 'wbc'],
        summary: 'Sample summary',
        official: 'https://example.test/',
        routes: [
          { key: 'vla', title: 'VLA 基座主线' },
          { key: 'wbc', title: '全身运控' },
        ],
        nodes: [
          {
            node_key: 'm0',
            route: 'vla',
            parents: [],
            date: '2025-01',
            title: 'Model 0',
            track: 'VLA',
            desc: 'Base model',
            id: 'entity-m0',
            url: 'https://example.test/m0',
          },
          {
            node_key: 'm1',
            route: 'vla',
            parents: ['m0'],
            date: '2025-04',
            title: 'Model 1',
            track: 'VLA',
            desc: 'VLA v1',
            id: 'entity-m1',
            url: 'https://example.test/m1',
          },
          {
            node_key: 'c1',
            route: 'wbc',
            parents: ['m0'],
            date: '2026-02',
            title: 'Controller 1',
            track: '全身控制',
            desc: 'WBC controller',
            id: 'entity-c1',
            url: 'https://example.test/c1',
          },
          {
            node_key: 'c2',
            route: 'wbc',
            parents: ['c1', 'm1'],
            date: '',
            date_note: '持续维护',
            title: 'Continuous Runtime',
            track: '运行时',
            desc: 'Undated runtime',
            id: 'entity-c2',
            url: 'https://example.test/c2',
          },
        ],
        ...overrides,
      },
    ],
  };
}

async function mountSubway(payload, { mountId = 'companyRoadmapPage', query = '?id=sample-org', beforeEval } = {}) {
  const page = mountId === 'labRoadmapPage' ? 'lab.html' : 'company.html';
  const dom = new JSDOM(
    '<!DOCTYPE html><html lang="zh-CN"><head></head><body>' +
    `<main><div id="${mountId}" class="data-loading" aria-live="polite"></div></main>` +
    '<div id="detail-inline-link-tooltip" class="graph-hover-tooltip hidden" role="tooltip"></div>' +
    '</body></html>',
    { url: `https://example.test/${page}${query}`, runScripts: 'outside-only' },
  );
  const w = dom.window;
  w.fetch = async () => ({ ok: true, json: async () => payload });
  w.eval(readDoc('org-route-order.js'));
  if (typeof beforeEval === 'function') beforeEval(w);
  w.eval(readDoc('company-roadmap.js'));
  await new Promise(setImmediate);
  await new Promise(setImmediate);
  return dom;
}

test('subway roadmap renders lanes, monthly buckets, undated column, and lineage links', async () => {
  const dom = await mountSubway(buildSampleOrg());
  const d = dom.window.document;
  assert.ok(d.querySelector('.co-kmap-wrap'));
  assert.equal(d.querySelectorAll('.co-subway-lane-head').length, 2);
  const headers = [...d.querySelectorAll('.co-subway-time-hd')].map((el) => el.textContent);
  assert.deepEqual(headers, ['2025-01', '2025-04', '2026-02', '持续 / 未注明']);
  assert.equal(d.querySelector('.co-subway-time-hd.is-undated').textContent, '持续 / 未注明');
  assert.equal(d.querySelectorAll('.co-subway-node').length, 4);
  assert.match(d.getElementById('coSubwayMeta').textContent, /按月分列/);
  assert.match(d.querySelector('#co-node-c2 .co-node-lineage').textContent, /演进自：Controller 1 \+ Model 1/);
  assert.match(d.querySelector('#co-node-m0 .co-node-lineage').textContent, /后续迭代：Model 1 \/ Controller 1/);
  dom.window.close();
});

test('subway roadmap is omitted when nodes < 3 or routes are missing', async () => {
  const twoNodes = buildSampleOrg({
    nodes: buildSampleOrg().companies[0].nodes.slice(0, 2),
  });
  const dom1 = await mountSubway(twoNodes);
  assert.equal(dom1.window.document.querySelector('.co-kmap-wrap'), null);
  dom1.window.close();

  const noRoutes = buildSampleOrg({ routes: undefined });
  const dom2 = await mountSubway(noRoutes);
  assert.equal(dom2.window.document.querySelector('.co-kmap-wrap'), null);
  dom2.window.close();
});

test('subway roadmap automatically switches to YYYY Qn quarter buckets when unique dates > 11', async () => {
  const nodes = [];
  for (let m = 1; m <= 12; m++) {
    const mm = String(m).padStart(2, '0');
    nodes.push({
      node_key: `n${m}`,
      route: 'vla',
      parents: m > 1 ? [`n${m - 1}`] : [],
      date: `2025-${mm}`,
      title: `Node ${m}`,
      track: 'VLA',
      desc: `Desc ${m}`,
      id: `entity-n${m}`,
      url: `https://example.test/n${m}`,
    });
  }
  const dom = await mountSubway(buildSampleOrg({
    routes: [{ key: 'vla', title: 'VLA 主线' }],
    nodes,
  }));
  const d = dom.window.document;
  const headers = [...d.querySelectorAll('.co-subway-time-hd')].map((el) => el.textContent);
  assert.deepEqual(headers, ['2025 Q1', '2025 Q2', '2025 Q3', '2025 Q4']);
  assert.match(d.getElementById('coSubwayMeta').textContent, /按季度聚合/);
  dom.window.close();
});

test('clicking subway lane head filters both subway lanes and lower timeline cards + years', async () => {
  const dom = await mountSubway(buildSampleOrg());
  const d = dom.window.document;
  const wbcLaneBtn = d.querySelector('.co-subway-lane-head[data-route-key="wbc"]');
  wbcLaneBtn.click();

  assert.equal(wbcLaneBtn.getAttribute('aria-pressed'), 'true');
  assert.equal(d.querySelector('.co-subway-cell[data-route-key="vla"]').classList.contains('is-lane-dimmed'), true);
  assert.equal(d.querySelector('.co-subway-cell[data-route-key="wbc"]').classList.contains('is-lane-dimmed'), false);
  assert.equal(d.getElementById('co-node-m0').classList.contains('is-filtered-out'), true);
  assert.equal(d.getElementById('co-node-c1').classList.contains('is-filtered-out'), false);
  // 2025 年只有 vla 节点，应同步隐藏 2025 年份分隔；2026 保留
  assert.equal(d.querySelector('.co-year[data-year="2025"]').classList.contains('is-filtered-out'), true);
  assert.equal(d.querySelector('.co-year[data-year="2026"]').classList.contains('is-filtered-out'), false);
  assert.equal(d.getElementById('coTimelineFilterBar').hidden, false);

  // 点击时间轴清除按钮恢复
  d.getElementById('coTimelineFilterClear').click();
  assert.equal(wbcLaneBtn.getAttribute('aria-pressed'), 'false');
  assert.equal(d.getElementById('co-node-m0').classList.contains('is-filtered-out'), false);
  assert.equal(d.querySelector('.co-year[data-year="2025"]').classList.contains('is-filtered-out'), false);
  assert.equal(d.getElementById('coTimelineFilterBar').hidden, true);
  dom.window.close();
});

test('clicking subway node clears conflicting route filter, awaits smooth scroll, flashes card, and focuses title with preventScroll', async () => {
  let scrollOptions = null;
  let resolveScroll = null;
  let focusCalls = [];
  const dom = await mountSubway(buildSampleOrg(), {
    beforeEval(w) {
      w.HTMLElement.prototype.scrollIntoView = function (opts) {
        scrollOptions = opts;
        return new w.Promise((res) => { resolveScroll = res; });
      };
    },
  });
  const d = dom.window.document;
  // 先筛选到 wbc，再点击被隐藏的 vla 节点 m1
  d.querySelector('.co-subway-lane-head[data-route-key="wbc"]').click();
  assert.equal(d.getElementById('co-node-m1').classList.contains('is-filtered-out'), true);

  const m1Li = d.getElementById('co-node-m1');
  const m1Card = m1Li.querySelector('.co-node-card');
  const m1Title = m1Li.querySelector('.co-node-title');
  m1Card.classList.add('scroll-reveal');
  m1Title.focus = function (opts) { focusCalls.push(opts); };

  d.querySelector('.co-subway-node[data-node-key="m1"]').click();
  // 筛选应立即解除，scroll-reveal 应清除，但 is-flash 必须等滚动完成后再触发
  assert.equal(m1Li.classList.contains('is-filtered-out'), false);
  assert.equal(m1Card.classList.contains('scroll-reveal'), false);
  assert.equal(scrollOptions.behavior, 'smooth');
  assert.equal(scrollOptions.block, 'center');
  assert.equal(m1Card.classList.contains('is-flash'), false);
  assert.equal(focusCalls.length, 0);

  resolveScroll();
  await new Promise(setImmediate);
  await new Promise(setImmediate);
  assert.equal(m1Card.classList.contains('is-flash'), true);
  assert.equal(focusCalls.length, 1);
  assert.equal(focusCalls[0].preventScroll, true);
  dom.window.close();
});

test('hovering subway node traces full ancestor+descendant chain and main.js extracts data-preview-node-id', async () => {
  const dom = await mountSubway(buildSampleOrg());
  const w = dom.window;
  const d = w.document;
  const wrap = d.querySelector('#coSubwayMapWrap .co-subway-wrap');
  const m1 = d.querySelector('.co-subway-node[data-node-key="m1"]');

  m1.dispatchEvent(new w.MouseEvent('mouseover', { bubbles: true }));
  assert.equal(wrap.classList.contains('is-tracing'), true);
  assert.equal(d.querySelector('.co-subway-node[data-node-key="m0"]').classList.contains('is-path'), true);
  assert.equal(d.querySelector('.co-subway-node[data-node-key="m1"]').classList.contains('is-path'), true);
  assert.equal(d.querySelector('.co-subway-node[data-node-key="c2"]').classList.contains('is-path'), true);
  assert.equal(d.querySelector('.co-subway-node[data-node-key="c1"]').classList.contains('is-path'), false);

  wrap.dispatchEvent(new w.MouseEvent('mouseleave', { bubbles: false }));
  assert.equal(wrap.classList.contains('is-tracing'), false);

  // 验证 main.js 的 extractNodeLinkId 支持 data-preview-node-id
  const mainSrc = readDoc('main.js');
  assert.match(mainSrc, /anchor\.getAttribute\('data-preview-node-id'\)/);
  assert.equal(m1.getAttribute('data-preview-node-id'), 'entity-m1');
  dom.window.close();
});

test('expand modal uses native dialog closedby="any", reparents tooltip, and restores it on close', async () => {
  let showModalCalls = 0;
  let closeCalls = 0;
  const dom = await mountSubway(buildSampleOrg(), {
    beforeEval(w) {
      w.HTMLDialogElement.prototype.showModal = function () {
        showModalCalls++;
        this.setAttribute('open', '');
      };
      w.HTMLDialogElement.prototype.close = function () {
        closeCalls++;
        this.removeAttribute('open');
        this.dispatchEvent(new w.Event('close'));
      };
    },
  });
  const d = dom.window.document;
  const tip = d.getElementById('detail-inline-link-tooltip');
  assert.equal(tip.parentNode, d.body);

  d.getElementById('coSubwayExpandBtn').click();
  const modal = d.getElementById('co-subway-modal');
  assert.ok(modal);
  assert.equal(showModalCalls, 1);
  assert.equal(modal.getAttribute('closedby'), 'any');
  assert.equal(modal.getAttribute('role'), null);
  assert.equal(modal.getAttribute('aria-modal'), null);
  assert.ok(modal.querySelector('h1#co-subway-modal-title'));
  assert.equal(tip.parentNode, modal);

  modal.querySelector('.roadmap-ltree-map-close').click();
  assert.equal(closeCalls, 1);
  assert.equal(tip.parentNode, d.body);
  assert.equal(modal.hidden, true);
  dom.window.close();
});

test('subway roadmap renders immediately before RNLinkGraph settles and hydrates health bars later', async () => {
  let resolveGraph;
  const dom = await mountSubway(buildSampleOrg(), {
    beforeEval(w) {
      w.eval(readDoc('graph-tooltip.js'));
      w.RNNodeHealth = {
        renderMeta: (node) => (typeof node?.health_score === 'number'
          ? `<span class="node-health node-health--${node.health_score}"><i></i></span>`
          : ''),
      };
      w.RNLinkGraph = { ensure: () => new w.Promise((res) => { resolveGraph = res; }) };
    },
  });
  const d = dom.window.document;
  const subwayNode = d.querySelector('.co-subway-node[data-node-key="m0"]');
  assert.ok(subwayNode);
  assert.equal(subwayNode.querySelector('.co-subway-node-health'), null);

  dom.window.RNGraphTooltip.setGraphData({
    nodes: [{ id: 'wiki/m0.md', detail_id: 'entity-m0', updated: '2026-11-01', health_score: 3 }],
    communities: [],
  });
  resolveGraph({});
  await new Promise(setImmediate);
  await new Promise(setImmediate);
  assert.ok(subwayNode.querySelector('.co-subway-node-health .node-health--3'));
  dom.window.close();
});

test('subway sticky label column z-index stays above tracing nodes and uses inset-inline-start + scroll-padding', () => {
  const css = readDoc('style.css');
  const getRuleBlock = (selector) => {
    const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const re = new RegExp(`^${escaped}\\s*\\{([^}]*)\\}`, 'm');
    const match = css.match(re);
    assert.ok(match, `Missing CSS rule for ${selector}`);
    return match[1];
  };
  const getZIndex = (selector) => {
    const block = getRuleBlock(selector);
    const match = block.match(/z-index\s*:\s*(\d+)/);
    assert.ok(match, `Missing z-index in ${selector}`);
    return Number(match[1]);
  };

  const zEdges = getZIndex('.co-subway-edges');
  const zNode = getZIndex('.co-subway-node');
  const zTracingNode = getZIndex('.co-subway-wrap.is-tracing .co-subway-node.is-path');
  const zLaneHead = getZIndex('.co-subway-lane-head');
  const zCorner = getZIndex('.co-subway-corner');

  assert.ok(zEdges < zNode, `expected edges (${zEdges}) < node (${zNode})`);
  assert.ok(zNode < zTracingNode, `expected node (${zNode}) < tracing path node (${zTracingNode})`);
  assert.ok(zTracingNode < zLaneHead, `expected tracing path node (${zTracingNode}) < lane head (${zLaneHead})`);
  assert.ok(zLaneHead < zCorner, `expected lane head (${zLaneHead}) < corner (${zCorner})`);

  const laneHeadBlock = getRuleBlock('.co-subway-lane-head');
  assert.match(laneHeadBlock, /position\s*:\s*sticky/);
  assert.match(laneHeadBlock, /inset-inline-start\s*:\s*0/);

  const cornerBlock = getRuleBlock('.co-subway-corner');
  assert.match(cornerBlock, /position\s*:\s*sticky/);
  assert.match(cornerBlock, /inset-inline-start\s*:\s*0/);

  const scrollBlock = getRuleBlock('.co-subway-scroll');
  assert.match(scrollBlock, /scroll-padding-inline-start\s*:\s*var\(--co-lane-w,\s*154px\)/);
});
