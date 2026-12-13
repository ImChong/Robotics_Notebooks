const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM, VirtualConsole } = require('jsdom');

const readDoc = (file) => readFileSync(resolve(__dirname, '../docs', file), 'utf8');

const BODY_URL = `exports/page-content/${'a'.repeat(64)}.json`;

function buildMockCatalog() {
  return {
    version: 'v1',
    content_mode: 'per-page-v1',
    pages: {
      roadmap_pages: {
        'roadmap-depth-vla': {
          id: 'roadmap-depth-vla',
          title: '视觉-语言-动作模型（VLA）',
          path: 'roadmap/depth-vla.md',
          updated: '2026-12-13',
          summary: '任务级语义与动作生成纵深路线。',
          stages: [
            {
              id: 'stage-0',
              title: '具身基础模型全景',
              heading: 'Stage 0 具身基础模型全景',
              related_items: ['concept-vla', 'paper-rt2'],
            },
            {
              id: 'stage-1',
              title: '模仿学习策略基座',
              heading: 'Stage 1 模仿学习策略基座',
              related_items: ['method-act', 'method-dp'],
            },
          ],
        },
      },
      detail_pages: {
        'roadmap-depth-vla': {
          id: 'roadmap-depth-vla',
          type: 'roadmap_page',
          title: '视觉-语言-动作模型（VLA）',
          path: 'roadmap/depth-vla.md',
          updated: '2026-12-13',
          summary: '任务级语义与动作生成纵深路线。',
          content_url: BODY_URL,
          health_score: 3,
        },
        'concept-vla': {
          id: 'concept-vla',
          type: 'concept',
          title: 'Vision-Language-Action (VLA)',
          path: 'wiki/concepts/vla.md',
          updated: '2026-12-10',
          summary: '将视觉-语言理解直接映射到连续或离散机器人动作的策略范式。',
          health_score: 3,
        },
        'paper-rt2': {
          id: 'paper-rt2',
          type: 'entity_page',
          title: 'RT-2（Vision-Language-Action）',
          path: 'wiki/entities/paper-rt2.md',
          updated: '2026-12-09',
          summary: '把互联网规模 VLM 微调为机器人动作 token 输出。',
          health_score: 3,
          has_repo: false,
        },
        'method-act': {
          id: 'method-act',
          type: 'method',
          title: 'Action Chunking with Transformers (ACT)',
          path: 'wiki/methods/act.md',
          updated: '2026-12-08',
          summary: '通过动作分块与 CVAE 解码双臂精细操作轨迹。',
          health_score: 3,
          has_repo: true,
        },
        'method-dp': {
          id: 'method-dp',
          type: 'method',
          title: 'Diffusion Policy',
          path: 'wiki/methods/diffusion-policy.md',
          updated: '2026-12-07',
          summary: '以条件去噪扩散过程建模多峰动作分布。',
          health_score: 3,
          has_repo: true,
        },
        'plain-ref': {
          id: 'plain-ref',
          type: 'concept',
          title: 'Transformer',
          path: 'wiki/concepts/transformer.md',
          updated: '2026-12-01',
          summary: '自注意力序列建模基础架构。',
          health_score: 3,
        },
      },
      page_aliases: {},
    },
  };
}

function buildMockBody() {
  return {
    version: 'v1',
    id: 'roadmap-depth-vla',
    content_markdown: [
      '## Stage 0 具身基础模型全景',
      '',
      '### 推荐读什么',
      '',
      '- [VLA 概念](../wiki/concepts/vla.md)',
      '- [RT-2](../wiki/entities/paper-rt2.md)',
      '- [普通内链说明](../wiki/concepts/transformer.md) — 带说明的列表条目应保留',
      '',
      '正文普通段落内链 [Transformer](../wiki/concepts/transformer.md)。',
      '',
      '## Stage 1 模仿学习策略基座',
      '',
      '### 推荐读什么',
      '',
      '- [ACT](../wiki/methods/act.md)',
      '- [Diffusion Policy](../wiki/methods/diffusion-policy.md)',
    ].join('\n'),
  };
}

function buildMockGraph() {
  return {
    communities: [
      { id: 'community-vla', label: '视觉动作（VLA）社区', size: 12 },
    ],
    nodes: [
      { id: 'wiki/concepts/vla.md', detail_id: 'concept-vla', type: 'concept', community: 'community-vla', updated: '2026-12-10', health_score: 3 },
      { id: 'wiki/entities/paper-rt2.md', detail_id: 'paper-rt2', type: 'entity', community: 'community-vla', updated: '2026-12-09', health_score: 3 },
      { id: 'wiki/methods/act.md', detail_id: 'method-act', type: 'method', community: 'community-vla', updated: '2026-12-08', health_score: 3 },
      { id: 'wiki/methods/diffusion-policy.md', detail_id: 'method-dp', type: 'method', community: 'community-vla', updated: '2026-12-07', health_score: 3 },
    ],
    edges: [
      { source: 'wiki/concepts/vla.md', target: 'wiki/entities/paper-rt2.md' },
      { source: 'wiki/methods/act.md', target: 'wiki/methods/diffusion-policy.md' },
    ],
  };
}

async function flushMicrotasks(rounds = 8) {
  for (let i = 0; i < rounds; i += 1) {
    await new Promise(setImmediate);
  }
}

async function mountRoadmapPage(opts = {}) {
  const virtualConsole = new VirtualConsole();
  const navigationAttempts = [];
  virtualConsole.on('jsdomError', (err) => {
    if (err && /Not implemented: navigation/i.test(err.message)) {
      navigationAttempts.push(err.message);
      return;
    }
    throw err;
  });

  const dom = new JSDOM(readDoc('roadmap.html'), {
    url: 'https://example.test/roadmap.html?id=roadmap-depth-vla',
    runScripts: 'outside-only',
    virtualConsole,
  });
  const w = dom.window;

  const hoverNone = Boolean(opts.hoverNone);
  const pointerCoarse = Boolean(opts.pointerCoarse);
  w.matchMedia = (query) => {
    let matches = false;
    if (query === '(hover: none) and (pointer: coarse)') {
      matches = hoverNone && pointerCoarse;
    } else if (query === '(hover: none)') {
      matches = hoverNone;
    } else if (query === '(pointer: coarse)') {
      matches = pointerCoarse;
    }
    return {
      matches,
      media: query,
      addEventListener() {},
      removeEventListener() {},
    };
  };
  w.ResizeObserver = class {
    observe() {}
    disconnect() {}
  };
  w.IntersectionObserver = class {
    observe() {}
    disconnect() {}
  };
  w.AbortSignal = AbortSignal;
  w.scrollTo = () => {};
  w.HTMLElement.prototype.scrollIntoView = () => {};
  w.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  w.cancelAnimationFrame = (id) => clearTimeout(id);

  let resolveGraph;
  const graphPromise = opts.deferGraph
    ? new Promise((r) => { resolveGraph = r; })
    : Promise.resolve(buildMockGraph());

  w.fetch = async (url) => {
    if (url === 'exports/site-catalog-v1.json') {
      return { ok: true, status: 200, json: async () => buildMockCatalog() };
    }
    if (url === BODY_URL) {
      return { ok: true, status: 200, json: async () => buildMockBody() };
    }
    if (url === 'exports/link-graph.json') {
      const data = await graphPromise;
      return { ok: true, status: 200, json: async () => data };
    }
    return { ok: false, status: 404, json: async () => ({}) };
  };

  for (const file of [
    'ui-icons.js',
    'wiki-type-labels.js',
    'graph-tooltip.js',
    'depth-filters.js',
    'html-sanitizer.js',
    'main.js',
  ]) {
    w.eval(readDoc(file));
  }

  await flushMicrotasks();

  return {
    dom,
    w,
    d: w.document,
    navigationAttempts,
    resolveGraph: () => {
      if (resolveGraph) resolveGraph(buildMockGraph());
    },
  };
}

function dispatchPointerTap(w, el) {
  const PointerCtor = w.PointerEvent || w.MouseEvent;
  el.dispatchEvent(new PointerCtor('pointerdown', {
    bubbles: true,
    cancelable: true,
    pointerType: 'touch',
    button: 0,
    clientX: 40,
    clientY: 40,
  }));
  el.dispatchEvent(new PointerCtor('pointerup', {
    bubbles: true,
    cancelable: true,
    pointerType: 'touch',
    button: 0,
    clientX: 40,
    clientY: 40,
  }));
  const clickEv = new w.MouseEvent('click', {
    bubbles: true,
    cancelable: true,
    view: w,
    detail: 1,
    clientX: 40,
    clientY: 40,
  });
  Object.defineProperty(clickEv, 'pointerType', { value: 'touch' });
  const notCanceled = el.dispatchEvent(clickEv);
  return { clickEv, notCanceled };
}

test('mobile coarse+no-hover: tapping Stage 0, lazy Stage 1, overview dialog, and embedded stage nodes opens pinned tooltip without navigating', async (t) => {
  const env = await mountRoadmapPage({ hoverNone: true, pointerCoarse: true, deferGraph: true });
  t.after(() => env.dom.window.close());
  const { w, d } = env;
  const tip = d.getElementById('detail-inline-link-tooltip');
  assert.ok(tip, 'tooltip element exists');

  // 1. Stage 0 节点点击弹出固定浮窗并阻止跳转，同步点亮树链
  const stage0Node = d.querySelector('#roadmapKnowledgeMapTree .roadmap-ltree-panel[data-stage="0"] a.roadmap-ltree-node[data-wiki-id="concept-vla"]');
  assert.ok(stage0Node, 'Stage 0 node mounted with data-wiki-id');
  const tap0 = dispatchPointerTap(w, stage0Node);
  assert.equal(tap0.notCanceled, false, 'Stage 0 node tap calls preventDefault');
  assert.equal(tip.classList.contains('hidden'), false, 'tooltip visible after tapping Stage 0 node');
  assert.equal(tip.classList.contains('tt-pinned'), true, 'tooltip pinned on mobile');
  assert.ok(tip.querySelector('.tt-title').textContent.includes('Vision-Language-Action (VLA)'));
  assert.equal(tip.querySelector('.tt-link').getAttribute('href'), 'detail.html?id=concept-vla');
  assert.equal(stage0Node.closest('.roadmap-ltree-tree').classList.contains('is-tracing'), true);
  assert.equal(stage0Node.classList.contains('is-path'), true);

  // 图谱异步完成后自动刷新当前仍固定的浮窗元数据（如社区徽标）
  assert.equal(tip.querySelector('.tt-communities'), null, 'no community badge before link-graph resolves');
  env.resolveGraph();
  await flushMicrotasks();
  assert.ok(tip.querySelector('.tt-communities'), 'community badge hydrated after link-graph resolves');

  // 再次点击同一节点收起浮窗并清除树链高亮
  const tap0Again = dispatchPointerTap(w, stage0Node);
  assert.equal(tap0Again.notCanceled, false);
  assert.equal(tip.classList.contains('hidden'), true, 'second tap on same node hides tooltip');
  assert.equal(stage0Node.closest('.roadmap-ltree-tree').classList.contains('is-tracing'), false);

  // 2. 切换到懒挂载的 Stage 1：先弹 Stage 0 再切阶段会关闭旧浮窗；点 Stage 1 节点弹出浮窗且不跳转
  dispatchPointerTap(w, stage0Node);
  assert.equal(tip.classList.contains('hidden'), false);
  const stage1Tab = d.querySelector('#roadmapKnowledgeMapTree .roadmap-ltree-tab[data-stage="1"]');
  assert.ok(stage1Tab);
  stage1Tab.click();
  assert.equal(tip.classList.contains('hidden'), true, 'switching stage tab dismisses previous tooltip');

  const stage1Nodes = d.querySelectorAll('#roadmapKnowledgeMapTree .roadmap-ltree-panel[data-stage="1"] a.roadmap-ltree-node');
  assert.equal(stage1Nodes.length, 2, 'Stage 1 nodes lazy-mounted with data-wiki-id');
  const tap1a = dispatchPointerTap(w, stage1Nodes[0]);
  assert.equal(tap1a.notCanceled, false, 'lazy-mounted Stage 1 node tap calls preventDefault');
  assert.equal(tip.classList.contains('hidden'), false);
  assert.equal(tip.querySelector('.tt-link').getAttribute('href'), 'detail.html?id=method-act');

  // 带 pointerup + click 切换到另一个 Stage 1 节点：不得在 pointerup 时误关
  const tap1b = dispatchPointerTap(w, stage1Nodes[1]);
  assert.equal(tap1b.notCanceled, false);
  assert.equal(tip.classList.contains('hidden'), false, 'switching directly to sibling node keeps tooltip open');
  assert.equal(tip.querySelector('.tt-link').getAttribute('href'), 'detail.html?id=method-dp');

  // 按 Escape 关闭已固定浮窗
  d.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  assert.equal(tip.classList.contains('hidden'), true, 'Escape closes pinned tooltip');
  assert.equal(stage1Nodes[1].closest('.roadmap-ltree-tree').classList.contains('is-tracing'), false);

  // 3. 打开「全局总览」弹窗并点击懒挂载总览节点
  d.querySelector('.roadmap-ltree-overview-btn').click();
  const mapDialog = d.getElementById('roadmap-ltree-map');
  assert.ok(mapDialog, 'overview dialog mounted');
  assert.equal(tip.parentNode, mapDialog, 'tooltip moved inside open overview dialog');

  const ovNode = mapDialog.querySelector('.roadmap-ltree-ov a.roadmap-ltree-node[data-wiki-id="method-act"]');
  assert.ok(ovNode, 'overview node mounted with data-wiki-id');
  const tapOv = dispatchPointerTap(w, ovNode);
  assert.equal(tapOv.notCanceled, false, 'overview node tap calls preventDefault');
  assert.equal(tip.classList.contains('hidden'), false, 'overview node tap shows tooltip');
  assert.equal(ovNode.closest('.roadmap-ltree-ov').classList.contains('is-tracing'), true);

  // 点击浮窗内部非链接区域（标题）不误关浮窗
  const ttTitle = tip.querySelector('.tt-title');
  dispatchPointerTap(w, ttTitle);
  assert.equal(tip.classList.contains('hidden'), false, 'tapping inside tooltip inside overview dialog keeps tooltip open');

  // 关闭总览弹窗恢复 tooltip 归位并隐藏
  mapDialog.querySelector('[data-map-close]').click();
  assert.equal(tip.classList.contains('hidden'), true);
  assert.equal(tip.parentNode, d.body, 'tooltip restored to document.body after dialog closes');

  // 4. 正文 Stage 内嵌小树（.roadmap-stage-kmap）节点点击弹出浮窗，普通内链保留直接跳转
  const embeddedNode = d.querySelector('#roadmapContent .roadmap-stage-kmap a.roadmap-ltree-node[data-wiki-id="method-dp"]');
  assert.ok(embeddedNode, 'embedded body stage kmap node exists');
  const tapEmbed = dispatchPointerTap(w, embeddedNode);
  assert.equal(tapEmbed.notCanceled, false, 'embedded body kmap node tap calls preventDefault');
  assert.equal(tip.classList.contains('hidden'), false, 'embedded body kmap node tap shows tooltip');
  assert.equal(tip.querySelector('.tt-link').getAttribute('href'), 'detail.html?id=method-dp');
  assert.equal(embeddedNode.closest('.roadmap-ltree-tree').classList.contains('is-tracing'), true);

  // 点击正文空白处收起浮窗并清除小树高亮
  const plainPara = d.querySelector('#roadmapContent p');
  assert.ok(plainPara);
  dispatchPointerTap(w, plainPara);
  assert.equal(tip.classList.contains('hidden'), true, 'blank tap inside roadmapContent dismisses tooltip');
  assert.equal(embeddedNode.closest('.roadmap-ltree-tree').classList.contains('is-tracing'), false);

  // 正文普通内链仍然直接跳转（不被 preventDefault）
  const plainLink = d.querySelector('#roadmapContent p a[href="detail.html?id=plain-ref"]');
  assert.ok(plainLink, 'ordinary prose link exists');
  const tapPlain = dispatchPointerTap(w, plainLink);
  assert.equal(tapPlain.notCanceled, true, 'ordinary prose link keeps default navigation');

  // 点击浮窗内 .tt-link 才真正导航
  dispatchPointerTap(w, embeddedNode);
  const ttLink = tip.querySelector('.tt-link');
  assert.ok(ttLink);
  ttLink.dispatchEvent(new w.MouseEvent('click', { bubbles: true, cancelable: true }));
  assert.ok(env.navigationAttempts.length >= 1, 'clicking .tt-link triggers page navigation');
});

test('coarse-only mobile device (hover: hover, pointer: coarse) intercepts roadmap node taps cleanly', async (t) => {
  const env = await mountRoadmapPage({ hoverNone: false, pointerCoarse: true });
  t.after(() => env.dom.window.close());
  const { w, d } = env;
  const tip = d.getElementById('detail-inline-link-tooltip');

  const node = d.querySelector('#roadmapKnowledgeMapTree a.roadmap-ltree-node[data-wiki-id="paper-rt2"]');
  assert.ok(node);
  const res = dispatchPointerTap(w, node);
  assert.equal(res.notCanceled, false);
  assert.equal(tip.classList.contains('hidden'), false);
  assert.equal(tip.classList.contains('tt-pinned'), true);
  assert.equal(tip.querySelector('.tt-link').getAttribute('href'), 'detail.html?id=paper-rt2');
});

test('desktop fine-pointer mouse clicks and keyboard Enter still navigate directly; hybrid touch tap opens tooltip', async (t) => {
  const env = await mountRoadmapPage({ hoverNone: false, pointerCoarse: false });
  t.after(() => env.dom.window.close());
  const { w, d } = env;
  const tip = d.getElementById('detail-inline-link-tooltip');

  const stage0Node = d.querySelector('#roadmapKnowledgeMapTree a.roadmap-ltree-node[data-wiki-id="concept-vla"]');
  const mouseClick = new w.MouseEvent('click', { bubbles: true, cancelable: true, detail: 1 });
  assert.equal(stage0Node.dispatchEvent(mouseClick), true, 'desktop mouse click on Stage 0 node navigates directly');
  assert.equal(tip.classList.contains('hidden'), true);

  // 混合触屏：手指点按 Stage 1 节点拦截跳转并弹出浮窗
  d.querySelector('#roadmapKnowledgeMapTree .roadmap-ltree-tab[data-stage="1"]').click();
  const stage1Node = d.querySelector('#roadmapKnowledgeMapTree .roadmap-ltree-panel[data-stage="1"] a.roadmap-ltree-node[data-wiki-id="method-act"]');
  const touchRes = dispatchPointerTap(w, stage1Node);
  assert.equal(touchRes.notCanceled, false, 'hybrid touchscreen tap intercepts navigation');
  assert.equal(tip.classList.contains('hidden'), false);
  assert.equal(tip.classList.contains('tt-pinned'), true);

  // 触屏之后同一节点通过键盘 Enter（detail === 0）激活仍直接跳转
  const keyEnterClick = new w.MouseEvent('click', { bubbles: true, cancelable: true, detail: 0 });
  assert.equal(stage1Node.dispatchEvent(keyEnterClick), true, 'keyboard Enter activation still navigates directly');
});
