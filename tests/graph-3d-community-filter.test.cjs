const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');
const { JSDOM } = require('jsdom');

const graph3dSource = readFileSync(resolve(__dirname, '../docs/graph-3d.js'), 'utf8');
const graphPageSource = readFileSync(resolve(__dirname, '../docs/graph-page.js'), 'utf8');
const graphHtmlSource = readFileSync(resolve(__dirname, '../docs/graph.html'), 'utf8');

function createHarness(opts = {}) {
  const dom = new JSDOM('<!doctype html><html><body><div id="c3d"></div></body></html>', {
    url: 'https://example.test/graph.html?view=3d',
  });
  const w = dom.window;
  const container = w.document.getElementById('c3d');
  Object.defineProperty(container, 'clientWidth', { configurable: true, value: 1280 });
  Object.defineProperty(container, 'clientHeight', { configurable: true, value: 720 });

  const canvasEl = w.document.createElement('canvas');
  const forwardedWheels = [];
  canvasEl.addEventListener('wheel', (ev) => {
    forwardedWheels.push({
      deltaX: ev.deltaX,
      deltaY: ev.deltaY,
      deltaZ: ev.deltaZ,
      deltaMode: ev.deltaMode,
      clientX: ev.clientX,
      clientY: ev.clientY,
      bubbles: ev.bubbles,
      cancelable: ev.cancelable,
    });
  });

  const nodes = [
    { id: 'n1', label: 'N1', community: 'locomotion', x: -80, y: 10, z: 0 },
    { id: 'n2', label: 'N2', community: 'locomotion', x: -40, y: -10, z: 0 },
    { id: 'n3', label: 'N3', community: 'manipulation', x: 100, y: 20, z: 0 },
  ];
  let data = { nodes: [], links: [] };
  const camera = { fov: 50, position: { x: 0, y: 0, z: 500 }, layers: { enable() {} } };
  const controls = { target: { x: 0, y: 0, z: 0 }, addEventListener() {} };

  const graph = {
    camera: () => camera,
    controls: () => controls,
    renderer: () => ({ domElement: canvasEl, setPixelRatio() {}, info: { render: {} } }),
    scene: () => ({}),
    d3Force: () => null,
    getGraphBbox: () => null,
    graph2ScreenCoords: (x, y) => ({ x: 640 + x, y: 360 + y }),
    cameraPosition(position, target) {
      if (!position) return { ...camera.position, lookAt: controls.target };
      camera.position = position;
      controls.target = target;
      return this;
    },
    graphData(value) {
      if (!value) return data;
      data = value;
      return this;
    },
  };
  for (const method of [
    'width', 'height', 'backgroundColor', 'showNavInfo', 'warmupTicks', 'cooldownTicks',
    'cooldownTime', 'd3AlphaDecay', 'd3AlphaMin', 'd3VelocityDecay', 'nodeId', 'nodeRelSize',
    'nodeResolution', 'linkResolution', 'nodeColor', 'nodeVal', 'nodeOpacity', 'nodeVisibility',
    'linkColor', 'linkOpacity', 'linkWidth', 'linkPositionUpdate', 'linkVisibility', 'enableNodeDrag',
    'onNodeDrag', 'onNodeDragEnd', 'onNodeClick', 'onNodeHover', 'onBackgroundClick',
    'pauseAnimation', 'resumeAnimation', 'enablePointerInteraction', 'onEngineTick', 'onEngineStop',
    'd3ReheatSimulation',
  ]) {
    graph[method] = () => graph;
  }

  let focusedCommunityId = null;
  const communityClicks = [];
  const hoverCalls = [];
  let nodeLabelsVisible = Boolean(opts.nodeLabelsVisible);

  const windowObj = Object.assign(w, {
    devicePixelRatio: 1,
    ForceGraph3D: () => () => graph,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    setTimeout: (fn) => {
      if (opts.runTimeoutsSync) fn();
      return 1;
    },
    clearTimeout: () => {},
  });

  vm.runInNewContext(graph3dSource, {
    window: windowObj,
    document: w.document,
    performance,
    setTimeout: windowObj.setTimeout,
    clearTimeout: windowObj.clearTimeout,
    Set,
    Map,
    Math,
    Object,
    Array,
    Number,
    String,
    JSON,
    Float32Array,
  });

  const view = windowObj.RNGraph3D.create({
    container,
    nodes,
    edges: [],
    isDark: () => true,
    hasActiveFilter: () => Boolean(focusedCommunityId),
    getVisibleNodeIds: () => {
      if (!focusedCommunityId) return new Set(nodes.map((n) => n.id));
      return new Set(nodes.filter((n) => n.community === focusedCommunityId).map((n) => n.id));
    },
    areNodeLabelsVisible: () => nodeLabelsVisible,
    getRouteBadge: (d) => (d.id === 'n1' ? { index: 1, state: 'current' } : null),
    areCommunityLabelsVisible: () => true,
    getCommunityLabelDescriptors: () => [
      {
        id: 'locomotion',
        label: '运动控制',
        ariaLabel: '运动控制（Locomotion）',
        active: focusedCommunityId === 'locomotion',
        color: '#5ca4ff',
        textColor: '#ffffff',
        count: 2,
        fontSize: 14,
      },
      {
        id: 'manipulation',
        label: '灵巧操作',
        ariaLabel: '灵巧操作（Manipulation）',
        active: focusedCommunityId === 'manipulation',
        color: '#4ade80',
        textColor: '#0f172a',
        count: 1,
        fontSize: 11,
      },
    ],
    onNodeHover: (d, pointer) => {
      hoverCalls.push({ node: d, pointer });
    },
    onCommunityClick: opts.disableCommunityClick ? undefined : (cid, ev) => {
      communityClicks.push({ cid, ev });
      focusedCommunityId = focusedCommunityId === cid ? null : cid;
    },
  });

  view.show();

  return {
    dom,
    window: windowObj,
    document: w.document,
    container,
    canvasEl,
    forwardedWheels,
    view,
    communityClicks,
    hoverCalls,
    getFocusedCommunityId: () => focusedCommunityId,
    setFocusedCommunityId: (cid) => { focusedCommunityId = cid; },
    setNodeLabelsVisible: (v) => { nodeLabelsVisible = v; },
    cleanup: () => {
      view.destroy();
      w.close();
    },
  };
}

test('3D community labels render as interactive buttons when onCommunityClick is provided and isolate aria-hidden', () => {
  const h = createHarness({ nodeLabelsVisible: true });
  try {
    h.view.syncRouteBadges();
    h.view.syncLabels();

    const layer = h.container.querySelector('.graph-3d-labels');
    assert.ok(layer);
    assert.equal(layer.getAttribute('aria-hidden'), null);

    const buttons = Array.from(layer.querySelectorAll('button.graph-3d-community-label.is-clickable'));
    assert.equal(buttons.length, 2);
    assert.equal(buttons[0].type, 'button');
    assert.equal(buttons[0].getAttribute('data-community-id'), 'locomotion');
    assert.equal(buttons[0].getAttribute('aria-label'), '运动控制（Locomotion）');
    assert.equal(buttons[0].getAttribute('aria-pressed'), 'false');
    assert.equal(buttons[0].textContent, '运动控制');
    assert.equal(buttons[0].style.visibility, 'visible');

    const badge = layer.querySelector('.graph-3d-route-badge');
    assert.ok(badge);
    assert.equal(badge.getAttribute('aria-hidden'), 'true');
  } finally {
    h.cleanup();
  }
});

test('clicking a 3D community label stops propagation, clears hover, toggles filter state, and restores on second click', () => {
  const h = createHarness();
  try {
    let containerClicks = 0;
    h.container.addEventListener('click', () => { containerClicks += 1; });

    const locoBtn = h.container.querySelector('button[data-community-id="locomotion"]');
    const manipBtn = h.container.querySelector('button[data-community-id="manipulation"]');
    assert.ok(locoBtn && manipBtn);

    // Activate filter
    locoBtn.click();
    assert.equal(containerClicks, 0, 'click must not bubble to container');
    assert.deepEqual(h.communityClicks.map((c) => c.cid), ['locomotion']);
    assert.equal(h.hoverCalls.at(-1).node, null);
    assert.equal(h.getFocusedCommunityId(), 'locomotion');

    h.view.syncFilters();
    assert.equal(locoBtn.getAttribute('aria-pressed'), 'true');
    assert.equal(locoBtn.style.visibility, 'visible');
    assert.equal(manipBtn.getAttribute('aria-pressed'), 'false');
    assert.equal(manipBtn.style.visibility, 'hidden');

    // Second click clears filter
    locoBtn.click();
    assert.equal(containerClicks, 0);
    assert.equal(h.getFocusedCommunityId(), null);

    h.view.syncFilters();
    assert.equal(locoBtn.getAttribute('aria-pressed'), 'false');
    assert.equal(locoBtn.style.visibility, 'visible');
    assert.equal(manipBtn.style.visibility, 'visible');
  } finally {
    h.cleanup();
  }
});

test('clicking a 3D community label is ignored during timeline mode or when container is hidden', () => {
  const h = createHarness();
  try {
    const locoBtn = h.container.querySelector('button[data-community-id="locomotion"]');

    h.view.timelineBegin(['n1', 'n2', 'n3']);
    locoBtn.click();
    assert.equal(h.communityClicks.length, 0);

    h.view.timelineEnd();
    h.container.hidden = true;
    locoBtn.click();
    assert.equal(h.communityClicks.length, 0);

    h.container.hidden = false;
    locoBtn.click();
    assert.equal(h.communityClicks.length, 1);
  } finally {
    h.cleanup();
  }
});

test('pointerenter on 3D community label clears hover tooltip and wheel zooms WebGL canvas', () => {
  const h = createHarness();
  try {
    const locoBtn = h.container.querySelector('button[data-community-id="locomotion"]');

    locoBtn.dispatchEvent(new h.window.Event('pointerenter', { bubbles: false }));
    assert.equal(h.hoverCalls.length, 1);
    assert.equal(h.hoverCalls[0].node, null);

    const wheelEv = new h.window.WheelEvent('wheel', {
      deltaX: 0,
      deltaY: -120,
      deltaZ: 0,
      deltaMode: 0,
      clientX: 320,
      clientY: 240,
      bubbles: true,
      cancelable: true,
    });
    const dispatched = locoBtn.dispatchEvent(wheelEv);
    assert.equal(dispatched, false, 'wheel event is preventDefaulted on label button');
    assert.equal(h.forwardedWheels.length, 1);
    assert.equal(h.forwardedWheels[0].deltaY, -120);
    assert.equal(h.forwardedWheels[0].clientX, 320);
    assert.equal(h.forwardedWheels[0].clientY, 240);
  } finally {
    h.cleanup();
  }
});

test('3D community labels fall back to non-interactive aria-hidden div when onCommunityClick is omitted', () => {
  const h = createHarness({ disableCommunityClick: true });
  try {
    const layer = h.container.querySelector('.graph-3d-labels');
    const labels = Array.from(layer.querySelectorAll('.graph-3d-community-label'));
    assert.equal(labels.length, 2);
    assert.equal(labels[0].tagName, 'DIV');
    assert.equal(labels[0].classList.contains('is-clickable'), false);
    assert.equal(labels[0].getAttribute('aria-hidden'), 'true');
  } finally {
    h.cleanup();
  }
});

test('graph.html and graph-page.js wire 3D community click filter, hint toggle, and styles', () => {
  const hint3dMatch = graphHtmlSource.match(/<div id="graph-hint-3d"[\s\S]*?<\/div>/);
  assert.ok(hint3dMatch, '#graph-hint-3d exists in graph.html');
  const hint3dHtml = hint3dMatch[0];
  assert.match(hint3dHtml, /<span class="hint-desktop">[\s\S]*?<span class="community-filter-hint">[\s\S]*?点击社区标签筛选<\/span><\/span>/);
  assert.match(hint3dHtml, /<span class="hint-touch">[\s\S]*?<span class="community-filter-hint">[\s\S]*?轻触社区标签筛选<\/span><\/span>/);
  assert.match(graphHtmlSource, /\.graph-3d-community-label\.is-clickable/);
  assert.match(graphHtmlSource, /\.graph-3d-community-label\[aria-pressed="true"\]/);
  assert.match(graphHtmlSource, /\.graph-3d-community-label\.is-clickable:focus-visible/);

  assert.match(graphPageSource, /onCommunityClick:\s*toggleCommunityFocus/);
  assert.match(graphPageSource, /ariaLabel:\s*communityLabelMap\.get\(community\.id\)\s*\|\|\s*community\.id/);
  assert.match(graphPageSource, /active:\s*community\.id\s*===\s*focusedCommunityId/);
  assert.match(graphPageSource, /#graph-hint-2d \.community-filter-hint, #graph-hint-3d \.community-filter-hint/);
  assert.match(graphPageSource, /setCommunityFilterHintsHidden\(!hasVisibleFloatingCommunity\(\)\)/);
});
