const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');
const { JSDOM } = require('jsdom');

const perspectiveApi = require('../docs/graph-perspective.js');
const graphHtml = readFileSync(resolve(__dirname, '../docs/graph.html'), 'utf8');
const graphPageJs = readFileSync(resolve(__dirname, '../docs/graph-page.js'), 'utf8');
const styleCss = readFileSync(resolve(__dirname, '../docs/style.css'), 'utf8');
const indexHtml = readFileSync(resolve(__dirname, '../docs/index.html'), 'utf8');
const miniGraphJs = readFileSync(resolve(__dirname, '../docs/mini-graph.js'), 'utf8');
const swSource = readFileSync(resolve(__dirname, '../docs/sw.js'), 'utf8');
const readDoc = file => readFileSync(resolve(__dirname, '../docs', file), 'utf8');
const previewHeightByTier = { full: 32, lite: 29, reduced: 28 };

function button() {
  return {
    attributes: {},
    classList: { toggle() {}, add() {}, remove() {} },
    setAttribute(name, value) { this.attributes[name] = value; },
  };
}

function makeMockCanvasEnv() {
  const stats = { drawCalls: 0, programsCreated: 0, buffersUploaded: 0, labelFillCalls: 0 };
  const glProto = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88e4,
    FLOAT: 0x1406,
    UNSIGNED_SHORT: 0x1403,
    TRIANGLES: 0x0004,
    LINES: 0x0001,
    POINTS: 0x0000,
    DEPTH_TEST: 0x0b71,
    BLEND: 0x0be2,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    LESS: 0x0201,
    LEQUAL: 0x0203,
    CULL_FACE: 0x0b44,
    BACK: 0x0405,
    getExtension() { return null; },
    getParameter() { return 0; },
    createShader() { return {}; },
    shaderSource() {},
    compileShader() {},
    getShaderParameter() { return true; },
    getShaderInfoLog() { return ''; },
    deleteShader() {},
    createProgram() { stats.programsCreated += 1; return {}; },
    attachShader() {},
    linkProgram() {},
    getProgramParameter() { return true; },
    getProgramInfoLog() { return ''; },
    deleteProgram() {},
    useProgram() {},
    createBuffer() { return {}; },
    bindBuffer() {},
    bufferData() { stats.buffersUploaded += 1; },
    deleteBuffer() {},
    getAttribLocation(_p, name) {
      if (name === 'aXZ' || name === 'aPos' || name === 'aCenter') return 0;
      if (name === 'aH' || name === 'aQuad' || name === 'aSize' || name === 'aCol') return 1;
      if (name === 'aGrad' || name === 'aInstColor') return 2;
      return 3;
    },
    getUniformLocation() { return {}; },
    enableVertexAttribArray() {},
    disableVertexAttribArray() {},
    vertexAttribPointer() {},
    uniform1f() {},
    uniform1i() {},
    uniform2f() {},
    uniform3f() {},
    uniform3fv() {},
    uniform4f() {},
    uniformMatrix4fv() {},
    viewport() {},
    clearColor() {},
    clear() {},
    enable() {},
    disable() {},
    blendFunc() {},
    blendFuncSeparate() {},
    blendEquation() {},
    depthMask() {},
    depthFunc() {},
    cullFace() {},
    drawArrays() { stats.drawCalls += 1; },
    drawElements() { stats.drawCalls += 1; },
  };
  const gl = new Proxy(glProto, {
    get(target, prop) {
      if (prop in target) return target[prop];
      return () => {};
    },
  });
  const ctx2d = new Proxy({
    setTransform() {},
    clearRect() {},
    measureText(t) { return { width: String(t || '').length * 6 }; },
    fillText() { stats.labelFillCalls += 1; },
    roundRect() {},
  }, {
    get(target, prop) {
      if (prop in target) return target[prop];
      return () => {};
    },
  });
  return { gl, ctx2d, stats };
}

test('tier defaults and clamping preserve terrain bounds and recover from malformed values', () => {
  assert.deepEqual(perspectiveApi.getDefaultsForTier('full'), {
    height: 100,
    contours: 16,
    pitch: 36,
    yaw: -18,
  });
  assert.deepEqual(perspectiveApi.getDefaultsForTier('lite'), {
    height: 88,
    contours: 12,
    pitch: 32,
    yaw: -12,
  });
  assert.deepEqual(perspectiveApi.getDefaultsForTier('reduced'), {
    height: 86,
    contours: 14,
    pitch: 38,
    yaw: -14,
  });

  const clampedFull = perspectiveApi.clampParams({
    height: 999,
    contours: 80,
    pitch: 99,
    yaw: -360,
  }, 'full');
  assert.deepEqual(clampedFull, {
    height: 160,
    contours: 28,
    pitch: 78,
    yaw: -180,
  });

  const clampedLite = perspectiveApi.clampParams({
    height: '150',
    contours: 3,
    pitch: '5',
    yaw: '140',
  }, 'lite');
  assert.deepEqual(clampedLite, {
    height: 128,
    contours: 6,
    pitch: 14,
    yaw: 140,
  });

  const recovered = perspectiveApi.clampParams({
    height: NaN,
    contours: null,
    pitch: 'bad',
    yaw: Infinity,
  }, 'full');
  assert.deepEqual(recovered, perspectiveApi.getDefaultsForTier('full'));
});

test('resolveCapabilityTier handles unsupported WebGL, reduced motion, lite mobile/low-end, and full desktop', () => {
  assert.equal(perspectiveApi.resolveCapabilityTier({
    supportsWebGL: false,
    reducedMotion: true,
    coarsePointer: true,
  }), 'unsupported');

  assert.equal(perspectiveApi.resolveCapabilityTier({
    supportsWebGL: true,
    reducedMotion: true,
    coarsePointer: false,
    hardwareConcurrency: 16,
    deviceMemory: 32,
  }), 'reduced');

  assert.equal(perspectiveApi.resolveCapabilityTier({
    supportsWebGL: true,
    reducedMotion: false,
    coarsePointer: true,
    hardwareConcurrency: 8,
    deviceMemory: 8,
  }), 'lite');

  assert.equal(perspectiveApi.resolveCapabilityTier({
    supportsWebGL: true,
    reducedMotion: false,
    coarsePointer: false,
    hardwareConcurrency: 4,
    deviceMemory: 8,
  }), 'lite');

  assert.equal(perspectiveApi.resolveCapabilityTier({
    supportsWebGL: true,
    reducedMotion: false,
    coarsePointer: false,
    hardwareConcurrency: 8,
    deviceMemory: 4,
  }), 'lite');

  assert.equal(perspectiveApi.resolveCapabilityTier({
    supportsWebGL: true,
    reducedMotion: false,
    coarsePointer: false,
    hardwareConcurrency: 8,
    deviceMemory: 8,
    dpr: 3,
    nodeCount: 5000,
  }), 'lite');

  assert.equal(perspectiveApi.resolveCapabilityTier({
    supportsWebGL: true,
    reducedMotion: false,
    coarsePointer: false,
    hardwareConcurrency: 8,
    deviceMemory: 8,
    dpr: 2,
    nodeCount: 8200,
  }), 'full');
});

test('computeNodeDegrees and computeTerrainField elevate high-degree hubs and dissolve perimeter boundaries', () => {
  const nodes = [
    { id: 'hub', x: 100, y: 100 },
    { id: 'n1', x: 120, y: 110 },
    { id: 'n2', x: 80, y: 110 },
    { id: 'n3', x: 110, y: 80 },
    { id: 'n4', x: 90, y: 80 },
    { id: 'leaf', x: 280, y: 260 },
  ];
  const edges = [
    { source: 'hub', target: 'n1' },
    { source: 'hub', target: 'n2' },
    { source: 'hub', target: 'n3' },
    { source: 'hub', target: 'n4' },
    { source: 'n1', target: 'leaf' },
  ];

  const degreeInfo = perspectiveApi.computeNodeDegrees(nodes, edges);
  assert.equal(degreeInfo.counts.hub, 4);
  assert.equal(degreeInfo.counts.leaf, 1);
  assert.equal(degreeInfo.maxDegree, 4);

  const field = perspectiveApi.computeTerrainField(nodes, degreeInfo, { gridSize: 48, extent: 1.35 });
  const hubMeta = field.nodeMeta.hub;
  const leafMeta = field.nodeMeta.leaf;
  assert.ok(hubMeta && leafMeta);
  assert.ok(hubMeta.degNorm > leafMeta.degNorm);
  assert.ok(hubMeta.surfaceH > leafMeta.surfaceH, 'high-degree hub must produce higher terrain peak than low-degree leaf');
  assert.ok(hubMeta.elevH >= hubMeta.surfaceH, 'floating marker sits above terrain surface on vertical stem');

  const sampledHub = perspectiveApi.sampleTerrainHeight(field, hubMeta.wx, hubMeta.wz);
  assert.ok(Math.abs(sampledHub - hubMeta.surfaceH) < 0.08);

  // Corner/border vertices must attenuate smoothly toward 0 (borderless mist dissolution, no box ridge)
  const cornerH = field.heights[0];
  assert.ok(cornerH <= 0.05, `expected near-zero perimeter terrain height, got ${cornerH}`);
});

test('planar terrain retains the full height field and builds the same community boundary in isolation', () => {
  const d3 = require('../docs/vendor/d3.min.js');
  const nodes = [
    { id: 'a', x: 0, y: 0, _degree: 40, community: 'control' },
    { id: 'b', x: 80, y: 40, _degree: 6, community: 'control' },
    { id: 'c', x: -30, y: 60, _degree: 4, community: 'control' },
    { id: 'd', x: 180, y: 120, _degree: 12, community: 'vision' },
  ];
  const degrees = perspectiveApi.computeNodeDegrees(nodes, []);
  const activeIds = new Set(['a', 'b', 'c']);
  const options = { gridSize: 96, activeIds };
  const full = perspectiveApi.computeTerrainField(nodes, degrees, options);
  const planar = perspectiveApi.computeTerrainField(nodes, degrees, { ...options, heightsOnly: true });
  assert.deepEqual(planar.center, full.center);
  assert.deepEqual(planar.heights, full.heights);
  assert.equal(planar.grads, undefined);
  assert.equal(planar.nodeMeta, undefined);

  const overlays = { ...options, levels: 16, communityIds: new Set(['control', 'vision']), boundaries: true };
  const both = perspectiveApi.computePlanarOverlays(d3, nodes, degrees, { ...overlays, contours: true });
  const boundaryOnly = perspectiveApi.computePlanarOverlays(d3, nodes, degrees, { ...overlays, contours: false });
  assert.equal(both.contours.paths.length, 15);
  assert.equal(both.boundaries.length, 1);
  assert.equal(both.boundaries[0].id, 'control');
  assert.deepEqual(boundaryOnly.boundaries, both.boundaries);
  assert.equal(boundaryOnly.contours, null);

  const empty = perspectiveApi.computePlanarOverlays(d3, nodes, degrees, {
    ...overlays, activeIds: new Set(), contours: true,
  });
  assert.deepEqual(empty.contours.paths, []);
  assert.deepEqual(empty.boundaries, []);
});

test('camera projection places world origin inside viewport across oblique and top-down terrain views', () => {
  const oblique = perspectiveApi.buildCameraMatrices({ pitch: 36, yaw: -18 }, { distance: 1.72 }, 16 / 9);
  const topDown = perspectiveApi.buildCameraMatrices(perspectiveApi.TOP_VIEW_PARAMS, { distance: 1.72 }, 16 / 9);
  assert.ok(topDown.eye[1] > oblique.eye[1], 'top-down pitch places camera higher along +Y');

  const pCenter = perspectiveApi.projectWorldToScreen(0, 0.2, 0, oblique.viewProj, 1280, 720);
  assert.ok(pCenter);
  assert.ok(pCenter[0] > 400 && pCenter[0] < 880);
  assert.ok(pCenter[1] > 100 && pCenter[1] < 500);

  // Screen ray -> horizontal plane unprojection & world->graph coordinate round-trip
  const worldSample = [0.32, 0.24, -0.21];
  const scr = perspectiveApi.projectWorldToScreen(worldSample[0], worldSample[1], worldSample[2], oblique.viewProj, 1280, 720);
  const unproj = perspectiveApi.unprojectScreenToPlaneY(scr[0], scr[1], worldSample[1], oblique, 1280, 720);
  assert.ok(unproj, 'unprojection onto node horizontal plane succeeds');
  assert.ok(Math.abs(unproj[0] - worldSample[0]) < 1e-4);
  assert.ok(Math.abs(unproj[2] - worldSample[2]) < 1e-4);

  const center = { x: 400, y: 240, halfSpan: 180, coreSpan: 0.78 };
  const gPt = perspectiveApi.worldToGraphCoords(0.39, -0.195, center);
  assert.ok(Math.abs(gPt.x - 490) < 1e-3);
  assert.ok(Math.abs(gPt.y - 195) < 1e-3);

  // Far outer nodes map linearly without rectangular box compression and round-trip cleanly
  const spreadNodes = [];
  for (let i = 0; i < 40; i++) {
    const a = (i / 40) * Math.PI * 2;
    spreadNodes.push({ id: `c${i}`, x: Math.cos(a) * 100, y: Math.sin(a) * 100 });
  }
  spreadNodes.push({ id: 'outer1', x: 260, y: 30 }, { id: 'outer2', x: 420, y: 30 });
  const spreadField = perspectiveApi.computeTerrainField(spreadNodes, perspectiveApi.computeNodeDegrees(spreadNodes, []), { gridSize: 48 });
  const m1 = spreadField.nodeMeta.outer1;
  const m2 = spreadField.nodeMeta.outer2;
  assert.ok(m2.wx > m1.wx * 1.45, 'far outer nodes spread linearly outward without being squished against a rectangular wall');
  const rtOuter = perspectiveApi.worldToGraphCoords(m2.wx, m2.wz, spreadField.center);
  assert.ok(Math.abs(rtOuter.x - 420) < 1e-3 && Math.abs(rtOuter.y - 30) < 1e-3, 'far outer node round-trips accurately');

  // 3D terrain sphere overlap solver separates clustered spheres around hubs monotonically without oscillation
  const overlapItems = [
    { node: { id: 'hub' }, wx: 0, wz: 0, wySurf: 0.1, wy: 0.2, degNorm: 1, baseRadius: 0.028 },
    { node: { id: 'a' }, wx: 0.002, wz: 0.001, wySurf: 0.1, wy: 0.15, degNorm: 0.2, baseRadius: 0.006 },
    { node: { id: 'b' }, wx: -0.001, wz: 0.002, wySurf: 0.1, wy: 0.15, degNorm: 0.2, baseRadius: 0.006 },
    { node: { id: 'c' }, wx: 0, wz: 0, wySurf: 0.1, wy: 0.15, degNorm: 0.2, baseRadius: 0.006 },
  ];
  perspectiveApi.resolveSphereOverlaps3D(overlapItems, spreadField, 0.35, { gap: 0.002, maxPasses: 14 });
  for (let i = 0; i < overlapItems.length; i++) {
    for (let j = i + 1; j < overlapItems.length; j++) {
      const d = Math.hypot(overlapItems[i].wx - overlapItems[j].wx, overlapItems[i].wz - overlapItems[j].wz);
      assert.ok(d >= overlapItems[i].baseRadius + overlapItems[j].baseRadius + 0.0015, `expected spheres ${i}/${j} separated, got ${d}`);
    }
  }
  // Dense 25-node crowded cluster must converge monotonically (step magnitude strictly decays, zero self-oscillation)
  const denseCluster = [];
  for (let i = 0; i < 25; i++) {
    denseCluster.push({
      node: { id: `d${i}` },
      wx: ((i % 5) - 2) * 0.002,
      wz: (Math.floor(i / 5) - 2) * 0.002,
      wySurf: 0.1,
      wy: 0.15,
      degNorm: 0.2,
      baseRadius: 0.004,
    });
  }
  const passMoves = [];
  for (let p = 0; p < 8; p++) {
    const prev = denseCluster.map((it) => [it.wx, it.wz]);
    perspectiveApi.resolveSphereOverlaps3D(denseCluster, null, 0, { gap: 0.0008, maxPasses: 1 });
    let maxMv = 0;
    for (let i = 0; i < denseCluster.length; i++) {
      const mv = Math.hypot(denseCluster[i].wx - prev[i][0], denseCluster[i].wz - prev[i][1]);
      if (mv > maxMv) maxMv = mv;
    }
    passMoves.push(maxMv);
  }
  assert.ok(passMoves[passMoves.length - 1] < passMoves[0] * 0.35, `dense cluster must damp monotonically without oscillating: ${passMoves.map((v) => v.toFixed(5)).join(', ')}`);

  // Entry force-simulation bloom starts gathered inward, expands organically, and settles to exact equilibrium at 1.0
  const startPos = perspectiveApi.evalForceMotionXZ(0.6, 0.3, 0.0, 0.026);
  const midPos = perspectiveApi.evalForceMotionXZ(0.6, 0.3, 0.55, 0.026);
  const endPos = perspectiveApi.evalForceMotionXZ(0.6, 0.3, 1.0, 0.026);
  assert.ok(Math.hypot(startPos[0], startPos[1]) < Math.hypot(0.6, 0.3) * 0.6, 'force bloom starts gathered inward');
  assert.ok(Math.hypot(midPos[0], midPos[1]) > Math.hypot(startPos[0], startPos[1]), 'force bloom expands outward');
  assert.deepEqual(endPos, [0.6, 0.3], 'force bloom settles to exact original coordinates at settle=1');
});

test('graph.html supports 3-way mutual exclusion across 2D, 3D Terrain, and WebGL 3D without lazy-loading 3D bundle', () => {
  const controlsStart = graphPageJs.indexOf('function is3DView()');
  const controlsEnd = graphPageJs.indexOf('function colorModeClusterKey');
  const lazyStart = graphPageJs.indexOf('/* ── 3D 库懒加载（编号 9）──');
  const transitionStart = graphPageJs.indexOf('function setSpatialViewMode(');
  const transitionEnd = graphPageJs.indexOf('function syncTimeline3DState(');
  assert.ok(controlsStart >= 0 && controlsEnd > controlsStart);
  assert.ok(lazyStart >= 0 && transitionStart > lazyStart && transitionEnd > transitionStart);

  const storage = new Map();
  const appended = [];
  const perspectiveCalls = [];
  let svgDisplay = 'block';
  let paused = 0;
  let resumed = 0;
  let forceUpdates = 0;

  const view3d = {
    show() {},
    hide() {},
    syncFilters() {},
    syncRouteBadges() {},
    clearSidebarHighlight() {},
  };

  const context = vm.createContext({
    Promise,
    console: { warn() {} },
    spatialViewMode: '2d',
    timelineAnimating: false,
    labelsSettled2D: true,
    teardownTimelineMode() { context.timelineAnimating = false; },
    window: { RNGraph3D: { isAvailable: () => false } },
    document: {
      createElement: () => ({ src: '', onload: null, onerror: null, parentNode: null }),
      head: { appendChild(s) { appended.push(s.src); } },
    },
    showGraphNotice() {},
    graph3dView: null,
    graphCanvas3d: { hidden: true },
    graph3dHoverNode: null,
    perspectiveStageEl: { hidden: true },
    viewMode2dBtn: button(),
    viewModePerspectiveBtn: button(),
    viewMode3dBtn: button(),
    perspectiveControlsEl: { hidden: true },
    graphHint2dEl: { hidden: false },
    graphHintPerspectiveEl: { hidden: true },
    graphHint3dEl: { hidden: true },
    isMobile: false,
    pinnedNode: null,
    sidebarNode: null,
    applyNodeNeighborHighlight() {},
    SPATIAL_VIEW_KEY: 'rn-graph-spatial-view',
    localStorage: { setItem: (k, v) => storage.set(k, v) },
    svg: { style: (_, v) => { svgDisplay = v; } },
    edgeCanvas: { style: { display: 'block' } },
    pauseSimulation2D: () => { paused += 1; },
    resumeSimulation2D: () => { resumed += 1; },
    hideTooltip() {},
    syncGraphDomFromSimulation() {},
    fitToScreen() {},
    sync2DNodeLabels() {},
    syncTimeline3DState() {},
    syncMagneticCheckbox() {},
    updateForces: () => { forceUpdates += 1; },
    ensureGraph3DView: () => { context.graph3dView = view3d; },
    syncPerspectivePresentation: (on) => { perspectiveCalls.push(!!on); return true; },
  });

  vm.runInContext(graphPageJs.slice(controlsStart, controlsEnd), context);
  vm.runInContext(graphPageJs.slice(lazyStart, transitionStart), context);
  vm.runInContext(graphPageJs.slice(transitionStart, transitionEnd), context);

  // 1) 2D -> 3D 地形 (perspective): no 3D-force-graph download, pauses 2D ticks, reveals WebGL terrain stage
  context.requestSpatialViewMode('perspective');
  assert.equal(context.spatialViewMode, 'perspective');
  assert.deepEqual(appended, []);
  assert.deepEqual(perspectiveCalls, [true]);
  assert.equal(context.perspectiveStageEl.hidden, false);
  assert.equal(context.viewModePerspectiveBtn.attributes['aria-pressed'], 'true');
  assert.equal(context.viewMode2dBtn.attributes['aria-pressed'], 'false');
  assert.equal(context.viewMode3dBtn.attributes['aria-pressed'], 'false');
  assert.equal(context.perspectiveControlsEl.hidden, false);
  assert.equal(context.graphHint2dEl.hidden, true);
  assert.equal(context.graphHintPerspectiveEl.hidden, false);
  assert.equal(context.graphHint3dEl.hidden, true);
  assert.equal(storage.get('rn-graph-spatial-view'), 'perspective');
  assert.equal(paused, 1);
  assert.equal(resumed, 0);
  assert.equal(forceUpdates, 0);

  // 2) 3D 地形 -> 3D 立体: disables terrain stage & hides 2D layers
  context.window.RNGraph3D.isAvailable = () => true;
  context.requestSpatialViewMode('3d');
  assert.equal(context.spatialViewMode, '3d');
  assert.deepEqual(perspectiveCalls, [true, false]);
  assert.equal(context.perspectiveStageEl.hidden, true);
  assert.equal(svgDisplay, 'none');
  assert.equal(context.edgeCanvas.style.display, 'none');
  assert.equal(context.graphCanvas3d.hidden, false);
  assert.equal(context.perspectiveControlsEl.hidden, true);

  // 3) 3D 立体 -> 2D: cleanly returns to 2D
  context.requestSpatialViewMode('2d');
  assert.equal(context.spatialViewMode, '2d');
  assert.equal(context.graphCanvas3d.hidden, true);
  assert.equal(context.perspectiveStageEl.hidden, true);
  assert.equal(svgDisplay, 'block');

  // 4) Unsupported WebGL terrain restores 2D gracefully
  context.syncPerspectivePresentation = () => false;
  context.requestSpatialViewMode('perspective');
  assert.equal(context.spatialViewMode, '2d');
  assert.equal(context.perspectiveStageEl.hidden, true);
  assert.equal(storage.get('rn-graph-spatial-view'), '2d');
});

test('graph.html and style.css define borderless WebGL terrain stage, light/dark horizon tokens, and terrain controls', () => {
  assert.ok(!graphHtml.includes('graph-perspective-frame'), 'must not reintroduce rectangular floor border box');
  assert.ok(!styleCss.includes('.graph-perspective-frame'), 'must not style a rectangular frame border in 3D view');
  assert.ok(!graphHtml.includes('id="check-css-perspective"'), 'redundant 3D terrain checkbox removed in favor of view mode buttons');

  // Sphere sizing follows 3D force-graph sqrt(degree) hierarchy across preview and full graph
  const rPreviewLow = perspectiveApi.computeSphereRadius3D(10, 3000, true);
  const rPreviewMid = perspectiveApi.computeSphereRadius3D(500, 3000, true);
  const rPreviewHigh = perspectiveApi.computeSphereRadius3D(3000, 3000, true);
  assert.ok(rPreviewHigh > rPreviewMid && rPreviewMid > rPreviewLow, 'preview sphere radius scales strictly with connection count');
  assert.ok(rPreviewHigh / rPreviewLow > 3.5, 'preview sphere size range matches 3D force-graph 4.5x scale');

  const rFullLow = perspectiveApi.computeSphereRadius3D(1, 3000, false);
  const rFullMid = perspectiveApi.computeSphereRadius3D(300, 3000, false);
  const rFullHigh = perspectiveApi.computeSphereRadius3D(3000, 3000, false);
  assert.ok(rFullHigh > rFullMid && rFullMid > rFullLow, 'full-graph sphere radius scales strictly with connection count');
  assert.ok(rFullHigh / rFullLow > 6.5, 'full-graph sphere size hierarchy matches RNGraphNodeSize');

  assert.ok(graphHtml.includes('<div id="graph-perspective-stage" class="graph-perspective-stage"'));
  assert.ok(graphHtml.includes('id="sl-persp-height"'));
  assert.ok(graphHtml.includes('id="sl-persp-contours"'));
  assert.ok(graphHtml.includes('id="sl-persp-pitch"'));
  assert.ok(graphHtml.includes('id="sl-persp-yaw"'));
  assert.ok(graphHtml.includes('#graph-wrap.is-perspective-mode #graph-canvas'));
  assert.ok(graphHtml.includes('<script src="graph-perspective.js"></script>'));

  assert.ok(styleCss.includes('--persp-stage-bg:'));
  assert.ok(styleCss.includes('--persp-horizon-edge: var(--bg);'));
  assert.ok(styleCss.includes('--persp-horizon-edge: var(--bg-alt);'));
  assert.ok(!styleCss.includes('.graph-perspective-stage::before'), 'horizon atmospheric blue glow layer removed for clean flat background');
  assert.ok(!styleCss.includes('--persp-horizon-glow'), 'horizon glow CSS custom property removed');
  assert.ok(!styleCss.includes('color-mix(in srgb, var(--accent) 8%, transparent)'), 'stage radial blue haze removed from background tokens');
  assert.ok(styleCss.includes('.graph-perspective-stage::after'));
  assert.ok(styleCss.includes('#mini-graph-svg line.mini-edge-hover'), 'homepage preview 2D hover edge highlight styled');
  assert.ok(styleCss.includes('.mini-graph-node.mini-node-hover-dim'), 'homepage preview 2D hover dim style present');
  assert.ok(styleCss.includes('#mini-graph-wrap.is-perspective-mode'));
  assert.ok(styleCss.includes('border: 1px solid var(--border);'), 'homepage 3D preview retains visible viewport border');
  const perspectiveSrc = readFileSync(resolve(__dirname, '../docs/graph-perspective.js'), 'utf8');
  assert.ok(!perspectiveSrc.includes('buildPolyhedronLibrary'), '3D terrain nodes must be round spheres, not faceted polyhedra');
  assert.ok(perspectiveSrc.includes('uCamRight') && perspectiveSrc.includes('if (r2 > 1.0) discard;'), 'hubs render as analytical round spheres');
  assert.ok(perspectiveSrc.includes('uPointScale') && perspectiveSrc.includes('if (pn.hovered) radius *= 1.10;'), 'point sprites share unified world radius with subtle 1.10x hover swell');
  assert.ok(perspectiveSrc.includes('uForceSettle') && perspectiveSrc.includes('applyForceMotion'), '3D terrain retains GPU force-simulation bloom helper for explicit replayForceBloom');
  assert.ok(perspectiveSrc.includes('vMeshRadial') && perspectiveSrc.includes('riseVis'), 'top-down entry fades terrain edge by unscaled mesh radial with zero bounded square grid floor');
  assert.ok(!perspectiveSrc.includes('horizonSheen'), 'far-side atmospheric blue haze removed from terrain fragment shader');
  assert.ok(perspectiveSrc.includes('stepReboundAnim') && perspectiveSrc.includes('rebounding: !!reboundAnim'), '3D node drag includes spring-force rebound simulation');
  assert.ok(graphPageJs.includes('perspectiveSimActive') && graphPageJs.includes('reseed: true'), '3D terrain layout refresh randomizes nodes and restarts force simulation');
  assert.ok(graphPageJs.includes('getRouteBadges:') && perspectiveSrc.includes('function focusNode('), '3D terrain supports route step-by-step focus and numbered route badges');
  assert.ok(graphPageJs.includes('--depth-banner-chat-shift') && graphPageJs.includes('syncDepthBannerChatOffset'), 'route stepper banner shifts cleanly to avoid open chat panel');
  assert.ok(graphPageJs.includes('function resolveNodeOverlaps2D('), 'graph-page.js includes 2D spatial-hash non-overlap solver');
  const graph3dJs = readFileSync(resolve(__dirname, '../docs/graph-3d.js'), 'utf8');
  assert.ok(graph3dJs.includes('function create3DCollisionForce(') && graph3dJs.includes('function resolveNodeOverlaps3D('), 'graph-3d.js includes 3D sphere collision force and settle overlap solver');
  assert.ok(miniGraphJs.includes('d3.drag()') && miniGraphJs.includes('nodeDrag2d'), 'homepage mini-graph preview binds 2D node mouse dragging');
  assert.ok(graphPageJs.includes('getCommunityLabels:') && perspectiveSrc.includes('communityLabelCount'), '3D terrain renders floating community cluster capsules');
  assert.ok(perspectiveSrc.includes('uHeightScale') && perspectiveSrc.includes('uGlintPhase') && perspectiveSrc.includes('startCameraTransition'), 'top-down to oblique entry swoop and horizon glint present');
  assert.ok(styleCss.includes('[data-theme="light"]'));
  assert.ok(styleCss.includes('var(--accent)'));
  assert.ok(swSource.includes("'graph-perspective.js'"));
});

test('createController isolates persist:false defaults and accepts degree-terrain parameters', () => {
  const prevStorage = global.localStorage;
  const store = new Map([[perspectiveApi.STORAGE_KEY, JSON.stringify({ height: 40, contours: 8, pitch: 76, yaw: 0 })]]);
  global.localStorage = {
    getItem(k) { return store.has(k) ? store.get(k) : null; },
    setItem(k, v) { store.set(k, String(v)); },
  };
  try {
    const ctrl = perspectiveApi.createController({
      persist: false,
      defaultParamsByTier: {
        lite: { height: 96, contours: 12, pitch: 32, yaw: -12 },
        unsupported: { height: 112, contours: 14, pitch: 35, yaw: -16 },
      },
      nodeCount: 50,
    });
    assert.deepEqual(ctrl.getParams(), { height: 112, contours: 14, pitch: 35, yaw: -16 });
    ctrl.setParam('height', 140);
    ctrl.resetDefaults();
    assert.deepEqual(ctrl.getParams(), { height: 112, contours: 14, pitch: 35, yaw: -16 });
    // Graph page stored params untouched
    assert.equal(JSON.parse(store.get(perspectiveApi.STORAGE_KEY)).pitch, 76);
    ctrl.destroy();
  } finally {
    global.localStorage = prevStorage;
  }
});

test('detail mini-graph retries terrain loading, initializes WebGL on demand and restores 2D contours', async (t) => {
  const { window: w } = new JSDOM(readDoc('detail.html'), {
    url: 'https://example.test/detail.html?id=demo', runScripts: 'outside-only',
  });
  t.after(() => w.close());
  const mock = makeMockCanvasEnv();
  w.HTMLCanvasElement.prototype.getContext = type => type === '2d' ? mock.ctx2d : mock.gl;
  w.matchMedia = () => ({ matches: false });

  const current = 'wiki/concepts/current.md';
  const paths = [current, 'wiki/concepts/a.md', 'wiki/concepts/b.md'];
  const graph = {
    nodes: paths.map(id => ({ id, label: id, type: 'concept' })),
    edges: paths.slice(1).map(target => ({ source: current, target })),
    communities: [],
  };
  let loads = 0;
  let controller;
  Object.assign(w, {
    ensureLinkGraphData: async () => graph,
    buildPathToDetailIdIndex: () => ({}),
    setupGraphHoverTooltip: () => ({ bindBlankDismiss() {}, bindOutsideDismiss() {}, hide() {} }),
    detailLinkBridge: {},
    detailBridgeHighlightBody() {},
    loadExternalAsset: async ({ url }) => {
      loads++;
      if (loads < 3) throw new Error('network offline');
      w.eval(readDoc(url));
      const createController = w.RNGraphPerspective.createController;
      w.RNGraphPerspective.createController = options => {
        controller = createController(options);
        return controller;
      };
    },
  });
  for (const file of ['vendor/d3.min.js', 'graph-node-size.js', 'graph-preview-labels.js']) w.eval(readDoc(file));
  const main = readDoc('main.js');
  w.eval(main.slice(main.indexOf('  function renderDetailMiniMap('), main.indexOf('  function renderDetailPage(')));
  w.renderDetailMiniMap({ path: current }, {});
  await new Promise(setImmediate);

  const dom = w.document;
  const flat = dom.getElementById('detailMiniMapMode2d');
  const perspective = dom.getElementById('detailMiniMapMode3d');
  const stage = dom.getElementById('detailMiniMapPerspective');
  const neighbors = [...dom.querySelectorAll('#detailMiniMapSvg g.mini-node')];
  assert.equal(neighbors.length, 2);
  const svg = dom.getElementById('detailMiniMapSvg');
  const k = w.d3.zoomTransform(svg).k;
  svg.dispatchEvent(new w.WheelEvent('wheel', { deltaY: -300, clientX: 350, clientY: 175 }));
  assert.ok(w.d3.zoomTransform(svg).k > k, 'detail view accepts zooming beyond the initial fit');
  assert.ok(svg.querySelector('.mini-node-current text:not([display="none"])'));
  assert.equal(loads, 1);
  assert.equal(mock.stats.drawCalls, 0);
  assert.equal(dom.querySelectorAll('#detailMiniMapSvg .graph-2d-contour').length, 0);
  assert.equal(stage.hidden, true);

  perspective.click();
  await new Promise(setImmediate);
  assert.match(dom.getElementById('detailMiniMapMeta').textContent, /3D 加载失败/);
  assert.equal(perspective.disabled, false);
  assert.equal(flat.getAttribute('aria-pressed'), 'true');
  assert.equal(stage.hidden, true);

  perspective.click();
  await new Promise(setImmediate);
  assert.equal(loads, 3);
  assert.equal(stage.hidden, false);
  assert.equal(perspective.getAttribute('aria-pressed'), 'true');
  assert.ok(mock.stats.drawCalls > 0);
  assert.equal(controller.getParams().height, previewHeightByTier[controller.getTier()]);

  const [a, b] = neighbors.map(el => el.__data__);
  b.x = a.x;
  b.y = a.y;
  flat.click();
  assert.equal(flat.getAttribute('aria-pressed'), 'true');
  assert.equal(stage.hidden, true);
  const radiusSum = neighbors.reduce((sum, el) => sum + Number(el.querySelector('circle').getAttribute('r')), 0);
  assert.ok(Math.hypot(a.x - b.x, a.y - b.y) >= radiusSum);
  assert.ok(dom.querySelector('#detailMiniMapSvg .graph-2d-contour[d]'));
});

test('homepage mini-graph preview renders WebGL 3D terrain on 3D toggle with search highlight linkage', async () => {
  assert.ok(!indexHtml.includes('id="mini-graph-3d"'), 'obsolete WebGL #mini-graph-3d container removed');
  assert.ok(!miniGraphJs.includes('3d-force-graph'), 'mini-graph.js must not reference 3d-force-graph');
  assert.ok(!miniGraphJs.includes('ForceGraph3D'), 'mini-graph.js must not invoke ForceGraph3D');
  assert.match(indexHtml, /<script\b[^>]*\bsrc="graph-perspective\.js"[^>]*\bdefer\b[^>]*><\/script>/);

  const dom = new JSDOM(indexHtml, { url: 'https://example.test/', runScripts: 'outside-only' });
  const w = dom.window;
  const mock = makeMockCanvasEnv();
  const origGetContext = w.HTMLCanvasElement.prototype.getContext;
  w.HTMLCanvasElement.prototype.getContext = function (type) {
    if (type === 'webgl2' || type === 'webgl' || type === 'experimental-webgl') return mock.gl;
    if (type === '2d') return mock.ctx2d;
    return origGetContext ? origGetContext.call(this, type) : null;
  };
  w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

  const syntheticGraph = {
    communities: [{ id: 'c-rl', label: '强化学习' }, { id: 'c-ctrl', label: '运动控制' }],
    nodes: [
      { id: 'n1', label: 'PPO', type: 'method', community: 'c-rl', summary: 'Policy gradient' },
      { id: 'n2', label: 'MPC', type: 'method', community: 'c-ctrl', summary: 'Model predictive control' },
      { id: 'n3', label: 'Sim2Real', type: 'concept', community: 'c-rl', summary: 'Transfer' },
    ],
    edges: [
      { source: 'n1', target: 'n2' },
      { source: 'n1', target: 'n3' },
    ],
  };
  w.RNLinkGraph = { ensure: () => Promise.resolve(syntheticGraph) };
  w.RNGraphTooltip = {
    getCommunityColors: () => ['#5b9cf6', '#34d399'],
    buildCommunityColorMap: () => ({ 'c-rl': '#5b9cf6', 'c-ctrl': '#34d399' }),
    formatTooltipSummary: s => s || '',
    buildNodeTooltipHtml: o => '<div>' + o.title + '</div>' + (o.linkHtml || ''),
    bindBlankDismiss() {},
    bindOutsideDismiss() {},
  };

  w.eval(readFileSync(resolve(__dirname, '../docs/vendor/d3.min.js'), 'utf8'));
  w.eval(readDoc('graph-node-size.js'));
  w.eval(readDoc('graph-preview-labels.js'));
  w.eval(readFileSync(resolve(__dirname, '../docs/graph-perspective.js'), 'utf8'));
  w.eval(miniGraphJs);

  const wrap = w.document.getElementById('mini-graph-wrap');
  const stage = w.document.getElementById('mini-graph-perspective-stage');
  const svg = w.document.getElementById('mini-graph-svg');
  const btn2d = w.document.getElementById('miniGraphMode2d');
  const btn3d = w.document.getElementById('miniGraphMode3d');
  const openGraph = w.document.getElementById('mini-graph-open-btn');

  for (let attempt = 0; attempt < 40 && !svg.querySelector('.graph-2d-contour[d]'); attempt++) {
    await new Promise(resolve => setTimeout(resolve, 25));
  }
  assert.ok(svg.querySelector('.graph-2d-contour[d]'));
  assert.equal(w.document.getElementById('miniGraphSize').textContent, '3 个节点 · 2 条连线');
  assert.ok(!stage.contains(svg), 'mini-graph SVG sits cleanly alongside WebGL terrain stage');
  assert.equal(stage.hidden, true);
  assert.equal(w.RNMiniGraph.getMode(), '2d');
  assert.equal(wrap.classList.contains('is-perspective-mode'), false);
  assert.equal(btn2d.getAttribute('aria-pressed'), 'true');
  assert.equal(btn3d.getAttribute('aria-pressed'), 'false');
  assert.equal(openGraph.getAttribute('href'), 'graph.html');

  // 2D hover highlights connected edges + neighbor nodes and dims unrelated ones, then restores cleanly
  const nodeGs = Array.from(w.document.querySelectorAll('#mini-graph-svg .mini-graph-node'));
  const mpcNodeG = nodeGs.find((el) => el.textContent.includes('MPC'));
  assert.ok(mpcNodeG, 'found MPC node in 2D mini-graph');
  mpcNodeG.dispatchEvent(new w.MouseEvent('mouseenter', { bubbles: false, clientX: 200, clientY: 200 }));
  const hoverEdges = w.document.querySelectorAll('#mini-graph-svg line.mini-edge-hover');
  const dimEdges = w.document.querySelectorAll('#mini-graph-svg line.mini-edge-hover-dim');
  assert.equal(hoverEdges.length, 1, 'MPC has 1 connected edge highlighted on hover');
  assert.equal(dimEdges.length, 1, 'unconnected edge dimmed on hover');
  assert.equal(hoverEdges[0].getAttribute('stroke'), '#34d399', 'highlighted edge adopts hovered node color');
  assert.equal(hoverEdges[0].getAttribute('stroke-width'), '2');
  assert.equal(w.document.querySelectorAll('#mini-graph-svg .mini-graph-node.mini-node-hover').length, 1);
  assert.equal(w.document.querySelectorAll('#mini-graph-svg .mini-graph-node.mini-node-hover-neighbor').length, 1);
  assert.equal(w.document.querySelectorAll('#mini-graph-svg .mini-graph-node.mini-node-hover-dim').length, 1);

  mpcNodeG.dispatchEvent(new w.MouseEvent('mouseleave', { bubbles: false }));
  assert.equal(w.document.querySelectorAll('#mini-graph-svg line.mini-edge-hover').length, 0);
  assert.equal(w.document.querySelectorAll('#mini-graph-svg line.mini-edge-hover-dim').length, 0);
  assert.equal(w.document.querySelectorAll('#mini-graph-svg .mini-graph-node.mini-node-hover-dim').length, 0);

  // Switch preview 3D on -> WebGL terrain draws heightfield + contour lines + spheres + labels
  btn3d.click();
  await new Promise((r) => setTimeout(r, 40));
  assert.equal(w.RNMiniGraph.getMode(), '3d');
  const previewState = w.RNMiniGraph.getPerspectiveState();
  assert.equal(previewState.params.height, previewHeightByTier[previewState.tier]);
  assert.equal(wrap.classList.contains('is-perspective-mode'), true);
  assert.equal(stage.hidden, false);
  assert.ok(mock.stats.programsCreated >= 4, 'compiled WebGL terrain/edge/poly/point programs');
  assert.ok(mock.stats.drawCalls >= 2, 'drew WebGL terrain meshes');
  assert.ok(stage.querySelector('.graph-terrain-gl'));
  assert.ok(stage.querySelector('.graph-terrain-labels'));
  assert.equal(btn2d.getAttribute('aria-pressed'), 'false');
  assert.equal(btn3d.getAttribute('aria-pressed'), 'true');
  assert.equal(openGraph.getAttribute('href'), 'graph.html?view=perspective');
  assert.equal(w.document.getElementById('mini-graph-open-btn').getAttribute('href'), 'graph.html?view=perspective');

  // 3D hover picks node, highlights connected 3D arcs, and clears cleanly on pointerleave
  stage.getBoundingClientRect = () => ({ left: 0, top: 0, width: 700, height: 480 });
  const targets3d = w.RNMiniGraph.getPerspectiveTargets(5);
  assert.ok(targets3d.length > 0, '3D preview exposes projected screen targets');
  const t0 = targets3d[0];
  stage.dispatchEvent(new w.MouseEvent('pointermove', { bubbles: true, clientX: t0.x, clientY: t0.y }));
  await new Promise((r) => setTimeout(r, 30));
  const hoverState3d = w.RNMiniGraph.getPerspectiveState();
  assert.equal(hoverState3d.hoveredNodeId, t0.id);
  assert.ok(hoverState3d.fieldStats && hoverState3d.fieldStats.hiEdgeCount >= 1, '3D hover builds highlighted connected arcs');
  stage.dispatchEvent(new w.MouseEvent('pointerleave', { bubbles: false }));
  await new Promise((r) => setTimeout(r, 30));
  const leftState3d = w.RNMiniGraph.getPerspectiveState();
  assert.equal(leftState3d.hoveredNodeId, null);
  assert.equal(leftState3d.fieldStats.hiEdgeCount, 0, 'pointerleave clears 3D highlighted arcs');

  // 3D node drag moves node (x, y) coordinates without orbiting camera, rebounds on release, and syncs back to 2D SVG
  w.requestAnimationFrame = (cb) => w.setTimeout(() => cb(w.performance.now()), 16);
  w.cancelAnimationFrame = (id) => w.clearTimeout(id);
  const draggedNodeEl = Array.from(w.document.querySelectorAll('#mini-graph-svg .mini-graph-node'))
    .find((el) => el.textContent.includes(t0.label.slice(0, 3)));
  const transformBefore = draggedNodeEl ? draggedNodeEl.getAttribute('transform') : '';
  const yawBefore = leftState3d.params.yaw;
  const pitchBefore = leftState3d.params.pitch;
  const dragOffsetX = t0.x > 350 ? -85 : 85;
  const dragOffsetY = t0.y > 240 ? -42 : 42;
  stage.dispatchEvent(new w.MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: t0.x, clientY: t0.y }));
  stage.dispatchEvent(new w.MouseEvent('pointermove', { bubbles: true, button: 0, clientX: t0.x + dragOffsetX, clientY: t0.y + dragOffsetY }));
  await new Promise((r) => setTimeout(r, 30));
  const midDragState = w.RNMiniGraph.getPerspectiveState();
  assert.equal(midDragState.draggingNodeId, t0.id, 'dragging a 3D node enters node-drag mode');
  assert.equal(midDragState.params.yaw, yawBefore, 'dragging a node must not orbit camera yaw');
  assert.equal(midDragState.params.pitch, pitchBefore, 'dragging a node must not orbit camera pitch');
  const dropTarget = w.RNMiniGraph.getPerspectiveTargets(5).find((item) => item.id === t0.id);
  assert.ok(dropTarget, 'dragged 3D node stays visible before release');
  stage.dispatchEvent(new w.MouseEvent('pointerup', { bubbles: true, button: 0, clientX: t0.x + dragOffsetX, clientY: t0.y + dragOffsetY }));
  const rightAfterDrop = w.RNMiniGraph.getPerspectiveState();
  assert.equal(rightAfterDrop.draggingNodeId, null);
  assert.equal(rightAfterDrop.rebounding, true, 'releasing dragged 3D node triggers viscous rebound settling');
  await new Promise((r) => setTimeout(r, 140));
  const earlyRebound = w.RNMiniGraph.getPerspectiveTargets(5).find((item) => item.id === t0.id);
  await new Promise((r) => setTimeout(r, 200));
  const midRebound = w.RNMiniGraph.getPerspectiveTargets(5).find((item) => item.id === t0.id);
  const dxDrop = dropTarget.x - t0.x;
  const dyDrop = dropTarget.y - t0.y;
  const dropSpanSq = dxDrop * dxDrop + dyDrop * dyDrop;
  assert.ok(dropSpanSq > 4, 'drag produces measurable screen displacement');
  assert.ok(earlyRebound && midRebound, 'rebounding node stays projected cleanly inside viewport');
  const fracEarly = ((earlyRebound.x - t0.x) * dxDrop + (earlyRebound.y - t0.y) * dyDrop) / dropSpanSq;
  const fracMid = ((midRebound.x - t0.x) * dxDrop + (midRebound.y - t0.y) * dyDrop) / dropSpanSq;
  assert.ok(
    fracEarly > 0 && fracEarly < 0.99 && fracMid > 0 && fracMid < fracEarly,
    `overdamped rebound settles monotonically toward equilibrium without slingshotting past origin (${fracEarly.toFixed(3)} -> ${fracMid.toFixed(3)})`
  );
  const transformAfter = draggedNodeEl ? draggedNodeEl.getAttribute('transform') : '';
  assert.notEqual(transformAfter, transformBefore, 'dragging node in 3D updates its underlying (x, y) synced to 2D');
  delete w.requestAnimationFrame;
  delete w.cancelAnimationFrame;

  // Dragging blank terrain still orbits camera normally
  stage.dispatchEvent(new w.MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: 18, clientY: 18 }));
  stage.dispatchEvent(new w.MouseEvent('pointermove', { bubbles: true, button: 0, clientX: 98, clientY: 54 }));
  stage.dispatchEvent(new w.MouseEvent('pointerup', { bubbles: true, button: 0, clientX: 98, clientY: 54 }));
  const afterOrbit = w.RNMiniGraph.getPerspectiveState();
  assert.notEqual(afterOrbit.params.yaw, yawBefore, 'dragging blank space still orbits camera yaw');

  // Two-finger touch pinch zooms camera distance and pans target cleanly without firing node click
  const makeTouchPointer = (type, id, x, y) => {
    const ev = new w.MouseEvent(type, { bubbles: true, clientX: x, clientY: y });
    Object.defineProperty(ev, 'pointerId', { value: id });
    Object.defineProperty(ev, 'pointerType', { value: 'touch' });
    return ev;
  };
  const distBeforePinch = afterOrbit.camera.distance;
  const targetXBeforePinch = afterOrbit.camera.targetX;
  stage.dispatchEvent(makeTouchPointer('pointerdown', 11, 200, 220));
  stage.dispatchEvent(makeTouchPointer('pointerdown', 12, 320, 220));
  stage.dispatchEvent(makeTouchPointer('pointermove', 11, 130, 250));
  stage.dispatchEvent(makeTouchPointer('pointermove', 12, 430, 250));
  stage.dispatchEvent(makeTouchPointer('pointerup', 11, 130, 250));
  stage.dispatchEvent(makeTouchPointer('pointerup', 12, 430, 250));
  const afterPinch = w.RNMiniGraph.getPerspectiveState();
  assert.ok(afterPinch.camera.distance < distBeforePinch * 0.7, 'two-finger pinch spread zooms 3D terrain camera in');
  assert.notEqual(afterPinch.camera.targetX, targetXBeforePinch, 'two-finger pinch midpoint shift pans 3D terrain camera');

  // Tapping a 3D node shows pinned floating card with detail link instead of immediate navigation
  const tooltipEl = w.document.getElementById('mini-graph-tooltip');
  const tapTargets = w.RNMiniGraph.getPerspectiveTargets(5);
  const tapNode = tapTargets[0];
  stage.dispatchEvent(makeTouchPointer('pointerdown', 21, tapNode.x, tapNode.y));
  stage.dispatchEvent(makeTouchPointer('pointerup', 21, tapNode.x, tapNode.y));
  assert.equal(tooltipEl.classList.contains('hidden'), false, 'tapping 3D preview node opens floating card');
  assert.equal(tooltipEl.classList.contains('tt-pinned'), true, 'floating card is pinned for link click');
  const ttLink3d = tooltipEl.querySelector('.tt-link');
  assert.ok(ttLink3d && ttLink3d.getAttribute('href').includes('detail.html?id='), 'floating card contains clickable detail link');
  stage.dispatchEvent(makeTouchPointer('pointerdown', 22, 12, 12));
  stage.dispatchEvent(makeTouchPointer('pointerup', 22, 12, 12));
  assert.equal(tooltipEl.classList.contains('hidden'), true, 'tapping blank 3D space dismisses floating card');

  const drawsBeforeHighlight = mock.stats.drawCalls;
  w.RNMiniGraph.highlight(['n1'], 'PPO');
  await new Promise((r) => setTimeout(r, 40));
  const hitCount = w.document.querySelectorAll('#mini-graph-svg .mini-graph-node.mini-node-hit').length;
  assert.equal(hitCount, 1);
  assert.ok(mock.stats.drawCalls > drawsBeforeHighlight, 'highlight re-renders 3D terrain peak emphasis');

  // Switch back to 2D -> hides 3D terrain stage and restores 2D SVG; clicking a 2D node opens pinned floating card
  btn2d.click();
  assert.equal(w.RNMiniGraph.getMode(), '2d');
  assert.equal(wrap.classList.contains('is-perspective-mode'), false);
  assert.equal(stage.hidden, true);
  assert.equal(btn2d.getAttribute('aria-pressed'), 'true');
  assert.equal(btn3d.getAttribute('aria-pressed'), 'false');
  assert.equal(openGraph.getAttribute('href'), 'graph.html');
  mpcNodeG.dispatchEvent(new w.MouseEvent('click', { bubbles: true, clientX: 210, clientY: 210 }));
  assert.equal(tooltipEl.classList.contains('hidden'), false, 'clicking 2D preview node shows floating card first');
  assert.equal(tooltipEl.classList.contains('tt-pinned'), true, '2D preview node floating card is pinned');
  const ttLink2d = tooltipEl.querySelector('.tt-link');
  assert.ok(ttLink2d && ttLink2d.getAttribute('href').includes('detail.html?id='), '2D floating card contains clickable detail link');
  assert.ok(miniGraphJs.includes('allowTouchOrbit: true'), 'homepage 3D preview enables touch orbit/drag/pinch');

  // Verify sphere clearance above terrain peaks & slopes across both low preview height (32) and Graph View (20..100)
  assert.ok(
    tapTargets.length > 0 && tapTargets.every((t) => (t.wy - t.surfaceH) >= 0.04),
    'preview 3D targets float cleanly above terrain surface at height=32'
  );
  const maxPrevR = w.RNGraphPerspective.computeSphereRadius3D(10, 10, true);
  const lowAmp32 = (32 / 100) * 0.46;
  const lowAmp20 = (20 / 100) * 0.46;
  const fullAmp100 = (100 / 100) * 0.46;
  const wyPreviewHub = w.RNGraphPerspective.computeNodeElevationY(1.0, 1.0, 1.0, maxPrevR, lowAmp32, true);
  assert.ok(
    wyPreviewHub - maxPrevR * 1.10 >= 1.0 * lowAmp32 + 0.025,
    'preview hub sphere floats cleanly above terrain peak even at height=32'
  );
  const maxGraphR = w.RNGraphPerspective.computeSphereRadius3D(100, 100, false);
  const wyGraphHillside100 = w.RNGraphPerspective.computeNodeElevationY(0.50, 0.62, 0.5, maxGraphR, fullAmp100, false);
  assert.ok(
    wyGraphHillside100 - maxGraphR * 1.10 >= 0.62 * fullAmp100 + 0.012,
    'graph view hub sphere clears uphill footprint slope at height=100'
  );
  const wyGraphLow20 = w.RNGraphPerspective.computeNodeElevationY(0.95, 1.0, 1.0, maxGraphR, lowAmp20, false);
  assert.ok(
    wyGraphLow20 - maxGraphR * 1.10 >= 1.0 * lowAmp20 + 0.012,
    'graph view hub sphere floats cleanly above terrain peak even at minimum height=20'
  );
  assert.ok(styleCss.includes('#mini-graph-svg { position: relative; display: block; touch-action: none; }'), 'homepage 2D SVG sets touch-action: none');
  assert.ok(graphPageJs.includes('function isTouchInteraction('), 'graph-page.js supports hybrid touch floating-card detection');
  assert.ok(
    graphHtml.includes('.graph-hint {\n      position: absolute;\n      left: 50%;'),
    'graph.html centers bottom hint capsule symmetrically between bottom FABs'
  );
  assert.ok(
    graphHtml.includes('<span class="hint-desktop">') && graphHtml.includes('<span class="hint-touch">'),
    'graph.html provides device-appropriate desktop and touch hint copy'
  );
});

test('3D terrain spheres match 3D force-graph MeshLambertMaterial shading and opaque depth pass', () => {
  const perspectiveSrc = readFileSync(resolve(__dirname, '../docs/graph-perspective.js'), 'utf8');
  assert.ok(
    perspectiveSrc.includes('vec3 shadeLambertSphere(vec3 baseSrgb, vec3 nView, vec3 lightDirView)') &&
      perspectiveSrc.includes('0.60382734 + 0.6 * dotNL') &&
      perspectiveSrc.includes('srgbToLinear') &&
      perspectiveSrc.includes('linearToSrgb') &&
      perspectiveSrc.includes('0.000001'),
    'shared Lambert sphere shader implements Three.js Ambient/Directional lighting and sRGB conversion with zero-pow guard'
  );
  const solidStart = perspectiveSrc.indexOf('var solidFS =');
  const pointVSStart = perspectiveSrc.indexOf('var pointVS =');
  const pointFSStart = perspectiveSrc.indexOf('var pointFS =');
  const shaderReturnStart = perspectiveSrc.indexOf('return {\n      terrainVS:');
  assert.ok(solidStart >= 0 && pointVSStart > solidStart && pointFSStart > pointVSStart && shaderReturnStart > pointFSStart);

  const solidFSSrc = perspectiveSrc.slice(solidStart, pointVSStart);
  const pointFSSrc = perspectiveSrc.slice(pointFSStart, shaderReturnStart);

  assert.ok(
    solidFSSrc.includes('uniform vec3 uLightDirView;') && solidFSSrc.includes('shadeLambertSphere(vColor.rgb, N, uLightDirView)'),
    'solidFS uses shared Lambert sphere shading aligned to world +Y light'
  );
  assert.ok(
    !solidFSSrc.includes('float spec =') && !solidFSSrc.includes('float rim =') && !solidFSSrc.includes('float ring ='),
    'solidFS removes glossy specular, Fresnel rim, and outer bright ring'
  );
  assert.ok(
    pointFSSrc.includes('uniform vec3 uLightDirView;') && pointFSSrc.includes('shadeLambertSphere(vColor.rgb, N, uLightDirView)'),
    'pointFS uses identical shared Lambert sphere shading'
  );
  assert.ok(
    !pointFSSrc.includes('pow(max(0.0, diff), 8.0)') && !pointFSSrc.includes('smoothstep(0.76, 1.0, r2)'),
    'pointFS removes white specular highlight and fuzzy rim falloff'
  );
  assert.ok(
    perspectiveSrc.includes('var lightDirView = [cam.view[4], cam.view[5], cam.view[6]];'),
    'render passes view-space world +Y light direction to sphere shaders'
  );
  assert.ok(
    perspectiveSrc.includes('ptOpaqueCount') &&
      perspectiveSrc.includes('ptDimCount') &&
      !perspectiveSrc.includes('bn.alpha * 0.88'),
    'background point orbs split into opaque depth-writing and dimmed translucent passes without 0.88 alpha fade'
  );
});

test('3D terrain drag rebound uses overdamped viscous settling aligned with 2D and 3D force simulation', () => {
  const gp = require('../docs/graph-perspective.js');
  const rp = gp.REBOUND_PARAMS;
  assert.ok(rp && typeof gp.computeReboundPullBack === 'function', 'exports REBOUND_PARAMS and computeReboundPullBack');

  assert.equal(gp.computeReboundPullBack(0), 0.10, 'isolated nodes stay mostly where dropped');
  const pb1 = gp.computeReboundPullBack(1);
  assert.ok(pb1 > 0.30 && pb1 < 0.42, `leaf node pullBack (${pb1}) sits gently between 0.30 and 0.42`);
  const pb30 = gp.computeReboundPullBack(30);
  assert.ok(pb30 <= 0.58 && pb30 > pb1, `hub node pullBack (${pb30}) stays bounded <= 0.58`);

  const mainDamp = 1 - rp.velocityDecay;
  const mainZeta = -Math.log(mainDamp) / (2 * Math.sqrt(rp.kSpring));
  assert.ok(mainZeta >= 1.0, `primary rebound must be overdamped (zeta=${mainZeta.toFixed(3)} >= 1.0)`);

  const nbDamp = 1 - rp.nbVelocityDecay;
  const nbZeta = -Math.log(nbDamp) / (2 * Math.sqrt(rp.nbSpring));
  assert.ok(nbZeta >= 1.0, `neighbor rebound must be overdamped (zeta=${nbZeta.toFixed(3)} >= 1.0)`);

  // Simulate 100-unit drag release over 120 frames (dtSteps = 1)
  for (const nbCount of [0, 1, 25]) {
    const pullBack = gp.computeReboundPullBack(nbCount);
    const eqX = 100 * (1 - pullBack);
    let x = 100;
    let vx = 0;
    let maxSpeed = 0;
    let overshoot = 0;
    for (let f = 0; f < 120; f++) {
      const fx = (eqX - x) * rp.kSpring;
      vx = (vx + fx) * mainDamp;
      x += vx;
      maxSpeed = Math.max(maxSpeed, Math.abs(vx));
      if (x < eqX) overshoot = Math.max(overshoot, eqX - x);
    }
    assert.equal(overshoot, 0, `nbCount=${nbCount}: zero slingshot overshoot past eqX`);
    assert.ok(maxSpeed < 4, `nbCount=${nbCount}: gentle peak speed (${maxSpeed.toFixed(2)} < 4)`);
    assert.ok(Math.abs(eqX - x) < 0.5, `nbCount=${nbCount}: settles within 0.5 units of eqX`);
  }

  // Verify fixed-timestep substepping keeps low-FPS (10fps = 6 substeps/frame) convergent with 60fps
  const perspectiveSrc = readFileSync(resolve(__dirname, '../docs/graph-perspective.js'), 'utf8');
  assert.ok(
    perspectiveSrc.includes('Math.ceil(totalTicks)') && perspectiveSrc.includes('var subDt = totalTicks / subSteps;'),
    'stepReboundAnim uses wall-clock-synchronized fixed substeps across slow frames'
  );
  const pbHub = gp.computeReboundPullBack(25);
  const eqHub = 100 * (1 - pbHub);
  let x10fps = 100;
  let v10fps = 0;
  let overshoot10fps = 0;
  const subDamp10 = Math.pow(mainDamp, 1.0);
  for (let frame = 0; frame < 20; frame++) {
    for (let s = 0; s < 6; s++) {
      const fx = (eqHub - x10fps) * rp.kSpring;
      v10fps = (v10fps + fx) * subDamp10;
      x10fps += v10fps;
      if (x10fps < eqHub) overshoot10fps = Math.max(overshoot10fps, eqHub - x10fps);
    }
  }
  assert.equal(overshoot10fps, 0, '10fps substepped rebound produces zero overshoot past eqHub');
  assert.ok(Math.abs(eqHub - x10fps) < 0.5, '10fps substepped rebound converges within 0.5 units in 2s');
});

test('homepage 3D node drag resolves 2D circle overlaps upon switching back to 2D', async () => {
  const dom = new JSDOM(indexHtml, { url: 'https://example.test/', runScripts: 'outside-only' });
  const w = dom.window;
  const mock = makeMockCanvasEnv();
  const origGetContext = w.HTMLCanvasElement.prototype.getContext;
  w.HTMLCanvasElement.prototype.getContext = function (type) {
    if (type === 'webgl2' || type === 'webgl' || type === 'experimental-webgl') return mock.gl;
    if (type === '2d') return mock.ctx2d;
    return origGetContext ? origGetContext.call(this, type) : null;
  };
  w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

  const denseGraph = {
    communities: [
      { id: 'c-rl', label: '强化学习' },
      { id: 'c-ctrl', label: '运动控制' },
    ],
    nodes: [
      { id: 'n1', label: 'PPO', type: 'method', community: 'c-rl' },
      { id: 'n2', label: 'MPC', type: 'method', community: 'c-ctrl' },
      { id: 'n3', label: 'Sim2Real', type: 'concept', community: 'c-rl' },
      { id: 'n4', label: 'WBC', type: 'method', community: 'c-ctrl' },
      { id: 'n5', label: 'VLA', type: 'method', community: 'c-rl' },
    ],
    edges: [
      { source: 'n1', target: 'n2' },
      { source: 'n1', target: 'n3' },
      { source: 'n1', target: 'n4' },
      { source: 'n2', target: 'n4' },
      { source: 'n3', target: 'n5' },
      { source: 'n2', target: 'n5' },
    ],
  };
  w.RNLinkGraph = { ensure: () => Promise.resolve(denseGraph) };
  w.RNGraphTooltip = {
    getCommunityColors: () => ['#5b9cf6', '#34d399'],
    buildCommunityColorMap: () => ({ 'c-rl': '#5b9cf6', 'c-ctrl': '#34d399' }),
    formatTooltipSummary: s => s || '',
    buildNodeTooltipHtml: o => '<div>' + o.title + '</div>' + (o.linkHtml || ''),
    bindBlankDismiss() {},
    bindOutsideDismiss() {},
  };

  w.eval(readFileSync(resolve(__dirname, '../docs/vendor/d3.min.js'), 'utf8'));
  w.eval(readDoc('graph-node-size.js'));
  w.eval(readDoc('graph-preview-labels.js'));
  w.eval(readFileSync(resolve(__dirname, '../docs/graph-perspective.js'), 'utf8'));
  w.eval(miniGraphJs);
  await new Promise((r) => setTimeout(r, 90));

  const stage = w.document.getElementById('mini-graph-perspective-stage');
  const btn2d = w.document.getElementById('miniGraphMode2d');
  const btn3d = w.document.getElementById('miniGraphMode3d');
  stage.getBoundingClientRect = () => ({ left: 0, top: 0, width: 700, height: 480 });
  const installRaf = () => {
    w.requestAnimationFrame = (cb) => w.setTimeout(() => cb(w.performance.now()), 16);
    w.cancelAnimationFrame = (id) => w.clearTimeout(id);
  };
  const removeRaf = () => {
    delete w.requestAnimationFrame;
    delete w.cancelAnimationFrame;
  };

  function assertNo2DOverlapAndSyncedLines(label) {
    const circleNodes = Array.from(w.document.querySelectorAll('#mini-graph-svg .mini-graph-node')).map((el) => {
      const tr = el.getAttribute('transform') || '';
      const m = /translate\(\s*([^,\s]+)\s*,\s*([^)\s]+)\s*\)/.exec(tr);
      const circle = el.querySelector('circle');
      const r = circle ? parseFloat(circle.getAttribute('r')) : 0;
      const text = (el.textContent || '').trim();
      assert.ok(m && Number.isFinite(parseFloat(m[1])) && Number.isFinite(parseFloat(m[2])), `${label}: valid node transform (${text})`);
      return { text, x: parseFloat(m[1]), y: parseFloat(m[2]), r };
    });
    assert.equal(circleNodes.length, denseGraph.nodes.length, `${label}: all 2D nodes rendered`);
    let minGap = Infinity;
    for (let i = 0; i < circleNodes.length; i++) {
      for (let j = i + 1; j < circleNodes.length; j++) {
        const a = circleNodes[i];
        const b = circleNodes[j];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        const gap = dist - (a.r + b.r);
        if (gap < minGap) minGap = gap;
        assert.ok(
          gap >= 4.5,
          `${label}: 2D circles "${a.text}" & "${b.text}" must not overlap (dist=${dist.toFixed(2)}, rSum=${(a.r + b.r).toFixed(2)}, gap=${gap.toFixed(2)})`
        );
      }
    }
    const lines = Array.from(w.document.querySelectorAll('#mini-graph-svg line'));
    assert.equal(lines.length, denseGraph.edges.length, `${label}: all 2D edges rendered`);
    for (const ln of lines) {
      const x1 = parseFloat(ln.getAttribute('x1'));
      const y1 = parseFloat(ln.getAttribute('y1'));
      const x2 = parseFloat(ln.getAttribute('x2'));
      const y2 = parseFloat(ln.getAttribute('y2'));
      const hasStart = circleNodes.some((n) => Math.hypot(n.x - x1, n.y - y1) < 0.2);
      const hasEnd = circleNodes.some((n) => Math.hypot(n.x - x2, n.y - y2) < 0.2);
      assert.ok(hasStart && hasEnd, `${label}: line endpoints (${x1},${y1})->(${x2},${y2}) align with resolved node centers`);
    }
    return minGap;
  }

  // Case 1: Enter 3D, drag a node onto another visible node, release and immediately switch back to 2D
  btn3d.click();
  await new Promise((r) => setTimeout(r, 40));
  installRaf();
  const tList1 = w.RNMiniGraph.getPerspectiveTargets(10);
  assert.ok(tList1.length >= 2, 'at least 2 targets visible in 3D preview');
  const src1 = tList1[0];
  const dst1 = tList1.find((item) => item.id !== src1.id && Math.hypot(item.x - src1.x, item.y - src1.y) > 10) || tList1[1];
  stage.dispatchEvent(new w.MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: src1.x, clientY: src1.y }));
  stage.dispatchEvent(new w.MouseEvent('pointermove', { bubbles: true, button: 0, clientX: dst1.x, clientY: dst1.y }));
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(w.RNMiniGraph.getPerspectiveState().draggingNodeId, src1.id, 'dragged source node in 3D onto sibling');
  stage.dispatchEvent(new w.MouseEvent('pointerup', { bubbles: true, button: 0, clientX: dst1.x, clientY: dst1.y }));
  btn2d.click();
  removeRaf();
  assert.equal(w.RNMiniGraph.getMode(), '2d');
  assertNo2DOverlapAndSyncedLines('immediate-switch-to-2d');

  // Case 2: Re-enter 3D, drag another node onto a neighbor, let rebound progress/settle, then switch to 2D
  btn3d.click();
  await new Promise((r) => setTimeout(r, 40));
  installRaf();
  const tList2 = w.RNMiniGraph.getPerspectiveTargets(10);
  assert.ok(tList2.length >= 2, 'at least 2 targets visible on re-entry');
  const src2 = tList2[tList2.length - 1];
  const dst2 = tList2.find((item) => item.id !== src2.id && Math.hypot(item.x - src2.x, item.y - src2.y) > 10) || tList2[0];
  stage.dispatchEvent(new w.MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: src2.x, clientY: src2.y }));
  stage.dispatchEvent(new w.MouseEvent('pointermove', { bubbles: true, button: 0, clientX: dst2.x, clientY: dst2.y }));
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(w.RNMiniGraph.getPerspectiveState().draggingNodeId, src2.id, 'dragged second source node in 3D onto neighbor');
  stage.dispatchEvent(new w.MouseEvent('pointerup', { bubbles: true, button: 0, clientX: dst2.x, clientY: dst2.y }));
  await new Promise((r) => setTimeout(r, 380));
  btn2d.click();
  removeRaf();
  assert.equal(w.RNMiniGraph.getMode(), '2d');
  assertNo2DOverlapAndSyncedLines('post-rebound-switch-to-2d');
});

test('multi-peak L4 heightfield separates distinct clusters with an authentic lower saddle valley', () => {
  const nodes = [];
  const edges = [];
  for (let i = 0; i < 6; i++) {
    nodes.push({ id: `a${i}`, x: -300 + (i % 3) * 14, y: -15 + Math.floor(i / 3) * 18 });
    nodes.push({ id: `b${i}`, x: 300 + (i % 3) * 14, y: 15 - Math.floor(i / 3) * 18 });
  }
  for (let i = 1; i < 6; i++) {
    edges.push({ source: 'a0', target: `a${i}` });
    edges.push({ source: 'b0', target: `b${i}` });
  }
  const degInfo = perspectiveApi.computeNodeDegrees(nodes, edges);
  const field = perspectiveApi.computeTerrainField(nodes, degInfo, { gridSize: 120, isReduced: true });
  const peakA = perspectiveApi.sampleTerrainHeight(field, field.nodeMeta.a0.wx, field.nodeMeta.a0.wz);
  const peakB = perspectiveApi.sampleTerrainHeight(field, field.nodeMeta.b0.wx, field.nodeMeta.b0.wz);
  const midX = (field.nodeMeta.a0.wx + field.nodeMeta.b0.wx) * 0.5;
  const midZ = (field.nodeMeta.a0.wz + field.nodeMeta.b0.wz) * 0.5;
  const saddle = perspectiveApi.sampleTerrainHeight(field, midX, midZ);
  assert.ok(peakA > 0.6 && peakB > 0.6, 'separated cluster hubs rise into strong peaks');
  assert.ok(saddle < Math.min(peakA, peakB) * 0.55, `valley between clusters stays significantly lower than peaks (${saddle.toFixed(3)} vs ${peakA.toFixed(3)} / ${peakB.toFixed(3)})`);
});

test('mega-hub highlight ribbons are Top-K capped and overlapping 1-hop neighbor labels obey AABB culling', () => {
  const dom = new JSDOM('<!doctype html><html><body><div id="wrap"><div id="stage"></div></div></body></html>', {
    pretendToBeVisual: true,
    url: 'https://example.test/graph.html',
  });
  global.window = dom.window;
  global.document = dom.window.document;
  global.navigator = { hardwareConcurrency: 8, deviceMemory: 8 };
  global.localStorage = dom.window.localStorage;
  global.window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

  const mock = makeMockCanvasEnv();
  const drawnTexts = [];
  const origFillText = mock.ctx2d.fillText.bind(mock.ctx2d);
  const spyCtx2d = new Proxy(mock.ctx2d, {
    get(target, prop) {
      if (prop === 'fillText') {
        return (txt, x, y) => {
          drawnTexts.push({ txt: String(txt), x, y });
          origFillText(txt, x, y);
        };
      }
      return target[prop];
    },
  });

  dom.window.HTMLCanvasElement.prototype.getContext = function getContext(kind) {
    if (kind === 'webgl2') return mock.gl;
    if (kind === '2d') return spyCtx2d;
    return null;
  };
  const wrap = dom.window.document.getElementById('wrap');
  const stage = dom.window.document.getElementById('stage');
  Object.defineProperty(wrap, 'clientWidth', { value: 1200, configurable: true });
  Object.defineProperty(wrap, 'clientHeight', { value: 800, configurable: true });

  const nodes = [{ id: 'hub', label: 'MegaHubNode', x: 0, y: 0, community: 'c1' }];
  const edges = [];
  const focusIds = new Set(['hub']);
  for (let i = 0; i < 180; i++) {
    const id = `n${i}`;
    // First 8 neighbors deliberately cluster very tightly near hub screen coords to test collision culling
    const x = i < 8 ? 6 + (i % 2) * 2 : Math.cos(i * 0.37) * (120 + (i % 5) * 30);
    const y = i < 8 ? 4 + Math.floor(i / 2) * 2 : Math.sin(i * 0.37) * (120 + (i % 5) * 30);
    nodes.push({ id, label: `NeighborLabel_${i}`, x, y, community: i < 90 ? 'c1' : 'c2' });
    edges.push({ source: 'hub', target: id });
    focusIds.add(id);
  }

  let clickedCommunity = null;
  const ctrl = perspectiveApi.createController({
    wrapEl: wrap,
    stageEl: stage,
    nodeCount: nodes.length,
    persist: false,
    getViewportSize: () => ({ width: 1200, height: 800 }),
    getGraphData: () => ({
      nodes,
      edges,
      focusIds,
      sidebarNode: nodes[0],
      getNodeColor: (d) => (d.community === 'c1' ? '#5b9cf6' : '#e87954'),
      getNodeAlpha: () => 1,
    }),
    getCommunityLabels: () => [
      { id: 'c1', label: 'Control', count: 61, x: -40, y: -40, bgColor: '#5b9cf6', textColor: '#ffffff', fontSize: 12 },
      { id: 'c2', label: 'Learning', count: 60, x: 140, y: 120, bgColor: '#e87954', textColor: '#ffffff', fontSize: 12 },
    ],
    onCommunityClick: (cid) => { clickedCommunity = cid; },
    isDark: () => true,
    isEdgesVisible: () => true,
  });

  assert.equal(ctrl.setEnabled(true, { silent: true, instant: true }), true);
  const dbg = ctrl.getDebugState();
  assert.ok(dbg.fieldStats.hiEdgeCount > 0 && dbg.fieldStats.hiEdgeCount <= 64, `hiEdgeCount capped at <= 64 (got ${dbg.fieldStats.hiEdgeCount})`);
  assert.ok(drawnTexts.some((t) => t.txt === 'MegaHubNode'), 'primary selected node label is drawn');
  const tightClusterDrawn = drawnTexts.filter((t) => /^NeighborLabel_[0-7]$/.test(t.txt));
  assert.ok(tightClusterDrawn.length <= 2, `tightly stacked 1-hop neighbor labels are culled via AABB (${tightClusterDrawn.length} drawn)`);

  // Verify community hulls & clickable community capsule hitboxes
  const hullCheck = perspectiveApi.buildCommunityHullSegments(
    nodes.map((n) => ({
      visible: true,
      node: n,
      wx: n.x / 350,
      wz: n.y / 350,
      rgb: [0.35, 0.6, 0.96],
    })),
    [
      { id: 'c1', label: 'Control', bgColor: '#5b9cf6' },
      { id: 'c2', label: 'Learning', bgColor: '#e87954' },
    ],
    {
      gridSize: 16,
      extent: 1.35,
      heights: new Float32Array(256),
    },
    0.46,
    null,
    null
  );
  assert.equal(hullCheck.hullCount, 2, 'buildCommunityHullSegments builds draped hulls for distinct communities');
  assert.equal(hullCheck.positions.length / 3, hullCheck.colors.length / 4, 'hull position/color buffer counts match');

  const hitboxes = ctrl.getCommunityHitboxes();
  assert.ok(hitboxes.length >= 1, 'community capsules expose clickable screen hitboxes');
  const hb = hitboxes[0];
  const cx = (hb.x0 + hb.x1) * 0.5;
  const cy = (hb.y0 + hb.y1) * 0.5;
  stage.dispatchEvent(new dom.window.MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: cx, clientY: cy }));
  stage.dispatchEvent(new dom.window.MouseEvent('pointerup', { bubbles: true, button: 0, clientX: cx, clientY: cy }));
  assert.equal(clickedCommunity, hb.id, 'clicking community capsule hitbox triggers onCommunityClick');

  // Camera off-center projection/unprojection round-trip & sidebar offset / frameNodes / morph APIs
  const cam = perspectiveApi.buildCameraMatrices(
    { pitch: 36, yaw: -18 },
    { distance: 1.92, targetX: 0.1, targetY: 0.08, targetZ: -0.05, offsetPx: 150 },
    1440 / 900,
    1440
  );
  const samplePt = [0.18, 0.14, -0.06];
  const projected = perspectiveApi.projectWorldToScreen(samplePt[0], samplePt[1], samplePt[2], cam.viewProj, 1440, 900);
  assert.ok(projected, 'projects world point under off-center frustum');
  const unproj = perspectiveApi.unprojectScreenToPlaneY(projected[0], projected[1], samplePt[1], cam, 1440, 900);
  assert.ok(unproj && Math.hypot(unproj[0] - samplePt[0], unproj[2] - samplePt[2]) < 1e-4, 'unprojectScreenToPlaneY inverts off-center frustum projection accurately');

  ctrl.setSidebarOffset(150);
  ctrl.frameNodes(['hub', 'n1', 'n2']);
  ctrl.syncData(true, { morph: true });
  const nextDbg = ctrl.getDebugState();
  assert.equal(nextDbg.camera.offsetPx, 150, 'setSidebarOffset updates camera frustum offset');

  ctrl.destroy();
  delete global.window;
  delete global.document;
  delete global.navigator;
  delete global.localStorage;
});

test('graph.html ships direct top-bar 3-mode switcher, terrain legend strip, sidebar metrics bar, and URL deep-link sync', () => {
  assert.ok(graphHtml.includes('id="toolbar-view-mode"'), 'top toolbar includes 3-mode view switcher');
  assert.ok(graphHtml.includes('id="toolbar-view-perspective"'), 'top toolbar includes 3D terrain direct trigger button');
  assert.ok(graphHtml.includes('id="graph-terrain-legend"'), 'graph.html includes compact terrain legend strip');
  assert.ok(graphHtml.includes('id="sb-metrics"'), 'sidebar includes node degree/date metrics bar');
  assert.ok(graphPageJs.includes('function syncGraphUrlParams('), 'graph-page.js syncs view/focus/community params to URL');
  assert.ok(graphHtml.includes('#graph-wrap.is-perspective-mode.sidebar-open'), '3D terrain keeps full-bleed canvas width behind open sidebar');
});

function makePostFxSpyEnv() {
  const base = makeMockCanvasEnv();
  const shaderSources = [];
  const uniformValues = {};
  const frames = [];
  const overrides = {
    FRAMEBUFFER: 0x8d40,
    RENDERBUFFER: 0x8d41,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_ATTACHMENT: 0x8d00,
    DEPTH_COMPONENT16: 0x81a5,
    FRAMEBUFFER_COMPLETE: 0x8cd5,
    TEXTURE_2D: 0x0de1,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    LINEAR: 0x2601,
    CLAMP_TO_EDGE: 0x812f,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    createFramebuffer: () => ({}),
    createTexture: () => ({}),
    createRenderbuffer: () => ({}),
    checkFramebufferStatus: () => 0x8cd5,
    shaderSource(_s, src) { shaderSources.push(String(src)); },
    getUniformLocation(_p, name) { return name; },
    uniform1f(loc, val) {
      if (typeof loc === 'string') uniformValues[loc] = val;
    },
    uniform3f(loc, x, y, z) {
      if (typeof loc === 'string') uniformValues[loc] = [x, y, z];
    },
    drawElements(mode, count, type, offset) {
      frames.push({
        uForceSettle: uniformValues.uForceSettle,
        uHeightScale: uniformValues.uHeightScale,
        uHeightAmp: uniformValues.uHeightAmp,
        uEye: Array.isArray(uniformValues.uEye) ? uniformValues.uEye.slice() : null,
      });
      return base.gl.drawElements(mode, count, type, offset);
    },
  };
  const gl = new Proxy(base.gl, {
    get(target, prop) {
      if (Object.prototype.hasOwnProperty.call(overrides, prop)) return overrides[prop];
      return target[prop];
    },
  });
  return { gl, ctx2d: base.ctx2d, shaderSources, uniformValues, frames };
}

test('homepage 3D preview enables Y1 softPeakHighlight without altering light mode or default graph.html terrain', async () => {
  assert.match(miniGraphJs, /softPeakHighlight:\s*true/, 'mini-graph.js configures softPeakHighlight: true');

  const prevGlobals = {
    window: global.window,
    document: global.document,
    navigator: global.navigator,
    localStorage: global.localStorage,
  };

  // 1) Verify homepage mini-graph 3D preview uses Y1 dark peak ramp, FBO compression, and restrained Bloom
  const homeDom = new JSDOM(indexHtml, { url: 'https://example.test/', runScripts: 'outside-only' });
  const hw = homeDom.window;
  const homeSpy = makePostFxSpyEnv();
  hw.HTMLCanvasElement.prototype.getContext = function (type) {
    if (type === 'webgl2' || type === 'webgl' || type === 'experimental-webgl') return homeSpy.gl;
    if (type === '2d') return homeSpy.ctx2d;
    return null;
  };
  Object.defineProperty(hw.navigator, 'hardwareConcurrency', { value: 8, configurable: true });
  Object.defineProperty(hw.navigator, 'deviceMemory', { value: 8, configurable: true });
  hw.devicePixelRatio = 2;
  hw.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

  const syntheticGraph = {
    communities: [{ id: 'c-rl', label: '强化学习' }, { id: 'c-ctrl', label: '运动控制' }],
    nodes: [
      { id: 'n1', label: 'PPO', type: 'method', community: 'c-rl', summary: 'Policy gradient' },
      { id: 'n2', label: 'MPC', type: 'method', community: 'c-ctrl', summary: 'Model predictive control' },
    ],
    edges: [{ source: 'n1', target: 'n2' }],
  };
  hw.RNLinkGraph = { ensure: () => Promise.resolve(syntheticGraph) };
  hw.RNGraphTooltip = {
    getCommunityColors: () => ['#5b9cf6', '#34d399'],
    buildCommunityColorMap: () => ({ 'c-rl': '#5b9cf6', 'c-ctrl': '#34d399' }),
    formatTooltipSummary: s => s || '',
    buildNodeTooltipHtml: o => '<div>' + o.title + '</div>',
    bindBlankDismiss() {},
    bindOutsideDismiss() {},
  };

  hw.eval(readFileSync(resolve(__dirname, '../docs/vendor/d3.min.js'), 'utf8'));
  hw.eval(readDoc('graph-node-size.js'));
  hw.eval(readDoc('graph-preview-labels.js'));
  hw.eval(readFileSync(resolve(__dirname, '../docs/graph-perspective.js'), 'utf8'));
  hw.eval(miniGraphJs);
  await new Promise((r) => setTimeout(r, 80));

  hw.document.getElementById('miniGraphMode3d').click();
  await new Promise((r) => setTimeout(r, 50));

  const homeState = hw.RNMiniGraph.getPerspectiveState();
  assert.equal(homeState.tier, 'full', 'homepage 3D test runs in full tier so post-processing runs');
  const homeTerrainFs = homeSpy.shaderSources.find((s) => s.includes('terrainRampDark'));
  const homePostFs = homeSpy.shaderSources.find((s) => s.includes('uBloomAmp'));
  assert.ok(homeTerrainFs && homeTerrainFs.includes('vec3(0.950, 0.780, 0.300)'), 'homepage 3D compiles Y1 bright gold c3 ramp');
  assert.ok(homeTerrainFs.includes('peakMax > 0.86'), 'homepage 3D compresses peak saturation before 8-bit FBO write');
  assert.ok(homePostFs && homePostFs.includes('mx > 0.86'), 'homepage postFS uses Y1 soft ceiling');
  assert.equal(homeSpy.uniformValues.uThreshold, 0.88, 'dark homepage 3D raises Bloom threshold to 0.88');
  assert.equal(homeSpy.uniformValues.uBloomAmp, 0.06, 'dark homepage 3D lowers Bloom amp to 0.06');

  // Switch to light mode -> light Bloom parameters remain unchanged
  hw.document.documentElement.setAttribute('data-theme', 'light');
  await new Promise((r) => setTimeout(r, 60));
  assert.equal(homeSpy.uniformValues.uThreshold, 0.88, 'light homepage 3D preserves Bloom threshold 0.88');
  assert.equal(homeSpy.uniformValues.uBloomAmp, 0.10, 'light homepage 3D preserves Bloom amp 0.10');
  homeDom.window.close();

  // 2) Verify default createController (used by graph.html) retains baseline shaders and Bloom
  const fullDom = new JSDOM('<!doctype html><html><body><div id="wrap"><div id="stage"></div></div></body></html>', {
    pretendToBeVisual: true,
    url: 'https://example.test/graph.html',
  });
  global.window = fullDom.window;
  global.document = fullDom.window.document;
  global.navigator = { hardwareConcurrency: 8, deviceMemory: 8 };
  global.localStorage = fullDom.window.localStorage;
  global.window.devicePixelRatio = 2;
  global.window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

  const fullSpy = makePostFxSpyEnv();
  fullDom.window.HTMLCanvasElement.prototype.getContext = function (type) {
    if (type === 'webgl2') return fullSpy.gl;
    if (type === '2d') return fullSpy.ctx2d;
    return null;
  };
  const wrap = fullDom.window.document.getElementById('wrap');
  const stage = fullDom.window.document.getElementById('stage');
  Object.defineProperty(wrap, 'clientWidth', { value: 1200, configurable: true });
  Object.defineProperty(wrap, 'clientHeight', { value: 800, configurable: true });

  const ctrl = perspectiveApi.createController({
    wrapEl: wrap,
    stageEl: stage,
    persist: false,
    getGraphData: () => ({
      nodes: [
        { id: 'a', label: 'A', x: 0, y: 0, community: 'c1' },
        { id: 'b', label: 'B', x: 60, y: 40, community: 'c1' },
      ],
      edges: [{ source: 'a', target: 'b' }],
      getNodeColor: () => '#5b9cf6',
      getNodeAlpha: () => 1,
    }),
    isDark: () => true,
  });

  try {
    assert.equal(ctrl.setEnabled(true, { silent: true, instant: true }), true);
    const fullTerrainFs = fullSpy.shaderSources.find((s) => s.includes('terrainRampDark'));
    const fullPostFs = fullSpy.shaderSources.find((s) => s.includes('uBloomAmp'));
    assert.ok(fullTerrainFs && fullTerrainFs.includes('vec3(0.915, 0.615, 0.275)'), 'default terrain keeps baseline ramp without softPeakHighlight');
    assert.ok(!fullTerrainFs.includes('peakMax > 0.86'), 'default terrain omits preview-only peak compression');
    assert.ok(fullPostFs && fullPostFs.includes('mx > 0.84'), 'default postFS preserves 0.84 knee');
    assert.equal(fullSpy.uniformValues.uThreshold, 0.62, 'default dark terrain preserves Bloom threshold 0.62');
    assert.equal(fullSpy.uniformValues.uBloomAmp, 0.32, 'default dark terrain preserves Bloom amp 0.32');
  } finally {
    ctrl.destroy();
    fullDom.window.close();
    for (const key of Object.keys(prevGlobals)) {
      if (prevGlobals[key] === undefined) delete global[key];
      else global[key] = prevGlobals[key];
    }
  }
});

test('3D terrain panning moves projected scene along pointer direction for desktop drag and two-finger touch across yaw/pitch', () => {
  const dom = new JSDOM('<!doctype html><div id="wrap"><div id="stage"></div></div>', {
    url: 'https://example.test/',
    runScripts: 'outside-only',
  });
  const w = dom.window;
  const mock = makeMockCanvasEnv();
  const origGetContext = w.HTMLCanvasElement.prototype.getContext;
  w.HTMLCanvasElement.prototype.getContext = function (type) {
    if (type === 'webgl2' || type === 'webgl' || type === 'experimental-webgl') return mock.gl;
    if (type === '2d') return mock.ctx2d;
    return origGetContext ? origGetContext.call(this, type) : null;
  };
  w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  w.eval(readFileSync(resolve(__dirname, '../docs/graph-perspective.js'), 'utf8'));

  const wrapEl = w.document.getElementById('wrap');
  const stageEl = w.document.getElementById('stage');
  stageEl.getBoundingClientRect = () => ({ left: 0, top: 0, width: 1280, height: 720 });

  const nodes = [
    { id: 'n1', label: 'A', x: -100, y: -60 },
    { id: 'n2', label: 'B', x: 0, y: 0 },
    { id: 'n3', label: 'C', x: 100, y: 60 },
  ];
  const edges = [
    { source: 'n1', target: 'n2' },
    { source: 'n2', target: 'n3' },
  ];

  const ctrl = w.RNGraphPerspective.createController({
    wrapEl,
    stageEl,
    nodeCount: nodes.length,
    persist: false,
    allowTouchOrbit: true,
    allowNodeDrag: false,
    defaultDistance: 1.72,
    getViewportSize: () => ({ width: 1280, height: 720 }),
    getGraphData: () => ({ nodes, edges }),
  });

  try {
    assert.equal(ctrl.setEnabled(true, { instant: true }), true);

    const projectOrigin = () => {
      const st = ctrl.getDebugState();
      const cam = w.RNGraphPerspective.buildCameraMatrices(st.params, st.camera, 1280 / 720, 1280);
      return w.RNGraphPerspective.projectWorldToScreen(0, 0.08, 0, cam.viewProj, 1280, 720);
    };

    const makePointer = (type, { id = 1, pointerType = 'mouse', isPrimary = true, button = 0, shiftKey = false, x = 0, y = 0 }) => {
      const ev = new w.MouseEvent(type, { bubbles: true, button, shiftKey, clientX: x, clientY: y });
      Object.defineProperty(ev, 'pointerId', { value: id });
      Object.defineProperty(ev, 'pointerType', { value: pointerType });
      Object.defineProperty(ev, 'isPrimary', { value: isPrimary });
      return ev;
    };

    const dragMousePan = (opts, x0, y0, x1, y1) => {
      stageEl.dispatchEvent(makePointer('pointerdown', { ...opts, x: x0, y: y0 }));
      stageEl.dispatchEvent(makePointer('pointermove', { ...opts, x: x1, y: y1 }));
      stageEl.dispatchEvent(makePointer('pointerup', { ...opts, x: x1, y: y1 }));
    };

    const angles = [
      { pitch: 36, yaw: 0 },
      { pitch: 36, yaw: -18 },
      { pitch: 36, yaw: 90 },
      { pitch: 36, yaw: 135 },
      { pitch: 76, yaw: 0 },
    ];

    for (const { pitch, yaw } of angles) {
      ctrl.resetDefaults();
      ctrl.setParam('pitch', pitch);
      ctrl.setParam('yaw', yaw);

      const beforeRight = projectOrigin();
      dragMousePan({ button: 2 }, 600, 360, 660, 360);
      const afterRight = projectOrigin();
      assert.ok(afterRight[0] > beforeRight[0] + 10, `right-drag right pan moves scene right at pitch=${pitch}, yaw=${yaw}`);
      assert.ok(Math.abs(afterRight[1] - beforeRight[1]) < 1, `right-drag right pan keeps screen Y steady at pitch=${pitch}, yaw=${yaw}`);

      ctrl.resetDefaults();
      ctrl.setParam('pitch', pitch);
      ctrl.setParam('yaw', yaw);

      const beforeDown = projectOrigin();
      dragMousePan({ button: 2 }, 600, 360, 600, 420);
      const afterDown = projectOrigin();
      assert.ok(afterDown[1] > beforeDown[1] + 10, `right-drag down pan moves scene down at pitch=${pitch}, yaw=${yaw}`);
      assert.ok(Math.abs(afterDown[0] - beforeDown[0]) < 1, `right-drag down pan keeps screen X steady at pitch=${pitch}, yaw=${yaw}`);

      ctrl.resetDefaults();
      ctrl.setParam('pitch', pitch);
      ctrl.setParam('yaw', yaw);

      const beforeUp = projectOrigin();
      dragMousePan({ button: 2 }, 600, 360, 600, 300);
      const afterUp = projectOrigin();
      assert.ok(afterUp[1] < beforeUp[1] - 10, `right-drag up pan moves scene up at pitch=${pitch}, yaw=${yaw}`);
      assert.ok(Math.abs(afterUp[0] - beforeUp[0]) < 1, `right-drag up pan keeps screen X steady at pitch=${pitch}, yaw=${yaw}`);
    }

    // Shift + left-drag pan downward
    ctrl.resetDefaults();
    ctrl.setParam('pitch', 36);
    ctrl.setParam('yaw', -18);
    const beforeShift = projectOrigin();
    dragMousePan({ button: 0, shiftKey: true }, 600, 360, 600, 420);
    const afterShift = projectOrigin();
    assert.ok(afterShift[1] > beforeShift[1] + 10, 'Shift+left-drag down moves scene down');

    // Two-finger touch pan downward (distance unchanged)
    ctrl.resetDefaults();
    ctrl.setParam('pitch', 36);
    ctrl.setParam('yaw', -18);
    const distBefore = ctrl.getDebugState().camera.distance;
    const beforeTouch = projectOrigin();
    stageEl.dispatchEvent(makePointer('pointerdown', { id: 1, pointerType: 'touch', isPrimary: true, x: 200, y: 200 }));
    stageEl.dispatchEvent(makePointer('pointerdown', { id: 2, pointerType: 'touch', isPrimary: false, x: 320, y: 200 }));
    stageEl.dispatchEvent(makePointer('pointermove', { id: 1, pointerType: 'touch', isPrimary: true, x: 200, y: 260 }));
    stageEl.dispatchEvent(makePointer('pointermove', { id: 2, pointerType: 'touch', isPrimary: false, x: 320, y: 260 }));
    stageEl.dispatchEvent(makePointer('pointerup', { id: 1, pointerType: 'touch', isPrimary: true, x: 200, y: 260 }));
    stageEl.dispatchEvent(makePointer('pointerup', { id: 2, pointerType: 'touch', isPrimary: false, x: 320, y: 260 }));
    const afterTouch = projectOrigin();
    const distAfter = ctrl.getDebugState().camera.distance;
    assert.ok(afterTouch[1] > beforeTouch[1] + 10, 'two-finger touch down pan moves scene down');
    assert.ok(Math.abs(distAfter - distBefore) < 0.01, 'two-finger parallel pan preserves camera distance');
  } finally {
    ctrl.destroy();
    dom.window.close();
  }
});

test('3D terrain entry transitions directly from top-down to oblique view without radial bloom, height swell, or distance zoom', () => {
  const runScenario = (reducedMotion) => {
    const dom = new JSDOM('<!doctype html><div id="wrap"><div id="stage"></div></div>', {
      url: 'https://example.test/graph.html',
      runScripts: 'outside-only',
    });
    const w = dom.window;
    const spy = makePostFxSpyEnv();
    const origGetContext = w.HTMLCanvasElement.prototype.getContext;
    w.HTMLCanvasElement.prototype.getContext = function (type) {
      if (type === 'webgl2' || type === 'webgl' || type === 'experimental-webgl') return spy.gl;
      if (type === '2d') return spy.ctx2d;
      return origGetContext ? origGetContext.call(this, type) : null;
    };
    Object.defineProperty(w.navigator, 'hardwareConcurrency', { value: 8, configurable: true });
    Object.defineProperty(w.navigator, 'deviceMemory', { value: 8, configurable: true });
    w.matchMedia = (q) => ({
      matches: !!reducedMotion && String(q).includes('prefers-reduced-motion'),
      addEventListener() {},
      removeEventListener() {},
    });

    let fakeNow = 1000;
    Object.defineProperty(w.performance, 'now', { value: () => fakeNow, configurable: true });
    const rafQueue = [];
    let nextRafId = 1;
    w.requestAnimationFrame = (cb) => {
      const id = nextRafId++;
      rafQueue.push({ id, cb });
      return id;
    };
    w.cancelAnimationFrame = (id) => {
      const idx = rafQueue.findIndex((item) => item.id === id);
      if (idx >= 0) rafQueue.splice(idx, 1);
    };

    w.eval(readFileSync(resolve(__dirname, '../docs/graph-perspective.js'), 'utf8'));

    const wrapEl = w.document.getElementById('wrap');
    const stageEl = w.document.getElementById('stage');
    stageEl.getBoundingClientRect = () => ({ left: 0, top: 0, width: 1280, height: 720 });

    const nodes = [
      { id: 'n1', label: 'A', x: -120, y: -60 },
      { id: 'n2', label: 'B', x: 0, y: 0 },
      { id: 'n3', label: 'C', x: 120, y: 60 },
    ];
    const edges = [
      { source: 'n1', target: 'n2' },
      { source: 'n2', target: 'n3' },
    ];

    let buildCalls = 0;
    const ctrl = w.RNGraphPerspective.createController({
      wrapEl,
      stageEl,
      nodeCount: nodes.length,
      persist: false,
      defaultDistance: 1.92,
      getViewportSize: () => ({ width: 1280, height: 720 }),
      getGraphData: () => {
        buildCalls += 1;
        // Simulate expensive initial terrain build (200ms) on first render
        if (buildCalls === 1) fakeNow += 200;
        return { nodes, edges };
      },
    });

    try {
      assert.equal(ctrl.setEnabled(true), true);
      if (reducedMotion) {
        assert.equal(ctrl.getDebugState().entryAnimating, false, 'reduced motion skips entry transition immediately');
        const last = spy.frames[spy.frames.length - 1];
        assert.ok(last && last.uEye, 'reduced motion renders final frame');
        const dist = Math.hypot(last.uEye[0], last.uEye[1] - 0.08, last.uEye[2]);
        const pitch = Math.asin((last.uEye[1] - 0.08) / dist) * (180 / Math.PI);
        const yaw = Math.atan2(last.uEye[0], last.uEye[2]) * (180 / Math.PI);
        assert.equal(last.uForceSettle, 1);
        assert.equal(last.uHeightScale, 1);
        assert.ok(Math.abs(pitch - 38) < 0.2, `reduced tier settles directly at target pitch (got ${pitch.toFixed(2)})`);
        assert.ok(Math.abs(yaw - (-14)) < 0.2, `reduced tier settles directly at target yaw (got ${yaw.toFixed(2)})`);
        return;
      }

      assert.equal(ctrl.getDebugState().entryAnimating, true, 'non-reduced entry starts smooth top-down to oblique transition');
      for (let step = 0; step < 20 && ctrl.getDebugState().entryAnimating; step++) {
        const next = rafQueue.shift();
        assert.ok(next, `expected animation frame at step ${step}`);
        fakeNow += step === 0 ? 200 : (step === 1 ? 16 : 64);
        next.cb(fakeNow);
      }
      assert.equal(ctrl.getDebugState().entryAnimating, false, 'entry transition completes within 20 steps');
      assert.ok(spy.frames.length >= 10, `expected >= 10 rendered frames, got ${spy.frames.length}`);

      const pitches = [];
      const yaws = [];
      for (let i = 0; i < spy.frames.length; i++) {
        const f = spy.frames[i];
        assert.equal(f.uForceSettle, 1, `frame ${i}: uForceSettle stays 1 (no radial contraction/bloom)`);
        assert.equal(f.uHeightScale, 1, `frame ${i}: uHeightScale stays 1 (no terrain height swell)`);
        assert.ok(Array.isArray(f.uEye), `frame ${i}: camera eye uniform captured`);
        const dx = f.uEye[0];
        const dy = f.uEye[1] - 0.08;
        const dz = f.uEye[2];
        const orbitDist = Math.hypot(dx, dy, dz);
        assert.ok(
          Math.abs(orbitDist - 1.92) < 1e-4,
          `frame ${i}: orbit distance stays constant at 1.92 (got ${orbitDist.toFixed(5)})`
        );
        pitches.push(Math.asin(dy / orbitDist) * (180 / Math.PI));
        yaws.push(Math.atan2(dx, dz) * (180 / Math.PI));
      }

      assert.ok(Math.abs(pitches[0] - 78) < 0.1, `frame 0 starts at top-down 78° pitch (got ${pitches[0].toFixed(2)})`);
      assert.ok(Math.abs(pitches[1] - 78) < 0.1, `first rAF anchors clock after GPU frame 0 stall at 78° pitch (got ${pitches[1].toFixed(2)})`);
      assert.ok(pitches[2] > 72, `frame 2 (16ms after first rAF) still starts near top-down (got ${pitches[2].toFixed(2)})`);
      assert.ok(Math.abs(pitches[pitches.length - 1] - 36) < 0.2, `final frame lands on 36° pitch (got ${pitches[pitches.length - 1].toFixed(2)})`);
      assert.ok(Math.abs(yaws[0]) < 0.2, `frame 0 starts at 0° yaw (got ${yaws[0].toFixed(2)})`);
      assert.ok(Math.abs(yaws[yaws.length - 1] - (-18)) < 0.2, `final frame lands on -18° yaw (got ${yaws[yaws.length - 1].toFixed(2)})`);

      for (let i = 1; i < pitches.length; i++) {
        assert.ok(pitches[i] <= pitches[i - 1] + 1e-4, `pitch transitions monotonically top-down -> oblique (${pitches[i - 1].toFixed(2)} -> ${pitches[i].toFixed(2)})`);
        assert.ok(yaws[i] <= yaws[i - 1] + 1e-4, `yaw transitions monotonically 0° -> -18° (${yaws[i - 1].toFixed(2)} -> ${yaws[i].toFixed(2)})`);
      }
    } finally {
      ctrl.destroy();
      dom.window.close();
    }
  };

  runScenario(false);
  runScenario(true);
});

test('3D previews place as many labels as fit, reuse text metrics and respect zoom', () => {
  const dom = new JSDOM('<div><div id="stage"></div></div>', { runScripts: 'outside-only' });
  const w = dom.window;
  const stageEl = w.document.getElementById('stage');
  const { gl, ctx2d } = makeMockCanvasEnv();
  const boxes = [];
  let measures = 0;
  ctx2d.measureText = text => { measures++; return { width: text.length * 6 }; };
  ctx2d.clearRect = () => { boxes.length = 0; };
  ctx2d.roundRect = (x, y, width, height) => boxes.push({ x, y, width, height });
  ctx2d.fillText = text => { boxes.at(-1).text = text; };
  w.HTMLCanvasElement.prototype.getContext = kind => kind === '2d' ? ctx2d : gl;
  w.matchMedia = q => ({ matches: q.includes('prefers-reduced-motion') });
  w.eval(readDoc('graph-preview-labels.js'));
  w.eval(readDoc('graph-perspective.js'));
  const viewport = { width: 900, height: 600 };
  const nodes = Array.from({ length: 25 }, (_, i) => ({
    id: 'n' + i, label: i === 12 ? 'PPO (Proximal Policy Optimization)' : 'Node ' + i,
    x: (i % 5) * 100, y: Math.floor(i / 5) * 100,
  }));
  const ctrl = w.RNGraphPerspective.createController({
    wrapEl: stageEl.parentNode, stageEl, persist: false, nodeCount: nodes.length,
    adaptivePreviewLabels: true, usePreviewTerrainHeight: true,
    getViewportSize: () => viewport,
    getGraphData: () => ({ nodes, edges: [], sidebarNode: nodes[12] }),
  });
  function checkBounds() {
    assert.ok(boxes.length > 0, 'preview retains labels at this zoom');
    for (const [i, a] of boxes.entries()) {
      assert.ok(a.x >= 0 && a.x + a.width <= viewport.width && a.y >= 0 && a.y + a.height <= viewport.height);
      for (const b of boxes.slice(i + 1)) {
        assert.ok(a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y);
      }
    }
  }
  try {
    assert.equal(ctrl.setEnabled(true, { instant: true }), true);
    assert.ok(boxes.length > 9, 'a sparse preview is not limited to the full graph budget');
    checkBounds();
    assert.ok(boxes.some(b => b.text === 'PPO'));
    const initial = measures;
    ctrl.syncViewport();
    ctrl.refreshTheme();
    assert.equal(measures, initial);
    for (let i = 0; i < 5; i++) {
      stageEl.dispatchEvent(new w.WheelEvent('wheel', { deltaY: -100, clientX: 450, clientY: 300 }));
      checkBounds();
    }
    assert.ok(boxes.some(b => b.text === nodes[12].label));
    for (let i = 0; i < 14; i++) {
      stageEl.dispatchEvent(new w.WheelEvent('wheel', { deltaY: 100, clientX: 450, clientY: 300 }));
      checkBounds();
    }
    viewport.width = 300;
    viewport.height = 188;
    ctrl.syncViewport();
    checkBounds();
  } finally {
    ctrl.destroy();
    w.close();
  }
});

test('mobile homepage coalesces orbit events into one draw and restores full detail after release', async () => {
  const dom = new JSDOM(indexHtml, { url: 'https://example.test/', runScripts: 'outside-only' });
  const w = dom.window;
  const { gl, ctx2d, stats } = makeMockCanvasEnv();
  w.matchMedia = q => ({ matches: q.includes('pointer: coarse'), addEventListener() {}, removeEventListener() {} });
  w.devicePixelRatio = 3;
  w.HTMLCanvasElement.prototype.getContext = kind => kind === '2d' ? ctx2d : gl;
  const counts = [];
  gl.drawElements = (_mode, count) => counts.push(count);
  w.RNLinkGraph = { ensure: async () => ({
    nodes: [{ id: 'one', label: 'PPO' }, { id: 'two', label: 'MPC' }],
    edges: [{ source: 'one', target: 'two' }],
  }) };
  try {
    for (const file of ['vendor/d3.min.js', 'graph-node-size.js', 'graph-preview-labels.js', 'graph-perspective.js', 'mini-graph.js']) {
      w.eval(readDoc(file));
    }
    await new Promise(setImmediate);
    w.document.getElementById('miniGraphMode3d').click();
    const stage = w.document.getElementById('mini-graph-perspective-stage');
    const canvas = stage.querySelector('.graph-terrain-gl');
    const labels = stage.querySelector('.graph-terrain-labels');
    const width = canvas.width;
    const full = counts.at(-1);
    const uploads = stats.buffersUploaded;
    const pending = new Map();
    let next = 0;
    w.requestAnimationFrame = fn => { pending.set(++next, fn); return next; };
    w.cancelAnimationFrame = id => pending.delete(id);
    const frame = () => {
      assert.equal(pending.size, 1);
      const [id, callback] = pending.entries().next().value;
      pending.delete(id);
      callback();
    };
    const touch = (type, x) => {
      const event = new w.MouseEvent(type, { clientX: x, clientY: 8 });
      Object.defineProperties(event, { pointerId: { value: 1 }, pointerType: { value: 'touch' } });
      stage.dispatchEvent(event);
    };
    counts.length = 0;
    touch('pointerdown', 8);
    for (let x = 20; x < 180; x += 10) touch('pointermove', x);
    assert.equal(counts.length, 0, 'pointer events do not draw synchronously');
    frame();
    assert.ok(counts.length === 1 && counts[0] < full && counts[0] > 0);
    assert.ok(canvas.width < width);
    assert.equal(labels.width, width, 'text stays sharp while moving');
    assert.equal(stats.buffersUploaded, uploads, 'rotation reuses the same geometry');
    touch('pointerup', 180);
    frame();
    assert.equal(counts.at(-1), full);
    assert.equal(canvas.width, width);
    assert.equal(pending.size, 0);
  } finally {
    w.close();
  }
});
