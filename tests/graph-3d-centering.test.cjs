const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');

const source = readFileSync(resolve(__dirname, '../docs/graph-3d.js'), 'utf8');

test('3D first paint frames the visible nodes after the force step and re-entry keeps the camera', () => {
  const frames = [];
  const fits = [];
  let engineTick;
  let engineStop;
  let data = { nodes: [], links: [] };
  const camera = { fov: 50, position: { x: 0, y: 0, z: 500 } };
  const controls = { target: { x: 0, y: 0, z: 0 }, addEventListener() {} };
  const graph = {
    camera: () => camera,
    controls: () => controls,
    renderer: () => ({}),
    d3Force: () => null,
    getGraphBbox: () => null, // The meshes haven't moved yet when onEngineTick runs.
    cameraPosition(position, target, duration) {
      if (!position) return { ...camera.position, lookAt: controls.target };
      camera.position = position;
      controls.target = target;
      fits.push({ target: [target.x, target.y, target.z], duration });
      return this;
    },
    graphData(value) {
      if (!value) return data;
      data = value;
      return this;
    },
    onEngineTick(callback) { engineTick = callback; return this; },
    onEngineStop(callback) { engineStop = callback; return this; },
  };
  for (const method of [
    'width', 'height', 'backgroundColor', 'showNavInfo', 'warmupTicks', 'cooldownTicks',
    'cooldownTime', 'd3AlphaDecay', 'd3AlphaMin', 'd3VelocityDecay', 'nodeId', 'nodeRelSize',
    'nodeResolution', 'linkResolution', 'nodeColor', 'nodeVal', 'nodeOpacity', 'nodeVisibility',
    'linkColor', 'linkOpacity', 'linkWidth', 'linkPositionUpdate', 'linkVisibility', 'enableNodeDrag',
    'onNodeDrag', 'onNodeDragEnd', 'onNodeClick', 'onNodeHover', 'onBackgroundClick', 'pauseAnimation',
  ]) graph[method] = () => graph;

  const window = {
    ForceGraph3D: () => () => graph,
    requestAnimationFrame(callback) { frames.push(callback); },
    setTimeout() {},
    addEventListener() {},
  };
  const container = {
    clientWidth: 1280, clientHeight: 720, addEventListener() {}, appendChild() {},
  };
  vm.runInNewContext(source, {
    window,
    performance,
    document: {
      documentElement: { getAttribute: () => null },
      createElement: () => ({ style: {}, setAttribute() {}, replaceChildren() {} }),
    },
  });
  const view = window.RNGraph3D.create({
    container,
    nodes: [
      { id: 'a', x: 520, y: 240, z: -15 },
      { id: 'b', x: 610, y: 400, z: -10 },
      { id: 'c', x: 790, y: 440, z: 25 },
      { id: 'hidden', x: 2500, y: 3500, z: 0 },
    ],
    hasActiveFilter: () => true,
    getVisibleNodeIds: () => new Set(['a', 'b', 'c']),
    areNodeLabelsVisible: () => false,
  });

  view.show();
  frames.shift()();
  assert.deepEqual(fits, []);

  // The first force step translates the active layout from the 2D canvas to the 3D origin.
  for (const node of data.nodes) {
    node.x -= 640;
    node.y -= 360;
  }
  engineTick();
  assert.deepEqual(fits, [{ target: [0, 0, 0], duration: 0 }]);
  engineTick();
  assert.equal(fits.length, 1);

  engineStop();
  assert.deepEqual(fits[1], { target: [0, 0, 0], duration: 650 });
  view.hide();
  view.show();
  engineTick();
  assert.equal(fits.length, 2);
});
