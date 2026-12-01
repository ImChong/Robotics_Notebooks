'use strict';

const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');

const graphPageSource = readFileSync(resolve(__dirname, '../docs/graph-page.js'), 'utf8');
const startMarker = '// 2D 社区标签布局算法（纯函数，供单测直接加载）';
const endMarker = '// 2D 社区标签布局算法结束';
const startIdx = graphPageSource.indexOf(startMarker);
const endIdx = graphPageSource.indexOf(endMarker, startIdx);
assert.ok(startIdx >= 0 && endIdx > startIdx, 'layoutCommunityLabels2D markers found in docs/graph-page.js');

function loadLayoutFn() {
  const ctx = vm.createContext({ Math, Number, String, Array, Infinity, NaN, isFinite });
  vm.runInContext(graphPageSource.slice(startIdx, endIdx), ctx);
  assert.equal(typeof ctx.layoutCommunityLabels2D, 'function', 'layoutCommunityLabels2D exported');
  return ctx.layoutCommunityLabels2D;
}

const layoutCommunityLabels2D = loadLayoutFn();

function makeCrowdedCommunities(focusedId = null) {
  const specs = [
    ['community-vla', -880, 720, 869, 25, 110, 32],
    ['community-manipulation', -320, 920, 685, 22, 54, 28],
    ['community-ecosystem', 380, 640, 712, 23, 108, 30],
    ['community-perception', -720, 360, 543, 20, 68, 27],
    ['community-locomotion', 960, 80, 520, 20, 68, 27],
    ['community-world-models', -1240, 480, 480, 19, 68, 26],
    ['community-ai-agents', -1600, 80, 409, 18, 104, 26],
    ['community-model-based-control', 720, -280, 392, 18, 122, 26],
    ['community-rl', 600, 220, 363, 17, 66, 25],
    ['community-motion-imitation', 1000, 440, 347, 17, 98, 25],
    ['community-hardware', 180, -760, 314, 16, 86, 24],
    ['community-sim2real', 760, -560, 311, 16, 74, 24],
    ['community-teleop', -380, 1180, 280, 15, 86, 24],
    ['community-loco-manip', 880, 620, 252, 14, 62, 23],
    ['community-navigation', -160, -540, 245, 14, 88, 23],
    ['community-sim', -40, -280, 210, 13, 62, 22],
    ['community-contact-tactile', -1040, 1020, 160, 12, 72, 22],
    ['community-imitation', -680, 1260, 140, 11, 60, 21],
    ['community-systems', -360, -1000, 120, 11, 92, 21],
    ['community-benchmarks', -840, -160, 45, 9, 72, 20],
  ];
  return specs.map(([id, x, y, n, fontSize, width, height]) => ({
    id,
    x,
    y,
    n,
    fontSize,
    width,
    height,
    focused: id === focusedId,
  }));
}

function assertNoOverlaps(visibleItems) {
  for (let i = 0; i < visibleItems.length; i++) {
    for (let j = i + 1; j < visibleItems.length; j++) {
      const a = visibleItems[i];
      const b = visibleItems[j];
      const overlap = a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
      assert.equal(overlap, false, `labels ${a.id} and ${b.id} must not overlap`);
    }
  }
}

test('mobile crowded 20-community layout avoids overlaps and vertical strip stacking', () => {
  const items = makeCrowdedCommunities('community-benchmarks');
  const k = 0.11;
  const vw = 390;
  const vh = 734;
  const res = layoutCommunityLabels2D(items, { k, viewportW: vw, viewportH: vh });
  assert.equal(res.length, items.length);

  const visible = res.filter((r) => r.visible);
  assert.ok(visible.length >= 10 && visible.length <= 20, `reasonable visible count on mobile: ${visible.length}`);
  assertNoOverlaps(visible);

  // Focused minor community must remain visible right on its anchor
  const focused = visible.find((r) => r.id === 'community-benchmarks');
  assert.ok(focused, 'focused community remains visible');
  assert.equal(focused.x, -840);
  assert.equal(focused.y, -160);

  // Balanced 2D spread (no tall vertical column)
  const minLeft = Math.min(...visible.map((r) => r.left));
  const maxRight = Math.max(...visible.map((r) => r.right));
  const minTop = Math.min(...visible.map((r) => r.top));
  const maxBottom = Math.max(...visible.map((r) => r.bottom));
  const spanW = maxRight - minLeft;
  const spanH = maxBottom - minTop;
  assert.ok(spanW <= vw - 20, `labels span horizontally within viewport (${spanW} <= ${vw - 20})`);
  assert.ok(spanH / Math.max(1, spanW) < 1.35, `aspect ratio must be balanced (${(spanH / spanW).toFixed(2)})`);

  // Vertical cloud envelope respected (ignoring focused outlier if any)
  const syValues = items.map((it) => it.y * k);
  const minSy = Math.min(...syValues);
  const maxSy = Math.max(...syValues);
  assert.ok(minTop >= minSy - 48, `top bound stays near cloud (${minTop} >= ${minSy - 48})`);
  assert.ok(maxBottom <= maxSy + 48, `bottom bound stays near cloud (${maxBottom} <= ${maxSy + 48})`);

  // Size hierarchy preserved
  const fontSizes = visible.map((r) => r.screenFontSize);
  assert.ok(Math.max(...fontSizes) > Math.min(...fontSizes), 'large and small communities keep distinct font sizes');
});

test('zoom-in LOD progressively reveals all communities with zero overlap', () => {
  const items = makeCrowdedCommunities();
  const rLow = layoutCommunityLabels2D(items, { k: 0.08, viewportW: 390, viewportH: 734 });
  const rMid = layoutCommunityLabels2D(items, { k: 0.25, viewportW: 390, viewportH: 734 });
  const rHigh = layoutCommunityLabels2D(items, { k: 0.85, viewportW: 390, viewportH: 734 });

  const visLow = rLow.filter((r) => r.visible);
  const visMid = rMid.filter((r) => r.visible);
  const visHigh = rHigh.filter((r) => r.visible);

  assertNoOverlaps(visLow);
  assertNoOverlaps(visMid);
  assertNoOverlaps(visHigh);
  assert.ok(visLow.length <= visMid.length && visMid.length <= visHigh.length, 'visible count increases with zoom');
  assert.equal(visHigh.length, items.length, 'all communities visible when zoomed in');
});

test('desktop spacious viewport places all 20 labels without overlap and with bounded displacement', () => {
  const items = makeCrowdedCommunities();
  const k = 0.28;
  const res = layoutCommunityLabels2D(items, { k, viewportW: 1440, viewportH: 790 });
  const visible = res.filter((r) => r.visible);
  assert.equal(visible.length, items.length, 'desktop places all 20 community labels');
  assertNoOverlaps(visible);

  const byId = new Map(items.map((it) => [it.id, it]));
  for (const r of visible) {
    const src = byId.get(r.id);
    const dx = Math.abs(r.x - src.x) * k;
    const dy = Math.abs(r.y - src.y) * k;
    assert.ok(dx <= 205 && dy <= 135, `displacement bounded for ${r.id} (${dx.toFixed(1)}, ${dy.toFixed(1)})`);
  }
});

test('edge cases: empty input, single community, and identical centroids stay finite and non-overlapping', () => {
  assert.deepEqual(Array.from(layoutCommunityLabels2D([], { k: 0.2, viewportW: 390, viewportH: 734 })), []);

  const single = layoutCommunityLabels2D(
    [{ id: 'only', x: 50, y: -30, n: 100, fontSize: 16, width: 80, height: 26, focused: true }],
    { k: 0.15, viewportW: 390, viewportH: 734 }
  );
  assert.equal(single.length, 1);
  assert.equal(single[0].visible, true);
  assert.ok(Number.isFinite(single[0].x) && Number.isFinite(single[0].y));

  const identical = Array.from({ length: 6 }, (_, i) => ({
    id: `c-${i}`,
    x: 100,
    y: 100,
    n: 100 - i * 10,
    fontSize: 14,
    width: 72,
    height: 24,
    focused: false,
  }));
  const res = layoutCommunityLabels2D(identical, { k: 0.2, viewportW: 390, viewportH: 734 });
  const visible = res.filter((r) => r.visible);
  assert.ok(visible.length >= 1, 'at least primary community stays visible');
  assertNoOverlaps(visible);
  for (const r of res) {
    assert.ok(Number.isFinite(r.x) && Number.isFinite(r.y) && Number.isFinite(r.cardScale));
  }
});

test('graph-page.js integrates layoutCommunityLabels2D, resize relayout, and mobile Top-N framing', () => {
  assert.ok(
    graphPageSource.includes('const laidOut = layoutCommunityLabels2D(items'),
    'positionCommunityLabels delegates to layoutCommunityLabels2D'
  );
  assert.ok(
    graphPageSource.includes('function fitToVisibleNodes(transitionOpts)')
      && graphPageSource.includes('applyGraphFitTransform(transform, transitionOpts)'),
    'fitToVisibleNodes accepts and forwards transitionOpts'
  );
  assert.ok(
    graphPageSource.includes('else if (COARSE_POINTER && topDegreeIds && visibleNodeIds.size > 0) {\n          whenGraphViewportReady(() => fitToVisibleNodes({ duration: 0 }));'),
    'mobile preSettled Top-N load frames visible nodes'
  );
  assert.ok(
    graphPageSource.includes('if (communityLabelsVisible()) positionCommunityLabels(edgeTransform.k);'),
    'viewport resize updates 2D community label layout'
  );
});
