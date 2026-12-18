const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { runInNewContext } = require('node:vm');

const browser = {};
runInNewContext(readFileSync(resolve(__dirname, '../docs/graph-preview-labels.js'), 'utf8'), { window: browser });

function place(items, width, height, zoom) {
  const measure = (_, text) => text.replace(/[^\x20-\x7e]/g, 'xx').length * 6 + 6;
  const boxes = browser.RNPreviewLabels.layout(items, { width, height, zoom, measure });
  for (const [i, box] of boxes.entries()) {
    const { x, y, width: w, height: h } = box;
    assert.ok(x >= w / 2 && x <= width - w / 2 && y >= h / 2 && y <= height - h / 2);
    for (const other of boxes.slice(i + 1)) {
      assert.ok(Math.abs(x - other.x) >= (w + other.width) / 2 || Math.abs(y - other.y) >= (h + other.height) / 2);
    }
    for (const p of items) {
      const dx = Math.max(0, Math.abs(p.x - x) - w / 2);
      const dy = Math.max(0, Math.abs(p.y - y) - h / 2);
      assert.ok(Math.hypot(dx, dy) >= p.r, box.text + ' overlaps ' + p.text);
    }
  }
  return boxes;
}

test('preview labels fill available space, including long names, without covering other nodes', () => {
  const items = Array.from({ length: 50 }, (_, i) => ({
    x: 70 + 120 * (i % 10), y: 65 + 100 * Math.floor(i / 10),
    text: i === 0 ? '具身智能（Embodied Intelligence）' : 'Model ' + i,
    height: 17, r: 12, priority: 50 - i,
  }));
  const close = place(items, 1240, 520, 3);
  assert.equal(close.length, 50);
  assert.equal(close[0].text, items[0].text);
  const far = place(items.map(p => ({ ...p, x: p.x / 5 + 24, y: p.y / 5 + 22, r: p.r / 5 })), 296, 148, 0.6);
  assert.ok(far.length > 0 && far.length < 50);
  assert.equal(far[0].text, '具身智能');
});

test('dense neighbor labels protect the current node and respect unlabeled circles at the boundary', () => {
  const items = [
    { x: 120, y: 48, r: 8, priority: 2, text: 'RL', height: 16 },
    { x: 120, y: 82, r: 12, priority: 1, text: '', height: 16 },
    { x: 120, y: 48, r: 8, priority: Infinity, text: 'PPO', height: 16 },
    { x: -2, y: 3, r: 6, priority: 3, text: 'Offscreen', height: 16 },
    { x: 5, y: 5, r: 3, priority: 1, text: 'VLA', height: 16 },
  ];
  const boxes = place(items, 240, 108, 1);
  assert.equal(boxes[0].text, 'PPO');
  assert.ok(boxes.some(b => b.text === 'VLA'));
  assert.ok(!boxes.some(b => !b.text || b.text === 'Offscreen'));
});
