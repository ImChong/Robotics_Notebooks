/* 首页和详情页的小图共用屏幕坐标排版。SVG 和 3D 都以 CSS 像素传入圆心和半径。 */
(function () {
  'use strict';

  // 先试完整标题或去掉括注的主名。空间不足时再按实际字宽缩短，保留长标题的显示机会。
  function titles(item, zoom, limit, measure, dense) {
    const raw = item.text.trim();
    const name = raw.split(/[（(·]/)[0].trim() || raw;
    const choices = zoom > 1.2 && raw !== name ? [raw, name] : [name];
    const available = Math.min(limit, Math.max(125, limit * 0.35) * Math.max(1, zoom));
    const result = choices.filter(text => measure(item, text) <= available);
    const alias = raw.match(/[（(]([A-Z][A-Z0-9]{1,7})[,，)）]/)?.[1];
    if (alias && alias !== name && !/[\u4e00-\u9fff]/.test(name)) result.push(alias);
    // 全景优先使用可识别的短名，避免铺满相同的长标题前缀。
    if (dense && zoom <= 1.1 && !item.primary) return result;
    const compact = Math.min(available, limit < 430 ? 64 : 92);
    if (measure(item, name) > compact) {
      const chars = Array.from(name.replace(/^(?:Awesome[ -]|Query[：:]\s*)/i, ''));
      let lo = 0, hi = chars.length;
      while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (measure(item, chars.slice(0, mid).join('') + '…') <= compact) lo = mid;
        else hi = mid;
      }
      const short = chars.slice(0, lo).join('').trimEnd();
      if (lo >= 3) result.push(short + '…');
    }
    return result;
  }

  function layout(items, { width, height, zoom = 1, measure }) {
    const placed = [];
    const margin = 4;
    const gap = zoom < 1.1 ? 6 : 2;
    const circles = items.filter(p => p.x >= -p.r && p.x <= width + p.r && p.y >= -p.r && p.y <= height + p.r);
    const candidates = circles.filter(p => p.text && p.x >= 0 && p.x <= width && p.y >= 0 && p.y <= height);
    candidates.sort((a, b) => b.priority - a.priority);
    // 初始视图中，按每个名称约 120 × 24 像素估算文字是否会占据大半画布。
    const dense = candidates.length * 120 * 24 > width * height / 2;

    // 每个候选框同时避让已放文字与所有圆点，包括暂不标注的节点。
    function fits(x, y, w, h) {
      if (x - w < margin || x + w > width - margin || y - h < margin || y + h > height - margin) return false;
      for (const box of placed) {
        if (Math.abs(x - box.x) < w + box.width / 2 + gap && Math.abs(y - box.y) < h + box.height / 2 + gap) return false;
      }
      for (const p of circles) {
        const dx = Math.max(0, Math.abs(p.x - x) - w);
        const dy = Math.max(0, Math.abs(p.y - y) - h);
        if (dx * dx + dy * dy < (p.r + 2) ** 2) return false;
      }
      return true;
    }

    for (const item of candidates) {
      for (const text of titles(item, zoom, width - 2 * margin, measure, dense)) {
        const w = measure(item, text) / 2, h = item.height / 2;
        const dx = w + item.r + 3, dy = h + item.r + 3;
        // 先居中上下，再左右，最后尝试偏移半行，避免边缘节点的名字被裁掉。
        const shift = Math.max(0, w - 5);
        const cornerX = w + item.r * 0.72 + 2;
        const cornerY = h + item.r * 0.72 + 2;
        const offsets = [[0, dy], [0, -dy], [dx, 0], [-dx, 0],
          [shift, dy], [-shift, dy], [shift, -dy], [-shift, -dy],
          [cornerX, cornerY], [-cornerX, cornerY], [cornerX, -cornerY], [-cornerX, -cornerY],
          [shift * 0.5, dy], [-shift * 0.5, dy], [shift * 0.5, -dy], [-shift * 0.5, -dy]];
        const offset = offsets.find(([x, y]) => fits(item.x + x, item.y + y, w, h));
        if (!offset) continue;
        placed.push({ item, text, x: item.x + offset[0], y: item.y + offset[1], width: w * 2, height: item.height });
        break;
      }
    }
    return placed;
  }

  function createSvg(labels, radius, priority) {
    const ctx = typeof CanvasRenderingContext2D !== 'undefined' && document.createElement('canvas').getContext('2d');
    const widths = new Map();
    let size, family;
    function measure(item, text) {
      const key = item.weight + ':' + text;
      if (!widths.has(key)) {
        if (ctx) ctx.font = item.weight + ' ' + size + 'px ' + family;
        const width = ctx ? ctx.measureText(text).width : text.replace(/[^\x20-\x7e]/g, 'xx').length * size * 0.58;
        widths.set(key, Math.ceil(width) + 5);
      }
      return widths.get(key);
    }
    labels.attr('text-anchor', 'middle').attr('dy', '.35em').attr('pointer-events', 'none');
    function render(view, width, height, initialScale) {
      if (labels.empty()) return;
      const nextSize = width < 430 ? 11 : 12;
      if (nextSize !== size) {
        size = nextSize;
        family = getComputedStyle(labels.node()).fontFamily || 'sans-serif';
        labels.attr('font-size', size);
        widths.clear();
      }
      const items = [];
      labels.each(function (node) {
        const rank = priority(node);
        items.push({
          el: this, primary: node.isCurrent || rank >= 1e6, text: node.label,
          x: view.applyX(node.x), y: view.applyY(node.y),
          r: radius(node) * view.k, priority: rank, height: size + 5,
          weight: node.isCurrent || this.parentNode.classList.contains('mini-node-linked') ? 700 : 500,
        });
      });
      for (const box of layout(items, { width, height, zoom: view.k / initialScale, measure })) {
        box.item.box = box;
      }
      for (const { el, box, x, y, weight } of items) {
        if (!box) {
          if (!el.hasAttribute('display')) el.setAttribute('display', 'none');
          continue;
        }
        if (el.textContent !== box.text) el.textContent = box.text;
        if (el.hasAttribute('display')) el.removeAttribute('display');
        el.setAttribute('font-weight', weight);
        // 反向缩放文字，图放大时让新增的空间留给更多标签。
        el.setAttribute('transform', 'scale(' + (1 / view.k) + ') translate(' + (box.x - x) + ',' + (box.y - y) + ')');
      }
    }
    render.reset = function () { size = null; };
    return render;
  }

  window.RNPreviewLabels = { layout, createSvg };
})();
