// 公司 / 实验室技术路线子页 company.html?id=<key>、lab.html?id=<key>：数据来自 company-roadmaps.json /
// lab-roadmaps.json（手工维护，节点 id 由 tests/test_company_roadmaps.py、tests/test_lab_roadmaps.py
// 校验存在于站内）。顶部视角筛选 + 搜索筛选 + 机构切换，机构面板顶部内嵌「时间 × 路线 Git 地铁演进图」
// （支持全屏缩放总览、泳道筛选与点击节点平滑定位），下方为该机构的纵向时间轴；每个节点给「本库笔记」
// 与「原文」两个出口，页脚提供上一个 / 下一个。
(function () {
  'use strict';

  var KINDS = {
    companyRoadmapPage: {
      data: 'company-roadmaps.json', list: 'companies', page: 'company.html', noun: '公司',
      pager: '上一家 / 下一家', comparisonLabel: '三视角对照与阅读顺序', fallbackLabel: '公司技术路线对照',
      comparisonId: 'wiki-comparisons-robot-foundation-model-company-paths-2026'
    },
    labRoadmapPage: {
      data: 'lab-roadmaps.json', list: 'labs', page: 'lab.html', noun: '实验室',
      pager: '上一个 / 下一个', comparisonLabel: '海外具身实验室地图', fallbackLabel: '海外具身实验室地图',
      comparisonId: 'wiki-overview-overseas-embodied-ai-labs-landscape-2026'
    }
  };
  var mount = document.getElementById('companyRoadmapPage') || document.getElementById('labRoadmapPage');
  if (!mount) return;

  var KIND = KINDS[mount.id];
  var COMPARISON_ID = KIND.comparisonId;
  var ROUTE_PALETTE_SIZE = 8;
  var QUARTER_THRESHOLD = 11;
  var MAP_MAX_ZOOM = 2;
  var MAP_ZOOM_STEP = 1.25;
  var MAP_PAN_KEYS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

  var currentScrollToken = 0;
  var resizeObserver = null;
  var windowResizeHandler = null;
  var resizeRaf = 0;
  var modalCleanup = null;

  function esc(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function detailHref(id) {
    return 'detail.html?id=' + encodeURIComponent(id);
  }

  function companyHref(key) {
    return KIND.page + '?id=' + encodeURIComponent(key);
  }

  function extLink(url, text, cls) {
    return '<a class="' + cls + '" href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">' + text + '</a>';
  }

  function prefersReducedMotion() {
    return typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  function lensBadges(company, lenses) {
    return (company.lenses || []).map(function (key) {
      return '<span class="co-lens-badge co-lens-' + esc(key) + '">' + esc(lenses[key] || key) + '</span>';
    }).join('');
  }

  function buildSearchHaystack(company) {
    var parts = [company.name || '', company.key || ''];
    var routes = company.routes || [];
    for (var r = 0; r < routes.length; r++) {
      if (routes[r].title) parts.push(routes[r].title);
    }
    var nodes = company.nodes || [];
    for (var i = 0; i < nodes.length; i++) {
      if (nodes[i].title) parts.push(nodes[i].title);
      if (nodes[i].track) parts.push(nodes[i].track);
    }
    return parts.join(' ').toLowerCase();
  }

  function renderSwitcher(companies, lenses, current) {
    var nav = '<nav class="co-tabs" aria-label="切换' + KIND.noun + '">' +
      companies.map(function (c) { return renderChip(c, current); }).join('') + '</nav>' +
      '<p class="home-card-search-empty co-search-empty" id="coOrgSearchEmpty" role="status" hidden>未找到匹配的' +
      KIND.noun + '路线</p>';
    var search = '<search class="co-search">' +
      '<label class="visually-hidden" for="coOrgSearch">搜索' + KIND.noun + '路线或技术节点</label>' +
      '<input type="search" id="coOrgSearch" name="q" class="home-card-search co-search-input" ' +
      'placeholder="搜索' + KIND.noun + '名称或技术节点…" ' +
      'autocomplete="off" autocorrect="off" autocapitalize="none" spellcheck="false" enterkeyhint="search" />' +
      '</search>';
    // 只有一个视角时筛选没有意义，省掉筛选条，但保留顶部搜索框
    if (Object.keys(lenses).length < 2) {
      return '<div class="co-controls">' + search + '</div>' + nav;
    }
    var lensButtons = ['<button type="button" class="home-hub-tab is-active" data-lens="" aria-pressed="true">全部</button>'];
    Object.keys(lenses).forEach(function (key) {
      lensButtons.push('<button type="button" class="home-hub-tab" data-lens="' + esc(key) +
        '" aria-pressed="false">' + esc(lenses[key]) + '</button>');
    });
    return '<div class="co-controls">' +
      '<div class="co-lens-filter" role="group" aria-label="按阅读视角筛选' + KIND.noun + '">' + lensButtons.join('') + '</div>' +
      search +
      '</div>' + nav;
  }

  function renderChip(c, current) {
    var on = current && c.key === current.key;
    return '<a class="co-tab' + (on ? ' is-active' : '') + '" href="' + esc(companyHref(c.key)) +
      '" data-lenses="' + esc((c.lenses || []).join(' ')) + '"' +
      ' data-search="' + esc(buildSearchHaystack(c)) + '"' +
      (on ? ' aria-current="page"' : '') + '>' +
      esc(c.name) + '<span class="co-tab-count">' + (c.nodes || []).length + '</span></a>';
  }

  function buildNodeMetadataHtml(nodeId) {
    if (!nodeId) return '';
    var api = window.RNGraphTooltip;
    var knowledgeNode = api && api.resolveMetadataNode({ id: nodeId });
    return (api && knowledgeNode)
      ? api.buildTooltipHealthHtml(knowledgeNode) + api.buildNodeCommunityBadgesHtml(knowledgeNode) +
        api.buildUpdatedBadgeHtml(knowledgeNode) + api.buildTooltipRoutesHtml(knowledgeNode)
      : '';
  }

  function buildSubwayHealthHtml(nodeId) {
    if (!nodeId) return '';
    var api = window.RNGraphTooltip;
    var healthApi = window.RNNodeHealth;
    var knowledgeNode = api && api.resolveMetadataNode({ id: nodeId });
    if (!knowledgeNode || typeof knowledgeNode.health_score !== 'number' || !healthApi || typeof healthApi.renderMeta !== 'function') {
      return '';
    }
    return healthApi.renderMeta(knowledgeNode) || '';
  }

  /* ── 机构技术路线地铁图模型（方案 C） ── */

  function toQuarterBucket(dateStr) {
    if (!dateStr) return '__undated__';
    var match = /^(\d{4})-(\d{2})/.exec(dateStr);
    if (!match) return dateStr;
    var quarter = Math.floor((parseInt(match[2], 10) - 1) / 3) + 1;
    return match[1] + ' Q' + quarter;
  }

  function buildOrgGraph(company) {
    var rawNodes = Array.isArray(company && company.nodes) ? company.nodes : [];
    var rawRoutes = Array.isArray(company && company.routes) ? company.routes : [];
    var routes = [];
    var routeMap = Object.create(null);
    for (var ri = 0; ri < rawRoutes.length; ri++) {
      var r = rawRoutes[ri];
      if (!r || !r.key) continue;
      var routeEntry = {
        key: String(r.key),
        title: String(r.title || r.key),
        badge: 'R' + (routes.length + 1),
        colorVar: 'var(--co-route-' + (routes.length % ROUTE_PALETTE_SIZE) + ')',
        nodes: []
      };
      routes.push(routeEntry);
      routeMap[routeEntry.key] = routeEntry;
    }

    var nodes = [];
    var byKey = Object.create(null);
    var childrenOf = Object.create(null);
    for (var ni = 0; ni < rawNodes.length; ni++) {
      var raw = rawNodes[ni];
      var nk = raw.node_key ? String(raw.node_key) : ('node-' + ni);
      var rKey = raw.route ? String(raw.route) : '';
      var entry = {
        index: ni,
        raw: raw,
        key: nk,
        route: rKey,
        routeInfo: routeMap[rKey] || null,
        parents: Array.isArray(raw.parents) ? raw.parents.map(String) : [],
        date: raw.date ? String(raw.date) : '',
        bucket: ''
      };
      nodes.push(entry);
      byKey[nk] = entry;
      childrenOf[nk] = [];
      if (entry.routeInfo) entry.routeInfo.nodes.push(entry);
    }

    for (var ci = 0; ci < nodes.length; ci++) {
      var item = nodes[ci];
      var validParents = [];
      for (var pi = 0; pi < item.parents.length; pi++) {
        var pk = item.parents[pi];
        if (pk !== item.key && byKey[pk]) {
          validParents.push(pk);
          childrenOf[pk].push(item.key);
        }
      }
      item.parents = validParents;
    }

    var uniqueDatesMap = Object.create(null);
    var hasUndated = false;
    for (var di = 0; di < nodes.length; di++) {
      if (nodes[di].date) uniqueDatesMap[nodes[di].date] = true;
      else hasUndated = true;
    }
    var uniqueDates = Object.keys(uniqueDatesMap).toSorted();
    var useQuarter = uniqueDates.length > QUARTER_THRESHOLD;

    var bucketMap = Object.create(null);
    for (var bi = 0; bi < nodes.length; bi++) {
      var bKey = nodes[bi].date
        ? (useQuarter ? toQuarterBucket(nodes[bi].date) : nodes[bi].date)
        : '__undated__';
      nodes[bi].bucket = bKey;
      if (bKey !== '__undated__') bucketMap[bKey] = true;
    }
    var bucketKeys = Object.keys(bucketMap).toSorted();
    var buckets = bucketKeys.map(function (k) {
      return { key: k, label: k, isUndated: false };
    });
    if (hasUndated) {
      buckets.push({ key: '__undated__', label: '持续 / 未注明', isUndated: true });
    }

    return {
      company: company,
      routes: routes,
      routeMap: routeMap,
      nodes: nodes,
      byKey: byKey,
      childrenOf: childrenOf,
      buckets: buckets,
      useQuarter: useQuarter,
      showMap: nodes.length >= 3 && routes.length > 0 && buckets.length > 0
    };
  }

  function collectLineage(graph, startKey) {
    var set = Object.create(null);
    function walkUp(k) {
      if (set[k] || !graph.byKey[k]) return;
      set[k] = true;
      var ps = graph.byKey[k].parents;
      for (var i = 0; i < ps.length; i++) walkUp(ps[i]);
    }
    function walkDown(k) {
      if (!graph.byKey[k]) return;
      set[k] = true;
      var cs = graph.childrenOf[k] || [];
      for (var i = 0; i < cs.length; i++) {
        if (!set[cs[i]]) walkDown(cs[i]);
      }
    }
    walkUp(startKey);
    walkDown(startKey);
    return set;
  }

  function renderSubwayNodeHtml(entry) {
    var raw = entry.raw;
    var routeColor = entry.routeInfo ? entry.routeInfo.colorVar : 'var(--accent)';
    var routeTitle = entry.routeInfo ? entry.routeInfo.title : '';
    var dateText = entry.date || '未注明';
    var healthHtml = buildSubwayHealthHtml(raw.id);
    var ariaText = raw.title + '（' + (entry.date || '时间未注明') + (routeTitle ? ' · ' + routeTitle : '') + '）';
    return '<a class="co-subway-node" href="#co-node-' + esc(entry.key) + '"' +
      ' data-node-key="' + esc(entry.key) + '"' +
      ' data-route-key="' + esc(entry.route) + '"' +
      (raw.id ? ' data-preview-node-id="' + esc(raw.id) + '"' : '') +
      ' aria-label="' + esc(ariaText) + '"' +
      ' draggable="false"' +
      ' style="--co-rc:' + routeColor + ';">' +
      '<span class="co-subway-node-title">' + esc(raw.title) + '</span>' +
      '<span class="co-subway-node-sub">' +
        '<span class="co-subway-node-dot" aria-hidden="true"></span>' +
        '<span class="co-subway-node-date">' + esc(dateText) + '</span>' +
        (raw.track ? '<span class="co-subway-node-track">' + esc(raw.track) + '</span>' : '') +
        (healthHtml ? '<span class="co-subway-node-health">' + healthHtml + '</span>' : '') +
      '</span></a>';
  }

  function renderSubwayGridHtml(graph, activeRoute) {
    var colTemplate = 'var(--co-lane-w, 154px) repeat(' + graph.buckets.length + ', minmax(var(--co-col-w, 152px), 1fr))';
    var cells = '<div class="co-subway-corner">路线 \\ ' + (graph.useQuarter ? '季度' : '年月') + '</div>';
    for (var bi = 0; bi < graph.buckets.length; bi++) {
      var b = graph.buckets[bi];
      cells += '<div class="co-subway-time-hd' + (b.isUndated ? ' is-undated' : '') + '">' + esc(b.label) + '</div>';
    }

    for (var ri = 0; ri < graph.routes.length; ri++) {
      var route = graph.routes[ri];
      var isFilter = activeRoute === route.key;
      var dimmed = Boolean(activeRoute) && !isFilter;
      cells += '<button type="button" class="co-subway-lane-head' + (isFilter ? ' is-active' : '') + '"' +
        ' data-route-key="' + esc(route.key) + '" aria-pressed="' + String(isFilter) + '"' +
        ' title="点击筛选「' + esc(route.title) + '」路线"' +
        ' style="--co-rc:' + route.colorVar + ';">' +
        '<span class="co-subway-lane-bar" aria-hidden="true"></span>' +
        '<span class="co-subway-lane-badge">' + esc(route.badge) + '</span>' +
        '<span class="co-subway-lane-title">' + esc(route.title) + '</span>' +
        '<span class="co-subway-lane-count">' + route.nodes.length + '</span>' +
        '</button>';

      for (var bj = 0; bj < graph.buckets.length; bj++) {
        var bucketKey = graph.buckets[bj].key;
        var hitsHtml = '';
        for (var k = 0; k < route.nodes.length; k++) {
          if (route.nodes[k].bucket === bucketKey) {
            hitsHtml += renderSubwayNodeHtml(route.nodes[k]);
          }
        }
        cells += '<div class="co-subway-cell' + (dimmed ? ' is-lane-dimmed' : '') + '"' +
          ' data-route-key="' + esc(route.key) + '" style="--co-rc:' + route.colorVar + ';">' +
          hitsHtml + '</div>';
      }
    }

    return '<div class="co-subway-wrap" data-subway-root style="--co-rc:var(--accent);">' +
      '<svg class="co-subway-edges" aria-hidden="true"></svg>' +
      '<div class="co-subway-grid" style="grid-template-columns:' + colTemplate + ';">' + cells + '</div>' +
      '</div>';
  }

  function renderSubwaySection(graph) {
    if (!graph.showMap) return '';
    var unit = graph.useQuarter ? '按季度聚合' : '按月分列';
    var meta = graph.routes.length + ' 条技术路线 · ' + graph.nodes.length + ' 个节点 · ' + unit;
    return '<aside class="detail-mini-map co-kmap-wrap" id="coSubwayMapWrap" aria-label="' + esc(graph.company.name) + ' 技术路线图">' +
      '<div class="detail-mini-map-head co-kmap-head">' +
        '<div class="co-kmap-title-group">' +
          '<h3>技术路线图</h3>' +
          '<span class="detail-mini-map-meta" id="coSubwayMeta">' + esc(meta) + '</span>' +
        '</div>' +
        '<div class="co-kmap-actions">' +
          '<button type="button" class="co-kmap-reset-btn" id="coSubwayFilterReset" hidden>显示全部路线</button>' +
          '<button type="button" class="co-kmap-expand-btn" id="coSubwayExpandBtn" aria-haspopup="dialog" aria-controls="co-subway-modal">' +
            '<svg class="ui-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">' +
              '<path d="M9.5 2.5h4v4M6.5 13.5h-4v-4M13.5 2.5L9 7M2.5 13.5L7 9"/>' +
            '</svg>' +
            '<span>放大总览</span>' +
          '</button>' +
        '</div>' +
      '</div>' +
      '<div class="co-subway-scroll" id="coSubwayScroll" tabindex="0" aria-label="时间与路线演进图，可左右滚动或拖拽平移">' +
        renderSubwayGridHtml(graph, '') +
      '</div>' +
      '<div class="detail-mini-map-foot co-kmap-foot">' +
        '<span class="co-kmap-legend">' +
          '<span class="co-kmap-legend-item"><i class="co-kmap-line-solid" aria-hidden="true"></i>同路线迭代</span>' +
          '<span class="co-kmap-legend-item"><i class="co-kmap-line-dash" aria-hidden="true"></i>跨路线衍生 / 汇合</span>' +
          '<span class="co-kmap-legend-tip">点左侧路线名筛选，点节点平滑定位下方卡片</span>' +
        '</span>' +
      '</div>' +
      '<p class="visually-hidden" id="coSubwayLive" aria-live="polite"></p>' +
      '</aside>';
  }

  /* ── SVG 地铁轨线与演进连线（getScreenCTM().inverse() 抵消容器/缩放偏移） ── */

  function buildRightBezierEdge(a, b, color, attrs, isCross) {
    var dx = Math.max(18, (b.x - a.x) * 0.48);
    var tip = isCross ? 2.5 : 5.5;
    var d = 'M' + a.x.toFixed(1) + ' ' + a.y.toFixed(1) +
      'C' + (a.x + dx).toFixed(1) + ' ' + a.y.toFixed(1) + ' ' +
      (b.x - dx).toFixed(1) + ' ' + b.y.toFixed(1) + ' ' +
      (b.x - tip).toFixed(1) + ' ' + b.y.toFixed(1);
    var head = isCross
      ? '<circle class="co-subway-edge-head" cx="' + b.x.toFixed(1) + '" cy="' + b.y.toFixed(1) + '" r="2.6"/>'
      : '<path class="co-subway-edge-head" d="M' + (b.x - 5.5).toFixed(1) + ' ' + (b.y - 3.4).toFixed(1) +
        'V' + (b.y + 3.4).toFixed(1) + 'L' + b.x.toFixed(1) + ' ' + b.y.toFixed(1) + 'Z"/>';
    return '<g class="co-subway-edge' + (isCross ? ' is-cross' : '') + '" style="--co-ec:' + color + ';" ' + attrs + '>' +
      '<path class="co-subway-edge-line" d="' + d + '"/>' + head + '</g>';
  }

  function buildVerticalEdge(a, b, down, color, attrs, isCross) {
    var midY = (a.y + b.y) / 2;
    var tipY = down ? b.y - 5 : b.y + 5;
    var endY = isCross ? b.y : tipY;
    var d = 'M' + a.x.toFixed(1) + ' ' + a.y.toFixed(1) +
      'C' + a.x.toFixed(1) + ' ' + midY.toFixed(1) + ' ' +
      b.x.toFixed(1) + ' ' + midY.toFixed(1) + ' ' +
      b.x.toFixed(1) + ' ' + endY.toFixed(1);
    var head = isCross
      ? '<circle class="co-subway-edge-head" cx="' + b.x.toFixed(1) + '" cy="' + b.y.toFixed(1) + '" r="2.6"/>'
      : '<path class="co-subway-edge-head" d="M' + (b.x - 3.4).toFixed(1) + ' ' + tipY.toFixed(1) +
        'H' + (b.x + 3.4).toFixed(1) + 'L' + b.x.toFixed(1) + ' ' + b.y.toFixed(1) + 'Z"/>';
    return '<g class="co-subway-edge' + (isCross ? ' is-cross' : '') + '" style="--co-ec:' + color + ';" ' + attrs + '>' +
      '<path class="co-subway-edge-line" d="' + d + '"/>' + head + '</g>';
  }

  function buildSideArcEdge(a, b, bowOffset, color, attrs, isCross) {
    var ctrlX = Math.max(a.x, b.x) + bowOffset;
    var tip = isCross ? 2.5 : 5.5;
    var d = 'M' + a.x.toFixed(1) + ' ' + a.y.toFixed(1) +
      'C' + ctrlX.toFixed(1) + ' ' + a.y.toFixed(1) + ' ' +
      ctrlX.toFixed(1) + ' ' + b.y.toFixed(1) + ' ' +
      (b.x + tip).toFixed(1) + ' ' + b.y.toFixed(1);
    var head = isCross
      ? '<circle class="co-subway-edge-head" cx="' + b.x.toFixed(1) + '" cy="' + b.y.toFixed(1) + '" r="2.6"/>'
      : '<path class="co-subway-edge-head" d="M' + (b.x + 5.5).toFixed(1) + ' ' + (b.y - 3.4).toFixed(1) +
        'V' + (b.y + 3.4).toFixed(1) + 'L' + b.x.toFixed(1) + ' ' + b.y.toFixed(1) + 'Z"/>';
    return '<g class="co-subway-edge' + (isCross ? ' is-cross' : '') + '" style="--co-ec:' + color + ';" ' + attrs + '>' +
      '<path class="co-subway-edge-line" d="' + d + '"/>' + head + '</g>';
  }

  function drawSubwayEdges(wrapEl, graph) {
    if (!wrapEl) return;
    var svg = wrapEl.querySelector('.co-subway-edges');
    if (!svg || typeof svg.getScreenCTM !== 'function' || typeof svg.createSVGPoint !== 'function') return;
    var wrapRect = wrapEl.getBoundingClientRect();
    if (!wrapRect.width) return;
    var screenMatrix = svg.getScreenCTM();
    if (!screenMatrix) return;

    var screenToSvg = screenMatrix.inverse();
    var svgPoint = svg.createSVGPoint();
    function toLocal(clientX, clientY) {
      svgPoint.x = clientX;
      svgPoint.y = clientY;
      return svgPoint.matrixTransform(screenToSvg);
    }

    var boxOf = Object.create(null);
    var nodeEls = wrapEl.querySelectorAll('.co-subway-node[data-node-key]');
    for (var i = 0; i < nodeEls.length; i++) {
      var el = nodeEls[i];
      var rect = el.getBoundingClientRect();
      if (!rect.width && !rect.height) continue;
      var tl = toLocal(rect.left, rect.top);
      var br = toLocal(rect.right, rect.bottom);
      boxOf[el.getAttribute('data-node-key')] = {
        left: tl.x,
        top: tl.y,
        right: br.x,
        bottom: br.y,
        cx: (tl.x + br.x) / 2,
        cy: (tl.y + br.y) / 2,
        width: br.x - tl.x,
        height: br.y - tl.y
      };
    }

    var html = '';

    // 各技术路线泳道的浅色背景轨线
    for (var ri = 0; ri < graph.routes.length; ri++) {
      var route = graph.routes[ri];
      if (route.nodes.length < 2) continue;
      var minX = Infinity;
      var maxX = -Infinity;
      var sumY = 0;
      var count = 0;
      for (var rni = 0; rni < route.nodes.length; rni++) {
        var b = boxOf[route.nodes[rni].key];
        if (!b) continue;
        if (b.cx < minX) minX = b.cx;
        if (b.cx > maxX) maxX = b.cx;
        sumY += b.cy;
        count++;
      }
      if (count >= 2 && maxX - minX > 10) {
        var railY = sumY / count;
        html += '<line class="co-subway-rail" data-route-key="' + esc(route.key) + '" style="--co-ec:' +
          route.colorVar + ';" x1="' + minX.toFixed(1) + '" y1="' + railY.toFixed(1) +
          '" x2="' + maxX.toFixed(1) + '" y2="' + railY.toFixed(1) + '"/>';
      }
    }

    // 遍历演进边：同格或未向右拉开的边走垂直/侧弧，避免右→左倒勾
    var sameCellSkipIndex = Object.create(null);
    for (var ni = 0; ni < graph.nodes.length; ni++) {
      var target = graph.nodes[ni];
      var tb = boxOf[target.key];
      if (!tb) continue;
      for (var pi = 0; pi < target.parents.length; pi++) {
        var pk = target.parents[pi];
        var source = graph.byKey[pk];
        var sb = boxOf[pk];
        if (!source || !sb) continue;
        var cross = source.route !== target.route;
        var color = source.routeInfo ? source.routeInfo.colorVar : 'var(--accent)';
        var attrs = 'data-from="' + esc(pk) + '" data-to="' + esc(target.key) + '"' +
          ' data-from-route="' + esc(source.route) + '" data-to-route="' + esc(target.route) + '"';

        if (tb.left > sb.right + 8) {
          html += buildRightBezierEdge({ x: sb.right, y: sb.cy }, { x: tb.left, y: tb.cy }, color, attrs, cross);
        } else if (!cross && Math.abs(sb.cx - tb.cx) < 12 && Math.abs(tb.top - sb.bottom) > 22) {
          var laneCounterKey = pk + '|' + target.bucket;
          var idx = sameCellSkipIndex[laneCounterKey] || 0;
          sameCellSkipIndex[laneCounterKey] = idx + 1;
          html += buildSideArcEdge(
            { x: sb.right, y: sb.cy },
            { x: tb.right, y: tb.cy },
            14 + idx * 5,
            color,
            attrs,
            false
          );
        } else {
          var down = tb.cy >= sb.cy;
          html += buildVerticalEdge(
            { x: sb.cx, y: down ? sb.bottom : sb.top },
            { x: tb.cx, y: down ? tb.top : tb.bottom },
            down,
            color,
            attrs,
            cross
          );
        }
      }
    }

    svg.innerHTML = html;
  }

  /* ── 节点渲染与时间轴增强 ── */

  function renderNode(node, graph) {
    var metadata = buildNodeMetadataHtml(node.id);
    var links = '';
    if (node.id) links += '<a class="co-node-link" href="' + esc(detailHref(node.id)) + '">本库笔记 →</a>';
    if (node.url) links += extLink(node.url, '原文 ↗', 'co-node-link');
    if (node.date_source) links += extLink(node.date_source, '日期依据 ↗', 'co-node-link');

    var entry = graph ? graph.byKey[node.node_key || ''] : null;
    var routeChip = '';
    if (entry && entry.routeInfo) {
      routeChip = '<span class="co-node-route-chip" style="--co-rc:' + entry.routeInfo.colorVar + ';">' +
        '<span class="co-node-route-dot" aria-hidden="true"></span>' +
        esc(entry.routeInfo.badge + ' · ' + entry.routeInfo.title) + '</span>';
    }

    var lineageHtml = '';
    if (entry) {
      var parentLinks = [];
      for (var pi = 0; pi < entry.parents.length; pi++) {
        var pn = graph.byKey[entry.parents[pi]];
        if (pn) {
          parentLinks.push('<a class="co-node-lineage-link" href="#co-node-' + esc(pn.key) +
            '" data-scroll-node="' + esc(pn.key) + '">' + esc(pn.raw.title) + '</a>');
        }
      }
      var childKeys = graph.childrenOf[entry.key] || [];
      var childLinks = [];
      for (var ci = 0; ci < childKeys.length; ci++) {
        var cn = graph.byKey[childKeys[ci]];
        if (cn) {
          childLinks.push('<a class="co-node-lineage-link" href="#co-node-' + esc(cn.key) +
            '" data-scroll-node="' + esc(cn.key) + '">' + esc(cn.raw.title) + '</a>');
        }
      }
      if (parentLinks.length || childLinks.length) {
        lineageHtml = '<div class="co-node-lineage">';
        if (parentLinks.length) lineageHtml += '<span>演进自：' + parentLinks.join(' + ') + '</span>';
        if (childLinks.length) lineageHtml += '<span>后续迭代：' + childLinks.join(' / ') + '</span>';
        lineageHtml += '</div>';
      }
    }

    var liAttrs = '';
    if (entry) {
      liAttrs += ' id="co-node-' + esc(entry.key) + '" data-node-key="' + esc(entry.key) + '" data-route-key="' + esc(entry.route) + '"';
    }
    if (node.id) {
      liAttrs += ' data-node-id="' + esc(node.id) + '"';
    }

    return '<li class="co-node"' + liAttrs + '>' +
      '<span class="co-node-date' + (node.date ? '' : ' is-empty') + '">' + esc(node.date || '时间未注明') + '</span>' +
      '<span class="co-node-dot" aria-hidden="true"></span>' +
      '<div class="co-node-card">' +
      '<div class="co-node-head"><h3 class="co-node-title" tabindex="-1">' + esc(node.title) + '</h3>' +
      '<span class="co-node-head-tags">' + routeChip + '<span class="co-node-track">' + esc(node.track) + '</span></span></div>' +
      '<p class="co-node-desc">' + esc(node.desc) + '</p>' +
      (node.date_note ? '<p class="co-node-desc">日期口径：' + esc(node.date_note) + '</p>' : '') +
      lineageHtml +
      (metadata ? '<div class="co-node-metadata">' + metadata + '</div>' : '') +
      '<div class="co-node-links">' + links + '</div>' +
      '</div></li>';
  }

  function hydrateNodeMetadata() {
    var nodeEls = mount.querySelectorAll('.co-node[data-node-id]');
    for (var i = 0; i < nodeEls.length; i++) {
      var el = nodeEls[i];
      if (el.querySelector('.co-node-metadata')) continue;
      var nodeId = el.getAttribute('data-node-id');
      var metadata = buildNodeMetadataHtml(nodeId);
      if (!metadata) continue;
      var linksEl = el.querySelector('.co-node-links');
      if (linksEl) {
        linksEl.insertAdjacentHTML('beforebegin', '<div class="co-node-metadata">' + metadata + '</div>');
      }
    }
    hydrateSubwayNodeHealth(mount);
    var modalEl = document.getElementById('co-subway-modal');
    if (modalEl && modalEl.open) hydrateSubwayNodeHealth(modalEl);
  }

  function hydrateSubwayNodeHealth(scopeEl) {
    if (!scopeEl) return;
    var subwayNodes = scopeEl.querySelectorAll('.co-subway-node[data-preview-node-id]');
    for (var i = 0; i < subwayNodes.length; i++) {
      var nodeEl = subwayNodes[i];
      if (nodeEl.querySelector('.co-subway-node-health')) continue;
      var sub = nodeEl.querySelector('.co-subway-node-sub');
      if (!sub) continue;
      var healthHtml = buildSubwayHealthHtml(nodeEl.getAttribute('data-preview-node-id'));
      if (healthHtml) {
        sub.insertAdjacentHTML('beforeend', '<span class="co-subway-node-health">' + healthHtml + '</span>');
      }
    }
  }

  // 有日期的节点在跨年处插入年份分隔；未注明时间的节点保持数据里的相对顺序
  function renderTimeline(company, graph) {
    var html = '';
    var lastYear = '';
    (company.nodes || []).forEach(function (node) {
      var year = node.date ? node.date.slice(0, 4) : '';
      if (year && year !== lastYear) {
        html += '<li class="co-year" data-year="' + esc(year) + '" aria-hidden="true"><span>' + esc(year) + '</span></li>';
        lastYear = year;
      }
      html += renderNode(node, graph);
    });
    var filterBar = graph && graph.showMap
      ? '<div class="co-timeline-filter-bar" id="coTimelineFilterBar" hidden>' +
        '<span id="coTimelineFilterText"></span>' +
        '<button type="button" class="co-kmap-reset-btn" id="coTimelineFilterClear">显示全部路线</button>' +
        '</div>'
      : '';
    return filterBar + '<ol class="co-timeline" aria-label="' + esc(company.name) + ' 技术节点">' + html + '</ol>';
  }

  function renderCompany(company, lenses, graph) {
    var nodes = company.nodes || [];
    var dates = nodes.map(function (n) { return n.date; }).filter(Boolean);
    var span = dates.length > 1 ? ' · ' + dates[0] + ' → ' + dates[dates.length - 1] : '';
    return '<article class="co-panel" aria-labelledby="coName">' +
      '<div class="co-panel-head">' +
      '<div class="co-panel-title"><h2 id="coName">' + esc(company.name) + '</h2>' + lensBadges(company, lenses) + '</div>' +
      (company.official ? extLink(company.official, '官方技术入口 ↗', 'co-panel-official') : '') +
      '</div>' +
      '<p class="co-panel-summary">' + esc(company.summary) + '</p>' +
      '<p class="co-panel-meta">' + nodes.length + ' 个技术节点' + esc(span) + '</p>' +
      renderSubwaySection(graph) +
      renderTimeline(company, graph) +
      '</article>';
  }

  function renderPager(companies, index) {
    var prev = companies[(index - 1 + companies.length) % companies.length];
    var next = companies[(index + 1) % companies.length];
    return '<nav class="co-pager" aria-label="' + KIND.pager + '">' +
      '<a href="' + esc(companyHref(prev.key)) + '">← ' + esc(prev.name) + '</a>' +
      '<a href="' + esc(detailHref(COMPARISON_ID)) + '">' + KIND.comparisonLabel + '</a>' +
      '<a href="' + esc(companyHref(next.key)) + '">' + esc(next.name) + ' →</a>' +
      '</nav>';
  }

  function bindSwitcherControls() {
    var activeLens = '';
    var lensEls = Array.prototype.slice.call(mount.querySelectorAll('[data-lens]'));
    var chips = Array.prototype.slice.call(mount.querySelectorAll('.co-tab'));
    var tabsNav = mount.querySelector('.co-tabs');
    var searchInput = mount.querySelector('#coOrgSearch');
    var emptyEl = mount.querySelector('#coOrgSearchEmpty');

    function applyFilters() {
      var q = searchInput ? String(searchInput.value || '').trim().toLowerCase() : '';
      var tokens = q ? q.split(/\s+/) : [];
      var visibleCount = 0;
      var anyTextMatchCount = 0;

      chips.forEach(function (chip) {
        var lensMatch = !activeLens || (' ' + (chip.getAttribute('data-lenses') || '') + ' ').indexOf(' ' + activeLens + ' ') >= 0;
        var haystack = chip.getAttribute('data-search') || '';
        var textMatch = !tokens.length || tokens.every(function (token) {
          return haystack.indexOf(token) !== -1;
        });
        if (textMatch) anyTextMatchCount++;
        if (!tokens.length) {
          // 仅按视角筛选时，当前机构始终保留，避免筛选后找不到自己在哪
          chip.hidden = !lensMatch && !chip.classList.contains('is-active');
        } else {
          chip.hidden = !(lensMatch && textMatch);
        }
        if (!chip.hidden) visibleCount++;
      });

      if (tabsNav) tabsNav.hidden = visibleCount === 0;
      if (emptyEl) {
        emptyEl.hidden = visibleCount > 0;
        if (visibleCount === 0) {
          emptyEl.textContent = (activeLens && tokens.length > 0 && anyTextMatchCount > 0)
            ? '当前视角下未找到匹配的' + KIND.noun + '路线（可切回「全部」查看）'
            : '未找到匹配的' + KIND.noun + '路线';
        }
      }
    }

    lensEls.forEach(function (btn) {
      btn.addEventListener('click', function () {
        activeLens = btn.getAttribute('data-lens') || '';
        lensEls.forEach(function (b) {
          var on = b === btn;
          b.classList.toggle('is-active', on);
          b.setAttribute('aria-pressed', String(on));
        });
        applyFilters();
      });
    });

    if (searchInput) {
      searchInput.addEventListener('input', applyFilters);
      searchInput.addEventListener('search', applyFilters);
      searchInput.addEventListener('keydown', function (event) {
        if (event.key === 'Escape' && searchInput.value) {
          event.preventDefault();
          searchInput.value = '';
          applyFilters();
          return;
        }
        if (event.key === 'Enter') {
          if (event.isComposing || event.keyCode === 229) return;
          if (!String(searchInput.value || '').trim()) return;
          var firstVisible = null;
          for (var i = 0; i < chips.length; i++) {
            if (!chips[i].hidden) {
              firstVisible = chips[i];
              break;
            }
          }
          if (firstVisible) {
            event.preventDefault();
            if (!firstVisible.classList.contains('is-active')) {
              firstVisible.click();
            }
          }
        }
      });
    }
  }

  /* ── 平滑滚动完成等待（遵循 scroll-completion-effects 规范） ── */

  function scrollIntoViewAsync(element, options) {
    if (!element || typeof element.scrollIntoView !== 'function') {
      return Promise.resolve();
    }
    var result = element.scrollIntoView(options);
    if (result && typeof result.then === 'function') {
      return result;
    }
    return new Promise(function (resolve) {
      var timeoutId;
      function finish() {
        clearTimeout(timeoutId);
        window.removeEventListener('scrollend', finish);
        window.removeEventListener('scroll', onScroll);
        resolve();
      }
      function onScroll() {
        clearTimeout(timeoutId);
        timeoutId = setTimeout(finish, 100);
      }
      window.addEventListener('scrollend', finish, { once: true });
      window.addEventListener('scroll', onScroll, { passive: true });
      timeoutId = setTimeout(finish, 100);
    });
  }

  function clearTargetScrollReveal(li) {
    if (!li || !li.children) return;
    for (var i = 0; i < li.children.length; i++) {
      var child = li.children[i];
      child.classList.remove('scroll-reveal', 'is-revealed');
      if (child.style) child.style.removeProperty('--reveal-delay');
    }
  }

  /* ── 地铁图互动、路线联动筛选、拖拽平移与全屏放大弹窗 ── */

  function bindSubwayInteractions(graph) {
    if (!graph.showMap) return;
    var wrapEl = mount.querySelector('#coSubwayMapWrap .co-subway-wrap');
    var scrollEl = mount.querySelector('#coSubwayScroll');
    var expandBtn = mount.querySelector('#coSubwayExpandBtn');
    var resetBtn = mount.querySelector('#coSubwayFilterReset');
    var liveEl = mount.querySelector('#coSubwayLive');
    var timelineEl = mount.querySelector('.co-timeline');
    var filterBar = mount.querySelector('#coTimelineFilterBar');
    var filterText = mount.querySelector('#coTimelineFilterText');
    var filterClear = mount.querySelector('#coTimelineFilterClear');
    if (!wrapEl || !scrollEl) return;

    var activeRoute = '';
    var modalCtrl = null;

    function announce(msg) {
      if (liveEl) liveEl.textContent = msg;
    }

    function applySubwayFilterState(scopeWrap) {
      if (!scopeWrap) return;
      var heads = scopeWrap.querySelectorAll('.co-subway-lane-head');
      for (var i = 0; i < heads.length; i++) {
        var rk = heads[i].getAttribute('data-route-key');
        var on = activeRoute === rk;
        heads[i].classList.toggle('is-active', on);
        heads[i].setAttribute('aria-pressed', String(on));
      }
      var cells = scopeWrap.querySelectorAll('.co-subway-cell');
      for (var j = 0; j < cells.length; j++) {
        var ck = cells[j].getAttribute('data-route-key');
        cells[j].classList.toggle('is-lane-dimmed', Boolean(activeRoute) && ck !== activeRoute);
      }
      var rails = scopeWrap.querySelectorAll('.co-subway-rail');
      for (var k = 0; k < rails.length; k++) {
        var rKey = rails[k].getAttribute('data-route-key');
        rails[k].classList.toggle('is-lane-dimmed', Boolean(activeRoute) && rKey !== activeRoute);
      }
      var edges = scopeWrap.querySelectorAll('.co-subway-edge');
      for (var e = 0; e < edges.length; e++) {
        var fr = edges[e].getAttribute('data-from-route');
        var tr = edges[e].getAttribute('data-to-route');
        edges[e].classList.toggle('is-lane-dimmed', Boolean(activeRoute) && fr !== activeRoute && tr !== activeRoute);
      }
    }

    function applyTimelineFilter() {
      if (!timelineEl) return;
      var items = timelineEl.children;
      var currentYearEl = null;
      var yearHasVisible = false;
      for (var i = 0; i < items.length; i++) {
        var item = items[i];
        if (item.classList.contains('co-year')) {
          if (currentYearEl) currentYearEl.classList.toggle('is-filtered-out', !yearHasVisible);
          currentYearEl = item;
          yearHasVisible = false;
        } else if (item.classList.contains('co-node')) {
          var rk = item.getAttribute('data-route-key') || '';
          var hideNode = Boolean(activeRoute) && rk !== activeRoute;
          item.classList.toggle('is-filtered-out', hideNode);
          if (!hideNode) yearHasVisible = true;
        }
      }
      if (currentYearEl) currentYearEl.classList.toggle('is-filtered-out', !yearHasVisible);

      var routeObj = activeRoute ? graph.routeMap[activeRoute] : null;
      if (resetBtn) resetBtn.hidden = !routeObj;
      if (filterBar) {
        filterBar.hidden = !routeObj;
        if (filterText && routeObj) {
          filterText.textContent = '当前仅显示：' + routeObj.badge + ' · ' + routeObj.title +
            '（' + routeObj.nodes.length + ' 个节点）';
        }
      }
    }

    function setRouteFilter(routeKey) {
      activeRoute = activeRoute === routeKey ? '' : (routeKey || '');
      applySubwayFilterState(wrapEl);
      if (modalCtrl && modalCtrl.wrap) applySubwayFilterState(modalCtrl.wrap);
      applyTimelineFilter();
      if (activeRoute && graph.routeMap[activeRoute]) {
        var r = graph.routeMap[activeRoute];
        announce('已筛选路线：' + r.title + '，共 ' + r.nodes.length + ' 个节点');
      } else {
        announce('已显示全部技术路线');
      }
    }

    function traceLineageIn(scopeWrap, nodeKey) {
      if (!scopeWrap) return;
      var lit = collectLineage(graph, nodeKey);
      scopeWrap.classList.add('is-tracing');
      var nodeEls = scopeWrap.querySelectorAll('.co-subway-node[data-node-key]');
      for (var i = 0; i < nodeEls.length; i++) {
        nodeEls[i].classList.toggle('is-path', Boolean(lit[nodeEls[i].getAttribute('data-node-key')]));
      }
      var edgeEls = scopeWrap.querySelectorAll('.co-subway-edge');
      for (var j = 0; j < edgeEls.length; j++) {
        var f = edgeEls[j].getAttribute('data-from');
        var t = edgeEls[j].getAttribute('data-to');
        edgeEls[j].classList.toggle('is-path', Boolean(lit[f] && lit[t]));
      }
    }

    function clearTraceIn(scopeWrap) {
      if (!scopeWrap) return;
      scopeWrap.classList.remove('is-tracing');
      var lit = scopeWrap.querySelectorAll('.is-path');
      for (var i = 0; i < lit.length; i++) lit[i].classList.remove('is-path');
    }

    async function scrollToTimelineNode(nodeKey) {
      var token = ++currentScrollToken;
      if (modalCtrl && modalCtrl.isOpen()) {
        modalCtrl.close(true);
      }
      var escapedKey = (typeof CSS !== 'undefined' && typeof CSS.escape === 'function')
        ? CSS.escape(nodeKey)
        : String(nodeKey).replace(/[^a-zA-Z0-9_-]/g, '');
      var targetLi = mount.querySelector('#co-node-' + escapedKey);
      if (!targetLi) return;
      if (activeRoute && targetLi.getAttribute('data-route-key') !== activeRoute) {
        setRouteFilter('');
      }
      clearTargetScrollReveal(targetLi);
      var targetCard = targetLi.querySelector('.co-node-card') || targetLi;
      var targetTitle = targetLi.querySelector('.co-node-title');

      var prevCards = mount.querySelectorAll('.co-node-card.is-flash');
      for (var i = 0; i < prevCards.length; i++) prevCards[i].classList.remove('is-flash');

      await scrollIntoViewAsync(targetCard, {
        behavior: prefersReducedMotion() ? 'auto' : 'smooth',
        block: 'center'
      });

      if (token !== currentScrollToken) return;

      void targetCard.offsetWidth;
      targetCard.classList.add('is-flash');
      if (targetTitle && typeof targetTitle.focus === 'function') {
        targetTitle.focus({ preventScroll: true });
      }
      var entry = graph.byKey[nodeKey];
      if (entry) announce('已定位到节点：' + entry.raw.title);
    }

    function bindSubwaySurface(scopeWrap, panScroller, opts) {
      opts = opts || {};
      var dragState = null;
      var suppressClick = false;
      var lastPointerType = '';

      scopeWrap.addEventListener('pointerdown', function (ev) {
        lastPointerType = ev.pointerType || '';
      }, true);

      if (panScroller) {
        panScroller.addEventListener('pointerdown', function (ev) {
          if (ev.pointerType === 'touch' || ev.button !== 0) return;
          if (!opts.allowPanOverNode && ev.target && ev.target.closest && ev.target.closest('button, a')) return;
          dragState = {
            id: ev.pointerId,
            x: ev.clientX,
            y: ev.clientY,
            left: panScroller.scrollLeft,
            top: panScroller.scrollTop,
            moved: false
          };
        });
        panScroller.addEventListener('pointermove', function (ev) {
          if (!dragState || ev.pointerId !== dragState.id) return;
          var dx = ev.clientX - dragState.x;
          var dy = ev.clientY - dragState.y;
          if (!dragState.moved) {
            if (Math.abs(dx) + Math.abs(dy) < 5) return;
            dragState.moved = true;
            if (panScroller.setPointerCapture) panScroller.setPointerCapture(ev.pointerId);
            panScroller.classList.add('is-dragging');
            document.dispatchEvent(new CustomEvent('rn-hide-inline-tooltip'));
            clearTraceIn(scopeWrap);
          }
          if (window.getSelection) window.getSelection().removeAllRanges();
          panScroller.scrollLeft = dragState.left - dx;
          if (opts.panY) panScroller.scrollTop = dragState.top - dy;
        });
        var endPan = function (ev) {
          if (!dragState || ev.pointerId !== dragState.id) return;
          if (dragState.moved) {
            suppressClick = true;
            setTimeout(function () { suppressClick = false; }, 0);
            panScroller.classList.remove('is-dragging');
          }
          dragState = null;
        };
        panScroller.addEventListener('pointerup', endPan);
        panScroller.addEventListener('pointercancel', endPan);
      }

      scopeWrap.addEventListener('mouseover', function (ev) {
        if (lastPointerType === 'touch') return;
        var nodeEl = ev.target && ev.target.closest ? ev.target.closest('.co-subway-node[data-node-key]') : null;
        if (!nodeEl) return;
        traceLineageIn(scopeWrap, nodeEl.getAttribute('data-node-key'));
      });
      scopeWrap.addEventListener('focusin', function (ev) {
        var nodeEl = ev.target && ev.target.closest ? ev.target.closest('.co-subway-node[data-node-key]') : null;
        if (!nodeEl) return;
        traceLineageIn(scopeWrap, nodeEl.getAttribute('data-node-key'));
      });
      scopeWrap.addEventListener('mouseleave', function () {
        clearTraceIn(scopeWrap);
      });
      scopeWrap.addEventListener('focusout', function (ev) {
        if (ev.relatedTarget && scopeWrap.contains(ev.relatedTarget)) return;
        clearTraceIn(scopeWrap);
      });
      scopeWrap.addEventListener('click', function (ev) {
        if (suppressClick) {
          ev.preventDefault();
          return;
        }
        var laneHead = ev.target && ev.target.closest ? ev.target.closest('.co-subway-lane-head[data-route-key]') : null;
        if (laneHead) {
          ev.preventDefault();
          setRouteFilter(laneHead.getAttribute('data-route-key'));
          return;
        }
        var nodeEl = ev.target && ev.target.closest ? ev.target.closest('.co-subway-node[data-node-key]') : null;
        if (nodeEl) {
          ev.preventDefault();
          scrollToTimelineNode(nodeEl.getAttribute('data-node-key'));
        }
      });
    }

    function createSubwayModal() {
      var prev = document.getElementById('co-subway-modal');
      if (prev) {
        if (typeof prev._destroy === 'function') prev._destroy();
        prev.remove();
      }
      var modalEl = document.createElement('dialog');
      modalEl.id = 'co-subway-modal';
      modalEl.className = 'roadmap-ltree-map co-subway-modal';
      modalEl.setAttribute('closedby', 'any');
      modalEl.setAttribute('aria-labelledby', 'co-subway-modal-title');
      modalEl.hidden = true;
      document.body.appendChild(modalEl);

      var built = false;
      var modalPanel = null;
      var modalViewport = null;
      var modalSizer = null;
      var modalCanvas = null;
      var modalWrap = null;
      var modalClose = null;
      var modalZoomIn = null;
      var modalZoomOut = null;
      var modalReset = null;
      var modalLevel = null;
      var modalLayoutBtn = null;
      var tooltipHome = null;

      var viewState = {
        reading: false,
        width: 0,
        height: 0,
        wholeScale: 1,
        readScale: 1,
        base: 1,
        minScale: 1,
        scale: 1,
        keepFocusOnClose: false,
        opener: null
      };

      function hideTooltip() {
        document.dispatchEvent(new CustomEvent('rn-hide-inline-tooltip'));
      }

      function restoreTooltip() {
        if (!tooltipHome || !tooltipHome.parent) return;
        var tip = document.getElementById('detail-inline-link-tooltip');
        if (tip && tip.parentNode === modalEl) {
          if (tooltipHome.nextSibling && tooltipHome.nextSibling.parentNode === tooltipHome.parent) {
            tooltipHome.parent.insertBefore(tip, tooltipHome.nextSibling);
          } else {
            tooltipHome.parent.appendChild(tip);
          }
        }
        tooltipHome = null;
      }

      function setScale(scale) {
        viewState.scale = scale;
        modalCanvas.style.transform = scale === 1 ? 'none' : 'scale(' + scale + ')';
        modalSizer.style.width = Math.ceil(viewState.width * scale) + 'px';
        modalSizer.style.height = Math.ceil(viewState.height * scale) + 'px';
        modalLevel.textContent = Math.round(scale * 100) + '%';
        modalZoomOut.disabled = scale <= viewState.minScale + 0.001;
        modalZoomIn.disabled = scale >= MAP_MAX_ZOOM - 0.001;
      }

      function clampScale(s) {
        return Math.max(viewState.minScale, Math.min(MAP_MAX_ZOOM, s));
      }

      function keepPoint(x, y, clientX, clientY) {
        var frame = modalCanvas.getBoundingClientRect();
        modalViewport.scrollLeft += frame.left + x * viewState.scale - clientX;
        modalViewport.scrollTop += frame.top + y * viewState.scale - clientY;
      }

      function zoomTo(scale, clientX, clientY) {
        scale = clampScale(scale);
        if (Math.abs(scale - viewState.scale) < 0.0005) return;
        if (clientX == null) {
          var vRect = modalViewport.getBoundingClientRect();
          clientX = vRect.left + vRect.width / 2;
          clientY = vRect.top + vRect.height / 2;
        }
        var frame = modalCanvas.getBoundingClientRect();
        var x = (clientX - frame.left) / (viewState.scale || 1);
        var y = (clientY - frame.top) / (viewState.scale || 1);
        hideTooltip();
        setScale(scale);
        keepPoint(x, y, clientX, clientY);
      }

      function applyLayout() {
        viewState.base = viewState.reading ? viewState.readScale : viewState.wholeScale;
        modalLayoutBtn.hidden = viewState.wholeScale >= 0.98;
        modalLayoutBtn.setAttribute('aria-pressed', String(viewState.reading));
        modalLayoutBtn.textContent = viewState.reading ? '缩小看全貌' : '放大阅读';
        hideTooltip();
        setScale(viewState.base);
        modalViewport.scrollTop = 0;
        modalViewport.scrollLeft = 0;
      }

      function fit() {
        if (!built) return;
        var style = getComputedStyle(modalViewport);
        var availW = modalViewport.clientWidth - (parseFloat(style.paddingLeft) || 0) - (parseFloat(style.paddingRight) || 0);
        var availH = modalViewport.clientHeight - (parseFloat(style.paddingTop) || 0) - (parseFloat(style.paddingBottom) || 0);
        if (availW <= 0 || availH <= 0) return;
        modalCanvas.style.transform = 'none';
        modalSizer.style.width = '';
        modalSizer.style.height = '';
        viewState.width = modalCanvas.offsetWidth;
        viewState.height = modalCanvas.offsetHeight;
        if (!viewState.width || !viewState.height) return;
        drawSubwayEdges(modalWrap, graph);
        viewState.wholeScale = Math.min(1, availW / viewState.width, availH / viewState.height);
        viewState.readScale = Math.min(1, availW / viewState.width);
        viewState.minScale = Math.min(viewState.wholeScale, viewState.readScale, 1);
        applyLayout();
      }

      function build() {
        if (built) return;
        modalEl.innerHTML =
          '<div class="roadmap-ltree-map-panel">' +
            '<div class="roadmap-ltree-map-bar">' +
              '<h1 id="co-subway-modal-title" class="roadmap-ltree-map-title">' +
                '<span>' + esc(graph.company.name) + ' · 技术路线全景</span>' +
                '<span class="roadmap-ltree-map-count">' + graph.routes.length + ' 条路线 · ' + graph.nodes.length + ' 个节点</span>' +
              '</h1>' +
              '<div class="roadmap-ltree-map-legend">' +
                '<p>实线为同路线迭代，虚线为跨路线衍生/汇合。点左侧路线名筛选，点节点返回时间轴定位。</p>' +
                '<p class="roadmap-ltree-map-hint roadmap-ltree-map-hint--mouse">拖动平移；Ctrl / ⌘ + 滚轮、触控板捏合或 + / − 键缩放，0 键复位。</p>' +
                '<p class="roadmap-ltree-map-hint roadmap-ltree-map-hint--touch">单指拖动平移，双指捏合缩放；点节点定位时间轴卡片。</p>' +
              '</div>' +
              '<div class="roadmap-ltree-map-controls" role="group" aria-label="缩放">' +
                '<button type="button" class="roadmap-ltree-map-btn roadmap-ltree-map-zoom-out" aria-label="缩小" title="缩小 (-)">' +
                  '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true" focusable="false"><path d="M3.5 8h9"/></svg>' +
                '</button>' +
                '<output class="roadmap-ltree-map-level" aria-live="polite">100%</output>' +
                '<button type="button" class="roadmap-ltree-map-btn roadmap-ltree-map-zoom-in" aria-label="放大" title="放大 (+)">' +
                  '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true" focusable="false"><path d="M8 3.5v9M3.5 8h9"/></svg>' +
                '</button>' +
                '<button type="button" class="roadmap-ltree-map-btn roadmap-ltree-map-reset" aria-label="复位（0 键）" title="复位（0 键）">' +
                  '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/></svg>' +
                '</button>' +
                '<button type="button" class="roadmap-ltree-map-btn roadmap-ltree-map-layout">放大阅读</button>' +
              '</div>' +
              '<button type="button" class="roadmap-ltree-map-close" autofocus aria-label="关闭" title="关闭 (Esc)">' +
                '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true" focusable="false"><path d="M4 4l8 8M12 4l-8 8"/></svg>' +
              '</button>' +
            '</div>' +
            '<div class="roadmap-ltree-map-viewport" tabindex="0" role="group" aria-label="技术路线全景画布：方向键平移，+ / − 缩放，0 键复位">' +
              '<div class="roadmap-ltree-map-sizer">' +
                '<div class="roadmap-ltree-map-canvas">' +
                  renderSubwayGridHtml(graph, activeRoute) +
                '</div>' +
              '</div>' +
            '</div>' +
          '</div>';

        modalPanel = modalEl.querySelector('.roadmap-ltree-map-panel');
        modalViewport = modalEl.querySelector('.roadmap-ltree-map-viewport');
        modalSizer = modalEl.querySelector('.roadmap-ltree-map-sizer');
        modalCanvas = modalEl.querySelector('.roadmap-ltree-map-canvas');
        modalWrap = modalEl.querySelector('.co-subway-wrap');
        modalClose = modalEl.querySelector('.roadmap-ltree-map-close');
        modalZoomIn = modalEl.querySelector('.roadmap-ltree-map-zoom-in');
        modalZoomOut = modalEl.querySelector('.roadmap-ltree-map-zoom-out');
        modalReset = modalEl.querySelector('.roadmap-ltree-map-reset');
        modalLevel = modalEl.querySelector('.roadmap-ltree-map-level');
        modalLayoutBtn = modalEl.querySelector('.roadmap-ltree-map-layout');
        built = true;

        bindSubwaySurface(modalWrap, modalViewport, { panY: true, allowPanOverNode: true });
        hydrateSubwayNodeHealth(modalEl);

        modalClose.addEventListener('click', function () { close(false); });
        modalZoomIn.addEventListener('click', function () { zoomTo(viewState.scale * MAP_ZOOM_STEP); });
        modalZoomOut.addEventListener('click', function () { zoomTo(viewState.scale / MAP_ZOOM_STEP); });
        modalReset.addEventListener('click', function () {
          hideTooltip();
          setScale(viewState.base);
          modalViewport.scrollTop = 0;
          modalViewport.scrollLeft = 0;
        });
        modalLayoutBtn.addEventListener('click', function () {
          viewState.reading = !viewState.reading;
          applyLayout();
        });
        modalViewport.addEventListener('scroll', hideTooltip, { passive: true });
        modalPanel.addEventListener('keydown', function (ev) {
          if (ev.key === 'Tab' || ev.ctrlKey || ev.metaKey || ev.altKey) return;
          if (ev.key === '+' || ev.key === '=') {
            zoomTo(viewState.scale * MAP_ZOOM_STEP);
          } else if (ev.key === '-' || ev.key === '_') {
            zoomTo(viewState.scale / MAP_ZOOM_STEP);
          } else if (ev.key === '0') {
            hideTooltip();
            setScale(viewState.base);
            modalViewport.scrollTop = 0;
            modalViewport.scrollLeft = 0;
          } else if (MAP_PAN_KEYS[ev.key] && modalViewport.contains(ev.target)) {
            var step = ev.shiftKey ? 240 : 60;
            modalViewport.scrollLeft += MAP_PAN_KEYS[ev.key][0] * step;
            modalViewport.scrollTop += MAP_PAN_KEYS[ev.key][1] * step;
          } else {
            return;
          }
          ev.preventDefault();
        });

        var pinch = null;
        function touchCenter(touches) {
          var a = touches[0];
          var b = touches[1];
          return {
            x: (a.clientX + b.clientX) / 2,
            y: (a.clientY + b.clientY) / 2,
            d: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)
          };
        }
        modalViewport.addEventListener('touchstart', function (ev) {
          if (ev.touches.length !== 2) return;
          var c = touchCenter(ev.touches);
          var frame = modalCanvas.getBoundingClientRect();
          pinch = {
            d: c.d,
            scale: viewState.scale,
            x: (c.x - frame.left) / (viewState.scale || 1),
            y: (c.y - frame.top) / (viewState.scale || 1)
          };
          hideTooltip();
          clearTraceIn(modalWrap);
        }, { passive: true });
        modalViewport.addEventListener('touchmove', function (ev) {
          if (!pinch || ev.touches.length !== 2 || pinch.d < 1) return;
          ev.preventDefault();
          var c = touchCenter(ev.touches);
          setScale(clampScale(pinch.scale * c.d / pinch.d));
          keepPoint(pinch.x, pinch.y, c.x, c.y);
        }, { passive: false });
        function endPinch(ev) {
          if (ev.touches.length < 2) pinch = null;
        }
        modalViewport.addEventListener('touchend', endPinch);
        modalViewport.addEventListener('touchcancel', endPinch);
        modalViewport.addEventListener('wheel', function (ev) {
          if (!ev.ctrlKey && !ev.metaKey) return;
          ev.preventDefault();
          var delta = ev.deltaY;
          if (ev.deltaMode === 1) delta *= 16;
          else if (ev.deltaMode === 2) delta *= modalViewport.clientHeight;
          zoomTo(viewState.scale * Math.exp(-delta * 0.002), ev.clientX, ev.clientY);
        }, { passive: false });
      }

      // Safari 等尚未支持 <dialog closedby="any"> 的轻点关闭回退
      if (typeof window.HTMLDialogElement !== 'function' || !('closedBy' in window.HTMLDialogElement.prototype)) {
        var pressedOutside = false;
        var isOutside = function (ev) {
          var rect = modalEl.getBoundingClientRect();
          return ev.clientX < rect.left || ev.clientX > rect.right || ev.clientY < rect.top || ev.clientY > rect.bottom;
        };
        modalEl.addEventListener('pointerdown', function (ev) {
          pressedOutside = modalEl.open && isOutside(ev);
        });
        modalEl.addEventListener('pointerup', function (ev) {
          if (pressedOutside && modalEl.open && isOutside(ev)) close(false);
          pressedOutside = false;
        });
      }

      function onCloseCleanup() {
        modalEl.returnValue = '';
        hideTooltip();
        if (modalWrap) clearTraceIn(modalWrap);
        restoreTooltip();
        var keepFocus = viewState.keepFocusOnClose;
        viewState.keepFocusOnClose = false;
        modalEl.hidden = true;
        if (!keepFocus && typeof modalEl.showModal !== 'function' && viewState.opener && typeof viewState.opener.focus === 'function') {
          viewState.opener.focus();
        }
      }
      modalEl.addEventListener('close', onCloseCleanup);

      function open() {
        build();
        viewState.opener = document.activeElement;
        viewState.reading = false;
        var tip = document.getElementById('detail-inline-link-tooltip');
        if (tip && tip.parentNode !== modalEl) {
          tooltipHome = { parent: tip.parentNode, nextSibling: tip.nextSibling };
          modalEl.appendChild(tip);
        }
        modalEl.hidden = false;
        if (!modalEl.open) {
          if (typeof modalEl.showModal === 'function') {
            modalEl.showModal();
          } else {
            modalEl.setAttribute('open', '');
          }
        }
        applySubwayFilterState(modalWrap);
        hideTooltip();
        fit();
        modalClose.focus();
      }

      function close(keepFocus) {
        if (!modalEl.open && !modalEl.hasAttribute('open')) return;
        viewState.keepFocusOnClose = Boolean(keepFocus);
        if (typeof modalEl.close === 'function') {
          modalEl.close();
        } else {
          modalEl.removeAttribute('open');
          onCloseCleanup();
        }
      }

      modalEl._destroy = function () {
        if (modalEl.open && typeof modalEl.close === 'function') modalEl.close();
        restoreTooltip();
      };

      return {
        open: open,
        close: close,
        fit: fit,
        isOpen: function () { return Boolean(modalEl.open || modalEl.hasAttribute('open')); },
        get wrap() { return modalWrap; }
      };
    }

    bindSubwaySurface(wrapEl, scrollEl, { panY: false, allowPanOverNode: false });
    if (resetBtn) resetBtn.addEventListener('click', function () { setRouteFilter(''); });
    if (filterClear) filterClear.addEventListener('click', function () { setRouteFilter(''); });
    if (timelineEl) {
      timelineEl.addEventListener('click', function (ev) {
        var link = ev.target && ev.target.closest ? ev.target.closest('[data-scroll-node]') : null;
        if (!link) return;
        ev.preventDefault();
        scrollToTimelineNode(link.getAttribute('data-scroll-node'));
      });
    }

    modalCtrl = createSubwayModal();
    modalCleanup = function () {
      var prev = document.getElementById('co-subway-modal');
      if (prev) {
        if (typeof prev._destroy === 'function') prev._destroy();
        prev.remove();
      }
    };
    if (expandBtn) {
      expandBtn.addEventListener('click', function () { modalCtrl.open(); });
    }

    function redrawAll() {
      drawSubwayEdges(wrapEl, graph);
      if (modalCtrl && modalCtrl.isOpen()) modalCtrl.fit();
    }

    if (typeof window.requestAnimationFrame === 'function') {
      window.requestAnimationFrame(redrawAll);
    } else {
      redrawAll();
    }

    if (resizeObserver) {
      resizeObserver.disconnect();
      resizeObserver = null;
    }
    if (typeof window.ResizeObserver === 'function') {
      resizeObserver = new window.ResizeObserver(function () {
        if (resizeRaf) window.cancelAnimationFrame(resizeRaf);
        resizeRaf = window.requestAnimationFrame(function () {
          resizeRaf = 0;
          redrawAll();
        });
      });
      resizeObserver.observe(scrollEl);
    }
    if (windowResizeHandler) {
      window.removeEventListener('resize', windowResizeHandler);
    }
    windowResizeHandler = function () {
      if (typeof window.requestAnimationFrame === 'function') {
        if (resizeRaf) window.cancelAnimationFrame(resizeRaf);
        resizeRaf = window.requestAnimationFrame(function () {
          resizeRaf = 0;
          redrawAll();
        });
      } else {
        redrawAll();
      }
    };
    window.addEventListener('resize', windowResizeHandler);
  }

  function render(data) {
    if (modalCleanup) {
      modalCleanup();
      modalCleanup = null;
    }
    var companies = window.OrgRouteOrder.sort(Array.isArray(data && data[KIND.list]) ? data[KIND.list] : []);
    var lenses = (data && data.lenses) || {};
    mount.classList.remove('data-loading');
    mount.removeAttribute('aria-live');
    if (!companies.length) {
      mount.innerHTML = '<p class="data-meta">暂无' + KIND.noun + '路线数据。</p>';
      return;
    }
    var key = new URLSearchParams(window.location.search).get('id') || companies[0].key;
    var index = -1;
    for (var i = 0; i < companies.length; i++) {
      if (companies[i].key === key) index = i;
    }
    var company = index >= 0 ? companies[index] : null;
    var graph = company ? buildOrgGraph(company) : null;
    var body = company
      ? renderCompany(company, lenses, graph) + renderPager(companies, index)
      : '<p class="data-meta">未找到' + KIND.noun + '「' + esc(key) + '」，请从上方选择。</p>';
    mount.innerHTML = renderSwitcher(companies, lenses, company) + body;
    if (company) {
      document.title = company.name + ' 技术路线 | Robotics Notebooks';
    }
    bindSwitcherControls();
    if (graph) bindSubwayInteractions(graph);
    // 窄屏机构条横向滚动时，把当前机构滚进可视区（.co-tabs 为 relative，offsetLeft 相对它）
    var active = mount.querySelector('.co-tab.is-active');
    var bar = mount.querySelector('.co-tabs');
    if (active && bar && bar.scrollWidth > bar.clientWidth) {
      bar.scrollLeft = active.offsetLeft - (bar.clientWidth - active.offsetWidth) / 2;
    }
  }

  // 元数据与路线数据并行请求：先秒出时间线正文与地铁演进图，link-graph 到达后再渐进补全节点徽标，避免整页被 700 KB 图谱阻塞。
  var metadataPromise = window.RNLinkGraph
    ? window.RNLinkGraph.ensure().catch(function () { return null; })
    : Promise.resolve(null);

  fetch(KIND.data)
    .then(function (res) {
      if (!res.ok) throw new Error('HTTP ' + res.status);
      return res.json();
    })
    .then(function (data) {
      render(data);
      return metadataPromise.then(function () { hydrateNodeMetadata(); });
    })
    .catch(function (err) {
      console.warn('[company-roadmap] 加载失败', err);
      mount.classList.remove('data-loading');
      mount.removeAttribute('aria-live');
      mount.innerHTML = '<p class="data-meta">' + KIND.noun + '路线数据加载失败，可先看 <a href="' +
        esc(detailHref(COMPARISON_ID)) + '">' + KIND.fallbackLabel + '</a>。</p>';
    });
})();
