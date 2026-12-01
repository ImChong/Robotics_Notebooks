(async function () {
  /* ── 颜色 & 类型标签 ── */
  const TYPE_COLOR = {
    concept:       '#60a5fa',
    method:        '#34d399',
    task:          '#f472b6',
    entity:        '#fbbf24',
    comparison:    '#c084fc',
    query:         '#94a3b8',
    formalization: '#fb923c',
    overview:      '#64748b',
    reference:     '#818cf8',
    reference_page:'#818cf8',
    tech_map_node: '#a3e635',
    roadmap:       '#22d3ee',
    roadmap_page:  '#22d3ee',
    '':            '#64748b',
  };
  const TYPE_LEGEND_ORDER = [
    'concept', 'method', 'task', 'formalization', 'comparison',
    'entity', 'query', 'overview', 'reference_page', 'tech_map_node', 'roadmap_page',
  ];
  function formatTypeLegendLabel(type) {
    const api = window.RNWikiTypeLabels;
    if (api && api.formatBilingual) return api.formatBilingual(type);
    return type || '知识页';
  }
  const TYPE_FILTER_OPTIONS = TYPE_LEGEND_ORDER.map((type) => ({
    value: type,
    label: formatTypeLegendLabel(type),
    color: TYPE_COLOR[type] || TYPE_COLOR[''],
  })).concat([
    { value: '__orphan__', label: '孤儿（度≤1）', color: '#94a3b8' },
  ]);
  // 筛选浮窗与图例共用同一份文案（判据见 scripts/generate_link_graph.py compute_health_score）
  const HEALTH_FILTER_OPTIONS = [
    { value: '0', label: '0分 — 缺 summary/sources', color: '#f87171' },
    { value: '1', label: '1分 — 仅元数据，或 status: stub', color: '#fb923c' },
    { value: '2', label: '2分 — 骨架达标 / 原文读完 缺一，或 status: draft', color: '#facc15' },
    { value: '3', label: '3分 — 骨架达标且原文已读完', color: '#4ade80' }
  ];
  // 开源：teal（可复现入口）；未开源：rose（与健康度红 / 类型粉区分）
  const OPENSOURCE_COLOR_OPEN = '#2dd4bf';
  const OPENSOURCE_COLOR_CLOSED = '#fb7185';
  function nodeIsOpenSource(d) {
    return !!d.has_repo;
  }
  function nodeOpensourceKey(d) {
    return nodeIsOpenSource(d) ? 'open' : 'closed';
  }
  function nodeOpensourceColor(d) {
    return nodeIsOpenSource(d) ? OPENSOURCE_COLOR_OPEN : OPENSOURCE_COLOR_CLOSED;
  }
  const COMMUNITY_COLORS = d3.schemeTableau10.concat([
    '#e377c2', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#c5b0d5'
  ]);
  const graphLegend = document.getElementById('graph-legend');
  const graphLegendFab = document.getElementById('graph-legend-fab');
  const graphLegendScrim = document.getElementById('graph-legend-scrim');
  let legendDrawerOpen = false;

  function setLegendDrawerOpen(open) {
    legendDrawerOpen = !!open;
    if (graphLegend) graphLegend.classList.toggle('graph-legend-open', legendDrawerOpen);
    if (graphLegendScrim) {
      graphLegendScrim.classList.toggle('is-visible', legendDrawerOpen);
      graphLegendScrim.hidden = !legendDrawerOpen;
      graphLegendScrim.setAttribute('aria-hidden', legendDrawerOpen ? 'false' : 'true');
    }
    if (graphLegendFab) {
      graphLegendFab.setAttribute('aria-expanded', legendDrawerOpen ? 'true' : 'false');
      graphLegendFab.setAttribute('aria-label', legendDrawerOpen ? '关闭图例' : '打开图例');
    }
  }

  function closeLegendDrawer() { setLegendDrawerOpen(false); }
  function toggleLegendDrawer() { setLegendDrawerOpen(!legendDrawerOpen); }

  if (graphLegendFab) {
    graphLegendFab.addEventListener('click', (ev) => {
      ev.stopPropagation();
      toggleLegendDrawer();
    });
  }
  if (graphLegendScrim) {
    graphLegendScrim.addEventListener('click', () => closeLegendDrawer());
  }
  const filterToggle = document.getElementById('filter-toggle');
  const filterLabel = document.getElementById('filter-label');
  const filterPanel = document.getElementById('filter-panel');
  const filterPanelTitle = document.getElementById('filter-panel-title');
  const filterSubtitle = document.getElementById('filter-subtitle');
  const filterModeTypeBtn = document.getElementById('filter-mode-type');
  const filterModeCommunityBtn = document.getElementById('filter-mode-community');
  const filterModeOpensourceBtn = document.getElementById('filter-mode-opensource');
  const filterModeHealthBtn = document.getElementById('filter-mode-health');
  const filterPanelBody = document.getElementById('filter-panel-body');
  const filterDimensionLabel = document.getElementById('filter-dimension-label');
  const filterDimensionCurrent = document.getElementById('filter-dimension-current');
  const filterPanelScrim = document.getElementById('filter-panel-scrim');
  const FILTER_DIMENSION_META = {
    type: { icon: 'tag', unit: '项' },
    community: { icon: 'puzzle', unit: '个社区' },
    opensource: { icon: 'star', unit: '项' },
    health: { icon: 'heart-pulse', unit: '项' },
  };

  function graphUiIconHtml(name) {
    return (window.RNIcons && window.RNIcons.svg) ? window.RNIcons.svg(name) : '';
  }

  function graphDepthIconHtml(key, meta) {
    return (window.RNIcons && window.RNIcons.depthSvg)
      ? window.RNIcons.depthSvg(key, meta && meta.icon)
      : graphUiIconHtml('tag');
  }

  /* 筛选浮窗三区手风琴：维度 / 路线视图 / 研究机构 同时仅展开一个；默认「按社区」 */
  const FILTER_ACCORDION_DEFAULT_ID = 'filter-dimension-section';
  const FILTER_ACCORDION_SECTION_IDS = [
    'filter-dimension-section',
    'filter-depth-section',
    'filter-institution-section',
  ];
  let filterAccordionLock = false;

  function getFilterAccordionSections() {
    return FILTER_ACCORDION_SECTION_IDS
      .map((id) => document.getElementById(id))
      .filter(Boolean);
  }

  function getFilterAccordionPane(section) {
    if (!section) return null;
    return section.querySelector(
      ':scope > .filter-dimension-list, :scope > .filter-depth-chips, :scope > .filter-institution-list'
    );
  }

  function ensureFilterScrollChrome(section) {
    let chrome = section.querySelector(':scope > .filter-scroll-chrome');
    if (chrome) return chrome;
    chrome = document.createElement('div');
    chrome.className = 'filter-scroll-chrome';
    chrome.hidden = true;
    chrome.setAttribute('aria-hidden', 'true');
    chrome.innerHTML = '<div class="filter-scroll-thumb"></div>';
    section.appendChild(chrome);
    return chrome;
  }

  function syncFilterPaneScrollbar(section) {
    if (!section || !filterPanel || filterPanel.hidden) return;
    const pane = getFilterAccordionPane(section);
    const chrome = ensureFilterScrollChrome(section);
    const thumb = chrome.querySelector('.filter-scroll-thumb');
    const summary = section.querySelector(':scope > summary');
    if (summary) {
      section.style.setProperty('--filter-summary-h', `${Math.round(summary.offsetHeight)}px`);
    }
    if (!section.open || !pane || !thumb || section.id === 'filter-depth-section') {
      chrome.hidden = true;
      return;
    }
    const scrollH = pane.scrollHeight;
    const clientH = pane.clientHeight;
    if (scrollH <= clientH + 1) {
      chrome.hidden = true;
      return;
    }
    chrome.hidden = false;
    const trackH = chrome.clientHeight || Math.max(0, section.clientHeight - (summary ? summary.offsetHeight : 0));
    const thumbH = Math.max(28, Math.round(trackH * clientH / scrollH));
    const maxTop = Math.max(0, trackH - thumbH);
    const top = maxTop * pane.scrollTop / Math.max(1, scrollH - clientH);
    thumb.style.height = `${thumbH}px`;
    thumb.style.transform = `translateY(${Math.round(top)}px)`;
  }

  function syncOpenFilterPaneScrollbar() {
    if (!filterPanel || filterPanel.hidden) return;
    getFilterAccordionSections().forEach((section) => {
      if (section.open) syncFilterPaneScrollbar(section);
      else {
        const chrome = section.querySelector(':scope > .filter-scroll-chrome');
        if (chrome) chrome.hidden = true;
      }
    });
  }

  const supportsDetailsName = typeof HTMLDetailsElement !== 'undefined' && 'name' in HTMLDetailsElement.prototype;

  function syncFilterSummaryDisabledState(sections) {
    sections.forEach((s) => {
      const sum = s.querySelector(':scope > summary');
      if (sum) sum.setAttribute('aria-disabled', s.open ? 'true' : 'false');
    });
  }

  function openFilterAccordionSection(sectionId) {
    const sections = getFilterAccordionSections();
    if (!sections.length) return;
    const target =
      sections.find((s) => s.id === sectionId) ||
      sections.find((s) => s.id === FILTER_ACCORDION_DEFAULT_ID) ||
      sections[0];
    filterAccordionLock = true;
    sections.forEach((s) => { s.open = (s === target); });
    syncFilterSummaryDisabledState(sections);
    filterAccordionLock = false;
    requestAnimationFrame(syncOpenFilterPaneScrollbar);
  }

  function initFilterAccordion() {
    const sections = getFilterAccordionSections();
    if (!sections.length) return;
    openFilterAccordionSection(FILTER_ACCORDION_DEFAULT_ID);
    sections.forEach((section) => {
      const summary = section.querySelector(':scope > summary');
      if (summary) {
        summary.addEventListener('click', (ev) => {
          // 保持始终有一个展开区，避免收起后顶部/底部锚定失效
          if (section.open) ev.preventDefault();
        });
      }
      const pane = getFilterAccordionPane(section);
      if (pane) {
        pane.addEventListener('scroll', () => syncFilterPaneScrollbar(section), { passive: true });
      }
      section.addEventListener('toggle', () => {
        if (filterAccordionLock) return;
        if (section.open) {
          if (!supportsDetailsName) {
            filterAccordionLock = true;
            sections.forEach((s) => { if (s !== section) s.open = false; });
            filterAccordionLock = false;
          }
          syncFilterSummaryDisabledState(sections);
          requestAnimationFrame(syncOpenFilterPaneScrollbar);
          return;
        }
        if (!sections.some((s) => s.open)) {
          openFilterAccordionSection(FILTER_ACCORDION_DEFAULT_ID);
        } else {
          syncFilterSummaryDisabledState(sections);
          requestAnimationFrame(syncOpenFilterPaneScrollbar);
        }
      });
    });
    window.addEventListener('resize', () => requestAnimationFrame(syncOpenFilterPaneScrollbar));
    // 列表异步填入后补一次滑块尺寸
    setTimeout(syncOpenFilterPaneScrollbar, 0);
    setTimeout(syncOpenFilterPaneScrollbar, 800);
  }
  initFilterAccordion();

  /* 连接数 / 更新时间 Top N：优先使用原生 <details name> 互斥展开，不支持时回退 JS toggle */
  const FILTER_TOPN_SECTION_IDS = [
    'filter-degree-section',
    'filter-recency-section',
  ];
  let filterTopNAccordionLock = false;

  function initFilterTopNAccordion() {
    if (supportsDetailsName) return;
    const sections = FILTER_TOPN_SECTION_IDS
      .map((id) => document.getElementById(id))
      .filter(Boolean);
    if (sections.length < 2) return;
    sections.forEach((section) => {
      section.addEventListener('toggle', () => {
        if (filterTopNAccordionLock) return;
        if (!section.open) return;
        filterTopNAccordionLock = true;
        sections.forEach((s) => { if (s !== section) s.open = false; });
        filterTopNAccordionLock = false;
      });
    });
  }
  initFilterTopNAccordion();

  function isFilterPanelMobileMode() {
    return window.matchMedia('(max-width: 768px)').matches;
  }

  function setFilterPanelOpen(open) {
    if (open && areFiltersLocked()) return;
    if (!filterPanel) return;
    filterPanel.hidden = !open;
    filterPanel.setAttribute('aria-hidden', open ? 'false' : 'true');
    if (open) requestAnimationFrame(syncOpenFilterPaneScrollbar);
    if (!filterPanelScrim) return;
    if (isFilterPanelMobileMode() && open) {
      filterPanelScrim.classList.add('is-visible');
      filterPanelScrim.hidden = false;
      filterPanelScrim.setAttribute('aria-hidden', 'false');
    } else {
      filterPanelScrim.classList.remove('is-visible');
      filterPanelScrim.hidden = true;
      filterPanelScrim.setAttribute('aria-hidden', 'true');
    }
  }

  if (filterPanelScrim) {
    filterPanelScrim.addEventListener('click', () => setFilterPanelOpen(false));
  }

  let colorMode = 'community';
  let activeFilters = new Set();
  let timelineAnimating = false;   // 处于时序模式（播放 / 暂停 / 拖拽中均为 true）
  let timeline3D = false;          // 当前时序模式跑在 3D 视图（决定走 3D 还是 2D 推进逻辑）
  let timelinePlaying = false;     // 计时器是否正在推进
  let timelineAnimTimer = null;
  let timelineOrdered = [];        // 按时间排序后的节点
  let timelineIdx = 0;             // 当前已显现节点数（进度）
  let timelineTotal = 0;
  let timelineStepMs = 40;
  let timelineBatchSize = 1;
  let timelineIncident = null;        // nodeId -> 关联边数组（把新节点种在邻居附近）
  let timelineSavedPositions = null;  // 进入前布局快照（退出时还原）
  let timelineLastFit = 0;            // 上次相机自适应时间戳（节流）
  const timelineRevealedIds = new Set();
  const TIMELINE_TARGET_MS = 12000;

  function areFiltersLocked() {
    return timelineAnimating;
  }

  let communityColorMap = new Map();
  let communityLabelMap = new Map();
  let communityMetaMap = new Map();

  function getSortedCommunities() {
    const list = graphData && graphData.communities ? graphData.communities.slice() : [];
    return list.sort((a, b) => {
      if (a.id === 'community-other') return 1;
      if (b.id === 'community-other') return -1;
      const sizeDiff = (b.size || 0) - (a.size || 0);
      if (sizeDiff !== 0) return sizeDiff;
      return String(a.label || a.id).localeCompare(String(b.label || b.id), 'zh-CN');
    });
  }

  function initCommunityMapsFromGraph() {
    communityColorMap = new Map();
    communityLabelMap = new Map();
    communityMetaMap = new Map();
    let namedColorIdx = 0;
    getSortedCommunities().forEach((community) => {
      const color = community.id === 'community-other'
        ? '#94a3b8'
        : COMMUNITY_COLORS[namedColorIdx++ % COMMUNITY_COLORS.length];
      communityColorMap.set(community.id, color);
      communityLabelMap.set(community.id, community.label || community.id);
      communityMetaMap.set(community.id, community);
    });
  }

  function formatCommunityOptionLabel(communityId) {
    const meta = communityMetaMap.get(communityId);
    const label = communityLabelMap.get(communityId) || communityId;
    if (!meta || meta.size == null) return label;
    return label + ' (' + meta.size + ')';
  }

  // 研究机构维度：一个节点可属于多个机构（d.institutions 为 id 数组），复用社区色板。
  let institutionColorMap = new Map();
  let institutionLabelMap = new Map();
  let institutionMetaMap = new Map();

  function getSortedInstitutions() {
    const list = graphData && graphData.institutions ? graphData.institutions.slice() : [];
    return list.sort((a, b) => {
      const sizeDiff = (b.size || 0) - (a.size || 0);
      if (sizeDiff !== 0) return sizeDiff;
      return String(a.label || a.id).localeCompare(String(b.label || b.id), 'zh-CN');
    });
  }

  function initInstitutionMapsFromGraph() {
    institutionColorMap = new Map();
    institutionLabelMap = new Map();
    institutionMetaMap = new Map();
    let idx = 0;
    getSortedInstitutions().forEach((inst) => {
      institutionColorMap.set(inst.id, COMMUNITY_COLORS[idx++ % COMMUNITY_COLORS.length]);
      institutionLabelMap.set(inst.id, inst.label || inst.id);
      institutionMetaMap.set(inst.id, inst);
    });
  }

  function nodeInstitutions(d) {
    return Array.isArray(d.institutions) ? d.institutions : [];
  }

  // 研究机构筛选：独立于着色维度的过滤面（与「路线视图」同类），多选；命中任一
  // 所选机构即保留，着色仍由 colorMode 决定（社区/类型/开源/健康度），不改图例配色。
  const activeInstitutions = new Set();

  function nodeMatchesInstitutionFilter(d) {
    if (!activeInstitutions.size) return true;
    return nodeInstitutions(d).some((id) => activeInstitutions.has(id));
  }

  function updateInstitutionFilterSummary() {
    const cur = document.getElementById('filter-institution-current');
    if (!cur) return;
    const n = activeInstitutions.size;
    cur.innerHTML = '<span>' + graphUiIconHtml('building') + '</span><span>' + (n ? n + ' 个机构' : '全部') + '</span>';
  }

  function renderInstitutionFilterSection() {
    const listEl = document.getElementById('filter-institution-list');
    if (!listEl) return;
    const insts = getSortedInstitutions();
    if (!insts.length) {
      listEl.innerHTML = '<div class="filter-empty">暂无机构数据</div>';
      updateInstitutionFilterSummary();
      return;
    }
    listEl.innerHTML = insts.map((inst) => {
      const checked = activeInstitutions.has(inst.id) ? ' checked' : '';
      const color = institutionColorMap.get(inst.id) || COMMUNITY_COLORS[9];
      const countBadge = inst.size != null
        ? '<span class="filter-count-badge">' + escapeHtml(String(inst.size)) + '</span>'
        : '';
      return '<label class="filter-item">'
        + '<input type="checkbox" data-institution-filter value="' + escapeHtml(inst.id) + '"' + checked + ' /> '
        + '<span class="filter-dot" style="background:' + escapeHtml(color) + '"></span>'
        + '<span class="filter-item-label">' + escapeHtml(institutionLabelMap.get(inst.id) || inst.id) + '</span>'
        + countBadge
        + '</label>';
    }).join('');
    listEl.querySelectorAll('input[data-institution-filter]').forEach((cb) => {
      cb.addEventListener('change', () => {
        if (areFiltersLocked()) return;
        if (cb.checked) activeInstitutions.add(cb.value);
        else activeInstitutions.delete(cb.value);
        applyFilters();
        updateFilterCount();
        updateInstitutionFilterSummary();
      });
    });
    updateInstitutionFilterSummary();
    requestAnimationFrame(syncOpenFilterPaneScrollbar);
  }

  let focusedCommunityId = null;
  let focusedType = null;
  let focusedOpensource = null;
  let focusedHealth = null;

  /* ── 路线视图（V22 P3）：复用 link-graph.json 的 path / community 元数据 ── */
  // 每个纵深给一组路径片段或 community id，命中即视为属于该纵深（叠加关系，任一命中即可）。
  // 纵深命中规则迁移至共享模块 depth-filters.js（与详情页徽标同源）。
  const DEPTH_FILTERS = window.RNDepthFilters.DEPTH_FILTERS;
  const DEPTH_META = window.RNDepthFilters.DEPTH_META;
  let currentDepth = 'all';
  const topicIntroBanner = document.getElementById('depth-intro-banner');
  const topicIntroBadge = document.getElementById('depth-intro-badge');
  const topicIntroText = document.getElementById('depth-intro-text');
  const topicIntroLink = document.getElementById('depth-intro-link');

  function isCurrentTopicHub(d) {
    return currentDepth !== 'all'
      && window.RNDepthFilters.isDepthHub(d, currentDepth);
  }

  let kbChatPanelOpen = false;
  let kbChatResizeObserver = null;
  let kbChatObservedPanel = null;

  function syncHintChatOcclusion(open, panelEl) {
    const hints = [
      typeof graphHint2dEl !== 'undefined' ? graphHint2dEl : document.getElementById('graph-hint-2d'),
      typeof graphHintPerspectiveEl !== 'undefined' ? graphHintPerspectiveEl : document.getElementById('graph-hint-perspective'),
      typeof graphHint3dEl !== 'undefined' ? graphHint3dEl : document.getElementById('graph-hint-3d'),
    ];
    const panelRect = (open && panelEl && !panelEl.hidden && typeof panelEl.getBoundingClientRect === 'function')
      ? panelEl.getBoundingClientRect()
      : null;
    hints.forEach((el) => {
      if (!el || !el.classList) return;
      if (!panelRect || panelRect.width <= 0 || el.hidden) {
        el.classList.remove('is-chat-occluded');
        return;
      }
      const rect = el.getBoundingClientRect();
      const overlaps = rect.width > 0
        && rect.right + 10 > panelRect.left
        && rect.left < panelRect.right + 10
        && rect.top < panelRect.bottom + 8
        && rect.bottom > panelRect.top - 8;
      el.classList.toggle('is-chat-occluded', overlaps);
    });
  }

  function syncDepthBannerChatOffset() {
    const stack = document.getElementById('fabStackRight');
    const open = kbChatPanelOpen || Boolean(stack && stack.classList.contains('is-chat-open'));
    const panelEl = document.getElementById('kbChatPanel');
    if (panelEl && typeof ResizeObserver === 'function' && kbChatObservedPanel !== panelEl) {
      if (kbChatResizeObserver) kbChatResizeObserver.disconnect();
      kbChatResizeObserver = new ResizeObserver(() => {
        syncDepthBannerChatOffset();
      });
      kbChatResizeObserver.observe(panelEl);
      kbChatObservedPanel = panelEl;
    }
    syncHintChatOcclusion(open, panelEl);
    if (!topicIntroBanner) return;
    if (!open || topicIntroBanner.hidden) {
      topicIntroBanner.style.removeProperty('--depth-banner-chat-shift');
      topicIntroBanner.classList.remove('is-chat-occluded');
      return;
    }
    const panelW = (panelEl && !panelEl.hidden)
      ? Math.ceil(panelEl.getBoundingClientRect().width)
      : 0;
    if (panelW <= 0) {
      topicIntroBanner.style.removeProperty('--depth-banner-chat-shift');
      topicIntroBanner.classList.remove('is-chat-occluded');
      return;
    }
    const shift = panelW + 12;
    const wrapW = (wrap && wrap.clientWidth) ? wrap.clientWidth : window.innerWidth;
    const availW = wrapW - 40 - shift;
    if (availW >= 260) {
      topicIntroBanner.style.setProperty('--depth-banner-chat-shift', shift + 'px');
      topicIntroBanner.classList.remove('is-chat-occluded');
    } else {
      topicIntroBanner.style.removeProperty('--depth-banner-chat-shift');
      topicIntroBanner.classList.add('is-chat-occluded');
    }
  }

  document.addEventListener('rn-kb-chat:state', (ev) => {
    kbChatPanelOpen = Boolean(ev && ev.detail && ev.detail.open);
    syncDepthBannerChatOffset();
    if (kbChatPanelOpen) requestAnimationFrame(syncDepthBannerChatOffset);
  });

  function updateTopicIntroBanner() {
    if (!topicIntroBanner) return;
    if (!currentDepth || currentDepth === 'all') {
      topicIntroBanner.hidden = true;
      syncDepthBannerChatOffset();
      return;
    }
    const meta = DEPTH_META[currentDepth];
    if (!meta) {
      topicIntroBanner.hidden = true;
      syncDepthBannerChatOffset();
      return;
    }
    topicIntroBanner.hidden = false;
    if (topicIntroBadge) {
      topicIntroBadge.innerHTML = '<span>' + graphDepthIconHtml(currentDepth, meta) + '</span><span>'
        + escapeHtml(meta.label || currentDepth) + '</span>';
    }
    if (topicIntroText) topicIntroText.textContent = meta.description || '';
    if (topicIntroLink && meta.wikiPath) {
      topicIntroLink.href = pageUrlForPath(meta.wikiPath);
      topicIntroLink.hidden = false;
    } else if (topicIntroLink) {
      topicIntroLink.hidden = true;
    }
    syncDepthBannerChatOffset();
  }

  function nodeMatchesDepth(d) {
    return routeIndexById.has(d.id) || window.RNDepthFilters.matches(d, currentDepth);
  }

  /* ── 路线顺序：节点序号徽标 + 导读条步进 ──
     顺序来自 link-graph.json 里 roadmap 节点的 route_order（路线页正文内链首次出现顺序）。
     不画连线：节点多、跨社区时整条路径连线太密；顺序信息落在节点徽标上，由步进器逐步定位。 */
  let routeOrderIds = [];            // 当前路线正文顺序（含路线页自身）
  const routeIndexById = new Map();  // id → 1 起的序号
  let routeStep = -1;                // -1 = 总览（全部徽标同色）；≥0 = routeOrderIds 下标
  const routeStepsEl = document.getElementById('depth-intro-steps');
  const routeStepPrevEl = document.getElementById('depth-intro-prev');
  const routeStepNextEl = document.getElementById('depth-intro-next');
  const routeStepLabelEl = document.getElementById('depth-intro-step-label');

  // null | 'all' | 'done' | 'current' | 'todo'
  function routeBadgeStateOf(d) {
    const idx = routeIndexById.get(d.id);
    if (!idx) return null;
    if (routeStep < 0) return 'all';
    const i = idx - 1;
    return i === routeStep ? 'current' : (i < routeStep ? 'done' : 'todo');
  }

  function routeBadgeOf(d) {
    const state = routeBadgeStateOf(d);
    return state ? { index: routeIndexById.get(d.id), state } : null;
  }

  function updateRouteStepper() {
    if (!routeStepsEl) return;
    const total = routeOrderIds.length;
    routeStepsEl.hidden = total === 0;
    if (!total) return;
    if (routeStep < 0) {
      routeStepLabelEl.innerHTML = '按正文顺序共 <b>' + total + '</b> 步，点 › 逐步定位';
    } else {
      const d = nodeById2D.get(routeOrderIds[routeStep]);
      routeStepLabelEl.innerHTML = '第 <b>' + (routeStep + 1) + '</b> / ' + total + ' 步 · '
        + escapeHtml((d && (d._info.title || d.label)) || routeOrderIds[routeStep]);
    }
    routeStepPrevEl.disabled = routeStep < 0;
    routeStepNextEl.disabled = routeStep >= total - 1;
  }

  function syncRouteBadges2D() {
    gNodes.selectAll('.node-route-badge').remove();
    routeOrderIds.forEach(id => {
      const d = nodeById2D.get(id);
      if (!d || !d.__el) return;
      const badge = routeBadgeOf(d);
      if (!badge) return;
      const r = scaledRadius(d) * (isCurrentTopicHub(d) ? 1.28 : 1);
      const g = d3.select(d.__el).append('g')
        .attr('class', 'node-route-badge is-' + badge.state)
        .attr('transform', 'translate(' + (r * 0.85) + ',' + (-r * 0.85) + ')');
      g.append('circle').attr('r', 7);
      g.append('text').attr('dy', '0.35em').attr('text-anchor', 'middle').text(badge.index);
    });
  }

  function syncRouteBadges() {
    syncRouteBadges2D();
    if (graph3dView && is3DView()) graph3dView.syncRouteBadges();
    if (perspectiveController && isPerspectiveView()) perspectiveController.syncData(false);
    updateRouteStepper();
  }

  // 相机只在按步进时移动一次，用户随后拖拽 / 缩放不会被抢回视口。
  function flyToRouteStep() {
    const d = nodeById2D.get(routeOrderIds[routeStep]);
    if (!d) return;
    if (is3DView()) {
      if (graph3dView) graph3dView.focusNode(d);
      return;
    }
    if (isPerspectiveView()) {
      if (perspectiveController && typeof perspectiveController.focusNode === 'function') {
        perspectiveController.focusNode(d.id);
      }
      return;
    }
    if (d.x == null) return;
    const k = Math.max(d3.zoomTransform(svg.node()).k, 1.4);
    svg.transition().duration(600).call(
      zoom.transform,
      d3.zoomIdentity.translate(W / 2 - k * d.x, H / 2 - k * d.y).scale(k)
    );
  }

  function setRouteStep(step) {
    const total = routeOrderIds.length;
    if (!total) return;
    routeStep = Math.max(-1, Math.min(total - 1, step));
    syncRouteBadges();
    if (routeStep < 0) {
      if (is3DView()) { if (graph3dView) graph3dView.fitToVisible(); }
      else if (isPerspectiveView()) {
        if (perspectiveController) {
          if (typeof perspectiveController.focusNode === 'function') perspectiveController.focusNode(null);
          perspectiveController.fitToView();
        }
      } else fitToVisibleNodes();
    } else {
      flyToRouteStep();
    }
  }

  function setRouteOrder(hub) {
    routeOrderIds = ((hub && hub.route_order) || []).filter(id => nodeById2D.has(id));
    routeIndexById.clear();
    routeOrderIds.forEach((id, i) => routeIndexById.set(id, i + 1));
    routeStep = -1;
    if (perspectiveController && typeof perspectiveController.focusNode === 'function') {
      perspectiveController.focusNode(null);
    }
  }

  if (routeStepPrevEl) routeStepPrevEl.addEventListener('click', () => setRouteStep(routeStep - 1));
  if (routeStepNextEl) routeStepNextEl.addEventListener('click', () => setRouteStep(routeStep + 1));

  /* ── 可变物理参数 ── */
  let chargeStrength = -100;   // 排斥力（负值，由滑块控制）
  const nodeScale      = 1.0;    // 节点大小倍数
  const linkWidthBase  = 1.0;    // 连接线基础粗细（px）
  const fontSliderVal  = 15;     // 字体缩放（相对 nodeScale）
  let isMagnetic2D = false;
  let isMagnetic3D = false;
  const checkMagneticEl = document.getElementById('check-magnetic');
  // 节点名称显隐：2D / 3D 共享同一开关（默认关闭；与磁吸模式各自记忆不同）
  let showNodeLabels = false;
  // 连线显隐：2D 边层整层不画，3D 走 linkVisibility（同样 2D / 3D 共享同一开关；默认关闭）
  let showEdges = false;
  let labelsSettled2D = false;
  let userZoomed2D = false;
  // 仅由用户手势（滚轮 / 拖拽 / 捏合，ev.sourceEvent 非空）置真；程序化 fit 不算。
  // 用于决定力模拟落稳时是否还要自动 fit：用户已经自己取景就不再抢视口。
  let userGestureZoom2D = false;
  // 力模拟 'end' 只在首屏与「刷新布局」之后各自动 fit 一次；拖拽 / 滑块 / 切视图引起的
  // 重新加热落稳后不再 fit（此前每次 end 都 fitToScreen，把用户缩放吃掉）。
  let pendingAutoFit2D = false;
  const created2DLabels = [];
  const checkNodeLabelsEl = document.getElementById('check-node-labels');
  const checkShowEdgesEl = document.getElementById('check-show-edges');
  const checkTerrainContoursEl = document.getElementById('check-terrain-contours');
  // 社区聚类中心漂浮标签：默认开启；仅「按社区」着色/筛选时可勾选，其余模式下勾选框置灰
  let showCommunityLabels = true;
  const checkCommunityLabelsEl = document.getElementById('check-community-labels');
  const communityLabelsToggleEl = document.getElementById('community-labels-toggle');
  // 提前声明：社区标签默认开启后，simulation tick → updateCommunityLabels → hasActiveGraphFilter
  // 会在下方「搜索」区块初始化前读到 searchQuery；用 let 晚声明会踩 TDZ。
  let searchQuery = '';
  // 兜底桶不漂浮（与 scripts/generate_link_graph.py OTHER_COMMUNITY_ID 对齐）；图例/筛选仍显示
  const OTHER_COMMUNITY_ID = 'community-other';
  function isFloatingCommunityLabelId(id) {
    return !!id && id !== OTHER_COMMUNITY_ID;
  }

  function communityLabelsVisible() {
    return showCommunityLabels && colorMode === 'community' && !timelineAnimating;
  }

  function syncCommunityLabelsCheckbox() {
    if (!checkCommunityLabelsEl) return;
    const enabled = colorMode === 'community';
    checkCommunityLabelsEl.disabled = !enabled;
    checkCommunityLabelsEl.checked = showCommunityLabels;
    if (communityLabelsToggleEl) communityLabelsToggleEl.classList.toggle('is-disabled', !enabled);
  }

  /* ── 更新明度渐变：按 activity 把节点明暗映射到 [RECENCY_DIM_MIN, 1]；
     使用指数曲线（越新越亮、近期更陡）；最暗下限保证旧节点仍可见；
     2D / 3D 共享同一开关 ── */
  const RECENCY_DIM_MIN = 0.2;
  /* 指数陡度：越大则明暗越集中在最近更新；k=3 时中位时间约 0.18 相对亮度 */
  const RECENCY_DIM_EXP_K = 3;
  let recencyDimEnabled = false;
  const checkRecencyDimEl = document.getElementById('check-recency-dim');

  function recencyDimOf(d) {
    if (!recencyDimEnabled) return 1;
    return d._recencyDim != null ? d._recencyDim : 1;
  }

  function isMagneticForCurrentView() {
    return is3DView() ? isMagnetic3D : isMagnetic2D;
  }

  function syncMagneticCheckbox() {
    if (checkMagneticEl) checkMagneticEl.checked = isMagneticForCurrentView();
  }

  function syncNodeLabelsCheckbox() {
    if (checkNodeLabelsEl) checkNodeLabelsEl.checked = showNodeLabels;
  }

  const SPATIAL_VIEW_KEY = 'rn-graph-spatial-view';
  const spatialViewParam = new URLSearchParams(location.search).get('view');
  let spatialViewMode = (function () {
    if (spatialViewParam === '2d') {
      try { localStorage.setItem(SPATIAL_VIEW_KEY, '2d'); } catch (_e) { /* ignore */ }
      return '2d';
    }
    if (spatialViewParam === 'perspective' || spatialViewParam === 'css3d') {
      try { localStorage.setItem(SPATIAL_VIEW_KEY, 'perspective'); } catch (_e) { /* ignore */ }
      return 'perspective';
    }
    if (spatialViewParam === '3d') {
      try { localStorage.setItem(SPATIAL_VIEW_KEY, '3d'); } catch (_e) { /* ignore */ }
      return '3d';
    }
    try {
      const saved = localStorage.getItem(SPATIAL_VIEW_KEY);
      if (saved === '3d' || saved === 'perspective') return saved;
      return '2d';
    } catch (_e) {
      return '2d';
    }
  })();
  let graph3dView = null;
  let graph3dHoverNode = null;
  let perspectiveController = null;
  const perspectiveStageEl = document.getElementById('graph-perspective-stage');
  const graphCanvas3d = document.getElementById('graph-canvas-3d');
  const graphTerrainSvgEl = document.getElementById('graph-terrain-canvas');
  const viewMode2dBtn = document.getElementById('view-mode-2d');
  const viewModePerspectiveBtn = document.getElementById('view-mode-perspective');
  const viewMode3dBtn = document.getElementById('view-mode-3d');
  const toolbarView2dBtn = document.getElementById('toolbar-view-2d');
  const toolbarViewPerspBtn = document.getElementById('toolbar-view-perspective');
  const toolbarView3dBtn = document.getElementById('toolbar-view-3d');
  const perspectiveControlsEl = document.getElementById('perspective-controls');
  const graphHint2dEl = document.getElementById('graph-hint-2d');
  const graphHintPerspectiveEl = document.getElementById('graph-hint-perspective');
  const graphHint3dEl = document.getElementById('graph-hint-3d');
  const communityFilterHints = document.querySelectorAll(
    '#graph-hint-2d .community-filter-hint, #graph-hint-3d .community-filter-hint'
  );
  function setCommunityFilterHintsHidden(hide) {
    for (const hint of communityFilterHints) {
      if (hint.hidden !== hide) hint.hidden = hide;
    }
  }
  const graphTerrainLegendEl = document.getElementById('graph-terrain-legend');
  const graphNoticeEl = document.getElementById('graph-notice');
  let graphNoticeTimer = 0;

  function showGraphNotice(message) {
    if (!graphNoticeEl) return;
    graphNoticeEl.textContent = message;
    graphNoticeEl.classList.add('is-visible');
    clearTimeout(graphNoticeTimer);
    graphNoticeTimer = setTimeout(() => {
      graphNoticeEl.classList.remove('is-visible');
      graphNoticeTimer = setTimeout(() => { graphNoticeEl.textContent = ''; }, 400);
    }, 6000);
  }

  function is3DView() { return spatialViewMode === '3d'; }
  function isPerspectiveView() { return spatialViewMode === 'perspective'; }

  function updateGraphHint() {
    const in3d = is3DView();
    const inPersp = isPerspectiveView();
    if (graphHint2dEl) graphHint2dEl.hidden = in3d || inPersp;
    if (typeof graphHintPerspectiveEl !== 'undefined' && graphHintPerspectiveEl) {
      graphHintPerspectiveEl.hidden = !inPersp;
    }
    if (graphHint3dEl) graphHint3dEl.hidden = !in3d;
    if (typeof graphTerrainLegendEl !== 'undefined' && graphTerrainLegendEl) {
      graphTerrainLegendEl.hidden = !inPersp;
    }
    if (typeof syncDepthBannerChatOffset === 'function') syncDepthBannerChatOffset();
  }

  function syncViewBtnPair(btnA, btnB, active) {
    if (btnA) {
      btnA.classList.toggle('is-active', active);
      btnA.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    if (typeof btnB !== 'undefined' && btnB) {
      btnB.classList.toggle('is-active', active);
      btnB.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
  }

  function updateViewModeButtons() {
    const in3d = is3DView();
    const inPersp = isPerspectiveView();
    const in2d = !in3d && !inPersp;
    syncViewBtnPair(viewMode2dBtn, typeof toolbarView2dBtn !== 'undefined' ? toolbarView2dBtn : null, in2d);
    syncViewBtnPair(
      typeof viewModePerspectiveBtn !== 'undefined' ? viewModePerspectiveBtn : null,
      typeof toolbarViewPerspBtn !== 'undefined' ? toolbarViewPerspBtn : null,
      inPersp
    );
    syncViewBtnPair(viewMode3dBtn, typeof toolbarView3dBtn !== 'undefined' ? toolbarView3dBtn : null, in3d);
    if (typeof perspectiveControlsEl !== 'undefined' && perspectiveControlsEl) {
      perspectiveControlsEl.hidden = !inPersp;
    }
    if (typeof graphTerrainSvgEl !== 'undefined' && graphTerrainSvgEl) {
      graphTerrainSvgEl.toggleAttribute('hidden', !in2d);
    }
    if (typeof checkTerrainContoursEl !== 'undefined' && checkTerrainContoursEl) {
      checkTerrainContoursEl.disabled = !in2d;
      checkTerrainContoursEl.closest('label').classList.toggle('is-disabled', !in2d);
    }
  }

  function healthClusterKey(d) {
    return String(d.health_score != null ? Math.min(d.health_score, 3) : 0);
  }
  function colorModeClusterKey(d) {
    if (colorMode === 'community') return d.community || '';
    if (colorMode === 'opensource') return nodeOpensourceKey(d);
    // 与 nodeColor 的分支对齐：按健康度上色时磁吸也按健康度聚类，而不是回落到类型
    if (colorMode === 'health') return healthClusterKey(d);
    return d.type || '';
  }
  function colorModeClusterCategories() {
    if (colorMode === 'community') return Array.from(communityLabelMap.keys());
    if (colorMode === 'opensource') return ['open', 'closed'];
    if (colorMode === 'health') return ['0', '1', '2', '3'];
    return Array.from(new Set(nodes.map(n => n.type || '')));
  }

  function getMagneticConfig3D() {
    if (!isMagnetic3D) return null;
    const categories = colorModeClusterCategories();
    const centers = window.RNGraph3D?.buildMagneticCenters3D
      ? window.RNGraph3D.buildMagneticCenters3D(categories)
      : {};
    return {
      enabled: true,
      centers,
      getKey: d => colorModeClusterKey(d),
    };
  }

  function ensureGraph3DView() {
    if (graph3dView || !window.RNGraph3D?.create || !graphCanvas3d) return graph3dView;
    try {
      graph3dView = window.RNGraph3D.create({
      container: graphCanvas3d,
      nodes,
      edges,
      resolveSourceNode: (id) => nodeById2D.get(id),
      getNodeColor: nodeColor,
      getNodeDim: recencyDimOf,
      getNodeRadius: scaledRadius,
      getLinkColor: edgeBaseColor,
      getLinkWidth: () => linkWidthBase,
      isDark,
      isLowEnd: () => LOW_END_DEVICE,
      getVisibleNodeIds: () => visibleNodeIds,
      hasActiveFilter: hasActiveGraphFilter,
      edgeHighlightsWithNode,
      getChargeStrength: () => chargeStrength,
      getMagneticConfig: getMagneticConfig3D,
      areEdgesVisible: () => showEdges,
      areNodeLabelsVisible: () => showNodeLabels,
      getNodeLabelText: (d) => d._info.title || d.label,
      getNodeLabelFontSize: scaledFontSize,
      getNodeLabelColor: labelFill,
      getNodeLabelOpacity: computeNodeLabelOpacity,
      isNodeLabelHub: isCurrentTopicHub,
      getRouteBadge: routeBadgeOf,
      areCommunityLabelsVisible: () => communityLabelsVisible(),
      getCommunityLabelDescriptors: () => {
        const sizeRange = communityLabelSizeRange();
        return getSortedCommunities()
          .filter((community) => isFloatingCommunityLabelId(community.id))
          .map((community) => {
            const color = communityColorMap.get(community.id) || COMMUNITY_COLORS[9];
            const count = community.size || 0;
            return {
              id: community.id,
              label: shortCommunityLabel(community.id),
              ariaLabel: communityLabelMap.get(community.id) || community.id,
              active: community.id === focusedCommunityId,
              color,
              textColor: communityLabelTextColor(color),
              count,
              fontSize: communityLabelFontSize3D(count, sizeRange.min, sizeRange.max),
            };
          });
      },
      onCommunityClick: toggleCommunityFocus,
      onNodeClick: (d, ev) => {
        if (timelinePlaying) return;
        if (isTouchInteraction(ev)) {
          if (pinnedNode === d) {
            dismissMobilePinnedTooltip();
          } else {
            presentNodeDetail(d, ev);
          }
        } else {
          openSidebar(d);
        }
      },
      onNodeHover: (d, pointer) => {
        graph3dHoverNode = d || null;
        if (timelineAnimating || isTouchInteraction(pointer) || pinnedNode) return;
      if (sidebarFocusIds) {
        if (d && sidebarFocusIds.has(d.id)) showTooltip(pointer, d);
          else hideTooltip();
          return;
        }
        if (hasActiveGraphFilter() && d && !visibleNodeIds.has(d.id)) {
          hideTooltip();
          return;
        }
        if (d) showTooltip(pointer, d);
        else hideTooltip();
      },
      onPointerMove: (ev) => {
        if (!is3DView() || timelineAnimating || isTouchInteraction(ev) || pinnedNode) return;
        if (!graph3dHoverNode) return;
        if (sidebarFocusIds) {
          if (sidebarFocusIds.has(graph3dHoverNode.id)) {
            if (tooltipNode === graph3dHoverNode && !tooltip.classList.contains('tt-pinned')) moveTooltip(ev);
            else showTooltip(ev, graph3dHoverNode);
          }
          return;
        }
        if (hasActiveGraphFilter() && !visibleNodeIds.has(graph3dHoverNode.id)) return;
        if (tooltipNode === graph3dHoverNode && !tooltip.classList.contains('tt-pinned')) moveTooltip(ev);
        else showTooltip(ev, graph3dHoverNode);
      },
      onBackgroundClick: () => {
        graph3dHoverNode = null;
        if (pinnedNode) {
          dismissMobilePinnedTooltip();
          return;
        }
        hideTooltip();
        closeSidebar();
      },
      onContextLost: () => {
        // WebGL 上下文丢失且 3 s 内未恢复：回退 2D 并提示，而不是停在黑屏
        if (!is3DView()) return;
        setSpatialViewMode('2d');
        showGraphNotice('3D 渲染上下文已丢失（通常是设备内存不足），已恢复 2D 视图。');
      },
    });
      // 供验证脚本程序化 dolly / 读取 zoom scale（非业务 UI）
      window.__RN_GRAPH3D_VIEW__ = graph3dView;
    } catch (err) {
      console.error('3D graph init failed:', err);
      graph3dView = null;
    }
    return graph3dView;
  }

  function syncPerspectivePresentation(on, opts) {
    if (!perspectiveController) return true;
    return perspectiveController.setEnabled(on, opts);
  }

  /* ── 3D 库懒加载（编号 9）──
     vendor/3d-force-graph.min.js 约 1.31 MB，2D 浏览用不到：不再随页面静态引入，
     只在首次进入 3D（点按钮或已保存的 3D 偏好/?view=3d）时注入。加载失败清空
     Promise 以便重试，并仍走 setSpatialViewMode 既有的失败恢复路径（回到 2D、
     同步按钮与保存状态、给出提示）。 */
  let graph3dLibPromise = null;
  function ensureGraph3DLibrary() {
    if (window.RNGraph3D?.isAvailable?.()) return Promise.resolve(true);
    if (graph3dLibPromise) return graph3dLibPromise;
    graph3dLibPromise = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = 'vendor/3d-force-graph.min.js';
      script.onload = () => resolve(true);
      script.onerror = () => {
        graph3dLibPromise = null;
        if (script.parentNode) script.parentNode.removeChild(script);
        reject(new Error('3D library load failed'));
      };
      document.head.appendChild(script);
    });
    return graph3dLibPromise;
  }

  /** 进入 3D 的统一入口：先确保库就位，再走原同步切换；2D 不受影响。 */
  // 视图请求序号：3D 库异步加载期间用户又点了 2D，加载完成后的回调不得再切回 3D
  let spatialRequestSeq = 0;
  function requestSpatialViewMode(mode, opts) {
    const seq = ++spatialRequestSeq;
    if (mode !== '3d') {
      setSpatialViewMode(mode, opts);
      return Promise.resolve();
    }
    // 异步加载 3D 库期间 setSpatialViewMode 还没跑，时序仍会把 2D 节点藏掉。
    // 先拆除时序，等库就绪时切过去的是完整 2D 图，失败回 2D 也不会停在空图。
    if (timelineAnimating) teardownTimelineMode();
    if (window.RNGraph3D?.isAvailable?.()) {
      setSpatialViewMode('3d', opts);
      return Promise.resolve();
    }
    [viewMode3dBtn, typeof toolbarView3dBtn !== 'undefined' ? toolbarView3dBtn : null].forEach((btn) => {
      if (!btn) return;
      btn.disabled = true;
      btn.setAttribute('aria-busy', 'true');
    });
    return ensureGraph3DLibrary()
      .catch((err) => { console.warn('3D library unavailable; falling back to 2D:', err); })
      .then(() => {
        [viewMode3dBtn, typeof toolbarView3dBtn !== 'undefined' ? toolbarView3dBtn : null].forEach((btn) => {
          if (!btn) return;
          btn.disabled = false;
          btn.removeAttribute('aria-busy');
        });
        if (seq !== spatialRequestSeq) return;   // 期间用户已改主意（点了 2D）
        // 库缺失时这里会命中既有失败路径：恢复 2D + 提示，不另写一套降级。
        setSpatialViewMode('3d', opts);
      });
  }

  function setSpatialViewMode(mode, opts) {
    opts = opts || {};
    if (mode !== '2d' && mode !== 'perspective' && mode !== '3d') return;
    if (!opts.force && mode === spatialViewMode) return;

    const prevMode = spatialViewMode;
    // 切换进出 WebGL 视图前干净退出时序动画
    if (timelineAnimating && (mode !== '2d' || prevMode !== '2d')) teardownTimelineMode();

    // 先切换状态：resumeSimulation2D / 力模拟 tick / fitToScreen 都依赖 is3DView()，
    // 必须在调用它们之前就反映目标视图，否则回到 2D 时力模拟会被旧状态挡住、无法重启。
    spatialViewMode = mode;
    let initializationFailed = false;

    if (mode === '3d') {
      try {
        if (!window.RNGraph3D?.isAvailable?.()) throw new Error('3D library unavailable');
        if (typeof syncPerspectivePresentation === 'function') syncPerspectivePresentation(false);
        pauseSimulation2D();
        if (typeof perspectiveStageEl !== 'undefined' && perspectiveStageEl) perspectiveStageEl.hidden = true;
        svg.style('display', 'none');
        if (edgeCanvas) edgeCanvas.style.display = 'none';
        graphCanvas3d.hidden = false;
        ensureGraph3DView();
        if (!graph3dView) throw new Error('3D view unavailable');
        graph3dView.show();
        graph3dView.syncFilters();
        graph3dView.syncRouteBadges();
        if (typeof updateCommunityLabels === 'function') updateCommunityLabels();
        // 3D 侧自持 sidebarNodeId：进入时按当前侧栏 / 固定卡片状态重放或清除，
        // 否则「3D 选中 → 2D 关侧栏 → 回 3D」会停在全图淡化且 hover 失效的陈旧高亮
        const focusNodeForView = sidebarNode || pinnedNode;
        if (focusNodeForView) applyNodeNeighborHighlight(focusNodeForView);
        else graph3dView.clearSidebarHighlight();
      } catch (err) {
        console.warn('3D view unavailable; restoring 2D:', err);
        initializationFailed = true;
        mode = '2d';
        spatialViewMode = '2d';
      }
      // 不在切换时自动适配：仅首次力布局结束后由 graph-3d 自动适配一次，
      // 之后只有用户点「适配屏幕」按钮才适配。
    }
    const needsFull2DRestore = prevMode === '3d' || initializationFailed || !!opts.force;
    if (mode === '2d' || mode === 'perspective') {
      if (needsFull2DRestore) {
        // 初始化可能只完成了一部分，清理失败也不能阻止恢复 2D。
        try { if (graph3dView) graph3dView.hide(); }
        catch (err) { console.warn('3D view cleanup failed:', err); }
        graphCanvas3d.hidden = true;
        graph3dHoverNode = null;
        // 触屏：回 2D 时连固定卡片与邻居高亮一起撤掉；此前只 hideTooltip，pinnedNode 残留，
        // 下一次点同一节点会被当成「再次点击 → 关闭」
        if (pinnedNode) dismissMobilePinnedTooltip();
        else hideTooltip();
        svg.style('display', 'block');
        if (edgeCanvas) edgeCanvas.style.display = 'block';
        syncGraphDomFromSimulation(true);
        resumeSimulation2D();
        fitToScreen();
        sync2DNodeLabels();
      } else {
        svg.style('display', 'block');
        if (edgeCanvas) edgeCanvas.style.display = 'block';
      }
      if (typeof syncPerspectivePresentation === 'function') {
        const ok = syncPerspectivePresentation(mode === 'perspective');
        if (mode === 'perspective' && ok === false) {
          mode = '2d';
          spatialViewMode = '2d';
        }
      }
      if (typeof perspectiveStageEl !== 'undefined' && perspectiveStageEl) {
        perspectiveStageEl.hidden = mode !== 'perspective';
      }
      if (mode === 'perspective') {
        if (typeof pauseSimulation2D === 'function') pauseSimulation2D();
      } else if (prevMode === 'perspective' && !needsFull2DRestore) {
        syncGraphDomFromSimulation(true);
        if (typeof resumeSimulation2D === 'function') resumeSimulation2D();
        if (typeof labelsSettled2D !== 'undefined' && !labelsSettled2D && typeof fitToScreen === 'function') {
          fitToScreen({ duration: 0 });
        }
        sync2DNodeLabels();
      }
    }

    try { localStorage.setItem(SPATIAL_VIEW_KEY, mode); } catch (_e) { /* ignore */ }
    updateViewModeButtons();
    updateGraphHint();
    syncTimeline3DState();
    syncMagneticCheckbox();
    if (mode === '3d' || needsFull2DRestore) updateForces();
    if (typeof syncGraphUrlParams === 'function') syncGraphUrlParams();
    if (initializationFailed) {
      showGraphNotice('当前无法打开 3D 视图，已恢复 2D。你可以继续浏览，或在支持 WebGL 的浏览器中重试。');
    }
  }

  function syncTimeline3DState() {
    if (timelineAnimateBtn) {
      timelineAnimateBtn.disabled = false;
      timelineAnimateBtn.title = is3DView()
        ? '按页面首次加入日从最老到最新，在 3D 立体视图中逐帧激活节点与连线'
        : (isPerspectiveView()
          ? '按页面首次加入日从最老到最新，在 3D 地形视图中逐帧生长山峰与节点'
          : '按页面首次加入日从最老到最新逐帧显现节点与连线（类似 Obsidian 图谱 Animate）');
    }
  }

  updateGraphHint();
  updateViewModeButtons();

  /* ── 主题辅助（响应 data-theme 切换）── */
  function isDark() {
    return document.documentElement.getAttribute('data-theme') !== 'light';
  }
  function edgeBaseColor() {
    return isDark() ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.1)';
  }
  function labelFill() {
    return isDark() ? 'rgba(255,255,255,0.55)' : 'rgba(0,0,0,0.5)';
  }

  function nodeLabelVisible(d) {
    return nodeMatchesDegreeTop(d) && nodeMatchesRecencyTop(d) && nodeMatchesCurrentFilter(d)
      && nodeMatchesSearch(d) && nodeMatchesDepth(d) && nodeMatchesInstitutionFilter(d);
  }

  function computeNodeLabelOpacity(d, zoomK, labelsReady, cameraMoved) {
    if (!showNodeLabels) return 0;
    if (!labelsReady || timelineAnimating) return 0;
    if (!nodeLabelVisible(d)) return 0;
    const hub = isCurrentTopicHub(d);
    if (searchQuery || hub) return 0.92;
    if (!cameraMoved) return 0.85;
    const k = zoomK != null ? zoomK : 1;
    return k > 0.6 ? Math.min(1, (k - 0.6) * 2.5) : 0;
  }

  /* 标签隐藏用 display:none 而非 opacity:0：6k 个 <text> 即便全透明，祖先 <g> 的 scale 一变
     （滚轮 / 捏合 / fit 过渡的每一帧）浏览器都要重排全部文本度量，实测每步 230–540 ms；
     display:none 的文本不参与布局。全隐藏态只写一次，避免每个 zoom 事件 6k 次样式写入。 */
  let labelsAllHidden = false;
  let lastLabelSyncK = null;
  function sync2DNodeLabels() {
    if (!showNodeLabels || timelineAnimating || !labelsSettled2D) {
      if (!labelsAllHidden && created2DLabels.length) {
        for (let i = 0; i < created2DLabels.length; i++) {
          const el = created2DLabels[i];
          if (el.style.display !== 'none') el.style.display = 'none';
          if (el.__lastOp !== '0') {
            el.style.opacity = '0';
            el.__lastOp = '0';
          }
        }
      }
      labelsAllHidden = true;
      lastLabelSyncK = null;
      return;
    }
    if (typeof nodes === 'undefined' || typeof ensure2DNodeLabel !== 'function') return;
    labelsAllHidden = false;
    const k = d3.zoomTransform(svg.node()).k;
    lastLabelSyncK = k;
    const fill = labelFill();
    for (let i = 0; i < nodes.length; i++) {
      const d = nodes[i];
      const parts = d.__el && d.__el.__nodeParts;
      if (!parts) continue;
      const op = computeNodeLabelOpacity(d, k, true, userZoomed2D) * recencyDimOf(d) * sidebarDimFactorOf(d);
      if (op > 0.02) {
        const el = ensure2DNodeLabel(d, fill);
        if (!el) continue;
        if (el.style.display === 'none') el.style.display = '';
        const opStr = String(op);
        if (el.__lastOp !== opStr) {
          el.style.opacity = opStr;
          el.__lastOp = opStr;
        }
      } else if (parts.label && parts.label.style.display !== 'none') {
        const el = parts.label;
        el.style.display = 'none';
        el.style.opacity = '0';
        el.__lastOp = '0';
      }
    }
  }

  function setShowNodeLabels(on) {
    showNodeLabels = !!on;
    syncNodeLabelsCheckbox();
    sync2DNodeLabels();
    if (graph3dView && typeof graph3dView.syncLabels === 'function') {
      graph3dView.syncLabels();
    }
    if (perspectiveController && isPerspectiveView()) {
      perspectiveController.syncData(false);
    }
  }

  const HEALTH_COLORS = ['#f87171', '#fb923c', '#facc15', '#4ade80'];
  function metaBadgeColor(d) {
    if (colorMode === 'community') {
      return d.community
        ? (communityColorMap.get(d.community) || COMMUNITY_COLORS[9])
        : (TYPE_COLOR[d.type] || TYPE_COLOR['']);
    }
    if (colorMode === 'opensource') {
      return nodeOpensourceColor(d);
    }
    if (colorMode === 'health') {
      const score = d.health_score != null ? Math.min(d.health_score, 3) : 0;
      return HEALTH_COLORS[score];
    }
    return TYPE_COLOR[d.type] || TYPE_COLOR[''];
  }
  function buildNodeMetaBadges(d) {
    if (!window.RNGraphTooltip?.buildMetaBadgesHtml) return '';
    return window.RNGraphTooltip.buildMetaBadgesHtml({
      type: d.type || '',
      typeColors: TYPE_COLOR,
      badgeColor: metaBadgeColor(d),
    });
  }
  function nodeColor(d)  {
    if (colorMode === 'community') {
      return communityColorMap.get(d.community) || COMMUNITY_COLORS[9];
    }
    if (colorMode === 'opensource') {
      return nodeOpensourceColor(d);
    }
    if (colorMode === 'health') {
      return HEALTH_COLORS[d.health_score != null ? Math.min(d.health_score, 3) : 0];
    }
    return TYPE_COLOR[d.type] || TYPE_COLOR[''];
  }
  // 节点半径标尺与首页预览、详情页知识地图共用（graph-node-size.js）：
  // 度数 1 → 最小半径，全图最大度数 → 最大半径
  let graphMaxDegree = 1;
  function baseRadius(d) { return window.RNGraphNodeSize.radiusForDegree(d._degree || 0, graphMaxDegree); }
  function scaledRadius(d) { return baseRadius(d) * nodeScale; }
  // 最终字号 = max(6, baseRadius × nodeScale × 0.4 × (fontSliderVal/10))
  // 当前常量 nodeScale=1、fontSliderVal=15 ⇒ 字号 = max(6, baseRadius×0.6)；
  // baseRadius∈[4,30] 对应约 [6,18]px（6px 为下限，防止低度数节点标签过小）
  function scaledFontSize(d) { return Math.max(6, baseRadius(d) * nodeScale * 0.4 * (fontSliderVal / 10)); }
  function toDetailId(path) {
    const item = indexItemByKey.get(path);
    return item?.id || path.replace(/\//g, '-').replace('.md', '');
  }
  function pageUrlForNode(d) {
    const detailId = d.detail_id || toDetailId(d.id);
    if (d.type === 'roadmap_page' || (d.id && String(d.id).startsWith('roadmap/'))) {
      return 'roadmap.html?id=' + encodeURIComponent(detailId);
    }
    return 'detail.html?id=' + encodeURIComponent(detailId);
  }
  function pageUrlForPath(path, nodeHint) {
    const n = nodeHint || nodeById2D.get(path);
    if (n) return pageUrlForNode(n);
    const detailId = toDetailId(path);
    if (String(path).startsWith('roadmap/')) {
      return 'roadmap.html?id=' + encodeURIComponent(detailId);
    }
    return 'detail.html?id=' + encodeURIComponent(detailId);
  }
  function pageLinkLabelForNode(d) {
    return (d.type === 'roadmap_page' || (d.id && String(d.id).startsWith('roadmap/')))
      ? '打开路线页 →' : '打开详情页 →';
  }
  function findFocusNode(focusId) {
    if (!focusId) return null;
    const decoded = decodeURIComponent(focusId);
    return nodeById2D.get(focusId) || nodeById2D.get(decoded)
      || nodes.find(n => n.detail_id === focusId || n.detail_id === decoded) || null;
  }
  // 类型 / 开源 / 健康度各项的节点数（对齐「按社区」的计数）；归类判据同 nodeMatchesCurrentFilter
  function countNodesByColorMode() {
    const keyOf = colorMode === 'opensource' ? nodeOpensourceKey
      : colorMode === 'health' ? (d) => String(d.health_score != null ? d.health_score : 0)
      : (d) => d.type;
    const counts = new Map();
    for (const n of nodes) {
      const key = keyOf(n);
      counts.set(key, (counts.get(key) || 0) + 1);
    }
    return counts;
  }
  function legendCountHtml(size) {
    return `<span class="legend-count">${escapeHtml(String(size || 0))}</span>`;
  }
  function renderLegend() {
    const rows = [];
    const counts = colorMode === 'community' ? null : countNodesByColorMode();
    if (colorMode === 'community') {
      rows.push('<div class="legend-title">按社区着色</div>');
      for (const community of getSortedCommunities()) {
        const communityId = community.id;
        const label = communityLabelMap.get(communityId) || community.label || communityId;
        const color = communityColorMap.get(communityId) || COMMUNITY_COLORS[9];
        const isActive = (focusedCommunityId === communityId);
        const countHtml = community.size != null
          ? `<span class="legend-count">${escapeHtml(String(community.size))}</span>`
          : '';
        rows.push(`<div class="legend-row ${isActive ? 'active' : ''}" data-community-id="${escapeHtml(String(communityId))}">
          <div class="legend-dot" style="background:${escapeHtml(String(color))}"></div><span class="legend-label-text">${escapeHtml(String(label))}</span>${countHtml}
        </div>`);
      }
    } else if (colorMode === 'opensource') {
      rows.push('<div class="legend-title">按开源着色</div>');
      const openRows = [
        { key: 'open', color: OPENSOURCE_COLOR_OPEN, label: '已开源 — 关联 sources/repos 或 code: 仓库' },
        { key: 'closed', color: OPENSOURCE_COLOR_CLOSED, label: '未开源 — 无源码归档 / 仓库地址' },
      ];
      for (const row of openRows) {
        const isActive = (focusedOpensource === row.key);
        rows.push(`<div class="legend-row ${isActive ? 'active' : ''}" data-opensource="${escapeHtml(String(row.key))}">
          <div class="legend-dot" style="background:${escapeHtml(String(row.color))}"></div><span class="legend-label-text">${escapeHtml(String(row.label))}</span>${legendCountHtml(counts.get(row.key))}
        </div>`);
      }
    } else if (colorMode === 'health') {
      rows.push('<div class="legend-title">按健康度着色</div>');
      for (const h of HEALTH_FILTER_OPTIONS) {
        const isActive = (focusedHealth === h.value);
        rows.push(`<div class="legend-row ${isActive ? 'active' : ''}" data-health="${escapeHtml(String(h.value))}">
          <div class="legend-dot" style="background:${escapeHtml(String(h.color))}"></div><span class="legend-label-text">${escapeHtml(String(h.label))}</span>${legendCountHtml(counts.get(h.value))}
        </div>`);
      }
    } else {
      rows.push('<div class="legend-title">按类型着色</div>');
      const typeRows = TYPE_LEGEND_ORDER.map((type) => ({
        type,
        color: TYPE_COLOR[type] || TYPE_COLOR[''],
        label: formatTypeLegendLabel(type),
      }));
      for (const t of typeRows) {
        const isActive = (focusedType === t.type);
        rows.push(`<div class="legend-row ${isActive ? 'active' : ''}" data-type="${escapeHtml(String(t.type))}">
          <div class="legend-dot" style="background:${escapeHtml(String(t.color))}"></div><span class="legend-label-text">${escapeHtml(String(t.label))}</span>${legendCountHtml(counts.get(t.type))}
        </div>`);
      }
    }
    graphLegend.innerHTML = rows.join('');
    if (graphLegendFab) {
      const fabLabels = {
        community: '按社区着色',
        opensource: '按开源着色',
        health: '按健康度着色',
        type: '按类型着色',
      };
      const label = fabLabels[colorMode] || '图例';
      graphLegendFab.title = label;
      graphLegendFab.setAttribute('aria-label', '打开' + label + '图例');
    }
  }

  /* ── 加载页进度控制 ──
     下载数据(5→78%) → 解析(→80%) → 构图渲染(→100%)；力布局在加载页关闭后于画布上继续展开。 */
  const loadingEl    = document.getElementById('graph-loading');
  const loadingFill  = document.getElementById('graph-loading-fill');
  const loadingPct   = document.getElementById('graph-loading-pct');
  const loadingTitle = document.getElementById('graph-loading-title');
  let loadingValue = 0;
  let loadingDone  = false;
  const LOADING_HOLD_MS = 140;   // 淡出前让 100% 的满条真正被绘制出来的停留时长

  function setLoadingProgress(pct) {
    if (loadingDone) return;
    pct = Math.max(loadingValue, Math.min(99, pct));  // 单调递增、封顶 99，完成时才到 100
    loadingValue = pct;
    if (loadingFill) loadingFill.style.width = pct.toFixed(0) + '%';
    if (loadingPct)  loadingPct.textContent = Math.round(pct) + '%';
  }

  function finishLoading() {
    if (loadingDone) return;
    loadingDone = true;
    loadingValue = 100;
    if (loadingFill) loadingFill.style.width = '100%';
    if (loadingPct)  loadingPct.textContent = '100%';
    if (!loadingEl) return;
    /* 先让走满的进度条绘制出来再淡出：构图阶段主线程被占满，80/88/96 这几档都没机会绘制，
       finishLoading 时进度条还停在下载结束的 78% 左右。若在同一帧就开始淡出，
       用户看到的就是「100% 的数字 + 走了四分之三的进度条」一闪而过。 */
    setTimeout(() => {
      loadingEl.classList.add('is-hidden');
      setTimeout(() => { loadingEl.hidden = true; }, 500);
    }, LOADING_HOLD_MS);
    if (window.__rnRegisterSW) runWhenIdle(window.__rnRegisterSW, 2000);
  }

  /** 空闲时执行：requestIdleCallback 的第二个参数是 options 对象，不能直接当 setTimeout 用 */
  function runWhenIdle(fn, timeoutMs) {
    if (typeof window.requestIdleCallback === 'function') window.requestIdleCallback(fn, { timeout: timeoutMs });
    else window.setTimeout(fn, Math.min(1000, timeoutMs));
  }

  function failLoading(msg) {
    if (loadingDone) return;
    loadingDone = true;  // 停止后续进度推进
    if (loadingEl) loadingEl.classList.add('is-error');
    if (loadingTitle) loadingTitle.textContent = msg || '加载失败，请刷新页面重试';
    if (loadingPct) loadingPct.textContent = '';
  }

  /* 流式读取以反映真实下载进度；无法读取流或缺少 Content-Length 时退化为一次性解析。 */
  async function fetchJsonWithProgress(url, onProgress, rawBytesPromise) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    // 流里数到的是解压后的字节数；响应被 gzip 时 Content-Length 是压缩后的，不能当分母
    //（线上 1.07 MB gz / 4.14 MB 原始：下到 26% 进度条就封顶 78% 停住），改用导出期记下的原始字节数
    let total = Number(resp.headers.get('Content-Length')) || 0;
    if (resp.headers.get('Content-Encoding')) total = Number(await rawBytesPromise) || 0;
    if (!resp.body || !total || typeof TransformStream === 'undefined') return resp.json();
    // 只在流上计数，解码与解析交给原生 Response.json()：此前手工拼 Uint8Array + TextDecoder
    // 再 JSON.parse，4 MB 的载荷多拷贝三遍
    let received = 0;
    const counted = resp.body.pipeThrough(new TransformStream({
      transform(chunk, controller) {
        received += chunk.length;
        if (onProgress) onProgress(Math.min(1, received / total));
        controller.enqueue(chunk);
      },
    }));
    return new Response(counted, { headers: resp.headers }).json();
  }

  setLoadingProgress(5);

  /* ── 加载数据 ──
     仅首屏阻塞 link-graph.json（含 summary）。
     侧栏元数据（tags 等）懒加载，用无正文的 site-catalog-v1.json 而不是含 content_markdown 的
     index-v1.json：正文由详情页按页取，侧栏用不到（编号 3）。
     related / source_links / paper_notebook_links 也不在目录里（目录瘦身），
     选中节点时按需取该页的正文 JSON（loadSidebarItemLinks）。 */
  let graphData;
  let indexItems = [];
  try {
    // graph-stats.json 很小且与 link-graph 同批生成，并行取其 link_graph_bytes 作进度条分母；拿不到就不显示下载进度
    const linkGraphBytes = fetch('exports/graph-stats.json')
      .then(r => (r.ok ? r.json() : null))
      .then(stats => (stats && stats.link_graph_bytes) || 0)
      .catch(() => 0);
    graphData = await fetchJsonWithProgress('exports/link-graph.json', frac => {
      setLoadingProgress(5 + frac * 73);   // 下载阶段（首屏主要耗时）：5% → 78%
    }, linkGraphBytes);
    // 边是节点下标对，还原成 {source, target}（main.js 的共享还原逻辑）
    if (window.RNExportFormats) graphData = window.RNExportFormats.expandLinkGraph(graphData);
    window.RNGraphTooltip?.setGraphData(graphData);
  } catch (e) {
    const countEl = document.getElementById('graph-node-count');
    if (countEl) {
      countEl.textContent = '数据加载失败';
      countEl.title = e.message || '';
    }
    failLoading('数据加载失败，请刷新页面重试');
    return;
  }
  setLoadingProgress(80);   // 数据解析完成，进入构图渲染
  /* 侧栏目录（site-catalog-v1.json，3.9 MB 原始 / 1.2 MB gz）只服务侧栏的 tags / related，
     此前在建图期并行下载并在主线程解析，与 link-graph 抢带宽、与 warmup 抢主线程。
     改为首次打开侧栏时按需取（单例 Promise）；非低端设备在首次落稳后空闲预取。 */
  let catalogPromise = null;
  function ensureCatalog() {
    if (catalogPromise) return catalogPromise;
    catalogPromise = fetch('exports/site-catalog-v1.json')
      .then(r => r.json())
      .then(d => {
        // 目录条目不带 id，由键还原
        indexItems = Object.entries((d.pages && d.pages.detail_pages) || {})
          .map(([id, it]) => Object.assign({ id }, it));
        indexItemByKey = new Map();
        for (const it of indexItems) {
          if (it.path) indexItemByKey.set(it.path, it);
          indexItemByKey.set(it.id, it);
        }
        return true;
      })
      .catch(() => { catalogPromise = null; return false; });   // 侧栏 tags / related 退化为空，下次再试
    return catalogPromise;
  }

  initCommunityMapsFromGraph();
  initInstitutionMapsFromGraph();
  renderInstitutionFilterSection();
  renderLegend();

  /* ── 计算节点度数 ── */
  const degreeMap = window.RNGraphNodeSize.computeDegreeMap(graphData.edges);
  graphMaxDegree = window.RNGraphNodeSize.maxDegreeOf(degreeMap);

  /* ── 准备节点/边数据：title / summary / recency 都直接来自 link-graph.json ── */
  const nodes = graphData.nodes.map(n => ({
    ...n,
    recency: n.recency || '1970-01-01',
    _degree: degreeMap[n.id] || 0,
    _info: { title: n.label || n.id, summary: n.summary || '' },
  }));
  // graphData 是本页独享的一份（expandLinkGraph 已返回新对象），无需再逐条拷贝 53k 条边
  const edges = graphData.edges;
  /* 摘要不随拓扑下发（link-graph-summaries.json，按 nodes 顺序的字符串数组）：它占 link-graph gzip
     的 53%，首屏构图用不到。浮窗 / 侧栏首次需要时再取（非低端空闲预取），取回后补渲染正在显示的
     浮窗 / 侧栏。3D 节点副本与 2D 共享同一个 _info 对象，补上的摘要两边都可见。 */
  let summariesPromise = null;
  function ensureSummaries() {
    if (summariesPromise) return summariesPromise;
    summariesPromise = fetch('exports/link-graph-summaries.json')
      .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(list => {
        if (!Array.isArray(list) || list.length !== nodes.length) return false;
        for (let i = 0; i < nodes.length; i++) nodes[i]._info.summary = list[i] || '';
        if (tooltipNode) refreshTooltipContent();
        if (sidebarNode) renderSidebarSummary(sidebarNode);
        return true;
      })
      .catch(() => { summariesPromise = null; return false; });   // 浮窗 / 侧栏暂无摘要，下次再试
    return summariesPromise;
  }
  // id → 节点 / 目录条目的索引：侧栏、?focus、3D 回查此前都是 nodes.find / indexItems.find 线性扫描，
  // 枢纽节点开侧栏时排序比较函数里每次两趟 O(N) 扫描
  const nodeById2D = new Map(nodes.map(n => [n.id, n]));
  const zhCollator = new Intl.Collator('zh-CN');
  let indexItemByKey = new Map();
  // 邻接表：边在页面生命周期内不变，建一次；hover / 侧栏邻居此前每次都全量扫 5 万多条边
  const adjacency2D = new Map();
  const incidentEdges2D = new Map();
  for (const e of edges) {
    const a = typeof e.source === 'object' ? e.source.id : e.source;
    const b = typeof e.target === 'object' ? e.target.id : e.target;
    if (!adjacency2D.has(a)) adjacency2D.set(a, new Set());
    if (!adjacency2D.has(b)) adjacency2D.set(b, new Set());
    adjacency2D.get(a).add(b);
    adjacency2D.get(b).add(a);
    let la = incidentEdges2D.get(a);
    if (!la) { la = []; incidentEdges2D.set(a, la); }
    la.push(e);
    if (b !== a) {
      let lb = incidentEdges2D.get(b);
      if (!lb) { lb = []; incidentEdges2D.set(b, lb); }
      lb.push(e);
    }
  }

  /* ── 更新明度渐变：节点时间口径对齐「更新记录」页（git 最近触达日 activity），
     把归一化时间 t∈[0,1]（0=最旧，1=最新）经指数曲线
       f(t)=(e^{k t}-1)/(e^k-1)
     映射到 [RECENCY_DIM_MIN, 1]，使越新的节点越明亮、近期对比更陡；
     无更新日期（无 activity）的节点按最暗 RECENCY_DIM_MIN 处理 ── */
  let latestGraphAddedTs = 0;
  (function assignRecencyDim() {
    let minTs = Infinity;
    let maxTs = -Infinity;
    nodes.forEach(n => {
      const activityTs = n.activity ? Date.parse(n.activity) : NaN;
      n._activityTs = Number.isFinite(activityTs) && activityTs > 0 ? activityTs : null;
      n._activityDate = (n.activity && /^\d{4}-\d{2}-\d{2}/.test(n.activity))
        ? n.activity.slice(0, 10) : null;
      const addedTs = n.added ? Date.parse(n.added) : NaN;
      n._addedTs = Number.isFinite(addedTs) && addedTs > 0 ? addedTs : null;
      n._addedDate = (n.added && /^\d{4}-\d{2}-\d{2}/.test(n.added))
        ? n.added.slice(0, 10) : null;
      if (n._addedTs && n._addedTs > latestGraphAddedTs) latestGraphAddedTs = n._addedTs;
      n._recencyTs = n._activityTs;
      n._recencyDate = n._activityDate;
      if (n._recencyTs !== null) {
        if (n._recencyTs < minTs) minTs = n._recencyTs;
        if (n._recencyTs > maxTs) maxTs = n._recencyTs;
      }
    });
    const span = maxTs - minTs;
    const expDen = Math.expm1(RECENCY_DIM_EXP_K);
    nodes.forEach(n => {
      if (n._recencyTs === null) {
        n._recencyDim = RECENCY_DIM_MIN;
        return;
      }
      if (!(span > 0)) {
        n._recencyDim = 1;
        return;
      }
      const tNorm = (n._recencyTs - minTs) / span;
      const curve = Math.expm1(RECENCY_DIM_EXP_K * tNorm) / expDen;
      n._recencyDim = RECENCY_DIM_MIN + (1 - RECENCY_DIM_MIN) * curve;
    });
  })();

  /* ── 低端设备判定（统一口径）──
     触屏（hover:none + pointer:coarse）、≤4 逻辑核、≤4 GB 内存任一命中即按低端处理。
     此前只看 hardwareConcurrency：iOS 不暴露或报 6 核、安卓中端报 8 核，手机全被当成高端。 */
  const COARSE_POINTER = window.matchMedia('(hover: none) and (pointer: coarse)').matches;
  const LOW_END_DEVICE = COARSE_POINTER
    || (navigator.hardwareConcurrency || 8) <= 4
    || (navigator.deviceMemory || 8) <= 4;

  /* 当前可见节点 ID 集合（供 hover 检查筛选状态用；首屏按触屏默认 Top N 建子图时已要用到） */
  const visibleNodeIds = new Set();

  /* ── 连接数 Top N 筛选（滑动条）── */
  const totalNodeCount = nodes.length;
  const degreeTopMin = Math.min(10, totalNodeCount);
  // 触屏设备默认只跑连接数 Top N 子图：全图 6k 节点在手机上 1 tick ≈ 760 ms（4× 节流实测），
  // 子图成本按比例缩减；筛选面板可改回「全部」
  const MOBILE_DEFAULT_TOP_N = 500;
  let topDegreeLimit = COARSE_POINTER ? Math.min(MOBILE_DEFAULT_TOP_N, totalNodeCount) : totalNodeCount;
  let topDegreeIds = computeTopDegreeIds(topDegreeLimit);

  function computeTopDegreeIds(limit) {
    if (limit >= totalNodeCount) return null;
    return new Set(
      nodes.toSorted((a, b) => (b._degree || 0) - (a._degree || 0))
        .slice(0, limit)
        .map(n => n.id)
    );
  }

  function nodeMatchesDegreeTop(d) {
    return !topDegreeIds || topDegreeIds.has(d.id);
  }

  function updateDegreeTopLabel() {
    const text = topDegreeLimit >= totalNodeCount ? '全部' : String(topDegreeLimit);
    const valEl = document.getElementById('val-degree-top');
    if (valEl) valEl.textContent = text;
    const summaryEl = document.getElementById('filter-degree-current');
    if (summaryEl) summaryEl.textContent = text;
  }

  function initDegreeTopSlider() {
    const slider = document.getElementById('sl-degree-top');
    if (!slider) return;
    slider.min = String(degreeTopMin);
    slider.max = String(totalNodeCount);
    slider.value = String(topDegreeLimit);
    updateDegreeTopLabel();
  }

  function setTopDegreeLimit(limit) {
    topDegreeLimit = Math.max(degreeTopMin, Math.min(totalNodeCount, Number(limit)));
    topDegreeIds = computeTopDegreeIds(topDegreeLimit);
    const slider = document.getElementById('sl-degree-top');
    if (slider) slider.value = String(topDegreeLimit);
    updateDegreeTopLabel();
    applyFilters();
    updateFilterCount();
  }

  /* 滑块按帧合并：拖动时 input 每帧可触发多次，而 applyFilters() 在全图规模下
     单次就要上百毫秒（G0 实测 p50 132ms），逐事件执行会把主线程连成一片长任务。
     这里只保留最后一次值，在下一帧执行一次。 */
  function coalesceByFrame(fn) {
    let raf = 0;
    let pending = null;
    return value => {
      pending = value;
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = 0;
        const v = pending;
        pending = null;
        fn(v);
      });
    };
  }

  initDegreeTopSlider();
  const slDegreeTop = document.getElementById('sl-degree-top');
  if (slDegreeTop) {
    const applyDegreeTopCoalesced = coalesceByFrame(setTopDegreeLimit);
    slDegreeTop.addEventListener('input', ev => {
      if (areFiltersLocked()) return;
      applyDegreeTopCoalesced(ev.target.value);
    });
    slDegreeTop.addEventListener('change', () => {
      if (topDegreeIds) {
        if (visibleNodeIds.size > 0) fitToVisibleNodes();
        else fitToScreen();
      }
    });
  }

  /* ── 更新时间 Top N 筛选（滑动条）：左=最新子集，右=全部；
     按节点 / 按日期 二选一；默认仅计新增（added / 首次加入日），
     「显示维护更新」打开后改用最近触达日（activity，含维护）。
     与连接数 Top N 同时生效时取交集 ── */
  const recencyTopMinNode = Math.min(10, totalNodeCount);
  const RECENCY_HINT_NODE_ADDED = '默认仅计新增（首次加入日）；滑到最左偏最新，滑到最右为全部节点。可与连接数 Top N 同时生效（取交集）。';
  const RECENCY_HINT_NODE_ALL = '含维护（最近触达日）；滑到最左偏最新，滑到最右为全部节点。可与连接数 Top N 同时生效（取交集）。';
  const RECENCY_HINT_DATE_ADDED = '按新增日整日保留：滑块 N 表示最新 N 个首次加入日，同一天新增的节点一并留下。可与连接数 Top N 同时生效（取交集）。';
  const RECENCY_HINT_DATE_ALL = '按最近触达日整日保留（含维护）：滑块 N 表示最新 N 个日期，同一天触达的节点一并留下。可与连接数 Top N 同时生效（取交集）。';
  let recencyIncludeMaintained = false;
  let recencyTopMode = 'node';
  let recencyDateKeys = [];
  let recencyDateCount = 0;
  let recencyTopMinDate = 0;
  let topRecencyNodeLimit = totalNodeCount;
  let topRecencyDateLimit = 0;
  let recencyDateTouched = false;
  let topRecencyIds = null;

  function recencyDateOf(n) {
    return recencyIncludeMaintained ? n._activityDate : n._addedDate;
  }

  function recencyTsOf(n) {
    const t = recencyIncludeMaintained ? n._activityTs : n._addedTs;
    return t != null ? t : -Infinity;
  }

  function rebuildRecencyDateIndex() {
    recencyDateKeys = Array.from(new Set(
      nodes.map(recencyDateOf).filter(Boolean)
    )).sort((a, b) => (a < b ? 1 : a > b ? -1 : 0));
    recencyDateCount = recencyDateKeys.length;
    recencyTopMinDate = recencyDateCount > 0 ? 1 : 0;
  }

  rebuildRecencyDateIndex();
  topRecencyDateLimit = recencyDateCount;

  function recencySliderBounds() {
    if (recencyTopMode === 'date') {
      return { min: recencyTopMinDate, max: Math.max(recencyTopMinDate, recencyDateCount) };
    }
    return { min: recencyTopMinNode, max: totalNodeCount };
  }

  function currentRecencyLimit() {
    return recencyTopMode === 'date' ? topRecencyDateLimit : topRecencyNodeLimit;
  }

  function recencyLimitIsAll() {
    const b = recencySliderBounds();
    return currentRecencyLimit() >= b.max;
  }

  function recencyHintText() {
    if (recencyTopMode === 'date') {
      return recencyIncludeMaintained ? RECENCY_HINT_DATE_ALL : RECENCY_HINT_DATE_ADDED;
    }
    return recencyIncludeMaintained ? RECENCY_HINT_NODE_ALL : RECENCY_HINT_NODE_ADDED;
  }

  function computeTopRecencyIds() {
    const limit = currentRecencyLimit();
    if (recencyTopMode === 'date') {
      if (recencyDateCount <= 0 || limit >= recencyDateCount) return null;
      const keepDates = new Set(recencyDateKeys.slice(0, limit));
      return new Set(nodes.filter(n => keepDates.has(recencyDateOf(n))).map(n => n.id));
    }
    if (limit >= totalNodeCount) return null;
    return new Set(
      nodes.toSorted((a, b) => {
          const ta = recencyTsOf(a);
          const tb = recencyTsOf(b);
          if (tb !== ta) return tb - ta;
          return a.id < b.id ? -1 : (a.id > b.id ? 1 : 0);
        })
        .slice(0, limit)
        .map(n => n.id)
    );
  }

  function uniqueDateCountInRecencySet(idSet) {
    if (!idSet) return recencyDateCount;
    const dates = new Set();
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      const day = recencyDateOf(n);
      if (idSet.has(n.id) && day) dates.add(day);
    }
    return dates.size;
  }

  function nodeMatchesRecencyTop(d) {
    return !topRecencyIds || topRecencyIds.has(d.id);
  }

  function updateRecencyTopLabel() {
    const text = recencyLimitIsAll()
      ? '全部'
      : (recencyTopMode === 'date' ? String(currentRecencyLimit()) + ' 日' : String(currentRecencyLimit()));
    const valEl = document.getElementById('val-recency-top');
    if (valEl) valEl.textContent = text;
    const summaryEl = document.getElementById('filter-recency-current');
    if (summaryEl) summaryEl.textContent = text;
  }

  function syncRecencyModeUi() {
    const section = document.getElementById('filter-recency-section');
    if (section) {
      section.setAttribute('data-recency-mode', recencyTopMode);
      section.setAttribute('data-recency-kind', recencyIncludeMaintained ? 'all' : 'added');
    }
    const nodeBtn = document.getElementById('recency-mode-node');
    const dateBtn = document.getElementById('recency-mode-date');
    const maintainedBtn = document.getElementById('recency-include-maintained');
    if (nodeBtn) {
      nodeBtn.classList.toggle('is-active', recencyTopMode === 'node');
      nodeBtn.setAttribute('aria-pressed', recencyTopMode === 'node' ? 'true' : 'false');
    }
    if (dateBtn) {
      dateBtn.classList.toggle('is-active', recencyTopMode === 'date');
      dateBtn.setAttribute('aria-pressed', recencyTopMode === 'date' ? 'true' : 'false');
      dateBtn.disabled = recencyDateCount <= 0;
    }
    if (maintainedBtn) {
      maintainedBtn.classList.toggle('is-active', recencyIncludeMaintained);
      maintainedBtn.setAttribute('aria-pressed', recencyIncludeMaintained ? 'true' : 'false');
    }
    const hintEl = document.getElementById('filter-recency-hint');
    if (hintEl) hintEl.textContent = recencyHintText();
    const labelEl = document.getElementById('label-recency-top');
    if (labelEl) labelEl.textContent = recencyTopMode === 'date' ? '最新天数' : '最新节点数';
    const slider = document.getElementById('sl-recency-top');
    if (slider) {
      slider.setAttribute('aria-label', recencyTopMode === 'date'
        ? (recencyIncludeMaintained ? '按最近触达日显示最新 N 天的节点' : '按新增日显示最新 N 天的节点')
        : (recencyIncludeMaintained ? '按最近触达显示最新 N 个节点' : '按新增时间显示最新 N 个节点'));
    }
  }

  function initRecencyTopSlider() {
    const slider = document.getElementById('sl-recency-top');
    if (!slider) return;
    const b = recencySliderBounds();
    slider.min = String(b.min);
    slider.max = String(b.max);
    slider.value = String(currentRecencyLimit());
    updateRecencyTopLabel();
  }

  function applyRecencyTopFilter() {
    topRecencyIds = computeTopRecencyIds();
    initRecencyTopSlider();
    syncRecencyModeUi();
    applyFilters();
    updateFilterCount();
  }

  function setTopRecencyLimit(limit) {
    const b = recencySliderBounds();
    const next = Math.max(b.min, Math.min(b.max, Number(limit)));
    if (recencyTopMode === 'date') {
      topRecencyDateLimit = next;
      recencyDateTouched = next < recencyDateCount;
    } else {
      topRecencyNodeLimit = next;
    }
    applyRecencyTopFilter();
  }

  function setRecencyTopMode(mode) {
    if (mode !== 'node' && mode !== 'date') return;
    if (mode === recencyTopMode) return;
    if (mode === 'date' && !recencyDateTouched && topRecencyIds) {
      const nDates = uniqueDateCountInRecencySet(topRecencyIds);
      const maxDates = Math.max(recencyTopMinDate, recencyDateCount);
      topRecencyDateLimit = Math.max(recencyTopMinDate, Math.min(maxDates, nDates || maxDates));
      recencyDateTouched = topRecencyDateLimit < recencyDateCount;
    }
    recencyTopMode = mode;
    applyRecencyTopFilter();
    if (topRecencyIds) fitToScreen();
  }

  function setRecencyIncludeMaintained(on) {
    const next = !!on;
    if (next === recencyIncludeMaintained) return;
    const wasAll = recencyLimitIsAll();
    recencyIncludeMaintained = next;
    rebuildRecencyDateIndex();
    if (wasAll) {
      topRecencyDateLimit = recencyDateCount;
    } else if (recencyTopMode === 'date') {
      const b = recencySliderBounds();
      topRecencyDateLimit = Math.max(b.min, Math.min(b.max, topRecencyDateLimit));
    }
    applyRecencyTopFilter();
    if (topRecencyIds) fitToScreen();
  }

  function resetRecencyTopFilter() {
    recencyIncludeMaintained = false;
    recencyTopMode = 'node';
    rebuildRecencyDateIndex();
    topRecencyNodeLimit = totalNodeCount;
    topRecencyDateLimit = recencyDateCount;
    recencyDateTouched = false;
    topRecencyIds = null;
    initRecencyTopSlider();
    syncRecencyModeUi();
  }

  initRecencyTopSlider();
  syncRecencyModeUi();
  const slRecencyTop = document.getElementById('sl-recency-top');
  if (slRecencyTop) {
    const applyRecencyTopCoalesced = coalesceByFrame(setTopRecencyLimit);
    slRecencyTop.addEventListener('input', ev => {
      if (areFiltersLocked()) return;
      applyRecencyTopCoalesced(ev.target.value);
    });
    slRecencyTop.addEventListener('change', () => {
      if (topRecencyIds) fitToScreen();
    });
  }
  const recencyModeNodeBtn = document.getElementById('recency-mode-node');
  const recencyModeDateBtn = document.getElementById('recency-mode-date');
  const recencyMaintainedBtn = document.getElementById('recency-include-maintained');
  if (recencyModeNodeBtn) {
    recencyModeNodeBtn.addEventListener('click', () => {
      if (areFiltersLocked()) return;
      setRecencyTopMode('node');
    });
  }
  if (recencyModeDateBtn) {
    recencyModeDateBtn.addEventListener('click', () => {
      if (areFiltersLocked()) return;
      setRecencyTopMode('date');
    });
  }
  if (recencyMaintainedBtn) {
    recencyMaintainedBtn.addEventListener('click', () => {
      if (areFiltersLocked()) return;
      setRecencyIncludeMaintained(!recencyIncludeMaintained);
    });
  }

  /* ── 初始化搜索自动联想 ── */
  // 6k 个 <option> 延后到首次聚焦搜索框再建：此前在首绘路径里同步解析 ~300 KB HTML
  const searchList = document.getElementById('graph-search-list');
  const searchInputEl = document.getElementById('graph-search');
  let searchListBuilt = false;
  function buildSearchDatalist() {
    if (searchListBuilt || !searchList) return;
    searchListBuilt = true;
    let searchOptionsHtml = '';
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      searchOptionsHtml += '<option value="' + escapeHtml(n._info.title || n.label) + '"></option>';
    }
    searchList.innerHTML = searchOptionsHtml;
  }
  if (searchInputEl) {
    searchInputEl.addEventListener('focus', buildSearchDatalist, { once: true });
    searchInputEl.addEventListener('pointerdown', buildSearchDatalist, { once: true, passive: true });
  }

  /* ── SVG 尺寸（移动端首屏 clientHeight 可能为 0，需延后 fit）── */
  const wrap = document.getElementById('graph-wrap');
  const svg = d3.select('#graph-canvas');
  const terrainSvg = d3.select(graphTerrainSvgEl);
  const GRAPH_TOOLBAR_BAND_PX = 46;
  let W = 0;
  let H = 0;

  /* ── 边层 Canvas（G4）────────────────────────────────────────
     原先每条边一个 <line>：全图 34k+ 元素，且每 tick 要写 4 个坐标属性
     （G0 实测边/节点坐标写入 p50 ≈88 ms，约为力计算的 1.9 倍）。
     改为单张 canvas 批绘制：一帧内按「高亮 / 暗淡」两批各攒一条路径，
     每批只 stroke 一次。节点、标签与全部交互仍在 SVG，拾取/拖拽/浮窗不变。
     状态在此处声明（measureGraphViewport 早于绘制函数被调用，需避开 TDZ）。 */
  const edgeCanvas = document.getElementById('graph-edge-canvas');
  const edgeCtx = edgeCanvas ? edgeCanvas.getContext('2d') : null;
  // 边层每帧全量重绘，像素数直接决定光栅化成本与显存占用：低端按 1 倍像素比，其余封顶 2 倍。
  const EDGE_CANVAS_MAX_DPR = LOW_END_DEVICE ? 1 : 2;
  let edgeCanvasDpr = 1;
  let edgeTransform = d3.zoomIdentity;
  // 上色模式与原先四处 link.attr(...) 分支一一对应：
  // filter=applyFilters、hover=悬停、sidebar=侧栏聚焦、timeline=时序动画。
  let edgePaintMode = 'filter';
  let edgePaintFocusId = null;
  let edgePaintFocusColor = null;
  // 每帧重建 Path2D 或数组会在低配设备上制造 GC 压力，两批坐标复用同一对缓冲。
  let edgeBufHi = new Float32Array(0);
  let edgeBufLo = new Float32Array(0);
  let edgeDrawRaf = 0;
  let edgeDrawnCount = 0;

  function resizeEdgeCanvas() {
    if (!edgeCanvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, EDGE_CANVAS_MAX_DPR);
    const cw = Math.max(1, Math.round(W * dpr));
    const ch = Math.max(1, Math.round(H * dpr));
    if (edgeCanvas.width === cw && edgeCanvas.height === ch && edgeCanvasDpr === dpr) return;
    edgeCanvas.width = cw;
    edgeCanvas.height = ch;
    edgeCanvasDpr = dpr;
    // 改 width/height 会清空位图；只有像素比变了（拖到另一块屏、改系统缩放）时视口尺寸不变，
    // runGraphViewportResize 会提前返回不重绘，这里自己补一帧
    scheduleEdgeDraw();
  }

  /* ── 2D 边层配色、粗细与墨量预算 ──────────────────────────
     颜色：暗色主题画石板灰（#94a3b8，纯白线缩小后一摊开就糊成一片），亮色主题画更
     深一档的石板灰（#64748b，比纯黑更贴节点配色，白底上也不显脏）；颜色只留色相，
     深浅全交给下面算出来的 alpha。
     粗细：恒定 EDGE_2D_SCREEN_PX 个屏幕像素（世界坐标按 1/k 折算）。粗细若写死在
     世界坐标里，适配屏幕（k≈0.26）时一条边只剩 0.3 屏幕像素，抗锯齿一摊就是灰的；
     放大到 k≈3 又粗到 4 px。屏幕恒定后任何缩放都是一条干净细线。
     墨量预算：连线要看得清，前提是它还是「线」，不是一片底色。把一帧里真正落笔的
     线段总长（曼哈顿近似，省掉几万次 sqrt）× 线宽 ÷ 视口面积当作覆盖率，alpha 取
     目标墨量 ÷ 覆盖率并夹在 [min, max]。高亮批与暗批各自记长度、各自算预算：
     - 全图态几万条边挤一屏 → 覆盖率高 → alpha 落到下限，骨架清楚而不糊成一片；
     - 放大或筛选后高亮批只剩几十条 → alpha 拉到上限，那才是真正看得清的连线；
     - 暗批预算单独给一个很小的值，无论多密都只是一层不抢戏的底纹。
     亮色主题整体给高一档：同样的 alpha 压在白底上看着更淡。 */
  const EDGE_2D_SCREEN_PX = 1;
  /* 设备线宽必须避开 1.0：Skia 对「设备线宽 ≤ 1」走 hairline，逐段单独混合，交叉处
     alpha 会累加；> 1 则先把描边转成填充再整条 path 一次合成，不累加。实测同一批线
     在设备线宽 1.0 与 1.01 之间，交叠处 alpha 从 133 掉到 10。而这里的设备线宽恰好
     = EDGE_2D_SCREEN_PX × 该批宽度倍数 × edgeCanvasDpr，于是 DPR 1（Linux / Windows
     100%）走累加、画出浓密交叠，DPR 1.25（Windows 125% 缩放）与 DPR 2（高分屏）不
     累加、连线淡到几乎看不见——同一份数据，三个平台三种观感。
     统一抬到 1.0 以上，全平台只走「不累加」这一条路径，也正是下面墨量预算本就假设的
     那条；被抬粗的那部分按比例扣 alpha，落笔墨量不变。 */
  const EDGE_2D_MIN_DEVICE_PX = 1.05;
  const EDGE_2D_INK = {
    dark: { target: 0.22, min: 0.08, max: 0.75, dimTarget: 0.03, dimMin: 0.02, dimMax: 0.2 },
    light: { target: 0.26, min: 0.1, max: 0.7, dimTarget: 0.04, dimMin: 0.025, dimMax: 0.22 },
  };
  function edge2dBaseRgb() {
    return isDark() ? '#94a3b8' : '#64748b';
  }
  /** 某一批的基准不透明度：lenWorld 为该批线段总长（世界坐标），widthFactor 为该批
   *  相对 EDGE_2D_SCREEN_PX 的线宽倍数。 */
  function edge2dInkAlpha(lenWorld, k, widthFactor, target, minA, maxA) {
    const coverage = (lenWorld * k * EDGE_2D_SCREEN_PX * widthFactor) / Math.max(1, W * H);
    if (!(coverage > 0)) return maxA;
    return Math.min(maxA, Math.max(minA, target / coverage));
  }

  /** 单批描边参数。widthFactor 为该批相对 EDGE_2D_SCREEN_PX 的线宽倍数，alpha 为墨量
   *  预算给出的基准不透明度。线宽先折算到设备像素抬过 hairline 阈值，再换回世界坐标
   *  （绘制时的变换是 k × dpr）；抬粗多少就按比例扣多少 alpha，两者乘积即落笔墨量。 */
  function edgeStroke(color, widthFactor, alpha) {
    const k = edgeTransform.k || 1;
    const dpr = edgeCanvasDpr;
    const wantDevicePx = EDGE_2D_SCREEN_PX * widthFactor * dpr;
    const devicePx = Math.max(EDGE_2D_MIN_DEVICE_PX, wantDevicePx);
    return {
      color,
      width: devicePx / (k * dpr),
      alpha: alpha * (wantDevicePx / devicePx),
    };
  }

  /** 当前模式下的两批描边样式：[0] 高亮批、[1] 暗淡批（null 表示该批不画）。
   *  颜色自带 alpha，canvas 的 globalAlpha 与之相乘，等价于 SVG 的 stroke-opacity。 */
  function edgeBatchStyles(aHi, aLo) {
    const base = edge2dBaseRgb();
    if (edgePaintMode === 'hover') {
      return [edgeStroke(edgePaintFocusColor, 1.8, 0.7), edgeStroke(base, 0.5, aLo)];
    }
    if (edgePaintMode === 'sidebar') {
      return [edgeStroke(edgePaintFocusColor, 1.5, 0.85), edgeStroke(base, 0.5, aLo)];
    }
    if (edgePaintMode === 'timeline') {
      return [edgeStroke(base, 1, aHi), null];
    }
    return [edgeStroke(base, 1, aHi), edgeStroke(base, 0.5, aLo)];
  }

  /* 一批拆成几笔描。同一条 path 里的重叠只算一次覆盖，整批一笔描完，密处与疏处
     同色，全图态就是一层没有结构的灰雾；边的疏密恰恰是这张图最该看见的信息。
     拆成 N 笔后，落在不同笔里的重叠在 canvas 合成层面逐笔叠加，一个被 j 笔覆盖的
     像素得到 1-(1-alpha)^j：疏处仍是 alpha，密处逼近饱和，疏密重新有了对比。
     这正是此前 DPR 1 上 hairline 逐段混合顺手给出的效果，只是不再依赖光栅器实现
     细节——canvas 合成是规范行为，各平台一致。
     按下标取模分笔而非切连续段：edges 按源节点聚集，连续段内部本就互相重叠，
     跨笔的重叠反而少；取模能把邻边打散到不同笔里。
     笔数取 48：峰值 alpha = 1-(1-alpha)^N，全图态实测 N=48 与 N=64 的峰值同为
     243（这一屏最密处约 40 条边相叠，48 笔已等价于不设上限），再加笔数买不到
     任何东西。成本：落笔线段总数不变，只多 N-1 次 path 提交，实测 drawEdges
     p50 3.1 ms，与单笔描持平。 */
  const EDGE_2D_STROKE_CHUNKS = 48;

  function strokeEdgeBatch(buf, len, style) {
    if (!len || !style) return;
    edgeCtx.globalAlpha = style.alpha;
    edgeCtx.strokeStyle = style.color;
    edgeCtx.lineWidth = style.width;
    const chunks = Math.min(EDGE_2D_STROKE_CHUNKS, len / 4);
    const stride = chunks * 4;
    for (let c = 0; c < chunks; c++) {
      edgeCtx.beginPath();
      for (let i = c * 4; i < len; i += stride) {
        edgeCtx.moveTo(buf[i], buf[i + 1]);
        edgeCtx.lineTo(buf[i + 2], buf[i + 3]);
      }
      edgeCtx.stroke();
    }
    edgeCtx.globalAlpha = 1;
  }

  /** 重绘整层边。坐标用世界坐标写入，缩放/平移交给 ctx 变换，与 SVG 上的
   *  gRoot transform 同口径（lineWidth 同样随缩放，粗细观感与原先一致）。 */
  function drawEdges() {
    if (edgeDrawRaf) { cancelAnimationFrame(edgeDrawRaf); edgeDrawRaf = 0; }
    if (!edgeCtx || is3DView()) return;
    edgeCtx.setTransform(1, 0, 0, 1, 0, 0);
    edgeCtx.clearRect(0, 0, edgeCanvas.width, edgeCanvas.height);
    // 关闭「显示连线」后仍画悬停 / 侧栏选中节点的高亮连线，其余连线整批不画；
    // 没有选中节点（默认 / 时序模式）时整层留空。
    const focusEdgesOnly = !showEdges;
    if (focusEdgesOnly && edgePaintMode !== 'hover' && edgePaintMode !== 'sidebar') {
      edgeDrawnCount = 0;
      return;
    }

    const need = edges.length * 4;
    if (edgeBufHi.length < need) {
      edgeBufHi = new Float32Array(need);
      edgeBufLo = new Float32Array(need);
    }
    const t = edgeTransform;
    // 视口裁剪（世界坐标）：两端都落在可视矩形同一侧外就跳过，放大后能省掉绝大部分边。
    const margin = 64 / t.k;
    const x0 = -t.x / t.k - margin;
    const x1 = (W - t.x) / t.k + margin;
    const y0 = -t.y / t.k - margin;
    const y1 = (H - t.y) / t.k + margin;

    const mode = edgePaintMode;
    const focusId = edgePaintFocusId;
    // hasActiveGraphFilter() 每次要跑十几个判据，逐边调用会放大成几十万次，提到循环外。
    const hasFilter = hasActiveGraphFilter();
    const tlOn = timelineAnimating;
    let hi = 0;
    let lo = 0;
    // 落笔线段总长（世界坐标、曼哈顿近似），用于估算覆盖率 → 墨量预算。
    // 两批各记各的：暗批自己有一份很小的预算，密到什么程度都只是底纹。
    let hiLen = 0;
    let loLen = 0;
    // 非全显边模式下只扫当前焦点节点的邻接边，避免悬停/点击都空转 6.8 万条边
    const edgeList = (focusEdgesOnly && (mode === 'hover' || mode === 'sidebar') && focusId)
      ? (incidentEdges2D.get(focusId) || [])
      : edges;
    const total = edgeList.length;
    for (let i = 0; i < total; i++) {
      const e = edgeList[i];
      const s = e.source;
      const g = e.target;
      if (typeof s !== 'object' || typeof g !== 'object' || !s || !g) continue;
      const sx = s.x;
      const sy = s.y;
      const gx = g.x;
      const gy = g.y;
      if ((sx < x0 && gx < x0) || (sx > x1 && gx > x1)
        || (sy < y0 && gy < y0) || (sy > y1 && gy > y1)) continue;

      let highlighted;
      if (mode === 'timeline') {
        if (!timelineRevealedIds.has(s.id) || !timelineRevealedIds.has(g.id)) continue;
        highlighted = true;
      } else if (mode === 'hover' || mode === 'sidebar') {
        if (mode === 'sidebar' && tlOn
          && (!timelineRevealedIds.has(s.id) || !timelineRevealedIds.has(g.id))) continue;
        // 等价于 edgeHighlightsWithNode(e, focusId)，hasFilter 已提到循环外
        highlighted = (s.id === focusId || g.id === focusId)
          && (!hasFilter || (visibleNodeIds.has(s.id) && visibleNodeIds.has(g.id)));
      } else {
        highlighted = !hasFilter || (visibleNodeIds.has(s.id) && visibleNodeIds.has(g.id));
      }

      if (!highlighted && focusEdgesOnly) continue;

      const segLen = Math.abs(gx - sx) + Math.abs(gy - sy);
      if (highlighted) {
        hiLen += segLen;
        edgeBufHi[hi++] = sx; edgeBufHi[hi++] = sy; edgeBufHi[hi++] = gx; edgeBufHi[hi++] = gy;
      } else {
        loLen += segLen;
        edgeBufLo[lo++] = sx; edgeBufLo[lo++] = sy; edgeBufLo[lo++] = gx; edgeBufLo[lo++] = gy;
      }
    }

    const k = t.k * edgeCanvasDpr;
    edgeCtx.setTransform(k, 0, 0, k, t.x * edgeCanvasDpr, t.y * edgeCanvasDpr);
    const ink = isDark() ? EDGE_2D_INK.dark : EDGE_2D_INK.light;
    const aHi = edge2dInkAlpha(hiLen, t.k, 1, ink.target, ink.min, ink.max);
    const aLo = edge2dInkAlpha(loLen, t.k, 0.5, ink.dimTarget, ink.dimMin, ink.dimMax);
    const styles = edgeBatchStyles(aHi, aLo);
    // 暗批先画：原先同一 <g> 内按数据序绘制，暗边可能压住高亮边；
    // 批绘制下高亮批统一压在最上层，高亮更完整（本次唯一的观感变化）。
    strokeEdgeBatch(edgeBufLo, lo, styles[1]);
    strokeEdgeBatch(edgeBufHi, hi, styles[0]);
    edgeDrawnCount = (hi + lo) / 4;
  }

  function scheduleEdgeDraw() {
    if (edgeDrawRaf) return;
    edgeDrawRaf = requestAnimationFrame(() => { edgeDrawRaf = 0; drawEdges(); });
  }

  function setEdgePaintMode(mode, focusId, focusColor) {
    edgePaintMode = mode;
    edgePaintFocusId = focusId || null;
    edgePaintFocusColor = focusColor || null;
    scheduleEdgeDraw();
  }

  let cachedHeaderH = null;
  function readHeaderHeightPx() {
    if (cachedHeaderH != null) return cachedHeaderH;
    const raw = getComputedStyle(document.documentElement).getPropertyValue('--header-h').trim();
    const n = parseFloat(raw);
    cachedHeaderH = Number.isFinite(n) ? n : 58;
    return cachedHeaderH;
  }

  let lastAppVh = -1;
  let lastShellTop = -1;
  let lastShellHeight = -1;
  /* 将 --app-vh 同步为当前可视高度，仅在像素值实际变化时写入，避免 pointerdown/点击
     重设根元素 CSS 变量从而触发 28k+ SVG 节点的全树样式重算。 */
  function syncGraphShellToViewport() {
    const vv = window.visualViewport;
    const vvH = (vv && Number.isFinite(vv.height)) ? vv.height : 0;
    const viewportH = Math.round(Math.max(window.innerHeight || 0, vvH));
    if (viewportH <= 0) return false;
    if (viewportH !== lastAppVh) {
      lastAppVh = viewportH;
      document.documentElement.style.setProperty('--app-vh', viewportH + 'px');
    }
    if (wrap) {
      const shellTop = readHeaderHeightPx() + GRAPH_TOOLBAR_BAND_PX;
      const offsetTop = (vv && Number.isFinite(vv.offsetTop)) ? Math.round(vv.offsetTop) : 0;
      const nextTop = shellTop + offsetTop;
      const nextHeight = Math.max(1, viewportH - shellTop);
      if (nextTop !== lastShellTop) {
        lastShellTop = nextTop;
        wrap.style.top = nextTop + 'px';
      }
      if (nextHeight !== lastShellHeight) {
        lastShellHeight = nextHeight;
        wrap.style.height = nextHeight + 'px';
        wrap.style.bottom = 'auto';
      }
    }
    return true;
  }

  function measureGraphViewport() {
    if (!wrap) return false;
    syncGraphShellToViewport();
    const nextW = wrap.clientWidth;
    const nextH = wrap.clientHeight;
    if (nextW <= 0 || nextH <= 0) return false;
    if (nextW !== W || nextH !== H) {
      W = nextW;
      H = nextH;
      svg.attr('width', W).attr('height', H);
      terrainSvg.attr('width', W).attr('height', H);
      resizeEdgeCanvas();
      if (perspectiveController) perspectiveController.syncViewport();
    }
    return true;
  }

  function updateGraphViewport() {
    if (!measureGraphViewport()) return false;
    syncDepthBannerChatOffset();
    if (simulation) {
      simulation.force('center', d3.forceCenter(W / 2, H / 2).strength(FORCE_CENTER_STRENGTH));
      // 非磁吸时同步向心位置力目标；磁吸模式下 x/y 指向类别中心，勿覆盖。
      if (!isMagnetic2D) {
        const fx = simulation.force('x');
        const fy = simulation.force('y');
        if (fx && typeof fx.x === 'function') fx.x(W / 2);
        if (fy && typeof fy.y === 'function') fy.y(H / 2);
      }
    }
    return true;
  }

  function whenGraphViewportReady(callback, attempt) {
    const n = attempt || 0;
    if (updateGraphViewport()) {
      callback();
      return;
    }
    if (n < 80) {
      requestAnimationFrame(() => whenGraphViewportReady(callback, n + 1));
      return;
    }
    window.addEventListener('load', () => {
      if (updateGraphViewport()) callback();
    }, { once: true });
  }

  /* ── Zoom ── */
  const GRAPH_ZOOM_MIN = 0.08;
  const GRAPH_ZOOM_MAX = 5;
  const gRoot = svg.append('g');
  const terrain2D = terrainSvg.append('g').attr('class', 'graph-2d-terrain');
  const zoom = d3.zoom()
    .scaleExtent([GRAPH_ZOOM_MIN, GRAPH_ZOOM_MAX])
    .on('zoom', ev => {
      gRoot.attr('transform', ev.transform);
      terrain2D.attr('transform', ev.transform);
      // 边层不在 SVG 里，缩放/平移需要同一变换并重绘（按帧合并，避免一次手势多次重绘）
      edgeTransform = ev.transform;
      scheduleEdgeDraw();
      if (routeOrderIds.length) gRoot.classed('route-badges-far', ev.transform.k < 0.45);
      userZoomed2D = true;
      if (ev.sourceEvent) userGestureZoom2D = true;
      // 标签可见性只随缩放比例变，纯平移不重算；全隐藏态下 sync 本身也只写一次
      if (lastLabelSyncK === null || ev.transform.k !== lastLabelSyncK) sync2DNodeLabels();
      if (communityLabelsVisible() && ev.transform.k !== communityLabelZoom) {
        positionCommunityLabels(ev.transform.k);
      }
    });
  svg.call(zoom);

  // 尽早拿到视口尺寸；若容器尚未布局完成则用兜底尺寸，
  // 避免 W=H=0 时 forceCenter(0,0) 把所有节点钉在 SVG 左上角。
  if (!measureGraphViewport()) {
    W = 1200;
    H = 800;
    svg.attr('width', W).attr('height', H);
    terrainSvg.attr('width', W).attr('height', H);
    resizeEdgeCanvas();
  }

  // 2D 力模拟：alpha 从头到尾单调衰减，一次收敛落稳（与 3D 视图同口径）。
  // 1) 叶序铺开（避免中心 80px 小团炸成多轮震荡）；
  // 2) 中等摩擦 + 度数加权弹簧（保活力，抑制密图连震）；
  // 3) 极短 warmup（~20 tick）只吃掉最凶的首段爆炸，之后不再二次加热。
  // 力参数与装配在 graph-force-params.js：与导出期预计算布局（scripts/precompute_graph_layout.cjs）
  // 共用一份，避免两边漂移
  const FORCE_CENTER_STRENGTH = window.RNGraphForce.PARAMS.CENTER_STRENGTH;
  // 冷却阈值：d3 默认 0.001 时全图 170 tick 里最后 ~57 tick 位移已 <10 px（亚像素），
  // 白付三分之一的力计算；抬到 0.005（低端 0.01）只砍不可见的尾段，展开/回弹不变。
  const FORCE_ALPHA_MIN = LOW_END_DEVICE ? 0.01 : 0.005;
  // Barnes–Hut 近似阈值：斥力占全图 tick 六成，theta 0.9 → 1.2 省约 20%，1.5 省约 35%；
  // 视觉布局不需要 0.9 的精度。
  const FORCE_THETA = LOW_END_DEVICE ? 1.5 : 1.2;
  // 碰撞力占 tick 约三成：初期剧烈爆发（alpha>0.55）暂跳过，之后每 tick 解重叠确保节点不互相压住；低端隔 tick 跑。
  const FORCE_COLLIDE_SKIP_ALPHA = 0.55;
  const FORCE_WARMUP_TICKS = 20;
  // warmup 分片按时间预算让出主线程：全图单 tick 已远超一帧（G0 实测 ≈46ms），
  // 固定 tick 数分片仍会攒出长任务。每片至少跑 1 tick 保证推进，故单片可能超预算。
  // 基线见 docs/checklists/graph-perf-baseline-g0.md。
  const FORCE_WARMUP_SLICE_MS = 16;
  // 预计算布局已在平衡态：首屏只以低 alpha 轻量落稳（吸收视口中心 / 触屏子图与全图的差异），不跑 warmup
  const FORCE_PRECOMPUTED_ALPHA = 0.03;
  let warmupToken = 0;

  function seedNodePositionsPhyllotaxis(targetNodes) {
    window.RNGraphForce.seedPhyllotaxis(targetNodes || nodes, W / 2, H / 2);
  }

  /** 「刷新布局」：真随机重铺（与 3D resetNodePositionsInPlace 同尺度）。
   *  首屏仍用叶序；若这里也走确定性叶序，每次刷新会收敛到几乎同一布局。 */
  function randomizeNodePositions() {
    const cx = W / 2;
    const cy = H / 2;
    // 种子范围随规模走：固定 80px 会把数千节点挤进一个方框，初速可达数百
    // （G0 实测刷新初期 meanSpeed ≈880），既拖慢早期 tick 也让布局更晃。
    // 按 √N 放大，密度与小图时相当；下限保留 80 以维持小图的「炸开」观感。
    // 只重铺参与模拟的节点：筛选态下被冻结的节点若也随机重铺，其数据坐标会与
    // 已停更的 DOM 脱节，取消筛选时整片跳位。
    const simNodes = simulation.nodes();
    const spread = Math.max(80, Math.sqrt(simNodes.length) * 8);
    for (const n of simNodes) {
      n.fx = null;
      n.fy = null;
      n.vx = 0;
      n.vy = 0;
      n.x = cx + (Math.random() - 0.5) * spread;
      n.y = cy + (Math.random() - 0.5) * spread;
    }
  }

  function applyCenterGravity2D() {
    // 类似 Obsidian「Center force」：弱向心位置力抑制整图漂移/晃动；
    // forceCenter 只平移质心，本身不提供阻尼。
    simulation.force('x', d3.forceX(W / 2).strength(FORCE_CENTER_STRENGTH));
    simulation.force('y', d3.forceY(H / 2).strength(FORCE_CENTER_STRENGTH));
  }

  // 首帧前先铺开，避免 d3 默认绕原点叶序 + 弱 forceCenter 造成的额外平移震荡。
  seedNodePositionsPhyllotaxis(nodes);
  // 导出期预计算布局（link-graph.json 的 layout：按 nodes 顺序、相对画布中心的整数坐标）：
  // 首屏直接从平衡态开始，手机上不再跑几十秒的 warmup / 收敛；缺失或长度不符则回退叶序 + warmup
  const precomputedLayout = (Array.isArray(graphData.layout) && graphData.layout.length === nodes.length)
    ? graphData.layout : null;
  /**
   * 2D 节点防重叠解算（O(N) 空间网格 + 对称阻尼 Jacobi 松弛）：
   * 按节点半径平方反比累计合力后按 0.72 / sqrt(冲突度) 同步更新（高连接枢纽稳居中心、
   * 固定节点 fx/fy 不动），保证位移单调收敛且任意两节点圆心距 ≥ r_a + r_b + padding。
   */
  function resolveNodeOverlaps2D(targetNodes, opts) {
    const list = targetNodes || nodes;
    const n = list.length;
    if (n < 2) return 0;
    const cfg = opts || {};
    const pad = cfg.padding != null ? cfg.padding : 4;
    const maxPasses = cfg.maxPasses != null ? cfg.maxPasses : (LOW_END_DEVICE ? 10 : 18);
    const radii = new Float32Array(n);
    let maxR = 4;
    for (let i = 0; i < n; i++) {
      const r = scaledRadius(list[i]);
      radii[i] = r;
      if (r > maxR) maxR = r;
    }
    const cellSize = Math.max(16, maxR * 2 + pad * 1.5);
    const invCell = 1 / cellSize;
    let tableSize = 1024;
    while (tableSize < n * 4) tableSize <<= 1;
    const mask = tableSize - 1;
    const head = new Int32Array(tableSize);
    const next = new Int32Array(n);
    const cellX = new Int32Array(n);
    const cellY = new Int32Array(n);
    const accX = new Float32Array(n);
    const accY = new Float32Array(n);
    const accW = new Float32Array(n);
    let totalResolved = 0;

    for (let pass = 0; pass < maxPasses; pass++) {
      head.fill(-1);
      for (let i = 0; i < n; i++) {
        accX[i] = 0;
        accY[i] = 0;
        accW[i] = 0;
        const nd = list[i];
        if (nd.x == null || nd.y == null) {
          cellX[i] = 0x7fffffff;
          cellY[i] = 0x7fffffff;
          continue;
        }
        const gx = Math.floor(nd.x * invCell) | 0;
        const gy = Math.floor(nd.y * invCell) | 0;
        cellX[i] = gx;
        cellY[i] = gy;
        const h = (Math.imul(gx, 73856093) ^ Math.imul(gy, 19349663)) & mask;
        next[i] = head[h];
        head[h] = i;
      }

      let passOverlaps = 0;
      for (let i = 0; i < n; i++) {
        const a = list[i];
        if (a.x == null || a.y == null) continue;
        const ra = radii[i];
        const gxa = cellX[i];
        const gya = cellY[i];
        const invMa = (a.fx != null && a.fy != null) ? 0 : 1 / Math.max(1, ra * ra);

        for (let oy = -1; oy <= 1; oy++) {
          const qy = (gya + oy) | 0;
          const hy = Math.imul(qy, 19349663);
          for (let ox = -1; ox <= 1; ox++) {
            const qx = (gxa + ox) | 0;
            const qh = (Math.imul(qx, 73856093) ^ hy) & mask;
            for (let j = head[qh]; j !== -1; j = next[j]) {
              if (j <= i || cellX[j] !== qx || cellY[j] !== qy) continue;
              const b = list[j];
              if (b.x == null || b.y == null) continue;
              const rb = radii[j];
              const minDist = ra + rb + pad;
              const dx = b.x - a.x;
              const dy = b.y - a.y;
              const d2 = dx * dx + dy * dy;
              if (d2 >= minDist * minDist) continue;
              const dist = Math.sqrt(d2);
              let ux;
              let uy;
              if (dist < 1e-4) {
                const ang = (((i * 2654435761 + j * 1597334677) >>> 0) % 1024) * (Math.PI * 2 / 1024);
                ux = Math.cos(ang);
                uy = Math.sin(ang);
              } else {
                ux = dx / dist;
                uy = dy / dist;
              }
              const invMb = (b.fx != null && b.fy != null) ? 0 : 1 / Math.max(1, rb * rb);
              const invSum = invMa + invMb;
              if (!(invSum > 0)) continue;
              const pen = minDist - dist;
              const wa = invMa / invSum;
              const wb = invMb / invSum;
              accX[i] -= ux * pen * wa;
              accY[i] -= uy * pen * wa;
              accW[i] += 1;
              accX[j] += ux * pen * wb;
              accY[j] += uy * pen * wb;
              accW[j] += 1;
              passOverlaps += 1;
              totalResolved += 1;
            }
          }
        }
      }
      if (passOverlaps === 0) break;
      let maxStep = 0;
      for (let i = 0; i < n; i++) {
        if (accW[i] <= 0) continue;
        const damp = 0.78 / Math.sqrt(accW[i]);
        const mx = accX[i] * damp;
        const my = accY[i] * damp;
        list[i].x += mx;
        list[i].y += my;
        const mv = Math.hypot(mx, my);
        if (mv > maxStep) maxStep = mv;
      }
      if (maxStep < 0.05) break;
    }
    return totalResolved;
  }

  const precomputedResolved2D = !!(precomputedLayout && graphData.layout_resolved && nodeScale === 1);
  if (precomputedLayout) {
    for (let i = 0; i < nodes.length; i++) {
      nodes[i].x = W / 2 + precomputedLayout[i][0];
      nodes[i].y = H / 2 + precomputedLayout[i][1];
    }
    if (!precomputedResolved2D) {
      resolveNodeOverlaps2D(nodes);
    }
  }

  /* ── 力模拟（先 stop；DOM 挂好后再以完整 alpha 开场，一路衰减到落稳）── */
  const simulation = window.RNGraphForce.buildSimulation(d3, nodes, edges, {
    degreeMap, radiusOf: scaledRadius, cx: W / 2, cy: H / 2,
    theta: FORCE_THETA, alphaMin: FORCE_ALPHA_MIN, chargeStrength,
  });
  const collideForce = simulation.force('collision');
  if (collideForce && typeof collideForce.strength === 'function') {
    collideForce.strength(0.55);
  }
  if (collideForce && typeof collideForce.iterations === 'function') {
    collideForce.iterations(1);
  }
  let collideTickNo = 0;
  const gatedCollide = (alpha) => {
    collideTickNo += 1;
    if (alpha > FORCE_COLLIDE_SKIP_ALPHA) return;
    if (LOW_END_DEVICE && (collideTickNo & 1)) return;
    collideForce(alpha);
  };
  gatedCollide.initialize = (...args) => collideForce.initialize(...args);
  simulation.force('collision', gatedCollide);

  let perspectiveSimActive = false;

  function pauseSimulation2D() {
    // 作废仍在分片中的 warmup：否则切到 3D 后剩余分片跑完会在后台 restart 隐藏的 2D 全图模拟
    warmupToken += 1;
    perspectiveSimActive = false;
    simulation.stop();
    simulation.alphaTarget(0);
  }

  function resumeSimulation2D() {
    if (is3DView() || isPerspectiveView()) return;
    simulation.alphaTarget(0);
    simulation.alpha(0.25).restart();
  }

  function updateForces() {
    if (is3DView() && graph3dView) {
      graph3dView.updateForces();
      return;
    }
    if (is3DView()) return;
    simulation.force('charge').strength(chargeStrength);
    
    if (isMagnetic2D) {
      const categories = colorModeClusterCategories();
        
      const angleStep = (2 * Math.PI) / (categories.length || 1);
      const radius = Math.min(W, H) * 0.25;
      const centers = {};
      categories.forEach((cat, i) => {
        centers[cat] = {
          x: W/2 + radius * Math.cos(i * angleStep),
          y: H/2 + radius * Math.sin(i * angleStep)
        };
      });

      const getTargetX = d => {
        const c = centers[colorModeClusterKey(d)];
        return c ? c.x : W / 2;
      };
      const getTargetY = d => {
        const c = centers[colorModeClusterKey(d)];
        return c ? c.y : H / 2;   // 此前误写为 W/2，兜底点落在画布外
      };

      simulation.force('x', d3.forceX(getTargetX).strength(0.18));
      simulation.force('y', d3.forceY(getTargetY).strength(0.18));
    } else {
      applyCenterGravity2D();
    }
    if (isPerspectiveView()) {
      perspectiveSimActive = true;
      simulation.alpha(0.38).restart();
      return;
    }
    simulation.alpha(0.25).restart();
  }

  /* ── 渲染边：见上方「边层 Canvas（G4）」，此处只画首帧 ── */
  setLoadingProgress(88);   // 开始挂载节点 DOM
  drawEdges();

  /* ── 2D 俯视地形：复用 3D 高度场与社区凸包，随节点共享 SVG 缩放变换 ── */
  const contours2D = terrain2D.append('g').attr('class', 'graph-2d-contours');
  const boundaries2D = terrain2D.append('g');
  const terrainApi = window.RNGraphPerspective;
  const terrainDegreeInfo = { counts: degreeMap, maxDegree: graphMaxDegree };
  const terrainCommunityIds = new Set([...communityMetaMap.keys()].filter(isFloatingCommunityLabelId));
  const contourLevels2D = terrainApi?.DEFAULTS_BY_TIER.full.contours ?? 16;
  let showTerrainContours2D = true;
  let terrainRevision2D = 0;
  let terrainFilterRevision2D = 0;
  let contourRevision2D = -1;
  let boundaryRevision2D = -1;
  let terrainFrame2D = 0;
  let terrainWorker2D;
  let terrainJob2D = null;
  let forceTerrainBuild2D = false;
  let lastTerrainBuild2D = -Infinity;

  function syncTerrainVisibility2D() {
    terrain2D.style('display', timelineAnimating ? 'none' : null);
    contours2D.style('display', showTerrainContours2D ? null : 'none');
    boundaries2D.style('display', communityLabelsVisible() ? null : 'none');
  }

  function scheduleTerrain2D(force = false) {
    if (spatialViewMode !== '2d' || timelineAnimating || !terrainApi?.computePlanarOverlays) return;
    const needsContours = showTerrainContours2D && contourRevision2D !== terrainRevision2D;
    const needsBoundaries = communityLabelsVisible() && boundaryRevision2D !== terrainRevision2D;
    if (!needsContours && !needsBoundaries) return;

    forceTerrainBuild2D ||= force;
    if (terrainFrame2D || terrainJob2D
      || (!forceTerrainBuild2D && performance.now() - lastTerrainBuild2D < 240)) return;
    terrainFrame2D = requestAnimationFrame(renderTerrain2D);
  }

  function commitTerrain2D(job, geometry) {
    // 布局移动时可沿用最近完成的帧，筛选切换后丢弃旧筛选的结果。
    if (spatialViewMode === '2d' && !timelineAnimating && job.filterRevision === terrainFilterRevision2D) {
      if (geometry.contours) {
        terrainApi.paintPlanarContours(contours2D, geometry.contours);
        contourRevision2D = job.revision;
      }
      if (geometry.boundaries) {
        boundaries2D.selectAll('path').data(geometry.boundaries, d => d.id).join('path')
          .attr('class', 'graph-2d-community-boundary')
          .classed('is-active', d => d.id === focusedCommunityId)
          .attr('stroke', d => communityColorMap.get(d.id) || COMMUNITY_COLORS[9])
          .attr('d', d => d.path);
        boundaryRevision2D = job.revision;
      }
    }
    scheduleTerrain2D();
  }

  function getTerrainWorker2D() {
    if (terrainWorker2D !== undefined) return terrainWorker2D;
    terrainWorker2D = null;
    if (typeof Worker !== 'function') return null;

    try {
      const worker = new Worker('graph-terrain-worker.js');
      terrainWorker2D = worker;
      worker.onmessage = ({ data }) => {
        const job = terrainJob2D;
        terrainJob2D = null;
        commitTerrain2D(job, data);
      };
      worker.onerror = ev => {
        ev.preventDefault();
        worker.terminate();
        terrainWorker2D = null;
        terrainJob2D = null;
        scheduleTerrain2D(true);
      };
      worker.postMessage({
        type: 'init',
        nodes: nodes.map(({ id, community }) => ({ id, community })),
        degreeInfo: terrainDegreeInfo,
        communityIds: terrainCommunityIds,
      });
    } catch (_err) {
      terrainWorker2D?.terminate();
      terrainWorker2D = null;
    }
    return terrainWorker2D;
  }

  function renderTerrain2D() {
    terrainFrame2D = 0;
    if (spatialViewMode !== '2d' || timelineAnimating) return;
    const options = {
      activeIds: hasActiveGraphFilter() ? visibleNodeIds : null,
      gridSize: LOW_END_DEVICE ? 96 : 144,
      levels: contourLevels2D,
      contours: showTerrainContours2D && contourRevision2D !== terrainRevision2D,
      boundaries: communityLabelsVisible() && boundaryRevision2D !== terrainRevision2D,
    };
    if (!options.contours && !options.boundaries) return;

    const job = { revision: terrainRevision2D, filterRevision: terrainFilterRevision2D };
    forceTerrainBuild2D = false;
    lastTerrainBuild2D = performance.now();
    const worker = getTerrainWorker2D();
    if (worker) {
      // 坐标用原精度的可转移缓冲；节点 ID、社区和度数只在初始化时发送。
      const positions = new Float64Array(nodes.length * 2);
      for (let i = 0; i < nodes.length; i++) {
        positions[i * 2] = nodes[i].x;
        positions[i * 2 + 1] = nodes[i].y;
      }
      try {
        worker.postMessage({ positions, options }, [positions.buffer]);
        terrainJob2D = job;
        return;
      } catch (_err) {
        worker.terminate();
        terrainWorker2D = null;
      }
    }
    commitTerrain2D(job, terrainApi.computePlanarOverlays(d3, nodes, terrainDegreeInfo, {
      ...options, communityIds: terrainCommunityIds,
    }));
  }

  /* ── 渲染节点（模板 cloneNode + 事件委托 + 懒挂载 <text> 标签）── */
  const gNodes = gRoot.append('g').attr('class', 'nodes');
  const gNodesEl = gNodes.node();
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const nodeTemplate = document.createElementNS(SVG_NS, 'g');
  nodeTemplate.setAttribute('class', 'node-g');
  const tmplGlow = document.createElementNS(SVG_NS, 'circle');
  tmplGlow.setAttribute('class', 'node-glow');
  tmplGlow.setAttribute('fill-opacity', '0');
  tmplGlow.setAttribute('stroke', 'none');
  const tmplCircle = document.createElementNS(SVG_NS, 'circle');
  tmplCircle.setAttribute('class', 'node-circle');
  tmplCircle.setAttribute('fill-opacity', '1');
  tmplCircle.setAttribute('stroke-width', '1.5');
  tmplCircle.setAttribute('stroke-opacity', '0.35');
  nodeTemplate.appendChild(tmplGlow);
  nodeTemplate.appendChild(tmplCircle);

  const nodeElements = new Array(nodes.length);
  const nodeFrag = document.createDocumentFragment();
  for (let i = 0; i < nodes.length; i++) {
    const d = nodes[i];
    const r = scaledRadius(d);
    const col = nodeColor(d);
    const g = nodeTemplate.cloneNode(true);
    g.__data__ = d;
    if (d.x != null && d.y != null) {
      g.setAttribute('transform', `translate(${d.x},${d.y})`);
    }
    const glowEl = g.firstChild;
    const circleEl = glowEl.nextSibling;
    glowEl.setAttribute('r', r + 6);
    glowEl.setAttribute('fill', col);
    circleEl.setAttribute('r', r);
    circleEl.setAttribute('fill', col);
    circleEl.setAttribute('stroke', col);
    d.__el = g;
    g.__nodeParts = { glow: glowEl, circle: circleEl, label: null };
    d._vGlowR = r + 6;
    d._vGlowOp = 0;
    d._vCircleR = r;
    d._vCircleFillOp = 1;
    d._vCircleStrokeOp = 0.35;
    d._vCircleStrokeW = 1.5;
    d._vPe = '';
    d._searchLower = ((d._info && d._info.title ? d._info.title : (d.label || '')) + '\0' + d.id + '\0' + (d.detail_id || '')).toLowerCase();
    nodeElements[i] = g;
    nodeFrag.appendChild(g);
  }
  gNodes.node().appendChild(nodeFrag);
  const node = d3.selectAll(nodeElements);

  let dragTargetDatum = null;
  gNodes.call(
    d3.drag()
      .container(() => gNodes.node())
      // 双指触控交给 d3.zoom 做捏合缩放，单指触控与鼠标左键可拖拽节点
      .filter(ev => {
        if (is3DView() || (ev.touches && ev.touches.length > 1) || ev.button) return false;
        const g = ev.target && ev.target.closest ? ev.target.closest('.node-g') : null;
        dragTargetDatum = g ? g.__data__ : null;
        return !!dragTargetDatum;
      })
      .subject(dragEv => {
        const src = dragEv && dragEv.sourceEvent;
        const g = src && src.target && src.target.closest ? src.target.closest('.node-g') : null;
        return (g && g.__data__) || dragTargetDatum;
      })
      .clickDistance(6)
      .on('start', (ev) => {
        if (is3DView()) return;
        const d = ev.subject;
        if (!d) return;
        d.__dragReheated = false;
        d.fx = d.x; d.fy = d.y;
      })
      .on('drag', (ev) => {
        if (is3DView()) return;
        const d = ev.subject;
        if (!d) return;
        if (!d.__dragReheated) {
          d.__dragReheated = true;
          simulation.alphaTarget(0.2).restart();
        }
        d.fx = ev.x; d.fy = ev.y;
      })
      .on('end', (ev) => {
        if (is3DView()) return;
        const d = ev.subject;
        if (!d) return;
        if (d.__dragReheated && !ev.active) simulation.alphaTarget(0);
        d.__dragReheated = false;
        d.fx = null; d.fy = null;
      })
  );

  function ensure2DNodeLabel(d, fillOverride) {
    const g = d.__el;
    const parts = g && g.__nodeParts;
    if (!parts) return null;
    if (parts.label) return parts.label;
    const textEl = document.createElementNS(SVG_NS, 'text');
    textEl.setAttribute('class', 'node-label');
    textEl.setAttribute('dy', scaledRadius(d) + 13);
    textEl.setAttribute('text-anchor', 'middle');
    textEl.setAttribute('font-size', scaledFontSize(d) + 'px');
    textEl.setAttribute('fill', fillOverride || labelFill());
    textEl.setAttribute('pointer-events', 'none');
    textEl.style.display = 'none';
    textEl.style.opacity = '0';
    textEl.__lastOp = '0';
    if (d.__filterHub) textEl.style.fontWeight = '700';
    textEl.textContent = d._info.title || d.label;
    textEl.__data__ = d;
    g.appendChild(textEl);
    parts.label = textEl;
    created2DLabels.push(textEl);
    return textEl;
  }

  let fastHi1 = [];
  let fastHi2 = [];
  let fastGlowEl = null;
  let focusAttrDirty = false;
  function fastFocusAllowed() {
    return !timelineAnimating && !hasActiveGraphFilter() && !recencyDimEnabled;
  }
  function clearFastFocusClasses() {
    if (!gNodesEl) return;
    gNodesEl.classList.remove('is-dim-hover', 'is-dim-sidebar');
    for (let i = 0; i < fastHi1.length; i++) fastHi1[i].classList.remove('is-hi-1');
    for (let i = 0; i < fastHi2.length; i++) fastHi2[i].classList.remove('is-hi-2');
    if (fastGlowEl) { fastGlowEl.classList.remove('is-glow'); fastGlowEl = null; }
    fastHi1.length = 0;
    fastHi2.length = 0;
  }

  function invalidateNodeVisualCache() {
    for (let i = 0; i < nodes.length; i++) {
      const d = nodes[i];
      d._vGlowOp = undefined;
      d._vCircleFillOp = undefined;
      d._vCircleStrokeOp = undefined;
      d._vPe = undefined;
    }
  }

  /* ── 社区聚类中心漂浮标签层（2D，置于节点层之上）── */
  const gCommunityLabels = gRoot.append('g').attr('class', 'community-labels');
  let communityLabelZoom = edgeTransform.k;
  let communityLabelViewportW = W;
  let communityLabelViewportH = H;
  let communityLabelRevision = -1;
  let communityLabelFocusId = null;

  // 2D 社区标签布局算法（纯函数，供单测直接加载）
  function layoutCommunityLabels2D(items, opts) {
    if (!Array.isArray(items) || !items.length) return [];
    const safeOpts = opts || {};
    const safeK = Math.max(1e-4, Number(safeOpts.k) || 1);
    const vw = Math.max(240, Number(safeOpts.viewportW) || 1200);
    const vh = Math.max(240, Number(safeOpts.viewportH) || 800);
    const compactRatio = Math.max(0, Math.min(1, (768 - vw) / (768 - 360)));

    const sorted = items.toSorted((a, b) => {
      const fDiff = (b.focused ? 1 : 0) - (a.focused ? 1 : 0);
      if (fDiff !== 0) return fDiff;
      const nDiff = (Number(b.n) || 0) - (Number(a.n) || 0);
      if (nDiff !== 0) return nDiff;
      const aId = String(a.id || '');
      const bId = String(b.id || '');
      return aId < bId ? -1 : (aId > bId ? 1 : 0);
    });

    let sumW = 0;
    let sumX = 0;
    let sumY = 0;
    let minSx = Infinity;
    let maxSx = -Infinity;
    let minSy = Infinity;
    let maxSy = -Infinity;
    for (let i = 0; i < sorted.length; i++) {
      const item = sorted[i];
      const sx = (Number(item.x) || 0) * safeK;
      const sy = (Number(item.y) || 0) * safeK;
      const w = Math.max(1, Number(item.n) || 0);
      sumW += w;
      sumX += sx * w;
      sumY += sy * w;
      if (sx < minSx) minSx = sx;
      if (sx > maxSx) maxSx = sx;
      if (sy < minSy) minSy = sy;
      if (sy > maxSy) maxSy = sy;
    }
    const cloudCx = sumX / sumW;
    const cloudCy = sumY / sumW;
    const spanX = maxSx - minSx;
    const spanY = maxSy - minSy;

    const gapX = 5 + 4 * compactRatio;
    const gapY = 4 + 5 * compactRatio;
    const maxDispX = (1 - compactRatio) * Math.min(200, Math.max(110, spanX * 0.30))
      + compactRatio * Math.min(vw * 0.30, Math.max(64, spanX * 0.45));
    const maxDispY = (1 - compactRatio) * Math.min(130, Math.max(70, spanY * 0.25))
      + compactRatio * Math.min(vh * 0.085, Math.max(38, spanY * 0.24));

    const enforceXBound = sorted.length > 1 && spanX < vw * 0.95;
    const enforceYBound = sorted.length > 1 && spanY < vh * 0.85;
    const cloudHorizPad = Math.min(48 - 10 * compactRatio, Math.max(24, spanX * 0.16));
    const cloudVertPad = Math.min(48 - 10 * compactRatio, Math.max(22, spanY * 0.18));
    const anchorCx = (cloudCx + (minSx + maxSx) / 2) / 2;
    const anchorCy = (cloudCy + (minSy + maxSy) / 2) / 2;
    const boundMinX = Math.max(anchorCx - (vw / 2 - 12), minSx - cloudHorizPad);
    const boundMaxX = Math.min(anchorCx + (vw / 2 - 12), maxSx + cloudHorizPad);
    const boundMinY = Math.max(anchorCy - vh * 0.35, minSy - cloudVertPad);
    const boundMaxY = Math.min(anchorCy + vh * 0.35, maxSy + cloudVertPad);

    const floorLo = 10.5 - 1.0 * compactRatio;
    const floorHi = 13.5 - 2.0 * compactRatio;
    const maxFs = 24 - 6 * compactRatio;
    const maxPillW = Math.max(88, vw * (0.42 + 0.18 * (1 - compactRatio)));

    const placed = [];
    let placedMinX = Infinity;
    let placedMaxX = -Infinity;
    let placedMinY = Infinity;
    let placedMaxY = -Infinity;
    const results = [];

    const RINGS = 6;
    const ANGLES = 16;

    for (let i = 0; i < sorted.length; i++) {
      const item = sorted[i];
      const rawFontSize = Math.max(1, Number(item.fontSize) || 13);
      const sizeNorm = Math.max(0, Math.min(1, (rawFontSize - 8) / 20));
      const minFs = floorLo + sizeNorm * (floorHi - floorLo);
      const targetScreenFs = Math.max(minFs, Math.min(maxFs, rawFontSize * safeK));
      const baseScale = targetScreenFs / rawFontSize;
      const rawW = Math.max(1, Number(item.width) || 60);
      const rawH = Math.max(1, Number(item.height) || 24);
      const scale = rawW * baseScale > maxPillW ? maxPillW / rawW : baseScale;
      const screenFontSize = scale * rawFontSize;
      const cardScale = scale / safeK;
      const hw = (rawW * scale) / 2;
      const hh = (rawH * scale) / 2;

      const ax = (Number(item.x) || 0) * safeK;
      const ay = (Number(item.y) || 0) * safeK;
      const itemMinX = spanX >= 80
        ? boundMinX
        : Math.max(anchorCx - (vw / 2 - 12), minSx - Math.max(cloudHorizPad, hw + 12));
      const itemMaxX = spanX >= 80
        ? boundMaxX
        : Math.min(anchorCx + (vw / 2 - 12), maxSx + Math.max(cloudHorizPad, hw + 12));
      const itemMinY = spanY >= 60
        ? boundMinY
        : Math.max(anchorCy - vh * 0.35, minSy - Math.max(cloudVertPad, hh + 12));
      const itemMaxY = spanY >= 60
        ? boundMaxY
        : Math.min(anchorCy + vh * 0.35, maxSy + Math.max(cloudVertPad, hh + 12));

      const inBounds = (cx, cy) => {
        if (enforceXBound && (cx - hw < itemMinX || cx + hw > itemMaxX)) return false;
        if (enforceYBound && (cy - hh < itemMinY || cy + hh > itemMaxY)) return false;
        return true;
      };
      const overlaps = (cx, cy) => {
        for (let p = 0; p < placed.length; p++) {
          const box = placed[p];
          if (box.left < cx + hw + gapX && box.right > cx - hw - gapX
            && box.top < cy + hh + gapY && box.bottom > cy - hh - gapY) {
            return true;
          }
        }
        return false;
      };
      const recordPlaced = (cx, cy) => {
        const box = { left: cx - hw, right: cx + hw, top: cy - hh, bottom: cy + hh };
        placed.push(box);
        if (box.left < placedMinX) placedMinX = box.left;
        if (box.right > placedMaxX) placedMaxX = box.right;
        if (box.top < placedMinY) placedMinY = box.top;
        if (box.bottom > placedMaxY) placedMaxY = box.bottom;
        return box;
      };

      if (!overlaps(ax, ay) && (item.focused || inBounds(ax, ay))) {
        const box = recordPlaced(ax, ay);
        results.push({
          id: item.id,
          visible: true,
          x: ax / safeK,
          y: ay / safeK,
          cardScale,
          screenFontSize,
          left: box.left,
          right: box.right,
          top: box.top,
          bottom: box.bottom,
        });
        continue;
      }

      const outDx = ax - cloudCx;
      const outDy = ay - cloudCy;
      const hasOutVec = Math.hypot(outDx, outDy) > 1e-3;
      const outAngle = hasOutVec ? Math.atan2(outDy, outDx) : 0;

      let bestCx = null;
      let bestCy = null;
      let bestCost = Infinity;

      for (let ring = 1; ring <= RINGS; ring++) {
        const frac = ring / RINGS;
        for (let s = 0; s < ANGLES; s++) {
          const angle = outAngle + (s / ANGLES) * Math.PI * 2;
          const dx = Math.cos(angle) * maxDispX * frac;
          const dy = Math.sin(angle) * maxDispY * frac;
          const cx = ax + dx;
          const cy = ay + dy;
          if (!item.focused && !inBounds(cx, cy)) continue;
          if (overlaps(cx, cy)) continue;

          const outPen = hasOutVec ? (1 - Math.cos(angle - outAngle)) * 0.16 : 0;
          let aspectPen = 0;
          if (placed.length >= 2) {
            const nextW = Math.max(placedMaxX, cx + hw) - Math.min(placedMinX, cx - hw);
            const nextH = Math.max(placedMaxY, cy + hh) - Math.min(placedMinY, cy - hh);
            if (nextH > nextW * 1.15) {
              aspectPen = (nextH / Math.max(1, nextW) - 1.15) * 0.45;
            }
          }
          const cost = (dx / maxDispX) ** 2 + 1.35 * (dy / maxDispY) ** 2 + outPen + aspectPen;
          if (cost < bestCost) {
            bestCost = cost;
            bestCx = cx;
            bestCy = cy;
          }
        }
      }

      if (bestCx !== null) {
        const box = recordPlaced(bestCx, bestCy);
        results.push({
          id: item.id,
          visible: true,
          x: bestCx / safeK,
          y: bestCy / safeK,
          cardScale,
          screenFontSize,
          left: box.left,
          right: box.right,
          top: box.top,
          bottom: box.bottom,
        });
      } else if (item.focused) {
        const box = recordPlaced(ax, ay);
        results.push({
          id: item.id,
          visible: true,
          x: Number(item.x) || 0,
          y: Number(item.y) || 0,
          cardScale,
          screenFontSize,
          left: box.left,
          right: box.right,
          top: box.top,
          bottom: box.bottom,
        });
      } else {
        results.push({
          id: item.id,
          visible: false,
          x: Number(item.x) || 0,
          y: Number(item.y) || 0,
          cardScale,
          screenFontSize,
        });
      }
    }

    return results;
  }
  // 2D 社区标签布局算法结束

  function positionCommunityLabels(k) {
    communityLabelZoom = k;
    communityLabelViewportW = W;
    communityLabelViewportH = H;
    const labelNodes = gCommunityLabels.selectAll('.community-label').nodes();
    if (!labelNodes.length) {
      setCommunityFilterHintsHidden(true);
      return;
    }
    const items = [];
    const elById = new Map();
    for (const el of labelNodes) {
      const d = el.__data__;
      const [width, height] = el.__labelSize || [60, 24];
      elById.set(d.id, el);
      items.push({
        id: d.id,
        x: d.x,
        y: d.y,
        n: d.n,
        fontSize: d.fontSize,
        width,
        height,
        focused: d.id === focusedCommunityId,
      });
    }
    const laidOut = layoutCommunityLabels2D(items, {
      k,
      viewportW: W,
      viewportH: H,
    });
    let visibleCount = 0;
    for (const res of laidOut) {
      const el = elById.get(res.id);
      if (!el) continue;
      if (!res.visible) {
        if (el.style.display !== 'none') el.style.display = 'none';
        continue;
      }
      visibleCount += 1;
      if (el.style.display !== '') el.style.display = '';
      el.setAttribute('transform', `translate(${res.x},${res.y})`);
      if (el.__labelScale !== res.cardScale) {
        el.firstElementChild.setAttribute('transform', `scale(${res.cardScale})`);
        el.__labelScale = res.cardScale;
      }
    }
    setCommunityFilterHintsHidden(!communityLabelsVisible() || visibleCount === 0);
  }

  // 画布上漂浮的标签用简称：剥掉括号英文与末尾「社区」，避免长串在聚类中心互相重叠
  function shortCommunityLabel(id) {
    const label = communityLabelMap.get(id) || id;
    const short = label.replace(/（[^）]*）/g, '').replace(/\s*社区\s*$/, '').trim();
    return short || label;
  }

  // 质心只统计当前「有效可见」节点（无筛选时全部；有筛选时取 visibleNodeIds），
  // 这样勾选具体社区 / 纵深 / Top N 后标签位置始终贴合实际可见聚类。
  function computeCommunityCentroids() {
    const acc = new Map();
    const hasFilter = hasActiveGraphFilter();
    for (const d of nodes) {
      if (!d.community || !isFloatingCommunityLabelId(d.community)) continue;
      if (hasFilter && !visibleNodeIds.has(d.id)) continue;
      let a = acc.get(d.community);
      if (!a) { a = { sx: 0, sy: 0, n: 0 }; acc.set(d.community, a); }
      a.sx += d.x; a.sy += d.y; a.n += 1;
    }
    const out = [];
    acc.forEach((a, id) => out.push({ id, x: a.sx / a.n, y: a.sy / a.n, n: a.n }));
    return out;
  }

  function hasVisibleFloatingCommunity() {
    if (!communityLabelsVisible()) return false;
    const hasFilter = hasActiveGraphFilter();
    for (const d of nodes) {
      if (!isFloatingCommunityLabelId(d.community)) continue;
      if (hasFilter && !visibleNodeIds.has(d.id)) continue;
      return true;
    }
    return false;
  }

  // 漂浮标签字号：2D / 3D 分开。2D 8–28px 便于分辨大小社区；3D 另叠加相机 scale，字号收窄为 8–16px
  const COMMUNITY_LABEL_FONT_MIN_2D = 8;
  const COMMUNITY_LABEL_FONT_MAX_2D = 28;
  const COMMUNITY_LABEL_FONT_MIN_3D = 8;
  const COMMUNITY_LABEL_FONT_MAX_3D = 16;

  function communityLabelSizeRange() {
    // 字号区间只看会漂浮的命名社区，排除「其他」兜底桶以免拉高上界
    const sizes = getSortedCommunities()
      .filter((c) => isFloatingCommunityLabelId(c.id))
      .map((c) => c.size || 0)
      .filter((n) => n > 0);
    if (!sizes.length) return { min: 1, max: 1 };
    return { min: Math.min(...sizes), max: Math.max(...sizes) };
  }

  function communityLabelFontSize(count, countMin, countMax, fontMin, fontMax) {
    const lo = fontMin != null ? fontMin : COMMUNITY_LABEL_FONT_MIN_2D;
    const hi = fontMax != null ? fontMax : COMMUNITY_LABEL_FONT_MAX_2D;
    const n = Math.max(0, Number(count) || 0);
    if (countMax <= countMin) {
      return (lo + hi) / 2;
    }
    const clamped = Math.max(countMin, Math.min(countMax, n));
    const t = (Math.sqrt(clamped) - Math.sqrt(countMin))
      / (Math.sqrt(countMax) - Math.sqrt(countMin));
    return lo + Math.max(0, Math.min(1, t)) * (hi - lo);
  }

  function communityLabelFontSize2D(count, countMin, countMax) {
    return communityLabelFontSize(
      count, countMin, countMax,
      COMMUNITY_LABEL_FONT_MIN_2D, COMMUNITY_LABEL_FONT_MAX_2D
    );
  }

  function communityLabelFontSize3D(count, countMin, countMax) {
    return communityLabelFontSize(
      count, countMin, countMax,
      COMMUNITY_LABEL_FONT_MIN_3D, COMMUNITY_LABEL_FONT_MAX_3D
    );
  }

  // 胶囊底色为社区色，文字色按底色亮度自适应（深色底白字 / 浅色底深色字）
  function communityLabelTextColor(bgHex) {
    const m = /^#?([0-9a-f]{6})$/i.exec(bgHex || '');
    if (!m) return 'rgba(255,255,255,0.95)';
    const n = parseInt(m[1], 16);
    const lum = 0.2126 * ((n >> 16) & 255) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255);
    return lum > 150 ? 'rgba(15,23,42,0.88)' : 'rgba(255,255,255,0.95)';
  }

  function updateCommunityLabels() {
    if (spatialViewMode !== '2d') {
      setCommunityFilterHintsHidden(!hasVisibleFloatingCommunity());
      return;
    }
    const show = communityLabelsVisible();
    const group = gCommunityLabels.node();
    const visibility = show ? '' : 'hidden';
    if (group.style.visibility !== visibility) group.style.visibility = visibility;
    const needsUpdate = show && (communityLabelRevision !== terrainRevision2D
      || communityLabelFocusId !== focusedCommunityId);
    const data = needsUpdate ? computeCommunityCentroids() : null;
    const hideFilterHint = !show || (data ? !data.length : !group.childElementCount);
    setCommunityFilterHintsHidden(hideFilterHint);
    if (!needsUpdate) {
      if (show && (communityLabelZoom !== edgeTransform.k
        || communityLabelViewportW !== W
        || communityLabelViewportH !== H)) {
        positionCommunityLabels(edgeTransform.k);
      }
      return;
    }
    communityLabelRevision = terrainRevision2D;
    communityLabelFocusId = focusedCommunityId;
    const sizeRange = communityLabelSizeRange();
    const sel = gCommunityLabels.selectAll('g.community-label')
      .data(data, d => d.id)
      .join(
        enter => {
          const g = enter.append('g').attr('class', 'community-label')
            .attr('role', 'button')
            .attr('tabindex', 0)
            .on('click', (ev, d) => {
              ev.stopPropagation();
              toggleCommunityFocus(d.id);
            })
            .on('keydown', (ev, d) => {
              if (ev.key !== 'Enter' && ev.key !== ' ') return;
              ev.preventDefault();
              ev.stopPropagation();
              if (!ev.repeat) toggleCommunityFocus(d.id);
            });
          const card = g.append('g').attr('class', 'community-label-card');
          card.append('rect').attr('class', 'community-label-bg');
          card.append('text')
            .attr('class', 'community-label-text')
            .attr('text-anchor', 'middle')
            .attr('dominant-baseline', 'central');
          return g;
        },
        update => update,
        exit => exit.remove()
      );
    sel.each(d => {
      const count = communityMetaMap.get(d.id)?.size ?? d.n;
      d.fontSize = communityLabelFontSize2D(count, sizeRange.min, sizeRange.max);
    })
      .attr('aria-label', d => communityLabelMap.get(d.id) || d.id)
      .attr('aria-pressed', d => String(d.id === focusedCommunityId));
    sel.select('text.community-label-text')
      .text(d => shortCommunityLabel(d.id))
      .style('font-size', d => d.fontSize + 'px')
      .attr('fill', d => communityLabelTextColor(communityColorMap.get(d.id)));
    sel.select('rect.community-label-bg')
      .attr('fill', d => communityColorMap.get(d.id) || COMMUNITY_COLORS[9])
      .attr('fill-opacity', 0.92);
    // 字号或文本变化时重测 bbox（拆成两趟：先集中读 getBBox，再集中写 rect 属性，避免 20 次交错重排）
    const pendingBBoxes = [];
    sel.each(function (d) {
      const textEl = this.querySelector('text.community-label-text');
      if (!textEl) return;
      const sizedKey = shortCommunityLabel(d.id) + '|' + d.fontSize.toFixed(2);
      if (this.__labelSizedKey === sizedKey) return;
      pendingBBoxes.push({
        gEl: this,
        textEl,
        rectEl: this.querySelector('rect.community-label-bg'),
        scale: d.fontSize / 13,
        sizedKey,
      });
    });
    const measuredBoxes = new Array(pendingBBoxes.length);
    for (let i = 0; i < pendingBBoxes.length; i++) {
      measuredBoxes[i] = pendingBBoxes[i].textEl.getBBox();
    }
    for (let i = 0; i < pendingBBoxes.length; i++) {
      const item = pendingBBoxes[i];
      const bb = measuredBoxes[i];
      if (item.rectEl && bb) {
        const padX = 9 * item.scale;
        const padY = 4.5 * item.scale;
        const h = bb.height + padY * 2;
        item.rectEl.setAttribute('x', bb.x - padX);
        item.rectEl.setAttribute('y', bb.y - padY);
        const w = bb.width + padX * 2;
        item.rectEl.setAttribute('width', w);
        item.rectEl.setAttribute('height', h);
        item.rectEl.setAttribute('rx', h / 2);
        item.gEl.__labelSize = [w, h];
      }
      item.gEl.__labelSizedKey = item.sizedKey;
    }
    positionCommunityLabels(edgeTransform.k);
  }

  let entered3dOnLoad = false;
  function enter3dOnLoadOnce() {
    if (entered3dOnLoad) return;
    entered3dOnLoad = true;
    try { requestSpatialViewMode('3d', { force: true }); }
    catch (err) { console.error('3D graph init failed on load:', err); }
  }

  function finishGraphRenderLoad() {
    finishLoading();
    if (spatialViewMode === '3d') {
      requestAnimationFrame(() => whenGraphViewportReady(enter3dOnLoadOnce));
    } else if (spatialViewMode === 'perspective' && perspectiveController) {
      const ok = syncPerspectivePresentation(true);
      if (ok === false) {
        spatialViewMode = '2d';
        try { localStorage.setItem(SPATIAL_VIEW_KEY, '2d'); } catch (_e) { /* ignore */ }
        updateViewModeButtons();
        updateGraphHint();
      } else {
        if (perspectiveStageEl) perspectiveStageEl.hidden = false;
        pauseSimulation2D();
        perspectiveController.syncViewport();
        perspectiveController.syncData(true);
        if (hasActiveGraphFilter() && visibleNodeIds.size > 0 && visibleNodeIds.size < nodes.length) {
          perspectiveController.frameNodes(visibleNodeIds);
        }
      }
    }
  }

  // 首屏力布局在下方 runStabilizedLayout2D() 就位后再 finishLoading。

  function getOpensourceFilterOptions() {
    let open = 0;
    let closed = 0;
    for (const n of nodes) {
      if (nodeIsOpenSource(n)) open += 1;
      else closed += 1;
    }
    return [
      { value: 'open', label: '已开源', color: OPENSOURCE_COLOR_OPEN, size: open },
      { value: 'closed', label: '未开源', color: OPENSOURCE_COLOR_CLOSED, size: closed },
    ];
  }

  function getFilterOptions() {
    if (colorMode === 'community') {
      return getSortedCommunities().map((community) => ({
        value: community.id,
        label: formatCommunityOptionLabel(community.id),
        color: communityColorMap.get(community.id) || COMMUNITY_COLORS[9]
      }));
    }
    if (colorMode === 'opensource') {
      return getOpensourceFilterOptions();
    }
    const counts = countNodesByColorMode();
    if (colorMode === 'health') {
      return HEALTH_FILTER_OPTIONS.map((o) => ({ ...o, size: counts.get(o.value) || 0 }));
    }
    return TYPE_FILTER_OPTIONS.map((o) => ({
      ...o,
      size: o.value === '__orphan__'
        ? nodes.filter((n) => n._degree <= 1).length
        : (counts.get(o.value) || 0),
    }));
  }

  function getColorModeLabel(mode) {
    if (mode === 'community') return '按社区';
    if (mode === 'opensource') return '按开源';
    if (mode === 'health') return '按健康度';
    return '按类型';
  }

  function updateDimensionFilterSummary() {
    const meta = FILTER_DIMENSION_META[colorMode] || FILTER_DIMENSION_META.community;
    const n = activeFilters.size;
    const text = n ? (n + ' ' + meta.unit) : '全部';
    if (filterDimensionLabel) filterDimensionLabel.textContent = getColorModeLabel(colorMode);
    if (filterDimensionCurrent) {
      filterDimensionCurrent.innerHTML = '<span>' + graphUiIconHtml(meta.icon) + '</span><span>' + text + '</span>';
    }
  }

  function renderFilterPanel() {
    if (filterToggle) filterToggle.title = '图谱筛选（当前' + getColorModeLabel(colorMode) + '）';
    if (filterPanelTitle) filterPanelTitle.innerHTML = graphUiIconHtml('search') + '<span>图谱筛选</span>';
    if (filterLabel) filterLabel.textContent = '筛选';
    if (filterSubtitle) filterSubtitle.textContent = '当前' + getColorModeLabel(colorMode) + '着色与筛选';
    if (filterModeTypeBtn) filterModeTypeBtn.classList.toggle('active', colorMode === 'type');
    if (filterModeCommunityBtn) filterModeCommunityBtn.classList.toggle('active', colorMode === 'community');
    if (filterModeOpensourceBtn) filterModeOpensourceBtn.classList.toggle('active', colorMode === 'opensource');
    if (filterModeHealthBtn) filterModeHealthBtn.classList.toggle('active', colorMode === 'health');
    updateDimensionFilterSummary();
    if (!filterPanelBody) return;
    const options = getFilterOptions();
    if (!options.length) {
      filterPanelBody.innerHTML = '<div class="filter-empty">当前暂无可筛选项</div>';
    } else {
      filterPanelBody.innerHTML = options.map(option => {
        const checked = activeFilters.has(option.value) ? ' checked' : '';
        const communityMeta = colorMode === 'community' ? communityMetaMap.get(option.value) : null;
        const size = communityMeta && communityMeta.size != null ? communityMeta.size : option.size;
        const countBadge = size != null
          ? '<span class="filter-count-badge">' + escapeHtml(String(size)) + '</span>'
          : '';
        return '<label class="filter-item">'
          + '<input type="checkbox" value="' + escapeHtml(option.value) + '"' + checked + ' /> '
          + '<span class="filter-dot" style="background:' + escapeHtml(option.color) + '"></span>'
          + '<span class="filter-item-label">' + escapeHtml(option.label) + '</span>'
          + countBadge
          + '</label>';
      }).join('');
    }

    filterPanelBody.querySelectorAll('input[type="checkbox"]').forEach(cb => {
      cb.addEventListener('change', () => {
        if (areFiltersLocked()) return;
        if (cb.checked) {
          activeFilters.add(cb.value);
        } else {
          activeFilters.delete(cb.value);
        }
        updateDimensionFilterSummary();
        applyFilters();
        updateFilterCount();
      });
    });
    requestAnimationFrame(syncOpenFilterPaneScrollbar);
  }

  function refreshNodeColors() {
    for (let i = 0; i < nodes.length; i++) {
      const d = nodes[i];
      const parts = d.__el && d.__el.__nodeParts;
      if (!parts) continue;
      const col = nodeColor(d);
      parts.glow.setAttribute('fill', col);
      parts.circle.setAttribute('fill', col);
      parts.circle.setAttribute('stroke', col);
    }
    if (graph3dView) graph3dView.refreshColors();
    if (perspectiveController && isPerspectiveView()) perspectiveController.syncData(false);
    renderLegend();
    renderFilterPanel();
    refreshMetaBadges();
  }

  function refreshMetaBadges() {
    if (pinnedNode && tooltip && !tooltip.classList.contains('hidden')) {
      tooltip.innerHTML = tooltipHtml(pinnedNode);
      window.RNGraphTooltip?.renderMath?.(tooltip);
    }
    if (sidebarNode && sidebar?.classList.contains('open') && sbMetaBadges) {
      sbMetaBadges.innerHTML = buildNodeMetaBadges(sidebarNode);
    }
  }

  function setColorMode(mode) {
    if (areFiltersLocked()) return;
    if (colorMode === mode) return;
    colorMode = mode;
    syncCommunityLabelsCheckbox();
    activeFilters.clear();
    focusedCommunityId = null;
    focusedType = null;
    focusedOpensource = null;
    focusedHealth = null;
    updateFilterCount();
    refreshNodeColors();
    applyFilters();
    if (isMagneticForCurrentView()) updateForces();
  }

  if (filterModeTypeBtn) filterModeTypeBtn.addEventListener('click', () => setColorMode('type'));
  if (filterModeCommunityBtn) filterModeCommunityBtn.addEventListener('click', () => setColorMode('community'));
  if (filterModeOpensourceBtn) filterModeOpensourceBtn.addEventListener('click', () => setColorMode('opensource'));
  if (filterModeHealthBtn) filterModeHealthBtn.addEventListener('click', () => setColorMode('health'));

  // 只为「正在参与力模拟」的节点/边写坐标：不在模拟里的成员位置根本不会变，
  // 重写属性等于白写。取值直接问 simulation，因此筛选子图、时序子集与全图三条
  // 路径共用同一口径，不需要各自维护一份成员表。
  function syncGraphDomFromSimulation(forceTerrain = false) {
    const simNodes = simulation.nodes();
    for (let i = 0; i < simNodes.length; i++) {
      const n = simNodes[i];
      if (n.__el) n.__el.setAttribute('transform', `translate(${n.x},${n.y})`);
    }
    // 边层按全量 edges 重绘（含被筛掉的暗边）：原先只更新力模拟子集内的边，
    // 一端被筛掉的边会留在旧坐标上，这里改为始终跟随两端当前位置。
    drawEdges();
    terrainRevision2D++;
    updateCommunityLabels();
    scheduleTerrain2D(forceTerrain);
  }

  let initialLayoutSettled = false;
  const initialSettledQueue = [];
  function onInitialLayoutSettled(fn) {
    if (initialLayoutSettled) requestAnimationFrame(fn);
    else initialSettledQueue.push(fn);
  }

  function finishSimulationLoad() {
    labelsSettled2D = true;
    initialLayoutSettled = true;
    while (initialSettledQueue.length) {
      const fn = initialSettledQueue.shift();
      try { fn(); } catch (_e) { /* ignore */ }
    }
    sync2DNodeLabels();
    if (perspectiveController && isPerspectiveView()) perspectiveController.syncData(true);
    if (!LOW_END_DEVICE && !(navigator.connection && navigator.connection.saveData)) {
      runWhenIdle(() => { ensureSummaries(); ensureCatalog(); }, 3000);
    }
    if (!pendingAutoFit2D) return;
    pendingAutoFit2D = false;
    if (userGestureZoom2D) return;
    whenGraphViewportReady(() => fitToScreen());
  }

  /** 极短 warmup 后开场：可见一次扩张并单调落稳（alpha 不再二次抬高）。
   *  reseed=true（刷新布局）走真随机；首屏不传 reseed，沿用已铺好的叶序种子。 */
  function runStabilizedLayout2D(options) {
    const opts = options || {};
    // 新一轮布局作废上一轮尚未跑完的分片（连点「刷新布局」不叠加 warmup）
    const myToken = ++warmupToken;
    pendingAutoFit2D = true;
    userGestureZoom2D = false;
    if (opts.reseed) randomizeNodePositions();
    simulation.stop();
    simulation.alphaTarget(0);
    for (const n of simulation.nodes()) {
      n.vx = 0;
      n.vy = 0;
    }
    // 分片 warmup 期间浏览器能出帧，若此时把「重铺后挤成一团」的状态画出来，
    // 用户会先看到一坨再跳到展开态。故只有未重铺（且非预计算初帧）才预先落 DOM，
    // 刷新布局的分片路径保留上一帧画面，等 startVisiblePhase() 再一次性切到展开起点。
    if (!opts.reseed && !opts.precomputed) syncGraphDomFromSimulation();

    const startVisiblePhase = () => {
      const preSettled = !!(opts.precomputed && !opts.reseed && precomputedResolved2D);
      // 导出期已完成防重叠的预计算布局无需重复解算与二次预热 tick，首帧直接落稳
      if (!preSettled) {
        resolveNodeOverlaps2D(simulation.nodes(), { maxPasses: 6 });
      }
      if (opts.precomputed) {
        // DOM transform 已在创建节点时按 precomputed 坐标写入；此处仅同步视口边画布与社区漂浮标签
        drawEdges();
        if (!preSettled) terrainRevision2D++;
        updateCommunityLabels();
        scheduleTerrain2D(true);
      } else {
        syncGraphDomFromSimulation();
      }
      // 首屏收遮罩 / 进入已保存的 3D 偏好都挂在这里，必须先于 3D 早退执行（?view=3d 直开时
      // is3DView() 已为真，否则遮罩永不消失）
      if (opts.onVisible) opts.onVisible();
      if (is3DView() || isPerspectiveView()) {
        if (preSettled) {
          initialLayoutSettled = true;
          while (initialSettledQueue.length) {
            const fn = initialSettledQueue.shift();
            try { fn(); } catch (_e) { /* ignore */ }
          }
        }
        return;
      }
      if (preSettled) {
        simulation.alpha(0);
        simulation.stop();
        pendingAutoFit2D = false;
        // 触屏首屏默认带连接数 Top N，优先围绕当前可见的核心子图居中缩放，避免外圈节点把可见集群缩成小岛。
        if (!hasActiveGraphFilter()) {
          whenGraphViewportReady(() => fitToScreen({ duration: 0 }));
        } else if (COARSE_POINTER && topDegreeIds && visibleNodeIds.size > 0) {
          whenGraphViewportReady(() => fitToVisibleNodes({ duration: 0 }));
        }
        finishSimulationLoad();
        return;
      }
      // 先把展开起点框进视口再开场：此前首屏在 end 之前没有任何 fit，
      // 叶序种子半径随规模增长（6k 节点 ≈ 790px），手机上几十秒内只看到被裁掉的中心。
      whenGraphViewportReady(() => fitToScreen({ duration: 0 }));
      simulation.restart();
    };

    if (FORCE_WARMUP_TICKS <= 0 || opts.precomputed) {
      simulation.alpha(opts.precomputed ? FORCE_PRECOMPUTED_ALPHA : 1);
      // 首屏是在顶层脚本里同步调到这里的：开场（fit 等）要等整段脚本的声明跑完，
      // 与分片 warmup 一样放到下一帧
      if (opts.async) requestAnimationFrame(() => { if (myToken === warmupToken) startVisiblePhase(); });
      else startVisiblePhase();
      return;
    }

    simulation.alpha(1);
    // 「刷新布局」用 rAF 分片，避免主线程卡顿；首屏可同步跑完。
    if (opts.async) {
      let i = 0;
      const step = () => {
        if (myToken !== warmupToken) return;   // 已被新一轮布局取消
        const sliceStart = performance.now();
        do {
          simulation.tick();
          i += 1;
        } while (i < FORCE_WARMUP_TICKS && performance.now() - sliceStart < FORCE_WARMUP_SLICE_MS);
        if (opts.onProgress) opts.onProgress(i, FORCE_WARMUP_TICKS);
        if (i < FORCE_WARMUP_TICKS) {
          requestAnimationFrame(step);
          return;
        }
        startVisiblePhase();
      };
      requestAnimationFrame(step);
      return;
    }

    for (let i = 0; i < FORCE_WARMUP_TICKS; i++) simulation.tick();
    startVisiblePhase();
  }

  function restartForceSimulation() {
    if (is3DView() && graph3dView) {
      graph3dView.restartSimulation();
      graph3dView.fitToScreen(350);
      return;
    }
    if (isPerspectiveView() && perspectiveController) {
      perspectiveSimActive = true;
      updateGraphViewport();
      // 对齐 2D / 3D 立体「刷新布局」：随机打散全部节点坐标并分片 warmup，期间与后续均由力模拟实时驱动 3D 地形重排落稳
      runStabilizedLayout2D({
        reseed: true,
        async: true,
        onProgress: () => {
          if (!isPerspectiveView() || !perspectiveSimActive) return;
          perspectiveController.syncData(true, { live: true });
        },
        onVisible: () => {
          if (!isPerspectiveView() || !perspectiveSimActive) return;
          perspectiveController.syncData(true, { live: true });
          simulation.restart();
        },
      });
      return;
    }
    labelsSettled2D = false;
    userZoomed2D = false;
    sync2DNodeLabels();   // labelsSettled2D 已复位 → 走全隐藏分支（display:none）
    updateGraphViewport();
    // 刷新布局：warmup 走按帧预算的分片，避免一次点击攒出秒级长任务（G0 实测最长 1.33s）。
    runStabilizedLayout2D({ reseed: true, async: true });
  }

  /* ── Tick ── */
  simulation.on('tick', () => {
    if (is3DView()) return;
    if (isPerspectiveView()) {
      if (perspectiveSimActive && perspectiveController) {
        perspectiveController.syncData(true, { live: true });
      }
      return;
    }
    syncGraphDomFromSimulation();
  });

  /* ── 布局稳定后标签渐显 ── */
  simulation.on('end', () => {
    resolveNodeOverlaps2D(simulation.nodes());
    if (isPerspectiveView()) {
      if (perspectiveSimActive) {
        perspectiveSimActive = false;
        syncGraphDomFromSimulation();
        if (perspectiveController) perspectiveController.syncData(true);
      }
      return;
    }
    syncGraphDomFromSimulation(true);
    if (timelineAnimating || is3DView()) return;   // 时序动画 / 3D 期间不触发整图标签渐显 / 自适应
    finishSimulationLoad();
  });

  // 首屏：种子就位后开场。warmup 同样走按帧预算的分片：同步跑 20 tick 在 6k 节点全图上
  // 是一个 3 s（手机 4× 节流下 ≈14 s）的长任务，遮罩停在 96% 且页面完全无响应。
  // 分片期间 loading 遮罩保持可见，由 onVisible 回调在开场时收掉。
  setLoadingProgress(96);
  // 触屏默认 Top N：先按筛选建力模拟子图，首屏 warmup 只跑子集
  if (hasActiveGraphFilter()) {
    applyFilters();
    updateFilterCount();
  }
  runStabilizedLayout2D({
    async: true,
    precomputed: !!precomputedLayout,
    onProgress: (done, total) => setLoadingProgress(96 + 3 * (done / total)),
    onVisible: () => whenGraphViewportReady(() => finishGraphRenderLoad()),
  });

  setTimeout(() => {
    if (simulation.alpha() > 0.01) return;
    finishSimulationLoad();
  }, 2200);

  const restartSimulationBtn = document.getElementById('restart-simulation');
  if (restartSimulationBtn) {
    restartSimulationBtn.addEventListener('click', () => {
      if (timelineAnimating) teardownTimelineMode();   // 先干净退出时序动画
      restartForceSimulation();                        // 再对整图重新随机布局
    });
  }

  /* ── Tooltip ── */
  const tooltip = document.getElementById('graph-tooltip');

  /* ── 移动端与混合触屏检测 ── */
  const isMobile = window.matchMedia('(hover: none) and (pointer: coarse)').matches;
  let lastPointerWasTouch = false;
  document.addEventListener('pointerdown', (ev) => {
    lastPointerWasTouch = ev.pointerType === 'touch';
  }, true);
  document.addEventListener('touchstart', () => {
    lastPointerWasTouch = true;
  }, { capture: true, passive: true });
  function isTouchInteraction(ev) {
    return isMobile || lastPointerWasTouch || Boolean(ev && (ev.pointerType === 'touch' || (ev.type && ev.type.indexOf('touch') === 0)));
  }

  /* ── 固定卡片状态（触屏点击节点后先展示漂浮卡片，点链接再跳详情）── */
  let pinnedNode = null;
  let sidebarNode = null;

  function tooltipSummary(raw) {
    return window.RNGraphTooltip?.formatTooltipSummary
      ? window.RNGraphTooltip.formatTooltipSummary(raw, 100)
      : (raw || '');
  }

  function tooltipHtml(d) {
    const info = d._info;
    const summary = tooltipSummary(info.summary);
    const detailUrl = pageUrlForNode(d);
    if (window.RNGraphTooltip?.buildNodeTooltipHtml) {
      return window.RNGraphTooltip.buildNodeTooltipHtml({
        type: d.type || '',
        typeColors: TYPE_COLOR,
        badgeColor: metaBadgeColor(d),
        communityLabel: d.community ? communityLabelMap.get(d.community) : '',
        communityColor: communityColorMap.get(d.community) || COMMUNITY_COLORS[9],
        title: info.title || d.label,
        summary,
        health: d,
        hasRepo: d.has_repo,
        linkHtml: `<a class="tt-link" href="${escapeHtml(detailUrl)}" target="_self">${escapeHtml(pageLinkLabelForNode(d))}</a>`
      });
    }
    return '';
  }

  let tooltipNode = null;
  let tooltipW = 0;
  let tooltipH = 0;
  let tooltipMoveRaf = 0;
  let tooltipPendingX = 0;
  let tooltipPendingY = 0;
  let tooltipHasCoords = false;
  function refreshTooltipContent() {
    tooltipW = 0;
    tooltipH = 0;
    tooltip.innerHTML = tooltipHtml(tooltipNode);
    window.RNGraphTooltip?.renderMath?.(tooltip);
    if (tooltipNode && !tooltip.classList.contains('hidden') && !tooltip.classList.contains('tt-pinned') && tooltipHasCoords) {
      applyTooltipPosition(tooltipPendingX, tooltipPendingY);
    }
  }
  function applyTooltipPosition(cx, cy) {
    if (!tooltipNode || tooltip.classList.contains('tt-pinned')) return;
    if (!Number.isFinite(cx) || !Number.isFinite(cy)) return;
    const inPersp = typeof isPerspectiveView === 'function' && isPerspectiveView();
    const offX = inPersp ? 22 : 14;
    const offY = inPersp ? -14 : -10;
    const x = cx + offX;
    const y = cy + offY;
    if (!tooltipW || !tooltipH) {
      tooltipW = tooltip.offsetWidth;
      tooltipH = tooltip.offsetHeight;
    }
    const left = Math.max(12, (x + tooltipW > window.innerWidth - 20 ? x - tooltipW - offX * 2 : x));
    const top = Math.max(12, (y + tooltipH > window.innerHeight - 20 ? y - tooltipH : y));
    tooltip.style.right = '';
    tooltip.style.bottom = '';
    tooltip.style.left = left + 'px';
    tooltip.style.top = top + 'px';
    tooltip.style.transform = '';
    tooltip.classList.remove('hidden');
  }
  function showTooltip(ev, d, pinned) {
    if (!d) return;
    const shouldPin = Boolean(pinned || isTouchInteraction(ev));
    if (!shouldPin) {
      const hasEventCoords = Boolean(ev && Number.isFinite(ev.clientX) && Number.isFinite(ev.clientY));
      if (!hasEventCoords && !tooltipHasCoords) return;
      // 同一节点持续悬停 / 移动时不重绘并保留坐标，防止 3D 地形/立体每次指针移动都闪回左上角
      if (tooltipNode === d && !tooltip.classList.contains('tt-pinned')) {
        if (hasEventCoords) moveTooltip(ev);
        return;
      }
    }
    const needsPositionBeforeReveal = tooltip.classList.contains('hidden') || tooltip.classList.contains('tt-pinned') || !tooltip.style.left || !tooltip.style.top;
    tooltipNode = d;
    ensureSummaries();
    if (shouldPin) {
      if (tooltipMoveRaf) { cancelAnimationFrame(tooltipMoveRaf); tooltipMoveRaf = 0; }
      tooltipHasCoords = false;
      refreshTooltipContent();
      tooltip.classList.add('tt-pinned');
      tooltip.style.left = '';
      tooltip.style.top = '';
      tooltip.style.width = '';
      tooltip.style.transform = '';
      tooltip.style.right = '20px';
      tooltip.style.bottom = 'calc(84px + env(safe-area-inset-bottom, 0px))';
      pinnedNode = d;
      tooltip.classList.remove('hidden');
    } else {
      tooltip.classList.remove('tt-pinned');
      tooltip.style.right = '';
      tooltip.style.bottom = '';
      tooltip.style.width = '';
      tooltip.style.transform = '';
      // 首次显示或刚从固定态切回悬停态时保持 hidden，等 rAF 写入 left/top 后再显示，避免在 (0, 0) 闪现
      if (needsPositionBeforeReveal) tooltip.classList.add('hidden');
      refreshTooltipContent();
      if (ev && Number.isFinite(ev.clientX) && Number.isFinite(ev.clientY)) {
        moveTooltip(ev);
      } else if (tooltipHasCoords) {
        applyTooltipPosition(tooltipPendingX, tooltipPendingY);
      }
    }
  }

  function moveTooltip(ev) {
    if (!ev || !Number.isFinite(ev.clientX) || !Number.isFinite(ev.clientY)) return;
    tooltipPendingX = ev.clientX;
    tooltipPendingY = ev.clientY;
    tooltipHasCoords = true;
    if (tooltipMoveRaf) return;
    // rAF 合并定位，避免 mouseover 刚写完节点 class 后立即同步读 offsetWidth 触发 28k SVG 全树重排
    tooltipMoveRaf = requestAnimationFrame(() => {
      tooltipMoveRaf = 0;
      applyTooltipPosition(tooltipPendingX, tooltipPendingY);
    });
  }

  function hideTooltip() {
    tooltipNode = null;
    tooltipW = 0;
    tooltipH = 0;
    tooltipHasCoords = false;
    if (tooltipMoveRaf) { cancelAnimationFrame(tooltipMoveRaf); tooltipMoveRaf = 0; }
    tooltip.classList.add('hidden');
    tooltip.classList.remove('tt-pinned');
    tooltip.style.right = '';
    tooltip.style.bottom = '';
  }

  // 移动端 tooltip 内链接点击：先跳转，再关闭 tooltip（避免 pointer-events: none 中断导航）
  tooltip.addEventListener('click', ev => {
    const link = ev.target.closest && ev.target.closest('.tt-link');
    if (link) {
      const href = link.getAttribute('href');
      if (href) {
        // 先导航
        window.location.href = href;
        // 然后异步关闭 tooltip（确保导航已开始）
        setTimeout(() => {
          hideTooltip();
          clearNodeNeighborHighlight();
        }, 100);
      }
    }
  });

  function escapeHtml(s) {
    return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
  }

  const NOTEBOOK_SITE_PREFIXES = [
    'imchong.github.io/Robot_Learning_Paper_Notebooks/papers/',
    'imchong.github.io/Humanoid_Robot_Learning_Paper_Notebooks/papers/',
  ];

  function normalizeSourceLinkEntry(entry) {
    if (entry == null) return { label: '', url: '' };
    if (typeof entry === 'string') return { label: entry, url: entry };
    return {
      label: String((entry && entry.label) || (entry && entry.url) || ''),
      url: String((entry && entry.url) || '')
    };
  }

  function isPaperNotebookHtmlUrl(url) {
    if (!url) return false;
    const base = String(url).split('#')[0].split('?')[0];
    return NOTEBOOK_SITE_PREFIXES.some((prefix) => base.includes(prefix)) && /\.html$/i.test(base);
  }

  function cleanPaperNotebookLabel(label, url, fallbackTitle) {
    let text = String(label || '').trim();
    text = text.replace(/^机器人论文阅读笔记[:：]\s*/u, '');
    text = text.replace(/^[深读笔记论]+[:：<\s]+/u, '').replace(/[<>]+$/g, '').trim();
    if (!text || text.length < 3) {
      const stem = decodeURIComponent(String(url).split('/').pop().replace(/\.html$/i, ''));
      text = stem.replace(/__+/g, ': ').replace(/[_-]+/g, ' ').trim();
    }
    if (!text && fallbackTitle) text = String(fallbackTitle);
    return text || '论文阅读笔记';
  }

  function collectPaperNotebookLinks(item) {
    if (!item) return [];
    const seen = new Set();
    const out = [];
    function push(url, label) {
      if (!isPaperNotebookHtmlUrl(url) || !isSafeUrl(url)) return;
      const key = String(url).split('#')[0].split('?')[0];
      if (seen.has(key)) return;
      seen.add(key);
      out.push({ url: key, label: cleanPaperNotebookLabel(label, key, item.title) });
    }
    const mapped = item.paper_notebook_links;
    if (Array.isArray(mapped)) {
      mapped.forEach(entry => {
        const norm = normalizeSourceLinkEntry(entry);
        push(norm.url, norm.label);
      });
    }
    (item.source_links || []).forEach(entry => {
      const norm = normalizeSourceLinkEntry(entry);
      push(norm.url, norm.label);
    });
    // 正文扫描已移到导出期（collect_paper_notebook_links），结果就在 paper_notebook_links 里；
    // 侧栏数据不含 content_markdown，这里不再重复扫描。
    return out.slice(0, 6);
  }

  function isSafeUrl(url) {
    if (!url || (typeof url !== 'string' && typeof url !== 'number')) return false;
    // eslint-disable-next-line no-control-regex
  let s = String(url).replace(/[\x00-\x1F\x7F-\x9F]/g, '').trim();
    s = s.replace(/&#x([0-9a-f]+);?/gi, (_, hex) => String.fromCharCode(parseInt(hex, 16)))
         .replace(/&#([0-9]+);?/g, (_, dec) => String.fromCharCode(parseInt(dec, 10)))
         .replace(/&colon;?/gi, ':');
    if (/^\/\//.test(s)) return false;
    if (/^(?:https?|mailto|tel):/i.test(s)) return true;
    if (/:/i.test(s)) return false;
    return true;
  }

  /* ── 悬停高亮 ── */
  const neighborSet = new Set();
  // 选中态（侧边栏打开）下允许悬停浮窗的节点：选中节点 + 直连邻居；非选中态为 null
  let sidebarFocusIds = null;
  let sidebarSecondaryIds = null;
  /** 侧栏聚焦时的淡化系数：选中节点与直连邻居 1、二跳 0.4、其余 0.05；未聚焦为 1 */
  function sidebarDimFactorOf(n) {
    if (!sidebarFocusIds) return 1;
    if (sidebarFocusIds.has(n.id)) return 1;
    return sidebarSecondaryIds && sidebarSecondaryIds.has(n.id) ? 0.4 : 0.05;
  }

  function buildNeighborSet(d) {
    neighborSet.clear();
    neighborSet.add(d.id);
    const adj = adjacency2D.get(d.id);
    if (adj) adj.forEach(id => neighborSet.add(id));
  }

  function hasActiveGraphFilter() {
    return topDegreeIds !== null || topRecencyIds !== null
      || activeFilters.size > 0 || searchQuery.length > 0
      || focusedCommunityId || focusedType || focusedOpensource || focusedHealth !== null
      || activeInstitutions.size > 0 || currentDepth !== 'all';
  }

  function edgeNodeId(endpoint) {
    return typeof endpoint === 'object' ? endpoint.id : endpoint;
  }

  /** 悬停/聚焦高亮：筛选态下与灰色节点相连的边不参与高亮 */
  function edgeHighlightsWithNode(e, nodeId) {
    const s = edgeNodeId(e.source);
    const t = edgeNodeId(e.target);
    if (s !== nodeId && t !== nodeId) return false;
    if (!hasActiveGraphFilter()) return true;
    return visibleNodeIds.has(s) && visibleNodeIds.has(t);
  }

  /** 时序动画中悬停已显现节点：邻居点亮 + 当前节点连线高亮（未显现节点 pointer-events 已关） */
  function applyTimelineHoverHighlight(d) {
    buildNeighborSet(d);
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      const parts = n.__el && n.__el.__nodeParts;
      if (!parts) continue;
      const dim = recencyDimOf(n);
      const fo = !timelineRevealedIds.has(n.id) ? 0 : (neighborSet.has(n.id) ? 1 : 0.15) * dim;
      const go = (n.id === d.id) ? 0.18 * dim : 0;
      if (n._vCircleFillOp !== fo) { n._vCircleFillOp = fo; parts.circle.setAttribute('fill-opacity', fo); }
      if (n._vGlowOp !== go) { n._vGlowOp = go; parts.glow.setAttribute('fill-opacity', go); }
    }
    setEdgePaintMode('hover', d.id, nodeColor(d));
  }

  function clearTimelineHoverHighlight() {
    renderTimelineStatic();
    updateTimelineLinks();
  }

  function handleNodeEnter2D(ev, d) {
    // 触屏轻触会先派发兼容鼠标事件：mouseenter 在此把浮窗钉住，随后的 click 看到
    // pinnedNode === d 又把它关掉 → 「先显后隐，第二下才生效」。触屏与已固定卡片均跳过 hover。
    if (isTouchInteraction(ev) || pinnedNode) return;
    if (timelineAnimating) {
      if (!timelineRevealedIds.has(d.id)) return;
      if (sidebarFocusIds) {
        if (sidebarFocusIds.has(d.id)) showTooltip(ev, d);
        return;
      }
      applyTimelineHoverHighlight(d);
      showTooltip(ev, d);
      return;
    }
    // V21 修复：如果当前已经点击聚焦了某个节点（侧边栏打开），跳过 hover 高亮逻辑；
    // 但选中节点及其直连邻居仍可悬停显示浮窗卡片
    if (sidebarFocusIds) {
      if (sidebarFocusIds.has(d.id)) showTooltip(ev, d);
      return;
    }
    // 筛选态下灰色节点不响应悬停（pointer-events 已关，此处作兜底）
    if (hasActiveGraphFilter() && !visibleNodeIds.has(d.id)) return;

    buildNeighborSet(d);
    if (fastFocusAllowed() && !focusAttrDirty) {
      clearFastFocusClasses();
      if (d.__el) {
        d.__el.classList.add('is-glow');
        fastGlowEl = d.__el;
      }
      neighborSet.forEach(nid => {
        const n = nodeById2D.get(nid);
        if (n && n.__el) {
          n.__el.classList.add('is-hi-1');
          fastHi1.push(n.__el);
        }
      });
      gNodesEl.classList.add('is-dim-hover');
    } else {
      clearFastFocusClasses();
      focusAttrDirty = true;
      const hasFilter = hasActiveGraphFilter();
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const parts = n.__el && n.__el.__nodeParts;
        if (!parts) continue;
        const dim = recencyDimOf(n);
        const fo = (hasFilter && !visibleNodeIds.has(n.id))
          ? 0.06
          : (neighborSet.has(n.id) ? 1 : 0.15) * dim;
        const go = n.id === d.id ? 0.18 * dim : 0;
        if (n._vCircleFillOp !== fo) {
          n._vCircleFillOp = fo;
          parts.circle.setAttribute('fill-opacity', fo);
        }
        if (n._vGlowOp !== go) {
          n._vGlowOp = go;
          parts.glow.setAttribute('fill-opacity', go);
        }
      }
    }
    setEdgePaintMode('hover', d.id, nodeColor(d));
    showTooltip(ev, d);
  }

  function handleNodeLeave2D() {
    if (isTouchInteraction() || pinnedNode) return;
    if (timelineAnimating) {
      if (sidebarFocusIds) {
        if (!isMobile || !pinnedNode) hideTooltip();
        return;
      }
      clearTimelineHoverHighlight();
      if (!isMobile || !pinnedNode) hideTooltip();
      return;
    }
    if (sidebarFocusIds) {
      if (!isMobile || !pinnedNode) hideTooltip();
      return;
    }
    if (!focusAttrDirty && gNodesEl.classList.contains('is-dim-hover')) {
      clearFastFocusClasses();
      setEdgePaintMode('filter');
    } else {
      restoreFilterAppearance();
    }
    if (!isMobile || !pinnedNode) {
      hideTooltip();
    }
  }
  let hoveredNodeG = null;
  gNodesEl.addEventListener('mouseover', ev => {
    if (isTouchInteraction(ev) || pinnedNode) return;
    const g = ev.target && ev.target.closest ? ev.target.closest('.node-g') : null;
    if (!g || g === hoveredNodeG) return;
    hoveredNodeG = g;
    if (g.__data__) handleNodeEnter2D(ev, g.__data__);
  });
  gNodesEl.addEventListener('mousemove', ev => {
    if (!hoveredNodeG || isTouchInteraction(ev) || pinnedNode) return;
    moveTooltip(ev);
  });
  gNodesEl.addEventListener('mouseout', ev => {
    if (!hoveredNodeG) return;
    const rel = ev.relatedTarget && ev.relatedTarget.closest ? ev.relatedTarget.closest('.node-g') : null;
    if (rel === hoveredNodeG) return;
    hoveredNodeG = null;
    if (!rel) handleNodeLeave2D();
  });

  /* ── 节点计数 ── */
  function updateCount(visible) {
    document.getElementById('graph-node-count').textContent =
      `${visible} / ${nodes.length} 节点 · ${edges.length} 边`;
  }
  updateCount(hasActiveGraphFilter() ? visibleNodeIds.size : nodes.length);   // 触屏默认 Top N 已先筛过

  /* ── 点击背景：关闭面板 ── */
  document.addEventListener('click', ev => {
    const onLink    = ev.target.closest && ev.target.closest('.tt-link');
    const onPanel   = ev.target.closest && ev.target.closest('#physics-panel');
    const onToggle  = ev.target.closest && ev.target.closest('#physics-toggle');
    const onFilterPanel = ev.target.closest && ev.target.closest('#filter-panel');
    const onFilterScrim = ev.target.closest && ev.target.closest('#filter-panel-scrim');
    const onFilterToggle = ev.target.closest && ev.target.closest('#filter-toggle');
    const onLegendPanel = ev.target.closest && ev.target.closest('#graph-legend');
    const onLegendFab = ev.target.closest && ev.target.closest('#graph-legend-fab');
    const onLegendScrim = ev.target.closest && ev.target.closest('#graph-legend-scrim');
    if (onLink) return; // 点击卡片内链接：不处理（让它跳转）
    if (!onPanel && !onToggle) {
      const panel = document.getElementById('physics-panel');
      if (panel && !panel.hidden) panel.hidden = true;
    }
    if (!onFilterPanel && !onFilterToggle && !onFilterScrim) {
      const fpanel = document.getElementById('filter-panel');
      if (fpanel && !fpanel.hidden) setFilterPanelOpen(false);
    }
    if (legendDrawerOpen && !onLegendPanel && !onLegendFab && !onLegendScrim) {
      closeLegendDrawer();
    }
  });
  document.addEventListener('keydown', ev => {
    if (ev.key === 'Escape') {
      document.getElementById('physics-panel').hidden = true;
      setFilterPanelOpen(false);
      closeLegendDrawer();
      if (pinnedNode) {
        dismissMobilePinnedTooltip();
      }
    }
  });

  /* ── 筛选面板尺寸（可拖拽缩放，尺寸写入 localStorage）── */
  const FILTER_PANEL_SIZE_KEY = 'graph-filter-panel-size';
  const FILTER_PANEL_DEFAULT_WIDTH = 450;
  const FILTER_PANEL_DEFAULT_HEIGHT_CAP = 680;
  const FILTER_PANEL_MIN_SIZE = { width: 280, height: 280 };

  function getFilterPanelDefaultSize() {
    const max = getFilterPanelMaxSize();
    return {
      width: FILTER_PANEL_DEFAULT_WIDTH,
      height: Math.min(FILTER_PANEL_DEFAULT_HEIGHT_CAP, max.height)
    };
  }

  function isFilterPanelResizeEnabled() {
    return !window.matchMedia('(max-width: 768px)').matches;
  }

  function getFilterPanelMaxSize() {
    const panelTop = 12;
    const panelLeft = 20;
    const canvasTop = 58 + 46;
    return {
      width: Math.max(FILTER_PANEL_MIN_SIZE.width, window.innerWidth - panelLeft - 24),
      height: Math.max(FILTER_PANEL_MIN_SIZE.height, window.innerHeight - canvasTop - panelTop - 12)
    };
  }

  function clampFilterPanelSize(width, height) {
    const max = getFilterPanelMaxSize();
    return {
      width: Math.round(Math.min(max.width, Math.max(FILTER_PANEL_MIN_SIZE.width, width))),
      height: Math.round(Math.min(max.height, Math.max(FILTER_PANEL_MIN_SIZE.height, height)))
    };
  }

  function loadFilterPanelSize() {
    if (!isFilterPanelResizeEnabled()) {
      return getFilterPanelDefaultSize();
    }
    try {
      const raw = localStorage.getItem(FILTER_PANEL_SIZE_KEY);
      if (!raw) return getFilterPanelDefaultSize();
      const parsed = JSON.parse(raw);
      const defaults = getFilterPanelDefaultSize();
      return clampFilterPanelSize(
        parsed.width ?? defaults.width,
        parsed.height ?? defaults.height
      );
    } catch {
      return getFilterPanelDefaultSize();
    }
  }

  function saveFilterPanelSize(width, height) {
    if (!isFilterPanelResizeEnabled()) return;
    try {
      localStorage.setItem(FILTER_PANEL_SIZE_KEY, JSON.stringify({ width, height }));
    } catch { /* ignore */ }
  }

  function clearFilterPanelInlineSize() {
    if (!filterPanel) return;
    filterPanel.style.width = '';
    filterPanel.style.height = '';
  }

  function applyFilterPanelSize(width, height) {
    if (!filterPanel || !isFilterPanelResizeEnabled()) return;
    const size = clampFilterPanelSize(width, height);
    filterPanel.style.width = size.width + 'px';
    filterPanel.style.height = size.height + 'px';
    return size;
  }

  function syncFilterPanelSizeMode() {
    if (!filterPanel) return;
    if (!isFilterPanelResizeEnabled()) {
      clearFilterPanelInlineSize();
      endFilterPanelResize();
      return;
    }
    const size = loadFilterPanelSize();
    applyFilterPanelSize(size.width, size.height);
  }

  let filterPanelResize = null;

  function startFilterPanelResize(edge, event) {
    if (!isFilterPanelResizeEnabled() || !filterPanel) return;
    const rect = filterPanel.getBoundingClientRect();
    filterPanelResize = {
      edge,
      startX: event.clientX,
      startY: event.clientY,
      startW: rect.width,
      startH: rect.height
    };
    document.addEventListener('mousemove', onFilterPanelResizeMove);
    document.addEventListener('mouseup', endFilterPanelResize);
    document.body.classList.add('filter-panel-resizing');
  }

  function onFilterPanelResizeMove(event) {
    if (!filterPanelResize) return;
    const dx = event.clientX - filterPanelResize.startX;
    const dy = event.clientY - filterPanelResize.startY;
    let w = filterPanelResize.startW;
    let h = filterPanelResize.startH;
    const edge = filterPanelResize.edge;
    if (edge.includes('e')) w += dx;
    if (edge.includes('s')) h += dy;
    const size = applyFilterPanelSize(w, h);
    const cursor = edge === 'e' ? 'ew-resize' : edge === 's' ? 'ns-resize' : 'nwse-resize';
    document.body.style.cursor = cursor;
    if (size) {
      filterPanelResize.liveW = size.width;
      filterPanelResize.liveH = size.height;
    }
  }

  function endFilterPanelResize() {
    if (!filterPanelResize) return;
    if (filterPanelResize.liveW != null && filterPanelResize.liveH != null) {
      saveFilterPanelSize(filterPanelResize.liveW, filterPanelResize.liveH);
    }
    filterPanelResize = null;
    document.removeEventListener('mousemove', onFilterPanelResizeMove);
    document.removeEventListener('mouseup', endFilterPanelResize);
    document.body.classList.remove('filter-panel-resizing');
    document.body.style.cursor = '';
    requestAnimationFrame(syncOpenFilterPaneScrollbar);
  }

  (function initFilterPanelSize() {
    if (!filterPanel) return;
    syncFilterPanelSizeMode();
    filterPanel.querySelectorAll('.filter-resize-handle').forEach(handle => {
      handle.addEventListener('mousedown', ev => {
        ev.preventDefault();
        ev.stopPropagation();
        const edge = handle.classList.contains('filter-resize-se') ? 'se'
          : handle.classList.contains('filter-resize-s') ? 's' : 'e';
        startFilterPanelResize(edge, ev);
      });
    });
    window.addEventListener('resize', () => {
      syncFilterPanelSizeMode();
      if (filterPanel && !filterPanel.hidden) {
        setFilterPanelOpen(true);
      }
    });
  })();

  /* ── 筛选面板开关 ── */
  filterToggle.addEventListener('click', () => {
    if (areFiltersLocked()) return;
    setFilterPanelOpen(filterPanel.hidden);
  });

  function toggleCommunityFocus(cid) {
    if (areFiltersLocked() || colorMode !== 'community' || !cid) return;
    focusedCommunityId = focusedCommunityId === cid ? null : cid;
    renderLegend();
    renderFilterPanel();
    applyFilters();
    updateFilterCount();
    syncGraphUrlParams();
  }

  // V17: 社区高亮功能 / V22: 扩展支持类型与健康度筛选 / 开源筛选
  graphLegend.addEventListener('click', (ev) => {
    if (areFiltersLocked()) return;
    const row = ev.target.closest('.legend-row');
    if (!row) return;

    const cid = row.getAttribute('data-community-id');
    const type = row.getAttribute('data-type');
    const opensource = row.getAttribute('data-opensource');
    const health = row.getAttribute('data-health');

    if (cid) {
      toggleCommunityFocus(cid);
      return;
    }
    if (type) {
      focusedType = (focusedType === type) ? null : type;
    } else if (opensource) {
      focusedOpensource = (focusedOpensource === opensource) ? null : opensource;
    } else if (health !== null) {
      focusedHealth = (focusedHealth === health) ? null : health;
    } else {
      return;
    }
    renderLegend();
    renderFilterPanel();
    applyFilters();
    updateFilterCount();
    if (typeof syncGraphUrlParams === 'function') syncGraphUrlParams();
  });
  document.getElementById('filter-close').addEventListener('click', (ev) => {
    ev.stopPropagation();
    setFilterPanelOpen(false);
  });
  document.getElementById('filter-clear').addEventListener('click', () => {
    if (areFiltersLocked()) return;
    activeFilters.clear();
    activeInstitutions.clear();
    topDegreeLimit = totalNodeCount;
    topDegreeIds = null;
    initDegreeTopSlider();
    resetRecencyTopFilter();
    // 图例聚焦（社区 / 类型 / 开源 / 健康度，含 ?community= 入口）与搜索词也是筛选条件
    // （hasActiveGraphFilter 计入），此前不清 → 图仍淡化、子图仍生效而徽标显示无筛选
    focusedCommunityId = null;
    focusedType = null;
    focusedOpensource = null;
    focusedHealth = null;
    searchQuery = '';
    if (searchInputEl) searchInputEl.value = '';
    renderLegend();
    renderFilterPanel();
    renderInstitutionFilterSection();
    setActiveTopic('all');
  });
  renderFilterPanel();

  /* ── checkbox 筛选 ── */
  function updateFilterCount() {
    const count = activeFilters.size + activeInstitutions.size
      + (topDegreeIds ? 1 : 0)
      + (topRecencyIds ? 1 : 0)
      + (currentDepth && currentDepth !== 'all' ? 1 : 0)
      + ((focusedCommunityId || focusedType || focusedOpensource || focusedHealth !== null) ? 1 : 0)
      + (searchQuery ? 1 : 0);
    const countEl = document.getElementById('filter-count');
    countEl.textContent = count > 0 ? String(count) : '';
    countEl.hidden = count === 0;
  }

  /* ── 搜索（防抖合并连续键入并避开 IME 组字期，输入清空时立即恢复）── */
  let graphSearchTimer = 0;
  let graphSearchComposing = false;
  const graphSearchInputEl = document.getElementById('graph-search');
  const GRAPH_SEARCH_DEBOUNCE_MS = LOW_END_DEVICE ? 260 : 180;
  function scheduleGraphSearch() {
    if (graphSearchComposing) return;
    const nextQ = graphSearchInputEl.value.trim().toLowerCase();
    if (graphSearchTimer) {
      clearTimeout(graphSearchTimer);
      graphSearchTimer = 0;
    }
    const runSearch = () => {
      graphSearchTimer = 0;
      if (searchQuery === nextQ) return;
      searchQuery = nextQ;
      applyFilters();
      updateFilterCount();
    };
    if (!nextQ) {
      runSearch();
      return;
    }
    graphSearchTimer = setTimeout(runSearch, GRAPH_SEARCH_DEBOUNCE_MS);
  }
  graphSearchInputEl.addEventListener('compositionstart', () => { graphSearchComposing = true; });
  graphSearchInputEl.addEventListener('compositionend', () => { graphSearchComposing = false; scheduleGraphSearch(); });
  graphSearchInputEl.addEventListener('input', ev => {
    if (ev && ev.isComposing) return;
    scheduleGraphSearch();
  });

  /* ── 路线视图切换（已合入筛选面板内 <details> 区块）── */
  const topicChipsEl = document.getElementById('filter-depth-chips');
  const topicCurrentEl = document.getElementById('filter-depth-current');
  /* chip 列表按 DEPTH_ORDER 渲染（含主路线与全部纵深），与 depth-filters.js 单一事实源同步 */
  function renderDepthChips() {
    if (!topicChipsEl) return;
    topicChipsEl.insertAdjacentHTML('beforeend', window.RNDepthFilters.DEPTH_ORDER.map(key => {
      const meta = DEPTH_META[key] || {};
      const label = escapeHtml(meta.label || key);
      const iconHtml = (window.RNIcons && window.RNIcons.depthSvg)
        ? window.RNIcons.depthSvg(key, meta.icon)
        : '';
      return '<button class="filter-depth-chip" type="button" data-depth="' + escapeHtml(key)
        + '" title="' + label + '"><span>' + iconHtml + '</span><span>'
        + label + '</span></button>';
    }).join(''));
  }
  renderDepthChips();
  function setActiveTopic(topic) {
    currentDepth = topic || 'all';
    let activeBtn = null;
    if (topicChipsEl) {
      topicChipsEl.querySelectorAll('.filter-depth-chip').forEach(btn => {
        const on = btn.getAttribute('data-depth') === currentDepth;
        btn.classList.toggle('is-active', on);
        if (on) activeBtn = btn;
      });
    }
    if (topicCurrentEl && activeBtn) topicCurrentEl.innerHTML = activeBtn.innerHTML;
    setRouteOrder(currentDepth === 'all' ? null
      : nodeById2D.get((DEPTH_META[currentDepth] || {}).wikiPath));
    updateTopicIntroBanner();
    applyFilters();
    syncRouteBadges();
    updateFilterCount();
    if (currentDepth !== 'all') fitToVisibleNodes();
    else fitToScreen();
  }
  if (topicChipsEl) {
    topicChipsEl.addEventListener('click', ev => {
      if (areFiltersLocked()) return;
      const btn = ev.target.closest('.filter-depth-chip');
      if (!btn) return;
      setActiveTopic(btn.getAttribute('data-depth'));
    });
  }

  function nodeMatchesCurrentFilter(d) {
    if (focusedCommunityId) return d.community === focusedCommunityId;
    if (focusedType) return d.type === focusedType;
    if (focusedOpensource) return nodeOpensourceKey(d) === focusedOpensource;
    if (focusedHealth !== null) return String(d.health_score != null ? d.health_score : 0) === focusedHealth;
    if (!activeFilters.size) return true;
    if (colorMode === 'community') {
      return activeFilters.has(d.community);
    }
    if (colorMode === 'opensource') {
      return activeFilters.has(nodeOpensourceKey(d));
    }
    if (colorMode === 'health') {
      return activeFilters.has(String(d.health_score != null ? d.health_score : 0));
    }
    return activeFilters.has(d.type) || (activeFilters.has('__orphan__') && d._degree <= 1);
  }

  function nodeMatchesSearch(d) {
    if (!searchQuery) return true;
    return d._searchLower.includes(searchQuery);
  }

  function nodePartsOf(el) {
    let parts = el.__nodeParts;
    if (!parts) {
      parts = el.__nodeParts = {
        glow: el.querySelector('.node-glow'),
        circle: el.querySelector('.node-circle'),
        label: el.querySelector('.node-label'),
      };
    }
    return parts;
  }

  function restoreFilterAppearance() {
    clearFastFocusClasses();
    focusAttrDirty = false;
    for (let i = 0; i < nodes.length; i++) {
      const d = nodes[i];
      const el = d.__el;
      if (!el) continue;
      const parts = nodePartsOf(el);
      const ok = d.__filterOk !== false;
      const hub = !!d.__filterHub;
      const dim = recencyDimOf(d);
      if (el.style.opacity !== '') el.style.opacity = '';
      const go = hub && ok ? 0.28 * dim : 0;
      const fo = ok ? dim : 0.06;
      const so = ok ? (hub ? 0.85 : 0.35) * dim : 0.05;
      if (d._vGlowOp !== go) { d._vGlowOp = go; parts.glow.setAttribute('fill-opacity', go); }
      if (d._vCircleFillOp !== fo) { d._vCircleFillOp = fo; parts.circle.setAttribute('fill-opacity', fo); }
      if (d._vCircleStrokeOp !== so) { d._vCircleStrokeOp = so; parts.circle.setAttribute('stroke-opacity', so); }
    }
    setEdgePaintMode('filter');
  }

  function applyFilters() {
    if (timelineAnimating) return;
    clearFastFocusClasses();
    focusAttrDirty = false;
    const hasFilter = hasActiveGraphFilter();
    visibleNodeIds.clear();
    let visible = 0;
    let membershipChanged = false;

    for (let i = 0; i < nodes.length; i++) {
      const d = nodes[i];
      const el = d.__el;
      const ok = nodeMatchesDegreeTop(d) && nodeMatchesRecencyTop(d)
        && nodeMatchesCurrentFilter(d)
        && nodeMatchesSearch(d) && nodeMatchesDepth(d) && nodeMatchesInstitutionFilter(d);
      if (ok) { visible++; visibleNodeIds.add(d.id); }

      const hub = isCurrentTopicHub(d);
      const wasHub = !!d.__filterHub;
      if (ok !== (d.__filterOk !== false)) membershipChanged = true;
      d.__filterOk = ok;
      d.__filterHub = hub;
      if (wasHub !== hub) el.classList.toggle('node-depth-hub', hub);
      if (el.style.opacity !== '') el.style.opacity = '';
      const pe = hasFilter && !ok ? 'none' : '';
      if (d._vPe !== pe) { d._vPe = pe; el.style.pointerEvents = pe; }

      const parts = nodePartsOf(el);
      const baseR = scaledRadius(d);
      const hubR = hub ? baseR * 1.28 : baseR;
      const glowR = hubR + 8;
      const dim = recencyDimOf(d);
      const go = hub && ok ? 0.28 * dim : 0;
      const fo = ok ? dim : 0.06;
      const so = ok ? (hub ? 0.85 : 0.35) * dim : 0.05;
      const sw = hub ? 2.5 : 1.5;

      if (d._vGlowR !== glowR) { d._vGlowR = glowR; parts.glow.setAttribute('r', glowR); }
      if (d._vGlowOp !== go) { d._vGlowOp = go; parts.glow.setAttribute('fill-opacity', go); }
      if (d._vCircleR !== hubR) { d._vCircleR = hubR; parts.circle.setAttribute('r', hubR); }
      if (d._vCircleFillOp !== fo) { d._vCircleFillOp = fo; parts.circle.setAttribute('fill-opacity', fo); }
      if (d._vCircleStrokeOp !== so) { d._vCircleStrokeOp = so; parts.circle.setAttribute('stroke-opacity', so); }
      if (d._vCircleStrokeW !== sw) { d._vCircleStrokeW = sw; parts.circle.setAttribute('stroke-width', sw); }
      if (parts.label && wasHub !== hub) parts.label.style.fontWeight = hub ? '700' : '';
    }
    if (membershipChanged) {
      terrainRevision2D++;
      terrainFilterRevision2D++;
    }
    sync2DNodeLabels();
    updateCommunityLabels();
    syncTerrainVisibility2D();
    boundaries2D.selectAll('path').classed('is-active', d => d.id === focusedCommunityId);
    scheduleTerrain2D(true);

    // 边的显隐由边层 canvas 在绘制时按 visibleNodeIds 现算（两端都命中 → 亮批，
    // 否则暗批），不再逐边写 DOM 属性；这里只需把上色模式切回 filter。
    setEdgePaintMode('filter');
    syncFilterSimulation(hasFilter);
    updateCount(visible);
    if (graph3dView && is3DView()) graph3dView.syncFilters();
    if (perspectiveController && isPerspectiveView()) {
      perspectiveController.syncData(true, { morph: true });
      if ((focusedCommunityId || searchQuery || (currentDepth && currentDepth !== 'all'))
          && visibleNodeIds.size > 0 && visibleNodeIds.size < nodes.length) {
        perspectiveController.frameNodes(visibleNodeIds);
      } else if (!hasFilter && !sidebarNode) {
        perspectiveController.fitToView();
      }
    }
    if (searchQuery) flyToVisible();
  }

  /** 把力模拟成员同步为筛选后的真实子图（G3）。
   *  此前 Top N / 社区 / 类型等普通筛选只改 opacity 与 pointer-events，
   *  力计算与逐 tick 坐标写入仍是全图规模（G0 第 5 节实测确认）。
   *  这里复用 syncTimelineSimulation 的成员切换写法：先清空 link 力再换节点集，
   *  避免 nodes() 重新初始化时校验到已被移除的端点。
   *  被移出的节点速度清零，位置就地冻结，取消筛选时原地回到力模拟，不产生跳位。
   *  时序模式自有子集机制（syncTimelineSimulation），不在此处接管。 */
  function syncFilterSimulation(hasFilter) {
    if (timelineAnimating) return;
    let subNodes = nodes;
    let subEdges = edges;
    if (hasFilter) {
      subNodes = nodes.filter(n => visibleNodeIds.has(n.id));
      subEdges = edges.filter(e =>
        visibleNodeIds.has(edgeNodeId(e.source)) && visibleNodeIds.has(edgeNodeId(e.target)));
    }
    const linkForce = simulation.force('link');
    // 无筛选时 subNodes/subEdges 就是 nodes/edges 本身，引用相同即成员未变，
    // 省掉一次 O(N+E) 的力重新初始化（有筛选时每次都是新数组，照常重建）。
    if (simulation.nodes() === subNodes && linkForce.links() === subEdges) return;
    for (const n of nodes) {
      if (!hasFilter || visibleNodeIds.has(n.id)) continue;
      n.vx = 0;
      n.vy = 0;
    }
    linkForce.links([]);
    simulation.nodes(subNodes);
    linkForce.links(subEdges);
  }

  /* ── 时序动画（Obsidian Animate：按 git 首次加入日从最老到最新逐帧显现）── */
  const timelineAnimateBtn = document.getElementById('timeline-animate');
  const timelineControls = document.getElementById('timeline-controls');
  const timelineProgressEl = document.getElementById('timeline-progress');
  const timelinePlayPauseBtn = document.getElementById('timeline-playpause');
  const timelineRestartBtn = document.getElementById('timeline-restart');
  const timelineScrubCurrentEl = document.getElementById('timeline-scrub-current');
  const timelineScrubTotalEl = document.getElementById('timeline-scrub-total');
  const timelineScrubDateEl = document.getElementById('timeline-scrub-date');

  const TIMELINE_ICON_PLAY = '<svg class="timeline-icon" viewBox="0 0 16 16" aria-hidden="true"><polygon points="5,3 5,13 13,8" fill="currentColor"/></svg>';
  const TIMELINE_ICON_PAUSE = '<svg class="timeline-icon" viewBox="0 0 16 16" aria-hidden="true"><rect x="4.2" y="3" width="2.6" height="10" rx="0.4" fill="currentColor"/><rect x="9.2" y="3" width="2.6" height="10" rx="0.4" fill="currentColor"/></svg>';

  function syncTimelineInteractionState() {
    const filtersLocked = areFiltersLocked();
    const scrubEnabled = timelineAnimating;

    if (filterToggle) {
      filterToggle.disabled = filtersLocked;
      filterToggle.classList.toggle('is-disabled', filtersLocked);
      filterToggle.setAttribute('aria-disabled', filtersLocked ? 'true' : 'false');
    }
    if (filterPanel) filterPanel.classList.toggle('filters-locked', filtersLocked);
    if (filtersLocked && filterPanel && !filterPanel.hidden) setFilterPanelOpen(false);

    if (timelineControls) timelineControls.classList.toggle('is-disabled', !scrubEnabled);
    if (timelinePlayPauseBtn) timelinePlayPauseBtn.disabled = !scrubEnabled;
    if (timelineRestartBtn) timelineRestartBtn.disabled = !scrubEnabled;
    if (timelineProgressEl) timelineProgressEl.disabled = !scrubEnabled;
  }

  // 时序时钟：默认 git 首次加入日（added）；「显示维护更新」打开后改用最近触达日（activity）。
  // 不用 frontmatter/mtime 的 recency——部署/检出后 mtime 会塌成同一天，排序退化成路径字母序，
  // 看起来像新页面先出现、老任务页最后才出现。
  function timelineTsOf(d) {
    const t = recencyIncludeMaintained ? d._activityTs : d._addedTs;
    return t != null ? t : null;
  }

  function timelineDateOf(d) {
    return recencyIncludeMaintained ? d._activityDate : d._addedDate;
  }

  function sortNodesByTimeline(list) {
    return list.toSorted((a, b) => {
      const ta = timelineTsOf(a);
      const tb = timelineTsOf(b);
      const aMissing = ta == null;
      const bMissing = tb == null;
      if (aMissing !== bMissing) return aMissing ? 1 : -1; // 缺日期的放到最后，不占「最老」种子
      if (!aMissing && ta !== tb) return ta - tb;          // 最老 → 最新
      return a.id.localeCompare(b.id);
    });
  }

  // 同步进度文本 + 进度条 + 顶部计数
  function updateTimelineProgress(revealedCount, total) {
    const frontier = revealedCount > 0 && timelineOrdered[revealedCount - 1]
      ? (timelineDateOf(timelineOrdered[revealedCount - 1]) || '—')
      : '起点';
    const countEl = document.getElementById('graph-node-count');
    if (countEl) countEl.textContent = `时序 ${revealedCount} / ${total} · ${frontier} · ${edges.length} 边`;
    if (timelineScrubCurrentEl) timelineScrubCurrentEl.textContent = String(revealedCount);
    if (timelineScrubTotalEl) timelineScrubTotalEl.textContent = String(total);
    if (timelineScrubDateEl) timelineScrubDateEl.textContent = frontier;
    if (timelineProgressEl) {
      if (String(timelineProgressEl.max) !== String(total)) timelineProgressEl.max = String(total);
      timelineProgressEl.value = String(revealedCount);
      const pct = total > 0 ? (revealedCount / total) * 100 : 0;
      timelineProgressEl.style.setProperty('--tl-pct', pct + '%');
    }
  }

  // 按钮文案 / 高亮随播放状态切换
  function updateTimelineControls() {
    if (timelinePlayPauseBtn) {
      timelinePlayPauseBtn.innerHTML = timelinePlaying ? TIMELINE_ICON_PAUSE : TIMELINE_ICON_PLAY;
      timelinePlayPauseBtn.title = timelinePlaying ? '暂停' : '播放';
      timelinePlayPauseBtn.setAttribute('aria-label', timelinePlaying ? '暂停' : '播放');
    }
    if (timelineAnimateBtn) {
      timelineAnimateBtn.classList.toggle('is-timeline-active', timelineAnimating);
      const icon = timelineAnimateBtn.querySelector('span:first-child');
      const label = timelineAnimateBtn.querySelector('span:last-child');
      if (icon) icon.textContent = timelineAnimating ? '✕' : '▶';
      if (label) label.textContent = timelineAnimating ? '退出动画' : '时序动画';
    }
    syncTimelineInteractionState();
  }

  function updateTimelineLinks() {
    // 只画两端都已显现的边，判据在边层绘制时按 timelineRevealedIds 现算。
    setEdgePaintMode('timeline');
  }

  // 前进显现单个节点（带 pop-in 动画，用于播放）
  function revealTimelineNode(d) {
    const sel = node.filter(n => n.id === d.id);
    sel.attr('transform', `translate(${d.x},${d.y})`);   // 从出生位置出现，随后由力模拟带动
    sel.style('pointer-events', null);   // 恢复指针事件，使暂停时可点击
    sel.interrupt()
      .style('opacity', 1)
      .select('.node-glow')
      .attr('fill-opacity', 0);
    sel.select('.node-circle')
      .attr('fill-opacity', 1)
      .attr('stroke-opacity', 0.35)
      .attr('r', n => scaledRadius(n) * 0.15)
      .transition()
      .duration(220)
      .ease(d3.easeCubicOut)
      .attr('r', scaledRadius);
  }

  // 按当前 timelineRevealedIds 一次性渲染（无动画，用于拖拽 / 倒退）
  function renderTimelineStatic() {
    clearFastFocusClasses();
    focusAttrDirty = false;
    node.each(function (d) {
      const shown = timelineRevealedIds.has(d.id);
      const g = d3.select(this);
      g.interrupt().style('opacity', shown ? 1 : 0);
      g.style('pointer-events', shown ? null : 'none');   // 已显现节点可点击
      g.select('.node-glow').attr('fill-opacity', 0);
      g.select('.node-circle')
        .interrupt()
        .attr('fill-opacity', shown ? 1 : 0)
        .attr('stroke-opacity', shown ? 0.35 : 0)
        .attr('r', scaledRadius);
    });
  }

  /* ── Obsidian 式：力模拟只作用于「已显现」的节点子集 ── */
  function buildTimelineAdjacency() {
    timelineIncident = new Map();
    edges.forEach(e => {
      const s = typeof e.source === 'object' ? e.source.id : e.source;
      const t = typeof e.target === 'object' ? e.target.id : e.target;
      if (!timelineIncident.has(s)) timelineIncident.set(s, []);
      if (!timelineIncident.has(t)) timelineIncident.set(t, []);
      timelineIncident.get(s).push(e);
      timelineIncident.get(t).push(e);
    });
  }

  // 新节点出生位置：落在已显现邻居的质心附近；无邻居则落在画布中心附近
  function seedTimelineNodePosition(d) {
    let sx = 0, sy = 0, cnt = 0;
    const inc = timelineIncident && timelineIncident.get(d.id);
    if (inc) {
      for (const e of inc) {
        const sid = typeof e.source === 'object' ? e.source.id : e.source;
        const other = sid === d.id ? e.target : e.source;
        if (other && typeof other === 'object' && timelineRevealedIds.has(other.id) && other.x != null) {
          sx += other.x; sy += other.y; cnt++;
        }
      }
    }
    if (cnt > 0) {
      d.x = sx / cnt + (Math.random() - 0.5) * 30;
      d.y = sy / cnt + (Math.random() - 0.5) * 30;
    } else {
      d.x = W / 2 + (Math.random() - 0.5) * 80;
      d.y = H / 2 + (Math.random() - 0.5) * 80;
    }
    d.vx = 0; d.vy = 0; d.fx = null; d.fy = null;
  }

  function placeTimelineNode(d) {
    node.filter(n => n.id === d.id).attr('transform', `translate(${d.x},${d.y})`);
  }

  // 把力模拟成员同步为「当前已显现」的节点与其内部边
  function syncTimelineSimulation() {
    const revNodes = nodes.filter(n => timelineRevealedIds.has(n.id));
    const revEdges = edges.filter(e => {
      const s = typeof e.source === 'object' ? e.source.id : e.source;
      const t = typeof e.target === 'object' ? e.target.id : e.target;
      return timelineRevealedIds.has(s) && timelineRevealedIds.has(t);
    });
    const linkForce = simulation.force('link');
    linkForce.links([]);            // 先清空，避免 nodes() 重新初始化时校验到已被移除的端点
    simulation.nodes(revNodes);
    linkForce.links(revEdges);
  }

  // 进入前布局快照与还原（退出时回到进入前的样子）
  function snapshotTimelinePositions() {
    timelineSavedPositions = nodes.map(n => ({ id: n.id, x: n.x, y: n.y }));
  }
  function restoreTimelinePositions() {
    if (!timelineSavedPositions) return;
    const byId = new Map(nodes.map(n => [n.id, n]));
    timelineSavedPositions.forEach(p => {
      const n = byId.get(p.id);
      if (n) { n.x = p.x; n.y = p.y; n.vx = 0; n.vy = 0; n.fx = null; n.fy = null; }
    });
  }

  // 相机自适应到「已显现」节点（生长时随之缩放，类似 Obsidian）
  function fitToTimelineNodes() {
    if (isPerspectiveView()) return;
    const vis = nodes.filter(n => timelineRevealedIds.has(n.id) && n.x != null);
    if (vis.length < 2) return;
    const transform = computeGraphFitTransform(vis, {
      pad: isMobile ? 56 : 160,
      minSpan: isMobile ? 120 : 200,
      minScale: isMobile ? GRAPH_ZOOM_MIN : 0.45,
      maxScale: 2.2,
    });
    applyGraphFitTransform(transform, { duration: 500, ease: d3.easeCubicOut, name: 'tlfit' });
  }

  // 跳转到指定进度：显现前 targetIdx 个节点
  function seekTimeline(targetIdx, animate) {
    if (!timelineAnimating) return;
    if (sidebar.classList.contains('open')) closeSidebar();  // 时序推进/拖拽时收起详情侧栏，避免高亮态残留
    targetIdx = Math.max(0, Math.min(timelineTotal, Math.round(targetIdx)));
    const prev = timelineIdx;
    if (targetIdx === prev) { updateTimelineProgress(timelineIdx, timelineTotal); return; }
    const inPersp = isPerspectiveView();

    if (targetIdx > prev) {
      for (let i = prev; i < targetIdx; i++) {
        const d = timelineOrdered[i];
        seedTimelineNodePosition(d);          // 先按已显现邻居定位
        timelineRevealedIds.add(d.id);
        if (!inPersp) {
          if (animate) revealTimelineNode(d);   // 播放：逐个 pop-in（含定位）
          else placeTimelineNode(d);            // 拖拽：仅定位，显隐交给下方批量渲染
        }
      }
      if (!inPersp && !animate) renderTimelineStatic();
    } else {
      for (let i = targetIdx; i < prev; i++) timelineRevealedIds.delete(timelineOrdered[i].id);
      if (!inPersp) renderTimelineStatic();
    }
    syncTimelineSimulation();                 // 成员 = 已显现子集；暂停时力模拟仍继续
    timelineIdx = targetIdx;
    if (!inPersp) updateTimelineLinks();
    else if (perspectiveController) perspectiveController.syncData(true);
    updateTimelineProgress(timelineIdx, timelineTotal);
  }

  let timelinePauseCoolTimer = 0;
  function stopTimelineTimer() {
    if (timelineAnimTimer) {
      clearInterval(timelineAnimTimer);
      timelineAnimTimer = null;
    }
    if (timelinePauseCoolTimer) {
      clearTimeout(timelinePauseCoolTimer);
      timelinePauseCoolTimer = 0;
    }
    timelinePlaying = false;
    svg.interrupt('tlfit');
  }

  function startTimelinePlayback() {
    if (!timelineAnimating || timelinePlaying) return;
    if (timelineIdx >= timelineTotal) seekTimeline(0, false); // 已到末尾再播放则从头开始
    timelinePlaying = true;
    if (isPerspectiveView()) perspectiveSimActive = true;
    updateTimelineControls();
    simulation.alphaTarget(0.3).restart();    // 力模拟持续运行，新节点逐帧被带动
    timelineAnimTimer = setInterval(() => {
      if (timelineIdx >= timelineTotal) { onTimelinePlaybackComplete(); return; }
      seekTimeline(timelineIdx + timelineBatchSize, true);
      const now = performance.now();
      if (now - timelineLastFit > 650) { timelineLastFit = now; fitToTimelineNodes(); }
    }, timelineStepMs);
  }

  function onTimelinePlaybackComplete() {
    stopTimelineTimer();
    updateTimelineControls();
    simulation.alphaTarget(0);     // 缓缓收敛（最后一批节点落位），不立即冻结
    fitToTimelineNodes();
  }

  function pauseTimelinePlayback() {
    stopTimelineTimer();
    // 仅停计时器：先让刚显现的一批节点继续落位（alphaTarget>0），800 ms 后再放下加热目标
    // 自然冷却——此前暂停期间永远 alphaTarget(0.3)，暂停在末尾时等于全图每帧 tick 直到退出。
    // 退出时序绝不能走这条路径，否则 stop() 后仍残留加热目标，空白点击 restart 会永久自振。
    if (isPerspectiveView()) perspectiveSimActive = true;
    simulation.alphaTarget(0.3).restart();
    timelinePauseCoolTimer = setTimeout(() => {
      timelinePauseCoolTimer = 0;
      if (timelineAnimating && !timelinePlaying) simulation.alphaTarget(0);
    }, 800);
    updateTimelineControls();
  }

  function enterTimelineMode() {
    if (timelineAnimating) return;
    if (typeof closeSidebar === 'function') closeSidebar();
    hideTooltip();

    timelineOrdered = sortNodesByTimeline(nodes);
    timelineTotal = timelineOrdered.length;
    if (!timelineTotal) return;

    snapshotTimelinePositions();
    buildTimelineAdjacency();
    if (!isPerspectiveView()) fitToScreen(); // 先框定整图范围（用进入前布局），生长从中心展开

    timelineAnimating = true;
    timelineIdx = 0;
    timelineLastFit = 0;
    timelineRevealedIds.clear();

    timelineBatchSize = timelineTotal > 400 ? 4 : (timelineTotal > 180 ? 2 : 1);
    timelineStepMs = Math.min(90, Math.max(14,
      Math.floor(TIMELINE_TARGET_MS / Math.ceil(timelineTotal / timelineBatchSize))));

    // 隐藏全部，力模拟成员清空（从 0 个节点开始生长）
    // pointer-events: none 确保透明节点不捕获任何鼠标/触控事件（opacity:0 在 SVG 中不足以屏蔽指针事件）
    node.interrupt().style('opacity', 0).style('pointer-events', 'none');
    clearFastFocusClasses();
    focusAttrDirty = false;
    node.select('.node-circle')
      .interrupt()
      .attr('fill-opacity', 0)
      .attr('stroke-opacity', 0);
    if (created2DLabels.length) {
      for (let i = 0; i < created2DLabels.length; i++) {
        const el = created2DLabels[i];
        el.style.display = 'none';
        el.style.opacity = '0';
        el.__lastOp = '0';
      }
    }
    invalidateNodeVisualCache();
    updateCommunityLabels();         // 时序模式下隐藏社区漂浮标签（退出时由 applyFilters 恢复）
    syncTerrainVisibility2D();
    setEdgePaintMode('timeline');   // 显现集为空 → 边层此刻不画任何边
    syncTimelineSimulation();
    simulation.stop();
    if (isPerspectiveView()) {
      perspectiveSimActive = true;
      if (perspectiveController) perspectiveController.syncData(true);
    }

    if (timelineProgressEl) timelineProgressEl.max = String(timelineTotal);
    updateTimelineProgress(0, timelineTotal);
    updateTimelineControls();

    startTimelinePlayback();
  }

  // 拆除时序模式：停播、恢复完整力模拟成员、复位节点显隐（供退出与「刷新布局」共用）
  function teardownTimelineMode() {
    if (timeline3D) { teardownTimelineMode3D(); return; }
    // 只停计时器，不要走 pauseTimelinePlayback（会把 alphaTarget 钉在 0.3）
    stopTimelineTimer();
    perspectiveSimActive = false;
    simulation.alphaTarget(0);
    simulation.stop();
    timelineAnimating = false;
    timelineRevealedIds.clear();
    timelineIdx = 0;
    timelineTotal = 0;
    // 子元素上的 pop-in transition 不会被 g.interrupt() 取消；不打断的话
    // applyFilters 写完 fill-opacity 仍可能被旧 transition 盖回 0，图谱看起来「没了」。
    node.interrupt().style('pointer-events', null);
    node.select('.node-circle').interrupt();
    node.select('.node-glow').interrupt();
    if (created2DLabels.length) d3.selectAll(created2DLabels).interrupt();
    invalidateNodeVisualCache();
    svg.interrupt('tlfit');
    updateTimelineControls();

    const linkForce = simulation.force('link');
    linkForce.links([]);
    simulation.nodes(nodes);
    linkForce.links(edges);
    applyFilters();                 // 复位节点显隐，清除时序遗留的 opacity
    syncGraphDomFromSimulation();   // 成员已是全图，把还原后的坐标写回 DOM
  }

  function exitTimelineMode() {
    teardownTimelineMode();
    // 还原进入前布局并完全冷却：alpha/alphaTarget 归零，避免后续任意 restart 残留加热
    restoreTimelinePositions();
    simulation.alphaTarget(0);
    simulation.alpha(0);
    simulation.stop();
    for (const n of simulation.nodes()) { n.vx = 0; n.vy = 0; }
    syncGraphDomFromSimulation(true);
    if (isPerspectiveView()) {
      if (perspectiveController) perspectiveController.syncData(true);
      return;
    }
    labelsSettled2D = true;
    sync2DNodeLabels();
    fitToScreen();
  }

  /* ── 3D 激活时序动画（生长式，仿 2D）──
     复用 2D 的进度 UI（播放/暂停/回到起点/进度条）与共享状态变量。推进逻辑驱动
     graph3dView.timelineBegin/Seek/End：按首次加入日从最老到最新把节点逐个种到已激活邻居附近、
     加入力模拟子集并重排，整图随时间「冒一个、重排一次」地生长；相机随子集自适应缩放。 */
  function enterTimelineMode3D() {
    if (!graph3dView || timelineAnimating) return;
    if (typeof closeSidebar === 'function') closeSidebar();
    hideTooltip();

    timelineOrdered = sortNodesByTimeline(nodes);
    timelineTotal = timelineOrdered.length;
    if (!timelineTotal) return;

    timeline3D = true;
    timelineAnimating = true;
    timelineIdx = 0;
    timelineLastFit = 0;
    updateCommunityLabels();

    timelineBatchSize = timelineTotal > 400 ? 4 : (timelineTotal > 180 ? 2 : 1);
    timelineStepMs = Math.min(90, Math.max(14,
      Math.floor(TIMELINE_TARGET_MS / Math.ceil(timelineTotal / timelineBatchSize))));

    graph3dView.timelineBegin(timelineOrdered.map(n => n.id));  // 进入时序、清空力模拟子集

    if (timelineProgressEl) timelineProgressEl.max = String(timelineTotal);
    updateTimelineProgress(0, timelineTotal);
    updateTimelineControls();

    startTimelinePlayback3D();
  }

  function seekTimeline3D(targetIdx) {
    if (!timelineAnimating || !timeline3D) return;
    targetIdx = Math.max(0, Math.min(timelineTotal, Math.round(targetIdx)));
    if (targetIdx === timelineIdx) { updateTimelineProgress(timelineIdx, timelineTotal); return; }
    timelineIdx = targetIdx;
    if (graph3dView) graph3dView.timelineSeek(targetIdx);   // 增/减力模拟子集成员并重排
    updateTimelineProgress(timelineIdx, timelineTotal);
  }

  function startTimelinePlayback3D() {
    if (!timelineAnimating || timelinePlaying || !timeline3D) return;
    if (timelineIdx >= timelineTotal) seekTimeline3D(0);   // 已到末尾再播放则从头开始
    timelinePlaying = true;
    updateTimelineControls();
    if (graph3dView) graph3dView.resumeSimulation();       // 保活渲染环（力模拟生长出图）
    timelineAnimTimer = setInterval(() => {
      if (timelineIdx >= timelineTotal) { onTimelinePlaybackComplete3D(); return; }
      seekTimeline3D(timelineIdx + timelineBatchSize);
      const now = performance.now();
      if (now - timelineLastFit > 650) {   // 节流：随生长把相机适配到已激活子集
        timelineLastFit = now;
        if (graph3dView) graph3dView.timelineFit(600);
      }
    }, timelineStepMs);
  }

  function onTimelinePlaybackComplete3D() {
    if (timelineAnimTimer) { clearInterval(timelineAnimTimer); timelineAnimTimer = null; }
    timelinePlaying = false;
    updateTimelineControls();
    if (graph3dView) graph3dView.timelineFit(700);   // 收尾再适配一次最终布局
  }

  function pauseTimelinePlayback3D() {
    if (timelineAnimTimer) { clearInterval(timelineAnimTimer); timelineAnimTimer = null; }
    timelinePlaying = false;
    updateTimelineControls();
  }

  function teardownTimelineMode3D() {
    if (timelineAnimTimer) { clearInterval(timelineAnimTimer); timelineAnimTimer = null; }
    timelinePlaying = false;
    timelineAnimating = false;
    timeline3D = false;
    timelineIdx = 0;
    timelineTotal = 0;
    if (graph3dView) graph3dView.timelineEnd();   // 还原进入前布局、恢复完整图并重排
    updateCommunityLabels();
    updateCount(hasActiveGraphFilter() ? visibleNodeIds.size : nodes.length);  // 复位工具栏计数文案
    updateTimelineControls();
  }

  function exitTimelineMode3D() {
    teardownTimelineMode3D();
  }

  // ── 调度：按当前视图把控件事件转发到 2D 或 3D 时序逻辑 ──
  function timelineDispatchEnter() { if (is3DView()) enterTimelineMode3D(); else enterTimelineMode(); }
  function timelineDispatchExit() { if (timeline3D) exitTimelineMode3D(); else exitTimelineMode(); }
  function timelineDispatchPlay() { if (timeline3D) startTimelinePlayback3D(); else startTimelinePlayback(); }
  function timelineDispatchPause() { if (timeline3D) pauseTimelinePlayback3D(); else pauseTimelinePlayback(); }
  function timelineDispatchSeek(idx) { if (timeline3D) seekTimeline3D(idx); else seekTimeline(idx, false); }

  if (timelineAnimateBtn) {
    timelineAnimateBtn.addEventListener('click', () => {
      if (timelineAnimating) timelineDispatchExit();
      else timelineDispatchEnter();
    });
  }
  if (timelinePlayPauseBtn) {
    timelinePlayPauseBtn.addEventListener('click', () => {
      if (!timelineAnimating) return;
      if (timelinePlaying) timelineDispatchPause();
      else timelineDispatchPlay();
    });
  }
  if (timelineRestartBtn) {
    timelineRestartBtn.addEventListener('click', () => {
      if (!timelineAnimating) return;
      timelineDispatchPause();
      timelineDispatchSeek(0);
    });
  }
  if (timelineProgressEl) {
    timelineProgressEl.addEventListener('input', () => {
      if (!timelineAnimating) return;
      timelineDispatchPause();            // 拖拽时暂停，交由用户控制
      timelineDispatchSeek(Number(timelineProgressEl.value));
    });
  }

  syncTimelineInteractionState();

  function graphFitPadding() {
    return isMobile ? 48 : 120;
  }

  function nodeGraphMargin(d) {
    const r = scaledRadius(d);
    const labelExtent = scaledFontSize(d) + 16;
    return Math.max(r + 4, r + labelExtent);
  }

  function computeGraphFitTransform(nodeList, opts) {
    opts = opts || {};
    if (!updateGraphViewport()) return null;
    const list = (nodeList || []).filter(n => n.x != null && n.y != null);
    if (!list.length) return null;

    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const n of list) {
      const m = nodeGraphMargin(n);
      if (n.x - m < x0) x0 = n.x - m;
      if (n.x + m > x1) x1 = n.x + m;
      if (n.y - m < y0) y0 = n.y - m;
      if (n.y + m > y1) y1 = n.y + m;
    }

    const bw = Math.max(x1 - x0, 40);
    const bh = Math.max(y1 - y0, 40);
    const cx = (x0 + x1) / 2;
    const cy = (y0 + y1) / 2;
    const pad = opts.pad != null ? opts.pad : graphFitPadding();
    const minSpan = opts.minSpan != null ? opts.minSpan : 0;
    const minScale = opts.minScale != null ? opts.minScale : GRAPH_ZOOM_MIN;
    const maxScale = opts.maxScale != null ? opts.maxScale : GRAPH_ZOOM_MAX;
    const spanW = Math.max(bw + pad, minSpan);
    const spanH = Math.max(bh + pad, minSpan);
    const scale = Math.min(maxScale, Math.max(minScale, Math.min(W / spanW, H / spanH)));

    return d3.zoomIdentity.translate(W / 2 - scale * cx, H / 2 - scale * cy).scale(scale);
  }

  function applyGraphFitTransform(transform, transitionOpts) {
    if (is3DView() && graph3dView) {
      const dur = transitionOpts && transitionOpts.duration != null ? transitionOpts.duration : 650;
      graph3dView.fitToScreen(dur);
      return;
    }
    if (isPerspectiveView() && perspectiveController) {
      perspectiveController.fitToView();
      return;
    }
    if (!transform) return;
    const dur = transitionOpts && transitionOpts.duration != null ? transitionOpts.duration : 650;
    const ease = transitionOpts && transitionOpts.ease;
    if (dur <= 0) {
      svg.call(zoom.transform, transform);
      return;
    }
    // d3 v7 的 transition 没有 .name()：命名过渡要在创建时传名
    // （selection.transition(name)），否则 fitToTimelineNodes 每次跟随相机都会抛错。
    let t = svg.transition(transitionOpts && transitionOpts.name ? transitionOpts.name : undefined);
    t = t.duration(dur);
    if (ease) t = t.ease(ease);
    t.call(zoom.transform, transform);
  }

  function fitToVisibleNodes(transitionOpts) {
    if (is3DView() && graph3dView) {
      graph3dView.fitToVisible();
      return;
    }
    if (isPerspectiveView() && perspectiveController) {
      perspectiveController.frameNodes(visibleNodeIds);
      return;
    }
    const transform = computeGraphFitTransform(
      nodes.filter(n => visibleNodeIds.has(n.id)),
      {
        pad: isMobile ? 56 : 140,
        minSpan: isMobile ? 120 : 200,
        minScale: isMobile ? GRAPH_ZOOM_MIN : 0.4,
      }
    );
    applyGraphFitTransform(transform, transitionOpts);
  }

  /* ── 适配屏幕到所有节点 ── */
  function fitToScreen(transitionOpts) {
    const transform = computeGraphFitTransform(nodes, {
      minScale: GRAPH_ZOOM_MIN,
      maxScale: GRAPH_ZOOM_MAX,
    });
    applyGraphFitTransform(transform, transitionOpts);
  }

  /** 视口尺寸变化后只平移画布变换，让图保持在可视区中央。
   *  刻意不碰力模拟：alpha().restart() 会让所有节点朝新中心迁移，
   *  在侧栏开合 / 窗口缩放时表现为整图抖一下（3D 侧同样只动相机）。 */
  function recenterAfterViewportChange(prevW, prevH) {
    const dx = (W - prevW) / 2;
    const dy = (H - prevH) / 2;
    if (!dx && !dy) return;
    const t = d3.zoomTransform(svg.node());
    // zoom.transform 会触发 zoom 回调把 userZoomed2D 置真；被动重新取景不算用户缩放。
    const wasUserZoomed = userZoomed2D;
    svg.call(zoom.transform, d3.zoomIdentity.translate(t.x + dx, t.y + dy).scale(t.k));
    userZoomed2D = wasUserZoomed;
  }

  /* ── 搜索飞行定位 ── */
  function flyToVisible() {
    const visNodes = nodes.filter(n => visibleNodeIds.has(n.id) && n.x != null);
    if (visNodes.length === 0 || visNodes.length > 15) return;
    if (isPerspectiveView() && perspectiveController) {
      perspectiveController.frameNodes(visibleNodeIds);
      return;
    }
    const transform = computeGraphFitTransform(visNodes, {
      minScale: GRAPH_ZOOM_MIN,
      maxScale: GRAPH_ZOOM_MAX,
    });
    applyGraphFitTransform(transform);
  }

  /* ── resize（移动端地址栏/底栏显隐会改变可视高度）── */
  let graphViewportResizeRaf = null;
  function runGraphViewportResize() {
    const prevW = W;
    const prevH = H;
    if (!updateGraphViewport()) return;
    // 壳层未伸缩时不必重适配，避免底栏动画期间反复 fit
    if (W === prevW && H === prevH) return;
    if (graph3dView) graph3dView.resize();
    if (is3DView()) {
      // 3D：仅同步视口尺寸（上面 resize() 已处理），不自动适配屏幕。
      return;
    }
    if (isPerspectiveView()) {
      if (perspectiveController) perspectiveController.syncViewport();
      return;
    }
    if (timelineAnimating) {
      simulation.alpha(0.1).restart();
      return;
    }
    if (isMobile) {
      // 触屏上键盘弹出 / 浏览器底栏收起只改高度：不重适配（会丢掉用户缩放），
      // 画布尺寸已由 measureGraphViewport 同步；只在宽度变化（横竖屏、分屏）时 refit
      if (W === prevW) {
        if (communityLabelsVisible()) positionCommunityLabels(edgeTransform.k);
        return;
      }
      if (currentDepth !== 'all' || (COARSE_POINTER && topDegreeIds && visibleNodeIds.size > 0)) {
        fitToVisibleNodes();
      } else {
        fitToScreen();
      }
      if (communityLabelsVisible()) positionCommunityLabels(edgeTransform.k);
      return;
    }
    recenterAfterViewportChange(prevW, prevH);
    if (communityLabelsVisible()) positionCommunityLabels(edgeTransform.k);
  }
  function onGraphViewportResize() {
    // 双 rAF：等浏览器把 innerHeight / visualViewport 都更新完再量壳层
    if (graphViewportResizeRaf != null) cancelAnimationFrame(graphViewportResizeRaf);
    graphViewportResizeRaf = requestAnimationFrame(() => {
      graphViewportResizeRaf = requestAnimationFrame(() => {
        graphViewportResizeRaf = null;
        runGraphViewportResize();
      });
    });
  }
  window.addEventListener('resize', () => {
    cachedHeaderH = null;
    onGraphViewportResize();
  });
  // 像素比变化（跨屏拖动 / 系统缩放）不一定触发 resize：用 resolution 媒体查询监听，每次变化后重新挂
  (function watchDevicePixelRatio() {
    if (!window.matchMedia) return;
    const mq = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
    const onChange = () => {
      mq.removeEventListener ? mq.removeEventListener('change', onChange) : mq.removeListener(onChange);
      onGraphViewportResize();
      watchDevicePixelRatio();
    };
    if (mq.addEventListener) mq.addEventListener('change', onChange);
    else if (mq.addListener) mq.addListener(onChange);
  })();
  window.addEventListener('orientationchange', onGraphViewportResize);
  window.addEventListener('pageshow', onGraphViewportResize);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') onGraphViewportResize();
  });
  // 用户点到画布时再同步一次：Chrome 底栏收起后有时不立刻触发 resize，
  // 但「点进 graph view」时 innerHeight 已变高，此时补测可消掉底缝。
  // runGraphViewportResize 有尺寸未变早退，不会每次 tap 都 fit。
  window.addEventListener('pointerdown', onGraphViewportResize, { passive: true });
  if (window.visualViewport) {
    window.visualViewport.addEventListener('resize', onGraphViewportResize);
    // iOS 地址栏滚动时 offsetTop 会变，需同步壳层 top
    window.visualViewport.addEventListener('scroll', onGraphViewportResize);
  }
  // 尽早写入当前可视高度
  syncGraphShellToViewport();

  /* ── 主题/UI 切换监听：同步更新 D3 SVG 元素与 3D 背景颜色 ── */
  new MutationObserver(() => {
    scheduleEdgeDraw();   // 边色随主题变，重绘整层即可
    if (created2DLabels.length) {
      const lf = labelFill();
      for (let i = 0; i < created2DLabels.length; i++) {
        created2DLabels[i].setAttribute('fill', lf);
      }
    }
    if (graph3dView) graph3dView.refreshColors();
    if (perspectiveController && isPerspectiveView()) perspectiveController.refreshTheme();
  }).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-theme', 'data-ui'],
  });

  /* ════════════════════════════════════════════
     物理参数面板（三个滑动块）
  ════════════════════════════════════════════ */

  /* 面板开关 */
  document.getElementById('physics-toggle').addEventListener('click', () => {
    const panel = document.getElementById('physics-panel');
    panel.hidden = !panel.hidden;
  });
  document.getElementById('physics-close').addEventListener('click', () => {
    document.getElementById('physics-panel').hidden = true;
  });

  /* 适配屏幕按钮 */
  document.getElementById('fit-to-screen').addEventListener('click', () => {
    fitToScreen();
  });

  /* 1. 排斥力 slider（min=50, max=800 → 实际 chargeStrength = -value） */
  const applyChargeCoalesced = coalesceByFrame(updateForces);
  document.getElementById('sl-charge').addEventListener('input', ev => {
    chargeStrength = -Number(ev.target.value);
    document.getElementById('val-charge').textContent = chargeStrength;
    applyChargeCoalesced();
  });

  /* 磁吸模式 checkbox（2D / 3D 各自独立记忆） */
  if (checkMagneticEl) {
    checkMagneticEl.addEventListener('change', ev => {
      if (is3DView()) isMagnetic3D = ev.target.checked;
      else isMagnetic2D = ev.target.checked;
      updateForces();
    });
  }

  /* 显示节点名称（2D / 3D 共享同一开关） */
  if (checkNodeLabelsEl) {
    checkNodeLabelsEl.checked = showNodeLabels;
    checkNodeLabelsEl.addEventListener('change', ev => {
      setShowNodeLabels(ev.target.checked);
    });
  }

  /* 显示连线（2D / 3D 共享同一开关） */
  if (checkShowEdgesEl) {
    checkShowEdgesEl.checked = showEdges;
    checkShowEdgesEl.addEventListener('change', ev => {
      showEdges = !!ev.target.checked;
      drawEdges();
      if (graph3dView && typeof graph3dView.syncFilters === 'function') {
        graph3dView.syncFilters();
      }
      if (perspectiveController && isPerspectiveView()) {
        perspectiveController.syncData(false);
      }
    });
  }

  if (checkTerrainContoursEl) {
    checkTerrainContoursEl.checked = showTerrainContours2D;
    checkTerrainContoursEl.addEventListener('change', ev => {
      showTerrainContours2D = ev.target.checked;
      syncTerrainVisibility2D();
      scheduleTerrain2D(true);
    });
  }

  /* 显示社区标签（仅「按社区」筛选/着色时可勾选，其余模式置灰；2D / 3D 聚类中心胶囊显示） */
  if (checkCommunityLabelsEl) {
    syncCommunityLabelsCheckbox();
    checkCommunityLabelsEl.addEventListener('change', ev => {
      showCommunityLabels = !!ev.target.checked;
      syncCommunityLabelsCheckbox();
      updateCommunityLabels();
      syncTerrainVisibility2D();
      scheduleTerrain2D(true);
      if (graph3dView && typeof graph3dView.syncLabels === 'function') {
        graph3dView.syncLabels();
      }
      if (perspectiveController && isPerspectiveView()) {
        perspectiveController.refreshTheme();
      }
    });
  }

  /* 更新明度渐变（2D / 3D 共享同一开关）：applyFilters 会一并刷新
     2D 节点/标签透明度与 3D 的 syncFilters */
  if (checkRecencyDimEl) {
    checkRecencyDimEl.checked = recencyDimEnabled;
    checkRecencyDimEl.addEventListener('change', ev => {
      recencyDimEnabled = !!ev.target.checked;
      applyFilters();
    });
  }

  const perspHeightEl = document.getElementById('sl-persp-height');
  const perspHeightValEl = document.getElementById('val-persp-height');
  const perspContoursEl = document.getElementById('sl-persp-contours');
  const perspContoursValEl = document.getElementById('val-persp-contours');
  const perspPitchEl = document.getElementById('sl-persp-pitch');
  const perspPitchValEl = document.getElementById('val-persp-pitch');
  const perspYawEl = document.getElementById('sl-persp-yaw');
  const perspYawValEl = document.getElementById('val-persp-yaw');
  const perspTierBadgeEl = document.getElementById('persp-tier-badge');
  const perspResetBtn = document.getElementById('persp-reset-default');
  const perspFlatBtn = document.getElementById('persp-flat-view');

  function syncPerspectiveControlsUi(state) {
    if (!state || !state.params) return;
    const p = state.params;
    if (perspHeightEl) {
      perspHeightEl.max = state.tier === 'lite' ? '128' : '160';
      perspHeightEl.value = String(p.height);
    }
    if (perspHeightValEl) perspHeightValEl.textContent = p.height + '%';
    if (perspContoursEl) perspContoursEl.value = String(p.contours);
    if (perspContoursValEl) perspContoursValEl.textContent = p.contours + ' 层';
    if (perspPitchEl) perspPitchEl.value = String(p.pitch);
    if (perspPitchValEl) perspPitchValEl.textContent = p.pitch + '°';
    if (perspYawEl) perspYawEl.value = String(p.yaw);
    if (perspYawValEl) perspYawValEl.textContent = p.yaw + '°';
    if (perspTierBadgeEl) {
      perspTierBadgeEl.textContent = state.tierBadge || '';
      perspTierBadgeEl.hidden = !state.tierBadge;
    }
    if (perspectiveControlsEl) {
      perspectiveControlsEl.hidden = !state.enabled;
    }
  }

  function getPerspectiveNodeAlpha(d) {
    if (timelineAnimating && !timelineRevealedIds.has(d.id)) return 0;
    const dim = recencyDimOf(d);
    if (sidebarFocusIds) {
      return sidebarFocusIds.has(d.id) ? 1.0 * dim : 0.14 * dim;
    }
    if (hasActiveGraphFilter()) {
      return visibleNodeIds.has(d.id) ? 1.0 * dim : 0.08 * dim;
    }
    return dim;
  }

  const newNodeCutoffTs = latestGraphAddedTs > 0 ? (latestGraphAddedTs - 14 * 86400000) : 0;
  function isRecentNewNode(d) {
    return !!(newNodeCutoffTs && d && d._addedTs && d._addedTs >= newNodeCutoffTs);
  }

  function syncGraphUrlParams() {
    if (typeof history === 'undefined' || typeof history.replaceState !== 'function') return;
    try {
      const u = new URL(location.href);
      if (spatialViewMode === '2d') u.searchParams.delete('view');
      else u.searchParams.set('view', spatialViewMode);
      if (sidebarNode && sidebarNode.id) u.searchParams.set('focus', sidebarNode.id);
      else u.searchParams.delete('focus');
      if (focusedCommunityId) u.searchParams.set('community', focusedCommunityId);
      else u.searchParams.delete('community');
      history.replaceState(null, '', u.pathname + u.search + u.hash);
    } catch (_e) { /* ignore */ }
  }

  if (window.RNGraphPerspective && typeof window.RNGraphPerspective.createController === 'function') {
    perspectiveController = window.RNGraphPerspective.createController({
      wrapEl: wrap,
      stageEl: perspectiveStageEl,
      nodeCount: nodes.length,
      persist: true,
      allowTouchOrbit: true,
      defaultDistance: 1.92,
      getViewportSize: () => ({ width: W, height: H }),
      getGraphData: () => ({
        nodes,
        edges,
        activeIds: timelineAnimating
          ? timelineRevealedIds
          : (hasActiveGraphFilter() ? visibleNodeIds : null),
        focusIds: sidebarFocusIds,
        sidebarNode,
        getNodeColor: nodeColor,
        getNodeAlpha: getPerspectiveNodeAlpha,
      }),
      isDark,
      getBgColor: () => {
        const isClassic = document.documentElement.getAttribute('data-ui') === 'classic';
        if (isClassic) return isDark() ? '#191919' : '#f7f6f3';
        return isDark() ? '#0a0b0d' : '#f5f4f0';
      },
      getLabelText: (d) => d._info?.title || d.label || d.id,
      getActiveCommunityId: () => focusedCommunityId,
      getSearchMatchIds: () => (searchQuery ? visibleNodeIds : null),
      isNodeNew: isRecentNewNode,
      getCommunityLabels: () => {
        if (!communityLabelsVisible()) return [];
        const centroids = computeCommunityCentroids();
        const sizeRange = communityLabelSizeRange();
        return centroids.map((c) => {
          const meta = communityMetaMap.get(c.id);
          const count = (meta && meta.size != null) ? meta.size : c.n;
          const bgColor = communityColorMap.get(c.id) || COMMUNITY_COLORS[9];
          return {
            id: c.id,
            label: shortCommunityLabel(c.id),
            x: c.x,
            y: c.y,
            count,
            fontSize: communityLabelFontSize3D(count, sizeRange.min, sizeRange.max),
            bgColor,
            textColor: communityLabelTextColor(bgColor),
          };
        });
      },
      getRouteBadges: () => {
        if (!routeOrderIds.length) return [];
        return routeOrderIds.map((id, i) => ({
          id,
          index: i + 1,
          state: routeStep < 0 ? 'all' : (i === routeStep ? 'current' : (i < routeStep ? 'done' : 'todo')),
        }));
      },
      isLabelsVisible: () => !timelineAnimating,
      isEdgesVisible: () => showEdges,
      onCommunityClick: toggleCommunityFocus,
      onNodeHover: (d, pointerEv) => {
        if (timelineAnimating || isTouchInteraction(pointerEv) || pinnedNode) return;
        if (sidebarFocusIds) {
          if (d && sidebarFocusIds.has(d.id)) showTooltip(pointerEv, d);
          else hideTooltip();
          return;
        }
        if (hasActiveGraphFilter() && d && !visibleNodeIds.has(d.id)) {
          hideTooltip();
          return;
        }
        if (d) showTooltip(pointerEv, d);
        else hideTooltip();
      },
      onNodeClick: (d, pointerEv) => {
        if (timelinePlaying) return;
        if (isTouchInteraction(pointerEv)) {
          if (pinnedNode === d) dismissMobilePinnedTooltip();
          else presentNodeDetail(d, pointerEv);
        } else {
          openSidebar(d);
        }
      },
      onBackgroundClick: () => {
        if (pinnedNode) {
          dismissMobilePinnedTooltip();
          return;
        }
        hideTooltip();
        closeSidebar();
      },
      allowNodeDrag: () => !timelineAnimating,
      onNodeDragStart: (d) => {
        if (perspectiveSimActive) pauseSimulation2D();
        hideTooltip();
        d.fx = null;
        d.fy = null;
      },
      onNodeDrag: (d, x, y) => {
        d.x = x;
        d.y = y;
        d.vx = 0;
        d.vy = 0;
      },
      onNodeDragEnd: (d) => {
        if (d) {
          d.fx = null;
          d.fy = null;
        }
        syncGraphDomFromSimulation();
      },
      onStateChange: syncPerspectiveControlsUi,
      onUnsupported: (msg) => {
        showGraphNotice(msg || '当前浏览器环境不支持 WebGL 3D 地形，已保留 2D 平面视图。');
      },
    });
    window.__RN_PERSPECTIVE_CTRL__ = perspectiveController;
  }

  const perspectiveSliderBindings = [
    [perspHeightEl, 'height', perspHeightValEl, '%'],
    [perspContoursEl, 'contours', perspContoursValEl, ' 层'],
    [perspPitchEl, 'pitch', perspPitchValEl, '°'],
    [perspYawEl, 'yaw', perspYawValEl, '°'],
  ];
  for (const [sliderEl, paramKey, valEl, unit] of perspectiveSliderBindings) {
    if (!sliderEl) continue;
    sliderEl.addEventListener('pointerdown', () => {
      if (perspectiveController) perspectiveController.setDragging(true);
    });
    sliderEl.addEventListener('input', ev => {
      const val = Number(ev.target.value);
      if (valEl) valEl.textContent = val + unit;
      if (perspectiveController) {
        perspectiveController.setDragging(true);
        perspectiveController.setParam(paramKey, val);
      }
    });
    const finishDrag = () => {
      if (perspectiveController) perspectiveController.setDragging(false);
    };
    sliderEl.addEventListener('change', finishDrag);
    sliderEl.addEventListener('pointerup', finishDrag);
    sliderEl.addEventListener('pointercancel', finishDrag);
    sliderEl.addEventListener('blur', finishDrag);
  }
  if (perspResetBtn) {
    perspResetBtn.addEventListener('click', () => {
      if (perspectiveController) perspectiveController.resetDefaults();
    });
  }
  if (perspFlatBtn) {
    perspFlatBtn.addEventListener('click', () => {
      if (perspectiveController) perspectiveController.setTopView();
    });
  }
  function revealPerspectiveControlsIfPanelOpen() {
    const panel = document.getElementById('physics-panel');
    if (panel && !panel.hidden && perspectiveControlsEl && !perspectiveControlsEl.hidden) {
      if (typeof perspectiveControlsEl.scrollIntoView === 'function') {
        perspectiveControlsEl.scrollIntoView({ block: 'nearest' });
      }
    }
  }

  if (viewMode2dBtn) {
    viewMode2dBtn.addEventListener('click', () => requestSpatialViewMode('2d'));
  }
  if (viewModePerspectiveBtn) {
    viewModePerspectiveBtn.addEventListener('click', () => {
      requestSpatialViewMode('perspective');
      revealPerspectiveControlsIfPanelOpen();
    });
  }
  if (viewMode3dBtn) {
    viewMode3dBtn.addEventListener('click', () => requestSpatialViewMode('3d'));
  }
  if (toolbarView2dBtn) {
    toolbarView2dBtn.addEventListener('click', () => requestSpatialViewMode('2d'));
  }
  if (toolbarViewPerspBtn) {
    toolbarViewPerspBtn.addEventListener('click', () => requestSpatialViewMode('perspective'));
  }
  if (toolbarView3dBtn) {
    toolbarView3dBtn.addEventListener('click', () => requestSpatialViewMode('3d'));
  }
  if (spatialViewMode === 'perspective') {
    if (perspectiveController && !perspectiveController.isSupported()) {
      spatialViewMode = '2d';
      try { localStorage.setItem(SPATIAL_VIEW_KEY, '2d'); } catch (_e) { /* ignore */ }
    } else {
      // 首屏 warmup 仍在异步 rAF 进行时先保持加载遮罩；finishGraphRenderLoad() 收掉遮罩后再正式激活 WebGL 舞台并暂停 2D 力模拟，
      // 避免提前调用 pauseSimulation2D() 递增 warmupToken 导致 startVisiblePhase() 被跳过、页面卡在加载页。
      const loadingEl = document.getElementById('graph-loading');
      if (!loadingEl || loadingEl.hidden) {
        const ok = syncPerspectivePresentation(true);
        if (ok) {
          if (perspectiveStageEl) perspectiveStageEl.hidden = false;
          pauseSimulation2D();
        } else {
          spatialViewMode = '2d';
          try { localStorage.setItem(SPATIAL_VIEW_KEY, '2d'); } catch (_e) { /* ignore */ }
        }
      }
    }
    updateViewModeButtons();
    updateGraphHint();
  }
  syncTimeline3DState();

  /* ════════════════════════════════════════════
     右侧详情侧边栏
  ════════════════════════════════════════════ */

  const sidebar      = document.getElementById('graph-sidebar');
  const sbMetaBadges = document.getElementById('sb-meta-badges');
  const sbCommunity  = document.getElementById('sb-community');
  const sbTitle      = document.getElementById('sb-title');
  const sbHealth     = document.getElementById('sb-health');
  const sbMetrics    = document.getElementById('sb-metrics');
  const sbTags       = document.getElementById('sb-tags');
  const sbSummary    = document.getElementById('sb-summary');
  const sbNeighborsSec  = document.getElementById('sb-neighbors-section');
  const sbNeighborsList = document.getElementById('sb-neighbors-list');
  const sbNeighborsCount = document.getElementById('sb-neighbors-count');
  const sbRelSec     = document.getElementById('sb-related-section');
  const sbRelList    = document.getElementById('sb-related-list');
  const sbPaperSec   = document.getElementById('sb-paper-section');
  const sbPaperList  = document.getElementById('sb-paper-list');
  const sbOpenLink   = document.getElementById('sb-open-link');
  const sbClose      = document.getElementById('sb-close');

  /** 侧栏开合改变了绘图区宽度（无过渡，立即生效）：同帧重新取景，避免边层与节点错位。
   *  refit=true（关闭侧栏）适配回整图，否则只平移保持居中。 */
  function scheduleSidebarViewportSync(options) {
    const opts = options || {};
    const prevW = W;
    const prevH = H;
    updateGraphViewport();
    if (timelineAnimating || is3DView()) return;
    if (isPerspectiveView()) {
      if (perspectiveController) perspectiveController.syncViewport();
      return;
    }
    if (opts.refit) fitToScreen();
    else recenterAfterViewportChange(prevW, prevH);
  }

  /** 侧栏/3D 选中高亮：当前节点的一跳与二跳邻居集合 */
  function buildSidebarNeighborSets(d) {
    const direct = new Set(adjacency2D.get(d.id) || []);
    const secondary = new Set();
    direct.forEach(id => {
      const adj = adjacency2D.get(id);
      if (adj) adj.forEach(other => { if (other !== d.id) secondary.add(other); });
    });
    return { direct, secondary };
  }

  /** 2D/3D 邻居聚焦高亮（侧栏与移动端底部浮窗共用） */
  function applyNodeNeighborHighlight(d) {
    const { direct, secondary } = buildSidebarNeighborSets(d);
    sidebarFocusIds = new Set([d.id, ...direct]);
    sidebarNode = d;

    sidebarSecondaryIds = secondary;

    if (fastFocusAllowed()) {
      if (focusAttrDirty) restoreFilterAppearance();
      else clearFastFocusClasses();
      if (d.__el) {
        d.__el.classList.add('is-glow');
        fastGlowEl = d.__el;
      }
      sidebarFocusIds.forEach(nid => {
        const n = nodeById2D.get(nid);
        if (n && n.__el) {
          n.__el.classList.add('is-hi-1');
          fastHi1.push(n.__el);
        }
      });
      secondary.forEach(nid => {
        if (sidebarFocusIds.has(nid)) return;
        const n = nodeById2D.get(nid);
        if (n && n.__el) {
          n.__el.classList.add('is-hi-2');
          fastHi2.push(n.__el);
        }
      });
      gNodesEl.classList.add('is-dim-sidebar');
    } else {
      clearFastFocusClasses();
      focusAttrDirty = true;
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const parts = n.__el && n.__el.__nodeParts;
        if (!parts) continue;
        const shown = !timelineAnimating || timelineRevealedIds.has(n.id);
        const dim = recencyDimOf(n);
        const go = (n.id === d.id && shown) ? 0.2 * dim : 0;
        const fo = shown ? sidebarDimFactorOf(n) * dim : 0;
        const so = 0.35 * fo;
        if (n._vGlowOp !== go) { n._vGlowOp = go; parts.glow.setAttribute('fill-opacity', go); }
        if (n._vCircleFillOp !== fo) { n._vCircleFillOp = fo; parts.circle.setAttribute('fill-opacity', fo); }
        if (n._vCircleStrokeOp !== so) { n._vCircleStrokeOp = so; parts.circle.setAttribute('stroke-opacity', so); }
      }
    }
    sync2DNodeLabels();
    // 时序模式下未显现的边由边层绘制时跳过（判据同 tlShown）
    setEdgePaintMode('sidebar', d.id, nodeColor(d));

    if (graph3dView && is3DView()) {
      graph3dView.applySidebarHighlight(d, direct, secondary);
    }
    if (perspectiveController && isPerspectiveView()) {
      perspectiveController.syncData(false);
    }
    return { direct, secondary };
  }

  function clearNodeNeighborHighlight(options) {
    const opts = options || {};
    sidebarFocusIds = null;
    sidebarSecondaryIds = null;
    sidebarNode = null;
    if (!opts.keepPinned) pinnedNode = null;
    if (graph3dView && is3DView()) graph3dView.clearSidebarHighlight();
    if (perspectiveController && isPerspectiveView()) perspectiveController.syncData(false);

    if (timelineAnimating) {
      renderTimelineStatic();
      updateTimelineLinks();   // 切回 timeline 上色模式
      return;
    }
    if (!focusAttrDirty && gNodesEl.classList.contains('is-dim-sidebar')) {
      clearFastFocusClasses();
      setEdgePaintMode('filter');
    } else {
      restoreFilterAppearance();   // 内部切回 filter 上色模式；不重跑筛选、不重建子图
    }
    sync2DNodeLabels();          // 标签淡化系数随聚焦态变
  }

  /* related / source_links / paper_notebook_links 不随目录下发：选中节点时按需取该页正文 JSON
     （约 10 KB，同一页只取一次），取回后若侧栏仍停在该节点就补渲染这两块。 */
  let sidebarNodeId = null;
  const sidebarItemLinkRequests = new Map();
  function loadSidebarItemLinks(item, nodeId) {
    if (!item || item.related !== undefined) return;
    if (!/^exports\/page-content\/[a-f0-9]{64}\.json$/.test(item.content_url || '')) return;
    let pending = sidebarItemLinkRequests.get(item.id);
    if (!pending) {
      pending = fetch(item.content_url)
        .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
        .then(body => {
          item.related = Array.isArray(body.related) ? body.related : [];
          item.source_links = Array.isArray(body.source_links) ? body.source_links : [];
          if (Array.isArray(body.paper_notebook_links)) item.paper_notebook_links = body.paper_notebook_links;
          return true;
        })
        .catch(() => { sidebarItemLinkRequests.delete(item.id); return false; });
      sidebarItemLinkRequests.set(item.id, pending);
    }
    pending.then(loaded => { if (loaded && sidebarNodeId === nodeId) renderSidebarItemLinks(item); });
  }

  function renderSidebarItemLinks(item) {
    // related from index
    const related = item?.related || [];
    if (related.length) {
      // ⚡ Bolt Optimization: Replace .slice().map().join('') with string concatenation in for loop
      // Expected impact: Eliminates intermediate arrays and closure allocation.
      const limit = Math.min(related.length, 8);
      let relHtml = '';
      for (let i = 0; i < limit; i++) {
        const r = related[i];
        const relNode = nodeById2D.get(r);
        const relItem = indexItemByKey.get(r) || indexItemByKey.get(toDetailId(r));
        const relTitle = relItem?.title || r.split('/').pop().replace('.md','');
        relHtml += `<li><a href="${escapeHtml(pageUrlForPath(r, relNode))}">${escapeHtml(relTitle)}</a></li>`;
      }
      sbRelList.innerHTML = relHtml;
      sbRelSec.hidden = false;
    } else {
      sbRelSec.hidden = true;
    }

    const paperLinks = collectPaperNotebookLinks(item);
    if (paperLinks.length) {
      // ⚡ Bolt Optimization: Replace .map().join('') with string concatenation in for loop
      // Expected impact: Eliminates closure creation and array allocation when generating paper links HTML.
      let paperHtml = '';
      for (let i = 0; i < paperLinks.length; i++) {
        const link = paperLinks[i];
        paperHtml += `<li><a href="${escapeHtml(link.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(link.label)}</a></li>`;
      }
      sbPaperList.innerHTML = paperHtml;
      sbPaperSec.hidden = false;
    } else {
      sbPaperSec.hidden = true;
    }
  }

  function renderSidebarSummary(d) {
    const raw = d._info.summary || '';
    const summary = window.RNGraphTooltip?.formatTooltipSummary
      ? window.RNGraphTooltip.formatTooltipSummary(raw, 150)
      : raw.slice(0, 150) + (raw.length > 150 ? '…' : '');
    if (summary) {
      sbSummary.hidden = false;
      sbSummary.textContent = summary;
    } else {
      sbSummary.hidden = true;
      sbSummary.textContent = '';
    }
  }

  function openSidebar(d) {
    sidebarNodeId = d.id;
    const { direct } = applyNodeNeighborHighlight(d);

    hideTooltip();
    ensureSummaries();
    const info = d._info;
    const detailUrl = pageUrlForNode(d);

    const communityLabel = communityLabelMap.get(d.community);
    const communityColor = communityColorMap.get(d.community) || COMMUNITY_COLORS[9];
    if (sbMetaBadges) {
      sbMetaBadges.innerHTML = buildNodeMetaBadges(d);
    }
    if (sbCommunity) {
      if (d.community && communityLabel && window.RNGraphTooltip?.buildCommunityBadgeHtml) {
        sbCommunity.innerHTML = window.RNGraphTooltip.buildCommunityBadgeHtml(
          d.community, communityLabel, communityColor);
        sbCommunity.hidden = false;
      } else {
        sbCommunity.replaceChildren();
        sbCommunity.hidden = true;
      }
    }
    sbTitle.textContent = info.title || d.label;
    if (sbHealth) {
      // 与节点浮窗同一行：「健康度」+ 3 格小条，悬停小条看逐项说明
      sbHealth.innerHTML = window.RNGraphTooltip?.buildTooltipHealthHtml?.(d) || '';
      sbHealth.hidden = !sbHealth.innerHTML;
    }
    if (sbMetrics) {
      const deg = d._degree || 0;
      const pct = Math.max(4, Math.min(100, Math.round((Math.log(1 + deg) / Math.log(1 + Math.max(2, graphMaxDegree))) * 100)));
      const dateStr = d._activityDate || d._addedDate || '';
      sbMetrics.innerHTML = '<span>连接 ' + deg + '</span><span class="sb-metric-bar" title="相对最高连接枢纽比例"><i style="width:' + pct + '%"></i></span>'
        + (dateStr ? '<span>更新 ' + escapeHtml(dateStr) + '</span>' : '');
      sbMetrics.hidden = false;
    }
    renderSidebarSummary(d);

    renderSidebarCatalogParts(d);

    // 1-hop graph neighbors (full list)
    // 先装饰再排序：标签只取一次，比较用共享的 Collator（此前比较函数里每次两趟 nodes.find）
    const neighborEntries = Array.from(direct, id => {
      const n = nodeById2D.get(id);
      return { id, n, label: String(n?.label || n?._info?.title || id.split('/').pop().replace('.md', '')) };
    }).sort((a, b) => zhCollator.compare(a.label, b.label));
    if (neighborEntries.length) {
      if (sbNeighborsCount) sbNeighborsCount.textContent = '(' + neighborEntries.length + ')';
      let neighborsHtml = '';
      for (let i = 0; i < neighborEntries.length; i++) {
        const { id, n, label } = neighborEntries[i];
        neighborsHtml += `<li><a href="${escapeHtml(pageUrlForNode(n || { id }))}">${escapeHtml(label)}</a></li>`;
      }
      sbNeighborsList.innerHTML = neighborsHtml;
      sbNeighborsSec.hidden = false;
    } else {
      sbNeighborsSec.hidden = true;
    }

    sbOpenLink.href = detailUrl;

    sidebar.classList.add('open');
    wrap.classList.add('sidebar-open');
    scheduleSidebarViewportSync();
    if (isPerspectiveView() && perspectiveController) {
      if (typeof perspectiveController.setSidebarOffset === 'function') {
        perspectiveController.setSidebarOffset(isMobile ? 0 : 150);
      }
      if (typeof perspectiveController.focusNode === 'function') {
        perspectiveController.focusNode(d.id);
      }
    }
    syncGraphUrlParams();
    // 目录尚未到达：先按空目录渲染，取回后若侧栏仍停在该节点再补 tags / related
    if (!indexItems.length) {
      ensureCatalog().then(ok => { if (ok && sidebarNodeId === d.id) renderSidebarCatalogParts(d); });
    }
  }

  /** 侧栏里依赖目录（site-catalog）的部分：tags、related / 来源链接 */
  function renderSidebarCatalogParts(d) {
    const item = indexItemByKey.get(d.id);
    const tags = item?.tags || [];
    let tagsHtml = '';
    for (let i = 0; i < tags.length; i++) {
      tagsHtml += `<span class="sb-tag">${escapeHtml(tags[i])}</span>`;
    }
    sbTags.innerHTML = tagsHtml;
    renderSidebarItemLinks(item);
    loadSidebarItemLinks(item, d.id);
  }
  function closeSidebar() {
    sidebarNodeId = null;
    const wasOpen = sidebar.classList.contains('open');
    sidebar.classList.remove('open');
    wrap.classList.remove('sidebar-open');
    if (isMobile) hideTooltip();
    if (perspectiveController) {
      if (typeof perspectiveController.setSidebarOffset === 'function') {
        perspectiveController.setSidebarOffset(0);
      }
      if (typeof perspectiveController.focusNode === 'function') {
        perspectiveController.focusNode(null);
      }
    }
    // 侧栏未开时空白点击也会走到这里：此时绘图区宽度没变，无需重新取景。
    if (wasOpen) scheduleSidebarViewportSync({ refit: true });
    clearNodeNeighborHighlight();
    syncGraphUrlParams();
  }

  sbClose.addEventListener('click', closeSidebar);

  /** 展示节点详情：PC 用右侧侧栏，触屏用底部固定漂浮卡片（点卡片内链接跳转详情页） */
  function presentNodeDetail(d, ev) {
    if (!d) return;
    if (isTouchInteraction(ev)) {
      if (sidebar.classList.contains('open')) {
        sidebarNodeId = null;
        sidebar.classList.remove('open');
        wrap.classList.remove('sidebar-open');
        scheduleSidebarViewportSync({ refit: false });
      }
      applyNodeNeighborHighlight(d);
      pinnedNode = d;
      showTooltip(ev || null, d, true);
      if (perspectiveController && isPerspectiveView()) perspectiveController.syncData(false);
      return;
    }
    openSidebar(d);
  }

  function dismissMobilePinnedTooltip() {
    if (!pinnedNode) return false;
    pinnedNode = null;
    hideTooltip();
    clearNodeNeighborHighlight();
    if (perspectiveController && isPerspectiveView()) perspectiveController.syncData(false);
    return true;
  }

  // V21: 点击背景退出高亮聚焦模式；触屏空白处关闭固定漂浮卡片
  svg.on('click', (ev) => {
    if (ev.defaultPrevented) return;
    if (ev.target.closest('.node-g')) return;
    if (pinnedNode) {
      dismissMobilePinnedTooltip();
      return;
    }
    closeSidebar();
  });

  if (window.RNGraphTooltip) {
    window.RNGraphTooltip.bindBlankDismiss(
      document.getElementById('graph-canvas'),
      {
        isMobile: true,
        getPinned: () => pinnedNode,
        clearPin: () => { pinnedNode = null; clearNodeNeighborHighlight(); },
        hide: hideTooltip
      },
      { nodeSelector: '.node-g', tooltipEl: tooltip }
    );
  }

  // 覆盖节点 click（委托在 gNodesEl，避免 8k 节点各自绑 listener）：触屏先显示漂浮卡片，PC 打开侧边栏，均不直接跳转
  gNodesEl.addEventListener('click', ev => {
    const g = ev.target && ev.target.closest ? ev.target.closest('.node-g') : null;
    const d = g && g.__data__;
    if (!d) return;
    ev.stopPropagation();
    // 播放中禁止点击；暂停时已显现节点（pointer-events 已恢复）可点击查看详情
    // （openSidebar 已做时序感知，仅在「已显现子集」内高亮，不会显示背景全局图）
    if (timelinePlaying) return;
    if (isTouchInteraction(ev)) {
      if (pinnedNode === d) {
        dismissMobilePinnedTooltip();
      } else {
        presentNodeDetail(d, ev);
      }
    } else {
      openSidebar(d);
    }
  });

  // Esc 也关闭侧边栏
  document.addEventListener('keydown', ev => {
    if (ev.key === 'Escape') {
      closeSidebar();
    }
  }, true);  // 用 capture 覆盖前面的 Esc handler

  /* ════════════════════════════════════════════
     ?focus=<id> URL 参数：页面加载后飞行定位
  ════════════════════════════════════════════ */

  /* ?depth=<key> URL 参数：从详情页"路线徽标"跳入时自动激活对应路线视图；兼容旧 ?topic= */
  const _depthParams = new URLSearchParams(location.search);
  const topicParam = _depthParams.get('depth') || _depthParams.get('topic');
  if (topicParam && DEPTH_FILTERS[topicParam]) {
    setActiveTopic(topicParam);
    openFilterAccordionSection('filter-depth-section');
  }

  /* ?community=<id> URL 参数：从详情页"所属社区"徽标跳入时聚焦该社区，
     与图例点击同源（focusedCommunityId），布局稳定后框定该社区可见节点 */
  const communityParam = new URLSearchParams(location.search).get('community');
  if (communityParam && communityMetaMap.has(communityParam)) {
    focusedCommunityId = communityParam;
    if (colorMode !== 'community') setColorMode('community');
    openFilterAccordionSection('filter-dimension-section');
    renderLegend();
    renderFilterPanel();
    applyFilters();
    updateFilterCount();
    let commFitDone = false;
    const fitFocusedCommunity = () => {
      if (commFitDone) return;
      commFitDone = true;
      fitToVisibleNodes();
    };
    onInitialLayoutSettled(fitFocusedCommunity);
    simulation.on('end.community', () => { fitFocusedCommunity(); simulation.on('end.community', null); });
    setTimeout(fitFocusedCommunity, 1400);
  }

  /* ?institution=<id> URL 参数：从详情页"所属机构"徽标跳入时聚焦该机构，
     与机构筛选 checkbox 同源（activeInstitutions），布局稳定后框定可见节点 */
  const institutionParam = new URLSearchParams(location.search).get('institution');
  if (institutionParam && institutionMetaMap.has(institutionParam)) {
    activeInstitutions.add(institutionParam);
    renderInstitutionFilterSection();
    applyFilters();
    updateFilterCount();
    openFilterAccordionSection('filter-institution-section');
    let instFitDone = false;
    const fitFocusedInstitution = () => {
      if (instFitDone) return;
      instFitDone = true;
      fitToVisibleNodes();
    };
    onInitialLayoutSettled(fitFocusedInstitution);
    simulation.on('end.institution', () => { fitFocusedInstitution(); simulation.on('end.institution', null); });
    setTimeout(fitFocusedInstitution, 1400);
  }

  const focusId = new URLSearchParams(location.search).get('focus');
  if (focusId) {
    const focusNode = findFocusNode(focusId);
    if (focusNode) {
      let initialFocusDone = false;
      const flyToFocus = () => {
        if (initialFocusDone) return;
        if (is3DView() && graph3dView) {
          initialFocusDone = true;
          graph3dView.focusNode(focusNode);
          presentNodeDetail(focusNode);
          return;
        }
        if (isPerspectiveView() && perspectiveController && typeof perspectiveController.focusNode === 'function') {
          initialFocusDone = true;
          perspectiveController.focusNode(focusNode.id);
          presentNodeDetail(focusNode);
          return;
        }
        if (focusNode.x == null) return;
        initialFocusDone = true;
        const scale = 2.2;
        svg.transition().duration(700).call(
          zoom.transform,
          d3.zoomIdentity
            .translate(W / 2 - scale * focusNode.x, H / 2 - scale * focusNode.y)
            .scale(scale)
        );
        presentNodeDetail(focusNode);
      };
      onInitialLayoutSettled(flyToFocus);
      simulation.on('end.focus', () => { flyToFocus(); simulation.on('end.focus', null); });
      setTimeout(flyToFocus, 1400);
    }
  }

  // 供验证脚本读取 2D 力模拟加热态（非业务 UI）
  window.__RN_GRAPH2D_DEBUG__ = {
    alpha: () => simulation.alpha(),
    alphaTarget: () => simulation.alphaTarget(),
    timelineAnimating: () => timelineAnimating,
    timelinePlaying: () => timelinePlaying,
    timelineIdx: () => timelineIdx,
    timelineTotal: () => timelineTotal,
    timelineOrderPreview: () => sortNodesByTimeline(nodes).map(n => ({
      id: n.id,
      added: n._addedDate || null,
      activity: n._activityDate || null,
      ts: timelineTsOf(n),
    })),
    timeline3D: () => timeline3D,
    visibility: () => {
      const svgEl = document.getElementById('graph-canvas');
      const svgDisplay = svgEl ? window.getComputedStyle(svgEl).display : 'none';
      let shown = 0;
      let hidden = 0;
      let peNone = 0;
      node.each(function () {
        const opRaw = this.style.opacity;
        const op = opRaw === '' || opRaw == null ? 1 : parseFloat(opRaw);
        const circle = this.querySelector('.node-circle');
        const fo = circle ? parseFloat(circle.getAttribute('fill-opacity') || '1') : 0;
        const visible = svgDisplay !== 'none' && op > 0.15 && fo > 0.05;
        if (visible) shown += 1; else hidden += 1;
        if (this.style.pointerEvents === 'none') peNone += 1;
      });
      return {
        svgDisplay,
        shown,
        hidden,
        peNone,
        timelineAnimating,
        timelinePlaying,
        timeline3D,
        timelineIdx,
        simNodes: simulation.nodes().length,
        total: nodes.length,
        countText: document.getElementById('graph-node-count')?.textContent || '',
        canvas3dHidden: !!(graphCanvas3d && graphCanvas3d.hidden),
        graph3dCounts: (graph3dView && typeof graph3dView.getGraphDataCounts === 'function')
          ? graph3dView.getGraphDataCounts() : null,
      };
    },
    // G0 基线测量：分离力 tick / DOM 写入 / 社区标签三段耗时（非业务 UI）
    stop: () => simulation.stop(),
    simNodeCount: () => simulation.nodes().length,
    simLinkCount: () => {
      const f = simulation.force('link');
      return f && f.links ? f.links().length : -1;
    },
    tickOnce: () => simulation.tick(),
    syncDom: () => syncGraphDomFromSimulation(),
    syncCommunityLabels: () => updateCommunityLabels(),
    // G4：边改 canvas 后 DOM 侧只剩节点，边的成本在此单独计时
    drawEdges: () => drawEdges(),
    edgeDrawnCount: () => edgeDrawnCount,
    edgePaintMode: () => edgePaintMode,
    edgeCanvasSize: () => (edgeCanvas
      ? { w: edgeCanvas.width, h: edgeCanvas.height, dpr: edgeCanvasDpr }
      : null),
    applyFilters: () => applyFilters(),
    // 侧栏打开耗时测量（非业务 UI）
    openSidebarById: (id) => { const n = nodeById2D.get(id); if (n) openSidebar(n); return !!n; },
    // G2 回归：浮窗里的「显示节点名称」开关已隐藏，验证标签路径需从此处驱动
    setShowNodeLabels: (on) => setShowNodeLabels(on),
    // G2 基线测量：取度数最高的若干节点 id，供 3D 悬停刷新计时使用
    topNodeIds: (n) => nodes.toSorted((a, b) => (b._degree || 0) - (a._degree || 0))
      .slice(0, Math.max(1, n || 5))
      .map(d => d.id),
    spatialViewMode: () => spatialViewMode,
    setSpatialViewMode: (mode, opts) => requestSpatialViewMode(mode, opts),
    perspective: () => (perspectiveController ? perspectiveController.getDebugState() : null),
    perspectiveTargets: (limit) => (perspectiveController && perspectiveController.getScreenTargets ? perspectiveController.getScreenTargets(limit) : []),
    zoomTransform: () => {
      const t = d3.zoomTransform(svg.node());
      return { x: t.x, y: t.y, k: t.k };
    },
  };

})();
