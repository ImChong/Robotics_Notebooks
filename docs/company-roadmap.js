// 公司 / 实验室技术路线子页 company.html?id=<key>、lab.html?id=<key>：数据来自 company-roadmaps.json /
// lab-roadmaps.json（手工维护，节点 id 由 tests/test_company_roadmaps.py、tests/test_lab_roadmaps.py
// 校验存在于站内）。顶部视角筛选 + 搜索筛选 + 机构切换，下方为该机构的纵向时间轴；每个节点给
// 「本库笔记」与「原文」两个出口，页脚提供上一个 / 下一个。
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

  function lensBadges(company, lenses) {
    return (company.lenses || []).map(function (key) {
      return '<span class="co-lens-badge co-lens-' + esc(key) + '">' + esc(lenses[key] || key) + '</span>';
    }).join('');
  }

  function buildSearchHaystack(company) {
    var parts = [company.name || '', company.key || ''];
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

  function renderNode(node) {
    var metadata = buildNodeMetadataHtml(node.id);
    var links = '';
    if (node.id) links += '<a class="co-node-link" href="' + esc(detailHref(node.id)) + '">本库笔记 →</a>';
    if (node.url) links += extLink(node.url, '原文 ↗', 'co-node-link');
    if (node.date_source) links += extLink(node.date_source, '日期依据 ↗', 'co-node-link');
    return '<li class="co-node"' + (node.id ? ' data-node-id="' + esc(node.id) + '"' : '') + '>' +
      '<span class="co-node-date' + (node.date ? '' : ' is-empty') + '">' + esc(node.date || '时间未注明') + '</span>' +
      '<span class="co-node-dot" aria-hidden="true"></span>' +
      '<div class="co-node-card">' +
      '<div class="co-node-head"><h3 class="co-node-title">' + esc(node.title) + '</h3>' +
      '<span class="co-node-track">' + esc(node.track) + '</span></div>' +
      '<p class="co-node-desc">' + esc(node.desc) + '</p>' +
      (node.date_note ? '<p class="co-node-desc">日期口径：' + esc(node.date_note) + '</p>' : '') +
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
  }

  // 有日期的节点在跨年处插入年份分隔；未注明时间的节点保持数据里的相对顺序
  function renderTimeline(company) {
    var html = '';
    var lastYear = '';
    (company.nodes || []).forEach(function (node) {
      var year = node.date ? node.date.slice(0, 4) : '';
      if (year && year !== lastYear) {
        html += '<li class="co-year" aria-hidden="true"><span>' + esc(year) + '</span></li>';
        lastYear = year;
      }
      html += renderNode(node);
    });
    return '<ol class="co-timeline" aria-label="' + esc(company.name) + ' 技术节点">' + html + '</ol>';
  }

  function renderCompany(company, lenses) {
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
      renderTimeline(company) +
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

  function render(data) {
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
    var body = company
      ? renderCompany(company, lenses) + renderPager(companies, index)
      : '<p class="data-meta">未找到' + KIND.noun + '「' + esc(key) + '」，请从上方选择。</p>';
    mount.innerHTML = renderSwitcher(companies, lenses, company) + body;
    if (company) {
      document.title = company.name + ' 技术路线 | Robotics Notebooks';
    }
    bindSwitcherControls();
    // 窄屏机构条横向滚动时，把当前机构滚进可视区（.co-tabs 为 relative，offsetLeft 相对它）
    var active = mount.querySelector('.co-tab.is-active');
    var bar = mount.querySelector('.co-tabs');
    if (active && bar && bar.scrollWidth > bar.clientWidth) {
      bar.scrollLeft = active.offsetLeft - (bar.clientWidth - active.offsetWidth) / 2;
    }
  }

  // 元数据与路线数据并行请求：先秒出时间线正文，link-graph 到达后再渐进补全节点徽标，避免整页被 700 KB 图谱阻塞。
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
