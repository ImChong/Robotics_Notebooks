/* global Plotly, RNGraphTooltip, RNWikiTypeLabels, RNDepthFilters */
(function () {
  var tabs = document.getElementById('trend-tabs');
  var status = document.getElementById('trend-status');
  var legend = document.getElementById('trend-legend');
  var rangeBar = document.getElementById('trend-range');
  var stackBar = document.getElementById('trend-stack');
  var activityBar = document.getElementById('trend-activity');
  var chart = document.getElementById('trend-chart');
  var description = document.getElementById('trend-description');
  var defaultDescription = description.textContent;

  function getJSON(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error(r.status + ' ' + url);
      return r.json();
    });
  }

  var DAY_MS = 86400000;
  var NODE_BAR_WIDTH = 0.8 * DAY_MS;
  var NODE_STACK_MODES = {
    community: { label: '社区', description: '主社区', key: function (n) { return n.community; } },
    type: { label: '类型', description: '页面类型', key: function (n) { return n.type || ''; } },
    opensource: { label: '开源', description: '源码仓库关联状态', key: function (n) { return n.has_repo ? 'open' : 'closed'; } },
    health: { label: '健康度', description: '节点健康度', key: function (n) { return String(Math.max(0, Math.min(3, n.health_score || 0))); } }
  };
  var nodeStackMode = 'community';
  var dailyIncludeMaintained = false;
  var OPEN_SOURCE_COLORS = { open: '#2dd4bf', closed: '#fb7185' };

  function healthColors(theme) {
    return theme === 'light'
      ? ['#ef4444', '#ea580c', '#ca8a04', '#16a34a']
      : ['#f87171', '#fb923c', '#facc15', '#4ade80'];
  }

  function nodeTrendGroups(graph, mode, theme) {
    var colors;
    if (mode === 'type') {
      var count = {};
      graph.nodes.forEach(function (n) { count[n.type || ''] = (count[n.type || ''] || 0) + 1; });
      colors = RNGraphTooltip.GRAPH_NODE_TYPE_COLOR;
      return Object.keys(count).sort(function (a, b) { return count[b] - count[a]; }).map(function (id) {
        var zh = RNWikiTypeLabels.formatChinese(id);
        var en = RNWikiTypeLabels.EN[id];
        return { id: id, label: en && en !== zh ? zh + '（' + en + '）' : zh,
          color: colors[id] || colors[''], size: count[id] };
      });
    }
    if (mode === 'opensource') {
      return [
        { id: 'open', label: '开源', color: OPEN_SOURCE_COLORS.open, showEmpty: true },
        { id: 'closed', label: '未开源', color: OPEN_SOURCE_COLORS.closed, showEmpty: true }
      ];
    }
    if (mode === 'health') {
      colors = healthColors(theme);
      return [3, 2, 1, 0].map(function (score) {
        return { id: String(score), label: score + ' 分', color: colors[score], showEmpty: true };
      });
    }
    colors = RNGraphTooltip.buildCommunityColorMap(graph.communities);
    return RNGraphTooltip.getSortedCommunities(graph.communities).map(function (c) {
      return { id: c.id, label: c.label, color: colors[c.id], size: c.size };
    });
  }

  // 行分类保持不变，四个标签只切换条形内部的分组；均从同一批现存节点逐一计数。
  function buildNodeCounts(graph, rowMode, stackMode, theme) {
    function groupsFor(mode) {
      var groups = nodeTrendGroups(graph, mode, theme);
      var known = new Set(groups.map(function (g) { return g.id; }));
      if (graph.nodes.some(function (n) { return !known.has(NODE_STACK_MODES[mode].key(n)); })) {
        groups.push({ id: '__unclassified__', label: '未分类', color: '#64748b' });
      }
      return groups;
    }
    var rows = groupsFor(rowMode);
    var groups = rowMode === stackMode ? rows : groupsFor(stackMode);
    var rowIndex = new Map(rows.map(function (g, i) { return [g.id, i]; }));
    var groupIndex = new Map(groups.map(function (g, i) { return [g.id, i]; }));
    var counts = rows.map(function () { return 0; });
    var values = groups.map(function () { return rows.map(function () { return 0; }); });
    graph.nodes.forEach(function (n) {
      var rowKey = NODE_STACK_MODES[rowMode].key(n);
      var groupKey = NODE_STACK_MODES[stackMode].key(n);
      var r = rowIndex.get(rowIndex.has(rowKey) ? rowKey : '__unclassified__');
      var c = groupIndex.get(groupIndex.has(groupKey) ? groupKey : '__unclassified__');
      counts[r] += 1;
      values[c][r] += 1;
    });
    var included = rows.map(function (_, i) { return i; }).filter(function (i) {
      return counts[i] > 0 || rows[i].showEmpty;
    });
    var total = graph.nodes.length;
    var summary;
    if (rowMode === 'community' || rowMode === 'type') {
      summary = included.length + (rowMode === 'community' ? ' 个社区' : ' 种类型') + '，合计 ' + total + ' 节点';
    } else if (rowMode === 'opensource') {
      var open = counts[rowIndex.get('open')];
      summary = '开源 ' + open + ' / ' + total + ' 节点（' + (100 * open / Math.max(total, 1)).toFixed(1) + '%）';
    } else {
      var sum = rows.reduce(function (s, g, i) { return s + Number(g.id) * counts[i]; }, 0);
      summary = total + ' 个节点，平均 ' + (sum / Math.max(total, 1)).toFixed(2) + ' 分；' +
        rows.map(function (g, i) {
          return g.label + ' ' + counts[i] + '（' + (100 * counts[i] / Math.max(total, 1)).toFixed(1) + '%）';
        }).join('、');
    }
    return {
      cats: included.map(function (i) { return String(rows[i].label || rows[i].id).replace(/\s*社区\s*$/, ''); }),
      links: rowMode === 'community' ? included.map(function (i) {
        return rows[i].id === '__unclassified__' ? null : 'hubs.html?community=' + encodeURIComponent(rows[i].id);
      }) : undefined,
      series: rowMode === stackMode ? [{
        values: included.map(function (i) { return counts[i]; }),
        color: included.map(function (i) { return rows[i].color; })
      }] : groups.map(function (g, c) {
        return { name: stackMode === 'community' ? RNGraphTooltip.shortenCommunityLabel(g.label) : g.label,
          color: g.color, values: included.map(function (i) { return values[c][i]; }) };
      }).filter(function (g, i) { return groups[i].showEmpty || g.values.some(function (n) { return n > 0; }); }),
      showLegend: rowMode !== stackMode,
      total: summary
    };
  }

  function nodeCounts(rowMode) {
    var mode = nodeStackMode;
    var theme = document.documentElement.getAttribute('data-theme');
    return linkGraph().then(function (g) { return buildNodeCounts(g, rowMode, mode, theme); });
  }

  // 按日计数 → 累计序列
  function cumulative(daily) {
    var total = 0;
    return { x: daily.x, y: daily.y.map(function (n) { return (total += n); }) };
  }
  function dailyFromDates(dates) {
    var byDay = {};
    dates.forEach(function (d) { byDay[d] = (byDay[d] || 0) + 1; });
    var x = Object.keys(byDay).sort();
    return { x: x, y: x.map(function (d) { return byDay[d]; }) };
  }

  // 每日定时任务记录的星标总数快照 [[日期, 总数], ...]（按需加载）
  var starCountsPromise = null;
  function starCounts() {
    return starCountsPromise || (starCountsPromise = getJSON('exports/star-history.json').then(function (d) {
      return { x: d.counts.map(function (c) { return c[0]; }), y: d.counts.map(function (c) { return c[1]; }) };
    }));
  }

  // link-graph / wiki-activity 是紧凑格式，用 main.js 的共享还原逻辑展开（见 expandLinkGraph / expandWikiActivity）；
  // main.js 在本脚本之后同步/延后加载，首包命中缓存时需等 DOM 脚本执行完毕后再展开。
  function afterDomScripts() {
    if (window.RNExportFormats || typeof document === 'undefined' || document.readyState !== 'loading' || typeof document.addEventListener !== 'function') {
      return Promise.resolve();
    }
    return new Promise(function (resolve) {
      document.addEventListener('DOMContentLoaded', function () { resolve(); }, { once: true });
    });
  }
  function expandExport(kind, data) {
    var formats = window.RNExportFormats;
    return formats && typeof formats[kind] === 'function' ? formats[kind](data) : data;
  }

  var wikiActivityPromise = null;
  function wikiActivity() {
    return wikiActivityPromise || (wikiActivityPromise = Promise.all([getJSON('exports/wiki-activity.json'), afterDomScripts()]).then(function (pair) {
      return expandExport('expandWikiActivity', pair[0]);
    }));
  }

  var addedNodesPromise = null;
  function addedNodes() {
    return addedNodesPromise || (addedNodesPromise = wikiActivity().then(function (a) {
      var out = [];
      (a.days || []).forEach(function (d) {
        (d.nodes || []).forEach(function (n) {
          if (n.action === 'added') out.push({ date: d.date, path: n.path || '', detailId: n.detail_id });
        });
      });
      return out;
    }));
  }

  var allActivityNodesPromise = null;
  function allActivityNodes() {
    return allActivityNodesPromise || (allActivityNodesPromise = wikiActivity().then(function (a) {
      var out = [];
      (a.days || []).forEach(function (d) {
        (d.nodes || []).forEach(function (n) {
          out.push({ date: d.date, path: n.path || '', detailId: n.detail_id });
        });
      });
      return out;
    }));
  }

  // 社区、节点趋势及分类统计共用当前图谱快照，按需加载。
  var linkGraphPromise = null;
  function linkGraph() {
    return linkGraphPromise || (linkGraphPromise = Promise.all([getJSON('exports/link-graph.json'), afterDomScripts()]).then(function (pair) {
      return expandExport('expandLinkGraph', pair[0]);
    }));
  }

  function buildNodeTrends(entries, graph, mode, theme, includeMaintained) {
    mode = mode || 'community';
    var groups = nodeTrendGroups(graph, mode, theme);
    var known = new Set(groups.map(function (c) { return c.id; }));
    var byPath = new Map(graph.nodes.map(function (n) { return [n.id, n]; }));
    var unclassified = '__unclassified__';
    var seen = new Set();
    var used = new Set();
    var byDay = new Map();
    // 仅新增口径下重复路径只计最早的新增日；含维护口径下按日去重（同日同一节点只计一次）。
    // 缺路径时可用详情 ID 去重，仍归为未分类。
    entries.toSorted(function (a, b) { return a.date.localeCompare(b.date); }).forEach(function (entry) {
      var rawKey = entry.path || (entry.detailId && 'detail:' + entry.detailId);
      var key = rawKey && (includeMaintained ? entry.date + '\0' + rawKey : rawKey);
      if (key && seen.has(key)) return;
      if (key) seen.add(key);
      var node = byPath.get(entry.path);
      var id = node && NODE_STACK_MODES[mode].key(node);
      if (!known.has(id)) id = unclassified;
      used.add(id);
      if (!byDay.has(entry.date)) byDay.set(entry.date, new Map());
      var counts = byDay.get(entry.date);
      counts.set(id, (counts.get(id) || 0) + 1);
    });

    var dates = Array.from(byDay.keys());
    var x = [];
    for (var t = Date.parse(dates[0]), end = Date.parse(dates[dates.length - 1]); t <= end; t += DAY_MS) {
      x.push(new Date(t).toISOString().slice(0, 10));
    }
    var series = groups.concat([{ id: unclassified, label: '未分类' }]).filter(function (c) {
      return x.length && (c.showEmpty || c.size > 0 || used.has(c.id));
    }).map(function (c) {
      var daily = x.map(function (date) { return byDay.get(date)?.get(c.id) || 0; });
      return { id: c.id, name: RNGraphTooltip.shortenCommunityLabel(c.label || c.id),
        color: c.color || '#64748b', daily: daily, cumulative: cumulative({ x: x, y: daily }).y };
    });
    var daily = x.map(function (_, i) {
      return series.reduce(function (sum, c) { return sum + c.daily[i]; }, 0);
    });
    return { x: x, series: series, daily: daily, cumulative: cumulative({ x: x, y: daily }).y };
  }

  var nodeTrendCache = new Map();
  function nodeTrends(includeMaintained) {
    var withMaintained = !!includeMaintained;
    var mode = nodeStackMode;
    var theme = mode === 'health' ? document.documentElement.getAttribute('data-theme') : 'dark';
    var key = mode + '/' + theme + '/' + (withMaintained ? 'all' : 'added');
    if (!nodeTrendCache.has(key)) {
      var source = withMaintained ? allActivityNodes() : addedNodes();
      nodeTrendCache.set(key, Promise.all([source, linkGraph()]).then(function (data) {
        return buildNodeTrends(data[0], data[1], mode, theme, withMaintained);
      }));
    }
    return nodeTrendCache.get(key);
  }

  var graphStatsPromise = null;
  function graphStats() {
    return graphStatsPromise || (graphStatsPromise = getJSON('exports/graph-stats.json'));
  }
  var companyRoadmapsPromise = null;
  function companyRoadmaps() {
    return companyRoadmapsPromise || (companyRoadmapsPromise = getJSON('company-roadmaps.json'));
  }
  var labRoadmapsPromise = null;
  function labRoadmaps() {
    return labRoadmapsPromise || (labRoadmapsPromise = getJSON('lab-roadmaps.json'));
  }

  // 时间线的两类机构：点击跳回各自路线页；配色为分类色板第 1 / 2 槽（蓝 / 橙），
  // 已按站点浅色 #ffffff、深色 #191919 底色校验色觉区分与对比度
  var ORG_KINDS = {
    company: { label: '公司', unit: '家', page: 'company.html', symbol: 'circle', glyph: '●',
      color: { light: '#2a78d6', dark: '#3987e5' } },
    lab: { label: '实验室', unit: '个', page: 'lab.html', symbol: 'diamond', glyph: '◆',
      color: { light: '#eb6834', dark: '#d95926' } }
  };

  // 每个机构一行；同月节点合并为一个点，未注明日期的节点只计数不绘制
  function ganttRows(orgs, kind) {
    return window.OrgRouteOrder.sort(orgs).map(function (org) {
      var orgKind = kind || org.kind;
      var byDate = {};
      var undated = 0;
      (org.nodes || []).forEach(function (n) {
        if (!n.date) { undated += 1; return; }
        (byDate[n.date] || (byDate[n.date] = [])).push(n.title + '（' + n.track + '）');
      });
      return {
        key: org.key,
        name: org.name,
        kind: orgKind,
        year: org.founded_year,
        href: ORG_KINDS[orgKind].page + '?id=' + encodeURIComponent(org.key),
        undated: undated,
        points: Object.keys(byDate).sort().map(function (d) { return { date: d, items: byDate[d] }; })
      };
    });
  }
  function ganttData(allRows) {
    var dated = 0;
    var undated = 0;
    var orgCount = {};
    allRows.forEach(function (r) {
      undated += r.undated;
      r.points.forEach(function (p) { dated += p.items.length; });
    });
    var rows = allRows.filter(function (r) { return r.points.length; });
    rows.forEach(function (r) { orgCount[r.kind] = (orgCount[r.kind] || 0) + 1; });
    var dates = rows.map(function (r) { return r.points[0].date; })
      .concat(rows.map(function (r) { return r.points[r.points.length - 1].date; })).sort();
    var orgs = Object.keys(ORG_KINDS).filter(function (k) { return orgCount[k]; }).map(function (k) {
      return orgCount[k] + ' ' + ORG_KINDS[k].unit + ORG_KINDS[k].label;
    });
    return {
      rows: rows,
      first: dates[0],
      last: dates[dates.length - 1],
      total: orgs.join('、') + '，' + dated + ' 个已注明日期的节点'
        + (dates.length ? '（' + dates[0] + ' → ' + dates[dates.length - 1] + '）' : '')
        + (undated ? '；另有 ' + undated + ' 个未注明日期的节点未绘制' : '')
    };
  }

  function depthDaily() {
    return addedNodes().then(function (n) {
      return dailyFromDates(n.filter(function (v) { return /^roadmap\/depth-/.test(v.path); })
        .map(function (v) { return v.date; }));
    });
  }

  var VIEWS = [
    { id: 'stars', label: '星数趋势', unit: '星标', kind: 'line',
      load: function () { return starCounts(); } },
    { id: 'stars-daily', label: '每日星数', unit: '新增星标', kind: 'bar',
      load: function () {
        // 相邻快照之差；有取消星标时可能为负
        return starCounts().then(function (s) {
          return { x: s.x, y: s.y.map(function (n, i) { return n - (i ? s.y[i - 1] : 0); }) };
        });
      } },
    { id: 'nodes', label: '节点数趋势', unit: '节点', kind: 'line', nodeTrend: true,
      load: function () { return nodeTrends(false); } },
    { id: 'nodes-daily', label: '每日节点数', unit: '新增节点', kind: 'bar', nodeTrend: true, hasMaintainedToggle: true,
      load: function () { return nodeTrends(dailyIncludeMaintained); } },
    { id: 'depth', label: '纵深数趋势', unit: '纵深路线', kind: 'line', hidden: true,
      load: function () { return depthDaily().then(cumulative); } },
    { id: 'depth-daily', label: '每日纵深数', unit: '新增纵深路线', kind: 'bar', hidden: true,
      load: depthDaily },
    // 社区 / 类型 / 开源 / 健康度共用图谱快照，行分类与堆叠依据可交叉组合。
    { id: 'communities', label: '社区节点数', unit: '节点', kind: 'category', rowMode: 'community',
      load: function () { return nodeCounts('community'); } },
    { id: 'type-nodes', label: '类型节点数', unit: '节点', kind: 'category', rowMode: 'type',
      load: function () { return nodeCounts('type'); } },
    { id: 'opensource-nodes', label: '开源节点数', unit: '节点', kind: 'category', rowMode: 'opensource',
      load: function () { return nodeCounts('opensource'); } },
    { id: 'health-nodes', label: '健康度节点数', unit: '节点', kind: 'category', rowMode: 'health',
      load: function () { return nodeCounts('health'); } },
    { id: 'depth-nodes', label: '路线收录节点数', unit: '节点', kind: 'category',
      load: function () {
        // 仅使用各 roadmap 知识地图的 related_items 收录清单，分类与健康度共享同一去重后的节点集合。
        // graph-stats.json 生成各路线的四维计数；link-graph.json 仅提供社区、类型的标签与配色。
        return Promise.all([graphStats(), linkGraph()]).then(function (data) {
          var D = RNDepthFilters;
          var mode = nodeStackMode;
          var nameByPath = {};
          var orderByPath = {};
          D.DEPTH_ORDER.forEach(function (k, i) {
            var path = D.depthHubPath(k);
            nameByPath[path] = D.DEPTH_META[k].label;
            orderByPath[path] = i;
          });
          var rows = (data[0].route_health || []).map(function (r) {
            var n = r.counts.reduce(function (a, c) { return a + c; }, 0);
            var path = 'roadmap/' + r.detail_id.replace(/^roadmap-/, '') + '.md';
            return {
              id: r.detail_id, counts: r.counts, n: n,
              communities: r.communities, types: r.types, opensource: r.opensource,
              avg: (r.counts[1] + 2 * r.counts[2] + 3 * r.counts[3]) / Math.max(n, 1),
              name: nameByPath[path] || r.label,
              order: orderByPath[path] === undefined ? D.DEPTH_ORDER.length : orderByPath[path]
            };
          }).sort(function (a, b) { return a.order - b.order || a.id.localeCompare(b.id); });
          function breakdown(row) {
            if (mode === 'health') {
              return Object.fromEntries(row.counts.map(function (n, score) { return [String(score), n]; }));
            }
            return row[mode === 'community' ? 'communities' : mode === 'type' ? 'types' : 'opensource'];
          }
          if (mode !== 'health' && rows.some(function (r) { return !breakdown(r); })) {
            throw new Error('路线分组数据未生成，请更新 graph-stats.json');
          }
          var included = new Set();
          rows.forEach(function (r) {
            Object.entries(breakdown(r)).forEach(function (entry) {
              if (entry[1] > 0) included.add(entry[0]);
            });
          });
          var groups = nodeTrendGroups(data[1], mode, document.documentElement.getAttribute('data-theme'))
            .filter(function (g) { return mode === 'health' || mode === 'opensource' || included.has(g.id); });
          var known = new Set(groups.map(function (g) { return g.id; }));
          included.forEach(function (id) {
            if (!known.has(id)) {
              groups.push({ id: id, label: mode === 'type' ? RNWikiTypeLabels.formatChinese(id) : id,
                color: '#94a3b8' });
            }
          });
          var series = groups.map(function (g) {
            return {
              name: mode === 'community' ? RNGraphTooltip.shortenCommunityLabel(g.label) : g.label,
              color: g.color,
              values: rows.map(function (r) { return breakdown(r)[g.id] || 0; })
            };
          });
          var sum = rows.reduce(function (n, r) { return n + r.n; }, 0);
          var stackedSum = series.reduce(function (n, s) {
            return n + s.values.reduce(function (a, b) { return a + b; }, 0);
          }, 0);
          if (sum !== stackedSum) throw new Error('路线分组数量与收录节点数量不一致');
          return {
            cats: rows.map(function (r) {
              return r.name + (mode === 'health' ? ' · 均 ' + r.avg.toFixed(2) : '');
            }),
            links: rows.map(function (r) { return 'roadmap.html?id=' + encodeURIComponent(r.id); }),
            series: series,
            total: rows.length + ' 条路线，合计 ' + sum +
              ' 节点次（以各路线知识地图收录为准，路线内去重；一个节点可属多条路线；按历史顺序排列，主路线置顶）'
          };
        });
      } }
  ];
  // 公司 / 实验室节点数：顺序与首页一致；同一机构内按知识节点 ID 去重，跨机构分别计数。
  // 四种堆叠依据共享同一收录清单，点击条形或名称跳到该机构的路线页。
  function orgNodeCounts(g, orgs, mode, theme) {
    orgs = window.OrgRouteOrder.sort(orgs);
    var groups = nodeTrendGroups(g, mode, theme);
    var known = new Set(groups.map(function (group) { return group.id; }));
    var nodes = new Map(g.nodes.map(function (n) { return [n.detail_id, n]; }));
    var count = new Map();
    var sum = 0;
    orgs.forEach(function (org, i) {
      var seen = new Set();
      (org.nodes || []).forEach(function (entry) {
        var n = nodes.get(entry.id);
        if (!n || seen.has(n.id)) return;
        seen.add(n.id);
        var key = NODE_STACK_MODES[mode].key(n);
        if (!known.has(key)) key = '__unclassified__';
        if (!count.has(key)) count.set(key, orgs.map(function () { return 0; }));
        var values = count.get(key);
        values[i] += 1;
        sum += 1;
      });
    });
    if (count.has('__unclassified__')) groups.push({ id: '__unclassified__', label: '未分类', color: '#64748b' });
    return {
      cats: orgs.map(function (org) { return org.name; }),
      links: orgs.map(function (org) { return ORG_KINDS[org.kind].page + '?id=' + encodeURIComponent(org.key); }),
      kinds: orgs.map(function (org) { return org.kind; }),
      series: groups
        .filter(function (group) { return count.has(group.id) || (group.showEmpty && orgs.length); })
        .map(function (group) {
          return { name: mode === 'community' ? RNGraphTooltip.shortenCommunityLabel(group.label) : group.label,
            values: count.get(group.id) || orgs.map(function () { return 0; }), color: group.color };
        }),
      showLegend: true,
      sum: sum
    };
  }
  function withKind(orgs, kind) {
    return (orgs || []).map(function (org) { return Object.assign({ kind: kind }, org); });
  }
  VIEWS.push({ id: 'company-nodes', label: '公司节点数', unit: '节点', kind: 'category', orgNodes: true,
    load: function () {
      var mode = nodeStackMode;
      var theme = document.documentElement.getAttribute('data-theme');
      return Promise.all([linkGraph(), companyRoadmaps()]).then(function (data) {
        var s = orgNodeCounts(data[0], withKind(data[1].companies, 'company'), mode, theme);
        s.total = s.cats.length + ' 家公司，合计 ' + s.sum + ' 节点次（公司内去重，一个节点可属多家公司）';
        return s;
      });
    } });
  VIEWS.push({ id: 'lab-nodes', label: '实验室节点数', unit: '节点', kind: 'category', orgNodes: true,
    load: function () {
      var mode = nodeStackMode;
      var theme = document.documentElement.getAttribute('data-theme');
      return Promise.all([linkGraph(), labRoadmaps()]).then(function (data) {
        var s = orgNodeCounts(data[0], withKind(data[1].labs, 'lab'), mode, theme);
        s.total = s.cats.length + ' 个实验室，合计 ' + s.sum + ' 节点次（实验室内去重，一个节点可属多个实验室）';
        return s;
      });
    } });
  // 公司与实验室合并：同样优先成立年份、回退最早节点；同时间公司在前。
  VIEWS.push({ id: 'org-nodes', label: '公司 + 实验室节点数', unit: '节点', kind: 'category', orgNodes: true,
    load: function () {
      var mode = nodeStackMode;
      var theme = document.documentElement.getAttribute('data-theme');
      return Promise.all([linkGraph(), companyRoadmaps(), labRoadmaps()]).then(function (data) {
        var orgs = withKind(data[1].companies, 'company').concat(withKind(data[2].labs, 'lab'));
        var s = orgNodeCounts(data[0], orgs, mode, theme);
        var companies = s.kinds.filter(function (k) { return k === 'company'; }).length;
        s.marked = true;
        s.total = companies + ' 家公司、' + (orgs.length - companies) + ' 个实验室，合计 ' + s.sum +
          ' 节点次（机构内去重，一个节点可属多个机构；名称前 ● 为公司、◆ 为实验室）';
        return s;
      });
    } });
  // 路线甘特图：每个机构一行（共用首页的时间排序），同月节点合并为一个点
  VIEWS.push({ id: 'company-timeline', label: '公司时间线', unit: '节点', kind: 'gantt',
    load: function () {
      return companyRoadmaps().then(function (data) {
        return ganttData(ganttRows(data.companies, 'company'));
      });
    } });
  VIEWS.push({ id: 'lab-timeline', label: '实验室时间线', unit: '节点', kind: 'gantt',
    load: function () {
      return labRoadmaps().then(function (data) {
        return ganttData(ganttRows(data.labs, 'lab'));
      });
    } });
  // 公司与实验室合并：按相同时间口径交错排列，用颜色和点形区分两类机构
  VIEWS.push({ id: 'org-timeline', label: '公司 + 实验室时间线', unit: '节点', kind: 'gantt',
    load: function () {
      return Promise.all([companyRoadmaps(), labRoadmaps()]).then(function (data) {
        var orgs = withKind(data[0].companies, 'company').concat(withKind(data[1].labs, 'lab'));
        return ganttData(ganttRows(orgs));
      });
    } });
  // 暂时隐藏的视图（纵深数趋势 / 每日纵深数）
  VIEWS = VIEWS.filter(function (v) { return !v.hidden; });

  var touch = window.matchMedia('(pointer: coarse)').matches;
  var plotlyPromise = null;
  var PLOTLY_CDN_URL = 'https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js';
  var PLOTLY_CDN_INTEGRITY = 'sha384-cCVCZkAjYNxaYKbM8lsArLznDF/SvMFr1jcZrvOpSTCa0W40ZAdLzHCEulnUa5i7';
  function loadScript(src, attrs) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = src;
      s.async = true;
      if (attrs && attrs.integrity) {
        s.integrity = attrs.integrity;
        s.crossOrigin = attrs.crossOrigin || 'anonymous';
      }
      if (attrs && attrs.referrerPolicy) {
        s.referrerPolicy = attrs.referrerPolicy;
      }
      s.onload = function () { resolve(); };
      s.onerror = function () { reject(new Error('Failed to load ' + src)); };
      document.head.appendChild(s);
    });
  }
  function ensurePlotly() {
    if (window.Plotly) return Promise.resolve(window.Plotly);
    if (plotlyPromise) return plotlyPromise;
    plotlyPromise = loadScript('vendor/plotly.min.js')
      .then(function () {
        if (window.Plotly) return window.Plotly;
        throw new Error('Plotly missing after vendor load');
      })
      .catch(function () {
        return loadScript(PLOTLY_CDN_URL, {
          integrity: PLOTLY_CDN_INTEGRITY,
          crossOrigin: 'anonymous',
          referrerPolicy: 'no-referrer'
        })
          .then(function () {
            if (window.Plotly) return window.Plotly;
            throw new Error('Plotly missing after CDN fallback');
          });
      })
      .catch(function (err) {
        plotlyPromise = null;
        throw err;
      });
    return plotlyPromise;
  }
  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }
  var narrowMq = window.matchMedia('(max-width: 640px)');
  var current = null;
  // Plotly 调用串行化：上一次 react 未完成时再 react 会留下错乱的内部状态
  //（范围滑条被撑到 2000-01-01），拖动滑条后坐标轴随之跑偏
  var drawing = Promise.resolve();
  var renderVersion = 0;
  var hiddenGroups = new Map(Object.keys(NODE_STACK_MODES).map(function (mode) { return [mode, new Set()]; }));
  function render(view) {
    var version = ++renderVersion;
    if (legend.classList.contains('trend-legend--interactive')) legend.hidden = true;
    current = view;
    var stackable = !!view.nodeTrend || view.id === 'depth-nodes' || !!view.rowMode || !!view.orgNodes;
    var hasMaintainedToggle = !!view.hasMaintainedToggle;
    var includeMaintained = hasMaintainedToggle && dailyIncludeMaintained;
    stackBar.hidden = !stackable;
    stackBar.querySelectorAll('button').forEach(function (b) {
      var active = b.dataset.stack === nodeStackMode;
      b.className = 'home-hub-tab' + (active ? ' is-active' : '');
      b.setAttribute('aria-pressed', String(active));
    });
    activityBar.hidden = !hasMaintainedToggle;
    activityBar.querySelectorAll('button[data-activity]').forEach(function (b) {
      var active = (b.dataset.activity === 'all') === includeMaintained;
      b.className = 'home-hub-tab' + (active ? ' is-active' : '');
      b.setAttribute('aria-pressed', String(active));
    });
    description.textContent = view.orgNodes
      ? '统计各机构技术路线收录的现存节点，机构内去重；同一节点可属多个机构。按' +
        NODE_STACK_MODES[nodeStackMode].description + '堆叠，切换标签不改变每行节点总数。' +
        '机构按成立年份从早到晚排列，未注明时按最早知识节点日期，两者均缺失时置后。' +
        (nodeStackMode === 'opensource' ? '开源表示已关联源码仓库。' : '')
      : view.rowMode
      ? '统计当前知识图谱中的全部节点，按' + NODE_STACK_MODES[view.rowMode].description + '分行，按' +
        NODE_STACK_MODES[nodeStackMode].description + '着色' + (view.rowMode === nodeStackMode ? '。' : '堆叠。') +
        '切换标签不改变每行节点总数。' +
        (view.rowMode === 'opensource' || nodeStackMode === 'opensource' ? '开源表示已关联源码仓库。' : '')
      : view.id === 'depth-nodes'
      ? '仅统计路线知识地图中实际收录的现存节点，路线内去重；按' +
        NODE_STACK_MODES[nodeStackMode].description + '堆叠。' +
        (nodeStackMode === 'opensource' ? '开源表示已关联源码仓库。' : '')
      : view.nodeTrend
        ? (includeMaintained
          ? '按现存页面的 Git 每日更新记录（含新增与维护，单日内去重）统计，按当前知识图谱的' + NODE_STACK_MODES[nodeStackMode].description + '归类。'
          : '按现存页面的 Git 首次加入日统计，按当前知识图谱的' + NODE_STACK_MODES[nodeStackMode].description + '回溯归类。')
          + (nodeStackMode === 'opensource' ? '开源表示已关联源码仓库。' : '')
        : defaultDescription;
    Array.prototype.forEach.call(tabs.children, function (b) {
      var active = b.dataset.view === view.id;
      b.className = 'home-hub-tab' + (active ? ' is-active' : '');
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    status.textContent = '加载中…';
    Promise.all([view.load(), ensurePlotly()]).then(function (pair) {
      var s = pair[0];
      var job = drawing.then(function () { if (version === renderVersion) return draw(view, s, includeMaintained); });
      drawing = job.catch(function () {});
      return job;
    }).catch(function (e) {
      if (version !== renderVersion) return;
      status.textContent = window.Plotly ? '加载失败：' + e.message : '图表库（Plotly）加载失败，请检查网络后刷新页面重试';
      if (stackable) legend.hidden = true;
      if (window.Plotly) Plotly.purge('trend-chart');
    });
    history.replaceState(null, '', '?view=' + view.id +
      (stackable && nodeStackMode !== 'community' ? '&stack=' + nodeStackMode : '') +
      (includeMaintained ? '&maintained=1' : ''));
  }

  function draw(view, s, includeMaintained) {
    if (current !== view) return;
    var version = renderVersion;
    var css = getComputedStyle(document.documentElement);
    var text = css.getPropertyValue('--text').trim();
    var muted = css.getPropertyValue('--text-muted').trim();
    var grid = css.getPropertyValue('--border').trim();
    var accent = css.getPropertyValue('--accent').trim();
    var bg = css.getPropertyValue('--bg').trim();
    var nodeTrend = !!view.nodeTrend;
    var hidden = hiddenGroups.get(nodeStackMode);
    var bar = view.kind === 'bar';
    rangeBar.hidden = true;
    ganttRange = null;
    legend.classList.toggle('trend-legend--interactive', nodeTrend);
    if (!nodeTrend) legend.setAttribute('aria-label', view.id === 'depth-nodes' || view.rowMode || view.orgNodes
      ? NODE_STACK_MODES[nodeStackMode].label + '图例' : '社区配色');
    // 交互图例放在两张趋势图下方，窄屏先显示时间轴和图表。
    if (nodeTrend) chart.after(legend);
    else if (legend.previousElementSibling === chart) rangeBar.before(legend);
    // 甘特图与条形图高度按行数计算；行少时（如实验室时间线 / 节点数）不再被 460px 最小高度撑出空白
    chart.style.minHeight = view.kind === 'gantt' || view.kind === 'category' ? '0' : '460px';
    if (view.kind === 'category') return drawCategory(view, s, text, muted, grid);
    if (view.kind === 'gantt') return drawGantt(view, s, text, muted, grid, bg);
    if (!nodeTrend) legend.hidden = true;
    var y = nodeTrend ? (bar ? s.daily : s.cumulative) : s.y;
    var traces = nodeTrend ? nodeTrendTraces(s, bar, text, hidden, includeMaintained) : [Object.assign(bar
      ? { type: 'bar', marker: { color: accent }, width: 0.8 * DAY_MS } // 日期不连续时固定为 0.8 天宽
      : { type: 'scatter', mode: 'lines', line: { color: accent, width: 2, shape: 'hv' } }, {
      x: s.x, y: y, hovertemplate: '%{x|%Y-%m-%d}<br>%{y} ' + view.unit + '<extra></extra>'
    })];
    var layout = {
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      // 显式高度：分类视图更高，切回时 react 不会按容器重算高度
      font: { color: text }, height: 460, margin: { t: 20, r: 20, b: 50, l: 60 },
      xaxis: {
        gridcolor: grid, type: 'date', rangeslider: { visible: true },
        // 数字日期格式，避免 Plotly 默认的英文月份（May 2026）
        tickformatstops: [
          { dtickrange: [null, DAY_MS - 1], value: '%m-%d %H:%M' },
          { dtickrange: [DAY_MS, 14 * DAY_MS], value: '%m-%d' },
          { dtickrange: [14 * DAY_MS + 1, null], value: '%Y-%m' }
        ]
      },
      yaxis: { gridcolor: grid, title: includeMaintained ? '节点' : view.unit, rangemode: 'tozero' },
      bargap: 0.2,
      modebar: { bgcolor: 'rgba(0,0,0,0)', color: muted, activecolor: text },
      // 触屏上拖拽框选会吞掉页面滚动；缩放交给下方范围滑条
      dragmode: touch ? false : 'zoom'
    };
    if (nodeTrend) {
      layout.barmode = 'stack';
      layout.showlegend = false;
      layout.hovermode = 'x unified';
      layout.hoverdistance = -1;
      layout.hoverlabel = { bgcolor: bg, bordercolor: grid, font: { color: text, size: 12 } };
      layout.xaxis.hoverformat = '%Y-%m-%d';
      layout.uirevision = view.id + (includeMaintained ? '-maintained' : '');
      if (s.x.length) {
        var firstDate = Date.parse(s.x[0]);
        var lastDate = Date.parse(s.x[s.x.length - 1]);
        // 柱图按柱边缘确定范围。累计图只有一天时仍给时间轴一个有效跨度。
        var halfWidth = bar ? NODE_BAR_WIDTH / 2 : (firstDate === lastDate ? DAY_MS / 2 : 0);
        var start = firstDate - halfWidth;
        var end = lastDate + halfWidth;
        layout.xaxis.autorangeoptions = { minallowed: start, maxallowed: end };
        // 滑条用 ISO 日期字符串，避免毫秒值经过浏览器时区转换。
        layout.xaxis.rangeslider.range = [new Date(start).toISOString(), new Date(end).toISOString()];
      }
    }
    var config = { responsive: true, displaylogo: false, displayModeBar: !touch };
    // Plotly 会把触摸和随后的模拟鼠标事件识别成双击，重置滑条选定的范围。
    if (nodeTrend && touch) config.doubleClick = false;
    var plotted = Plotly.react('trend-chart', traces, layout, config);
    var total = bar ? y.reduce(function (a, b) { return a + b; }, 0) : (y[y.length - 1] || 0);
    var statusLabel = includeMaintained ? view.label + '（含维护）' : view.label;
    var statusUnit = includeMaintained ? '节点次' : view.unit;
    status.textContent = statusLabel + '：' + (bar ? '合计 ' : '当前 ') + total + ' ' + statusUnit
      + (s.x.length ? '（' + s.x[0] + ' → ' + s.x[s.x.length - 1] + '）' : '');
    return nodeTrend ? plotted.then(function (gd) {
      if (version === renderVersion) drawNodeTrendLegend(gd, view, s.series, hidden);
      return gd;
    }) : plotted;
  }

  function nodeTrendTraces(s, daily, text, hidden, includeMaintained) {
    var key = daily ? 'daily' : 'cumulative';
    var traces = s.series.map(function (c, i) {
      // Plotly 将 uid 用于 CSS 选择器。每种堆叠模式使用独立的图层标识。
      return Object.assign({ uid: 'stack-' + nodeStackMode + '-' + i, name: c.name, x: s.x, y: c[key], hoverinfo: 'skip',
        visible: hidden.has(c.id) ? 'legendonly' : true }, daily
        ? { type: 'bar', marker: { color: c.color }, width: NODE_BAR_WIDTH }
        : { type: 'scatter', mode: 'lines', stackgroup: 'nodes', fillcolor: c.color,
          line: { color: c.color, width: 0, shape: 'hv' } });
    });
    // 合计独立于图例开关，同时为零新增的日期保留整日悬停目标。
    var names = document.createElement('span');
    var labels = s.series.map(function (c) {
      names.textContent = c.name;
      return '<br><span style="color:' + c.color + '">■</span> ' + names.innerHTML + ' ';
    });
    traces.push({ type: 'scatter', mode: daily ? 'markers' : 'lines+markers', name: '合计', x: s.x, y: s[key],
      line: { color: text, width: 1.5, shape: 'hv' }, marker: { color: text, opacity: 0 },
      customdata: s.x.map(function (_, i) {
        return s.series.map(function (c, j) { return c[key][i] ? labels[j] + c[key][i] : ''; }).join('');
      }),
      hovertemplate: '<b>' + (daily ? (includeMaintained ? '当日更新（含维护）' : '当日新增') : '截至当日') + '合计 %{y} 节点</b>%{customdata}<extra></extra>'
    });
    return traces;
  }

  function drawNodeTrendLegend(gd, view, series, hidden) {
    var version = renderVersion;
    bindChartLinks(gd, view, null);
    gd.on('plotly_unhover', function () {
      // 轻点后的兼容鼠标移出事件可能立即关闭浮窗，恢复同一次轻点的日期。
      if (trendTap?.point && performance.now() - trendTap.endedAt < 500) showTrendTap(trendTap);
    });
    legend.replaceChildren();
    legend.setAttribute('aria-label', NODE_STACK_MODES[nodeStackMode].label + '图例');
    legend.hidden = !series.length;
    series.forEach(function (c, i) {
      var item = document.createElement('li');
      var button = document.createElement('button');
      var swatch = document.createElement('i');
      button.type = 'button';
      button.setAttribute('aria-pressed', String(!hidden.has(c.id)));
      swatch.style.backgroundColor = c.color;
      swatch.setAttribute('aria-hidden', 'true');
      button.append(swatch, c.name);
      item.appendChild(button);
      legend.appendChild(item);
      button.addEventListener('click', function () {
        var visible = hidden.delete(c.id);
        if (!visible) hidden.add(c.id);
        button.setAttribute('aria-pressed', String(visible));
        var job = drawing.then(function () {
          if (version === renderVersion) return Plotly.restyle(gd, { visible: visible ? true : 'legendonly' }, [i]);
        });
        drawing = job.catch(function () {});
      });
    });
  }

  // 触屏轻点按日期定位，即使点在空白或零新增的日期也能查看明细。
  var trendTap = null;
  chart.addEventListener('pointerdown', function (ev) {
    if (!current || !current.nodeTrend || ev.pointerType !== 'touch' || !ev.target.matches('.nsewdrag')) return;
    ev.preventDefault(); // 此处只处理触摸手势，避免兼容鼠标事件盖掉日期浮窗。
    trendTap = { view: current, target: ev.target, id: ev.pointerId, x: ev.clientX, y: ev.clientY };
  });
  chart.addEventListener('pointercancel', function () { trendTap = null; });
  chart.addEventListener('pointerup', function (ev) {
    if (!trendTap || trendTap.id !== ev.pointerId) return;
    var tap = trendTap;
    if (Math.hypot(ev.clientX - tap.x, ev.clientY - tap.y) > 8) {
      trendTap = null;
      return;
    }
    var rect = tap.target.getBoundingClientRect();
    tap.point = { xpx: ev.clientX - rect.left, ypx: ev.clientY - rect.top };
    tap.endedAt = performance.now();
    showTrendTap(tap);
  });

  function showTrendTap(tap) {
    // 等 Plotly 结束触摸手势，再显示统一浮窗。
    requestAnimationFrame(function () {
      if (trendTap === tap && current === tap.view && chart.contains(tap.target)) Plotly.Fx.hover(chart, tap.point);
    });
  }

  // 社区名 / 纵深名 / 公司名做横向条形图：长标签放纵轴水平排布，不再斜排挤占图面；
  // 保持数据给出的顺序，首项在上，条末标数值；多个 series 时按社区堆叠并显示图例
  function drawCategory(view, s, text, muted, grid) {
    var narrow = narrowMq.matches;
    var totals = s.cats.map(function (_, i) {
      return s.series.reduce(function (a, t) { return a + t.values[i]; }, 0);
    });
    // 窄屏只显示中文名，完整「中文（English）」留给悬停提示
    var labels = s.cats.map(function (c) {
      return narrow ? RNGraphTooltip.shortenCommunityLabel(c) : c;
    });
    var stacked = s.series.length > 1 || s.showLegend;
    var traces = s.series.map(function (t) {
      return {
        type: 'bar', orientation: 'h', name: t.name,
        y: labels, x: t.values, customdata: s.cats, marker: { color: t.color },
        hovertemplate: '%{customdata}<br>' + (t.name ? t.name + '：' : '') + '%{x} ' + view.unit +
          (touch && s.links ? '<br><i>再点一次该条形跳转 →</i>' : '') + '<extra></extra>'
      };
    });
    // 社区配色图例用 HTML 网格：Plotly 图例在长纵轴标签旁换行不可控
    legend.innerHTML = stacked ? s.series.map(function (t) {
      return '<li><i style="background:' + esc(t.color) + '"></i>' + esc(t.name) + '</li>';
    }).join('') : '';
    legend.hidden = !stacked;
    // 有链接时名称做成文本链接；合并视图名称前加类别标记（● 公司 / ◆ 实验室，标记着色、名称保持链接色）
    var theme = document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
    var ticktext = s.links ? labels.map(function (l, i) {
      if (!s.links[i]) return esc(l);
      var k = s.marked && ORG_KINDS[s.kinds[i]];
      return (k ? '<span style="color:' + k.color[theme] + '">' + k.glyph + '</span> ' : '') +
        '<a href="' + esc(s.links[i]) + '" target="_self">' + esc(l) + '</a>';
    }) : undefined;
    var height = labels.length * (narrow ? 26 : 24) + 50;
    var max = Math.max.apply(null, [1].concat(totals));
    var plotted = Plotly.react('trend-chart', traces, {
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: text, size: narrow ? 11 : 12 }, height: height,
      margin: { t: 10, r: 12, b: 30, l: 10 },
      xaxis: { gridcolor: grid, rangemode: 'tozero', range: [0, max * 1.12], fixedrange: true },
      yaxis: { type: 'category', autorange: 'reversed', automargin: true, ticksuffix: ' ', fixedrange: true,
        tickvals: ticktext && labels, ticktext: ticktext },
      annotations: totals.map(function (v, i) {
        return { x: v, y: labels[i], text: String(v), xanchor: 'left', xshift: 4,
          showarrow: false, font: { color: muted, size: narrow ? 10 : 11 } };
      }),
      barmode: 'stack', bargap: 0.25, showlegend: false,
      modebar: { bgcolor: 'rgba(0,0,0,0)', color: muted, activecolor: text },
      dragmode: false
    }, { responsive: true, displaylogo: false, displayModeBar: false });
    status.textContent = view.label + '：' + s.total;
    return plotted.then(function (gd) {
      bindChartLinks(gd, view, s.links ? function (pt) { return s.links[pt.pointIndex]; } : null);
      return gd;
    });
  }

  // 'YYYY-MM' 前后平移若干月，给时间轴两端留白
  function shiftMonth(ym, k) {
    return new Date(Date.UTC(+ym.slice(0, 4), +ym.slice(5, 7) - 1 + k, 1)).toISOString().slice(0, 7);
  }
  function monthsBetween(a, b) {
    return (+b.slice(0, 4) - +a.slice(0, 4)) * 12 + (+b.slice(5, 7) - +a.slice(5, 7));
  }

  // 甘特图时间窗：跨度超过最短时间窗（2 年）就给出上方快捷按钮与底部范围滑条
  //（滑条左右平移 / 拖两端缩放；触屏不开拖拽，靠滑条与按钮）。
  // 每月宽度低于该值时节点（直径 9–15px）会互相压住，默认只看近 3 年，否则默认全部
  var GANTT_MIN_PX_PER_MONTH = 8;
  var GANTT_WINDOWS = [
    { years: 2, label: '近 2 年' }, { years: 3, label: '近 3 年' },
    { years: 5, label: '近 5 年' }, { years: 0, label: '全部' }
  ];
  var ganttYears = null; // null = 按上面的拥挤程度自动选；点过按钮后沿用所选范围
  var ganttRange = null; // 当前甘特图的 年数 → 范围 映射；非时间窗视图为 null
  var applyingRange = false;
  function markRange(years) {
    Array.prototype.forEach.call(rangeBar.querySelectorAll('button'), function (b) {
      var on = years !== null && +b.getAttribute('data-years') === years;
      b.className = 'home-hub-tab' + (on ? ' is-active' : '');
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }
  rangeBar.addEventListener('click', function (e) {
    var b = e.target.closest('button[data-years]');
    if (!b || !ganttRange) return;
    ganttYears = +b.getAttribute('data-years');
    markRange(ganttYears);
    var range = ganttRange(ganttYears);
    var job = drawing.then(function () {
      applyingRange = true;
      return Plotly.relayout('trend-chart', { 'xaxis.range': range });
    }).then(function () { applyingRange = false; }, function () { applyingRange = false; });
    drawing = job;
  });

  // 路线甘特图：横线连起首末节点，点为当月节点（同月多个则放大，悬停列出标题与方向）。
  // 窄屏隐藏纵轴标签，把机构名放到各自横线上方，让时间轴占满整宽；
  // 点击节点或机构名跳到对应的路线页 company.html?id=<key> / lab.html?id=<key>
  function orgLink(r) {
    return '<a href="' + esc(r.href) + '" target="_self">' + esc(r.name) + '</a>';
  }
  function drawGantt(view, s, text, muted, grid, bg) {
    var narrow = narrowMq.matches;
    var theme = document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
    var names = s.rows.map(function (r) { return r.name; });
    var kinds = Object.keys(ORG_KINDS).filter(function (k) {
      return s.rows.some(function (r) { return r.kind === k; });
    });
    var mixed = kinds.length > 1;
    // 横线按机构类别各一条 trace（单条 trace 只能有一种线色）
    var spans = kinds.map(function (k) {
      return { type: 'scatter', mode: 'lines', x: [], y: [], hoverinfo: 'skip', opacity: 0.35,
        line: { color: ORG_KINDS[k].color[theme], width: narrow ? 4 : 6 } };
    });
    var dots = { type: 'scatter', mode: 'markers', x: [], y: [], text: [], customdata: [],
      marker: { color: [], symbol: [], size: [], line: { color: bg, width: 1 } },
      hovertemplate: '%{text}<extra></extra>' };
    s.rows.forEach(function (r) {
      var p = r.points;
      var k = ORG_KINDS[r.kind];
      var span = spans[kinds.indexOf(r.kind)];
      span.x.push(p[0].date, p[p.length - 1].date, null);
      span.y.push(r.name, r.name, null);
      p.forEach(function (pt) {
        dots.x.push(pt.date);
        dots.y.push(r.name);
        dots.customdata.push(r.href);
        dots.marker.color.push(k.color[theme]);
        dots.marker.symbol.push(k.symbol);
        dots.marker.size.push(Math.min(9 + 2 * (pt.items.length - 1), 15));
        dots.text.push('<b>' + esc(r.name) + '</b>' + (mixed ? '（' + k.label + '）' : '') + ' · ' + esc(pt.date) +
          '<br>' + pt.items.map(esc).join('<br>') + (touch ? '<br><i>再点一次该节点进入' + k.label + '路线 →</i>' : ''));
      });
    });
    var rowH = narrow ? 44 : 28;
    // 窄屏首行公司名在横线上方，顶部多留 0.3 行，避免与时间轴刻度相撞
    var top = narrow ? -0.8 : -0.5;
    var full = s.first ? [shiftMonth(s.first, -1), shiftMonth(s.last, 1)] : null;
    // 桌面纵轴机构名约占图宽 1/4；窄屏名称在横线上方，时间轴占满整宽
    var plotW = document.getElementById('trend-chart').clientWidth * (narrow ? 1 : 0.75);
    var crowded = !!full && plotW / monthsBetween(full[0], full[1]) < GANTT_MIN_PX_PER_MONTH;
    var windowed = !!full && monthsBetween(full[0], full[1]) > 12 * GANTT_WINDOWS[0].years;
    var years = ganttYears === null ? (crowded ? 3 : 0) : ganttYears;
    var sliderH = 36;
    // 带滑条时绘图区不低于 72px：低于 Plotly 约 64px 的下限时它会压缩边距，滑条被挤出图底
    var plotH = Math.max((names.length - 0.5 - top) * rowH, windowed ? 72 : 0);
    if (windowed) {
      ganttRange = function (years) {
        if (!years) return full;
        var start = shiftMonth(full[1], -12 * years);
        return [start > full[0] ? start : full[0], full[1]];
      };
      rangeBar.innerHTML = GANTT_WINDOWS.map(function (w) {
        return '<button type="button" data-years="' + w.years + '">' + w.label + '</button>';
      }).join('') + '<span class="trend-range-hint">' +
        (touch ? '拖动底部滑条两端选择时间范围' : '拖动底部滑条左右平移，拖两端缩放') + '</span>';
      markRange(years);
      rangeBar.hidden = false;
    }
    var plotted = Plotly.react('trend-chart', s.rows.length ? spans.concat([dots]) : [], {
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: text, size: narrow ? 11 : 12 },
      // 滑条下方 Plotly 另留约 20–40px（小图更多），一并预留
      height: plotH + 40 + (windowed ? sliderH + 44 : 0),
      margin: { t: 30, r: 12, b: 10, l: 10 },
      xaxis: {
        type: 'date', side: 'top', gridcolor: grid, fixedrange: true,
        range: windowed ? ganttRange(years) : full || undefined,
        rangeslider: windowed
          ? { visible: true, range: full, thickness: sliderH / plotH, bordercolor: grid, borderwidth: 1, bgcolor: 'rgba(0,0,0,0)' }
          : { visible: false },
        tickformatstops: [
          { dtickrange: [null, 'M6'], value: '%Y-%m' },
          { dtickrange: ['M12', null], value: '%Y' }
        ]
      },
      // 显式反向范围：首家公司在上，且不按点的大小额外留白
      yaxis: { type: 'category', categoryarray: names, range: [names.length - 0.5, top], automargin: true,
        tickvals: names, ticktext: s.rows.map(orgLink),
        ticksuffix: ' ', showticklabels: !narrow, gridcolor: grid, fixedrange: true },
      annotations: narrow ? s.rows.map(function (r) {
        return { xref: 'paper', x: 0, y: r.name, xanchor: 'left', yanchor: 'bottom', yshift: 8,
          showarrow: false, text: orgLink(r), font: { color: muted, size: 11 } };
      }) : [],
      showlegend: false, hovermode: 'closest', hoverlabel: { align: 'left' },
      dragmode: false
    }, { responsive: true, displaylogo: false, displayModeBar: false });
    // 两类机构同图时给出图例（色块 + 点形），身份不只靠颜色
    legend.innerHTML = mixed ? kinds.map(function (k) {
      return '<li><i style="background:' + ORG_KINDS[k].color[theme] +
        (ORG_KINDS[k].symbol === 'diamond' ? ';transform:rotate(45deg) scale(.85)' : ';border-radius:50%') +
        '"></i>' + ORG_KINDS[k].label + '</li>';
    }).join('') : '';
    legend.hidden = !mixed;
    status.textContent = view.label + '：' + s.total;
    return plotted.then(function (gd) {
      gd.removeAllListeners('plotly_relayout');
      // 手动拖滑条后范围不再对应任何快捷按钮
      gd.on('plotly_relayout', function (ev) {
        if (applyingRange || !ganttRange) return;
        if (ev['xaxis.range'] || ev['xaxis.range[0]'] !== undefined) markRange(null);
      });
      bindChartLinks(gd, view, function (pt) { return pt.customdata; });
      return gd;
    });
  }

  // 点击条形 / 节点跳到对应页面（hrefOf 为空则不跳转）。react 复用同一个图表元素，
  // 先清掉旧监听；只响应绘制它的视图，切到其他视图后点击不再跳转。
  // 触屏：第一次轻点只弹出悬停提示，再点同一节点 / 条形才跳转，避免看数据时误触跳走。
  // Plotly 一次轻点会先按 touchstart、再按浏览器模拟的 mousedown 各派发一次 click，后者忽略
  function bindChartLinks(gd, view, hrefOf) {
    gd.removeAllListeners('plotly_click');
    gd.removeAllListeners('plotly_hover');
    gd.removeAllListeners('plotly_unhover');
    if (!hrefOf) return;
    var drag = function () { return gd.querySelector('.nsewdrag'); };
    var armed = null; // 已轻点一次、等待再点跳转的节点
    var lastTouch = 0;
    gd.on('plotly_click', function (ev) {
      var pt = ev.points[0];
      var href = current === view && pt && hrefOf(pt);
      if (!href) return;
      if (touch) {
        var type = ev.event && ev.event.type;
        if (type === 'touchstart') lastTouch = Date.now();
        else if (type === 'mousedown' && Date.now() - lastTouch < 1000) return;
        // 甘特图同一机构的各节点内容不同，须点同一节点；堆叠条形同一条上任意一段都算
        var same = armed && (view.kind === 'gantt'
          ? armed.curveNumber === pt.curveNumber && armed.pointNumber === pt.pointIndex
          : armed.href === href);
        if (!same) {
          armed = { curveNumber: pt.curveNumber, pointNumber: pt.pointIndex, href: href };
          Plotly.Fx.hover(gd, [armed]);
          return;
        }
        armed = null; // 返回键从往返缓存恢复本页时，不能一点就跳
      }
      window.location.href = href;
    });
    gd.on('plotly_hover', function () { if (drag()) drag().style.cursor = 'pointer'; });
    gd.on('plotly_unhover', function () {
      if (drag()) drag().style.cursor = '';
      if (!armed) return;
      // 同一次轻点里的模拟鼠标事件会立刻收起提示，补回；之后再收起（点了空白处）则取消待跳转
      if (Date.now() - lastTouch < 1000) Plotly.Fx.hover(gd, [armed]);
      else armed = null;
    });
  }

  VIEWS.forEach(function (v) {
    var b = document.createElement('button');
    b.type = 'button';
    b.textContent = v.label;
    b.dataset.view = v.id;
    b.addEventListener('click', function () { render(v); });
    tabs.appendChild(b);
  });
  // 主题或样式切换后按新配色重绘；main.js 加载时会重设同值属性，需跳过
  new MutationObserver(function (records) {
    var rootEl = document.documentElement;
    if (!current) return;
    var changed = records.some(function (r) {
      return r.oldValue !== rootEl.getAttribute(r.attributeName);
    });
    if (changed) render(current);
  }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'data-ui'], attributeOldValue: true });
  // 跨过窄屏断点时切换长 / 短标签（甘特图切换机构名位置）
  narrowMq.addEventListener('change', function () {
    if (current && (current.kind === 'category' || current.kind === 'gantt')) render(current);
  });
  Object.keys(NODE_STACK_MODES).forEach(function (mode) {
    var b = document.createElement('button');
    b.type = 'button';
    b.textContent = NODE_STACK_MODES[mode].label;
    b.dataset.stack = mode;
    b.addEventListener('click', function () {
      if (nodeStackMode === mode) return;
      nodeStackMode = mode;
      trendTap = null;
      render(current);
    });
    stackBar.appendChild(b);
  });
  activityBar.addEventListener('click', function (e) {
    var b = e.target.closest('button[data-activity]');
    if (!b || !current || !current.hasMaintainedToggle) return;
    var next = b.dataset.activity === 'all';
    if (dailyIncludeMaintained === next) return;
    dailyIncludeMaintained = next;
    trendTap = null;
    render(current);
  });
  function bootTrendPage() {
    var params = new URLSearchParams(location.search);
    var requestedStack = params.get('stack');
    if (Object.prototype.hasOwnProperty.call(NODE_STACK_MODES, requestedStack)) nodeStackMode = requestedStack;
    var requestedMaintained = params.get('maintained');
    if (requestedMaintained === '1' || requestedMaintained === 'true' || params.get('activity') === 'all') {
      dailyIncludeMaintained = true;
    }
    var wanted = params.get('view');
    // 旧收藏链接仍可打开：原「路线健康度」并入统一图的健康度模式。
    if (wanted === 'route-health') {
      wanted = 'depth-nodes';
      if (!params.has('stack')) nodeStackMode = 'health';
    }
    render(VIEWS.filter(function (v) { return v.id === wanted; })[0] || VIEWS[0]);
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootTrendPage, { once: true });
  } else {
    bootTrendPage();
  }
})();
