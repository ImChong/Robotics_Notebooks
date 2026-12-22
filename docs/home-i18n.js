/* Homepage interface copy only. Keep node titles, summaries and user input in their original language. */
(function () {
  'use strict';
  var button = document.getElementById('homeLanguageToggle');
  if (!button) return;
  var storageKey = 'robotics-home-language', language = 'zh';
  try { if (localStorage.getItem(storageKey) === 'en') language = 'en'; } catch (_) { /* optional */ }
  var copy = {
    '机器人技术栈地图': 'Robotics Notebooks',
    '· 前 50 名': '· Top 50', '三维地形预览': '3D terrain preview',
    '机器人学习论文笔记': 'Robot Learning Paper Notes', '全身控制': 'Whole-Body Control',
    '移动操作': 'Loco-Manipulation', '强化学习': 'Reinforcement Learning', '物理引擎': 'Physics Engines',
    '主路线-运动控制与物理智能': 'Motion Control & Physical AI',
    '含开源仓库': 'Includes an open-source repository',
    '所属社区': 'Communities', '所属路线': 'Roadmaps', '更新时间': 'Last updated',
    '健康度': 'Health', '路线健康度': 'Roadmap health', '参考页健康度': 'Reference health',
    '技术地图健康度': 'Tech map health', '摘要与来源': 'Summary and sources',
    '阅读骨架': 'Reading structure', '原文通读': 'Full text reviewed',
    '首屏导读': 'Introduction', '站内链接 ≥5': 'At least 5 internal links', '阶段化结构': 'Stages',
    '选读导航': 'Reading guide', '分类覆盖与交叉链接': 'Category coverage and cross-links',
    '结构图谱与导航': 'Map and navigation', '站内入口 ≥3': 'At least 3 internal links',
    '条目尚未完成，得分按存根或草稿状态封顶': 'Score capped for stubs and drafts',
    '加载全文索引中（首次较慢）…': 'Loading the full-text index (first load may take longer)…',
    '全文索引暂时无法加载，请检查网络后重试。': 'Could not load the full-text index. Check your connection and try again.',
    '重试搜索全文': 'Retry full-text search',
    '机器人技术栈地图首页': 'Robotics Knowledge Map Home',
    '切换白天黑夜模式': 'Toggle light / dark mode',
    '切换到白天模式': 'Switch to light mode', '切换到黑夜模式': 'Switch to dark mode',
    '切换到白天模式 (Ctrl+Shift+L)': 'Switch to light mode (Ctrl+Shift+L)',
    '切换到黑夜模式 (Ctrl+Shift+L)': 'Switch to dark mode (Ctrl+Shift+L)',
    '跳到正文': 'Skip to content',
    '主导航': 'Main navigation',
    '移动端导航': 'Mobile navigation',
    '打开或关闭导航菜单': 'Open or close navigation menu',
    '顶部': 'Top',
    '概览': 'Overview', '研究方向': 'Research', '机构路线': 'Organizations',
    '硬件与控制': 'Hardware & control', '策略学习': 'Policy learning',
    '具身模型': 'Embodied models', '数据与仿真': 'Data & simulation',
    '任务与应用': 'Applications', '其他': 'Other',
    '国内': 'China', '海外': 'International',
    '学习与研究路线': 'Learning and research paths',
    '按现有条件选起点，复跑步行与取物实验': 'Choose a starting point and replay walking and pick-and-place trials',
    '年份为机构成立或团队起步时间，部分为估计值。': 'Founding or team start year. Some dates are estimates.',
    '[00] 机器人技术栈地图': '[00] Robotics Knowledge Map',
    '从经典控制到强化学习，按研究方向查阅论文、开源代码和真机部署笔记，追踪公司与实验室的技术路线。': 'Explore papers, code and deployment notes from classical control to reinforcement learning. Follow the work of robotics companies and labs.',
    '刘冲的其他项目': 'More from Chong Liu', '个人主页': 'Homepage',
    '论文笔记': 'Paper Notebooks', '动作重定向': 'Motion Retargeting',
    '搜索概念、论文或项目，如强化学习': 'Search concepts, papers or projects',
    '搜索': 'Search',
    '最新': 'Latest',
    '枢纽': 'Hubs',
    '完整图谱': 'Full Graph',
    '增长趋势': 'Trends',
    '趋势': 'Trends',
    '研究发现': 'Discovery',
    '发现': 'Discovery',
    '旧版': 'Classic',
    '新版': 'Modern',
    '旧版样式': 'Classic UI',
    '新版样式': 'Modern UI',
    '切换到旧版样式': 'Switch to classic UI',
    '切换到新版样式': 'Switch to modern UI',
    '[00] 机器人研究与工程知识库 · RL / IL · SIM2REAL': '[00] ROBOTICS RESEARCH & ENGINEERING KB · RL / IL · SIM2REAL',
    '进入主路线': 'Start Main Roadmap',
    '探索入口': 'Explore Gateways',
    '知识检索': 'Knowledge Search',
    '最新更新': 'Latest Updates',
    '近期变更': 'Latest Updates',
    '核心枢纽': 'Core Hubs',
    '更新记录': 'Changelog',
    '知识图谱预览 · TOP-50 枢纽': 'GRAPH PREVIEW · TOP-50 HUBS',
    '打开完整图谱': 'Open full knowledge graph',
    '2D 力导图': '2D Force',
    '3D 地形': '3D Terrain',
    'Top-50 枢纽': 'Top-50 Hubs',
    '实时搜索联动': 'Live Search',
    '完整图谱 ↗': 'Full Graph ↗',
    '01 / 探索入口': '01 / GATEWAYS',
    '路线矩阵与知识入口': 'Roadmaps & Knowledge Gateways',
    '02 / 知识检索': '02 / SEARCH',
    '03 / 最新更新': '03 / LATEST',
    '03 / 近期变更': '03 / LATEST',
    '04 / 核心枢纽': '04 / HUBS',
    '持续更新的机器人技术栈地图': 'An evolving robotics knowledge map',
    '面向人形机器人': 'Humanoid Robotics', '运动控制的知识入口': 'humanoid motion control',
    '从运动控制到': 'From Motion Control to ', '物理智能': 'Physical AI',
    '先选一个入口，沿': 'Choose a starting point and explore',
    '路线、图谱、模块、论文': 'roadmaps, graphs, modules and papers', '逐步深入。': 'step by step.',
    '知识库当前规模': 'Knowledge base size', '知识节点': 'Knowledge nodes',
    '互链关系': 'Connections', '主路线': 'Main roadmap', '纵深路线': 'Deep-dive roadmaps',
    '公司路线': 'Company roadmaps', '实验室路线': 'Lab roadmaps', '查看知识图谱（知识节点）': 'View knowledge graph nodes',
    '查看知识图谱（互链关系）': 'View knowledge graph connections',
    '定位到从零开始入口卡': 'Jump to the getting-started card',
    '定位到更多路线入口卡': 'Jump to more roadmaps',
    '定位到公司路线入口卡': 'Jump to company roadmaps',
    '定位到实验室路线入口卡': 'Jump to lab roadmaps',
    '公司路线与实验室路线': 'Company and lab roadmaps',
    '切换公司 / 实验室路线': 'Switch between company and lab roadmaps',
    '入口': 'Gateways', '从零开始': 'Getting started',
    '建立运动控制全局认识': 'Build an overview of motion control',
    '一条主线打通具身智能全栈': 'One roadmap through the full embodied AI stack',
    '进入主路线 →': 'Follow the main roadmap →', '项目查询': 'Find a project',
    '查找框架、论文与机器人平台': 'Find frameworks, papers and robot platforms',
    '搜索知识库 →': 'Search the knowledge base →', '知识图谱': 'Knowledge graph',
    '俯瞰节点与连接全貌': 'Explore the nodes and their connections',
    '查看图谱预览 →': 'Preview the graph →', '更多路线': 'More roadmaps',
    '按研究方向进入纵深路线': 'Explore roadmaps by research area',
    '按公司查看具身基础模型与人形技术演进': 'Explore embodied AI by company',
    '按实验室查看具身智能研究演进': 'Explore embodied AI research by lab',
    '收起纵深路线 ↑': 'Collapse roadmaps ↑', '收起公司列表 ↑': 'Collapse companies ↑',
    '收起实验室列表 ↑': 'Collapse labs ↑',
    '搜索纵深路线…': 'Search deep-dive roadmaps…', '搜索纵深路线': 'Search deep-dive roadmaps',
    '搜索公司路线…': 'Search company roadmaps…', '搜索实验室路线…': 'Search lab roadmaps…',
    '搜索公司或实验室路线': 'Search company or lab roadmaps',
    '未找到匹配的纵深路线': 'No matching deep-dive roadmaps found',
    '未找到匹配的公司路线': 'No matching company roadmaps found',
    '未找到匹配的实验室路线': 'No matching lab roadmaps found',
    '搜索知识库': 'Search the knowledge base',
    '搜索概念、方法或任务：MPC、PPO、Diffusion Policy…': 'Search concepts, methods or tasks: MPC, PPO, Diffusion Policy…',
    '搜索知识页面': 'Search knowledge pages', '按社区过滤': 'Filter by community',
    '热门主题': 'Popular topics', '全部社区': 'All communities',
    '最新知识节点': 'Latest knowledge nodes', '加载中…': 'Loading…',
    '知识图谱预览': 'Graph preview',
    '二维': '2D', '三维': '3D', '切换二维与三维预览': 'Switch preview between 2D and 3D',
    '打开完整图谱 →': 'Open the full graph →',
    '互链枢纽 · 前 10 名': 'Most connected · Top 10',
    '切换全站 / 论文 / 社区互链枢纽': 'Switch between all pages, papers and communities',
    '社区': 'Communities', '选择社区': 'Choose a community',
    '该社区暂无互链统计。': 'No connection statistics for this community yet.',
    '全站': 'All pages', '论文': 'Papers',
    '按站内互链总数（无向度数）排序，从与其他条目连接最多的核心页开始探索。': 'Ranked by total connections. Start with the pages that connect to the most other entries.',
    '正在加载互链统计…': 'Loading connection statistics…',
    '查看完整榜单': 'View full rankings',
    '暂无互链统计数据。': 'No connection statistics available.',
    '暂无论文互链统计数据。': 'No paper connection statistics available.',
    '统计加载失败，请稍后刷新。': 'Statistics could not load. Please refresh later.',
    '暂无「最近新增」数据。': 'No recently added nodes available.',
    '查看全部更新 →': 'View all updates →',
    '无向边总数（入链+出链）': 'Total connections (incoming + outgoing)',
    '加载离线搜索索引中…': 'Loading the offline search index…',
    '未找到': 'No results for', '的匹配结果。': '.',
    '的匹配结果（只搜了标题、摘要、标签与别名）。': ' (searched titles, summaries, tags and aliases only).',
    '只搜了标题、摘要、标签与别名 ·': 'Searched titles, summaries, tags and aliases only ·',
    '搜索全文': 'Search full text', '首次下载较大': 'Larger initial download',
    '尝试更短的关键词，或英文原文': 'Try a shorter keyword or the original English term',
    '命令行搜索：': 'Search from the command line: ', '在': 'Browse the',
    '中浏览相关节点': 'for related nodes',
    '当前筛选条件下暂无索引条目，或数据仍在加载。': 'No entries match these filters, or data is still loading.',
    '搜索暂时无法加载，请检查网络后重试。': 'Search could not load. Check your connection and try again.',
    '重试搜索': 'Retry search', '浏览知识图谱': 'Browse knowledge graph',
    '预览全文': 'Show full summary', '收起': 'Collapse', '图谱': 'Graph',
    '查看图谱邻居': 'View graph neighbors', '精确匹配': 'Exact matches',
    '潜在关联': 'Related results', '摘要命中': 'Summary match', '正文匹配': 'Body match',
    '打开路线页 →': 'Open roadmap →', '打开详情页 →': 'Open details →',
    '赞助我': 'Support my work', '微信扫一扫，赞助支持作者': 'Scan with WeChat to support the author',
    '微信收款码': 'WeChat payment QR code', '关闭': 'Close',
    '新增': 'Added', '维护': 'Updated', '回到顶部': 'Back to top',
    '知识问答': 'Knowledge Q&A',
    '收起对话': 'Close Q&A',
    '回到顶部 / 知识问答': 'Back to top / Knowledge Q&A',
    '章节导航': 'Section navigation', '打开或关闭章节导航': 'Toggle section navigation',
    '刘冲': 'Chong Liu', '2026 · 机器人技术栈地图': '2026 · Robotics Notebooks'
  };
  var description = '面向人形机器人与物理智能的技术栈导航，系统梳理运动控制、强化学习、模仿学习、仿真到真机迁移、视觉-语言-动作模型、世界模型与真机部署。';
  copy[description] = 'A knowledge map for humanoid robotics and Physical AI: motion control, reinforcement learning, imitation learning, Sim2Real, VLA, world models and deployment.';
  copy['机器人技术栈, 人形机器人, 运动控制, 强化学习, 模仿学习, 全身控制'] =
    'Robotics Notebooks, Robotics Knowledge Map, Humanoid Robot, Motion Control, Reinforcement Learning, Imitation Learning, Whole-Body Control';
  var types = { '概念': 'Concept', '方法': 'Method', '任务': 'Task', '对比': 'Comparison',
    '实体': 'Entity', '查询': 'Query', '形式化': 'Formalization', '总览': 'Overview',
    '参考': 'Reference', '路线': 'Roadmap', '知识页': 'Wiki', '技术节点': 'Tech Node', '详情页': 'Detail Page' };
  Object.keys(types).forEach(function (zh) { copy[zh] = types[zh]; copy[zh + ' (' + types[zh] + ')'] = types[zh]; });

  // Shared graph previews use the directory's earlier short labels.
  var routeAliases = {
    '主路线-运动控制与 Physical AI': '主路线-运动控制与物理智能',
    'PCB 设计': '印制电路板设计', 'AI 竞速赛车': '无人驾驶赛车', 'AI 竞速无人机': '自主竞速无人机'
  };
  // Search-only variants of the roadmap headings and expanded acronyms. Keep the short UI labels.
  var routeSearchTerms = {
    '力矩电机设计': '力矩控制电机设计（Torque Motor Design）',
    '传统控制': '传统模型控制（Classical Control）',
    '整机硬件': '人形整机硬件设计（Humanoid Hardware Design）',
    '递归自我改进': 'Recursive Self-Improvement',
    '接触操作': '接触丰富的操作任务（Contact-Rich Manipulation）',
    '模仿学习': '模仿学习与技能迁移（Imitation Learning & Skill Transfer）',
    '强化学习运动控制': '人形强化学习运动控制（Humanoid RL Locomotion） Reinforcement Learning',
    '人形群控展演': '人形群控展演（Humanoid Swarm Performance）',
    '具身上下文学习': 'In-Context Learning',
    '人形行为基础模型': 'Behavior Foundation Models',
    '具身测评': '具身模型测评（Embodied Evaluation）',
    '视觉-语言-动作模型': 'Vision-Language-Action Models',
    '世界-动作模型': '世界–动作模型（WAM） World-Action Models World Action Models'
  };
  // Keep both names searchable even when only one is displayed. Preserve the link and its year badge.
  document.querySelectorAll('.home-entry-route-links .route-en').forEach(function (term) {
    var link = term.parentElement;
    var zh = term.previousSibling.textContent.trim();
    var en = term.textContent.slice(1, -1);
    var aliases = Object.keys(routeAliases).filter(function (key) { return routeAliases[key] === zh; });
    var names = [zh, en].concat(aliases);
    if (link.closest('#homeRouteLinks')) {
      names.push((aliases[0] || zh) + '（' + en + '）', routeSearchTerms[zh] || '');
    }
    link.dataset.searchNames = names.join(' ');
    link.setAttribute('data-home-copy', '');
    copy[zh] = en;
    term.remove();
  });

  // The full community list contains both names. Chips, rankings and badges only carry the short name.
  window.RNHomeI18n = {
    registerCommunities: function (communities) {
      communities.forEach(function (community) {
        if (!community || !community.label) return;
        var names = /^(.+?)（(.+)）(?:\s*社区)?$/.exec(community.label);
        if (names) copy[names[1].trim()] = names[2].split(',')[0].trim();
      });
    }
  };

  // Only interface elements are eligible. Never translate an entire result card or tooltip.
  var selector = [
    '[data-home-copy]', '#uiStyleToggle', '#mobileUiStyleToggle', '#homeNavToggle', '#homeNavMenu', '#backToTop', '#kbChatToggle', '#fabMainToggle',
    '#miniGraphTelemetryLinkage',
    '#homeRouteToggle', '#homeCompanyToggle', '#homeLabToggle', '#wikiCommunityFilter option',
    '#homeHubCommunitySelect option', '#wikiHotTopics button', '.updates-item-cat', '.updates-item-opensource',
    '.node-health[data-health-tip]', '.detail-community-badge', '.detail-community-badge > span',
    '.tt-health-label', '.tt-routes a > span', '.tt-community > span', '.tt-link', '.tt-type',
    '#homeLatestWikiModule > .data-meta', '#homeLatestWikiModule .home-latest-more a',
    '#homeLatestWikiModule .updates-badge', '.home-latest-row-type',
    '#homeHubPanelAll > .data-meta', '#homeHubPanelPaper > .data-meta', '#homeHubPanelCommunity > .data-meta',
    '.home-hub-row-degree', '.home-hub-row-type', '#wikiSearchResults > p',
    '#wikiSearchResults > div > p', '#wikiSearchResults > div > ul > li',
    '#wikiSearchResults > div a', '#wikiSearchResults .search-retry',
    '#wikiSearchResults .search-full-text', '#wikiSearchResults .search-scope-note',
    '#wikiSearchResults .data-meta',
    '#wikiSearchResults .result-preview-toggle', '#wikiSearchResults .js-graph-btn',
    '#wikiSearchResults .search-tier-heading', '#wikiSearchResults .search-tier-heading .data-meta',
    '#wikiSearchResults .card-meta', '#wikiSearchResults .card-meta > span',
    '#mini-graph-stats',
    '#sponsorToggle', '#sponsorDialogTitle',
    '#sponsorDialog .sponsor-dialog-hint', '#sponsorDialog .sponsor-dialog-close',
    '#sponsorDialog .sponsor-qr'
  ].join(',');
  var patterns = [
    [/^展开全部 (\d+) 条纵深路线 ↓$/, 'Show all $1 roadmaps ↓'],
    [/^展开全部 (\d+) 家公司 ↓$/, 'Show all $1 companies ↓'],
    [/^展开全部 (\d+) 个实验室 ↓$/, 'Show all $1 labs ↓'],
    [/^首次需下载约 (\d+) MB$/, 'Requires ~$1 MB initial download'],
    [/^互链 (\d+)$/, 'Connections $1'], [/^· (\d+) 项$/, '· $1 results'],
    [/^(\d+) 个节点命中$/, '$1 hits'],
    [/^(\d+) 个节点 · (\d+) 条连线$/, '$1 nodes · $2 links'],
    [/^预览：全站连接度前 (\d+) 名的枢纽节点$/, 'Preview: top $1 nodes by connections'],
    [/^别名命中: /, 'Alias match: '], [/^核心标签命中: /, 'Tag match: '],
    [/^标题命中: /, 'Title match: ']
  ];
  var originals = new WeakMap();
  function translateHealth(value) {
    return value.split(/([；\n])/).map(function (line) {
      if (line === '；') return ', ';
      return line.replace(/^(.+?)( (?:\d\/3)|（\d\/1）)?$/, function (_, label, score) {
        return (copy[label] || label) + (score || '').replace('（', ' (').replace('）', ')');
      });
    }).join('');
  }
  function translate(value) {
    var community = /^(.+?) 社区 · (\d+) 个节点$/.exec(value);
    if (community) return translate(community[1]) + ' community · ' + community[2] + ' nodes';
    var badge = /^在知识图谱中查看「(.+)」社区视图$/.exec(value);
    if (badge) return 'View ' + translate(badge[1]) + ' in the knowledge graph';
    var count = /^(.+?)( · \d+| \(\d+\))$/.exec(value);
    if (count) return translate(count[1]) + count[2];
    var trimmed = value.trim(), translated = copy[trimmed];
    if (translated === undefined) {
      for (var i = 0; i < patterns.length; i++) {
        if (patterns[i][0].test(trimmed)) { translated = trimmed.replace(patterns[i][0], patterns[i][1]); break; }
      }
    }
    return translated === undefined ? value : value.replace(trimmed, function () { return translated; });
  }
  function update(owner, key, current, write) {
    var explicitSource = key === 'placeholder' && owner && owner.getAttribute && owner.getAttribute('data-home-placeholder-source');
    var record = originals.get(owner) || {};
    if (explicitSource) {
      record[key] = { source: explicitSource, last: record[key] && record[key].last };
    } else if (!record[key] || record[key].last !== current) {
      var source = current;
      if (key === 'text') {
        var parent = owner.parentElement;
        if (parent.matches('#wikiCommunityFilter option')) source = current.replace(/（[^）]+）\s*社区/, '');
        if (parent.matches('.tt-routes a > span')) source = routeAliases[current] || current;
        if (parent.matches('.tt-type')) source = current.replace(/ \([A-Za-z ]+\)$/, '');
        if (parent.matches('.directory-group h4 span')) parent.dataset.searchNames = source + ' ' + translate(source);
      }
      record[key] = { source: source };
    }
    var localize = owner.dataset && owner.dataset.healthTip ? translateHealth : translate;
    var next = language === 'en' ? localize(record[key].source) : record[key].source;
    if (language === 'zh') {
      next = next.replace('导航与 SLAM', '导航与同步定位建图').replace('智能体与 AI 工具', '智能体与人工智能工具');
    }
    record[key].last = next; originals.set(owner, record);
    if (next !== current) write(next);
  }
  function applyElement(el) {
    // Direct text nodes preserve child elements, event listeners and dynamic knowledge content.
    el.childNodes.forEach(function (node) {
      if (node.nodeType === 3) update(node, 'text', node.nodeValue, function (v) { node.nodeValue = v; });
    });
    ['aria-label', 'title', 'placeholder', 'content', 'alt', 'data-health-tip'].forEach(function (attr) {
      if (el.hasAttribute(attr)) update(el, attr, el.getAttribute(attr), function (v) { el.setAttribute(attr, v); });
    });
  }
  function apply(root) {
    if (root.nodeType === 1 && root.matches(selector)) applyElement(root);
    if (root.querySelectorAll) root.querySelectorAll(selector).forEach(applyElement);
  }
  function syncNavigation() {
    document.querySelectorAll('#homeNavMenu a').forEach(function (link) {
      var section = document.getElementById(link.getAttribute('href').slice(1));
      var title = section && section.querySelector('.section-title');
      link.textContent = title ? title.textContent : (language === 'en' ? 'Top' : '顶部');
    });
  }
  function applyLanguage() {
    document.documentElement.lang = language === 'en' ? 'en' : 'zh-CN';
    button.textContent = language === 'en' ? '中文' : 'English';
    button.setAttribute('aria-label', language === 'en' ? '切换首页为中文' : 'Switch homepage to English');
    button.setAttribute('lang', language === 'en' ? 'zh-CN' : 'en');
    apply(document); syncNavigation();
  }
  button.hidden = false;
  button.addEventListener('click', function () {
    language = language === 'en' ? 'zh' : 'en';
    try { localStorage.setItem(storageKey, language); } catch (_) { /* keep the control usable */ }
    applyLanguage();
    document.dispatchEvent(new CustomEvent('rn:home-language-change'));
  });
  applyLanguage();
  // Observe asynchronous UI mounts only, never the graph's SVG animation attributes or the whole page.
  var observer = new MutationObserver(function (records) {
    var roots = new Set();
    records.forEach(function (record) {
      if (record.type === 'characterData') roots.add(record.target.parentElement);
      else roots.add(record.target);
    });
    roots.forEach(function (root) { if (root) apply(root); });
  });
  function observeMounts() {
    var theme = document.getElementById('themeToggle');
    if (theme) observer.observe(theme, { attributeFilter: ['title', 'aria-label'] });
    ['uiStyleToggle', 'mobileUiStyleToggle', 'miniGraphTelemetryLinkage', 'miniGraphSize',
      'homeRouteToggle', 'homeCompanyToggle', 'homeLabToggle', 'wikiCommunityFilter', 'wikiSearchResults',
      'wikiHotTopics', 'homeHubCommunitySelect', 'detail-inline-link-tooltip',
      'homeLatestWikiModule', 'homeHubPanelAll', 'homeHubPanelPaper', 'homeHubPanelCommunity',
      'mini-graph-stats', 'mini-graph-tooltip', 'sponsorDialog'
    ].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) observer.observe(el, { childList: true, subtree: true, characterData: true });
    });
    apply(document); syncNavigation();
  }
  observeMounts();
  document.addEventListener('rn:i18n-refresh', function (event) {
    apply((event && event.detail) || document);
  });
  document.addEventListener('DOMContentLoaded', function () { setTimeout(observeMounts, 0); }, { once: true });
})();
