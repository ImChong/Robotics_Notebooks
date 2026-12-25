(function () {
  const root = document.documentElement;
  const themeToggle = document.getElementById('themeToggle');
  const uiStyleToggle = document.getElementById('uiStyleToggle');
  const mobileUiStyleToggle = document.getElementById('mobileUiStyleToggle');
  const key = 'robotics-notebooks-theme';
  const uiKey = 'robotics-notebooks-ui';
  const THEME_COLOR_MAP = {
    tech: { dark: '#0a0b0d', light: '#f5f4f0' },
    classic: { dark: '#191919', light: '#ffffff' }
  };

  function currentUiMode() {
    return root.getAttribute('data-ui') === 'classic' ? 'classic' : 'tech';
  }

  function syncThemeMeta() {
    const theme = root.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
    const ui = currentUiMode();
    const themeMeta = document.querySelector('meta[name="theme-color"]');
    if (themeMeta) {
      themeMeta.setAttribute('content', THEME_COLOR_MAP[ui][theme]);
    }
  }

  const saved = localStorage.getItem(key);
  const dark = saved ? saved === 'dark' : true;
  root.setAttribute('data-theme', dark ? 'dark' : 'light');

  const savedUi = localStorage.getItem(uiKey);
  root.setAttribute('data-ui', savedUi === 'classic' ? 'classic' : 'tech');
  syncThemeMeta();

  function nowMs() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  function yieldToMain() {
    if (typeof window !== 'undefined' && window.scheduler && typeof window.scheduler.yield === 'function') {
      return window.scheduler.yield();
    }
    return new Promise(function (resolve) {
      window.setTimeout(resolve, 0);
    });
  }

  function setSafeMarkdownHtml(el, html) {
    if (!el) return el;
    var raw = String(html == null ? '' : html);
    if (typeof window !== 'undefined' && window.RNSanitize && typeof window.RNSanitize.setMarkdownHtml === 'function') {
      window.RNSanitize.setMarkdownHtml(el, raw);
      return el;
    }
    el.innerHTML = raw;
    return el;
  }

  function updateThemeToggle() {
    if (!themeToggle) return;
    const isDark = root.getAttribute('data-theme') === 'dark';
    themeToggle.setAttribute('title', isDark ? '切换到白天模式 (Ctrl+Shift+L)' : '切换到黑夜模式 (Ctrl+Shift+L)');
    themeToggle.setAttribute('aria-label', isDark ? '切换到白天模式' : '切换到黑夜模式');
  }

  function updateUiStyleToggles() {
    const isClassic = currentUiMode() === 'classic';
    if (uiStyleToggle) {
      uiStyleToggle.textContent = isClassic ? '新版' : '旧版';
      uiStyleToggle.setAttribute('aria-pressed', isClassic ? 'true' : 'false');
      uiStyleToggle.setAttribute('title', isClassic ? '切换到新版样式' : '切换到旧版样式');
      uiStyleToggle.setAttribute('aria-label', isClassic ? '切换到新版样式' : '切换到旧版样式');
    }
    if (mobileUiStyleToggle) {
      const labelEl = mobileUiStyleToggle.querySelector('[data-nav-label]') || mobileUiStyleToggle;
      labelEl.textContent = isClassic ? '新版样式' : '旧版样式';
      mobileUiStyleToggle.setAttribute('aria-pressed', isClassic ? 'true' : 'false');
    }
  }

  function syncHomeUiLayout(ui) {
    const miniSection = document.getElementById('mini-graph-section');
    const heroFrame = document.querySelector('#hero .hero-frame');
    const homeHubSection = document.getElementById('home-hub-section');
    if (!miniSection || !heroFrame || !homeHubSection) return;
    if (ui === 'classic') {
      miniSection.classList.remove('hero-viewport');
      if (miniSection.parentNode !== homeHubSection.parentNode || miniSection.nextElementSibling !== homeHubSection) {
        homeHubSection.parentNode.insertBefore(miniSection, homeHubSection);
      }
    } else {
      miniSection.classList.add('hero-viewport');
      if (miniSection.parentNode !== heroFrame) {
        heroFrame.appendChild(miniSection);
      }
    }
  }

  updateThemeToggle();
  updateUiStyleToggles();
  syncHomeUiLayout(currentUiMode());

  function runWithViewTransition(anchorEl, mutator) {
    let reduceMotion = false;
    try {
      reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    } catch { /* 老浏览器无 matchMedia：按未开启减动处理 */ }
    if (typeof document.startViewTransition !== 'function' || reduceMotion || !anchorEl) {
      mutator();
      return;
    }
    // 新主题从按钮中心圆形扩散揭开；快照期间关闭颜色过渡（style.css .is-theme-switching），
    // 否则新画面会先做 0.3s 颜色渐变再被揭开，边缘发灰
    const rect = anchorEl.getBoundingClientRect();
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    const radius = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
    root.classList.add('is-theme-switching');
    const transition = document.startViewTransition(mutator);
    transition.ready.then(function () {
      root.animate(
        { clipPath: ['circle(0px at ' + x + 'px ' + y + 'px)', 'circle(' + radius + 'px at ' + x + 'px ' + y + 'px)'] },
        { duration: 560, easing: 'cubic-bezier(0.22, 1, 0.36, 1)', pseudoElement: '::view-transition-new(root)' }
      );
    }).catch(function () { /* 过渡被跳过时主题已由回调切换 */ });
    transition.finished.finally(function () {
      root.classList.remove('is-theme-switching');
    });
  }

  function rerenderActiveMermaid() {
    const detailContentEl = document.getElementById('detailContent');
    if (detailContentEl) renderDetailMermaid(detailContentEl);
    const roadmapContentEl = document.getElementById('roadmapContent');
    if (roadmapContentEl) renderDetailMermaid(roadmapContentEl);
    document.querySelectorAll('.kb-chat-md-body').forEach(renderDetailMermaid);
    if (mermaidLightboxHost) updateMermaidLightbox(mermaidLightboxHost);
  }

  function toggleTheme() {
    const isDark = root.getAttribute('data-theme') === 'dark';
    root.setAttribute('data-theme', isDark ? 'light' : 'dark');
    localStorage.setItem(key, isDark ? 'light' : 'dark');
    syncThemeMeta();
    updateThemeToggle();
    rerenderActiveMermaid();
  }

  function toggleUiStyle() {
    const nextUi = currentUiMode() === 'classic' ? 'tech' : 'classic';
    root.setAttribute('data-ui', nextUi);
    localStorage.setItem(uiKey, nextUi);
    syncThemeMeta();
    updateUiStyleToggles();
    syncHomeUiLayout(nextUi);
    rerenderActiveMermaid();
    if (typeof window.__rnRefreshHomeNavFab === 'function') {
      window.__rnRefreshHomeNavFab();
    }
    window.dispatchEvent(new CustomEvent('rn:uichange', { detail: { ui: nextUi } }));
    window.dispatchEvent(new Event('resize'));
  }

  if (themeToggle) {
    themeToggle.addEventListener('click', function () {
      runWithViewTransition(themeToggle, toggleTheme);
    });
  }

  if (uiStyleToggle) {
    uiStyleToggle.addEventListener('click', function () {
      runWithViewTransition(uiStyleToggle, toggleUiStyle);
    });
  }

  if (mobileUiStyleToggle) {
    mobileUiStyleToggle.addEventListener('click', function () {
      toggleUiStyle();
    });
  }

  document.addEventListener('keydown', function (e) {
    if (e.ctrlKey && e.shiftKey && (e.key === 'L' || e.key === 'l')) {
      e.preventDefault();
      runWithViewTransition(themeToggle, toggleTheme);
    }
  });

  // ── 移动端全屏导航抽屉（首页 tech 模式） ──
  (function setupMobileNavSheet() {
    const toggle = document.getElementById('mobileMenuToggle');
    const sheet = document.getElementById('mobileNavSheet');
    if (!toggle || !sheet) return;
    const openIcon = toggle.querySelector('.mobile-menu-icon--open');
    const closeIcon = toggle.querySelector('.mobile-menu-icon--close');
    const header = toggle.closest('.site-header');
    const headerInner = header && header.querySelector('.header-inner');
    const headerStart = header && header.querySelector('.header-start');
    const mainNav = header && header.querySelector('.main-nav');
    const headerRight = header && header.querySelector('.header-right');
    const MIN_NAV_GAP = 12;
    let lastCollapsedWidth = 0;
    let measuringRaf = 0;
    let measuringUsesTimeout = false;

    // 窄屏将样式与语言按钮移入抽屉，保留原控件的状态和监听器。
    const tools = document.getElementById('homeMobileTools');
    if (tools && headerRight && window.matchMedia) {
      const phone = window.matchMedia('(max-width: 639px)');
      const language = document.getElementById('homeLanguageToggle');
      const moveTools = function () {
        if (phone.matches && root.dataset.ui !== 'classic') tools.append(uiStyleToggle, language);
        else if (tools.childElementCount) themeToggle.before(uiStyleToggle, language);
      };
      moveTools();
      phone.addEventListener?.('change', moveTools);
      window.addEventListener('rn:uichange', moveTools);
    }

    function syncMenuIcon(isOpen) {
      if (openIcon) openIcon.hidden = isOpen;
      if (closeIcon) closeIcon.hidden = !isOpen;
    }

    function closeSheet() {
      if (!sheet.classList.contains('is-open')) return;
      sheet.classList.remove('is-open');
      sheet.hidden = true;
      toggle.setAttribute('aria-expanded', 'false');
      syncMenuIcon(false);
      document.body.style.overflow = '';
      if (sheet.contains(document.activeElement)) toggle.focus();
    }

    function openSheet() {
      sheet.hidden = false;
      sheet.classList.add('is-open');
      toggle.setAttribute('aria-expanded', 'true');
      syncMenuIcon(true);
      document.body.style.overflow = 'hidden';
    }

    function clearMeasuringStateLater() {
      if (measuringRaf) {
        if (measuringUsesTimeout) clearTimeout(measuringRaf);
        else if (typeof window.cancelAnimationFrame === 'function') window.cancelAnimationFrame(measuringRaf);
        measuringRaf = 0;
      }
      const done = function () {
        measuringRaf = 0;
        if (header) header.classList.remove('is-nav-measuring');
      };
      if (typeof window.requestAnimationFrame === 'function') {
        measuringUsesTimeout = false;
        measuringRaf = window.requestAnimationFrame(done);
      } else {
        measuringUsesTimeout = true;
        measuringRaf = setTimeout(done, 0);
      }
    }

    function syncNavOverflow(forceMeasure) {
      if (!header || !headerInner || !headerStart || !mainNav || !headerRight) return;
      if (document.documentElement.getAttribute('data-ui') === 'classic') {
        header.classList.remove('is-nav-collapsed', 'is-nav-measuring');
        lastCollapsedWidth = 0;
        return;
      }
      if (!forceMeasure && header.classList.contains('is-nav-collapsed') && headerInner.clientWidth <= lastCollapsedWidth) {
        return;
      }

      header.classList.add('is-nav-measuring');
      header.classList.remove('is-nav-collapsed');

      if (window.getComputedStyle(mainNav).display === 'none') {
        lastCollapsedWidth = 0;
      } else {
        const lastNavLink = mainNav.lastElementChild;
        let collidesWithRight = false;
        if (lastNavLink && typeof lastNavLink.getBoundingClientRect === 'function') {
          const navRect = lastNavLink.getBoundingClientRect();
          const rightRect = headerRight.getBoundingClientRect();
          if (navRect.width > 0 && rightRect.width > 0) {
            collidesWithRight = navRect.right + MIN_NAV_GAP > rightRect.left;
          }
        }
        const overflows =
          mainNav.scrollWidth > mainNav.clientWidth + 1 ||
          headerStart.scrollWidth > headerStart.clientWidth + 1 ||
          headerInner.scrollWidth > headerInner.clientWidth + 1 ||
          collidesWithRight;

        if (overflows) {
          header.classList.add('is-nav-collapsed');
          lastCollapsedWidth = headerInner.clientWidth;
        } else {
          lastCollapsedWidth = 0;
        }
      }

      clearMeasuringStateLater();
      if (window.getComputedStyle(toggle).display === 'none') closeSheet();
    }

    toggle.addEventListener('click', function () {
      if (sheet.classList.contains('is-open')) closeSheet();
      else openSheet();
    });

    sheet.addEventListener('click', function (e) {
      if (e.target.closest('a, button')) closeSheet();
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') closeSheet();
    });

    if (headerInner && typeof window.ResizeObserver === 'function') {
      const ro = new window.ResizeObserver(function () {
        syncNavOverflow(false);
      });
      ro.observe(headerInner);
    } else {
      window.addEventListener('resize', function () {
        syncNavOverflow(false);
      });
    }

    if (typeof window.MutationObserver === 'function') {
      const attrObserver = new window.MutationObserver(function () {
        syncNavOverflow(true);
      });
      attrObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['lang', 'data-ui'] });

      if (headerRight) {
        const rightObserver = new window.MutationObserver(function () {
          syncNavOverflow(true);
        });
        rightObserver.observe(headerRight, { childList: true });
      }

      if (mainNav) {
        const navObserver = new window.MutationObserver(function () {
          syncNavOverflow(true);
        });
        navObserver.observe(mainNav, { childList: true, subtree: true, characterData: true });
      }
    }

    window.addEventListener('rn:uichange', function (ev) {
      if (ev && ev.detail && ev.detail.ui === 'classic') closeSheet();
      syncNavOverflow(true);
    });

    if (document.fonts && document.fonts.ready && typeof document.fonts.ready.then === 'function') {
      document.fonts.ready.then(function () {
        syncNavOverflow(true);
      });
    }

    syncNavOverflow(true);
  })();

  const subnavLinks = document.querySelectorAll('.page-subnav a');
  const subnavSections = Array.from(subnavLinks)
    .map(function (link) {
      var href = link.getAttribute('href');
      if (!href || !/^#.+/.test(href)) return null;
      return document.querySelector(href);
    })
    .filter(Boolean);

  const mainNavLinks = document.querySelectorAll('.main-nav a, .mobile-nav-sheet a');
  const mainNavSections = Array.from(mainNavLinks)
    .map(function (link) {
      var href = link.getAttribute('href');
      if (!href || !/^#.+/.test(href)) return null;
      return document.querySelector(href);
    })
    // 桌面导航与移动菜单共享锚点，滚动时每个区块只测量一次。
    .filter((section, index, sections) => section && sections.indexOf(section) === index);

  function updateActive() {
    if (subnavSections.length) {
      const scrollPos = window.scrollY + 100;
      let currentId = '#' + subnavSections[0].id;
      // ⚡ Bolt Optimization: Replace .forEach with standard for loop
      // Expected impact: Eliminates closure allocation during hot scroll events.
      for (var i = 0; i < subnavSections.length; i++) {
        if (subnavSections[i].offsetTop <= scrollPos) currentId = '#' + subnavSections[i].id;
      }
      for (var j = 0; j < subnavLinks.length; j++) {
        subnavLinks[j].classList.toggle('active', subnavLinks[j].getAttribute('href') === currentId);
      }
    }
    if (mainNavSections.length) {
      var activeMainId = '';
      var activeTop = -Infinity;
      var threshold = 150;
      for (var k = 0; k < mainNavSections.length; k++) {
        var sectionTop = mainNavSections[k].getBoundingClientRect().top;
        // 两张路线卡在桌面端并排，优先标记实际点击的锚点。
        var sectionId = '#' + mainNavSections[k].id;
        if (sectionTop <= threshold && (sectionTop > activeTop || sectionId === location.hash)) {
          activeTop = sectionTop;
          activeMainId = sectionId;
        }
      }
      // 高屏到底时，最后一个区块的标题仍可能低于导航高亮线。
      var lastSection = mainNavSections[mainNavSections.length - 1];
      if (lastSection.id === 'home-hub-section' && window.scrollY > 0 &&
          window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 1) {
        activeMainId = '#' + lastSection.id;
      }
      for (var m = 0; m < mainNavLinks.length; m++) {
        var isMatch = activeMainId && mainNavLinks[m].getAttribute('href') === activeMainId;
        mainNavLinks[m].classList.toggle('active', Boolean(isMatch));
      }
    }
  }

  if (subnavSections.length || mainNavSections.length) {
    let ticking = false;
    window.addEventListener('hashchange', updateActive);
    // ⚡ Bolt Optimization: Throttle scroll event using requestAnimationFrame
    // Expected impact: Prevents excessive layout recalculations during scrolling, reducing main thread jank.
    window.addEventListener('scroll', function() {
      if (!ticking) {
        window.requestAnimationFrame(function() {
          updateActive();
          ticking = false;
        });
        ticking = true;
      }
    }, { passive: true });
    updateActive();
  }

  const matchHtmlRegExp = /["'&<>]/;

  function escapeHtml(value) {
    if (value == null) return '';
    var str = String(value);
    var match = matchHtmlRegExp.exec(str);
    if (!match) {
      return str;
    }

    var escape;
    var html = '';
    var lastIndex = 0;

    for (var index = match.index; index < str.length; index++) {
      switch (str.charCodeAt(index)) {
        case 34: // "
          escape = '&quot;';
          break;
        case 38: // &
          escape = '&amp;';
          break;
        case 39: // '
          escape = '&#39;';
          break;
        case 60: // <
          escape = '&lt;';
          break;
        case 62: // >
          escape = '&gt;';
          break;
        default:
          continue;
      }

      if (lastIndex !== index) {
        html += str.substring(lastIndex, index);
      }

      lastIndex = index + 1;
      html += escape;
    }

    return lastIndex !== index
      ? html + str.substring(lastIndex, index)
      : html;
  }

  function isSafeUrl(url) {
    if (!url) return false;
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

  function removeLoadingState(element) {
    if (element) element.classList.remove('data-loading');
  }

  // 「未找到」页面不进搜索引擎索引，避免 soft 404
  function markPageNoindex() {
    if (document.querySelector('meta[name="robots"]')) return;
    const meta = document.createElement('meta');
    meta.name = 'robots';
    meta.content = 'noindex';
    document.head.appendChild(meta);
  }

  // 入口卡「项目查询」/ #wiki-search 深链跳转聚焦搜索框时，搜索栏正在播描边扫描：
  // 本次聚焦不叠 :focus-within 焦点环（.is-jump-focus），焦点离开搜索栏后恢复常规焦点样式
  function focusSearchFromJump(input) {
    var wrap = input.closest('.search-bar-wrap');
    if (wrap && !wrap.classList.contains('is-jump-focus')) {
      wrap.classList.add('is-jump-focus');
      var onFocusOut = function (event) {
        if (wrap.contains(event.relatedTarget)) return;
        wrap.classList.remove('is-jump-focus');
        wrap.removeEventListener('focusout', onFocusOut);
      };
      wrap.addEventListener('focusout', onFocusOut);
    }
    input.focus({ preventScroll: true });
  }

  function stripYamlFrontmatter(markdown) {
    const source = String(markdown || '').replace(/\r\n/g, '\n').trim();
    if (!source.startsWith('---\n')) return source;

    const endMatch = source.match(/\n---\s*(?:\n|$)/);
    if (!endMatch || typeof endMatch.index !== 'number') return source;
    return source.slice(endMatch.index + endMatch[0].length).trim();
  }

  // 详情页正文与独立 UI 区块重复展示的 H2 导航节（与 wiki_to_marp 跳过规则对齐子集）。
  var DETAIL_CONTENT_SKIP_SECTIONS = ['关联页面'];

  function referenceSourceLineHasLink(line) {
    var trimmed = String(line || '').trim();
    if (!trimmed) return false;
    if (/\[[^\]]+\]\([^)]+\)/.test(trimmed)) return true;
    if (/https?:\/\/[^)\s>]+/.test(trimmed)) return true;
    return false;
  }

  /** 参考来源：带链条目进「来源链接」，纯文本条目保留在正文该节。 */
  function stripLinkedReferenceSourceLines(markdown) {
    var lines = String(markdown || '').replace(/\r\n/g, '\n').split('\n');
    var out = [];
    var inReferenceSection = false;
    var pendingReferenceHeading = null;
    var referencePlainLines = [];

    function referencePlainLinesHasText() {
      for (var p = 0; p < referencePlainLines.length; p++) {
        if (String(referencePlainLines[p] || '').trim()) return true;
      }
      return false;
    }

    function flushReferenceSection() {
      if (referencePlainLinesHasText()) {
        if (pendingReferenceHeading) out.push(pendingReferenceHeading);
        for (var r = 0; r < referencePlainLines.length; r++) {
          out.push(referencePlainLines[r]);
        }
      }
      pendingReferenceHeading = null;
      referencePlainLines = [];
      inReferenceSection = false;
    }

    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      var trimmed = line.trim();
      if (/^##\s+/.test(trimmed)) {
        flushReferenceSection();
        var headingText = trimmed.replace(/^##\s+/, '');
        if (headingText.indexOf('参考来源') >= 0) {
          inReferenceSection = true;
          pendingReferenceHeading = line;
          continue;
        }
        out.push(line);
        continue;
      }
      if (inReferenceSection) {
        if (!referenceSourceLineHasLink(line)) {
          referencePlainLines.push(line);
        }
        continue;
      }
      out.push(line);
    }
    flushReferenceSection();
    while (out.length && !out[out.length - 1].trim()) {
      out.pop();
    }
    return out.join('\n');
  }

  function stripDetailContentSections(markdown, sectionLabels) {
    var labels = Array.isArray(sectionLabels) ? sectionLabels : [];
    if (!labels.length) return String(markdown || '');
    var lines = String(markdown || '').replace(/\r\n/g, '\n').split('\n');
    var out = [];
    var skipping = false;
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      var trimmed = line.trim();
      if (/^##\s+/.test(trimmed)) {
        var headingText = trimmed.replace(/^##\s+/, '');
        var shouldSkip = false;
        for (var j = 0; j < labels.length; j++) {
          if (headingText.indexOf(labels[j]) >= 0) {
            shouldSkip = true;
            break;
          }
        }
        if (shouldSkip) {
          skipping = true;
          continue;
        }
        skipping = false;
      }
      if (skipping) continue;
      out.push(line);
    }
    while (out.length && !out[out.length - 1].trim()) {
      out.pop();
    }
    return out.join('\n');
  }

  // 首页 Hero 规模数字：每次进入/刷新 count-up（尊重 prefers-reduced-motion）
  // 内联脚本已在首屏前归零；此处立刻用 data-fallback 开播，fetch 只修正终值、不从 0 重播
  var heroStatsCountUpEnabled = null;
  var heroStatsCountUpFallbacks = null;
  var heroStatsAnimators = null;

  function prefersReducedMotionQuery() {
    try {
      return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    } catch {
      return false;
    }
  }

  function shouldPlayHeroStatsCountUp() {
    return !prefersReducedMotionQuery();
  }

  function getHeroStatsCountUpEnabled() {
    if (heroStatsCountUpEnabled !== null) return heroStatsCountUpEnabled;
    heroStatsCountUpEnabled = shouldPlayHeroStatsCountUp();
    return heroStatsCountUpEnabled;
  }

  function easeOutCubic(t) {
    return 1 - Math.pow(1 - t, 3);
  }

  function parseHeroStatNumber(el, fallback) {
    if (!el) return fallback;
    var n = parseInt(String(el.textContent || '').replace(/[^\d]/g, ''), 10);
    return Number.isFinite(n) ? n : fallback;
  }

  function readHeroStatFallback(el, fallback) {
    if (!el) return fallback;
    var raw = el.getAttribute('data-fallback');
    if (raw != null && String(raw).trim() !== '') {
      var fromData = parseInt(String(raw).replace(/[^\d]/g, ''), 10);
      if (Number.isFinite(fromData)) return fromData;
    }
    return parseHeroStatNumber(el, fallback);
  }

  function orderedDepthKeys() {
    var order = window.RNDepthFilters?.DEPTH_ORDER;
    return Array.isArray(order) ? order.filter(function (key) { return key !== 'motion-control'; }) : [];
  }

  function homeDepthRouteCount(el) {
    return document.querySelectorAll('#homeRouteLinks a').length || orderedDepthKeys().length || readHeroStatFallback(el, 0);
  }

  function heroNumber(value) {
    return value.toLocaleString('en-US');
  }

  function animateCountUp(el, target, options) {
    options = options || {};
    var duration = typeof options.duration === 'number' ? options.duration : 1100;
    var end = Math.max(0, Math.round(Number(target) || 0));
    var cancelled = false;
    var finished = false;
    var rafId = 0;
    var startTs = null;
    var lastShown = -1;

    el.classList.remove('is-count-pending');
    el.classList.add('is-counting');
    el.style.minWidth = Math.max(heroNumber(end).length, 1) + 'ch';
    el.textContent = '0';
    lastShown = 0;

    function finish() {
      if (cancelled || finished) return;
      finished = true;
      if (lastShown !== end) {
        el.textContent = heroNumber(end);
        lastShown = end;
      }
      el.classList.remove('is-counting');
    }

    function frame(now) {
      if (cancelled) return;
      if (startTs === null) startTs = now;
      var t = Math.min(1, (now - startTs) / duration);
      var value = Math.round(end * easeOutCubic(t));
      if (value !== lastShown) {
        el.textContent = heroNumber(value);
        lastShown = value;
      }
      if (t < 1) {
        rafId = requestAnimationFrame(frame);
      } else {
        finish();
      }
    }

    rafId = requestAnimationFrame(frame);

    return {
      setTarget: function (next) {
        end = Math.max(0, Math.round(Number(next) || 0));
        el.style.minWidth = Math.max(heroNumber(end).length, 1) + 'ch';
        if (finished) {
          el.textContent = heroNumber(end);
          lastShown = end;
        }
      },
      cancel: function () {
        cancelled = true;
        if (rafId) cancelAnimationFrame(rafId);
        el.classList.remove('is-counting');
      }
    };
  }

  function setHeroStatStatic(el, value) {
    if (!el) return;
    var end = Math.max(0, Math.round(Number(value) || 0));
    el.textContent = heroNumber(end);
    el.classList.remove('is-counting', 'is-count-pending');
    el.style.minWidth = '';
  }

  // 立刻用 HTML/data-fallback 开播，不等 home-stats；避免停在 0 等待网络
  function initHeroStatCountUp() {
    var nodeEl = document.getElementById('heroNodeCount');
    var edgeEl = document.getElementById('heroEdgeCount');
    var mainEl = document.getElementById('heroMainRouteCount');
    var depthEl = document.getElementById('heroDepthRouteCount');
    var companyEl = document.getElementById('heroCompanyCount');
    var labEl = document.getElementById('heroLabCount');
    if (!nodeEl && !edgeEl && !mainEl && !depthEl && !companyEl && !labEl) return;

    var homeCompanyLinks = document.querySelectorAll('#homeCompanyLinks a');
    var homeLabLinks = document.querySelectorAll('#homeLabLinks a');
    heroStatsCountUpFallbacks = {
      nodes: readHeroStatFallback(nodeEl, 0),
      edges: readHeroStatFallback(edgeEl, 0),
      main: readHeroStatFallback(mainEl, 1),
      depth: homeDepthRouteCount(depthEl),
      company: homeCompanyLinks.length || readHeroStatFallback(companyEl, 12),
      lab: homeLabLinks.length || readHeroStatFallback(labEl, 2)
    };

    if (!getHeroStatsCountUpEnabled()) {
      setHeroStatStatic(nodeEl, heroStatsCountUpFallbacks.nodes);
      setHeroStatStatic(edgeEl, heroStatsCountUpFallbacks.edges);
      setHeroStatStatic(mainEl, heroStatsCountUpFallbacks.main);
      setHeroStatStatic(depthEl, heroStatsCountUpFallbacks.depth);
      setHeroStatStatic(companyEl, heroStatsCountUpFallbacks.company);
      setHeroStatStatic(labEl, heroStatsCountUpFallbacks.lab);
      return;
    }

    heroStatsAnimators = {};
    if (nodeEl) heroStatsAnimators.nodes = animateCountUp(nodeEl, heroStatsCountUpFallbacks.nodes);
    if (edgeEl) heroStatsAnimators.edges = animateCountUp(edgeEl, heroStatsCountUpFallbacks.edges);
    if (mainEl) heroStatsAnimators.main = animateCountUp(mainEl, heroStatsCountUpFallbacks.main);
    if (depthEl) heroStatsAnimators.depth = animateCountUp(depthEl, heroStatsCountUpFallbacks.depth);
    if (companyEl) heroStatsAnimators.company = animateCountUp(companyEl, heroStatsCountUpFallbacks.company);
    if (labEl) heroStatsAnimators.lab = animateCountUp(labEl, heroStatsCountUpFallbacks.lab);
  }

  function renderHomeStats(graphStats) {
    var heroNodeCount = document.getElementById('heroNodeCount');
    var heroEdgeCount = document.getElementById('heroEdgeCount');
    var heroMainRouteCount = document.getElementById('heroMainRouteCount');
    var heroDepthRouteCount = document.getElementById('heroDepthRouteCount');
    var heroCompanyCount = document.getElementById('heroCompanyCount');
    var heroLabCount = document.getElementById('heroLabCount');
    var wikiSearchSubtitle = document.getElementById('wikiSearchSubtitle');
    if (!heroNodeCount && !heroEdgeCount && !wikiSearchSubtitle && !heroMainRouteCount && !heroDepthRouteCount &&
      !heroCompanyCount && !heroLabCount) {
      return;
    }

    var nodeCount = graphStats && typeof graphStats.node_count === 'number' ? graphStats.node_count : null;
    var edgeCount = graphStats && typeof graphStats.edge_count === 'number' ? graphStats.edge_count : null;
    var play = getHeroStatsCountUpEnabled();
    var fallbacks = heroStatsCountUpFallbacks;
    var anim = heroStatsAnimators;

    function applyStat(el, key, target) {
      if (!el) return;
      if (play && anim && anim[key]) {
        anim[key].setTarget(target);
        return;
      }
      setHeroStatStatic(el, target);
    }

    if (heroNodeCount) {
      var nodeTarget = nodeCount !== null
        ? nodeCount
        : (fallbacks ? fallbacks.nodes : parseHeroStatNumber(heroNodeCount, 0));
      applyStat(heroNodeCount, 'nodes', nodeTarget);
    }
    if (heroEdgeCount) {
      var edgeTarget = edgeCount !== null
        ? edgeCount
        : (fallbacks ? fallbacks.edges : parseHeroStatNumber(heroEdgeCount, 0));
      applyStat(heroEdgeCount, 'edges', edgeTarget);
    }
    if (heroMainRouteCount) {
      var mainTarget = fallbacks ? fallbacks.main : parseHeroStatNumber(heroMainRouteCount, 1);
      if (play || fallbacks) applyStat(heroMainRouteCount, 'main', mainTarget);
    }
    if (heroDepthRouteCount) {
      var depthTarget = fallbacks ? fallbacks.depth : homeDepthRouteCount(heroDepthRouteCount);
      if (play || fallbacks) applyStat(heroDepthRouteCount, 'depth', depthTarget);
    }
    if (heroCompanyCount) {
      var companyTarget = fallbacks ? fallbacks.company : parseHeroStatNumber(heroCompanyCount, 12);
      if (play || fallbacks) applyStat(heroCompanyCount, 'company', companyTarget);
    }
    if (heroLabCount) {
      var labTarget = fallbacks ? fallbacks.lab : parseHeroStatNumber(heroLabCount, 2);
      if (play || fallbacks) applyStat(heroLabCount, 'lab', labTarget);
    }
    if (wikiSearchSubtitle && nodeCount !== null) {
      wikiSearchSubtitle.textContent = '在 ' + nodeCount + ' 个知识节点中快速定位概念、方法或任务。↑↓ 键导航，Enter 打开，Esc 清空。';
    }
    var homeCommunityFilter = document.getElementById('wikiCommunityFilter');
    if (homeCommunityFilter && graphStats && Array.isArray(graphStats.communities) &&
        !homeCommunityFilter.getAttribute('data-communities-populated')) {
      window.RNHomeI18n?.registerCommunities(graphStats.communities);
      homeCommunityFilter.setAttribute('data-communities-populated', '1');
      var preservedCommunity = homeCommunityFilter.value;
      var sortedCommunities = graphStats.communities.toSorted(function (a, b) {
        if (a.id === 'community-other') return 1;
        if (b.id === 'community-other') return -1;
        return (b.size || 0) - (a.size || 0);
      });
      var optHtml = '<option value="">全部社区</option>';
      for (var ci = 0; ci < sortedCommunities.length; ci++) {
        var cItem = sortedCommunities[ci];
        if (!cItem || !cItem.id) continue;
        var cLabel = cItem.label || cItem.id;
        if (cItem.size != null) cLabel += ' (' + cItem.size + ')';
        optHtml += '<option value="' + escapeHtml(cItem.id) + '">' + escapeHtml(cLabel) + '</option>';
      }
      homeCommunityFilter.innerHTML = optHtml;
      if (preservedCommunity) {
        homeCommunityFilter.value = preservedCommunity;
        if (homeCommunityFilter.value !== preservedCommunity) homeCommunityFilter.value = '';
      }
    }
  }

  function detailHref(id) {
    return 'detail.html?id=' + encodeURIComponent(id);
  }

  function latestNodeHref(meta) {
    if (!meta || !meta.detail_id) return '';
    if (isRoadmapPageId(meta.detail_id, null, { type: meta.type, path: meta.path })) {
      return roadmapHref(meta.detail_id);
    }
    return detailHref(meta.detail_id);
  }

  function pageHref(id, detailPages) {
    if (!id) return '';
    var page = detailPages && detailPages[id];
    if (page && page.type === 'roadmap_page') return roadmapHref(id);
    return detailHref(id);
  }

  function isRoadmapPageId(id, detailPages, hints) {
    if (!id) return false;
    var page = detailPages && detailPages[id];
    if (page && page.type === 'roadmap_page') return true;
    var hint = hints || {};
    if (hint.type === 'roadmap_page') return true;
    if (hint.page_type === 'roadmap') return true;
    var path = hint.path || id;
    return String(path).indexOf('roadmap/') === 0 || String(id).indexOf('roadmap-') === 0;
  }

  // 首页热门主题 chips：数据来自 home-stats.json 的 top_communities（图谱社区规模 Top-N，
  // 随 make graph 演化）；数据缺席时保留 index.html 内的静态兜底 chips 不动
  function renderHotTopics(homeStats) {
    var mount = document.getElementById('wikiHotTopics');
    if (!mount) return;
    var list = homeStats && Array.isArray(homeStats.top_communities) ? homeStats.top_communities : [];
    var html = '';
    for (var i = 0; i < list.length && i < 6; i++) {
      var item = list[i];
      if (!item || !item.label) continue;
      var label = String(item.label);
      var tip = typeof item.size === 'number' ? label + ' 社区 · ' + item.size + ' 个节点' : label;
      html +=
        '<button class="tag-chip" data-wiki-tag="' + escapeHtml(label) +
        '" title="' + escapeHtml(tip) + '">' + escapeHtml(label) + '</button>';
    }
    if (html) mount.innerHTML = html;
  }

  function wikiTypeLabel(type, context) {
    var api = window.RNWikiTypeLabels;
    if (!api) return type ? String(type) : '知识页';
    if (context === 'updates') return api.formatChinese(type);
    return api.formatBilingual(type);
  }

  function uiIconHtml(name) {
    if (window.RNIcons && window.RNIcons.svg) return window.RNIcons.svg(name);
    if (name === 'star') {
      return '<svg class="ui-icon ui-icon--star" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">' +
        '<path d="M8 1.8l1.85 3.76 4.15.6-3 2.93.71 4.13L8 11.27l-3.71 1.95.71-4.13-3-2.93 4.15-.6L8 1.8Z" fill="currentColor" stroke="currentColor" stroke-width="0.9" stroke-linejoin="round"/></svg>';
    }
    return '';
  }

  function depthIconHtml(key, meta) {
    if (window.RNIcons && window.RNIcons.depthSvg) {
      return window.RNIcons.depthSvg(key, meta && meta.icon);
    }
    return uiIconHtml('tag');
  }

  // 与「最新知识节点」行后缀一致：开源星标 + 社区短标签
  function renderUpdatesItemRepoStar(meta) {
    if (!meta || !meta.has_repo) return '';
    if (window.RNIcons && window.RNIcons.repoStarHtml) return window.RNIcons.repoStarHtml();
    return '<span class="updates-item-opensource" aria-label="含开源仓库" title="含开源仓库">' + uiIconHtml('star') + '</span>';
  }

  // 详情页标题：has_repo（导出期判定，见 export_minimal.page_has_repo_source）时在标题末尾加 ⭐️（与列表行同口径）；
  // 正文 sources/repos 链接为旧缓存数据的兜底
  function detailPageHasRepo(detailPage) {
    if (!detailPage) return false;
    if (detailPage.has_repo) return true;
    return /(?:\.\.\/)*sources\/repos\/[^)\s]+\.md\b/.test(detailPage.content_markdown || '');
  }

  function renderDetailTitleWithRepoStar(titleEl, titleText, hasRepo) {
    if (!titleEl) return;
    var text = titleText || '';
    if (hasRepo) {
      titleEl.innerHTML = escapeHtml(text) + renderUpdatesItemRepoStar({ has_repo: true });
    } else {
      titleEl.textContent = text;
    }
  }

  function renderUpdatesItemCommunityCat(meta) {
    if (!meta || !meta.community_label) return '';
    var label = shortenCommunityLabel(meta.community_label);
    if (!label || label === '未分类') return '';
    return '<span class="updates-item-cat">' + escapeHtml(label) + '</span>';
  }

  // 首页「最新知识节点」紧凑列表：优先 latest_wiki_nodes 中的新增，
  // 不足时从 wiki-activity.days（升序）自新到旧回填，并补齐 recency。
  function homeLatestItemsOf(homeStats) {
    if (homeStats && Array.isArray(homeStats.latest_wiki_nodes) && homeStats.latest_wiki_nodes.length) {
      return homeStats.latest_wiki_nodes;
    }
    if (homeStats && homeStats.latest_wiki_node && homeStats.latest_wiki_node.detail_id) {
      return [homeStats.latest_wiki_node];
    }
    return [];
  }

  function collectHomeCompactAddedNodes(items, wikiActivity, maxItems) {
    var limit = typeof maxItems === 'number' && maxItems > 0 ? maxItems : 5;
    var compactItems = [];
    var seenCompact = {};
    if (Array.isArray(items)) {
      for (var cfi = 0; cfi < items.length && compactItems.length < limit; cfi++) {
        var item = items[cfi];
        if (!item || !item.detail_id || item.action !== 'added') continue;
        if (seenCompact[item.detail_id]) continue;
        seenCompact[item.detail_id] = true;
        compactItems.push(item);
      }
    }
    var days = wikiActivity && Array.isArray(wikiActivity.days) ? wikiActivity.days : [];
    for (var adi = days.length - 1; adi >= 0 && compactItems.length < limit; adi--) {
      var actDay = days[adi];
      var dayNodes = actDay && Array.isArray(actDay.nodes) ? actDay.nodes : [];
      var dayDate = actDay && actDay.date ? String(actDay.date) : '';
      for (var dni = 0; dni < dayNodes.length && compactItems.length < limit; dni++) {
        var dayNode = dayNodes[dni];
        if (!dayNode || !dayNode.detail_id || dayNode.action !== 'added') continue;
        if (seenCompact[dayNode.detail_id]) continue;
        seenCompact[dayNode.detail_id] = true;
        if (dayNode.recency || !dayDate) {
          compactItems.push(dayNode);
        } else {
          compactItems.push(Object.assign({}, dayNode, { recency: dayDate }));
        }
      }
    }
    return compactItems;
  }

  // wiki-activity.json 紧凑格式（scripts/generate_link_graph.py 写出）：node_index 存每个节点一份
  // 元数据，days[].nodes 只存 [detail_id, action]；这里还原成每条引用自带元数据的原结构。
  // 旧格式（nodes 为对象数组）原样返回。
  function expandWikiActivity(data) {
    if (!data || !data.node_index || !Array.isArray(data.days)) return data;
    var index = data.node_index;
    var days = data.days;
    for (var di = 0; di < days.length; di++) {
      var refs = days[di] && days[di].nodes;
      if (!Array.isArray(refs) || !refs.length || !Array.isArray(refs[0])) continue;
      var nodes = [];
      for (var ri = 0; ri < refs.length; ri++) {
        var ref = refs[ri];
        var node = { detail_id: ref[0] };
        var meta = index[ref[0]];
        for (var key in meta) {
          if (Object.prototype.hasOwnProperty.call(meta, key)) node[key] = meta[key];
        }
        if (ref[1]) node.action = ref[1];
        nodes.push(node);
      }
      days[di].nodes = nodes;
    }
    return data;
  }

  function renderUpdatesItemSuffix(meta) {
    return renderUpdatesItemRepoStar(meta) + renderUpdatesItemCommunityCat(meta);
  }

  // 节点健康度 3 格小条：亮格数 = 得分（0–3），颜色与图谱「按健康度」一致。
  // 页面上只画小条；说明（逐项是否达标，health_gaps 位掩码，判据见 scripts/generate_link_graph.py
  // compute_health）放进悬停小条时弹出的信息框（setupHealthTip）。
  // 旧缓存数据无 health_score 时输出空格位，保持整列对齐。
  var HEALTH_ITEM_LABELS = ['摘要与来源', '阅读骨架', '原文通读'];
  var ROADMAP_HEALTH_ITEM_LABELS = ['首屏导读', '站内链接 ≥5', '阶段化结构'];
  var REFERENCE_HEALTH_ITEM_LABELS = ['摘要与来源', '选读导航', '分类覆盖与交叉链接'];
  var TECH_MAP_HEALTH_ITEM_LABELS = ['摘要与来源', '结构图谱与导航', '站内入口 ≥3'];
  var HEALTH_GAP_STATUS = 8; // wiki 页 status 为 stub / draft：得分按 1 / 2 封顶
  // 信息框各行：「健康度 2/3」「摘要与来源（1/1）」「阅读骨架（1/1）」「原文通读（0/1）」[封顶说明]
  function healthTipLines(meta) {
    var score = Math.max(0, Math.min(3, meta.health_score));
    var isRoadmap = meta.type === 'roadmap_page' || meta.type === 'roadmap';
    var isReference = meta.type === 'reference_page';
    var isTechMap = meta.type === 'tech_map_node';
    var lines = [(isRoadmap ? '路线健康度 ' : isReference ? '参考页健康度 ' : isTechMap ? '技术地图健康度 ' : '健康度 ') + score + '/3'];
    // 旧缓存数据只有得分没有缺项位：只报分数，不误报各项达标
    if (typeof meta.health_gaps !== 'number') return lines;
    var labels = isRoadmap ? ROADMAP_HEALTH_ITEM_LABELS : isReference ? REFERENCE_HEALTH_ITEM_LABELS : isTechMap ? TECH_MAP_HEALTH_ITEM_LABELS : HEALTH_ITEM_LABELS;
    for (var gi = 0; gi < labels.length; gi++) {
      lines.push(labels[gi] + '（' + (meta.health_gaps & (1 << gi) ? 0 : 1) + '/1）');
    }
    if (meta.health_gaps & HEALTH_GAP_STATUS) lines.push('条目尚未完成，得分按存根或草稿状态封顶');
    return lines;
  }
  // 小条本体：亮 score 格（0–3），lines 为信息框各行
  function healthBarMarkup(score, lines) {
    var segs = '';
    for (var si = 0; si < 3; si++) segs += '<i' + (si < score ? ' class="is-on"' : '') + '></i>';
    // data-health-tip 按行（\n）存信息框文字；读屏软件读 aria-label
    return '<span class="node-health node-health--' + score + '" role="img" data-health-tip="' +
      escapeHtml(lines.join('\n')) + '" aria-label="' + escapeHtml(lines.join('；')) + '">' + segs + '</span>';
  }
  function renderHealthBar(meta) {
    if (!meta || typeof meta.health_score !== 'number') {
      return '<span class="node-health node-health--empty" aria-hidden="true"></span>';
    }
    return healthBarMarkup(Math.max(0, Math.min(3, meta.health_score)), healthTipLines(meta));
  }
  // 路线元信息「节点平均健康度」：路线知识地图节点（各阶段列出的节点，与增长趋势「纵深路线健康度」同口径）
  // 的平均分，小条按四舍五入点亮，信息框给出精确平均分与各档节点数
  function renderRouteNodeHealthHtml(roadmapPage, detailPages) {
    var seen = {};
    var counts = [0, 0, 0, 0];
    var stages = (roadmapPage && roadmapPage.stages) || [];
    for (var si = 0; si < stages.length; si++) {
      var items = stages[si].related_items || [];
      for (var ii = 0; ii < items.length; ii++) {
        var page = detailPages[items[ii]];
        if (seen[items[ii]] || !page || typeof page.health_score !== 'number') continue;
        seen[items[ii]] = true;
        counts[Math.max(0, Math.min(3, page.health_score))] += 1;
      }
    }
    var n = counts[0] + counts[1] + counts[2] + counts[3];
    if (!n) return '';
    var avg = (counts[1] + 2 * counts[2] + 3 * counts[3]) / n;
    return healthBarMarkup(Math.round(avg), [
      '节点平均健康度 ' + avg.toFixed(2) + '/3',
      '知识地图 ' + n + ' 个节点',
      '3 分 ' + counts[3] + ' · 2 分 ' + counts[2] + ' · 1 分 ' + counts[1] + ' · 0 分 ' + counts[0]
    ]);
  }
  // 元信息行：只放小条，无分数时整行隐藏
  function renderHealthMetaHtml(meta) {
    if (!meta || typeof meta.health_score !== 'number') return '';
    return renderHealthBar(meta);
  }
  // 节点浮窗（graph-tooltip.js）与图谱侧栏复用同一套小条
  if (typeof window !== 'undefined') {
    window.RNNodeHealth = { renderBar: renderHealthBar, renderMeta: renderHealthMetaHtml };
  }

  // 健康度信息框：全站共用一个浮层，悬停任一小条时贴在其下方（放不下则在上方）。
  // 触屏：轻点小条弹出、再点或点别处收起（不依赖模拟 mouseover，iOS 对普通元素不一定派发）；页面滚动即收起。
  // 图谱节点浮窗本身不接收鼠标（pointer-events: none），桌面上其中的小条无法悬停，看侧栏或详情页即可。
  function setupHealthTip() {
    if (typeof document === 'undefined' || !document.addEventListener) return;
    var tipEl = null;
    var anchor = null;
    function show(bar) {
      if (!tipEl) {
        tipEl = document.createElement('div');
        tipEl.className = 'node-health-tip';
        tipEl.setAttribute('role', 'tooltip');
        document.body.appendChild(tipEl);
      }
      anchor = bar;
      tipEl.textContent = bar.getAttribute('data-health-tip');
      tipEl.hidden = false;
      var r = bar.getBoundingClientRect();
      var w = tipEl.offsetWidth;
      var h = tipEl.offsetHeight;
      var top = r.bottom + 6;
      if (top + h > window.innerHeight - 8) top = Math.max(8, r.top - h - 6);
      tipEl.style.left = Math.max(8, Math.min(r.left, window.innerWidth - w - 8)) + 'px';
      tipEl.style.top = top + 'px';
    }
    function hide() {
      anchor = null;
      if (tipEl) tipEl.hidden = true;
    }
    function barOf(target) {
      return target && target.closest ? target.closest('.node-health[data-health-tip]') : null;
    }
    var lastTouch = 0;
    document.addEventListener('rn:home-language-change', hide);
    document.addEventListener('pointerup', function (ev) {
      if (ev.pointerType === 'mouse') return;
      lastTouch = Date.now();
      var bar = barOf(ev.target);
      if (bar && bar !== anchor) show(bar);
      else if (anchor) hide();
    });
    document.addEventListener('mouseover', function (ev) {
      if (Date.now() - lastTouch < 800) return; // 轻点之后的模拟 mouseover 交给上面的 pointerup
      var bar = barOf(ev.target);
      if (bar) {
        if (bar !== anchor) show(bar);
      } else if (anchor) {
        hide();
      }
    });
    document.addEventListener('scroll', function () { if (anchor) hide(); }, { capture: true, passive: true });
  }
  setupHealthTip();

  function renderActionBadge(action) {
    if (action === 'added') {
      return '<span class="updates-badge updates-badge-added">新增</span>';
    }
    if (action === 'maintained') {
      return '<span class="updates-badge">维护</span>';
    }
    return '';
  }

  function renderActionBadgeCell(action, cellClass) {
    var badge = renderActionBadge(action);
    if (badge) {
      return '<span class="' + cellClass + '">' + badge + '</span>';
    }
    return '<span class="' + cellClass + ' updates-badge-cell--empty" aria-hidden="true"></span>';
  }

  // 详情页关联区块复用首页「最新知识节点 / 互链枢纽」紧凑行列表
  function renderCompactLatestRow(item, options) {
    var opts = options || {};
    var href = opts.href || detailHref(item.detail_id || item.id);
    var rowType = wikiTypeLabel(item.type, opts.typeContext || 'updates');
    return '<li class="home-latest-row">' +
      '<span class="home-latest-row-date">' + escapeHtml(item.recency ? String(item.recency) : '') + '</span>' +
      renderActionBadgeCell(item.action, 'home-latest-row-badge') +
      '<span class="home-latest-row-type">' + escapeHtml(rowType) + '</span>' +
      renderHealthBar(item) +
      '<span class="home-latest-row-main"><a href="' + escapeHtml(href) + '">' +
      escapeHtml(item.label || item.title || item.detail_id || item.id || '') + '</a>' +
      renderUpdatesItemSuffix(item) +
      '</span></li>';
  }

  function renderCompactHubStyleRow(item, options) {
    var opts = options || {};
    var id = item.detail_id || item.id || '';
    var href = opts.href;
    if (!href) {
      href = item.type === 'roadmap_page' ? roadmapHref(id) : detailHref(id);
    }
    var typeLabel = opts.typeLabel || wikiTypeLabel(item.type, opts.typeContext || 'updates');
    var metaHtml = opts.metaHtml || '';
    // 关联项 / 相关推荐带健康度列；来源列表不带（列表须同时传 health，见 renderCompactHubStyleList）
    var healthHtml = opts.health ? renderHealthBar(item) : '';
    var linkAttrs = opts.external
      ? ' target="_blank" rel="noopener noreferrer"'
      : '';
    var mainHtml = href && href !== '#'
      ? '<a href="' + escapeHtml(href) + '"' + linkAttrs + '>' +
        escapeHtml(item.label || item.title || id) + '</a>'
      : '<span>' + escapeHtml(item.label || item.title || id) + '</span>';
    return '<li class="detail-compact-row">' +
      '<span class="detail-compact-type">' + escapeHtml(typeLabel) + '</span>' +
      healthHtml +
      '<span class="detail-compact-main">' + mainHtml +
      renderUpdatesItemSuffix(item) +
      '</span>' +
      (metaHtml
        ? '<span class="detail-compact-meta">' + metaHtml + '</span>'
        : '<span class="detail-compact-meta detail-compact-meta--empty" aria-hidden="true"></span>') +
      '</li>';
  }

  function renderCompactHubStyleList(container, rowsHtml, emptyText, options) {
    if (!container) return;
    if (!rowsHtml) {
      container.innerHTML = '<p class="data-meta">' + escapeHtml(emptyText || '暂无数据') + '</p>';
      removeLoadingState(container);
      return;
    }
    var listClass = options && options.health ? 'detail-compact-list detail-compact-list--health' : 'detail-compact-list';
    container.innerHTML = '<ol class="' + listClass + '">' + rowsHtml + '</ol>';
    removeLoadingState(container);
  }

  // 首页「互链枢纽 · Top 10」：数据来自 home-stats.json 的 top_hubs / top_paper_hubs
  //（graph-stats.json 全站互链度 Top-10 的轻量投影），全站 / 论文两个 tab 共用一套紧凑行渲染
  function renderHomeHubList(mount, hubs, emptyText) {
    if (!mount) return;
    mount.classList.remove('data-loading');
    var list = Array.isArray(hubs) ? hubs : [];
    var html = '';
    var rank = 0;
    for (var i = 0; i < list.length; i++) {
      var hub = list[i];
      if (!hub || !hub.detail_id) continue;
      rank += 1;
      var href = isRoadmapPageId(hub.detail_id, null, hub)
        ? roadmapHref(hub.detail_id)
        : detailHref(hub.detail_id);
      html +=
        '<li class="home-hub-row">' +
        '<span class="home-hub-row-rank">' + rank + '</span>' +
        '<span class="home-hub-row-type">' + escapeHtml(wikiTypeLabel(hub.type, 'updates')) + '</span>' +
        renderHealthBar(hub) +
        '<span class="home-hub-row-main"><a href="' + escapeHtml(href) + '">' +
        escapeHtml(hub.label || hub.detail_id) +
        renderUpdatesItemRepoStar(hub) + '</a>' +
        renderUpdatesItemCommunityCat(hub) +
        '</span>' +
        '<span class="home-hub-row-degree" title="无向边总数（入链+出链）">互链 ' +
        escapeHtml(String(hub.degree != null ? hub.degree : 0)) + '</span>' +
        '</li>';
    }
    mount.innerHTML = html
      ? '<ol class="home-hub-list">' + html + '</ol>'
      : '<p class="data-meta">' + escapeHtml(emptyText) + '</p>';
  }

  function renderHomeHubs(homeStats) {
    var panelAll = document.getElementById('homeHubPanelAll');
    var panelPaper = document.getElementById('homeHubPanelPaper');
    var panelCommunity = document.getElementById('homeHubPanelCommunity');
    if (!panelAll && !panelPaper) return;
    renderHomeHubList(panelAll, homeStats && homeStats.top_hubs, '暂无互链统计数据。');
    renderHomeHubList(panelPaper, homeStats && homeStats.top_paper_hubs, '暂无论文互链统计数据。');

    var tabAll = document.getElementById('homeHubTabAll');
    var tabPaper = document.getElementById('homeHubTabPaper');
    var tabCommunity = document.getElementById('homeHubTabCommunity');
    var communityBar = document.getElementById('homeHubCommunityBar');
    var communitySelect = document.getElementById('homeHubCommunitySelect');
    var moreLink = document.getElementById('homeHubMoreLink');
    if (!tabAll || !tabPaper || !panelAll || !panelPaper) return;
    // 社区标签：各社区前 10（top_community_hubs，按规模降序）；旧缓存的 home-stats 没有该字段时不显示标签
    var communities = Array.isArray(homeStats && homeStats.top_community_hubs) ? homeStats.top_community_hubs : [];
    var hasCommunities = !!(communities.length && tabCommunity && panelCommunity && communityBar && communitySelect);
    var activeTab = 'all';

    function currentCommunity() {
      return communities[communitySelect.selectedIndex] || communities[0];
    }
    function renderCommunityHubs() {
      renderHomeHubList(panelCommunity, currentCommunity().hubs, '该社区暂无互链统计。');
    }
    // 「查看完整榜单」跟随当前标签，进入 hubs.html 的同一份榜单
    function syncMoreLink() {
      if (!moreLink) return;
      var href = 'hubs.html';
      if (activeTab === 'paper') href = 'hubs.html?tab=paper';
      if (activeTab === 'community' && hasCommunities) {
        href = 'hubs.html?community=' + encodeURIComponent(currentCommunity().id);
      }
      moreLink.setAttribute('href', href);
    }
    function activateHubTab(tab) {
      activeTab = tab;
      [[tabAll, panelAll, 'all'], [tabPaper, panelPaper, 'paper'], [tabCommunity, panelCommunity, 'community']]
        .forEach(function (t) {
          if (!t[0] || !t[1]) return;
          var on = t[2] === tab;
          t[0].classList.toggle('is-active', on);
          t[0].setAttribute('aria-pressed', String(on));
          t[1].hidden = !on;
        });
      if (communityBar) communityBar.hidden = tab !== 'community';
      syncMoreLink();
    }
    if (hasCommunities) {
      communitySelect.innerHTML = communities.map(function (c) {
        return '<option value="' + escapeHtml(c.id) + '">' + escapeHtml(c.label) + ' · ' + escapeHtml(String(c.size)) + '</option>';
      }).join('');
      renderCommunityHubs();
      tabCommunity.hidden = false;
      tabCommunity.addEventListener('click', function () { activateHubTab('community'); });
      communitySelect.addEventListener('change', function () {
        renderCommunityHubs();
        syncMoreLink();
      });
    }
    tabAll.addEventListener('click', function () { activateHubTab('all'); });
    tabPaper.addEventListener('click', function () { activateHubTab('paper'); });
  }

  // 完整互链榜单页 hubs.html：数据来自 hub-rankings.json（全站 / 论文全量排序）
  // 交互对齐 change-log：默认前 30、再展开 30、展开全部、收起至 30
  function renderHubsPage(rankings) {
    var panelAll = document.getElementById('hubsPanelAll');
    var panelPaper = document.getElementById('hubsPanelPaper');
    var panelCommunity = document.getElementById('hubsPanelCommunity');
    var picker = document.getElementById('hubsCommunityPicker');
    if (!panelAll && !panelPaper) return;
    var HUBS_WINDOW = 30;
    var HUBS_STEP = 30;
    var allHubs = Array.isArray(rankings && rankings.all) ? rankings.all : [];
    var paperHubs = Array.isArray(rankings && rankings.paper) ? rankings.paper : [];
    // 社区榜单：按 community_label 从全站榜单筛出，沿用全站的互链度降序；社区按规模降序
    var communities = Array.isArray(rankings && rankings.communities) ? rankings.communities : [];
    var activeCommunity = null;
    var communityHubs = [];
    var state = {
      all: { limit: HUBS_WINDOW, showAll: false },
      paper: { limit: HUBS_WINDOW, showAll: false },
      community: { limit: HUBS_WINDOW, showAll: false }
    };
    var activeTab = 'all';

    function listFor(tab) {
      if (tab === 'paper') return paperHubs;
      if (tab === 'community') return communityHubs;
      return allHubs;
    }

    // 「视觉-语言-动作（Vision-Language-Action, VLA） 社区」→「视觉-语言-动作」
    function shortCommunityLabel(label) {
      return String(label || '').replace(/\s*社区\s*$/, '').replace(/（[^（）]*）$/, '');
    }

    function visibleSlice(list, st) {
      if (!list.length) return [];
      if (st.showAll || list.length <= st.limit) return list;
      return list.slice(0, st.limit);
    }

    function buildHubsActions(list, st) {
      if (!list.length) return '';
      var visibleCount = visibleSlice(list, st).length;
      var isExpanded = st.showAll || st.limit > HUBS_WINDOW;
      var canExpandMore = !st.showAll && visibleCount < list.length;
      var leftButtons = [];
      if (canExpandMore) {
        leftButtons.push(
          '<button type="button" class="btn-secondary hubs-list-more">再展开 ' +
          HUBS_STEP + ' 个</button>'
        );
        leftButtons.push(
          '<button type="button" class="btn-secondary hubs-list-show-all">展开全部</button>'
        );
      }
      if (isExpanded) {
        leftButtons.push(
          '<button type="button" class="btn-secondary hubs-list-collapse">收起至 ' +
          HUBS_WINDOW + ' 个</button>'
        );
      }
      return (
        '<div class="updates-timeline-actions hubs-list-actions" role="group" aria-label="榜单展开导航">' +
        '<div class="updates-timeline-actions-start">' + leftButtons.join('') + '</div>' +
        '<button type="button" class="btn-secondary hubs-list-back-top">回到顶部</button>' +
        '</div>'
      );
    }

    function updateHubsMeta() {
      var meta = document.getElementById('hubsMeta');
      if (!meta) return;
      var activeList = listFor(activeTab);
      var activeState = state[activeTab];
      var visibleCount = visibleSlice(activeList, activeState).length;
      var parts = [];
      if (allHubs.length) parts.push('全站 ' + allHubs.length + ' 个节点');
      if (paperHubs.length) parts.push('论文 ' + paperHubs.length + ' 篇');
      if (rankings && rankings.edge_count != null) {
        parts.push(String(rankings.edge_count) + ' 条互链');
      }
      if (activeTab === 'community' && activeCommunity) {
        parts.push(shortCommunityLabel(activeCommunity.label) + '社区 ' + communityHubs.length + ' 个节点');
      }
      if (activeList.length) {
        if (activeState.showAll || visibleCount >= activeList.length) {
          parts.push('当前显示全部 ' + visibleCount + ' 名');
        } else {
          parts.push('当前显示前 ' + visibleCount + ' 名');
        }
      }
      meta.textContent = parts.length ? parts.join(' · ') : '';
    }

    function renderPanel(panel, list, st, emptyText) {
      if (!panel) return;
      renderHomeHubList(panel, visibleSlice(list, st), emptyText);
      if (list.length) {
        panel.insertAdjacentHTML('beforeend', buildHubsActions(list, st));
      }
    }

    function refreshHubsPanels() {
      renderPanel(panelAll, allHubs, state.all, '暂无互链统计数据。');
      renderPanel(panelPaper, paperHubs, state.paper, '暂无论文互链统计数据。');
      renderPanel(panelCommunity, communityHubs, state.community,
        communities.length ? '该社区暂无节点。' : '暂无社区榜单数据。');
      updateHubsMeta();
    }

    refreshHubsPanels();

    var tabAll = document.getElementById('hubsTabAll');
    var tabPaper = document.getElementById('hubsTabPaper');
    var tabCommunity = document.getElementById('hubsTabCommunity');
    if (!tabAll || !tabPaper || !panelAll || !panelPaper) return;

    // 地址栏同步当前榜单（?tab=paper / ?community=<id>），可分享、可从增长趋势页直达
    function syncHubsUrl() {
      var query = '';
      if (activeTab === 'paper') query = '?tab=paper';
      if (activeTab === 'community' && activeCommunity) query = '?community=' + encodeURIComponent(activeCommunity.id);
      try {
        window.history.replaceState(null, '', window.location.pathname + query + window.location.hash);
      } catch { /* file:// 等环境不支持时忽略 */ }
    }

    function renderCommunityPicker() {
      if (!picker) return;
      picker.innerHTML = communities.map(function (c) {
        var on = !!activeCommunity && c.id === activeCommunity.id;
        return '<button type="button" class="co-tab' + (on ? ' is-active' : '') + '" data-community="' +
          escapeHtml(c.id) + '" aria-pressed="' + on + '" title="' + escapeHtml(c.label) + '">' +
          escapeHtml(shortCommunityLabel(c.label)) + '<span class="co-tab-count">' + c.size + '</span></button>';
      }).join('');
      centerActiveCommunityChip();
    }

    // 窄屏选择条横向滚动时，把当前社区滚进可视区（同公司路线页的切换条）；选择条隐藏时宽度为 0，显示后再调
    function centerActiveCommunityChip() {
      var active = picker && !picker.hidden && picker.querySelector('.co-tab.is-active');
      if (active && picker.scrollWidth > picker.clientWidth) {
        picker.scrollLeft = active.offsetLeft - (picker.clientWidth - active.offsetWidth) / 2;
      }
    }

    // 未知 id 时回落到规模最大的社区
    function selectCommunity(id) {
      activeCommunity = communities.filter(function (c) { return c.id === id; })[0] || communities[0] || null;
      communityHubs = activeCommunity
        ? allHubs.filter(function (h) { return h.community_label === activeCommunity.label; })
        : [];
      state.community.limit = HUBS_WINDOW;
      state.community.showAll = false;
      renderCommunityPicker();
      refreshHubsPanels();
      syncHubsUrl();
    }

    function activateHubsTab(tab) {
      activeTab = tab;
      [[tabAll, panelAll, 'all'], [tabPaper, panelPaper, 'paper'], [tabCommunity, panelCommunity, 'community']]
        .forEach(function (t) {
          if (!t[0] || !t[1]) return;
          var on = t[2] === tab;
          t[0].classList.toggle('is-active', on);
          t[0].setAttribute('aria-pressed', String(on));
          t[1].hidden = !on;
        });
      if (picker) picker.hidden = tab !== 'community';
      if (tab === 'community' && !activeCommunity) selectCommunity(null);
      if (tab === 'community') centerActiveCommunityChip();
      updateHubsMeta();
      syncHubsUrl();
    }
    tabAll.addEventListener('click', function () { activateHubsTab('all'); });
    tabPaper.addEventListener('click', function () { activateHubsTab('paper'); });
    if (tabCommunity && panelCommunity) {
      tabCommunity.addEventListener('click', function () { activateHubsTab('community'); });
    }

    var params = new URLSearchParams(window.location.search);
    if (params.has('community') && tabCommunity && panelCommunity) {
      selectCommunity(params.get('community'));
      activateHubsTab('community');
    } else if (params.get('tab') === 'paper') {
      activateHubsTab('paper');
    }

    var hubsSection = document.getElementById('hubs-section');
    if (!hubsSection) return;
    hubsSection.addEventListener('click', function (ev) {
      var communityBtn = ev.target.closest('button[data-community]');
      if (communityBtn) {
        selectCommunity(communityBtn.getAttribute('data-community'));
        return;
      }
      var activeState = state[activeTab];
      var moreBtn = ev.target.closest('button.hubs-list-more');
      if (moreBtn) {
        if (!activeState.showAll) activeState.limit += HUBS_STEP;
        refreshHubsPanels();
        return;
      }
      var showAllBtn = ev.target.closest('button.hubs-list-show-all');
      if (showAllBtn) {
        activeState.showAll = true;
        refreshHubsPanels();
        return;
      }
      var collapseBtn = ev.target.closest('button.hubs-list-collapse');
      if (collapseBtn) {
        activeState.limit = HUBS_WINDOW;
        activeState.showAll = false;
        refreshHubsPanels();
        return;
      }
      var backTopBtn = ev.target.closest('button.hubs-list-back-top');
      if (backTopBtn) {
        var scrollTarget = document.getElementById('hubs-heading') ||
          document.getElementById('hubs-section') ||
          document.querySelector('.site-header');
        if (scrollTarget && scrollTarget.scrollIntoView) {
          scrollTarget.scrollIntoView({ behavior: 'smooth', block: 'start' });
        } else {
          window.scrollTo({ top: 0, behavior: 'smooth' });
        }
      }
    });
  }

  // ── 首页知识节点活跃度热力图（GitHub 风格，数据源 exports/wiki-activity.json）──
  var HOME_HEATMAP_DAY_MS = 24 * 60 * 60 * 1000;
  // GitHub 同款固定一年窗口：53 周列，最新周在最右，无数据日期为空格
  var HOME_HEATMAP_WEEKS = 53;
  // 周一为第一行，仅标注 一/三/五 三行（与 GitHub Mon/Wed/Fri 一致）
  var HOME_HEATMAP_WEEKDAY_LABELS = ['一', '', '三', '', '五', '', ''];

  function homeHeatmapParseDate(value) {
    var m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(value || ''));
    if (!m) return null;
    var ms = Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
    return isNaN(ms) ? null : ms;
  }

  function homeHeatmapIsoDate(ms) {
    var d = new Date(ms);
    var mm = String(d.getUTCMonth() + 1);
    var dd = String(d.getUTCDate());
    if (mm.length < 2) mm = '0' + mm;
    if (dd.length < 2) dd = '0' + dd;
    return d.getUTCFullYear() + '-' + mm + '-' + dd;
  }

  function homeHeatmapTodayUtcMs() {
    var now = new Date();
    return Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
  }

  function homeHeatmapWeekStartMs(ms) {
    return ms - ((new Date(ms).getUTCDay() + 6) % 7) * HOME_HEATMAP_DAY_MS;
  }

  // 固定 53 周窗口：右缘对齐「今天」所在周（GitHub 同款），左缘随日历推进同步滑出
  function homeHeatmapWindowBounds(anchorMs) {
    var lastWeekStartMs = homeHeatmapWeekStartMs(anchorMs);
    return {
      startMs: lastWeekStartMs - (HOME_HEATMAP_WEEKS - 1) * 7 * HOME_HEATMAP_DAY_MS,
      endMs: lastWeekStartMs + 6 * HOME_HEATMAP_DAY_MS
    };
  }

  // 非零日计数的四分位阈值：档位对离群的批量维护日保持稳健
  function homeHeatmapThresholds(counts) {
    var sorted = counts.toSorted(function (a, b) { return a - b; });
    function pick(ratio) {
      var idx = Math.min(sorted.length - 1, Math.floor(ratio * sorted.length));
      return sorted[idx];
    }
    return [pick(0.25), pick(0.5), pick(0.75)];
  }

  function homeHeatmapLevel(count, thresholds) {
    if (!count) return 0;
    if (count <= thresholds[0]) return 1;
    if (count <= thresholds[1]) return 2;
    if (count <= thresholds[2]) return 3;
    return 4;
  }

  // 热力图单日计数：addedOnly 用 added_count；否则用 count（新增+维护总量）
  function homeHeatmapDayCount(day, addedOnly) {
    if (!day) return 0;
    if (addedOnly) {
      return typeof day.added_count === 'number' ? day.added_count : 0;
    }
    return typeof day.count === 'number' ? day.count : 0;
  }

  function buildHomeWikiHeatmapHtml(days, options) {
    var addedOnly = !!(options && options.addedOnly);
    var countByDate = {};
    var hasActivity = false;
    var todayMs = homeHeatmapTodayUtcMs();
    var bounds = homeHeatmapWindowBounds(todayMs);
    var startMs = bounds.startMs;
    var endMs = bounds.endMs;
    var windowCounts = [];
    for (var i = 0; i < days.length; i++) {
      var day = days[i];
      var ms = homeHeatmapParseDate(day && day.date);
      var totalCount = day && typeof day.count === 'number' ? day.count : 0;
      var count = homeHeatmapDayCount(day, addedOnly);
      // 骨架是否出现看全日活动；色块强度跟随当前筛选口径
      if (ms === null || totalCount <= 0) continue;
      hasActivity = true;
      if (ms >= startMs && ms <= endMs && count > 0) {
        countByDate[day.date] = count;
        windowCounts.push(count);
      }
    }
    if (!hasActivity) return '';
    var thresholds = homeHeatmapThresholds(windowCounts.length ? windowCounts : [1]);
    var tipUnit = addedOnly ? '个新增节点' : '个节点';
    var legendHint = addedOnly ? '点击方格筛选当日新增' : '点击方格筛选当日节点';
    var gridLabel = addedOnly ? '按日期筛选新增知识节点' : '按日期筛选知识节点';

    var cellsHtml = '';
    var monthsHtml = '';
    var prevMonth = -1;
    var lastLabelWeek = -2;
    var week = 0;
    for (var weekMs = startMs; weekMs <= endMs; weekMs += 7 * HOME_HEATMAP_DAY_MS, week++) {
      var month = new Date(weekMs).getUTCMonth();
      var monthLabel = '';
      if (month !== prevMonth) {
        // 距上一个标签不足 2 列时跳过，避免文字重叠
        if (week - lastLabelWeek >= 2) {
          monthLabel = String(month + 1) + '月';
          lastLabelWeek = week;
        }
        prevMonth = month;
      }
      monthsHtml += '<span>' + monthLabel + '</span>';
      for (var row = 0; row < 7; row++) {
        var dayMs = weekMs + row * HOME_HEATMAP_DAY_MS;
        if (dayMs > todayMs) {
          // 仅未来日期留白；历史上无节点的日期与 GitHub 一样渲染为空格
          cellsHtml += '<span class="home-wiki-heatmap-cell is-pad" aria-hidden="true"></span>';
          continue;
        }
        var iso = homeHeatmapIsoDate(dayMs);
        var dayCount = countByDate[iso] || 0;
        if (!dayCount) {
          cellsHtml +=
            '<span class="home-wiki-heatmap-cell" data-level="0" title="' +
            iso + '：0 ' + tipUnit + '"></span>';
          continue;
        }
        var tip = iso + '：' + dayCount + ' ' + tipUnit;
        cellsHtml +=
          '<button type="button" class="home-wiki-heatmap-cell" data-level="' +
          homeHeatmapLevel(dayCount, thresholds) +
          '" data-date="' + iso + '" data-count="' + dayCount +
          '" title="' + tip +
          '" aria-pressed="false" aria-label="' + tip + '，点击筛选"></button>';
      }
    }

    var weekdaysHtml = '';
    for (var w = 0; w < 7; w++) {
      weekdaysHtml += '<span>' + HOME_HEATMAP_WEEKDAY_LABELS[w] + '</span>';
    }
    var legendCells = '';
    for (var lv = 0; lv <= 4; lv++) {
      legendCells += '<span class="home-wiki-heatmap-cell" data-level="' + lv + '"></span>';
    }
    return (
      '<div class="home-wiki-heatmap" data-count-mode="' + (addedOnly ? 'added' : 'total') + '">' +
      '<div class="home-wiki-heatmap-scroll">' +
      '<div class="home-wiki-heatmap-inner">' +
      '<div class="home-wiki-heatmap-months" aria-hidden="true">' + monthsHtml + '</div>' +
      '<div class="home-wiki-heatmap-body">' +
      '<div class="home-wiki-heatmap-weekdays" aria-hidden="true">' + weekdaysHtml + '</div>' +
      '<div class="home-wiki-heatmap-grid" data-week-count="' + HOME_HEATMAP_WEEKS +
      '" role="group" aria-label="' + gridLabel + '">' +
      cellsHtml +
      '</div></div></div></div>' +
      '<div class="home-wiki-heatmap-legend">' +
      '<span class="home-wiki-heatmap-legend-hint">' + legendHint + '</span>' +
      '<span>少</span>' + legendCells + '<span>多</span>' +
      '</div></div>'
    );
  }

  // 双语长标题只提取已有中文标题，保留原文供悬停和旧版使用。
  function homeLatestTitle(label) {
    var parts = label.split(' | ');
    if (parts.length === 2 && /[\u4e00-\u9fff]/.test(parts[0]) && !/[\u4e00-\u9fff]/.test(parts[1])) {
      return parts[0];
    }
    var translation = label.match(/^[^（\u4e00-\u9fff]{30,}（([^（）]*[\u4e00-\u9fff][^（）]*)）$/);
    return translation ? translation[1] : label;
  }

  function renderLatestWikiNode(homeStats, wikiActivity) {
    var mount = document.getElementById('homeLatestWikiModule');
    if (!mount) return;
    mount.classList.remove('data-loading');
    var items = homeLatestItemsOf(homeStats);

    // 首页两种样式共用最近五条新增，新版额外展示首句摘要。
    // 完整时间线与活跃度热力图迁至 change-log.html（可点「显示维护节点」）
    if (mount.hasAttribute('data-compact')) {
      var compactItems = collectHomeCompactAddedNodes(items, wikiActivity, 5);
      if (!compactItems.length) {
        mount.innerHTML = '<p class="data-meta">暂无「最近新增」数据。</p>';
        return;
      }
      var compactRows = '';
      for (var cri = 0; cri < compactItems.length; cri++) {
        var rowMeta = compactItems[cri];
        var rowType = wikiTypeLabel(rowMeta.type, 'updates');
        var fullTitle = rowMeta.label || rowMeta.detail_id;
        var title = homeLatestTitle(fullTitle);
        var summary = rowMeta.summary;
        compactRows +=
          '<li class="home-latest-row">' +
          '<time class="home-latest-row-date">' +
          escapeHtml(rowMeta.recency ? String(rowMeta.recency) : '') +
          '</time>' +
          renderActionBadgeCell(rowMeta.action, 'home-latest-row-badge') +
          '<span class="home-latest-row-type">' +
          escapeHtml(rowType) +
          '</span>' +
          renderHealthBar(rowMeta) +
          '<span class="home-latest-row-main"><a href="' +
          escapeHtml(latestNodeHref(rowMeta)) +
          '" title="' + escapeHtml(fullTitle) + '">' +
          (title === fullTitle ? escapeHtml(title) :
            '<span class="tech-only">' + escapeHtml(title) + '</span>' +
            '<span class="classic-only">' + escapeHtml(fullTitle) + '</span>') +
          renderUpdatesItemRepoStar(rowMeta) + '</a>' +
          renderUpdatesItemCommunityCat(rowMeta) +
          (summary ? '<span class="home-latest-row-summary tech-only">' + escapeHtml(summary) + '</span>' : '') +
          '</span></li>';
      }
      mount.innerHTML =
        '<ul class="home-latest-list">' + compactRows + '</ul>' +
        '<p class="home-latest-more classic-only"><a href="change-log.html">查看全部更新 →</a></p>';
      return;
    }

    // 时间线条目 / 单日区块（参考论文笔记站 updates.html：左轨道 + 日期圆点 + 条目行 + 超量折叠）
    var TIMELINE_FOLD_LIMIT = 10; // 超过则折叠
    var TIMELINE_FOLD_SHOW = 10;  // 折叠时先预览的条数
    var TIMELINE_FOLD_STEP = 10;  // 「再展开 N 项」步进（对齐时间线「再展开 30 天」）
    var activityDays = wikiActivity && Array.isArray(wikiActivity.days) ? wikiActivity.days : [];

    function countActionStats(metas) {
      var added = 0;
      var maintained = 0;
      for (var ci = 0; ci < metas.length; ci++) {
        if (metas[ci].action === 'added') added += 1;
        else if (metas[ci].action === 'maintained') maintained += 1;
      }
      return { added: added, maintained: maintained };
    }

    function filterMetasAddedOnly(metas) {
      var out = [];
      for (var fi = 0; fi < metas.length; fi++) {
        if (metas[fi] && metas[fi].action === 'added') out.push(metas[fi]);
      }
      return out;
    }

    function filterTimelineGroupsAddedOnly(groups) {
      var filtered = [];
      for (var gi = 0; gi < groups.length; gi++) {
        var g = groups[gi];
        var addedItems = filterMetasAddedOnly(g.items || []);
        if (!addedItems.length) continue;
        filtered.push({
          date: g.date,
          items: addedItems,
          totalCount: addedItems.length,
          addedCount: addedItems.length,
          maintainedCount: 0
        });
      }
      return filtered;
    }

    function formatDayMeta(metas, totalCount, dayStats) {
      var total = typeof totalCount === 'number' && totalCount > metas.length ? totalCount : metas.length;
      var stats = dayStats || countActionStats(metas);
      var metaParts = [];
      if (stats.added) metaParts.push(stats.added + ' 新增');
      if (stats.maintained) metaParts.push(stats.maintained + ' 维护');
      if (!metaParts.length) metaParts.push(total + ' 项');
      if (total > metas.length) metaParts.push('展示前 ' + metas.length + ' 项');
      return metaParts.join(' · ');
    }

    function renderTimelineItem(meta, folded) {
      var typeLabel = wikiTypeLabel(meta.type, 'updates');
      return (
        '<li class="updates-item' + (folded ? ' updates-item-folded' : '') + '">' +
        renderActionBadgeCell(meta.action, 'updates-badge-cell') +
        '<span class="updates-item-type">' + escapeHtml(typeLabel) + '</span>' +
        renderHealthBar(meta) +
        '<span class="updates-item-main">' +
        '<a class="updates-item-link" href="' + escapeHtml(latestNodeHref(meta)) + '">' +
        escapeHtml(meta.label || meta.detail_id) +
        '</a>' +
        renderUpdatesItemSuffix(meta) +
        '</span></li>'
      );
    }

    /** 单日展开导航：交互对齐「再展开 30 天」三按钮；视觉沿用 PR#1245 箭头+文案样式 */
    function renderDayActionButton(className, label, pointingUp) {
      return (
        '<button type="button" class="updates-day-more ' +
        className +
        (pointingUp ? ' is-collapse' : '') +
        '" aria-label="' +
        escapeHtml(label) +
        '">' +
        '<span class="updates-day-chevron" aria-hidden="true"></span>' +
        '<span class="updates-day-more-label">' +
        escapeHtml(label) +
        '</span>' +
        '</button>'
      );
    }

    function renderDayActions(total, showCount) {
      if (!(total > TIMELINE_FOLD_LIMIT)) return '';
      var canExpandMore = showCount < total;
      var isExpanded = showCount > TIMELINE_FOLD_SHOW;
      var leftButtons = [];
      if (canExpandMore) {
        leftButtons.push(
          renderDayActionButton(
            'updates-day-more-step',
            '再展开 ' + TIMELINE_FOLD_STEP + ' 项',
            false
          )
        );
        leftButtons.push(
          renderDayActionButton(
            'updates-day-show-all',
            '展开全部 ' + total + ' 项',
            false
          )
        );
      }
      if (isExpanded) {
        leftButtons.push(
          renderDayActionButton(
            'updates-day-collapse',
            '收起至前 ' + TIMELINE_FOLD_SHOW + ' 项',
            true
          )
        );
      }
      if (!leftButtons.length) return '';
      return (
        '<div class="updates-day-actions" role="group" aria-label="单日记录展开导航">' +
        leftButtons.join('') +
        '</div>'
      );
    }

    var dayMetasByDate = Object.create(null);

    function applyDayShowCount(daySection, showCount) {
      if (!daySection) return;
      var total = Number(daySection.getAttribute('data-total')) || 0;
      var next = Math.max(TIMELINE_FOLD_SHOW, Math.min(Number(showCount) || TIMELINE_FOLD_SHOW, total || TIMELINE_FOLD_SHOW));
      daySection.setAttribute('data-show', String(next));
      daySection.classList.toggle('is-collapsed', next <= TIMELINE_FOLD_SHOW);
      var listEl = daySection.querySelector('.updates-day-list');
      if (listEl) {
        var mounted = listEl.children.length;
        if (next > mounted) {
          var dateKey = daySection.getAttribute('data-date') || '';
          var allMetas = dayMetasByDate[dateKey];
          if (allMetas && allMetas.length) {
            var endIdx = Math.min(next, allMetas.length);
            var addHtml = '';
            for (var ai = mounted; ai < endIdx; ai++) {
              addHtml += renderTimelineItem(allMetas[ai], false);
            }
            if (addHtml) listEl.insertAdjacentHTML('beforeend', addHtml);
          }
        }
        var items = listEl.children;
        for (var ii = 0; ii < items.length; ii++) {
          items[ii].classList.toggle('updates-item-folded', ii >= next);
        }
      }
      var actionsHtml = renderDayActions(total, next);
      var actionsEl = daySection.querySelector('.updates-day-actions');
      if (actionsEl) {
        if (actionsHtml) actionsEl.outerHTML = actionsHtml;
        else actionsEl.parentNode.removeChild(actionsEl);
      } else if (actionsHtml) {
        daySection.insertAdjacentHTML('beforeend', actionsHtml);
      }
    }

    function renderTimelineDay(dateLabel, metas, totalCount, dayStats) {
      var fold = metas.length > TIMELINE_FOLD_LIMIT;
      var showCount = fold ? TIMELINE_FOLD_SHOW : metas.length;
      if (fold) dayMetasByDate[dateLabel || ''] = metas;
      var itemsHtml = '';
      // 长列表（单日数百条）首屏只挂载可见条数，点展开时再按步长增量插入 DOM
      for (var ii = 0; ii < showCount; ii++) {
        itemsHtml += renderTimelineItem(metas[ii], false);
      }
      var dayMeta = formatDayMeta(metas, totalCount, dayStats);
      return (
        '<section class="updates-day' +
        (fold ? ' is-collapsible is-collapsed' : '') +
        '"' +
        (fold
          ? ' data-date="' + escapeHtml(dateLabel || '') + '" data-total="' + metas.length + '" data-show="' + showCount + '"'
          : '') +
        '>' +
        '<h3 class="updates-day-date"><span class="updates-day-dot" aria-hidden="true"></span>' +
        escapeHtml(dateLabel || '未标注日期') +
        '<span class="updates-day-meta">' + escapeHtml(dayMeta) + '</span></h3>' +
        '<ul class="updates-day-list">' + itemsHtml + '</ul>' +
        (fold ? renderDayActions(metas.length, showCount) : '') +
        '</section>'
      );
    }

    function buildTimelineGroupsFromActivity(days) {
      var groups = [];
      var totalNodes = 0;
      for (var ai = days.length - 1; ai >= 0; ai--) {
        var dayEntry = days[ai];
        if (!dayEntry || !dayEntry.date) continue;
        var dayNodes = Array.isArray(dayEntry.nodes) ? dayEntry.nodes : [];
        if (!dayNodes.length) continue;
        var metas = [];
        for (var ni = 0; ni < dayNodes.length; ni++) {
          var nodeMeta = dayNodes[ni];
          if (!nodeMeta || !nodeMeta.detail_id) continue;
          metas.push({
            detail_id: nodeMeta.detail_id,
            label: nodeMeta.label || nodeMeta.detail_id,
            type: nodeMeta.type || '',
            action: nodeMeta.action || '',
            recency: dayEntry.date,
            source: nodeMeta.source || 'git',
            path: nodeMeta.path || '',
            has_repo: !!nodeMeta.has_repo,
            community_label: nodeMeta.community_label || '',
            health_score: nodeMeta.health_score,
            health_gaps: nodeMeta.health_gaps
          });
        }
        if (!metas.length) continue;
        var dayCount = typeof dayEntry.count === 'number' ? dayEntry.count : metas.length;
        totalNodes += dayCount;
        groups.push({
          date: dayEntry.date,
          items: metas,
          totalCount: dayCount,
          addedCount: typeof dayEntry.added_count === 'number' ? dayEntry.added_count : 0,
          maintainedCount: typeof dayEntry.maintained_count === 'number' ? dayEntry.maintained_count : 0
        });
      }
      return { groups: groups, totalNodes: totalNodes };
    }

    function subtractCalendarDays(dateStr, days) {
      var parts = String(dateStr || '').split('-');
      if (parts.length !== 3) return dateStr;
      var d = new Date(Date.UTC(Number(parts[0]), Number(parts[1]) - 1, Number(parts[2])));
      d.setUTCDate(d.getUTCDate() - days);
      return d.toISOString().slice(0, 10);
    }

    function countTimelineGroupNodes(groups) {
      var sum = 0;
      for (var cgi = 0; cgi < groups.length; cgi++) {
        var g = groups[cgi];
        sum += typeof g.totalCount === 'number' ? g.totalCount : (g.items ? g.items.length : 0);
      }
      return sum;
    }

    function filterTimelineGroupsByWindow(groups, windowDays, showAll) {
      if (!groups.length || showAll) return groups.slice();
      var newest = groups[0].date;
      if (!newest) return groups.slice();
      var cutoff = subtractCalendarDays(newest, Math.max(windowDays - 1, 0));
      var filtered = [];
      for (var fgi = 0; fgi < groups.length; fgi++) {
        if (groups[fgi].date >= cutoff) filtered.push(groups[fgi]);
      }
      return filtered;
    }

    function buildTimelineIntro(visibleGroups, totalDayCount, windowDays, showAll, addedOnly) {
      if (!visibleGroups.length) {
        return '<p class="data-meta">' +
          (addedOnly ? '当前窗口内暂无新增节点。' : '暂无「最近更新」数据。') +
          '</p>';
      }
      var newest = visibleGroups[0].date || '';
      var oldestVisible = visibleGroups[visibleGroups.length - 1].date || newest;
      var introParts = [];
      if (oldestVisible && newest && oldestVisible !== newest) {
        introParts.push(oldestVisible + ' → ' + newest);
      } else if (newest) {
        introParts.push(newest);
      }
      introParts.push(addedOnly ? '仅新增' : '含维护');
      var visibleNodes = countTimelineGroupNodes(visibleGroups);
      var nodeWord = addedOnly ? '新增' : '节点';
      var totalDays = typeof totalDayCount === 'number' ? totalDayCount : 0;
      if (showAll || visibleGroups.length >= totalDays) {
        introParts.push(String(visibleNodes) + ' ' + nodeWord + ' / ' + String(totalDays) + ' 天');
      } else {
        introParts.push(
          '近 ' + String(windowDays) + ' 天 · ' +
          String(visibleNodes) + ' ' + nodeWord + ' / ' + String(visibleGroups.length) + ' 天' +
          '（共 ' + String(totalDays) + ' 天）'
        );
      }
      return '<p class="data-meta home-latest-wiki-intro">' + escapeHtml(introParts.join(' · ')) + '</p>';
    }

    function renderTimelineActions(visibleGroups, allGroups, windowDays, showAll) {
      if (!allGroups.length) return '';
      var isExpanded = showAll || windowDays > TIMELINE_WINDOW_DAYS;
      var canExpandMore = !showAll && visibleGroups.length < allGroups.length;
      var leftButtons = [];
      if (canExpandMore) {
        leftButtons.push('<button type="button" class="btn-secondary updates-timeline-more-days">再展开 30 天</button>');
        leftButtons.push('<button type="button" class="btn-secondary updates-timeline-show-all">展开全部记录</button>');
      }
      if (isExpanded) {
        leftButtons.push('<button type="button" class="btn-secondary updates-timeline-collapse-days">收起至 30 天</button>');
      }
      return (
        '<div class="updates-timeline-actions" role="group" aria-label="更新记录导航">' +
        '<div class="updates-timeline-actions-start">' + leftButtons.join('') + '</div>' +
        '<button type="button" class="btn-secondary updates-timeline-back-top">回到顶部</button>' +
        '</div>'
      );
    }

    function renderTimelineBody(allGroups, windowDays, showAll, addedOnly) {
      if (!allGroups.length) {
        return '<p class="data-meta">暂无「最近更新」数据。</p>';
      }
      // 窗口锚定全部活动日，再按「仅新增」过滤，避免切换筛选时日期范围跳动
      var windowGroups = filterTimelineGroupsByWindow(allGroups, windowDays, showAll);
      var visibleGroups = addedOnly ? filterTimelineGroupsAddedOnly(windowGroups) : windowGroups;
      var totalDayCount = addedOnly
        ? filterTimelineGroupsAddedOnly(allGroups).length
        : allGroups.length;
      var introHtml = buildTimelineIntro(
        visibleGroups, totalDayCount, windowDays, showAll, addedOnly
      );
      var daysHtml = '';
      for (var tgi = 0; tgi < visibleGroups.length; tgi++) {
        var tg = visibleGroups[tgi];
        daysHtml += renderTimelineDay(
          tg.date,
          tg.items,
          tg.totalCount,
          { added: tg.addedCount || 0, maintained: tg.maintainedCount || 0 }
        );
      }
      var actionsHtml = renderTimelineActions(windowGroups, allGroups, windowDays, showAll);
      return introHtml + '<div class="updates-timeline-days">' + daysHtml + '</div>' + actionsHtml;
    }

    var TIMELINE_WINDOW_DAYS = 30;
    var TIMELINE_WINDOW_STEP = 30;
    var timelineFromActivity = buildTimelineGroupsFromActivity(activityDays);
    var allTimelineGroups = [];
    if (timelineFromActivity.groups.length) {
      allTimelineGroups = timelineFromActivity.groups;
    } else if (items.length && items[0].detail_id) {
      var fallbackGroups = [];
      var fallbackIndex = {};
      items.forEach(function (meta) {
        var dateKey = meta && meta.recency ? String(meta.recency) : '';
        if (!(dateKey in fallbackIndex)) {
          fallbackIndex[dateKey] = fallbackGroups.length;
          fallbackGroups.push({ date: dateKey, items: [], totalCount: 0 });
        }
        fallbackGroups[fallbackIndex[dateKey]].items.push(meta);
        fallbackGroups[fallbackIndex[dateKey]].totalCount = fallbackGroups[fallbackIndex[dateKey]].items.length;
      });
      allTimelineGroups = fallbackGroups;
    }

    var currentWindowDays = TIMELINE_WINDOW_DAYS;
    var timelineShowAll = false;
    // 默认只显示新增；点击「显示维护节点」后一并展示维护条目（时间线 + 热力图同步）
    var addedOnlyFilter = true;
    var defaultBodyHtml = renderTimelineBody(
      allTimelineGroups, currentWindowDays, timelineShowAll, addedOnlyFilter
    );
    var heatmapHtml = activityDays.length
      ? buildHomeWikiHeatmapHtml(activityDays, { addedOnly: addedOnlyFilter })
      : '';
    var filterBarHtml =
      '<div class="updates-filter-bar" role="group" aria-label="更新记录筛选">' +
      '<button type="button" class="btn-secondary btn-inline updates-filter-added-only" aria-pressed="false">' +
      '显示维护节点</button>' +
      '<span class="updates-filter-hint">默认仅计新增 · 切换后含维护总量</span>' +
      '</div>';
    mount.innerHTML =
      heatmapHtml + filterBarHtml +
      '<div class="home-latest-wiki-body">' + defaultBodyHtml + '</div>';

    var bodyMount = mount.querySelector('.home-latest-wiki-body');
    var addedOnlyBtn = mount.querySelector('button.updates-filter-added-only');
    var grid = mount.querySelector('.home-wiki-heatmap-grid');
    var scrollWrap = mount.querySelector('.home-wiki-heatmap-scroll');
    if (scrollWrap) scrollWrap.scrollLeft = scrollWrap.scrollWidth; // 默认停在最新日期
    var activeDate = '';
    var clearHeatmapFilter = null;

    var nodesByDate = {};
    for (var ai = 0; ai < activityDays.length; ai++) {
      var dayEntry = activityDays[ai];
      if (!dayEntry || !dayEntry.date) continue;
      nodesByDate[dayEntry.date] = Array.isArray(dayEntry.nodes) ? dayEntry.nodes : [];
    }

    function syncAddedOnlyButton() {
      if (!addedOnlyBtn) return;
      // is-active：当前已展开维护节点（非默认态）
      var showingMaintained = !addedOnlyFilter;
      addedOnlyBtn.classList.toggle('is-active', showingMaintained);
      addedOnlyBtn.setAttribute('aria-pressed', showingMaintained ? 'true' : 'false');
      addedOnlyBtn.textContent = showingMaintained ? '只看新增节点' : '显示维护节点';
    }

    function setActiveCell(dateKey) {
      if (!grid) return;
      var cells = grid.querySelectorAll('button.home-wiki-heatmap-cell');
      for (var ci2 = 0; ci2 < cells.length; ci2++) {
        var isActive = !!dateKey && cells[ci2].getAttribute('data-date') === dateKey;
        cells[ci2].classList.toggle('is-active', isActive);
        cells[ci2].setAttribute('aria-pressed', isActive ? 'true' : 'false');
      }
    }

    function refreshHeatmap() {
      if (!activityDays.length) return;
      var oldRoot = mount.querySelector('.home-wiki-heatmap');
      var newHtml = buildHomeWikiHeatmapHtml(activityDays, { addedOnly: addedOnlyFilter });
      if (!newHtml) {
        if (oldRoot) oldRoot.remove();
        grid = null;
        scrollWrap = null;
        activeDate = '';
        return;
      }
      var tmp = document.createElement('div');
      tmp.innerHTML = newHtml;
      var newRoot = tmp.firstElementChild;
      var prevScroll = scrollWrap ? scrollWrap.scrollLeft : null;
      if (oldRoot) {
        oldRoot.replaceWith(newRoot);
      } else {
        var filterBar = mount.querySelector('.updates-filter-bar');
        if (filterBar) mount.insertBefore(newRoot, filterBar);
        else mount.insertBefore(newRoot, mount.firstChild);
      }
      grid = mount.querySelector('.home-wiki-heatmap-grid');
      scrollWrap = mount.querySelector('.home-wiki-heatmap-scroll');
      if (scrollWrap) {
        scrollWrap.scrollLeft = prevScroll !== null ? prevScroll : scrollWrap.scrollWidth;
      }
      if (activeDate) {
        var stillClickable = grid &&
          grid.querySelector('button.home-wiki-heatmap-cell[data-date="' + activeDate + '"]');
        if (stillClickable) setActiveCell(activeDate);
        else activeDate = '';
      }
    }

    function refreshTimelineBody() {
      if (activeDate) {
        if (typeof applyHeatmapFilter === 'function') applyHeatmapFilter(activeDate);
        return;
      }
      defaultBodyHtml = renderTimelineBody(
        allTimelineGroups, currentWindowDays, timelineShowAll, addedOnlyFilter
      );
      bodyMount.innerHTML = defaultBodyHtml;
    }

    if (addedOnlyBtn) {
      addedOnlyBtn.addEventListener('click', function () {
        addedOnlyFilter = !addedOnlyFilter;
        syncAddedOnlyButton();
        refreshHeatmap();
        refreshTimelineBody();
      });
    }

    bodyMount.addEventListener('click', function (ev) {
      if (ev.target.closest('.home-wiki-heatmap-clear')) {
        if (clearHeatmapFilter) clearHeatmapFilter();
        return;
      }
      var moreDaysBtn = ev.target.closest('button.updates-timeline-more-days');
      if (moreDaysBtn) {
        if (!timelineShowAll) currentWindowDays += TIMELINE_WINDOW_STEP;
        refreshTimelineBody();
        return;
      }
      var showAllBtn = ev.target.closest('button.updates-timeline-show-all');
      if (showAllBtn) {
        timelineShowAll = true;
        refreshTimelineBody();
        return;
      }
      var collapseDaysBtn = ev.target.closest('button.updates-timeline-collapse-days');
      if (collapseDaysBtn) {
        currentWindowDays = TIMELINE_WINDOW_DAYS;
        timelineShowAll = false;
        refreshTimelineBody();
        return;
      }
      var backTopBtn = ev.target.closest('button.updates-timeline-back-top');
      if (backTopBtn) {
        // 回到文档原点；标题锚点受 scroll-padding 影响，会留下非零滚动偏移。
        var reduce = window.matchMedia &&
          window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        window.scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' });
        return;
      }
      var dayMoreStepBtn = ev.target.closest('button.updates-day-more-step');
      if (dayMoreStepBtn) {
        var dayMoreStepSection = dayMoreStepBtn.closest('.updates-day');
        if (!dayMoreStepSection) return;
        var stepShow = Number(dayMoreStepSection.getAttribute('data-show')) || TIMELINE_FOLD_SHOW;
        applyDayShowCount(dayMoreStepSection, stepShow + TIMELINE_FOLD_STEP);
        return;
      }
      var dayShowAllBtn = ev.target.closest('button.updates-day-show-all');
      if (dayShowAllBtn) {
        var dayShowAllSection = dayShowAllBtn.closest('.updates-day');
        if (!dayShowAllSection) return;
        var dayTotal = Number(dayShowAllSection.getAttribute('data-total')) || 0;
        applyDayShowCount(dayShowAllSection, dayTotal);
        return;
      }
      var dayCollapseBtn = ev.target.closest('button.updates-day-collapse');
      if (dayCollapseBtn) {
        var dayCollapseSection = dayCollapseBtn.closest('.updates-day');
        if (!dayCollapseSection) return;
        applyDayShowCount(dayCollapseSection, TIMELINE_FOLD_SHOW);
        if (dayCollapseSection.scrollIntoView) {
          dayCollapseSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      }
    });

    function clearHeatmapFilterImpl() {
      activeDate = '';
      setActiveCell('');
      defaultBodyHtml = renderTimelineBody(
        allTimelineGroups, currentWindowDays, timelineShowAll, addedOnlyFilter
      );
      bodyMount.innerHTML = defaultBodyHtml;
    }
    clearHeatmapFilter = clearHeatmapFilterImpl;

    function applyHeatmapFilter(dateKey) {
      var dayNodes = nodesByDate[dateKey] || [];
      if (!dayNodes.length && !addedOnlyFilter) return;
      var visibleNodes = addedOnlyFilter ? filterMetasAddedOnly(dayNodes) : dayNodes;
      activeDate = dateKey;
      setActiveCell(dateKey);
      var filterIntro = [dateKey, addedOnlyFilter ? '仅新增' : '含维护'];
      if (!visibleNodes.length) {
        bodyMount.innerHTML =
          '<p class="data-meta home-latest-wiki-intro">' + escapeHtml(filterIntro.join(' · ')) +
          ' · 当日无新增' +
          ' <button type="button" class="btn-secondary btn-inline home-wiki-heatmap-clear">清除筛选</button></p>' +
          '<div class="updates-timeline-actions" role="group" aria-label="更新记录导航">' +
          '<div class="updates-timeline-actions-start"></div>' +
          '<button type="button" class="btn-secondary updates-timeline-back-top">回到顶部</button>' +
          '</div>';
        return;
      }
      var total = visibleNodes.length;
      var filterStats = countActionStats(visibleNodes);
      bodyMount.innerHTML =
        '<p class="data-meta home-latest-wiki-intro">' + escapeHtml(filterIntro.join(' · ')) +
        ' <button type="button" class="btn-secondary btn-inline home-wiki-heatmap-clear">清除筛选</button></p>' +
        '<div class="updates-timeline-days">' +
        renderTimelineDay(dateKey, visibleNodes, total, filterStats) +
        '</div>' +
        '<div class="updates-timeline-actions" role="group" aria-label="更新记录导航">' +
        '<div class="updates-timeline-actions-start"></div>' +
        '<button type="button" class="btn-secondary updates-timeline-back-top">回到顶部</button>' +
        '</div>';
    }

    // 事件委托：热力图重建后无需重绑
    mount.addEventListener('click', function (ev) {
      var cell = ev.target.closest('button.home-wiki-heatmap-cell');
      if (!cell || !mount.contains(cell)) return;
      var dateKey = cell.getAttribute('data-date') || '';
      if (!dateKey) return;
      if (dateKey === activeDate) {
        clearHeatmapFilterImpl();
      } else {
        applyHeatmapFilter(dateKey);
      }
    });
  }

  function roadmapHref(id) {
    return 'roadmap.html?id=' + encodeURIComponent(id);
  }

  function buildMarkdownRouteIndex(siteData) {
    const pages = siteData && siteData.pages ? siteData.pages : {};
    const detailPages = pages.detail_pages || {};
    const roadmapPages = pages.roadmap_pages || {};
    if (buildMarkdownRouteIndex._detailRef === detailPages &&
        buildMarkdownRouteIndex._roadmapRef === roadmapPages &&
        buildMarkdownRouteIndex._result) {
      return buildMarkdownRouteIndex._result;
    }
    const routeIndex = {};

    // ⚡ Bolt Optimization: Replace Object.keys().forEach with for...in
    // Expected impact: Eliminates intermediate array allocations of all page IDs and closures, reducing memory overhead and GC pressure when building the markdown route index.
    for (var id in detailPages) {
      if (Object.prototype.hasOwnProperty.call(detailPages, id)) {
        const page = detailPages[id] || {};
        if (page.path) routeIndex[page.path] = detailHref(id);
      }
    }
    for (var id2 in roadmapPages) {
      if (Object.prototype.hasOwnProperty.call(roadmapPages, id2)) {
        const page = roadmapPages[id2] || {};
        if (page.path) routeIndex[page.path] = roadmapHref(id2);
      }
    }

    buildMarkdownRouteIndex._detailRef = detailPages;
    buildMarkdownRouteIndex._roadmapRef = roadmapPages;
    buildMarkdownRouteIndex._result = routeIndex;
    return routeIndex;
  }

  function normalizeInternalMarkdownTarget(target, currentPath) {
    const raw = String(target || '').trim();
    if (!raw || /^(https?:)?\/\//i.test(raw) || /^[a-z][a-z0-9+.-]*:/i.test(raw)) return '';
    if (raw.startsWith('#')) return (currentPath || '') + raw;

    const parts = raw.split('#');
    const pathPart = parts[0] || '';
    const hash = parts[1] ? '#' + parts[1] : '';
    if (!pathPart) return (currentPath || '') + hash;

    const baseSegments = String(currentPath || '').split('/').filter(Boolean);
    if (baseSegments.length) baseSegments.pop();
    const targetSegments = pathPart.startsWith('/')
      ? pathPart.split('/').filter(Boolean)
      : baseSegments.concat(pathPart.split('/').filter(Boolean));
    const resolvedSegments = [];
    targetSegments.forEach(function (segment) {
      if (!segment || segment === '.') return;
      if (segment === '..') {
        if (resolvedSegments.length) resolvedSegments.pop();
        return;
      }
      resolvedSegments.push(segment);
    });

    return resolvedSegments.join('/') + hash;
  }

  function resolveInternalMarkdownHref(target, currentPath, routeIndex) {
    const normalizedTarget = normalizeInternalMarkdownTarget(target, currentPath);
    if (!normalizedTarget) return '';

    const hashIndex = normalizedTarget.indexOf('#');
    const normalizedPath = hashIndex >= 0 ? normalizedTarget.slice(0, hashIndex) : normalizedTarget;
    const hash = hashIndex >= 0 ? normalizedTarget.slice(hashIndex) : '';
    if (!normalizedPath && hash) return hash;

    return routeIndex && routeIndex[normalizedPath] ? routeIndex[normalizedPath] + hash : '';
  }

  /**
   * Turn CommonMark backslash escapes into HTML character references *before*
   * emphasis runs. Post-emphasis unescape is not enough: `**A\***` is eaten as
   * `<strong>A\</strong>*` and still displays as A\*. Escapable set mirrors
   * CommonMark (brackets via \u005b/\u005d for ESLint).
   */
  function unescapeMarkdownEscapes(text) {
    return String(text || '').replace(/\\([\\`*_{}()#+$\-.!|\u005b\u005d])/g, function (_m, ch) {
      return '&#' + ch.charCodeAt(0) + ';';
    });
  }

  /** Link labels are tokenized before emphasis runs; apply inline styles inside <a> text. */
  function renderLinkLabel(label) {
    return unescapeMarkdownEscapes(escapeHtml(String(label || '')))
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\*([^*]+)\*/g, '<em>$1</em>');
  }

  /**
   * `$50k ... $7.5k` / `$30,000–$90,000` are currency, not `$...$` math.
   * Keep `$0.99$`, `$O(n)$`, `$1/(1-\gamma)$` as KaTeX.
   */
  function isCurrencyDollarPair(expr) {
    var s = String(expr || '').trim();
    if (!s) return false;
    if (/[\u3400-\u9fff]/.test(s)) return true;
    if (/\*\*/.test(s)) return true;
    return /^\d[\d,]*(?:\.\d+)?(?:[kKmMbB])?\s*(?:[–\-—/]|…|\.{2,3})\s*$/.test(s);
  }

  function renderInlineMarkdown(text, markdownContext) {
    markdownContext = markdownContext || {};
    const source = String(text || '');

    // 1. Math protection: Extract all math formulas before they get mangled by Markdown parsing
    const mathTokens = [];
    const mathPrefix = '@@MDMATHTOKEN';
    const withMathTokens = source
      .replace(/\$\$([\s\S]+?)\$\$/g, function (match, expr) {
        const token = mathPrefix + mathTokens.length + '@@';
        mathTokens.push({ token: token, html: '$$' + expr + '$$' });
        return token;
      })
      .replace(/\\\[([\s\S]+?)\\\]/g, function (match, expr) {
        const token = mathPrefix + mathTokens.length + '@@';
        mathTokens.push({ token: token, html: '\\[' + expr + '\\]' });
        return token;
      })
      .replace(/\\\(([\s\S]+?)\\\)/g, function (match, expr) {
        const token = mathPrefix + mathTokens.length + '@@';
        mathTokens.push({ token: token, html: '\\(' + expr + '\\)' });
        return token;
      })
      .replace(/(?<!\\)\$((?:\\.|[^\\$])+?)\$/g, function (match, expr) {
        const trimmed = String(expr || '').trim();
        if (!trimmed) return match;
        if (isCurrencyDollarPair(trimmed)) return match;
        const token = mathPrefix + mathTokens.length + '@@';
        // Normalize $...$ to \(...\) so downstream renderMathBlocks can catch it
        mathTokens.push({ token: token, html: '\\(' + trimmed + '\\)' });
        return token;
      });

    // 2. Link protection (existing logic)
    const linkTokens = [];
    const linkPrefix = '@@MDLINKTOKEN';
    const GITHUB_BLOB_BASE = 'https://github.com/ImChong/Robotics_Notebooks/blob/main/';
    const withLinkTokens = withMathTokens.replace(/\[([^\]]+)\]\(([^)]+)\)/g, function (match, label, target) {
      let html = '';
      if (/^https?:\/\//i.test(target)) {
        if (!isSafeUrl(target)) return renderLinkLabel(label);
        html = '<a href="' + escapeHtml(target) + '" target="_blank" rel="noopener noreferrer">' + renderLinkLabel(label) + '</a>';
      } else {
        const internalHref = resolveInternalMarkdownHref(target, markdownContext.currentPath, markdownContext.routeIndex);
        if (internalHref) {
          html = '<a href="' + escapeHtml(internalHref) + '">' + renderLinkLabel(label) + '</a>';
        }
      }
      if (!html) {
        // routeIndex 中无对应页（sources/、references/ 等非 detail 文件）：
        // 解析绝对 repo 路径，生成 GitHub blob 链接；纯锚点或无法解析则降级为纯文本
        const normalizedPath = normalizeInternalMarkdownTarget(target, markdownContext.currentPath);
        if (normalizedPath && !normalizedPath.startsWith('#') && /\.md$/i.test(normalizedPath)) {
          html = '<a href="' + escapeHtml(GITHUB_BLOB_BASE + normalizedPath) + '" target="_blank" rel="noopener noreferrer">' + renderLinkLabel(label) + '</a>';
        } else {
          // 无法解析：渲染 label 纯文本，避免原始 Markdown 语法泄漏到页面
          return renderLinkLabel(label);
        }
      }
      const token = linkPrefix + linkTokens.length + '@@';
      linkTokens.push({ token: token, html: html });
      return token;
    });

    // 2b. Reference-style links: [text][ref] 或 [ref][]
    const linkRefs = (markdownContext && markdownContext.linkRefs) || {};
    const withRefLinks = withLinkTokens.replace(/\[([^\]]+)\]\[([^\]]*)\]/g, function (match, label, ref) {
      const key = (ref.trim() || label).toLowerCase();
      const def = linkRefs[key];
      if (!def || !def.url) return match;
      const url = def.url;
      if (!isSafeUrl(url)) return renderLinkLabel(label);
      const titleAttr = def.title ? ' title="' + escapeHtml(def.title) + '"' : '';
      const isExternal = /^https?:\/\//i.test(url);
      const targetAttr = isExternal ? ' target="_blank" rel="noopener noreferrer"' : '';
      const html = '<a href="' + escapeHtml(url) + '"' + targetAttr + titleAttr + '>' + renderLinkLabel(label) + '</a>';
      const token = linkPrefix + linkTokens.length + '@@';
      linkTokens.push({ token: token, html: html });
      return token;
    });

    // 2c. Angle-bracket autolinks: <https://...>（wiki 推荐继续阅读等常用）
    const withAutolinks = withRefLinks.replace(/<(https?:\/\/[^>\s]+)>/gi, function (match, url) {
      if (!isSafeUrl(url)) return match;
      const html = '<a href="' + escapeHtml(url) + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(url) + '</a>';
      const token = linkPrefix + linkTokens.length + '@@';
      linkTokens.push({ token: token, html: html });
      return token;
    });

    // 3. HTML-escape, then materialize MD backslash escapes, then emphasis.
    //    Order matters: `\*` must not participate in `*` / `**` pairing.
    let rendered = unescapeMarkdownEscapes(escapeHtml(withAutolinks))
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\*([^*]+)\*/g, '<em>$1</em>');

    // 4. Restore Links
    linkTokens.forEach(function (entry) {
      // Use a function replacer: entry.html may contain "$" sequences that
      // String.replace interprets as substitution patterns (e.g. "$$" → "$").
      rendered = rendered.replace(entry.token, function () { return entry.html; });
    });

    // 5. Restore Protected Math (safely escaped)
    mathTokens.forEach(function (entry) {
      // The math content must be escaped because it will be part of innerHTML
      // but it should NOT be processed by other markdown rules (already protected).
      const escapedMath = escapeHtml(entry.html);
      rendered = rendered.replace(entry.token, function () { return escapedMath; });
    });

    return rendered;
  }

  /**
   * 纯文本片段（图谱节点浮窗的标题 / 摘要等）里的 `$...$` 归一为 `\(...\)`，
   * 货币判定与正文 renderInlineMarkdown 保持一致，`$$...$$` 与 `\[...\]` 原样保留。
   */
  function normalizeDollarMath(text) {
    // 与 renderInlineMarkdown 同序：先让 `$$...$$` 整体匹配，避免被内层 `$...$` 拆开
    return String(text || '').replace(/\$\$[\s\S]+?\$\$|\$\s*([^$]+?)\s*\$/g, function (match, expr) {
      if (expr == null) return match;
      var trimmed = String(expr).trim();
      if (!trimmed || isCurrencyDollarPair(trimmed)) return match;
      return '\\(' + normalizeMathExpr(trimmed) + '\\)';
    });
  }

  /** Strip markdown-only escapes (e.g. ^\* setpoints) that break KaTeX inside math. */
  function normalizeMathExpr(expr) {
    return String(expr || '').replace(/\\\*/g, '*');
  }

  function renderMathBlocks(text) {
    return String(text || '')
      .replace(/\\\((.+?)\\\)/g, function (_, expr) {
        return '<span class="math-inline">\\(' + normalizeMathExpr(expr) + '\\)</span>';
      })
      .replace(/\\\[([\s\S]+?)\\\]/g, function (_, expr) {
        return '<div class="math-block">\\[' + normalizeMathExpr(expr.trim()) + '\\]</div>';
      })
      .replace(/\$\$([\s\S]+?)\$\$/g, function (_, expr) {
        return '<div class="math-block">$$' + normalizeMathExpr(expr.trim()) + '$$</div>';
      });
  }

  /** 对原样透传的 HTML 片段（如 <details> 自测参考答案）补 math-inline / math-block 包裹，与正文段落一致。 */
  function applyMathBlocksInHtmlFragment(html) {
    var mermaidTokens = [];
    var mermaidPrefix = '@@MDMERMAIDFRAG';
    var withMermaidTokens = String(html || '').replace(/<div class="mermaid"(?: data-processed="true")?>[\s\S]*?<\/div>/gi, function (match) {
      var token = mermaidPrefix + mermaidTokens.length + '@@';
      mermaidTokens.push(match);
      return token;
    });

    // ⚡ Bolt Optimization: Replace .map().join('') with a standard for loop and string concatenation
    // Expected impact: Eliminates intermediate array allocations and closure overhead during markdown rendering.
    var splitParts = withMermaidTokens.split(/(<[^>]+>)/g);
    var rendered = '';
    for (var i = 0; i < splitParts.length; i++) {
      var part = splitParts[i];
      if (part.startsWith('<') && part.endsWith('>')) {
        rendered += part;
      } else {
        rendered += renderMathBlocks(part);
      }
    }

    // ⚡ Bolt Optimization: Replace .forEach with a standard for loop
    for (var j = 0; j < mermaidTokens.length; j++) {
      rendered = rendered.replace(mermaidPrefix + j + '@@', function () { return mermaidTokens[j]; });
    }
    return rendered;
  }

  /** Split top-level pipes; only complete code or math spans can protect a pipe. */
  function splitMarkdownTableCells(row) {
    const source = String(row || '').trim();
    const cells = [];
    let start = source.startsWith('|') ? 1 : 0;
    let i = start;

    const codeSpan = /(`+)(?!`).*?(?<!`)\1(?!`)/y;
    const doubleDollar = /\$\$(?:\\.|[^\\$]|\$(?!\$))+?\$\$/y;
    const singleDollar = /\$((?:\\.|[^\\$])+?)\$/y;
    const parenMath = /\\\(.*?\\\)/y;
    const bracketMath = /\\\[.*?\\\]/y;

    while (i < source.length) {
      const ch = source[i];
      const next = source[i + 1];
      let span = null;
      if (ch === '`' && source[i - 1] !== '`') {
        span = codeSpan;
      } else if (ch === '$') {
        span = next === '$' ? doubleDollar : source[i - 1] === '$' ? null : singleDollar;
      } else if (ch === '\\') {
        if (next === '(' || next === '[') {
          span = next === '(' ? parenMath : bracketMath;
        } else if ('\\|`$'.includes(next || '\0')) {
          i += 2;
          continue;
        }
      }

      if (span) {
        span.lastIndex = i;
        const match = span.exec(source);
        if (match) {
          // The next dollar may be a price in another cell, not a closing math
          // delimiter. Numeric amounts including ranges/units are ordinary text.
          const expr = match[1];
          const priceAcrossPipe = span === singleDollar && expr.includes('|')
            && /^\s*\d[\d,.]*(?:[kKmMbB])?(?=\s|[–—/|\u3400-\u9fff-])/.test(expr);
          if (span !== singleDollar || (!priceAcrossPipe && (!expr.includes('|') || !isCurrencyDollarPair(expr)))) {
            i = span.lastIndex;
            continue;
          }
        }
      }

      if (ch === '|') {
        cells.push(source.slice(start, i).trim());
        start = i + 1;
      }
      i++;
    }
    if (start < source.length) cells.push(source.slice(start).trim());
    return cells;
  }

  function normalizeCodeLang(lang) {
    const value = String(lang || '').trim().toLowerCase();
    if (!value) return 'text';
    if (['py', 'python3'].includes(value)) return 'python';
    if (['sh', 'shell', 'zsh'].includes(value)) return 'bash';
    if (['yml'].includes(value)) return 'yaml';
    if (['js'].includes(value)) return 'javascript';
    if (['txt', 'plain', 'plaintext'].includes(value)) return 'text';
    return value.replace(/[^\w-]/g, '') || 'text';
  }

  function highlightGenericLine(line) {
    return escapeHtml(line);
  }

  // ⚡ Bolt Optimization: Hoisted regular expressions and sets to avoid recreation on every function call
  // Expected impact: Removes parsing and allocation overhead inside the high-frequency line highlighting loop.
  const PY_KEYWORDS = new Set([
    'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue',
    'def', 'del', 'elif', 'else', 'except', 'finally', 'for', 'from',
    'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal', 'not',
    'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield'
  ]);
  const PY_BUILTINS = new Set(['False', 'None', 'True', 'self', 'super', 'len', 'range', 'dict', 'list', 'set', 'tuple', 'str', 'int', 'float', 'print']);
  const PY_TOKEN_RE = /(#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b[A-Za-z_]\w*\b|\b\d+(?:\.\d+)?\b|[=+\-*/<>!%]+|[()[\]{}.,:])/g;

  function highlightPythonLine(line) {
    let out = '';
    let lastIndex = 0;
    let afterKeyword = '';
    line.replace(PY_TOKEN_RE, function (token, _whole, offset) {
      out += escapeHtml(line.slice(lastIndex, offset));
      if (token.startsWith('#')) {
        out += '<span class="tok-comment">' + escapeHtml(token) + '</span>';
      } else if (/^['"]/.test(token)) {
        out += '<span class="tok-string">' + escapeHtml(token) + '</span>';
      } else if (/^\d/.test(token)) {
        out += '<span class="tok-number">' + escapeHtml(token) + '</span>';
      } else if (/^[=+\-*/<>!%]+$/.test(token)) {
        out += '<span class="tok-operator">' + escapeHtml(token) + '</span>';
      } else if (/^[()[\]{}.,:]$/.test(token)) {
        out += '<span class="tok-punctuation">' + escapeHtml(token) + '</span>';
      } else if (afterKeyword === 'class') {
        out += '<span class="tok-class">' + escapeHtml(token) + '</span>';
        afterKeyword = '';
      } else if (afterKeyword === 'def') {
        out += '<span class="tok-function">' + escapeHtml(token) + '</span>';
        afterKeyword = '';
      } else if (PY_KEYWORDS.has(token)) {
        out += '<span class="tok-keyword">' + escapeHtml(token) + '</span>';
        afterKeyword = token === 'class' || token === 'def' ? token : '';
      } else if (PY_BUILTINS.has(token)) {
        out += '<span class="tok-builtin">' + escapeHtml(token) + '</span>';
      } else {
        out += '<span class="tok-name">' + escapeHtml(token) + '</span>';
      }
      lastIndex = offset + token.length;
      return token;
    });
    out += escapeHtml(line.slice(lastIndex));
    return out;
  }

  const BASH_TOKEN_RE = /(#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:cd|cp|echo|export|git|make|mkdir|mv|pip|python|python3|rm|uv|source|test|then|fi|do|done|for|if|in)\b|\b\d+(?:\.\d+)?\b|[=|&;<>]+)/g;

  function highlightBashLine(line) {
    let out = '';
    let lastIndex = 0;
    line.replace(BASH_TOKEN_RE, function (token, _whole, offset) {
      out += escapeHtml(line.slice(lastIndex, offset));
      if (token.startsWith('#')) out += '<span class="tok-comment">' + escapeHtml(token) + '</span>';
      else if (/^['"]/.test(token)) out += '<span class="tok-string">' + escapeHtml(token) + '</span>';
      else if (/^\d/.test(token)) out += '<span class="tok-number">' + escapeHtml(token) + '</span>';
      else if (/^[=|&;<>]+$/.test(token)) out += '<span class="tok-operator">' + escapeHtml(token) + '</span>';
      else out += '<span class="tok-keyword">' + escapeHtml(token) + '</span>';
      lastIndex = offset + token.length;
      return token;
    });
    out += escapeHtml(line.slice(lastIndex));
    return out;
  }

  const YAML_ATTR_RE = /^(\s*)([A-Za-z0-9_.-]+)(\s*:)/;
  const YAML_VALUE_RE = /(:\s*)([-+]?\d+(?:\.\d+)?|true|false|null)\b/gi;

  function highlightYamlLine(line) {
    const commentIndex = line.indexOf('#');
    const codePart = commentIndex >= 0 ? line.slice(0, commentIndex) : line;
    const commentPart = commentIndex >= 0 ? line.slice(commentIndex) : '';
    const renderedCode = escapeHtml(codePart).replace(YAML_ATTR_RE, function (_, lead, key, sep) {
      return lead + '<span class="tok-attr">' + key + '</span>' + sep;
    }).replace(YAML_VALUE_RE, function (_, sep, value) {
      return sep + '<span class="tok-number">' + value + '</span>';
    });
    return renderedCode + (commentPart ? '<span class="tok-comment">' + escapeHtml(commentPart) + '</span>' : '');
  }

  function highlightCodeLine(line, lang) {
    if (lang === 'python') return highlightPythonLine(line);
    if (lang === 'bash') return highlightBashLine(line);
    if (lang === 'yaml') return highlightYamlLine(line);
    return highlightGenericLine(line);
  }

  /** Escape & and < so innerHTML cannot parse tags; Mermaid htmlLabels need literal <br/> in textContent. */
  function escapeMermaidForInnerHtml(text) {
    return String(text || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;');
  }

  /** 将 HTML 片段内的 ```mermaid 围栏转为可渲染的 .mermaid 节点（路线自测块等）。 */
  function convertMermaidFencesInHtmlFragment(html) {
    return String(html || '').replace(/```mermaid\s*\n([\s\S]*?)```/gi, function (_, code) {
      return '<div class="mermaid" data-processed="true">' + escapeMermaidForInnerHtml(String(code || '').trim()) + '</div>';
    });
  }

  function renderCodeBlock(code, lang) {
    const normalizedLang = normalizeCodeLang(lang);
    if (normalizedLang === 'mermaid') {
      return '<div class="mermaid" data-processed="true">' + escapeMermaidForInnerHtml(String(code || '').trim()) + '</div>';
    }
    const rawCode = String(code || '').endsWith('\n') ? String(code || '').slice(0, -1) : String(code || '');
    const lines = rawCode.split('\n');

    // ⚡ Bolt Optimization: Replace .map().join('') with a standard for loop and string concatenation
    // Expected impact: Eliminates closure creation and array allocation during code block rendering, reducing memory GC pauses on large snippets.
    var rowsHtml = '';
    for (var idx = 0; idx < lines.length; idx++) {
      rowsHtml += '<div class="code-row">'
        + '<span class="code-ln">' + (idx + 1) + '</span>'
        + '<span class="code-cell">' + highlightCodeLine(lines[idx], normalizedLang) + '</span>'
        + '</div>';
    }

    return '<div class="detail-code-block highlight language-' + escapeHtml(normalizedLang) + '">'
      + rowsHtml
      + '</div>';
  }

  var MERMAID_FONT_SIZE_PX = 14;
  var MERMAID_FONT_SIZE_MOBILE_PX = 12;
  var MERMAID_LIGHTBOX_FONT_SCALE = 1.75;
  var MERMAID_MIN_SCALE = 0.85;
  var MERMAID_FLOW_HEADER = /^(\s*(?:%%[^\n]*\n\s*)*(?:flowchart|graph)[ \t]+)(LR|TB|TD)\b/i;

  function getMermaidFontSizePx() {
    if (typeof window !== 'undefined' && window.matchMedia
      && window.matchMedia('(max-width: 640px)').matches) {
      return MERMAID_FONT_SIZE_MOBILE_PX;
    }
    return MERMAID_FONT_SIZE_PX;
  }

  function getMermaidThemeVariables(isDark, fontSizePx) {
    var size = Math.max(11, Math.round(fontSizePx || getMermaidFontSizePx()));
    var fontSize = String(size) + 'px';
    var isClassic = document.documentElement.getAttribute('data-ui') === 'classic';
    if (!isClassic) {
      var techLightThemeVars = {
        primaryColor: '#ffffff',
        primaryTextColor: '#111214',
        primaryBorderColor: '#1947c2',
        lineColor: '#595b61',
        secondaryColor: '#eceae4',
        tertiaryColor: '#f5f4f0',
        mainBkg: '#ffffff',
        nodeBorder: '#1947c2',
        clusterBkg: '#eceae4',
        clusterBorder: 'rgba(17, 18, 20, 0.24)',
        edgeLabelBackground: '#f5f4f0',
        titleColor: '#111214',
        fontSize: fontSize
      };
      var techDarkThemeVars = {
        primaryColor: '#111317',
        primaryTextColor: '#efeff1',
        primaryBorderColor: '#5ca4ff',
        lineColor: '#8f949e',
        secondaryColor: '#0f1115',
        tertiaryColor: '#0a0b0d',
        mainBkg: '#111317',
        nodeBorder: '#5ca4ff',
        clusterBkg: '#0f1115',
        clusterBorder: 'rgba(239, 239, 241, 0.24)',
        edgeLabelBackground: '#0a0b0d',
        titleColor: '#efeff1',
        fontSize: fontSize
      };
      return isDark ? techDarkThemeVars : techLightThemeVars;
    }
    var lightThemeVars = {
      primaryColor: '#eaf1fb',
      primaryTextColor: '#37352f',
      primaryBorderColor: '#7ea9e8',
      lineColor: '#787774',
      secondaryColor: '#f4f8fd',
      tertiaryColor: '#ffffff',
      mainBkg: '#eaf1fb',
      nodeBorder: '#7ea9e8',
      clusterBkg: '#f4f8fd',
      clusterBorder: '#7ea9e8',
      edgeLabelBackground: '#ffffff',
      titleColor: '#37352f',
      fontSize: fontSize
    };
    var darkThemeVars = {
      primaryColor: '#191919',
      primaryTextColor: '#e8e8e4',
      primaryBorderColor: '#e8e8e4',
      lineColor: '#9b9a97',
      secondaryColor: '#222222',
      tertiaryColor: '#191919',
      mainBkg: '#191919',
      nodeBorder: '#e8e8e4',
      clusterBkg: '#222222',
      clusterBorder: '#e8e8e4',
      edgeLabelBackground: '#191919',
      titleColor: '#e8e8e4',
      fontSize: fontSize
    };
    return isDark ? darkThemeVars : lightThemeVars;
  }

  /**
   * Mermaid flowchart htmlLabels 认 HTML（b/em/br），不认 Markdown **bold**。
   * 纵深「路线一览」等曾混用 **Stage N** 与 <br/>，会把 ** 原样画进节点；渲染前统一换成 <b>。
   */
  function normalizeMermaidMarkdownEmphasis(source) {
    if (!source) return source;
    return String(source).replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>');
  }

  /** Match within one label line; Mermaid's KaTeX parser uses paired double dollars. */
  function normalizeMermaidSource(source) {
    var delimiters = /^[ \t]*%%.*$|\$\$([^\r\n]*?)\$\$|\\\(([^"\r\n]+?)\\\)|\\\[([^"\r\n]+?)\\\]|\\[\\$]|\$((?:\\.|[^\\$"\r\n])+?)\$(?![$\w{])/gm;
    return normalizeMermaidMarkdownEmphasis(source).replace(delimiters, function (match, native, inline, display, dollars) {
      if (dollars && isCurrencyDollarPair(dollars)) return match;
      var latex = (native || inline || display || dollars || '').trim();
      // Mermaid sanitizes labels as HTML before parsing TeX.
      latex = latex.replace(/\\[\\>]|[<>]|&(?:lt|gt);/g, function (symbol) {
        if (symbol === '\\>') return '\\:';
        if (symbol === '<' || symbol === '&lt;') return '\\lt ';
        if (symbol === '>' || symbol === '&gt;') return '\\gt ';
        return symbol;
      });
      return latex ? '$$' + latex + '$$' : match;
    });
  }

  function initializeMermaidRenderer(fontSizePx) {
    var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    var colors = getMermaidThemeVariables(isDark, fontSizePx);
    var inlineSize = getMermaidFontSizePx();
    var inlineWrap = inlineSize === MERMAID_FONT_SIZE_MOBILE_PX ? 180 : 220;
    // Mermaid 13 measures labels with Canvas. A shorthand like "400 25px inherit"
    // is invalid, so Canvas silently keeps its previous font (often 10px).
    colors.fontFamily = window.getComputedStyle(document.body).fontFamily || 'sans-serif';
    window.mermaid.initialize({
      startOnLoad: false,
      theme: 'base',
      fontFamily: colors.fontFamily,
      themeVariables: Object.assign(colors, {
        sequenceNumberColor: colors.primaryColor,
        activationBorderColor: colors.lineColor
      }),
      securityLevel: 'strict',
      // Native MathML avoids positioning KaTeX HTML inside WebKit's SVG foreignObject.
      legacyMathML: true,
      sequence: { diagramMarginX: 12 },
      flowchart: {
        useMaxWidth: false,
        htmlLabels: true,
        minNodeWidth: 48,
        diagramPadding: 12,
        padding: 22,
        nodeSpacing: 42,
        rankSpacing: 48,
        // Keep the same number of characters per line in the enlarged diagram.
        wrappingWidth: Math.round(inlineWrap * fontSizePx / inlineSize)
      }
    });
  }

  // Keep the geometry Mermaid used to route the edges. CSS lets labels paint
  // past fractional foreignObject bounds without expanding every node.
  function fixMermaidSvgLabels(svg) {
    if (!svg) return;
    // Some WebKit math fonts give KaTeX's overbar glyphs zero width. Use a
    // macron where the formula fits but the original accent is missing.
    Array.from(svg.querySelectorAll('.katex > math mover[accent="true"] > mo:last-child')).forEach(function (accent) {
      if (accent.textContent !== '\u02c9' && accent.textContent !== '\u203e') return;
      if (accent.getBoundingClientRect().width || !accent.parentElement.getBoundingClientRect().width) return;
      accent.textContent = '\u00af';
    });
  }

  // Mermaid's CDN bundle can auto-run before the script load promise resolves.
  // Keep every raw host (including deferred and collapsed diagrams) out of
  // that scan; only the controlled renderer removes the guard.
  function prepareMermaidNode(node) {
    var source = node.getAttribute('data-mermaid-source');
    if (source !== null) return true;
    // Never turn labels from an already-rendered SVG into Mermaid input.
    if (node.querySelector('svg')) return false;
    node.setAttribute('data-mermaid-source', node.textContent || '');
    node.setAttribute('data-processed', 'true');
    return true;
  }

  function getMermaidNodes(container) {
    return Array.from(container.querySelectorAll('div.mermaid'));
  }

  function getMermaidDiagramSvg(node) {
    var svg = node.querySelector('svg');
    if (!svg || svg.getAttribute('aria-roledescription') === 'error' ||
        svg.classList.contains('mermaid-error')) return null;
    return svg;
  }

  // 图谱节点浮窗（graph-tooltip.js / mini-graph.js / graph.html）复用正文同一套公式渲染：
  // 按内容懒加载 KaTeX，无公式的浮窗不会请求组件。
  window.RNMath = {
    normalizeDollarMath: normalizeDollarMath,
    render: renderDetailMath
  };

  window.RNMermaid = {
    render: function (container) {
      if (!container) return Promise.resolve();
      var nodes = getMermaidNodes(container).filter(prepareMermaidNode);
      if (!nodes.length) return Promise.resolve();
      return renderMermaidNodes(container, nodes);
    }
  };

  // ── 公式与图表组件按内容加载（编号 9）──
  // 详情页与路线页原先在 HTML 里静态引入 KaTeX（CSS + katex.min.js + auto-render）与
  // Mermaid，无公式、无图表的页面同样要下载。改为渲染正文时按内容注入，
  // integrity / crossorigin 与原静态标签保持一致。
  var KATEX_CDN_BASE = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/';
  // Keep this exact version in sync with package.json and the Mermaid CI parser.
  var MERMAID_CDN_URL = 'https://cdn.jsdelivr.net/npm/mermaid@13.0.0/dist/mermaid.min.js';
  var MERMAID_CDN_INTEGRITY = 'sha384-TxQHtmX41zT7+Usuq2Lc2q3Scx8O5jnvSSzQp9Gc4i6ikEsihcZ8gi3eLehP3b5F';
  var _externalAssetPromises = {};

  /** 同一 URL 只注入一次；失败清除记录，后续渲染可重试。 */
  function loadExternalAsset(spec) {
    if (_externalAssetPromises[spec.url]) return _externalAssetPromises[spec.url];
    var promise = new Promise(function (resolve, reject) {
      var el;
      if (spec.style) {
        el = document.createElement('link');
        el.rel = 'stylesheet';
        el.href = spec.url;
      } else {
        el = document.createElement('script');
        el.src = spec.url;
      }
      if (spec.integrity) {
        el.integrity = spec.integrity;
        el.crossOrigin = 'anonymous';
      }
      if (spec.referrerPolicy || /^https?:\/\//i.test(spec.url)) {
        el.referrerPolicy = spec.referrerPolicy || 'no-referrer';
      }
      el.onload = function () { resolve(spec.url); };
      el.onerror = function () {
        delete _externalAssetPromises[spec.url];
        if (el.parentNode) el.parentNode.removeChild(el);
        reject(new Error('资源加载失败：' + spec.url));
      };
      document.head.appendChild(el);
    });
    _externalAssetPromises[spec.url] = promise;
    return promise;
  }

  function ensureKatexStylesLoaded() {
    return loadExternalAsset({
      url: KATEX_CDN_BASE + 'katex.min.css',
      style: true,
      integrity: 'sha384-nB0miv6/jRmo5UMMR1wu3Gz6NLsoTkbqJghGIsx//Rlm+ZU03BU6SQNC66uf4l5+'
    });
  }

  function ensureKatexLoaded() {
    if (typeof window.renderMathInElement === 'function') return Promise.resolve();
    return Promise.all([
      ensureKatexStylesLoaded(),
      // auto-render 依赖 katex 全局，必须排在 katex.min.js 之后
      loadExternalAsset({
        url: KATEX_CDN_BASE + 'katex.min.js',
        integrity: 'sha384-7zkQWkzuo3B5mTepMUcHkMB5jZaolc2xDwL6VFqjFALcbeS9Ggm/Yr2r3Dy4lfFg'
      }).then(function () {
        return loadExternalAsset({
          url: KATEX_CDN_BASE + 'contrib/auto-render.min.js',
          integrity: 'sha384-43gviWU0YVjaDtb/GhzOouOXtZMP/7XUzwPTstBeZFe/+rCMvRwr4yROQP43s0Xk'
        });
      })
    ]);
  }

  function ensureMermaidLoaded() {
    if (typeof window.mermaid !== 'undefined') return Promise.resolve();
    return loadExternalAsset({ url: MERMAID_CDN_URL, integrity: MERMAID_CDN_INTEGRITY });
  }

  // Try a top-down layout only for long horizontal flows that would otherwise
  // become unreadable. Measure it in the same CSS context and keep the first
  // SVG if the alternative fails or spreads branches out even further.
  async function tryVerticalMermaidFlow(node, source, original) {
    var probe = document.createElement('div');
    probe.style.cssText = 'position:fixed;left:-10000px;top:0;visibility:hidden;width:max-content;';
    probe.textContent = source.replace(MERMAID_FLOW_HEADER, '$1TB');
    node.appendChild(probe);
    try {
      await window.mermaid.run({ nodes: [probe] });
      var vertical = probe.querySelector('svg.mermaid-flowchart, svg.flowchart');
      var box = vertical && vertical.viewBox.baseVal;
      if (box && box.height > 0 && box.width > 0 && box.width < original.viewBox.baseVal.width) {
        vertical.setAttribute('data-mermaid-vertical', '');
        original.replaceWith(vertical);
        return vertical;
      }
    } catch (_err) {
      // The original diagram is still usable.
    } finally {
      probe.remove();
    }
    return original;
  }

  async function fitMermaidDiagram(node, source) {
    var svg = getMermaidDiagramSvg(node);
    if (!svg || !svg.viewBox.baseVal.width) return;
    var box = svg.viewBox.baseVal;
    var available = node.clientWidth;
    var flow = source.match(MERMAID_FLOW_HEADER);
    var horizontal = flow && flow[2].toUpperCase() === 'LR';
    if (horizontal && available && box.width * MERMAID_MIN_SCALE > available && box.width > 2 * box.height) {
      svg = await tryVerticalMermaidFlow(node, source, svg);
    }
    // Sequence labels default to 16px, so 75% still gives 12px text.
    var scale = svg.getAttribute('aria-roledescription') === 'sequence' ? 0.75 : MERMAID_MIN_SCALE;
    svg.style.minWidth = Math.floor(svg.viewBox.baseVal.width * scale) + 'px';
    var scrollable = node.scrollWidth > available;
    node.classList.toggle('mermaid-scrollable', scrollable);
    // Start wide top-down flows on the nodes, not in an empty margin reserved
    // for a feedback edge. Horizontal flows and sequences start on the left.
    if (scrollable && flow && (!horizontal || svg.hasAttribute('data-mermaid-vertical'))) {
      var group = svg.querySelector('g.nodes');
      if (group) {
        var bounds = group.getBoundingClientRect();
        node.scrollLeft = bounds.left - svg.getBoundingClientRect().left + (bounds.width - available) / 2;
      }
    }
    fixMermaidSvgLabels(svg);
  }

  // Mermaid's configuration is global. Apply it when the render starts so
  // lazy diagrams and enlarged previews cannot change one another's settings.
  var mermaidRenderQueue = Promise.resolve();
  function runThemedMermaid(nodes, fontSizePx) {
    nodes = nodes.filter(prepareMermaidNode);
    if (!nodes.length) return Promise.resolve();
    var sources = nodes.map(function (node) {
      return normalizeMermaidSource(node.getAttribute('data-mermaid-source'));
    });
    async function run() {
      if (document.fonts) await document.fonts.ready;
      var root = document.documentElement;
      var theme = root.getAttribute('data-theme');
      var ui = root.getAttribute('data-ui');
      initializeMermaidRenderer(fontSizePx);
      nodes.forEach(function (node, index) {
        node.textContent = sources[index];
        node.removeAttribute('data-processed');
      });
      await window.mermaid.run({ nodes: nodes }).catch(function () {});
      for (var i = 0; i < nodes.length; i++) {
        await fitMermaidDiagram(nodes[i], sources[i]);
      }
      if (theme !== root.getAttribute('data-theme') || ui !== root.getAttribute('data-ui')) return run();
    }
    var needsKatexStyles = typeof window.MathMLElement === 'undefined' && sources.some(function (source) {
      return /\$\$.+?\$\$/.test(source);
    });
    var stylesReady = needsKatexStyles ? ensureKatexStylesLoaded().catch(function () {}) : Promise.resolve();
    var render = mermaidRenderQueue.then(function () { return stylesReady; }).then(run);
    mermaidRenderQueue = render.catch(function () {});
    return render;
  }

  /** 正文是否出现 KaTeX 配置的定界符；没有就不加载公式组件。 */
  function containerHasMath(container) {
    if (!container) return false;
    var text = container.textContent || '';
    return text.indexOf('$$') >= 0 || text.indexOf('\\[') >= 0 || text.indexOf('\\(') >= 0;
  }

  // ── Mermaid 按视口分批渲染 ──
  // 运动控制路线一页 33 张图，打开时一次全画会把主线程卡住数秒（弱机 20 秒以上）。
  // 改为：视口附近的立即画；其余（含默认收起章节里的）滚近或展开时再画，每批最多几张。
  // 不支持 IntersectionObserver 的环境退回原来的全量渲染。
  var MERMAID_LAZY_MARGIN_PX = 800;
  var MERMAID_LAZY_BATCH_SIZE = 3;
  var _mermaidLazyObserver = null;
  var _mermaidLazyContainerOf = typeof WeakMap === 'function' ? new WeakMap() : null;
  // 正在渲染中的节点：章节展开的 toggle 补渲染与滚近触发可能同时到达，同一节点不并发跑两次 mermaid.run
  var _mermaidRendering = typeof WeakSet === 'function' ? new WeakSet() : null;

  function mermaidNodeRendering(node) {
    return !!(_mermaidRendering && _mermaidRendering.has(node));
  }

  function mermaidLazySupported() {
    return typeof IntersectionObserver === 'function' && !!_mermaidLazyContainerOf;
  }

  /** 节点是否在视口上下 MERMAID_LAZY_MARGIN_PX 内；无盒子（display:none）视为不在。 */
  function mermaidNodeNearViewport(node) {
    if (!node || typeof node.getBoundingClientRect !== 'function') return true;
    var rect = node.getBoundingClientRect();
    if (!rect.width && !rect.height) return false;
    var viewportHeight = (typeof window !== 'undefined' && window.innerHeight) || 800;
    return rect.bottom >= -MERMAID_LAZY_MARGIN_PX && rect.top <= viewportHeight + MERMAID_LAZY_MARGIN_PX;
  }

  function mermaidLazyObserver() {
    if (_mermaidLazyObserver) return _mermaidLazyObserver;
    _mermaidLazyObserver = new IntersectionObserver(function (entries) {
      var byContainer = [];
      for (var i = 0; i < entries.length; i++) {
        var entry = entries[i];
        if (!entry.isIntersecting) continue;
        _mermaidLazyObserver.unobserve(entry.target);
        var container = _mermaidLazyContainerOf.get(entry.target);
        if (!container || mermaidNodeRendering(entry.target)) continue;
        var group = null;
        for (var gi = 0; gi < byContainer.length; gi++) {
          if (byContainer[gi].container === container) { group = byContainer[gi]; break; }
        }
        if (!group) {
          group = { container: container, nodes: [] };
          byContainer.push(group);
        }
        group.nodes.push(entry.target);
      }
      for (var ci = 0; ci < byContainer.length; ci++) {
        renderMermaidNodesInBatches(byContainer[ci].container, byContainer[ci].nodes);
      }
    }, { rootMargin: MERMAID_LAZY_MARGIN_PX + 'px 0px' });
    return _mermaidLazyObserver;
  }

  /** 一次滚近多张图时分批画，批与批之间让出主线程。 */
  function renderMermaidNodesInBatches(container, nodes) {
    var queue = nodes.slice();
    function next() {
      if (!queue.length) return Promise.resolve();
      var batch = queue.splice(0, MERMAID_LAZY_BATCH_SIZE);
      return renderMermaidNodes(container, batch).then(function () {
        if (!queue.length) return undefined;
        return (typeof yieldToMain === 'function'
          ? yieldToMain()
          : new Promise(function (resolve) { window.setTimeout(resolve, 0); })
        ).then(next);
      });
    }
    return next();
  }

  function renderDetailMermaid(container) {
    if (!container) return Promise.resolve();
    var nodes = getMermaidNodes(container).filter(prepareMermaidNode);
    if (!nodes.length) return Promise.resolve();
    if (!mermaidLazySupported()) return renderMermaidNodesInBatches(container, nodes);
    var observer = mermaidLazyObserver();
    var immediate = [];
    for (var i = 0; i < nodes.length; i++) {
      var node = nodes[i];
      if (mermaidNodeRendering(node)) continue;
      // 同一节点只归最近一次调用的容器管；重复 observe 同一目标是空操作
      _mermaidLazyContainerOf.set(node, container);
      if (mermaidNodeNearViewport(node)) {
        observer.unobserve(node);
        immediate.push(node);
      } else {
        observer.observe(node);
      }
    }
    if (!immediate.length) return Promise.resolve();
    return renderMermaidNodesInBatches(container, immediate);
  }

  /** 实际渲染：加载组件、恢复源码、按容器宽度排版，再绑定放大预览。 */
  function renderMermaidNodes(container, nodes) {
    nodes = nodes.filter(function (node) {
      return !mermaidNodeRendering(node) && prepareMermaidNode(node);
    });
    if (!nodes.length) return Promise.resolve();
    for (var ui = 0; ui < nodes.length; ui++) {
      if (_mermaidLazyObserver) _mermaidLazyObserver.unobserve(nodes[ui]);
      if (_mermaidRendering) _mermaidRendering.add(nodes[ui]);
    }
    function markDone() {
      if (!_mermaidRendering) return;
      for (var di = 0; di < nodes.length; di++) _mermaidRendering.delete(nodes[di]);
    }
    return ensureMermaidLoaded().then(function () {
      if (typeof window.mermaid === 'undefined') { markDone(); return; }
      return runThemedMermaid(nodes, getMermaidFontSizePx()).then(function () {
        markDone();
        enhanceMermaidZoomTargets(container);
        bindMermaidZoom(container);
      });
    }).catch(function (error) {
      markDone();
      console.warn('Mermaid 组件加载失败：', error);
    });
  }

  var mermaidLightboxEl = null;
  var mermaidLightboxHost = null;
  var mermaidLightboxRequest = null;
  var mermaidLightboxZoom = 1;
  var mermaidLightboxPanX = 0;
  var mermaidLightboxPanY = 0;
  var mermaidLightboxPanState = null;
  var mermaidLightboxPinchState = null;
  var mermaidLightboxPointers = null;
  var MERMAID_LIGHTBOX_ZOOM_MIN = 0.35;
  var MERMAID_LIGHTBOX_ZOOM_MAX = 5;
  var MERMAID_LIGHTBOX_ZOOM_FACTOR = 1.12;
  var mermaidLightboxMinZoom = MERMAID_LIGHTBOX_ZOOM_MIN;

  function clampMermaidLightboxZoom(scale) {
    return Math.min(MERMAID_LIGHTBOX_ZOOM_MAX, Math.max(mermaidLightboxMinZoom, scale));
  }

  function applyMermaidLightboxTransform(stage) {
    if (!stage) return;
    stage.style.transformOrigin = '0 0';
    stage.style.transform = 'translate(' + mermaidLightboxPanX + 'px, ' + mermaidLightboxPanY + 'px) scale(' + mermaidLightboxZoom + ')';
  }

  function resetMermaidLightboxView(stage) {
    mermaidLightboxZoom = 1;
    mermaidLightboxPanX = 0;
    mermaidLightboxPanY = 0;
    mermaidLightboxPanState = null;
    mermaidLightboxPinchState = null;
    mermaidLightboxPointers = null;
    applyMermaidLightboxTransform(stage);
  }

  function clearMermaidLightboxPan(body) {
    mermaidLightboxPanState = null;
    if (body) body.classList.remove('mermaid-lightbox-dragging');
  }

  function clearMermaidLightboxPinch() {
    mermaidLightboxPinchState = null;
  }

  function mermaidLightboxPointerEntries() {
    if (!mermaidLightboxPointers) return [];
    return Object.keys(mermaidLightboxPointers).map(function (id) {
      return mermaidLightboxPointers[id];
    });
  }

  function applyMermaidLightboxPinchZoom(stage, body) {
    if (!mermaidLightboxPinchState || !stage || !body) return;
    var pts = mermaidLightboxPointerEntries();
    if (pts.length < 2) return;
    var p1 = pts[0];
    var p2 = pts[1];
    var dist = Math.hypot(p2.clientX - p1.clientX, p2.clientY - p1.clientY);
    if (dist < 1) return;
    var pinch = mermaidLightboxPinchState;
    var newZoom = clampMermaidLightboxZoom(pinch.startZoom * (dist / pinch.startDistance));
    var rect = body.getBoundingClientRect();
    var cx = (p1.clientX + p2.clientX) / 2;
    var cy = (p1.clientY + p2.clientY) / 2;
    var anchorX = cx - rect.left + body.scrollLeft;
    var anchorY = cy - rect.top + body.scrollTop;
    mermaidLightboxZoom = newZoom;
    mermaidLightboxPanX = anchorX - pinch.localX * newZoom;
    mermaidLightboxPanY = anchorY - pinch.localY * newZoom;
    applyMermaidLightboxTransform(stage);
  }

  function beginMermaidLightboxPinch(stage, body) {
    var pts = mermaidLightboxPointerEntries();
    if (pts.length < 2 || !stage || !body) return;
    var p1 = pts[0];
    var p2 = pts[1];
    var dist = Math.hypot(p2.clientX - p1.clientX, p2.clientY - p1.clientY);
    if (dist < 1) return;
    var rect = body.getBoundingClientRect();
    var cx = (p1.clientX + p2.clientX) / 2;
    var cy = (p1.clientY + p2.clientY) / 2;
    var anchorX = cx - rect.left + body.scrollLeft;
    var anchorY = cy - rect.top + body.scrollTop;
    mermaidLightboxPinchState = {
      startDistance: dist,
      startZoom: mermaidLightboxZoom,
      localX: (anchorX - mermaidLightboxPanX) / mermaidLightboxZoom,
      localY: (anchorY - mermaidLightboxPanY) / mermaidLightboxZoom
    };
  }

  function fitMermaidLightboxToView(stage, body) {
    if (!stage || !body) return;
    var svg = stage.querySelector('svg');
    if (!svg) return;
    // Screen bounds include the dialog's opening transition and any prior zoom.
    var layout = getMermaidSvgLayoutSize(svg);
    var svgW = layout.w;
    var svgH = layout.h;
    if (!(svgW > 0 && svgH > 0)) return;
    var bodyW = body.clientWidth;
    var bodyH = body.clientHeight;
    var pad = 12;
    if (bodyW <= pad * 2 || bodyH <= pad * 2) return;
    var scale = Math.min(1, (bodyW - pad * 2) / svgW, (bodyH - pad * 2) / svgH);
    // A wide diagram may start below 35%. Don't jump on the first pinch or wheel.
    mermaidLightboxMinZoom = Math.min(MERMAID_LIGHTBOX_ZOOM_MIN, scale);
    mermaidLightboxZoom = scale;
    mermaidLightboxPanX = Math.max(pad, (bodyW - svgW * scale) / 2);
    mermaidLightboxPanY = Math.max(pad, (bodyH - svgH * scale) / 2);
    mermaidLightboxPanState = null;
    applyMermaidLightboxTransform(stage);
  }

  function zoomMermaidLightboxAt(stage, body, factor, clientX, clientY) {
    if (!stage || !body) return;
    var oldZoom = mermaidLightboxZoom;
    var newZoom = clampMermaidLightboxZoom(oldZoom * factor);
    if (clientX == null || clientY == null) {
      mermaidLightboxZoom = newZoom;
      applyMermaidLightboxTransform(stage);
      return;
    }
    var rect = body.getBoundingClientRect();
    var x = clientX - rect.left + body.scrollLeft;
    var y = clientY - rect.top + body.scrollTop;
    var localX = (x - mermaidLightboxPanX) / oldZoom;
    var localY = (y - mermaidLightboxPanY) / oldZoom;
    mermaidLightboxZoom = newZoom;
    mermaidLightboxPanX = x - localX * newZoom;
    mermaidLightboxPanY = y - localY * newZoom;
    applyMermaidLightboxTransform(stage);
  }

  function bindMermaidLightboxWheel(body) {
    if (!body || body.getAttribute('data-mermaid-wheel-bound') === '1') return;
    body.setAttribute('data-mermaid-wheel-bound', '1');
    body.addEventListener('wheel', function (ev) {
      if (!mermaidLightboxEl || !mermaidLightboxEl.open) return;
      var stage = body.querySelector('.mermaid-lightbox-stage');
      if (!stage) return;
      ev.preventDefault();
      var factor = ev.deltaY < 0 ? MERMAID_LIGHTBOX_ZOOM_FACTOR : 1 / MERMAID_LIGHTBOX_ZOOM_FACTOR;
      zoomMermaidLightboxAt(stage, body, factor, ev.clientX, ev.clientY);
    }, { passive: false });
  }

  function bindMermaidLightboxGestures(body) {
    if (!body || body.getAttribute('data-mermaid-gestures-bound') === '1') return;
    body.setAttribute('data-mermaid-gestures-bound', '1');
    body.addEventListener('pointerdown', function (ev) {
      if (ev.button !== 0) return;
      if (ev.target.closest('.mermaid-lightbox-close')) return;
      if (!mermaidLightboxEl || !mermaidLightboxEl.open) return;
      var stage = body.querySelector('.mermaid-lightbox-stage');
      if (!stage) return;
      if (!mermaidLightboxPointers) mermaidLightboxPointers = {};
      mermaidLightboxPointers[ev.pointerId] = { clientX: ev.clientX, clientY: ev.clientY };
      var pointerCount = Object.keys(mermaidLightboxPointers).length;
      if (pointerCount >= 2) {
        if (mermaidLightboxPanState) {
          try {
            body.releasePointerCapture(mermaidLightboxPanState.pointerId);
          } catch (unusedReleaseErr) {
            void unusedReleaseErr;
          }
          clearMermaidLightboxPan(body);
        }
        beginMermaidLightboxPinch(stage, body);
        ev.preventDefault();
        return;
      }
      mermaidLightboxPanState = {
        pointerId: ev.pointerId,
        startX: ev.clientX,
        startY: ev.clientY,
        panX: mermaidLightboxPanX,
        panY: mermaidLightboxPanY
      };
      body.setPointerCapture(ev.pointerId);
      body.classList.add('mermaid-lightbox-dragging');
    });
    body.addEventListener('pointermove', function (ev) {
      if (!mermaidLightboxPointers || !mermaidLightboxPointers[ev.pointerId]) return;
      mermaidLightboxPointers[ev.pointerId].clientX = ev.clientX;
      mermaidLightboxPointers[ev.pointerId].clientY = ev.clientY;
      var stage = body.querySelector('.mermaid-lightbox-stage');
      if (!stage) return;
      if (mermaidLightboxPinchState && Object.keys(mermaidLightboxPointers).length >= 2) {
        applyMermaidLightboxPinchZoom(stage, body);
        ev.preventDefault();
        return;
      }
      if (!mermaidLightboxPanState || ev.pointerId !== mermaidLightboxPanState.pointerId) return;
      mermaidLightboxPanX = mermaidLightboxPanState.panX + (ev.clientX - mermaidLightboxPanState.startX);
      mermaidLightboxPanY = mermaidLightboxPanState.panY + (ev.clientY - mermaidLightboxPanState.startY);
      applyMermaidLightboxTransform(stage);
    });
    function endMermaidLightboxPointer(ev) {
      if (!mermaidLightboxPointers || !mermaidLightboxPointers[ev.pointerId]) return;
      delete mermaidLightboxPointers[ev.pointerId];
      if (Object.keys(mermaidLightboxPointers).length === 0) mermaidLightboxPointers = null;
      if (Object.keys(mermaidLightboxPointers || {}).length < 2) clearMermaidLightboxPinch();
      if (mermaidLightboxPanState && ev.pointerId === mermaidLightboxPanState.pointerId) {
        clearMermaidLightboxPan(body);
        try {
          body.releasePointerCapture(ev.pointerId);
        } catch (unusedErr) {
          void unusedErr;
        }
      }
    }
    body.addEventListener('pointerup', endMermaidLightboxPointer);
    body.addEventListener('pointercancel', endMermaidLightboxPointer);
  }

  function cleanupMermaidLightbox() {
    if (!mermaidLightboxEl) return;
    mermaidLightboxHost = null;
    mermaidLightboxRequest = null;
    mermaidLightboxEl.classList.remove('mermaid-lightbox-loading');
    var body = mermaidLightboxEl.querySelector('.mermaid-lightbox-body');
    if (body) {
      body.replaceChildren();
      body.classList.remove('mermaid-lightbox-dragging');
    }
    mermaidLightboxPanState = null;
    mermaidLightboxPinchState = null;
    mermaidLightboxPointers = null;
    hideClosedDialog(mermaidLightboxEl);
  }

  function hideClosedDialog(dialogEl) {
    if (!dialogEl || dialogEl.hidden || dialogEl.open || dialogEl.hasAttribute('open')) return;
    if (typeof window.getComputedStyle === 'function') {
      void window.getComputedStyle(dialogEl).opacity;
    }
    var anims = typeof dialogEl.getAnimations === 'function' ? dialogEl.getAnimations() : [];
    if (!anims.length || typeof Promise === 'undefined' || typeof Promise.allSettled !== 'function') {
      dialogEl.hidden = true;
      return;
    }
    Promise.allSettled(
      anims.map(function (anim) {
        return anim.finished;
      })
    ).then(function () {
      if (!dialogEl.open && !dialogEl.hasAttribute('open')) dialogEl.hidden = true;
    });
  }

  /** Watch dialog [open] removal too, because Chromium can skip 'close' on Esc mid-transition. */
  function observeModalDialogClose(dialogEl, onClose) {
    if (!dialogEl || typeof onClose !== 'function') return function () {};
    dialogEl.addEventListener('close', onClose);
    var mo = typeof MutationObserver === 'function'
      ? new MutationObserver(function () {
          if (!dialogEl.open) onClose();
        })
      : null;
    if (mo) mo.observe(dialogEl, { attributes: true, attributeFilter: ['open'] });
    return function () {
      if (mo) mo.disconnect();
    };
  }

  function ensureMermaidLightbox() {
    if (mermaidLightboxEl) return mermaidLightboxEl;
    mermaidLightboxEl = document.createElement('dialog');
    mermaidLightboxEl.id = 'mermaidLightbox';
    mermaidLightboxEl.className = 'mermaid-lightbox';
    mermaidLightboxEl.setAttribute('closedby', 'any');
    mermaidLightboxEl.setAttribute('aria-label', '流程图放大预览');
    mermaidLightboxEl.hidden = true;
    mermaidLightboxEl.innerHTML = [
      '<div class="mermaid-lightbox-panel">',
      '  <button type="button" class="mermaid-lightbox-close" data-mermaid-lightbox-dismiss aria-label="关闭放大预览">×</button>',
      '  <p class="mermaid-lightbox-hint">拖拽平移 · 滚轮/双指缩放 · Esc 关闭</p>',
      '  <div class="mermaid-lightbox-body" aria-live="polite"></div>',
      '</div>'
    ].join('');
    document.body.appendChild(mermaidLightboxEl);
    mermaidLightboxEl.addEventListener('click', function (ev) {
      if (ev.target.closest('[data-mermaid-lightbox-dismiss]')) {
        closeMermaidLightbox();
        return;
      }
      if (!('closedBy' in mermaidLightboxEl) && ev.target === mermaidLightboxEl) {
        closeMermaidLightbox();
      }
    });
    observeModalDialogClose(mermaidLightboxEl, cleanupMermaidLightbox);
    var body = mermaidLightboxEl.querySelector('.mermaid-lightbox-body');
    bindMermaidLightboxWheel(body);
    bindMermaidLightboxGestures(body);
    if (typeof ResizeObserver === 'function') {
      new ResizeObserver(function () {
        if (mermaidLightboxEl.open) fitMermaidLightboxToView(body.querySelector('.mermaid-lightbox-stage'), body);
      }).observe(body);
    }
    return mermaidLightboxEl;
  }

  function getMermaidSvgLayoutSize(svg) {
    if (!svg) return { w: 0, h: 0 };
    var vb = svg.viewBox && svg.viewBox.baseVal;
    if (vb && vb.width > 0 && vb.height > 0) {
      return { w: vb.width, h: vb.height };
    }
    var rawW = svg.getAttribute('width');
    var rawH = svg.getAttribute('height');
    var attrW = parseFloat(rawW);
    var attrH = parseFloat(rawH);
    if (attrW > 0 && attrH > 0 && String(rawW || '').indexOf('%') < 0) {
      return { w: attrW, h: attrH };
    }
    var rect = svg.getBoundingClientRect();
    return { w: rect.width, h: rect.height };
  }

  function cloneMermaidSvgForLightbox(svg) {
    var clone = svg.cloneNode(true);
    var layout = getMermaidSvgLayoutSize(svg);
    var w = layout.w;
    var h = layout.h;
    if (!(w > 0 && h > 0)) {
      var rect = svg.getBoundingClientRect();
      w = rect.width;
      h = rect.height;
    }
    if (w > 0 && h > 0) {
      clone.setAttribute('width', String(w));
      clone.setAttribute('height', String(h));
      clone.style.width = w + 'px';
      clone.style.height = h + 'px';
      clone.style.maxWidth = 'none';
      clone.style.maxHeight = 'none';
    }
    return clone;
  }

  function renderMermaidSvgForLightbox(host) {
    if (!host || typeof window.mermaid === 'undefined') return Promise.resolve(null);
    var source = host.getAttribute('data-mermaid-source');
    var inlineSvg = getMermaidDiagramSvg(host);
    if (!source || !String(source).trim()) {
      return Promise.resolve(inlineSvg ? cloneMermaidSvgForLightbox(inlineSvg) : null);
    }
    if (inlineSvg && inlineSvg.hasAttribute('data-mermaid-vertical')) {
      source = source.replace(MERMAID_FLOW_HEADER, '$1TB');
    }
    var sandbox = document.createElement('div');
    sandbox.setAttribute('aria-hidden', 'true');
    sandbox.style.cssText = 'position:fixed;left:-10000px;top:0;visibility:hidden;pointer-events:none;width:max-content;max-width:none;';
    var node = document.createElement('div');
    node.className = 'mermaid';
    node.setAttribute('data-mermaid-source', source);
    node.setAttribute('data-processed', 'true');
    sandbox.appendChild(node);
    document.body.appendChild(sandbox);
    var hiFontPx = Math.round(getMermaidFontSizePx() * MERMAID_LIGHTBOX_FONT_SCALE);
    return runThemedMermaid([node], hiFontPx).catch(function () {}).then(function () {
      var hiSvg = getMermaidDiagramSvg(node);
      if (sandbox.parentNode) document.body.removeChild(sandbox);
      if (hiSvg) return cloneMermaidSvgForLightbox(hiSvg);
      return inlineSvg ? cloneMermaidSvgForLightbox(inlineSvg) : null;
    });
  }

  function revealMermaidLightboxStage(stage, body) {
    if (!stage || !body) return;
    resetMermaidLightboxView(stage);
    fitMermaidLightboxToView(stage, body);
    stage.classList.remove('mermaid-lightbox-stage-pending');
    if (mermaidLightboxEl) mermaidLightboxEl.classList.remove('mermaid-lightbox-loading');
  }

  function mountMermaidLightboxSvg(stage, body, svgClone) {
    if (!stage || !body || !svgClone) return;
    body.replaceChildren();
    stage.replaceChildren();
    stage.className = 'mermaid-lightbox-stage mermaid-lightbox-stage-pending';
    stage.appendChild(svgClone);
    body.appendChild(stage);
    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        revealMermaidLightboxStage(stage, body);
      });
    });
  }

  function openMermaidLightbox(host) {
    if (!host) return;
    var box = ensureMermaidLightbox();
    var body = box.querySelector('.mermaid-lightbox-body');
    if (!body) return;
    box.hidden = false;
    body.innerHTML = '<p class="mermaid-lightbox-status" role="status">正在生成高清预览…</p>';
    box.classList.add('mermaid-lightbox-loading');
    if (!box.open) {
      if (typeof box.showModal === 'function') {
        box.showModal();
      } else {
        box.setAttribute('open', '');
      }
    }
    mermaidLightboxHost = host;
    updateMermaidLightbox(host);
    var closeBtn = box.querySelector('.mermaid-lightbox-close');
    if (closeBtn) closeBtn.focus();
  }

  function updateMermaidLightbox(host) {
    var body = mermaidLightboxEl.querySelector('.mermaid-lightbox-body');
    var request = {};
    mermaidLightboxRequest = request;
    renderMermaidSvgForLightbox(host).then(function (svgClone) {
      if (mermaidLightboxRequest !== request) return;
      if (!svgClone) {
        closeMermaidLightbox();
        return;
      }
      var stage = body.querySelector('.mermaid-lightbox-stage');
      if (stage) {
        stage.replaceChildren(svgClone);
        fitMermaidLightboxToView(stage, body);
      } else {
        mountMermaidLightboxSvg(document.createElement('div'), body, svgClone);
      }
    });
  }

  function closeMermaidLightbox() {
    if (!mermaidLightboxEl || !mermaidLightboxEl.open) return;
    if (typeof mermaidLightboxEl.close === 'function') {
      mermaidLightboxEl.close();
    } else {
      mermaidLightboxEl.removeAttribute('open');
      cleanupMermaidLightbox();
    }
  }

  function enhanceMermaidZoomTargets(container) {
    if (!container) return;
    getMermaidNodes(container).forEach(function (node) {
      if (!getMermaidDiagramSvg(node)) {
        if (node.classList.contains('mermaid-zoomable')) {
          node.classList.remove('mermaid-zoomable');
          node.removeAttribute('tabindex');
          node.removeAttribute('role');
          node.removeAttribute('aria-label');
        }
        return;
      }
      node.classList.add('mermaid-zoomable');
      if (!node.hasAttribute('tabindex')) node.setAttribute('tabindex', '0');
      node.setAttribute('role', 'button');
      node.setAttribute('aria-label', '点击放大流程图，放大后可滚轮或双指缩放、拖拽平移');
    });
  }

  function bindMermaidZoom(container) {
    if (!container || container.getAttribute('data-mermaid-zoom-bound') === '1') return;
    container.setAttribute('data-mermaid-zoom-bound', '1');
    container.addEventListener('click', function (ev) {
      var host = ev.target.closest('.mermaid.mermaid-zoomable');
      if (!host || !container.contains(host)) return;
      ev.preventDefault();
      openMermaidLightbox(host);
    });
    container.addEventListener('keydown', function (ev) {
      if (ev.key !== 'Enter' && ev.key !== ' ') return;
      var host = ev.target.closest('.mermaid.mermaid-zoomable');
      if (!host || !container.contains(host)) return;
      ev.preventDefault();
      openMermaidLightbox(host);
    });
  }

  /**
   * One roadmap stage row (li > details): related wiki / roadmap links.
   * Used by the vertical tree and by per-L–chapter embeds on roadmap pages.
   */
  function formatRoadmapStageBadge(stageId) {
    var sid = String(stageId || '').toLowerCase();
    var stageNum = /^stage-(\d+)$/.exec(sid);
    if (stageNum) return 'S' + stageNum[1];
    return sid.toUpperCase();
  }

  /** 路线正文时间线左侧节点：L0 / S0 等层级徽标，无匹配则返回空串（显示圆点）。 */
  function parseRoadmapTimelineNodeLabel(headingText) {
    var text = String(headingText || '').trim();
    var layerMatch = /^\s*(L\s*[−–-]?\s*\d+(?:\.\d+)?)/.exec(text);
    if (layerMatch) return layerMatch[1].replace(/\s+/g, '');
    var stageMatch = /^\s*Stage\s+(\d+)/i.exec(text);
    if (stageMatch) return 'S' + stageMatch[1];
    return '';
  }

  /** 路线侧栏 TOC 副标题：按正文 h2 层级前缀（L / Stage）推导，否则回退通用文案。 */
  function deriveRoadmapTocSubtitle(headings) {
    var h2s = (headings || []).filter(function (h) { return h.level === 2; });
    if (!h2s.length) return '章节快速导航';
    var stageH2s = h2s.filter(function (h) {
      return !!parseRoadmapTimelineNodeLabel(h.text || '');
    });
    var target = stageH2s.length >= 2 ? stageH2s : h2s;
    if (target.length < 2) return '章节快速导航';
    var firstLabel = parseRoadmapTimelineNodeLabel(target[0].text || '');
    var lastLabel = parseRoadmapTimelineNodeLabel(target[target.length - 1].text || '');
    if (firstLabel && lastLabel) {
      if (firstLabel.charAt(0) === 'L' && lastLabel.charAt(0) === 'L') {
        return '从 ' + firstLabel + ' 到 ' + lastLabel + ' 的全程导航';
      }
      if (firstLabel.charAt(0) === 'S' && lastLabel.charAt(0) === 'S') {
        return '从 ' + firstLabel + ' 到 ' + lastLabel + ' 的阶段导航';
      }
    }
    if (h2s.length >= 2) return '共 ' + h2s.length + ' 个章节的快速导航';
    return '章节快速导航';
  }

  function renderRoadmapTocSubtitle(headings) {
    var el = document.getElementById('roadmapTocSubtitle');
    if (!el) return;
    el.textContent = deriveRoadmapTocSubtitle(headings);
  }

  function buildRoadmapStageRowHTML(stage, index, roadmapId, detailPages, options) {
    var opts = options || {};
    var related = Array.isArray(stage.related_items) ? stage.related_items.slice(0, 8) : [];
    var sid = String(stage.id || '');
    var title = String(stage.title || '');
    var openAttr = opts.openByDefault ? ' open' : '';
    var stageClass = 'roadmap-vtree-stage roadmap-vtree-stage-embed';
    var parts = [];
    parts.push('<li class="roadmap-vtree-item">');
    parts.push('<details class="' + stageClass + '"' + openAttr + '>');
    parts.push('<summary class="roadmap-vtree-summary">');
    parts.push('<span class="roadmap-vtree-step" aria-hidden="true">' + escapeHtml(String(index + 1)) + '</span>');
    parts.push(
      '<span class="roadmap-vtree-heading">' + escapeHtml(formatRoadmapStageBadge(sid) + ' · ' + title) + '</span>'
    );
    parts.push('<span class="roadmap-vtree-count">' + escapeHtml(String(related.length)) + ' 条</span>');
    parts.push('</summary>');
    if (!related.length) {
      parts.push('<p class="roadmap-vtree-empty data-meta">本阶段正文内暂无抽取到的站内链接。</p>');
    } else {
      parts.push('<ul class="roadmap-vtree-links">');
      for (var k = 0; k < related.length; k++) {
        var rid = related[k];
        var page = detailPages[rid] || {};
        var href = page.type === 'roadmap_page' ? roadmapHref(rid) : detailHref(rid);
        parts.push('<li class="roadmap-vtree-link-row">');
        parts.push('<a class="roadmap-vtree-link-a" href="' + escapeHtml(href) + '">' + escapeHtml(page.title || rid) + '</a>');
        parts.push('</li>');
      }
      parts.push('</ul>');
    }
    parts.push('</details>');
    parts.push('</li>');
    return parts.join('');
  }

  /**
   * Vertical collapsible tree (details/summary): one stage per row, children = related links.
   * Primary UI for narrow screens; no extra libraries.
   */
  function buildRoadmapVerticalTreeHTML(stages, roadmapId, detailPages) {
    var parts = [];
    parts.push('<div class="roadmap-flow-primary">');
    parts.push('<ol class="roadmap-vtree">');
    var i;
    for (i = 0; i < stages.length; i++) {
      parts.push(buildRoadmapStageRowHTML(stages[i], i, roadmapId, detailPages, { openByDefault: i === 0 }));
    }
    parts.push('</ol>');
    parts.push('</div>');
    return parts.join('');
  }

  /**
   * 路线正文：将 article 下每个顶层 h2 及其后内容包进默认收起的 <details>，首屏只保留章节标题行。
   * 须在 embedRoadmapStagesIntoMarkdownBody 之后调用，使各 L 阶段入口下拉块留在对应章节内。
   */
  function wrapRoadmapCollapsibleMajorHeadings(container) {
    if (!container) return;
    var top = Array.from(container.querySelectorAll(':scope > h2[id]'));
    if (!top.length) return;
    var idx;
    for (idx = top.length - 1; idx >= 0; idx--) {
      var h2 = top[idx];
      if (typeof h2.closest === 'function' && h2.closest('details.roadmap-major-section')) continue;
      var details = document.createElement('details');
      details.className = 'roadmap-major-section';
      var summary = document.createElement('summary');
      summary.className = 'roadmap-major-section-summary';
      var body = document.createElement('div');
      body.className = 'roadmap-major-section-body';
      // A legacy bookmark immediately before a chapter belongs to that chapter,
      // otherwise opening its hash expands the previous, unrelated section.
      var bookmark = h2.previousElementSibling;
      while (bookmark && bookmark.matches('a[id]:not([href]):empty')) {
        h2.prepend(bookmark);
        bookmark = h2.previousElementSibling;
      }
      h2.parentNode.insertBefore(details, h2);
      summary.appendChild(h2);
      details.appendChild(summary);
      details.appendChild(body);
      var node = details.nextSibling;
      while (node) {
        var next = node.nextSibling;
        if (node.nodeType === 1) {
          var el = node;
          if (el.tagName === 'H2' && el.id) break;
          if (el.classList && el.classList.contains('roadmap-major-section')) break;
        }
        body.appendChild(node);
        node = next;
      }
      // 章节之间原稿常用 --- 分隔；折叠块自带底框，去掉落在本块末尾的 <hr> 避免重复分割线。
      while (body.lastChild && body.lastChild.nodeType === 1 && body.lastChild.tagName === 'HR') {
        body.removeChild(body.lastChild);
      }
      // 长章节读到底后不必滑回标题：正文末尾提供「收起本章」，收起并把视口带回章节标题行。
      var foot = document.createElement('div');
      foot.className = 'roadmap-major-section-foot';
      var collapseBtn = document.createElement('button');
      collapseBtn.type = 'button';
      collapseBtn.className = 'roadmap-major-section-collapse';
      collapseBtn.textContent = '↑ 收起本章';
      collapseBtn.addEventListener('click', function () {
        var section = this.closest('details.roadmap-major-section');
        if (!section) return;
        section.open = false;
        var summaryEl = section.querySelector(':scope > summary');
        if (summaryEl) summaryEl.focus({ preventScroll: true });
        // 收起后正文大幅塌缩，全局 scroll-behavior:smooth 的动画会与 scroll anchoring
        // 相互干扰导致落点漂移，这里强制瞬时定位回章节标题行。
        section.scrollIntoView({ block: 'start', behavior: 'instant' });
      });
      foot.appendChild(collapseBtn);
      body.appendChild(foot);
    }
  }

  /**
   * 路线正文：把 wrapRoadmapCollapsibleMajorHeadings 产出的章节折叠块包进竖向时间线容器
   * （左侧轨道 + 章节节点：L−1…L7 显示层级徽标、其余章节为圆点，视觉对齐 change-log 更新时间线），
   * details 展开/收起交互保持不变。须在 wrapRoadmapCollapsibleMajorHeadings 之后调用，
   * 此时全部章节 details 已是相邻兄弟节点。
   */
  function wrapRoadmapTimelineSections(container) {
    if (!container) return;
    var sections = Array.from(container.querySelectorAll(':scope > details.roadmap-major-section'));
    if (!sections.length) return;
    var wrap = document.createElement('div');
    wrap.className = 'roadmap-timeline';
    sections[0].parentNode.insertBefore(wrap, sections[0]);
    var i;
    for (i = 0; i < sections.length; i++) {
      var item = document.createElement('div');
      item.className = 'roadmap-timeline-item';
      var node = document.createElement('span');
      node.className = 'roadmap-timeline-node';
      node.setAttribute('aria-hidden', 'true');
      var h2 = sections[i].querySelector(':scope > summary > h2');
      var timelineLabel = parseRoadmapTimelineNodeLabel((h2 && h2.textContent) || '');
      if (timelineLabel) {
        node.classList.add('roadmap-timeline-node-stage');
        node.textContent = timelineLabel;
      } else {
        node.classList.add('roadmap-timeline-node-dot');
      }
      item.appendChild(node);
      item.appendChild(sections[i]);
      wrap.appendChild(item);
    }
  }

  /** 路线章节折叠展开后，对刚打开的 section 内未渲染/失败的 Mermaid 再跑一次。 */
  function bindRoadmapSectionMermaidRerender(container) {
    if (!container || container.getAttribute('data-roadmap-mermaid-toggle-bound') === '1') return;
    container.setAttribute('data-roadmap-mermaid-toggle-bound', '1');
    container.addEventListener('toggle', function (ev) {
      var details = ev.target;
      if (!details || details.tagName !== 'DETAILS') return;
      if (!details.classList || !details.classList.contains('roadmap-major-section')) return;
      if (!details.open) return;
      var body = details.querySelector('.roadmap-major-section-body');
      if (!body) return;
      var pending = getMermaidNodes(body).filter(function (node) {
        return !node.querySelector('svg');
      });
      if (!pending.length) return;
      renderDetailMermaid(body);
    }, true);
  }

  /** 自测参考答案展开后，补渲染其中尚未出图的 Mermaid（常见于默认折叠的 details）。 */
  function bindSelftestMermaidRerender(container) {
    if (!container || container.getAttribute('data-selftest-mermaid-bound') === '1') return;
    container.setAttribute('data-selftest-mermaid-bound', '1');
    container.addEventListener('toggle', function (ev) {
      var details = ev.target;
      if (!details || details.tagName !== 'DETAILS') return;
      if (!details.classList || !details.classList.contains('selftest-answers')) return;
      if (!details.open) return;
      var pending = getMermaidNodes(details).filter(function (node) {
        return !node.querySelector('svg');
      });
      if (!pending.length) return;
      renderDetailMermaid(details);
    }, true);
  }

  /** 在单个 L 章节（h2 与下一同级 h2 之间）定位「本阶段入口」段落；无则回退到首个 h3 前。 */
  function findRoadmapStageEntryAnchor(h2) {
    if (!h2) return null;
    var node = h2.nextSibling;
    var fallbackBefore = null;
    while (node) {
      if (node.nodeType === 1) {
        var el = node;
        if (el.tagName === 'H2' && el.id) break;
        if (el.tagName === 'P' && (el.textContent || '').indexOf('本阶段入口') >= 0) {
          return { mode: 'replace', element: el };
        }
        if (!fallbackBefore && el.tagName === 'H3') {
          fallbackBefore = el;
        }
      }
      node = node.nextSibling;
    }
    if (fallbackBefore) return { mode: 'insertBefore', element: fallbackBefore };
    return null;
  }

  /**
   * 主路线正文：各 L 章节「本阶段入口」处（替换原静态链接行，无则放在首个 h3 前）嵌入顶部知识地图同一阶段的小树，
   * 与纵深路线正文同款。若任一阶段找不到 h2 或入口锚点则返回 false，保留顶部整块速览。
   */
  function embedRoadmapStagesIntoMarkdownBody(contentEl, roadmapPage, detailPages) {
    var stages = Array.isArray(roadmapPage.stages) ? roadmapPage.stages : [];
    if (!contentEl || stages.length < 2) return false;
    var stageHeadings = [];
    var entryAnchors = [];
    var i;
    for (i = 0; i < stages.length; i++) {
      var sid = String(stages[i].id || '').toLowerCase();
      if (!sid) return false;
      var h2 = Array.from(contentEl.querySelectorAll('h2[id]')).find(function (h) {
        return h.id === sid || h.id.indexOf(sid + '-') === 0;
      });
      if (!h2) return false;
      var anchor = findRoadmapStageEntryAnchor(h2);
      if (!anchor) return false;
      stageHeadings.push(h2);
      entryAnchors.push(anchor);
    }
    var seen = new Set();
    for (i = 0; i < stageHeadings.length; i++) {
      if (seen.has(stageHeadings[i])) return false;
      seen.add(stageHeadings[i]);
    }
    var trees = [];
    for (i = 0; i < stages.length; i++) {
      var items = Array.isArray(stages[i].related_items) ? stages[i].related_items : [];
      if (!items.length) continue;
      var built = buildRoadmapStageTreeBlock(String(stages[i].id).toLowerCase(), items, detailPages);
      var placement = entryAnchors[i];
      if (placement.mode === 'replace') {
        placement.element.replaceWith(built.block);
      } else {
        placement.element.parentNode.insertBefore(built.block, placement.element);
      }
      trees.push(built.st);
    }
    if (trees.length) renderRoadmapStageTrees(trees);
    return true;
  }

  /**
   * 正文里的单阶段知识地图小树块（表头 + 可拖动树框），主路线与纵深路线共用；
   * 返回 { block, st }，st 交给 renderRoadmapStageTrees 摆位、画边。
   */
  function buildRoadmapStageTreeBlock(sid, items, detailPages) {
    var nodes = '';
    for (var k = 0; k < items.length; k++) {
      nodes += roadmapLtreeNodeHtml(items[k], detailPages, ' data-node="' + k + '" draggable="false"');
    }
    var block = document.createElement('div');
    block.className = 'roadmap-stage-kmap';
    block.setAttribute('data-roadmap-stage-embed', sid);
    block.innerHTML =
      '<p class="roadmap-stage-kmap-head"><span class="roadmap-ltree-mark" aria-hidden="true">' +
      escapeHtml(formatRoadmapStageBadge(sid).replace(/^[SL](?=\d)/, '')) + '</span><span>知识地图 · 本阶段 ' +
      items.length + ' 个节点<span class="roadmap-ltree-pan-hint"> · 左右拖动查看</span></span></p>' +
      '<div class="roadmap-ltree-stage roadmap-ltree-pan"><div class="roadmap-ltree-tree">' +
      '<svg class="roadmap-ltree-edges" aria-hidden="true"></svg>' + nodes + '</div></div>';
    var tree = block.querySelector('.roadmap-ltree-tree');
    return {
      block: block,
      st: { items: items, tree: tree, svg: tree.firstChild, nodes: tree.querySelectorAll('.roadmap-ltree-node'), parent: [] }
    };
  }

  // 列表条目去掉本阶段节点链接后只剩这些分隔符，才算「纯节点链接」条目
  var ROADMAP_NODE_LINK_GLUE = /^[\s·•、，,;；/|+&与和及]*$/;

  /** 条目只由本阶段节点链接（不带 #锚点）和分隔符组成：已由节点框覆盖，可删。 */
  function isRoadmapNodeOnlyListItem(li, itemSet) {
    if (li.querySelector('ul, ol')) return false;
    var clone = li.cloneNode(true);
    var anchors = clone.querySelectorAll('a');
    if (!anchors.length) return false;
    for (var i = 0; i < anchors.length; i++) {
      var m = /^(?:detail|roadmap)\.html\?id=([^&#]+)$/.exec(anchors[i].getAttribute('href') || '');
      if (!m || !itemSet[decodeURIComponent(m[1])]) return false;
      anchors[i].remove();
    }
    return ROADMAP_NODE_LINK_GLUE.test(clone.textContent || '');
  }

  /**
   * 纵深路线正文：各 Stage 章节「推荐读什么」下嵌入顶部知识地图同一阶段的小树（同一份 stages 数据、同款节点与连线），
   * 并删掉该小节列表里只剩已在节点框中的本库链接的条目；带说明、外链或纯文字的条目原样保留。
   * 无「推荐读什么」的阶段，节点框放在「学完输出什么」前，再没有就放在章节末尾。
   * 找到任一 Stage 章节即返回 true（同 embedRoadmapStagesIntoMarkdownBody，此时隐藏独立的阶段速览区）。
   */
  function embedDepthRoadmapStageNodes(contentEl, roadmapPage, detailPages) {
    var stages = Array.isArray(roadmapPage.stages) ? roadmapPage.stages : [];
    if (!contentEl || stages.length < 2) return false;
    var headings = Array.from(contentEl.querySelectorAll('h2[id]'));
    var found = false;
    var trees = [];
    for (var s = 0; s < stages.length; s++) {
      var sid = String(stages[s].id || '').toLowerCase();
      var h2 = null;
      for (var h = 0; h < headings.length && sid; h++) {
        if (headings[h].id === sid || headings[h].id.indexOf(sid + '-') === 0) { h2 = headings[h]; break; }
      }
      if (!h2) continue;
      found = true;
      var items = Array.isArray(stages[s].related_items) ? stages[s].related_items : [];
      if (!items.length) continue;

      var section = [];
      for (var el = h2.nextElementSibling; el && !(el.tagName === 'H2' && el.id); el = el.nextElementSibling) {
        section.push(el);
      }
      var readH3 = null;
      var outH3 = null;
      for (var i = 0; i < section.length; i++) {
        if (section[i].tagName !== 'H3') continue;
        var text = section[i].textContent || '';
        if (!readH3 && text.indexOf('推荐读什么') !== -1) readH3 = section[i];
        if (!outH3 && text.indexOf('学完输出什么') !== -1) outH3 = section[i];
      }

      var built = buildRoadmapStageTreeBlock(sid, items, detailPages);
      var block = built.block;
      trees.push(built.st);

      if (readH3) {
        var itemSet = {};
        for (var n = 0; n < items.length; n++) itemSet[items[n]] = true;
        for (var list = readH3.nextElementSibling; list && !/^H[1-3]$/.test(list.tagName); ) {
          var next = list.nextElementSibling;
          if (list.tagName === 'UL' || list.tagName === 'OL') {
            Array.from(list.children).forEach(function (li) {
              if (isRoadmapNodeOnlyListItem(li, itemSet)) li.remove();
            });
            if (!list.children.length) list.remove();
          }
          list = next;
        }
        readH3.after(block);
      } else if (outH3) {
        outH3.before(block);
      } else {
        var last = section.length ? section[section.length - 1] : h2;
        while (last !== h2 && last.tagName === 'HR') last = last.previousElementSibling;
        last.after(block);
      }
    }
    if (trees.length) renderRoadmapStageTrees(trees);
    return found;
  }

  function isMobilePointerDevice() {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
    return window.matchMedia('(hover: none) and (pointer: coarse)').matches ||
      window.matchMedia('(hover: none)').matches ||
      window.matchMedia('(pointer: coarse)').matches;
  }

  function isKnowledgeMapTouchTap(ev, hoverTip, getLastPointerType) {
    if (ev && ev.pointerType === 'touch') return true;
    if (hoverTip && hoverTip.isMobile) return true;
    if (isMobilePointerDevice()) return true;
    return typeof getLastPointerType === 'function' &&
      getLastPointerType() === 'touch' &&
      Boolean(ev && ev.detail !== 0);
  }

  function getPreviewHoverTip() {
    return typeof globalNodeLinkPreviewState !== 'undefined' && globalNodeLinkPreviewState
      ? globalNodeLinkPreviewState.hoverTip
      : null;
  }

  function getPreviewLastPointerType() {
    return typeof globalNodeLinkPreviewState !== 'undefined' && globalNodeLinkPreviewState
      ? globalNodeLinkPreviewState.lastPointerType
      : '';
  }

  /**
   * 路线正文各阶段小树（主路线 L 层 / 纵深 Stage）：摆位、树边、悬停点亮与顶部知识地图单阶段视图同一套
   * （layoutRoadmapLearningStage / drawRoadmapLtreeEdges / traceRoadmapLtree），树边取站内互链。
   * 章节默认折叠，树宽为 0 时不画边，展开后由 ResizeObserver 补画。
   */
  function renderRoadmapStageTrees(trees) {
    if (typeof renderRoadmapStageTrees._cleanup === 'function') {
      renderRoadmapStageTrees._cleanup();
      renderRoadmapStageTrees._cleanup = null;
    }
    var wanted = {};
    function clearAllStageTrees() {
      trees.forEach(function (st) {
        st.tree.classList.remove('is-tracing');
        st.tree.querySelectorAll('.is-path').forEach(function (el) { el.classList.remove('is-path'); });
      });
    }
    trees.forEach(function (st) {
      placeRoadmapLtreeNodes(st.tree, st.nodes, layoutRoadmapLearningStage(st.items, {}));
      st.items.forEach(function (rid) { wanted[rid] = true; });
      function onHover(ev) {
        if (isMobilePointerDevice() || getPreviewLastPointerType() === 'touch') return;
        var node = ev.target.closest ? ev.target.closest('.roadmap-ltree-node') : null;
        if (node) traceRoadmapLtree(st, roadmapLtreeChain(st.parent, Number(node.getAttribute('data-node'))));
      }
      function clear() {
        st.tree.classList.remove('is-tracing');
        st.tree.querySelectorAll('.is-path').forEach(function (el) { el.classList.remove('is-path'); });
      }
      function onTap(ev) {
        if (!isKnowledgeMapTouchTap(ev, getPreviewHoverTip(), getPreviewLastPointerType)) return;
        var node = ev.target.closest ? ev.target.closest('.roadmap-ltree-node') : null;
        if (!node) return;
        clearAllStageTrees();
        traceRoadmapLtree(st, roadmapLtreeChain(st.parent, Number(node.getAttribute('data-node'))));
      }
      st.tree.addEventListener('mouseover', onHover);
      st.tree.addEventListener('focusin', onHover);
      st.tree.addEventListener('mouseleave', clear);
      st.tree.addEventListener('focusout', clear);
      st.tree.addEventListener('click', onTap);
    });
    function draw(st) {
      drawRoadmapLtreeEdges(st);
      syncRoadmapLtreePan(st.tree.parentNode, st);
    }
    var resize = new ResizeObserver(function (entries) {
      entries.forEach(function (entry) {
        trees.forEach(function (st) { if (st.tree === entry.target) draw(st); });
      });
    });
    trees.forEach(function (st) {
      resize.observe(st.tree);
      bindRoadmapLtreeMousePan(st.tree.parentNode);
    });
    document.addEventListener('rn-inline-tooltip-dismissed', clearAllStageTrees);
    document.addEventListener('rn-hide-inline-tooltip', clearAllStageTrees);
    renderRoadmapStageTrees._cleanup = function () {
      document.removeEventListener('rn-inline-tooltip-dismissed', clearAllStageTrees);
      document.removeEventListener('rn-hide-inline-tooltip', clearAllStageTrees);
      if (resize && typeof resize.disconnect === 'function') resize.disconnect();
    };
    ensureLinkGraphData().then(function (gd) {
      var linked = roadmapLtreeLinkedPairs(gd, wanted);
      trees.forEach(function (st) {
        var lay = layoutRoadmapLearningStage(st.items, linked);
        st.parent = lay.parent;
        st.centered = false;
        placeRoadmapLtreeNodes(st.tree, st.nodes, lay);
        draw(st);
      });
    }).catch(function () {
      // 取不到图谱只是没有连线，节点照常可用
    });
  }

  /**
   * 鼠标按住拖动横向平移 box（触屏用原生滑动，不接管）。拖动中在 window 上收事件（节点悬停浮窗可能
   * 盖在光标下）；拖过 4px 才算平移，松手后吞掉这次点击，免得误开节点；点按节点不受影响。
   */
  function bindRoadmapLtreeMousePan(box) {
    var drag = null;
    var swallowClick = false;
    function onMove(ev) {
      var dx = ev.clientX - drag.x;
      if (!drag.moved) {
        if (Math.abs(dx) < 4) return;
        drag.moved = true;
        box.classList.add('is-panning');
      }
      if (window.getSelection) window.getSelection().removeAllRanges();
      box.scrollLeft = drag.left - dx;
    }
    function onUp() {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      if (drag.moved) {
        box.classList.remove('is-panning');
        swallowClick = true;
        setTimeout(function () { swallowClick = false; }, 0);
      }
      drag = null;
    }
    box.addEventListener('pointerdown', function (ev) {
      if (drag || ev.pointerType !== 'mouse' || ev.button !== 0 || box.scrollWidth <= box.clientWidth) return;
      drag = { x: ev.clientX, left: box.scrollLeft, moved: false };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    });
    box.addEventListener('click', function (ev) {
      if (!swallowClick) return;
      ev.preventDefault();
      ev.stopPropagation();
      swallowClick = false;
    }, true);
  }

  function clearRoadmapStandaloneFlowSection() {
    var flowRoot = document.getElementById('roadmapFlowMermaidRoot');
    if (flowRoot) flowRoot.replaceChildren();
    setRoadmapFlowChromeVisible(false);
  }

  function setRoadmapFlowChromeVisible(show) {
    var flowSection = document.getElementById('roadmap-flow');
    var sub = document.getElementById('roadmapSubnavFlow');
    var tocItem = document.getElementById('roadmapTocFlowItem');
    if (flowSection) flowSection.hidden = !show;
    if (sub) sub.hidden = !show;
    if (tocItem) tocItem.hidden = !show;
  }

  function setRoadmapContentChromeVisible(show) {
    var contentSection = document.getElementById('roadmap-content');
    var sub = document.getElementById('roadmapSubnavContent');
    if (contentSection) contentSection.hidden = !show;
    if (sub) sub.hidden = !show;
  }

  function renderRoadmapFlowSection(roadmapPage, roadmapId, detailPages) {
    var flowRoot = document.getElementById('roadmapFlowMermaidRoot');
    var stages = Array.isArray(roadmapPage.stages) ? roadmapPage.stages : [];
    if (!flowRoot || stages.length < 2) {
      setRoadmapFlowChromeVisible(false);
      if (flowRoot) flowRoot.replaceChildren();
      return;
    }
    setRoadmapFlowChromeVisible(true);
    var treeHtml = buildRoadmapVerticalTreeHTML(stages, roadmapId, detailPages);
    flowRoot.innerHTML = treeHtml;
    syncRoadmapStagesMetaHref(roadmapPage);
  }

  // 节点类型配色兜底：知识地图渲染早于 graph-tooltip.js 时仍需自带与图谱一致的类型色。
  var ROADMAP_KMAP_TYPE_COLOR = {
    concept: '#60a5fa', method: '#34d399', task: '#f472b6',
    entity: '#fbbf24', comparison: '#c084fc', query: '#94a3b8',
    formalization: '#fb923c', overview: '#64748b',
    reference: '#818cf8', reference_page: '#818cf8',
    tech_map_node: '#a3e635',
    roadmap: '#22d3ee', roadmap_page: '#22d3ee', '': '#64748b'
  };

  // 站内 path 前缀 → 图谱细粒度节点类型（与知识图谱 / 详情页知识地图同一套配色）。
  var ROADMAP_KMAP_PATH_TYPE = [
    ['wiki/concepts/', 'concept'],
    ['wiki/methods/', 'method'],
    ['wiki/tasks/', 'task'],
    ['wiki/comparisons/', 'comparison'],
    ['wiki/formalizations/', 'formalization'],
    ['wiki/overview/', 'overview'],
    ['wiki/overviews/', 'overview'],
    ['wiki/queries/', 'query'],
    ['wiki/entities/', 'entity'],
    ['roadmap/', 'roadmap']
  ];

  /** 从相关项的 path（回退到 id / 粗类型）推断细粒度节点类型，用于知识地图节点配色。 */
  function roadmapKmapNodeType(page, id) {
    var path = String((page && page.path) || '');
    for (var i = 0; i < ROADMAP_KMAP_PATH_TYPE.length; i++) {
      if (path.indexOf(ROADMAP_KMAP_PATH_TYPE[i][0]) !== -1) return ROADMAP_KMAP_PATH_TYPE[i][1];
    }
    var sid = String(id || '');
    if (path.indexOf('references/') !== -1 || sid.indexOf('reference-') === 0) return 'reference_page';
    if (path.indexOf('tech-map/') !== -1 || sid.indexOf('tech-node-') === 0) return 'tech_map_node';
    if (sid.indexOf('entity-') === 0) return 'entity';
    var coarse = (page && page.type) || '';
    if (coarse === 'entity_page') return 'entity';
    if (coarse === 'roadmap_page') return 'roadmap';
    if (coarse === 'reference_page') return 'reference_page';
    if (coarse === 'tech_map_node') return 'tech_map_node';
    return '';
  }

  /**
   * 路线页「知识地图」：学习路线图布局（renderRoadmapLearningTree），仅在含 ≥2 个阶段的路线出现。
   * 每个阶段一组；主路线有纵深分支时末尾再加一组「纵深 · 可选路线」。
   */
  function collectDepthBranchRoadmaps(roadmapPage, detailPages) {
    var out = [];
    var seen = {};
    // 目录的 related_items 只保留前 12 个内链。主线按图谱顺序列出已导出的纵深页。
    var related = orderedDepthKeys().map(function (key) { return 'roadmap-depth-' + key; });
    if (!related.length && Array.isArray(roadmapPage.related_items)) related = roadmapPage.related_items;
    var i;
    for (i = 0; i < related.length; i++) {
      var rid = related[i];
      if (seen[rid]) continue;
      var page = detailPages[rid] || {};
      if (page.type !== 'roadmap_page') continue;
      if (String(rid).indexOf('roadmap-depth-') !== 0) continue;
      seen[rid] = true;
      out.push(rid);
    }
    return out;
  }

  function renderRoadmapKnowledgeMap(roadmapPage, roadmapId, detailPages) {
    var wrap = document.getElementById('roadmapKnowledgeMapWrap');
    var treeEl = document.getElementById('roadmapKnowledgeMapTree');
    var metaEl = document.getElementById('roadmapKnowledgeMapMeta');
    var graphLink = document.getElementById('roadmapKnowledgeMapGraphLink');
    if (!wrap || !treeEl) return;
    var stages = Array.isArray(roadmapPage.stages) ? roadmapPage.stages : [];
    if (stages.length < 2) {
      wrap.hidden = true;
      treeEl.replaceChildren();
      return;
    }
    var columns = [];
    for (var s = 0; s < stages.length; s++) {
      var stage = stages[s];
      var title = String(stage.title || '');
      var badge = formatRoadmapStageBadge(stage.id) || '·';
      columns.push({
        badge: badge,
        title: title,
        href: '#' + slugifyHeading(stage.heading || (badge + ' ' + title)),
        items: Array.isArray(stage.related_items) ? stage.related_items : []
      });
    }
    var depthBranches = roadmapId === 'roadmap-motion-control'
      ? collectDepthBranchRoadmaps(roadmapPage, detailPages)
      : [];
    if (depthBranches.length) {
      columns.push({ badge: '纵深', title: '可选路线', href: '#depth-optional-index', items: depthBranches });
    }

    if (graphLink) {
      var roadmapDetail = detailPages[roadmapId] || {};
      var focus = roadmapDetail.path || roadmapPage.path || roadmapPage.id || roadmapId;
      graphLink.href = 'graph.html?focus=' + encodeURIComponent(focus);
      graphLink.hidden = false;
    }
    wrap.hidden = false;
    renderRoadmapLearningTree(columns, treeEl, metaEl, detailPages);
  }

  // 路线知识地图：每个节点最多挂几个子节点（满了才挂到更深的互链前驱下，树更窄）、每排最多几列
  var ROADMAP_LTREE_MAX_KIDS = 2;
  var ROADMAP_LTREE_MAX_COLS = 5;

  /** 节点短名：去掉括注 / 冒号后的副标题；全称留给悬停浮窗与读屏。 */
  function roadmapLtreeShortLabel(page, id) {
    var title = String((page && page.title) || id || '');
    // 纵深路线标题「中文（缩写）」：节点显示缩写（VLA / BFM / Sim2Real…）；「中文（Teleoperation）」这类完整英文词仍显示中文
    var abbr = page && page.type === 'roadmap_page' ? /（([A-Za-z0-9]+)）$/.exec(title) : null;
    if (abbr && /[A-Z].*[A-Z]|\d/.test(abbr[1])) return abbr[1];
    var cut = title.search(/[（(：]|:\s/);
    return cut >= 2 ? title.slice(0, cut).trim() : title;
  }

  /** 知识地图节点框（短名 + 类型色点 + 类型 + 健康度）：顶部知识地图与纵深路线正文各 Stage 共用。 */
  function roadmapLtreeNodeHtml(rid, detailPages, attrs) {
    var typeColors =
      (window.RNGraphTooltip && window.RNGraphTooltip.GRAPH_NODE_TYPE_COLOR) || ROADMAP_KMAP_TYPE_COLOR;
    var typeLabels = window.RNWikiTypeLabels;
    var page = detailPages[rid] || {};
    var href = page.type === 'roadmap_page' ? roadmapHref(rid) : detailHref(rid);
    var nodeType = roadmapKmapNodeType(page, rid);
    var color = typeColors[nodeType] || typeColors[''] || '#64748b';
    var typeLabel = typeLabels ? typeLabels.formatChinese(nodeType || page.type || '') : '';
    return '<a class="roadmap-ltree-node"' + (attrs || '') + ' data-wiki-id="' + escapeHtml(rid) +
      '" href="' + escapeHtml(href) + '" aria-label="' + escapeHtml(page.title || rid) +
      '" style="--tt-c:' + color + ';">' +
      '<span class="roadmap-ltree-node-name">' + escapeHtml(roadmapLtreeShortLabel(page, rid)) + '</span>' +
      '<span class="roadmap-ltree-node-type"><span class="roadmap-kmap-dot" aria-hidden="true"></span>' +
      escapeHtml(typeLabel) + renderHealthBar(page) + '</span></a>';
  }

  /**
   * 单阶段小树的摆位。树边只取站内互链：节点挂到「与它互链、列表里排在它前面」的节点下
   * （优先最早一个子节点未满的，否则最深的），所以箭头方向就是路线列表的阅读先后，不另造依赖。
   * 叶子依次占列、父节点居中于子节点上方；各根子树按列宽装进一排排，放不下另起一排，每排居中。
   * 每排最多 ROADMAP_LTREE_MAX_COLS 列；窄屏（≤640px）最多 2 列——节点框有最小宽度，列多了只能拖动着看。
   */
  function layoutRoadmapLearningStage(items, linked) {
    var maxCols = window.matchMedia('(max-width: 640px)').matches ? 2 : ROADMAP_LTREE_MAX_COLS;
    var n = items.length;
    var parent = [];
    var depth = [];
    var kids = [];
    for (var j = 0; j < n; j++) {
      var free = -1;
      var deep = -1;
      for (var i = 0; i < j; i++) {
        if (!linked[items[i] + '|' + items[j]]) continue;
        if (free < 0 && kids[i].length < ROADMAP_LTREE_MAX_KIDS) free = i;
        if (deep < 0 || depth[i] > depth[deep]) deep = i;
      }
      var p = free >= 0 ? free : deep;
      parent.push(p);
      depth.push(p >= 0 ? depth[p] + 1 : 0);
      kids.push([]);
      if (p >= 0) kids[p].push(j);
    }
    function width(i) {
      var w = 0;
      for (var c = 0; c < kids[i].length; c++) w += width(kids[i][c]);
      return Math.max(1, w);
    }
    function height(i) {
      var h = 0;
      for (var c = 0; c < kids[i].length; c++) h = Math.max(h, height(kids[i][c]));
      return h + 1;
    }
    var pos = [];
    function place(i, row, left) {
      var x = left;
      var first = left;
      var last = left;
      for (var c = 0; c < kids[i].length; c++) {
        var center = place(kids[i][c], row + 1, x);
        if (c === 0) first = center;
        last = center;
        x += width(kids[i][c]);
      }
      pos[i] = { row: row, col: (first + last) / 2 };
      return pos[i].col;
    }
    var shelves = [];
    var shelf = null;
    for (var r = 0; r < n; r++) {
      if (parent[r] >= 0) continue;
      var w = width(r);
      if (!shelf || (shelf.width && shelf.width + w > maxCols)) {
        shelf = { roots: [], width: 0, height: 0 };
        shelves.push(shelf);
      }
      shelf.roots.push(r);
      shelf.width += w;
      shelf.height = Math.max(shelf.height, height(r));
    }
    var cols = 1;
    for (var s = 0; s < shelves.length; s++) cols = Math.max(cols, shelves[s].width);
    var top = 1;
    for (var t = 0; t < shelves.length; t++) {
      var left = 1 + (cols - shelves[t].width) / 2;
      for (var q = 0; q < shelves[t].roots.length; q++) {
        place(shelves[t].roots[q], top, left);
        left += width(shelves[t].roots[q]);
      }
      top += shelves[t].height;
    }
    return { parent: parent, pos: pos, cols: cols };
  }

  /** k 在树里的整条链：祖先、自己与全部后代（parent 总在子节点之前，顺序扫一遍即可收齐后代）。 */
  function roadmapLtreeChain(parent, k) {
    var lit = {};
    lit[k] = true;
    for (var up = parent[k]; up >= 0; up = parent[up]) lit[up] = true;
    var desc = {};
    desc[k] = true;
    for (var j = k + 1; j < parent.length; j++) {
      if (desc[parent[j]]) desc[j] = lit[j] = true;
    }
    return lit;
  }

  /** 父 → 子的树边：父节点底边中点出发，同列直下，否则折线落到子节点顶边中点，末端画箭头。 */
  function roadmapLtreeEdgeHtml(from, to, head, attrs) {
    var d = 'M' + from.x.toFixed(1) + ' ' + from.y.toFixed(1);
    if (Math.abs(from.x - to.x) >= 1) d += 'V' + ((from.y + to.y) / 2).toFixed(1) + 'H' + to.x.toFixed(1);
    var headBase = (to.y - head - 1).toFixed(1);
    d += 'V' + headBase;
    return '<g class="roadmap-ltree-edge" ' + attrs + '><path class="roadmap-ltree-edge-line" d="' + d + '"/>' +
      '<path class="roadmap-ltree-edge-head" d="M' + (to.x - head * 0.8).toFixed(1) + ' ' + headBase +
      'H' + (to.x + head * 0.8).toFixed(1) + 'L' + to.x.toFixed(1) + ' ' + to.y.toFixed(1) + 'Z"/></g>';
  }

  /** 按 layoutRoadmapLearningStage 的结果把节点摆进网格：按四分之一列排，父节点居中时可落在两列之间。 */
  function placeRoadmapLtreeNodes(tree, nodes, lay) {
    tree.style.setProperty('--dt-quarters', lay.cols * 4);
    for (var i = 0; i < nodes.length; i++) {
      nodes[i].style.gridRow = String(lay.pos[i].row);
      nodes[i].style.gridColumn = (Math.round((lay.pos[i].col - 1) * 4) + 1) + ' / span 4';
    }
  }

  /** 单阶段小树 st（tree / svg / nodes / parent）的树边；树未显示（宽度为 0）时跳过，等尺寸变化再画。 */
  function drawRoadmapLtreeEdges(st) {
    var box = st.tree.getBoundingClientRect();
    if (!box.width) return;
    var html = '';
    for (var j = 0; j < st.parent.length; j++) {
      if (st.parent[j] < 0) continue;
      var a = st.nodes[st.parent[j]].getBoundingClientRect();
      var b = st.nodes[j].getBoundingClientRect();
      html += roadmapLtreeEdgeHtml(
        { x: a.left + a.width / 2 - box.left, y: a.bottom - box.top },
        { x: b.left + b.width / 2 - box.left, y: b.top - box.top },
        5, 'data-to="' + j + '"');
    }
    st.svg.innerHTML = html;
  }

  /** 树比外框 box 宽时可拖动：给 box 的父元素标 is-pannable（表头提示、grab 光标）；st 首次显示时先滚到正中。 */
  function syncRoadmapLtreePan(box, st) {
    if (!box.clientWidth) return;
    box.parentNode.classList.toggle('is-pannable', box.scrollWidth > box.clientWidth + 1);
    if (!st.centered) {
      box.scrollLeft = (box.scrollWidth - box.clientWidth) / 2;
      st.centered = true;
    }
  }

  /** 点亮单阶段小树里 litNodes 中的节点及两端都点亮的树边，其余淡下去。 */
  function traceRoadmapLtree(st, litNodes) {
    st.tree.classList.add('is-tracing');
    for (var n = 0; n < st.nodes.length; n++) st.nodes[n].classList.toggle('is-path', !!litNodes[n]);
    var edges = st.svg.children;
    for (var e = 0; e < edges.length; e++) {
      var to = Number(edges[e].getAttribute('data-to'));
      edges[e].classList.toggle('is-path', !!(litNodes[to] && litNodes[st.parent[to]]));
    }
  }

  /** 图谱里 wanted 内两节点有站内互链即记 linked['a|b'] = linked['b|a'] = true（树边只取这些）。 */
  function roadmapLtreeLinkedPairs(gd, wanted) {
    var idOfPath = {};
    var gNodes = (gd && gd.nodes) || [];
    for (var gn = 0; gn < gNodes.length; gn++) {
      if (gNodes[gn] && wanted[gNodes[gn].detail_id]) idOfPath[gNodes[gn].id] = gNodes[gn].detail_id;
    }
    var linked = {};
    var gEdges = (gd && gd.edges) || [];
    for (var ge = 0; ge < gEdges.length; ge++) {
      var src = idOfPath[gEdges[ge].source];
      var dst = idOfPath[gEdges[ge].target];
      if (src && dst && src !== dst) linked[src + '|' + dst] = linked[dst + '|' + src] = true;
    }
    return linked;
  }

  /**
   * 路线页「知识地图」：学习路线图样式（参照 Robot_Learning_Paper_Notebooks 首页「推荐学习路线图」）。
   * 左侧阶段栏选一个阶段，右侧只画这一阶段的小树；树上方「前置」/ 下方「通往」列出与相邻阶段互链的节点，
   * 点一下跳到那个阶段并闪一下该节点。「全局总览」用浮窗显示全部阶段与相邻互链，支持鼠标与触屏缩放平移。
   */
  function renderRoadmapLearningTree(columns, treeEl, metaEl, detailPages) {
    var prevMap = document.getElementById('roadmap-ltree-map');
    if (prevMap) {
      if (typeof prevMap._destroy === 'function') prevMap._destroy();
      prevMap.remove();
    }

    var marks = [];
    var offsets = []; // 第 s 阶段首个节点在全局总览里的序号
    var total = 0;
    for (var m = 0; m < columns.length; m++) {
      marks.push(String(columns[m].badge).replace(/^[SL](?=\d)/, ''));
      offsets.push(total);
      total += columns[m].items.length;
    }
    function markHtml(s) {
      return '<span class="roadmap-ltree-mark" aria-hidden="true">' + escapeHtml(marks[s]) + '</span>';
    }
    function nodesHtml(s) {
      var html = '';
      for (var k = 0; k < columns[s].items.length; k++) {
        html += roadmapLtreeNodeHtml(columns[s].items[k], detailPages,
          ' data-stage="' + s + '" data-node="' + k + '" draggable="false"');
      }
      return html;
    }

    var parts = ['<div class="roadmap-ltree">', '<div class="roadmap-ltree-side">'];
    parts.push(
      '<button type="button" class="roadmap-ltree-overview-btn" aria-haspopup="dialog" aria-controls="roadmap-ltree-map">' +
        '<span class="roadmap-ltree-overview-title">全局总览</span>' +
        '<span class="roadmap-ltree-overview-sub">全部 ' + total + ' 个节点与阶段间互链</span></button>'
    );
    parts.push('<div class="roadmap-ltree-rail" role="group" aria-label="路线阶段"><div class="roadmap-ltree-rail-track">');
    for (var s = 0; s < columns.length; s++) {
      parts.push(
        '<button type="button" class="roadmap-ltree-tab" data-stage="' + s + '">' + markHtml(s) +
          '<span class="roadmap-ltree-tab-name">' + escapeHtml(columns[s].title) + '</span>' +
          '<span class="roadmap-ltree-tab-count">' + columns[s].items.length + '</span></button>'
      );
    }
    parts.push('</div></div></div><div class="roadmap-ltree-panels">');
    for (var p = 0; p < columns.length; p++) {
      var col = columns[p];
      parts.push('<section class="roadmap-ltree-panel" data-stage="' + p + '" hidden>');
      parts.push(
        '<h4 class="roadmap-ltree-panel-head">' + markHtml(p) +
          '<a class="roadmap-ltree-panel-title" href="' + escapeHtml(col.href) + '">' + escapeHtml(col.title) + '</a>' +
          '<span class="roadmap-ltree-panel-count">' + col.items.length + ' 个节点' +
          '<span class="roadmap-ltree-pan-hint"> · 左右拖动查看</span></span></h4>'
      );
      parts.push('<div class="roadmap-ltree-gates" data-dir="in" hidden></div>');
      parts.push('<div class="roadmap-ltree-stage roadmap-ltree-pan"><div class="roadmap-ltree-tree">');
      // 仅首阶段在初始加载时挂载节点卡片；其余阶段与全局总览弹窗按需懒挂载，大幅削减长路线首屏 DOM 节点
      parts.push('<svg class="roadmap-ltree-edges" aria-hidden="true"></svg>' + (p === 0 ? nodesHtml(0) : '') + '</div></div>');
      parts.push('<div class="roadmap-ltree-gates" data-dir="out" hidden></div>');
      parts.push('</section>');
    }
    parts.push('</div></div>');
    treeEl.innerHTML = parts.join('');
    if (metaEl) metaEl.textContent = columns.length + ' 个阶段 · ' + total + ' 个知识节点';

    var mapEl = document.createElement('dialog');
    mapEl.id = 'roadmap-ltree-map';
    mapEl.className = 'roadmap-ltree-map';
    mapEl.setAttribute('closedby', 'any');
    mapEl.setAttribute('aria-labelledby', 'roadmap-ltree-map-title');
    mapEl.hidden = true;
    document.body.appendChild(mapEl);
    var tooltipHome = null;
    var mapOpenActive = false;

    var root = treeEl.firstChild;
    var mapBuilt = false;
    var mapPanel = null;
    var mapViewport = null;
    var mapSizer = null;
    var mapCanvas = null;
    var mapClose = null;
    var mapZoomIn = null;
    var mapZoomOut = null;
    var mapReset = null;
    var mapLevel = null;
    var mapLayoutBtn = null;
    var ov = null;
    var ovSvg = null;
    var ovNodes = [];
    var ovTrees = [];
    var crossEdges = []; // 全局总览里相邻阶段的互链 [前一阶段节点序号, 后一阶段节点序号]
    var latestLinked = {};
    var rail = root.querySelector('.roadmap-ltree-rail');
    var tabs = root.querySelectorAll('.roadmap-ltree-tab');
    var overviewBtn = root.querySelector('.roadmap-ltree-overview-btn');
    var stages = [];
    var panelEls = root.querySelectorAll('.roadmap-ltree-panel');
    for (var ps = 0; ps < panelEls.length; ps++) {
      var tree = panelEls[ps].querySelector('.roadmap-ltree-tree');
      stages.push({
        panel: panelEls[ps],
        tree: tree,
        svg: tree.firstChild,
        nodes: ps === 0 ? tree.querySelectorAll('.roadmap-ltree-node') : [],
        rendered: ps === 0,
        placedLayout: null,
        gatesLinkedRef: null,
        layout: null,
        parent: []
      });
    }

    var MAP_MAX_ZOOM = 2;
    var MAP_ZOOM_STEP = 1.25;
    var MAP_PAN_KEYS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    var mapState = {
      reading: false,
      width: 0,
      height: 0,
      wholeScale: 1,
      readScale: 1,
      base: 1,
      minScale: 1,
      scale: 1,
      fittedWidth: 0,
      opener: null,
      suppressClick: false
    };
    var lastPointer = '';

    function hideMapTooltip() {
      document.dispatchEvent(new CustomEvent('rn-hide-inline-tooltip'));
    }

    function ensureStageMounted(s) {
      var st = stages[s];
      if (!st) return;
      if (!st.rendered) {
        st.tree.innerHTML = '<svg class="roadmap-ltree-edges" aria-hidden="true"></svg>' + nodesHtml(s);
        st.svg = st.tree.firstChild;
        st.nodes = st.tree.querySelectorAll('.roadmap-ltree-node');
        st.rendered = true;
      }
      if (st.layout && st.placedLayout !== st.layout) {
        placeRoadmapLtreeNodes(st.tree, st.nodes, st.layout);
        st.placedLayout = st.layout;
      }
      if (st.gatesLinkedRef !== latestLinked && latestLinked !== null) {
        renderGates(s, s - 1, 'in', '前置', latestLinked);
        renderGates(s, s + 1, 'out', '通往', latestLinked);
        st.gatesLinkedRef = latestLinked;
      }
    }

    function applyLayout(s, linked) {
      var st = stages[s];
      var lay = layoutRoadmapLearningStage(columns[s].items, linked);
      st.layout = lay;
      st.parent = lay.parent;
      st.centered = false;
      if (st.rendered) {
        placeRoadmapLtreeNodes(st.tree, st.nodes, lay);
        st.placedLayout = lay;
      }
      if (mapBuilt && ovTrees[s] && ovNodes.length) {
        placeRoadmapLtreeNodes(
          ovTrees[s],
          Array.prototype.slice.call(ovNodes, offsets[s], offsets[s] + columns[s].items.length),
          lay
        );
      }
    }

    // 全局总览：各阶段框内的树边 + 相邻阶段互链（阶段框上下排开，互链从上一阶段节点底边接到下一阶段节点顶边）
    function drawOverview() {
      var screenMatrix = ovSvg.getScreenCTM();
      if (!screenMatrix) return;
      // 节点边框在视口坐标里，转换回 SVG 坐标以抵消弹窗入场动画与画布缩放。
      var screenToSvg = screenMatrix.inverse();
      var point = ovSvg.createSVGPoint();
      var anchors = Array.from(ovNodes, function (node) {
        var rect = node.getBoundingClientRect();
        point.x = rect.left + rect.width / 2;
        point.y = rect.top;
        var top = point.matrixTransform(screenToSvg);
        point.y = rect.bottom;
        return { top: top, bottom: point.matrixTransform(screenToSvg) };
      });
      var html = '';
      for (var s = 0; s < stages.length; s++) {
        for (var j = 0; j < stages[s].parent.length; j++) {
          if (stages[s].parent[j] < 0) continue;
          var from = offsets[s] + stages[s].parent[j];
          var to = offsets[s] + j;
          html += roadmapLtreeEdgeHtml(anchors[from].bottom, anchors[to].top,
            3.5, 'data-a="' + from + '" data-b="' + to + '"');
        }
      }
      for (var c = 0; c < crossEdges.length; c++) {
        var pair = crossEdges[c];
        var a = anchors[pair[0]].bottom;
        var b = anchors[pair[1]].top;
        var my = ((a.y + b.y) / 2).toFixed(1);
        var d = 'M' + a.x.toFixed(1) + ' ' + a.y.toFixed(1) + 'C' + a.x.toFixed(1) + ' ' + my + ' ' +
          b.x.toFixed(1) + ' ' + my + ' ' + b.x.toFixed(1) + ' ' + b.y.toFixed(1);
        html += '<g class="roadmap-ltree-edge is-cross" data-a="' + pair[0] + '" data-b="' + pair[1] +
          '"><path class="roadmap-ltree-edge-line" d="' + d + '"/></g>';
      }
      ovSvg.innerHTML = html;
    }

    // 画边并同步可拖动状态（节点有最小宽度，放不下就在框内拖动查看）
    function showStage(st) {
      if (!st || !st.rendered) return;
      drawRoadmapLtreeEdges(st);
      syncRoadmapLtreePan(st.tree.parentNode, st);
    }

    function mapAvailableSize() {
      var style = getComputedStyle(mapViewport);
      return {
        w: mapViewport.clientWidth - (parseFloat(style.paddingLeft) || 0) - (parseFloat(style.paddingRight) || 0),
        h: mapViewport.clientHeight - (parseFloat(style.paddingTop) || 0) - (parseFloat(style.paddingBottom) || 0)
      };
    }

    function setMapScale(scale) {
      mapState.scale = scale;
      mapCanvas.style.transform = scale === 1 ? 'none' : 'scale(' + scale + ')';
      mapSizer.style.width = Math.ceil(mapState.width * scale) + 'px';
      mapSizer.style.height = Math.ceil(mapState.height * scale) + 'px';
      mapLevel.textContent = Math.round(scale * 100) + '%';
      mapZoomOut.disabled = scale <= mapState.minScale + 0.001;
      mapZoomIn.disabled = scale >= MAP_MAX_ZOOM - 0.001;
    }

    function clampMapScale(scale) {
      return Math.max(mapState.minScale, Math.min(MAP_MAX_ZOOM, scale));
    }

    function keepMapPoint(x, y, clientX, clientY) {
      var frame = mapCanvas.getBoundingClientRect();
      mapViewport.scrollLeft += frame.left + x * mapState.scale - clientX;
      mapViewport.scrollTop += frame.top + y * mapState.scale - clientY;
    }

    function zoomMapTo(scale, clientX, clientY) {
      scale = clampMapScale(scale);
      if (Math.abs(scale - mapState.scale) < 0.0005) return;
      if (clientX == null) {
        var box = mapViewport.getBoundingClientRect();
        clientX = box.left + box.width / 2;
        clientY = box.top + box.height / 2;
      }
      var frame = mapCanvas.getBoundingClientRect();
      var x = (clientX - frame.left) / mapState.scale;
      var y = (clientY - frame.top) / mapState.scale;
      hideMapTooltip();
      setMapScale(scale);
      keepMapPoint(x, y, clientX, clientY);
    }

    function resetMapView() {
      hideMapTooltip();
      setMapScale(mapState.base);
      mapViewport.scrollTop = 0;
      mapViewport.scrollLeft = 0;
    }

    function applyMapLayout() {
      mapState.base = mapState.reading ? mapState.readScale : mapState.wholeScale;
      mapLayoutBtn.hidden = mapState.wholeScale >= 0.98;
      mapLayoutBtn.setAttribute('aria-pressed', String(mapState.reading));
      mapLayoutBtn.textContent = mapState.reading ? '缩小看全貌' : '放大阅读';
      mapEl.classList.toggle('is-reading', mapState.reading);
      hideMapTooltip();
      clearAllTraces();
      setMapScale(mapState.base);
      mapViewport.scrollTop = 0;
      mapViewport.scrollLeft = 0;
    }

    function fitMap() {
      if (!mapBuilt) return;
      var avail = mapAvailableSize();
      if (avail.w <= 0 || avail.h <= 0) return;
      mapCanvas.style.transform = 'none';
      mapSizer.style.width = '';
      mapSizer.style.height = '';
      mapState.width = mapCanvas.offsetWidth;
      mapState.height = mapCanvas.offsetHeight;
      if (!mapState.width || !mapState.height) return;
      drawOverview();
      mapState.wholeScale = Math.min(1, avail.w / mapState.width, avail.h / mapState.height);
      mapState.readScale = Math.min(1, avail.w / mapState.width);
      mapState.minScale = Math.min(mapState.wholeScale, mapState.readScale, 1);
      mapState.fittedWidth = window.innerWidth;
      applyMapLayout();
    }

    function buildOverviewMap() {
      if (mapBuilt) return;
      var mapParts = [
        '<div class="roadmap-ltree-map-panel">',
          '<div class="roadmap-ltree-map-bar">',
            '<h2 id="roadmap-ltree-map-title" class="roadmap-ltree-map-title">',
              '<span>全局总览</span>',
              '<span class="roadmap-ltree-map-count">' + total + ' 个节点 · ' + columns.length + ' 个阶段</span>',
            '</h2>',
            '<div class="roadmap-ltree-map-legend">',
              '<p>实线为阶段内互链，虚线为相邻阶段互链。悬停节点（触屏上点一下）点亮树链与相邻互链；点阶段名切到该阶段。</p>',
              '<p class="roadmap-ltree-map-hint roadmap-ltree-map-hint--mouse">拖动或滚轮平移；Ctrl / ⌘ + 滚轮、触控板捏合或 + / − 键缩放，0 键复位。</p>',
              '<p class="roadmap-ltree-map-hint roadmap-ltree-map-hint--touch">单指拖动平移，双指捏合缩放；点节点弹出详情浮窗，再点浮窗内链接进入。</p>',
            '</div>',
            '<div class="roadmap-ltree-map-controls" role="group" aria-label="缩放">',
              '<button type="button" class="roadmap-ltree-map-btn roadmap-ltree-map-zoom-out" aria-label="缩小" title="缩小 (-)">',
                '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true" focusable="false"><path d="M3.5 8h9"/></svg>',
              '</button>',
              '<output class="roadmap-ltree-map-level" aria-live="polite">100%</output>',
              '<button type="button" class="roadmap-ltree-map-btn roadmap-ltree-map-zoom-in" aria-label="放大" title="放大 (+)">',
                '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true" focusable="false"><path d="M8 3.5v9M3.5 8h9"/></svg>',
              '</button>',
              '<button type="button" class="roadmap-ltree-map-btn roadmap-ltree-map-reset" aria-label="复位（0 键）" title="复位（0 键）">',
                '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/></svg>',
              '</button>',
              '<button type="button" class="roadmap-ltree-map-btn roadmap-ltree-map-layout">放大阅读</button>',
            '</div>',
            '<button type="button" class="roadmap-ltree-map-close" data-map-close aria-label="关闭" title="关闭 (Esc)">',
              '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true" focusable="false"><path d="M4 4l8 8M12 4l-8 8"/></svg>',
            '</button>',
          '</div>',
          '<div class="roadmap-ltree-map-viewport" tabindex="0" role="group" aria-label="全局总览图：方向键平移，+ / − 缩放，0 键复位">',
            '<div class="roadmap-ltree-map-sizer">',
              '<div class="roadmap-ltree-map-canvas">',
                '<div class="roadmap-ltree-ov">',
                  '<svg class="roadmap-ltree-edges" aria-hidden="true"></svg>'
      ];
      for (var o = 0; o < columns.length; o++) {
        mapParts.push(
          '<div class="roadmap-ltree-ov-stage" role="group" aria-label="' + escapeHtml(marks[o] + ' ' + columns[o].title) + '">' +
            '<button type="button" class="roadmap-ltree-ov-head" data-stage="' + o + '">' + markHtml(o) +
            '<span class="roadmap-ltree-ov-title">' + escapeHtml(columns[o].title) + '</span></button>' +
            '<div class="roadmap-ltree-tree">' + nodesHtml(o) + '</div></div>'
        );
      }
      mapParts.push('</div></div></div></div></div>');
      mapEl.innerHTML = mapParts.join('');
      mapPanel = mapEl.querySelector('.roadmap-ltree-map-panel');
      mapViewport = mapEl.querySelector('.roadmap-ltree-map-viewport');
      mapSizer = mapEl.querySelector('.roadmap-ltree-map-sizer');
      mapCanvas = mapEl.querySelector('.roadmap-ltree-map-canvas');
      mapClose = mapEl.querySelector('.roadmap-ltree-map-close');
      mapZoomIn = mapEl.querySelector('.roadmap-ltree-map-zoom-in');
      mapZoomOut = mapEl.querySelector('.roadmap-ltree-map-zoom-out');
      mapReset = mapEl.querySelector('.roadmap-ltree-map-reset');
      mapLevel = mapEl.querySelector('.roadmap-ltree-map-level');
      mapLayoutBtn = mapEl.querySelector('.roadmap-ltree-map-layout');
      ov = mapCanvas.querySelector('.roadmap-ltree-ov');
      ovSvg = ov.firstChild;
      ovNodes = ov.querySelectorAll('.roadmap-ltree-node');
      ovTrees = ov.querySelectorAll('.roadmap-ltree-tree');
      mapBuilt = true;

      for (var os = 0; os < stages.length; os++) {
        if (stages[os].layout) {
          placeRoadmapLtreeNodes(
            ovTrees[os],
            Array.prototype.slice.call(ovNodes, offsets[os], offsets[os] + columns[os].items.length),
            stages[os].layout
          );
        }
      }

      ov.addEventListener('mouseover', onHover);
      ov.addEventListener('focusin', onHover);
      ov.addEventListener('mouseleave', clearAllTraces);
      mapZoomIn.addEventListener('click', function () { zoomMapTo(mapState.scale * MAP_ZOOM_STEP); });
      mapZoomOut.addEventListener('click', function () { zoomMapTo(mapState.scale / MAP_ZOOM_STEP); });
      mapReset.addEventListener('click', resetMapView);
      mapLayoutBtn.addEventListener('click', function () {
        mapState.reading = !mapState.reading;
        applyMapLayout();
      });
      mapViewport.addEventListener('scroll', hideMapTooltip, { passive: true });
      mapPanel.addEventListener('keydown', function (ev) {
        if (ev.key === 'Tab' || ev.ctrlKey || ev.metaKey || ev.altKey) return;
        var key = ev.key;
        if (key === '+' || key === '=') {
          zoomMapTo(mapState.scale * MAP_ZOOM_STEP);
        } else if (key === '-' || key === '_') {
          zoomMapTo(mapState.scale / MAP_ZOOM_STEP);
        } else if (key === '0') {
          resetMapView();
        } else if (MAP_PAN_KEYS[key] && mapViewport.contains(ev.target)) {
          var step = ev.shiftKey ? 240 : 60;
          mapViewport.scrollLeft += MAP_PAN_KEYS[key][0] * step;
          mapViewport.scrollTop += MAP_PAN_KEYS[key][1] * step;
        } else {
          return;
        }
        ev.preventDefault();
      });

      (function bindMapPanZoom() {
        var drag = null;
        var pinch = null;
        var gesture = null;

        mapViewport.addEventListener('pointerdown', function (ev) {
          if (ev.pointerType === 'touch' || ev.button !== 0) return;
          drag = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, left: mapViewport.scrollLeft, top: mapViewport.scrollTop, moved: false };
        });
        mapViewport.addEventListener('pointermove', function (ev) {
          if (!drag || ev.pointerId !== drag.id) return;
          var dx = ev.clientX - drag.x;
          var dy = ev.clientY - drag.y;
          if (!drag.moved) {
            if (Math.abs(dx) + Math.abs(dy) < 5) return;
            drag.moved = true;
            if (mapViewport.setPointerCapture) mapViewport.setPointerCapture(ev.pointerId);
            mapViewport.classList.add('is-dragging');
            hideMapTooltip();
            clearAllTraces();
          }
          if (window.getSelection) window.getSelection().removeAllRanges();
          mapViewport.scrollLeft = drag.left - dx;
          mapViewport.scrollTop = drag.top - dy;
        });
        function endDrag(ev) {
          if (!drag || ev.pointerId !== drag.id) return;
          if (drag.moved) {
            mapState.suppressClick = true;
            setTimeout(function () { mapState.suppressClick = false; }, 0);
            mapViewport.classList.remove('is-dragging');
          }
          drag = null;
        }
        mapViewport.addEventListener('pointerup', endDrag);
        mapViewport.addEventListener('pointercancel', endDrag);

        function touchCenter(touches) {
          var a = touches[0];
          var b = touches[1];
          return {
            x: (a.clientX + b.clientX) / 2,
            y: (a.clientY + b.clientY) / 2,
            d: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)
          };
        }
        mapViewport.addEventListener('touchstart', function (ev) {
          if (ev.touches.length !== 2) return;
          var c = touchCenter(ev.touches);
          var frame = mapCanvas.getBoundingClientRect();
          pinch = { d: c.d, scale: mapState.scale, x: (c.x - frame.left) / mapState.scale, y: (c.y - frame.top) / mapState.scale };
          hideMapTooltip();
          clearAllTraces();
        }, { passive: true });
        mapViewport.addEventListener('touchmove', function (ev) {
          if (!pinch || ev.touches.length !== 2 || pinch.d < 1) return;
          ev.preventDefault();
          var c = touchCenter(ev.touches);
          setMapScale(clampMapScale(pinch.scale * c.d / pinch.d));
          keepMapPoint(pinch.x, pinch.y, c.x, c.y);
        }, { passive: false });
        function endPinch(ev) {
          if (ev.touches.length < 2) pinch = null;
        }
        mapViewport.addEventListener('touchend', endPinch);
        mapViewport.addEventListener('touchcancel', endPinch);

        mapViewport.addEventListener('wheel', function (ev) {
          if (!ev.ctrlKey && !ev.metaKey) return;
          ev.preventDefault();
          var delta = ev.deltaY;
          if (ev.deltaMode === 1) delta *= 16;
          else if (ev.deltaMode === 2) delta *= mapViewport.clientHeight;
          zoomMapTo(mapState.scale * Math.exp(-delta * 0.002), ev.clientX, ev.clientY);
        }, { passive: false });

        mapEl.addEventListener('gesturestart', function (ev) {
          ev.preventDefault();
          gesture = pinch ? null : { scale: mapState.scale };
        });
        mapEl.addEventListener('gesturechange', function (ev) {
          ev.preventDefault();
          if (gesture && !pinch) zoomMapTo(gesture.scale * ev.scale, ev.clientX, ev.clientY);
        });
        mapEl.addEventListener('gestureend', function (ev) {
          ev.preventDefault();
          gesture = null;
        });
      })();
    }

    function restoreMapTooltip() {
      if (!tooltipHome || !tooltipHome.parent) return;
      var tooltipNode = document.getElementById('detail-inline-link-tooltip');
      if (tooltipNode && tooltipNode.parentNode === mapEl) {
        if (tooltipHome.nextSibling && tooltipHome.nextSibling.parentNode === tooltipHome.parent) {
          tooltipHome.parent.insertBefore(tooltipNode, tooltipHome.nextSibling);
        } else {
          tooltipHome.parent.appendChild(tooltipNode);
        }
      }
      tooltipHome = null;
    }

    function openMap() {
      buildOverviewMap();
      mapState.opener = document.activeElement;
      mapState.reading = false;
      var tooltipNode = document.getElementById('detail-inline-link-tooltip');
      if (tooltipNode && tooltipNode.parentNode !== mapEl) {
        tooltipHome = { parent: tooltipNode.parentNode, nextSibling: tooltipNode.nextSibling };
        mapEl.appendChild(tooltipNode);
      }
      mapEl.hidden = false;
      if (!mapEl.open) {
        if (typeof mapEl.showModal === 'function') {
          mapEl.showModal();
        } else {
          mapEl.setAttribute('open', '');
        }
      }
      mapOpenActive = true;
      hideMapTooltip();
      fitMap();
      mapClose.focus();
    }

    function cleanupMapOnClose() {
      if (!mapOpenActive) return;
      mapOpenActive = false;
      var keepFocus = Boolean(mapState.keepFocusOnClose);
      mapState.keepFocusOnClose = false;
      hideMapTooltip();
      clearAllTraces();
      restoreMapTooltip();
      if (!keepFocus && typeof mapEl.showModal !== 'function' && mapState.opener && typeof mapState.opener.focus === 'function') {
        mapState.opener.focus();
      }
      hideClosedDialog(mapEl);
    }

    function closeMap(keepFocus) {
      if (!mapEl.open) return;
      mapState.keepFocusOnClose = Boolean(keepFocus);
      if (typeof mapEl.close === 'function') {
        mapEl.close();
      } else {
        mapEl.removeAttribute('open');
        cleanupMapOnClose();
      }
    }

    function select(stage) {
      hideMapTooltip();
      clearAllTraces();
      for (var t = 0; t < tabs.length; t++) {
        tabs[t].setAttribute('aria-pressed', String(t === stage));
      }
      // 窄屏阶段栏是横向滚动的一排编号：把选中的滚到中间（宽屏不滚动，赋值无效果）
      if (tabs[stage]) rail.scrollLeft = tabs[stage].offsetLeft - (rail.clientWidth - tabs[stage].offsetWidth) / 2;
      ensureStageMounted(stage);
      for (var i = 0; i < stages.length; i++) {
        stages[i].panel.hidden = i !== stage;
        if (i === stage) showStage(stages[i]);
      }
    }

    // 悬停节点：点亮它在树里的上下游链与它连着的前置 / 通往；悬停标签：点亮它连着的本阶段节点
    function trace(st, litNodes, isLitGate) {
      traceRoadmapLtree(st, litNodes);
      var gates = st.panel.querySelectorAll('.roadmap-ltree-gate');
      for (var g = 0; g < gates.length; g++) gates[g].classList.toggle('is-path', isLitGate(gates[g]));
    }

    // 全局总览悬停 / 触屏点按：点亮所在阶段的树链，以及与它直接互链的相邻阶段节点
    function traceOverview(s, k) {
      if (!mapBuilt || !ov) return;
      var g = offsets[s] + k;
      var lit = {};
      var chain = roadmapLtreeChain(stages[s].parent, k);
      for (var c in chain) lit[offsets[s] + Number(c)] = true;
      for (var x = 0; x < crossEdges.length; x++) {
        if (crossEdges[x][0] === g) lit[crossEdges[x][1]] = true;
        if (crossEdges[x][1] === g) lit[crossEdges[x][0]] = true;
      }
      ov.classList.add('is-tracing');
      for (var n = 0; n < ovNodes.length; n++) ovNodes[n].classList.toggle('is-path', !!lit[n]);
      var edges = ovSvg.children;
      for (var e = 0; e < edges.length; e++) {
        var a = Number(edges[e].getAttribute('data-a'));
        var b = Number(edges[e].getAttribute('data-b'));
        var on = edges[e].classList.contains('is-cross') ? a === g || b === g : !!(chain[a - offsets[s]] && chain[b - offsets[s]]);
        edges[e].classList.toggle('is-path', on);
      }
    }

    function clearAllTraces() {
      var scopes = ov ? [root, ov] : [root];
      scopes.forEach(function (scope) {
        var lit = scope.querySelectorAll('.is-tracing, .is-path');
        for (var i = 0; i < lit.length; i++) lit[i].classList.remove('is-tracing', 'is-path');
        scope.classList.remove('is-tracing');
      });
    }

    function onHover(ev) {
      if (lastPointer === 'touch' || isMobilePointerDevice()) return;
      var node = ev.target.closest ? ev.target.closest('.roadmap-ltree-node') : null;
      var panel = ev.target.closest ? ev.target.closest('.roadmap-ltree-panel') : null;
      var gate = panel ? ev.target.closest('.roadmap-ltree-gate') : null;
      clearAllTraces();
      if (node && !panel) {
        traceOverview(Number(node.getAttribute('data-stage')), Number(node.getAttribute('data-node')));
      } else if (node) {
        var st = stages[Number(node.getAttribute('data-stage'))];
        var k = Number(node.getAttribute('data-node'));
        trace(st, roadmapLtreeChain(st.parent, k), function (g) {
          return (' ' + g.getAttribute('data-links') + ' ').indexOf(' ' + k + ' ') !== -1;
        });
      } else if (gate) {
        var links = gate.getAttribute('data-links').split(' ');
        var lit = {};
        for (var l = 0; l < links.length; l++) lit[links[l]] = true;
        trace(stages[Number(panel.getAttribute('data-stage'))], lit, function (g) { return g === gate; });
      }
    }

    root.addEventListener('click', function (ev) {
      var btn = ev.target.closest
        ? ev.target.closest('.roadmap-ltree-tab, .roadmap-ltree-gate')
        : null;
      if (!btn) {
        var nodeEl = ev.target.closest ? ev.target.closest('.roadmap-ltree-node') : null;
        if (nodeEl && isKnowledgeMapTouchTap(ev, getPreviewHoverTip(), function () {
          return getPreviewLastPointerType() || lastPointer;
        })) {
          var nodeStage = stages[Number(nodeEl.getAttribute('data-stage'))];
          var nodeIdx = Number(nodeEl.getAttribute('data-node'));
          if (nodeStage) {
            clearAllTraces();
            trace(nodeStage, roadmapLtreeChain(nodeStage.parent, nodeIdx), function (g) {
              return (' ' + g.getAttribute('data-links') + ' ').indexOf(' ' + nodeIdx + ' ') !== -1;
            });
          }
        }
        return;
      }
      var stage = Number(btn.getAttribute('data-stage'));
      select(stage);
      if (!btn.classList.contains('roadmap-ltree-gate')) return;
      var target = stages[stage].nodes[Number(btn.getAttribute('data-node'))];
      target.classList.remove('is-flash');
      void target.offsetWidth; // 重新触发动画
      target.classList.add('is-flash');
      target.scrollIntoView({ block: 'nearest', inline: 'center' });
    });
    root.addEventListener('mouseover', onHover);
    root.addEventListener('focusin', onHover);
    root.addEventListener('mouseleave', clearAllTraces);
    overviewBtn.addEventListener('click', openMap);

    // 拖动平移之后松手，不当成一次点击（不打开详情、不切阶段）
    mapEl.addEventListener('click', function (ev) {
      if (!mapState.suppressClick) return;
      mapState.suppressClick = false;
      ev.preventDefault();
      ev.stopPropagation();
    }, true);
    mapEl.addEventListener('click', function (ev) {
      var tooltipNode = document.getElementById('detail-inline-link-tooltip');
      if (tooltipNode && tooltipNode.contains(ev.target)) return;
      if (ev.target.closest && ev.target.closest('[data-map-close]')) {
        closeMap();
        return;
      }
      if (!('closedBy' in mapEl) && ev.target === mapEl) {
        closeMap();
        return;
      }
      var ovHead = ev.target.closest ? ev.target.closest('.roadmap-ltree-ov-head') : null;
      if (ovHead) {
        var stage = Number(ovHead.getAttribute('data-stage'));
        closeMap(true);
        select(stage);
        if (tabs[stage] && typeof tabs[stage].focus === 'function') tabs[stage].focus();
        return;
      }
      var ovNode = ev.target.closest ? ev.target.closest('.roadmap-ltree-node') : null;
      if (ovNode) {
        if (isKnowledgeMapTouchTap(ev, getPreviewHoverTip(), function () {
          return getPreviewLastPointerType() || lastPointer;
        })) {
          clearAllTraces();
          traceOverview(Number(ovNode.getAttribute('data-stage')), Number(ovNode.getAttribute('data-node')));
        }
        return;
      }
      clearAllTraces();
      hideMapTooltip();
    });
    var disconnectMapCloseObserver = observeModalDialogClose(mapEl, cleanupMapOnClose);

    function onDocPointerDown(ev) {
      lastPointer = ev.pointerType || '';
      if (ev.pointerType !== 'touch') return;
      var tooltipNode = document.getElementById('detail-inline-link-tooltip');
      if ((tooltipNode && tooltipNode.contains(ev.target)) || (ev.target.closest && ev.target.closest('.roadmap-ltree-node'))) return;
      clearAllTraces();
    }
    function onDocTouchStart() {
      lastPointer = 'touch';
    }
    function onDocPointerMove(ev) {
      if (ev.pointerType && ev.pointerType !== 'touch') lastPointer = ev.pointerType;
    }
    function onTooltipDismissed() {
      clearAllTraces();
    }
    var refitQueued = false;
    function onWinResize() {
      if (refitQueued || !mapEl.open) return;
      refitQueued = true;
      requestAnimationFrame(function () {
        refitQueued = false;
        var widthChanged = window.innerWidth !== mapState.fittedWidth;
        var untouched = mapState.scale === mapState.base && !mapViewport.scrollLeft && !mapViewport.scrollTop;
        if (widthChanged || untouched) fitMap();
      });
    }
    document.addEventListener('pointerdown', onDocPointerDown, true);
    document.addEventListener('touchstart', onDocTouchStart, { capture: true, passive: true });
    document.addEventListener('pointermove', onDocPointerMove, true);
    document.addEventListener('rn-inline-tooltip-dismissed', onTooltipDismissed);
    window.addEventListener('resize', onWinResize);
    mapEl._destroy = function () {
      disconnectMapCloseObserver();
      restoreMapTooltip();
      mapOpenActive = false;
      if (mapEl.open && typeof mapEl.close === 'function') mapEl.close();
      document.removeEventListener('pointerdown', onDocPointerDown, true);
      document.removeEventListener('touchstart', onDocTouchStart, true);
      document.removeEventListener('pointermove', onDocPointerMove, true);
      document.removeEventListener('rn-inline-tooltip-dismissed', onTooltipDismissed);
      window.removeEventListener('resize', onWinResize);
      if (resize && typeof resize.disconnect === 'function') resize.disconnect();
    };

    for (var st0 = 0; st0 < stages.length; st0++) applyLayout(st0, latestLinked);
    select(0);
    var resize = new ResizeObserver(function (entries) {
      for (var i = 0; i < entries.length; i++) {
        var stAttr = entries[i].target.parentNode && entries[i].target.parentNode.parentNode
          ? entries[i].target.parentNode.parentNode.getAttribute('data-stage')
          : null;
        var stIdx = stAttr !== null ? Number(stAttr) : -1;
        if (stIdx >= 0 && stages[stIdx] && stages[stIdx].rendered && !stages[stIdx].panel.hidden) {
          showStage(stages[stIdx]);
        }
      }
    });
    for (var ro = 0; ro < stages.length; ro++) {
      resize.observe(stages[ro].tree);
      bindRoadmapLtreeMousePan(stages[ro].tree.parentNode);
    }

    ensureLinkGraphData().then(function (gd) {
      var wanted = {};
      for (var c = 0; c < columns.length; c++) {
        for (var w = 0; w < columns[c].items.length; w++) wanted[columns[c].items[w]] = true;
      }
      var linked = roadmapLtreeLinkedPairs(gd, wanted);
      latestLinked = linked;
      crossEdges = [];
      var treeEdges = 0;
      for (var s2 = 0; s2 < stages.length; s2++) {
        applyLayout(s2, linked);
        for (var pj = 0; pj < stages[s2].parent.length; pj++) if (stages[s2].parent[pj] >= 0) treeEdges++;
        if (stages[s2].rendered) {
          renderGates(s2, s2 - 1, 'in', '前置', linked);
          renderGates(s2, s2 + 1, 'out', '通往', linked);
          stages[s2].gatesLinkedRef = linked;
        }
        if (s2 === 0) continue;
        var prev = columns[s2 - 1].items;
        var cur = columns[s2].items;
        for (var pi = 0; pi < prev.length; pi++) {
          for (var ci = 0; ci < cur.length; ci++) {
            if (linked[prev[pi] + '|' + cur[ci]]) crossEdges.push([offsets[s2 - 1] + pi, offsets[s2] + ci]);
          }
        }
      }
      for (var v = 0; v < stages.length; v++) if (!stages[v].panel.hidden) showStage(stages[v]);
      if (mapBuilt && !mapEl.hidden) fitMap();
      if (metaEl && treeEdges) {
        metaEl.textContent += ' · ' + treeEdges + ' 条阶段内连线';
        metaEl.title = '箭头：同一阶段内两节点有站内互链，方向为路线列表里的先后；前置 / 通往：与相邻阶段互链的节点';
      }
    }).catch(function () {
      // 取不到图谱只是没有连线与前置 / 通往，阶段栏与节点照常可用
    });

    function renderGates(s, other, dir, label, linked) {
      if (other < 0 || other >= columns.length) return;
      var mine = columns[s].items;
      var theirs = columns[other].items;
      var html = '';
      for (var o = 0; o < theirs.length; o++) {
        if (mine.indexOf(theirs[o]) !== -1) continue; // 同一页两个阶段都列了：树里已有，不再当标签
        var links = [];
        for (var i = 0; i < mine.length; i++) if (linked[theirs[o] + '|' + mine[i]]) links.push(i);
        if (!links.length) continue;
        var page = detailPages[theirs[o]] || {};
        html += '<button type="button" class="roadmap-ltree-gate" data-stage="' + other + '" data-node="' + o +
          '" data-links="' + links.join(' ') + '" title="' + escapeHtml(page.title || theirs[o]) + '">' +
          markHtml(other) + '<span class="roadmap-ltree-gate-name">' +
          escapeHtml(roadmapLtreeShortLabel(page, theirs[o])) + '</span></button>';
      }
      if (!html) return;
      var el = stages[s].panel.querySelector('.roadmap-ltree-gates[data-dir="' + dir + '"]');
      el.innerHTML = '<span class="roadmap-ltree-gates-label">' + label + '</span>' + html;
      el.hidden = false;
    }
  }

  function renderDetailMath(container) {
    if (!containerHasMath(container)) return Promise.resolve();
    return ensureKatexLoaded().then(function () {
      if (typeof window.renderMathInElement !== 'function') return;
      window.renderMathInElement(container, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '\\[', right: '\\]', display: true },
          { left: '\\(', right: '\\)', display: false }
        ],
        ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option'],
        ignoredClasses: ['mermaid'],
        throwOnError: false
      });
    }).catch(function (error) {
      console.warn('KaTeX 组件加载失败：', error);
    });
  }

  function slugifyHeading(text) {
    const normalized = String(text || '')
      .toLowerCase()
      .replace(/<[^>]+>/g, '')
      .replace(/[^\p{Letter}\p{Number}\s-]+/gu, ' ')
      .trim()
      .replace(/\s+/g, '-');
    return normalized || 'section';
  }

  function collectMarkdownHeadings(markdown) {
    const source = String(markdown || '').replace(/\r\n/g, '\n').trim();
    if (!source) return [];
    const counts = {};
    const lines = source.split('\n');
    const results = [];
    // ⚡ Bolt Optimization: Replace .map().filter(Boolean) with a standard for loop
    // Expected impact: Eliminates intermediate array allocations and closure overhead during heading extraction, reducing memory pressure and GC pauses when parsing large markdown documents.
    for (var i = 0; i < lines.length; i++) {
      const match = lines[i].trim().match(/^(#{2,4})\s+(.*)$/);
      if (!match) continue;
      const text = match[2].trim();
      const baseSlug = slugifyHeading(text);
      counts[baseSlug] = (counts[baseSlug] || 0) + 1;
      results.push({
        level: Math.min(match[1].length, 4),
        text: text,
        slug: counts[baseSlug] === 1 ? baseSlug : baseSlug + '-' + counts[baseSlug]
      });
    }
    return results;
  }

  /** 去掉 h3/h4 标题里自带的「1. 」式小节编号，避免与嵌套 <ol> 序号叠成「6. 1. …」。 */
  function stripTocHeadingNumberPrefix(text, level) {
    const raw = String(text || '');
    if (level < 3 || !/^\d+\.\s+/.test(raw)) return raw;
    return raw.replace(/^\d+\.\s+/, '');
  }

  function buildDetailTocTree(headings) {
    const root = { children: [] };
    const stack = [{ node: root, level: 1 }];
    headings.forEach(function (heading) {
      const node = { heading: heading, children: [] };
      while (stack.length > 1 && stack[stack.length - 1].level >= heading.level) {
        stack.pop();
      }
      stack[stack.length - 1].node.children.push(node);
      stack.push({ node: node, level: heading.level });
    });
    return root.children;
  }

  function renderTocHeadingLabel(text, markdownContext) {
    return renderInlineMarkdown(String(text || ''), markdownContext || {});
  }

  function tocHeadingLabelHasInnerLink(labelHtml) {
    return /<a\s/i.test(String(labelHtml || ''));
  }

  function renderDetailTocList(nodes, markdownContext) {
    if (!Array.isArray(nodes) || !nodes.length) return '';
    const context = markdownContext || {};

    // ⚡ Bolt Optimization: Replace .map().join('') with a standard for loop and string concatenation
    // Expected impact: Eliminates intermediate array allocations and closure overhead, reducing memory pressure.
    let html = '<ol>';
    for (let i = 0; i < nodes.length; i++) {
      const node = nodes[i];
      const heading = node.heading;
      const labelHtml = renderTocHeadingLabel(
        stripTocHeadingNumberPrefix(heading.text, heading.level),
        context
      );
      const slugAttr = escapeHtml(heading.slug);
      const levelClass = 'toc-level-' + escapeHtml(heading.level);
      let entryHtml;
      if (tocHeadingLabelHasInnerLink(labelHtml)) {
        entryHtml = '<span class="toc-entry" data-href="#' + slugAttr + '" role="link" tabindex="0">' + labelHtml + '</span>';
      } else {
        entryHtml = '<a href="#' + slugAttr + '">' + labelHtml + '</a>';
      }
      html += '<li class="' + levelClass + '">' + entryHtml + renderDetailTocList(node.children, context) + '</li>';
    }
    html += '</ol>';
    return html;
  }

  function renderDetailToc(container, headings, markdownContext) {
    if (!container) return;
    if (!Array.isArray(headings) || !headings.length) {
      container.innerHTML = '<p class="data-meta">当前正文较短，暂不生成目录。</p>';
      removeLoadingState(container);
      return;
    }

    setSafeMarkdownHtml(container, renderDetailTocList(buildDetailTocTree(headings), markdownContext));
    removeLoadingState(container);
  }

  function bindDetailTocEntryNavigation(tocContainer) {
    if (!tocContainer || tocContainer.dataset.tocEntryNavBound === '1') return;
    tocContainer.dataset.tocEntryNavBound = '1';
    function decodeFragment(raw) {
      if (!raw) return '';
      try {
        return decodeURIComponent(raw);
      } catch {
        return raw;
      }
    }
    tocContainer.addEventListener('click', function (event) {
      const innerLink = event.target.closest('a[href]');
      if (innerLink) {
        const href = innerLink.getAttribute('href') || '';
        if (!href || href.charAt(0) !== '#') return;
        const targetId = decodeFragment(href.slice(1));
        const linkTarget = targetId ? document.getElementById(targetId) : null;
        if (linkTarget) {
          expandAncestorDetails(linkTarget);
          const currentHash = decodeFragment(window.location.hash.replace(/^#/, ''));
          if (currentHash === targetId) {
            event.preventDefault();
            if (typeof linkTarget.scrollIntoView === 'function') {
              linkTarget.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
            notifyTocSpyScrollSync();
          }
        }
        return;
      }
      const entry = event.target.closest('.toc-entry[data-href]');
      if (!entry) return;
      const sectionHref = entry.getAttribute('data-href') || '';
      if (!sectionHref || sectionHref.charAt(0) !== '#') return;
      event.preventDefault();
      const targetId = decodeFragment(sectionHref.slice(1));
      const target = targetId ? document.getElementById(targetId) : null;
      if (target) {
        expandAncestorDetails(target);
        if (typeof target.scrollIntoView === 'function') {
          target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }
      history.replaceState({}, '', sectionHref);
      notifyTocSpyScrollSync();
    });
    tocContainer.addEventListener('keydown', function (event) {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      const entry = event.target.closest('.toc-entry[data-href]');
      if (!entry || event.target.closest('a[href]')) return;
      event.preventDefault();
      entry.click();
    });
  }

  function enhanceDetailHeadings(container) {
    if (!container) return;
    Array.from(container.querySelectorAll('h2[id], h3[id], h4[id]')).forEach(function (heading) {
      if (heading.querySelector('.heading-anchor-link')) return;
      heading.classList.add('detail-heading');
      const anchorLink = document.createElement('button');
      anchorLink.type = 'button';
      anchorLink.className = 'heading-anchor-link';
      anchorLink.setAttribute('class', 'heading-anchor-link');
      anchorLink.setAttribute('aria-label', '复制当前标题链接');
      anchorLink.setAttribute('title', '复制当前标题链接');
      anchorLink.innerHTML = '#';
      anchorLink.addEventListener('click', function () {
        const headingUrl = window.location.origin + window.location.pathname + window.location.search + '#' + heading.id;
        if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
          navigator.clipboard.writeText(headingUrl).catch(function () {});
        }
        history.replaceState({}, '', '#' + heading.id);
        anchorLink.classList.add('copied');
        anchorLink.textContent = '已复制';
        window.setTimeout(function () {
          anchorLink.classList.remove('copied');
          anchorLink.textContent = '#';
        }, 1200);
      });
      heading.appendChild(anchorLink);
    });
  }

  function bindDetailTocSpy(container, tocContainer) {
    if (!container || !tocContainer) return;
    bindDetailTocEntryNavigation(tocContainer);
    const headings = Array.from(container.querySelectorAll('h2[id], h3[id], h4[id]'));
    const navItems = Array.from(tocContainer.querySelectorAll('a[href^="#"], .toc-entry[data-href]'));
    if (!headings.length || !navItems.length) return;

    let lastActiveHref = '';
    let lastActiveEl = null;
    const navByHref = Object.create(null);
    for (var nj = 0; nj < navItems.length; nj++) {
      const nh = navItems[nj].getAttribute('href') || navItems[nj].getAttribute('data-href') || '';
      if (nh) navByHref[nh] = navItems[nj];
    }

    function scrollTocActiveIntoView(activeItem) {
      if (!activeItem || typeof activeItem.scrollIntoView !== 'function') return;
      activeItem.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'auto' });
    }

    function updateActiveTocLink() {
      let activeId = headings[0].id;
      for (var i = 0; i < headings.length; i++) {
        if (headings[i].getBoundingClientRect().top <= 140) activeId = headings[i].id;
        else if (i > 0) break;
      }
      const activeHref = '#' + activeId;
      if (activeHref === lastActiveHref) return;
      if (lastActiveEl) lastActiveEl.classList.remove('active');
      const nextEl = navByHref[activeHref] || null;
      if (nextEl) nextEl.classList.add('active');
      lastActiveEl = nextEl;
      lastActiveHref = activeHref;
      scrollTocActiveIntoView(nextEl);
    }

    let tocTicking = false;
    window.addEventListener('scroll', function() {
      if (!tocTicking) {
        window.requestAnimationFrame(function() {
          updateActiveTocLink();
          tocTicking = false;
        });
        tocTicking = true;
      }
    }, { passive: true });
    window.addEventListener('hashchange', updateActiveTocLink);
    if (typeof window.requestAnimationFrame === 'function') {
      window.requestAnimationFrame(updateActiveTocLink);
    } else {
      updateActiveTocLink();
    }
  }

  /** 在程序化改变滚动位置后触发一次 TOC spy，避免初始带 hash 时高亮与侧栏滚动不同步。 */
  function notifyTocSpyScrollSync() {
    window.requestAnimationFrame(function () {
      window.dispatchEvent(new Event('scroll'));
    });
  }

  function scrollToDetailHashTarget(container) {
    if (!container) return;
    const rawHash = window.location.hash.replace(/^#/, '');
    if (!rawHash) return;

    let decodedHash;
    try {
      decodedHash = decodeURIComponent(rawHash);
    } catch {
      decodedHash = rawHash;
    }

    const safeHash = typeof window.CSS !== 'undefined' && typeof window.CSS.escape === 'function'
      ? window.CSS.escape(decodedHash)
      : decodedHash.replace(/[^\w-]/g, '\\$&');
    const target = container.querySelector('#' + safeHash);
    if (!target) return;

    Array.from(container.querySelectorAll('.detail-hash-target')).forEach(function (node) {
      node.classList.remove('detail-hash-target');
    });
    target.classList.add('detail-hash-target');
    expandAncestorDetails(target);
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    window.setTimeout(function () {
      target.classList.remove('detail-hash-target');
    }, 1800);
  }

  function normalizeCiteText(str) {
    return String(str || '').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');
  }

  function expandAncestorDetails(el) {
    var cur = el;
    while (cur) {
      if (cur.tagName === 'DETAILS') cur.open = true;
      cur = cur.parentElement;
    }
  }

  function findCitationTargetElement(container, citeRaw, headingRaw) {
    if (!container) return null;
    var citeNorm = normalizeCiteText(citeRaw);
    var headingNorm = normalizeCiteText(headingRaw);
    var blocks = Array.from(container.querySelectorAll('h1, h2, h3, h4, h5, h6, p, li, blockquote, td'));
    if (!blocks.length) return null;

    var matchedHeadingIdx = -1;
    var headingEndIdx = blocks.length;
    if (headingNorm) {
      for (var i = 0; i < blocks.length; i++) {
        if (/^H[1-6]$/.test(blocks[i].tagName)) {
          var hNorm = normalizeCiteText(blocks[i].textContent);
          if (hNorm && (hNorm === headingNorm || hNorm.indexOf(headingNorm) >= 0 || headingNorm.indexOf(hNorm) >= 0)) {
            matchedHeadingIdx = i;
            var hLevel = Number(blocks[i].tagName.slice(1));
            for (var j = i + 1; j < blocks.length; j++) {
              if (/^H[1-6]$/.test(blocks[j].tagName) && Number(blocks[j].tagName.slice(1)) <= hLevel) {
                headingEndIdx = j;
                break;
              }
            }
            break;
          }
        }
      }
    }

    if (citeNorm.length >= 4) {
      var probeShort = citeNorm.slice(0, Math.min(20, citeNorm.length));
      var bigrams = [];
      for (var bi = 0; bi < citeNorm.length - 1; bi++) {
        bigrams.push(citeNorm.slice(bi, bi + 2));
      }

      var bestEl = null;
      var bestScore = 0;
      for (var k = 0; k < blocks.length; k++) {
        var el = blocks[k];
        var txtNorm = normalizeCiteText(el.textContent);
        if (!txtNorm) continue;
        var inSection = matchedHeadingIdx >= 0 && k > matchedHeadingIdx && k < headingEndIdx;
        var score = 0;
        if (txtNorm.indexOf(citeNorm) >= 0) {
          score = 1000;
        } else if (probeShort.length >= 6 && txtNorm.indexOf(probeShort) >= 0) {
          score = 700;
        } else if (bigrams.length > 0) {
          var hits = 0;
          for (var g = 0; g < bigrams.length; g++) {
            if (txtNorm.indexOf(bigrams[g]) >= 0) hits += 1;
          }
          var ratio = hits / bigrams.length;
          if (ratio >= 0.4) score = Math.round(ratio * 500);
        }
        if (score > 0) {
          if (inSection) score += 250;
          if (!/^H[1-6]$/.test(el.tagName)) score += 20;
          if (score > bestScore) {
            bestScore = score;
            bestEl = el;
          }
        }
      }
      if (bestEl) return bestEl;
    }

    if (matchedHeadingIdx >= 0) return blocks[matchedHeadingIdx];
    return null;
  }

  function pulseCitationElement(target, repositionOnly) {
    if (!target) return;
    expandAncestorDetails(target);
    if (typeof target.scrollIntoView === 'function') {
      target.scrollIntoView({ behavior: repositionOnly ? 'auto' : 'smooth', block: 'center' });
    }
    if (repositionOnly) return;
    target.classList.remove('kb-cite-highlight');
    void target.offsetWidth;
    target.classList.add('kb-cite-highlight');
    if (target._kbCiteTimer) {
      window.clearTimeout(target._kbCiteTimer);
    }
    target._kbCiteTimer = window.setTimeout(function () {
      target.classList.remove('kb-cite-highlight');
      target._kbCiteTimer = null;
    }, 2200);
  }

  function scrollToCitationTarget(container, explicitCite, explicitHeading, opts) {
    if (!container) return false;
    var params = new URLSearchParams(window.location.search);
    var citeRaw = explicitCite !== undefined ? explicitCite : (params.get('cite') || '');
    var headingRaw = explicitHeading !== undefined ? explicitHeading : (params.get('cite_h') || '');
    if (!citeRaw && !headingRaw) return false;
    var target = findCitationTargetElement(container, citeRaw, headingRaw);
    if (!target) return false;
    pulseCitationElement(target, Boolean(opts && opts.repositionOnly));
    return true;
  }

  if (typeof window !== 'undefined') {
    window.RNDetailCiteJump = function (citeText, headingText) {
      var container = document.getElementById('detailContent') || document.getElementById('roadmapContent');
      return scrollToCitationTarget(container, citeText || '', headingText || '', { repositionOnly: false });
    };
  }

  /** 正文外的详情页锚点（如 #detail-sources）：异步渲染后需再滚入视口，否则 hash 会落在错误位置。 */
  function scrollDetailPageLayoutHashIntoView(contentEl) {
    const rawHash = window.location.hash.replace(/^#/, '');
    if (!rawHash) return;
    let decodedHash;
    try {
      decodedHash = decodeURIComponent(rawHash);
    } catch {
      decodedHash = rawHash;
    }
    if (!decodedHash) return;
    const safeHash = typeof window.CSS !== 'undefined' && typeof window.CSS.escape === 'function'
      ? window.CSS.escape(decodedHash)
      : decodedHash.replace(/[^\w-]/g, '\\$&');
    const target = document.querySelector('#' + safeHash);
    if (!target) return;
    if (contentEl && contentEl.contains(target)) return;
    target.scrollIntoView({ behavior: 'auto', block: 'start' });
  }

  // ⚡ Bolt Optimization: Hoist regular expressions to avoid recompilation inside the hot markdown parsing loop
  // Expected impact: Eliminates regex recompilation overhead per line in the main markdown render loop, improving text parsing speed.
  const RE_HR = /^(-{3,}|\*{3,}|_{3,})$/;
  const RE_HEADING = /^(#{1,6})\s+(.*)$/;
  const RE_QUOTE = /^>\s?(.*)$/;
  const RE_TASK = /^[-*]\s+\[([ xX])\]\s*(.*)$/;
  const RE_UNORDERED = /^[-*]\s+(.*)$/;
  const RE_ORDERED = /^\d+\.\s+(.*)$/;

  function renderMarkdownContent(markdown, headings, markdownContext) {
    let source = stripYamlFrontmatter(markdown);
    if (!source) {
      return '<p>这篇知识页暂无正文。</p>';
    }

    const baseContext = markdownContext || {};

    // 预扫描引用式链接定义：[ref]: url "title"
    // 抽取后从 source 中移除，并把 ref→{url, title} 注入 context.linkRefs
    const linkRefs = Object.assign({}, baseContext.linkRefs || {});
    const refDefRe = /^[ \t]{0,3}\[([^\]]+)\]:[ \t]+(\S+?)(?:[ \t]+["'(]([^"')]*)["')])?[ \t]*$/gm;
    source = source.replace(refDefRe, function (_, ref, url, title) {
      linkRefs[ref.trim().toLowerCase()] = { url: url, title: title || '' };
      return '';
    });
    const context = Object.assign({}, baseContext, { linkRefs: linkRefs });

    const lines = source.split('\n');
    const blocks = [];
    const headingQueue = Array.isArray(headings) ? headings.slice() : collectMarkdownHeadings(source);
    let paragraphLines = [];
    let listItems = [];
    let quoteLines = [];
    let codeLines = [];
    let codeLang = '';
    let tableLines = [];
    let inCodeBlock = false;
    let htmlBlockLines = [];
    let htmlBlockOpenTag = '';
    const HTML_BLOCK_TAGS = ['div', 'details', 'summary', 'section', 'aside', 'figure', 'figcaption'];

    /** Split leading whitespace indent (spaces=1, tabs=2) from list-marker content. */
    function splitListLine(line) {
      var i = 0;
      var indent = 0;
      while (i < line.length) {
        var ch = line.charAt(i);
        if (ch === ' ') {
          indent += 1;
          i += 1;
        } else if (ch === '\t') {
          indent += 2;
          i += 1;
        } else {
          break;
        }
      }
      var content = line.slice(i);
      if (content.charAt(content.length - 1) === ' ' || content.charAt(content.length - 1) === '\t') {
        content = content.replace(/[ \t]+$/, '');
      }
      return { indent: indent, content: content };
    }

    /** Empty <a id="..."></a> bookmark lines (common in roadmap .md) must bypass paragraph escaping. */
    function parseStandaloneBookmarkAnchor(trimmed) {
      const m = trimmed.match(/^<a\s+id="([\p{L}\p{N}][\p{L}\p{N}_-]*)"\s*>\s*<\/a>$/iu);
      if (!m) return '';
      return '<a id="' + escapeHtml(m[1]) + '"></a>';
    }

    function flushParagraph() {
      if (!paragraphLines.length) return;
      blocks.push('<p>' + renderMathBlocks(renderInlineMarkdown(paragraphLines.join(' '), context)) + '</p>');
      paragraphLines = [];
    }

    function flushList() {
      if (!listItems.length) return;

      function hasTaskAtIndent(start, end, indent) {
        for (var t = start; t < end; t++) {
          var row = listItems[t];
          if (row.indent < indent) break;
          if (row.indent === indent && row.task) return true;
        }
        return false;
      }

      function renderListItemBody(item) {
        var body = renderMathBlocks(renderInlineMarkdown(item.text, context));
        if (item.task) {
          var checkedAttr = item.checked ? ' checked' : '';
          return (
            '<li class="task-list-item"><label><input type="checkbox"' +
            checkedAttr +
            ' disabled aria-readonly="true" /> <span class="task-list-item-body">' +
            body +
            '</span></label>'
          );
        }
        return '<li>' + body;
      }

      /** Render flat indented list items as nested <ul>/<ol> (fixes 关联知识页 / 其它纵深路径). */
      function renderListSlice(start, end, indent) {
        if (start >= end) return '';
        var html = '';
        var i = start;
        while (i < end) {
          var item = listItems[i];
          if (item.indent < indent) break;

          var tag = item.tag === 'ol' ? 'ol' : 'ul';
          var groupStart = i;
          var j = i;
          while (j < end) {
            var it = listItems[j];
            if (it.indent < indent) break;
            if (it.indent === indent && (it.tag === 'ol' ? 'ol' : 'ul') !== tag) break;
            j += 1;
          }

          var taskClass =
            tag === 'ul' && hasTaskAtIndent(groupStart, j, indent) ? ' class="contains-task-list"' : '';
          html += '<' + tag + taskClass + '>';

          var k = groupStart;
          while (k < j) {
            var cur = listItems[k];
            if (cur.indent !== indent) {
              k += 1;
              continue;
            }
            var childStart = k + 1;
            var childEnd = childStart;
            while (childEnd < j && listItems[childEnd].indent > indent) childEnd += 1;
            html += renderListItemBody(cur);
            if (childEnd > childStart) {
              html += renderListSlice(childStart, childEnd, listItems[childStart].indent);
            }
            html += '</li>';
            k = childEnd;
          }

          html += '</' + tag + '>';
          i = j;
        }
        return html;
      }

      blocks.push(renderListSlice(0, listItems.length, listItems[0].indent));
      listItems = [];
    }

    function flushQuote() {
      if (!quoteLines.length) return;

      // ⚡ Bolt Optimization: Replace .map with standard for loop string concatenation
      // Expected impact: Eliminates function closure allocation and invocation overhead in hot text parsing loops.
      let quoteHtml = '<blockquote>';
      for (let i = 0; i < quoteLines.length; i++) {
        quoteHtml += '<p>' + renderMathBlocks(renderInlineMarkdown(quoteLines[i], context)) + '</p>';
      }
      quoteHtml += '</blockquote>';
      blocks.push(quoteHtml);
      quoteLines = [];
    }

    function flushCodeBlock() {
      if (!codeLines.length) return;
      blocks.push(renderCodeBlock(codeLines.join('\n'), codeLang));
      codeLines = [];
      codeLang = '';
    }

    function flushTable() {
      if (!tableLines.length) return;

      let headHtml = '';
      let bodyRows = '';
      for (let i = 0; i < tableLines.length; i++) {
        const row = tableLines[i];
        const isHeader = i === 0;
        const isSeparator = row.replace(/\|/g, '').replace(/-/g, '').replace(/:/g, '').trim().length === 0;
        if (isSeparator) continue;
        const cells = splitMarkdownTableCells(row);
        const tag = isHeader ? 'th' : 'td';

        let rowHtml = '<tr>';
        for (let j = 0; j < cells.length; j++) {
          const openTag = isHeader ? '<' + tag + ' scope="col">' : '<' + tag + '>';
          rowHtml += openTag + renderMathBlocks(renderInlineMarkdown(cells[j], context)) + '</' + tag + '>';
        }
        rowHtml += '</tr>';
        if (isHeader) {
          headHtml = '<thead>' + rowHtml + '</thead>';
        } else {
          bodyRows += rowHtml;
        }
      }

      blocks.push(
        '<div class="table-wrapper">'
        + '<div class="table-scroll" tabindex="0" role="region" aria-label="可滚动数据表格"><table>'
        + headHtml + '<tbody>' + bodyRows + '</tbody>'
        + '</table></div>'
        + '<span class="table-scroll-hint" aria-hidden="true">↔ 左右滑动查看更多</span>'
        + '</div>'
      );
      tableLines = [];
    }

    function flushHtmlBlock() {
      if (!htmlBlockLines.length) return;
      var htmlFragment = convertMermaidFencesInHtmlFragment(htmlBlockLines.join('\n'));
      blocks.push(applyMathBlocksInHtmlFragment(htmlFragment));
      htmlBlockLines = [];
      htmlBlockOpenTag = '';
    }

    function startsHtmlBlock(trimmed) {
      const m = trimmed.match(/^<([a-zA-Z][a-zA-Z0-9]*)(\s|>|\/>)/);
      if (!m) return '';
      const tag = m[1].toLowerCase();
      return HTML_BLOCK_TAGS.indexOf(tag) >= 0 ? tag : '';
    }

  for (let idx = 0; idx < lines.length; idx++) {
    const line = lines[idx];
      const trimmed = line.trim();

      if (trimmed.startsWith('```')) {
        if (htmlBlockOpenTag) {
          htmlBlockLines.push(line);
        continue;
        }
        if (inCodeBlock) {
          flushCodeBlock();
          inCodeBlock = false;
        } else {
          flushParagraph();
          flushList();
          flushQuote();
          flushTable();
          flushHtmlBlock();
          inCodeBlock = true;
          codeLang = normalizeCodeLang(trimmed.replace(/^```+/, '').trim().split(/\s+/)[0] || '');
        }
      continue;
      }

      if (inCodeBlock) {
        codeLines.push(line);
      continue;
      }

      if (htmlBlockOpenTag) {
        htmlBlockLines.push(line);
        const closeRe = new RegExp('</' + htmlBlockOpenTag + '\\s*>', 'i');
        if (closeRe.test(line)) {
          flushHtmlBlock();
        }
      continue;
      }

      const htmlOpenTag = startsHtmlBlock(trimmed);
      if (htmlOpenTag) {
        flushParagraph();
        flushList();
        flushQuote();
        flushTable();
        htmlBlockOpenTag = htmlOpenTag;
        htmlBlockLines.push(line);
        const selfClose = new RegExp('</' + htmlOpenTag + '\\s*>\\s*$', 'i').test(trimmed) ||
                          /\/>\s*$/.test(trimmed);
        if (selfClose) {
          flushHtmlBlock();
        }
      continue;
      }

      if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
        flushParagraph();
        flushList();
        flushQuote();
        tableLines.push(trimmed);
      continue;
      }

      if (tableLines.length) flushTable();

      if (!trimmed) {
        flushParagraph();
        flushList();
        flushQuote();
      continue;
      }

    if (RE_HR.test(trimmed)) {
        flushParagraph();
        flushList();
        flushQuote();
        flushTable();
        blocks.push('<hr>');
      continue;
      }

    const headingMatch = trimmed.match(RE_HEADING);
      if (headingMatch) {
        flushParagraph();
        flushList();
        flushQuote();
        const level = Math.min(headingMatch[1].length, 6);
        const text = headingMatch[2].trim();
        const headingMeta = level >= 2 && headingQueue.length ? headingQueue.shift() : null;
        const headingId = headingMeta ? headingMeta.slug : slugifyHeading(text);
        blocks.push('<h' + level + ' id="' + escapeHtml(headingId) + '">' + renderMathBlocks(renderInlineMarkdown(text, context)) + '</h' + level + '>');
      continue;
      }

    const quoteMatch = trimmed.match(RE_QUOTE);
      if (quoteMatch) {
        flushParagraph();
        flushList();
        quoteLines.push(quoteMatch[1]);
      continue;
      }

    const listLine = splitListLine(line);
    const taskMatch = listLine.content.match(RE_TASK);
      if (taskMatch) {
        flushParagraph();
        flushQuote();
        listItems.push({
          task: true,
          checked: String(taskMatch[1] || '').trim().toLowerCase() === 'x',
          text: String(taskMatch[2] || '').trim(),
          indent: listLine.indent,
          tag: 'ul'
        });
      continue;
      }

    const unorderedMatch = listLine.content.match(RE_UNORDERED);
      if (unorderedMatch) {
        flushParagraph();
        flushQuote();
        listItems.push({
          task: false,
          checked: false,
          text: unorderedMatch[1],
          indent: listLine.indent,
          tag: 'ul'
        });
      continue;
      }

    const orderedMatch = listLine.content.match(RE_ORDERED);
      if (orderedMatch) {
        flushParagraph();
        flushQuote();
        listItems.push({
          task: false,
          checked: false,
          text: orderedMatch[1],
          indent: listLine.indent,
          tag: 'ol'
        });
      continue;
      }

      flushList();
      flushQuote();
      const bookmarkAnchorHtml = parseStandaloneBookmarkAnchor(trimmed);
      if (bookmarkAnchorHtml) {
        flushParagraph();
        blocks.push(bookmarkAnchorHtml);
      continue;
      }
      paragraphLines.push(trimmed);
  }

    if (inCodeBlock) flushCodeBlock();
    flushParagraph();
    flushList();
    flushQuote();
    flushTable();
    flushHtmlBlock();

    return blocks.join('');
  }

  function renderChipList(container, items, options) {
    if (!container) return;
    const renderItem = (options && options.renderItem) || function (item) {
      return '<span class="data-chip">' + escapeHtml(item) + '</span>';
    };
    if (!Array.isArray(items) || !items.length) {
      container.innerHTML = '<p class="data-meta">暂无数据</p>';
      removeLoadingState(container);
      return;
    }
    var html = '';
    for (var i = 0; i < items.length; i++) {
      html += renderItem(items[i]);
    }
    container.innerHTML = html;
    removeLoadingState(container);
  }

  // V22 P3：详情页「关联项按社区分布」小条形图。
  // 社区来自 exports/link-graph.json（按 schema/topics.json 主题派生 + 邻居投票），
  // 节点 id 即各详情页相对路径；暂无社区划分的关联项统一桶为「未分类」。
  var _detailCommunityIndex = null;
  var _detailCommunityIndexPromise = null;

  // 开源标记与节点类型直接取 link-graph.json 的节点（与 hub-rankings.json 同一生成脚本、同一口径），
  // 详情页不必再为这两个字段多下载 2.7 MB 的全站榜单。
  function buildNodeAttributeIndex(nodes) {
    var pathToHasRepo = new Map();
    var detailIdToHasRepo = new Map();
    var pathToNodeType = new Map();
    var detailIdToNodeType = new Map();
    var list = Array.isArray(nodes) ? nodes : [];
    for (var ni = 0; ni < list.length; ni++) {
      var node = list[ni];
      if (!node) continue;
      if (node.id) {
        if (node.has_repo) pathToHasRepo.set(node.id, true);
        if (node.type) pathToNodeType.set(node.id, node.type);
      }
      if (node.detail_id) {
        if (node.has_repo) detailIdToHasRepo.set(node.detail_id, true);
        if (node.type) detailIdToNodeType.set(node.detail_id, node.type);
      }
    }
    return {
      pathToHasRepo: pathToHasRepo,
      detailIdToHasRepo: detailIdToHasRepo,
      pathToNodeType: pathToNodeType,
      detailIdToNodeType: detailIdToNodeType
    };
  }

  // 详情页的社区/路线/机构徽标、局部图谱与「近期关联更新」共用同一份 link-graph.json：
  // 同 URL 只请求并解析一次（原先 5 处各自 fetch + JSON.parse）。失败时清空 Promise，
  // 下次调用可重新请求。返回的是共享只读数据：需要力布局的调用方必须先复制节点，
  // 不能就地写 x/y/vx/vy 等模拟状态。
  var _linkGraphData = null;
  var _linkGraphPromise = null;
  var _linkGraphSummariesLoaded = false;
  var _linkGraphSummariesPromise = null;

  // link-graph.json 的边是节点下标对 [i, j]（scripts/generate_link_graph.py 写出，
  // 比重复两个完整路径小 10 倍）；读入后还原成 {source, target}，各消费方不感知格式。
  // 旧格式（对象边）原样返回，兼容尚未刷新的缓存与测试夹具。
  function expandLinkGraph(data) {
    if (!data || !Array.isArray(data.nodes) || !Array.isArray(data.edges)) return data;
    var edges = data.edges;
    if (!edges.length || !Array.isArray(edges[0])) return data;
    var ids = data.nodes.map(function (n) { return n ? n.id : undefined; });
    var out = [];
    for (var i = 0; i < edges.length; i++) {
      var source = ids[edges[i][0]];
      var target = ids[edges[i][1]];
      if (source === undefined || target === undefined) continue;
      out.push({ source: source, target: target });
    }
    data.edges = out;
    return data;
  }

  function ensureLinkGraphData() {
    if (_linkGraphData) return Promise.resolve(_linkGraphData);
    if (_linkGraphPromise) return _linkGraphPromise;
    // 摘要拆在 link-graph-summaries.json，默认不随通用图谱加载，仅在调用方需要图谱节点摘要时按需拉取
    _linkGraphPromise = fetch('exports/link-graph.json')
      .then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
      })
      .then(function (raw) {
        var data = expandLinkGraph(raw);
        if (typeof window !== 'undefined' && window.RNGraphTooltip && window.RNGraphTooltip.setGraphData) {
          window.RNGraphTooltip.setGraphData(data);
        }
        _linkGraphData = data;
        _linkGraphPromise = null;
        return _linkGraphData;
      })
      .catch(function (error) {
        _linkGraphPromise = null;
        throw error;
      });
    return _linkGraphPromise;
  }

  function ensureLinkGraphSummaries() {
    if (_linkGraphData && _linkGraphSummariesLoaded) return Promise.resolve(_linkGraphData);
    if (_linkGraphSummariesPromise) return _linkGraphSummariesPromise;
    _linkGraphSummariesPromise = Promise.all([
      ensureLinkGraphData(),
      fetch('exports/link-graph-summaries.json', { priority: 'low' })
        .then(function (r) { return r.ok ? r.json() : null; })
        .catch(function () { return null; })
    ])
      .then(function (results) {
        var data = results[0];
        var summaries = results[1];
        if (data && Array.isArray(data.nodes) && Array.isArray(summaries) && summaries.length === data.nodes.length) {
          for (var i = 0; i < data.nodes.length; i++) {
            if (data.nodes[i]) data.nodes[i].summary = summaries[i] || '';
          }
          _linkGraphSummariesLoaded = true;
        }
        _linkGraphSummariesPromise = null;
        return data;
      })
      .catch(function (error) {
        _linkGraphSummariesPromise = null;
        throw error;
      });
    return _linkGraphSummariesPromise;
  }

  function ensureDetailCommunityIndex() {
    if (_detailCommunityIndex) return Promise.resolve(_detailCommunityIndex);
    if (_detailCommunityIndexPromise) return _detailCommunityIndexPromise;
    _detailCommunityIndexPromise = ensureLinkGraphData().then(function (data) {
      var pathToCommunity = new Map();
      var nodes = data && data.nodes ? data.nodes : [];
      for (var ni = 0; ni < nodes.length; ni++) {
        var node = nodes[ni];
        if (node && node.id && node.community) {
          pathToCommunity.set(node.id, node.community);
        }
      }
      var communityLabel = {};
      var communities = data && data.communities ? data.communities : [];
      for (var ci = 0; ci < communities.length; ci++) {
        var c = communities[ci];
        if (c && c.id) communityLabel[c.id] = c.label || c.id;
      }
      var attrIndex = buildNodeAttributeIndex(nodes);
      _detailCommunityIndex = {
        pathToCommunity: pathToCommunity,
        communityLabel: communityLabel,
        pathToHasRepo: attrIndex.pathToHasRepo,
        detailIdToHasRepo: attrIndex.detailIdToHasRepo,
        pathToNodeType: attrIndex.pathToNodeType,
        detailIdToNodeType: attrIndex.detailIdToNodeType
      };
      _detailCommunityIndexPromise = null;
      return _detailCommunityIndex;
    }).catch(function () {
      _detailCommunityIndex = null;
      _detailCommunityIndexPromise = null;
      return {
        pathToCommunity: new Map(),
        communityLabel: {},
        pathToHasRepo: new Map(),
        detailIdToHasRepo: new Map(),
        pathToNodeType: new Map(),
        detailIdToNodeType: new Map()
      };
    });
    return _detailCommunityIndexPromise;
  }
  if (typeof window !== 'undefined') {
    window.RNCommunityIndex = { ensure: ensureDetailCommunityIndex };
  }

  // 首页 mini-graph.js 与搜索区的社区下拉原先各自 fetch 一份 link-graph.json，
  // 一次打开首页要下载两遍 9 MB；统一走上面的共享加载器。
  if (typeof window !== 'undefined') {
    window.RNLinkGraph = { ensure: ensureLinkGraphData, ensureSummaries: ensureLinkGraphSummaries };
    // graph.html / star-history.html 自行 fetch 时也用同一套还原逻辑
    window.RNExportFormats = { expandLinkGraph: expandLinkGraph, expandWikiActivity: expandWikiActivity };
  }

  // 与 scripts/utils/community_labels.community_short_label 对齐：
  // 「中文（English） 社区」→「中文」
  function shortenCommunityLabel(label) {
    if (!label) return '未分类';
    var base = String(label).replace(/\s*社区\s*$/, '').trim();
    if (!base) return '未分类';
    var head = base.split('（', 1)[0].trim();
    return head || base;
  }

  function resolvePageDisplayType(page, detailId, communityIndex) {
    if (communityIndex && detailId && communityIndex.detailIdToNodeType) {
      var byId = communityIndex.detailIdToNodeType.get(detailId);
      if (byId) return byId;
    }
    var path = (page && page.path) || '';
    if (communityIndex && path && communityIndex.pathToNodeType) {
      var byPath = communityIndex.pathToNodeType.get(path);
      if (byPath) return byPath;
    }
    var inferred = roadmapKmapNodeType(page, detailId);
    if (inferred) return inferred;
    var coarse = (page && page.type) || '';
    if (coarse === 'entity_page') return 'entity';
    if (coarse === 'roadmap_page') return 'roadmap_page';
    if (coarse === 'reference_page') return 'reference_page';
    if (coarse === 'tech_map_node') return 'tech_map_node';
    if (coarse === 'wiki_page') return 'wiki_page';
    return coarse;
  }

  function buildCompactPageRowMeta(page, detailId, communityIndex) {
    var safePage = page || {};
    var communityLabel = safePage.community_label || '';
    var path = safePage.path || '';
    var hasRepo = !!safePage.has_repo;
    if (communityIndex && path) {
      var cid = communityIndex.pathToCommunity.get(path);
      if (cid && communityIndex.communityLabel[cid]) {
        communityLabel = communityIndex.communityLabel[cid];
      }
      if (!hasRepo && communityIndex.pathToHasRepo && communityIndex.pathToHasRepo.get(path)) {
        hasRepo = true;
      }
    }
    if (communityIndex && !hasRepo && detailId && communityIndex.detailIdToHasRepo) {
      hasRepo = !!communityIndex.detailIdToHasRepo.get(detailId);
    }
    return {
      id: detailId,
      detail_id: detailId,
      type: resolvePageDisplayType(safePage, detailId, communityIndex),
      title: buildInternalLinkTitle(detailId, safePage),
      community_label: communityLabel,
      has_repo: hasRepo,
      health_score: safePage.health_score,
      health_gaps: safePage.health_gaps
    };
  }

  function renderRelatedCommunityDistribution(wrapperEl, ids, detailPages) {
    if (!wrapperEl) return;
    var barsEl = document.getElementById('detailRelatedCommunityDistBars');
    var metaEl = document.getElementById('detailRelatedCommunityDistMeta');
    var validIds = Array.isArray(ids) ? ids.filter(function (id) { return id && detailPages[id]; }) : [];
    if (!validIds.length || !barsEl) {
      wrapperEl.hidden = true;
      removeLoadingState(wrapperEl);
      return;
    }
    ensureDetailCommunityIndex().then(function (idx) {
      var pathToCommunity = idx.pathToCommunity;
      var communityLabel = idx.communityLabel;
      var counts = {};
      var labelByKey = {};
      for (var i = 0; i < validIds.length; i++) {
        var page = detailPages[validIds[i]] || {};
        var path = page.path || '';
        var cid = pathToCommunity.get(path) || '__unbinned__';
        counts[cid] = (counts[cid] || 0) + 1;
        if (!labelByKey[cid]) {
          labelByKey[cid] = cid === '__unbinned__' ? '未分类' : shortenCommunityLabel(communityLabel[cid] || cid);
        }
      }
      var countsKeys = Object.keys(counts);
      var entries = [];
      for (var ci = 0; ci < countsKeys.length; ci++) {
        var key = countsKeys[ci];
        entries.push({ key: key, label: labelByKey[key], count: counts[key] });
      }
      entries.sort(function (a, b) {
        if (a.key === '__unbinned__' && b.key !== '__unbinned__') return 1;
        if (b.key === '__unbinned__' && a.key !== '__unbinned__') return -1;
        if (b.count !== a.count) return b.count - a.count;
        return a.label.localeCompare(b.label);
      });
      var maxCount = entries.reduce(function (m, e) { return e.count > m ? e.count : m; }, 0) || 1;

      // ⚡ Bolt Optimization: Replace .map().join('') with string concatenation in for loop
      // Expected impact: Eliminates closure creation and array allocation during layout generation.
      var barsHtml = '';
      for (var ei = 0; ei < entries.length; ei++) {
        var entry = entries[ei];
        var pct = Math.max(6, Math.round((entry.count / maxCount) * 100));
        var safeLabel = escapeHtml(entry.label);
        barsHtml += [
          '<div class="related-community-bar-row" title="' + safeLabel + '">',
          '  <span class="related-community-bar-label">' + safeLabel + '</span>',
          '  <span class="related-community-bar-track" aria-hidden="true">',
          '    <span class="related-community-bar-fill" style="width:' + pct + '%"></span>',
          '  </span>',
          '  <span class="related-community-bar-count">' + entry.count + '</span>',
          '</div>'
        ].join('');
      }
      barsEl.innerHTML = barsHtml;

      if (metaEl) {
        metaEl.textContent = '共 ' + validIds.length + ' 项 · ' + entries.length + ' 个社区';
      }
      wrapperEl.hidden = false;
      removeLoadingState(wrapperEl);
    });
  }

  function buildInternalLinkCardMeta(page, id, options) {
    var typeLabel = wikiTypeLabel((page && page.type) || 'detail_page', 'node');
    var extra = options && typeof options.metaExtra === 'function' ? options.metaExtra(id, page) : '';
    return extra ? typeLabel + ' · ' + extra : typeLabel;
  }

  function buildInternalLinkTitle(id, page) {
    return (page && page.title) || id;
  }

  function renderInternalLinks(container, ids, detailPages, options) {
    if (!container) return;
    const emptyText = (options && options.emptyText) || '暂无内部关联项';
    if (!Array.isArray(ids) || !ids.length) {
      if (options && options.compact) {
        renderCompactHubStyleList(container, '', emptyText);
      } else {
        container.innerHTML = '<article class="card"><p>' + escapeHtml(emptyText) + '</p></article>';
        removeLoadingState(container);
      }
      return;
    }

    if (options && options.compact) {
      function renderCompactRows(communityIndex) {
        var compactRows = '';
        for (var ci = 0; ci < ids.length; ci++) {
          var compactId = ids[ci];
          var compactPage = detailPages[compactId] || {};
          var rowMeta = buildCompactPageRowMeta(compactPage, compactId, communityIndex);
          compactRows += renderCompactHubStyleRow(rowMeta, {
            href: compactPage.type === 'roadmap_page' ? roadmapHref(compactId) : detailHref(compactId),
            metaHtml: options.metaExtra ? escapeHtml(options.metaExtra(compactId, compactPage) || '') : '',
            health: true
          });
        }
        renderCompactHubStyleList(container, compactRows, emptyText, { health: true });
      }
      if (options.enrichCommunity !== false) {
        ensureDetailCommunityIndex()
          .then(renderCompactRows)
          .catch(function () { renderCompactRows(null); });
        return;
      }
      renderCompactRows(null);
      return;
    }

    // ⚡ Bolt Optimization: Replace .map().join('') with a standard for loop and string concatenation
    // Expected impact: Eliminates intermediate array allocations and closure overhead, reducing memory pressure.
    let html = '';
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      const page = detailPages[id] || {};
      const href = page.type === 'roadmap_page' ? roadmapHref(id) : detailHref(id);
      const buttonText = page.type === 'roadmap_page' ? '打开路线页' : '打开详情页';
      html += '<article class="card data-card">' +
        '  <div>' +
        '    <h3><a href="' + escapeHtml(href) + '">' + escapeHtml(buildInternalLinkTitle(id, page)) + '</a></h3>' +
        '    <p class="card-meta">' + escapeHtml(buildInternalLinkCardMeta(page, id, options)) + '</p>' +
        '    <p>' + escapeHtml(page.summary || '当前关联项暂无摘要') + '</p>' +
        '  </div>' +
        '  <div class="chip-list">' +
        '    <a class="btn-secondary btn-inline" href="' + escapeHtml(href) + '">' + buttonText + '</a>' +
        '  </div>' +
        '</article>';
    }
    container.innerHTML = html;
    removeLoadingState(container);
  }

  function normalizeSourceLink(entry) {
    if (entry == null) return { label: '', url: '', detail_id: '' };
    if (typeof entry === 'string') {
      return { label: entry, url: entry, detail_id: '' };
    }
    return {
      label: String(entry.label || entry.url || entry.detail_id || ''),
      url: String(entry.url || ''),
      detail_id: String(entry.detail_id || '')
    };
  }

  function sourceLinkHref(entry) {
    var item = normalizeSourceLink(entry);
    if (item.detail_id) return detailHref(item.detail_id);
    if (item.url && isSafeUrl(item.url)) return item.url;
    return '';
  }

  function decodeBasicHtmlEntities(text) {
    return String(text || '')
      .replace(/&lt;/g, '<')
      .replace(/&gt;/g, '>')
      .replace(/&amp;/g, '&')
      .replace(/&quot;/g, '"')
      .replace(/&#39;/g, "'");
  }

  function stripAngleBracketAutolinks(text) {
    var cleaned = String(text || '');
    cleaned = cleaned.replace(/<\s*https?:\/\/[^>\s]+\s*>/gi, '');
    cleaned = cleaned.replace(/([—–\-:：])\s*<\s*(?=$|[；;])/g, '$1');
    cleaned = cleaned.replace(/<\s*$/g, '');
    return cleaned;
  }

  function cleanReferenceLabelText(text) {
    if (!text) return '';
    var cleaned = decodeBasicHtmlEntities(String(text).trim());
    cleaned = cleaned.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
    cleaned = cleaned.replace(/\*\*/g, '');
    cleaned = stripAngleBracketAutolinks(cleaned);
    cleaned = cleaned.replace(/[（(]\s*[）)]/g, '');
    cleaned = cleaned.replace(/[（(]\s*\[source\][^）)]*[）)]/gi, '');
    cleaned = cleaned.replace(/[（(]\s*source\s*[）)]/gi, '');
    cleaned = cleaned.replace(/\s+/g, ' ').trim();
    return cleaned.replace(/^[：:，,。;；—–\-\s]+|[：:，,。;；—–\-\s]+$/g, '');
  }

  function looksLikeRepoPath(text) {
    return /^(?:sources\/|\.\.\/|wiki\/|references\/)/i.test(text) || /\.md$/i.test(text);
  }

  function extractTitleAfterPathPrefix(label) {
    var text = String(label || '');
    var parts = text.split(/\s*[—–-]\s+/);
    if (parts.length >= 2 && looksLikeRepoPath(parts[0])) {
      return parts.slice(1).join(' — ').trim();
    }
    return '';
  }

  function titleFromSourceUrl(url) {
    if (!url) return '';
    try {
      var parsed = new URL(url);
      var base = parsed.pathname.split('/').pop() || '';
      base = base.replace(/\.(md|html?)$/i, '');
      if (!base || /^(source|sources|link|ref)$/i.test(base)) return '';
      return base.replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();
    } catch {
      return '';
    }
  }

  function isGenericSourceLabel(label) {
    return /^(source|sources|link|ref)$/i.test(String(label || '').trim());
  }

  function formatSourceLinkDisplayLabel(item, detailPages) {
    if (!item) return '参考条目';
    if (item.detail_id && detailPages && detailPages[item.detail_id] && detailPages[item.detail_id].title) {
      return detailPages[item.detail_id].title;
    }
    var label = cleanReferenceLabelText(item.label || '');
    var fromPath = extractTitleAfterPathPrefix(label);
    if (fromPath) label = fromPath;
    if (isGenericSourceLabel(label) && item.url) {
      var fromUrl = titleFromSourceUrl(item.url);
      if (fromUrl) label = fromUrl;
    }
    if (!label && item.url) label = titleFromSourceUrl(item.url);
    if (!label) label = item.detail_id || '参考条目';
    if (/^https?:\/\//i.test(label)) label = titleFromSourceUrl(label) || label;
    return label;
  }

  function renderSourceCards(container, links, emptyText, options) {
    if (!container) return;
    if (!Array.isArray(links) || !links.length) {
      if (options && options.compact) {
        renderCompactHubStyleList(container, '', emptyText || '暂无来源链接');
      } else {
        container.innerHTML = '<article class="card"><p>' + escapeHtml(emptyText || '暂无来源链接') + '</p></article>';
        removeLoadingState(container);
      }
      return;
    }

    if (options && options.compact) {
      var compactRows = '';
      var detailPages = (options && options.detailPages) || {};
      var seenSourceHrefs = {};
      for (var si = 0; si < links.length; si++) {
        var entry = links[si];
        var item = normalizeSourceLink(entry);
        var href = sourceLinkHref(entry);
        if (href) {
          if (seenSourceHrefs[href]) continue;
          seenSourceHrefs[href] = true;
        }
        if (isGenericSourceLabel(item.label) && /github\.com\/[^/]+\/[^/]+\/blob\/main\/sources\//i.test(item.url || '')) {
          continue;
        }
        var isExternal = href && /^https?:/i.test(href);
        var typeLabel = item.detail_id ? '站内' : (isExternal ? '外链' : '来源');
        var linkLabel = formatSourceLinkDisplayLabel(item, detailPages);
        var metaHtml = isExternal
          ? '<span title="' + escapeHtml(href) + '">↗</span>'
          : (item.detail_id ? '详情' : '');
        compactRows += renderCompactHubStyleRow({
          id: item.detail_id || item.url || linkLabel,
          detail_id: item.detail_id,
          label: linkLabel
        }, {
          href: href || '',
          typeLabel: typeLabel,
          metaHtml: metaHtml,
          external: isExternal
        });
      }
      renderCompactHubStyleList(container, compactRows, emptyText || '暂无来源链接');
      return;
    }

    // ⚡ Bolt Optimization: Replace .map().join('') with a standard for loop and string concatenation
    // Expected impact: Eliminates intermediate array allocations and closure overhead, reducing memory pressure.
    let html = '';
    for (let i = 0; i < links.length; i++) {
      const entry = links[i];
      const item = normalizeSourceLink(entry);
      const href = sourceLinkHref(entry);
      const isExternal = href && /^https?:/i.test(href);
      const displayLabel = formatSourceLinkDisplayLabel(item, (options && options.detailPages) || {});
      const linkHtml = href
        ? (isExternal
          ? '<a href="' + escapeHtml(href) + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(displayLabel) + '</a>'
          : '<a href="' + escapeHtml(href) + '">' + escapeHtml(displayLabel) + '</a>')
        : '';
      const titleHtml = linkHtml
        ? '<h3>' + linkHtml + '</h3>'
        : '<h3>' + escapeHtml(displayLabel || '参考条目') + '</h3>';
      const metaHtml = href
        ? '<p class="data-submeta detail-source-url" title="' + escapeHtml(href) + '"><code>' + escapeHtml(href) + '</code></p>'
        : '<p class="data-submeta">' + escapeHtml(displayLabel || '') + '</p>';
      html += '<article class="card data-card">' +
        '  <div>' +
        '    ' + titleHtml +
        '    ' + metaHtml +
        '  </div>' +
        '</article>';
    }
    container.innerHTML = html;
    removeLoadingState(container);
  }

  function findRelatedByTags(currentId, currentTags, detailPages, maxResults) {
    if (!Array.isArray(currentTags) || !currentTags.length) return [];
    maxResults = typeof maxResults === 'number' ? maxResults : 5;
    if (maxResults <= 0) return [];
    var tagSet = {};
    for (var t = 0; t < currentTags.length; t++) {
      tagSet[currentTags[t]] = true;
    }

    var top = [];
    for (var id in detailPages) {
      if (!Object.prototype.hasOwnProperty.call(detailPages, id) || id === currentId) continue;
      var page = detailPages[id];
      if (!page) continue;
      var pageTags = page.tags;
      if (!Array.isArray(pageTags)) continue;

      var matchCount = 0;
      for (var j = 0; j < pageTags.length; j++) {
        if (tagSet[pageTags[j]]) matchCount++;
      }
      if (matchCount <= 0) continue;
      if (top.length === maxResults && matchCount < top[maxResults - 1].score) continue;

      var candidate = { id: id, score: matchCount, page: page };
      var candTitle = candidate.page.title || '';
      var pos = top.length;
      while (pos > 0) {
        var prev = top[pos - 1];
        if (prev.score > candidate.score) break;
        if (prev.score === candidate.score && (prev.page.title || '').localeCompare(candTitle) >= 0) break;
        pos -= 1;
      }
      if (pos < maxResults) {
        top.splice(pos, 0, candidate);
        if (top.length > maxResults) top.pop();
      }
    }
    return top;
  }

  function resolveDetailPage(detailId, detailPages) {
    if (!detailId) return null;
    if (Object.prototype.hasOwnProperty.call(detailPages, detailId)) return detailPages[detailId];
    if (detailId.indexOf('wiki-entities-') === 0) {
      return detailPages['entity-' + detailId.slice('wiki-entities-'.length)] || null;
    }
    return null;
  }

  function canonicalRoadmapId(id) {
    var legacyIds = {
      'roadmap-route-a-motion-control': 'roadmap-motion-control',
      'roadmap-if-goal-locomotion-rl': 'roadmap-depth-rl-locomotion',
      'roadmap-if-goal-imitation-learning': 'roadmap-depth-imitation-learning',
      'roadmap-if-goal-safe-control': 'roadmap-depth-safe-control',
      'roadmap-if-goal-contact-manipulation': 'roadmap-depth-contact-manipulation'
    };
    return Object.prototype.hasOwnProperty.call(legacyIds, id) ? legacyIds[id] : id;
  }

  var DETAIL_MINI_TABLEAU10 = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f', '#edc948', '#b07aa1', '#ff9da7', '#9c755f', '#bab0ac'];

  function formatGraphTooltipSummary(raw) {
    if (window.RNGraphTooltip && window.RNGraphTooltip.formatTooltipSummary) {
      return window.RNGraphTooltip.formatTooltipSummary(raw, 100);
    }
    return raw || '';
  }

  function buildGraphNodeTooltipHtml(d, nodeFill, communityLabelMap, pathToId, detailPages) {
    var summary = formatGraphTooltipSummary(d.summary);
    var communityColor = d.community ? nodeFill(d) : '';
    var linkHtml;
    if (d.isCurrent) {
      linkHtml = '<div class="tt-summary">当前页面</div>';
    } else {
      var pid = pathToId[d.id] || d.detail_id;
      var href;
      var linkText;
      if (pid) {
        var roadmapNode = isRoadmapPageId(pid, detailPages, { type: d.type, path: d.id });
        href = roadmapNode ? roadmapHref(pid) : detailHref(pid);
        linkText = roadmapNode ? '打开路线页 →' : '打开详情页 →';
      } else {
        href = 'graph.html?focus=' + encodeURIComponent(d.id);
        linkText = '在完整图谱中查看 →';
      }
      linkHtml = '<a class="tt-link" href="' + escapeHtml(href) + '">' + escapeHtml(linkText) + '</a>';
    }
    if (window.RNGraphTooltip && window.RNGraphTooltip.buildNodeTooltipHtml) {
      return window.RNGraphTooltip.buildNodeTooltipHtml({
        type: d.type || '',
        title: d.label || d.id,
        summary: summary,
        communityColor: communityColor,
        communityLabel: d.community ? communityLabelMap[d.community] : '',
        health: d,
        hasRepo: d.has_repo,
        linkHtml: linkHtml
      });
    }
    return '';
  }

  function setupGraphHoverTooltip(tooltipEl) {
    var pinnedNode = null;
    var activeNode = null;
    var activeHtml = '';

    function detectMobilePointer() {
      if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
      return window.matchMedia('(hover: none) and (pointer: coarse)').matches ||
        window.matchMedia('(hover: none)').matches ||
        window.matchMedia('(pointer: coarse)').matches;
    }

    function applyPosition(ev) {
      if (!tooltipEl || !ev || !Number.isFinite(ev.clientX) || !Number.isFinite(ev.clientY)) return false;
      var x = ev.clientX + 14;
      var y = ev.clientY - 10;
      var tw = tooltipEl.offsetWidth;
      var th = tooltipEl.offsetHeight;
      tooltipEl.style.left = Math.max(12, (x + tw > window.innerWidth - 20 ? x - tw - 28 : x)) + 'px';
      tooltipEl.style.top = Math.max(12, (y + th > window.innerHeight - 20 ? y - th : y)) + 'px';
      tooltipEl.style.transform = '';
      return true;
    }

    function moveTooltip(ev) {
      if (!tooltipEl || tooltipEl.classList.contains('hidden')) return;
      applyPosition(ev);
    }

    function hideTooltip() {
      var wasVisible = Boolean(pinnedNode || (tooltipEl && !tooltipEl.classList.contains('hidden')));
      pinnedNode = null;
      activeNode = null;
      activeHtml = '';
      if (!tooltipEl) return;
      tooltipEl.classList.add('hidden');
      tooltipEl.classList.remove('tt-pinned');
      tooltipEl.style.right = '';
      tooltipEl.style.bottom = '';
      tooltipEl.setAttribute('aria-hidden', 'true');
      if (wasVisible && typeof document !== 'undefined' && typeof document.dispatchEvent === 'function' &&
          typeof window !== 'undefined' && typeof window.CustomEvent === 'function') {
        document.dispatchEvent(new window.CustomEvent('rn-inline-tooltip-dismissed'));
      }
    }

    function showTooltip(ev, d, html, forcePin) {
      if (!tooltipEl) return;
      var shouldPin = Boolean(detectMobilePointer() || forcePin);
      if (shouldPin) {
        if (d != null && activeNode === d && activeHtml === html &&
            !tooltipEl.classList.contains('hidden') && tooltipEl.classList.contains('tt-pinned')) {
          return;
        }
      } else {
        if (!ev || !Number.isFinite(ev.clientX) || !Number.isFinite(ev.clientY)) return;
        // 3D 地形鼠标在同节点内微移时复用已渲染内容，只更新位置
        if (d != null && activeNode === d && activeHtml === html &&
            !tooltipEl.classList.contains('hidden') && !tooltipEl.classList.contains('tt-pinned')) {
          moveTooltip(ev);
          return;
        }
      }
      activeNode = d;
      activeHtml = html;
      tooltipEl.innerHTML = html;
      renderDetailMath(tooltipEl);
      tooltipEl.setAttribute('aria-hidden', 'false');
      tooltipEl.style.width = '';
      tooltipEl.style.transform = '';
      if (shouldPin) {
        tooltipEl.classList.add('tt-pinned');
        tooltipEl.style.left = '';
        tooltipEl.style.top = '';
        tooltipEl.style.right = '20px';
        tooltipEl.style.bottom = '20px';
        tooltipEl.style.bottom = 'calc(20px + env(safe-area-inset-bottom, 0px))';
        pinnedNode = d;
        tooltipEl.classList.remove('hidden');
      } else {
        pinnedNode = null;
        tooltipEl.classList.remove('tt-pinned');
        tooltipEl.style.right = '';
        tooltipEl.style.bottom = '';
        // 先算完合法 left/top 再去除 hidden，避免在默认位置闪现
        if (applyPosition(ev)) tooltipEl.classList.remove('hidden');
      }
    }

    if (tooltipEl && !tooltipEl.dataset.hoverBound) {
      tooltipEl.dataset.hoverBound = '1';
      tooltipEl.addEventListener('click', function (ev) {
        var link = ev.target.closest && ev.target.closest('.tt-link');
        if (!link) return;
        var href = link.getAttribute('href');
        if (!href) return;
        window.location.href = href;
        setTimeout(function () {
          pinnedNode = null;
          hideTooltip();
        }, 100);
      });
    }

    if (tooltipEl && !tooltipEl.dataset.escBound && typeof document !== 'undefined') {
      tooltipEl.dataset.escBound = '1';
      document.addEventListener('keydown', function (ev) {
        if (ev.key === 'Escape' && pinnedNode) {
          hideTooltip();
        }
      });
    }

    function bindBlankDismiss(containerEl, nodeSelector) {
      if (window.RNGraphTooltip && window.RNGraphTooltip.bindBlankDismiss) {
        window.RNGraphTooltip.bindBlankDismiss(containerEl, {
          get isMobile() { return detectMobilePointer() || !!pinnedNode; },
          getPinned: function () { return pinnedNode; },
          clearPin: function () { pinnedNode = null; },
          hide: hideTooltip
        }, { nodeSelector: nodeSelector, tooltipEl: tooltipEl });
      }
    }

    function bindOutsideDismiss(containerEl, dismissRootEl) {
      if (window.RNGraphTooltip && window.RNGraphTooltip.bindOutsideDismiss) {
        window.RNGraphTooltip.bindOutsideDismiss(containerEl, {
          get isMobile() { return detectMobilePointer() || !!pinnedNode; },
          getPinned: function () { return pinnedNode; },
          clearPin: function () { pinnedNode = null; },
          hide: hideTooltip
        }, { tooltipEl: tooltipEl, dismissRootEl: dismissRootEl });
      }
    }

    return {
      get isMobile() { return detectMobilePointer(); },
      show: showTooltip,
      move: moveTooltip,
      hide: hideTooltip,
      getPinned: function () { return pinnedNode; },
      clearPin: function () { pinnedNode = null; },
      bindBlankDismiss: bindBlankDismiss,
      bindOutsideDismiss: bindOutsideDismiss
    };
  }


  function buildPathToDetailIdIndex(detailPages) {
    var idx = {};
    // ⚡ Bolt Optimization: Replace Object.keys().forEach with for...in
    // Expected impact: Eliminates intermediate array allocations of all page IDs and closures, reducing memory overhead and GC pressure when resolving paths.
    for (var id in detailPages) {
      if (Object.prototype.hasOwnProperty.call(detailPages, id)) {
        var p = detailPages[id];
        if (p && p.path) idx[p.path] = id;
      }
    }
    return idx;
  }

  // V23 P3：详情页「最近相关 ingest」时间线。
  // 取 graph-stats.json 的 latest_wiki_nodes 与当前节点的 1-hop 邻居（来自 link-graph.json）的交集，
  // 仅保留最近 30 天内入库的页面（窗口锚定到最新一条 ingest，避免静态站随时间陈化后整段消失），
  // 最多 6 项，按 recency 倒序。空态时整段（含标题）隐藏。
  function renderDetailRecentIngestTimeline(detailPage) {
    var section = document.getElementById('detail-recent-ingest-section');
    var listEl = document.getElementById('detailRecentIngestTimeline');
    if (!section || !listEl) return;
    var currentPath = (detailPage && detailPage.path) || '';
    if (!currentPath) { section.hidden = true; return; }

    Promise.all([
      ensureLinkGraphData(),
      fetch('exports/graph-stats.json').then(function (r) { return r.json(); })
    ]).then(function (res) {
      var gd = res[0];
      var stats = res[1];
      var neighborSet = {};
      (gd.edges || []).forEach(function (e) {
        if (e.source === e.target) return;
        if (e.source === currentPath) neighborSet[e.target] = true;
        else if (e.target === currentPath) neighborSet[e.source] = true;
      });

      var latest = Array.isArray(stats.latest_wiki_nodes) ? stats.latest_wiki_nodes : [];
      var dated = latest.filter(function (n) {
        return n && n.path && n.detail_id && !isNaN(Date.parse(n.recency));
      });
      if (!dated.length) { section.hidden = true; return; }

      // 以最新一条 ingest 作为窗口锚点，30 天回溯。
      var anchor = dated.reduce(function (mx, n) {
        var t = Date.parse(n.recency);
        return t > mx ? t : mx;
      }, 0);
      var WINDOW_MS = 30 * 24 * 60 * 60 * 1000;
      var MAX_ITEMS = 6;

      var items = dated.filter(function (n) {
        if (n.path === currentPath || !neighborSet[n.path]) return false;
        return (anchor - Date.parse(n.recency)) <= WINDOW_MS;
      });
      items.sort(function (a, b) { return String(b.recency).localeCompare(String(a.recency)); });
      if (items.length > MAX_ITEMS) items = items.slice(0, MAX_ITEMS);

      if (!items.length) { section.hidden = true; return; }
      section.hidden = false;
      var ingestRows = '';
      for (var ii = 0; ii < items.length; ii++) {
        ingestRows += renderCompactLatestRow(items[ii]);
      }
      listEl.innerHTML = '<ul class="home-latest-list">' + ingestRows + '</ul>';
    }).catch(function () {
      section.hidden = true;
    });
  }

  function setDetailMetaReadyState(state) {
    if (document.documentElement) {
      document.documentElement.dataset.detailMetaReady = state;
    }
  }

  function renderDetailMetaItemRow(rowId, label, valueHtml) {
    var row = document.getElementById(rowId);
    if (!row) return;
    if (!valueHtml) {
      row.hidden = true;
      row.replaceChildren();
      return;
    }
    row.innerHTML = '<strong>' + escapeHtml(label) + '：</strong>' + valueHtml;
    row.hidden = false;
  }

  function renderDetailMetaType(rowId, type) {
    var typeColors = (window.RNGraphTooltip && window.RNGraphTooltip.GRAPH_NODE_TYPE_COLOR) || ROADMAP_KMAP_TYPE_COLOR;
    var color = typeColors[type] || typeColors[''];
    var badge = '<span class="detail-meta-badge detail-meta-type" style="--type-color:' + escapeHtml(color) + '">' +
      escapeHtml(wikiTypeLabel(type, 'node')) + '</span>';
    renderDetailMetaItemRow(rowId, '页面类型', badge);
  }

  function renderDetailMetaDateBadge(dateStr) {
    if (!dateStr) return '';
    return '<span class="detail-meta-badge detail-meta-date">' + escapeHtml(String(dateStr)) + '</span>';
  }

  function renderDetailMetaSource(detailPage, linkId) {
    var link = document.getElementById(linkId || 'detailContentSourceLink');
    if (!link) return;
    var path = (detailPage && detailPage.path) || '';
    if (!path) {
      link.removeAttribute('href');
      link.hidden = true;
      return;
    }
    link.href = 'https://github.com/ImChong/Robotics_Notebooks/blob/main/' + path;
    link.hidden = false;
  }

  // 路线徽标：复用 graph.html 的命中规则（depth-filters.js）。
  // 详情页标签「所属路线」；路线页元信息标签「路线视图」——功能相同，均跳转 graph.html?depth=。
  function renderMetaDepthBadges(currentPath, rowId, labelText) {
    var depthRowId = rowId || 'detailMetaDepth';
    var rowLabel = labelText || '所属路线';
    var TF = window.RNDepthFilters;
    if (!TF || !currentPath) {
      renderDetailMetaItemRow(depthRowId, rowLabel, '');
      return Promise.resolve();
    }

    return ensureLinkGraphData().then(function (gd) {
      var node = (gd.nodes || []).find(function (n) { return n.id === currentPath; });
      if (!node) { renderDetailMetaItemRow(depthRowId, rowLabel, ''); return; }
      var topics = TF.depthsForNode({
        id: node.id, community: node.community, community_secondary: node.community_secondary
      });
      if (!topics.length) { renderDetailMetaItemRow(depthRowId, rowLabel, ''); return; }

      // ⚡ Bolt Optimization: Replace .map().join('') with string concatenation in for loop
      // Expected impact: Eliminates closure creation and array allocation during layout generation.
      var html = '';
      for (var i = 0; i < topics.length; i++) {
        var key = topics[i];
        var meta = TF.DEPTH_META[key] || { icon: 'tag', label: key };
        // 中英文分别成组：空间不足时在括号前换行，英文连同括号一起保留。
        var labelParts = /^(.+?)([（(][^（）()]+[）)])$/.exec(meta.label);
        var labelHtml = labelParts
          ? '<span>' + escapeHtml(labelParts[1]) + '</span><span>' + escapeHtml(labelParts[2]) + '</span>'
          : escapeHtml(meta.label);
        html += '<a class="detail-meta-badge detail-meta-route-badge" href="graph.html?depth=' + encodeURIComponent(key) +
          '" title="在知识图谱中查看「' + escapeHtml(meta.label) + '」路线视图">' +
          depthIconHtml(key, meta) + '<span class="detail-meta-route-label">' + labelHtml + '</span></a>';
      }

      renderDetailMetaItemRow(depthRowId, rowLabel, html);
    }).catch(function () { renderDetailMetaItemRow(depthRowId, rowLabel, ''); });
  }

  function renderDetailTopicBadges(detailPage) {
    return renderMetaDepthBadges((detailPage && detailPage.path) || '', 'detailMetaDepth');
  }

  // 社区徽标：复用 link-graph.json 的社区划分（主社区 + 可选次社区），rowId 可复用于路线页等。
  function renderMetaCommunityBadge(currentPath, rowId) {
    var communityRowId = rowId || 'detailMetaCommunity';
    if (!currentPath) {
      renderDetailMetaItemRow(communityRowId, '所属社区', '');
      return Promise.resolve();
    }

    return ensureLinkGraphData().then(function (gd) {
      var node = (gd.nodes || []).find(function (n) { return n.id === currentPath; });
      if (!node || !node.community) { renderDetailMetaItemRow(communityRowId, '所属社区', ''); return; }
      var tooltipApi = window.RNGraphTooltip || {};
      var colorMap = tooltipApi.buildCommunityColorMap
        ? tooltipApi.buildCommunityColorMap(gd.communities || [])
        : {};
      var html = '';
      [node.community, node.community_secondary].forEach(function (cid) {
        var community = cid && (gd.communities || []).find(function (c) { return c.id === cid; });
        if (community && tooltipApi.buildCommunityBadgeHtml) {
          html += tooltipApi.buildCommunityBadgeHtml(community.id, community.label, colorMap[community.id] || '');
        }
      });
      renderDetailMetaItemRow(communityRowId, '所属社区', html);
    }).catch(function () { renderDetailMetaItemRow(communityRowId, '所属社区', ''); });
  }

  function renderDetailCommunityBadge(detailPage) {
    return renderMetaCommunityBadge((detailPage && detailPage.path) || '', 'detailMetaCommunity');
  }

  // 机构徽标：复用 link-graph.json 的 institutions 派生，一个节点可属于多个机构。
  function renderMetaInstitutionBadges(currentPath, rowId) {
    var instRowId = rowId || 'detailMetaInstitution';
    if (!currentPath) {
      renderDetailMetaItemRow(instRowId, '所属机构', '');
      return Promise.resolve();
    }
    return ensureLinkGraphData().then(function (gd) {
      var node = (gd.nodes || []).find(function (n) { return n.id === currentPath; });
      var ids = (node && node.institutions) || [];
      if (!ids.length) { renderDetailMetaItemRow(instRowId, '所属机构', ''); return; }
      var labelById = {};
      var insts = gd.institutions || [];
      for (var ii = 0; ii < insts.length; ii++) {
        labelById[insts[ii].id] = insts[ii].label;
      }

      // ⚡ Bolt Optimization: Replace .map().join('') with string concatenation in for loop
      // Expected impact: Eliminates closure creation and array allocation during layout generation.
      var html = '';
      for (var j = 0; j < ids.length; j++) {
        var id = ids[j];
        var label = labelById[id] || id;
        html += '<a class="detail-meta-badge" href="graph.html?institution=' + encodeURIComponent(id) +
          '" title="在知识图谱中查看「' + escapeHtml(label) + '」机构视图">' +
          uiIconHtml('building') + '<span>' + escapeHtml(label) + '</span></a>';
      }

      renderDetailMetaItemRow(instRowId, '所属机构', html);
    }).catch(function () { renderDetailMetaItemRow(instRowId, '所属机构', ''); });
  }

  function renderDetailInstitutionBadges(detailPage) {
    return renderMetaInstitutionBadges((detailPage && detailPage.path) || '', 'detailMetaInstitution');
  }

  function findRoadmapStageHeadingId(stage, contentEl) {
    if (!contentEl || !stage) return '';
    var sid = String(stage.id || '').toLowerCase();
    if (!sid) return '';
    var h2 = Array.from(contentEl.querySelectorAll('h2[id]')).find(function (h) {
      return h.id === sid || h.id.indexOf(sid + '-') === 0;
    });
    return h2 ? h2.id : '';
  }

  /** 阶段已嵌入正文时 #roadmap-flow 会隐藏，需把元信息徽标改指向首个 L 章节。 */
  function syncRoadmapStagesMetaHref(roadmapPage) {
    var link = document.querySelector('#roadmapMetaStages a.detail-meta-badge');
    if (!link || !roadmapPage) return;
    var flowSection = document.getElementById('roadmap-flow');
    if (flowSection && !flowSection.hidden) {
      link.href = '#roadmap-flow';
      link.title = '跳转到阶段速览';
      return;
    }
    var stages = Array.isArray(roadmapPage.stages) ? roadmapPage.stages : [];
    if (!stages.length) return;
    var contentEl = document.getElementById('roadmapContent');
    var targetId = '';
    var targetStage = stages[0];
    var i;
    for (i = 0; i < stages.length; i++) {
      targetId = findRoadmapStageHeadingId(stages[i], contentEl);
      if (targetId) {
        targetStage = stages[i];
        break;
      }
    }
    if (targetId) {
      link.href = '#' + targetId;
      link.title = '跳转到「' + (targetStage.title || targetStage.id || targetId) + '」等学习阶段';
      return;
    }
    link.href = '#roadmap-content';
    link.title = '跳转到路线正文';
  }

  function renderRoadmapMetaPanel(roadmapPage, roadmapId, detailPages) {
    var metaEl = document.getElementById('roadmapMeta');
    var detail = (detailPages && detailPages[roadmapId]) || {};
    var stages = (roadmapPage && roadmapPage.stages) || [];
    var updated =
      (detail && detail.updated) ||
      (roadmapPage && roadmapPage.updated) ||
      '';

    renderDetailMetaItemRow(
      'roadmapMetaUpdated',
      '更新时间',
      updated ? renderDetailMetaDateBadge(updated) : ''
    );
    renderDetailMetaType('roadmapMetaType', 'roadmap_page');

    if (stages.length) {
      var stageLabel = stages.length + ' 个阶段';
      var stagesHtml = '<a class="detail-meta-badge" href="#roadmap-flow" title="跳转到阶段速览">' +
        uiIconHtml('map-route') + '<span>' + escapeHtml(stageLabel) + '</span></a>';
      renderDetailMetaItemRow('roadmapMetaStages', '学习阶段', stagesHtml);
    } else {
      renderDetailMetaItemRow('roadmapMetaStages', '学习阶段', '');
    }
    renderDetailMetaItemRow('roadmapMetaHealth', '路线健康度', renderHealthMetaHtml(detail));
    renderDetailMetaItemRow('roadmapMetaNodeHealth', '节点平均健康度', renderRouteNodeHealthHtml(roadmapPage, detailPages));

    renderDetailMetaItemRow('roadmapMetaCommunity', '所属社区', '');
    renderDetailMetaItemRow('roadmapMetaDepth', '路线视图', '');
    renderDetailMetaItemRow('roadmapMetaInstitution', '所属机构', '');
    if (metaEl) removeLoadingState(metaEl);

    var graphPath = detail.path || (roadmapPage && roadmapPage.path) || '';
    return Promise.all([
      renderMetaCommunityBadge(graphPath, 'roadmapMetaCommunity'),
      renderMetaDepthBadges(graphPath, 'roadmapMetaDepth', '路线视图'),
      renderMetaInstitutionBadges(graphPath, 'roadmapMetaInstitution')
    ]);
  }

  // 详情页「正文内链 ↔ 关联知识图谱迷你图」联动桥：
  // 两侧渲染时机不同（正文同步、迷你图等 link-graph.json），各自注册回调，未就绪的一侧静默跳过。
  var detailLinkBridge = {
    highlightMiniNode: null,
    highlightBodyLink: null,
    graphNodeOf: null
  };

  function detailBridgeHighlightMini(path) {
    if (detailLinkBridge.highlightMiniNode) detailLinkBridge.highlightMiniNode(path || '');
  }

  function detailBridgeHighlightBody(path) {
    if (detailLinkBridge.highlightBodyLink) detailLinkBridge.highlightBodyLink(path || '');
  }

  function buildDetailInlineLinkTooltipHtml(pageId, page) {
    var isRoadmap = page.type === 'roadmap_page';
    var href = isRoadmap ? roadmapHref(pageId) : detailHref(pageId);
    var linkHtml = '<a class="tt-link" href="' + escapeHtml(href) + '">' +
      (isRoadmap ? '打开路线页 →' : '打开详情页 →') + '</a>';
    // 图谱节点类型（concept / task / paper…）比 site-data 的 wiki_page 更细，
    // 取到就用它，保证同一节点在正文浮窗与迷你图浮窗上徽标一致
    var graphNode = detailLinkBridge.graphNodeOf ? detailLinkBridge.graphNodeOf(page.path || '') : null;
    var nodeType = (graphNode && graphNode.type) || roadmapKmapNodeType(page, pageId) || page.type || '';
    if (window.RNGraphTooltip && window.RNGraphTooltip.buildNodeTooltipHtml) {
      return window.RNGraphTooltip.buildNodeTooltipHtml({
        type: nodeType,
        title: page.title || pageId,
        summary: formatGraphTooltipSummary(page.summary),
        communityColor: (graphNode && graphNode.communityColor) || '',
        communityLabel: (graphNode && graphNode.communityLabel) || '',
        health: page,
        hasRepo: page.has_repo,
        linkHtml: linkHtml
      });
    }
    return '';
  }

  function collectInlineLinkPreviewRoots(contentEl) {
    if (!contentEl) return [];
    if (Array.isArray(contentEl)) {
      return contentEl.filter(Boolean);
    }
    return [contentEl];
  }

  function currentPageIdFromLocation() {
    try {
      return decodeURIComponent(new URLSearchParams(window.location.search).get('id') || '');
    } catch (unusedErr) {
      void unusedErr;
      return '';
    }
  }

  // 触屏 / 移动端：路线页知识地图（顶部单阶段、全局总览浮窗及正文阶段小树）节点点按弹出固定浮窗（再点同一节点收起），跳转交给浮窗里的 .tt-link
  function bindKnowledgeMapTapPreview(hoverTip, detailPages, getLastPointerType) {
    var mapIds = ['roadmapKnowledgeMapTree', 'roadmap-ltree-map', 'roadmapContent'];
    var tapRoots = [];
    for (var i = 0; i < mapIds.length; i++) {
      var el = document.getElementById(mapIds[i]);
      if (el && tapRoots.indexOf(el) === -1) tapRoots.push(el);
    }
    if (!tapRoots.length) return;

    function bindTapRoot(mapEl) {
      if (mapEl.dataset.kmapTapPreviewBound === '1') return;
      mapEl.dataset.kmapTapPreviewBound = '1';
      mapEl.addEventListener('click', function (ev) {
        if (ev.defaultPrevented) return;
        var link = ev.target.closest ? ev.target.closest('a.roadmap-ltree-node') : null;
        if (!link) return;
        if (!isKnowledgeMapTouchTap(ev, hoverTip, getLastPointerType)) return;
        var pid = link.dataset.wikiId || extractNodeLinkId(link);
        if (!pid) return;
        var pagesPool = (typeof globalNodeLinkPreviewState !== 'undefined' && globalNodeLinkPreviewState.detailPages) || detailPages;
        var resolved = resolveInlineLinkPage(pid, pagesPool, loadedPageCatalog);
        var pageId = (resolved && resolved.id) || pid;
        var page = (resolved && resolved.page) || (pagesPool && pagesPool[pid]) || {};
        ev.preventDefault();
        if (hoverTip.getPinned() === link) {
          hoverTip.clearPin();
          hoverTip.hide();
          return;
        }
        link.classList.add('detail-inline-link');
        link.dataset.wikiId = pageId;
        if (page.path) link.dataset.wikiPath = page.path;
        hoverTip.show(ev, link, buildDetailInlineLinkTooltipHtml(pageId, page), true);
        ensureLinkGraphData().then(function () {
          if (hoverTip.getPinned() !== link) return;
          hoverTip.show(ev, link, buildDetailInlineLinkTooltipHtml(pageId, page), true);
        }).catch(function () {});
      });
      hoverTip.bindBlankDismiss(mapEl, 'a.roadmap-ltree-node');
    }

    for (var k = 0; k < tapRoots.length; k++) {
      bindTapRoot(tapRoots[k]);
    }
    if (!hoverTip._kmapOutsideDismissBound) {
      hoverTip._kmapOutsideDismissBound = true;
      hoverTip.bindOutsideDismiss({
        contains: function (target) {
          for (var j = 0; j < mapIds.length; j++) {
            var rootEl = document.getElementById(mapIds[j]);
            if (rootEl && rootEl.contains(target)) return true;
          }
          return false;
        }
      }, document.body);
    }
  }

  function ensureInlineLinkTooltipEl() {
    var tooltipEl = document.getElementById('detail-inline-link-tooltip');
    if (!tooltipEl && document.body) {
      tooltipEl = document.createElement('div');
      tooltipEl.id = 'detail-inline-link-tooltip';
      tooltipEl.className = 'graph-hover-tooltip hidden';
      tooltipEl.setAttribute('role', 'tooltip');
      tooltipEl.setAttribute('aria-hidden', 'true');
      document.body.appendChild(tooltipEl);
    }
    return tooltipEl;
  }

  function suppressNativeTitle(el) {
    if (!el) return;
    var nativeTitle = el.getAttribute('title');
    if (!nativeTitle) return;
    if (!el.dataset.nativeTitle) el.dataset.nativeTitle = nativeTitle;
    el.removeAttribute('title');
  }

  function extractNodeLinkId(anchor) {
    if (!anchor || !anchor.getAttribute) return '';
    if (anchor.closest && anchor.closest('.graph-hover-tooltip, #graph-tooltip')) return '';
    var previewId = anchor.getAttribute('data-preview-node-id') || '';
    if (previewId) return previewId;
    var href = anchor.getAttribute('href') || '';
    var matched = /^(?:\.\/)?(?:detail|roadmap)\.html\?id=([^&#]+)/.exec(href);
    if (!matched) return '';
    try {
      return decodeURIComponent(matched[1]);
    } catch (unusedErr) {
      void unusedErr;
      return '';
    }
  }

  function resolveInlineLinkPage(pid, detailPagesOpt, catalogOpt) {
    if (!pid) return null;
    if (detailPagesOpt) {
      var direct = resolveDetailPage(pid, detailPagesOpt);
      if (direct) return { id: direct.id || pid, page: direct };
    }
    var catalog = catalogOpt || loadedPageCatalog;
    if (!catalog || !catalog.pages) return null;
    var pages = catalog.pages;
    var aliases = pages.page_aliases || {};
    var resolvedId = Object.prototype.hasOwnProperty.call(aliases, pid) ? aliases[pid] : pid;
    var detailPages = pages.detail_pages || {};
    var page = resolveDetailPage(resolvedId, detailPages);
    if (!page && pages.roadmap_pages && Object.prototype.hasOwnProperty.call(pages.roadmap_pages, resolvedId)) {
      page = pages.roadmap_pages[resolvedId];
    }
    if (!page) return null;
    return { id: page.id || resolvedId, page: page };
  }

  var globalNodeLinkPreviewState = {
    bound: false,
    hoverTip: null,
    lastPointerType: '',
    detailPages: null,
    activeLink: null,
    lastMouseEvent: null
  };

  function showNodeLinkTooltip(state, link, pageId, page, ev) {
    if (!state || !state.hoverTip || !link || !page) return;
    link.classList.add('detail-inline-link');
    link.dataset.wikiId = pageId;
    if (page.path) link.dataset.wikiPath = page.path;
    state.hoverTip.show(ev, null, buildDetailInlineLinkTooltipHtml(pageId, page));
    // 图谱可能尚未由页面其它组件加载；完成后只刷新仍在悬停的链接。
    ensureLinkGraphData().then(function () {
      if (state.activeLink !== link) return;
      state.hoverTip.show(state.lastMouseEvent || ev, null, buildDetailInlineLinkTooltipHtml(pageId, page));
    }).catch(function () {});
    detailBridgeHighlightMini(page.path || '');
  }

  // 全站本库节点超链接悬停浮窗（主页、详情页各区块、更新记录、榜单、路线页等通用）
  function ensureGlobalNodeLinkPreview(detailPagesOpt) {
    var state = globalNodeLinkPreviewState;
    if (detailPagesOpt) state.detailPages = detailPagesOpt;
    if (state.bound) return state;
    var tooltipEl = ensureInlineLinkTooltipEl();
    if (!tooltipEl) return state;
    state.bound = true;
    state.hoverTip = setupGraphHoverTooltip(tooltipEl);

    document.addEventListener('pointerdown', function (ev) {
      state.lastPointerType = ev.pointerType || '';
    }, true);
    document.addEventListener('touchstart', function () {
      state.lastPointerType = 'touch';
    }, { capture: true, passive: true });
    document.addEventListener('pointermove', function (ev) {
      if (ev.pointerType && ev.pointerType !== 'touch') state.lastPointerType = ev.pointerType;
    }, true);
    document.addEventListener('rn-hide-inline-tooltip', function () {
      state.activeLink = null;
      state.hoverTip.clearPin();
      state.hoverTip.hide();
    });

    document.addEventListener('mouseover', function (ev) {
      if (state.hoverTip.isMobile || state.lastPointerType === 'touch') return;
      var link = ev.target && ev.target.closest ? ev.target.closest('a[href]') : null;
      // 首页纵深入口有自己的本地化说明，避免同时弹出通用节点预览。
      if (link && link.matches('#homeRouteLinks a[data-note]')) return;
      var pid = extractNodeLinkId(link);
      if (!pid) return;
      var currentPageId = currentPageIdFromLocation();
      if (currentPageId && pid === currentPageId) return;
      suppressNativeTitle(link);
      state.activeLink = link;
      state.lastMouseEvent = { clientX: ev.clientX, clientY: ev.clientY };

      var resolved = resolveInlineLinkPage(pid, state.detailPages, loadedPageCatalog);
      if (resolved) {
        showNodeLinkTooltip(state, link, resolved.id, resolved.page, state.lastMouseEvent);
        return;
      }
      ensureSiteCatalog(false).then(function (catalog) {
        if (state.activeLink !== link) return;
        var lazyResolved = resolveInlineLinkPage(pid, state.detailPages, catalog);
        if (!lazyResolved) return;
        showNodeLinkTooltip(state, link, lazyResolved.id, lazyResolved.page, state.lastMouseEvent);
      }).catch(function (unusedErr) {
        void unusedErr;
      });
    });

    document.addEventListener('mousemove', function (ev) {
      if (state.hoverTip.isMobile || state.lastPointerType === 'touch' || !state.activeLink) return;
      var link = ev.target && ev.target.closest ? ev.target.closest('a[href]') : null;
      if (link === state.activeLink) {
        state.lastMouseEvent = { clientX: ev.clientX, clientY: ev.clientY };
        state.hoverTip.move(ev);
      }
    });

    document.addEventListener('mouseout', function (ev) {
      if (!state.activeLink) return;
      var link = ev.target && ev.target.closest ? ev.target.closest('a[href]') : null;
      if (link !== state.activeLink) return;
      if (ev.relatedTarget && link.contains(ev.relatedTarget)) return;
      state.activeLink = null;
      state.hoverTip.hide();
      detailBridgeHighlightMini('');
    });

    return state;
  }

  // 正文 / 路线页本库内链标记与双向联动：悬停浮窗本身已由全站事件委托接管
  function setupDetailInlineLinkPreview(contentEl, detailPages) {
    var state = ensureGlobalNodeLinkPreview(detailPages);
    var roots = collectInlineLinkPreviewRoots(contentEl);
    if (!roots.length) return;
    var currentPageId = currentPageIdFromLocation();
    var marked = [];
    for (var r = 0; r < roots.length; r++) {
      var anchors = roots[r].querySelectorAll('a[href^="detail.html?id="], a[href^="roadmap.html?id="]');
      for (var i = 0; i < anchors.length; i++) {
        var anchor = anchors[i];
        var pid = extractNodeLinkId(anchor);
        if (!pid) continue;
        if (currentPageId && pid === currentPageId) continue;
        var resolved = resolveInlineLinkPage(pid, detailPages, loadedPageCatalog);
        if (!resolved || !resolved.page.path) continue;
        anchor.classList.add('detail-inline-link');
        anchor.dataset.wikiId = resolved.id;
        anchor.dataset.wikiPath = resolved.page.path;
        if (state.hoverTip && !state.hoverTip.isMobile) suppressNativeTitle(anchor);
        marked.push(anchor);
      }
    }
    if (state.hoverTip) {
      // 触屏 / 混合屏触摸：正文内链点击直接跳转；路线页知识地图（含正文各阶段小树与全局总览）节点第一次点按只弹出浮窗，点浮窗里的链接再跳转
      bindKnowledgeMapTapPreview(state.hoverTip, detailPages, function () { return state.lastPointerType; });
    }
    if (!marked.length) return;

    detailLinkBridge.highlightBodyLink = function (path) {
      for (var k = 0; k < marked.length; k++) {
        marked[k].classList.toggle('detail-inline-link-linked', !!path && marked[k].dataset.wikiPath === path);
      }
    };
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () { ensureGlobalNodeLinkPreview(); });
  } else {
    ensureGlobalNodeLinkPreview();
  }

  function renderDetailMiniMap(detailPage, detailPages) {
    var wrap = document.getElementById('detailMiniMapWrap');
    var viewport = document.getElementById('detailMiniMapViewport');
    var svgEl = document.getElementById('detailMiniMapSvg');
    var stage = document.getElementById('detailMiniMapPerspective');
    var flatButton = document.getElementById('detailMiniMapMode2d');
    var perspectiveButton = document.getElementById('detailMiniMapMode3d');
    var metaEl = document.getElementById('detailMiniMapMeta');
    var allNeighborsLink = document.getElementById('detailMiniMapAllNeighbors');
    var tooltipEl = document.getElementById('detail-mini-map-tooltip');
    var d3 = window.d3;
    var nodeSize = window.RNGraphNodeSize;
    if (!wrap || !viewport || !svgEl || !d3 || !nodeSize) return;
    var currentPath = (detailPage && detailPage.path) || '';
    if (!currentPath) return;

    ensureLinkGraphData().then(function (gd) {
      var tooltipApi = window.RNGraphTooltip;
      var palette = (tooltipApi && typeof tooltipApi.getCommunityColors === 'function')
        ? tooltipApi.getCommunityColors()
        : (d3.schemeTableau10 || DETAIL_MINI_TABLEAU10);
      var communityColor = (tooltipApi && typeof tooltipApi.buildCommunityColorMap === 'function')
        ? tooltipApi.buildCommunityColorMap(gd.communities || [])
        : {};
      var communityLabelMap = {};
      var hasColorMap = Object.keys(communityColor).length > 0;
      (gd.communities || []).forEach(function (c, i) {
        if (!hasColorMap) communityColor[c.id] = palette[i % palette.length];
        communityLabelMap[c.id] = c.label || c.id;
      });
      var nodeMap = {};
      (gd.nodes || []).forEach(function (n) { nodeMap[n.id] = n; });
      var current = nodeMap[currentPath];
      if (!current) return; // 当前节点不在图谱里

      // 正文内链浮窗共用图谱节点类型与社区色，保证同一节点两处徽标一致
      detailLinkBridge.graphNodeOf = function (path) {
        var node = nodeMap[path];
        if (!node) return null;
        return {
          type: node.type || '',
          communityColor: (node.community && communityColor[node.community]) || '',
          communityLabel: (node.community && communityLabelMap[node.community]) || ''
        };
      };

      // 节点半径继承 graph view 的标尺（graph-node-size.js），度数基准为全图
      var degreeMap = nodeSize.computeDegreeMap(gd.edges);
      var maxDegree = nodeSize.maxDegreeOf(degreeMap);

      var neighborSet = {};
      (gd.edges || []).forEach(function (e) {
        if (e.source === e.target) return;
        if (e.source === currentPath) neighborSet[e.target] = true;
        else if (e.target === currentPath) neighborSet[e.source] = true;
      });
      var neighborIds = Object.keys(neighborSet).filter(function (id) {
        return id !== currentPath && nodeMap[id];
      });
      // 按全图度数（=节点大小）降序；同度数再按中文 label，保证稳定
      neighborIds.sort(function (a, b) {
        var da = degreeMap[a] || 0;
        var db = degreeMap[b] || 0;
        if (db !== da) return db - da;
        return String(nodeMap[a].label || a).localeCompare(String(nodeMap[b].label || b), 'zh-CN');
      });
      // 低度数全显示；高度数取规模 Top-K，保持局部图可读。
      var MAX_NEIGHBORS = 16;
      if (neighborIds.length > MAX_NEIGHBORS) neighborIds = neighborIds.slice(0, MAX_NEIGHBORS);

      wrap.hidden = false;
      var W = viewport.clientWidth || 700;
      var H = viewport.clientHeight || 360;

      var pathToId = buildPathToDetailIdIndex(detailPages);
      var currentSummary = current.summary || (detailPage && detailPage.summary) || '';
      var nodes = [{
        id: currentPath, label: current.label || currentPath,
        type: current.type || '', community: current.community || '',
        summary: currentSummary, isCurrent: true,
        health_score: current.health_score, health_gaps: current.health_gaps,
        has_repo: current.has_repo,
        _degree: degreeMap[currentPath] || 0,
        fx: W / 2, fy: H / 2
      }].concat(neighborIds.map(function (id) {
        var n = nodeMap[id];
        var nbDetailId = n.detail_id || pathToId[id];
        var nbPage = detailPages && nbDetailId ? detailPages[nbDetailId] : null;
        return {
          id: id, label: n.label || id, type: n.type || '', community: n.community || '',
          summary: n.summary || (nbPage && nbPage.summary) || '', isCurrent: false,
          health_score: n.health_score, health_gaps: n.health_gaps,
          has_repo: n.has_repo,
          _degree: degreeMap[id] || 0
        };
      }));
      var edges = neighborIds.map(function (id) { return { source: currentPath, target: id }; });
      var totalDeg = Object.keys(neighborSet).length;
      var shown = neighborIds.length;
      var neighborLabel = (shown < totalDeg ? '规模最大的 ' + shown + ' / ' + totalDeg : shown) + ' 个邻居';

      function nodeFill(d) {
        var cc = d.community && communityColor[d.community];
        if (cc) return cc;
        var typeColors = window.RNGraphTooltip && window.RNGraphTooltip.GRAPH_NODE_TYPE_COLOR;
        if (typeColors) return typeColors[d.type] || typeColors[''];
        return '#64748b';
      }

      var hoverTip = setupGraphHoverTooltip(tooltipEl);
      hoverTip.bindBlankDismiss(svgEl, '.mini-node, .mini-node-current');
      hoverTip.bindOutsideDismiss(wrap, document.body);
      var flatHint = hoverTip.isMobile ? '双指缩放 · 点按预览' : '滚轮缩放 · 拖动平移 · 点击跳转';

      function setGraphHint(hint) {
        if (metaEl) metaEl.textContent = neighborLabel + ' · ' + hint;
      }

      function showNodeTooltip(ev, d, pin) {
        hoverTip.show(ev, d, buildGraphNodeTooltipHtml(d, nodeFill, communityLabelMap, pathToId, detailPages), pin);
      }

      function clearPreview() {
        hoverTip.hide();
        detailBridgeHighlightBody('');
      }

      function clickNode(d, ev) {
        if (d.isCurrent) return;
        if (hoverTip.isMobile || ev.pointerType === 'touch') {
          if (hoverTip.getPinned() === d) clearPreview();
          else showNodeTooltip(ev, d, true);
          return;
        }
        var pid = pathToId[d.id] || d.detail_id;
        if (pid) window.location.href = pageHref(pid, detailPages);
      }

      function detailMiniNodeRadius(d) {
        return nodeSize.radiusForDegree(d._degree || 0, maxDegree);
      }

      // 近 = 重要：邻居半径归一化到 [0,1]，用于弹簧距离/强度
      function neighborImportanceT(d) {
        return (detailMiniNodeRadius(d) - nodeSize.R_MIN) / (nodeSize.R_MAX - nodeSize.R_MIN);
      }

      // 星图边恒为 current → neighbor；兼容 forceLink 解析前后的 id / 节点对象
      function linkNeighborNode(link) {
        var t = link.target;
        if (t && typeof t === 'object') return t;
        for (var i = 0; i < nodes.length; i++) {
          if (nodes[i].id === t) return nodes[i];
        }
        return { _degree: 0 };
      }

      svgEl.replaceChildren();

      var svg = d3.select(svgEl);
      var panRoot = svg.append('g').attr('class', 'detail-mini-map-pan');
      var contourLayer = panRoot.append('g').attr('class', 'graph-2d-contours').attr('aria-hidden', 'true');
      var renderContours;
      var lineLayer = panRoot.append('g');
      var nodeLayer = panRoot.append('g');

      var initialScale = 1;
      var renderLabels;
      function placeLabels() {
        if (!renderLabels || inPerspective) return;
        var view = d3.zoomTransform(svgEl);
        renderLabels(view, W, H, initialScale);
        svgEl.classList.toggle('is-zoomed', view.k > initialScale * 1.05);
      }
      var zoom = d3.zoom()
        .extent(function () { return [[0, 0], [W, H]]; })
        .scaleExtent([0.1, 4])
        .clickDistance(4)
        .filter(function (ev) {
          if (inPerspective) return false;
          if (ev.touches) return ev.touches.length > 1 || svgEl.classList.contains('is-zoomed');
          return (!ev.ctrlKey || ev.type === 'wheel') && !ev.button;
        })
        .on('zoom', function (ev) {
          panRoot.attr('transform', ev.transform);
          placeLabels();
        });
      svg.call(zoom).on('dblclick.zoom', null);

      var sim = d3.forceSimulation(nodes)
        .force('link', d3.forceLink(edges).id(function (d) { return d.id; })
          .distance(function (link) {
            // 大邻居使用更短的弹簧；较长的基准间距给标签和拖动留出空间。
            return 116 - neighborImportanceT(linkNeighborNode(link)) * 42;
          })
          .strength(function (link) {
            // 大邻居更强吸引（约 0.35–0.85）
            return 0.35 + neighborImportanceT(linkNeighborNode(link)) * 0.5;
          }))
        .force('charge', d3.forceManyBody().strength(-260).distanceMax(320))
        .force('center', d3.forceCenter(W / 2, H / 2).strength(0.12))
        .force('x', d3.forceX(W / 2).strength(function (d) { return d.isCurrent ? 0.55 : 0.06; }))
        .force('y', d3.forceY(H / 2).strength(function (d) { return d.isCurrent ? 0.55 : 0.06; }))
        .force('collision', d3.forceCollide().radius(function (d) { return detailMiniNodeRadius(d) + 8; }).strength(0.7))
        .velocityDecay(0.54)
        .alphaDecay(0.04)
        .alphaMin(0.005)
        .stop();
      sim.tick(100);
      nodeSize.resolveOverlaps2D(nodes, detailMiniNodeRadius);
      nodes[0].fx = nodes[0].fy = null;

      var inPerspective = false;
      var line = lineLayer.selectAll('line').data(edges).join('line')
        .style('stroke', 'var(--border-strong)')
        .attr('stroke-width', 1);

      var nodeDrag = d3.drag().clickDistance(4)
        .filter(function (event) { return !inPerspective && !event.button && !(event.touches && event.touches.length > 1); })
        .on('start', function (ev, d) {
          if (inPerspective) return;
          d._dragStartX = ev.x;
          d._dragStartY = ev.y;
          d._dragMoved = false;
          d._dragReheated = false;
          d.fx = d.x;
          d.fy = d.y;
          d3.select(this).style('cursor', 'grabbing');
        })
        .on('drag', function (ev, d) {
          if (inPerspective) return;
          var camera = d3.zoomTransform(svgEl);
          var srcEv = ev.sourceEvent;
          var isTouchEv = Boolean(srcEv && (srcEv.type === 'touchmove' || srcEv.pointerType === 'touch'));
          var threshold = isTouchEv ? 7 : 4;
          if (!d._dragMoved) {
            if (Math.hypot(ev.x - d._dragStartX, ev.y - d._dragStartY) * camera.k < threshold) return;
            d._dragMoved = true;
            clearPreview();
          }
          if (!d._dragReheated) {
            d._dragReheated = true;
            sim.alphaTarget(0.2).restart();
          }
          var pad = detailMiniNodeRadius(d) * camera.k + 4;
          d.fx = d.x = Math.max(camera.invertX(pad), Math.min(camera.invertX(W - pad), ev.x));
          d.fy = d.y = Math.max(camera.invertY(pad), Math.min(camera.invertY(H - pad), ev.y));
          nodeSize.resolveOverlaps2D(nodes, detailMiniNodeRadius);
          renderPositions();
        })
        .on('end', function (ev, d) {
          d3.select(this).style('cursor', null);
          if (d._dragReheated && !ev.active) {
            // 保证极短快拖松手后仍有足够 alpha 完成平滑回弹（参考 graph view 2D 阻尼收敛节奏）
            if (sim.alpha() < 0.3) sim.alpha(0.3);
            sim.alphaTarget(0);
          }
          d._dragReheated = false;
          d.fx = d.fy = null;
        });

      var nodeG = nodeLayer.selectAll('g').data(nodes).join('g')
        .attr('class', function (d) { return d.isCurrent ? 'mini-node-current' : 'mini-node'; })
        .call(nodeDrag)
        .on('click', function (ev, d) {
          if (ev.defaultPrevented || d._dragMoved) {
            d._dragMoved = false;
            return;
          }
          clickNode(d, ev);
        })
        .on('mouseenter', function (ev, d) {
          detailBridgeHighlightBody(d.isCurrent ? '' : d.id);
          if (hoverTip.isMobile) return;
          d3.select(this).select('circle').attr('fill-opacity', 1);
          showNodeTooltip(ev, d);
        })
        .on('mousemove', function (ev) {
          if (!hoverTip.getPinned()) hoverTip.move(ev);
        })
        .on('mouseleave', function () {
          detailBridgeHighlightBody('');
          if (hoverTip.isMobile) return;
          d3.select(this).select('circle').attr('fill-opacity', 0.9);
          if (!hoverTip.getPinned()) hoverTip.hide();
        });

      var perspective = null;
      var linkedNode = null;
      detailLinkBridge.highlightMiniNode = function (path) {
        nodeG.classed('mini-node-linked', function (d) { return !!path && d.id === path; });
        linkedNode = nodes.find(function (d) { return d.id === path; }) || null;
        placeLabels();
        if (perspective) perspective.syncData(false);
      };

      nodeG.append('circle')
        .attr('r', function (d) { return detailMiniNodeRadius(d); })
        .attr('fill', function (d) { return nodeFill(d); })
        .attr('fill-opacity', 0.9);
      nodeG.attr('aria-label', function (d) { return d.label; });
      var labels = nodeG.append('text').text(function (d) { return d.label; });
      if (window.RNPreviewLabels) {
        renderLabels = window.RNPreviewLabels.createSvg(labels, function (d) {
          return detailMiniNodeRadius(d) + (d.isCurrent || d === linkedNode ? 1.2 : 0);
        }, function (d) {
          return d.isCurrent ? Infinity : d === linkedNode ? 1e6 : d._degree;
        });
        document.fonts?.ready.then(function () { renderLabels.reset(); placeLabels(); });
      } else {
        labels.attr('display', 'none');
      }

      function renderPositions(forceContours) {
        line
          .attr('x1', function (d) { return d.source.x; }).attr('y1', function (d) { return d.source.y; })
          .attr('x2', function (d) { return d.target.x; }).attr('y2', function (d) { return d.target.y; });
        nodeG.attr('transform', function (d) { return 'translate(' + d.x + ',' + d.y + ')'; });
        placeLabels();
        if (renderContours && !inPerspective) renderContours(forceContours);
      }

      function initFlatContours() {
        if (renderContours || !edges.length || !window.RNGraphPerspective?.createPreviewContours) return;
        renderContours = window.RNGraphPerspective.createPreviewContours(contourLayer, d3, nodes, edges);
        if (renderContours && !inPerspective) renderContours(true);
      }

      sim.on('tick', function () {
        if (inPerspective) return;
        renderPositions();
      });
      sim.on('end', function () {
        if (inPerspective) return;
        nodeSize.resolveOverlaps2D(nodes, detailMiniNodeRadius);
        renderPositions(true);
      });

      function fitFlatView() {
        W = viewport.clientWidth || W;
        H = viewport.clientHeight || H;
        svgEl.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
        sim.force('center', d3.forceCenter(W / 2, H / 2).strength(0.12));
        var fx = sim.force('x');
        var fy = sim.force('y');
        if (fx && typeof fx.x === 'function') fx.x(W / 2);
        if (fy && typeof fy.y === 'function') fy.y(H / 2);
        var x0 = d3.min(nodes, function (d) { return d.x - Math.max(detailMiniNodeRadius(d), 45); });
        var x1 = d3.max(nodes, function (d) { return d.x + Math.max(detailMiniNodeRadius(d), 45); });
        var y0 = d3.min(nodes, function (d) { return d.y - detailMiniNodeRadius(d); });
        var y1 = d3.max(nodes, function (d) { return d.y + detailMiniNodeRadius(d) + 14; });
        var cx = (x0 + x1) / 2;
        var cy = (y0 + y1) / 2;
        var scale = Math.min(1, (W - 16) / (x1 - x0), (H - 16) / (y1 - y0));
        initialScale = scale;
        svg.call(zoom.transform, d3.zoomIdentity.translate(W / 2 - scale * cx, H / 2 - scale * cy).scale(scale));
      }

      renderPositions();
      fitFlatView();
      setGraphHint(flatHint);
      if (edges.length && !window.RNGraphPerspective) {
        loadExternalAsset({ url: 'graph-perspective.js' }).then(initFlatContours).catch(function () {});
      } else {
        initFlatContours();
      }

      if (flatButton && perspectiveButton && stage) {
        var wantsPerspective = false;
        function updatePerspectiveState(state) {
          if (inPerspective === state.enabled) return;
          inPerspective = state.enabled;
          flatButton.classList.toggle('is-active', !inPerspective);
          flatButton.setAttribute('aria-pressed', String(!inPerspective));
          perspectiveButton.classList.toggle('is-active', inPerspective);
          perspectiveButton.setAttribute('aria-pressed', String(inPerspective));
          if (inPerspective) {
            sim.stop();
            sim.alphaTarget(0);
            setGraphHint('拖动节点 · 拖拽空白处旋转');
          } else {
            nodeSize.resolveOverlaps2D(nodes, detailMiniNodeRadius);
            renderPositions(true);
            fitFlatView();
            setGraphHint(flatHint);
          }
        }

        flatButton.addEventListener('click', function () {
          wantsPerspective = false;
          clearPreview();
          if (perspective) perspective.setEnabled(false);
          setGraphHint(flatHint);
        });
        perspectiveButton.addEventListener('click', async function () {
          if (inPerspective) return;
          wantsPerspective = true;
          clearPreview();
          perspectiveButton.disabled = true;
          try {
            if (!window.RNGraphPerspective) {
              setGraphHint('正在加载 3D 视角…');
              await loadExternalAsset({ url: 'graph-perspective.js' });
              initFlatContours();
            }
            if (!wantsPerspective) return;
            if (!perspective) {
              perspective = window.RNGraphPerspective.createController({
                wrapEl: viewport,
                stageEl: stage,
                nodeCount: nodes.length,
                persist: false,
                usePreviewTerrainHeight: true,
                adaptivePreviewLabels: true,
                defaultDistance: 2.1,
                getGraphData: function () {
                  return { nodes: nodes, edges: edges, getNodeColor: nodeFill, sidebarNode: linkedNode || nodes[0] };
                },
                getBgColor: function () { return getComputedStyle(viewport).backgroundColor; },
                isEdgesVisible: function () { return true; },
                onNodeHover: function (d, ev) {
                  detailBridgeHighlightBody(d && !d.isCurrent ? d.id : '');
                  if (hoverTip.isMobile || hoverTip.getPinned()) return;
                  if (d) showNodeTooltip(ev, d);
                  else hoverTip.hide();
                },
                onNodeClick: clickNode,
                onBackgroundClick: clearPreview,
                onNodeDragStart: clearPreview,
                onStateChange: updatePerspectiveState,
                onUnsupported: function (message) { setGraphHint(message || '当前浏览器不支持 3D 视角'); }
              });
              new MutationObserver(function () { perspective.refreshTheme(); }).observe(document.documentElement, {
                attributes: true,
                attributeFilter: ['data-theme']
              });
            }
            perspective.syncData();
            perspective.setEnabled(true);
          } catch (_error) {
            if (perspective) perspective.setEnabled(false);
            setGraphHint('3D 加载失败，可点击 3D 重试');
          } finally {
            perspectiveButton.disabled = !!perspective && !perspective.isSupported();
          }
        });
      }

      function resizeGraph() {
        if (perspective && perspective.isEnabled()) perspective.syncViewport();
        else if (viewport.clientWidth !== W || viewport.clientHeight !== H) fitFlatView();
      }
      if (typeof ResizeObserver === 'function') new ResizeObserver(resizeGraph).observe(viewport);
      else window.addEventListener('resize', resizeGraph);

      if (allNeighborsLink) {
        if (totalDeg > 0) {
          allNeighborsLink.hidden = false;
          allNeighborsLink.textContent = '查看全部 ' + totalDeg + ' 个邻居 →';
          allNeighborsLink.href = 'graph.html?focus=' + encodeURIComponent(currentPath);
        } else {
          allNeighborsLink.hidden = true;
        }
      }
    }).catch(function () {
      if (metaEl) metaEl.textContent = '邻居数据加载失败';
      if (allNeighborsLink) allNeighborsLink.hidden = true;
    });
  }

  // Keep the Markdown readable without JS. Enhance only the generated first
  // paragraph, reusing anchors that already passed the Markdown sanitizer.
  function enhanceResourceLinks(content) {
    const row = content.querySelector(':scope > p:first-child');
    const heading = row && row.firstElementChild;
    if (!heading || heading.tagName !== 'STRONG' || heading.textContent !== '相关链接：') return;
    const anchors = Array.from(row.querySelectorAll(':scope > a'));
    if (!anchors.length || Array.from(row.childNodes).some(node =>
      node !== heading && !anchors.includes(node) && !/^[\s·]*$/.test(node.textContent)
    )) return;

    const group = document.createElement('span');
    group.append(...anchors);
    row.replaceChildren(heading, group);
    row.classList.add('related-resources');

    const english = {
      '项目主页': 'Project Page', '论文': 'Paper', '代码': 'Code',
      '官方文档': 'Documentation', '数据集': 'Dataset', '模型权重': 'Model Weights',
      '搭建教程': 'Setup Guide', '官方评测': 'Benchmarks', '专利原文': 'Patent', '原文': 'Original'
    };
    const labels = anchors.map(a => a.textContent);
    function updateLanguage() {
      let lang = new URLSearchParams(window.location.search).get('lang');
      if (!lang) {
        try { lang = localStorage.getItem('robotics-home-language'); } catch (_) { /* optional */ }
      }
      const en = /^en(-|$)/i.test(lang || document.documentElement.lang);
      row.lang = en ? 'en' : 'zh-CN';
      heading.textContent = en ? 'Related links:' : '相关链接：';
      anchors.forEach((anchor, i) => {
        const label = labels[i];
        anchor.textContent = en ? label.replace(/^[^ ]+/, word => english[word] || word) : label;
      });
    }
    updateLanguage();
    document.addEventListener('rn:home-language-change', updateLanguage);
    window.addEventListener('storage', event => {
      if (event.key === 'robotics-home-language') updateLanguage();
    });
  }

  function renderDetailPage(siteData) {
    if (!siteData || !siteData.pages) return;

    const pages = siteData.pages;
    const detailPages = pages.detail_pages || {};
    const markdownRouteIndex = buildMarkdownRouteIndex(siteData);
    const params = new URLSearchParams(window.location.search);
    const detailId = params.get('id') || '';

    // 已合并/删除页面的旧 ID：按 page_aliases 重定向到 canonical 页，历史链接不断链
    const pageAliases = pages.page_aliases || {};
    if (detailId && !detailPages[detailId] && pageAliases[detailId] && detailPages[pageAliases[detailId]]) {
      var aliasTarget = detailHref(pageAliases[detailId]);
      if (window.location.hash) aliasTarget += window.location.hash;
      window.location.replace(aliasTarget);
      return;
    }

    const detailPage = resolveDetailPage(detailId, detailPages);

    if (detailPage && detailPage.type === 'roadmap_page') {
      var roadmapTarget = roadmapHref(detailId);
      if (window.location.hash) roadmapTarget += window.location.hash;
      window.location.replace(roadmapTarget);
      return;
    }

    const titleEl = document.getElementById('detailTitle');
    const summaryEl = document.getElementById('detailSummary');
    const metaEl = document.getElementById('detailMeta');
    const tocSectionEl = document.getElementById('detailTocSection');
    const tocEl = document.getElementById('detailTocList');
    const contentSectionEl = document.getElementById('detailContentSection');
    const contentEl = document.getElementById('detailContent');
    const tagEl = document.getElementById('detailTagList');
    const relatedEl = document.getElementById('detailRelatedList');
    const recommendedEl = document.getElementById('detailRecommendedList');
    const sourceEl = document.getElementById('detailSourceList');
    const emptyState = document.getElementById('detailEmptyState');
    const emptySection = document.getElementById('detail-empty-section');
    const breadcrumb = document.getElementById('detailBreadcrumb');

    if (!detailPage) {
      markPageNoindex();
      if (emptySection) emptySection.hidden = false;
      if (emptyState) emptyState.hidden = false;
      if (titleEl) titleEl.textContent = '未找到这篇知识页';
      if (summaryEl) {
        summaryEl.innerHTML = '页面可能已移动或链接不完整。<a href="index.html#wiki-search">返回首页搜索</a>，或<a href="graph.html">浏览知识图谱</a>。';
        removeLoadingState(summaryEl);
      }
      if (metaEl) {
        metaEl.replaceChildren();
        removeLoadingState(metaEl);
      }
      renderDetailMetaSource(null);
      setDetailMetaReadyState('true');
      renderDetailMetaItemRow('detailMetaCommunity', '所属社区', '');
      renderDetailMetaItemRow('detailMetaDepth', '所属路线', '');
      renderDetailMetaItemRow('detailMetaInstitution', '所属机构', '');
      if (tocSectionEl) tocSectionEl.hidden = true;
      if (tocEl) {
        tocEl.replaceChildren();
        removeLoadingState(tocEl);
      }
      if (contentSectionEl) contentSectionEl.hidden = true;
      if (contentEl) {
        contentEl.textContent = '';
        removeLoadingState(contentEl);
      }
      renderChipList(tagEl, [], {});
      renderRelatedCommunityDistribution(document.getElementById('detailRelatedCommunityDist'), [], detailPages);
      renderInternalLinks(relatedEl, [], detailPages, { emptyText: '当前无可展示的关联项。', compact: true });
      if (recommendedEl) {
        renderCompactHubStyleList(recommendedEl, '', '当前无可展示的相关推荐。');
      }
      renderSourceCards(sourceEl, [], '当前无可展示的来源链接。', { compact: true });
      if (breadcrumb) removeLoadingState(breadcrumb);
      return;
    }

    if (emptySection) emptySection.hidden = true;
    if (emptyState) emptyState.hidden = true;
    document.title = (detailPage.title || detailId) + ' | Robotics Notebooks';

    const graphLink = document.getElementById('detailGraphLink');
    if (graphLink) {
      graphLink.href = 'graph.html?focus=' + encodeURIComponent(detailPage.path || detailPage.id || detailId);
    }
    var ogTitle = document.getElementById('ogTitleMeta');
    var ogDesc = document.getElementById('ogDescMeta');
    var pageDesc = detailPage.summary || '当前页面暂无摘要，可先通过 tags / related / source links 继续导航。';
    if (ogTitle) ogTitle.setAttribute('content', (detailPage.title || detailId) + ' | Robotics Notebooks');
    if (ogDesc) ogDesc.setAttribute('content', pageDesc);
    var metaDesc = document.getElementById('metaDescription');
    if (metaDesc && detailPage.summary) {
      metaDesc.setAttribute('content', detailPage.summary.slice(0, 160));
    }

    function isMetadataOnlySummary(summary) {
      if (window.RNGraphTooltip && window.RNGraphTooltip.isMetadataOnlySummary) {
        return window.RNGraphTooltip.isMetadataOnlySummary(summary);
      }
      return /^type:\s*[\w-]+[。.]?$/i.test(String(summary || '').trim());
    }

    renderDetailTitleWithRepoStar(titleEl, detailPage.title || detailId, detailPageHasRepo(detailPage));
    if (summaryEl) {
      const summaryText = detailPage.summary || '';
      if (summaryText && !isMetadataOnlySummary(summaryText)) {
        summaryEl.hidden = false;
        setSafeMarkdownHtml(summaryEl, renderMathBlocks(renderInlineMarkdown(summaryText, {
          currentPath: detailPage.path || '',
          routeIndex: markdownRouteIndex
        })));
        renderDetailMath(summaryEl);
      } else {
        summaryEl.hidden = true;
        summaryEl.textContent = '';
      }
      removeLoadingState(summaryEl);
    }
    if (metaEl) {
      renderDetailMetaItemRow(
        'detailMetaUpdated',
        '更新时间',
        detailPage.updated ? renderDetailMetaDateBadge(detailPage.updated) : ''
      );
      renderDetailMetaType('detailMetaType', resolvePageDisplayType(detailPage, detailId));
      renderDetailMetaItemRow('detailMetaHealth', '健康度', renderHealthMetaHtml(detailPage));
      renderDetailMetaItemRow('detailMetaCommunity', '所属社区', '');
      renderDetailMetaItemRow('detailMetaDepth', '所属路线', '');
      renderDetailMetaItemRow('detailMetaInstitution', '所属机构', '');
      removeLoadingState(metaEl);
    }
    renderDetailMetaSource(detailPage);
    setDetailMetaReadyState('pending');
    Promise.all([
      renderDetailCommunityBadge(detailPage),
      renderDetailTopicBadges(detailPage),
      renderDetailInstitutionBadges(detailPage)
    ]).finally(function () {
      setDetailMetaReadyState('true');
    });
    if (breadcrumb) {
      breadcrumb.innerHTML = [
        '<a href="index.html">首页</a>',
        '<span>/</span>',
        '<span>' + escapeHtml(detailPage.title || detailId) + '</span>'
      ].join('');
      removeLoadingState(breadcrumb);
    }

    const contentMarkdown = stripLinkedReferenceSourceLines(
      stripDetailContentSections(detailPage.content_markdown || '', DETAIL_CONTENT_SKIP_SECTIONS)
    );
    var detailMermaidPromise = Promise.resolve();
    const detailHeadings = collectMarkdownHeadings(contentMarkdown);
    if (tocSectionEl) {
      tocSectionEl.hidden = !detailHeadings.length;
    }
    const detailMarkdownContext = {
      currentPath: detailPage.path || '',
      routeIndex: markdownRouteIndex
    };
    if (tocEl) {
      renderDetailToc(tocEl, detailHeadings, detailMarkdownContext);
    }
    if (contentSectionEl) {
      contentSectionEl.hidden = !contentMarkdown;
    }
    if (contentEl) {
      setSafeMarkdownHtml(
        contentEl,
        contentMarkdown ? renderMarkdownContent(contentMarkdown, detailHeadings, detailMarkdownContext) : '<p>这篇知识页暂无正文。</p>'
      );
      enhanceResourceLinks(contentEl);
      removeLoadingState(contentEl);
      renderDetailMath(contentEl);
      detailMermaidPromise = renderDetailMermaid(contentEl);
      enhanceDetailHeadings(contentEl);
      bindDetailTocSpy(contentEl, tocEl);
      window.addEventListener('hashchange', function () {
        scrollToDetailHashTarget(contentEl);
        scrollDetailPageLayoutHashIntoView(contentEl);
        notifyTocSpyScrollSync();
      });
      scrollToDetailHashTarget(contentEl);
      scrollToCitationTarget(contentEl);
      notifyTocSpyScrollSync();
      setupDetailInlineLinkPreview(contentEl, detailPages);
    }

    renderChipList(tagEl, detailPage.tags, {
      renderItem: function (tag) {
        return '<span class="data-chip">' + escapeHtml(tag) + '</span>';
      }
    });
    renderRelatedCommunityDistribution(document.getElementById('detailRelatedCommunityDist'), detailPage.related, detailPages);
    renderInternalLinks(relatedEl, detailPage.related, detailPages, {
      emptyText: '暂无相关页面。',
      compact: true,
      metaExtra: function (id, page) {
        return page && page.updated ? String(page.updated) : '';
      }
    });

    // V17: 记录并渲染阅读足迹
    updateRecentVisits(detailPage);

    if (recommendedEl) {
      var recommendedItems = findRelatedByTags(detailId, detailPage.tags, detailPages, 5);
      function renderRecommendedRows(communityIndex) {
        if (!recommendedItems.length) {
          renderCompactHubStyleList(recommendedEl, '', '暂无 tag 匹配的相关推荐。');
          return;
        }
        var recommendedRows = '';
        for (var ri = 0; ri < recommendedItems.length; ri++) {
          var rec = recommendedItems[ri];
          var recPage = rec.page || detailPages[rec.id] || {};
          var rowMeta = buildCompactPageRowMeta(recPage, rec.id, communityIndex);
          recommendedRows += renderCompactHubStyleRow(rowMeta, {
            href: detailHref(rec.id),
            metaHtml: escapeHtml(rec.score + ' 标签'),
            health: true
          });
        }
        renderCompactHubStyleList(recommendedEl, recommendedRows, '暂无 tag 匹配的相关推荐。', { health: true });
      }
      ensureDetailCommunityIndex()
        .then(renderRecommendedRows)
        .catch(function () { renderRecommendedRows(null); });
    }

    renderSourceCards(sourceEl, detailPage.source_links, '暂无来源链接。', {
      compact: true,
      detailPages: detailPages
    });

    renderDetailMiniMap(detailPage, detailPages);
    renderDetailRecentIngestTimeline(detailPage);

    var hashForLayoutScroll = window.location.hash.replace(/^#/, '');
    var emergencyLayoutScrollTimer = null;
    if (hashForLayoutScroll) {
      emergencyLayoutScrollTimer = window.setTimeout(function () {
        scrollDetailPageLayoutHashIntoView(contentEl);
      }, 5000);
    }
    detailMermaidPromise.finally(function () {
      if (emergencyLayoutScrollTimer) {
        window.clearTimeout(emergencyLayoutScrollTimer);
        emergencyLayoutScrollTimer = null;
      }
      scrollDetailPageLayoutHashIntoView(contentEl);
      scrollToCitationTarget(contentEl, undefined, undefined, { repositionOnly: true });
      if (hashForLayoutScroll) {
        window.setTimeout(function () { scrollDetailPageLayoutHashIntoView(contentEl); }, 450);
      }
    });
  }

  function renderRoadmapPage(siteData) {
    if (!siteData || !siteData.pages) return;

    const pages = siteData.pages;
    const roadmapPages = pages.roadmap_pages || {};
    const detailPages = pages.detail_pages || {};
    const params = new URLSearchParams(window.location.search);
    const requestedRoadmapId = params.get('id') || '';
    const roadmapId = canonicalRoadmapId(requestedRoadmapId);
    if (roadmapId !== requestedRoadmapId) {
      window.location.replace(roadmapHref(roadmapId) + window.location.hash);
      return;
    }
    const roadmapPage = roadmapId ? roadmapPages[roadmapId] : null;

    const titleEl = document.getElementById('roadmapTitle');
    const summaryEl = document.getElementById('roadmapSummary');
    const metaEl = document.getElementById('roadmapMeta');
    const emptyState = document.getElementById('roadmapEmptyState');
    const emptySection = document.getElementById('roadmap-empty-section');
    const breadcrumb = document.getElementById('roadmapBreadcrumb');

    if (!roadmapPage) {
      markPageNoindex();
      if (emptySection) emptySection.hidden = false;
      if (emptyState) emptyState.hidden = false;
      if (titleEl) titleEl.textContent = '未找到这条路线';
      if (summaryEl) {
        summaryEl.innerHTML = '链接可能不完整或路线已调整。<a href="roadmap.html?id=roadmap-motion-control">从主路线开始</a>，或<a href="index.html#home-more-routes">回首页选择纵深路线</a>。';
        removeLoadingState(summaryEl);
      }
      if (metaEl) {
        metaEl.replaceChildren();
        removeLoadingState(metaEl);
      }
      if (breadcrumb) removeLoadingState(breadcrumb);
      setRoadmapFlowChromeVisible(false);
      setRoadmapContentChromeVisible(false);
      var flowRootEmpty = document.getElementById('roadmapFlowMermaidRoot');
      if (flowRootEmpty) flowRootEmpty.replaceChildren();
      var contentRootEmpty = document.getElementById('roadmapContent');
      if (contentRootEmpty) {
        contentRootEmpty.replaceChildren();
        removeLoadingState(contentRootEmpty);
      }
      renderDetailMetaSource(null, 'roadmapContentSourceLink');
      var tocRootEmpty = document.getElementById('roadmapTocList');
      if (tocRootEmpty) removeLoadingState(tocRootEmpty);
      renderRoadmapTocSubtitle(null);
      return;
    }

    if (emptySection) emptySection.hidden = true;
    if (emptyState) emptyState.hidden = true;
    document.title = (roadmapPage.title || roadmapId) + ' | Robotics Notebooks';

    if (titleEl) titleEl.textContent = roadmapPage.title || roadmapId;
    if (summaryEl) {
      var heroItems = roadmapPage.summary_items || [];
      if (heroItems.length) {
        summaryEl.classList.add('roadmap-hero-summary-list');
        summaryEl.innerHTML =
          '<ul class="roadmap-hero-summary">' +
          heroItems
            .map(function (line) {
              return '<li>' + escapeHtml(line) + '</li>';
            })
            .join('') +
          '</ul>';
      } else {
        summaryEl.classList.remove('roadmap-hero-summary-list');
        summaryEl.innerHTML = escapeHtml(roadmapPage.summary || '当前路线暂无摘要。');
      }
      removeLoadingState(summaryEl);
    }
    var roadmapSummaryText =
      (roadmapPage.summary_items && roadmapPage.summary_items.length
        ? roadmapPage.summary_items.join(' ')
        : '') ||
      roadmapPage.summary ||
      '';
    if (roadmapSummaryText) {
      var metaDescRoadmap = document.getElementById('metaDescription');
      if (metaDescRoadmap) metaDescRoadmap.setAttribute('content', roadmapSummaryText.slice(0, 160));
      var ogDescRoadmap = document.getElementById('metaOgDescription');
      if (ogDescRoadmap) ogDescRoadmap.setAttribute('content', roadmapSummaryText.slice(0, 200));
    }
    renderRoadmapMetaPanel(roadmapPage, roadmapId, detailPages);
    if (breadcrumb) {
      breadcrumb.innerHTML = [
        '<a href="index.html">首页</a>',
        '<span>/</span>',
        '<span>' + escapeHtml(roadmapPage.title || roadmapId) + '</span>'
      ].join('');
      removeLoadingState(breadcrumb);
    }
    renderRoadmapFlowSection(roadmapPage, roadmapId, detailPages);
    renderRoadmapKnowledgeMap(roadmapPage, roadmapId, detailPages);
    renderRoadmapMarkdownBody(roadmapPage, roadmapId, siteData, detailPages);
    setupDetailInlineLinkPreview([
      document.getElementById('roadmapKnowledgeMapTree'),
      document.getElementById('roadmap-ltree-map'),
      document.getElementById('roadmapFlowMermaidRoot'),
      document.getElementById('roadmapContent')
    ], detailPages);

    var graphLink = document.getElementById('roadmapGraphLink');
    if (graphLink) {
      var roadmapDetail = detailPages[roadmapId] || {};
      var graphFocus = roadmapDetail.path || roadmapPage.path || roadmapPage.id || roadmapId;
      graphLink.href = 'graph.html?focus=' + encodeURIComponent(graphFocus);
    }
  }

  function renderRoadmapMarkdownBody(roadmapPage, roadmapId, siteData, detailPages) {
    var contentEl = document.getElementById('roadmapContent');
    var tocEl = document.getElementById('roadmapTocList');
    var contentSection = document.getElementById('roadmap-content');
    var subnavContent = document.getElementById('roadmapSubnavContent');

    var detail = detailPages[roadmapId] || {};
    var contentMarkdown = detail.content_markdown || '';

    if (!contentMarkdown) {
      setRoadmapContentChromeVisible(false);
      renderDetailMetaSource(null, 'roadmapContentSourceLink');
      if (contentEl) {
        contentEl.replaceChildren();
        removeLoadingState(contentEl);
      }
      if (tocEl) removeLoadingState(tocEl);
      renderRoadmapTocSubtitle(null);
      return;
    }

    setRoadmapContentChromeVisible(true);
    if (contentSection) contentSection.hidden = false;
    if (subnavContent) subnavContent.hidden = false;

    var headings = collectMarkdownHeadings(contentMarkdown);
    var markdownRouteIndex = buildMarkdownRouteIndex(siteData);
    var roadmapMarkdownContext = {
      currentPath: detail.path || roadmapPage.path || '',
      routeIndex: markdownRouteIndex
    };
    if (tocEl) {
      renderDetailToc(tocEl, headings, roadmapMarkdownContext);
    }
    renderRoadmapTocSubtitle(headings);
    renderDetailMetaSource(detail, 'roadmapContentSourceLink');
    if (contentEl) {
      setSafeMarkdownHtml(contentEl, renderMarkdownContent(contentMarkdown, headings, roadmapMarkdownContext));
      bindRoadmapVideoChapters(contentEl);
      removeLoadingState(contentEl);
      renderDetailMath(contentEl);
      enhanceDetailHeadings(contentEl);
      var stagesEmbedded = String(roadmapId).indexOf('roadmap-depth-') === 0
        ? embedDepthRoadmapStageNodes(contentEl, roadmapPage, detailPages)
        : embedRoadmapStagesIntoMarkdownBody(contentEl, roadmapPage, detailPages);
      if (stagesEmbedded) {
        clearRoadmapStandaloneFlowSection();
      }
      wrapRoadmapCollapsibleMajorHeadings(contentEl);
      wrapRoadmapTimelineSections(contentEl);
      bindRoadmapSectionMermaidRerender(contentEl);
      bindSelftestMermaidRerender(contentEl);
      renderDetailMermaid(contentEl);
      bindDetailTocSpy(contentEl, tocEl);
      window.addEventListener('hashchange', function () { scrollToDetailHashTarget(contentEl); notifyTocSpyScrollSync(); });
      scrollToDetailHashTarget(contentEl);
      scrollToCitationTarget(contentEl);
      notifyTocSpyScrollSync();
    }
    syncRoadmapStagesMetaHref(roadmapPage);
  }

  // Keep the links usable on GitHub. In the reader each list seeks its own local video.
  function bindRoadmapVideoChapters(root) {
    root.querySelectorAll('figure.roadmap-video video').forEach(function (video) {
      var figure = video.closest('figure');
      var source = video.querySelector('source[src]') || video;
      var filename = source.src.split('/').pop();
      figure.querySelectorAll('.roadmap-video-chapters a').forEach(function (link) {
        var match = /^#t=(\d+(?:\.\d+)?)$/.exec(link.hash);
        if (!match || !filename || link.pathname.split('/').pop() !== filename) return;
        link.addEventListener('click', function (event) {
          if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey ||
              event.shiftKey || event.altKey || video.error) return;
          event.preventDefault();
          video.currentTime = Number(match[1]);
          video.scrollIntoView({ block: 'center' });
          video.play().catch(function () { /* Keep native controls available if playback is blocked. */ });
        });
      });
    });
  }

  // Catalog and body requests share successful results; rejected requests are retryable.
  var pageDataRequests = new Map();
  var loadedPageCatalog = null;
  var PAGE_CATALOG_URL = 'exports/site-catalog-v1.json';
  // 目录瘦身（scripts/export_minimal.py write_page_exports）：条目不再重复写 id（由键还原），
  // related / source_links / paper_notebook_links 只随当前页的正文 JSON 下发，读正文时并回条目。
  var BODY_ONLY_FIELDS = ['related', 'source_links', 'paper_notebook_links'];

  function hydrateCatalogIds(catalog) {
    var detailPages = catalog && catalog.pages && catalog.pages.detail_pages;
    if (!detailPages) return catalog;
    for (var id in detailPages) {
      if (!Object.prototype.hasOwnProperty.call(detailPages, id)) continue;
      var entry = detailPages[id];
      if (entry && typeof entry === 'object' && !entry.id) entry.id = id;
    }
    return catalog;
  }

  function requestPageJson(url, validate, noCache) {
    if (pageDataRequests.has(url)) return pageDataRequests.get(url);
    var request = fetch(url, {
      signal: AbortSignal.timeout(30000),
      cache: noCache ? 'no-cache' : 'default'
    })
      .then(function (response) {
        if (!response.ok) {
          var error = new Error('HTTP ' + response.status);
          error.status = response.status;
          throw error;
        }
        return response.json();
      })
      .then(function (data) {
        if (!validate(data)) throw new Error('Invalid page data');
        return data;
      })
      .catch(function (error) {
        pageDataRequests.delete(url);
        throw error;
      });
    pageDataRequests.set(url, request);
    return request;
  }

  function requestedContentPage(siteData, kind, requestedId) {
    var pages = siteData.pages;
    if (kind === 'roadmap') {
      var roadmapId = canonicalRoadmapId(requestedId);
      return Object.prototype.hasOwnProperty.call(pages.roadmap_pages, roadmapId) ? pages.detail_pages[roadmapId] : null;
    }
    if (kind !== 'detail') return null;
    var id = Object.prototype.hasOwnProperty.call(pages.page_aliases, requestedId) ? pages.page_aliases[requestedId] : requestedId;
    return resolveDetailPage(id, pages.detail_pages);
  }

  function ensureSiteCatalog(refreshed) {
    if (refreshed) pageDataRequests.delete(PAGE_CATALOG_URL);
    if (!refreshed && loadedPageCatalog) return Promise.resolve(loadedPageCatalog);
    return requestPageJson(PAGE_CATALOG_URL, function (data) {
      return data && data.version === 'v1' && data.content_mode === 'per-page-v1' &&
        data.pages && data.pages.detail_pages && data.pages.roadmap_pages && data.pages.page_aliases;
    }, !!refreshed).then(function (catalog) {
      hydrateCatalogIds(catalog);
      loadedPageCatalog = catalog;
      return catalog;
    });
  }

  function loadSitePageData(kind, requestedId, refreshed) {
    return ensureSiteCatalog(refreshed).then(function (catalog) {
      var page = requestedContentPage(catalog, kind, requestedId);
      if (!page || (kind === 'detail' && page.type === 'roadmap_page')) return catalog;
      // Only exporter-owned content paths are accepted, never arbitrary URL parameters.
      if (!/^exports\/page-content\/[a-f0-9]{64}\.json$/.test(page.content_url || '')) {
        throw new Error('Invalid content URL');
      }
      return requestPageJson(page.content_url, function (body) {
        return body && body.version === 'v1' && body.id === page.id && typeof body.content_markdown === 'string';
      }).then(function (body) {
        // Do not hydrate the shared catalog: previews and other entries stay metadata-only.
        var detailPages = Object.assign({}, catalog.pages.detail_pages);
        var hydratedPage = Object.assign({}, page, { content_markdown: body.content_markdown });
        for (var bi = 0; bi < BODY_ONLY_FIELDS.length; bi++) {
          var bodyField = BODY_ONLY_FIELDS[bi];
          if (Object.prototype.hasOwnProperty.call(body, bodyField)) hydratedPage[bodyField] = body[bodyField];
        }
        detailPages[page.id] = hydratedPage;
        return Object.assign({}, catalog, { pages: Object.assign({}, catalog.pages, { detail_pages: detailPages }) });
      }).catch(function (error) {
        // A deployment may replace the catalog between the two requests. Refresh once.
        if (error.status === 404 && !refreshed) return loadSitePageData(kind, requestedId, true);
        throw error;
      });
    });
  }

  function handlePageDataError(_error, ids) {
    var first = true;
    var kind = roadmapPageMount ? 'roadmap' : (detailRoot ? 'detail' : 'catalog');
    var id = new URLSearchParams(window.location.search).get('id') || '';
    var page = loadedPageCatalog && requestedContentPage(loadedPageCatalog, kind, id);
    for (var i = 0; i < ids.length; i++) {
      var element = document.getElementById(ids[i]);
      if (!element) continue;
      element.replaceChildren();
      removeLoadingState(element);
      if (!first) continue;
      first = false;
      element.innerHTML = '<p role="alert">页面暂时加载失败，请检查网络后重试。</p>' +
        '<button type="button" class="btn-secondary" data-page-retry>重新加载</button> ' +
        '<a href="index.html#wiki-search">返回首页搜索</a>';
      if (page && page.path) {
        element.innerHTML += ' · <a target="_blank" rel="noopener noreferrer" href="https://github.com/ImChong/Robotics_Notebooks/blob/main/' +
          escapeHtml(page.path.split('/').map(encodeURIComponent).join('/')) + '">打开原文</a>';
      }
      element.querySelector('[data-page-retry]').addEventListener('click', function (event) {
        event.currentTarget.disabled = true;
        event.currentTarget.textContent = '正在重试…';
        startPageDataLoad(true);
      });
    }
  }

  const detailRoot = document.getElementById('detailTitle');
  const roadmapPageMount = document.getElementById('roadmapTitle');
  const homeStatsRoot =
    document.getElementById('heroNodeCount') ||
    document.getElementById('wikiSearchSubtitle') ||
    document.getElementById('homeLatestWikiModule');

  function startPageDataLoad(retry) {
    var kind = roadmapPageMount ? 'roadmap' : (detailRoot ? 'detail' : 'catalog');
    var id = new URLSearchParams(window.location.search).get('id') || '';
    return loadSitePageData(kind, id, retry)
      .then(function (siteData) {
        if (detailRoot) renderDetailPage(siteData);
        if (roadmapPageMount) renderRoadmapPage(siteData);
      })
      .catch(function (error) {
        if (detailRoot) {
          handlePageDataError(error, [
            'detailSummary',
            'detailBreadcrumb',
            'detailMeta',
            'detailTocList',
            'detailContent',
            'detailTagList',
            'detailRelatedList',
            'detailSourceList'
          ]);
        }
        if (roadmapPageMount) {
          handlePageDataError(error, [
            'roadmapSummary',
            'roadmapBreadcrumb',
            'roadmapMeta',
            'roadmapContent',
            'roadmapTocList'
          ]);
        }
      });
  }

  if (detailRoot || roadmapPageMount) {
    if (typeof ensureLinkGraphData === 'function') ensureLinkGraphData().catch(function () {});
    startPageDataLoad(false);
  }

  if (homeStatsRoot) {
    initHeroStatCountUp();
    // 首页紧凑列表最多 5 条新增，home-stats 的 latest_wiki_nodes 一般已够用；
    // 完整时间线与热力图（change-log.html）才需要活动全集，首页不等它。
    var latestWikiMount = document.getElementById('homeLatestWikiModule');
    var latestWikiCompact = !!(latestWikiMount && latestWikiMount.hasAttribute('data-compact'));
    var homeStatsFetch = fetch('exports/home-stats.json').then(function (response) {
      if (!response.ok) throw new Error('HTTP ' + response.status);
      return response.json();
    });
    // 热力图数据可缺席（本地未 make graph 时降级为无热力图，不影响时间线）
    var fetchWikiActivity = function () {
      return fetch('exports/wiki-activity.json')
        .then(function (response) {
          if (!response.ok) throw new Error('HTTP ' + response.status);
          return response.json();
        })
        .then(expandWikiActivity)
        .catch(function (error) {
          console.warn('Wiki activity sync failed:', error);
          return null;
        });
    };
    var wikiActivityFetch = latestWikiCompact ? Promise.resolve(null) : fetchWikiActivity();
    Promise.all([homeStatsFetch, wikiActivityFetch])
      .then(function (results) {
        var stats = results[0];
        // 轻量：只修正 count-up 终值，不重启动画
        renderHomeStats(stats);
        // 重 DOM（热门/枢纽/最新节点）延后，避免与数字翻滚抢主线程造成卡顿
        window.setTimeout(function () {
          renderHotTopics(stats);
          renderHomeHubs(stats);
          renderLatestWikiNode(stats, results[1]);
          // 只有紧凑列表凑不满 5 条新增时才回填，这时才需要活动全集
          if (latestWikiCompact &&
              collectHomeCompactAddedNodes(homeLatestItemsOf(stats), null, 5).length < 5) {
            fetchWikiActivity().then(function (activity) {
              if (activity) renderLatestWikiNode(stats, activity);
            });
          }
        }, 0);
      })
      .catch(function (error) {
        console.warn('Home stats sync failed:', error);
        // 统计失败时动画已用 HTML fallback 在跑；此处无需重播
        renderHomeStats(null);
        var failedMounts = [
          document.getElementById('homeLatestWikiModule'),
          document.getElementById('homeHubPanelAll')
        ];
        for (var fmi = 0; fmi < failedMounts.length; fmi++) {
          var mount = failedMounts[fmi];
          if (!mount) continue;
          mount.classList.remove('data-loading');
          mount.innerHTML = '<p class="data-meta">统计加载失败，请稍后刷新。</p>';
        }
      });
  }

  // 完整互链榜单页：独立拉取 hub-rankings.json（全量，不塞进 home-stats）
  var hubsPageRoot = document.getElementById('hubsPanelAll');
  if (hubsPageRoot) {
    fetch('exports/hub-rankings.json')
      .then(function (response) {
        if (!response.ok) throw new Error('HTTP ' + response.status);
        return response.json();
      })
      .then(function (rankings) {
        renderHubsPage(rankings);
      })
      .catch(function (error) {
        console.warn('Hub rankings sync failed:', error);
        hubsPageRoot.classList.remove('data-loading');
        hubsPageRoot.innerHTML = '<p class="data-meta">互链榜单加载失败，请稍后刷新。</p>';
      });
  }

  // ── 首页路线预览：新版按技术领域和地区，旧版按时间 ──────
  function setUntilFoundHidden(el, hide) {
    if (!el) return;
    if (hide) {
      el.setAttribute('hidden', 'until-found');
    } else {
      el.removeAttribute('hidden');
    }
  }
  var homePreviewMedia = null;
  try {
    homePreviewMedia = window.matchMedia('(max-width: 860px)');
  } catch { /* 无 matchMedia 时沿用桌面预览，窄屏样式仍提供首屏兜底 */ }
  var routeToggle = document.getElementById('homeRouteToggle');
  var routeLinks = document.getElementById('homeRouteLinks');
  var mainRouteCount = document.getElementById('heroMainRouteCount');
  var depthRouteCount = document.getElementById('heroDepthRouteCount');
  var mainRouteCard = document.getElementById('home-start-main-route');
  var moreRoutesCard = document.getElementById('home-more-routes');
  var companyCount = document.getElementById('heroCompanyCount');
  var orgRoutesCard = document.getElementById('home-org-routes');
  var companyRoutesCard = orgRoutesCard;
  var labCount = document.getElementById('heroLabCount');
  var labRoutesCard = orgRoutesCard;
  var routeSearch = document.getElementById('homeRouteSearch');
  var routeSearchEmpty = document.getElementById('homeRouteSearchEmpty');
  var orgSearch = document.getElementById('homeOrgSearch');
  var companySearchEmpty = document.getElementById('homeCompanySearchEmpty');
  var labSearchEmpty = document.getElementById('homeLabSearchEmpty');
  function syncOrgSearchPlaceholder(tabName) {
    if (!orgSearch) return;
    var sourceZh = tabName === 'lab' ? '搜索实验室路线…' : '搜索公司路线…';
    orgSearch.setAttribute('data-home-placeholder-source', sourceZh);
    var isEn = document.documentElement.lang === 'en';
    orgSearch.placeholder = tabName === 'lab'
      ? (isEn ? 'Search lab roadmaps…' : sourceZh)
      : (isEn ? 'Search company roadmaps…' : sourceZh);
  }
  // 公司 / 实验室标签切换：同一张卡内只显示一个面板
  var orgQueries = { company: '', lab: '' };
  function orgSearchValue(name) {
    var current = orgRoutesCard && orgRoutesCard.querySelector('[data-org-tab].is-active');
    return current && current.dataset.orgTab === name && orgSearch ? orgSearch.value : orgQueries[name];
  }
  function showOrgTab(name) {
    if (!orgRoutesCard) return;
    var current = orgRoutesCard.querySelector('[data-org-tab].is-active');
    if (orgSearch && current && current.dataset.orgTab !== name) {
      orgQueries[current.dataset.orgTab] = orgSearch.value;
      orgSearch.value = orgQueries[name];
    }
    syncOrgSearchPlaceholder(name);
    animateHomeLinksToggle(homeToggleCards(orgRoutesCard), function () {
      var tabs = orgRoutesCard.querySelectorAll('[data-org-tab]');
      for (var oti = 0; oti < tabs.length; oti++) {
        var on = tabs[oti].getAttribute('data-org-tab') === name;
        tabs[oti].classList.toggle('is-active', on);
        tabs[oti].setAttribute('aria-selected', on ? 'true' : 'false');
        tabs[oti].tabIndex = on ? 0 : -1;
        var panel = document.getElementById(tabs[oti].getAttribute('aria-controls'));
        if (panel) {
          setUntilFoundHidden(panel, !on);
          if (on) {
            if (name === 'lab' && typeof setHomeLabsExpanded === 'function') {
              setHomeLabsExpanded(labToggle ? labToggle.getAttribute('aria-expanded') === 'true' : false);
            } else if (name === 'company' && typeof setHomeCompaniesExpanded === 'function') {
              setHomeCompaniesExpanded(companyToggle ? companyToggle.getAttribute('aria-expanded') === 'true' : false);
            }
            syncHomeLinksScrollbar(panel.querySelector('.home-entry-route-links'));
          }
        }
      }
    }, []);
  }
  if (orgRoutesCard) {
    orgRoutesCard.querySelector('.home-org-tabs').addEventListener('click', function (event) {
      var tab = event.target.closest('[data-org-tab]');
      if (tab) showOrgTab(tab.getAttribute('data-org-tab'));
    });
    orgRoutesCard.querySelector('.home-org-tabs').addEventListener('keydown', function (event) {
      var tab = event.target.closest('[data-org-tab]');
      if (!tab) return;
      var tabs = Array.prototype.slice.call(orgRoutesCard.querySelectorAll('[data-org-tab]'));
      var index = tabs.indexOf(tab);
      if (event.key === 'ArrowRight') index = (index + 1) % tabs.length;
      else if (event.key === 'ArrowLeft') index = (index + tabs.length - 1) % tabs.length;
      else if (event.key === 'Home') index = 0;
      else if (event.key === 'End') index = tabs.length - 1;
      else return;
      event.preventDefault();
      showOrgTab(tabs[index].getAttribute('data-org-tab'));
      tabs[index].focus();
    });
  }
  var BORDER_TRACE_MS = 2400;
  var TOGGLE_HINT_MS = 1800;
  // 目标接近落点即开启动画，避免干等 scrollend / 长 fallback 造成「点一下卡住」
  var SCROLL_ALIGN_TOLERANCE_PX = 56;
  var SCROLL_ALIGN_FALLBACK_MS = 420;
  var prefersReducedMotion = false;
  try {
    prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    prefersReducedMotion = false;
  }
  // 搜索索引预取钩子：搜索模块初始化后替换；供入口卡 pointerdown / idle 调用
  var prefetchWikiSearchIndex = function () {};

  // 展开态列表出现滚动条时实测其宽度写入 --links-sb（样式用负右外边距抵消），胶囊不因滚动条变窄而跳动
  function syncHomeLinksScrollbar(links) {
    if (!links) return;
    if (!links.classList.contains('is-expanded') && !links.classList.contains('is-filtering')) {
      links.style.removeProperty('--links-sb');
      if (links.scrollTop) links.scrollTop = 0;
      return;
    }
    var flushScrollbar = function () {
      links._sbRaf = 0;
      links.style.removeProperty('--links-sb');
      if (!links.classList.contains('is-expanded') && !links.classList.contains('is-filtering')) {
        if (links.scrollTop) links.scrollTop = 0;
        return;
      }
      links.style.setProperty('--links-sb', (links.offsetWidth - links.clientWidth) + 'px');
    };
    if (typeof window === 'undefined' || typeof window.requestAnimationFrame !== 'function') {
      flushScrollbar();
      return;
    }
    if (links._sbRaf) return;
    links._sbRaf = window.requestAnimationFrame(flushScrollbar);
  }

  // 每条路线只有一个真实链接。切换旧版时恢复原有的年代顺序和全局预览。
  var researchGroups = [
    ['control', '硬件与控制', 'motor'],
    ['learning', '策略学习', 'graduation'],
    ['model', '具身模型', 'layers'],
    ['sim', '数据与仿真', 'digital-twin'],
    ['task', '任务与应用', 'robot-arm']
  ];
  var regionGroups = [['domestic', '国内'], ['overseas', '海外']];

  function groupHomeLinks(links, groups) {
    if (!links) return;
    var items = Array.from(links.querySelectorAll('a'));
    var research = links === routeLinks;
    var years = new Map();
    var buckets = new Map(groups.map(function (group) { return [group[0], []]; }));
    items.forEach(function (link) {
      if (link.dataset.foundedYear) {
        var year = document.createElement('span');
        year.className = 'org-year';
        year.textContent = link.dataset.foundedYear;
        years.set(link, year);
      }
      var key = link.dataset.group;
      if (!buckets.has(key)) {
        key = 'other';
        if (!buckets.has(key)) {
          buckets.set(key, []);
          groups = groups.concat([['other', '其他']]);
        }
      }
      buckets.get(key).push(link);
    });
    var sections = [];
    groups.forEach(function (group) {
      var children = buckets.get(group[0]);
      if (!children.length) return;
      if (research) {
        children.sort(function (a, b) {
          return Number(b.hasAttribute('data-preview')) - Number(a.hasAttribute('data-preview'));
        });
      }
      var section = document.createElement('div');
      section.className = 'directory-group';
      var heading = document.createElement('h4');
      if (group[2] && window.RNIcons) heading.innerHTML = window.RNIcons.svg(group[2]);
      var name = document.createElement('span');
      name.setAttribute('data-home-copy', '');
      name.textContent = group[1];
      var size = document.createElement('small');
      heading.append(name, size);
      var list = document.createElement('div');
      list.className = 'directory-items';
      section.append(heading, list);
      sections.push({ section: section, list: list, size: size, items: children });
    });
    function regroup() {
      var grouped = document.documentElement.dataset.ui === 'tech';
      links.classList.toggle('is-grouped', grouped);
      if (grouped) {
        years.forEach(function (year, link) { link.appendChild(year); });
        sections.forEach(function (group) { group.list.append(...group.items); });
        links.replaceChildren(...sections.map(function (group) { return group.section; }));
        document.dispatchEvent(new CustomEvent('rn:i18n-refresh', { detail: links }));
      } else {
        years.forEach(function (year) { year.remove(); });
        links.replaceChildren(...items);
      }
    }
    regroup();
    window.addEventListener('rn:uichange', regroup);
    return function (expanded, attribute, filter) {
      var mobile = homePreviewMedia && homePreviewMedia.matches;
      var count = research ? (mobile ? 2 : 3) : (mobile ? 3 : 5);
      sections.forEach(function (group) {
        var matched = 0;
        group.items.forEach(function (link, index) {
          if (!filter) {
            var extra = index >= count;
            link.toggleAttribute(attribute, extra);
            setUntilFoundHidden(link, extra && !expanded);
          }
          if (!filter || !link.hidden) matched++;
        });
        group.size.textContent = String(matched);
        group.section.hidden = !matched;
      });
    };
  }

  var groupPreviews = new Map();
  function setupDirectory(links, groups) {
    if (links) groupPreviews.set(links, groupHomeLinks(links, groups));
  }
  setupDirectory(routeLinks, researchGroups);

  // 浮窗与入口共用当前显示名称，语言切换后关闭旧提示。
  if (routeLinks) {
    var note = document.createElement('div');
    note.id = 'homeRouteNote';
    note.setAttribute('role', 'tooltip');
    note.hidden = true;
    document.body.appendChild(note);
    var activeRoute;
    function closeRouteNote() {
      if (activeRoute) activeRoute.removeAttribute('aria-describedby');
      activeRoute = null;
      note.hidden = true;
    }
    function openRouteNote(event) {
      if (event.pointerType === 'touch') return;
      var link = event.target.closest('a[data-note]');
      if (!link || link === activeRoute) return;
      closeRouteNote();
      activeRoute = link;
      link.setAttribute('aria-describedby', note.id);
      var description = document.documentElement.lang === 'en' ? link.dataset.noteEn : link.dataset.note;
      note.textContent = link.textContent.split('（')[0].trim() + ' — ' + description;
      note.hidden = false;
      var rect = link.getBoundingClientRect();
      var x = rect.left + (rect.width - note.offsetWidth) / 2;
      var above = rect.top - note.offsetHeight - 8;
      note.style.left = Math.max(12, Math.min(x, window.innerWidth - note.offsetWidth - 12)) + 'px';
      note.style.top = (above > 72 ? above : rect.bottom + 8) + 'px';
    }
    document.addEventListener('rn:home-language-change', closeRouteNote);
    window.addEventListener('rn:uichange', closeRouteNote);
    routeLinks.addEventListener('pointerover', openRouteNote);
    routeLinks.addEventListener('pointerout', function (event) {
      if (activeRoute && !activeRoute.contains(event.relatedTarget)) closeRouteNote();
    });
    routeLinks.addEventListener('focusin', openRouteNote);
    routeLinks.addEventListener('focusout', closeRouteNote);
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && activeRoute) {
        event.preventDefault();
        closeRouteNote();
      }
    });
    window.addEventListener('scroll', closeRouteNote, { passive: true, capture: true });
    window.addEventListener('resize', closeRouteNote);
  }

  function applyHomeLinksFilter(links, toggle, emptyEl, query) {
    if (!links) return false;
    var q = String(query || '').trim().toLowerCase();
    if (!q) {
      links.classList.remove('is-filtering');
      links.hidden = false;
      if (emptyEl) emptyEl.hidden = true;
      return false;
    }
    links.classList.add('is-filtering');
    links.classList.remove('is-expanded');
    var items = links.querySelectorAll('a');
    var matched = 0;
    for (var fi = 0; fi < items.length; fi++) {
      var group = items[fi].closest('.directory-group');
      var heading = group && group.querySelector('h4 span');
      var groupName = heading ? heading.dataset.searchNames || heading.textContent : '';
      var haystack = [items[fi].textContent, items[fi].dataset.searchNames, groupName,
        items[fi].getAttribute('href')].join(' ').toLowerCase();
      var hit = haystack.indexOf(q) !== -1;
      items[fi].hidden = !hit;
      if (hit) matched++;
    }
    links.hidden = matched === 0;
    if (toggle) toggle.hidden = true;
    if (links.classList.contains('is-grouped')) groupPreviews.get(links)(false, null, true);
    if (emptyEl) emptyEl.hidden = matched > 0;
    syncHomeLinksScrollbar(links);
    return true;
  }

  function syncHomePreviewItems(links, attribute, expanded, latest) {
    var items = links.querySelectorAll('a');
    if (links.classList.contains('is-grouped')) {
      groupPreviews.get(links)(expanded, attribute, false);
      return links.querySelectorAll('[' + attribute + ']');
    }
    var count = homePreviewMedia && homePreviewMedia.matches ? 4 : 8;
    for (var pi = 0; pi < items.length; pi++) {
      var extra = latest ? pi < items.length - count : pi >= count;
      items[pi].toggleAttribute(attribute, extra);
      setUntilFoundHidden(items[pi], extra && !expanded);
    }
    return links.querySelectorAll('[' + attribute + ']');
  }

  function setHomeRoutesExpanded(expanded) {
    if (!routeToggle || !routeLinks) return;
    routeToggle.setAttribute('aria-expanded', expanded ? 'true' : 'false');
    if (applyHomeLinksFilter(routeLinks, routeToggle, routeSearchEmpty, routeSearch && routeSearch.value)) return;
    var extras = syncHomePreviewItems(routeLinks, 'data-route-extra', expanded, true);
    routeToggle.hidden = extras.length === 0;
    routeToggle.textContent = expanded ? '收起纵深路线 ↑' : '展开全部 ' + routeLinks.querySelectorAll('a').length + ' 条纵深路线 ↓';
    if (routeLinks) {
      routeLinks.classList.toggle('is-expanded', !!expanded);
      syncHomeLinksScrollbar(routeLinks);
    }
  }

  function playCardBorderTrace(card, onDone) {
    if (!card) {
      if (onDone) onDone();
      return;
    }
    var finished = false;
    // 取消上一轮尚未挂载的 rAF 描边，避免连点叠多个 SVG
    var traceGen = (card._homeBorderTraceGen || 0) + 1;
    card._homeBorderTraceGen = traceGen;
    var prevSvg = card.querySelector('.home-border-trace-svg');
    if (prevSvg) prevSvg.remove();

    // 绝对定位含块是 padding edge，而可见描边应对齐 border-box。
    // 旧实现用 offsetWidth 画 viewBox、CSS 用 padding-box 的 inset/% 定尺寸，
    // 在亚像素宽度与各分辨率下会左右/上下不对称外扩并缩放错位。
    var pad = 2;
    var stroke = 2.5;
    var inset = stroke / 2;
    // 图谱预览等模块常带 overflow:hidden，描边外扩时需临时放开以免被裁切
    var prevOverflow = card.style.overflow;
    var overflowWasForced = false;

    var svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'home-border-trace-svg');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');

    var rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    rect.setAttribute('pathLength', '100');
    svg.appendChild(rect);

    function layoutTraceSvg(style) {
      style = style || window.getComputedStyle(card);
      var bl = parseFloat(style.borderLeftWidth) || 0;
      var bt = parseFloat(style.borderTopWidth) || 0;
      var box = card.getBoundingClientRect();
      var bw = Math.max(box.width, 0);
      var bh = Math.max(box.height, 0);
      var w = Math.max(bw + pad * 2, 1);
      var h = Math.max(bh + pad * 2, 1);
      var parsedRadius = parseFloat(style.borderTopLeftRadius);
      var cardRadius = Number.isFinite(parsedRadius) ? parsedRadius : 12;
      var radius = cardRadius > 0 ? Math.min(cardRadius + pad, w / 2, h / 2) : 0;

      svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
      // 相对 padding edge 左移 border+pad，使 SVG 对称外扩于 border-box
      svg.style.left = (-bl - pad) + 'px';
      svg.style.top = (-bt - pad) + 'px';
      svg.style.width = w + 'px';
      svg.style.height = h + 'px';

      rect.setAttribute('x', String(inset));
      rect.setAttribute('y', String(inset));
      rect.setAttribute('width', String(Math.max(w - stroke, 0)));
      rect.setAttribute('height', String(Math.max(h - stroke, 0)));
      rect.setAttribute('rx', String(radius));
      rect.setAttribute('ry', String(radius));
    }

    function finish(fromCancel) {
      if (finished) return;
      finished = true;
      if (card._homeBorderTraceGen === traceGen) {
        card.classList.remove('is-border-tracing');
      }
      if (overflowWasForced) {
        if (prevOverflow) card.style.overflow = prevOverflow;
        else card.style.removeProperty('overflow');
      }
      if (resizeObserver) {
        try { resizeObserver.disconnect(); } catch { /* ignore */ }
        resizeObserver = null;
      }
      if (svg.parentNode) svg.parentNode.removeChild(svg);
      rect.removeEventListener('animationend', onAnimEnd);
      window.clearTimeout(fallbackTimer);
      if (onDone && !fromCancel) onDone();
    }
    function onAnimEnd(event) {
      if (event.animationName === 'home-border-trace-dash') finish(false);
    }

    var resizeObserver = null;
    var fallbackTimer = 0;
    card.classList.add('is-border-tracing');

    // 推迟到下一帧再读样式/挂载 SVG，避免与 scrollIntoView 首帧抢主线程造成点击卡顿
    requestAnimationFrame(function () {
      if (finished || card._homeBorderTraceGen !== traceGen) {
        finish(true);
        return;
      }
      var style = window.getComputedStyle(card);
      if (style.overflow !== 'visible') {
        card.style.overflow = 'visible';
        overflowWasForced = true;
      }
      layoutTraceSvg(style);
      card.appendChild(svg);
      if (typeof ResizeObserver !== 'undefined') {
        resizeObserver = new ResizeObserver(function () {
          if (!finished && card._homeBorderTraceGen === traceGen) layoutTraceSvg();
        });
        resizeObserver.observe(card);
      }
      rect.addEventListener('animationend', onAnimEnd);
      fallbackTimer = window.setTimeout(function () { finish(false); }, BORDER_TRACE_MS);
    });
  }

  /** 描边结束后对 CTA 文案闪两下（纵深「展开…」/ 图谱「打开完整图谱」共用） */
  function pulseHintElement(el) {
    if (!el) return;
    if (el._pulseHintTimer) {
      window.clearTimeout(el._pulseHintTimer);
      el._pulseHintTimer = 0;
    }
    el.classList.remove('is-pulse-hint');
    void el.offsetWidth;
    el.classList.add('is-pulse-hint');
    el._pulseHintTimer = window.setTimeout(function () {
      el.classList.remove('is-pulse-hint');
      el._pulseHintTimer = 0;
    }, TOGGLE_HINT_MS);
  }

  function pulseRouteToggleHint() {
    pulseHintElement(routeToggle);
  }

  function pulseCompanyToggleHint() {
    pulseHintElement(document.getElementById('homeCompanyToggle'));
  }

  function pulseMiniGraphExpandHint() {
    pulseHintElement(document.getElementById('mini-graph-expand'));
    pulseHintElement(document.getElementById('mini-graph-open-btn'));
  }

  function getScrollPaddingTopPx() {
    try {
      var raw = window.getComputedStyle(document.documentElement).scrollPaddingTop;
      var px = parseFloat(raw);
      return Number.isFinite(px) ? px : 0;
    } catch {
      return 0;
    }
  }

  /** block: 'center' | 'start' — 判断目标是否已接近 scrollIntoView 落点 */
  function isEntryCardNearAlign(card, block) {
    var rect = card.getBoundingClientRect();
    var viewH = window.innerHeight || document.documentElement.clientHeight || 0;
    if (viewH <= 0) return true;
    if (block === 'start') {
      var expectedTop = getScrollPaddingTopPx();
      return Math.abs(rect.top - expectedTop) <= SCROLL_ALIGN_TOLERANCE_PX;
    }
    var cardMid = rect.top + rect.height / 2;
    var viewMid = viewH / 2;
    return Math.abs(cardMid - viewMid) <= SCROLL_ALIGN_TOLERANCE_PX;
  }

  /**
   * 将入口卡滚入视口后回调（接近落点即触发，避免干等 scrollend）。
   * @param {string} [block='center'] 'center'（Hero 路线数字）或 'start'（项目查询 / 知识图谱顶对齐）
   */
  function scrollEntryCardIntoView(card, hash, onReady, block) {
    block = block === 'start' ? 'start' : 'center';
    if (!card) {
      if (onReady) onReady();
      return;
    }
    if (hash && window.history && typeof window.history.replaceState === 'function') {
      window.history.replaceState(null, '', hash);
    }
    var done = false;
    var rafId = 0;
    var fallbackTimer = 0;
    function ready() {
      if (done) return;
      done = true;
      window.clearTimeout(fallbackTimer);
      window.removeEventListener('scrollend', onScrollEnd);
      if (rafId) window.cancelAnimationFrame(rafId);
      if (onReady) onReady();
    }
    function onScrollEnd() { ready(); }

    if (isEntryCardNearAlign(card, block)) {
      rafId = window.requestAnimationFrame(function () { ready(); });
      return;
    }

    card.scrollIntoView({
      behavior: prefersReducedMotion ? 'auto' : 'smooth',
      block: block,
      inline: 'nearest'
    });

    if (prefersReducedMotion) {
      rafId = window.requestAnimationFrame(function () { ready(); });
      return;
    }

    window.addEventListener('scrollend', onScrollEnd, { once: true });
    function pollNearAlign() {
      if (done) return;
      if (isEntryCardNearAlign(card, block)) {
        ready();
        return;
      }
      rafId = window.requestAnimationFrame(pollNearAlign);
    }
    rafId = window.requestAnimationFrame(pollNearAlign);
    fallbackTimer = window.setTimeout(ready, SCROLL_ALIGN_FALLBACK_MS);
  }

  /** Hero 主路线 / 纵深路线：滚到视口垂直中心 */
  function scrollEntryCardToCenter(card, hash, onReady) {
    scrollEntryCardIntoView(card, hash, onReady, 'center');
  }

  /** 展开 / 收起路线按钮组：桌面端联动，窄屏端保持各自独立。 */
  function homeListsLinked() {
    return !homePreviewMedia || !homePreviewMedia.matches;
  }
  function homeToggleCards(card) {
    return homeListsLinked() ? [moreRoutesCard, orgRoutesCard].filter(Boolean) : [card];
  }

  // 两栏共享网格行。先一起测量，再一次性切换内容，避免一栏的动画高度干扰另一栏。
  function animateHomeLinksToggle(cards, applyToggle, extraGroups) {
    if (prefersReducedMotion || !cards.every(function (card) { return card && typeof card.animate === 'function'; })) {
      applyToggle();
      return;
    }
    var starts = cards.map(function (card) { return card.getBoundingClientRect().height; });
    cards.forEach(function (card) {
      if (card._homeLinksAnim) card._homeLinksAnim.cancel();
    });
    applyToggle();
    var ends = cards.map(function (card) { return card.getBoundingClientRect().height; });
    cards.forEach(function (card, i) {
      if (Math.abs(ends[i] - starts[i]) <= 1) return;
      card._homeLinksAnim = card.animate(
        [{ height: starts[i] + 'px', overflow: 'hidden' }, { height: ends[i] + 'px', overflow: 'hidden' }],
        { duration: 380, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
      );
    });
    // 各栏独立从第 0 项开始淡入，避免右栏等左栏播完才出现。
    extraGroups.forEach(function (extras) {
      extras.forEach(function (link, index) {
        link.animate(
          [{ opacity: 0 }, { opacity: 1 }],
          { duration: 300, delay: Math.min(index * 16, 320), easing: 'cubic-bezier(0.22, 1, 0.36, 1)', fill: 'backwards' }
        );
      });
    });
  }

  // 首页「公司路线」卡
  var companyToggle = document.getElementById('homeCompanyToggle');
  var companyLinks = document.getElementById('homeCompanyLinks');
  function sortHomeOrgLinks(links) {
    var items = Array.prototype.slice.call(links.querySelectorAll('a'));
    function route(link) {
      return {
        founded_year: link.getAttribute('data-founded-year'),
        nodes: [{ date: link.getAttribute('data-first-node-date') }]
      };
    }
    items.sort(function (a, b) { return window.OrgRouteOrder.compare(route(a), route(b)); });
    items.forEach(function (link) { links.appendChild(link); });
    setupDirectory(links, regionGroups);
  }
  function setHomeCompaniesExpanded(expanded) {
    if (!companyToggle || !companyLinks) return;
    companyToggle.setAttribute('aria-expanded', expanded ? 'true' : 'false');
    if (applyHomeLinksFilter(companyLinks, companyToggle, companySearchEmpty, orgSearchValue('company'))) return;
    var extras = syncHomePreviewItems(companyLinks, 'data-company-extra', expanded, false);
    companyToggle.hidden = extras.length === 0;
    companyLinks.classList.toggle('is-expanded', expanded);
    syncHomeLinksScrollbar(companyLinks);
    companyToggle.textContent = expanded
      ? '收起公司列表 ↑'
      : '展开全部 ' + companyLinks.querySelectorAll('a').length + ' 家公司 ↓';
  }
  if (companyLinks) sortHomeOrgLinks(companyLinks);
  // 公司 / 实验室均优先成立年份，缺失时取最早节点日期；预览前先排序。
  var labToggle = document.getElementById('homeLabToggle');
  var labLinks = document.getElementById('homeLabLinks');
  function setHomeLabsExpanded(expanded) {
    if (!labToggle || !labLinks) return;
    labToggle.setAttribute('aria-expanded', String(expanded));
    if (applyHomeLinksFilter(labLinks, labToggle, labSearchEmpty, orgSearchValue('lab'))) return;
    var extras = syncHomePreviewItems(labLinks, 'data-lab-extra', expanded, false);
    labToggle.hidden = extras.length === 0;
    labLinks.classList.toggle('is-expanded', expanded);
    syncHomeLinksScrollbar(labLinks);
    labToggle.textContent = expanded
      ? '收起实验室列表 ↑'
      : '展开全部 ' + labLinks.querySelectorAll('a').length + ' 个实验室 ↓';
  }
  if (labLinks) sortHomeOrgLinks(labLinks);

  var homeLists = [];
  if (routeToggle && routeLinks) {
    setHomeRoutesExpanded(false);
    homeLists.push({ toggle: routeToggle, links: routeLinks, card: moreRoutesCard, set: setHomeRoutesExpanded, extra: 'data-route-extra' });
  }
  if (companyToggle && companyLinks) {
    setHomeCompaniesExpanded(false);
    homeLists.push({ toggle: companyToggle, links: companyLinks, card: orgRoutesCard, set: setHomeCompaniesExpanded, extra: 'data-company-extra' });
  }
  if (labToggle && labLinks) {
    setHomeLabsExpanded(false);
    homeLists.push({ toggle: labToggle, links: labLinks, card: orgRoutesCard, set: setHomeLabsExpanded, extra: 'data-lab-extra' });
  }

  function isHomeListExpanded(list) {
    return list.toggle.getAttribute('aria-expanded') === 'true';
  }

  // 桌面端同步两个机构标签的状态。筛选只影响本栏展示，清空后恢复最近一次展开状态。
  function changeHomeList(source, expanded, animate) {
    var targets = homeListsLinked() ? homeLists : [source];
    function apply() {
      targets.forEach(function (list) { list.set(expanded); });
    }
    if (!animate) return apply();
    var extraGroups = [];
    if (expanded) {
      targets.forEach(function (list) {
        if (!list.toggle.hidden && !list.links.closest('[hidden]')) {
          extraGroups.push(list.links.querySelectorAll('[' + list.extra + ']'));
        }
      });
    }
    animateHomeLinksToggle(homeToggleCards(source.card), apply, extraGroups);
  }

  homeLists.forEach(function (list) {
    list.toggle.addEventListener('click', function () {
      changeHomeList(list, !isHomeListExpanded(list), true);
    });
    var panel = list.links.closest('.home-org-panel');
    (panel || list.links).addEventListener('beforematch', function () {
      if (panel) showOrgTab(list.links === labLinks ? 'lab' : 'company');
      changeHomeList(list, true, false);
    });
  });

  if (routeSearch && routeToggle) {
    routeSearch.addEventListener('input', function () {
      setHomeRoutesExpanded(routeToggle.getAttribute('aria-expanded') === 'true');
    });
  }
  if (orgSearch && orgRoutesCard) {
    orgSearch.addEventListener('input', function () {
      var activeTab = orgRoutesCard.querySelector('.home-org-tab.is-active');
      var tabName = activeTab ? activeTab.getAttribute('data-org-tab') : 'company';
      if (tabName === 'lab') {
        setHomeLabsExpanded(labToggle ? labToggle.getAttribute('aria-expanded') === 'true' : false);
      } else {
        setHomeCompaniesExpanded(companyToggle ? companyToggle.getAttribute('aria-expanded') === 'true' : false);
      }
    });
  }

  function syncHomeListControls() {
    var linked = homeListsLinked();
    var controls = homeLists.map(function (list) { return list.links.id; }).join(' ');
    homeLists.forEach(function (list) {
      list.toggle.setAttribute('aria-controls', linked ? controls : list.links.id);
    });
  }
  syncHomeListControls();

  function refreshHomeRoutePreviews() {
    syncHomeListControls();
    // 从窄屏回到桌面时保留已展开的内容，避免突然收起用户正在浏览的列表。
    var linked = homeListsLinked();
    var expanded = linked && homeLists.some(isHomeListExpanded);
    homeLists.forEach(function (list) {
      list.set(linked ? expanded : isHomeListExpanded(list));
    });
  }
  if (routeLinks) window.addEventListener('rn:uichange', refreshHomeRoutePreviews);
  if (homePreviewMedia && (routeLinks || companyLinks || labLinks)) {
    if (typeof homePreviewMedia.addEventListener === 'function') {
      homePreviewMedia.addEventListener('change', refreshHomeRoutePreviews);
    } else if (typeof homePreviewMedia.addListener === 'function') {
      homePreviewMedia.addListener(refreshHomeRoutePreviews);
    }
  }

  // ── 首页入口卡指针光斑：把指针相对卡片的坐标写入 --spot-x / --spot-y（样式见 style.css） ──
  var homeEntryGrid = document.querySelector('.home-entry-grid');
  var finePointer = false;
  try {
    finePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
  } catch { /* 老浏览器无 matchMedia：不启用光斑 */ }
  if (homeEntryGrid && finePointer && !prefersReducedMotion) {
    var spotCard = null;
    var spotX = 0;
    var spotY = 0;
    var spotRaf = 0;
    homeEntryGrid.addEventListener('pointermove', function (event) {
      var card = event.target.closest('.home-entry-card');
      if (!card) return;
      spotCard = card;
      spotX = event.clientX;
      spotY = event.clientY;
      if (spotRaf) return;
      spotRaf = window.requestAnimationFrame(function () {
        spotRaf = 0;
        var rect = spotCard.getBoundingClientRect();
        spotCard.style.setProperty('--spot-x', (spotX - rect.left) + 'px');
        spotCard.style.setProperty('--spot-y', (spotY - rect.top) + 'px');
      });
    });
  }

  // ── 点阵随指针点亮（全站，样式见 style.css「点阵随指针点亮」）：
  //    body 底纹由固定小层 .dot-glow 跟随指针；自带点阵的 .dot-glow-host 容器写入指针相对容器的坐标。
  //    图谱页（#graph-wrap）不启用：指针在画布上探索节点，点亮会干扰 ──
  if (finePointer && !prefersReducedMotion && !document.getElementById('graph-wrap')) {
    var DOT_GLOW_RADIUS = 170; // 与 .dot-glow 宽高的一半、遮罩半径一致
    var dotGlow = document.createElement('div');
    dotGlow.className = 'dot-glow';
    dotGlow.setAttribute('aria-hidden', 'true');
    document.body.appendChild(dotGlow);
    var dotGlowHosts = document.querySelectorAll('.dot-glow-host');
    var glowX = 0;
    var glowY = 0;
    var glowActive = false;
    var glowRaf = 0;
    var renderDotGlow = function () {
      glowRaf = 0;
      var isClassicUi = document.documentElement.getAttribute('data-ui') === 'classic';
      var activeNow = glowActive && isClassicUi;
      dotGlow.classList.toggle('is-active', activeNow);
      if (activeNow) {
        var left = glowX - DOT_GLOW_RADIUS;
        var top = glowY - DOT_GLOW_RADIUS;
        dotGlow.style.transform = 'translate(' + left + 'px, ' + top + 'px)';
        // body 底纹从文档原点平铺：换算成相对本层左上角的偏移，滚动后点位仍重合
        dotGlow.style.backgroundPosition = (-left - window.scrollX) + 'px ' + (-top - window.scrollY) + 'px';
      }
      for (var hi = 0; hi < dotGlowHosts.length; hi++) {
        var host = dotGlowHosts[hi];
        var rect = host.getBoundingClientRect();
        // 指针在容器外但光圈仍会覆盖容器边缘时也点亮，避免贴边处光圈被截断
        var near = activeNow &&
          glowX > rect.left - DOT_GLOW_RADIUS && glowX < rect.right + DOT_GLOW_RADIUS &&
          glowY > rect.top - DOT_GLOW_RADIUS && glowY < rect.bottom + DOT_GLOW_RADIUS;
        host.classList.toggle('is-dot-glow', near);
        if (near) {
          host.style.setProperty('--glow-x', (glowX - rect.left) + 'px');
          host.style.setProperty('--glow-y', (glowY - rect.top) + 'px');
        }
      }
    };
    var scheduleDotGlow = function () {
      if (!glowRaf) glowRaf = window.requestAnimationFrame(renderDotGlow);
    };
    document.addEventListener('pointermove', function (event) {
      if (event.pointerType === 'touch') return;
      glowX = event.clientX;
      glowY = event.clientY;
      // 顶栏是毛玻璃，底纹点阵在其下不可见
      glowActive = !(event.target.closest && event.target.closest('.site-header'));
      scheduleDotGlow();
    }, { passive: true });
    // 指针移出窗口
    document.addEventListener('pointerout', function (event) {
      if (event.relatedTarget) return;
      glowActive = false;
      scheduleDotGlow();
    });
    window.addEventListener('scroll', function () {
      if (glowActive) scheduleDotGlow();
    }, { passive: true });
  }

  // ── 滚动入场（全站，图谱页除外）：首屏以下的区块 / 列表行进入视口时淡入上移，同一批依次错开 ──────────
  // 只隐藏登记时完全位于视口下方的元素：首屏不闪、JS 失败时内容照常可见、截图不留白。
  // 列表与正文多为异步渲染，用 MutationObserver 登记后来插入（或取消 hidden）的元素；
  // 祖先仍在等待入场时子元素不再单独登记，随祖先一起出现，避免位移叠加。
  if (!routeLinks && !document.getElementById('graph-wrap') && !prefersReducedMotion && typeof IntersectionObserver !== 'undefined') {
    var REVEAL_MS = 800;
    var REVEAL_STAGGER_MS = 70;
    var REVEAL_BATCH_MAX = 1000;
    var REVEAL_SELECTOR = [
      '#home-start .home-entry-card',
      'main > .section:not(#home-start) > .container:not(.detail-content-layout) > :not([role="tooltip"])',
      '.updates-day', // 更新日志：按日
      // 互链榜单行 / 公司时间轴节点是 display:contents（无盒子），改由行内单元格入场，同行共用延迟
      '.home-hub-row > *',
      '.co-timeline > li > *',
      '.detail-content-main > section:not(#detail-content-body):not(#roadmap-content)', // 详情页正文外区块
      '.roadmap-flow-section',
      '.detail-markdown-body > :not(.roadmap-timeline)', // 详情 / 路线正文：段落级
      '.roadmap-timeline-item' // 路线正文时间轴：按阶段
    ].join(', ');
    var revealSeen = new WeakSet();
    var revealMain = document.querySelector('main');
    var finishReveal = function (el) {
      el.classList.remove('scroll-reveal', 'is-revealed');
      el.style.removeProperty('--reveal-delay');
    };
    // 不收缩视口底边：页面末尾的元素（如「查看完整榜单」）滚到底时离视口底只有约 120px，
    // 高视口下 -8% 的底边收缩会让它永远不进入判定区，停在 opacity:0
    var revealObserver = new IntersectionObserver(function (entries) {
      var batch = -1;
      var lastGroup = null;
      for (var rei = 0; rei < entries.length; rei++) {
        if (!entries[rei].isIntersecting) continue;
        var el = entries[rei].target;
        var group = el.closest('.home-hub-row, .co-timeline > li') || el;
        if (group !== lastGroup) {
          batch++;
          lastGroup = group;
        }
        var delay = Math.min(batch, 4) * REVEAL_STAGGER_MS;
        revealObserver.unobserve(el);
        el.style.setProperty('--reveal-delay', delay + 'ms');
        el.classList.add('is-revealed');
        // 过渡结束后摘掉类名，恢复卡片原有的 hover transition
        window.setTimeout(finishReveal, REVEAL_MS + delay + 50, el);
      }
    });
    var registerReveal = function () {
      var fold = window.innerHeight || document.documentElement.clientHeight;
      var candidates = revealMain.querySelectorAll(REVEAL_SELECTOR);
      var fresh = [];
      for (var rci = 0; rci < candidates.length; rci++) {
        if (!revealSeen.has(candidates[rci])) fresh.push(candidates[rci]);
      }
      // 一次插入上千个（如互链榜单「展开全部」数千行）时直接显示：逐个登记的样式重算与
      // IntersectionObserver 初始计算会让展开多卡约 0.4s，几千行逐行入场也无意义
      if (fresh.length > REVEAL_BATCH_MAX) {
        for (var rfi = 0; rfi < fresh.length; rfi++) revealSeen.add(fresh[rfi]);
        return;
      }
      var below = [];
      // 先集中读布局再统一写类名：读写交替会让每次读都触发一次重排
      for (var rni = 0; rni < fresh.length; rni++) {
        var el = fresh[rni];
        // 未渲染（hidden / display:none）的先不判定，取消 hidden 后再登记
        if (!el.getClientRects().length) continue;
        revealSeen.add(el);
        if (el.getBoundingClientRect().top >= fold) below.push(el);
      }
      // 文档顺序，祖先先于子孙写入，closest 只做选择器匹配不触发布局
      for (var rbi = 0; rbi < below.length; rbi++) {
        if (below[rbi].parentElement.closest('.scroll-reveal')) continue;
        below[rbi].classList.add('scroll-reveal');
        revealObserver.observe(below[rbi]);
      }
    };
    var revealRaf = 0;
    function scheduleRegisterReveal(mutations) {
      if (Array.isArray(mutations) && mutations.length) {
        var relevant = false;
        for (var mi = 0; mi < mutations.length; mi++) {
          var tgt = mutations[mi].target;
          if (!tgt || !tgt.closest) { relevant = true; break; }
          if (!tgt.closest('.hero-stats, .graph-tooltip, #mini-graph-svg')) {
            relevant = true;
            break;
          }
        }
        if (!relevant) return;
      }
      if (typeof window.requestAnimationFrame !== 'function') {
        registerReveal();
        return;
      }
      if (revealRaf) return;
      revealRaf = window.requestAnimationFrame(function () {
        revealRaf = 0;
        registerReveal();
      });
    }
    registerReveal();
    new MutationObserver(scheduleRegisterReveal).observe(revealMain, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['hidden']
    });
  }

  // Hero「主路线」数字：滚到「从零开始」卡中心并顺时针描边一圈
  if (mainRouteCount && mainRouteCard) {
    mainRouteCount.addEventListener('click', function (event) {
      event.preventDefault();
      scrollEntryCardToCenter(mainRouteCard, '#home-start-main-route', function () {
        playCardBorderTrace(mainRouteCard);
      });
    });
  }

  // Hero「纵深路线」数字：滚到「更多路线」卡中心描边一圈（不展开），随后高亮展开按钮文案
  if (depthRouteCount && moreRoutesCard) {
    depthRouteCount.addEventListener('click', function (event) {
      event.preventDefault();
      scrollEntryCardToCenter(moreRoutesCard, '#home-more-routes', function () {
        playCardBorderTrace(moreRoutesCard, pulseRouteToggleHint);
      });
    });
  }

  // Hero「公司路线」数字：同纵深路线——滚到卡片中心描边一圈（不展开），随后高亮展开按钮
  if (companyCount && companyRoutesCard) {
    companyCount.addEventListener('click', function (event) {
      event.preventDefault();
      showOrgTab('company');
      scrollEntryCardToCenter(companyRoutesCard, '#home-company-routes', function () {
        playCardBorderTrace(companyRoutesCard, pulseCompanyToggleHint);
      });
    });
  }

  // Hero「实验室路线」数字：定位独立卡片并提示展开按钮。
  if (labCount && labRoutesCard) {
    labCount.addEventListener('click', function (event) {
      event.preventDefault();
      showOrgTab('lab');
      scrollEntryCardToCenter(labRoutesCard, '#home-lab-routes', function () {
        playCardBorderTrace(labRoutesCard, function () { pulseHintElement(labToggle); });
      });
    });
  }

  // 入口卡「项目查询 / 知识图谱」：区块顶对齐（同旧锚点），模块描边特效保持；项目查询额外聚焦搜索框
  var searchInput = document.getElementById('wikiSearchInput');
  var homeTraceTriggers = document.querySelectorAll('[data-trace-target]');
  for (var htti = 0; htti < homeTraceTriggers.length; htti++) {
    (function (trigger) {
      var targetId = trigger.getAttribute('data-trace-target');
      var target = targetId ? document.getElementById(targetId) : null;
      if (!target) return;
      var hash = trigger.getAttribute('href') || '';
      var hashId = hash.charAt(0) === '#' ? hash.slice(1) : '';
      // 滚动锚到 href 区块（顶对齐）；描边仍画在 data-trace-target 模块上
      var scrollTarget = (hashId && document.getElementById(hashId)) || target;
      var shouldFocusSearch = trigger.hasAttribute('data-focus-search');
      var pulseHintId = trigger.getAttribute('data-pulse-hint');
      // 悬停/按下时预取搜索索引，避免 focus 时才开始拉大 JSON 造成卡顿
      if (shouldFocusSearch) {
        var prefetchOnce = function () { prefetchWikiSearchIndex(); };
        trigger.addEventListener('pointerdown', prefetchOnce, { passive: true });
        trigger.addEventListener('mouseenter', prefetchOnce, { passive: true });
      }
      trigger.addEventListener('click', function (event) {
        event.preventDefault();
        // 项目查询：立刻聚焦，不把 focus 排在滚动/描边之后（旧路径会「卡一下再跳」）
        if (shouldFocusSearch && searchInput) {
          prefetchWikiSearchIndex();
          focusSearchFromJump(searchInput);
        }
        scrollEntryCardIntoView(scrollTarget, hashId ? hash : null, function () {
          var onTraceDone = null;
          if (pulseHintId) {
            var hintIds = pulseHintId.trim().split(/[\s,]+/).filter(Boolean);
            var hintEls = [];
            for (var hi = 0; hi < hintIds.length; hi++) {
              var hintEl = document.getElementById(hintIds[hi]);
              if (hintEl) hintEls.push(hintEl);
            }
            if (hintEls.length) {
              onTraceDone = function () {
                for (var pi = 0; pi < hintEls.length; pi++) {
                  pulseHintElement(hintEls[pi]);
                }
              };
            }
          }
          playCardBorderTrace(target, onTraceDone);
        }, 'start');
      });
    })(homeTraceTriggers[htti]);
  }

  if (window.location.hash === '#home-start-main-route' && mainRouteCard) {
    scrollEntryCardToCenter(mainRouteCard, null, function () {
      playCardBorderTrace(mainRouteCard);
    });
  } else if (window.location.hash === '#home-more-routes' && moreRoutesCard) {
    scrollEntryCardToCenter(moreRoutesCard, null, function () {
      playCardBorderTrace(moreRoutesCard, pulseRouteToggleHint);
    });
  } else if (window.location.hash === '#home-company-routes' && companyRoutesCard) {
    showOrgTab('company');
    scrollEntryCardToCenter(companyRoutesCard, null, function () {
      playCardBorderTrace(companyRoutesCard, pulseCompanyToggleHint);
    });
  } else if (window.location.hash === '#home-lab-routes' && labRoutesCard) {
    showOrgTab('lab');
    scrollEntryCardToCenter(labRoutesCard, null, function () {
      playCardBorderTrace(labRoutesCard, function () { pulseHintElement(labToggle); });
    });
  } else if (window.location.hash === '#wiki-search') {
    var searchSection = document.getElementById('wiki-search');
    var searchPanel = document.getElementById('wiki-search-panel');
    if (searchSection || searchPanel) {
      // focus/预取放到搜索模块初始化之后，避免监听器尚未挂上
      scrollEntryCardIntoView(searchSection || searchPanel, null, function () {
        if (searchPanel) playCardBorderTrace(searchPanel);
      }, 'start');
    }
  } else if (window.location.hash === '#mini-graph-section') {
    var miniGraphSection = document.getElementById('mini-graph-section');
    var miniGraphPanel = document.getElementById('mini-graph-wrap');
    if (miniGraphSection || miniGraphPanel) {
      scrollEntryCardIntoView(miniGraphSection || miniGraphPanel, null, function () {
        if (miniGraphPanel) playCardBorderTrace(miniGraphPanel, pulseMiniGraphExpandHint);
      }, 'start');
    }
  }

  // ── Wiki 全文搜索（index.html 搜索框） ────────────────────────────────────
  var searchResults = document.getElementById('wikiSearchResults');
  var communityFilter = document.getElementById('wikiCommunityFilter');
  if (searchInput && searchResults) {
    var _selectedIndex = -1;  // 键盘导航当前选中项

    var _searchIndex = null;           // 轻量索引（标题 / 摘要 / 标签 / 别名）
    var _searchIndexPromise = null;
    var _fullSearchIndex = null;       // 全文索引（含正文 token），用户点「搜索全文」后才加载
    var _fullSearchIndexPromise = null;
    var _searchGeneration = 0;

    // 路径 → link-graph 节点：社区筛选取 community，结果卡片取健康度 / 开源 / 社区标签
    var _graphNodeByPath = null;
    var _communityById = {};           // 社区 id → { label, color }（色与图谱社区色一致）
    var _graphNodeByPathPromise = null;
    var _communitySelectPopulated = false;

    function populateCommunitySelect(communities) {
      if (!communityFilter || _communitySelectPopulated) return;
      _communitySelectPopulated = true;
      var preserved = communityFilter.value;
      var opts = ['<option value="">全部社区</option>'];
      var sorted = (communities || []).toSorted(function (a, b) {
        if (a.id === 'community-other') return 1;
        if (b.id === 'community-other') return -1;
        return (b.size || 0) - (a.size || 0);
      });
      for (var ci = 0; ci < sorted.length; ci++) {
        var c = sorted[ci];
        if (!c || !c.id) continue;
        var label = c.label || c.id;
        if (c.size != null) label += ' (' + c.size + ')';
        opts.push(
          '<option value="' + escapeHtml(c.id) + '">' + escapeHtml(label) + '</option>'
        );
      }
      window.RNHomeI18n?.registerCommunities(sorted);
      communityFilter.innerHTML = opts.join('');
      if (preserved) {
        communityFilter.value = preserved;
        if (communityFilter.value !== preserved) communityFilter.value = '';
      }
    }

    function ensureGraphNodeByPath() {
      if (_graphNodeByPath) return Promise.resolve(_graphNodeByPath);
      if (_graphNodeByPathPromise) return _graphNodeByPathPromise;
      // 复用全站共享的 link-graph 加载器（首页 mini-graph 同一份数据，只请求一次）。
      // 共享请求不可中止，这里只限定本次等待：超时先按无社区信息出结果，下次搜索再等一次
      var timeout;
      var waitCap = new Promise(function (resolve) {
        timeout = setTimeout(function () { resolve(null); }, 30000);
      });
      _graphNodeByPathPromise = Promise.race([window.RNLinkGraph.ensure(), waitCap])
        .then(function(data) {
          if (!data) throw new Error('link-graph timeout');
          var m = new Map();
          var nodes = data.nodes || [];
          for (var ni = 0; ni < nodes.length; ni++) {
            var node = nodes[ni];
            if (node.id) m.set(node.id, node);
          }
          _graphNodeByPath = m;
          var communities = data.communities || [];
          var tooltipApi = window.RNGraphTooltip || {};
          var colorMap = tooltipApi.buildCommunityColorMap ? tooltipApi.buildCommunityColorMap(communities) : {};
          for (var ci = 0; ci < communities.length; ci++) {
            var c = communities[ci];
            if (c && c.id) _communityById[c.id] = { label: c.label || c.id, color: colorMap[c.id] || '' };
          }
          populateCommunitySelect(communities);
          return m;
        })
        .catch(function() {
          _graphNodeByPathPromise = null;
          return new Map();
        })
        .finally(function () {
          clearTimeout(timeout);
        });
      return _graphNodeByPathPromise;
    }

    // 两层索引（编号 9，scripts/build_search_index.py）：轻量索引约 0.9 MB gzip，聚焦搜索框就加载；
    // 全文索引约 26 MB gzip，只在用户点「搜索全文」后加载，之后的搜索都用它。
    var SEARCH_INDEX_LITE_URL = 'search-index-lite.json';
    var SEARCH_INDEX_FULL_URL = 'search-index.json';

    function fetchSearchIndexFile(url, fetchOpts) {
      var reqInit = { signal: AbortSignal.timeout(30000) };
      if (fetchOpts && fetchOpts.priority) {
        reqInit.priority = fetchOpts.priority;
      }
      return fetch(url, reqInit)
        .then(function(r) {
          if (!r.ok) throw new Error('HTTP ' + r.status);
          return r.json();
        });
    }

    /** 当前可用的索引：全文索引已加载就用它，否则加载并返回轻量索引。 */
    function ensureSearchIndex(opts) {
      if (_fullSearchIndex) return Promise.resolve(_fullSearchIndex);
      if (_searchIndex) return Promise.resolve(_searchIndex);
      if (_searchIndexPromise) return _searchIndexPromise;
      _searchIndexPromise = fetchSearchIndexFile(SEARCH_INDEX_LITE_URL, opts)
        .then(function(data) {
          _searchIndex = data;
          return data;
        })
        .catch(function(error) {
          _searchIndexPromise = null;
          throw error;
        });
      return _searchIndexPromise;
    }

    if (typeof window !== 'undefined') {
      window.RNSearchIndexLite = {
        ensure: function () { return ensureSearchIndex(); }
      };
    }

    function ensureFullSearchIndex() {
      if (_fullSearchIndex) return Promise.resolve(_fullSearchIndex);
      if (_fullSearchIndexPromise) return _fullSearchIndexPromise;
      _fullSearchIndexPromise = fetchSearchIndexFile(SEARCH_INDEX_FULL_URL)
        .then(function(data) {
          _fullSearchIndex = data;
          return data;
        })
        .catch(function(error) {
          _fullSearchIndexPromise = null;
          throw error;
        });
      return _fullSearchIndexPromise;
    }

    function searchIndexIsLite(indexData) {
      return !!(indexData && indexData.meta && indexData.meta.tier === 'lite');
    }

    function fullSearchIndexSizeHint(indexData) {
      var bytes = indexData && indexData.meta && indexData.meta.full_index_gzip_bytes;
      return bytes ? '首次需下载约 ' + Math.max(1, Math.round(bytes / 1048576)) + ' MB' : '首次下载较大';
    }

    function fullTextSearchButtonHtml(indexData) {
      return '<button type="button" class="btn-secondary search-full-text">搜索全文</button>'
        + '<span class="data-meta" style="margin-left:6px">' + fullSearchIndexSizeHint(indexData) + '</span>';
    }

    // 仅由搜索意图触发（入口卡 hover/pointerdown、搜索框 focus、#wiki-search 深链）：
    // 不再无条件 idle 预取整份搜索索引，普通浏览不为搜索付下载与解析成本。
    // 失败静默，不影响后续正式搜索。
    prefetchWikiSearchIndex = function () {
      ensureSearchIndex({ priority: 'low' }).catch(function () {});
    };
    // 深链 #wiki-search：搜索模块就绪后再聚焦并预取
    if (window.location.hash === '#wiki-search') {
      prefetchWikiSearchIndex();
      focusSearchFromJump(searchInput);
    }

    function tokenizeQuery(text) {
      var str = String(text || '').toLowerCase();
      var matches = str.match(/[a-z0-9_+\-.]+|[\u4e00-\u9fff]+/g);
      if (!matches) return [];
      var out = [];
      for (var j = 0; j < matches.length; j++) {
        var token = matches[j];
        out.push(token);
        if (token.length > 1 && token.charCodeAt(0) >= 0x4e00 && token.charCodeAt(0) <= 0x9fff) {
          for (var i = 0; i < token.length - 1; i++) out.push(token.slice(i, i + 2));
          for (var k = 0; k < token.length; k++) out.push(token[k]);
        }
      }
      return out;
    }

    function getResultCards() {
      return Array.from(searchResults.querySelectorAll('article.card[data-result-url]'));
    }

    // 搜索联动首页背景图谱：命中节点高亮、其余淡出（图谱未就绪时暂存待应用）
    function miniGraphHighlight(query, ids) {
      var active = !!(query || (ids && ids.length));
      if (window.RNMiniGraph && window.RNMiniGraph.highlight) {
        if (active) window.RNMiniGraph.highlight(ids || [], query || '');
        else window.RNMiniGraph.clear();
      } else {
        window.__miniGraphPendingQuery = active ? { query: query || '', ids: ids || [] } : null;
      }
    }

    function setSelectedIndex(idx) {
      var cards = getResultCards();
      if (!cards.length) return;
      if (idx < -1) idx = cards.length - 1;
      if (idx >= cards.length) idx = -1;
      _selectedIndex = idx;

      // ⚡ Bolt Optimization: Replace .forEach with standard for loop
      // Expected impact: Eliminates closure allocation during keyboard navigation.
      for (var i = 0; i < cards.length; i++) {
        var card = cards[i];
        card.classList.toggle('search-result-selected', i === idx);
        if (i === idx) card.scrollIntoView({ block: 'nearest' });
      }
    }

    function renderNoResults(q, liteIndexData) {
      searchResults.innerHTML = '<div style="grid-column:1/-1;color:var(--text-muted)">'
        + '<p>未找到 <strong>' + escapeHtml(q) + '</strong> 的匹配结果'
        + (liteIndexData ? '（只搜了标题、摘要、标签与别名）' : '') + '。</p>'
        + (liteIndexData ? '<p style="margin:.4rem 0">' + fullTextSearchButtonHtml(liteIndexData) + '</p>' : '')
        + '<ul style="margin:.5rem 0;padding-left:1.2rem;font-size:.85rem">'
        + '<li>尝试更短的关键词，或英文原文</li>'
        + '<li>命令行搜索：<code>python3 scripts/search_wiki.py "' + escapeHtml(q) + '"</code></li>'
        + '<li>在 <a href="graph.html">知识图谱</a> 中浏览相关节点</li>'
        + '</ul></div>';
    }

    function matchExplanation(item, queryTokens) {
      if (!queryTokens || !queryTokens.length) return '';
      var title = (item.title || '').toLowerCase();
      var summary = (item.summary || '').toLowerCase();
      var itemTags = item.tags || [];
      var itemAliases = item.search_aliases || [];

      for (var a = 0; a < itemAliases.length; a++) {
        var aliasLower = String(itemAliases[a] || '').toLowerCase();
        for (var m = 0; m < queryTokens.length; m++) {
          if (aliasLower.indexOf(queryTokens[m]) >= 0) {
            return escapeHtml('别名命中: ' + itemAliases[a]);
          }
        }
      }

      // 检查标签命中 (V20 增强)
      for (var k = 0; k < itemTags.length; k++) {
        var tagLower = String(itemTags[k] || '').toLowerCase();
        for (var l = 0; l < queryTokens.length; l++) {
          if (tagLower.indexOf(queryTokens[l]) >= 0) {
            return escapeHtml('核心标签命中: ' + itemTags[k]);
          }
        }
      }

      for (var i = 0; i < queryTokens.length; i++) {
        var t = queryTokens[i];
        if (title.indexOf(t) >= 0) return escapeHtml('标题命中: ' + t);
      }
      for (var j = 0; j < queryTokens.length; j++) {
        if (summary.indexOf(queryTokens[j]) >= 0) return '摘要命中';
      }
      return '正文匹配';
    }


    function classifyTier(item, queryTokens) {
      // V21 P3：精确匹配 = 命中别名 / 标签 / 标题 / 路径；其它（仅摘要或正文 token 命中）为潜在关联
      if (!queryTokens || !queryTokens.length) return 'exact';
      var title = String(item.title || '').toLowerCase();
      var path = String(item.path || '').toLowerCase();
      var itemTags = item.tags || [];
      var itemAliases = item.search_aliases || [];
      for (var a = 0; a < itemAliases.length; a++) {
        var aliasLower = String(itemAliases[a] || '').toLowerCase();
        for (var m = 0; m < queryTokens.length; m++) {
          if (aliasLower.indexOf(queryTokens[m]) >= 0) return 'exact';
        }
      }
      for (var k = 0; k < itemTags.length; k++) {
        var tagLower = String(itemTags[k] || '').toLowerCase();
        for (var l = 0; l < queryTokens.length; l++) {
          if (tagLower.indexOf(queryTokens[l]) >= 0) return 'exact';
        }
      }
      for (var i = 0; i < queryTokens.length; i++) {
        var t = queryTokens[i];
        if (title.indexOf(t) >= 0) return 'exact';
        if (path.indexOf(t) >= 0) return 'exact';
      }
      return 'potential';
    }

    function buildResultCardHtml(item, queryTokens) {
      var resultId = item.id;
      var detailUrl = isRoadmapPageId(resultId, null, item)
        ? roadmapHref(resultId)
        : ('detail.html?id=' + encodeURIComponent(resultId));
      var graphUrl = 'graph.html?focus=' + encodeURIComponent(item.id);
      var typeLabel = wikiTypeLabel(item.page_type, 'updates');
      if (!typeLabel && item.path) {
        typeLabel = item.path.split('/').slice(1, 3).join(' / ');
      }

      // 社区标签：与详情页「所属社区」同一枚 🧭 徽标（点击进图谱社区视图），排在标签行最前
      var community = item.community && _communityById[item.community];
      var tooltipApi = window.RNGraphTooltip;
      var tagLine = community && tooltipApi && tooltipApi.buildCommunityBadgeHtml
        ? tooltipApi.buildCommunityBadgeHtml(item.community, community.label, community.color)
        : '';
      var itemTags = item.tags || [];
      var maxTags = Math.min(itemTags.length, 4);
      for (var ti = 0; ti < maxTags; ti++) {
        tagLine += '<span class="data-chip">' + escapeHtml(itemTags[ti]) + '</span>';
      }

      var explain = queryTokens && queryTokens.length
        ? '<span class="result-match">' + matchExplanation(item, queryTokens) + '</span>'
        : '';
      var graphLinkIcon = (window.RNIcons && window.RNIcons.svg) ? window.RNIcons.svg('link') : '';
      var graphBtn = '<a href="' + escapeHtml(graphUrl) + '" class="js-graph-btn" '
        + 'style="font-size:.75rem;opacity:.6;margin-left:8px;text-decoration:none" '
        + 'title="查看图谱邻居" tabindex="-1">' + graphLinkIcon + '图谱</a>';
      var fullSummary = item.summary || '';
      var summaryHtml = fullSummary
        ? '<p class="result-summary is-clamped">'
          + escapeHtml(fullSummary) + '</p>'
          + '<button type="button" class="result-preview-toggle" aria-expanded="false" hidden>预览全文</button>'
        : '';
      return '<article class="card" data-result-url="' + escapeHtml(detailUrl) + '">'
        + '<p class="card-meta" style="font-size:.75rem;margin-bottom:.25rem">'
        + '<span class="result-type">' + escapeHtml(typeLabel) + '</span>'
        + renderHealthMetaHtml(item) + explain + '</p>'
        + '<h3><a href="' + escapeHtml(detailUrl) + '">' + escapeHtml(item.title || item.id)
        + renderUpdatesItemRepoStar(item) + '</a>' + graphBtn + '</h3>'
        + summaryHtml
        + (tagLine ? '<div class="chip-list">' + tagLine + '</div>' : '')
        + '</article>';
    }

    // Show the preview control only when the rendered summary actually overflows.
    // Character counts cannot account for CJK text, viewport width or font size.
    function updateSummaryPreviewToggles() {
      searchResults.querySelectorAll('.result-preview-toggle').forEach(function(button) {
        var summary = button.previousElementSibling;
        if (summary && summary.classList.contains('is-clamped')) {
          button.hidden = summary.scrollHeight <= summary.clientHeight;
        }
      });
    }
    if (window.addEventListener) window.addEventListener('resize', updateSummaryPreviewToggles);

    function renderCards(matched, queryTokens) {
      if (!matched.length) return;
      if (!queryTokens || !queryTokens.length) {
        var noQueryHtml = '';
        for (var mi = 0; mi < matched.length; mi++) {
          noQueryHtml += buildResultCardHtml(matched[mi], queryTokens);
        }
        searchResults.innerHTML = noQueryHtml;
        updateSummaryPreviewToggles();
        return;
      }
      // ⚡ Bolt Optimization: Replace exact/potential intermediate arrays with single-pass HTML concatenation
      // Expected impact: Minimizes array allocations and redundant iteration in the search result rendering path.
      var exactHtml = '', potentialHtml = '';
      var exactCount = 0, potentialCount = 0;
      for (var i = 0; i < matched.length; i++) {
        var item = matched[i];
        var cardHtml = buildResultCardHtml(item, queryTokens);
        if (classifyTier(item, queryTokens) === 'exact') {
          exactCount++;
          exactHtml += cardHtml;
        } else {
          potentialCount++;
          potentialHtml += cardHtml;
        }
      }
      var html = '';
      if (exactCount > 0) {
        html += '<h4 class="search-tier-heading search-tier-exact">精确匹配'
          + ' <span class="data-meta">· ' + exactCount + ' 项</span></h4>' + exactHtml;
      }
      if (potentialCount > 0) {
        html += '<h4 class="search-tier-heading search-tier-potential">潜在关联'
          + ' <span class="data-meta">· ' + potentialCount + ' 项</span></h4>' + potentialHtml;
      }
      searchResults.innerHTML = html;
      updateSummaryPreviewToggles();
    }

    function bm25Score(doc, queryTokens, avgdl, k1, b, idfOf, k1_plus_1) {
      var score = 0;
      var dl = doc.dl || 1;
      var docTokens = doc.tokens || {};
      var lenNorm = 1 - b + b * (dl / avgdl);

      // ⚡ Bolt Optimization: Hoist invariant math calculation outside the hot token loop
      // Expected impact: Eliminates redundant floating-point multiplications for each query token.
      var k1_lenNorm = k1 * lenNorm;

      for (var i = 0; i < queryTokens.length; i++) {
        var token = queryTokens[i];
        var tf = docTokens[token] || 0;
        if (!tf) continue;
        var idf = idfOf(token);
        score += idf * (tf * k1_plus_1) / (tf + k1_lenNorm);
      }
      return score;
    }

    /** idf 取值：旧索引直接带 idf；新索引只带 df（整数），按 BM25 公式现算并缓存。 */
    function makeIdfLookup(indexData) {
      var idfMap = indexData && indexData.idf;
      if (idfMap) return function (token) { return idfMap[token] || 0; };
      var dfMap = (indexData && indexData.df) || {};
      var total = (indexData && indexData.meta && indexData.meta.N) || ((indexData && indexData.docs) || []).length || 1;
      var cache = {};
      return function (token) {
        if (Object.prototype.hasOwnProperty.call(cache, token)) return cache[token];
        var df = dfMap[token] || 0;
        var idf = df ? Math.log(1 + (total - df + 0.5) / (df + 0.5)) : 0;
        cache[token] = idf;
        return idf;
      };
    }

    function substringScore(doc, queryTokens) {
      if (!queryTokens || !queryTokens.length) return 0;
      var score = 0;
      var docTokens = doc.tokens || {};

      // ⚡ Bolt Optimization: Hoist lazily-initialized string properties to local variables
      // Expected impact: Drastically reduces object property lookups and initialization checks on `doc` inside the hot `queryTokens` iteration loop.
      var tl = doc._title_l, pl = doc._path_l, ts = doc._tagsStr, als = doc._aliasesStr, sl = doc._summary_l, tk = doc._tokenKeysStr;

      for (var i = 0; i < queryTokens.length; i++) {
        var token = queryTokens[i];
        if (!token || token.length < 2) continue;

        if (als === undefined) {
          var _aliases = doc.search_aliases;
          if (_aliases && _aliases.length > 0) {
            var _alsStr = '\n';
            for (var _a = 0; _a < _aliases.length; _a++) {
              _alsStr += _aliases[_a] + '\n';
            }
            als = doc._aliasesStr = _alsStr.toLowerCase();
          } else {
            als = doc._aliasesStr = '\n';
          }
        }
        var aliasIdx = als.indexOf('\n' + token + '\n');
        if (aliasIdx >= 0) {
          score += 9;
        } else if (als.indexOf(token) >= 0) {
          score += 7;
        }

        if (tl === undefined) { tl = doc._title_l = String(doc.title || '').toLowerCase(); }
        var titleIdx = tl.indexOf(token);
        if (titleIdx >= 0) {
            score += 8;
            if (titleIdx === 0) score += 8;
        }

        if (pl === undefined) { pl = doc._path_l = String(doc.path || '').toLowerCase(); }
        if (pl.indexOf(token) >= 0) score += 5;

        if (ts === undefined) {
          var _tags = doc.tags;
          if (_tags && _tags.length > 0) {
            var _tsStr = '\n';
            for (var _j = 0; _j < _tags.length; _j++) {
              _tsStr += _tags[_j] + '\n';
            }
            ts = doc._tagsStr = _tsStr.toLowerCase();
          } else {
            ts = doc._tagsStr = '\n';
          }
        }
        if (ts.indexOf(token) >= 0) score += 4;

        if (sl === undefined) { sl = doc._summary_l = String(doc.summary || '').toLowerCase(); }
        if (sl.indexOf(token) >= 0) score += 2;

        if (docTokens[token] > 0) {
            score += 1;
        } else {
            if (tk === undefined) {
                var tkStr = '\n';
                for (var key in docTokens) {
                    if (Object.prototype.hasOwnProperty.call(docTokens, key)) {
                        tkStr += key + '\n';
                    }
                }
                tk = doc._tokenKeysStr = tkStr;
            }
            if (tk.indexOf(token) >= 0) {
                score += 1;
            }
        }
      }
      return score;
    }

    function renderSearchResults(query) {
      var generation = ++_searchGeneration;
      _selectedIndex = -1;
      var q = query.trim();
      var communityVal = communityFilter ? communityFilter.value : '';
      // 空查询：结果区留白（热门词入口是搜索框下方常驻的 tag-chip 行）
      if (!q && !communityVal) { searchResults.replaceChildren(); miniGraphHighlight('', []); return; }
      searchResults.innerHTML = '<p style="color:var(--text-muted);grid-column:1/-1">加载离线搜索索引中…</p>';
      Promise.all([ensureSearchIndex(), ensureGraphNodeByPath()])
        .then(async function(results) {
          if (generation !== _searchGeneration) return;
          var indexData = results[0];
          var graphNodeMap = results[1] || new Map();
          var docs = (indexData && indexData.docs) || [];
          var queryTokens = tokenizeQuery(q);

          // ⚡ Bolt Optimization: Hoist BM25 invariant calculations outside the loop
          // Expected impact: Significantly reduces redundant object property resolution and mathematical ops per document in the hot scoring loop, improving overall search latency.
          var meta = (indexData && indexData.meta) || {};
          var avgdl = meta.avgdl || 1;
          var k1 = meta.k1 || 1.5;
          var b = meta.b || 0.75;
          var idfOf = makeIdfLookup(indexData);
          var k1_plus_1 = k1 + 1;
          var liteIndexData = searchIndexIsLite(indexData) ? indexData : null;

          var SEARCH_TOP_K = 10;
          var CHUNK_BUDGET_MS = 50;
          var getNow = typeof nowMs === 'function' ? nowMs : function () {
            return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now();
          };
          var waitYield = typeof yieldToMain === 'function' ? yieldToMain : function () {
            return new Promise(function (resolve) { setTimeout(resolve, 0); });
          };
          var deadline = getNow() + CHUNK_BUDGET_MS;
          var top = [];
          var hasQuery = queryTokens.length > 0;
          for (var i = 0; i < docs.length; i++) {
            if (i > 0 && (i & 255) === 0 && getNow() >= deadline) {
              await waitYield();
              if (generation !== _searchGeneration) return;
              deadline = getNow() + CHUNK_BUDGET_MS;
            }
            var doc = docs[i];
            var graphNode = graphNodeMap.get(doc.path);
            if (communityVal && (!graphNode || graphNode.community !== communityVal)) continue;

            var score = 0;
            if (hasQuery) {
              var docTokens = doc.tokens || {};
              var hasTokens = false;
              for (var j = 0; j < queryTokens.length; j++) {
                if (docTokens[queryTokens[j]] > 0) {
                  hasTokens = true;
                  break;
                }
              }
              if (!hasTokens) {
                var hay = doc._haystack;
                if (hay === undefined) {
                  var parts = [doc.title || '', doc.path || '', doc.summary || ''];
                  if (Array.isArray(doc.tags) && doc.tags.length) parts.push(doc.tags.join('\n'));
                  if (Array.isArray(doc.search_aliases) && doc.search_aliases.length) parts.push(doc.search_aliases.join('\n'));
                  for (var tkKey in docTokens) {
                    if (Object.prototype.hasOwnProperty.call(docTokens, tkKey)) parts.push(tkKey);
                  }
                  hay = doc._haystack = parts.join('\n').toLowerCase();
                }
                var anySub = false;
                for (var tj = 0; tj < queryTokens.length; tj++) {
                  var qt = queryTokens[tj];
                  if (qt && qt.length >= 2 && hay.indexOf(qt) >= 0) {
                    anySub = true;
                    break;
                  }
                }
                if (!anySub) continue;
              }

              var partial = substringScore(doc, queryTokens);
              if (!hasTokens && partial === 0) continue;
              var bm25 = bm25Score(doc, queryTokens, avgdl, k1, b, idfOf, k1_plus_1);
              score = bm25 + partial;
            }

            if (top.length === SEARCH_TOP_K) {
              var worst = top[SEARCH_TOP_K - 1];
              if (hasQuery && score < worst._score) continue;
              if ((!hasQuery || score === worst._score) &&
                  String(worst.doc.title || '').localeCompare(String(doc.title || '')) <= 0) {
                continue;
              }
            }

            var docTitle = String(doc.title || '');
            var pos = top.length;
            while (pos > 0) {
              var prevItem = top[pos - 1];
              if (hasQuery && prevItem._score > score) break;
              if ((!hasQuery || prevItem._score === score) &&
                  String(prevItem.doc.title || '').localeCompare(docTitle) <= 0) {
                break;
              }
              pos -= 1;
            }
            if (pos < SEARCH_TOP_K) {
              top.splice(pos, 0, { doc: doc, graphNode: graphNode, _score: score });
              if (top.length > SEARCH_TOP_K) top.pop();
            }
          }

          var matched = new Array(top.length);
          for (var wi = 0; wi < top.length; wi++) {
            var wItem = top[wi];
            var wd = wItem.doc;
            var wg = wItem.graphNode;
            matched[wi] = {
              id: wd.id,
              path: wd.path,
              title: wd.title,
              summary: wd.summary,
              page_type: wd.page_type,
              tags: wd.tags || [],
              search_aliases: wd.search_aliases || [],
              health_score: wg && wg.health_score,
              health_gaps: wg && wg.health_gaps,
              has_repo: wg && wg.has_repo,
              community: wg && wg.community,
              _score: wItem._score
            };
          }
          miniGraphHighlight(q, matched.map(function(m){ return m.id; }));
          if (!matched.length) {
            if (communityVal && !q) {
              searchResults.innerHTML = '<div style="grid-column:1/-1;color:var(--text-muted)">'
                + '<p>当前筛选条件下暂无索引条目，或数据仍在加载。</p></div>';
            } else {
              renderNoResults(q, liteIndexData);
            }
          } else {
            renderCards(matched, queryTokens);
            // 轻量索引只覆盖标题 / 摘要 / 标签 / 别名：有结果也提示可继续搜正文
            if (liteIndexData && queryTokens.length) {
              searchResults.innerHTML += '<p class="data-meta search-scope-note" style="grid-column:1/-1;margin-top:.5rem">'
                + '只搜了标题、摘要、标签与别名 · ' + fullTextSearchButtonHtml(liteIndexData) + '</p>';
            }
          }
        })
        .catch(function() {
          if (generation !== _searchGeneration) return;
          searchResults.innerHTML = '<div role="status" style="color:var(--text-muted);grid-column:1/-1">'
            + '<p>搜索暂时无法加载，请检查网络后重试。</p>'
            + '<button type="button" class="search-retry">重试搜索</button>'
            + ' <a href="graph.html">浏览知识图谱</a></div>';
        });
    }

    function triggerSearch() {
      renderSearchResults(searchInput.value);
    }

    // ── 键盘导航（↑↓ 选中 / Enter 打开 / Esc 清空）────────────────────────
    searchInput.addEventListener('keydown', function(ev) {
      var cards = getResultCards();
      if (ev.key === 'ArrowDown') {
        ev.preventDefault();
        setSelectedIndex(_selectedIndex + 1);
      } else if (ev.key === 'ArrowUp') {
        ev.preventDefault();
        setSelectedIndex(_selectedIndex - 1);
      } else if (ev.key === 'Enter') {
        ev.preventDefault();
        if (ev.isComposing || ev.keyCode === 229) return;
        var target;
        if (_selectedIndex >= 0 && cards[_selectedIndex]) {
          target = cards[_selectedIndex].getAttribute('data-result-url');
        } else if (cards.length > 0) {
          target = cards[0].getAttribute('data-result-url');
        }
        if (target) window.location.href = target;
      } else if (ev.key === 'Escape') {
        clearTimeout(_searchTimer);
        ++_searchGeneration;
        searchInput.value = '';
        searchResults.replaceChildren();
        _selectedIndex = -1;
        if (communityFilter) communityFilter.value = '';
        miniGraphHighlight('', []);
      }
    });

    searchInput.addEventListener('focus', function() {
      if (searchInput.value.trim()) triggerSearch();
      else prefetchWikiSearchIndex();
    });

    var _searchTimer;
    searchInput.addEventListener('input', function() {
      clearTimeout(_searchTimer);
      ++_searchGeneration;
      if (!searchInput.value.trim()) { triggerSearch(); return; }
      _searchTimer = setTimeout(triggerSearch, 120);
    });
    if (communityFilter) {
      communityFilter.addEventListener('change', triggerSearch);
      communityFilter.addEventListener('focus', function () { ensureGraphNodeByPath(); }, { once: true });
    }

    var _qParam = new URLSearchParams(window.location.search).get('q');
    if (_qParam) {
      searchInput.value = _qParam;
      triggerSearch();
      var searchSec = document.getElementById('wiki-search');
      if (searchSec) searchSec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    searchResults.addEventListener('click', function(e) {
      if (e.target.closest('.search-retry')) {
        triggerSearch();
        return;
      }
      if (e.target.closest('.search-full-text')) {
        var fullGeneration = ++_searchGeneration;
        searchResults.innerHTML = '<p style="color:var(--text-muted);grid-column:1/-1">加载全文索引中（首次较慢）…</p>';
        ensureFullSearchIndex()
          .then(function () {
            if (fullGeneration !== _searchGeneration) return;
            triggerSearch();
          })
          .catch(function () {
            if (fullGeneration !== _searchGeneration) return;
            searchResults.innerHTML = '<div role="status" style="color:var(--text-muted);grid-column:1/-1">'
              + '<p>全文索引暂时无法加载，请检查网络后重试。</p>'
              + '<button type="button" class="search-full-text">重试搜索全文</button></div>';
          });
        return;
      }
      var graphBtn = e.target.closest('.js-graph-btn');
      if (graphBtn) {
        e.stopPropagation();
        return;
      }
      var previewToggle = e.target.closest('.result-preview-toggle');
      if (previewToggle) {
        e.stopPropagation();
        var card = previewToggle.closest('.card');
        var summary = card && card.querySelector('.result-summary');
        if (summary) {
          var clamped = summary.classList.toggle('is-clamped');
          previewToggle.setAttribute('aria-expanded', clamped ? 'false' : 'true');
          previewToggle.textContent = clamped ? '预览全文' : '收起';
        }
        return;
      }
    });

    document.addEventListener('click', function(e) {
      var tag = e.target.closest('[data-wiki-tag]');
      if (!tag) return;
      var term = tag.textContent.trim() || tag.getAttribute('data-wiki-tag');
      if (term && searchInput) {
        searchInput.value = term;
        if (communityFilter) communityFilter.value = '';
        triggerSearch();
        searchInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    });
  }

  function updateRecentVisits(page) {
    if (!page || !page.id) return;
    const container = document.getElementById('recentVisitList');
    if (!container) return;

    let recent = (function () {
      try {
        const parsed = JSON.parse(sessionStorage.getItem('recent_visits') || '[]');
        return Array.isArray(parsed) ? parsed : [];
      } catch {
        return [];
      }
    })();

    // 移除已存在的当前页，并推入头部
    recent = recent.filter(item => item.id !== page.id);
    recent.unshift({ id: page.id, title: page.title });
    
    // 仅保留最近 10 个
    recent = recent.slice(0, 10);
    sessionStorage.setItem('recent_visits', JSON.stringify(recent));

    // 渲染，排除当前页
    const others = recent.filter(item => item.id !== page.id);
    if (!others.length) {
      container.innerHTML = '<p class="data-meta">暂无更多最近访问记录</p>';
      return;
    }

    // ⚡ Bolt Optimization: Replace .map().join('') with a standard for loop and string concatenation
    // Expected impact: Prevents intermediate array and closure allocations during rendering.
    var othersHtml = '';
    for (var oi = 0; oi < others.length; oi++) {
      var item = others[oi];
      othersHtml += '<a href="detail.html?id=' + encodeURIComponent(item.id) + '" class="data-chip">' + escapeHtml(item.title || item.id) + '</a>';
    }
    container.innerHTML = othersHtml;
  }

  if (typeof window !== 'undefined') {
    window.RNSiteCatalog = { ensure: ensureSiteCatalog };
  }
})();

/* ── 底部浮动按钮避让页脚 ──
   .sidebar-toggle / .back-to-top / .home-nav-fab 都是 fixed 贴视口底部的浮层，滚到
   页面末尾时会压住 .footer。这里按页脚探进视口的高度写 :root 上的 --fab-lift，
   style.css 里三者的 bottom: calc(24px + var(--fab-lift, 0px)) 据此顶到页脚上沿之上。
   无站内 footer 的页面（graph.html / references.html）直接跳过，变量保持缺省 0px。 */
(function () {
  'use strict';

  function init() {
    var footer = document.querySelector('body > .footer');
    if (!footer) return;

    var root = document.documentElement;
    var last = -1;

    function update() {
      // 未接近页底时直接跳过 getBoundingClientRect，避免长页面滚动首段每帧触发布局测量
      if (last === 0) {
        var docEl = document.documentElement;
        var scrollY = window.pageYOffset || docEl.scrollTop || 0;
        if (scrollY + window.innerHeight < docEl.scrollHeight - 400) return;
      }
      // 页脚顶边高于视口底边多少，就把按钮抬多少；页脚未露头时为 0
      var lift = Math.round(Math.max(0, window.innerHeight - footer.getBoundingClientRect().top));
      if (lift === last) return;
      last = lift;
      root.style.setProperty('--fab-lift', lift + 'px');
    }

    // 与页内其他滚动监听一致：rAF 节流
    var ticking = false;
    function onScroll() {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(function () {
        update();
        ticking = false;
      });
    }

    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    // 页脚自身高度会随字体加载 / 换行变化，跟着重算
    if (window.ResizeObserver) new ResizeObserver(onScroll).observe(footer);

    update();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();

/* ── 全站「回到顶部」按钮（带阅读进度环）与右下角 AI 知识库问答入口 ──
   注入判据与 style.css 里 `body:has(> .footer)` 一致：graph.html / references.html
   没有站内 footer，因此自动排除（图谱页全屏画布不加浮层，跳转桩页无需）。 */
(function () {
  'use strict';

  function chatToggleIcon() {
    var ns = 'http://www.w3.org/2000/svg';
    var svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('class', 'kb-chat-toggle__icon');
    var bubble = document.createElementNS(ns, 'path');
    bubble.setAttribute('class', 'kb-chat-toggle__bubble');
    bubble.setAttribute(
      'd',
      'M6 4.5h12a2.5 2.5 0 0 1 2.5 2.5v7a2.5 2.5 0 0 1-2.5 2.5H8.6l-4.05 3.35c-.55.45-1.05.05-1.05-.65V7A2.5 2.5 0 0 1 6 4.5z'
    );
    svg.appendChild(bubble);
    var dotXs = [8, 12, 16];
    for (var i = 0; i < dotXs.length; i++) {
      var dot = document.createElementNS(ns, 'circle');
      dot.setAttribute('class', 'kb-chat-toggle__dot');
      dot.setAttribute('cx', String(dotXs[i]));
      dot.setAttribute('cy', '10.5');
      dot.setAttribute('r', '1.3');
      svg.appendChild(dot);
    }
    return svg;
  }

  function mainToggleIcon() {
    var svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('class', 'fab-main-toggle__icon');
    var chat = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    chat.setAttribute('class', 'fab-main-toggle__chat');
    chat.setAttribute(
      'd',
      'M3 10a2 2 0 0 1 2-2h7.5a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2H8.2L5 19.6V17H5a2 2 0 0 1-2-2v-5z'
    );
    var arrow = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    arrow.setAttribute('class', 'fab-main-toggle__arrow');
    arrow.setAttribute(
      'd',
      'M18.5 3.2l-3.3 3.3 1.15 1.15 1.35-1.35v5.9h1.6V6.3l1.35 1.35L21.8 6.5 18.5 3.2z'
    );
    svg.appendChild(chat);
    svg.appendChild(arrow);
    return svg;
  }

  function init() {
    var isGraphPage = Boolean(document.getElementById('graph-wrap'));
    if (!document.querySelector('body > .footer') && !isGraphPage) return;
    if (document.querySelector('.back-to-top') || document.getElementById('fabStackRight')) return;

    var stack = document.createElement('div');
    stack.id = 'fabStackRight';
    stack.className = 'fab-stack-right';

    var slot = document.createElement('div');
    slot.id = 'kbChatSlot';
    slot.className = 'kb-chat-slot';

    var actions = document.createElement('div');
    actions.id = 'fabActionsRow';
    actions.className = 'fab-stack-right__actions';

    var btn = document.createElement('button');
    btn.type = 'button';
    btn.id = 'backToTop';
    btn.className = 'back-to-top';
    btn.setAttribute('aria-label', '回到顶部');
    btn.setAttribute('title', '回到顶部');
    btn.setAttribute('aria-hidden', 'true');
    btn.tabIndex = -1;
    btn.innerHTML = '<span class="back-to-top-arrow" aria-hidden="true">↑</span>';

    var chatBtn = document.createElement('button');
    chatBtn.type = 'button';
    chatBtn.id = 'kbChatToggle';
    chatBtn.className = 'kb-chat-toggle';
    chatBtn.setAttribute('aria-expanded', 'false');
    chatBtn.setAttribute('aria-controls', 'kbChatPanel');
    chatBtn.setAttribute('aria-label', '知识问答');
    chatBtn.setAttribute('title', '知识问答');
    chatBtn.appendChild(chatToggleIcon());

    var mainBtn = document.createElement('button');
    mainBtn.type = 'button';
    mainBtn.id = 'fabMainToggle';
    mainBtn.className = 'fab-main-toggle';
    mainBtn.setAttribute('aria-expanded', 'false');
    mainBtn.setAttribute('aria-controls', 'backToTop kbChatToggle');
    mainBtn.setAttribute('aria-label', '回到顶部 / 知识问答');
    mainBtn.setAttribute('title', '回到顶部 / 知识问答');
    mainBtn.hidden = true;
    mainBtn.setAttribute('aria-hidden', 'true');
    mainBtn.tabIndex = -1;
    mainBtn.appendChild(mainToggleIcon());

    // 底部按钮行按从左到右排列：「左 #backToTop + 右 #kbChatToggle」；
    // 未滚动时仅显示 #kbChatToggle；滚动后合并为单个 #fabMainToggle；
    // 点击展开为横向两枚按钮，打开问答面板时面板始终位于按钮行上方的 #kbChatSlot 内
    actions.appendChild(btn);
    actions.appendChild(chatBtn);
    actions.appendChild(mainBtn);
    stack.appendChild(slot);
    stack.appendChild(actions);
    document.body.appendChild(stack);

    var chatScriptPromise = null;
    function fallbackToSearch() {
      var localSearchInput = document.getElementById('wikiSearchInput');
      if (localSearchInput) {
        localSearchInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
        localSearchInput.focus();
      } else {
        window.location.href = 'index.html#wiki-search';
      }
    }

    function loadChatWidget() {
      if (window.RNKbChat && typeof window.RNKbChat.toggle === 'function') {
        return Promise.resolve(window.RNKbChat);
      }
      if (chatScriptPromise) return chatScriptPromise;
      chatScriptPromise = new Promise(function (resolve, reject) {
        var script = document.createElement('script');
        script.src = 'kb-chat.js';
        script.async = true;
        script.onload = function () {
          if (window.RNKbChat && typeof window.RNKbChat.toggle === 'function') {
            resolve(window.RNKbChat);
          } else {
            chatScriptPromise = null;
            reject(new Error('kb-chat unavailable'));
          }
        };
        script.onerror = function () {
          chatScriptPromise = null;
          reject(new Error('Failed to load kb-chat.js'));
        };
        document.head.appendChild(script);
      });
      return chatScriptPromise;
    }

    var visible = false;
    var expanded = false;
    var chatOpen = false;
    var lastProgress = -1;

    function syncVisibility() {
      var prevActive = document.activeElement;
      var activeWasInStack = Boolean(prevActive && stack.contains(prevActive));
      var showMain = visible && !expanded && !chatOpen;
      var showBtt = visible && (expanded || chatOpen);
      var showChatBtn = !visible || expanded || chatOpen;

      stack.classList.toggle('is-expanded', showBtt && !chatOpen);

      mainBtn.hidden = !showMain;
      mainBtn.setAttribute('aria-hidden', showMain ? 'false' : 'true');
      mainBtn.setAttribute('aria-expanded', expanded ? 'true' : 'false');
      mainBtn.tabIndex = showMain ? 0 : -1;

      btn.hidden = !showBtt;
      btn.classList.toggle('is-visible', showBtt);
      btn.setAttribute('aria-hidden', showBtt ? 'false' : 'true');
      btn.tabIndex = showBtt ? 0 : -1;

      chatBtn.hidden = !showChatBtn;
      chatBtn.setAttribute('aria-hidden', showChatBtn ? 'false' : 'true');
      chatBtn.tabIndex = showChatBtn ? 0 : -1;

      if (activeWasInStack && prevActive.hidden) {
        var nextFocus = !mainBtn.hidden ? mainBtn : (!chatBtn.hidden ? chatBtn : btn);
        if (nextFocus && !nextFocus.hidden) {
          nextFocus.focus({ preventScroll: true });
        }
      }
    }

    mainBtn.addEventListener('click', function (event) {
      event.stopPropagation();
      expanded = true;
      syncVisibility();
      chatBtn.focus({ preventScroll: true });
    });

    chatBtn.addEventListener('click', function () {
      if (window.RNKbChat && typeof window.RNKbChat.toggle === 'function') {
        window.RNKbChat.toggle();
        return;
      }
      if (chatBtn.hasAttribute('aria-busy')) return;
      chatBtn.setAttribute('aria-busy', 'true');
      loadChatWidget()
        .then(function (api) {
          chatBtn.removeAttribute('aria-busy');
          api.toggle();
        })
        .catch(function () {
          chatBtn.removeAttribute('aria-busy');
          fallbackToSearch();
        });
    });

    document.addEventListener('rn-kb-chat:state', function (event) {
      var nextOpen = Boolean(event && event.detail && event.detail.open);
      if (nextOpen === chatOpen) return;
      var hadFocus = stack.contains(document.activeElement);
      chatOpen = nextOpen;
      stack.classList.toggle('is-chat-open', nextOpen);
      if (nextOpen) {
        if (visible) expanded = true;
        if (window.RNGraphTooltip && typeof window.RNGraphTooltip.hide === 'function') {
          window.RNGraphTooltip.hide();
        }
      } else {
        expanded = false;
      }
      syncVisibility();
      if (!nextOpen && hadFocus) {
        var focusTarget = !mainBtn.hidden ? mainBtn : chatBtn;
        if (focusTarget && !focusTarget.hidden) {
          focusTarget.focus({ preventScroll: true });
        }
      }
    });

    document.addEventListener('click', function (event) {
      if (!expanded || chatOpen) return;
      if (chatBtn.hasAttribute('aria-busy')) return;
      if (!stack.contains(event.target)) {
        expanded = false;
        syncVisibility();
      }
    });

    document.addEventListener('keydown', function (event) {
      if (event.key !== 'Escape') return;
      if (expanded && !chatOpen) {
        var hadFocus = stack.contains(document.activeElement);
        expanded = false;
        syncVisibility();
        if (hadFocus && !mainBtn.hidden) {
          mainBtn.focus({ preventScroll: true });
        }
      }
    });

    function usesCssScrollProgress() {
      if (typeof window.ScrollTimeline !== 'function') return false;
      if (typeof window.CSS === 'undefined' || typeof window.CSS.supports !== 'function') return false;
      try {
        if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return false;
      } catch (_err) { /* ignore */ }
      return window.CSS.supports('animation-timeline', 'scroll()');
    }
    var cssScrollProgress = usesCssScrollProgress();

    function update() {
      var doc = document.documentElement;
      var scrolled = window.pageYOffset || doc.scrollTop || 0;
      var scrollable = doc.scrollHeight - window.innerHeight;
      if (!cssScrollProgress) {
        var progress = scrollable > 0 ? Math.min(1, Math.max(0, scrolled / scrollable)) : 0;
        // 量化到 1% 再写回样式，避免每帧都触发进度环重绘
        var rounded = Math.round(progress * 100) / 100;
        if (rounded !== lastProgress) {
          lastProgress = rounded;
          btn.style.setProperty('--btt-progress', String(rounded));
          mainBtn.style.setProperty('--btt-progress', String(rounded));
        }
      }
      // 出现阈值：默认 0.6 屏，但对本身就不长的页面（如 hubs.html 可滚约 570px）
      // 按可滚距离的 35% 提前放出，否则按钮只会在最后几十像素里闪一下；
      // 可滚距离不足 240px 的页面则完全不出现，避免为一点点滚动挂个浮层。
      var shouldShow = scrollable >= 240 &&
        scrolled > Math.min(window.innerHeight * 0.6, scrollable * 0.35);
      if (shouldShow !== visible) {
        visible = shouldShow;
        if (!shouldShow) expanded = false;
        syncVisibility();
      }
    }

    // 与页面其他滚动监听一致：rAF 节流
    var ticking = false;
    function onScroll() {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(function () {
        update();
        ticking = false;
      });
    }

    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });

    btn.addEventListener('click', function () {
      var reduce = false;
      try {
        reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      } catch (_err) { /* 老浏览器无 matchMedia：按默认平滑滚动处理 */ }
      window.scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' });
    });

    syncVisibility();
    update();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();

/* ── 首页章节跳转按钮 ──
   参考 https://imchong.github.io/ 的 .home-nav-fab：左下角浮动按钮 + 上弹章节菜单。
   与参考站的差异：那边只在 ≤720px 显示（PC 交给 .site-header 里的 .main-nav），本站
   不改动 .site-header，所以不设断点，PC 端同样用这个按钮跳转。
   只在首页注入：#hero 是 index.html 独有的锚点。 */
(function () {
  'use strict';

  function fabIcon(kind) {
    var svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('class', 'home-nav-fab__icon home-nav-fab__icon--' + kind);
    var path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    // open 复用站内 .sidebar-toggle 的同一条汉堡路径，两个浮动按钮观感一致
    path.setAttribute('d', kind === 'close'
      ? 'M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z'
      : 'M3 18h18v-2H3v2zm0-5h18v-2H3v2zm0-7v2h18V6H3z');
    svg.appendChild(path);
    return svg;
  }

  function collectHomeNavItems() {
    var items = [{ id: 'hero', label: '顶部' }];
    var sections = document.querySelectorAll('main > section[id]');
    for (var i = 0; i < sections.length; i++) {
      var sec = sections[i];
      if (sec.id === 'hero') continue;
      var titleEl = sec.querySelector('.section-title');
      var label = titleEl ? titleEl.textContent.trim() : '';
      if (label) items.push({ id: sec.id, label: label });
    }
    return items;
  }

  function init() {
    if (!document.getElementById('hero')) return;
    if (document.querySelector('.home-nav-fab')) return;

    // 章节按 DOM 顺序收集，只收有 .section-title 的板块：没有可见标题的过渡区
    // （如首页入口卡片区 #home-start）不进菜单
    var items = collectHomeNavItems();
    if (items.length < 2) return;

    var overlay = document.createElement('div');
    overlay.className = 'home-nav-overlay';
    overlay.setAttribute('aria-hidden', 'true');

    var fab = document.createElement('div');
    fab.className = 'home-nav-fab';

    var toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.id = 'homeNavToggle';
    toggle.className = 'home-nav-fab__toggle';
    toggle.setAttribute('aria-expanded', 'false');
    toggle.setAttribute('aria-controls', 'homeNavMenu');
    toggle.setAttribute('aria-label', '打开或关闭章节导航');
    toggle.setAttribute('title', '章节导航');
    toggle.appendChild(fabIcon('open'));
    toggle.appendChild(fabIcon('close'));

    var menu = document.createElement('nav');
    menu.id = 'homeNavMenu';
    menu.className = 'home-nav-menu';
    menu.setAttribute('aria-label', '章节导航');

    var list = document.createElement('ul');
    menu.appendChild(list);

    var links = [];
    var sectionTargets = [];
    var lastActive = -1;

    function rebuildMenuItems() {
      items = collectHomeNavItems();
      list.textContent = '';
      for (var j = 0; j < items.length; j++) {
        var li = document.createElement('li');
        var link = document.createElement('a');
        link.href = '#' + items[j].id;
        link.textContent = items[j].label;
        li.appendChild(link);
        list.appendChild(li);
      }
      links = menu.querySelectorAll('a');
      sectionTargets = items.map(function (it) { return document.getElementById(it.id); });
      lastActive = -1;
    }

    rebuildMenuItems();
    window.__rnRefreshHomeNavFab = function () {
      rebuildMenuItems();
      updateActive();
    };

    // 按钮先入 DOM，保证 Tab 顺序是「按钮 → 菜单项」
    fab.appendChild(toggle);
    fab.appendChild(menu);
    document.body.appendChild(overlay);
    document.body.appendChild(fab);

    function closeMenu() {
      if (!fab.classList.contains('is-open')) return;
      fab.classList.remove('is-open');
      overlay.classList.remove('is-open');
      toggle.setAttribute('aria-expanded', 'false');
      if (menu.contains(document.activeElement)) toggle.focus();
    }

    function openMenu() {
      fab.classList.add('is-open');
      overlay.classList.add('is-open');
      toggle.setAttribute('aria-expanded', 'true');
    }

    toggle.addEventListener('click', function (event) {
      event.stopPropagation();
      if (fab.classList.contains('is-open')) closeMenu();
      else openMenu();
    });
    overlay.addEventListener('click', closeMenu);
    menu.addEventListener('click', function (event) {
      // 立刻关闭，别挡住 hash 跳转
      if (event.target.closest('a')) closeMenu();
    });
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') closeMenu();
    });

    // 滚动高亮当前章节：判定线取吸顶 header 下沿，与 html 的 scroll-padding-top 同口径
    var navHeader = document.querySelector('.site-header');
    function updateActive() {
      var line = (navHeader ? navHeader.getBoundingClientRect().height : 0) + 24;
      var current = 0;
      for (var k = 0; k < sectionTargets.length; k++) {
        var target = sectionTargets[k];
        if (!target) continue;
        if (target.getBoundingClientRect().top <= line) current = k;
        else if (k > 0) break;
      }
      if (current === lastActive) return;
      lastActive = current;
      for (var m = 0; m < links.length; m++) {
        links[m].classList.toggle('active', m === current);
      }
    }

    // 与页面其他滚动监听一致：rAF 节流
    var ticking = false;
    window.addEventListener('scroll', function () {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(function () {
        updateActive();
        ticking = false;
      });
    }, { passive: true });
    updateActive();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();

/* ── 跨页悬停预取（Speculation Rules API，支持则渐进增强，不支持静默跳过）── */
(function () {
  'use strict';

  function installSpeculationRules() {
    if (
      typeof HTMLScriptElement === 'undefined' ||
      typeof HTMLScriptElement.supports !== 'function' ||
      !HTMLScriptElement.supports('speculationrules')
    ) {
      return false;
    }
    if (!document || !document.head) return false;
    if (document.querySelector('script[type="speculationrules"][data-rn-speculation]')) {
      return false;
    }
    var script = document.createElement('script');
    script.type = 'speculationrules';
    script.setAttribute('data-rn-speculation', '1');
    script.textContent = JSON.stringify({
      prefetch: [
        {
          tag: 'rn-mpa-prefetch',
          where: {
            and: [
              { href_matches: '/*' },
              {
                selector_matches:
                  "a[href*='detail.html'], a[href*='roadmap.html'], a[href*='company.html'], a[href*='lab.html'], a[href*='hubs.html'], a[href*='change-log.html'], a[href*='discovery.html']",
              },
              {
                not: {
                  selector_matches:
                    "[href*='graph.html'], [href*='star-history.html'], [target='_blank'], [rel~='nofollow'], .do-not-prefetch",
                },
              },
            ],
          },
          eagerness: 'moderate',
        },
      ],
    });
    document.head.appendChild(script);
    return true;
  }

  if (typeof window !== 'undefined') {
    window.RNInstallSpeculationRules = installSpeculationRules;
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', installSpeculationRules);
    } else {
      installSpeculationRules();
    }
  }
})();
