// 路线正文章节折叠与全站 CSS content-visibility / contain-intrinsic-size 回归测试：
// 1. 禁止对任何 <details> 及其派生物设 content-visibility: auto（防 WebKit/Safari 收起后高度冻结留白）
// 2. 全站 contain-intrinsic-size 统一显式使用 `auto none auto <length>`（避免意外约束 flex/grid 列表行内宽度）
// 3. 路线目录点击与 hash 深链可展开外层章节及嵌套 <details>（含同一 hash 收起后再次点击目录）
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const readDoc = (file) => readFileSync(resolve(__dirname, '../docs', file), 'utf8');
const styleSource = readDoc('style.css');
const mainSource = readDoc('main.js');

const ALL_HTML_PAGES = [
  '404.html',
  'change-log.html',
  'company.html',
  'detail.html',
  'discovery.html',
  'graph.html',
  'hubs.html',
  'index.html',
  'lab.html',
  'references.html',
  'roadmap.html',
  'star-history.html',
];

function stripCssComments(css) {
  return String(css || '').replace(/\/\*[\s\S]*?\*\//g, '');
}

test('CSS never applies content-visibility: auto to <details> or collapsible roadmap sections', () => {
  const cleanCss = stripCssComments(styleSource);
  assert.doesNotMatch(
    cleanCss,
    /\.roadmap-major-section(?::not\(\[open\]\))?\s*\{[^}]*content-visibility\s*:/,
    '.roadmap-major-section 不得启用 content-visibility',
  );

  const forbiddenSelectorRe =
    /(?:^|[\s,>+~])details\b|\.roadmap-major-section\b|\.selftest-answers\b|\.roadmap-vtree-stage\b|\.roadmap-flow-details\b|\.roadmap-stage-flow-details\b|\.tech-map-group\b|\.roadmap-video-chapters\b/i;

  for (const match of cleanCss.matchAll(/([^{}]+)\{([^{}]+)\}/g)) {
    const selector = match[1].trim();
    const body = match[2];
    if (/content-visibility\s*:\s*auto\b/i.test(body)) {
      assert.doesNotMatch(
        selector,
        forbiddenSelectorRe,
        `不得对 <details> 折叠容器 "${selector}" 使用 content-visibility: auto`,
      );
    }
  }
});

test('all contain-intrinsic-size rules across docs preserve inline width via auto none auto <height>', () => {
  const sources = [
    { file: 'style.css', css: stripCssComments(styleSource) },
    ...ALL_HTML_PAGES.map((file) => ({ file, css: stripCssComments(readDoc(file)) })),
  ];

  const found = [];
  for (const { file, css } of sources) {
    for (const match of css.matchAll(/contain-intrinsic-size\s*:\s*([^;{}]+);/gi)) {
      const value = match[1].trim();
      found.push({ file, value });
      assert.match(
        value,
        /^auto\s+none\s+auto\s+\d+(?:\.\d+)?px$/i,
        `${file} 中的 contain-intrinsic-size "${value}" 必须使用 "auto none auto <height>"`,
      );
    }
  }
  assert.ok(found.length >= 5, '应覆盖全站全部 contain-intrinsic-size 声明');
});

function createTocHarness(initialHash) {
  const bindStart = mainSource.indexOf('  function bindDetailTocEntryNavigation(tocContainer)');
  const bindEnd = mainSource.indexOf('  function enhanceDetailHeadings(container)', bindStart);
  const hashStart = mainSource.indexOf('  function scrollToDetailHashTarget(container)');
  const expandEnd = mainSource.indexOf('  function findCitationTargetElement(', hashStart);
  assert.ok(bindStart >= 0 && bindEnd > bindStart, 'found bindDetailTocEntryNavigation');
  assert.ok(hashStart >= 0 && expandEnd > hashStart, 'found scrollToDetailHashTarget & expandAncestorDetails');

  const snippet = [
    mainSource.slice(bindStart, bindEnd),
    mainSource.slice(hashStart, expandEnd),
  ].join('\n');

  const html = `<!doctype html><html><body>
    <nav id="toc">
      <ol>
        <li><a id="linkZh" href="#中文章节">中文章节</a></li>
        <li><span id="entryNested" class="toc-entry" data-href="#h3-nested" role="link" tabindex="0">带内链小节</span></li>
      </ol>
    </nav>
    <article id="content">
      <details id="secZh" class="roadmap-major-section">
        <summary><h2 id="中文章节">中文章节</h2></summary>
        <div class="roadmap-major-section-body"><p>Body</p></div>
      </details>
      <details id="secOuter" class="roadmap-major-section">
        <summary><h2 id="stage-1">Stage 1</h2></summary>
        <div class="roadmap-major-section-body">
          <details id="secInner" class="selftest-answers">
            <summary>参考答案</summary>
            <h3 id="h3-nested">带内链小节</h3>
          </details>
        </div>
      </details>
    </article>
  </body></html>`;

  const dom = new JSDOM(html, {
    url: `https://example.test/roadmap.html?id=roadmap-depth-vla${initialHash || ''}`,
    runScripts: 'outside-only',
  });
  const w = dom.window;
  let spyCalls = 0;
  w.notifyTocSpyScrollSync = () => { spyCalls += 1; };

  const scrollCalls = [];
  for (const el of w.document.querySelectorAll('#content h2, #content h3')) {
    el.scrollIntoView = (opts) => {
      scrollCalls.push({ id: el.id, opts });
    };
  }

  w.eval(snippet + '\nwindow.__harness = { bindDetailTocEntryNavigation, scrollToDetailHashTarget };');
  w.__harness.bindDetailTocEntryNavigation(w.document.getElementById('toc'));

  return {
    dom,
    w,
    scrollCalls,
    getSpyCalls: () => spyCalls,
  };
}

test('TOC .toc-entry click expands outer and nested <details> and scrolls to heading', () => {
  const { dom, w, scrollCalls, getSpyCalls } = createTocHarness('');
  try {
    const outer = w.document.getElementById('secOuter');
    const inner = w.document.getElementById('secInner');
    assert.equal(outer.open, false);
    assert.equal(inner.open, false);

    w.document.getElementById('entryNested').click();

    assert.equal(outer.open, true);
    assert.equal(inner.open, true);
    assert.equal(w.location.hash, '#h3-nested');
    assert.equal(scrollCalls.length, 1);
    assert.equal(scrollCalls[0].id, 'h3-nested');
    assert.equal(getSpyCalls(), 1);
  } finally {
    dom.window.close();
  }
});

test('re-clicking same-hash TOC anchor after collapsing chapter re-opens it and scrolls smoothly', () => {
  const encodedHash = '#' + encodeURIComponent('中文章节');
  const { dom, w, scrollCalls, getSpyCalls } = createTocHarness(encodedHash);
  try {
    const secZh = w.document.getElementById('secZh');
    assert.equal(secZh.open, false);

    const link = w.document.getElementById('linkZh');
    const ev = new w.MouseEvent('click', { bubbles: true, cancelable: true });
    const notCanceled = link.dispatchEvent(ev);

    assert.equal(notCanceled, false, 'same-hash click should preventDefault and handle smooth scroll');
    assert.equal(secZh.open, true);
    assert.equal(scrollCalls.length, 1);
    assert.equal(scrollCalls[0].id, '中文章节');
    assert.equal(getSpyCalls(), 1);
  } finally {
    dom.window.close();
  }
});

test('scrollToDetailHashTarget expands nested <details> ancestors', () => {
  const { dom, w, scrollCalls } = createTocHarness('#h3-nested');
  try {
    const outer = w.document.getElementById('secOuter');
    const inner = w.document.getElementById('secInner');
    const content = w.document.getElementById('content');
    assert.equal(outer.open, false);
    assert.equal(inner.open, false);

    w.__harness.scrollToDetailHashTarget(content);

    assert.equal(outer.open, true);
    assert.equal(inner.open, true);
    assert.equal(scrollCalls.length, 1);
    assert.equal(scrollCalls[0].id, 'h3-nested');
  } finally {
    dom.window.close();
  }
});
