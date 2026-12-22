const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');
const { JSDOM } = require('jsdom');

const root = resolve(__dirname, '..');
const source = readFileSync(resolve(root, 'docs/main.js'), 'utf8');
const context = vm.createContext({ DETAIL_CONTENT_SKIP_SECTIONS: [] });
vm.runInContext(`
  function escapeHtml(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }
  function isSafeUrl(url) { return /^https?:/.test(url); }
  function slugifyHeading(s) { return s; }
  function collectMarkdownHeadings() { return []; }
  function normalizeCodeLang(s) { return s; }
  function renderCodeBlock() { return ''; }
  function parseMarkdownImageToken() { return null; }
`, context);

function load(start, end) {
  const i = source.indexOf(start);
  const j = source.indexOf(end, i);
  assert.ok(i >= 0 && j > i, start);
  vm.runInContext(source.slice(i, j), context);
}

load('  function stripYamlFrontmatter(', '  // 详情页正文与独立 UI');
load('  function normalizeInternalMarkdownTarget(', '  function normalizeCodeLang(');
load('  const RE_HR =', '  function renderChipList(');

function render(md, markdownContext) {
  return JSDOM.fragment(context.renderMarkdownContent(md, undefined, markdownContext));
}

test('roadmap bookmarks survive Markdown rendering and stay with their collapsed chapter', () => {
  const article = JSDOM.fragment('<article></article>').firstChild;
  article.append(render([
    '## Previous',
    '<a id="l1-序言机器人技术栈全景--怎么读这条路线"></a>',
    '## Introduction',
    '<a id="30-秒看懂一台机器人在干嘛"></a>',
    '### Overview',
    '<a id="一本贯穿全程的教材modern-robotics"></a>',
    '### Textbook',
    '## Learning',
    '<a id="l54-动作重定向"></a>',
    '### Retargeting',
    '<a id="module-m07"></a>',
    '### M07',
    '<a id="not a bookmark"></a>',
    '<a id="extra" class="extra"></a>',
  ].join('\n\n')));
  const start = source.indexOf('  function wrapRoadmapCollapsibleMajorHeadings(');
  const end = source.indexOf('  function wrapRoadmapTimelineSections(', start);
  assert.ok(start >= 0 && end > start);
  vm.runInNewContext(source.slice(start, end) + '\nwrapRoadmapCollapsibleMajorHeadings(article);',
    { article, document: article.ownerDocument });
  const bookmarks = Array.from(article.querySelectorAll('a[id]'), a =>
    [a.id, a.closest('details').querySelector('summary h2').id]);
  assert.deepEqual(bookmarks, [
    ['l1-序言机器人技术栈全景--怎么读这条路线', 'Introduction'],
    ['30-秒看懂一台机器人在干嘛', 'Introduction'],
    ['一本贯穿全程的教材modern-robotics', 'Introduction'],
    ['l54-动作重定向', 'Learning'],
    ['module-m07', 'Learning'],
  ]);
});

function readWiki(name) {
  const file = 'wiki/overview/' + name + '.md';
  return [readFileSync(resolve(root, file), 'utf8'), file];
}

test('humanoid map preserves all 19 rows, price text, link and last column', () => {
  const [md, currentPath] = readWiki('open-source-buildable-humanoids-19-technology-map');
  const fragment = render(md, {
    currentPath,
    routeIndex: { 'wiki/entities/roboprime.md': 'detail.html?id=entity-roboprime' },
  });
  const table = Array.from(fragment.querySelectorAll('table')).find(t => t.tHead.rows[0].cells.length === 5);
  assert.ok(table);
  const rows = Array.from(table.tBodies[0].rows);
  assert.equal(rows.length, 19);
  assert.ok(rows.every(row => row.cells.length === 5));
  assert.deepEqual(Array.from(rows[0].cells, c => c.textContent), ['1', 'RoboPrime', '约 $60–100', 'roboprime', '新建']);
  assert.equal(rows[0].cells[3].querySelector('a').getAttribute('href'), 'detail.html?id=entity-roboprime');
  assert.equal(rows[18].cells[4].textContent, '复用');
  assert.equal(table.querySelectorAll('.math-inline').length, 0);
  const auditTable = Array.from(fragment.querySelectorAll('table')).find(t => t.tHead.rows[0].cells.length === 4);
  const endeavor = Array.from(auditTable.tBodies[0].rows).find(row => row.cells[0].textContent === 'Endeavor II');
  assert.deepEqual(Array.from(endeavor.cells, c => c.textContent),
    ['Endeavor II', '价格约 $600', 'README 为 $600–$800', '采用 README 区间']);
});

test('splitter preserves complete code and TeX, but not unmatched delimiters across cells', () => {
  const split = row => Array.from(context.splitMarkdownTableCells(row));
  const dollars = String.raw`| $599 | $1,200 | \$0.51 / \$2.07 | $0.99$ | $|a|$ |`;
  assert.deepEqual(split(dollars), ['$599', '$1,200', String.raw`\$0.51 / \$2.07`, '$0.99$', '$|a|$']);
  const spans = [String.raw`\(P(a|b)\)`, String.raw`\[|x|\]`, '$$|z|$$', '`x|y`', '``x`|y``', String.raw`a\|b`];
  assert.deepEqual(split('| ' + spans.join(' | ') + ' |'), spans);
  assert.deepEqual(split('| ``bad` | $50 | tail |'), ['``bad`', '$50', 'tail']);
  assert.deepEqual(split(String.raw`| \(broken | $$broken |  |`), [String.raw`\(broken`, '$$broken', '']);
});

test('project overview header and all body rows have three columns', () => {
  const [md, currentPath] = readWiki('robot-open-source-wechat-githubstore-18-projects');
  const table = Array.from(render(md, { currentPath }).querySelectorAll('table'))
    .find(t => t.tBodies[0].rows.length === 18);
  assert.deepEqual(Array.from(table.tHead.rows[0].cells, c => c.textContent), ['#', '项目（实体页）', '一句话']);
  assert.ok(Array.from(table.tBodies[0].rows).every(row => row.cells.length === 3));
});

test('escaped currency stays literal while escaped dollars inside real TeX stay math', () => {
  const table = render([
    '| 费用 | 公式 |',
    '| --- | --- |',
    String.raw`| \$0.51 / \$2.07 | $\$0.018 \pm 0.002$ |`,
  ].join('\n')).querySelector('table');
  const row = table.tBodies[0].rows[0];
  assert.equal(row.cells[0].textContent, '$0.51 / $2.07');
  assert.equal(row.cells[0].querySelector('.math-inline'), null);
  assert.equal(row.cells[1].querySelector('.math-inline').textContent, String.raw`\(\$0.018 \pm 0.002\)`);
});
