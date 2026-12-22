const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const read = file => readFileSync(resolve(__dirname, '..', file), 'utf8');
const source = read('docs/main.js');
const markdown = read('roadmap/motion-control.md');
const end = markdown.indexOf('\n## ');
assert.ok(end > 0);

function section(first, next) {
  const i = source.indexOf(first);
  const j = source.indexOf(next, i);
  assert.ok(i >= 0 && j > i, first);
  return source.slice(i, j);
}

function reader(t, extraLinks = []) {
  const { window: w } = new JSDOM('<article></article>', {
    url: 'https://example.test/roadmap.html?id=roadmap-motion-control', runScripts: 'outside-only',
  });
  t.after(() => w.close());
  w.eval([
    read('docs/html-sanitizer.js'),
    section('  function setSafeMarkdownHtml(', '  function updateThemeToggle('),
    section('  const matchHtmlRegExp', '  function referenceSourceLineHasLink('),
    section('  function normalizeInternalMarkdownTarget(', '  function renderCodeBlock('),
    section('  function slugifyHeading(', '  function collectMarkdownHeadings('),
    section('  const RE_HR =', '  function renderChipList('),
    section('  function bindRoadmapVideoChapters(', '  // Catalog and body requests'),
  ].join('\n'));
  const root = w.document.querySelector('article');
  const excerpt = markdown.slice(0, end) + '\n\n<a id="after-videos"></a>';
  w.setSafeMarkdownHtml(root, w.renderMarkdownContent(excerpt, []));
  const figure = root.querySelector('#roadmap-video + figure.roadmap-video');
  assert.ok(figure);
  const video = figure.querySelector('video');
  const chapters = figure.querySelector('details.roadmap-video-chapters');
  assert.ok(video && chapters);
  const plays = [], scrolls = [];
  video.play = () => {
    plays.push(video.currentTime);
    return Promise.resolve();
  };
  video.scrollIntoView = () => scrolls.push(video.currentTime);
  const extras = extraLinks.map(href => {
    const link = w.document.createElement('a');
    link.href = href;
    chapters.append(link);
    return link;
  });
  w.bindRoadmapVideoChapters(root);
  function click(link, options = {}, canceled = false) {
    const event = new w.MouseEvent('click', { bubbles: true, cancelable: true, ...options });
    if (canceled) event.preventDefault();
    let intercepted;
    root.addEventListener('click', e => {
      intercepted = e.defaultPrevented;
      e.preventDefault(); // Keep native navigation out of JSDOM after recording the player's decision.
    }, { once: true });
    link.dispatchEvent(event);
    return intercepted;
  }
  return { root, figure, video, chapters, click, plays, scrolls, extras };
}

test('the full introduction shows only the original player with its chapter list collapsed', t => {
  const { root, video, chapters } = reader(t);
  assert.doesNotMatch(markdown, /project-video|roadmap-project-guide|roadmap-motion-control-video\/project/);
  assert.equal(root.querySelectorAll('video').length, 1);
  assert.equal(video.closest('details'), null);
  assert.equal(video.controls, true);
  assert.equal(video.querySelector('source').getAttribute('src'), 'assets/video/roadmap-motion-control-explained.mp4');
  assert.equal(chapters.open, false);
  assert.equal(root.querySelector('#after-videos').closest('details'), null);
  assert.doesNotMatch(root.textContent, /项目导读|<\/(?:details|figure)>/);
});

test('opening the list lets each of the 24 chapters seek and play at the linked timestamp', t => {
  const { chapters, video, click, plays, scrolls } = reader(t);
  chapters.querySelector('summary').click();
  assert.equal(chapters.open, true);
  const links = chapters.querySelectorAll('a');
  assert.equal(links.length, 24);
  let last = -1;
  for (const link of links) {
    const time = Number(link.hash.slice(3));
    const stamp = link.textContent.split(' ')[0].split(':').reduce((s, part) => s * 60 + Number(part), 0);
    assert.equal(Math.floor(time), stamp, link.textContent);
    assert.ok(time > last);
    last = time;
    assert.equal(click(link), true);
    assert.equal(video.currentTime, time);
    assert.equal(plays.at(-1), time);
    assert.equal(scrolls.at(-1), time);
  }
  assert.equal(plays.length, links.length);
  assert.equal(scrolls.length, links.length);
});

test('modified clicks, unrelated links, malformed timestamps and media errors preserve native navigation', t => {
  const { figure, video, chapters, plays, scrolls, click, extras } = reader(t, [
    'https://example.org/other.mp4#t=10',
    'assets/video/roadmap-motion-control-explained.mp4#t=-3',
    'assets/video/roadmap-motion-control-explained.mp4#t=1.2.3',
  ]);
  chapters.open = true;
  const chapter = chapters.querySelectorAll('a')[1];
  for (const key of ['ctrlKey', 'metaKey', 'shiftKey', 'altKey']) assert.equal(click(chapter, { [key]: true }), false);
  assert.equal(click(chapter, { button: 1 }), false);
  click(chapter, {}, true);
  for (const link of [...extras, ...figure.querySelectorAll('figcaption a, video a')]) assert.equal(click(link), false);
  Object.defineProperty(video, 'error', { value: { code: 4 } });
  assert.equal(click(chapter), false);
  assert.equal(video.currentTime, 0);
  assert.equal(plays.length, 0);
  assert.equal(scrolls.length, 0);
});
