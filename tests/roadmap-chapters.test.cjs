const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { test } = require('node:test');
const { JSDOM } = require('jsdom');

const read = file => readFileSync(resolve(__dirname, '..', file), 'utf8');
const source = read('docs/main.js');
const markdown = read('roadmap/motion-control.md');
const start = markdown.indexOf('<a id="project-video"');
const end = markdown.indexOf('\n## ', start);
assert.ok(start >= 0 && end > start);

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
    section('  const RE_HR =', '  function renderChipList('),
    section('  function bindRoadmapVideoChapters(', '  // Catalog and body requests'),
  ].join('\n'));
  const root = w.document.querySelector('article');
  const excerpt = markdown.slice(start, end) + '\n\n<a id="after-videos"></a>';
  w.setSafeMarkdownHtml(root, w.renderMarkdownContent(excerpt, []));
  const archive = root.querySelector('details.roadmap-video-archive');
  const figures = [...root.querySelectorAll('figure.roadmap-video')];
  const videos = figures.map(figure => figure.querySelector('video'));
  const plays = [], scrolls = [];
  for (const video of videos) {
    Object.defineProperty(video, 'paused', { writable: true, value: true });
    video.pause = () => { video.paused = true; };
    video.play = () => {
      plays.push(video);
      video.paused = false;
      video.dispatchEvent(new w.Event('play'));
      return Promise.resolve();
    };
    video.scrollIntoView = () => scrolls.push(video);
  }
  const extras = extraLinks.map(href => {
    const link = w.document.createElement('a');
    link.href = href;
    figures[0].querySelector('.roadmap-video-chapters').append(link);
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
  return { root, archive, figures, videos, click, plays, scrolls, extras };
}

test('both chapter lists survive rendering and seek their own videos at every linked timestamp', t => {
  const { root, archive, figures, videos, click, plays, scrolls } = reader(t);
  assert.equal(figures.length, 2);
  assert.equal(archive.open, false);
  assert.ok(archive.contains(figures[1]));
  assert.equal(archive.querySelector('details'), null);
  assert.equal(root.querySelector('#after-videos').closest('details'), null);
  assert.doesNotMatch(root.textContent, /<\/(?:details|figure)>/);
  figures[0].querySelector('details.roadmap-video-chapters').open = true;
  figures.forEach((figure, i) => {
    if (i === 1) archive.open = true;
    const links = figure.querySelectorAll('.roadmap-video-chapters a');
    assert.equal(links.length, [7, 24][i]);
    let last = -1;
    for (const link of links) {
      const time = Number(link.hash.slice(3));
      const stamp = link.textContent.split(' ')[0].split(':').reduce((s, part) => s * 60 + Number(part), 0);
      assert.equal(Math.floor(time), stamp, link.textContent);
      assert.ok(time > last);
      last = time;
      assert.equal(click(link), true);
      assert.equal(videos[i].currentTime, time);
      assert.equal(plays.at(-1), videos[i]);
      assert.equal(scrolls.at(-1), videos[i]);
    }
  });
  assert.equal(plays.length, 31);
  assert.equal(scrolls.length, 31);
});

test('native playback pauses the other video and closing the archive pauses the original', async t => {
  const { archive, videos: [guide, original] } = reader(t);
  archive.open = true;
  await guide.play();
  await original.play();
  assert.ok(guide.paused && !original.paused);
  await guide.play();
  assert.ok(original.paused && !guide.paused);
  await original.play();
  const closed = new Promise(resolve => archive.addEventListener('toggle', resolve, { once: true }));
  archive.open = false;
  await closed;
  assert.ok(original.paused);
});

test('modified clicks, unrelated links, malformed timestamps and media errors preserve native navigation', t => {
  const { figures, videos: [video], plays, scrolls, click, extras } = reader(t, [
    'https://example.org/other.mp4#t=10',
    'assets/video/roadmap-project-guide.mp4#t=-3',
    'assets/video/roadmap-project-guide.mp4#t=1.2.3',
  ]);
  const chapter = figures[0].querySelectorAll('.roadmap-video-chapters a')[1];
  for (const key of ['ctrlKey', 'metaKey', 'shiftKey', 'altKey']) assert.equal(click(chapter, { [key]: true }), false);
  assert.equal(click(chapter, { button: 1 }), false);
  click(chapter, {}, true);
  for (const link of [...extras, ...figures[0].querySelectorAll('figcaption a')]) assert.equal(click(link), false);
  Object.defineProperty(video, 'error', { value: { code: 4 } });
  assert.equal(click(chapter), false);
  assert.equal(video.currentTime, 0);
  assert.equal(plays.length, 0);
  assert.equal(scrolls.length, 0);
});
