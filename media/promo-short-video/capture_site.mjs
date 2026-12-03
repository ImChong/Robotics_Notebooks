import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '../..');
const DOCS_DIR = path.join(REPO_ROOT, 'docs');
const OUT_DIR = path.join(HERE, 'out', 'captures');
fs.mkdirSync(OUT_DIR, { recursive: true });

const CHROME_PATH = process.env.CHROME || process.env.CHROME_PATH || '/usr/bin/google-chrome';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.wasm': 'application/wasm',
  '.xml': 'application/xml; charset=utf-8',
};

function startStaticServer(rootDir) {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
      let relPath = decodeURIComponent(reqUrl.pathname);
      if (relPath === '/' || relPath === '') relPath = '/index.html';
      const absPath = path.resolve(rootDir, '.' + relPath);
      if (!absPath.startsWith(rootDir)) {
        res.writeHead(403);
        res.end('Forbidden');
        return;
      }
      fs.stat(absPath, (err, st) => {
        if (err || !st.isFile()) {
          res.writeHead(404);
          res.end('Not Found');
          return;
        }
        const ext = path.extname(absPath).toLowerCase();
        res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
        fs.createReadStream(absPath).pipe(res);
      });
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}/` });
    });
  });
}

async function openContext(browser, viewport, dpr = 2, extraInit = null) {
  const context = await browser.newContext({ viewport, deviceScaleFactor: dpr });
  await context.addInitScript(() => {
    localStorage.setItem('robotics-notebooks-theme', 'dark');
    localStorage.setItem('robotics-home-language', 'zh');
  });
  if (extraInit) {
    await context.addInitScript(extraInit);
  }
  const page = await context.newPage();
  page.on('pageerror', (e) => console.error('[pageerror]', e.message));
  return { context, page };
}

async function setupPerspectiveGraph(page, baseUrl) {
  await page.goto(baseUrl + 'graph.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => window.__RN_GRAPH2D_DEBUG__?.visibility && window.__RN_GRAPH2D_DEBUG__.visibility().total > 1000,
    { timeout: 45000 }
  );
  await page.waitForTimeout(800);
  const switched = await page.evaluate(() => {
    const btn = document.getElementById('toolbar-view-perspective') || document.getElementById('view-mode-perspective');
    if (btn) {
      btn.click();
      return true;
    }
    if (window.__RN_GRAPH2D_DEBUG__?.setSpatialViewMode) {
      window.__RN_GRAPH2D_DEBUG__.setSpatialViewMode('perspective');
      return true;
    }
    return false;
  });
  if (!switched) throw new Error('Could not switch graph.html to 3D 地形 mode');

  await page.waitForFunction(
    () => {
      const dbg = window.__RN_GRAPH2D_DEBUG__;
      if (!dbg || dbg.spatialViewMode() !== 'perspective') return false;
      const stage = document.getElementById('graph-perspective-stage');
      const canvas = stage ? stage.querySelector('canvas') : null;
      return canvas && !stage.hidden && canvas.width > 100 && canvas.height > 100;
    },
    { timeout: 45000 }
  );
  // 隐藏悬停 tooltip，避免录屏时鼠标路径经过节点触发杂项浮窗
  await page.addStyleTag({
    content: '#graph-tooltip, .graph-hover-tooltip { display: none !important; opacity: 0 !important; }',
  });
  // 等待等高线山峰渐显、标签排布稳定
  await page.waitForTimeout(2200);
}

async function captureGraphHeroAndSpin(browser, baseUrl, skipHero = false) {
  if (!skipHero) {
    console.log('1) Capturing graph_3d_hero.png ...');
    const { context, page } = await openContext(browser, { width: 1080, height: 1000 }, 2);
    await setupPerspectiveGraph(page, baseUrl);
    await page.screenshot({ path: path.join(OUT_DIR, 'graph_3d_hero.png') });
    await context.close();
  }

  console.log('2) Recording clean tooltip-free graph_3d_spin.mp4 (18s / 270 keyframes @ 15fps -> blended 30fps) ...');
  {
    const { context, page } = await openContext(browser, { width: 840, height: 580 }, 1);
    await setupPerspectiveGraph(page, baseUrl);

    const mp4Path = path.join(OUT_DIR, 'graph_3d_spin.mp4');
    const ff = spawn(
      'ffmpeg',
      [
        '-y',
        '-loglevel',
        'error',
        '-f',
        'image2pipe',
        '-framerate',
        '15',
        '-c:v',
        'mjpeg',
        '-i',
        '-',
        '-vf',
        'minterpolate=fps=30:mi_mode=blend',
        '-c:v',
        'libx264',
        '-preset',
        'medium',
        '-crf',
        '17',
        '-pix_fmt',
        'yuv420p',
        '-colorspace',
        'bt709',
        '-color_primaries',
        'bt709',
        '-color_trc',
        'bt709',
        '-color_range',
        'tv',
        '-movflags',
        '+faststart',
        mp4Path,
      ],
      { stdio: ['pipe', 'inherit', 'inherit'] }
    );

    // 始终从左上角工具栏下方空白黑幕区（x=75..360, y=135）起手拖拽，确保只触发 orbit 而不碰到中心山峰节点
    const startX = 75;
    const skyY = 135;
    let curX = startX;
    let curY = skyY;
    await page.mouse.move(curX, curY);
    await page.mouse.down();

    const totalFrames = 270;
    let sidebarOpened = false;

    for (let i = 0; i < totalFrames; i++) {
      if (i < 145) {
        // 前 ~9.7s：连续环绕旋转 + 轻微俯仰变化 + 缓慢推近
        const stepX = 3.1;
        const stepY = Math.sin(i * 0.06) * 0.65;
        curX += stepX;
        curY = Math.max(122, Math.min(165, curY + stepY));
        if (curX > 380) {
          await page.mouse.up();
          curX = startX;
          curY = skyY;
          await page.mouse.move(curX, curY);
          await page.mouse.down();
        } else {
          await page.mouse.move(curX, curY);
        }
        if (i > 20 && i < 80 && i % 4 === 0) {
          await page.mouse.wheel(0, -50);
        }
      } else if (i === 145 && !sidebarOpened) {
        await page.mouse.up();
        sidebarOpened = true;
        await page.evaluate(() => {
          const dbg = window.__RN_GRAPH2D_DEBUG__;
          if (dbg && dbg.openSidebarById) {
            const ok = dbg.openSidebarById('wiki/concepts/sim2real.md') || dbg.openSidebarById('wiki/methods/vla.md');
            console.log('openSidebarById:', ok);
          }
        });
        await page.waitForTimeout(400);
        curX = startX;
        curY = skyY;
        await page.mouse.move(curX, curY);
        await page.mouse.down();
      } else {
        // 打开侧栏后继续在左上空白区慢速绕飞
        curX += 1.7;
        curY = Math.max(122, Math.min(160, curY + Math.cos(i * 0.05) * 0.35));
        if (curX > 320) {
          await page.mouse.up();
          curX = startX;
          curY = skyY;
          await page.mouse.move(curX, curY);
          await page.mouse.down();
        } else {
          await page.mouse.move(curX, curY);
        }
      }

      await page.evaluate(() => new Promise((r) => requestAnimationFrame(r)));
      const buf = await page.screenshot({ type: 'jpeg', quality: 92 });
      if (!ff.stdin.write(buf)) {
        await new Promise((r) => ff.stdin.once('drain', r));
      }
      if (i % 45 === 0) console.log(`  spin frame ${i}/${totalFrames}`);
    }

    await page.mouse.up().catch(() => {});
    ff.stdin.end();
    await new Promise((r) => ff.on('close', r));

    execFileSync('ffmpeg', [
      '-y',
      '-loglevel',
      'error',
      '-ss',
      '2.5',
      '-i',
      mp4Path,
      '-frames:v',
      '1',
      path.join(OUT_DIR, 'graph_3d_spin_early.png'),
    ]);
    execFileSync('ffmpeg', [
      '-y',
      '-loglevel',
      'error',
      '-ss',
      '12.5',
      '-i',
      mp4Path,
      '-frames:v',
      '1',
      path.join(OUT_DIR, 'graph_3d_spin_sidebar.png'),
    ]);
    await context.close();
  }
}

async function captureHomeHero(browser, baseUrl) {
  console.log('3) Capturing home_hero.png ...');
  const { context, page } = await openContext(browser, { width: 1080, height: 1020 }, 2);
  await page.goto(baseUrl + 'index.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => {
      const n = document.getElementById('heroNodeCount')?.textContent?.replace(/,/g, '') || '';
      return Number(n) >= 8000;
    },
    { timeout: 30000 }
  );
  await page.waitForTimeout(1600);
  await page.screenshot({ path: path.join(OUT_DIR, 'home_hero.png') });
  await context.close();
}

async function captureRoadmapMain(browser, baseUrl) {
  console.log('4) Capturing roadmap_main.png ...');
  const { context, page } = await openContext(browser, { width: 1080, height: 1060 }, 2);
  await page.goto(baseUrl + 'roadmap.html?id=roadmap-motion-control', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => {
      const h1 = document.getElementById('roadmapTitle')?.textContent || '';
      const tree = document.getElementById('roadmapKnowledgeMapTree');
      return h1 && !h1.includes('正在读取') && tree && tree.children.length > 0;
    },
    { timeout: 30000 }
  );
  await page.waitForTimeout(800);
  await page.evaluate(() => {
    const mapWrap = document.getElementById('roadmapKnowledgeMapWrap');
    if (mapWrap) {
      window.scrollTo({ top: Math.max(0, mapWrap.getBoundingClientRect().top + window.scrollY - 84), behavior: 'instant' });
    }
  });
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(OUT_DIR, 'roadmap_main.png') });
  await context.close();
}

async function captureSearchAndAi(browser, baseUrl) {
  console.log('5) Capturing search_and_ai.png ...');
  const { context, page } = await openContext(
    browser,
    { width: 1080, height: 1020 },
    2,
    () => {
      window.RN_KB_CHAT_CONFIG = { endpoint: '', turnstileSiteKey: '' };
    }
  );
  await page.goto(baseUrl + 'index.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.getElementById('wikiSearchInput') && document.getElementById('kbChatToggle'), {
    timeout: 30000,
  });
  await page.evaluate(() => {
    const el = document.getElementById('wiki-search');
    if (el) window.scrollTo({ top: Math.max(0, el.getBoundingClientRect().top + window.scrollY - 76), behavior: 'instant' });
  });
  await page.fill('#wikiSearchInput', 'Sim2Real');
  await page.waitForFunction(
    () => (document.getElementById('wikiSearchResults')?.children?.length || 0) > 0,
    { timeout: 15000 }
  );
  await page.evaluate(() => {
    const fab = document.getElementById('fabMainToggle');
    if (fab && !fab.hidden) fab.click();
    const chatBtn = document.getElementById('kbChatToggle');
    if (chatBtn) chatBtn.click();
  });
  await page.waitForFunction(() => window.RNKbChat && typeof window.RNKbChat.ask === 'function', { timeout: 25000 });
  await page.evaluate(() => {
    if (!window.RNKbChat.isOpen()) window.RNKbChat.open();
    window.RNKbChat.ask('什么是 Sim2Real？');
  });
  await page.waitForFunction(
    () => document.querySelectorAll('.kb-chat-msg--assistant .kb-chat-cite-pill').length > 0,
    { timeout: 25000 }
  );
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(OUT_DIR, 'search_and_ai.png') });
  await context.close();
}

async function captureDetailMermaid(browser, baseUrl) {
  console.log('6) Capturing detail_mermaid.png ...');
  const { context, page } = await openContext(browser, { width: 1080, height: 1050 }, 2);
  await page.goto(baseUrl + 'detail.html?id=entity-paper-pi0', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => {
      const h1 = document.getElementById('detailTitle')?.textContent || '';
      return h1 && !h1.includes('正在加载') && document.querySelectorAll('.mermaid').length > 0;
    },
    { timeout: 30000 }
  );
  // 滚动触发 Mermaid 懒渲染
  await page.evaluate(() => {
    const m = document.querySelector('.mermaid');
    if (m) m.scrollIntoView({ behavior: 'instant', block: 'center' });
  });
  await page.waitForFunction(
    () => {
      const svgs = Array.from(document.querySelectorAll('.mermaid svg'));
      return svgs.some((s) => {
        const r = s.getBoundingClientRect();
        return r.width > 120 && r.height > 80;
      });
    },
    { timeout: 35000 }
  );
  await page.evaluate(() => {
    const svg = Array.from(document.querySelectorAll('.mermaid svg')).find((s) => s.getBoundingClientRect().height > 80);
    if (svg) {
      const top = svg.getBoundingClientRect().top + window.scrollY - 170;
      window.scrollTo({ top: Math.max(0, top), behavior: 'instant' });
    }
  });
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(OUT_DIR, 'detail_mermaid.png') });
  await context.close();
}

async function captureCompanyRoadmap(browser, baseUrl) {
  console.log('7) Capturing company_roadmap.png ...');
  const { context, page } = await openContext(browser, { width: 1080, height: 1020 }, 2);
  await page.goto(baseUrl + 'company.html?id=unitree', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => {
      const el = document.getElementById('companyRoadmapPage');
      return el && !el.classList.contains('data-loading') && el.querySelectorAll('.co-tabs a, .co-timeline, .co-node').length > 0;
    },
    { timeout: 30000 }
  );
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(OUT_DIR, 'company_roadmap.png') });
  await context.close();
}

async function main() {
  const { server, url } = await startStaticServer(DOCS_DIR);
  console.log('Static server listening at', url);

  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: [
      '--headless=new',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
      '--no-sandbox',
    ],
  });

  try {
    const forceGraph = process.argv.includes('--force-graph');
    const graphOnly = process.argv.includes('--graph-only');
    const hasGraphHero = fs.existsSync(path.join(OUT_DIR, 'graph_3d_hero.png'));
    const hasGraphSpin = fs.existsSync(path.join(OUT_DIR, 'graph_3d_spin.mp4'));
    if (graphOnly || forceGraph || !hasGraphHero || !hasGraphSpin) {
      await captureGraphHeroAndSpin(browser, url, graphOnly && hasGraphHero);
    } else {
      console.log('Skipping graph_3d_hero.png & graph_3d_spin.mp4 (already captured; pass --force-graph to redo).');
    }
    if (!graphOnly) {
      await captureHomeHero(browser, url);
      await captureRoadmapMain(browser, url);
      await captureSearchAndAi(browser, url);
      await captureDetailMermaid(browser, url);
      await captureCompanyRoadmap(browser, url);
    }
    console.log('All site captures finished cleanly in', OUT_DIR);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
