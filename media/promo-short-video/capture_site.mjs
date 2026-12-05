import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '../..');
const DOCS_DIR = path.join(REPO_ROOT, 'docs');
const OUT_DIR = path.join(HERE, 'out', 'captures');
fs.mkdirSync(OUT_DIR, { recursive: true });

const CHROME_PATH = process.env.CHROME || process.env.CHROME_PATH || '/usr/bin/google-chrome';
// 1140x760 满足 >= 1024px 桌面布局断点（首页呈现 7+5 并排英雄区与 TOP-50 图谱），且 3:2 比例严丝合缝匹配 956x638 浏览窗
const VP = { width: 1140, height: 760 };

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

async function openContext(browser, viewport = VP, dpr = 1, extraInit = null) {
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

/**
 * 注入高对比虚拟鼠标指针 + 青色点击涟漪特效，供录屏展现清晰的交互点击轨迹。
 */
async function installCursorOverlay(page) {
  await page.evaluate(() => {
    if (document.getElementById('__rn-cursor-root')) return;
    const style = document.createElement('style');
    style.id = '__rn-cursor-style';
    style.textContent = `
      #__rn-cursor-root {
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 2147483647;
        overflow: hidden;
      }
      #__rn-cursor-arrow {
        position: fixed;
        left: -60px;
        top: -60px;
        width: 30px;
        height: 30px;
        filter: drop-shadow(0 3px 6px rgba(0, 0, 0, 0.78));
        transform: translate(-3px, -2px);
        transition: transform 80ms ease-out;
      }
      .__rn-click-ripple {
        position: fixed;
        width: 52px;
        height: 52px;
        margin-left: -26px;
        margin-top: -26px;
        border-radius: 999px;
        border: 3px solid #38bdf8;
        background: rgba(56, 189, 248, 0.25);
        box-shadow: 0 0 18px rgba(56, 189, 248, 0.8);
        animation: __rnRippleAnim 420ms cubic-bezier(0.16, 1, 0.3, 1) forwards;
      }
      @keyframes __rnRippleAnim {
        0% { transform: scale(0.25); opacity: 1; }
        70% { transform: scale(1.0); opacity: 0.85; }
        100% { transform: scale(1.3); opacity: 0; }
      }
    `;
    document.head.appendChild(style);

    const root = document.createElement('div');
    root.id = '__rn-cursor-root';
    root.innerHTML = `
      <svg id="__rn-cursor-arrow" viewBox="0 0 28 28" fill="none">
        <path d="M5 3L23 14.2L14.3 16.5L10.2 24.5L5 3Z"
              fill="#0b101c" stroke="#ffffff" stroke-width="2.1" stroke-linejoin="round"/>
      </svg>
    `;
    document.body.appendChild(root);

    const arrow = document.getElementById('__rn-cursor-arrow');
    window.__rnCursor = {
      move(x, y) {
        arrow.style.left = `${x}px`;
        arrow.style.top = `${y}px`;
      },
      click(x, y) {
        this.move(x, y);
        arrow.style.transform = 'translate(-3px, -2px) scale(0.84)';
        setTimeout(() => {
          arrow.style.transform = 'translate(-3px, -2px) scale(1)';
        }, 120);
        const r = document.createElement('div');
        r.className = '__rn-click-ripple';
        r.style.left = `${x}px`;
        r.style.top = `${y}px`;
        root.appendChild(r);
        setTimeout(() => r.remove(), 460);
      },
      hide() {
        arrow.style.left = '-60px';
        arrow.style.top = '-60px';
      },
    };
  });
}

/**
 * 干净无重影逐帧录屏器：不用 mi_mode=blend（滚动页面会产生重影），直接按 inputFps 采样输出 30fps BT.709 MP4。
 */
function createFrameRecorder(page, mp4Path, inputFps = 30, outFps = 30) {
  const vfArgs = inputFps === outFps ? [] : ['-vf', `fps=${outFps}`];
  const ff = spawn(
    'ffmpeg',
    [
      '-y',
      '-loglevel',
      'error',
      '-f',
      'image2pipe',
      '-framerate',
      String(inputFps),
      '-c:v',
      'mjpeg',
      '-i',
      '-',
      ...vfArgs,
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

  let curPos = { x: 570, y: 380 };
  let frameCount = 0;

  async function writeBuf(buf) {
    if (!ff.stdin.write(buf)) {
      await new Promise((r) => ff.stdin.once('drain', r));
    }
    frameCount += 1;
  }

  async function snap(count = 1, waitMs = 0) {
    for (let i = 0; i < count; i++) {
      if (waitMs > 0) await page.waitForTimeout(waitMs);
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(r)));
      const buf = await page.screenshot({ type: 'jpeg', quality: 92 });
      await writeBuf(buf);
    }
  }

  async function setCursor(x, y) {
    curPos = { x, y };
    await page.mouse.move(x, y);
    await page.evaluate(
      ([cx, cy]) => {
        if (window.__rnCursor) window.__rnCursor.move(cx, cy);
      },
      [x, y]
    );
  }

  async function moveTo(toX, toY, steps = 22) {
    const startX = curPos.x;
    const startY = curPos.y;
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      const nx = startX + (toX - startX) * ease;
      const ny = startY + (toY - startY) * ease;
      await setCursor(nx, ny);
      await snap(1);
    }
  }

  async function clickAt(x, y, holdAfterFrames = 14, realClick = true) {
    await setCursor(x, y);
    await page.evaluate(
      ([cx, cy]) => {
        if (window.__rnCursor) window.__rnCursor.click(cx, cy);
      },
      [x, y]
    );
    if (realClick) {
      await page.mouse.click(x, y);
    }
    await snap(holdAfterFrames, 12);
  }

  async function finish() {
    ff.stdin.end();
    await new Promise((r) => ff.on('close', r));
    console.log(`  Saved ${path.basename(mp4Path)}: ${frameCount} frames (~${(frameCount / inputFps).toFixed(2)}s @ ${outFps}fps)`);
  }

  return {
    snap,
    setCursor,
    moveTo,
    clickAt,
    finish,
    get pos() {
      return curPos;
    },
    get frames() {
      return frameCount;
    },
  };
}

async function getCenter(page, selector) {
  return page.evaluate((sel) => {
    const el = document.querySelector(sel);
    if (!el) return null;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return null;
    return { x: r.left + r.width * 0.5, y: r.top + r.height * 0.5, w: r.width, h: r.height };
  }, selector);
}

/**
 * S1: 7+5 并排桌面首页亮相 + TOP-50 图谱互动 + 悬停高亮「知识检索」（~15.5s = 465 frames @ 30fps）
 */
async function recordS1Home(browser, baseUrl) {
  console.log('Recording flow_s1_home.mp4 ...');
  const { context, page } = await openContext(browser, VP, 1);
  await page.goto(baseUrl + 'index.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => {
      const n = document.getElementById('heroNodeCount')?.textContent?.replace(/,/g, '') || '';
      const mini = document.querySelectorAll('#mini-graph-svg circle').length;
      return Number(n) >= 8000 && mini > 8;
    },
    { timeout: 35000 }
  );
  await page.waitForTimeout(1600);
  await installCursorOverlay(page);

  const rec = createFrameRecorder(page, path.join(OUT_DIR, 'flow_s1_home.mp4'), 30, 30);
  await rec.setCursor(260, 260);
  await rec.snap(95); // ~3.2s 首屏并排展示

  const statNode = await getCenter(page, '#heroNodeCount');
  if (statNode) {
    await rec.moveTo(statNode.x, statNode.y, 26);
    await rec.snap(25);
  }
  const statEdge = await getCenter(page, '#heroEdgeCount');
  if (statEdge) {
    await rec.moveTo(statEdge.x, statEdge.y, 22);
    await rec.snap(25);
  }
  // 划过右侧 TOP-50 枢纽小图谱，悬停节点触发联动微效
  const miniBox = await getCenter(page, '#mini-graph-wrap');
  if (miniBox) {
    await rec.moveTo(miniBox.x + 15, miniBox.y - 10, 32);
    await rec.snap(40);
    await rec.moveTo(miniBox.x - 40, miniBox.y + 30, 26);
    await rec.snap(35);
  }

  // 最后停在「知识检索」准备进入 STEP 1
  const searchLink = await getCenter(page, 'a[data-focus-search]');
  if (searchLink) {
    await rec.moveTo(searchLink.x, searchLink.y, 32);
  }
  const remain = Math.max(20, 465 - rec.frames);
  await rec.snap(remain);
  await rec.finish();
  await context.close();
}

/**
 * S2: STEP 1 首页点击「知识检索」-> 键入 VLA -> 毫秒级卡片 & 社区筛选（~12.2s = 366 frames @ 30fps）
 */
async function recordS2Search(browser, baseUrl) {
  console.log('Recording flow_s2_search.mp4 ...');
  const { context, page } = await openContext(browser, VP, 1);
  await page.goto(baseUrl + 'index.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => document.getElementById('wikiSearchInput') && Number((document.getElementById('heroNodeCount')?.textContent || '').replace(/,/g, '')) >= 8000,
    { timeout: 35000 }
  );
  await page.waitForTimeout(1000);
  await installCursorOverlay(page);

  const rec = createFrameRecorder(page, path.join(OUT_DIR, 'flow_s2_search.mp4'), 30, 30);
  const linkPos = (await getCenter(page, 'a[data-focus-search]')) || { x: 112, y: 455 };
  await rec.setCursor(linkPos.x - 50, linkPos.y + 40);
  await rec.snap(20);
  await rec.moveTo(linkPos.x, linkPos.y, 20);

  // 点击「知识检索」并抓拍平滑滚动与高亮搜索框过程
  await rec.clickAt(linkPos.x, linkPos.y, 8, true);
  for (let i = 0; i < 34; i++) {
    await rec.snap(1, 20);
  }

  // 光标移到输入框聚焦并逐字键入 V -> L -> A
  const inputPos = (await getCenter(page, '#wikiSearchInput')) || { x: 420, y: 210 };
  await rec.moveTo(inputPos.x, inputPos.y, 22);
  await rec.clickAt(inputPos.x, inputPos.y, 6, true);
  await page.focus('#wikiSearchInput');

  for (const ch of ['V', 'L', 'A']) {
    await page.keyboard.type(ch);
    await rec.snap(14, 15);
  }
  await page.waitForFunction(
    () => (document.getElementById('wikiSearchResults')?.children?.length || 0) >= 2,
    { timeout: 15000 }
  );
  await rec.snap(28);

  // 帧内轻滚（每次仅 4px，零重影）露出社区筛选条与 VLA 卡片结果
  for (let s = 0; s < 26; s++) {
    await page.evaluate(() => window.scrollBy(0, 4.5));
    await rec.snap(1);
  }

  const firstChip = await getCenter(page, '#wiki-search .filter-chip, #wiki-search .chip, #wikiSearchCommunityChips button');
  if (firstChip) {
    await rec.moveTo(firstChip.x, firstChip.y, 20);
    await rec.snap(18);
  }
  const card1 = await getCenter(page, '#wikiSearchResults .card:nth-child(1)');
  if (card1) {
    await rec.moveTo(card1.x, card1.y, 26);
    await rec.snap(24);
  }
  const card2 = await getCenter(page, '#wikiSearchResults .card:nth-child(2)');
  if (card2) {
    await rec.moveTo(card2.x, card2.y, 22);
  }
  const remain = Math.max(15, 366 - rec.frames);
  await rec.snap(remain);
  await rec.finish();
  await context.close();
}

/**
 * S3: STEP 2 右下角打开「知识问答」-> 点示例问题 -> 点「显示摘录」展开原文 -> 悬停来源链接（~14.8s = 444 frames @ 30fps）
 */
async function recordS3Qa(browser, baseUrl) {
  console.log('Recording flow_s3_qa.mp4 ...');
  const { context, page } = await openContext(
    browser,
    VP,
    1,
    () => {
      window.RN_KB_CHAT_CONFIG = { endpoint: '', turnstileSiteKey: '' };
    }
  );
  await page.goto(baseUrl + 'index.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.getElementById('kbChatToggle'), { timeout: 35000 });
  await page.waitForTimeout(1000);
  await installCursorOverlay(page);

  const rec = createFrameRecorder(page, path.join(OUT_DIR, 'flow_s3_qa.mp4'), 30, 30);
  await rec.setCursor(540, 360);
  await rec.snap(24);

  const chatPos = await page.evaluate(() => {
    const fab = document.getElementById('fabMainToggle');
    const chat = document.getElementById('kbChatToggle');
    if (chat) {
      const r = chat.getBoundingClientRect();
      if (r.width > 10 && r.height > 10) {
        return { mode: 'direct', x: r.left + r.width / 2, y: r.top + r.height / 2 };
      }
    }
    if (fab) {
      const r = fab.getBoundingClientRect();
      return { mode: 'fab', x: r.left + r.width / 2, y: r.top + r.height / 2 };
    }
    return null;
  });
  if (!chatPos) throw new Error('Cannot find #kbChatToggle');

  if (chatPos.mode === 'fab') {
    await rec.moveTo(chatPos.x, chatPos.y, 24);
    await rec.clickAt(chatPos.x, chatPos.y, 10, true);
    const chatBtn2 = await getCenter(page, '#kbChatToggle');
    if (chatBtn2) {
      await rec.moveTo(chatBtn2.x, chatBtn2.y, 14);
      await rec.clickAt(chatBtn2.x, chatBtn2.y, 10, true);
    }
  } else {
    await rec.moveTo(chatPos.x, chatPos.y, 28);
    await rec.clickAt(chatPos.x, chatPos.y, 14, true);
  }

  await page.waitForFunction(
    () => document.querySelectorAll('.kb-chat-starter-btn').length >= 3,
    { timeout: 25000 }
  );
  await rec.snap(24);

  const starterPos = await page.evaluate(() => {
    const btns = Array.from(document.querySelectorAll('.kb-chat-starter-btn'));
    const target = btns.find((b) => (b.textContent || '').includes('VLA')) || btns[2] || btns[0];
    if (!target) return null;
    const r = target.getBoundingClientRect();
    return { x: r.left + r.width * 0.5, y: r.top + r.height * 0.5 };
  });
  if (!starterPos) throw new Error('No starter button found');

  await rec.moveTo(starterPos.x, starterPos.y, 24);
  await rec.clickAt(starterPos.x, starterPos.y, 10, true);

  await page.waitForFunction(
    () => document.querySelectorAll('.kb-chat-msg--assistant .kb-chat-citations__toggle').length > 0,
    { timeout: 25000 }
  );
  await rec.snap(64); // ~2.1s 展示带引用回答

  await page.evaluate(() => {
    const btn = document.querySelector('.kb-chat-msg--assistant .kb-chat-citations__toggle');
    if (btn) btn.scrollIntoView({ behavior: 'instant', block: 'center' });
  });
  await rec.snap(10);
  const excerptBtn = await getCenter(page, '.kb-chat-msg--assistant .kb-chat-citations__toggle');
  if (!excerptBtn) throw new Error('No 显示摘录 toggle found');

  await rec.moveTo(excerptBtn.x, excerptBtn.y, 24);
  await rec.clickAt(excerptBtn.x, excerptBtn.y, 14, true);

  for (let s = 0; s < 24; s++) {
    await page.evaluate(() => {
      const list = document.querySelector('.kb-chat-messages') || document.querySelector('.kb-chat-body');
      if (list) list.scrollBy(0, 5);
    });
    await rec.snap(1);
  }

  const citeLink = await getCenter(page, '.kb-chat-citation-list a, .kb-chat-msg--assistant .kb-chat-cite-pill');
  if (citeLink) {
    await rec.moveTo(citeLink.x, citeLink.y, 24);
  }
  const remain = Math.max(20, 444 - rec.frames);
  await rec.snap(remain);
  await rec.finish();
  await context.close();
}

/**
 * S4: STEP 3 2D 图谱 20 社区 -> 搜索 VLA 定位 + 避开社区药丸悬停显示简介 + 点击开侧栏 -> 全图清空筛选切 3D 地形旋转放大（~23.8s = 476 frames @ 20fps -> 30fps）
 */
async function recordS4Graph(browser, baseUrl) {
  console.log('Recording flow_s4_graph.mp4 ...');
  const { context, page } = await openContext(browser, VP, 1);
  await page.goto(baseUrl + 'graph.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => window.__RN_GRAPH2D_DEBUG__?.visibility && window.__RN_GRAPH2D_DEBUG__.visibility().total > 1000,
    { timeout: 45000 }
  );
  await page.waitForTimeout(1200);
  await installCursorOverlay(page);

  const rec = createFrameRecorder(page, path.join(OUT_DIR, 'flow_s4_graph.mp4'), 20, 30);

  // A. 2D 20 社区全貌（~5.2s = 104 frames）
  await rec.setCursor(180, 620);
  await rec.snap(48);
  await page.mouse.move(570, 380);
  await page.mouse.wheel(0, -140);
  await rec.snap(24, 15);
  await page.mouse.wheel(0, 140);
  await rec.snap(24, 15);

  // B. 左上搜索「VLA（Vision-Language-Action）」触发 flyToVisible（~3.3s = 66 frames）
  const searchPos = (await getCenter(page, '#graph-search')) || { x: 110, y: 24 };
  await rec.moveTo(searchPos.x, searchPos.y, 18);
  await rec.clickAt(searchPos.x, searchPos.y, 6, true);
  await page.focus('#graph-search');
  await page.keyboard.type('VLA（Vision-Language-Action）', { delay: 10 });
  for (let i = 0; i < 36; i++) {
    await rec.snap(1, 20);
  }

  // C1. 寻找露出于 `.community-label`（视觉-语言-动作药丸）外围的 VLA 圆节点边缘点位！避免点击到社区过滤药丸
  const hitInfo = await page.evaluate(() => {
    const gs = Array.from(document.querySelectorAll('#graph-canvas .node-g'));
    const target = gs.find((g) => g.__data__ && g.__data__.id === 'wiki/methods/vla.md');
    if (!target) return null;
    const circle = target.querySelector('.node-circle') || target;
    const r = circle.getBoundingClientRect();
    const cx = r.left + r.width / 2;
    const cy = r.top + r.height / 2;
    const rad = Math.max(8, r.width * 0.5);
    const probes = [
      [0, rad * 0.55],
      [0, -rad * 0.55],
      [rad * 0.55, rad * 0.4],
      [-rad * 0.55, rad * 0.4],
      [rad * 0.65, 0],
      [-rad * 0.65, 0],
      [0, 0],
    ];
    for (const [dx, dy] of probes) {
      const px = cx + dx;
      const py = cy + dy;
      const hit = document.elementFromPoint(px, py);
      if (hit && hit.closest('.node-g') === target && !hit.closest('.community-label')) {
        return { x: px, y: py, hitTag: hit.tagName, hitClass: hit.getAttribute('class') || '', rad };
      }
    }
    return { x: cx, y: cy + Math.min(28, rad * 0.65), hitTag: 'fallback', hitClass: '', rad };
  });
  console.log('  VLA node hover/click probe:', hitInfo);
  const nodePos = hitInfo || { x: 570, y: 405 };

  // 移动到未遮挡圆弧处触发真实悬停 tooltip（最多等 500ms 确认弹窗出现）
  await rec.moveTo(nodePos.x, nodePos.y, 18);
  await page.waitForTimeout(260);
  const ttState = await page.evaluate(() => {
    const tt = document.getElementById('graph-tooltip');
    return tt ? { hidden: tt.classList.contains('hidden'), text: (tt.textContent || '').slice(0, 60) } : null;
  });
  console.log('  Tooltip state after hover:', ttState);
  await rec.snap(40); // ~2.0s 展示节点简介浮窗

  // C2. 点击该圆弧节点打开详情侧栏，同时清空搜索框恢复周围连边节点（确保没有误触发筛选！）
  await rec.clickAt(nodePos.x, nodePos.y, 8, true);
  await page.evaluate(() => {
    const inp = document.getElementById('graph-search');
    if (inp) {
      inp.value = '';
      inp.dispatchEvent(new Event('input', { bubbles: true }));
    }
    // 兜底：如有任何筛选徽标意外激活则点击 #filter-clear 重置，确保随后切换 3D 地形看到全量 8,738 节点
    const fc = document.getElementById('filter-count');
    if (fc && !fc.hidden) {
      const clearBtn = document.getElementById('filter-clear');
      if (clearBtn) clearBtn.click();
    }
    const sb = document.getElementById('graph-sidebar');
    if (sb && !sb.classList.contains('open') && window.__RN_GRAPH2D_DEBUG__?.openSidebarById) {
      window.__RN_GRAPH2D_DEBUG__.openSidebarById('wiki/methods/vla.md');
    }
  });
  await page.waitForTimeout(380);
  await rec.snap(24);

  // 移入详情侧栏浏览相连论文
  await rec.moveTo(975, 420, 16);
  for (let s = 0; s < 16; s++) {
    await page.evaluate(() => {
      const body = document.querySelector('#graph-sidebar .sb-body');
      if (body) body.scrollBy(0, 6);
    });
    await rec.snap(1);
  }
  await rec.snap(14);

  // D. 关闭侧栏，核实无激活筛选后点击顶部「3D 地形」
  const closePos = await getCenter(page, '#sb-close');
  if (closePos) {
    await rec.moveTo(closePos.x, closePos.y, 12);
    await rec.clickAt(closePos.x, closePos.y, 6, true);
  } else {
    await page.evaluate(() => document.getElementById('graph-sidebar')?.classList.remove('open'));
  }

  // 保证 3D 地形渲染完整 8,700+ 山峰（清空所有意外筛选）
  const preCount = await page.evaluate(() => {
    const fc = document.getElementById('filter-count');
    if (fc && !fc.hidden) {
      const clearBtn = document.getElementById('filter-clear');
      if (clearBtn) clearBtn.click();
    }
    return document.getElementById('graph-node-count')?.textContent || '';
  });
  console.log('  Count before switching to 3D 地形:', preCount);

  const perspBtn = (await getCenter(page, '#toolbar-view-perspective')) || { x: 380, y: 24 };
  await rec.moveTo(perspBtn.x, perspBtn.y, 18);
  await rec.clickAt(perspBtn.x, perspBtn.y, 8, true);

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
  await page.addStyleTag({
    content: '#graph-tooltip, .graph-hover-tooltip { display: none !important; opacity: 0 !important; }',
  });
  await page.waitForTimeout(1800);
  await rec.snap(16);

  // E. 在左上空白天空区拖动旋转 + 滚轮放大完整全库 3D 地形山峰（至 476 frames）
  const skyX = 110;
  const skyY = 135;
  await rec.moveTo(skyX, skyY, 14);
  let curX = skyX;
  let curY = skyY;
  await page.mouse.down();

  const targetFrames = 476;
  let stepIdx = 0;
  while (rec.frames < targetFrames) {
    curX += 2.4;
    curY = Math.max(120, Math.min(165, curY + Math.sin(stepIdx * 0.07) * 0.5));
    if (curX > 420) {
      await page.mouse.up();
      curX = skyX;
      curY = skyY;
      await page.mouse.move(curX, curY);
      await page.mouse.down();
    } else {
      await page.mouse.move(curX, curY);
    }
    await page.evaluate(
      ([cx, cy]) => {
        if (window.__rnCursor) window.__rnCursor.move(cx, cy);
      },
      [curX, curY]
    );
    if (stepIdx > 28 && stepIdx < 102 && stepIdx % 4 === 0) {
      await page.mouse.wheel(0, -45);
    }
    await rec.snap(1);
    stepIdx += 1;
  }
  await page.mouse.up().catch(() => {});
  await rec.finish();
  await context.close();
}

/**
 * S5 Beat 1: 从首页点击「探索入口」-> 展开「更多路线」全部 30+ 条纵深路线 -> 点进 VLA 纵深路线页（~11.8s = 354 frames @ 30fps）
 */
async function recordS5Roadmap(browser, baseUrl) {
  console.log('Recording flow_s5_roadmap.mp4 ...');
  const { context, page } = await openContext(browser, VP, 1);
  await page.goto(baseUrl + 'index.html', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => {
      const n = document.getElementById('heroNodeCount')?.textContent?.replace(/,/g, '') || '';
      const toggle = document.getElementById('homeRouteToggle');
      return Number(n) >= 8000 && toggle;
    },
    { timeout: 35000 }
  );
  await page.waitForTimeout(1000);
  await installCursorOverlay(page);

  const rec = createFrameRecorder(page, path.join(OUT_DIR, 'flow_s5_roadmap.mp4'), 30, 30);
  await rec.setCursor(320, 340);
  await rec.snap(20);

  // 1. 点击 Hero 主按钮「探索入口 →」滚至路线矩阵区（从零主路线 + 更多路线纵深入口）
  const ctaPos = (await getCenter(page, 'a.hero-cta')) || { x: 112, y: 396 };
  await rec.moveTo(ctaPos.x, ctaPos.y, 18);
  await rec.clickAt(ctaPos.x, ctaPos.y, 8, true);
  for (let i = 0; i < 34; i++) {
    await rec.snap(1, 20);
  }
  await page.evaluate(() => {
    const startSec = document.getElementById('home-start');
    if (startSec) {
      const top = startSec.getBoundingClientRect().top + window.scrollY - 64;
      window.scrollTo({ top: Math.max(0, top), behavior: 'smooth' });
    }
  });
  await rec.snap(24, 15);

  // 2. 光标划过搜索框再点击「展开全部 34 条纵深路线 ↓」铺开所有纵深路线按钮
  const routeSearchPos = await getCenter(page, '#homeRouteSearch');
  if (routeSearchPos) {
    await rec.moveTo(routeSearchPos.x, routeSearchPos.y, 14);
    await rec.snap(10);
  }
  await page.evaluate(() => {
    const btn = document.getElementById('homeRouteToggle');
    if (btn) btn.scrollIntoView({ behavior: 'instant', block: 'center' });
  });
  await rec.snap(6);
  const togglePos = await getCenter(page, '#homeRouteToggle');
  if (togglePos) {
    await rec.moveTo(togglePos.x, togglePos.y, 18);
    await rec.clickAt(togglePos.x, togglePos.y, 12, true);
  }

  // 轻微居中对齐「更多路线」卡片让整片展开的 30+ 条纵深路线按钮同框展示
  await page.evaluate(() => {
    const card = document.getElementById('home-more-routes');
    if (card) {
      const top = card.getBoundingClientRect().top + window.scrollY - 78;
      window.scrollTo({ top: Math.max(0, top), behavior: 'instant' });
    }
  });
  await rec.snap(38); // ~1.3s 清晰浏览铺开的 30+ 纵深路线按钮阵列

  // 3. 选中「视觉-语言-动作模型（VLA）」纵深路线卡片并点击跳转进入详情页
  await page.evaluate(() => {
    const vlaLink = document.querySelector('#homeRouteLinks a[href*="roadmap-depth-vla"]');
    if (vlaLink) vlaLink.scrollIntoView({ behavior: 'instant', block: 'center' });
  });
  await rec.snap(8);
  const vlaPos = await getCenter(page, '#homeRouteLinks a[href*="roadmap-depth-vla"]');
  if (!vlaPos) throw new Error('Cannot find roadmap-depth-vla link in #homeRouteLinks');
  await rec.moveTo(vlaPos.x, vlaPos.y, 18);
  await rec.clickAt(vlaPos.x, vlaPos.y, 4, false);
  await Promise.all([
    page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
    page.mouse.click(vlaPos.x, vlaPos.y),
  ]);

  await page.waitForFunction(
    () => {
      const h1 = document.getElementById('roadmapTitle')?.textContent || '';
      const tree = document.getElementById('roadmapKnowledgeMapTree');
      return h1 && !h1.includes('正在读取') && tree && tree.children.length > 0;
    },
    { timeout: 35000 }
  );
  await page.waitForTimeout(550);
  await installCursorOverlay(page);
  await rec.setCursor(vlaPos.x, Math.min(340, vlaPos.y));
  await rec.snap(28);

  // 4. 在 VLA 纵深路线页面平稳滚览阶段导图
  for (let i = 0; i < 66; i++) {
    await page.evaluate(() => window.scrollBy(0, 4.5));
    await rec.snap(1);
  }
  const remain = Math.max(15, 354 - rec.frames);
  await rec.snap(remain);
  await rec.finish();
  await context.close();
}

/**
 * S5 Beat 2: detail.html 论文页精准定位 Mermaid 架构图 -> 30fps 无重影平滑滚至源码时序图（~4.8s = 144 frames @ 30fps）
 */
async function recordS5Detail(browser, baseUrl) {
  console.log('Recording flow_s5_detail.mp4 ...');
  const { context, page } = await openContext(browser, VP, 1);
  await page.goto(baseUrl + 'detail.html?id=entity-paper-pi0', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => {
      const h1 = document.getElementById('detailTitle')?.textContent || '';
      return h1 && !h1.includes('正在加载') && document.querySelectorAll('.mermaid').length > 0;
    },
    { timeout: 35000 }
  );
  const mCount = await page.evaluate(() => document.querySelectorAll('.mermaid').length);
  for (let i = 0; i < Math.min(mCount, 3); i++) {
    await page.evaluate((idx) => {
      const el = document.querySelectorAll('.mermaid')[idx];
      if (el) el.scrollIntoView({ behavior: 'instant', block: 'center' });
    }, i);
    await page.waitForTimeout(750);
  }
  await page.waitForFunction(
    () => {
      const svgs = Array.from(document.querySelectorAll('.mermaid svg')).filter((s) => s.getBoundingClientRect().height > 80);
      return svgs.length >= 2;
    },
    { timeout: 45000 }
  );

  // 精确测算第 1 张（流程总览架构图）和第 2 张（源码运行时序图）Mermaid SVG 的垂直位置（含章节标题）
  const bounds = await page.evaluate(() => {
    const svgs = Array.from(document.querySelectorAll('.mermaid svg')).filter((s) => s.getBoundingClientRect().height > 80);
    if (svgs.length === 0) return { startY: 0, endY: 400, count: 0 };
    const first = svgs[0];
    const second = svgs[1] || svgs[0];
    const y1 = Math.max(0, first.getBoundingClientRect().top + window.scrollY - 125);
    const y2 = Math.max(y1 + 260, second.getBoundingClientRect().top + window.scrollY - 125);
    return { startY: y1, endY: y2, count: svgs.length };
  });
  console.log('  pi0 Mermaid SVG bounds:', bounds);
  await page.evaluate((y) => window.scrollTo({ top: y, behavior: 'instant' }), bounds.startY);
  await page.waitForTimeout(350);
  await installCursorOverlay(page);

  const rec = createFrameRecorder(page, path.join(OUT_DIR, 'flow_s5_detail.mp4'), 30, 30);
  await rec.setCursor(540, 290);
  await rec.snap(46); // ~1.53s 定格展示第一张 Mermaid 架构流程图
  const scrollDist = Math.max(240, bounds.endY - bounds.startY);
  const scrollFrames = 20; // 0.67s 顺滑快速掠过正文直接对齐第二张源码时序图
  for (let i = 1; i <= scrollFrames; i++) {
    const p = i / scrollFrames;
    const ease = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
    const targetY = bounds.startY + scrollDist * ease;
    await page.evaluate((y) => window.scrollTo({ top: y, behavior: 'instant' }), targetY);
    await rec.snap(1);
  }
  const remain = Math.max(30, 144 - rec.frames);
  await rec.snap(remain); // 2.2s -> 4.8s 全程展示第二张 Mermaid 源码运行时序图
  await rec.finish();
  await context.close();
}

/**
 * S5 Beat 3: company.html 公司与实验室路线切换点击演示（30fps 无重影，~5.5s = 165 frames @ 30fps）
 */
async function recordS5Company(browser, baseUrl) {
  console.log('Recording flow_s5_company.mp4 ...');
  const { context, page } = await openContext(browser, VP, 1);
  await page.goto(baseUrl + 'company.html?id=unitree', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => {
      const el = document.getElementById('companyRoadmapPage');
      return el && !el.classList.contains('data-loading') && el.querySelectorAll('.co-tab').length > 2;
    },
    { timeout: 35000 }
  );
  await page.waitForTimeout(600);
  await installCursorOverlay(page);

  const rec = createFrameRecorder(page, path.join(OUT_DIR, 'flow_s5_company.mp4'), 30, 30);
  await rec.setCursor(380, 360);
  await rec.snap(36);

  const nextTabPos = await page.evaluate(() => {
    const tabs = Array.from(document.querySelectorAll('.co-tab'));
    const target = tabs.find((t) => (t.getAttribute('href') || '').includes('id=nvidia')) || tabs[1] || tabs[0];
    if (!target) return null;
    const r = target.getBoundingClientRect();
    return { x: r.left + r.width / 2, y: r.top + r.height / 2, href: target.getAttribute('href') };
  });
  if (nextTabPos) {
    await rec.moveTo(nextTabPos.x, nextTabPos.y, 20);
    await rec.clickAt(nextTabPos.x, nextTabPos.y, 4, false);
    await Promise.all([
      page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
      page.mouse.click(nextTabPos.x, nextTabPos.y),
    ]);
    await page.waitForFunction(
      () => {
        const el = document.getElementById('companyRoadmapPage');
        return el && !el.classList.contains('data-loading') && el.querySelectorAll('.co-node, .co-timeline').length > 0;
      },
      { timeout: 35000 }
    );
    await page.waitForTimeout(500);
    await installCursorOverlay(page);
    await rec.setCursor(nextTabPos.x, nextTabPos.y);
  }

  await rec.snap(28);
  for (let i = 0; i < 54; i++) {
    await page.evaluate(() => window.scrollBy(0, 4));
    await rec.snap(1);
  }
  const remain = Math.max(15, 165 - rec.frames);
  await rec.snap(remain);
  await rec.finish();
  await context.close();
}

async function main() {
  const onlyArg = process.argv.find((a) => a.startsWith('--only='));
  const wanted = onlyArg ? new Set(onlyArg.slice(7).split(',').map((s) => s.trim())) : null;
  const run = (key) => !wanted || wanted.has(key);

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
    if (run('s1')) await recordS1Home(browser, url);
    if (run('s2')) await recordS2Search(browser, url);
    if (run('s3')) await recordS3Qa(browser, url);
    if (run('s4')) await recordS4Graph(browser, url);
    if (run('s5')) {
      await recordS5Roadmap(browser, url);
      await recordS5Detail(browser, url);
      await recordS5Company(browser, url);
    } else if (run('s5_detail')) {
      await recordS5Detail(browser, url);
    } else if (run('s5_roadmap')) {
      await recordS5Roadmap(browser, url);
    } else if (run('s5_polish')) {
      await recordS5Roadmap(browser, url);
      await recordS5Detail(browser, url);
    }
    console.log('All requested workflow recordings finished cleanly in', OUT_DIR);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
