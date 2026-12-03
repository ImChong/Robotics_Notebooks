import fs from 'node:fs';
import path from 'node:path';
import { bundle } from '@remotion/bundler';
import { openBrowser, renderStill, selectComposition } from '@remotion/renderer';

const OUT_DIR = path.resolve('../out/qa_stills_v3');
fs.mkdirSync(OUT_DIR, { recursive: true });

// 覆盖 v3 全流程 6 幕核心帧：
// 35 (S1 colorize) / 220 (S1 首页预览) / 740 (S2 搜 VLA) / 1180 (S3 AI 问答展开摘录) /
// 1590 (S4 2D VLA 侧栏) / 1840 (S4 3D 地形山峰) / 2070 (S5 路线+3D瀑布流) / 2210 (S5 论文Mermaid) / 2640 (S6 CTA)
const FRAMES = [35, 220, 740, 1180, 1590, 1840, 2070, 2255, 2360, 2640];
const CHROME = process.env.CHROME || process.env.CHROME_PATH || '/usr/bin/google-chrome';

const serveUrl = await bundle({ entryPoint: path.resolve('src/index.tsx') });
const browser = await openBrowser('chrome', {
  browserExecutable: CHROME,
});

try {
  const composition = await selectComposition({
    serveUrl,
    id: 'PromoShort',
    puppeteerInstance: browser,
  });

  for (const frame of FRAMES) {
    const clamped = Math.min(composition.durationInFrames - 1, Math.max(0, frame));
    const outPath = path.join(OUT_DIR, `frame_${clamped}.png`);
    await renderStill({
      composition,
      serveUrl,
      frame: clamped,
      output: outPath,
      puppeteerInstance: browser,
      browserExecutable: CHROME,
    });
    console.log('Rendered QA still v3:', outPath);
  }
} finally {
  await browser.close({ silent: true });
}
