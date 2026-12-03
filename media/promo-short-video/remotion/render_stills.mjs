import fs from 'node:fs';
import path from 'node:path';
import { bundle } from '@remotion/bundler';
import { openBrowser, renderStill, selectComposition } from '@remotion/renderer';

const OUT_DIR = path.resolve('../out/qa_stills_v3');
fs.mkdirSync(OUT_DIR, { recursive: true });

// 聚焦检验最新更新的 S5（探索入口展开30+纵深路线 / 点进VLA纵深路线 / 论文Mermaid / 公司对标）及 S6 CTA
const FRAMES = [2110, 2270, 2410, 2520, 2780];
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
    const outPath = path.join(OUT_DIR, `v3_s5_${clamped}.png`);
    await renderStill({
      composition,
      serveUrl,
      frame: clamped,
      output: outPath,
      puppeteerInstance: browser,
      browserExecutable: CHROME,
    });
    console.log('Rendered QA still:', outPath);
  }
} finally {
  await browser.close({ silent: true });
}
