import fs from 'node:fs';
import path from 'node:path';
import { bundle } from '@remotion/bundler';
import { openBrowser, renderStill, selectComposition } from '@remotion/renderer';

const OUT_DIR = path.resolve('../out/qa_stills_v2');
fs.mkdirSync(OUT_DIR, { recursive: true });

// 覆盖第1幕colorize扫色(25)、落稳(110)、第2幕Logo+KPI(450)、第3幕去噪3D旋转+侧栏(1020)、
// 第4幕3D瀑布流(1450)、第5幕3段FisheyeFocus特写(1790/1935/2065)、第6幕CTA(2340)
const FRAMES = [110, 1450, 1865, 2340];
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
    console.log('Rendered QA still v2:', outPath);
  }
} finally {
  await browser.close({ silent: true });
}
