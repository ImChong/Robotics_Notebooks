import fs from 'node:fs';
import path from 'node:path';
import { bundle } from '@remotion/bundler';
import { openBrowser, renderStill, selectComposition } from '@remotion/renderer';

const OUT_DIR = path.resolve('../out/qa_stills_alnilam');
fs.mkdirSync(OUT_DIR, { recursive: true });

// 覆盖 Alnilam 逐字对齐关键帧：
// 360 (12.0s S1 8,700+) / 1170 (39.0s S3 示例问题) / 1806 (60.2s S4 最长句+侧栏) / 2400 (80.0s S5 纵深路线) / 2565 (85.5s S5 论文时序图)
const FRAMES = [360, 1170, 1806, 2400, 2565];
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
    const outPath = path.join(OUT_DIR, `sync_${clamped}.png`);
    await renderStill({
      composition,
      serveUrl,
      frame: clamped,
      output: outPath,
      puppeteerInstance: browser,
      browserExecutable: CHROME,
    });
    console.log('Rendered sync QA still:', outPath);
  }
} finally {
  await browser.close({ silent: true });
}
