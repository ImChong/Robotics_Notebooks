import fs from 'node:fs';
import path from 'node:path';
import { bundle } from '@remotion/bundler';
import { openBrowser, renderStill, selectComposition } from '@remotion/renderer';

const OUT_DIR = path.resolve('../out/qa_stills_sync');
fs.mkdirSync(OUT_DIR, { recursive: true });

// 覆盖逐字同步版关键发声帧：
// 345 (11.5s S1 8,700+) / 1080 (36.0s S3 示例问题) / 1680 (56.0s S4 最长19字句) / 2274 (75.8s S5 纵深路线) / 2433 (81.1s S5 论文时序图)
const FRAMES = [345, 1080, 1680, 2274, 2433];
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
