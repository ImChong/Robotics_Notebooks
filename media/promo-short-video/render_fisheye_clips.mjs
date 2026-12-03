import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'out');
const CAPTURES_DIR = path.join(OUT_DIR, 'captures');
const TIMELINE = JSON.parse(fs.readFileSync(path.join(OUT_DIR, 'timeline.json'), 'utf8'));
const CHROME = process.env.CHROME || process.env.CHROME_PATH || '/usr/bin/google-chrome';

const WIDTH = 912;
const HEIGHT = 590;
const FPS = 30;

const s5 = TIMELINE.scenes.find((s) => s.id === 's5_toolbox');
if (!s5) throw new Error('s5_toolbox not found in timeline.json');
const s5Idx = TIMELINE.scenes.indexOf(s5);
const startFrame = Math.max(0, Math.round(s5.start * FPS) - (s5Idx > 0 ? 4 : 0));
const endFrame = Math.min(TIMELINE.total_frames, Math.round(s5.end * FPS) + (s5Idx < TIMELINE.scenes.length - 1 ? 4 : 0));
const durFrames = Math.max(1, endFrame - startFrame);
const beat1End = Math.round(durFrames * 0.24);
const beat2End = Math.round(durFrames * 0.57);

const BEATS = [
  {
    out: 'fisheye_beat1.mp4',
    img: 'search_and_ai.png',
    durFrames: beat1End,
    padFrames: 10,
    focusFrom: { x: 0.45, y: 0.48 },
    focusTo: { x: 0.74, y: 0.67 },
    zoomFrom: 1.05,
    zoomTo: 1.66,
    strength: 1.08,
    rect: { x: 0.545, y: 0.595, w: 0.405, h: 0.21, color: '#ffd166', opacity: 0.35, blend: 'screen' },
  },
  {
    out: 'fisheye_beat2.mp4',
    img: 'detail_mermaid.png',
    durFrames: beat2End - beat1End,
    padFrames: 10,
    focusFrom: { x: 0.5, y: 0.38 },
    focusTo: { x: 0.5, y: 0.215 },
    zoomFrom: 1.06,
    zoomTo: 1.78,
    strength: 0.98,
    rect: { x: 0.075, y: 0.14, w: 0.85, h: 0.15, color: '#ffd166', opacity: 0.3, blend: 'screen' },
  },
  {
    out: 'fisheye_beat3.mp4',
    img: 'company_roadmap.png',
    durFrames: durFrames - beat2End,
    padFrames: 10,
    focusFrom: { x: 0.48, y: 0.42 },
    focusTo: { x: 0.49, y: 0.72 },
    zoomFrom: 1.04,
    zoomTo: 1.48,
    strength: 0.95,
    rect: { x: 0.075, y: 0.7, w: 0.85, h: 0.16, color: '#34d399', opacity: 0.28, blend: 'screen' },
  },
];

const HTML = `<!DOCTYPE html>
<html>
<head><meta charset="utf-8" /></head>
<body style="margin:0;background:#000;">
<canvas id="c" width="${WIDTH}" height="${HEIGHT}"></canvas>
<script>
const VERT = \`
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}\`;
const FRAG = \`
precision highp float;
varying vec2 vUv;
uniform sampler2D uTex;
uniform float uAspect;
uniform vec2  uFocus;
uniform float uStrength;
uniform float uZoom;
uniform float uMoireIntensity;
uniform float uMoireScale;
uniform float uMoireAngle;
uniform float uVignette;
uniform float uVignetteRadius;
uniform float uVignetteSoft;
#define MAX_RECTS 4
uniform int   uRectCount;
uniform vec4  uRects[MAX_RECTS];
uniform vec4  uRectColors[MAX_RECTS];
uniform float uRectBlends[MAX_RECTS];
uniform float uRectMasks[MAX_RECTS];
void main() {
  vec2 p = vUv - uFocus;
  p.x *= uAspect;
  float r2 = dot(p, p);
  vec2 pd = p * (1.0 + uStrength * r2) / uZoom;
  pd.x /= uAspect;
  vec2 suv = uFocus + pd;
  vec3 col;
  bool inside = suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0;
  if (inside) {
    col = texture2D(uTex, suv).rgb;
  } else {
    vec2 cuv = clamp(suv, 0.0, 1.0);
    float over = length(suv - cuv) * 12.0;
    col = texture2D(uTex, cuv).rgb * max(0.0, 1.0 - over);
  }
  for (int i = 0; i < MAX_RECTS; i++) {
    if (i >= uRectCount) break;
    vec4 rc = uRects[i];
    if (inside && suv.x >= rc.x && suv.x <= rc.x + rc.z * uRectMasks[i] && suv.y >= rc.y && suv.y <= rc.y + rc.w) {
      vec3 mark = uRectColors[i].rgb;
      float mode = uRectBlends[i];
      vec3 blended;
      if (mode < 0.5) blended = mark;
      else if (mode < 1.5) blended = col * mark;
      else if (mode < 2.5) blended = 1.0 - (1.0 - col) * (1.0 - mark);
      else blended = max(col, mark);
      col = mix(col, blended, uRectColors[i].a);
    }
  }
  float s = sin(uMoireAngle), c = cos(uMoireAngle);
  float srcCoord = -s * suv.x * uAspect + c * suv.y;
  float scrCoord = -s * vUv.x * uAspect + c * vUv.y;
  float l1 = sin(srcCoord * uMoireScale);
  float l2 = sin(scrCoord * uMoireScale * 1.045 + 1.3);
  float beat = 0.5 + 0.5 * l1 * l2;
  float fine = 0.5 + 0.5 * l1;
  float moire = mix(fine, beat, 0.65);
  col *= 1.0 - uMoireIntensity * moire;
  vec2 q = (vUv - 0.5) * vec2(uAspect, 1.0);
  float d = length(q);
  float fall = smoothstep(uVignetteRadius - uVignetteSoft, uVignetteRadius + uVignetteSoft, d);
  col *= 1.0 - uVignette * fall;
  gl_FragColor = vec4(col, 1.0);
}\`;

const canvas = document.getElementById('c');
const gl = canvas.getContext('webgl', { premultipliedAlpha: false, preserveDrawingBuffer: true });
function sh(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT));
gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
gl.linkProgram(prog);
gl.useProgram(prog);
const buf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, buf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
const loc = gl.getAttribLocation(prog, 'aPos');
gl.enableVertexAttribArray(loc);
gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
const tex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, tex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);

const U = {};
for (const name of ['uAspect','uFocus','uStrength','uZoom','uMoireIntensity','uMoireScale','uMoireAngle','uVignette','uVignetteRadius','uVignetteSoft','uRectCount','uRects[0]','uRectColors[0]','uRectBlends[0]','uRectMasks[0]']) {
  U[name.replace('[0]','')] = gl.getUniformLocation(prog, name);
}

window.loadTex = (url) => new Promise((res, rej) => {
  const img = new Image();
  img.onload = () => {
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
    res(true);
  };
  img.onerror = rej;
  img.src = url;
});

function hexToRgb(hex) {
  const n = parseInt(hex.replace('#', ''), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

window.renderFrame = (p) => {
  gl.viewport(0, 0, ${WIDTH}, ${HEIGHT});
  gl.uniform1f(U.uAspect, ${WIDTH} / ${HEIGHT});
  gl.uniform2f(U.uFocus, p.fx, 1 - p.fy);
  gl.uniform1f(U.uStrength, p.strength);
  gl.uniform1f(U.uZoom, p.zoom);
  gl.uniform1f(U.uMoireIntensity, 0.16);
  gl.uniform1f(U.uMoireScale, 760);
  gl.uniform1f(U.uMoireAngle, 0.04);
  gl.uniform1f(U.uVignette, 0.65);
  gl.uniform1f(U.uVignetteRadius, 0.76);
  gl.uniform1f(U.uVignetteSoft, 0.45);
  if (p.rect && p.mask > 0.001) {
    gl.uniform1i(U.uRectCount, 1);
    const geo = new Float32Array(16);
    const cols = new Float32Array(16);
    const blends = new Float32Array(4);
    const masks = new Float32Array(4);
    geo.set([p.rect.x, 1 - p.rect.y - p.rect.h, p.rect.w, p.rect.h], 0);
    const [cr, cg, cb] = hexToRgb(p.rect.color);
    cols.set([cr, cg, cb, p.rect.opacity], 0);
    const modeMap = { normal: 0, multiply: 1, screen: 2, lighten: 3 };
    blends[0] = modeMap[p.rect.blend];
    masks[0] = p.mask;
    gl.uniform4fv(U.uRects, geo);
    gl.uniform4fv(U.uRectColors, cols);
    gl.uniform1fv(U.uRectBlends, blends);
    gl.uniform1fv(U.uRectMasks, masks);
  } else {
    gl.uniform1i(U.uRectCount, 0);
  }
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  return canvas.toDataURL('image/jpeg', 0.94);
};
</script>
</body>
</html>`;

function easeOutExpo(t) {
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return 1 - Math.pow(2, -10 * t);
}

function easeOutCubic(t) {
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return 1 - Math.pow(1 - t, 3);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function startServer() {
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      if (req.url === '/render.html') {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(HTML);
        return;
      }
      const p = path.resolve(CAPTURES_DIR, '.' + decodeURIComponent(req.url || '/'));
      if (!p.startsWith(CAPTURES_DIR) || !fs.existsSync(p)) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      res.writeHead(200, { 'Content-Type': 'image/png' });
      fs.createReadStream(p).pipe(res);
    });
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      resolve({ srv, url: `http://127.0.0.1:${port}` });
    });
  });
}

async function main() {
  const { srv, url } = await startServer();
  const browser = await chromium.launch({
    executablePath: CHROME,
    headless: true,
    args: ['--headless=new', '--enable-webgl', '--ignore-gpu-blocklist', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-sandbox'],
  });

  try {
    const page = await browser.newPage({ viewport: { width: WIDTH, height: HEIGHT } });
    await page.goto(`${url}/render.html`);

    for (const b of BEATS) {
      await page.evaluate((imgUrl) => window.loadTex(imgUrl), `${url}/${b.img}`);
      const outMp4 = path.join(CAPTURES_DIR, b.out);
      const ff = spawn(
        'ffmpeg',
        [
          '-y',
          '-loglevel',
          'error',
          '-f',
          'image2pipe',
          '-framerate',
          String(FPS),
          '-c:v',
          'mjpeg',
          '-i',
          '-',
          '-c:v',
          'libx264',
          '-preset',
          'medium',
          '-crf',
          '16',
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
          outMp4,
        ],
        { stdio: ['pipe', 'inherit', 'inherit'] }
      );

      const total = b.durFrames + b.padFrames;
      const focusEnd = Math.max(12, Math.round(b.durFrames * 0.44));
      const maskStart = Math.round(b.durFrames * 0.34);
      const maskEnd = Math.max(maskStart + 10, Math.round(b.durFrames * 0.72));

      for (let f = 0; f < total; f++) {
        const tf = easeOutExpo(Math.min(1, Math.max(0, f / focusEnd)));
        const tm = easeOutCubic(Math.min(1, Math.max(0, (f - maskStart) / Math.max(1, maskEnd - maskStart))));
        const dataUrl = await page.evaluate(
          (params) => window.renderFrame(params),
          {
            fx: lerp(b.focusFrom.x, b.focusTo.x, tf),
            fy: lerp(b.focusFrom.y, b.focusTo.y, tf),
            zoom: lerp(b.zoomFrom, b.zoomTo, tf),
            strength: b.strength,
            rect: b.rect,
            mask: tm,
          }
        );
        const buf = Buffer.from(dataUrl.slice(dataUrl.indexOf(',') + 1), 'base64');
        if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r));
      }
      ff.stdin.end();
      await new Promise((r) => ff.on('close', r));
      console.log(`Rendered ${b.out} (${total} frames)`);
    }
  } finally {
    await browser.close();
    srv.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
