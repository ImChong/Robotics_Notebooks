import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Easing, continueRender, delayRender, interpolate, staticFile, useCurrentFrame } from 'remotion';

const VERT = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

// 移植自 vibe-motion/fisheye-motion 的 WebGL1 着色器：桶形鱼眼畸变 + 细摩尔纹干涉 + 暗角 + 弯曲高光标注条
const FRAG = `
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
    if (inside &&
        suv.x >= rc.x && suv.x <= rc.x + rc.z * uRectMasks[i] &&
        suv.y >= rc.y && suv.y <= rc.y + rc.w) {
      vec3 mark = uRectColors[i].rgb;
      float mode = uRectBlends[i];
      vec3 blended;
      if (mode < 0.5)      blended = mark;
      else if (mode < 1.5) blended = col * mark;
      else if (mode < 2.5) blended = 1.0 - (1.0 - col) * (1.0 - mark);
      else                 blended = max(col, mark);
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
  float fall = smoothstep(uVignetteRadius - uVignetteSoft,
                          uVignetteRadius + uVignetteSoft, d);
  col *= 1.0 - uVignette * fall;

  gl_FragColor = vec4(col, 1.0);
}
`;

export interface HighlightRect {
  x: number;
  y: number;
  w: number;
  h: number;
  color?: string;
  opacity?: number;
  blend?: 'normal' | 'multiply' | 'screen' | 'lighten';
}

export interface FisheyeFocusProps {
  imageSrc: string;
  localFrame: number;
  durationFrames: number;
  focusFrom: { x: number; y: number };
  focusTo: { x: number; y: number };
  zoomFrom?: number;
  zoomTo?: number;
  strength?: number;
  rect?: HighlightRect;
  width?: number;
  height?: number;
}

function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.replace('#', ''), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function compileShader(gl: WebGLRenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error('WebGL createShader failed');
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error('Shader compile error: ' + gl.getShaderInfoLog(sh));
  }
  return sh;
}

export const FisheyeFocus: React.FC<FisheyeFocusProps> = ({
  imageSrc,
  localFrame,
  durationFrames,
  focusFrom,
  focusTo,
  zoomFrom = 1.05,
  zoomTo = 1.65,
  strength = 1.1,
  rect,
  width = 912,
  height = 589,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const glStateRef = useRef<{
    gl: WebGLRenderingContext;
    u: Record<string, WebGLUniformLocation | null>;
    img: HTMLImageElement;
  } | null>(null);
  const [imgReady, setImgReady] = useState<HTMLImageElement | null>(null);
  const [fallbackMode, setFallbackMode] = useState(false);

  // 确保 Remotion 等待纹理图片加载完再截图/编码
  const _frame = useCurrentFrame();
  void _frame;

  useEffect(() => {
    const handle = delayRender(`FisheyeFocus load ${imageSrc}`);
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (!cancelled) {
        setImgReady(img);
        continueRender(handle);
      }
    };
    img.onerror = () => {
      if (!cancelled) {
        setFallbackMode(true);
        continueRender(handle);
      }
    };
    img.src = staticFile(imageSrc);
    return () => {
      cancelled = true;
    };
  }, [imageSrc]);

  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imgReady || fallbackMode) return;

    try {
      const gl = canvas.getContext('webgl', {
        premultipliedAlpha: false,
        preserveDrawingBuffer: true,
      });
      if (!gl) {
        setFallbackMode(true);
        return;
      }

      const prog = gl.createProgram();
      if (!prog) throw new Error('createProgram failed');
      gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, VERT));
      gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, FRAG));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error('Program link error: ' + gl.getProgramInfoLog(prog));
      }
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
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, imgReady);

      const u: Record<string, WebGLUniformLocation | null> = {};
      for (const name of [
        'uAspect',
        'uFocus',
        'uStrength',
        'uZoom',
        'uMoireIntensity',
        'uMoireScale',
        'uMoireAngle',
        'uVignette',
        'uVignetteRadius',
        'uVignetteSoft',
        'uRectCount',
        'uRects[0]',
        'uRectColors[0]',
        'uRectBlends[0]',
        'uRectMasks[0]',
      ]) {
        u[name.replace('[0]', '')] = gl.getUniformLocation(prog, name);
      }
      glStateRef.current = { gl, u, img: imgReady };
    } catch {
      setFallbackMode(true);
    }
  }, [imgReady, fallbackMode]);

  // 推镜时间轴：前 42% 帧推近聚焦（带急刹缓动），35%..72% 黄色高光条从左到右滑入
  const focusEnd = Math.max(12, Math.round(durationFrames * 0.44));
  const maskStart = Math.round(durationFrames * 0.34);
  const maskEnd = Math.max(maskStart + 10, Math.round(durationFrames * 0.72));

  const focusX = interpolate(localFrame, [0, focusEnd], [focusFrom.x, focusTo.x], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.exp),
  });
  const focusY = interpolate(localFrame, [0, focusEnd], [focusFrom.y, focusTo.y], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.exp),
  });
  const zoom = interpolate(localFrame, [0, focusEnd], [zoomFrom, zoomTo], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.exp),
  });
  const mask = rect
    ? interpolate(localFrame, [maskStart, maskEnd], [0, 1], {
        extrapolateLeft: 'clamp',
        extrapolateRight: 'clamp',
        easing: Easing.out(Easing.cubic),
      })
    : 0;

  useLayoutEffect(() => {
    const st = glStateRef.current;
    if (!st || fallbackMode) return;
    const { gl, u } = st;
    gl.viewport(0, 0, width, height);
    gl.uniform1f(u.uAspect, width / Math.max(1, height));
    gl.uniform2f(u.uFocus, focusX, 1 - focusY);
    gl.uniform1f(u.uStrength, strength);
    gl.uniform1f(u.uZoom, zoom);
    gl.uniform1f(u.uMoireIntensity, 0.16);
    gl.uniform1f(u.uMoireScale, 760);
    gl.uniform1f(u.uMoireAngle, 0.04);
    gl.uniform1f(u.uVignette, 0.65);
    gl.uniform1f(u.uVignetteRadius, 0.76);
    gl.uniform1f(u.uVignetteSoft, 0.45);

    if (rect && mask > 0.001) {
      gl.uniform1i(u.uRectCount, 1);
      const geo = new Float32Array(16);
      const cols = new Float32Array(16);
      const blends = new Float32Array(4);
      const masks = new Float32Array(4);
      geo.set([rect.x, 1 - rect.y - rect.h, rect.w, rect.h], 0);
      const [cr, cg, cb] = hexToRgb(rect.color || '#ffd166');
      cols.set([cr, cg, cb, rect.opacity ?? 0.42], 0);
      const modeMap = { normal: 0, multiply: 1, screen: 2, lighten: 3 };
      blends[0] = modeMap[rect.blend || 'screen'];
      masks[0] = mask;
      gl.uniform4fv(u.uRects, geo);
      gl.uniform4fv(u.uRectColors, cols);
      gl.uniform1fv(u.uRectBlends, blends);
      gl.uniform1fv(u.uRectMasks, masks);
    } else {
      gl.uniform1i(u.uRectCount, 0);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  });

  if (fallbackMode) {
    return (
      <img
        src={staticFile(imageSrc)}
        alt=""
        style={{
          width: '100%',
          height: '100%',
          objectFit: 'cover',
          transformOrigin: `${focusX * 100}% ${focusY * 100}%`,
          transform: `scale(${zoom})`,
        }}
      />
    );
  }

  return <canvas ref={canvasRef} width={width} height={height} style={{ width: '100%', height: '100%', display: 'block' }} />;
};
