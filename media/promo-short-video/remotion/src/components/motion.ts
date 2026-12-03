import { Easing, interpolate, spring } from 'remotion';

export const easeOutExpo = Easing.out(Easing.exp);
export const easeInOutCubic = Easing.inOut(Easing.cubic);

/**
 * 迪士尼“动量衔接”幕间转场：
 * 入场带轻微过冲与阻尼急刹（Overshoot + Settle），离场带前冲惯性（Velocity handoff）。
 */
export function momentumSceneStyle(frame: number, durFrames: number, fps: number) {
  const enterP = spring({
    frame,
    fps,
    config: { damping: 15, stiffness: 155, mass: 0.9 },
  });
  const enterOpacity = interpolate(frame, [0, 7], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  const exitStart = Math.max(0, durFrames - 9);
  const exitP = interpolate(frame, [exitStart, durFrames], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.in(Easing.cubic),
  });

  const enterY = (1 - enterP) * 38;
  const enterScale = 0.95 + 0.05 * enterP;
  const exitY = exitP * -26;
  const exitScale = 1 + exitP * 0.032;
  const opacity = Math.min(enterOpacity, 1 - exitP);

  return {
    opacity,
    transform: `translateY(${(enterY + exitY).toFixed(2)}px) scale(${(enterScale * exitScale).toFixed(4)})`,
  };
}

/**
 * 蓄力 -> 撞击过冲 -> 回稳弹性脉冲（用于 KPI 数字定格等重点节点）。
 */
export function impactPulse(frame: number, hitFrame: number, fps: number): number {
  if (frame < hitFrame - 4) return 1;
  if (frame < hitFrame) {
    return interpolate(frame, [hitFrame - 4, hitFrame], [1, 0.95], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
    });
  }
  const s = spring({
    frame: frame - hitFrame,
    fps,
    config: { damping: 11, stiffness: 210, mass: 0.75 },
  });
  return 1 + (1 - s) * 0.1 * Math.cos((frame - hitFrame) * 0.45);
}

/**
 * 层次化错峰弹出（主框体先落位 -> 延迟 4–8 帧标题/胶囊跟进）。
 */
export function staggeredPop(frame: number, delayFrames: number, fps: number) {
  const f = Math.max(0, frame - delayFrames);
  const p = spring({
    frame: f,
    fps,
    config: { damping: 14, stiffness: 165, mass: 0.85 },
  });
  return {
    progress: p,
    opacity: interpolate(f, [0, 6], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' }),
    translateY: (1 - p) * 24,
    scale: 0.9 + 0.1 * p,
  };
}
