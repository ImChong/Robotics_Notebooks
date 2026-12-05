import React from 'react';
import { Easing, interpolate, spring, useCurrentFrame, useVideoConfig } from 'remotion';
import { COLORS } from '../styles';

interface BrandLogoMotionProps {
  size?: number;
  startFrame?: number;
  animate?: boolean;
}

/**
 * 仓库官方几何 Logo（docs/index.html site-brand-mark）逐笔描边 + 三节点脉冲点亮动效，
 * 按 pixel2motion 的语义分件编排：外框折线描边 -> 折痕显现 -> 轨迹连线贯通 -> 节点依次弹性点亮。
 */
export const BrandLogoMotion: React.FC<BrandLogoMotionProps> = ({
  size = 56,
  startFrame = 0,
  animate = true,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const f = Math.max(0, frame - startFrame);

  const borderLen = 96;
  const creaseLen = 20;
  const trajLen = 22;

  const borderDraw = animate
    ? interpolate(f, [0, 18], [0, 1], {
        extrapolateLeft: 'clamp',
        extrapolateRight: 'clamp',
        easing: Easing.out(Easing.cubic),
      })
    : 1;

  const creaseAlpha = animate
    ? interpolate(f, [10, 20], [0, 0.42], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' })
    : 0.36;

  const trajDraw = animate
    ? interpolate(f, [14, 28], [0, 1], {
        extrapolateLeft: 'clamp',
        extrapolateRight: 'clamp',
        easing: Easing.out(Easing.exp),
      })
    : 1;

  const nodePop = (delay: number) =>
    animate
      ? spring({
          frame: Math.max(0, f - delay),
          fps,
          config: { damping: 12, stiffness: 220, mass: 0.7 },
        })
      : 1;

  const p1 = nodePop(14);
  const p2 = nodePop(19);
  const p3 = nodePop(24);

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      style={{
        display: 'block',
        flexShrink: 0,
        filter: 'drop-shadow(0 0 10px rgba(255, 209, 102, 0.25))',
      }}
    >
      {/* 外轮廓折纸地图 */}
      <path
        d="M4.5 9.5L12 6.5L20 9.5L27.5 6.5V22.5L20 25.5L12 22.5L4.5 25.5V9.5Z"
        stroke={COLORS.text}
        strokeWidth="2"
        strokeLinejoin="round"
        strokeDasharray={borderLen}
        strokeDashoffset={borderLen * (1 - borderDraw)}
      />
      {/* 内部折叠折痕 */}
      <path
        d="M12 6.5V22.5M20 9.5V25.5"
        stroke={COLORS.text}
        strokeOpacity={creaseAlpha}
        strokeWidth="1.5"
        strokeDasharray={creaseLen}
        strokeDashoffset={creaseLen * (1 - borderDraw)}
      />
      {/* 金色技术路线轨迹 */}
      <path
        d="M8.5 19.5L16 14.5L23.5 12"
        stroke={COLORS.gold}
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeDasharray={trajLen}
        strokeDashoffset={trajLen * (1 - trajDraw)}
      />
      {/* 三个渐进枢纽节点 */}
      <circle cx="8.5" cy="19.5" r={2.1 * p1} fill={COLORS.cyan} opacity={p1} />
      <circle cx="16" cy="14.5" r={2.3 * p2} fill={COLORS.gold} opacity={p2} />
      <circle cx="23.5" cy="12" r={2.4 * p3} fill={COLORS.gold} opacity={p3} />
    </svg>
  );
};
