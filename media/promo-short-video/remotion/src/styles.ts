import React from 'react';

export const COLORS = {
  bgDeep: '#07090f',
  bgCard: 'rgba(15, 20, 34, 0.88)',
  bgGlass: 'rgba(12, 16, 28, 0.84)',
  borderSubtle: 'rgba(148, 163, 184, 0.22)',
  borderGlow: 'rgba(56, 189, 248, 0.45)',
  borderGold: 'rgba(255, 209, 102, 0.52)',
  text: '#f8fafc',
  textMuted: '#94a3b8',
  textSoft: '#cbd5e1',
  gold: '#ffd166',
  cyan: '#38bdf8',
  emerald: '#34d399',
  redSoft: '#f87171',
} as const;

export const FONTS = {
  sans: '"Noto Sans SC", "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", sans-serif',
  mono: '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace',
} as const;

export const SAFE_BOX: React.CSSProperties = {
  position: 'absolute',
  left: 52,
  right: 112,
  fontFamily: FONTS.sans,
};
