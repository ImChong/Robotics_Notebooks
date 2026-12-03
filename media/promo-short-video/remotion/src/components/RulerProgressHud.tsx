import React from 'react';
import { COLORS, FONTS } from '../styles';
import { BrandLogoMotion } from './BrandLogoMotion';

export interface RulerSceneItem {
  id: string;
  title: string;
  start: number;
  end: number;
}

interface RulerProgressHudProps {
  scenes: RulerSceneItem[];
  currentTime: number;
  totalDuration: number;
  activeSceneIdx: number;
}

function formatClock(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

/**
 * 参考 ruler-progress-render 的精密工程游标刻度尺 HUD（严格位于顶部安全区 y=214..294）。
 */
export const RulerProgressHud: React.FC<RulerProgressHudProps> = ({
  scenes,
  currentTime,
  totalDuration,
  activeSceneIdx,
}) => {
  const pct = Math.min(100, Math.max(0, (currentTime / Math.max(0.1, totalDuration)) * 100));
  const totalTicks = 48;
  const activeTitle = scenes[activeSceneIdx]?.title || '01';

  return (
    <div
      style={{
        position: 'absolute',
        top: 214,
        left: 52,
        right: 112,
        display: 'flex',
        flexDirection: 'column',
        gap: 10,
        fontFamily: FONTS.sans,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <BrandLogoMotion size={30} animate={false} />
          <span style={{ fontFamily: FONTS.mono, fontSize: 23, fontWeight: 700, color: COLORS.text }}>
            Robotics_Notebooks
          </span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <span
            style={{
              fontSize: 20,
              fontWeight: 700,
              color: COLORS.gold,
              background: 'rgba(255, 209, 102, 0.12)',
              border: '1px solid rgba(255, 209, 102, 0.32)',
              padding: '3px 10px',
              borderRadius: 999,
            }}
          >
            {activeTitle}
          </span>
          <span style={{ fontFamily: FONTS.mono, fontSize: 21, color: COLORS.textMuted }}>
            {formatClock(currentTime)} / {formatClock(totalDuration)}
          </span>
        </div>
      </div>

      {/* Caliper Ruler Track */}
      <div
        style={{
          position: 'relative',
          height: 34,
          borderRadius: 10,
          background: 'rgba(12, 17, 30, 0.86)',
          border: '1px solid rgba(148, 163, 184, 0.22)',
          overflow: 'hidden',
        }}
      >
        {/* Active Progress Fill */}
        <div
          style={{
            position: 'absolute',
            left: 0,
            top: 0,
            bottom: 0,
            width: `${pct}%`,
            background: 'linear-gradient(90deg, rgba(56, 189, 248, 0.18) 0%, rgba(255, 209, 102, 0.26) 100%)',
          }}
        />

        {/* Minor & Major Ruler Ticks */}
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'flex-end',
            padding: '0 8px',
          }}
        >
          {Array.from({ length: totalTicks + 1 }).map((_, idx) => {
            const major = idx % 8 === 0;
            const mid = idx % 4 === 0;
            return (
              <div
                key={idx}
                style={{
                  width: major ? 2 : 1,
                  height: major ? 13 : mid ? 9 : 5,
                  background: major ? 'rgba(226, 232, 240, 0.55)' : 'rgba(148, 163, 184, 0.32)',
                }}
              />
            );
          })}
        </div>

        {/* Scene Milestone Markers */}
        {scenes.map((sc, idx) => {
          const leftPct = (sc.start / Math.max(0.1, totalDuration)) * 100;
          const passed = currentTime >= sc.start;
          return (
            <div
              key={sc.id}
              style={{
                position: 'absolute',
                left: `${leftPct}%`,
                top: 4,
                transform: idx === 0 ? 'translateX(6px)' : 'translateX(-50%)',
                fontFamily: FONTS.mono,
                fontSize: 14,
                fontWeight: 700,
                color: idx === activeSceneIdx ? COLORS.gold : passed ? COLORS.cyan : 'rgba(148, 163, 184, 0.55)',
              }}
            >
              0{idx + 1}
            </div>
          );
        })}

        {/* Moving Gold Vernier Needle */}
        <div
          style={{
            position: 'absolute',
            left: `${pct}%`,
            top: 0,
            bottom: 0,
            width: 3,
            transform: 'translateX(-1.5px)',
            background: COLORS.gold,
            boxShadow: '0 0 12px rgba(255, 209, 102, 0.9)',
          }}
        />
      </div>
    </div>
  );
};
