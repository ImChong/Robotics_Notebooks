import React from 'react';
import { AbsoluteFill, Img, staticFile } from 'remotion';
import { COLORS, FONTS } from './styles';
import { BrandLogoMotion } from './components/BrandLogoMotion';

const DOMAIN_CHIPS = [
  { label: '运动控制 · MPC/WBC', color: COLORS.cyan },
  { label: 'RL · Sim2Real', color: COLORS.emerald },
  { label: 'VLA · 扩散策略', color: COLORS.gold },
  { label: '世界模型 · WAM', color: '#a78bfa' },
];

export const PromoCover: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(960px 680px at 50% 34%, #17243d 0%, #0b101c 56%, ${COLORS.bgDeep} 100%)`,
        fontFamily: FONTS.sans,
        color: COLORS.text,
        overflow: 'hidden',
      }}
    >
      {/* Subtle blueprint dot grid */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          backgroundImage: 'radial-gradient(rgba(148, 163, 184, 0.14) 1.5px, transparent 1.5px)',
          backgroundSize: '32px 32px',
          opacity: 0.5,
        }}
      />

      {/* Top kicker + official geometric mark inside 3:4 top-crop safe zone */}
      <div
        style={{
          position: 'absolute',
          top: 118,
          left: 60,
          right: 60,
          display: 'flex',
          alignItems: 'center',
          gap: 14,
        }}
      >
        <BrandLogoMotion size={48} animate={false} />
        <span
          style={{
            background: COLORS.gold,
            color: '#090b10',
            fontWeight: 900,
            fontSize: 27,
            padding: '10px 21px',
            borderRadius: 999,
            letterSpacing: 1,
          }}
        >
          MIT 开源 · 持续更新
        </span>
        <span
          style={{
            background: 'rgba(56, 189, 248, 0.14)',
            border: `1.5px solid ${COLORS.borderGlow}`,
            color: COLORS.cyan,
            fontFamily: FONTS.mono,
            fontWeight: 700,
            fontSize: 25,
            padding: '10px 18px',
            borderRadius: 999,
          }}
        >
          900+ Stars
        </span>
      </div>

      {/* Main Cover Title */}
      <div
        style={{
          position: 'absolute',
          top: 210,
          left: 60,
          right: 60,
        }}
      >
        <div
          style={{
            fontSize: 78,
            fontWeight: 900,
            lineHeight: 1.12,
            letterSpacing: -1,
            color: COLORS.text,
            textShadow: '0 8px 30px rgba(0,0,0,0.65)',
          }}
        >
          机器人全栈
        </div>
        <div
          style={{
            fontSize: 88,
            fontWeight: 900,
            lineHeight: 1.14,
            color: COLORS.gold,
            textShadow: '0 8px 32px rgba(255, 209, 102, 0.24)',
          }}
        >
          3D 知识图谱
        </div>
        <div
          style={{
            marginTop: 18,
            fontSize: 32,
            fontWeight: 700,
            color: COLORS.textSoft,
            letterSpacing: 0.5,
          }}
        >
          <span style={{ color: COLORS.cyan, fontFamily: FONTS.mono }}>8,700+</span> 节点 ·{' '}
          <span style={{ color: COLORS.cyan, fontFamily: FONTS.mono }}>79,000+</span> 互链 ·{' '}
          <span style={{ color: COLORS.gold, fontFamily: FONTS.mono }}>30+</span> 条纵深路线
        </div>
      </div>

      {/* Centerpiece 3D Terrain Graph */}
      <div
        style={{
          position: 'absolute',
          top: 495,
          left: 60,
          right: 60,
          height: 675,
          borderRadius: 28,
          overflow: 'hidden',
          border: `2px solid ${COLORS.borderGlow}`,
          boxShadow: '0 24px 68px rgba(0, 0, 0, 0.72), 0 0 42px rgba(56, 189, 248, 0.18)',
          background: '#050810',
        }}
      >
        <Img
          src={staticFile('captures/graph_3d_hero.png')}
          style={{
            width: '100%',
            height: '100%',
            objectFit: 'cover',
            objectPosition: 'center center',
            transform: 'scale(1.12)',
          }}
        />
        <div
          style={{
            position: 'absolute',
            inset: 0,
            background: 'linear-gradient(180deg, rgba(7,9,15,0.12) 0%, transparent 25%, transparent 70%, rgba(7,9,15,0.75) 100%)',
          }}
        />
        <div
          style={{
            position: 'absolute',
            left: 20,
            right: 20,
            bottom: 20,
            display: 'grid',
            gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
            gap: 10,
          }}
        >
          {DOMAIN_CHIPS.map((c) => (
            <span
              key={c.label}
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                textAlign: 'center',
                whiteSpace: 'nowrap',
                background: 'rgba(9, 13, 24, 0.90)',
                border: `1.5px solid ${c.color}`,
                color: '#ffffff',
                fontSize: 20,
                fontWeight: 700,
                padding: '10px 6px',
                borderRadius: 999,
              }}
            >
              {c.label}
            </span>
          ))}
        </div>
      </div>

      {/* Bottom CTA strictly inside y <= 1400 for 3:4 top-crop compatibility */}
      <div
        style={{
          position: 'absolute',
          top: 1212,
          left: 60,
          right: 60,
          padding: '24px 30px',
          borderRadius: 24,
          background: 'linear-gradient(135deg, rgba(255, 209, 102, 0.16), rgba(56, 189, 248, 0.12))',
          border: `2px solid ${COLORS.borderGold}`,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <div>
          <div style={{ fontSize: 36, fontWeight: 900, color: COLORS.gold }}>
            GitHub 搜 Robotics_Notebooks
          </div>
          <div style={{ fontSize: 26, color: COLORS.textSoft, marginTop: 4 }}>
            100% 文献溯源 · AI 问答 · 论文架构与源码时序图
          </div>
        </div>
      </div>

      {/* Lower ambient extension (1440..1920) */}
      <div
        style={{
          position: 'absolute',
          top: 1470,
          left: 60,
          right: 60,
          textAlign: 'center',
          fontSize: 26,
          fontFamily: FONTS.mono,
          color: 'rgba(148, 163, 184, 0.55)',
          letterSpacing: 1,
        }}
      >
        imchong.github.io/Robotics_Notebooks
      </div>
    </AbsoluteFill>
  );
};
