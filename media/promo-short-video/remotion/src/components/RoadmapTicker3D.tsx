import React from 'react';
import { useCurrentFrame, useVideoConfig } from 'remotion';
import { COLORS, FONTS } from '../styles';

interface RoadmapCardItem {
  year: string;
  name: string;
  tag: string;
}

// 34 条真实纵深路线（对齐 README.md & roadmap/README.md 历史起点与名称）
const COL_1: RoadmapCardItem[] = [
  { year: '1936', name: 'PCB 设计', tag: 'HW' },
  { year: '1954', name: '遥操作 Teleop', tag: 'DATA' },
  { year: '1969', name: '火箭回收控制', tag: 'CTRL' },
  { year: '1971', name: '力矩电机 FOC', tag: 'MOTOR' },
  { year: '1972', name: '传统控制 MPC/WBC', tag: 'CTRL' },
  { year: '1973', name: '人形整机硬件', tag: 'HW' },
  { year: '1973', name: '建模与数字孪生', tag: 'SIM' },
  { year: '1983', name: '安全控制 CLF/CBF', tag: 'SAFE' },
  { year: '1983', name: '递归自我改进 RSI', tag: 'LOOP' },
  { year: '1985', name: '接触丰富操作', tag: 'MANIP' },
  { year: '1986', name: '导航与 SLAM', tag: 'NAV' },
  { year: '1986', name: '策略模型架构', tag: 'ARCH' },
];

const COL_2: RoadmapCardItem[] = [
  { year: '1987', name: '多机器人协作', tag: 'MULTI' },
  { year: '1988', name: '模仿学习 IL', tag: 'IL' },
  { year: '1989', name: 'RL 运动控制', tag: 'RL' },
  { year: '1994', name: '移动操作 Loco-Manip', tag: 'MANIP' },
  { year: '1997', name: '人形足球 RoboCup', tag: 'TASK' },
  { year: '1998', name: '动作重定向', tag: 'MOTION' },
  { year: '2004', name: 'AI 竞速赛车', tag: 'RACE' },
  { year: '2016', name: '人形群控展演', tag: 'SWARM' },
  { year: '2016', name: 'AI 竞速无人机', tag: 'DRONE' },
  { year: '2017', name: '跨本体迁移', tag: 'X-BODY' },
  { year: '2017', name: 'Sim2Real 迁移', tag: 'SIM2R' },
];

const COL_3: RoadmapCardItem[] = [
  { year: '2017', name: '人形拳击对抗', tag: 'BOX' },
  { year: '2017', name: '具身上下文 ICL', tag: 'ICL' },
  { year: '2018', name: '行为基础模型 BFM', tag: 'BFM' },
  { year: '2019', name: '具身模型测评', tag: 'EVAL' },
  { year: '2020s', name: '感知越障跑酷', tag: 'LOCO' },
  { year: '2022', name: '动作生成模型', tag: 'GEN' },
  { year: '2023', name: '扩散与流匹配', tag: 'DIFF' },
  { year: '2023', name: 'VLA 视觉语言动作', tag: 'VLA' },
  { year: '2023', name: 'Real2Sim 重建', tag: 'R2S' },
  { year: '2023', name: '具身数据管线', tag: 'DATA' },
  { year: '2026', name: '世界动作模型 WAM', tag: 'WAM' },
];

const TickerColumn: React.FC<{
  items: RoadmapCardItem[];
  durationInSeconds: number;
  direction: -1 | 1;
  accent: string;
}> = ({ items, durationInSeconds, direction, accent }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const loopFrames = Math.max(1, durationInSeconds * fps);
  const progress = (frame % loopFrames) / loopFrames;
  const translateY = direction === -1 ? progress * -50 : -50 + progress * 50;

  return (
    <div style={{ flex: 1, height: '100%', overflow: 'hidden' }}>
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
          transform: `translateY(${translateY}%)`,
        }}
      >
        {[...items, ...items].map((item, idx) => (
          <div
            key={`${item.name}-${idx}`}
            style={{
              background: 'rgba(15, 22, 38, 0.92)',
              border: `1.5px solid ${accent}`,
              borderRadius: 14,
              padding: '10px 14px',
              boxShadow: '0 8px 20px rgba(0, 0, 0, 0.4)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
              <span style={{ fontFamily: FONTS.mono, fontSize: 17, fontWeight: 700, color: accent }}>
                {item.year}
              </span>
              <span
                style={{
                  fontFamily: FONTS.mono,
                  fontSize: 14,
                  color: COLORS.textMuted,
                  background: 'rgba(148, 163, 184, 0.14)',
                  padding: '2px 7px',
                  borderRadius: 6,
                }}
              >
                {item.tag}
              </span>
            </div>
            <div style={{ fontSize: 21, fontWeight: 800, color: COLORS.text, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
              {item.name}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

/**
 * 参考 remotion-3d-ticker：CSS 3D 透视倾角 + 3 列反向视差无限瀑布流 + 上下边缘渐隐遮罩。
 */
export const RoadmapTicker3D: React.FC<{ height?: number }> = ({ height = 270 }) => {
  return (
    <div
      style={{
        position: 'relative',
        width: '100%',
        height,
        borderRadius: 22,
        overflow: 'hidden',
        background: COLORS.bgDeep,
        border: `1.5px solid ${COLORS.borderSubtle}`,
      }}
    >
      {/* Top Fade Mask */}
      <div
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          right: 0,
          height: 54,
          background: `linear-gradient(to bottom, ${COLORS.bgDeep} 15%, transparent 100%)`,
          zIndex: 10,
          pointerEvents: 'none',
        }}
      />

      {/* 3D Perspective Container */}
      <div
        style={{
          width: '92%',
          height: '142%',
          margin: '-12% auto 0',
          padding: '0 8px',
          display: 'flex',
          gap: 12,
          transform: 'perspective(900px) rotateX(22deg) scaleY(1.12)',
          transformOrigin: 'center center',
        }}
      >
        <TickerColumn items={COL_1} durationInSeconds={11.5} direction={-1} accent={COLORS.cyan} />
        <TickerColumn items={COL_2} durationInSeconds={13.5} direction={1} accent={COLORS.gold} />
        <TickerColumn items={COL_3} durationInSeconds={12.0} direction={-1} accent={COLORS.emerald} />
      </div>

      {/* Bottom Fade Mask */}
      <div
        style={{
          position: 'absolute',
          bottom: 0,
          left: 0,
          right: 0,
          height: 54,
          background: `linear-gradient(to top, ${COLORS.bgDeep} 15%, transparent 100%)`,
          zIndex: 10,
          pointerEvents: 'none',
        }}
      />
    </div>
  );
};
