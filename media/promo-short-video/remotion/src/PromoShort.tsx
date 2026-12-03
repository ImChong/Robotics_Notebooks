import React from 'react';
import {
  AbsoluteFill,
  Audio,
  Easing,
  Img,
  OffthreadVideo,
  Sequence,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import timelineData from './timeline.json';
import { COLORS, FONTS, SAFE_BOX } from './styles';

interface SceneInfo {
  id: string;
  title: string;
  start: number;
  end: number;
  speech_start: number;
  speech_end: number;
  duration: number;
  on_screen_badges: string[];
}

interface SubInfo {
  start: number;
  end: number;
  text: string;
}

const TL = timelineData as {
  fps: number;
  width: number;
  height: number;
  total_duration: number;
  total_frames: number;
  scenes: SceneInfo[];
  subtitles: SubInfo[];
};

const DEPTH_ROWS = [
  ['PCB 设计', '力矩电机 FOC', '传统控制 MPC/WBC', '安全控制 CLF/CBF', '接触操作', 'SLAM 导航', '人形整机硬件', '数字孪生'],
  ['RL 运动控制', '动作重定向', 'Sim2Real', '跨本体迁移', '扩散与流匹配', 'VLA 模型', 'Real2Sim', '世界动作模型 WAM'],
];

const MAIN_STEPS = ['L-1 基础', 'MPC/WBC', 'RL / IL', 'Sim2Real', 'VLA', '世界模型'];

const SceneFade: React.FC<{ durFrames: number; children: React.ReactNode }> = ({ durFrames, children }) => {
  const frame = useCurrentFrame();
  const fadeIn = interpolate(frame, [0, 8], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const fadeOut = interpolate(frame, [Math.max(0, durFrames - 8), durFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  return <AbsoluteFill style={{ opacity: Math.min(fadeIn, fadeOut) }}>{children}</AbsoluteFill>;
};

const Pill: React.FC<{
  text: string;
  delayFrames: number;
  accent?: string;
  strike?: boolean;
}> = ({ text, delayFrames, accent = COLORS.cyan, strike = false }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const p = spring({ frame: Math.max(0, frame - delayFrames), fps, config: { damping: 16, stiffness: 150 } });
  const strikeProgress = strike
    ? interpolate(frame, [delayFrames + 14, delayFrames + 26], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' })
    : 0;
  return (
    <div
      style={{
        position: 'relative',
        display: 'inline-flex',
        alignItems: 'center',
        gap: 10,
        padding: '12px 22px',
        borderRadius: 999,
        background: 'rgba(13, 18, 32, 0.92)',
        border: `1.5px solid ${accent}`,
        color: COLORS.text,
        fontSize: 28,
        fontWeight: 700,
        transform: `translateY(${(1 - p) * 20}px) scale(${0.92 + 0.08 * p})`,
        opacity: p,
        boxShadow: '0 8px 24px rgba(0, 0, 0, 0.4)',
      }}
    >
      <span style={{ width: 10, height: 10, borderRadius: '50%', background: accent, flexShrink: 0 }} />
      <span>{text}</span>
      {strike && strikeProgress > 0 && (
        <div
          style={{
            position: 'absolute',
            left: 16,
            right: 16,
            height: 3,
            background: COLORS.redSoft,
            transformOrigin: 'left center',
            transform: `scaleX(${strikeProgress})`,
          }}
        />
      )}
    </div>
  );
};

const BrowserFrame: React.FC<{
  label: string;
  children: React.ReactNode;
  height?: number;
  glow?: string;
}> = ({ label, children, height = 640, glow = COLORS.borderGlow }) => (
  <div
    style={{
      width: '100%',
      height,
      borderRadius: 24,
      overflow: 'hidden',
      background: '#050810',
      border: `2px solid ${glow}`,
      boxShadow: '0 22px 58px rgba(0, 0, 0, 0.65)',
      display: 'flex',
      flexDirection: 'column',
    }}
  >
    <div
      style={{
        height: 46,
        background: '#0e1422',
        borderBottom: '1px solid rgba(148, 163, 184, 0.16)',
        display: 'flex',
        alignItems: 'center',
        padding: '0 18px',
        gap: 10,
        flexShrink: 0,
      }}
    >
      <span style={{ width: 11, height: 11, borderRadius: '50%', background: '#ef4444' }} />
      <span style={{ width: 11, height: 11, borderRadius: '50%', background: '#f59e0b' }} />
      <span style={{ width: 11, height: 11, borderRadius: '50%', background: '#10b981' }} />
      <span
        style={{
          marginLeft: 10,
          fontFamily: FONTS.mono,
          fontSize: 21,
          color: COLORS.textMuted,
          whiteSpace: 'nowrap',
          overflow: 'hidden',
          textOverflow: 'ellipsis',
        }}
      >
        {label}
      </span>
    </div>
    <div style={{ position: 'relative', flex: 1, overflow: 'hidden' }}>{children}</div>
  </div>
);

const Scene1Hook: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const titlePop = spring({ frame, fps, config: { damping: 16, stiffness: 140 } });
  const zoom = interpolate(frame, [0, durFrames], [1.05, 1.15]);
  return (
    <SceneFade durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 320 }}>
        <div
          style={{
            fontSize: 25,
            fontWeight: 700,
            color: COLORS.gold,
            letterSpacing: 1.5,
            marginBottom: 10,
            fontFamily: FONTS.mono,
          }}
        >
          01 / ROBOTICS & PHYSICAL AI
        </div>
        <div
          style={{
            fontSize: 56,
            fontWeight: 900,
            lineHeight: 1.2,
            color: COLORS.text,
            transform: `translateY(${(1 - titlePop) * 24}px)`,
            opacity: titlePop,
          }}
        >
          学机器人
          <span style={{ color: COLORS.gold }}>不知道从哪下手？</span>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, marginTop: 24, marginBottom: 26 }}>
          <Pill text="资料太散" delayFrames={12} accent={COLORS.redSoft} strike />
          <Pill text="论文追不完" delayFrames={28} accent={COLORS.redSoft} strike />
          <Pill text="收藏夹吃灰" delayFrames={44} accent={COLORS.redSoft} strike />
        </div>

        <BrowserFrame label="imchong.github.io/Robotics_Notebooks/graph.html" height={600} glow={COLORS.borderGold}>
          <OffthreadVideo
            src={staticFile('captures/graph_3d_spin.mp4')}
            startFrom={60}
            muted
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              transform: `scale(${zoom})`,
            }}
          />
          <div
            style={{
              position: 'absolute',
              inset: 0,
              background: 'linear-gradient(180deg, rgba(7,9,15,0.1) 0%, transparent 30%, rgba(7,9,15,0.5) 100%)',
            }}
          />
        </BrowserFrame>
      </div>
    </SceneFade>
  );
};

const KpiCard: React.FC<{
  target: number;
  suffix?: string;
  label: string;
  color: string;
  delayFrames: number;
}> = ({ target, suffix = '', label, color, delayFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const pop = spring({ frame: Math.max(0, frame - delayFrames), fps, config: { damping: 18, stiffness: 130 } });
  const countProgress = interpolate(frame, [delayFrames, delayFrames + 42], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.cubic),
  });
  const val = Math.round(target * countProgress).toLocaleString('en-US');

  return (
    <div
      style={{
        flex: 1,
        background: COLORS.bgCard,
        border: `1.5px solid ${color}`,
        borderRadius: 20,
        padding: '18px 16px',
        transform: `translateY(${(1 - pop) * 20}px)`,
        opacity: pop,
      }}
    >
      <div style={{ fontFamily: FONTS.mono, fontSize: 44, fontWeight: 900, color, lineHeight: 1.1 }}>
        {val}
        {suffix}
      </div>
      <div style={{ fontSize: 24, fontWeight: 700, color: COLORS.textSoft, marginTop: 6 }}>{label}</div>
    </div>
  );
};

const Scene2Reveal: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = spring({ frame, fps, config: { damping: 16, stiffness: 140 } });
  const imgScale = interpolate(frame, [0, durFrames], [1.0, 1.07]);
  const imgY = interpolate(frame, [0, durFrames], [0, -18]);

  return (
    <SceneFade durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 315 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 10 }}>
          <span
            style={{
              background: COLORS.gold,
              color: '#090b10',
              fontSize: 22,
              fontWeight: 900,
              padding: '6px 14px',
              borderRadius: 999,
            }}
          >
            MIT 开源项目
          </span>
          <span style={{ fontFamily: FONTS.mono, fontSize: 24, color: COLORS.cyan }}>
            ImChong/Robotics_Notebooks
          </span>
        </div>

        <div
          style={{
            fontSize: 52,
            fontWeight: 900,
            lineHeight: 1.2,
            opacity: headPop,
            transform: `translateY(${(1 - headPop) * 18}px)`,
          }}
        >
          机器人全栈可交互<span style={{ color: COLORS.gold }}>知识网络</span>
        </div>

        <div style={{ display: 'flex', gap: 14, marginTop: 22, marginBottom: 24 }}>
          <KpiCard target={8738} label="知识节点" color={COLORS.cyan} delayFrames={18} />
          <KpiCard target={79178} label="技术互链" color={COLORS.gold} delayFrames={36} />
          <KpiCard target={100} suffix="%" label="原始文献溯源" color={COLORS.emerald} delayFrames={54} />
        </div>

        <BrowserFrame label="imchong.github.io/Robotics_Notebooks" height={575}>
          <Img
            src={staticFile('captures/home_hero.png')}
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              objectPosition: 'center top',
              transform: `scale(${imgScale}) translateY(${imgY}px)`,
            }}
          />
        </BrowserFrame>
      </div>
    </SceneFade>
  );
};

const Scene3Terrain3D: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = spring({ frame, fps, config: { damping: 16, stiffness: 140 } });

  return (
    <SceneFade durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 315 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 24, color: COLORS.cyan, marginBottom: 8 }}>
          03 / 2D · 3D TERRAIN · 3D GRAPH
        </div>
        <div
          style={{
            fontSize: 52,
            fontWeight: 900,
            lineHeight: 1.18,
            opacity: headPop,
          }}
        >
          3D 地形图谱：<span style={{ color: COLORS.gold }}>山峰越高越核心</span>
        </div>

        <div style={{ marginTop: 20, marginBottom: 22 }}>
          <BrowserFrame label="graph.html · 3D 地形知识图谱实录" height={640} glow={COLORS.borderGlow}>
            <OffthreadVideo
              src={staticFile('captures/graph_3d_spin.mp4')}
              startFrom={0}
              muted
              style={{
                width: '100%',
                height: '100%',
                objectFit: 'cover',
              }}
            />
          </BrowserFrame>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
          <Pill text="20 大技术社区筛选" delayFrames={75} accent={COLORS.cyan} />
          <Pill text="自由旋转 / 缩放探索" delayFrames={150} accent={COLORS.gold} />
          <Pill text="点开节点看前置知识与论文" delayFrames={265} accent={COLORS.emerald} />
        </div>
      </div>
    </SceneFade>
  );
};

const Scene4Roadmaps: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = spring({ frame, fps, config: { damping: 16, stiffness: 140 } });
  const shiftRow1 = interpolate(frame, [0, durFrames], [0, -420]);
  const shiftRow2 = interpolate(frame, [0, durFrames], [-380, 0]);
  const activeStep = Math.min(MAIN_STEPS.length - 1, Math.floor((frame / Math.max(1, durFrames)) * MAIN_STEPS.length));

  return (
    <SceneFade durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 315 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 24, color: COLORS.gold, marginBottom: 8 }}>
          04 / FULL-STACK & 34 DEPTH ROADMAPS
        </div>
        <div style={{ fontSize: 50, fontWeight: 900, lineHeight: 1.18, opacity: headPop }}>
          <span style={{ color: COLORS.cyan }}>1 条</span>全栈主路线 +{' '}
          <span style={{ color: COLORS.gold }}>34 条</span>纵深路线
        </div>

        {/* Animated Main Ladder */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: 10,
            marginTop: 18,
            marginBottom: 18,
          }}
        >
          {MAIN_STEPS.map((st, idx) => {
            const hot = idx <= activeStep;
            return (
              <div
                key={st}
                style={{
                  padding: '9px 15px',
                  borderRadius: 12,
                  fontSize: 23,
                  fontWeight: 800,
                  background: hot ? 'rgba(56, 189, 248, 0.2)' : 'rgba(15, 20, 34, 0.85)',
                  border: `1.5px solid ${hot ? COLORS.cyan : COLORS.borderSubtle}`,
                  color: hot ? '#ffffff' : COLORS.textMuted,
                }}
              >
                {st}
              </div>
            );
          })}
        </div>

        <BrowserFrame label="roadmap.html?id=roadmap-motion-control" height={495}>
          <Img
            src={staticFile('captures/roadmap_main.png')}
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              objectPosition: 'center top',
            }}
          />
        </BrowserFrame>

        {/* Scrolling 34 Depth Roadmap Pills */}
        <div
          style={{
            marginTop: 20,
            overflow: 'hidden',
            borderRadius: 18,
            background: 'rgba(12, 16, 28, 0.85)',
            border: `1px solid ${COLORS.borderSubtle}`,
            padding: '16px 0',
            display: 'flex',
            flexDirection: 'column',
            gap: 12,
          }}
        >
          <div style={{ display: 'flex', gap: 12, whiteSpace: 'nowrap', transform: `translateX(${shiftRow1}px)` }}>
            {[...DEPTH_ROWS[0], ...DEPTH_ROWS[0]].map((item, i) => (
              <span
                key={`r1-${i}`}
                style={{
                  padding: '8px 18px',
                  borderRadius: 999,
                  background: 'rgba(56, 189, 248, 0.12)',
                  border: `1px solid ${COLORS.borderGlow}`,
                  fontSize: 24,
                  fontWeight: 700,
                  color: COLORS.text,
                  flexShrink: 0,
                }}
              >
                {item}
              </span>
            ))}
          </div>
          <div style={{ display: 'flex', gap: 12, whiteSpace: 'nowrap', transform: `translateX(${shiftRow2}px)` }}>
            {[...DEPTH_ROWS[1], ...DEPTH_ROWS[1]].map((item, i) => (
              <span
                key={`r2-${i}`}
                style={{
                  padding: '8px 18px',
                  borderRadius: 999,
                  background: 'rgba(255, 209, 102, 0.12)',
                  border: `1px solid ${COLORS.borderGold}`,
                  fontSize: 24,
                  fontWeight: 700,
                  color: COLORS.gold,
                  flexShrink: 0,
                }}
              >
                {item}
              </span>
            ))}
          </div>
        </div>
      </div>
    </SceneFade>
  );
};

const Scene5Toolbox: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const beat1End = Math.round(durFrames * 0.34);
  const beat2End = Math.round(durFrames * 0.68);
  const beatIndex = frame < beat1End ? 0 : frame < beat2End ? 1 : 2;

  const beats = [
    {
      tag: '① 站内秒搜 + AI 带引用问答',
      url: 'index.html#wiki-search · 实时检索与一手文献引用',
      img: 'captures/search_and_ai.png',
      accent: COLORS.cyan,
    },
    {
      tag: '② 论文页：架构流程图 + 源码时序图',
      url: 'detail.html?id=entity-paper-pi0 · Mermaid 架构与时序分析',
      img: 'captures/detail_mermaid.png',
      accent: COLORS.gold,
    },
    {
      tag: '③ 39 家公司 & 7 大实验室技术路线对比',
      url: 'company.html · 全球具身产业与实验室对标看板',
      img: 'captures/company_roadmap.png',
      accent: COLORS.emerald,
    },
  ];
  const cur = beats[beatIndex];
  const beatLocalFrame = beatIndex === 0 ? frame : beatIndex === 1 ? frame - beat1End : frame - beat2End;
  const imgZoom = interpolate(beatLocalFrame, [0, 120], [1.0, 1.06], { extrapolateRight: 'clamp' });

  return (
    <SceneFade durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 315 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 24, color: COLORS.emerald, marginBottom: 8 }}>
          05 / RESEARCH & ENGINEERING TOOLKIT
        </div>
        <div style={{ fontSize: 50, fontWeight: 900, lineHeight: 1.18, marginBottom: 18 }}>
          研工提效<span style={{ color: COLORS.gold }}>三大核心功能</span>
        </div>

        {/* 3-Tab Beat Indicator */}
        <div style={{ display: 'flex', gap: 10, marginBottom: 20 }}>
          {beats.map((b, idx) => {
            const active = idx === beatIndex;
            return (
              <div
                key={b.tag}
                style={{
                  flex: 1,
                  padding: '10px 12px',
                  borderRadius: 14,
                  background: active ? 'rgba(255, 255, 255, 0.1)' : 'rgba(15, 20, 34, 0.72)',
                  border: `1.5px solid ${active ? b.accent : COLORS.borderSubtle}`,
                  color: active ? '#ffffff' : COLORS.textMuted,
                  fontSize: 22,
                  fontWeight: 800,
                  textAlign: 'center',
                }}
              >
                {idx === 0 ? '秒搜 + AI 问答' : idx === 1 ? '架构 + 时序图' : '39 公司 & 7 实验室'}
              </div>
            );
          })}
        </div>

        <BrowserFrame label={cur.url} height={635} glow={cur.accent}>
          <Img
            src={staticFile(cur.img)}
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              objectPosition: 'center top',
              transform: `scale(${imgZoom})`,
            }}
          />
        </BrowserFrame>

        <div
          style={{
            marginTop: 18,
            padding: '14px 22px',
            borderRadius: 16,
            background: 'rgba(12, 16, 28, 0.9)',
            border: `1.5px solid ${cur.accent}`,
            fontSize: 28,
            fontWeight: 800,
            color: cur.accent,
          }}
        >
          {cur.tag}
        </div>
      </div>
    </SceneFade>
  );
};

const Scene6Cta: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const cardPop = spring({ frame, fps, config: { damping: 16, stiffness: 135 } });
  const pulse = 1 + Math.sin(frame * 0.14) * 0.015;

  return (
    <SceneFade durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 325 }}>
        <div
          style={{
            position: 'relative',
            borderRadius: 28,
            overflow: 'hidden',
            border: `2px solid ${COLORS.borderGold}`,
            background: 'rgba(11, 16, 28, 0.94)',
            boxShadow: '0 28px 80px rgba(0, 0, 0, 0.75), 0 0 48px rgba(255, 209, 102, 0.18)',
            padding: '44px 36px',
            transform: `scale(${0.94 + 0.06 * cardPop})`,
            opacity: cardPop,
          }}
        >
          <Img
            src={staticFile('captures/graph_3d_hero.png')}
            style={{
              position: 'absolute',
              inset: 0,
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              opacity: 0.16,
              filter: 'blur(3px)',
            }}
          />
          <div style={{ position: 'relative' }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginBottom: 22 }}>
              <span
                style={{
                  background: COLORS.emerald,
                  color: '#06120e',
                  fontSize: 24,
                  fontWeight: 900,
                  padding: '8px 18px',
                  borderRadius: 999,
                }}
              >
                MIT 完全开源免费
              </span>
              <span
                style={{
                  background: 'rgba(56, 189, 248, 0.18)',
                  border: `1px solid ${COLORS.cyan}`,
                  color: COLORS.cyan,
                  fontSize: 24,
                  fontWeight: 800,
                  padding: '8px 18px',
                  borderRadius: 999,
                }}
              >
                打开网页即用 · 持续更新
              </span>
            </div>

            <div style={{ fontSize: 60, fontWeight: 900, lineHeight: 1.15, color: COLORS.text }}>
              Robotics_Notebooks
            </div>
            <div style={{ fontSize: 30, color: COLORS.textSoft, marginTop: 12 }}>
              机器人研究与工程全栈知识图谱
            </div>

            <div
              style={{
                marginTop: 34,
                padding: '24px 28px',
                borderRadius: 20,
                background: 'linear-gradient(135deg, #ffd166 0%, #fbbf24 100%)',
                color: '#090b10',
                transform: `scale(${pulse})`,
              }}
            >
              <div style={{ fontSize: 24, fontWeight: 800, opacity: 0.8 }}>GitHub 直接搜索</div>
              <div style={{ fontFamily: FONTS.mono, fontSize: 42, fontWeight: 900, marginTop: 4 }}>
                ImChong/Robotics_Notebooks
              </div>
            </div>

            <div
              style={{
                marginTop: 22,
                padding: '16px 22px',
                borderRadius: 16,
                background: 'rgba(15, 23, 42, 0.85)',
                border: `1px solid ${COLORS.borderSubtle}`,
                fontFamily: FONTS.mono,
                fontSize: 26,
                color: COLORS.cyan,
              }}
            >
              imchong.github.io/Robotics_Notebooks
            </div>

            <div
              style={{
                marginTop: 28,
                display: 'flex',
                flexWrap: 'wrap',
                gap: 14,
                fontSize: 26,
                fontWeight: 700,
                color: COLORS.gold,
              }}
            >
              <span>★ 928+ GitHub Stars</span>
              <span style={{ color: COLORS.textMuted }}>·</span>
              <span>8,738 节点</span>
              <span style={{ color: COLORS.textMuted }}>·</span>
              <span>34 条纵深路线</span>
            </div>

            <div style={{ marginTop: 24, fontSize: 32, fontWeight: 900, color: COLORS.text }}>
              欢迎先收藏当地图查 · 点个 Star 一起完善
            </div>
          </div>
        </div>
      </div>
    </SceneFade>
  );
};

export const PromoShort: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const t = frame / fps;

  const activeSceneIdx = Math.max(
    0,
    TL.scenes.findIndex((s) => t >= s.start && t < s.end)
  );
  const currentSub = TL.subtitles.find((sub) => t >= sub.start && t <= sub.end);

  const renderScene = (sc: SceneInfo, durFrames: number) => {
    switch (sc.id) {
      case 's1_hook':
        return <Scene1Hook durFrames={durFrames} />;
      case 's2_reveal':
        return <Scene2Reveal durFrames={durFrames} />;
      case 's3_terrain_3d':
        return <Scene3Terrain3D durFrames={durFrames} />;
      case 's4_roadmaps':
        return <Scene4Roadmaps durFrames={durFrames} />;
      case 's5_toolbox':
        return <Scene5Toolbox durFrames={durFrames} />;
      case 's6_cta':
        return <Scene6Cta durFrames={durFrames} />;
      default:
        return null;
    }
  };

  return (
    <AbsoluteFill
      style={{
        background: `radial-gradient(950px 700px at 50% 24%, #152138 0%, #0a0e18 58%, ${COLORS.bgDeep} 100%)`,
        fontFamily: FONTS.sans,
        color: COLORS.text,
        overflow: 'hidden',
      }}
    >
      {/* Audio Track (Sample 06: Yunxi + Tech Ambient BGM) */}
      <Audio src={staticFile('master_audio.mp3')} />

      {/* Subtle architectural grid backdrop */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          backgroundImage: 'radial-gradient(rgba(148, 163, 184, 0.13) 1.5px, transparent 1.5px)',
          backgroundSize: '32px 32px',
          opacity: 0.45,
        }}
      />

      {/* Top Progress HUD (y = 225..290, inside vertical platform safe zone) */}
      <div
        style={{
          position: 'absolute',
          top: 225,
          left: 52,
          right: 112,
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span style={{ width: 10, height: 10, borderRadius: '50%', background: COLORS.gold }} />
            <span style={{ fontFamily: FONTS.mono, fontSize: 24, fontWeight: 700, color: COLORS.textSoft }}>
              Robotics_Notebooks
            </span>
          </div>
          <span style={{ fontFamily: FONTS.mono, fontSize: 22, color: COLORS.textMuted }}>
            {String(activeSceneIdx + 1).padStart(2, '0')} / {String(TL.scenes.length).padStart(2, '0')}
          </span>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          {TL.scenes.map((sc, idx) => {
            const pct =
              t >= sc.end
                ? 1
                : t <= sc.start
                  ? 0
                  : Math.min(1, Math.max(0, (t - sc.start) / Math.max(0.01, sc.end - sc.start)));
            return (
              <div
                key={sc.id}
                style={{
                  flex: 1,
                  height: 5,
                  borderRadius: 999,
                  background: 'rgba(148, 163, 184, 0.22)',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${pct * 100}%`,
                    height: '100%',
                    background: idx === activeSceneIdx ? COLORS.gold : COLORS.cyan,
                  }}
                />
              </div>
            );
          })}
        </div>
      </div>

      {/* Main Scenes */}
      {TL.scenes.map((sc) => {
        const startFrame = Math.round(sc.start * fps);
        const endFrame = Math.round(sc.end * fps);
        const durFrames = Math.max(1, endFrame - startFrame);
        return (
          <Sequence key={sc.id} from={startFrame} durationInFrames={durFrames}>
            {renderScene(sc, durFrames)}
          </Sequence>
        );
      })}

      {/* Safe-Zone Burned-in Subtitles (y = 1295..1430, strictly <= 1440) */}
      {currentSub && (
        <div
          style={{
            position: 'absolute',
            top: 1292,
            left: 48,
            right: 112,
            height: 138,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            pointerEvents: 'none',
          }}
        >
          <div
            style={{
              background: 'rgba(7, 9, 15, 0.88)',
              border: '1.5px solid rgba(255, 209, 102, 0.42)',
              borderRadius: 18,
              padding: '14px 26px',
              boxShadow: '0 10px 30px rgba(0, 0, 0, 0.65)',
              maxWidth: '100%',
              textAlign: 'center',
            }}
          >
            <span
              style={{
                fontSize: 40,
                fontWeight: 900,
                lineHeight: 1.32,
                color: '#ffffff',
                textShadow: '0 2px 10px rgba(0, 0, 0, 0.9)',
                letterSpacing: 0.4,
              }}
            >
              {currentSub.text}
            </span>
          </div>
        </div>
      )}
    </AbsoluteFill>
  );
};
