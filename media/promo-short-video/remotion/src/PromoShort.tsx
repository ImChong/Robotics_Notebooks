import React from 'react';
import {
  AbsoluteFill,
  Audio,
  Easing,
  Img,
  OffthreadVideo,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import timelineData from './timeline.json';
import { COLORS, FONTS, SAFE_BOX } from './styles';
import { BrandLogoMotion } from './components/BrandLogoMotion';
import { RoadmapTicker3D } from './components/RoadmapTicker3D';
import { RulerProgressHud } from './components/RulerProgressHud';
import { impactPulse, momentumSceneStyle, staggeredPop } from './components/motion';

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

const MAIN_STEPS = ['L-1 基础', 'MPC/WBC', 'RL / IL', 'Sim2Real', 'VLA', '世界模型'];

const MomentumWrapper: React.FC<{ durFrames: number; children: React.ReactNode }> = ({ durFrames, children }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const st = momentumSceneStyle(frame, durFrames, fps);
  return <AbsoluteFill style={st}>{children}</AbsoluteFill>;
};

const Pill: React.FC<{
  text: string;
  delayFrames: number;
  accent?: string;
  strike?: boolean;
}> = ({ text, delayFrames, accent = COLORS.cyan, strike = false }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const pop = staggeredPop(frame, delayFrames, fps);
  const strikeProgress = strike
    ? interpolate(frame, [delayFrames + 12, delayFrames + 24], [0, 1], {
        extrapolateLeft: 'clamp',
        extrapolateRight: 'clamp',
        easing: Easing.out(Easing.cubic),
      })
    : 0;

  return (
    <div
      style={{
        position: 'relative',
        display: 'inline-flex',
        alignItems: 'center',
        gap: 10,
        padding: '11px 21px',
        borderRadius: 999,
        background: 'rgba(13, 18, 32, 0.92)',
        border: `1.5px solid ${accent}`,
        color: COLORS.text,
        fontSize: 27,
        fontWeight: 700,
        transform: `translateY(${pop.translateY}px) scale(${pop.scale})`,
        opacity: pop.opacity,
        boxShadow: '0 8px 24px rgba(0, 0, 0, 0.42)',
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
      boxShadow: '0 22px 58px rgba(0, 0, 0, 0.68)',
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
          fontSize: 20,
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
  const titlePop = staggeredPop(frame, 4, fps);
  const zoom = interpolate(frame, [0, durFrames], [1.03, 1.13]);

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 315 }}>
        <div
          style={{
            fontSize: 24,
            fontWeight: 700,
            color: COLORS.gold,
            letterSpacing: 1.5,
            marginBottom: 8,
            fontFamily: FONTS.mono,
          }}
        >
          01 / ROBOTICS & PHYSICAL AI
        </div>
        <div
          style={{
            fontSize: 55,
            fontWeight: 900,
            lineHeight: 1.2,
            color: COLORS.text,
            transform: `translateY(${titlePop.translateY}px)`,
            opacity: titlePop.opacity,
          }}
        >
          学机器人
          <span style={{ color: COLORS.gold }}>不知道从哪下手？</span>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 22, marginBottom: 24 }}>
          <Pill text="资料太散" delayFrames={10} accent={COLORS.redSoft} strike />
          <Pill text="论文追不完" delayFrames={22} accent={COLORS.redSoft} strike />
          <Pill text="收藏夹吃灰" delayFrames={34} accent={COLORS.redSoft} strike />
        </div>

        {/* colorize 黑白旋焦 -> 彩色扫入觉醒开场 */}
        <BrowserFrame label="graph.html · 3D 地形知识图谱" height={605} glow={COLORS.borderGold}>
          <OffthreadVideo
            src={staticFile('captures/graph_3d_hook_colorized.mp4')}
            startFrom={0}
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
              background: 'linear-gradient(180deg, rgba(7,9,15,0.08) 0%, transparent 25%, rgba(7,9,15,0.45) 100%)',
            }}
          />
        </BrowserFrame>
      </div>
    </MomentumWrapper>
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
  const pop = staggeredPop(frame, delayFrames, fps);
  const countDur = 36;
  const countProgress = interpolate(frame, [delayFrames, delayFrames + countDur], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.cubic),
  });
  const pulse = impactPulse(frame, delayFrames + countDur, fps);
  const val = Math.round(target * countProgress).toLocaleString('en-US');

  return (
    <div
      style={{
        flex: 1,
        background: COLORS.bgCard,
        border: `1.5px solid ${color}`,
        borderRadius: 20,
        padding: '17px 15px',
        transform: `translateY(${pop.translateY}px) scale(${(pop.scale * pulse).toFixed(4)})`,
        opacity: pop.opacity,
        boxShadow: pulse > 1.01 ? `0 0 24px ${color}44` : 'none',
      }}
    >
      <div style={{ fontFamily: FONTS.mono, fontSize: 43, fontWeight: 900, color, lineHeight: 1.1 }}>
        {val}
        {suffix}
      </div>
      <div style={{ fontSize: 23, fontWeight: 700, color: COLORS.textSoft, marginTop: 6 }}>{label}</div>
    </div>
  );
};

const Scene2Reveal: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = staggeredPop(frame, 4, fps);
  const framePop = staggeredPop(frame, 0, fps);
  const imgScale = interpolate(frame, [0, durFrames], [1.0, 1.07]);
  const imgY = interpolate(frame, [0, durFrames], [0, -18]);

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 312 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 14, marginBottom: 12 }}>
          <BrandLogoMotion size={54} startFrame={2} />
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <span
                style={{
                  background: COLORS.gold,
                  color: '#090b10',
                  fontSize: 20,
                  fontWeight: 900,
                  padding: '4px 12px',
                  borderRadius: 999,
                }}
              >
                MIT 开源项目
              </span>
              <span style={{ fontFamily: FONTS.mono, fontSize: 22, color: COLORS.cyan }}>
                ImChong/Robotics_Notebooks
              </span>
            </div>
            <div
              style={{
                fontSize: 49,
                fontWeight: 900,
                lineHeight: 1.18,
                marginTop: 6,
                opacity: headPop.opacity,
                transform: `translateY(${headPop.translateY * 0.5}px)`,
              }}
            >
              机器人全栈可交互<span style={{ color: COLORS.gold }}>知识网络</span>
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 14, marginTop: 18, marginBottom: 22 }}>
          <KpiCard target={8738} label="知识节点" color={COLORS.cyan} delayFrames={16} />
          <KpiCard target={79178} label="技术互链" color={COLORS.gold} delayFrames={32} />
          <KpiCard target={100} suffix="%" label="原始文献溯源" color={COLORS.emerald} delayFrames={48} />
        </div>

        <div style={{ transform: `translateY(${framePop.translateY * 0.4}px)` }}>
          <BrowserFrame label="imchong.github.io/Robotics_Notebooks" height={572}>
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
      </div>
    </MomentumWrapper>
  );
};

const Scene3Terrain3D: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = staggeredPop(frame, 4, fps);

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 312 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 23, color: COLORS.cyan, marginBottom: 6 }}>
          03 / 2D · 3D TERRAIN · 3D GRAPH
        </div>
        <div
          style={{
            fontSize: 51,
            fontWeight: 900,
            lineHeight: 1.18,
            opacity: headPop.opacity,
            transform: `translateY(${headPop.translateY * 0.6}px)`,
          }}
        >
          3D 地形图谱：<span style={{ color: COLORS.gold }}>山峰越高越核心</span>
        </div>

        <div style={{ marginTop: 18, marginBottom: 20 }}>
          <BrowserFrame label="graph.html · 3D 地形交互与节点关联" height={640} glow={COLORS.borderGlow}>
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

        {/* 按主画面 -> 延迟错峰弹出特性胶囊 */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
          <Pill text="20 大技术社区筛选" delayFrames={80} accent={COLORS.cyan} />
          <Pill text="自由旋转 / 缩放探索" delayFrames={155} accent={COLORS.gold} />
          <Pill text="点开节点看前置知识与论文" delayFrames={275} accent={COLORS.emerald} />
        </div>
      </div>
    </MomentumWrapper>
  );
};

const Scene4Roadmaps: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = staggeredPop(frame, 4, fps);
  const activeStep = Math.min(MAIN_STEPS.length - 1, Math.floor((frame / Math.max(1, durFrames)) * MAIN_STEPS.length));

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 312 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 23, color: COLORS.gold, marginBottom: 6 }}>
          04 / FULL-STACK & 34 DEPTH ROADMAPS
        </div>
        <div
          style={{
            fontSize: 50,
            fontWeight: 900,
            lineHeight: 1.18,
            opacity: headPop.opacity,
            transform: `translateY(${headPop.translateY * 0.5}px)`,
          }}
        >
          <span style={{ color: COLORS.cyan }}>1 条</span>全栈主路线 +{' '}
          <span style={{ color: COLORS.gold }}>34 条</span>纵深路线
        </div>

        {/* 主路线渐进阶梯 */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 16, marginBottom: 16 }}>
          {MAIN_STEPS.map((st, idx) => {
            const hot = idx <= activeStep;
            return (
              <div
                key={st}
                style={{
                  padding: '8px 14px',
                  borderRadius: 12,
                  fontSize: 22,
                  fontWeight: 800,
                  background: hot ? 'rgba(56, 189, 248, 0.22)' : 'rgba(15, 20, 34, 0.85)',
                  border: `1.5px solid ${hot ? COLORS.cyan : COLORS.borderSubtle}`,
                  color: hot ? '#ffffff' : COLORS.textMuted,
                }}
              >
                {st}
              </div>
            );
          })}
        </div>

        <BrowserFrame label="roadmap.html?id=roadmap-motion-control" height={455}>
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

        {/* remotion-3d-ticker：3 列 3D 倾斜反向瀑布流展示 34 条纵深路线与历史年份 */}
        <div style={{ marginTop: 16 }}>
          <RoadmapTicker3D height={272} />
        </div>
      </div>
    </MomentumWrapper>
  );
};

const Scene5Toolbox: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const beat1End = Math.round(durFrames * 0.24);
  const beat2End = Math.round(durFrames * 0.57);
  const beatIndex = frame < beat1End ? 0 : frame < beat2End ? 1 : 2;

  const beats = [
    {
      tag: '① 站内秒搜 + AI 带引用问答（推镜聚焦引用出处）',
      tab: '秒搜 + AI 问答',
      url: 'index.html#wiki-search · 实时检索与一手文献引用',
      video: 'captures/fisheye_beat1.mp4',
      accent: COLORS.cyan,
      from: 0,
      dur: beat1End,
    },
    {
      tag: '② 论文页：Mermaid 架构图 + 源码时序图（推镜特写）',
      tab: '架构 + 时序图',
      url: 'detail.html?id=entity-paper-pi0 · π₀ 流匹配架构全览',
      video: 'captures/fisheye_beat2.mp4',
      accent: COLORS.gold,
      from: beat1End,
      dur: beat2End - beat1End,
    },
    {
      tag: '③ 39 家公司 & 7 大实验室技术路线对比',
      tab: '39 公司 & 7 实验室',
      url: 'company.html · 全球具身公司与实验室时间轴对标',
      video: 'captures/fisheye_beat3.mp4',
      accent: COLORS.emerald,
      from: beat2End,
      dur: durFrames - beat2End,
    },
  ];
  const cur = beats[beatIndex];

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 312 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 23, color: COLORS.emerald, marginBottom: 6 }}>
          05 / RESEARCH & ENGINEERING TOOLKIT
        </div>
        <div style={{ fontSize: 50, fontWeight: 900, lineHeight: 1.18, marginBottom: 16 }}>
          研工提效<span style={{ color: COLORS.gold }}>三大核心功能</span>
        </div>

        {/* 3-Tab Indicator */}
        <div style={{ display: 'flex', gap: 10, marginBottom: 18 }}>
          {beats.map((b, idx) => {
            const active = idx === beatIndex;
            return (
              <div
                key={b.tag}
                style={{
                  flex: 1,
                  padding: '10px 12px',
                  borderRadius: 14,
                  background: active ? 'rgba(255, 255, 255, 0.11)' : 'rgba(15, 20, 34, 0.72)',
                  border: `1.5px solid ${active ? b.accent : COLORS.borderSubtle}`,
                  color: active ? '#ffffff' : COLORS.textMuted,
                  fontSize: 22,
                  fontWeight: 800,
                  textAlign: 'center',
                }}
              >
                {b.tab}
              </div>
            );
          })}
        </div>

        {/* 预渲染 fisheye-motion WebGL 鱼眼推镜 + 摩尔纹 + 弯曲高光扫入片段 */}
        <BrowserFrame label={cur.url} height={635} glow={cur.accent}>
          {beats.map((b) => (
            <Sequence key={b.video} from={b.from} durationInFrames={Math.max(1, b.dur)}>
              <OffthreadVideo
                src={staticFile(b.video)}
                startFrom={0}
                muted
                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
              />
            </Sequence>
          ))}
        </BrowserFrame>

        <div
          style={{
            marginTop: 18,
            padding: '13px 20px',
            borderRadius: 16,
            background: 'rgba(12, 16, 28, 0.92)',
            border: `1.5px solid ${cur.accent}`,
            fontSize: 26,
            fontWeight: 800,
            color: cur.accent,
          }}
        >
          {cur.tag}
        </div>
      </div>
    </MomentumWrapper>
  );
};

const Scene6Cta: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const cardPop = staggeredPop(frame, 0, fps);
  const pulse = 1 + Math.sin(frame * 0.14) * 0.014;

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 320 }}>
        <div
          style={{
            position: 'relative',
            borderRadius: 28,
            overflow: 'hidden',
            border: `2px solid ${COLORS.borderGold}`,
            background: 'rgba(11, 16, 28, 0.94)',
            boxShadow: '0 28px 80px rgba(0, 0, 0, 0.78), 0 0 48px rgba(255, 209, 102, 0.18)',
            padding: '38px 36px',
            transform: `scale(${0.95 + 0.05 * cardPop.progress})`,
            opacity: cardPop.opacity,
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
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginBottom: 20 }}>
              <span
                style={{
                  background: COLORS.emerald,
                  color: '#06120e',
                  fontSize: 23,
                  fontWeight: 900,
                  padding: '7px 17px',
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
                  fontSize: 23,
                  fontWeight: 800,
                  padding: '7px 17px',
                  borderRadius: 999,
                }}
              >
                打开网页即用 · 持续更新
              </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 18 }}>
              <BrandLogoMotion size={72} startFrame={6} />
              <div>
                <div style={{ fontSize: 56, fontWeight: 900, lineHeight: 1.12, color: COLORS.text }}>
                  Robotics_Notebooks
                </div>
                <div style={{ fontSize: 28, color: COLORS.textSoft, marginTop: 6 }}>
                  机器人研究与工程全栈知识图谱
                </div>
              </div>
            </div>

            <div
              style={{
                marginTop: 32,
                padding: '24px 28px',
                borderRadius: 20,
                background: 'linear-gradient(135deg, #ffd166 0%, #fbbf24 100%)',
                color: '#090b10',
                transform: `scale(${pulse})`,
              }}
            >
              <div style={{ fontSize: 23, fontWeight: 800, opacity: 0.8 }}>GitHub 直接搜索</div>
              <div style={{ fontFamily: FONTS.mono, fontSize: 41, fontWeight: 900, marginTop: 4 }}>
                ImChong/Robotics_Notebooks
              </div>
            </div>

            <div
              style={{
                marginTop: 20,
                padding: '15px 22px',
                borderRadius: 16,
                background: 'rgba(15, 23, 42, 0.85)',
                border: `1px solid ${COLORS.borderSubtle}`,
                fontFamily: FONTS.mono,
                fontSize: 25,
                color: COLORS.cyan,
              }}
            >
              imchong.github.io/Robotics_Notebooks
            </div>

            <div
              style={{
                marginTop: 24,
                display: 'flex',
                flexWrap: 'wrap',
                gap: 14,
                fontSize: 25,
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

            <div style={{ marginTop: 20, fontSize: 30, fontWeight: 900, color: COLORS.text }}>
              欢迎先收藏当地图查 · 点个 Star 一起完善
            </div>
          </div>
        </div>
      </div>
    </MomentumWrapper>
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
      <Audio src={staticFile('master_audio.mp3')} />

      {/* Subtle blueprint dot grid */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          backgroundImage: 'radial-gradient(rgba(148, 163, 184, 0.13) 1.5px, transparent 1.5px)',
          backgroundSize: '32px 32px',
          opacity: 0.45,
        }}
      />

      {/* Precision Ruler Caliper HUD (ruler-progress-render inspired) */}
      <RulerProgressHud
        scenes={TL.scenes}
        currentTime={t}
        totalDuration={TL.total_duration}
        activeSceneIdx={activeSceneIdx}
      />

      {/* Main Scenes with 6-frame momentum overlap on non-video transitions */}
      {TL.scenes.map((sc, idx) => {
        const startFrame = Math.max(0, Math.round(sc.start * fps) - (idx > 0 ? 4 : 0));
        const endFrame = Math.min(TL.total_frames, Math.round(sc.end * fps) + (idx < TL.scenes.length - 1 ? 4 : 0));
        const durFrames = Math.max(1, endFrame - startFrame);
        return (
          <Sequence key={sc.id} from={startFrame} durationInFrames={durFrames}>
            {renderScene(sc, durFrames)}
          </Sequence>
        );
      })}

      {/* Safe-Zone Burned-in Subtitles (y = 1292..1430, strictly <= 1440) */}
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
