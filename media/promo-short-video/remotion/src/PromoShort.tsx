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
  markers?: Record<string, number>;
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

const fitPlaybackRate = (clipDurSec: number, slotFrames: number, fps: number): number => {
  const slotSec = Math.max(0.5, slotFrames / Math.max(1, fps));
  const raw = (clipDurSec - 0.12) / slotSec;
  return Number(Math.min(1.25, Math.max(0.82, raw)).toFixed(4));
};

const MomentumWrapper: React.FC<{ durFrames: number; children: React.ReactNode }> = ({ durFrames, children }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const st = momentumSceneStyle(frame, durFrames, fps);
  return <AbsoluteFill style={st}>{children}</AbsoluteFill>;
};

const Pill: React.FC<{
  text: string;
  delayFrames?: number;
  accent?: string;
  active?: boolean;
}> = ({ text, delayFrames = 0, accent = COLORS.cyan, active = true }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const pop = staggeredPop(frame, delayFrames, fps);

  return (
    <div
      style={{
        position: 'relative',
        display: 'inline-flex',
        alignItems: 'center',
        gap: 9,
        padding: '9px 18px',
        borderRadius: 999,
        background: active ? 'rgba(13, 18, 32, 0.94)' : 'rgba(13, 18, 32, 0.56)',
        border: `1.5px solid ${active ? accent : COLORS.borderSubtle}`,
        color: active ? COLORS.text : COLORS.textMuted,
        fontSize: 24,
        fontWeight: 800,
        transform: `translateY(${pop.translateY}px) scale(${pop.scale})`,
        opacity: pop.opacity,
        boxShadow: active ? `0 8px 22px rgba(0, 0, 0, 0.44)` : 'none',
      }}
    >
      <span
        style={{
          width: 9,
          height: 9,
          borderRadius: '50%',
          background: active ? accent : COLORS.textMuted,
          flexShrink: 0,
        }}
      />
      <span>{text}</span>
    </div>
  );
};

const BrowserFrame: React.FC<{
  label: string;
  stepBadge?: string;
  stepColor?: string;
  children: React.ReactNode;
  height?: number;
  glow?: string;
}> = ({ label, stepBadge, stepColor = COLORS.cyan, children, height = 690, glow = COLORS.borderGlow }) => (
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
        justifyContent: 'space-between',
        padding: '0 18px',
        gap: 10,
        flexShrink: 0,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 9, minWidth: 0, flex: 1 }}>
        <span style={{ width: 11, height: 11, borderRadius: '50%', background: '#ef4444', flexShrink: 0 }} />
        <span style={{ width: 11, height: 11, borderRadius: '50%', background: '#f59e0b', flexShrink: 0 }} />
        <span style={{ width: 11, height: 11, borderRadius: '50%', background: '#10b981', flexShrink: 0 }} />
        <span
          style={{
            marginLeft: 8,
            fontFamily: FONTS.mono,
            fontSize: 19,
            color: COLORS.textMuted,
            whiteSpace: 'nowrap',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
          }}
        >
          {label}
        </span>
      </div>
      {stepBadge && (
        <span
          style={{
            fontFamily: FONTS.mono,
            fontSize: 16,
            fontWeight: 800,
            color: '#07090f',
            background: stepColor,
            padding: '3px 11px',
            borderRadius: 999,
            flexShrink: 0,
          }}
        >
          {stepBadge}
        </span>
      )}
    </div>
    <div style={{ position: 'relative', flex: 1, overflow: 'hidden', background: '#070a12' }}>{children}</div>
  </div>
);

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
  const countDur = 34;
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
        borderRadius: 18,
        padding: '12px 14px',
        transform: `translateY(${pop.translateY}px) scale(${(pop.scale * pulse).toFixed(4)})`,
        opacity: pop.opacity,
        boxShadow: pulse > 1.01 ? `0 0 22px ${color}44` : 'none',
      }}
    >
      <div style={{ fontFamily: FONTS.mono, fontSize: 38, fontWeight: 900, color, lineHeight: 1.08 }}>
        {val}
        {suffix}
      </div>
      <div style={{ fontSize: 21, fontWeight: 700, color: COLORS.textSoft, marginTop: 4 }}>{label}</div>
    </div>
  );
};

const Scene1HookHome: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = staggeredPop(frame, 4, fps);
  const handoffStart = 72; // ~2.4s colorize 觉醒转切入真实首页交互
  const homeAlpha = interpolate(frame, [handoffStart, handoffStart + 14], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const showHomeBar = frame >= handoffStart + 6;

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 312 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 14, marginBottom: 10 }}>
          <BrandLogoMotion size={52} startFrame={2} />
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <span
                style={{
                  background: COLORS.gold,
                  color: '#090b10',
                  fontSize: 19,
                  fontWeight: 900,
                  padding: '3px 11px',
                  borderRadius: 999,
                }}
              >
                MIT 开源项目
              </span>
              <span style={{ fontFamily: FONTS.mono, fontSize: 21, color: COLORS.cyan }}>
                ImChong/Robotics_Notebooks
              </span>
            </div>
            <div
              style={{
                fontSize: 47,
                fontWeight: 900,
                lineHeight: 1.18,
                marginTop: 5,
                opacity: headPop.opacity,
                transform: `translateY(${headPop.translateY * 0.5}px)`,
              }}
            >
              学机器人不知道从哪下手？<span style={{ color: COLORS.gold }}>带你看怎么用</span>
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 12, marginTop: 12, marginBottom: 16 }}>
          <KpiCard target={8700} suffix="+" label="知识节点" color={COLORS.cyan} delayFrames={24} />
          <KpiCard target={79000} suffix="+" label="技术互链" color={COLORS.gold} delayFrames={40} />
          <KpiCard target={100} suffix="%" label="一手文献溯源" color={COLORS.emerald} delayFrames={56} />
        </div>

        <BrowserFrame
          label={showHomeBar ? 'index.html · 实时首页与 TOP-50 枢纽预览' : 'graph.html · 3D 地形知识图谱'}
          stepBadge={showHomeBar ? 'OVERVIEW' : '3D GRAPH'}
          stepColor={showHomeBar ? COLORS.cyan : COLORS.gold}
          height={672}
          glow={showHomeBar ? COLORS.borderGlow : COLORS.borderGold}
        >
          {frame < handoffStart + 20 && (
            <OffthreadVideo
              src={staticFile('captures/graph_3d_hook_colorized.mp4')}
              startFrom={0}
              muted
              style={{
                position: 'absolute',
                inset: 0,
                width: '100%',
                height: '100%',
                objectFit: 'cover',
              }}
            />
          )}
          <Sequence from={handoffStart} durationInFrames={Math.max(1, durFrames - handoffStart)}>
            <div style={{ position: 'absolute', inset: 0, opacity: homeAlpha, background: '#070a12' }}>
              <OffthreadVideo
                src={staticFile('captures/flow_s1_home.mp4')}
                startFrom={0}
                playbackRate={fitPlaybackRate(15.5, durFrames - handoffStart, fps)}
                muted
                style={{ width: '100%', height: '100%', objectFit: 'contain' }}
              />
            </div>
          </Sequence>
        </BrowserFrame>
      </div>
    </MomentumWrapper>
  );
};

const Scene2Step1Search: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = staggeredPop(frame, 4, fps);
  const pct = frame / Math.max(1, durFrames);

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 312 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 22, color: COLORS.cyan, marginBottom: 6 }}>
          STEP 1 / 4 · INSTANT SEARCH
        </div>
        <div
          style={{
            fontSize: 49,
            fontWeight: 900,
            lineHeight: 1.18,
            opacity: headPop.opacity,
            transform: `translateY(${headPop.translateY * 0.5}px)`,
            marginBottom: 16,
          }}
        >
          进首页点「<span style={{ color: COLORS.gold }}>知识检索</span>」，输入即匹配
        </div>

        <BrowserFrame
          label="index.html#wiki-search · 键入 VLA 实时过滤"
          stepBadge="STEP 1/4"
          stepColor={COLORS.cyan}
          height={688}
          glow={COLORS.borderGlow}
        >
          <OffthreadVideo
            src={staticFile('captures/flow_s2_search.mp4')}
            startFrom={0}
            playbackRate={fitPlaybackRate(12.2, durFrames, fps)}
            muted
            style={{ width: '100%', height: '100%', objectFit: 'contain' }}
          />
        </BrowserFrame>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 16 }}>
          <Pill text="① 点击「知识检索」" delayFrames={6} accent={COLORS.cyan} active={pct >= 0} />
          <Pill text="② 键入 VLA" delayFrames={75} accent={COLORS.gold} active={pct >= 0.24} />
          <Pill text="③ 毫秒匹配 + 社区筛选" delayFrames={130} accent={COLORS.emerald} active={pct >= 0.42} />
        </div>
      </div>
    </MomentumWrapper>
  );
};

const Scene3Step2Qa: React.FC<{ durFrames: number }> = ({ durFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = staggeredPop(frame, 4, fps);
  const pct = frame / Math.max(1, durFrames);

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 312 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 22, color: COLORS.emerald, marginBottom: 6 }}>
          STEP 2 / 4 · GROUNDED AI Q&amp;A
        </div>
        <div
          style={{
            fontSize: 48,
            fontWeight: 900,
            lineHeight: 1.18,
            opacity: headPop.opacity,
            transform: `translateY(${headPop.translateY * 0.5}px)`,
            marginBottom: 16,
          }}
        >
          打开「<span style={{ color: COLORS.gold }}>知识问答</span>」，点显示摘录直达原文
        </div>

        <BrowserFrame
          label="index.html · 右下角 AI 知识问答与原文摘录"
          stepBadge="STEP 2/4"
          stepColor={COLORS.emerald}
          height={688}
          glow={COLORS.emerald}
        >
          <OffthreadVideo
            src={staticFile('captures/flow_s3_qa.mp4')}
            startFrom={0}
            playbackRate={fitPlaybackRate(14.8, durFrames, fps)}
            muted
            style={{ width: '100%', height: '100%', objectFit: 'contain' }}
          />
        </BrowserFrame>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 16 }}>
          <Pill text="① 点右下角打开问答" delayFrames={6} accent={COLORS.cyan} active={pct >= 0} />
          <Pill text="② 点示例问题" delayFrames={105} accent={COLORS.gold} active={pct >= 0.26} />
          <Pill text="③ 展开摘录直达知识页" delayFrames={240} accent={COLORS.emerald} active={pct >= 0.56} />
        </div>
      </div>
    </MomentumWrapper>
  );
};

const Scene4Step3Graph: React.FC<{ durFrames: number; markers?: Record<string, number> }> = ({
  durFrames,
  markers,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headPop = staggeredPop(frame, 4, fps);
  const pct = frame / Math.max(1, durFrames);
  // 序幕在 Sequence 内提前 4 帧过渡入场，故相对 scene.start 的 marker 秒数加 4 帧对齐真实开口切点
  const switchFrame =
    markers?.['3d_switch'] != null ? Math.round(markers['3d_switch'] * fps) + 4 : Math.round(durFrames * 0.62);
  const is3dPhase = frame >= switchFrame;

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 312 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 22, color: COLORS.gold, marginBottom: 6 }}>
          STEP 3 / 4 · 2D → 3D TERRAIN GRAPH
        </div>
        <div
          style={{
            fontSize: 48,
            fontWeight: 900,
            lineHeight: 1.18,
            opacity: headPop.opacity,
            transform: `translateY(${headPop.translateY * 0.5}px)`,
            marginBottom: 16,
          }}
        >
          {is3dPhase ? (
            <>
              一键切 <span style={{ color: COLORS.gold }}>3D 地形</span>：山峰越高越核心
            </>
          ) : (
            <>
              2D 搜节点开侧栏，一键切 <span style={{ color: COLORS.gold }}>3D 地形</span>
            </>
          )}
        </div>

        <BrowserFrame
          label={
            is3dPhase
              ? 'graph.html · 3D 地形山峰旋转与滚轮放大探索'
              : 'graph.html · 20 社区 2D 图谱搜索 VLA & 详情侧栏'
          }
          stepBadge={is3dPhase ? '3D TERRAIN' : 'STEP 3/4'}
          stepColor={is3dPhase ? COLORS.gold : COLORS.cyan}
          height={688}
          glow={is3dPhase ? COLORS.borderGold : COLORS.borderGlow}
        >
          <OffthreadVideo
            src={staticFile('captures/flow_s4_graph.mp4')}
            startFrom={0}
            playbackRate={fitPlaybackRate(23.8, durFrames, fps)}
            muted
            style={{ width: '100%', height: '100%', objectFit: 'contain' }}
          />
        </BrowserFrame>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 16 }}>
          <Pill text="① 2D 搜 VLA 定位节点" delayFrames={80} accent={COLORS.cyan} active={pct >= 0.12} />
          <Pill text="② 悬停简介 + 侧栏关联" delayFrames={240} accent={COLORS.emerald} active={pct >= 0.35} />
          <Pill text="③ 3D 地形旋转放大" delayFrames={400} accent={COLORS.gold} active={is3dPhase} />
        </div>
      </div>
    </MomentumWrapper>
  );
};

const Scene5Step4DeepDive: React.FC<{ durFrames: number; markers?: Record<string, number> }> = ({
  durFrames,
  markers,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  // 基于 WordBoundary 真实人声开口时间戳对齐 Beat 2（论文页）与 Beat 3（公司路线）切点
  const beat1End =
    markers?.['beat2'] != null ? Math.round(markers['beat2'] * fps) + 4 : Math.round(durFrames * 0.52);
  const beat2End =
    markers?.['beat3'] != null ? Math.round(markers['beat3'] * fps) + 4 : Math.round(durFrames * 0.73);
  const beatIndex = frame < beat1End ? 0 : frame < beat2End ? 1 : 2;

  const beats = [
    {
      tab: '探索入口 → 30+ 纵深',
      tag: '① 首页点「探索入口」→「更多路线」展开 / 搜索 30+ 条纵深路线',
      url: 'index.html#home-start → roadmap.html?id=roadmap-depth-vla · 纵深路线直达',
      video: 'captures/flow_s5_roadmap.mp4',
      clipDur: 11.8,
      accent: COLORS.cyan,
      from: 0,
      dur: beat1End,
    },
    {
      tab: '架构 + 源码时序图',
      tag: '② 论文页配齐 Mermaid 架构流程图与源码运行时序图',
      url: 'detail.html?id=entity-paper-pi0 · 论文架构与源码时序图实录',
      video: 'captures/flow_s5_detail.mp4',
      clipDur: 4.8,
      accent: COLORS.gold,
      from: beat1End,
      dur: beat2End - beat1End,
    },
    {
      tab: '35+ 公司 & 7+ 实验室',
      tag: '③ 35+ 家机器人公司 & 7+ 顶级实验室技术路线对比',
      url: 'company.html · 全球具身公司与实验室时间轴切换',
      video: 'captures/flow_s5_company.mp4',
      clipDur: 5.5,
      accent: COLORS.emerald,
      from: beat2End,
      dur: durFrames - beat2End,
    },
  ];
  const cur = beats[beatIndex];

  return (
    <MomentumWrapper durFrames={durFrames}>
      <div style={{ ...SAFE_BOX, top: 312 }}>
        <div style={{ fontFamily: FONTS.mono, fontSize: 22, color: COLORS.emerald, marginBottom: 6 }}>
          STEP 4 / 4 · ROADMAPS · PAPERS · LANDSCAPE
        </div>
        <div style={{ fontSize: 47, fontWeight: 900, lineHeight: 1.18, marginBottom: 14 }}>
          沿路线深入：<span style={{ color: COLORS.gold }}>纵深路线、论文与产业对标</span>
        </div>

        {/* 3-Tab Indicator */}
        <div style={{ display: 'flex', gap: 10, marginBottom: 14 }}>
          {beats.map((b, idx) => {
            const active = idx === beatIndex;
            return (
              <div
                key={b.tab}
                style={{
                  flex: 1,
                  padding: '9px 10px',
                  borderRadius: 13,
                  background: active ? 'rgba(255, 255, 255, 0.11)' : 'rgba(15, 20, 34, 0.72)',
                  border: `1.5px solid ${active ? b.accent : COLORS.borderSubtle}`,
                  color: active ? '#ffffff' : COLORS.textMuted,
                  fontSize: 21,
                  fontWeight: 800,
                  textAlign: 'center',
                }}
              >
                {b.tab}
              </div>
            );
          })}
        </div>

        <BrowserFrame
          label={cur.url}
          stepBadge="STEP 4/4"
          stepColor={cur.accent}
          height={689}
          glow={cur.accent}
        >
          {beats.map((b) => (
            <Sequence key={b.video} from={b.from} durationInFrames={Math.max(1, b.dur)}>
              <OffthreadVideo
                src={staticFile(b.video)}
                startFrom={0}
                playbackRate={fitPlaybackRate(b.clipDur, b.dur, fps)}
                muted
                style={{ width: '100%', height: '100%', objectFit: 'contain' }}
              />
            </Sequence>
          ))}
        </BrowserFrame>

        <div
          style={{
            marginTop: 14,
            padding: '12px 18px',
            borderRadius: 15,
            background: 'rgba(12, 16, 28, 0.92)',
            border: `1.5px solid ${cur.accent}`,
            fontSize: 23,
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
              <span>★ 900+ GitHub Stars</span>
              <span style={{ color: COLORS.textMuted }}>·</span>
              <span>8,700+ 节点</span>
              <span style={{ color: COLORS.textMuted }}>·</span>
              <span>30+ 条纵深路线</span>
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
  const currentSub = TL.subtitles.find((sub) => t >= sub.start && t < sub.end);

  const renderScene = (sc: SceneInfo, durFrames: number) => {
    switch (sc.id) {
      case 's1_hook_home':
        return <Scene1HookHome durFrames={durFrames} />;
      case 's2_step1_search':
        return <Scene2Step1Search durFrames={durFrames} />;
      case 's3_step2_qa':
        return <Scene3Step2Qa durFrames={durFrames} />;
      case 's4_step3_graph':
        return <Scene4Step3Graph durFrames={durFrames} markers={sc.markers} />;
      case 's5_step4_deepdive':
        return <Scene5Step4DeepDive durFrames={durFrames} markers={sc.markers} />;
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

      {/* Precision Ruler Caliper HUD */}
      <RulerProgressHud
        scenes={TL.scenes}
        currentTime={t}
        totalDuration={TL.total_duration}
        activeSceneIdx={activeSceneIdx}
      />

      {/* Main Scenes */}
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
            left: 60,
            right: 60,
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
              padding: '14px 22px',
              boxShadow: '0 10px 30px rgba(0, 0, 0, 0.65)',
              maxWidth: '100%',
              textAlign: 'center',
            }}
          >
            <span
              style={{
                fontSize: 38,
                fontWeight: 900,
                lineHeight: 1.32,
                color: '#ffffff',
                textShadow: '0 2px 10px rgba(0, 0, 0, 0.9)',
                letterSpacing: 0.3,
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
