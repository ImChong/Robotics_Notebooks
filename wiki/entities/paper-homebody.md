---
type: entity
tags:
  - paper
  - humanoid
  - loco-manipulation
  - vlm
  - spatial-memory
  - real2sim
  - unitree-g1
  - skill-library
  - stanford
  - caltech
status: complete
updated: 2026-12-30
project_id: homebody
arxiv: "2612.36163"
project: https://tml.stanford.edu/homebody/
code: https://github.com/Stanford-TML/homebody
venue: "arXiv:2612.36163v1; project page September 2026"
related:
  - ../tasks/loco-manipulation.md
  - ./paper-gpt-6-astra-embodied-policy.md
  - ./paper-gpt-policy.md
  - ./paper-agentic-real2sim.md
  - ./paper-loco-manip-161-135-amo.md
  - ../methods/being-h07.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/homebody_arxiv_2612_36163.md
  - ../../sources/papers/homebody_tml_stanford_2026.md
  - ../../sources/sites/tml-stanford-homebody.md
  - ../../sources/repos/stanford-tml-homebody.md
summary: "HomeBody：G1 探索、空间记忆、Real2Sim 与技能编排；官方已发布仿真、场景重建和真机部署代码。"
original:
  - ../../sources/papers/homebody_arxiv_2612_36163.md
  - ../../sources/sites/tml-stanford-homebody.md
  - ../../sources/repos/stanford-tml-homebody.md
---

# HomeBody（探索、记忆与自主行动的人形系统）

**HomeBody**（*A Humanoid That Explores, Remembers, and Acts on Its Own*，[项目页](https://tml.stanford.edu/homebody/)，[GitHub](https://github.com/Stanford-TML/homebody)，[arXiv:2612.36163v1](https://arxiv.org/abs/2612.36163)，2026）由 **Caltech** 与 **Stanford The Movement Lab（TML）** 发布：在 **未见过的厨房** 中，让 **Unitree G1** 在远程 **GPT Astra** 指挥下完成 **跨房间整理** 与 **基于记忆的模糊取物**，**无需该环境专属训练数据或额外策略学习**。

## 一句话定义

**用前沿 VLM 直接调用可组合人形技能库，并以探索期持久空间记忆 + 自采 Real2Sim 孪生，替代「VLM→学习式 VLA→WBC」中间链。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | System 2：GPT Astra 远程推理与 tool call |
| VLA | Vision-Language-Action | 传统 System 1 学习式策略；本文主张可省略 |
| Real2Sim | Real to Simulation | 从自采数据构建场景级数字孪生 |
| SLAM | Simultaneous Localization and Mapping | LiDAR 几何 + 与仿真 ICP 对齐 |
| ICP | Iterative Closest Point | G1 定位：SLAM 图与重建仿真配准 |
| AMO | Adaptive Motion Optimization | 预训练 upper-body-aware 低层全身控制 |
| IK | Inverse Kinematics | Pick/Place 样条参考 + 沿路径 IK |

## 为什么重要

- **架构问题具体化：** 当 Astra 类模型变强，是否仍需要 **专用 VLA** 夹在高层推理与 motor skills 之间？HomeBody 给出 **skill-library + tool call** 的替代闭环（与 [GPT-Policy](./paper-gpt-policy.md) 的 ICL 代理路线同族但强调 **长程空间记忆 + Real2Sim**）。
- **长程 loco-manipulation：** 任务超出 ego 视场时，需要 **内部空间模型** 连接可见物体与 **记住的位置**（取药 drawer 初始不可见）。
- **Real2Sim  grounding：** 对比「仅人类录像」，强调 **人形自探索** 的 SLAM、关节、路点 + ego 视频，作为 Astra Real2Sim agent 输入（与 [Agentic Real2Sim](./paper-agentic-real2sim.md) 的 episode 孪生粒度不同）。
- **工程可部署叙事：** 技能栈在 **单卡 RTX 4090 笔记本** 本地跑，Astra 远程——适合「野外」轻量 setup 讨论。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 斯坦福大学 TML；加州理工学院（Caltech） |
| 硬件 | Unitree G1；Intel RealSense D435i；LiDAR；0.5× iPhone 视频 |
| 仿真 | 论文 Real2Sim 结合 Isaac Lab、Blender、MuJoCo；公开仿真执行为 MuJoCo |
| System 2 | GPT Astra（远程 API） |
| System 0 | [AMO](./paper-loco-manip-161-135-amo.md) 低层（50 Hz 策略 tick；臂/手 250 Hz） |
| 开源（截至 2026-12-30） | GitHub 发布 SIM、REAL2SIM 和 REAL；开源定位版本与论文演示使用的内部版本不同 |

## 流程总览

```mermaid
flowchart TB
  subgraph explore["Step 1 · Explore"]
    IP[iPhone + D435i + LiDAR SLAM]
    WP[Astra 选路点 / keyframes]
    MEM[持久空间记忆]
  end
  subgraph r2s["Step 2 · Real2Sim"]
    AG[Astra Real2Sim agent]
    TWIN[场景级数字孪生]
  end
  subgraph task["Step 3 · Task"]
    VLM[GPT Astra 规划]
    SK[技能库 tool calls]
    FB[执行反馈 / retry]
  end
  IP --> WP --> MEM
  MEM --> AG --> TWIN
  TWIN --> VLM
  VLM --> SK --> FB
  FB --> VLM
  SK --> G1[Unitree G1 + AMO]
```

## 核心原理

### 三阶段管线

1. **Explore：** 角色设定 + 自然语言探索指令；采集多模态轨迹（含 **人形视角** 路点与观测），物体离开视场后仍可召回。
2. **Real2Sim。** Astra agent 用自采 SLAM 几何、第一视角视频、关节状态和路点构建孪生。早期项目页称在 Isaac Sim 中建孪生，并提供与 LiDAR 观测的 3D 对照。正式论文第 III-B 节列出 Isaac Lab、Blender 和 MuJoCo，公开 SIM 入口使用 MuJoCo。
3. **Task：** 自然语言日常指令（如整理厨房）；VLM 用空间上下文选 **skill + target**，无 action-level 脚本。

### 技能库（可扩展）

| Skill | 作用 |
|-------|------|
| Navigate | Real2Sim 地图中 2D 目标 + 朝向（米） |
| Pick | ego 图像归一化点 (0–1000) + 手别；分割 + 深度 + IK 样条 |
| Place | 躯干系 3D 释放点 + 释放距离 + 手别 |
| Open drawer | 视觉对准把手 + hook + **后退拉** |
| Pick from drawer | 抽屉内抓取（含 retry demo） |

VLM 输入含任务指令、地图机器人位姿、实时 ego RGB-D 与局部俯视、手状态、场景描述/召回关键帧和近期技能结果；论文 Eq.(1) 输出技能及参数。在共同重建坐标系存关键帧的位置/朝向，按指定位置/朝向检索。

### 定位与纠错

- **定位：** Super Odometry + **ICP** 将 G1 SLAM 与重建仿真对齐；ego 观测存于 **共享坐标系**。
- **跟踪：** SAM 2.1 + SAMURAI 记忆；接近时 **visual servo** 修正，无需每帧新 VLM 决策。
- **Retry：** 抓取无接触 → 换候选或调整 stance；耗尽后 **reason 回传 VLM** replan。

## 评测与结果

2026-09 项目首发以演示为主；2026-12-22 正式论文新增以下量化研究。均为作者报告，未重新运行模型。

| 证据 | 结果 | 条件 |
|---|---|---|
| 地图与场景记忆消融（Fig. 7） | 两者俱备 76%（19/25），去任一或两者≤12%；平均16.7次工具调用 | Opus5.5；20个 BEHAVIOR-1K 场景25项任务，从仿真初始化地图和记忆。每项3物体、75次决策上限，不是探索-重建联合SR |
| 12种 VLM（Table I） | Astra high 72%、89.3%进度、12.6s/有效决策、$3.75/次；xhigh 84%、92%、35s、$3.95；Fable max 80%、353.1s、$29.23 | 25任务，API成本为估算、响应时间不等于整任务时间；Table V–VI复算 high Astra/Fable/Opus 各18/25，交付67/65/65；与上面 Opus 76% 消融区分 |
| Ψ0 同厨房 ID（Table II） | 21/30 vs 18/30 | 单物体 LocoPick |
| Ψ0 同厨房新任务 OOD | 11/30 vs 0/30；交付69/90 vs 1/90 | 10任务×3起始状态，各3次交付；Ψ0基线有 VLM 子任务规划、仿真监控；较低桌台超技能设计范围 |
| 独立 Pick / Place（Table III） | sim 36/39、38/39；G1 real 均18/21=85.7% | 仿真13物体，真机7物体各3次；抓取离桌持5s，放置从手中开始、落稳且中心在盘内，两者独立 |
| 导航20目标 | sim/real 位置中位17.3/12.1 cm，朝向2.85°/3.68° | 真机动捕GT；不是抓取精度 |
| Real2Sim 感知消融（Table IV） | 全部6.5cm；去SLAM 28.0cm；去广角32.2cm；两者都去82.2cm | 留出LiDAR扫描五个区域均匀平均点到表面距离，完整方案优于视频/SLAM单源，不代表全局/操作物体毫米级精度 |

长程真机演示仍没有整体重复成功率；另有会议送咖啡与取3D打印件。

| Demo | 指令要点 | 能力展示 |
|------|----------|----------|
| Tidy kitchen | 咖啡袋收拢到岛台；丢弃指定变质 carton | 多物体、跨房间往返、抓取+放置序列 |
| Retrieve medicine | 模糊「忘带药」+ 顺带扔 carton | **记忆 drawer**、双手分工、导航+操作 |

FAQ 强调：相对 **仅人类录像** Real2Sim，自采 SLAM 约束 **几何尺寸**，便于穿 room 定位与 reach。

## 与其他工作对比

| 维度 | HomeBody | VLM→VLA→WBC 三段链 | [GPT-Policy](./paper-gpt-policy.md) | [Agentic Real2Sim](./paper-agentic-real2sim.md) |
|------|----------|---------------------|-------------------------------------|--------------------------------------------------|
| 中间层 | **无学习式 VLA** | System 1 VLA | 固定 VLM + Cartesian tools | VLM 编排 MuJoCo episode |
| 记忆 | **探索 keyframes + SLAM 对齐** | 依具体 VLA/WM | ICL context | Episode twin |
| 动作单元 | **可组合 skills** | 连续 action chunk | EEF tool requests | 仿真回放轨迹 |
| 机器人 | G1 真机 loco-manip | 通用 | ARX/YAM 等 | DROID 等 |
| 开源 | **SIM、REAL2SIM、REAL 已发布** | 各异 | **已开源** | 曾 coming soon |

## 源码运行时序图

以官方 SIM 入口 `homebody --env src_kitchen --model astra` 为例，依据 `pyproject.toml`、`src/homebody/__main__.py` 和 `guides/architecture.md`：

```mermaid
sequenceDiagram
  participant CLI as homebody.__main__
  participant SIM as MujocoBackend
  participant Session as Session
  participant VLM as VLM provider
  participant Runner as Skill Runner
  CLI->>SIM: 加载场景并创建仿真后端
  CLI->>Session: 创建会话和 provider
  Session->>VLM: 发送任务与观测
  VLM-->>Session: 返回技能决策
  Session->>Runner: 规划并执行技能
  Runner->>SIM: 通过 Robot 接口执行动作
  SIM-->>Session: 提供观测与执行反馈
```

这张图仅描述 SIM 路径；REAL 入口使用 `run_real` 和 `RealG1Backend`，探索与重建走 `homebody real2sim`。2026-12-23 固定源码 `1e4e6491`：`SKILLS` 仅 navigate/pick/place；REAL `task_registry(memory=True)` 替换经核查的导航并增加 remember/recall，而探索走独立 LIVE_SKILLS。开抽屉、抽屉内抓取是论文演示五技能之一，未见同名默认注册入口。REAL2SIM 的 runner 要求已闭合 capture、有效 metric stream、审计 ready 和场景校验再打包；代码默认生成命令为 Codex，并非仅有 Astra 专属实现。

## 工程实践

| 项 | 建议 |
|----|------|
| 复现 | 安装官方仓库后先运行 `homebody check`；仿真可用 `homebody --env src_kitchen --model astra` |
| 低层 | 源码 `Physics` 默认 1ms 物理步/250Hz control/50Hz policy，物理:control=4、control:policy=5；全身 loco-manip 需预训练 **AMO**；与 [Being-H0.7](../methods/being-h07.md) 等上层接口可对照阅读 |
| VLM | 依赖 **GPT Astra** 远程；latency 导致 skill 间停顿（项目页承认） |
| 算力 | 本地 **RTX 4090** 笔记本；加更重感知/技能可能不够 |
| Real2Sim | 需 API 成本与 setup 时间；几何以 **自采 SLAM** 为锚 |

## 局限与风险

- **开源版本差异：** 官方说明开源版使用 vanilla SuperOdometry，演示使用内部增强版定位，因此 REAL2SIM 与真机结果可能明显不同。
- **硬件 endurance：** 长任务受 **指伺服过热**、reach 与 endurance 限制。
- **Astra 延迟：** skill 间推理停顿影响长程流畅度。
- **Real2Sim 成本：** 重建时间与 API 开销；交错域/动态场景 FAQ 未全面展开。
- **开源复现范围：** 论文 arXiv:2612.36163v1 已发布。固定仓库只有 src_kitchen 场景，未发现25任务/20个BEHAVIOR-1K场景完整评测包。仓库包含 AMO JIT 和 adapter 权重，REAL 还需外部 SAM2.1 / 深度引擎等；Fable CLI 配置为5.1，论文评测5.2，不能直接等同。15个核心 Python 文件 AST 及 registry/频率断言通过；未自行运行仿真或真机。

## 结论

**HomeBody 的核心主张是：在 Astra 级 System 2 上，用持久空间记忆 + 自采 Real2Sim + 可组合技能库，可直接承担长程 G1 loco-manipulation，而未必需要再训一层 VLA。**

1. **Demo 与评测分开** — 真机厨房长程 demo 无整体重复成功率，但正式论文独立 Pick / Place 各18/21，导航位置中位12.1cm；不能将技能率当整体率。
2. **Real2Sim 关键** — **自采 SLAM 几何** 约束房间尺度，优于纯人类录像估尺寸（项目页对比图）。
3. **技能接口** — structured tool call + 本地 retry/visual servo，减轻 VLM 低频控制负担。
4. **低层** — **AMO** 承担 walking+manipulation 协调（50 Hz / 250 Hz 分层）。
5. **算力分割** — Astra 远程 + **4090 笔记本** 本地技能，适合「轻量真机 + 云端大脑」叙事。
6. **开源边界** — 官方发布 SIM、REAL2SIM 和 REAL，但定位栈与演示版本不同，仍需单独验证。
7. **选型** — 同一高层脑可组合冻结技能，按需求在 Astra high 12.6s 与 xhigh 35s/决策之间取舍，而非把远程脑计作高频控制。研究 **长程记忆 + VLM skill 编排** 时对照 [GPT-Policy](./paper-gpt-policy.md)/[GPT 6 Astra 评测](./paper-gpt-6-astra-embodied-policy.md)；要可跑 harness 优先后者生态。

## 关联页面

- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md) — 2B 技能编排与记忆契约

- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [GPT 6 Astra 具身策略评测](./paper-gpt-6-astra-embodied-policy.md)
- [GPT-Policy](./paper-gpt-policy.md)
- [Agentic Real2Sim](./paper-agentic-real2sim.md)
- [AMO](./paper-loco-manip-161-135-amo.md)

## 推荐继续阅读

- 项目页交互 3D：<https://tml.stanford.edu/homebody/>
- Isaac Sim：<https://developer.nvidia.com/isaac-sim>
- Super Odometry（项目页引用 [1]）

## 参考来源

- [正式论文 v1 原文归档](../../sources/papers/homebody_arxiv_2612_36163.md) — 评测及附录证据

- [HomeBody 项目归档（TML 2026）](../../sources/papers/homebody_tml_stanford_2026.md)
- [HomeBody 项目页归档](../../sources/sites/tml-stanford-homebody.md)
- [Stanford-TML/homebody 仓库归档](../../sources/repos/stanford-tml-homebody.md)
