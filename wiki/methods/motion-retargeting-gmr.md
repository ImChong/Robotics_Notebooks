---
authors:
  - "João Pedro Araújo"
  - "Yanjie Ze"
  - "Pei Xu"
  - "Jiajun Wu"
  - "C. Karen Liu"
institutions: [stanford]
type: method
tags: [robotics, kinematics, retargeting, humanoid]
status: complete
updated: 2027-01-02
arxiv: "2510.02252"
related:
  - ../concepts/motion-retargeting.md
  - ./neural-motion-retargeting-nmr.md
  - ./reactor-physics-aware-motion-retargeting.md
  - ./spider-physics-informed-dexterous-retargeting.md
  - ../entities/paper-kdmr.md
  - ../entities/paper-spark-skeleton-aligned-retargeting.md
  - ../entities/paper-umr-unified-motion-retargeting.md
  - ./beyondmimic.md
  - ../entities/paper-synthetic-video-humanoid-tasks.md
  - ../entities/nvidia-sonic.md
  - ../entities/paper-htd-refine-monocular-hmr.md
  - ../entities/gen2humanoid.md
  - ../entities/yanjie-ze.md
  - ../entities/paper-egohtr.md
  - ../entities/generative-motion-rig.md
  - ../entities/paper-humantracker.md
  - ../entities/paper-core.md
  - ../entities/paper-rmr.md
  - ../entities/paper-hoi-retarget.md
  - ../entities/paper-humanoidpose-video-pose-estimation.md
sources:
  - ../../sources/papers/gmr_retargeting_matters_arxiv_2510_02252.md
  - ../../sources/papers/motion_control_projects.md
  - ../../sources/papers/exoactor.md
  - ../../sources/papers/neural_motion_retargeting_nmr.md
  - ../../sources/papers/reactor_rl_physics_aware_motion_retargeting.md
  - ../../sources/papers/spider_scalable_physics_informed_dexterous_retargeting.md
  - ../../sources/repos/gen2humanoid.md
  - ../../sources/papers/egohtr_arxiv_2607_13472.md
original:
  - ../../sources/papers/gmr_retargeting_matters_reading_motion_retargeting_arxiv_2510_02252.md
summary: "GMR (General Motion Retargeting) 是一种高效的通用动作重定向方法，主要解决从人类动捕数据到异构机器人骨架的几何映射问题。"
---

# GMR: 通用动作重定向

**GMR (General Motion Retargeting)** 是运动控制流程中的“前端”模块，负责将人类或其他来源的动作序列转换为机器人可理解的关节角度序列。

> **命名说明**：本知识库中的 **GMR** 默认指 *General Motion Retargeting*（通用动作重定向），与统计学里的 **Gaussian Mixture Regression（高斯混合回归）** 缩写相同但无关。亦勿与 Disney Research 的 [Generative Motion Rig（SIGGRAPH Talks 2026）](../entities/generative-motion-rig.md)（同缩写 **GMR**，Blender 生成式关键帧插件）混淆。

> 署名核对：[arXiv:2510.02252v1 原文](https://arxiv.org/html/2510.02252v1)（2027-01-02）。机构：斯坦福大学（Stanford University）。原文首页列五名作者；保留原始重音拼写，不把 Joao Pedro Araujo 另计一人。

## 一句话定义

GMR 是一套纯运动学的人→人形动作重定向方法：先做人机关键 body 映射与非均匀局部缩放，再用两阶段差分 IK（Mink，带关节限位）逐帧求解，输出可供 RL 跟踪的关节轨迹（据 arXiv:2510.02252 §IV）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GMR | General Motion Retargeting | 通用人体→机器人动作重定向方法 |
| MoCap | Motion Capture | 输入运动序列的主要来源 |
| IK | Inverse Kinematics | 满足关节限位与末端约束的求解 |
| SMPL | Skinned Multi-Person Linear Model | 常见人体参数化与重定向源 |
| WBT | Whole-Body Tracking | 重定向产物用于下游跟踪训练 |

## 为什么重要

论文在 BeyondMimic 免调奖励的条件下（LAFAN1 的 21 段、Unitree G1）发现：重定向质量直接决定跟踪成败，脚滑、地面穿透、自穿透等伪影不能指望 RL 兜底。Eg-mpbpe 均值 PHC 247.8 / ProtoMotions 139.7 / GMR 104.1 / Unitree 闭源 77.2 mm；用户研究（20 人）中 GMR 比 PHC、ProtoMotions 更忠实于源动作（§V）。此外，仅改变参考起始帧即可显著改变 sim2sim 成功率（§V-D）。

## 核心原理

GMR 主要基于**运动学 (Kinematics)** 优化。它不考虑力学项，而是通过最小化几何误差来实现姿态复现。

### 优化目标
1. **关键点位置匹配**：让机器人的手掌、脚掌、肘部等关键点位置尽可能贴近参考轨迹。
2. **关节限位约束**：确保生成的角度不超出机器人的物理极限。
3. **平滑性约束**：减少相邻帧之间的角度突变。

## 流程总览：单条流水线的结构（Mermaid）

下图概括「人体参考 → 机器人关节序列」在**几何层**上的典型数据流；与具体实现中的 IK 配置、关键点权重、是否滑窗等细节可能略有出入，但便于在工程里对齐模块边界。

```mermaid
flowchart TD
  subgraph inputs["人体侧参考（多源）"]
    M1[动捕 BVH / FBX 等]
    M2[SMPL / SMPL-X 序列]
    M3[单目视频 → 姿态估计<br/>GVHMR 等 · 可选 HTD-Refine 动力学精炼]
  end

  M1 --> N[格式归一与坐标对齐]
  M2 --> N
  M3 --> N

  N --> T[骨架子树 / DoF 对应<br/>人机拓扑对齐]
  T --> IK[任务空间误差 + IK / QP<br/>手 足 肘等关键点]
  IK --> C[关节限位 + 角速度上限等<br/>硬约束 / 罚项]
  C --> S[时间维平滑 / 异常帧剔除]
  S --> Q[机器人关节轨迹 q_t]

  Q --> OUT1[离线：导出 pickle / CSV<br/>供模仿学习或后处理]
  Q --> OUT2[在线：低延迟流<br/>对接遥操作或 RL tracking]
```

## 在整条控制栈中的位置（Mermaid）

GMR 解决的是「**长得像**」；是否「**站得稳、力矩可行**」要在下游处理。

```mermaid
flowchart LR
  subgraph upstream["上游"]
    U[干净 MoCap / 估计人体序列]
  end

  subgraph kinematic["几何层（本页）"]
    G[GMR 运动学重定向]
  end

  subgraph downstream["下游（常需另建模块）"]
    D1[动力学滤波 / QP 接触修补]
    D2[RL tracking 或 WBC 参考跟踪]
    D3[直接大规模 tracking<br/>部分流水线可跳过重定向]
  end

  U --> G
  G --> D1
  G --> D2
  D1 --> D2
  U -.->|估计噪声大时评估消融| D3
```

### 论文中的 GMR 五步（arXiv:2510.02252 §IV）

1. 人–机关键 body 映射并设位置/朝向权重；2. 静止姿态下做朝向对齐，缓解 toed-in；3. **非均匀局部缩放**（身高比全局因子 × 每个 body 的局部因子，相对根节点缩放；避免脚滑的关键）；4. 第一阶段 IK 只约束朝向与末端位置（最多 10 次迭代）；5. 第二阶段换一组权重、约束全部关键 body 位置与朝向；最后用 FK 求最低高度并从全局平移中扣除，消除悬浮/穿透。

## 主要技术路线

| 模块 | 核心方法 | 关键约束 |
|------|---------|---------|
| **骨架映射** | 关节树匹配 / 重排 | 处理人机自由度不一致 |
| **几何对齐** | 关键点 IK (Inverse Kinematics) | 最小化手/足位置与参考轨迹误差 |
| **数值求解** | 基于 QP 的优化器 | 满足关节限位与角速度连续性 |
| **后处理** | 时间平滑 + 静态稳定性筛选 | 减少高频噪声，剔除极度失稳片段 |

## 源码运行时序图

官方仓库 [YanjieZe/GMR](https://github.com/YanjieZe/GMR)（MIT，README 标版本 0.2.0，2026-11-05 HEAD `25f56db`）。下图依据 `scripts/smplx_to_robot.py` 与 `general_motion_retargeting/motion_retarget.py`（读源码，未运行）；其余入口（`bvh_to_robot.py`、`gvhmr_to_robot.py`、`fbx_offline_to_robot.py` 等）只是换了人体数据加载器：

```mermaid
sequenceDiagram
    autonumber
    actor U as 使用者
    participant S as scripts/smplx_to_robot.py
    participant D as utils.smpl 数据加载
    participant G as GeneralMotionRetargeting
    participant K as mink.solve_ik (daqp)
    participant V as RobotMotionViewer
    participant F as 保存 pickle
    U->>S: --smplx_file --robot unitree_g1 --save_path
    S->>D: load_smplx_file + get_smplx_data_offline_fast(30 fps)
    D-->>S: 逐帧人体关键点位姿与身高
    S->>G: 按 IK_CONFIG_DICT 构造机器人 MJCF 与 FrameTask
    loop 每一帧
        S->>G: retarget(frame)
        G->>G: scale_human_data / offset 更新任务目标
        G->>K: 第一组权重任务求解 IK，误差不再下降前反复积分
        G->>K: 第二组权重任务再求解一轮
        G-->>S: 机器人 qpos
        S->>V: step 显示
    end
    S->>F: 保存 root_pos / root_rot / dof_pos / fps
```

关键复现路径：`pip install -e .` 后用对应 `*_to_robot.py` 逐帧调用 `GeneralMotionRetargeting.retarget`；输出的 pickle 可用 `scripts/batch_gmr_pkl_to_csv.py` 转为 BeyondMimic 用的 CSV。

## 开源实现侧的工程要点

官方仓库自述中强调的能力（便于与论文/代码对齐，**不等价**于「已解决动力学可行性」）：

- **CPU 上实时重定向**，面向全身遥操作与在线闭环（例如与 [TWIST](https://github.com/YanjieZe/TWIST) 等管线配套）。
- **多机型、多人体数据格式**：同一套接口切换目标人形机器人；支持常见动捕导出与视频估计链路（仓库持续扩展具体格式与 MJCF/URDF）。
- **与 RL tracking 协同**：README 写明针对 RL 跟踪策略做过工程调参；并提供与 [BeyondMimic](./beyondmimic.md) 等工具链对接的 **pickle → CSV** 等转换脚本思路。
- **默认关节角速度上限等保护**：减少「几何可行但电机跟不上」的极端指令（仍以机器人标定与控制器实测为准）。

论文与报告可优先查阅：GMR 本体的技术报告 [arXiv:2510.02252](https://arxiv.org/abs/2510.02252)（*Retargeting Matters: General Motion Retargeting for Humanoid Motion Tracking*，Araujo、Ze、Xu、Wu、Liu，2025-10-02）；官方 README 另挂的 [arXiv:2505.02833](https://arxiv.org/abs/2505.02833) 徽章是配套遥操作系统 [TWIST](../entities/paper-twist.md)，不是 GMR 本体论文（2026-11-05 核对 arXiv 摘要页）。录用信息以官方仓库徽章为准（如 ICRA 2026 标注）。

## 工程实践

- 用官方仓库对应 `*_to_robot.py` 逐帧重定向，输出 pickle，再转 CSV 对接 BeyondMimic（见上文源码时序图）。
- 论文建议：保证参考起始姿态机器人可安全到达、结尾落在稳定姿态（§V-D）。
- 遇到腰部 roll/pitch 突跳等偶发伪影（论文称约占数据集不足 2%，如 Dance 5），可能需按动作调权重（§V-B）。
- 在上游为估计/生成轨迹时先做「有无重定向」消融（见下文反例）。

## 关键局限与避坑指南

根据《开源运动控制项目》文档的点评，GMR 的使用必须注意其“非物理性”：

### 1. 缺乏动力学一致性
GMR 只管姿态“像不像”，不管“能不能站稳”。
- **表现**：重定向后的轨迹可能出现脚悬空、质心超出支撑多边形的情况。
- **后果**：直接把 GMR 输出给底层 PD 控制器，机器人极大概率摔倒。

### 2. 接触不连续性
由于没有建模接触力，GMR 输出的轨迹在脚触地瞬间可能存在穿透或虚位。

### 3. 速度与加速度跳变
几何最优不代表导数最优。

### 4. 何时怀疑「重定向在帮倒忙」
若上游是人体 **估计/生成** 轨迹（全局漂移、脚滑、时序不连贯），几何重定向可能在「对齐人机比例」的同时 **放大** 空间误差；此时应做消融对比「重定向 → 跟踪」与「跳过中间层 → 跟踪」，参见下文 ExoActor 反例与 [SONIC](../entities/nvidia-sonic.md) 讨论。

## 工业界最佳实践

**GMR 只是起点，不是终点。** 

一个完整的重定向流水线应为：
$$
\text{Raw MoCap} \xrightarrow{GMR} \text{Kinematic Trajectory} \xrightarrow{\text{Dynamic Filter}} \text{Feasible Trajectory}
$$

- **动力学过滤层**：通过 QP 优化（如 HALO 方式）或全动力学优化，补上质量、惯性和接触力约束。
- **RL 细化**：将 GMR 轨迹作为参考，通过 [BeyondMimic](./beyondmimic.md) 等框架训练具有鲁棒性的 RL 策略。

## 反例：什么时候不该用 GMR

并非所有流水线都从重定向获益。[ExoActor (BAAI, 2026)](./exoactor.md) 在视频生成 → 动作估计 → 动作跟踪的流水线上做了消融：

- **现象**：在估计出来的 SMPLX 轨迹上叠加 GMR / OmniRetarget 后，全身运动确实更平滑、抖动更少，但同时引入了明显的全局空间偏差。
- **原因**：上游动作估计本身有全局位置漂移和脚滑，重定向尝试"修正"这些伪影时反而破坏了原本的轨迹；同时人机肢长比例差异会放大步长与位置积累误差。
- **结论**：在该流水线下，作者选择**直接把人体动作喂给 SONIC**，跳过中间重定向阶段。

这说明 GMR 在 MoCap → 机器人这种"源动作干净"的链路上是收益项，但在"源动作本身就来自上游估计/生成模型"的链路上，需要额外评估它是否会放大上游噪声。

## 互补视角：NMR 把 GMR 放进数据管线

[NMR（神经运动重定向与人形全身控制）](./neural-motion-retargeting-nmr.md) 仍用 GMR 生成**运动学初轨迹**，再通过 **CEPR**（聚类、并行 RL 跟踪专家、仿真 rollout）得到物理更一致的 **人机配对** 监督，最后训练 CNN–Transformer 做整段推断。可将这条路线理解为：**GMR 负责覆盖与几何对齐，仿真 RL 负责把轨迹拉回可行流形，神经网络负责快速、时序一致的前向重定向**。

[ReActor](./reactor-physics-aware-motion-retargeting.md) 则把「参考形变」与「RL 跟踪」放进**同一双层优化**：上层直接优化参数化参考，下层策略在同一仿真环里更新；不依赖单独的前向重定向网络，而是强调**可计算的上层梯度近似**与跨形态（含四足）的参考生成。可与「GMR 先几何、再在别处补物理」对照阅读。

[SPIDER](./spider-physics-informed-dexterous-retargeting.md) 把「几何/运动学参考」之后的修补写成**并行仿真中的采样轨迹优化**，并用**课程式虚拟接触力**处理接触歧义；不强调训练跨数据集通用 RL 跟踪器，而强调**轨迹级搜索**在跨灵巧手与人形数据生成上的外壳作用。

[KDMR](../entities/paper-kdmr.md) 与 [SPARK](../entities/paper-spark-skeleton-aligned-retargeting.md) 均以 GMR 为运动学基线：前者用 **GRF 锚定多接触 TO** 修补脚浮空与速度尖峰；后者用 **human URDF 校准** 降跨机型 IK Empbpe，再经渐进 KDTO 服务高动态（side flip）。二者都接 BeyondMimic 类跟踪，说明「GMR 之后仍需动力学层」在 2026 线的量化证据。

## 参考来源

- [sources/papers/gmr_retargeting_matters_arxiv_2510_02252.md](../../sources/papers/gmr_retargeting_matters_arxiv_2510_02252.md) — GMR 技术报告 arXiv 摘要页与官方仓库入口核对（2026-11-05）。
- [sources/papers/motion_control_projects.md](../../sources/papers/motion_control_projects.md) — 飞书公开文档《开源运动控制项目》总结。
- [sources/papers/exoactor.md](../../sources/papers/exoactor.md) — ExoActor 的重定向消融提供"什么时候不该用 GMR"的反例。
- [sources/papers/neural_motion_retargeting_nmr.md](../../sources/papers/neural_motion_retargeting_nmr.md) — NMR 以 GMR 为 CEPR 前端的神经重定向工作。
- [sources/papers/reactor_rl_physics_aware_motion_retargeting.md](../../sources/papers/reactor_rl_physics_aware_motion_retargeting.md) — ReActor：仿真内双层 RL 重定向与 GMR/NMR 的定位对照。
- [sources/papers/spider_scalable_physics_informed_dexterous_retargeting.md](../../sources/papers/spider_scalable_physics_informed_dexterous_retargeting.md) — SPIDER：采样优化式物理重定向与运动学前端的衔接。
- Araujo J. P., Ze Y., Xu P., Wu J., Liu C. K. *Retargeting Matters: General Motion Retargeting for Humanoid Motion Tracking* — [arXiv:2510.02252](https://arxiv.org/abs/2510.02252)（GMR 技术报告）；README 同挂的 [arXiv:2505.02833](https://arxiv.org/abs/2505.02833) 为 TWIST，见 [paper-twist](../entities/paper-twist.md)。
- [GMR 源码仓库](https://github.com/YanjieZe/GMR) — 功能列表、支持的机器人与数据格式、与 TWIST / MimicKit 等生态链接。
- [sources/papers/egohtr_arxiv_2607_13472.md](../../sources/papers/egohtr_arxiv_2607_13472.md) — EgoHTR Human2Robot 将 GMR 与 OmniRetarget/CoACD 并列。

## 关联页面

- [Motion Retargeting (动作重定向)](../concepts/motion-retargeting.md) — 任务概览。
- [重定向 vs 通用运控提速（2026-11 阅读坐标）](../overview/retargeting-vs-general-tracking-speedup-2026-11.md) — 文末 16 个方法的节点索引与核对差异。
- [BeyondMimic](./beyondmimic.md) — 动作模仿学习通常以重定向后的轨迹作为输入。
- [ExoActor](./exoactor.md) — 视频生成驱动的人形控制流水线，给出"何时跳过 GMR"的反例。
- [NMR（神经运动重定向与人形全身控制）](./neural-motion-retargeting-nmr.md) — 用 GMR + 仿真 RL 构造监督的学习式重定向。
- [ReActor（物理感知 RL 运动重定向）](./reactor-physics-aware-motion-retargeting.md) — 双层联合优化参考与跟踪策略。
- [NCKU 合成视频人形任务](../entities/paper-synthetic-video-humanoid-tasks.md) — Veo→SMPL-X→**GMR**→RL 跟踪管线（仿真）。
- [SPIDER（物理感知采样式灵巧重定向）](./spider-physics-informed-dexterous-retargeting.md) — 并行仿真采样优化 + 虚拟接触引导的数据生成外壳。
- [KDMR](../entities/paper-kdmr.md) — GRF 多接触动力学重定向；相对 GMR 降跟踪误差。
- [SPARK（骨架对齐重定向）](../entities/paper-spark-skeleton-aligned-retargeting.md) — URDF 校准相对 GMR 大幅降 Empbpe。
- [UMR](../entities/paper-umr-unified-motion-retargeting.md) — 学表面点对，不手写 GMR 式关键点；LAFAN1/BeyondMimic 上难动作成功率与体段误差优于 GMR（arXiv:2609.02134）
- [GMR vs NMR vs Reactor（重定向方法谱系对比）](../comparisons/gmr-vs-nmr-vs-reactor.md) — 三种路线的并排选型对照。
- [DART（DartControl）](./dart-control.md) — SMPL-X 运动学输出经 GMR 等人形执行接口的常见上游之一。
- [SONIC（规模化运动跟踪）](../entities/nvidia-sonic.md) — 与「跳过重定向、直接 tracking」路线对照阅读。
- [ViT-H：带运动跟踪反馈的视频到人形控制](../entities/paper-vit-h-video-to-humanoid.md) — 直接从单目视频生成机器人参考动作，并用 tracker 执行反馈后训练生成器。
- [Gen2Humanoid](../entities/gen2humanoid.md) — HY-Motion 生成轨迹经 GMR 到多机型的端到端胶水管线。
- [EgoHTR](../entities/paper-egohtr.md) — rough-terrain 场景对齐人演示的 Human2Robot 上游之一。
- [HumanTracker](../entities/paper-humantracker.md) — 153 h 光学基准用 GMR 得到 29-DoF `qpos` 参考，再人工剔除漂浮/穿地。
- [X-Morph](../entities/paper-xmorph.md) — 视频链路用 GMR 把 SMPL→G1，再跨形态到非人形腿式机器人。
- [CoRe v0.1.0](../entities/paper-core.md) — SOMA 输入 + 接触精炼的开源对照；论文 [CoRe](../entities/paper-core.md) / [RMR](../entities/paper-rmr.md)。
- [HOI-Retarget](../entities/paper-hoi-retarget.md) — ETH RSL HOI 管线 **vendored GMR fork** 作 III-A IK，再接物体系 contact 窗口 NLP（arXiv:2609.34674，[已开源](https://github.com/shinben0327/hoi-retarget)）。
- [HumanoidPose](../entities/paper-humanoidpose-video-pose-estimation.md) — 从机器人视频恢复自身根姿态与关节配置；与 GMR 的动作重定向问题互补。
- [Query：视频里的舞蹈怎么搬到 G1？](../queries/g1-video-dance-gvhmr-gmr-beyondmimic-multi-motion.md) — 视频舞蹈 → G1 的 GVHMR → GMR → BeyondMimic 实操（含 GMR 写 pickle 的核对）

## 继续阅读

- 论文原文：[arXiv:2510.02252](https://arxiv.org/abs/2510.02252)；通读归档见 [gmr_retargeting_matters_reading_motion_retargeting_arxiv_2510_02252.md](../../sources/papers/gmr_retargeting_matters_reading_motion_retargeting_arxiv_2510_02252.md)。
- 论文自述局限（§VI）：动作仅来自 LAFAN1、仅 G1、不含环境/物体交互。
- 下游物理修补路线对照：[GMR vs NMR vs Reactor](../comparisons/gmr-vs-nmr-vs-reactor.md)。
