---
type: entity
tags:
  - paper
  - humanoid
  - loco-manipulation
  - imitation-learning
  - active-perception
  - umi
  - robot-free
  - vla
  - whole-body-control
  - unitree-g1
  - bfm-zero
  - dagger
  - teleoperation
  - shanghai-jiao-tong
status: complete
updated: 2026-12-11
arxiv: "2606.18772"
venue: "arXiv 2026"
summary: "HALOMI（arXiv:2606.18772，上交/萨塞克斯/华理）从 UMI 式无机器人 egocentric 示范学习人形 loco-manipulation：Pika 双夹爪+头盔追踪头手轨迹，BFM-Zero 潜空间流形约束全身控制器跟踪稀疏世界系目标，ego-view 对齐与控制器感知参考适配缩小人–机鸿沟，π₀.₅ VLA 在 G1 主动颈平台上五项真机任务约 85% 成功率。"
original: ../../sources/papers/halomi_arxiv_2606_18772.md
sources:
  - ../../sources/papers/halomi_arxiv_2606_18772.md
  - ../../sources/sites/halomi-humanoid-project.md
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../tasks/loco-manipulation.md
  - ../tasks/teleoperation.md
  - ../tasks/manipulation.md
  - ../concepts/whole-body-control.md
  - ../concepts/motion-retargeting.md
  - ../methods/imitation-learning.md
  - ../methods/vla.md
  - ../methods/pi07-policy.md
  - ./paper-bifrost-umi.md
  - ./paper-bfm-zero.md
  - ./paper-behavior-foundation-model-humanoid.md
  - ./paper-notebook-egomi-learning-active-vision-and-whole-body-mani.md
  - ./paper-notebook-humanoid-manipulation-interface.md
  - ./unitree-g1.md
---

# HALOMI（Learning Humanoid Loco-Manipulation with Active Perception from Human Demonstrations）

## 一句话定义

**HALOMI**（*Humanoid Active-Perception Loco-Manipulation Interface*，arXiv:2606.18772，[项目页](https://halomi-humanoid.github.io)）提出从 **人类无机器人示范** 学习 **人形全身 loco-manipulation + 主动感知** 的可扩展框架：在 **Universal Manipulation Interface（UMI）** 双夹爪采集之上叠加 **可穿戴 egocentric 头手追踪**，用 **BFM-Zero 行为流形上的 RL 全身控制器** 执行稀疏世界系头手目标，并以 **ego-view 对齐** 与 **控制器感知参考轨迹适配** 缓解观测与执行两侧的人–机鸿沟；高层 **π₀.₅ VLA** 在 **Unitree G1 + 3-DoF 主动颈** 上验证五项真机任务。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HALOMI | Humanoid Active-Perception Loco-Manipulation Interface | 本文提出的无机器人 egocentric 示范→人形 loco-manipulation 全栈 |
| UMI | Universal Manipulation Interface | 手持夹爪+腕部相机的便携无机器人示教接口 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略，本文高层骨干为 π₀.₅ |
| WBC | Whole-Body Control | 协调全身关节满足平衡与跟踪的低层执行 |
| RL | Reinforcement Learning | 在 BFM-Zero 潜空间上训练头手跟踪策略 |
| DAgger | Dataset Aggregation | 将 teacher 蒸馏为可部署 student 的迭代模仿方法 |
| G1 | Unitree G1 Humanoid | 宇树教育科研人形，论文加装 Pika 夹爪与主动颈 |
| OOD | Out-of-Distribution | 分布外目标或场景，考验控制器与策略鲁棒性 |
| CEM | Cross-Entropy Method | 用于参考轨迹 B-spline 控制点优化的采样优化 |
| RGB | Red-Green-Blue | 本文三路同步视觉：egocentric + 双 gripper-centric |

## 为什么重要

- **主动感知写入数据闭环**：人类示范中的 **凝视切换**（搜索柜子、对准篮子等）与动作共生成；论文 ablation 表明关主动颈可使 Towel 任务 **80%→10%**，说明仅「能看清」不够，需 **复现手眼耦合**。
- **稀疏头手接口降低采集负担**：相对 [HuMI](./paper-notebook-humanoid-manipulation-interface.md)、[BifrostUMI](./paper-bifrost-umi.md) 的骨盆/脚参考，演示者 **只操作头与双手**，下身由控制器推断——更贴近 UMI 便携性，但把难题转移到 **世界系跟踪控制器**。
- **流形约束解决 OOD 跟踪脆性**：直接在关节空间追世界系关键点易多模态、激进失稳；在 **[BFM-Zero](./paper-bfm-zero.md) 潜空间** 规划再解码，是「稀疏任务空间 + 行为先验 WBC」的清晰实例。
- **离线「控制器感知」适配**：不只几何重定向，还在仿真中 **按 WBC 闭环误差** 修正头手参考（B-spline + CEM），把执行误差从 ingest 阶段消化，对长时域闭环部署很实用。
- **真机证据扎实**：三项定量任务（各 20 rollouts）成功率 **90% / 85% / 80%**；ego-view 对齐消融显示 Bag Transfer **90%→10%**，量化 embodiment gap 的主因。

## 流程总览

```mermaid
flowchart TB
  subgraph collect [Robot-Free 采集 30Hz]
    pika["双 Pika Sense 夹爪\n鱼眼 RGB + 夹爪宽度"]
    head["头盔 RealSense egocentric\n+ Vive 头手 6-DoF 追踪"]
    sync["同步：ego + 双腕 RGB\n+ 头手位姿动作"]
    pika --> sync
    head --> sync
  end
  subgraph process [离线人–机对齐]
    ego["Ego-view alignment\n深度重建 → 人形视角重投影"]
    adapt["Controller-aware\n参考轨迹适配 B-spline+CEM"]
    sync --> ego --> adapt
  end
  subgraph high [高层 π₀.₅ VLA]
    vla["egocentric + 双腕 RGB + 语言\n→ 相对头/手/夹爪动作块"]
    adapt --> vla
  end
  subgraph low [流形约束全身控制 50Hz]
    latent["Student RL @ BFM-Zero 潜空间\nDAgger 自 teacher"]
    neck["3-DoF 主动颈 IK\n头朝向"]
    bfm["BFM-Zero 解码 → 关节命令"]
    vla --> latent
    latent --> bfm
    vla --> neck
  end
  bfm --> g1["Unitree G1 真机"]
  neck --> g1
```

## 核心机制（归纳）

### 1）UMI 增强的 egocentric 采集

| 模态 | 硬件 | 用途 |
|------|------|------|
| 双手轨迹 + 夹爪 | Agilex Pika Sense ×2 | 与机载 Pika 几何/相机对齐，减小腕部观测 gap |
| 头部位姿 + ego RGB | 头盔 RealSense D435i + Vive Tracker | 主动感知示范与策略输入 |
| 追踪 | Lighthouse 基站 | 头与双手毫米级 6-DoF，30 Hz |

动作空间统一为 **左右手 SE(3) + 头位置/朝向 + 夹爪**；**不记录** 骨盆/脚，下身留给控制器补全。

### 2）流形约束头手全身控制器

- **颈–体解耦**：G1 原机无独立颈；自研 **3-DoF 伺服颈** 承担头朝向，避免小幅转头牵动大幅躯干/步态。
- **Teacher**：特权观测含未来参考与全身关键点误差，在 **BFM-Zero 128-D 潜命令** 上 PPO 训练，再投影到球形潜空间由冻结 BFM 解码关节。
- **Student**：仅头手世界系跟踪误差 + 本体历史，DAgger 模仿 teacher；部署时 **50 Hz** 跟踪 VLA 流式目标。
- **对比**：raw action-space 世界系跟踪在 OOD 大跳变下失稳（项目页与 Fig.6）；流形约束保持 **可行、非激进** 全身行为。

### 3）离线 embodiment 处理

- **Ego-view alignment**（沿用 EgoHumanoid）：单目深度 → 3D 场景 → 重投影至人形相机 → inpainting。
- **Controller-aware reference adaptation**：仿真 rollout 原始参考，拟合 B-spline 残差，**全局 + 分窗局部 CEM** 并行优化；仅当改进跟踪得分才接受新参考。三任务平均跟踪误差降约 **6.7%**，Pick Bread 成功率 **75%→85%**。

### 4）高层 VLA 与部署

- 在处理后人数据上微调 **π₀.₅**；动作块为 FastUMI 式 **相对** 左/右手/头位姿 + 夹爪。
- 异步 **30 Hz** 图像缓冲取最近一次同步帧；相对块锚定当前绝对位姿后转 **世界系笛卡尔目标** 送低层控制器。

## 工程实践

以下均取自论文全文（arXiv:2606.18772v1）；论文未给出的细节（RL 超参、VLA 微调步数/学习率、延迟、算力）**未披露**，本页不补写。

- **采集硬件**：两只 Agilex Pika Sense 手持夹爪（含鱼眼腕部相机与夹爪开度编码器）+ 头盔（RealSense D435i + HTC VIVE Tracker 3.0），外部 Lighthouse 基站追踪头与双手 6-DoF（毫米级）；三路 RGB 与动作流统一 30 Hz 同步。
- **机器人**：Unitree G1 + 机载 Pika 夹爪（几何/布局/相机位置与手持端相近，缩小腕部视角差）+ 自研伺服 3-DoF 主动颈（三轴近似过相机光心，连杆偏移可忽略，按纯旋转机构做解析 IK）。G1 本身无独立颈，故颈与全身策略解耦，避免小幅转头牵动躯干。
- **控制器训练数据与流程**：>6000 条 loco-manipulation 运动序列；teacher 用 RL，观测含特权信息与未来参考（δ∈{5,10,…,50}），输出 128 维潜指令，投影到 BFM-Zero 球面潜空间后由冻结的 BFM-Zero 解码为关节指令；student 观测 10 帧本体历史 + 头手跟踪误差，用 DAgger（对 teacher 潜指令做 L2 回归）蒸馏。奖励为头手位姿跟踪项加平滑正则（具体权重未给出）。
- **参考轨迹适配**：仿真从固定起点回放，B-spline 残差（全局粗到细 + 分块局部）作 CEM 初值，再用并行仿真环境做 CEM（代价=跟踪误差+平滑正则，取精英集均值更新）；仅当整段回放优于原始参考才采纳。三任务跟踪误差降 6.06–7.92%（均值约 6.7%）。
- **VLA 数据规模**：Bag Transfer 102、Pick Bread 95、Towel 96 条人类示范，各设置 20 次真机 rollout；Squat-and-Grasp、Tossing 只做定性。
- **部署**：π₀.₅ 微调；异步线程维护 30 Hz 图像缓冲，对齐三路视觉输入的时间戳；高层策略读取最近一组对齐图像帧及语言指令，输出左右手/头相对位姿块（FastUMI 式）+ 夹爪值，锚定当前绝对位姿转世界系目标，流式送给 50 Hz 全身控制器跟踪。图像帧同步仅指输入时间对齐，不代表高层推理与低层控制采用同步执行。
- **踩坑与局限**：①去掉 ego-view 对齐，机器人常在固定偏移处停下（Bag Transfer 90%→10%）；②关主动颈后目标移出视野丢失定位（Bag 30%），或放置阶段找不到篮子（Towel 80%→10%）；即便静态视角够用的 Pick Bread 也 85%→20%；③面包-盘子相对布局改变时 0/10，因所需手轨迹不在示范覆盖内；整体平移仍 6/10；④未见柜子位置、新毛巾外观均 60%。
- **复现状态**：论文正文未给出代码/数据发布说明，项目页开放状态见 [项目页归档](../../sources/sites/halomi-humanoid-project.md)。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测（论文报告）

| 任务 | 示范数 | 成功率 | 备注 |
|------|--------|--------|------|
| Bag Transfer | 102 | 90% | 长距导航 + 主动视觉搜索 |
| Pick Bread and Place | 95 | 85% | 桌面 pick-place |
| Transfer Towel to Basket | 96 | 80% | 双手 + 全身协调 |
| Squat-and-Grasp | — | 定性 | 深蹲抓取 |
| Tossing | — | 定性 | 动态抛掷 |

**主动感知 ablation**：关颈后 Bag Transfer **30%**、Towel **10%**；Pick Bread 即使静态视角够用，关颈仍 **85%→20%**（手眼耦合被破坏）。

## 结论

**稀疏头手示范能跑通 loco-manipulation，真正关键的是「主动颈闭环 + BFM 潜空间跟踪 + 离线参考适配」三件套；缺一环就容易崩。**

1. **主动感知不是加分项** — 关颈后 Bag Transfer **90%→30%**、Towel **80%→10%**；Pick Bread 静态视角看似够用，关颈仍 **85%→20%**（手眼耦合被破坏）。
2. **跟踪要走 BFM-Zero 潜空间，别直接追世界系关节** — raw action-space 在 OOD 大跳变下易激进失稳；流形约束保持可行、非激进全身行为。
3. **下身交给 WBC，换 UMI 式便携性** — 不记骨盆/脚；相对 HuMI/BifrostUMI 的显式下身参考，长时域漂移靠相对头手表示与控制器鲁棒性补偿。
4. **离线适配有明确收益** — controller-aware B-spline+CEM 参考适配使三任务平均跟踪误差约降 **6.7%**，Pick Bread **75%→85%**。
5. **相对几何泛化仍脆** — 改变面包–盘子相对放置时成功率 **0/10**；头手轨迹空间未覆盖新相位。
6. **真机任务量级** — 约百条示范量级下 Bag/Pick/Towel 成功率约 **90%/85%/80%**；深蹲抓取与抛掷仅为定性。

## 与其他工作对比

| 维度 | HALOMI（本文） | BifrostUMI | HuMI |
|------|----------------|------------|------|
| 示范接口 | 仅头 + 双手（稀疏） | 五关键点 + 下身参考 | Vive + UMI 全身参考 |
| 下身处理 | 隐式交给 BFM-Zero WBC | 显式骨盆/脚参考 | 显式骨盆/脚参考 |
| 跟踪空间 | BFM-Zero 潜空间（流形约束） | raw action / 关节空间 | — |
| 主动感知 | 3-DoF 主动颈写入数据闭环 | 无专门主动颈 | — |

- **vs raw action-space 跟踪**：直接在关节空间追世界系关键点在 OOD 大跳变下易多模态、激进失稳；HALOMI 在 [BFM-Zero](./paper-bfm-zero.md) 潜空间规划再解码，保持可行、非激进的全身行为。
- **接口取舍**：HuMI/BifrostUMI 的显式下身参考利于 VLA 预测步态；HALOMI 把下身隐式交给 WBC，换来更贴近 UMI 的便携性，但需靠相对头手表示与控制器鲁棒性补偿长时域漂移。

## 常见误区或局限

- **不是「端到端关节模仿」**：成功依赖 **BFM 先验 WBC + 颈机构 + 离线适配** 三件套；缺任一环节，稀疏头手接口易崩溃。
- **相对布局泛化有限**：改变面包–盘子 **相对几何** 时成功率 **0/10**——头手轨迹空间未覆盖新放置相位。
- **硬件对齐成本**：Vive 基站、头盔、Pika 双端一致性、主动颈改装仍高于纯桌面 UMI，但低于整机遥操作机房。
- **与骨盆/脚接口路线取舍**：HuMI/BifrostUMI 显式下身参考利于 VLA 预测步态，HALOMI 把下身 **隐式交给 WBC**——长时域漂移需靠相对头手表示与控制器鲁棒性补偿。

## 关联页面

- [Loco-Manipulation](../tasks/loco-manipulation.md) — 任务语境与相邻数据入口
- [Teleoperation](../tasks/teleoperation.md) — Robot-Free 示范采集谱系
- [BFM-Zero](./paper-bfm-zero.md) — 全身行为先验与潜空间跟踪
- [BifrostUMI](./paper-bifrost-umi.md) — 五关键点 + 下身参考的无机器人对照
- [HuMI](./paper-notebook-humanoid-manipulation-interface.md) — Vive+UMI 全身示范 + IK 预览对照
- [EgoMI（计划实体）](./paper-notebook-egomi-learning-active-vision-and-whole-body-mani.md) — 主动视觉 + 记忆策略的并行路线
- [Behavior Foundation Model](./paper-behavior-foundation-model-humanoid.md) — BFM 谱系总览
- [Whole-Body Control](../concepts/whole-body-control.md)
- [Imitation Learning](../methods/imitation-learning.md)
- [VLA](../methods/vla.md)
- [Unitree G1](./unitree-g1.md)
- [paper-halo-perceptive-humanoid-motion-sim](paper-halo-perceptive-humanoid-motion-sim.md) — HALO: Perceptive Humanoid Motion from Simulation（Apple，arXiv 2611.06908，不同论文）

## 参考来源

- [sources/papers/halomi_arxiv_2606_18772.md](../../sources/papers/halomi_arxiv_2606_18772.md)
- [sources/sites/halomi-humanoid-project.md](../../sources/sites/halomi-humanoid-project.md)
- Zhao et al., *HALOMI: Learning Humanoid Loco-Manipulation with Active Perception from Human Demonstrations*, arXiv:2606.18772, 2026. <https://arxiv.org/abs/2606.18772>

## 推荐继续阅读

- [HALOMI 项目主页](https://halomi-humanoid.github.io/)
- [arXiv:2606.18772 全文](https://arxiv.org/html/2606.18772v1)
- [HoMMI（论文实体）](./paper-hommi.md) — 同 UMI+egocentric 移动操作、显式手眼策略设计对照
- [EgoHumanoid（arXiv:2602.10106）](https://arxiv.org/abs/2602.10106) — ego-view 对齐来源工作
