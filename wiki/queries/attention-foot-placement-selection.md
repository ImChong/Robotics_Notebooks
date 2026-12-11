---
type: query
tags: [locomotion, perceptive-locomotion, footstep-planning, attention, world-model, reinforcement-learning, sim2real]
status: complete
updated: 2026-12-11
summary: "稀疏落脚地形感知行走选型指南：对比 Attention 落足点编码（AME / AME-2）、隐式世界模型/估计器（PIE / WM-LOCO）与混合 MPC+RL（DTC）的适用条件、感知栈假设与取舍边界。"
original:
  - ../../sources/papers/ame_arxiv_2506_09588.md
  - ../../sources/papers/humanoid_pnb_ame-2-agile-and-generalized-legged-locomotion-vi.md
  - ../../sources/papers/humanoid_motion_control_know_how.md
sources:
  - ../../sources/papers/ame_arxiv_2506_09588.md
  - ../../sources/papers/humanoid_pnb_ame-2-agile-and-generalized-legged-locomotion-vi.md
  - ../../sources/papers/humanoid_motion_control_know_how.md
  - ../../sources/papers/wm_loco_arxiv_2609_02542.md
  - ../../sources/papers/pie_arxiv_2408_13740.md
related:
  - ../methods/attention-foot-placement.md
  - ../entities/paper-ame-attention-based-map-encoding.md
  - ../entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md
  - ../entities/paper-wm-loco.md
  - ../methods/pie-perceptive-locomotion.md
  - ../concepts/footstep-planning.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../../roadmap/depth-perceptive-locomotion.md
  - ../overview/humanoid-rl-motion-control-methods.md
---

# Attention 落足点优化与稀疏地形感知行走选型（Attention Foot Placement Selection）

> **Query 产物**：本页由以下问题触发：「腿式/人形机器人在稀疏落脚地形（踏石、窄梁、缺口）上做感知行走，何时该选 Attention 落足点编码（AME / AME-2），何时选隐式世界模型/估计器路线（PIE / WM-LOCO）或混合 MPC+RL（DTC）？」
> 综合来源：[Attention 落足点优化](../methods/attention-foot-placement.md)、[AME](../entities/paper-ame-attention-based-map-encoding.md)、[AME-2](../entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md)、[WM-LOCO](../entities/paper-wm-loco.md)、[PIE](../methods/pie-perceptive-locomotion.md)

## 一句话定义

**当系统具备可用 2.5D 高程建图（或可训练在线神经映射）且工程上需要可解释 foothold 注意力与跨地形零样本泛化时选 Attention 落足编码（AME / AME-2）；若希望省去显式建图与落脚标注、仅靠单路前向深度直接闭环则选 WM-LOCO 或 PIE 等隐式预测路线。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AME | Attention-based Map Encoding | 保分辨率 CNN + 本体条件 MHA 对 2.5D 高程图做落足注意力加权 |
| MHA | Multi-Head Attention | 多头注意力机制；在 AME 中用于从局部地形栅格筛选可行支撑区域 |
| DTC | Deep Tracking Control | 结合显式 MPC 落足规划与 RL 跟踪的混合控制基线 |
| PIE | Parkour with Implicit-Explicit Learning | 单阶段端到端视觉跑酷框架，显式高度估计与隐式 VAE 表征并行训练 |
| RSSM | Recurrent State-Space Model | WM-LOCO 使用的循环状态空间世界模型，用于压缩近未来地形与接触动态 |
| PWTA | Probabilistic Winner-Take-All | AME-2 用于深度图高程与不确定性在线融合的概率更新机制 |

## 为什么重要

- **稀疏支撑地形容错极低**：在垫脚石、窄梁、连续缺口与高频楼梯上，传统基于盲走本体或均匀池化高程图的端到端 RL 容易踩空，而纯混合 MPC+RL（如 DTC）在感知退化或高度噪声下可能规划出不可行 foothold。
- **感知形态决定策略上界**：不同路线对机载深度、里程计（LiDAR-inertial / DLIO）及显式建图的依赖截然不同，选错架构会在部署阶段直接撞上建图漂移或端到端分布外崩溃。
- **与课程体系及知识图谱衔接**：飞书 Know-How 将 **Attention 落足点优化** 与 **PIE**、**DreamWaQ** 并列为感知行走三条主线，需要结合最新 2025–2026 论文实测边界给出可操作选型判据。

## 核心结论

```mermaid
flowchart TD
    Q{"任务与感知栈约束"} --> M1{"是否依赖 2.5D 高程图 / 建图能力？"}
    M1 -->|"有经典/神经高程图 + 需可解释 foothold 权重"| A1{"是否兼顾高敏捷跑酷与强遮挡？"}
    A1 -->|"以稳定跨越稀疏踏石/窄梁为主"| AME["AME (arXiv:2506.09588)<br/>两阶段 PPO + CNN + 本体 MHA"]
    A1 -->|"需兼顾 parkour 敏捷 + 遮挡/不确定性"| AME2["AME-2 (arXiv:2601.08485)<br/>全局+局部 MHA + PWTA 神经映射 + Teacher-Student"]
    M1 -->|"不建显式高程图，仅单路深度 + 本体"| B1{"更偏近未来稀疏落脚还是单阶段通用跑酷？"}
    B1 -->|"稀疏沟/踏石，无显式落脚标签"| WML["WM-LOCO (arXiv:2609.02542)<br/>RSSM + PPO 单阶段共训 + MoE"]
    B1 -->|"单阶段显隐式联合估计，低算力机载"| PIE["PIE (arXiv:2408.13740)<br/>CNN+Transformer+GRU 多头估计"]
    M1 -->|"已具备高精度感知与模型动力学栈"| DTC["混合 MPC + RL (DTC)<br/>显式接触规划，感知退化时易受限"]
```

1. **优先看感知输入契约**：AME / AME-2 依赖局部机器人中心 2.5D 栅格（AME 用经典 elevation mapping；AME-2 用同栈在线深度→高程+不确定性神经映射）；PIE 与 WM-LOCO 直接消费深度图与本体历史，无需显式构建高程地图。
2. **泛化与稀疏地形能力区分**：在 `arXiv:2506.09588` 评测中，AME-1 在组合训练地形上的成功率相对 DTC 混合栈与 baseline-rl 分别提升约 **26.5%** 与 **77.3%**，且在未见组合障碍地形实现 **100%** 穿越；但其未见混合地形均值（**51.2%**）受限于缺乏全局地形语境与在线映射记忆，AME-2 加入全局特征 query 与 PWTA 神经映射后将 4 项挑战测试 Student 均值提升至 **82.4%**。
3. **无地图端到端稀疏落脚对照**：WM-LOCO 在不建地形图、不标落脚点的前提下，通过 RSSM 与 PPO 单阶段联合更新在 Unitree G1 机载实现三类地形平均 **93.3%** 成功率（匹配 PPO 基线在沟与踏石上为 **0%**）。

## 核心原理

| 路线 | 代表方法 | 输入与空间表征 | 落足点建模机制 | 训练范式与算力代价 | 主要优势 | 主要局限（依据一手文献） |
|---|---|---|---|---|---|---|
| **Attention 高程图（v1）** | [AME](../entities/paper-ame-attention-based-map-encoding.md) | 2.5D 高程扫描（如 `26×16` / `17×11`）+ 本体 | 保分辨率 2 层 CNN + 本体条件 MHA 聚焦可踩区域 | 两阶段 PPO（理想感知 → 噪声/漂移）；A100 6 天 / 4090 3.5 天 | 注意力热图可直接对齐未来 foothold；稀疏踏石/窄梁零样本泛化强 | 2.5D 高程图不适用强 3D 狭窄空间；未见混合地形缺全局语境 |
| **全局+局部 Attention + 神经映射** | [AME-2](../entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) | 深度点云在线投影 + PWTA 高程/不确定性 + 20 步 LSIO 本体 | 全局 max-pool + 本体联合 query MHA；Critic 用 MoE | Teacher（80k）→ Student（40k，action + 表征蒸馏）；ANYmal ~60×4090-days | 训练与部署同栈映射（机载映射 ~5 ms CPU / ~2.5 ms ONNX，策略 ~2 ms），兼顾敏捷与遮挡鲁棒 | 训练 GPU 成本高；仍依赖机载里程计/深度栈且未覆盖操作臂 |
| **世界模型联合 RL** | [WM-LOCO](../entities/paper-wm-loco.md) | 单路头戴深度 + 5 帧本体 + 速度命令 | RSSM 隐状态压缩近未来观测/奖励，与 MoE actor-critic 单阶段共训 | 单阶段 PPO + 世界模型 MSE/KL 联合更新 | 无预建高程图、无显式落脚点标签、无额外状态估计器；推理不做想象 rollout | 仍需匹配地形奖励塑形；官方代码状态待发布 |
| **隐式-显式一阶段跑酷** | [PIE](../methods/pie-perceptive-locomotion.md) | 双帧深度图 + 10 步本体历史 | CNN+Transformer+GRU 输出显式高度编码/速度/离地高 + 隐式 VAE latent | 单阶段 PPO + 估计器回归与 KL 损失；4090 上 10k iter <20 h | 显式头便于 sim2real 诊断，单阶段避免蒸馏失配，可跑在 RK3588（50 Hz 动作 / 10 Hz 深度） | 显式监督偏局部高度编码，面向极限稀疏踏石的注意力可解释性弱于 AME |
| **混合模型+RL** | DTC（[AME 原文对照](../../sources/papers/ame_arxiv_2506_09588.md)） | 高程图 + 全状态估计 | MPC 显式接触/落足规划 + RL 全身跟踪 | 层级求解 + RL 跟踪（原文报告约 14 天收敛） | 物理结构清晰，正常感知下可泛化 | 感知退化时 MPC 易给出不可行 foothold；在 12–20 cm 网格踏石与窄梁成功率 <20% |

## 工程实践

1. **先核对里程计与建图栈是否过关**：若实机里程计漂移大或深度遮挡严重，直接上经典 2.5D 建图 + AME-1 会被地图滞后污染；此时应优先评估 AME-2 式不确定性加权在线映射，或改走 WM-LOCO / PIE 式单阶段深度直接闭环。
2. **用对照基线剥离奖励塑形假象**：在稀疏踏石/沟槽任务上，务必保留「同奖励但去掉注意力/世界模型通路」的匹配 PPO 基线（如 AME-1 的 C2/C3 消融或 WM-LOCO 的匹配 PPO），确认收益来自表征与落足选择而非奖励调参。
3. **保留注意力或显式估计的可视化诊断**：使用 AME 时在真机/仿真中导出 MHA 权重热图核查踩空或踩偏案例；使用 PIE 时优先检查显式速度与高度图解码误差。
4. **注意双足与四足边界**：在人形平台上（如 GR-1 / TRON1 / G1），需结合支撑多边形、摆动腿干涉与双足交替约束，不可直接照搬四足的高程扫描窗口尺寸与动作频率假设。

## 局限

- **2.5D 高程表征天花板**：AME / AME-2 均建立在 2.5D 高程图之上，无法原生表达悬垂障碍、顶棚或强 3D 约束穿行场景。
- **官方代码可得性差异**：AME-1（仅 Zenodo 实验数据公开，另有非官方社区复现 `SII-FUSC/AME_Locomotion`）与 AME-2（另有非官方 `Kitjesen/ame2`）官方完整训练源码均未公开；工程复现需自行补齐环境或核对社区版本。
- **跨基准数值不可直接横比**：各论文使用的平台（ANYmal-D、GR-1、TRON1、G1、Lite3）、传感器与地形生成分布不同，上表成功率仅在其各自原文协议内成立。

## 结论

稀疏落脚地形的控制选型本质上是**「建图可信度 vs 落足可解释性 vs 训练/部署复杂度」**的三元权衡。

- **有稳定高程建图且重可解释落脚选点**：选 **AME / AME-2**；其中跨地形/遮挡场景优先采用 **AME-2** 的全局+局部 query 与带不确定性在线映射思路。
- **无高程地图、追求单路深度轻量端到端部署**：稀疏踏石/沟壑优先对照 **WM-LOCO**（RSSM 共训），通用跑酷与低算力嵌入式板卡优先评估 **PIE**（单阶段显隐式估计）。
- **验证阶段先做消融隔离**：将 Attention 热图可视化与同奖励非注意力基线作为上线前的必查门禁。

## 关联页面

- [Attention 落足点优化](../methods/attention-foot-placement.md) — 方法总览与管线定义
- [AME（arXiv:2506.09588）](../entities/paper-ame-attention-based-map-encoding.md) — 两阶段 PPO + 保分辨率 CNN + 本体 MHA 原始论文页
- [AME-2（arXiv:2601.08485）](../entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) — 全局特征与 PWTA 神经映射扩展
- [WM-LOCO（arXiv:2609.02542）](../entities/paper-wm-loco.md) — 无显式地图的 RSSM+PPO 稀疏落脚行走路线
- [PIE 感知一阶段鲁棒行走](../methods/pie-perceptive-locomotion.md) — 单阶段显隐式视觉跑酷对照
- [落足点规划（Footstep Planning）](../concepts/footstep-planning.md) — 模型派落足规划与混合方法背景
- [楼梯与障碍感知移动](../tasks/stair-obstacle-perceptive-locomotion.md) — 任务定义与评测场景
- [感知越障纵深路线](../../roadmap/depth-perceptive-locomotion.md) — Stage 1–3 学习路径
- [人形 RL 运动控制方法汇总](../overview/humanoid-rl-motion-control-methods.md) — 飞书 Know-How 方法定位

## 参考来源

- [AME（arXiv:2506.09588）原文归档](../../sources/papers/ame_arxiv_2506_09588.md) — Science Robotics 10(105) eadv3604 全文核对
- [AME-2（arXiv:2601.08485）原文归档](../../sources/papers/humanoid_pnb_ame-2-agile-and-generalized-legged-locomotion-vi.md) — arXiv:2601.08485v3 全文核对
- [飞书 Humanoid Motion Control Know-How 归档](../../sources/papers/humanoid_motion_control_know_how.md) — 感知行走三条课程路线对照
- [WM-LOCO（arXiv:2609.02542）归档](../../sources/papers/wm_loco_arxiv_2609_02542.md) — RSSM + PPO 稀疏落脚实验口径
- [PIE（arXiv:2408.13740）归档](../../sources/papers/pie_arxiv_2408_13740.md) — 单阶段显隐式视觉跑酷参考

## 推荐继续阅读

- 先从 [感知越障纵深路线](../../roadmap/depth-perceptive-locomotion.md) 梳理盲走、高度图与深度视觉的演进顺序，再对照 [AME](../entities/paper-ame-attention-based-map-encoding.md) 与 [AME-2](../entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) 的消融细节。
