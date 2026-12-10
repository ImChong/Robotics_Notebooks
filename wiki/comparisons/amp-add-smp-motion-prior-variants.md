---
type: comparison
tags: [amp, motion-prior, rl, humanoid, imitation-learning, comparison]
status: complete
updated: 2026-12-10
summary: "AMP / ADD / SMP 三种对抗式运动先验变体：判别器形式、多目标解耦与模块化 reward model 的选型对比；旁注 ADP / CMP / PFM-HR。"
sources:
  - ../../sources/papers/amp.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
  - ../../sources/papers/adp_arxiv_2607_03454.md
  - ../../sources/papers/pfm_hr_arxiv_2608_03227.md
related:
  - ../methods/amp-reward.md
  - ../methods/add.md
  - ../methods/smp.md
  - ../methods/deepmimic.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../entities/paper-adp.md
  - ../entities/paper-cmp.md
  - ../entities/paper-pfm-hr.md
original: ../../sources/papers/amp.md
---

# AMP vs ADD vs SMP：运动先验变体对比

**背景**：在人形 RL 中，显式 tracking 奖励容易带来「能完成任务但不像人」的步态。[AMP](../methods/amp-reward.md) 用判别器学习参考动作分布；社区在此基础上演化出 [ADD](../methods/add.md)（对抗差分、减轻多目标手调）与 [SMP](../methods/smp.md)（可复用 motion prior reward model）。三者共享「用对抗信号约束风格」的哲学，但在**目标解耦、工程模块化与调参成本**上取舍不同。

> **一句话区分**：AMP 是「标准判别器先验」；ADD 是「用差分对抗减轻 reward 纠缠」；SMP 是「把先验拆成独立可插拔模块」。

---

## 一句话定义

**AMP vs ADD vs SMP：运动先验变体对比**：AMP / ADD / SMP 三种对抗式运动先验变体：判别器形式、多目标解耦与模块化 reward model 的选型对比；旁注 ADP / CMP / PFM-HR。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| ADD | Adversarial Differential Discriminator | 差分判别、减少碎片化 reward 的 AMP 演进 |
| SMP | Score-Matching Motion Prior | 可复用的 score-matching 运动先验模块 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |

## 为什么重要

- 为AMP vs ADD vs SMP：运动先验变体对比研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心维度对比

| 维度 | **AMP** | **ADD** | **SMP** |
|------|---------|---------|---------|
| **核心机制** | 判别器区分参考 vs 策略 rollout | 对抗**差分**信号，弱化与任务 reward 的手动平衡 | 运动先验拆为独立 reward model |
| **典型输入** | 状态（+ 可选历史）片段 | 与 AMP 类似，强调差分构造 | 参考库 + 策略特征 |
| **与任务 reward** | 常需仔细调 style/task 权重 | 设计上减轻多目标耦合 | 模块化叠加，便于 ablation |
| **实现复杂度** | 中（判别器 + PPO） | 中高（差分对抗结构） | 中高（reward model 管线） |
| **调参痛点** | style 权重、判别器容量 | 差分项与任务项边界 | reward model 训练稳定性 |
| **最佳场景** | 通用自然步态、行走舞蹈 | 多任务 reward 已很复杂 | 需要频繁换 prior / 做模块实验 |

---

## 什么时候选哪一个

```mermaid
flowchart TD
  Q["需要自然人形动作先验（RL 训练期）"] --> D{"主要痛点是什么?"}
  D -->|"快速接入基线<br/>单任务/简单奖励"| A["AMP<br/>标准对抗判别器 + PPO"]
  D -->|"任务奖励多<br/>style 权重难调"| B["ADD<br/>差分对抗信号减轻奖励耦合"]
  D -->|"实验矩阵需频繁<br/>替换/复用先验"| C["SMP<br/>独立可插拔 reward model"]
  A -.->|"侧重抗扰动态窗"| ADP["旁注: ADP"]
  A -.->|"异构参考上下文错配"| CMP["旁注: CMP 软重权适配"]
```

**选 AMP**：已有成熟 AMP 基线（如 MimicKit / ProtoMotions），需要最快接入「自然风格」约束。

**选 ADD**：任务 reward 项很多（速度、平衡、接触、末端），不想再手工调一大组 style 权重。

**选 SMP**：实验矩阵要求**频繁替换或组合** motion prior，希望 prior 与 policy 训练解耦。G1 + mjlab 工程入口见 [SMP on G1（mjlab 复现）](../entities/smp-g1-mjlab.md)（与 [AMP_mjlab](../entities/amp-mjlab.md) 对照）。

**旁注 · ADP**：若目标是 **抗扰恢复** 而非风格自然度，看 [ADP](../entities/paper-adp.md)（动力学特征时间窗先验，非本表三列运动学变体）。

**旁注 · CMP**：若已有 AMP/SMP 基线、痛点是**异构参考与当前任务上下文不匹配**（而非换判别器形式），看 [CMP](../entities/paper-cmp.md)（相关度软重权 + 残差适配器，不另开 skill 空间；行走 clip ×100 时 AMP −11.5%、CMP-AMP −2.8%；代码截至 2026-08-18 未列 URL）。

**旁注 · PFM-HR / PDF-HR**：若痛点是**高动态跟踪样本效率**、且已有 ADD/BeyondMimic 骨干，可旁挂冻结**姿态几何先验**而非改判别器形式——[PFM-HR](../entities/paper-pfm-hr.md)（Flow Matching + PGS 评关节差分；代码 Coming Soon）相对 [PDF-HR](../entities/paper-notebook-pdf-hr.md)（单姿态距离场）更强调姿态转移几何；与 SMP 同属「冻结可复用先验」轴，但训练数据只需无序姿态。

---

## 常见误判

1. **三者可互换**：实现细节与超参尺度不同，不能直接复制 AMP 权重到 ADD/SMP。
2. **有 prior 就不需要 tracking**：复杂动作仍建议保留适度 tracking 或终止条件，prior 只修分布不保证任务。
3. **判别器越大越好**：过大判别器会导致 mode collapse 或策略梯度噪声放大。

---

## 核心机制

AMP / ADD / SMP 三种对抗式运动先验变体：判别器形式、多目标解耦与模块化 reward model 的选型对比；旁注 ADP / CMP / PFM-HR。

## 结论

- **默认起点**：[AMP](../methods/amp-reward.md)
- **多目标 reward 已臃肿** → 评估 [ADD](../methods/add.md)
- **需要模块化 prior 实验** → 评估 [SMP](../methods/smp.md)

完整栈内位置见 [人形运动跟踪方法选型指南](../queries/humanoid-motion-tracking-method-selection.md)。

---

## 参考来源

- [AMP 论文摘要](../../sources/papers/amp.md)
- [具身智能研究室：人形 AMP 先验综述](../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md)
- [ADP（arXiv:2607.03454）](../../sources/papers/adp_arxiv_2607_03454.md) — 动力学特征对抗先验（旁注对照）
- [CMP（arXiv:2608.03234）](../../sources/papers/cmp_arxiv_2608_03234.md) — 上下文条件适配（旁注对照）
- [PFM-HR（arXiv:2608.03227）](../../sources/papers/pfm_hr_arxiv_2608_03227.md) — 冻结姿态 Flow Matching 先验（旁注对照）

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [AMP & HumanX](../methods/amp-reward.md)
- [ADD](../methods/add.md)
- [SMP](../methods/smp.md)
- [SMP on G1（mjlab）](../entities/smp-g1-mjlab.md)
- [ADP 对抗动力学先验](../entities/paper-adp.md)
- [CMP 上下文感知运动先验](../entities/paper-cmp.md)
- [PFM-HR](../entities/paper-pfm-hr.md)
- [DeepMimic](../methods/deepmimic.md)
- [人形运动跟踪方法选型](../queries/humanoid-motion-tracking-method-selection.md)
- [人形 AMP 先验综述](../overview/humanoid-amp-motion-prior-survey.md)

## 推荐继续阅读

- [amp-reward](../methods/amp-reward.md)
- [add](../methods/add.md)
