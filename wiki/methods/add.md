---
type: method
tags: [gan, discriminator, artifacts, xbpeng, paper, humanoid, amp, motion-prior, adversarial-imitation, sfu, nvidia, sony, siggraph]
status: complete
updated: 2026-12-10
venue: SIGGRAPH 2024
related:
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../entities/protomotions.md
  - ./amp-reward.md
  - ./smp.md
  - ../entities/mimickit.md
  - ../entities/paper-pfm-hr.md
sources:
  - ../../sources/papers/add.md
  - ../../sources/papers/humanoid_amp_survey_02_physics_based_motion_imitation_with_adversarial.md
  - ../../sources/papers/humanoid_amp_survey_19_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
  - ../../sources/papers/pfm_hr_arxiv_2608_03227.md
summary: "ADD (Adversarial Differential Discriminator) 通过微分判别器结构消除对抗模仿学习中的运动伪影，提升动作的物理真实感。"
original: ../../sources/papers/pfm_hr_arxiv_2608_03227.md
---

# ADD: 对抗性微分判别器

**Adversarial Differential Discriminator (ADD)** 是对 [amp-reward](amp-reward.md) 架构的重要改进，旨在解决生成动作中的物理不一致性。

## 一句话定义

**ADD: 对抗性微分判别器**：ADD (Adversarial Differential Discriminator) 通过微分判别器结构消除对抗模仿学习中的运动伪影，提升动作的物理真实感。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ADD | Adversarial Differential Discriminator | 差分判别、减少碎片化 reward 的 AMP 演进 |

## Survey 坐标（策展索引）

### 在 AMP 运动先验专题 19 篇中

| 字段 | 内容 |
|------|------|
| 编号 | 02/19 |
| 分组 | 01 分布约束与先验组件化 |
| 索引来源 | [具身智能研究室 · AMP 运动先验专题长文](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w) |

## 技术背景
在对抗模仿学习中，判别器通常直接观察代理的状态（如关节位置和速度）。然而，这种直接观察往往会导致判别器在处理静态姿态时过于宽松，从而产生如“滑步”（Foot Sliding）或“关节漂移”等运动伪影。

## 为什么重要

- 为ADD: 对抗性微分判别器研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心机制：微分判别

```mermaid
flowchart LR
  P["策略 rollout 轨迹"] --> D["计算状态时空差分 delta s<br/>(瞬时变化率 + 相对肢体位移)"]
  E["参考动作数据"] --> D
  D --> DIS["微分判别器 + Gradient Penalty"]
  DIS -->|"风格/物理差分奖励"| RL["PPO 策略更新 (抑制滑步与抖动)"]
```

ADD 的核心思想是将判别器的输入从绝对状态 $ 转变为状态的**时空差分** $\Delta s$。
- **时间差分**：捕捉动作的瞬时变化率，强制生成器在速度和加速度层面与参考数据对齐。
- **空间差分**：捕捉身体各部位之间的相对位移，确保肢体协调性。

## 主要技术路线
| 阶段 | 关键技术 | 目的 |
|------|---------|------|
| **特征提取** | Differential Encoding | 提取动作的差分特征，过滤低频位置噪声 |
| **对抗训练** | [接触动力学](../concepts/contact-dynamics.md) Minimax Optimization | 策略与微分判别器进行对抗，学习高频动作细节 |
| **正则化** | Gradient Penalty | 确保判别器梯度的稳定性，防止训练坍缩 |

## 优势与改进
- **消除伪影**：显著减少了物理模拟中常见的不自然抖动。
- **细节增强**：能够捕捉到人类动作中微小的、具有表现力的动态特征。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面
- [protomotions](../entities/protomotions.md) — 提供大规模并行训练支持。
- [amp-reward](amp-reward.md) — ADD 的基础框架。
- [smp](smp.md) — 另一种通过得分匹配解决稳定性的方案。
- [mimickit](../entities/mimickit.md) — ADD 的官方实现框架（集成于 [mimickit](../entities/mimickit.md) 与 [protomotions](../entities/protomotions.md)）。
- [PFM-HR](../entities/paper-pfm-hr.md) — 以 ADD 为跟踪骨干挂载的冻结姿态 Flow Matching 先验（PGS 调制跟踪奖励；arXiv:2608.03227）。

## 参考来源
- [pfm_hr_arxiv_2608_03227](../../sources/papers/pfm_hr_arxiv_2608_03227.md)
- [机器人论文阅读笔记：ADD](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/ADD_Adversarial_Differential_Discriminators/ADD_Adversarial_Differential_Discriminators.html)
- [sources/papers/add.md](../../sources/papers/add.md)
- Peng et al., *ADD: Adversarial Differential Discriminator for Physics-Based Character Control*, SIGGRAPH 2024.
- 原始抓取：[wechat_humanoid_amp_19_survey_2026-05-26.md](../../sources/raw/wechat_humanoid_amp_19_survey_2026-05-26.md)

## 推荐继续阅读

- [humanoid-amp-motion-prior-survey](../overview/humanoid-amp-motion-prior-survey.md)
- [humanoid-rl-motion-control-body-system-stack](../overview/humanoid-rl-motion-control-body-system-stack.md)
