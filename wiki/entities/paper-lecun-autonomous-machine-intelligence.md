---
type: entity
project_id: lecun-autonomous-machine-intelligence
openreview: "BZ5a1r-kVsf"
venue: "OpenReview Position Paper 2022"
tags: [paper, jepa, world-models, self-supervised-learning, meta, nyu]
status: complete
updated: 2026-12-25
summary: "LeCun 2022 立场论文：从自监督潜空间预测、层级 JEPA、内部代价与滚动规划构造可配置认知架构；属于理论提案而非训练完成的机器人系统。"
related:
  - ./paper-sa-2301-08243-i-jepa-self-supervised-learning-from-images-with.md
  - ./paper-vjepa.md
  - ./paper-vjepa2.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../concepts/latent-imagination.md
original:
  - ../../sources/papers/lecun_autonomous_machine_intelligence_2022.md
sources:
  - ../../sources/papers/lecun_autonomous_machine_intelligence_2022.md
---

# A Path Towards Autonomous Machine Intelligence（LeCun 2022）

## 一句话定义

自主智能体应通过观看和交互学习可预测的抽象世界表示，再以任务代价选择行动；本文给出 JEPA、H-JEPA 和认知模块的理论设计，而非交付完整系统。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint-Embedding Predictive Architecture | 在联合表示空间预测 |
| H-JEPA | Hierarchical Joint-Embedding Predictive Architecture | 在不同抽象层和时间尺度预测 |
| EBM | Energy-Based Model | 以能量表示兼容程度 |
| MPC | Model Predictive Control | 滚动预测与优化 |
| SSL | Self-Supervised Learning | 由观测内在关系产生监督 |

## 为什么重要

它把机器人控制中早已存在的 MPC 与自监督表征、非对比防坍缩及分层规划接在一起。与单纯追求像素生成精度不同，世界表示应保留行动所需信息。

## 核心原理

| 项 | 内容 |
|---|---|
| 作者 | Yann LeCun |
| 机构 | 纽约大学（NYU）；元宇宙人工智能研究院（Meta FAIR） |
| 文献 | OpenReview 立场论文 v0.9.2（2022-06-27） |
| 实验 | 本文为理论提案，无系统训练或机器人实验 |
| 源码 | 未发布对应完整架构 |

图2 的配置器根据任务调节各模块；感知编码当前状态；Actor 提出动作；世界模型预测后果并可读写短时记忆；固定内部成本加可训练 critic 评估状态。Mode-1 直接策略反应，Mode-2 对候选动作进行多步预测，优化总能量、执行动作首段、再规划。

```mermaid
flowchart LR
  Obs["传感观测"] --> Enc["感知状态编码"]
  Config["任务配置器"] --> Enc
  Config --> Act["Actor 候选动作"]
  Config --> Cost["内部成本和 critic"]
  Enc --> Act
  Enc --> WM["世界模型 / H-JEPA"]
  Act --> WM
  WM <--> Mem["短时记忆"]
  WM --> Cost
  Cost --> Opt["候选动作优化"]
  Opt --> Act
  Opt --> Exec["执行首个或少量动作"]
  Exec --> Obs
  Opt --> Dist["摊销推断 / 策略学习"]
  Dist --> Act
```

JEPA 的能量为目标表示与预测表示的距离：给定 x、y，编码得到 s_x、s_y，预测器以 s_x 与潜变量 z 为条件预测 s_y。论文讨论通过编码不变性以及有限 z 表达多种合理未来，避免把不可预测的微观量强行逐像素生成。非对比训练通过保持输入信息、提高表示可预测性并限制 z 的信息量防止坍塌。H-JEPA 以高层粗粒度状态指导长期目标、低层状态指导短时动作。

## 源码运行时序图

不适用：理论架构未配套可执行官方实现。图中模块及优化环依据原文图2–5、12、15–17，是概念流程，不代表已部署生物或机器人系统。

## 实验与评测

立场论文没有 benchmark。第8节将 H-JEPA 的训练方式、配置器、短期记忆实施、多模态不确定性搜索放在开放问题中；不能把随后研究的 I-JEPA、V-JEPA 或 LeWM 结果倒填为 2022 年实验。

## 与其他工作对比

与传统 MPC 相同点是搜索候选动作和滚动执行；差异是状态表示、可学习世界模型和 critic 的角色。后续 I-JEPA / V-JEPA 的掩码预测可视作表示学习实例而不是整套 H-JEPA 认知架构的直接实现。

## 结论

- 将表示学习、动作条件预测、代价和动作选择分别验收。
- Mode-2 与反应策略可互补，但推理耗时、策略蒸馏和闭环验证仍需实测。
- H-JEPA 的多时间尺度是提案；后续静态遮挡预测不等于已完成层级控制。
- 作者对神经系统和机器常识的类比是研究假说。

## 工程实践

机器人可用相同初始状态检验候选动作是否在 latent 中产生合理不同的结果，再检查 cost 排名与实际任务成功的一致性；不能只以 latent error 代替动力学和闭环验证。

## 局限与风险

OpenReview 直链下载受验证页限制，但以同版本作者原稿镜像补足全文阅读并对照原始索引。理论没有规定统一配置器实现、可执行 H-JEPA 或完整控制接口。

## 关联页面

- [I-JEPA](./paper-sa-2301-08243-i-jepa-self-supervised-learning-from-images-with.md)
- [V-JEPA](./paper-vjepa.md)
- [V-JEPA 2](./paper-vjepa2.md)
- [生成式世界模型与预测边界](../methods/generative-world-models.md)
- [基于模型的强化学习](../methods/model-based-rl.md)
- [潜空间想象](../concepts/latent-imagination.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [2022 作者立场原稿与核对记录](../../sources/papers/lecun_autonomous_machine_intelligence_2022.md)

## 推荐继续阅读

- [OpenReview 原始论文](https://openreview.net/pdf?id=BZ5a1r-kVsf)
- [原作者对该论文的介绍](https://www.linkedin.com/posts/yann-lecun_my-positionvisionproposal-paper-is-finally-activity-6947257092785278976-9AE7)
