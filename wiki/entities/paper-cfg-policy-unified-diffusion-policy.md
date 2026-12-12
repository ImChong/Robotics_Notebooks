---
type: entity
project_id: cfg-policy-unified-diffusion-policy
tags:
  - paper
  - diffusion-policy
  - classifier-free-guidance
  - reinforcement-learning
status: complete
updated: 2026-12-12
arxiv: "2610.14936"
project: https://zhy-liu.github.io/cfg-policy-page
related:
  - ../methods/diffusion-policy.md
  - ../methods/reinforcement-learning.md
  - ../concepts/diffusion-model.md
  - ../overview/embodied-station-2026-10-14-41-papers-technology-map.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-183.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-183.md
  - ../../sources/papers/cfg_policy_unified_diffusion_policy_arxiv_2610_14936.md
  - ../../sources/sites/cfg-policy-unified-diffusion-policy.md
  - ../../sources/blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md
summary: "CFG-Policy（arXiv:2610.14936）：把探索与利用拆成两条生成分支，采样时组合分数/速度场，以减少 RL 微调中的行为多样性损失。"
---

# CFG-Policy（arXiv:2610.14936）

**CFG-Policy**（*CFG-Policy: Unified Diffusion Policy Learning Framework via Classifier-free Guidance*，[arXiv:2610.14936](https://arxiv.org/abs/2610.14936)，[项目页](https://zhy-liu.github.io/cfg-policy-page)）来自 [具身智能小站 2026-10-14 盘点](../../sources/blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md)，属「VLA 与动作生成」组。

## 一句话定义

**把探索与利用拆成两条生成分支，采样时组合分数/速度场，以减少 RL 微调中的行为多样性损失。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CFG | Classifier-Free Guidance | 无分类器引导 |
| DP | Diffusion Policy | 扩散策略 |
| RL | Reinforcement Learning | 强化学习 |

## 为什么重要

- 扩散策略 RL 微调常坍缩多样性；CFG 式组合可在采样期调节。
- 开源结论：**待发布**（步骤 2.5，2026-10-14）。项目页含「coming soon」字样，入库日未列代码仓库。
- 同期同组工作见 [流式动作块与世界模型记忆：具身智能小站 10-14 期 41 篇阅读坐标](../overview/embodied-station-2026-10-14-41-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
  S["当前观测 s，同一中间样本 x_t"] --> A["分支 A：生成场 v_A"]
  S --> B["分支 B：生成场 v_B"]
  A --> C["采样期组合生成场<br/>v_w = (1-w)·v_A + w·v_B"]
  B --> C
  C --> D["组合策略 π_w 采样动作"]
  D --> E{"应用场景"}
  E -->|"在线 RL"| F["冻结探索策略 π_E，训练利用策略 π_X<br/>π_w 作行为策略采集数据<br/>critic 与 π_X 沿用基础 RL 算法目标"]
  E -->|"RL 后训练"| G["冻结预训练策略 π_X⁰，训练转向策略 π_E^θ<br/>梯度不经过 π_X⁰，只更新 π_E^θ"]
  F --> H["评测：w=1，仅执行 π_X"]
  G --> I["推理：冻结基策略 + 转向策略 + 引导系数 w"]
  C -.-> J["自适应组合：在 Dpath(w)≥δ 约束下<br/>按 critic 值代理更新全局 w"]
```

图依据：论文 §3.1–3.4 / Fig.2、Algo.1–2（附录 A.1）

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.14936](https://arxiv.org/abs/2610.14936) |
| **开源** | **待发布** |
| **要点** | 在线与离线转在线设置冻结的分支不同。 |
| **文内指标** | 以原文为准。 |

## 源码运行时序图

**不适用（待发布）** — 项目页含「coming soon」字样，入库日未列代码仓库。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 以原文为准。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [流式动作块与世界模型记忆：具身智能小站 10-14 期 41 篇阅读坐标](../overview/embodied-station-2026-10-14-41-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**扩散策略 RL 微调可借 CFG 把探索/利用分离为可调旋钮。**

1. 开源边界：**待发布** — 项目页含「coming soon」字样，入库日未列代码仓库。
2. 核心机制：在线与离线转在线设置冻结的分支不同。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

冻结兼容 backbone 后单测自适应探索和能力保留。

## 局限与风险

方法适用限于兼容的生成式强化学习主干与评测设置。

### 原文核对：证据与适用边界

表 1 的勾、三角与叉是探索、解耦和能力保留的支持分类，非各方法实验成功率。

方法适用限于兼容的生成式强化学习主干与评测设置。

## 关联页面

- [diffusion-policy](../methods/diffusion-policy.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [diffusion-model](../concepts/diffusion-model.md)
- [embodied-station-2026-10-14-41-papers-technology-map](../overview/embodied-station-2026-10-14-41-papers-technology-map.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-183.md)

- [cfg_policy_unified_diffusion_policy_arxiv_2610_14936.md](../../sources/papers/cfg_policy_unified_diffusion_policy_arxiv_2610_14936.md)
- [wechat_embodied_station_41_papers_streamingwam_2026-10-14.md](../../sources/blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md)
- [arXiv:2610.14936](https://arxiv.org/abs/2610.14936)
- [arXiv PDF](https://arxiv.org/pdf/2610.14936)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1–3.4）、附录 A.1 算法细节；§4 实验仅略读

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.14936)
- [项目页](https://zhy-liu.github.io/cfg-policy-page)
