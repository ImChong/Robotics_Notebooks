---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, meta]
status: complete
updated: 2027-01-02
arxiv: "2101.07123"
venue: "2021 · arXiv"
summary: "未来状态分布作为可复用控制表示的数学底座。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-01-forward-backward-representation.md
sources:
  - ../../sources/papers/bfm_awesome_successor_states_arxiv_2101_07123.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_successor_states_arxiv_2101_07123.md
authors:
  - "Léonard Blier"
  - "Corentin Tallec"
  - "Yann Ollivier"
---

# Learning Successor States and Goal-Dependent Values

**Learning Successor States and Goal-Dependent Values** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 06/41** 篇，归类为 **01 Forward-backward 表征**（2021 · arXiv）。

> 署名核对（2027-01-02）：[arXiv:2101.07123v1 作者元数据](https://arxiv.org/abs/2101.07123v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

未来状态分布作为可复用控制表示的数学底座。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 未来状态分布作为可复用控制表示的数学底座。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **01 Forward-backward 表征**（#06/41）。

## 流程总览

```mermaid
flowchart TD
    D["观测到的转移 s → s'（黑盒环境采样）<br/>+ 采样目标状态 s₂（通常来自同一分布）<br/>无需奖励信号"] --> M["学习双状态函数<br/>固定策略：后继状态算子 M(s, s₂)<br/>目标依赖：V / Q(s, a; 目标 s₂)"]
    M --> A1["前向 TD：M = Id + γPM"]
    M --> A2["后向 TD：M = Id + γMP"]
    M --> A3["二阶 Bellman–Newton：M ← 2M − M² + γMPM"]
    M --> FB["FB 表示：M(s₁, s₂) ≈ F(s₁)ᵀB(s₂)<br/>F 与 B 由上述 TD 更新学习"]
    A1 --> OUT
    A2 --> OUT
    A3 --> OUT
    FB --> OUT["得到的对象"]
    OUT --> V["给定奖励 R 后 V = M R<br/>（有限状态下，奖励到价值函数的线性映射）"]
    OUT --> P["§8：Q-learning 或策略梯度等方式<br/>学习价值函数与（目标依赖）策略"]
```

图依据：论文 §1 Overview of Results（贡献总结，对应 §3-§8、§6 FB 表示、§7 Bellman–Newton）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 06/41 |
| 分组 | 01 Forward-backward 表征 |
| 出处 | 2021 · arXiv |
| 论文 | <https://arxiv.org/pdf/2101.07123> |

## 核心机制（归纳）

### 1）策展导读要点

在无监督或多任务 RL 中学习 **forward-backward（FB）** 或 successor 结构，把异构任务压进可调用的身体潜空间。

### 2）策展导读要点

上层通过 **目标姿态、奖励向量或 latent prompt** 在潜空间中检索/组合行为，而非为每个技能单独训练策略。

### 3）策展导读要点

与单技能 motion tracking 对照：BFM 关心 **覆盖面与可组合性**，不只单一参考跟踪成功率。

## 结论

**这是 BFM 潜空间路线的数学底座条目：先把「未来状态分布」立成一种可复用的控制表示，之后的行为调用与目标条件检索才有落脚点。**

- 机制侧属 **01 Forward-backward 表征**：学 FB / successor 结构，把异构任务压进可调用的身体潜空间，再由目标姿态、奖励向量或 latent prompt 组合行为。
- 定位是 **理论底座（2021 · arXiv）而非人形系统论文**，本页只保留 survey 坐标（#06/41）与交叉引用，未列代码/项目。
- 边界：清单索引策展编译，量化 benchmark、消融与实机指标一律以原文 PDF 为准。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. BFM-Zero 类工作不是「更大动作数据集」本身，而是 **潜空间可被 prompt 检索** 的身体接口。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

| 对比维度 | Successor States（本文，#06/41） | [Learning One Representation #05](./paper-bfm-05-learning-one-representation.md)（FB） | [BFM-Zero](./paper-bfm-zero.md) / [MetaMotivo #02](./paper-bfm-02-metamotivo.md) | Goal-conditioned 轨迹跟踪 |
|---|---|---|---|---|
| **理论/系统定位** | 把未来状态分布形式化为可复用控制表示的理论底座 | 给出可对任意奖励零样本推策略的 FB 有限秩分解算法 | 将 FB 扩展至高维人形全身控制与实机部署（FB-CPR + DR） | 学习显式追踪指定关节/姿态目标或 MoCap 参考 |
| **表示对象** | 策略诱发的未来状态分布与 goal-dependent 价值 | $F(s,a)$ 与 $B(s')$ 双嵌入分解后继测度 | 人类动作数据对齐的人形全身潜空间 | 局部跟踪误差与运动先验 |
| **局限与分工** | 理论底座条目（2021 · arXiv），非直接部署人形系统的工程论文 | 在基础连续控制与 Atari 基准上验证 | 处理人形实机 Sim2Real 与抗扰（如 Unitree G1 / Booster T1） | 缺乏统一奖励线性推断的潜空间结构 |

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 后继状态表示描述长期交互结构，任务变化时仍需检查策略是否覆盖所需状态。
- [Value-based Reinforcement Learning（基于值函数的强化学习）](../methods/value-based-reinforcement-learning.md) — 目标条件价值与未来状态分布的联系是阅读背景，不把状态预测误差直接当成任务回报。

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 原始 source：[bfm_awesome_successor_states_arxiv_2101_07123.md](../../sources/papers/bfm_awesome_successor_states_arxiv_2101_07123.md)

## 参考来源

- [bfm_awesome_successor_states_arxiv_2101_07123.md](../../sources/papers/bfm_awesome_successor_states_arxiv_2101_07123.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://arxiv.org/pdf/2101.07123>
- [arXiv PDF](https://arxiv.org/pdf/2101.07123)：已通读 §1 概览与贡献总结；§3-§9 与附录的推导与证明未逐节通读（流程图只画 §1 明确写出的学习对象与更新式）

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
