---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, meta]
status: complete
updated: 2026-12-11
venue: "2021 · NeurIPS"
code: https://github.com/ahmed-touati/controllable_agent
summary: "FB 嵌入统一表示，面对不同 reward 推导策略；为 BFM「先学可迁移结构」打底。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-01-forward-backward-representation.md
sources:
  - ../../sources/papers/bfm_awesome_learning_one_representation_neurips_2021.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_learning_one_representation_neurips_2021.md
---

# Learning One Representation to Optimize All Rewards

**Learning One Representation to Optimize All Rewards** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 05/41** 篇，归类为 **01 Forward-backward 表征**（2021 · NeurIPS）。

## 一句话定义

FB 嵌入统一表示，面对不同 reward 推导策略；为 BFM「先学可迁移结构」打底。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- FB 嵌入统一表示，面对不同 reward 推导策略；为 BFM「先学可迁移结构」打底。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **01 Forward-backward 表征**（#05/41）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 05/41 |
| 分组 | 01 Forward-backward 表征 |
| 出处 | 2021 · NeurIPS |
| 论文 | <https://proceedings.neurips.cc/paper_files/paper/2021/file/003dd617c12d444ff9c80f717c3fa982-Paper.pdf> |
- **代码/项目：** <https://github.com/ahmed-touati/controllable_agent>

## 核心机制（归纳）

### 1）策展导读要点

在无监督或多任务 RL 中学习 **forward-backward（FB）** 或 successor 结构，把异构任务压进可调用的身体潜空间。

### 2）策展导读要点

上层通过 **目标姿态、奖励向量或 latent prompt** 在潜空间中检索/组合行为，而非为每个技能单独训练策略。

### 3）策展导读要点

与单技能 motion tracking 对照：BFM 关心 **覆盖面与可组合性**，不只单一参考跟踪成功率。

### 方法流程图

```mermaid
flowchart LR
    A["无监督 RL 数据收集"] --> B["学习统一 FB 嵌入表示"]
    C["任意指定 Reward 向量 / 目标"] --> D["由表示直接推导对应控制策略"]
    B --> D
    D --> E["跨任务零样本策略执行"]
```

## 结论

**这篇是 BFM 的地基而非终点：它主张先学一个能对任意 reward 推导策略的表示，把「每个任务训一个策略」换成「在潜空间里检索行为」。**

- 机制核心是 **forward-backward（FB）/ successor 结构**：异构任务被压进同一可调用的身体潜空间，上层用目标姿态、奖励向量或 latent prompt 检索与组合，而非逐技能重训。
- 评价口径随之改变：BFM 关心**覆盖面与可组合性**，而不是单一参考跟踪的成功率——这是它与单技能 motion tracking 的分野。
- 本页是清单索引策展编译，机制归纳之外的量化 benchmark、消融与实机指标须回到 NeurIPS 2021 原文 PDF 与 `controllable_agent` 项目页。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. BFM-Zero 类工作不是「更大动作数据集」本身，而是 **潜空间可被 prompt 检索** 的身体接口。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as continuous_main.py / atari_main.py
    participant W as ContinuousWorld / 环境采样器
    participant F as FBAgent / DQNAgent
    U->>W: 初始化连续控制或 Atari 测试环境并采样离策略状态转移
    W->>F: 送入 (s, a, s_next, g) 学习前向表示 F(s,a,z) 与后向测度 B(s_next)
    F-->>U: 对任意下游奖励函数直接求解线性投影 z_R 并零样本实例化策略
```
上述时序依据 `ahmed-touati/controllable_agent` 官方仓库 `continuous_main.py` 与 `atari_main.py`。

## 与其他工作的对比

| 对比维度 | FB Representation（本文，NeurIPS 2021） | [Successor States #06](./paper-bfm-06-successor-states.md) | [FB-AW #03](./paper-bfm-03-fb-aw.md) | 单任务 RL / [DIAYN #30](./paper-bfm-30-diayn.md) |
|---|---|---|---|---|
| **数学与表示核心** | 用后继测度有限秩近似 $M \approx F^\top B$ 统一表达任意奖励策略 | 把未来状态分布本身立为可复用控制表示的理论底座 | 在 FB 框架内引入自回归特征与优势加权以细化潜空间可控性 | 单任务最大化特定奖励，或纯内在多样性探索（不带后继线性奖励推断） |
| **推理与调用方式** | 给定任意奖励 $r$ 计算 $z=\mathbb{E}[B(s)r(s)]$、$Q=F^\top z$ 零样本出策略 | 目标状态 / 后继特征空间条件化 | 更细粒度的潜空间 prompt 与优势筛选 | 需为新奖励重新优化策略或下游另训技能选择器 |
| **定位边界** | BFM「先学可迁移结构」路线奠基工作（含连续控制与 Atari 验证） | 侧重目标条件价值与未来状态分布理论奠基 | 面向连续控制细粒度精确控制 | 不直接提供可跨奖励组合的统一 BFM 潜空间 |

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 先学习共享行为表示，再按不同回报推导控制策略，需区分任务条件与交互数据。
- [Value-based Reinforcement Learning（基于值函数的强化学习）](../methods/value-based-reinforcement-learning.md) — 未来状态表示与任务价值相联系，可对照价值估计的职责，而非为每个回报单独重学全部结构。

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 原始 source：[bfm_awesome_learning_one_representation_neurips_2021.md](../../sources/papers/bfm_awesome_learning_one_representation_neurips_2021.md)

## 参考来源

- [bfm_awesome_learning_one_representation_neurips_2021.md](../../sources/papers/bfm_awesome_learning_one_representation_neurips_2021.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://proceedings.neurips.cc/paper_files/paper/2021/file/003dd617c12d444ff9c80f717c3fa982-Paper.pdf>

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
