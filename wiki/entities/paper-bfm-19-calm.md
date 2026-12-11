---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, nvidia]
status: complete
updated: 2026-12-11
venue: "2024 · SIGGRAPH"
code: https://github.com/NVlabs/CALM
summary: "可指挥 latent skill；BFM 前史：技能空间先于大基座。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-02-goal-conditioned-learning.md
  - ./paper-cmp.md
sources:
  - ../../sources/papers/bfm_awesome_calm_siggraph_2024.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_calm_siggraph_2024.md
---

# CALM

**CALM** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 19/41** 篇，归类为 **02 Goal-conditioned 学习**（2024 · SIGGRAPH）。

## 一句话定义

可指挥 latent skill；BFM 前史：技能空间先于大基座。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 可指挥 latent skill；BFM 前史：技能空间先于大基座。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **02 Goal-conditioned 学习**（#19/41）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 19/41 |
| 分组 | 02 Goal-conditioned 学习 |
| 出处 | 2024 · SIGGRAPH |
| 论文 | <https://research.nvidia.com/labs/par/calm/assets/SIGGRAPH2023_CALM.pdf> |
- **代码/项目：** <https://github.com/NVlabs/CALM>

## 核心机制（归纳）

### 1）策展导读要点

以 **goal / reference / command** 为条件训练全身跟踪或交互策略，扩展人形可执行动作库。

### 2）策展导读要点

数据侧常融合 MoCap、视频、遥操作与 HOI；控制侧强调 **抗扰、恢复与跨参考泛化**。

### 3）策展导读要点

在 BFM taxonomy 中回答「身体能覆盖多少目标条件技能」。

### 方法流程图

```mermaid
flowchart LR
    A["运动数据 (MoCap / 交互参考)"] --> B["构建可指挥 Latent Skill 技能空间"]
    C["上层 Goal / Command 条件指令"] --> D["在 Latent 空间调用全身控制策略"]
    B --> D
    D --> E["人形全身跟踪与交互执行"]
```

## 结论

**CALM 属于 BFM 的前史：它先把「latent skill 空间可以被上层指挥」做实，技能空间这一层因此出现在大基座之前。**

- 机制沿 **02 Goal-conditioned** 路线：以 goal / reference / command 为条件训练全身策略、扩展可执行动作库，上层通过 latent 指令调用而非逐技能单独训练。
- 它的价值定位在**接口**而不是规模——回答的是「身体能覆盖多少目标条件技能」，大规模预训练由后续 BFM 工作承接。
- 局限与同族一致：条件化跟踪不等于 unlimited skills，仍受数据分布、接触建模与实机 Sim2Real 约束。
- 本页为清单索引策展编译，机制细节与实验以 SIGGRAPH 原文 PDF 及 `NVlabs/CALM` 为准。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. Goal-conditioned 跟踪不等于 unlimited skills：仍受数据分布、接触建模与实机 Sim2Real 约束。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as calm/run.py
    participant R as rl_games.torch_runner.Runner
    participant A as calm/learning/calm_agent.py
    participant H as hrl_conditioned_agent.py
    U->>R: 解析任务/网络 YAML 启动 rl_games Runner
    R->>A: 第一阶段从动作编码器与 AMP 判别器学习连续潜空间低层技能
    A->>H: 冻结低层技能策略并接入条件化高层控制器完成下游任务
    H-->>U: 输出测试滚动轨迹与成功率日志
```
上述时序依据 `NVlabs/CALM` 仓库 `calm/run.py`、`calm/learning/calm_agent.py` 与 `hrl_conditioned_agent.py`。

## 与其他工作的对比

| 对比维度 | CALM（本文，SIGGRAPH 2024） | [ASE](../methods/ase.md)（对抗技能嵌入） | [AMP](./paper-amp-survey-01-amp.md)（单一判别器） | [BFM-Zero](./paper-bfm-zero.md) / [MetaMotivo #02](./paper-bfm-02-metamotivo.md) |
|---|---|---|---|---|
| **技能空间构造** | 条件化动作编码器把 MoCap 压为连续 latent skill 空间，并可由高层 HRL 策略直接指挥 | 无监督发现多样性技能嵌入，但缺乏显式动作序列语义对齐 | 学习状态转移分布匹配，无显式可检索潜技能接口 | 用 FB-CPR 结合大规模人类数据学统一零样本可调用行为基座 |
| **历史定位** | BFM 前史的关键桥梁：验证连续 latent skill 空间可作为上层接口 | 技能发现先驱，侧重多技能复用 | 经典风格正则底座，不支持条件检索特定技能 | 把技能空间扩展到大规模零样本与人形真机部署 |
| **代码入口** | `NVlabs/CALM`（含 `calm_agent.py` 与 `hrl_conditioned_agent.py`） | 经典 ASE/IsaacGym 栈 | 多框架标准化模块 | 面向人形与全身控制的新一代基座 |

## 关联页面

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 原始 source：[bfm_awesome_calm_siggraph_2024.md](../../sources/papers/bfm_awesome_calm_siggraph_2024.md)
- 对照：[CMP](./paper-cmp.md) — 不引入可指挥 latent，在原参考空间按任务上下文软重权 AMP/SMP
- [ASE: 对抗性技能嵌入](../methods/ase.md) — 对照对抗式技能嵌入与可指挥 latent 技能空间的表示思路。
- [Hierarchical Reinforcement Learning（分层强化学习，HRL）](../methods/hierarchical-reinforcement-learning.md) — 区分上层目标/技能选择和下层身体控制的时间尺度与职责。

## 参考来源

- [bfm_awesome_calm_siggraph_2024.md](../../sources/papers/bfm_awesome_calm_siggraph_2024.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://research.nvidia.com/labs/par/calm/assets/SIGGRAPH2023_CALM.pdf>

## 推荐继续阅读

- [机器人论文阅读笔记：CALM](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/CALM_Conditional_Adversarial_Latent_Models_for_Directable_Virtual_Characters/CALM_Conditional_Adversarial_Latent_Models_for_Directable_Virtual_Characters.html)
- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
