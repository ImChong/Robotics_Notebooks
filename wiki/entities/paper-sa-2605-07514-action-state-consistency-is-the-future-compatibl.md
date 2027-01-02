---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2605.07514"
venue: "arXiv 2025"
summary: "Diagnoses dynamic consistency in world action models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2605_07514_action-state-consistency-is-the-future-c.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2605-07514-action-state-consistency-is-the-future-compatibl_arxiv_2605_07514.md
original:
  - ../../sources/papers/sa-2605-07514-action-state-consistency-is-the-future-compatibl_arxiv_2605_07514.md
authors:
  - "Bo-Kai Ruan"
  - "Teng-Fang Hsiao"
  - "Ling Lo"
  - "Hong-Han Shuai"
---

# Action-State Consistency

**Action-State Consistency: Is the Future Compatible? Diagnosing Dynamic Consistency in World Action Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 276/571** 篇，分组 **812 Manipulation**。

> 署名核对（2027-01-02）：[arXiv:2605.07514v1 作者元数据](https://arxiv.org/abs/2605.07514v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Diagnoses dynamic consistency in world action models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Diagnoses dynamic consistency in world action models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["观测 o0:t + 本体状态 qt + 任务指令 G"] --> B["WAM 采样 N 个候选分支<br/>每支含预测动作与预测未来观测"]
    B --> C["对 N 个预测未来取均值<br/>得到共识未来"]
    C --> D["逐分支计算一致性分数<br/>exp(-α·MSE)，MSE 在 VAE 解码前的隐空间"]
    D --> E["winner-takes-all：取分数最高分支"]
    E --> F["执行该分支的预测动作"]
    B -.->|"诊断/上界：Consistency-Exploring"| G["各分支在环境中执行<br/>用真实观测与预测观测算一致性"]
    G -.-> E
```

图依据：论文 §2（一致性定义，式 3）、§4.1–4.2 / Fig. 6（Consistency-Exploring 与 Consistency-Consensus 两种 best-of-N 选择）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 276/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2605.07514> |

## 核心机制（归纳）

论文比较预测与执行后的潜变量，并提出通过预测候选之间的共识来选择动作。

## 评测与指标

离线诊断在 VAE 解码前比较预测和执行后观测的潜变量 MSE。在线共识对预测未来取均值，选择距离均值最近的候选分支。N=8 时 RoboCasa 成功率 66.6%→67.3%，RoboTwin 2.0 Easy 为 90.2%→93.0%。按任务筛选的一致性对齐子集 AUC 为 0.77/0.88。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

测得的一致性受真实运动幅度影响，候选共识仍可在两套仿真任务上改善结果。

- 把低运动和停滞失败单列。
- 报告候选数与采样的端到端成本。
- 保留整个获选动作分支，核查动作旋转表示。

## 原文核对

通读第 1–6 节、表 1–2 与附录 A–K，包括逐任务 ROC、两种筛选算法和背景塌缩样例。

[论文 PDF](https://arxiv.org/pdf/2605.07514v1) · [原文归档](../../sources/papers/sa-2605-07514-action-state-consistency-is-the-future-compatibl_arxiv_2605_07514.md)

## 源码运行时序图

**待核对**。原文链接的 Cosmos Policy 与 LingBot-VA 分别是实验基座或对照。没有核验到作者的候选筛选与未来一致性评估入口。

> 核对依据（2026-12-09）：<https://arxiv.org/abs/2605.07514v1>、<https://github.com/nvlabs/cosmos-policy>、<https://github.com/robbyant/lingbot-va>。

## 工程实践

低动态的失败片段易出现虚高一致性。附录 F 的直接动作加权两项均弱于保留一条候选，实验的低墙钟开销依赖并行 GPU，真机无法重置时仅能采用预测共识路径。

## 常见误区与局限

低运动背景可使失败轨迹得到较高一致性。需要重置环境的探索式选择只作为仿真对照。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2605-07514-action-state-consistency-is-the-future-compatibl_arxiv_2605_07514.md)
- [`sources/papers/sun_awesome_wm_2605_07514_action-state-consistency-is-the-future-c.md`](../../sources/papers/sun_awesome_wm_2605_07514_action-state-consistency-is-the-future-c.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2605.07514>
- [arXiv PDF](https://arxiv.org/pdf/2605.07514)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 WAM 与一致性定义、§3 一致性刻画、§4 一致性引导的测试时选择、§5 实验设置与结果

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2605.07514)
