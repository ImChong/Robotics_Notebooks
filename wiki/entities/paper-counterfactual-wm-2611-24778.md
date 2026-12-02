---
type: entity
tags: [paper, world-model, robotics, evaluation, brown, nyu, ami-labs]
status: complete
updated: 2026-12-02
project_id: counterfactual-wm
arxiv: "2611.24778"
code: https://github.com/galilai-group/counterfactual-WM
original: ../../sources/papers/counterfactual_wm_arxiv_2611_24778.md
summary: 从一次已执行动作的观测结果中保留扰动残差，用同一 JEPA 估计改换动作的效果；在作用通道可分、动作受支持的系统中近似推断同一事件的反事实。
sources:
  - ../../sources/papers/counterfactual_wm_arxiv_2611_24778.md
  - ../../sources/repos/counterfactual-wm.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../concepts/world-action-models.md
  - ./paper-vjepa2.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# 反事实世界模型：用 JEPA 推断「如果刚才换个动作」 / Counterfactual World Models: JEPAs That Reason About “What If”

## 一句话定义

已看到一次动作的结果后，用真实后继减去该动作的模型预测，再把所得残差加到候选动作预测上，以估计**同一次扰动下**换动作的结果。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| JEPA | Joint Embedding Predictive Architecture | 预测下一时刻的表示，而非原始像素 |
| MAE | Masked Autoencoder | 论文复用的冻结视觉编码器之一 |
| CATE | Conditional Average Treatment Effect | 给定历史条件的平均动作效应，不等于某次事件的个体效应 |
| CEM | Cross-Entropy Method | 规划评测所用的候选动作搜索 |

## 为什么重要

普通动作条件模型可以估计「这类场景换动作平均会怎样」，但即使已知不同动作的完整边际分布，也不能推出哪些结果共享同一次水流、偏置或外力。论文增加的信息不是更多事实轨迹，而是**已经看到的结果**和**动作与扰动近似可分的结构假设**。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Randall Balestriero、Yann LeCun、Kerda Varaku（共同贡献） |
| 机构 | 布朗大学（Brown University）、纽约大学（New York University）、AMI Labs、独立研究者 |
| 论文 | [arXiv:2611.24778v1](https://arxiv.org/abs/2611.24778v1)，2026-11-18 |

## 核心原理

在同一历史上下文，以平方损失训练的事实预测器估计后继特征的条件均值。它分别查询事实动作与候选动作，取两者之差并加到观测后继。若控制输入与未观测扰动在所用输出坐标中可加，这个差不会随扰动改变，搬运是精确的；有平滑独立力通道且满足状态和可观测条件时，论文证明理想均值预测下的均方根绝对误差为 O(h²)，相对扰动方差的均方风险为 O(h²) 还需要扰动响应不退化。最坏情形下界匹配的是论文给定的物理假设和数据设定，并非任意系统都能达到此率。

```mermaid
flowchart LR
  obs["当前观测与可用历史"] --> enc["冻结编码器"]
  enc --> fact["事实动作预测"]
  enc --> alt["候选动作预测"]
  next["已执行动作的后继观测"] --> o["观测后继特征或物理读出"]
  fact --> delta["候选预测减事实预测"]
  alt --> delta
  o --> sum["在同一坐标系相加"]
  delta --> sum
  sum --> cf["同一扰动下的替代结果"]
```

式 6 在潜空间搬运；式 7 分别用已拟合的物理读出变换三项，再计算差与和。读出非线性时两者不可交换。用平方损失拟合观测条件均值不自动给出干预效应，仍需一致性、给定历史的条件可交换性以及候选动作位于事实数据支持范围内。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as README Quick Start
  participant W as WorldModel in cwm/model.py
  participant E as cwm.encoders
  participant P as HistoryPredictor
  participant D as 物理状态读出
  U->>W: encode 当前帧与已观测后继帧
  W->>E: 提取两帧冻结特征
  E-->>W: 当前特征和事实后继特征
  U->>W: counterfactual 输入特征与两类动作
  W->>P: predict 已执行动作和候选批次
  P-->>W: 两组后继特征预测
  W->>D: decode 观测后继与两组预测
  D-->>W: 物理坐标
  W-->>U: 观测坐标加候选与事实预测之差
```

此图核对的是单帧 Quick Start；原文另评估多帧历史。实验管线通过 `experiments/reproduce.py` 导航，分别生成事实数据与评估分支、编码、拟合、评价和出图。

## 实验结果与对比

| 设置 | 作者报告 | 怎么读 |
|---|---|---|
| HandReach、Ball-in-Cup、FetchReach、PassWater；每环境约 8k 事实回合 | 同一预测器不看已观测后继时反事实 R² 为 38.1–45.6%，在物理读出坐标搬运后为 85.6–95.7% | 不是成功率；对应论文预先规定、通过资格筛选的评估坐标 |
| BlueROV2 | MAE-B / DINOv2 系列在约 8k 回合为 70.7–74.2%，扩大事实数据至约 128k 后为约 90–94% | 不是换网络或添加反事实训练数据 |
| 同一事件事后规划 | CEM 选择能达到构造目标的动作，成功率 35–69%；知道真动力学但不看已观测后继的对照为 14–23% | 两者信息不同，且不等于实时独立新扰动下的滚动规划 |

## 结论

最有用的不是换一个更大的世界模型，而是检查已观察到的扰动能否迁移到候选动作对应的坐标和时刻。

- 先在能固定扰动重放的仿真中评估动作与扰动的交互比；理想均值下该比低于 1 才优于不看结果的最优均值预测。
- 对照同权重事实预测、只复制结果和随机打乱已观测结果，排除模型容量或复制导致的表面收益。
- 同事件重试单独计分；仅在扰动持续的验证条件下再报告后续闭环收益。

## 工程实践

1. 从可复现的单步或同事件重试切入；分开记录事实动作、后继帧、控制间隔和要估计的物理量。
2. 先评估冻结特征的状态与扰动读出，再核验候选动作覆盖；训练只用事实数据，测试才做共享扰动的配对分支。
3. [官方源码](../../sources/repos/counterfactual-wm.md) 提供 MIT 主体代码、模拟器与再生成命令；预训练权重和第三方资产另行遵守对应条款。此页未独立重训、部署或复测真机。

## 局限与风险

七个渲染模拟器包括诊断反例，不意味着七个都改善。Push-T 的块体接触切换、执行器增益故障、坐标折叠和像素边缘均可令残差搬运失效。只有单步后继观测时不能预知下一步独立新扰动；论文中跨步收益主要见于持续故障，独立扰动收益约为 −4 至 +6 个百分点。用真实后继做事后推理，不能替代没有后继信息的在线前馈规划；暂无本文真机证据。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：预测多个可能未来与固定同一扰动做事件级反事实是不同任务。
- [机器人操作任务](../tasks/manipulation.md)：接触模式切换正是残差搬运的关键反例。
- [V-JEPA 2 / 2-AC](./paper-vjepa2.md)：同为动作条件潜空间预测，后者比较的是目标规划能力。
- [WAM 纵深 Stage 1](../../roadmap/depth-wam.md#stage-1-世界模型与动力学基座)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 评估世界模型反事实残差搬运与同事件事后规划时，需区分固定扰动下的反事实 R² / 事后规划与无真实后继信息的在线前馈规划成功率。

## 参考来源

- [论文全文核对归档](../../sources/papers/counterfactual_wm_arxiv_2611_24778.md)
- [官方代码核对归档](../../sources/repos/counterfactual-wm.md)

## 推荐继续阅读

- [论文 §3–4 与附录 C/E](https://arxiv.org/html/2611.24778v1)
- [作者演示](https://huggingface.co/spaces/galilai-group/cwm_demo)
