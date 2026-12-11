---
type: entity
project_id: paw-reality-check
project: https://pokeandwiggle.com/blog/introducing-paw-10
tags: [poke-and-wiggle, robotics, evaluation, technical-blog]
status: complete
updated: 2026-12-01
summary: "Poke & Wiggle 以 FR3 Duo 上的可配对初始场景评估双臂策略，区分示范数量、空间泛化和真机故障。"
original:
  - ../../sources/blogs/paw-reality-check.md
sources:
  - ../../sources/blogs/paw-reality-check.md
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/ai-benchmark-evaluation.md
---
# Chapter 1: The Reality Check · PAW-GEN-10 真机评测

## 一句话定义

Poke & Wiggle 以 FR3 Duo 上的可配对初始场景评估双臂策略，区分示范数量、空间泛化和真机故障。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SR | Success Rate | 完成整项任务的回合比例 |
| VLA | Vision-Language-Action | 使用视觉与语言生成控制动作 |
| DiT | Diffusion Transformer | 文中从头训练的 DiT-Flow 策略所用架构家族 |
| CI | Confidence Interval | 文章对比例估计给出 Wilson 区间 |

## 为什么重要

同一模型换几个容易的起始场景，成功率就可能变得更高。该章的关键是**配对复位**：把不同模型放在同一组物体布局下，再逐回合比较，而不是仅对照不同演示片段。

## 核心原理

- 工位用两条 Franka FR3、两只 Robotiq 2F-85、腕部 D405 和头部 ZED Mini；四类能力覆盖基础操作、工具使用、精细操作和双臂协作。10 项都计入结果，首发有 5 项开放任务细则和数据浏览，另 5 项保留。
- 数据条件为 D10、D100、约 D300 条同任务示范，较大数据集包含较小数据集。四个模型与十项任务共 120 组训练；三个带星号的预训练模型是作者的目标域微调，不是官方原始检查点；DiT-Flow 从头训练。
- 名义位姿与训练布局一致，插值落在已示范布局之间，外推超出训练布局覆盖。D10 只见过 30 个名义布局中的 10 个，所以空间泛化正文表用 D100、D300 合并。该表报告完整任务 SR 30.7% → 25.6%，首子任务 80.5% → 73.3%；另一段首抓统计不与该表混用。
- 回合进度能定位小件首次抓取和后续抓取瓶颈；另统计碰撞反射或故障终止，四策略合计从 D10 的 14.6% 到 D300 的 8.9%。低故障比例不能脱离接近物体的机会解释。

```mermaid
flowchart LR
    A["同任务遥操作示范"] --> B["嵌套的 D10 / D100 / D300"]
    B --> C["训练各策略及固定检查点"]
    D["按布局组定义配对初始场景"] --> E["真实双臂逐回合复位"]
    C --> E
    E --> F["记录全任务、首子任务及故障"]
    F --> G["按样本数、布局和策略分析"]
```

## 工程实践

30 次是每个评测条件的初始样本量，不是普适的显著性阈值。预注册布局、复位容差、成功和超时判据，保留 `scene_id`、检查点和故障标签；重复布局时对差分做配对统计。先以 [具身 Agent 基准评测](../methods/embodied-agent-benchmarking.md) 和 [AI 基准评测](../methods/ai-benchmark-evaluation.md) 设计口径，再上真机。官方提供榜单及任务数据浏览；未找到与第 1 章完整实验同版本的一键运行源码，不把第三方模型代码当作作者评测实现。

### 源码运行时序图

**不适用**：Poke & Wiggle 双臂评估基准博客归纳，未发布对应开源评估脚本仓库。

## 局限与风险

原文在首发说明中把 14,400 写为总量、当日公开一半。当前文章对外推有“后续发布”文字也有单任务外推示例，学习曲线正文与嵌入图的部分汇总 SR 也不一致。不把样例当作全集，不强行合并两个口径。相似 D100/D300 布局主要检验更多重复的边际收益，不能回答增加不同位姿是否同样饱和；大角度样本不足也不能推出旋转不重要。

## 关联页面

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 在真机策略评测与复位协议层定位 PAW-GEN-10 配对初始场景评测。
- [具身 Agent 基准评测](../methods/embodied-agent-benchmarking.md)
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [第 2 章：真机复现基础设施](paw-agent-native-cern.md) · [第 3 章：代码技能对比](paw-agentic-robotics-fable.md)

## 参考来源

- [第 1 章官方原文与训练附录](../../sources/blogs/paw-reality-check.md)

## 推荐继续阅读

- [Poke & Wiggle 官方榜单与数据浏览](https://pokeandwiggle.com/leaderboard)
