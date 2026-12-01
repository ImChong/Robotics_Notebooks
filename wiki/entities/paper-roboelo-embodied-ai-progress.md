---
type: entity
tags: [paper, benchmark, evaluation, manipulation, vla, wam, nus, mit]
status: complete
updated: 2026-12-01
arxiv: "2611.37509"
project_id: roboelo-embodied-ai-progress
project: https://lalayang123456-ctrl.github.io/roboelo-web/
original: ../../sources/papers/roboelo_arxiv_2611_37509.md
sources:
- ../../sources/papers/roboelo_arxiv_2611_37509.md
- ../../sources/sites/roboelo.md
related:
- ../methods/embodied-agent-benchmarking.md
- ../tasks/bimanual-manipulation.md
summary: 从四个仿真操作基准的逐任务记录拟合统一 Elo 刻度，估计策略能力和任务难度，并测量跨基准预测误差与饱和速度。
---

# RoboElo：具身智能进步了多少？ / How Much Has Embodied AI Progressed? A Meta-Analysis on Robot Manipulation Benchmarks vs. VLA, WAM, and LLM Agents

## 一句话定义

RoboElo 用在多个仿真基准上评过的共同策略搭桥，把策略能力和任务难度放在同一 Elo 刻度上，再判断哪些任务仍能区分前沿策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IRT | Item Response Theory | 题目反应理论，联合估计被测能力与题目难度 |
| MAP | Maximum A Posteriori | 带先验的后验众数估计 |
| MAE | Mean Absolute Error | 本文用于比较隐藏榜单的平均得分预测误差 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| WAM | World-Action Model | 联合建模世界变化和动作的模型 |
| CI | Confidence Interval | 置信区间，本论文多用任务重采样估计 |

## 为什么重要

一套已近满分的基准可能看不出新版策略的提升；更难的榜单也会因多数结果贴底而难以区分模型。这篇元分析不直接比较不同榜单的百分数，而用共同策略连接尺度，并显式提醒读者哪些跨榜推断薄弱。

| 项目 | 内容 |
|---|---|
| 机构 | 新加坡国立大学先进机器人中心、新加坡–麻省理工研究与技术联盟（SMART）M3S、麻省理工学院集体智能中心及斯隆管理学院 |
| 资料范围 | 44 个代表性策略、212 个评测用例、395,092 次尝试；数据截至 2026-11-16 |
| 基准 | LIBERO、SimplerEnv（单臂）；RoboTwin 2.0、RoboDojo 仿真赛道（双臂） |
| 跨榜联结 | 25 个策略测过至少两个基准，其中 13 个横跨单臂和双臂 |
| 试验来源 | 74% 公开榜单、3% 公开论文、23% 作者按官方协议复跑 |

## 核心原理

```mermaid
flowchart LR
  records["公开榜单、论文表与作者复跑"] --> cells["按策略与任务记录尝试数和总得分"]
  shared["同一基础策略跨榜结果提供联结"] --> fit["带先验的逐任务 Rasch 模型"]
  cells --> fit
  fit --> anchor["对齐设定锚点并设置共同零点"]
  anchor --> ratings["通用能力、设定偏移与任务难度"]
  ratings --> trends["历史趋势与基准饱和分析"]
  cells --> hidden["整组隐藏某策略在一个基准上的结果"]
  hidden --> refit["从剩余记录重新拟合与预测"]
  refit --> verify["用隐藏真值检验预测误差"]
```

- **观测与任务：** 单元格保留试验数与得分之和，不把 50 次与 150 次的均分当作等量证据。RoboTwin 2.0 只计成功与否；其余三个基准按已有记录给未完成试验部分进度分。同一任务的 clean 和 randomized 版本是不同用例。
- **拟合与解释：** 差值为「策略通用能力 μ + 当前设定偏移 γ − 任务难度 β」；以 400 Elo 对应 10 倍优势比（odds ratio）的尺度做 logistic 映射，差值为零时预期得分 50%。有部分分时，这是预期得分换算出来的优势比，不是完整完成概率。
- **锚点与不确定性：** 联合拟合使用高斯先验与 L-BFGS-B，随后约定锚点策略在各设定的平均偏移为零、参考面板平均通用能力为 1500 Elo。锚点约定不会改变已拟合的预测；置信区间来自按设定重采样任务，而非将所有试验种子视为独立。

## 源码运行时序图

**不适用。** 截至 2026-12-01，[官方项目页](https://lalayang123456-ctrl.github.io/roboelo-web/)的 Code 按钮仍禁用。页面及其图表资源可读，但未核验到作者发布的拟合、划分与重采样实现或完整输入矩阵，不能把展示前端当作论文复现入口。

## 实验结果与对比

| 问题 | 论文结果 | 如何读 |
|---|---|---|
| 隐藏一个基准能否预测？ | 61 个策略–基准留出对，平均得分 MAE 6.8 个百分点；任务均值基线 11.9，Rosetta 式榜单均分模型 6.4 | 逐任务建模的增量主要是每道任务的难度及得分预测，不是最低的整榜均分误差 |
| 策略进步有多快？ | 44 个策略约 +171 Elo/年（95% CI 116–238），约 8.5 个月优势比翻倍；作者的纪录前沿分段拟合约从 +69 升至 +727 Elo/年 | WALL-OSS-1.0-lite 与 RT-1 的通用能力差 500 Elo，约 18 倍优势比，不是成功率乘 18；设定偏移会影响具体任务的比较 |
| 基准如何饱和？ | 判据是最佳策略在至少 90% 任务上的**预期得分**达到 50%；RoboDojo 在该样本中为 44% 的任务，其他三个基准已达阈值 | 难榜在发布后约 7–21 个月达到该阈值。2027 年 9 月是沿近期前沿斜率并假定未来策略在 RoboDojo 上零偏移的外推（95% CI：2027 年 4 月至 2028 年 1 月） |
| 哪类任务还有区分度？ | RoboDojo 开放任务组中位难度为 2782 Elo；69 对任务中，随机化版本均被拟合为更难 | 随机化对 RoboTwin 2.0 的中位影响为 +424 Elo；不能推广到任意扰动或真机 |

## 结论

统一刻度适合问「哪些任务还分得出差异」，不能替代同协议复测。

- 新榜单保留一批能力范围不同的共同策略，并公布逐任务、逐设定成绩和试验数。
- 做版本回归时继续保留旧任务；另设难度梯度、随机场景与开放任务，专门区分前沿能力。
- 查阅排名同时看设定偏移、区间和部分分口径；单臂与双臂之间优先查留出表现，再决定是否直接比较。
- 真机采购或部署验收要单做真机对照，不用仿真刻度或增长预测代替。

## 工程实践

1. 对齐本体、任务条件、checkpoint 和动作块重规划步长；同时记模拟器版本、渲染设置与复位种子。附录 G 的例子：同一个 π0 在 LIBERO 每 5 步重规划与执行满 50 步动作块时，成功率分别是 71.2% 与 65.9%。
2. 留出时遮掉同一策略在**整个目标基准**上的观测，而不是随机遮掉几个任务，避免把榜内插值当成跨榜预测。
3. 把完整成功与部分进度分分开保存。选任务时报告难度分布、预计得分位于中段的任务比例和置信区间，而不只展示一条总分线。

## 局限与风险

- 样本是代表性策略而非全量；各榜专用微调的变体被视作同一基础策略。OpenVLA-OFT 的 LIBERO 留出例中，预测均分 58.3%，实际 97.2%；LIBERO 单独预测双臂 RoboTwin 2.0 也弱于任务均值基线。
- 三个纳入拟合的 LLM Agent 只来自 RoboDojo 的固定 harness，不能推出 VLA、WAM 和 LLM Agent 的普适范式优劣。图 1 中缺少逐任务结果的 Anthropic 汇总分是参考标记，未进拟合或趋势线。
- 四个基准的数据均为仿真。RoboDojo 真机赛道未合入刻度；近期斜率来自短窗口，换时间窗口预测日期会移动。

## 关联页面

- [具身评测基准选择闭环](../queries/embodied-eval-benchmark-selection-loop.md)：需要实测时，按目标选用仿真回归或真机评测协议，而不是直接移植 Elo 名次。

- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md) · [双臂操作](../tasks/bimanual-manipulation.md)
- [RoboDojo](./robodojo.md) · [RoboTwin](./robotwin.md) · [SIMPLER](./paper-simplerenv-real2sim-eval.md)
- [具身模型测评纵深 Stage 6](../../roadmap/depth-embodied-eval.md#stage-6-评测工程化榜单治理与进阶方向)

## 参考来源

- [论文全文核对：arXiv:2611.37509v1](../../sources/papers/roboelo_arxiv_2611_37509.md)
- [项目网页及发布状态核查](../../sources/sites/roboelo.md)

## 推荐继续阅读

- [论文全文与附录](https://arxiv.org/pdf/2611.37509v1)：附录 D 的跨榜留出及附录 G 的设置敏感性最适合评测工程选型。
- [RoboElo 交互图](https://lalayang123456-ctrl.github.io/roboelo-web/)：查任务难度和策略通用能力在同一图上的位置。
