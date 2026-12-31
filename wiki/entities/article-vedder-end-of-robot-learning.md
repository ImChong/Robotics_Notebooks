---
type: entity
project_id: vedder-end-of-robot-learning
project: https://vedder.io/misc/end_of_robot_learning.html
tags: [article, commentary, robotics, imitation-learning, reinforcement-learning, sim2real]
status: complete
updated: 2026-11-30
summary: "Kyle Vedder 从语言模型训练类比出发，主张用大规模模仿预训练加传统物理仿真中的强化学习后训练；这是研究路线判断，不是三种路线已被同条件实验排出优劣。"
original: ../../sources/blogs/vedder_end_of_robot_learning.md
sources:
  - ../../sources/blogs/vedder_end_of_robot_learning.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/imitation-learning.md
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/generative-world-models.md
  - ./paper-real2worlds2real.md
  - ./article-paxton-is-robot-learning-over.md
  - ../../roadmap/depth-real2sim.md
---

# 机器人学习的终结与最后一项研究议程 / The End of Robot Learning and The Last Research Agenda

## 一句话定义

Kyle Vedder 的研究观点：用大规模模仿学习得到通用基座，用真机数据构建或校准传统物理仿真，在其中以可验证结果做强化学习后训练，再回真机验证。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IL | Imitation Learning | 从示范或动作标签学习策略 |
| RL | Reinforcement Learning | 从与环境交互的回报学习策略 |
| DAgger | Dataset Aggregation | 收集当前策略访问状态下的专家动作并迭代聚合数据 |
| GRPO | Group Relative Policy Optimization | 用一组候选轨迹的相对结果构造策略更新信号 |
| VLA | Vision-Language-Action Model | 由视觉和语言等观测生成机器人动作 |

## 为什么重要

与其问仿真视频是否好看，不如问能不能低成本重复试验、恢复同一初态，并得到会迁移到真机的奖励信号。对接触丰富或长程任务，重新摆放物体和人工接管也消耗时间；只统计成功采集的轨迹时长会低估总成本。

## 核心论点

1. **先让基座偶尔成功。** 作者把语言模型历史概括为广覆盖的模仿预训练、精选示范和结果可验证的强化后训练。少量监督与难度课程先造出有效探索起点；这一类比不是对所有模型训练栈的实证归纳。
2. **轨迹级奖励不消除信用分配。** 在作者的二值终局示例中，一条完整轨迹只有稀疏结果。同任务下多次采样有助于相对比较，但并不告诉模型哪个具体动作造成成功。真机的复位、人工和值守成本使直接照搬这一采样方式困难。
3. **作者押注传统物理仿真。** 传统引擎可以显式建模和干预接触，但精度取决于场景资产、材质、摩擦、控制和传感器标定。编程智能体辅助编写环境及修正参数是作者预测，需要留出的真机数据独立检验，不能用代理自评替代。

## 流程总览

这张图概括作者倡议及工程上的验收回路，不是已发布系统架构。

```mermaid
flowchart TD
  R["真机示范与失败日志"] --> P["模仿预训练及任务暖启动"]
  R --> S["用真实观测构建或校准物理仿真"]
  P --> T["可重复初态及可验收奖励下的 RL 后训练"]
  S --> T
  T --> V["在留出真机任务上验证成功率和风险"]
  V -->|"定位迁移误差"| S
```

## 三条路线如何取舍

| 训练环境 | 可利用的优势 | 要实际验收的风险 |
|---|---|---|
| 真机 | 观测真实接触、时延和失败 | 稀缺数据、复位、磨损与安全约束；不能只算策略运行分钟 |
| 学习型仿真 | 易从数据生成多样视觉和交互 | 必须检查动作反事实、接触先后和物体状态一致性；视觉真实并不证明动力学正确 |
| 传统物理仿真 | 可显式干预、并行滚动和复位 | 精细接触和域差并未自动解决；把资产、系统辨识、回放差异和维护成本计入 |

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- 固定基座、任务、起始状态分布和成功判据，对照仅示范、有仿真后训练及可行的真机后训练；记清人工复位工时、试验预算与真机留出结果。
- 学习型仿真与物理引擎都用同一套接触前静止、接触后响应和失败恢复案例检查；真机要保留安全中止条件。
- 仿真改动由回放与实测误差触发。接触力应用中，电机电流至多是需标定的代理，不是末端六维力的通用替代。

## 局限与风险

观点文没有提供跨方案同预算评测，也没有证成通用可靠性、必然赢家或行业时间表。1X 图注示例不能推出所有学习型仿真失效；Google 团队的内部投掷演示不能证明仿真修正可普遍全自动化。RialTo 和联合训练提供不同机制下的局部证据。无文章配套可运行实现，源码运行时序图不适用。

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)：探索、回报与信用分配。
- [模仿学习](../methods/imitation-learning.md)：示范预训练与闭环纠错采集。
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：给仿真、辨识和真机验收划分职责。
- [生成式世界模型](../methods/generative-world-models.md)：区分视觉生成与可干预的动力学模型。
- [Real2Worlds2Real](./paper-real2worlds2real.md)：把真实视频转成仿真场景并在限定操作任务评价，供对照。
- [Chris Paxton：机器人学习走到头了吗？](./article-paxton-is-robot-learning-over.md)：直接回应本文「最后一项研究议程」判断，补全数据、传感、硬件与高成功率评测瓶颈。
- [Real2Sim 纵深路线 Stage 5](../../roadmap/depth-real2sim.md)：像素模型与物理孪生的选型。

## 参考来源

- [作者原文及核对记录](../../sources/blogs/vedder_end_of_robot_learning.md)

## 推荐继续阅读

- [作者原文](https://vedder.io/misc/end_of_robot_learning.html)
- [RialTo](https://real-to-sim-to-real.github.io/RialTo/)：物理孪生和仿真 RL 迁移的案例。
- [Sim-and-Real Co-Training](https://co-training.github.io/)：不用把联合示范训练误读成 RL。
