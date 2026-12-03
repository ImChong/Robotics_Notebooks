---
type: overview
status: complete
updated: 2026-12-03
tags: [data-collection, data-curation, imitation-learning, evaluation]
summary: "Voxel51 署名综述把机器人训练数据预算拆成场景覆盖、关键动作质量、失败恢复和目标任务上的数据收益，而不是用总时长预测成功率。"
original:
  - ../../sources/blogs/voxel51_robot_policy_training_data_2026-11-04.md
sources:
  - ../../sources/blogs/voxel51_robot_policy_training_data_2026-11-04.md
related:
  - ./embodied-data-collection-to-flywheel-album.md
  - ../concepts/robot-data-supervision-signal-types.md
  - ../methods/dagger.md
  - ../entities/paper-abc-scalable-behavior-cloning.md
  - ../entities/paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md
---

# 机器人策略到底需要多少数据？ / How Much Data Does Your Robot Policy Actually Need?

## 一句话定义

这是 Mohamad Louai Shehab 在 Voxel51 发布的综述：用 **留出任务的闭环成功率** 决定下一批该补什么数据，而不是把小时数当作策略能力。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文里的含义 |
|---|---|---|
| BC | Behavior Cloning | 从演示回归动作 |
| DAgger | Dataset Aggregation | 在现有策略实际到达的状态上补专家标签 |
| OXE | Open X-Embodiment | 用于跨数据集选择的机器人演示集合 |
| VLA | Vision-Language-Action | 视觉、语言条件下预测机器人动作的策略 |

## 为什么重要

同样十小时，可能只是在一个工位重复成功轨迹，也可能补齐新布局和机器人自己容易卡住的接触状态。前者增加样本，后者才可能改变部署时的失败分布。总时长是成本账，不是验收指标。

## 核心原理

| 要回答的问题 | 看什么 | 不能由此直接得出什么 |
|---|---|---|
| 是否覆盖目标部署？ | 分场景、物体、初始位姿、操作者做覆盖统计；以视觉及状态/动作嵌入找空洞和重复 | 聚类更分散不保证策略成功 |
| 关键动作是否有可学的监督？ | 按抓取、交接、插入和恢复等阶段检查动作一致性、轨迹多样性、关键段帧数 | 同一目标下无条件混入多种相冲突动作不必然有利 |
| 哪些片段帮到当前任务？ | 用目标演示的代理指标或策略回合估计数据影响，再在留出场景做等预算验证 | 换任务、模型或基座后，排序未必仍成立 |

文章将六条经验放在一个采数闭环里理解：扩展环境/物体/任务覆盖；把操作者与设备纳入元数据；把关键接触段采清楚；按目标任务选样；用人工接管覆盖策略会犯错的状态；用已有工程系统在实际运行中持续采样，而不是从零堆演示。

```mermaid
flowchart TD
  A["冻结目标任务、成功判据和留出场景"] --> B["运行基线并标注失败阶段"]
  B --> C{"失败集中在哪里？"}
  C -->|覆盖不足| D["补场景、物体或初始状态"]
  C -->|接触动作不一致| E["补有明确动作标准的关键段"]
  C -->|策略偏离后不会恢复| F["复采失败附近的人工接管片段"]
  D --> G["等预算筛选与训练"]
  E --> G
  F --> G
  G --> H["在同一留出协议做闭环复测"]
  H --> B
```

## 证据与边界

- **重复示范会饱和，但不是固定配额。** [Lin 等](https://arxiv.org/abs/2410.18647) 研究的是指定单任务的环境、物体泛化；作者给出的约 50 条是每个环境–对象组合的经验设置，不是每项任务的通用起步线。
- **离线曲线不等于部署曲线。** [EgoScale](../entities/paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md) 的规模曲线首先描述第一视角人类数据的验证损失；Voxel51 重绘的 [ABC 图 8](https://arxiv.org/abs/2606.27375) 在 16 个检查点上给出验证损失与严格真机成功率相关系数约 −0.04。两者的训练数据、目标和切分不同，不能拼成统一曲线，也不意味着离线诊断没有用。
- **人工接管比“再采成功示范”多覆盖一类状态。** [Dream Machines §2.9](https://dream-machines.eu/blog/pi05-fine-tuning) 的单项工厂任务中，240 个采集回合有 212 个发生接管。按片段保留共 1.7 小时训练数据，常规测试 28%→88%，多样箱位 11%→48%。这是两个测试条件，不是普适收益。
- **筛选不只看画面。** [DataMIL](https://arxiv.org/html/2505.09603v2) 与文章引用的 CUPID 分别从目标代理损失和策略 rollout 估计数据影响。一个实用对照是固定样本量、基座和训练预算，比较目标导向筛选与随机筛选。

## 工程实践

先按任务阶段统计失败，再把新数据预算给最常见且可纠正的失败。记录场景、操作者、动作接口、接管起止、是否完成和部署延迟；报告分场景成功数与试验总数，单独列人工介入和恢复。不要让同一批采集片段同时用于挑数据和报告最终成功率。此流程是落地建议，不是本文发布的软件运行说明。

## 局限与风险

汇总案例混合了仿真、真机实验及行业部署观察，不能把不同论文的百分点直接排序。干预数据也依赖安全的接管机制和一致的动作标签。仿真可用于筛选假设，摩擦、滑移和材料形变等误差仍需在目标硬件复测。

## 关联页面

- [具身数据从采集到飞轮](./embodied-data-collection-to-flywheel-album.md)
- [机器人数据的监督信号类型](../concepts/robot-data-supervision-signal-types.md)
- [DAgger](../methods/dagger.md)
- [ABC 行为克隆](../entities/paper-abc-scalable-behavior-cloning.md)

## 参考来源

- [Voxel51 文章原文与证据索引](../../sources/blogs/voxel51_robot_policy_training_data_2026-11-04.md)
- [Lin 等：机器人操作的模仿学习数据规模规律](https://arxiv.org/abs/2410.18647)
- [Dream Machines：π0.5 制造任务对照](https://dream-machines.eu/blog/pi05-fine-tuning)

## 推荐继续阅读

- [DataMIL 的目标导向数据筛选](https://arxiv.org/abs/2505.09603)
- [机器人操作任务](../tasks/manipulation.md)
