---
type: entity
project_id: sae-lane-change-dqn-2022
doi: "10.4271/2022-01-0084"
venue: "SAE Technical Paper 2022-01-0084 / WCX"
tags: [autonomous-driving, dqn, reinforcement-learning, tongji]
status: draft
updated: 2026-12-04
summary: "SAE 2022-01-0084 研究 DQN 换道时机和目标车道，摘要称在 PreScan 训练并开展台架与实车测试；完整实验尚未核验。"
related:
  - ../methods/value-based-reinforcement-learning.md
  - ../methods/safe-rl.md
sources:
  - ../../sources/papers/sae_2022_01_0084_lane_change_dqn.md
original:
  - ../../sources/papers/sae_2022_01_0084_lane_change_dqn.md
---

# 基于深度 Q 网络的自动驾驶换道决策｜Lane Change Decision Algorithm Based on Deep Q Network for Autonomous Vehicles

## 一句话定义

这篇 SAE 论文用 DQN 选择换道时机和目标车道；本文仅记录出版社公开摘要，全文待核验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| DQN | Deep Q-Network | 用神经网络估计离散动作的价值 |
| SAE | SAE International | 论文出版机构 |
| WCX | World Congress Experience | 论文所属会议 |

## 为什么重要

摘要区分感知输入、战术决策和实车验证。即使报告开展过实车测试，也需要核对测试设置和数据才能判定对照强度，不能反推部署安全。

| 字段 | 核验结果 |
| --- | --- |
| 作者 | Xianhong Zhang、Xuyang Liu、Xiaoyun Li、Guangqiang Wu |
| 机构 | Science Applications International Corporation, Inc.、同济大学（SAE 页面列法） |
| 发表 | SAE 2022-01-0084；2022-03-29 |
| DOI | [10.4271/2022-01-0084](https://doi.org/10.4271/2022-01-0084) |

## 核心原理

只保留摘要明确描述的数据流，不推断观测向量、网络、动作编号和奖励系数。

```mermaid
flowchart LR
  scene["带随机因素的 PreScan 场景"] --> obs["处理后的感知输入"]
  obs --> dqn["深度 Q 网络换道决策"]
  reward["多目标奖励"] --> dqn
  dqn --> decision["换道时机与目标车道"]
```

## 评测与对比

出版方摘要提到与规则方法台架对照，以及高速公路实车测试。当前无法核验这些试验的样本数、路况、控制接口、失败率和定量收益。该论文的仿真入口是 PreScan；不能将 HighwayEnv 教程或 GTA V 论文作为本工作的实验细节。

## 结论

目前可确认研究问题、书目信息和摘要中的验证类型，不能给出量化工程结论。

- 拿到全文后先核验输入特征、动作定义及安全相关规则。
- 按场景分开抄录仿真、台架、实车的样本量和成功或失败指标。
- 若实车仅作演示，就不与规则台架对照合报。

## 工程实践

[SAE 官方全文入口](https://saemobilus.sae.org/papers/lane-change-decision-algorithm-based-deep-q-network-autonomous-vehicles-2022-01-0084#view)需有效订阅；也可从[授权交付页面](https://tech.jsae.or.jp/paperinfo/en/content/sae2022-01.023/)查阅。当前未找到官方可运行代码，源码时序图暂不适用。

### 源码运行时序图

**不适用**：论文受 SAE 付费墙限制（DOI `10.4271/2022-01-0084`），当前未能通读正文且未发现官方公开源码仓库；待获取完整论文并确认源码后补全。

## 局限与风险

摘要不是全文。缺失受控对照和实际道路条件时，不把作者的定性表述扩写成驾驶安全保证。

## 关联页面

- [基于值函数的强化学习](../methods/value-based-reinforcement-learning.md)：说明离散动作价值的一般机制。
- [安全强化学习](../methods/safe-rl.md)：区分奖励设计与可独立验收的安全约束。

## 参考来源

- [SAE 论文归档：仅摘要核验](../../sources/papers/sae_2022_01_0084_lane_change_dqn.md)

## 推荐继续阅读

- [SAE 出版方原文入口](https://saemobilus.sae.org/papers/lane-change-decision-algorithm-based-deep-q-network-autonomous-vehicles-2022-01-0084)
