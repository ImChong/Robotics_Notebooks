---
type: entity
project_id: event2reward
tags:
  - paper
  - policy-learning
  - vla
status: complete
updated: 2027-01-02
arxiv: "2610.39212"
project: https://niejunnan25.github.io/Event2Reward/
code: https://github.com/niejunnan25/Event2Reward
related:
  - ../methods/reinforcement-learning.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../overview/embodied-station-2026-10-30-28-papers-technology-map.md
original:
  - ../../sources/papers/next-inbound-health-20261212-208.md
sources:
  - ../../sources/papers/next-inbound-health-20261212-208.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-26_30.md
  - ../../sources/papers/event2reward_arxiv_2610_39212.md
  - ../../sources/repos/event2reward.md
  - ../../sources/sites/event2reward.md
  - ../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md
summary: "Event2Reward（arXiv:2610.39212）：机器人探索时会停滞甚至倒退，把示范时间当作进度容易奖励错误动作。"
authors:
  - "Junnan Nie"
  - "Zitian Fan"
  - "Jiachen Zhang"
  - "Junyi Lao"
  - "Likui Zhang"
  - "Chenghao Liu"
  - "Xiaoyang Lu"
  - "Yunbo Wang"
  - "Yixue Zhang"
  - "Linbo Zhai"
  - "Jiayi Li"
  - "Mengzhe Wang"
  - "Xichang Wu"
  - "Bin Wang"
  - "Chang Liu"
  - "Tianle Zhang"
  - "Songfang Huang"
---

# Event2Reward（arXiv:2610.39212）

**Event2Reward**（*Event2Reward: Learning Robotic Rewards from Progress Relations*，[arXiv:2610.39212](https://arxiv.org/abs/2610.39212)，[项目页](https://niejunnan25.github.io/Event2Reward/)，[代码](https://github.com/niejunnan25/Event2Reward)）来自 [具身智能小站 2026-10-30 盘点](../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md)，属「奖励学习与 VLA 策略」组。

> 署名核对（2027-01-02）：[arXiv:2610.39212v1 作者元数据](https://arxiv.org/abs/2610.39212v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**机器人探索时会停滞甚至倒退，把示范时间当作进度容易奖励错误动作。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Event2Reward | Event2Reward: Learning Robotic Rewards from Progress Relations | 本文方法 / 基准的简称 |

## 为什么重要

- 让奖励分清进步、停滞与倒退。Event2Reward 用成功示范锚定进度尺度，再用失败与次优轨迹中的局部关系校正变化方向，为强化学习提供更可信的稠密奖励。
- 开源结论：**已开源**（步骤 2.5，2026-10-30）。仓库可达（git ls-remote）。项目页 HTTP 200。
- 同期同组工作见 [进度奖励、接触监督与规划验证：具身智能小站 10-30 期 28 篇阅读坐标](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.39212](https://arxiv.org/abs/2610.39212) |
| **开源** | **已开源** |
| **要点** | 机器人探索时会停滞甚至倒退，把示范时间当作进度容易奖励错误动作。 |
| **文内指标** | 公众号转述：三项精密插入真机任务、30 分钟训练后平均成功率 60.0%，对比 Robometer 为 37.8%（每任务每条件三次训练，每个检查点评估二十回合）；新增的是对停滞、倒退和恢复事件的局部进度关系监督，无需为次优轨迹逐帧指定绝对进度。 |

## 源码运行时序图

以下为按仓库入口（`niejunnan25/Event2Reward`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as niejunnan25/Event2Reward
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Event2Reward 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号转述：三项精密插入真机任务、30 分钟训练后平均成功率 60.0%，对比 Robometer 为 37.8%（每任务每条件三次训练，每个检查点评估二十回合）；新增的是对停滞、倒退和恢复事件的局部进度关系监督，无需为次优轨迹逐帧指定绝对进度。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [进度奖励、接触监督与规划验证：具身智能小站 10-30 期 28 篇阅读坐标](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**让奖励分清进步、停滞与倒退：三项精密插入真机任务、30 分钟训练后平均成功率 60.0%，对比 Robometer 为 37.8%（每任务每条件三次训练，每个检查点评估二十回合）；新增的是对停滞、倒退和恢复事件的局部进度关系监督，无需为次优轨迹逐帧指定绝对进度。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。项目页 HTTP 200。
2. 核心机制：机器人探索时会停滞甚至倒退，把示范时间当作进度容易奖励错误动作。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

验收进度模型时同时报告次序判断和动态范围，再与固定交互预算的下游策略成功率分开。

## 局限与风险

关系满足率在 46 条未恢复回退轨迹上评估，不是完整任务成功率。

### 原文核对：证据与适用边界

表 1 联合监督的关系满足率为 54.47%、预测范围为 0.5097；只用关系时分别是 58.86%、0.0021，较高的关系指标可伴随预测近似常数。

关系满足率在 46 条未恢复回退轨迹上评估，不是完整任务成功率。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [embodied-station-2026-10-30-28-papers-technology-map](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next-inbound-health-20261212-208.md)

- [event2reward_arxiv_2610_39212.md](../../sources/papers/event2reward_arxiv_2610_39212.md)
- [wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md](../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md)
- [arXiv:2610.39212](https://arxiv.org/abs/2610.39212)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.39212)
- [项目页](https://niejunnan25.github.io/Event2Reward/)
- [https://github.com/niejunnan25/Event2Reward](https://github.com/niejunnan25/Event2Reward)
