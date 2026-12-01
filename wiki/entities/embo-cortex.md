---
type: entity
title: "Embo Cortex：35B 人形机器人长程移动操作模型"
project_id: embo-cortex
project: https://embo.com/cortex
tags: [humanoid, loco-manipulation, whole-body, foundation-policy, scaling, cloud-inference]
status: complete
updated: 2026-12-01
summary: "Embo 的首个 35B 稠密多模态 Transformer 在云端以 30 Hz 从视觉与其他机载观测生成姿态目标，交由 System 0 稳定执行。厂商在内部真机环境报告 40+ 项任务及平均成功率随训练算力提升，暂未给出可公开复现资产。"
original:
  - ../../sources/sites/embo-cortex.md
sources:
  - ../../sources/sites/embo-cortex.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/whole-body-motion-tracking.md
  - ../concepts/embodied-scaling-laws.md
  - ./helix-25.md
  - ../../roadmap/depth-loco-manipulation.md
---

# Embo Cortex：35B 人形机器人长程移动操作模型 | Embo Cortex: A 35B Model for Long-Horizon Humanoid Loco-Manipulation

## 一句话定义

**Cortex** 是 Embo 于 2026-11-30 发布的统一多模态模型：它将视觉与其他机载传感信息转为姿态目标，让人形机器人在低层平衡控制器配合下串起走动、抓放和开关柜门等操作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FLOPs | Floating-Point Operations | 发布方用于统计训练计算量的单位，不是推理速度 |
| Hz | Hertz | 每秒更新次数；30 Hz 是公告所述的云端推理频率 |
| WBC | Whole-Body Control | 全身控制；帮助理解模型姿态输出与稳定执行的分工，不代表厂商公开了控制器算法 |
| SR | Success Rate | 成功率，必须注明统计单位、分母与任务划分 |

## 为什么重要

- **模型直接对接全身执行。** 和只预测高层技能名称的系统不同，Cortex 输出的是给低层控制器的姿态目标。系统仍分层，35B 模型本身不是关节力矩环。
- **算力横轴对应真机结果。** Embo 把训练 FLOPs 与内部真机任务成功率相连，而不只报告离线损失。这个观察有方向性，复现与跨系统对比仍需要协议和原始结果。
- **恢复案例值得单独评测。** 掉落后重抓、外力推门后继续与无扰动的标准成功，应记成不同结果。

## 核心原理

预训练以互联网视频及其他数据为输入，从零训练统一模型；后训练用 Embo 自有人形车队的数据。公告将定制稀疏注意力、单步生成和云端实时推理联系起来，没有公开注意力掩码、动作预测损失、数据规模或网络服务配置。

```mermaid
flowchart LR
  video["互联网视频与其他预训练数据"] --> pre["从零预训练"]
  fleet["Embo 人形车队数据"] --> post["真机数据后训练"]
  pre --> post --> cortex["Cortex 35B · 云端 30 Hz"]
  obs["像素与其他机载传感观测"] --> cortex
  cortex --> pose["姿态目标"]
  pose --> control["System 0 · 平衡与执行"]
  control --> robot["人形机器人作用于环境"]
  robot --> obs
```

图据官方公开的训练和接口描述整理，并非代码调用图。官方机构介绍讨论了世界模型与想象训练方向，但不能据此补写 Cortex 版本的具体强化学习配方，也不能断言线上显式预测未来视频。

## 公开结果与口径

| 类别 | Embo 报告 | 应如何使用 |
|---|---|---|
| 单项技能 | 内部真机环境 40+ 项任务；多数 >100 次成功/小时，计入失败尝试耗时，部分最高约 700 | 是按任务算的成功完成吞吐，不是长程家务通过率，也不等于全部任务满分 |
| 长程组合 | 餐具取放及清洗收纳、走动除尘、冰箱取瓶再归位等分钟级演示 | 可以检查顺序、移动和物体状态交接；不是未见家庭的随机测试 |
| 训练扩展 | 同一内部任务集的平均成功率随训练 FLOPs 呈幂律趋势，观察范围 400 倍预算，最大模型 35B | 400 倍指算力跨度，不是成功率倍率。未披露足够拟合细节，不向区间外或新场景外推 |
| 扰动恢复 | 展示重抓倒下的瓶、碗被移位后的追抓、门被推动后的继续操作 | 定性案例；未披露随机扰动分布、每类结果或恢复时间统计 |

## 源码运行时序图

**不适用。** 截至核对日，公告未公开可检查的 Cortex 训练、推理或 System 0 实现。

## 工程实践

- 复核分层控制时分别记录策略输出间隔、传感到动作的端到端 P50/P95、超时比例与低层环频率。不能从 30 Hz 反推网络往返或关节控制时延。
- 如果搭建可比较评测，固定机器人、道具与场景随机化规则，分别记分钟级全任务无干预成功率、单项有效吞吐、扰动恢复率与恢复耗时。
- 云端控制的工程检查应包含延迟抖动、断连安全停机与恢复条件；这些是工程建议，不是官方已公布的功能。

## 局限与风险

**证据是厂商公告。** 未核实可下载的实现、权重、训练数据或标准化评测。公开演示不提供未见场景全量结果，不能用来证明跨家庭稳定泛化。“全球最大”是发布方表述，本文只记可归属的 35B 稠密参数规格。

## 关联页面

- [移动操作任务](../tasks/loco-manipulation.md)：行动与接触操作的时序耦合。
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)：区分姿态目标与执行器控制。
- [具身 Scaling Law](../concepts/embodied-scaling-laws.md)：对照训练规模与真机终点的统计口径。
- [Helix 2.5](./helix-25.md)：另一个厂商的人形移动操作案例，不做跨协议成功率排名。
- [人形移动操作纵深路线 Stage 4](../../roadmap/depth-loco-manipulation.md#stage-4-统一模型生成式vla-与-wam)：统一策略和低层执行边界。

## 参考来源

- [Introducing Cortex：官方公告核读与开放状态](../../sources/sites/embo-cortex.md)。

## 推荐继续阅读

- [Embo 官方团队与训练路线介绍](https://embo.com/introducing-embo)。
