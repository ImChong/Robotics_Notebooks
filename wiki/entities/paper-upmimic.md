---
type: entity
project_id: upmimic
status: complete
updated: 2026-12-12
arxiv: "2612.17239"
project: https://yuxuan-xue.com/upmimic/
tags: [paper, human-object-interaction, motion-tracking, motion-retargeting, dexterous-manipulation, simulation]
original:
  - ../../sources/papers/upmimic_arxiv_2612_17239.md
sources:
  - ../../sources/papers/upmimic_arxiv_2612_17239.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../tasks/loco-manipulation.md
summary: "UpMimic 在模拟中用一个人体策略执行异构交互参考，适应未见人体体型、修复接触并补全手指；G1 使用重定向参考和单独训练的仿真策略。"
---

# UpMimic：异构人—物交互的统一物理落地

*UpMimic: Unified Physical Grounding of Heterogeneous Motion and Diverse Shapes in Human-Object Interaction*（arXiv:2612.17239v1）。

## 一句话定义

在物理仿真中，把跨来源、不精确的身体与物体参考，变成适合目标人体体型且实现所需接触的交互轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| HOI | Human–Object Interaction | 人与物体的交互 |
| FK | Forward Kinematics | 将参考关节旋转映射为目标体型的关节位置 |
| PD | Proportional–Derivative | 关节目标的底层控制 |
| Succ@8 | Success within eight attempts | 同一动作最多八次尝试，至少一次成功 |

## 为什么重要

换一个体型重放同样的关节旋转，手可能够不到物体或穿进物体；文本生成和视频重建也常缺可靠的手指姿态。UpMimic 不要求先把所有参考离线精修成每个体型的动作，而把接触修复和手指控制放进仿真闭环。

## 核心原理

1. 从参考取得身体、物体轨迹及物体几何；身体按目标体型 FK 重放。在物体坐标系中，从参考手腕和表面构造抓取种子及接触区域，不跟踪不可靠的参考手指。
2. 以体型条件动作模仿器初始化身体控制器。交互特征注入控制器，并在抓取窗口内有限地修正腕部目标；手部输出单独给出手指关节目标。
3. 若初始帧已处于接触，先保持参考不动、临时稳定物体，让同一策略建立符合要求的接触，再撤掉稳定力并继续跟踪。否则可直接开始跟踪。物体在交互中由实际仿真接触驱动，而不是按照参考硬贴。

```mermaid
flowchart LR
  R["身体及物体参考与几何"] --> F["按目标体型重放身体参考"]
  R --> G["对象坐标系的抓取种子与接触区域"]
  F --> C["体型条件交互策略"]
  G --> C
  S["仿真状态与阶段"] --> C
  C --> A["身体和手指关节目标"]
  A --> P["PD 控制与物理仿真"]
  P --> S
  P --> O["含接触和手指动作的交互轨迹"]
```

## 评测

| 协议 | 新体型 Succ@8 | 关键条件 |
|---|---:|---|
| 留出的捕捉动作 | 90.1% | 418 条；物体已见 |
| 文本生成动作 | 89.7% | 3,120 条；动作来源新，物体已见 |
| 视频重建动作 | 70.0% | 1,485 条；动作来源及物体均未见 |

表 1 在五种未见体型上平均，最多尝试八次；完成评估段且满足身体、物体跟踪和手接触约束才算成功。补充表 S6 的全候选评测（在训练体型池评测）文本和视频分别为 80.4% 和 50.2%；其体型与输入重建条件不同，不宜直接与表 1 相减。

## 对比

表 2 在 OMOMO 上用共享评估器和接触标签，比较未经教师修订的留出参考：UpMimic 98.1% 对 InterMimic 38.1% Succ@8。两者仍使用各自的仿真器、骨架和初始化流程；这不是只替换某个网络模块的消融。

## 工程实践

评估一种新参考源时，先明确输入是否含物体几何和轨迹，以及哪些候选被过滤；再分别记录一次尝试和八次尝试的表现。把接触建立、首段成功和完整序列成功分开测，不把演示画廊当作全样本。ParaHome 和 HUMOTO 的多物体实验还需要在新数据上继续训练，不是把单物体策略直接当作零样本多物体策略。

## 局限与风险

- 同一人体策略适配新人体体型，不等于同一权重直接迁移到机器人。Unitree G1 搭配 Inspire 手使用重定向参考和单独训练的策略，全部在仿真中；主文捕捉留出 91.2% 是至多 10 秒协议，完整序列为 79.2%。接触判定比人体实验宽松，勿横比。
- “文本生成”和“视频重建”是参考轨迹的上游来源，不是用模型直接从原始文本或视频控制机器人。手指动作是仿真补全，不等同于接触力被实测验证。

## 源码运行时序图

不适用：截至 2026-12-12，官方项目页标注 Code soon，未核实到可运行的官方实现。上面的图按论文图 2 表示方法流程，不声称来自源码调用链。

## 结论

UpMimic 的主要验证是：在提供参考与物体几何的条件下，一个人体仿真策略能适配未见体型与不同参考源；机器人形态的实验表明方法可以另行训练，不构成真机或零样本迁移证据。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [机器人动作重定向流程](../methods/robot-motion-retargeting-workflow.md)
- [移动操作](../tasks/loco-manipulation.md)

## 参考来源

- [固定论文与官方项目核对归档](../../sources/papers/upmimic_arxiv_2612_17239.md)

## 推荐继续阅读

- [论文 v1](https://arxiv.org/abs/2612.17239v1) §3.3–3.4 与表 S6–S9：接触引导、筛选与评测时域。
- [官方项目页](https://yuxuan-xue.com/upmimic/)：模拟交互画廊及代码发布状态。
