---
type: entity
project_id: anyshot-humanoid-basketball
project: https://artixzhang.github.io/anyshot/
tags: [humanoid, basketball, whole-body-control, demonstration]
status: complete
updated: 2026-12-16
original:
  - ../../sources/sites/anyshot-project.md
sources:
  - ../../sources/sites/anyshot-project.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
  - ./paper-oncue.md
summary: "AnyShot 是香港科技大学团队的人形投篮预览：作者报告多点位连续 50/50 命中，另展示 G1 动态动作与 A3 定点投篮。"
---

# AnyShot：人形机器人多点位精准投篮 | High-Precision Throwing Across Diverse Motions and Arbitrary Positions

## 一句话定义

AnyShot 是人形机器人的投篮与抛掷演示项目。作者报告一次多点位连续投篮序列 50 投全中，并展示了两类机体上的投篮片段。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| HKUST | Hong Kong University of Science and Technology | 作者项目页标注的香港科技大学 |

## 为什么重要

投篮的关键不是摆出动作，而是球脱手时的位置、朝向和速度能否让球进入篮筐。相同的命中结果，也可能来自不同距离、动作和重置条件，所以应分别记录测试设置和结果。

## 核心机制与公开证据

作者预览公开的是挑战设置及演示，不是策略结构或训练管线。下图整理公开证据，不推断控制器内部。

```mermaid
flowchart LR
    A["AnyShot 作者预览"] --> B["多点位连续投篮：50/50"]
    A --> C["罚球线与近似等距侧角远投"]
    A --> D["G1：投篮假动作后出手、接球即投"]
    A --> E["A3：定点投篮片段"]
```

## 工程实践

如果要与其他投篮控制系统比较，先固定球、篮筐、距离与位置抽样规则，再记录所有投篮、失手、人工协助和重置。单独衡量定点、移动和接传球，不能将不同难度、不同本体的短片合为一个命中率。

## 局限

50/50 是作者报告的一段多点位连续序列，不是任意位置或两种本体都达到 100% 的统计结论。G1 的假动作示范是虚晃后投篮，不写成假投后传球；A3 的公开演示是定点投篮，不能证明同一权重零样本迁移或同等动态能力。未找到可核验的论文正文、控制源码、权重或完整测试协议，不能确认使用了何种强化学习方案。本次未逐球独立计数或复现。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)：分开看身体动作跟踪与任务终点精度。
- [移动操作](../tasks/loco-manipulation.md)：分开报告静止与移动条件下的操作。
- [OnCue](./paper-oncue.md)：另一个运动控制与精细操作案例，不能和投篮命中率直接比较。

## 参考来源

- [作者项目页与演示](https://artixzhang.github.io/anyshot/) · [来源归档](../../sources/sites/anyshot-project.md)

## 推荐继续阅读

先看作者页连续投篮、G1 动态和 A3 定点三个独立栏目，再对照各自验证的范围。
