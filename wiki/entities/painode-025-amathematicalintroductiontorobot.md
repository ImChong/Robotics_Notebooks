---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, book]
status: complete
updated: 2026-12-14
summary: "以李群和螺旋理论统一机械臂运动学、多指操作与非完整运动规划的教材。"
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/books/murray-li-sastry-manipulation-1994.md
  - ../../sources/repos/pai_awesome_book_025_a-mathematical-introduction-to-robot.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/books/murray-li-sastry-manipulation-1994.md
---

# 机器人操作的数学导论 | A Mathematical Introduction to Robotic Manipulation

**A Mathematical Introduction to Robotic Manipulation** 收录于 awesome-physical-ai（natnew）**第 025/384** 条，分组 **Books**。本页保留原清单身份，并按教材正文梳理逆运动学、稳定控制、抓取与非完整规划的关系。

## 一句话定义

以李群和螺旋理论统一机械臂运动学、多指操作与非完整运动规划的教材。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PoE | Product of Exponentials | 用关节 twist 的指数积写正运动学 |
| IK | Inverse Kinematics | 由末端目标反求关节构型 |
| PD | Proportional–Derivative | 位置和速度误差反馈 |

## 为什么重要

- 同一套坐标变换可以解释速度、力与接触约束；书中把几何可达性、跟踪稳定性和接触可行性分别列出，三者不能互相代替。
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 025/384 |
| 分组 | Books |
| 来源清单 | natnew |
| 主链接 | <https://www.cds.caltech.edu/~murray/mlswiki/> |

## 核心原理

Richard M. Murray、Zexiang Li 和 S. Shankar Sastry 的 CRC Press 1994 教材在第三章由指数积表达进入几何逆解。§3.2 的 Paden–Kahan 子问题把部分逆解还原为绕一根或两根轴的几何问题；§3.4 再讨论一般 IK，不能把所有构型都当成球腕。§4.3 讨论机械臂雅可比奇异性，§5.1 用冗余自由度说明为什么一个末端目标可能对应多个关节配置。

## 正文章节导航

页码为书内印刷页。[完整书稿与核对范围](../../sources/books/murray-li-sastry-manipulation-1994.md)。

| 章节 | 读正文时要分清的事 |
| --- | --- |
| Ch. 1，pp. 1–18 | 书的主线是单臂、协同操作和非完整规划；多指操作不是把多个单臂 IK 并排。 |
| Ch. 2–3，pp. 19–154 | 用空间/本体 twist 前先统一坐标系，再用伴随变换互换。PoE 写出运动链，Paden–Kahan 分解依赖轴几何；存在某个可达姿态不表示同一点处任意姿态可达。 |
| Ch. 4，pp. 155–210 | 从 Lagrange 与开链动力学谈 computed torque 和增强 PD，再到约束接触；运动学参考能算出来，不等于加上电机限制仍能跟踪。 |
| Ch. 5，pp. 211–264 | 抓取映射把接触力合成物体 wrench；力闭合要求摩擦锥内的接触力覆盖物体 wrench 空间，矩阵满秩本身不够。滚动接触再引入独立运动约束。 |
| Ch. 6，pp. 265–316 | 用 Lagrange 乘子或 Lagrange–d’Alembert 处理速度约束；跟踪物体与调节内力是两层问题。只看净 wrench 会漏掉影响摩擦裕度的内力。 |
| Ch. 7–8，pp. 317–394 | Frobenius 检查速度约束可积分性；Chow 给条件下的可控性，不直接给规划器。正弦输入、链式形式和分段常值输入是对特定结构的构造。球形指尖沿平面滚动是其中的几何例子。 |
| Ch. 9，pp. 395–402；附录 A–B，pp. 403–439 | 展望是 1994 年的视角；附录 A 解释李群、对偶与约束力的几何，附录 B 列出历史 Mathematica 工具接口，未验证其分发地址或运行。 |

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://www.cds.caltech.edu/~murray/mlswiki/> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

单臂 IK 从 Ch. 2 的速度坐标和 Ch. 3 的雅可比读起；夹持失败则先用 Ch. 5 的摩擦锥与抓取映射检查静态可行性，再去 Ch. 6 计算动态约束力。

## 机制与架构图

```mermaid
flowchart LR
    G["刚体运动：SE(3)、twist 与 wrench"] --> K["单臂：运动学、动力学与控制"]
    K --> C["多指：接触模型、抓取与内力"]
    C --> N["滚动接触：可控性与非完整运动规划"]
```

## 源码运行时序图

附录 B 记录历史 Mathematica 包 `Screws.m` 与 `RobotLinks.m` 的接口。未核实当前可取得的固定版本或运行入口，不绘制源码时序。

## 局限与风险

- 控制和力闭合结论有模型、接触和可控性前提，不是对任意硬件或摩擦条件的保证。
- 教材中的解题案例不是现代基准；历史软件包未运行，应用展望不作当前部署证据。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人操作](../tasks/manipulation.md)：了解抓取与物体操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械结构、末端与控制接口。

## 参考来源

- [1994 年教材原文与章节归档](../../sources/books/murray-li-sastry-manipulation-1994.md)

- [`sources/repos/pai_awesome_book_025_a-mathematical-introduction-to-robot.md`](../../sources/repos/pai_awesome_book_025_a-mathematical-introduction-to-robot.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://www.cds.caltech.edu/~murray/mlswiki/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://www.cds.caltech.edu/~murray/mlswiki/)
