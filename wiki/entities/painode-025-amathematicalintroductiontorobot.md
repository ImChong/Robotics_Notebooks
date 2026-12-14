---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, book]
status: complete
updated: 2026-12-14
summary: "Murray, Li, Sastry. Free online textbook on manipulation."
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

**A Mathematical Introduction to Robotic Manipulation** 收录于 awesome-physical-ai（natnew）**第 025/384** 条，分组 **Books**。本页保留原清单身份，并补充教材正文的逆运动学阅读入口。

## 一句话定义

Murray, Li, Sastry. Free online textbook on manipulation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| SLAM | Simultaneous Localization and Mapping | 经典感知定位教材主题 |
| MPC | Model Predictive Control | 规划/控制教材主题 |

## 为什么重要

- Murray, Li, Sastry. Free online textbook on manipulation.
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

[作者全文与章节页码归档](../../sources/books/murray-li-sastry-manipulation-1994.md)；本次查的是相关章节，未通读全书。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://www.cds.caltech.edu/~murray/mlswiki/> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew 025/384)"] --> INDEX["教材清单索引页"]
    INDEX --> MAP["Physical AI 技术地图 (Books 分组)"]
    INDEX --> SITE["官方在线教材入口 (Caltech mlswiki)"]
    SITE --> TOPIC["机器人操作数学基础 (Murray / Li / Sastry)"]
```

## 源码运行时序图

**不适用**：该条目在 `awesome-physical-ai` 清单中属于基准榜单、教材书籍、开源社区、企业/实验室机构、学术会议、课程、数据集或期刊目录条目，未绑定独立可运行的程序源代码仓库。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人操作](../tasks/manipulation.md)：了解抓取与物体操作任务。
- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：了解机械结构、末端与控制接口。

## 参考来源

- [`sources/repos/pai_awesome_book_025_a-mathematical-introduction-to-robot.md`](../../sources/repos/pai_awesome_book_025_a-mathematical-introduction-to-robot.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://www.cds.caltech.edu/~murray/mlswiki/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://www.cds.caltech.edu/~murray/mlswiki/)
