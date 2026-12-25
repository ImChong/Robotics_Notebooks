---
type: entity
project_id: lavalle-planning-algorithms-2006
tags: [curated-index, physical-ai, awesome-physical-ai, book]
status: complete
updated: 2026-12-25
summary: "LaValle 的经典规划教材，将离散搜索、配置空间、采样与组合规划、不确定性、反馈和微分约束运动规划统一到决策框架。"
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/books/lavalle-planning-algorithms-2006.md
  - ../../sources/repos/pai_awesome_book_028_planning-algorithms.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/books/lavalle-planning-algorithms-2006.md
---

# Planning Algorithms

**Planning Algorithms** 收录于 awesome-physical-ai（natnew）**第 028/384** 条，分组 **Books**。保留策展入口；本页增加作者 2006 教材指定章节的一手核读。

## 一句话定义

Steven M. LaValle 以统一框架讨论离散搜索、运动规划、决策理论与微分约束规划；2006 年 Cambridge University Press 出版，作者提供在线原文。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| SLAM | Simultaneous Localization and Mapping | 经典感知定位教材主题 |
| MPC | Model Predictive Control | 规划/控制教材主题 |

## 为什么重要

- Steven M. LaValle 以统一框架讨论离散搜索、运动规划、决策理论与微分约束规划；2006 年 Cambridge University Press 出版，作者提供在线原文。
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 028/384 |
| 分组 | Books |
| 来源清单 | natnew |
| 主链接 | <http://lavalle.pl/planning/> |

## 核心原理

Steven M. LaValle 以统一框架讨论离散搜索、运动规划、决策理论与微分约束规划；2006 年 Cambridge University Press 出版，作者提供在线原文。

教材四部分分别是离散规划、运动规划、不确定决策与微分约束。C-space 将机器人几何和障碍转成配置可行性；§5.5 用稠密采样树扩展、RRT 是随机序列特例；§5.6 PRM 先建图后处理多个起终点查询；§14.1 用状态、受限动作及微分方程计算可行控制轨迹。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <http://lavalle.pl/planning/> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew 028/384)"] --> INDEX["Planning Algorithms 清单索引页"]
    INDEX --> MAP["Physical AI 技术地图 (Books 分组)"]
    INDEX --> SITE["官方免费在线教材入口 (lavalle.pl/planning)"]
    SITE --> TOPIC["运动规划算法体系 (LaValle)"]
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
- [RRT（Rapidly-exploring Random Tree）](../methods/rrt.md)：LaValle 提出的经典随机采样规划算法，是该教材连续配置空间运动规划章节的核心基础方法。
- [Trajectory Optimization（轨迹优化）](../methods/trajectory-optimization.md)：面向动力学约束与最优控制轨迹求解，与该教材中微分约束规划及最优运动规划内容紧密关联。

## 2026-12-25 基础文献复核

已取得 [作者公开原书](https://lavalle.pl/planning/bookbig.pdf)（PDF 1023页），核对前言、目录与 §5.5 初段、§5.6.1 基本方法、§14.1 的规划定义。选读而非通读全书。机器人项目中先定义构型与碰撞边界，再按动态约束选择几何规划、反馈或轨迹规划；完整实机验证应独立执行。[原书章节归档](../../sources/books/lavalle-planning-algorithms-2006.md)。

## 参考来源

- [`sources/repos/pai_awesome_book_028_planning-algorithms.md`](../../sources/repos/pai_awesome_book_028_planning-algorithms.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<http://lavalle.pl/planning/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](http://lavalle.pl/planning/)
