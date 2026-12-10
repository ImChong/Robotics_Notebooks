---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, conference]
status: complete
updated: 2026-11-12
summary: "CoRL 机器人学习会议官方入口：2026 年于 11 月 9–12 日在 Austin 举办，涵盖主会论文与 Workshop；与 Glen Berseth 101 篇阅读清单互链，具体论文优先级仅由作者自行决定。"
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../overview/corl-2026-glen-berseth-reading-list.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_conference_054_corl.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
  - ../../sources/sites/corl-2026-program.md
original:
  - ../../sources/sites/corl-2026-program.md
---

# CoRL

**CoRL** 收录于 awesome-physical-ai（natnew、aichr）**第 054/384** 条，分组 **Conferences / Community**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

**Conference on Robot Learning（CoRL）**：机器人学和机器学习交叉领域的年度会议；2026 年会官方记录显示主会 11 月 9–11 日、Workshop 11 月 12 日在美国 Austin 举办。本页归档所指的官方会议页面已通读；这**不等于**读完 CoRL 全部论文。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CoRL | Conference on Robot Learning | 机器人学习主会 |
| RSS | Robotics: Science and Systems | 机器人科学主会 |
| ICRA | IEEE International Conference on Robotics and Automation | 机器人自动化主会 |

## 为什么重要

- 2026 官方议程提供主会、Workshop、报告安排和录用论文导航；会议自身并不发布 Glen Berseth 的个人阅读优先级。
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 054/384 |
| 分组 | Conferences / Community |
| 来源清单 | natnew、aichr |
| 主链接 | <https://www.corl.org/> |

## 核心原理

2026 年官方 Program 区分主会、Workshop 与可查阅的 Accepted Papers 入口；论文方法需由各篇 OpenReview、论文原文及项目源码验证，不应仅凭议程摘要归纳实验结果。

该条目在 Physical AI 清单中的角色是 **conference**，分组 **Conferences / Community**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://www.corl.org/> |
| 开源核查 | 归档源自策展清单 `natnew/awesome-physical-ai @ 57063b6`；学术会议实体 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

不适用：CoRL（Conference on Robot Learning）为机器人学习顶会会议节点，本身不是可运行软件代码仓库。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew / aichr 054/384)"] --> INDEX["CoRL 清单索引页"]
    INDEX --> SITE["官方会议入口 (corl.org / 2026.corl.org)"]
    SITE --> PROG["官方议程 (主会 11/9-11 + Workshop 11/12)"]
    SITE --> PAPERS["Accepted Papers 入口 (原文与源码核验)"]
    INDEX --> LIST["关联阅读清单 (Glen Berseth 101 篇个人筛选)"]
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 官方会议事实（2026）

- [会议首页](https://2026.corl.org/)：2026 年 11 月 9–12 日，Austin, Texas, US；主会 9–11 日、Workshop 12 日。
- [官方议程](https://2026.corl.org/program) 与 [Accepted Papers](https://2026.corl.org/program/accepted-papers)：分别用于核验会场/报告导航和录用身份；不能据此杜撰作者清单排序。
- 该页 `original` 指向**已通读的官方会议 Program 归档**，不是 Glen Berseth 的博客原文。

## 关联页面

- [CoRL 2026：Glen Berseth 的 101 篇优先阅读清单](../overview/corl-2026-glen-berseth-reading-list.md) — 博客全文已通读，101 篇逐条指向本库详情节点（作者个人筛选，非官方排名）。

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [机器人策略学习流程 · Robot Policy Learning](../methods/robot-policy-learning.md)：机器人策略的观测动作设计、强化与模仿学习方法及真机闭环评测是 CoRL 会议的核心研究主题。
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md)：基于人类演示与大规模数据集训练通用操作及控制策略是 CoRL 历年高密度覆盖的方法方向。

## 参考来源

- [CoRL 2026 官方 Program 通读归档](../../sources/sites/corl-2026-program.md) — 2026 会议日期、议程、报告与论文入口的限定核验范围
- [`sources/repos/pai_awesome_conference_054_corl.md`](../../sources/repos/pai_awesome_conference_054_corl.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://www.corl.org/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://www.corl.org/)
