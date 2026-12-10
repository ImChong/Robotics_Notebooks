---
type: entity
tags: [paper, humanoid, loco-manipulation, egocentric-video, interaction]
status: complete
updated: 2026-12-10
venue: "Unverified (Day 4 article; project page shows a different title)"
summary: "Day 4 文章所述 Praxis 从第一视角交互视频提炼操作先验；给出的项目链接当前标题不同，身份与结果待一手来源核实。"
original: ../../sources/papers/praxis_day4_project_title_mismatch_2026_10_05.md
sources:
  - ../../sources/papers/praxis_day4_project_title_mismatch_2026_10_05.md
related:
  - ../tasks/loco-manipulation.md
  - ../overview/humanoid-motion-intelligence-day4-loco-manipulation.md
  - ./paper-dexroam-mobile-bimanual-manipulation.md
---

# Praxis：第一视角交互先验与全身操作（待核）

> **来源边界**：此条按 Day 4 PDF 原样归档。项目 URL 当前展示另一标题和作者单位，二者是否同一工作尚未确认。

## 一句话定义

文章称该方法从第一视角视频提取手腕、手指及手物接触信息，并连接导航、姿态校准与灵巧操作。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| Egocentric video | First-person video | 操作者自身视角视频 |
| IK | Inverse Kinematics | 检查操作姿态是否可达 |
| WBC | Whole-Body Control | 协调身体与手部操作 |

## 为什么重要

- **研究与工程定位：** Day 4 文章所述 Praxis 从第一视角交互视频提炼操作先验；给出的项目链接当前标题不同，身份与结果待一手来源核实。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 流程总览

```mermaid
flowchart TB
    A["第一视角视频"] --> B["文章所述交互先验"]
    B --> C["导航与姿态校准"]
    C --> D["抓取和灵巧操作"]
    D --> E["视觉/触觉检查任务进度"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 文章报告的评测与核查状态

PDF 报告躯干相机导航、头部相机近距离操作、五指手触觉反馈，以及五项长程真机任务平均成功率 76.97%。这些结果尚未在与该标题一致的一手论文页中复核。所给项目 URL 当前展示 *Praxis: Scaling One-Shot Human Demonstration to Generalist Policy for Whole-Body Manipulation*；本页不把项目页信息并入该待核论文。

## 与其他工作对比

| 对照 | 示教来源 | 与本条目的关系 |
|------|----------|----------------|
| [DexRoam](./paper-dexroam-mobile-bimanual-manipulation.md) | 免外置跟踪器的第一视角全身人类示教 | 同为第一视角人类数据驱动移动/全身操作；DexRoam 有一手论文可核，本条目尚待核实 |
| 项目页现示 *Praxis: Scaling One-Shot Human Demonstration…* | 单次人类示教扩展到通用策略 | 与 Day 4 所述「交互先验蒸馏」标题、方法、单位均不一致，**不可合并引用** |

## 结论

- 文章把该条目定位为由第一视角交互视频获得全身操作先验。
- 项目页标题与文章标题不一致；需要作者或论文标识符消除歧义。
- 76.97% 为文章转述，尚未独立核实。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Day 4：移动操作](../overview/humanoid-motion-intelligence-day4-loco-manipulation.md)
- [DexRoam：第一视角移动双手操作](./paper-dexroam-mobile-bimanual-manipulation.md)
- [Loco-Manipulation (移动操作)](../tasks/loco-manipulation.md)：按来源文章描述，该方法将第一视角交互先验串联至躯干导航、姿态校准与灵巧操作的移动操作流程（身份与结果待核实）。
- [Manipulation](../tasks/manipulation.md)：文章报告其通过提取手腕、手指与手物接触信息并结合五指触觉反馈完成近距离抓取与长程物体操作任务（待一手核实）。

## 参考来源

- [Praxis 标题核查记录](../../sources/papers/praxis_day4_project_title_mismatch_2026_10_05.md)
- [Day 4 文章来源](../../sources/blogs/humanoid_motion_intelligence_day4_loco_manipulation_2026_10_05.md)
- [文章所给项目 URL](https://edem-ai.github.io/Praxis/)

## 继续阅读

- [loco-manipulation](../tasks/loco-manipulation.md)
- [humanoid-motion-intelligence-day4-loco-manipulation](../overview/humanoid-motion-intelligence-day4-loco-manipulation.md)
- [paper-dexroam-mobile-bimanual-manipulation](./paper-dexroam-mobile-bimanual-manipulation.md)
