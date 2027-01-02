---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2027-01-02
arxiv: "2508.14099"
venue: "2025.08"
summary: "Task and Motion Planning for Humanoid Loco-manipulation：列入 Paper Notebooks progress 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_task-and-motion-planning-for-humanoid-loco-manip.md
sources:
  - ../../sources/papers/humanoid_pnb_task-and-motion-planning-for-humanoid-loco-manip.md
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
authors:
  - "Michal Ciebielski"
  - "Victor Dhédin"
  - "Majid Khadiv"
institutions: [tum]
---

# Task and Motion Planning for Humanoid Loco-manipulation

**Task and Motion Planning for Humanoid Loco-manipulation** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **progress 待深读** 清单（分类：04_Loco-Manipulation_and_WBC）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

> 署名核对（2027-01-02）：[arXiv:2508.14099v1 作者元数据](https://arxiv.org/abs/2508.14099v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2508.14099v1 同版本原文署名区](https://arxiv.org/html/2508.14099v1)，核对论文标题；明确匹配的已注册机构：Technical University of Munich。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

Task and Motion Planning for Humanoid Loco-manipulation 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口；方法流程见下方「流程总览」，实验结论以论文为准。

## 流程总览

```mermaid
flowchart TD
    A["任务与场景：初始符号状态 s1 与目标 sg（接触对 + 接触类型）"] --> B["符号接触规划：树搜索，深度上限 Kmax"]
    SK["操作骨架 manipulation skeleton：grasp / lift / place / release，可由 PDDL 等逻辑规划生成"] -->|"剪枝：只保留符合骨架的接触转移"| B
    PR["其他剪枝：非法状态与非法转移"] --> B
    B --> C["候选接触序列 s1 → … → sK"]
    C --> D["接触显式轨迹优化 TO：机器人 + 物体全身动力学，各接触阶段时长一并优化"]
    D --> E{"约束满足且任务完成？"}
    E -->|"否：再次查询接触规划器"| B
    E -->|"是"| F["全身动力学一致的状态-控制轨迹"]
```

图依据：论文 §III-A 至 §III-D / Fig. 1、Fig. 2（保留 Nit 次迭代中代价与约束违反最低的轨迹）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC |
| 深读状态 | 待撰写（[progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)） |
| 计划文件夹 | `papers/04_Loco-Manipulation_and_WBC/Task_and_Motion_Planning_for_Humanoid_Loco-manipulation` |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是 Paper Notebooks「progress 待深读」清单中的待读条目，深读笔记尚未撰写，仅作待读条目让这条线不漏掉这一篇。**

1. **定位** — Task and Motion Planning for Humanoid Loco-manipulation（arXiv:2508.14099，2025.08），分类 04_Loco-Manipulation_and_WBC。
2. **当前状态** — 处于 Paper Notebooks 阅读进度「待深读」阶段，深读笔记尚未完成。
3. **待读作用** — 在笔记完成前作为待读条目，方便你按分类找到它，便于与总索引及分类页交叉检索。
4. **待补充** — 量化 benchmark、消融与实机指标待深读笔记撰写后补充；笔记完成后应链向笔记站并补成完整摘要。

## 与其他工作对比

- 与 [paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照机器人操作任务。
- [轨迹优化](../methods/trajectory-optimization.md) — 延伸阅读，了解运动约束与轨迹求解。

## 关联页面

- 分类页：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_task-and-motion-planning-for-humanoid-loco-manip.md](../../sources/papers/humanoid_pnb_task-and-motion-planning-for-humanoid-loco-manip.md)
- [Robot Learning Paper Notebooks · progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)
- [arXiv PDF](https://arxiv.org/pdf/2508.14099)：已通读方法部分（实验与附录以略读为准）：摘要、§III Method（A 至 D）、Fig. 1–2、§IV-A 任务设定

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
