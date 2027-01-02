---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2027-01-02
arxiv: "2502.03132"
venue: "2025.02"
summary: "SPARK（安全自主与遥操作工具箱）：列入 Paper Notebooks progress 待深读清单；深读笔记完成后补成完整摘要。勿与 arXiv:2603.11480 骨架对齐重定向 SPARK 混淆。"
original: ../../sources/papers/humanoid_pnb_spark.md
sources:
  - ../../sources/papers/humanoid_pnb_spark.md
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ./paper-spark-skeleton-aligned-retargeting.md
authors:
  - "Yifan Sun"
  - "Rui Chen"
  - "Kai S. Yun"
  - "Yikuan Fang"
  - "Sebin Jung"
  - "Feihan Li"
  - "Bowei Li"
  - "Weiye Zhao"
  - "Changliu Liu"
---

# SPARK（安全自主工具箱 · Paper Notebooks 待读）

**SPARK: A Toolbox for Safe Humanoid Autonomy and Teleoperation** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **progress 待深读** 清单（分类：04_Loco-Manipulation_and_WBC）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

> **同名消歧：** 动力学重定向论文 [SPARK: Skeleton-Parameter Aligned Retargeting](./paper-spark-skeleton-aligned-retargeting.md)（arXiv:2603.11480）是另一工作，见该实体页。

> 署名核对（2027-01-02）：[arXiv:2502.03132v3 作者元数据](https://arxiv.org/abs/2502.03132v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

SPARK 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在深读笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论；论文自述的框架模块与数据流见下方「流程总览」。

## 流程总览

```mermaid
flowchart LR
    USER["用户任务目标<br/>遥操作手势 / 规划轨迹 / LLM 任务规划"] --> TASK
    CFG["Configuration 模块<br/>机器人自由度、电机接口、系统模型（动力学）"] -.->|"提供上下文"| TASK
    CFG -.-> AGENT
    CFG -.-> ALG
    SENS["传感器 / 外部感知<br/>(Apple Vision Pro 或动捕等)"] --> TASK
    subgraph ENV["Environment（前端）"]
        AGENT["Agent 模块<br/>仿真或真机接口，施加控制命令"]
        TASK["Task 模块<br/>汇总环境状态、机器人状态与任务目标<br/>整理成统一数据结构"]
        AGENT -->|"机器人状态反馈"| TASK
    end
    TASK -->|"Task information"| POL
    subgraph ALG["Algorithm（后端）"]
        POL["Policy 子模块<br/>生成名义参考动作（不考虑安全）"]
        SAFE["Safety 子模块<br/>修正 / 覆盖动作以满足安全约束<br/>并尽量贴近参考动作"]
        POL -->|"Reference action"| SAFE
    end
    SAFE -->|"Safe action"| AGENT
    AGENT --> ROBOT["物理世界：机器人<br/>(如 Unitree G1)"]
```

图依据：论文 §III-A 安全关键机器人场景的组成与依赖（Fig.2）、§III-B Framework of SPARK（Fig.3）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC |
| 深读状态 | 待撰写（[progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)） |
| 计划文件夹 | `papers/04_Loco-Manipulation_and_WBC/SPARK__A_Toolbox_for_Safe_Humanoid_Autonomy_and_Teleoperation` |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是 SPARK 的待读条目：它标记的是一个「工具箱」类条目——安全自主与遥操作的工程基础设施，而非一篇给出新方法结论的论文页。**

- 页面上唯一确定的信息是归类与计划路径：分类 04_Loco-Manipulation_and_WBC、计划文件夹 `papers/04_Loco-Manipulation_and_WBC/SPARK__A_Toolbox_for_Safe_Humanoid_Autonomy_and_Teleoperation`，深读状态仍为「待撰写」。
- 适用边界：可用于分类检索与交叉链接，不可当作工具箱能力、接口或安全保证的依据——本页仅在「流程总览」依据论文 §III 给出框架模块与数据流，未给出量化结果。
- 主要风险是被误当成已消化的笔记：本页「实验与评测」已明确 benchmark、消融与实机指标待补，引用前应回到 progress.json 与原论文。

## 与其他工作对比

- 与 [paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md)、[paper-spark-skeleton-aligned-retargeting](./paper-spark-skeleton-aligned-retargeting.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- 同名消歧：[SPARK（骨架对齐重定向）](./paper-spark-skeleton-aligned-retargeting.md)

## 关联页面

- [遥操作](../tasks/teleoperation.md)：了解操作员与机器人之间的接口。
- [机器人智能体执行框架](../methods/robot-agent-harness.md)：对照规划、工具调用与反馈的系统边界。

## 参考来源

- [humanoid_pnb_spark.md](../../sources/papers/humanoid_pnb_spark.md)
- [Robot Learning Paper Notebooks · progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)
- [arXiv PDF](https://arxiv.org/pdf/2502.03132)：已通读方法部分（实验与附录以略读为准）：摘要、§III SPARK 框架（A–C）、§IV 套件选项略读；PDF 标题为「SPARK: Safe Protective and Assistive Robot Kit」，与页面计划文件夹名中的副标题不同，arXiv 编号一致

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
