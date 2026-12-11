---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned, mit]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "Proprioceptive actuator design in the MIT Cheetah：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。低成本模块化落地见 Katz 2018 thesis。"
original: ../../sources/papers/humanoid_pnb_proprioceptive-actuator-design-in-the-mit-cheeta.md
sources:
  - ../../sources/papers/humanoid_pnb_proprioceptive-actuator-design-in-the-mit-cheeta.md
  - ../../sources/papers/low_cost_modular_actuator_katz_mit_2018.md
related:
  - ../overview/paper-notebook-category-12-hardware-design.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ./paper-low-cost-modular-actuator-katz.md
  - ../../roadmap/depth-torque-motor-design.md
---

# Proprioceptive actuator design in the MIT Cheetah

**Proprioceptive actuator design in the MIT Cheetah: Impact mitigation and high‑bandwidth physical interaction for dynamic legged robots** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：12_Hardware_Design）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Proprioceptive actuator design in the MIT Cheetah 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论。

## 核心机制

Proprioceptive actuator design in the MIT Cheetah：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。低成本模块化落地见 Katz 2018 thesis。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 12_Hardware_Design |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/12_Hardware_Design/proprioceptive-actuator-design-in-the-mit-cheeta` |

```mermaid
flowchart LR
  IDX["Paper Notebooks PROGRESS.md<br/>(待深读队列)"] --> CAT["12_Hardware_Design<br/>分类目录"]
  CAT --> ENTRY["MIT Cheetah 本体感受执行器<br/>(冲击缓解与高带宽交互 · 待深读)"]
  ENTRY --> KATZ["配对落地：Katz 2018 Thesis<br/>(COTS 电机 + 6:1 行星)"]
  ENTRY --> REL["关联延伸阅读<br/>关节参数辨识 · 足式运动"]
```

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是 MIT Cheetah 本体感受执行器一文的待读条目；目前真正落地的信息只有它的定位——硬件设计线上的源头文献，以及它与 Katz thesis 的「设计理念 → 低成本落地」配对关系。**

- 归类为 12_Hardware_Design，标题点明的两个诉求是冲击缓解与高带宽物理交互，这决定了它在本库属于硬件本体线而非策略学习线。
- 与 [Katz Mini Cheetah 执行器 thesis](./paper-low-cost-modular-actuator-katz.md) 成对阅读：后者给出 COTS 电机 + 6:1 行星的低成本模块化落地路径。
- 深读笔记尚未撰写、「实验与评测」留空，且核心信息表未列 arXiv 行；本页不能作为任何扭矩密度、带宽或冲击指标的引用出处，检索需走 PROGRESS.md 与来源归档。

## 与其他工作对比

- 与 [paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md)、[paper-low-cost-modular-actuator-katz](./paper-low-cost-modular-actuator-katz.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- 低成本模块化落地（COTS 电机 + 6:1 行星）：[Katz Mini Cheetah 执行器 thesis](./paper-low-cost-modular-actuator-katz.md)
- [Joint Actuator Parameter Identification（关节执行器参数辨识）](../methods/joint-actuator-parameter-identification.md)：MIT Cheetah 本体感受执行器聚焦高带宽物理交互与传动特性，与关节执行器参数辨识同属执行器建模与硬件工程线。
- [Locomotion](../tasks/locomotion.md)：本体感受执行器通过冲击缓解与高带宽力控为动态足式移动提供硬件基础。

## 参考来源

- [humanoid_pnb_proprioceptive-actuator-design-in-the-mit-cheeta.md](../../sources/papers/humanoid_pnb_proprioceptive-actuator-design-in-the-mit-cheeta.md)
- [Katz 2018 thesis 归档](../../sources/papers/low_cost_modular_actuator_katz_mit_2018.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- [Katz · A Low Cost Modular Actuator（Mini Cheetah）](./paper-low-cost-modular-actuator-katz.md)
