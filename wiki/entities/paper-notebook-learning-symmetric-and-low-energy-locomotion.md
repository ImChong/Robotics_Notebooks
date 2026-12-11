---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "1801.08093"
summary: "Learning Symmetric and Low-energy Locomotion：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_learning-symmetric-and-low-energy-locomotion.md
sources:
  - ../../sources/papers/humanoid_pnb_learning-symmetric-and-low-energy-locomotion.md
related:
  - ../overview/paper-notebook-category-13-physics-based-animation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Learning Symmetric and Low-energy Locomotion

**Learning Symmetric and Low-energy Locomotion** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：13_Physics-Based_Animation）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Learning Symmetric and Low-energy Locomotion 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置、原文入口与依据论文方法部分的「流程总览」，不给指标结论。

## 流程总览

```mermaid
flowchart TD
    S["状态 s = [q, q̇, 接触 c, 目标速度 v̂]"] --> POL["策略 π_θ (PPO)<br/>动作 = 关节力矩"]
    POL --> ROL["生成 rollout"]
    VA["虚拟助手: 骨盆处 SPD (PD) 控制器<br/>横向平衡力 + 前向推进力"] -->|"辅助力"| ROL
    ROL --> R["通用奖励: 前进速度 + 直立 + 横向偏移 + alive 与 力矩惩罚"]
    R --> LPPO["PPO 损失 L_PPO"]
    ROL --> LSYM["镜像对称损失 L_sym<br/>||π(s) - Ψa(π(Ψo(s)))||²"]
    LPPO --> OPT["联合优化 L_PPO + w·L_sym"]
    LSYM --> OPT
    OPT --> POL
    OPT --> CUR["课程调度: 调整辅助强度 x=(kp,kd)<br/>learner-centered: 五方向线搜索<br/>environment-centered: 预设线性路径 + 阶梯式衰减"]
    CUR --> VA
    CUR -->|"|x| < ε"| FIN["无辅助最终训练 x=(0,0)"]
```

图依据：论文 §3 Background（状态/奖励/PPO）/ §4 Locomotion Curriculum Learning（Algorithm 1–3, Fig.2）/ §5 Mirror Symmetry Loss（Eq.5–7）

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 13_Physics-Based_Animation |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/13_Physics-Based_Animation/learning-symmetric-and-low-energy-locomotion` |
| arXiv | <https://arxiv.org/abs/1801.08093> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是 13_Physics-Based_Animation 分类下的待读条目，「对称」与「低能耗」这两个关键词还没有被展开成任何结论。**

- 现有内容限于元信息：分类 13_Physics-Based_Animation、arXiv 1801.08093、计划笔记文件夹路径与 PROGRESS.md 待深读状态。
- 检索时须注意其分类归属在物理动画一侧，而非 05_Locomotion，交叉引用时不要与真机行走工作混为一谈。
- 适用边界：本页不提供任何机制描述与量化对比，细节须回到论文原文与深读笔记。

## 与其他工作对比

- 与 [paper-notebook-category-13-physics-based-animation](../overview/paper-notebook-category-13-physics-based-animation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，对照腿足移动任务。

## 关联页面

- 分类页：[paper-notebook-category-13-physics-based-animation](../overview/paper-notebook-category-13-physics-based-animation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_learning-symmetric-and-low-energy-locomotion.md](../../sources/papers/humanoid_pnb_learning-symmetric-and-low-energy-locomotion.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/1801.08093>
- [arXiv PDF](https://arxiv.org/pdf/1801.08093)：已通读方法部分（实验与附录以略读为准）：§3 策略学习、§4 课程学习（虚拟助手与两种课程调度）、§5 镜像对称损失；§6 实验与附录略读

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
