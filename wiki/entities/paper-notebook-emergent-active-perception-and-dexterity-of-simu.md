---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2505.12278"
summary: "Emergent Active Perception and Dexterity of Simulated Humanoids from Visual Reinforcement Learning：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_emergent-active-perception-and-dexterity-of-simu.md
sources:
  - ../../sources/papers/humanoid_pnb_emergent-active-perception-and-dexterity-of-simu.md
related:
  - ../overview/paper-notebook-category-13-physics-based-animation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Emergent Active Perception and Dexterity of Simulated Humanoids from Visual Reinforcement Learning

**Emergent Active Perception and Dexterity of Simulated Humanoids from Visual Reinforcement Learning** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：13_Physics-Based_Animation）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

Emergent Active Perception and Dexterity of Simulated Humanoids from Visual Reinforcement Learning 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在深读笔记写出来之前，本页只保留分类位置与原文入口；方法模块与数据流见下方「流程总览」（仅依据论文方法部分，不含实验结论）。

## 流程总览

```mermaid
flowchart TD
    A["第一人称相机图像 I_t（RGB / RGBD / 双目）"] --> V["视觉指令叠加（Perception-as-Interface）"]
    V --> V1["目标物体：绿色分割掩码 alpha 混合；抽屉把手涂红"]
    V --> V2["目标位置：渲染 3D 箭头 / 蓝色标记"]
    V --> V3["左右手与抓取/释放时机：顶部两角彩色方块（白=空闲，紫=准备接触，蓝=接触）"]
    V1 --> C["CNN（三层）"]
    V2 --> C
    V3 --> C
    B["本体感知 o_p：关节旋转/位置/速度、角速度、手部接触力"] --> G["GRU 记忆"]
    C --> G
    G --> M["MLP → 潜变量 z_t（策略 π_PDC）"]
    M --> D["PULSE-X 解码器 D(a_t | z_t, o_p)（cVAE，AMASS 预训练，冻结的低层控制器）"]
    B --> D
    D --> ACT["关节驱动 a_t → 仿真人形（IsaacLab）"]
    R["稠密奖励（分段：接近 / 预抓取 / 物体到位 / 释放 + look-at 注视奖励）+ 早停"] -.->|"PPO 训练，无参考动作"| M
    T["先在桌面场景训练抓取"] -.->|"热启动"| K["厨房场景：一半环境抓取，一半开抽屉"]
    K -.-> M
```

图依据：论文 §3.1-§3.3、§4 开头训练设定、Fig.3 / Fig.4

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 13_Physics-Based_Animation |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/13_Physics-Based_Animation/emergent-active-perception-and-dexterity-of-simu` |
| arXiv | <https://arxiv.org/abs/2505.12278> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页当前是一条「已排期、未深读」的待读条目：它只标出"视觉 RL 下仿真人形涌现主动感知与灵巧性"这一话题下还有这么一篇，给不出可直接引用的方法结论。**

- 本页能确认的只有索引层信息——arXiv 2505.12278、分类 13_Physics-Based_Animation 与计划中的笔记文件夹；标题指向"主动感知与灵巧性从视觉强化学习中涌现"这一命题，训练设置、涌现行为的判定方式与评测协议页内均未展开。
- 适用边界：适合经[分类页](../overview/paper-notebook-category-13-physics-based-animation.md)与[机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md)做检索与交叉定位；且本页归属物理动画分支，结论默认限于仿真，不应外推到真机。
- 主要风险是把待读条目误读成已消化的结论：量化 benchmark、消融与实机指标本页全部缺失，深读状态须回到 PROGRESS.md 跟踪，结论以论文原文为准。

## 与其他工作对比

- 与 [paper-notebook-category-13-physics-based-animation](../overview/paper-notebook-category-13-physics-based-animation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照机器人操作任务。

## 关联页面

- 分类页：[paper-notebook-category-13-physics-based-animation](../overview/paper-notebook-category-13-physics-based-animation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_emergent-active-perception-and-dexterity-of-simu.md](../../sources/papers/humanoid_pnb_emergent-active-perception-and-dexterity-of-simu.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2505.12278>
- [arXiv PDF](https://arxiv.org/pdf/2505.12278)：已通读方法部分（实验与附录以略读为准）：§3 方法（任务定义、视觉感知接口、奖励/策略架构/PULSE-X）、§4 训练设定与基线；实验结果略读

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
