---
type: entity
tags:
  - paper
  - quadruped
  - locomotion
  - stairs
  - depth-perception
  - reinforcement-learning
  - sjtu
status: complete
updated: 2026-11-18
project_id: stairmaster
arxiv: "2606.25765"
project: https://sivan666666.github.io/StairMaster/
related:
  - ../overview/hub-sim2real.md
  - ../concepts/sim2real.md
  - ../concepts/physics-fidelity-sim2real-gap.md
  - ../queries/robot-perception-stack-selection-loop.md
original:
  - ../../sources/papers/stairmaster_arxiv_2606_25765.md
sources:
  - ../../sources/papers/stairmaster_arxiv_2606_25765.md
summary: "StairMaster（2026，上海交通大学）：三阶段 RL 框架，用 cross-attention 与空间感知循环单元处理噪声深度，使 Unitree Go2 零样本攀爬坡度达 55° 的镂空楼梯。"
---

# StairMaster（四足机器人攀爬镂空楼梯）

## 一句话定义

**StairMaster 用三阶段 RL 训练四足机器人攀爬镂空楼梯：在噪声稀疏的深度输入下避免腿被卡住，并通过落脚点相关奖励改善踩点。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习，三阶段训练框架 |
| sim-to-real | Simulation-to-Real | 仿真到真机迁移；本文含深度传感器模型 |
| SRU | Spatial-aware Recurrent Unit | 空间感知循环单元，维持时空记忆（展开式据摘要） |
| Go2 | Unitree Go2 | 真机部署的四足平台 |

## 为什么重要

- 镂空楼梯的风险在于腿部被卡住，而深度感知稀疏且噪声大；两者叠加使 RL 策略难以学会踩点。
- 作者声称这是首个在真实世界实现此类陡峭镂空楼梯攀爬的 RL 策略（作者声称，未独立核实）。

## 流程总览

```mermaid
flowchart TD
    subgraph ST1["Stage 1: 特权 Teacher (PPO, 仿真)"]
        T1["特权 heightmap -> CNN (keys / values)"]
        T2["本体感知 o_t -> MLP (query)"]
        T1 --> T3["Cross-Attention -> MLP"]
        T2 --> T3
        T3 --> T4["Teacher actor / critic (PPO + 定制奖励)"]
    end
    subgraph ST2["Stage 2: Student 蒸馏 (MSE, 模仿 teacher 动作)"]
        N1["仿真深度 -> 深度噪声建模与预处理 (见下)"] --> S1["CNN 提取视觉特征 f_v (keys / values)"]
        S2["本体感知 o_t -> MLP f_p (query)"]
        S1 --> S3["Multi-head Cross-Attention"]
        S2 --> S3
        S3 --> S4["Spatial-aware LSTM (SRU): 空间变换门 s_t 对齐历史隐状态与细胞状态"]
        S4 --> S5["Student actor: 关节角指令"]
    end
    subgraph ST3["Stage 3: PPO 微调 (仿真, 特权信息 critic)"]
        F1["蒸馏得到的 student 与环境交互, PPO 更新, 修正次优行为"]
    end
    T4 -->|"蒸馏 MSE loss"| S5
    S5 --> F1
    F1 --> DEP["零样本部署真机 Go2 (深度相机 10 Hz, 关节指令 50 Hz)"]
    subgraph RW["Stage 1 / 3 额外奖励"]
        R1["3D waypoint 主动感知 (pitch) 奖励"]
        R2["镂空缝隙运动学惩罚"]
        R3["楼梯边缘惩罚"]
    end
    RW -.-> T4
    RW -.-> F1
    subgraph NZ["深度噪声建模"]
        D1["Gaussian / Uniform / Hole / Edge / Stereo matching / Gaussian shift 噪声"] --> D2["裁剪, 截断, resize, Gaussian blur"]
    end
    NZ -.-> N1
```

图依据：论文 Method（Overview、Visuospatial Encoder、Depth Noise Modeling、Customized Reward Design）/ Fig.2-4；部署频率据 Fig.2 标注

## 方法与机制

- **Cross-Attention：** 从噪声深度输入中提取结构特征。
- **Spatial-aware Recurrent Unit：** 维持时空记忆，补偿感知盲区。
- **深度传感器仿真模型：** 缩小 sim-to-real 的感知差距。
- **奖励：** 3D waypoint 引导的主动感知奖励，并惩罚镂空缝隙与楼梯边缘。

## 实验与评测

- 真机：Unitree Go2，零样本从仿真迁移。
- 结果：可攀爬坡度最高 55° 的镂空楼梯（据摘要）。

## 与其他工作对比

- 摘要未列出与其他楼梯攀爬方法的数值对比；「首个」为作者声称。

## 结论

本文的核心是用感知结构与记忆来处理镂空楼梯的深度缺陷，而不是只靠更大的策略网络。

- 在稀疏噪声深度下，结构化注意力与空间记忆是关键设计（据摘要）。
- 深度传感器模型是零样本迁移的一部分，不能省略。
- 证据来自摘要与单平台（Go2）真机部署，其他机器人尚未验证。

## 工程实践

- 项目页：[sivan666666.github.io/StairMaster](https://sivan666666.github.io/StairMaster/)。
- 项目页 GitHub 仓库 `Sivan666666/StairMaster` 是学术项目页模板，**未包含训练或部署代码、权重或数据**（已核实：仓库仅含网页文件）。
- 因此复现需依赖论文描述，代码公开状态为「未开源」。

### 源码运行时序图

**不适用**：已核对 arXiv:2606.25765 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 局限与风险

- 代码与权重未公开，无法直接复现。
- 摘要中的「55°」来自单一平台（Go2）；推测在更高重心或不同足型上需重新评估。
- 推测：依赖的深度传感器模型需要与真机传感器参数匹配，参数偏差会影响迁移。

## 关联页面

- [楼梯与障碍 Locomotion（感知 / 盲走中心节点）](../tasks/stair-obstacle-perceptive-locomotion.md) — 镂空楼梯要求同时检查落脚、腿部避卡和噪声深度，单平台最大坡度不能直接外推其他本体。
- [PPO（Proximal Policy Optimization）](../methods/ppo.md) — 三阶段分别为特权 PPO、动作蒸馏和 PPO 微调，训练预算与各阶段输入应分开记录。

- [Sim2Real 知识链](../overview/hub-sim2real.md) — 仿真到真机迁移的知识背景
- [Sim2Real 概念](../concepts/sim2real.md) — 深度传感器仿真与零样本迁移
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — ①层「有深度图 ≠ 深度处处可信」：本文用深度传感器仿真与空间记忆应对镂空楼梯处稀疏、噪声深度；④层策略直接消费深度

## 参考来源

- [StairMaster 论文来源归档](../../sources/papers/stairmaster_arxiv_2606_25765.md)
- [arXiv PDF](https://arxiv.org/pdf/2606.25765)：已通读方法部分（实验与附录以略读为准）：Method 全部小节；实验与附录略读

## 推荐继续阅读

- [arXiv 2606.25765](https://arxiv.org/abs/2606.25765)
- [项目页](https://sivan666666.github.io/StairMaster/)
