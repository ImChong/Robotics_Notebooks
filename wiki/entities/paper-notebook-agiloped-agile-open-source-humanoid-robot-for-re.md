---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
arxiv: "2509.09364"
summary: "AGILOped：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_agiloped-agile-open-source-humanoid-robot-for-re.md
sources:
  - ../../sources/papers/humanoid_pnb_agiloped-agile-open-source-humanoid-robot-for-re.md
related:
  - ../overview/paper-notebook-category-12-hardware-design.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# AGILOped

**AGILOped: Agile Open-Source Humanoid Robot for Research** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：12_Hardware_Design）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

AGILOped 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论。

## 流程总览

```mermaid
flowchart TD
    HL["高层控制：开源 ROS 软件栈（插件化步态 / 运动控制器，关键帧轨迹编辑器）"] --> PI["RosPi 低层控制器：Raspberry Pi 3B+（CAN 总线主站）"]
    JET["可选 NVIDIA Jetson AGX Orin（更高算力需求）"] -->|Ethernet| PI
    IMU["低成本 AHRS：RP2040 + BNO085（最高 1 kHz 姿态输出）"] -->|USB / rosserial| PI
    PI --> IMP["阻抗控制器：τ = min(K_P·Δq + K_D·Δq̇ + τ_ff, τ_max)"]
    IMP -->|"2 路 CAN 总线，每路 5 台电机"| ACT["10 × MyActuator RMD X6-40 准直驱执行器"]
    ACT -->|"位置 / 速度 / 力矩反馈"| PI
    ACT --> LEG["双 4 连杆并联腿：q_h = q_th，q_k = q_sh − q_th，q_a = −q_sh"]
    PI --> SAFE["软件安全：通信中断 100 ms 停机 / 温度电压监测"]
```

图依据：论文 §IV Control Architecture（A–C）/ Fig. 5、式 (1)–(3)。本文为硬件平台论文，图为系统控制架构而非学习算法。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 12_Hardware_Design |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/12_Hardware_Design/agiloped-agile-open-source-humanoid-robot-for-re` |
| arXiv | <https://arxiv.org/abs/2509.09364> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页当前提供的是「待读条目」而不是论文解读：它把 AGILOped 这条 12_Hardware_Design 条目挂进知识库以保持检索连通，实质技术判断要等深读笔记落地。**

- 页面已确认的信息仅有分类（12_Hardware_Design）、arXiv 编号与计划文件夹路径；这台开源人形平台的硬件设计取舍与量化指标均尚未记录。
- 适用边界很窄：可用于按分类检索，不能作为该论文技术结论的引用依据。
- 深读笔记完成后，本页会补上笔记链接与实质要点。

## 与其他工作对比

- 与 [paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：AGILOped 构建了由 ROS 高层步态规划、RosPi CAN 底层关节阻抗控制与高频 IMU 反馈组成的开源人形控制系统架构。
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)：AGILOped 作为搭载准直驱电机与双四连杆并联腿的开源双足平台，面向敏捷人形移动研究。

## 参考来源

- [humanoid_pnb_agiloped-agile-open-source-humanoid-robot-for-re.md](../../sources/papers/humanoid_pnb_agiloped-agile-open-source-humanoid-robot-for-re.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2509.09364>
- [arXiv PDF](https://arxiv.org/pdf/2509.09364)：已通读方法部分（实验与附录以略读为准）：§III Design（A–C）、§IV Control Architecture（A–C）、§V Evaluation 略读

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
