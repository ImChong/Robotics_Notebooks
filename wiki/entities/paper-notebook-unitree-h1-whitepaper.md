---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub, unitree]
status: complete
updated: 2026-12-10
venue: "Unitree Robotics (whitepaper)"
code: "https://github.com/unitreerobotics/unitree_sdk2"
summary: "Unitree H1 是全球首款能够完成原地后空翻的全尺寸电驱动人形机器人，凭借自研的高扭矩密度电机和强大的计算能力，成为了具身智能科研领域的\"国民级\"硬件平台。"
original: ../../sources/papers/humanoid_pnb_unitree-h1-whitepaper.md
sources:
  - ../../sources/papers/humanoid_pnb_unitree-h1-whitepaper.md
related:
  - ../overview/paper-notebook-category-12-hardware-design.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Unitree H1 Humanoid Robot Whitepaper & Specifications

**Unitree H1 Humanoid Robot Whitepaper & Specifications** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：12_Hardware_Design）。本页为 **清单索引实体**，链向深读笔记与原始论文；详细机制待从笔记消化后补充。

## 一句话定义

Unitree H1 是全球首款能够完成原地后空翻的全尺寸电驱动人形机器人，凭借自研的高扭矩密度电机和强大的计算能力，成为了具身智能科研领域的"国民级"硬件平台。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 列入 Paper Notebooks 策展清单，便于与全库 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 及分类父节点交叉检索。
- 深读笔记提供比摘要更贴近实现的阅读路径，适合作为后续 ingest 深化起点。

## 核心机制

Unitree H1 是全球首款能够完成原地后空翻的全尺寸电驱动人形机器人，凭借自研的高扭矩密度电机和强大的计算能力，成为了具身智能科研领域的"国民级"硬件平台。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

### 源码运行时序图

**不适用**：主参考资料受付费墙或访问限制无法获取完整全文/源码入口，暂未核实公开可运行代码。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 12_Hardware_Design |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/12_Hardware_Design/Unitree_H1_Whitepaper/Unitree_H1_Whitepaper.html> |

```mermaid
flowchart LR
  HW["自研高扭矩密度电机 + 机载算力<br/>(12_Hardware_Design 清单入口)"] --> H1["Unitree H1 全尺寸电驱人形平台<br/>(可完成原地后空翻)"]
  H1 --> SDK["unitree_sdk2 控制与状态接口"]
  SDK --> TASK["人形运动控制与控制系统架构研究"]
```

## 实验与评测

- 本页为 **策展清单索引** 摘要；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**H1 的分量不在单项参数，而在于它把「能做原地后空翻的全尺寸电驱人形」变成了研究者买得到、跑得动的标准硬件底座——它是平台实体，不是算法贡献。**

- 起作用的是 **自研高扭矩密度电机 + 较强机载算力** 这一组合：前者支撑后空翻这类高爆发全身动作，后者让它能承载具身智能的在机实验，这也是它成为科研「国民级」平台的直接原因。
- 引用边界：本页归入 12_Hardware_Design，合适的用法是作为实验本体与硬件前提（配套 SDK 入口见 frontmatter `code` 字段），而不是当成方法论工作来对比。
- 本页仍是 **清单索引实体**：具体规格数字、量化指标与详细机制未展开，须以深读笔记与白皮书原文为准。

## 与其他工作对比

- 与 [paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 一手全文因撤稿或访问受限暂未取得，部分实现细节待后续补全。

## 关联页面

- 分类父节点：[paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)：Unitree H1 全尺寸电驱人形平台为动态双足行走与后空翻等高爆发全身移动研究提供主流硬件载体。
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：Unitree H1 配套 SDK 与机载算力接口定义了底层关节控制与高层策略部署之间的机器人控制系统边界。

## 参考来源

- [humanoid_pnb_unitree-h1-whitepaper.md](../../sources/papers/humanoid_pnb_unitree-h1-whitepaper.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/12_Hardware_Design/Unitree_H1_Whitepaper/Unitree_H1_Whitepaper.html>

## 推荐继续阅读

- [机器人论文阅读笔记：Unitree H1 Humanoid Robot Whitepaper & Specifications](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/12_Hardware_Design/Unitree_H1_Whitepaper/Unitree_H1_Whitepaper.html)
