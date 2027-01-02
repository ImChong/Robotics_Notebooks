---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2027-01-02
arxiv: "2410.00425"
summary: "ManiSkill3：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_maniskill3-gpu-parallelized-robotics-simulation.md
sources:
  - ../../sources/papers/humanoid_pnb_maniskill3-gpu-parallelized-robotics-simulation.md
related:
  - ../overview/paper-notebook-category-11-simulation-benchmark.md
  - ../overview/humanoid-paper-notebooks-index.md
authors:
  - "Stone Tao"
  - "Fanbo Xiang"
  - "Arth Shukla"
  - "Yuzhe Qin"
  - "Xander Hinrichsen"
  - "Xiaodi Yuan"
  - "Chen Bao"
  - "Xinsong Lin"
  - "Yulin Liu"
  - "Tse-kai Chan"
  - "Yuan Gao"
  - "Xuanlin Li"
  - "Tongzhou Mu"
  - "Nan Xiao"
  - "Arnav Gurha"
  - "Viswesh Nagaswamy Rajesh"
  - "Yong Woo Choi"
  - "Yen-Ru Chen"
  - "Zhiao Huang"
  - "Roberto Calandra"
  - "Rui Chen"
  - "Shan Luo"
  - "Hao Su"
---

# ManiSkill3

**ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：11_Simulation_Benchmark）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

> 署名核对（2027-01-02）：[arXiv:2410.00425v2 作者元数据](https://arxiv.org/abs/2410.00425v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

ManiSkill3 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口；平台组成见上文流程总览（依据论文 §III–§IV），不含对性能数字的结论。

## 流程总览

```mermaid
flowchart TD
  A["§III-F 统一的任务构建 API<br/>面向对象的 Articulation / Link / Joint / Actor<br/>URDF / MJCF 机器人 + GPU 并行控制器"] --> B["§III-A 12 类任务环境<br/>20+ 种机器人本体"]
  B --> C["GPU 并行仿真 + 渲染（SAPIEN）<br/>§III-B 并行渲染 / 域随机化<br/>§III-C Heterogeneous GPU Simulation"]
  C --> D["§III-G 演示数据<br/>运动规划 / 收敛的 RL 策略 / 遥操作（§III-D VR）<br/>RFCL、RLPD 在线模仿学习扩增<br/>轨迹回放工具"]
  C --> E["§IV-A RL 基线<br/>PPO / SAC / TD-MPC2"]
  D --> F["§IV-B LfD / 模仿学习基线<br/>BC / Diffusion Policy / ACT / PerAct"]
  C --> G["§III-E Sim2Real 与 Real2Sim<br/>digital twins；§IV-D 视觉 sim2real（Koch 机械臂）"]
  E --> H["§IV-C 训练速度对比"]
```

图依据：仿真基准平台组成与评测流程图（基准 / 系统），论文 §III（Core Features，Fig.2–Fig.8）、§IV（Baselines and Results）；图中不含速度、内存与成功率数字。

## 核心原理

- **GPU 并行物理与渲染联合管线（SAPIEN）：** 在同一 GPU 内存中并行步进成千上万个多体仿真环境与相机渲染管线，并通过 Heterogeneous GPU Simulation 支持不同环境资产的并行批处理，配合统一的双坐标系对齐接口（人类手腕位姿与机械臂末端 frame 空间对齐）服务 VR 遥操作与 Sim-to-Real 视觉迁移。

## 工程实践

- 提供面向对象 Task Building API、12 类任务环境及 PPO / SAC / TD-MPC2 与 BC / Diffusion Policy / ACT / PerAct 等现成基线入口；支持运动规划、RL 策略、VR 遥操作与轨迹回放扩增数据（Paper Notebooks 姊妹仓深读网页尚待单独补齐）。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 11_Simulation_Benchmark |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/11_Simulation_Benchmark/maniskill3-gpu-parallelized-robotics-simulation` |
| arXiv | <https://arxiv.org/abs/2410.00425> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是 11_Simulation_Benchmark 分类下的待读条目，不是对 ManiSkill3 的归纳：GPU 并行仿真与渲染的具体设计与数据全部待深读笔记补齐。**

- 页面可确证的只有分类归属、PROGRESS.md 上的「待深读」状态与 arXiv 编号 2410.00425；吞吐、渲染能力与任务覆盖等关键卖点均无记录。
- 适用边界：可用于按分类检索，不能当作选型依据——仿真栈选型必须回到论文与官方文档。
- 深读状态以上游 PROGRESS.md 为准；笔记完成后本页需补成完整摘要，并与同分类下已完成深读的条目对齐写法。

## 与其他工作对比

- 与 [paper-notebook-category-11-simulation-benchmark](../overview/paper-notebook-category-11-simulation-benchmark.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限与风险

- 尽管 GPU 渲染吞吐高且提供真实视觉 Sim-to-Real 接口，接触丰富的精密操作（如细微形变、真实传感器噪声）仍需在真机闭环单独标定，仿真速度数字不可直接替代控制稳定性验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，了解从示范或参考动作学习。

## 关联页面

- 分类页：[paper-notebook-category-11-simulation-benchmark](../overview/paper-notebook-category-11-simulation-benchmark.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_maniskill3-gpu-parallelized-robotics-simulation.md](../../sources/papers/humanoid_pnb_maniskill3-gpu-parallelized-robotics-simulation.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2410.00425>
- [arXiv PDF](https://arxiv.org/pdf/2410.00425)：已通读 摘要、§I、§III 全部小节、§IV 开头与 §IV-A/B/D；§IV-C 及附录（环境列表、基线细节、性能基准）仅读标题

## 推荐继续阅读

- [机器人论文阅读笔记：ManiSkill3](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/ManiSkill3__GPU_Parallelized_Robotics_Simulation_and_Rendering/ManiSkill3__GPU_Parallelized_Robotics_Simulation_and_Rendering.html)
- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
