---
type: entity
project_id: roboworld4d
arxiv: "2612.23210"
project: https://cnlintum.github.io/RoboWorld4D/
tags: [paper, manipulation]
status: complete
updated: 2026-12-18
original:
  - ../../sources/papers/roboworld4d-arxiv-2612-23210.md
sources:
  - ../../sources/papers/roboworld4d-arxiv-2612-23210.md
  - ../../sources/sites/roboworld4d.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
summary: "一次前向为选中的空间点输出未来公制三维轨迹，再把轨迹作为目标流交给闭环动作策略。"
---

# 面向机器人操作的连贯四维场景预测 | RoboWorld4D: A Coherent 4D World Model Toward Real-Time Scene Forecasting for Robotic Manipulation

## 一句话定义

一次前向为选中的空间点输出未来公制三维轨迹，再把轨迹作为目标流交给闭环动作策略。

## 英文缩写速查

- **RMC**：Rigid Motion Coupling，刚体运动耦合。
- **DP / DiT**：Diffusion Policy / Diffusion Transformer，此处为分别报告的两种策略实现。

## 为什么重要

判断世界模型是否帮到机器人，应同时看点运动是否协调、策略能否利用目标流、以及整个控制回合时延，而不只看预测快不快。

## 核心机制

视觉历史、动作历史和语言先共享编码，再按时空查询解码点轨迹、可见性与不确定性。刚体运动耦合（RMC）学习哪些点共同运动，通过可微配准约束预测，不要求输入物体掩码。夹爪非穿透与加速度残差是附加约束。预测的三维目标流进入动作策略，在实际动作块执行后用新观测刷新；目标流不是电机关节指令。

```mermaid
flowchart LR
    A["视觉历史、已执行动作和指令"] --> B["共享场景编码"]
    B --> C["时空查询解码与刚体运动耦合"]
    C --> D["公制 3D 目标流"]
    D --> E["目标流条件动作策略"]
    E --> F["执行动作块"]
    F --> A
```

## 实验与评测

- 仿真：LIBERO **96.1%**（表 5），ManiSkill3 最优为 **87.2%**（DiT 动作头，100 条示范/任务；DP 动作头 80.7%）。不同基线的示范预算与协议见附录 E。
- 速度：同 RTX 5090，366 点的预测头约 **25.6 ms**（项目页四舍五入为 26 ms），20 步扩散对照 **509 ms**；连上策略后，论文分别报告 DP 约 **107 ms**、DiT 约 **123 ms**，不能把预测耗时当整条控制链耗时。
- 真机：Franka FR3 四任务以 10 Hz 执行动作。表 4 中 RoboWorld4D+DP **20/40**，官方 DP **9/40**；换用 DiT 策略时是 **18/40**，DiT 对照 **5/40**。每任务仅 10 次，不能将结果写成不限任务的成功率。

## 与其他工作对比

在 Franka FR3 四项真机操作对比（Table 4，同示范同摆放每任务 10 次）中，RoboWorld4D+DP 达到 50.0%（20/40），高于官方 DP（22.5%，9/40）与 RoboFlow4D+DP（10.0%，4/40）；RoboWorld4D+DiT 达到 45.0%（18/40，平均耗时 28.3 s），高于官方 Dita DiT（12.5%，5/40，77.5 s）与 RoboFlow4D+DiT（17.5%，7/40，47.0 s）。在仿真（Table 5）上取得 LIBERO 96.1% 与 ManiSkill3 87.2%（DiT 动作头），且 366 点一次前向预测约 25.6 ms，显著快于 20 步扩散基线（509 ms）。区别于逐像素视频预测或无刚体耦合的 4D 流方法，RoboWorld4D 用刚体运动耦合保证同物体点轨迹协调。

## 源码运行时序图

不适用。项目页 Code 标为 soon，未见官方实现与检查点。上图依据论文，不是对源码调用的复现。

## 工程实践

重做实验时固定查询布局、相机标定、执行一个动作块的步数及重规划触发条件。分别记录目标流偏差与下游任务失败。

## 局限与风险

确定性预测每个查询只给一个未来，局部刚性仅近似描述关节和可变形物体；项目页展示预测抽屉再次打开、实际维持关闭的失配。以上数字为作者报告，本次没有运行评测。

## 结论

一次前向为选中的空间点输出未来公制三维轨迹，再把轨迹作为目标流交给闭环动作策略。

- 复测时分别记录预测耗时、策略耗时、点间相对运动误差、同协议真机成功次数。
- 将论文展示、开放材料和本地复现分开记录。
- 按原文评测口径比较，不把特定设置的数字泛化到别的机器或任务。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [机器人操作](../tasks/manipulation.md)
- [世界动作模型纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [原文 v1 核对](../../sources/papers/roboworld4d-arxiv-2612-23210.md)
- [项目页核对](../../sources/sites/roboworld4d.md)

## 推荐继续阅读

先读 §3.3 和 §3.5，分清点轨迹与动作块；再读表 4、附录 G/H，核对速度与真机样本量。
