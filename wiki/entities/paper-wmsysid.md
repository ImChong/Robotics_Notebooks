---
type: entity
project_id: paper-wmsysid
arxiv: "2612.25700"
project: https://wenxichen2746.github.io/WMsysID/
status: complete
updated: 2026-12-18
tags: [paper, system-identification, sim2real, humanoid]
summary: "用冻结的域随机化条件世界模型拟合真机多步观测，估计动力学参数及不确定性，并用于离线校准或在线策略调节。"
original: ../../sources/papers/wmsysid-arxiv-2612-25700.md
sources:
  - ../../sources/papers/wmsysid-arxiv-2612-25700.md
related:
  - ../methods/sim2real-joint-sysid-experiment-design.md
  - ../methods/sim2real-transfer-workflow.md
---

# WMsysID：基于世界模型的系统辨识与人形自适应控制 | World-Model-Based System Identification and Adaptive Humanoid Control

## 一句话定义

把机器人一段动作和实测状态交给冻结的世界模型，只调质量、摩擦或负载这类物理参数，让模型预测尽量贴近实测，再把估计值用于仿真校准或在线控制。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| DR | Domain Randomization | 训练时对动力学参数取不同值 |
| COM | Center of Mass | 质心，如躯干前后偏移 |
| IMU | Inertial Measurement Unit | 机载角速度和重力方向相关观测 |

## 为什么重要

加负载后身体反应变了，不必一概把问题归咎于策略。用同一段反馈拟合模型输入，可以定位哪些参数可能变了；但不同参数可能产生近似的运动，拟合低误差也不代表找回了真值。

## 核心机制

```mermaid
flowchart LR
    A["随机化仿真数据"] --> B["训练动力学参数条件的世界模型"]
    B --> C["冻结模型，从实测时窗重放动作"]
    D["编码器与 IMU 观测"] --> C
    C --> E["用多步误差的梯度更新参数输入"]
    E --> F["从损失曲率估计不确定性"]
    F --> G["离线：择优移动 DR 区间并微调"]
    F --> H["在线：过滤参数后输入条件策略"]
```

辨识阶段不重训世界模型，也不把仿真器放进参数搜索内循环。训练该模型仍用仿真数据。离线的完整 Laplace 近似保留参数耦合；在线则用较轻量的对角曲率和标量卡尔曼滤波，并对信息不足的更新作拒绝处理。

## 实验与评测

| 协议 | 作者报告 | 读法 |
| --- | --- | --- |
| MuJoCo Unitree G1 仿真 | 参数规模从 5 扩到 94；联合估计 65 维时，归一化误差 0.073 | 不是 94 维真机辨识成绩 |
| MK1 离线 DR 精炼，表 III | 使用 6 分钟单独辨识数据，完整 Laplace 后站立指令下迈步时间占比 24.9%→5.9%；前行腿部 RMS 指令力矩 31.3→22.4 N·m | 初始策略故意训练在偏移的质心范围内，之后微调策略 |
| MK1 搬箱在线辨识，表 IV | 同一条件策略用固定中点估计为 32.2%，用在线估计为 19.0%；不接收参数的基线为 34.6% | 是零速命令期间腿仍运动的时间占比，不是跌倒概率或成功率 |
| 在线计算 | 最近 10 秒数据；Jetson AGX Thor 三个 CPU 核每次平均 2.46 秒，并行于 50 Hz 控制；负载估计收敛约 1–3 分钟 | 不在 50 Hz 电机/策略循环里逐次完成辨识 |

## 与其他工作对比

与仿真器环内 CMA-ES 不同，WMsysID 把同一段动作喂给可微代理并回传参数梯度。与只让网络从历史输出隐变量的适应策略相比，它提供物理参数和相应不确定性，但也受模拟参数范围和世界模型误差制约。

## 结论

先问“这段动作能不能区分两个参数”，再决定要不要把辨识值送进控制器。

- 把辨识时延、估计收敛时间和控制频率分开读。
- 离线改随机化和在线改策略输入是不同实验。
- 预测误差低不代表每个参数都可辨识。

## 工程实践

用[关节系统辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md)检查激励是否足够，再按 [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)分别留校准和评估记录。作者的浏览器示例让 MuJoCo G1 拟合 6 个参数，不是 94 参数训练栈，也不是真机重放。

## 局限

弱激励、参数耦合及世界模型对关节阻尼等细微变化的偏差都限制辨识。MK1 实验不证明任意机型或负载都可靠。作者页标 Code coming soon，没有可核实的论文源码运行时序。

## 关联页面

- [系统辨识](../concepts/system-identification.md)：区分参数拟合、可辨识性及观测噪声。

## 参考来源

- [论文原文、作者主页与代码状态](../../sources/papers/wmsysid-arxiv-2612-25700.md)

## 继续阅读

- [原文 §III–V](https://arxiv.org/html/2612.25700v1) 对照辨识机制与两组 MK1 真机实验；[作者页演示](https://wenxichen2746.github.io/WMsysID/#demo) 只看参数拟合与运动激励的关系。
