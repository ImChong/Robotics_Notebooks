---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2507.10105"
summary: "要让一台没有关节力矩传感器的人形机器人也能做力矩控制，就必须把\"力矩\"从其他传感器里估出来；论文的做法是：先用 PINN 把谐波减速器最难刻画的非线性摩擦学下来，再把 PINN 的摩擦估计当作 UKF 的一个测量量喂进去，最终在 ergoCub 真机平衡实验上让腿部 6 个关节的力矩跟踪 RMSE 落到 0.08–1.41 Nm，整体优于工业界默认基线 RNEA。"
original: ../../sources/papers/humanoid_pnb_physics-informed-neural-networks-with-ukf-for-se.md
sources:
  - ../../sources/papers/humanoid_pnb_physics-informed-neural-networks-with-ukf-for-se.md
related:
  - ../overview/paper-notebook-category-09-state-estimation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Physics-Informed Neural Networks with Unscented Kalman Filter for Sensorless Joint Torque Estimation in Humanoid Robots

**Physics-Informed Neural Networks with Unscented Kalman Filter for Sensorless Joint Torque Estimation in Humanoid Robots** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：09_State_Estimation）。本页为 **清单索引实体**，链向深读笔记与原始论文；详细机制待从笔记消化后补充。

## 一句话定义

要让一台没有关节力矩传感器的人形机器人也能做力矩控制，就必须把"力矩"从其他传感器里估出来；论文的做法是：先用 PINN 把谐波减速器最难刻画的非线性摩擦学下来，再把 PINN 的摩擦估计当作 UKF 的一个测量量喂进去，最终在 ergoCub 真机平衡实验上让腿部 6 个关节的力矩跟踪 RMSE 落到 0.08–1.41 Nm，整体优于工业界默认基线 RNEA。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 列入 Paper Notebooks 策展清单，便于与全库 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 及分类父节点交叉检索。
- 深读笔记提供比摘要更贴近实现的阅读路径，适合作为后续 ingest 深化起点。

## 流程总览

```mermaid
flowchart TD
    A["电机/关节速度缓冲<br/>经定制 Kalman Filter 平滑速度估计"] --> B["PINN 摩擦估计器<br/>2 层 ReLU + dropout，线性输出<br/>损失 = 数据项 + SCV 物理项"]
    B --> C["摩擦力矩 τF 预测"]
    C --> D["UKF 关节力矩估计器<br/>τF 作为测量输入<br/>状态含关节速度、电机力矩、摩擦、FT 外力、IMU"]
    E["测量：关节速度、电机电流、FT 传感器、<br/>IMU 加速度/角速度"] --> D
    D --> F["估计关节力矩 τ"]
    G["高层动量控制器 100 Hz<br/>输出期望关节力矩 τd"] --> H["低层关节力矩 PI 控制器 1 kHz<br/>τd 前馈 + τ 反馈 + 摩擦补偿"]
    F --> H
    C --> H
    H --> I["期望电机电流 id<br/>由电机/减速器动力学 Eq.2 得到"]
    I --> J["ergoCub 电机<br/>电流环 20 kHz"]
    J --> K["机器人状态"]
    K --> D
```

图依据：论文 §III-A、§III-B、§IV-A / Fig. 2

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 09_State_Estimation |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/Physics-Informed_Neural_Networks_with_UKF_for_Sensorless_Joint_Torque_Estimation/Physics-Informed_Neural_Networks_with_UKF_for_Sensorless_Joint_Torque_Estimation.html> |
| arXiv | <https://arxiv.org/abs/2507.10105> |

## 实验与评测

- 本页为 **策展清单索引** 摘要；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**这篇工作的取舍是「只把最难建模的那一段交给神经网络」：摩擦交给 PINN、其余仍由物理模型与 UKF 承担，从而让没有关节力矩传感器的人形也能做力矩控制。**

- 关键设计不是端到端回归力矩，而是把 PINN 的摩擦估计降级成 UKF 的一个测量量，滤波器仍保有物理模型结构。
- 摩擦之所以被单独挑出来学，是因为谐波减速器的非线性摩擦恰是解析模型最难刻画的部分；这也意味着方法的收益与传动形式强相关。
- 有效性判据是力矩跟踪 RMSE：ergoCub 腿部 6 个关节落到 0.08–1.41 Nm，整体优于工业界默认基线 RNEA。
- 证据来自 ergoCub 真机平衡实验，超出该场景（例如高动态步态或落地冲击）的表现本页无据可依。
- 本页为 09_State_Estimation 类目下的笔记摘要，完整消融与实现细节以深读笔记和论文 PDF 为准。

## 与其他工作对比

- 与 [paper-notebook-category-09-state-estimation](../overview/paper-notebook-category-09-state-estimation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类父节点：[paper-notebook-category-09-state-estimation](../overview/paper-notebook-category-09-state-estimation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [Robot State Estimation Workflow · 机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)：该工作将 PINN 输出的谐波减速器非线性摩擦估计作为观测量接入 UKF，实现了无关节力矩传感器人形机器人的关节力矩状态估计。
- [Neural Network Compensation Control（神经网络补偿控制）](../methods/neural-network-compensation-control.md)：论文仅用神经网络学习解析模型最难刻画的传动摩擦残差并与物理动力学模型并联，为模型补偿控制提供了典型范例。

## 参考来源

- [humanoid_pnb_physics-informed-neural-networks-with-ukf-for-se.md](../../sources/papers/humanoid_pnb_physics-informed-neural-networks-with-ukf-for-se.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/Physics-Informed_Neural_Networks_with_UKF_for_Sensorless_Joint_Torque_Estimation/Physics-Informed_Neural_Networks_with_UKF_for_Sensorless_Joint_Torque_Estimation.html>
- 论文：<https://arxiv.org/abs/2507.10105>
- [arXiv PDF](https://arxiv.org/pdf/2507.10105)：已通读方法部分（实验与附录以略读为准）：§II-C 电机与减速器动力学、§III 方法（PINN 架构、UKF）、§IV-A 控制器架构

## 推荐继续阅读

- [机器人论文阅读笔记：Physics-Informed Neural Networks with Unscented Kalman Filter for Sensorless Joint Torque Estimation in Humanoid Robots](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/Physics-Informed_Neural_Networks_with_UKF_for_Sensorless_Joint_Torque_Estimation/Physics-Informed_Neural_Networks_with_UKF_for_Sensorless_Joint_Torque_Estimation.html)
