---
type: overview
tags: [humanoid-paper-notebooks, paper-index, overview]
status: complete
updated: 2026-12-10
summary: "Paper Notebooks 分类 09：状态估计（14 篇深读笔记索引）。"
original: ../../sources/papers/humanoid_pnb_autoodom.md
sources:
  - ../../sources/papers/humanoid_pnb_autoodom.md
related:
  - ./humanoid-paper-notebooks-index.md
---

# Paper Notebooks · State Estimation

**State Estimation**（`09_State_Estimation`）是 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 主页面的第 **09** 类。

## 一句话定义

**Paper Notebooks · State Estimation**：Paper Notebooks 分类 09：状态估计（14 篇深读笔记索引）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- **研究与工程定位：** Paper Notebooks 分类 09：状态估计（14 篇深读笔记索引）。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

Paper Notebooks 分类 09：状态估计（14 篇深读笔记索引）。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 本类论文索引

- [Adaptive Invariant Extended Kalman Filter for Legged Robot State Estimation](../entities/paper-notebook-adaptive-invariant-extended-kalman-filter-for-le.md) — 待深读
- [An Empirical Evaluation of Four Off-the-Shelf Proprietary Visual-Inertial Odometry Systems](../entities/paper-notebook-an-empirical-evaluation-of-four-off-the-shelf-pr.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/An_Empirical_Evaluation_of_Four_Off-the-Shelf_Proprietary_VIO_Systems/An_Empirical_Evaluation_of_Four_Off-the-Shelf_Proprietary_VIO_Systems.html)
- [AutoOdom](../entities/paper-notebook-autoodom.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/AutoOdom__Learning_Auto-regressive_Proprioceptive_Odometry_for_Legged_Locomotio/AutoOdom__Learning_Auto-regressive_Proprioceptive_Odometry_for_Legged_Locomotio.html)
- [Contact-Aided Invariant Extended Kalman Filtering for Legged Robot State Estimation](../entities/paper-notebook-contact-aided-invariant-ekf-for-legged-robots.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/Contact-Aided_Invariant_EKF_for_Legged_Robots/Contact-Aided_Invariant_EKF_for_Legged_Robots.html)
- [GAIT](../entities/paper-notebook-gait.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/GAIT__Legged_Robot_Proprioceptive_State_Estimation_with_Attention_over_Inertia/GAIT__Legged_Robot_Proprioceptive_State_Estimation_with_Attention_over_Inertia.html)
- [GTSAM](../entities/paper-notebook-gtsam-factor-graphs-for-sensor-fusion-in-robotic.md) — 待深读
- [InEKFormer](../entities/paper-notebook-inekformer.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/InEKFormer__A_Hybrid_State_Estimator_for_Humanoid_Robots/InEKFormer__A_Hybrid_State_Estimator_for_Humanoid_Robots.html)
- [Kimera](../entities/kimera.md) — 见 wiki 实体页
- [Learning Contact Representation for Leg Odometry](../entities/paper-notebook-learning-contact-representation-for-leg-odometry.md) — 待深读
- [Legged Robot State-Estimation Through Combined Forward Kinematic and Preintegrated Contact Factors](../concepts/state-estimation.md) — 见 wiki 实体页
- [ORB-SLAM3](../entities/orb-slam3.md) — 见 wiki 实体页
- [Physics-Informed Neural Networks with Unscented Kalman Filter for Sensorless Joint Torque Estimation in Humanoid Robots](../entities/paper-notebook-physics-informed-neural-networks-with-ukf-for-se.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/Physics-Informed_Neural_Networks_with_UKF_for_Sensorless_Joint_Torque_Estimation/Physics-Informed_Neural_Networks_with_UKF_for_Sensorless_Joint_Torque_Estimation.html)
- [The Invariant Extended Kalman Filter as a Stable Observer](../entities/paper-notebook-the-invariant-extended-kalman-filter-as-a-stable.md) — [深读笔记](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/The_Invariant_Extended_Kalman_Filter_as_a_Stable_Observer/The_Invariant_Extended_Kalman_Filter_as_a_Stable_Observer.html)
- [VINS-Fusion](../entities/vins-fusion.md) — 见 wiki 实体页

## 架构与路线图

```mermaid
flowchart TD
    Root["09 状态估计 (14 篇)"] --> InEKF["不变扩展卡尔曼滤波 (InEKF)"]
    Root --> Factor["因子图与视觉惯性 SLAM/VIO"]
    Root --> Prop["腿足本体感知与接触表征"]
    Root --> Hybrid["混合学习与力矩估计"]
    InEKF --> InEKFN["稳定观测器理论 / Contact-Aided InEKF / Adaptive InEKF"]
    Factor --> FactorN["GTSAM / ORB-SLAM3 / VINS-Fusion / Kimera / 专有 VIO 评测"]
    Prop --> PropN["AutoOdom / GAIT / 接触表征学习 / 正运动学与接触因子"]
    Hybrid --> HybridN["InEKFormer (混合状态估计) / PINN + UKF (无传感器力矩估计)"]
```

## 评测

- **核心结论摘要：** Paper Notebooks 分类 09：状态估计（14 篇深读笔记索引）。
- **评测说明：** 本条目为专题/索引精编节点，详细定量消融与硬件参数请核对所列一手原文与参考来源。

## 与其他工作对比

- 与 [humanoid-paper-notebooks-index](./humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 结论

**总判：** Paper Notebooks 分类 09：状态估计（14 篇深读笔记索引）。

- **核心要点 1：** 明确了问题边界与核心建模机制。
- **核心要点 2：** 通过实验或基准对比验证了方法有效性。
- **核心要点 3：** 在泛化性、开源可得性与真机工程约束方面仍需结合具体场景评估。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 总索引：[humanoid-paper-notebooks-index.md](./humanoid-paper-notebooks-index.md)
- 笔记主页：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html>

## 参考来源

- [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)
- 站点来源归档：[humanoid-robot-learning-paper-notebooks](../../sources/sites/humanoid-robot-learning-paper-notebooks.md)
- 本类论文来源笔记（节选）：[线性 / 扩展卡尔曼滤波一手资料索引](../../sources/papers/kalman_filter_ekf_primary_refs.md)、[Contact-Aided Invariant EKF](../../sources/papers/humanoid_pnb_contact-aided-invariant-ekf-for-legged-robots.md)、[AutoOdom：自回归本体感知里程计](../../sources/papers/humanoid_pnb_autoodom.md)

## 推荐继续阅读

- [机器人论文阅读笔记总站](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)
