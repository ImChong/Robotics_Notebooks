---
type: entity
project_id: monorace
tags: [paper, autonomous-drone, drone-racing, monocular-vision, state-estimation, reinforcement-learning, control]
status: complete
updated: 2026-11-30
arxiv: "2601.15222"
doi: "10.1126/scirobotics.aee9250"
related:
  - ../tasks/autonomous-drone-racing.md
  - ./paper-swift-drone-racing.md
  - ../concepts/state-estimation.md
  - ../methods/reinforcement-learning.md
  - ./gym-pybullet-drones.md
  - ../../roadmap/depth-drone-racing.md
sources:
  - ../../sources/papers/monorace_arxiv_2601_15222.md
  - ../../sources/sites/tudelft-monorace.md
original:
  - ../../sources/papers/monorace_arxiv_2601_15222.md
summary: "MonoRace 用单目滚动快门相机、IMU 与无人机模型完成高速状态估计，并由 500 Hz 小型神经网络直接输出电机命令；论文报告其赢得 2025 年 A2RL 自主无人机竞速赛。"
---

# MonoRace（Winning Champion-Level Drone Racing with Robust Monocular AI）

**MonoRace** 是代尔夫特理工大学提出的自主竞速无人机系统：它将单目视觉与 IMU 状态估计、赛道几何离线校准和 500 Hz 直接电机控制组合起来，在不使用 GPS 或外部运动捕捉的条件下完成高速竞速。

## 一句话定义

用前视单目相机和 IMU 感知赛道与自身运动，再由轻量神经网络直接控制电机，实现机载、低延迟的自主竞速飞行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IMU | Inertial Measurement Unit | 提供角速度与加速度观测，和视觉及无人机模型共同支持状态估计 |
| A2RL | Abu Dhabi Autonomous Racing League | MonoRace 论文报告的 2025 年自主无人机竞速赛事 |
| RL | Reinforcement Learning | 用于训练直接生成电机命令的神经控制网络 |
| GPS | Global Positioning System | MonoRace 无需依赖的全球卫星定位系统 |
| AI | Artificial Intelligence | 论文所比较的自主竞速系统类别 |

## 为什么重要

- **在有限传感器下做高动态飞行：** 单目滚动快门相机与 IMU 的组合，降低了对双目深度、GPS 和外部定位设施的依赖。
- **控制链路短：** 网络直接生成电机命令，减少传统多层控制器在感知与动作之间引入的延迟。
- **实机竞赛检验：** 工作在公开竞赛赛道中报告最高约 100 km/h 的速度，并处理相机干扰和 IMU 饱和，展示了资源受限机载 AI 的高动态应用。

## 方法栈

MonoRace 的机载闭环由视觉门框感知、状态估计与直接电机控制组成；另有离线流程用赛道几何和飞行数据优化估计参数。

| 阶段 | 输入 | 方法 | 输出 |
|------|------|------|------|
| 门框感知 | 前视单目滚动快门图像 | 神经网络分割赛道门框 | 门框图像区域 |
| 状态估计 | 门框分割、IMU、无人机模型 | 融合视觉与机体运动信息 | 位置与运动状态 |
| 参数细化 | 机载飞行数据、已知门框几何 | 离线优化状态估计参数和相机外参 | 经过校准的估计器参数 |
| 控制 | 估计状态 | 强化学习训练的小型神经网络，直接输出电机命令 | 机载执行器输入 |

### 流程总览

```mermaid
flowchart LR
  cam["单目滚动快门相机"] --> gate["神经网络门框分割"]
  imu["IMU"] --> estimate["视觉 + IMU + 无人机模型状态估计"]
  gate --> estimate
  model["无人机模型"] --> estimate
  estimate --> policy["500 Hz 神经控制网络"]
  policy --> motors["电机命令"]
  flight["机载飞行数据"] --> calibrate["已知门框几何的离线参数优化"]
  gates["门框几何"] --> calibrate
  calibrate --> estimate
```

离线优化使用已知赛道几何对机载数据进行校准，尤其细化相机外参；在线飞行时，估计状态进入直接生成电机命令的控制网络。

## 实验与评测

论文报告的实飞与消融结果如下：

- 在 2025 年 4 月 **Abu Dhabi Autonomous Racing League（A2RL）** 76 × 18 × 5.4 m 室内赛场淘汰赛中夺冠，击败全部对手 AI 战队及三位人类 FPV 世界冠军飞手。
- 全自主机载飞行最快速度达到 **28.23 m/s（~101.6 km/h）**，完全依托单目滚动快门相机（如 MIPI 接口 CMOS）与 IMU，全程无 GPS 或外部动捕。
- **离线自监督相机外参校准：** 基于已知门框地图将滤波状态重投影后与门框分割掩码计算 IoU，经 **40 次贝叶斯优化迭代**，真机实飞样本平均 IoU 从 **0.64 提升至 0.78**，俯仰/滚转/偏航外参角精度恢复至约 1° 以内。
- **IMU 饱和容错：** 极端 Split-S 等 7g 级机动下加速度计频繁触及 16g 饱和上限导致状态发散；改用动力模型预测加速度替补饱和读数并放大滤波协方差后，冠军模型 M17 的实飞成功率由 **50%（2/4）提升至 100%（3/3）**。
- **MIPI 电磁干扰容错：** 即使 8%–75% 帧因电源布线弯曲受损，分割网络 + 2D 仿射先验 RANSAC + 卡尔曼门控协同过滤使机体仍可继续稳定穿越门框。

## 工程实践

- **撞机后赛道内免标定板快速恢复：** TPU 云台擦碰偏折后，不需要拆机重走 Kalibr 棋盘格，只需用较保守的策略网络慢速巡飞一圈收集门框分割与 EKF 日志，离线跑 40 轮掩码 IoU 贝叶斯优化即可重置外参。
- **高过载机体防 IMU 饱和策略：** 选用或标定高速竞速机时务必监控机体系加速度峰值；一旦 IMU 实测与模型推力偏差超过阈值，立即以残差气动模型预测递推状态并调高视觉位置观测信任度，防止滤波器在 Split-S 弯底直接发散撞门。
- **抗 MIPI/SSD 电磁串扰：** 将长柔性 MIPI 相机排线远离开关电源与大电流 SSD 主线，并在端到端门框检测器之后强制加入 2D 仿射变换 RANSAC 离群点剔除。

## 结论

**MonoRace 的关键在于把可靠的单目状态估计和高速控制压进小型机载闭环，并以竞赛实飞验证其性能。**

1. **相机不是独立定位器** — 门框图像、IMU 和无人机模型共同参与状态估计，不能把系统简化成单目视觉直接回归全局位姿。
2. **离线赛道几何用于估计器校准** — 已知门框几何与飞行数据帮助细化参数，特别是相机外参；这属于校准流程，不是实时外部定位。
3. **500 Hz 是控制网络的命令频率** — 它描述网络生成电机命令的频率，不代表视觉感知、训练或所有传感器都以同一频率运行。
4. **竞赛成绩有明确边界** — 论文报告在 A2RL 赛道和直接淘汰赛中获胜；不能据此推断所有环境下都优于人类飞手。
5. **代码复现入口尚未确认** — 论文与校方报道未列出公开仓库，因此目前只能依据论文和报道理解方法，不能按源码复现部署。

## 源码运行时序图

**不适用：** 本次核查的论文与 TU Delft 官方报道未提供公开代码仓库或运行入口，因此没有可对齐的源码训练、推理或部署时序。

## 局限与风险

- **感知与外参误差：** 高速下图像模糊和滚动快门畸变会影响门框分割；离线外参优化依赖赛道几何及飞行数据质量。
- **竞赛泛化范围：** 报告结果针对特定竞速赛道和比赛条件；跨赛道、光照、机体与执行器的泛化仍需单独评估。
- **复现资料边界：** 当前给定来源未提供代码、权重或数据下载入口；不能仅凭论文结果推断系统可直接复现。
- **控制安全性：** 直接输出电机命令缩短了链路，但同时要求严格验证状态估计、网络输出限幅、失效检测和安全接管。

## 与其他工作对比

论文将 MonoRace 放在此前使用双目相机和 IMU、并在受控室内击败人类竞速冠军的自主竞速路线之后。MonoRace 的变化是用单目滚动快门相机面对竞赛环境，以已知赛道几何辅助离线状态估计校准，并将控制压缩为 500 Hz 直接电机命令。比较时应同时看传感器配置、定位设施、控制频率和赛道条件，不能只比较最高速度。

## 关联页面

- [State Estimation（状态估计）](../concepts/state-estimation.md) — MonoRace 的单目视觉、IMU 与无人机模型估计链路
- [Reinforcement Learning](../methods/reinforcement-learning.md) — 直接控制网络的训练范式
- [Gym-PyBullet-Drones](./gym-pybullet-drones.md) — 无人机仿真与控制研究环境

- [机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)：了解传感融合、定位与漂移。

## 参考来源

- [MonoRace 论文摘录（arXiv:2601.15222）](../../sources/papers/monorace_arxiv_2601_15222.md)
- [TU Delft 官方报道归档](../../sources/sites/tudelft-monorace.md)
- [Science Robotics DOI](https://doi.org/10.1126/scirobotics.aee9250)

## 推荐继续阅读

- [MonoRace 论文（arXiv）](https://arxiv.org/abs/2601.15222)
- [TU Delft 官方报道](https://www.tudelft.nl/2026/tu-delft/de-wetenschap-achter-s-werelds-snelste-autonome-racedrone)
- [Gym-PyBullet-Drones 项目](https://github.com/utiasDSL/gym-pybullet-drones)
