---
type: comparison
tags: [estimation, perception, math, optimization, filter, sensor-fusion]
status: complete
updated: 2026-12-12
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../concepts/state-estimation.md
  - ../methods/robot-state-estimation-workflow.md
  - ../formalizations/mdp.md
  - ../concepts/whole-body-control.md
original:
  - ../../sources/papers/legged-filter-vs-local-factor-graph-primary-audit.md
sources:
  - ../../sources/papers/legged-filter-vs-local-factor-graph-primary-audit.md
summary: "状态估计方法对比：以接触惯性 InEKF、视觉惯性 VINS-Mono 与激光惯性 LIO-SAM 比较信息保留、时延口径和可观测性。"
---

# Kalman Filter vs. Optimization-based Estimation (状态估计选型)

## 一句话定义

递归滤波把过去的证据压缩为后验并持续更新；滑窗估计保留一组可共同调整的变量，再把离窗信息压缩进先验。这是求解策略的区别，不是 IMU 对相机、也不是高频对低频的二分。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| EKF | Extended Kalman Filter | 扩展卡尔曼滤波 |
| InEKF | Invariant Extended Kalman Filter | 利用系统对称性选取不变误差的 EKF |
| IMU | Inertial Measurement Unit | 惯性测量单元 |
| VIO | Visual-Inertial Odometry | 视觉惯性里程计 |
| LIO | LiDAR-Inertial Odometry | 激光惯性里程计 |
| DOF | Degree of Freedom | 自由度 |

## 为什么重要

控制需要及时、连续的局部状态；导航还需要校正长期漂移。应分别测量状态新鲜度和全局一致性，避免把地图修正当成机器人在一个控制周期内真实发生的跳变。

## 核心原理

- **滤波实例：** Hartley 等 §III–VI 把接触点和机器人状态放入右不变误差模型；接触切换时增加或移除状态。惯性与接触量测不能单独观测全局位置和绕重力方向的转角。点接触模型依赖可信的支撑假设；错误接触会引入量测误差。
- **滑窗实例：** VINS-Mono §IV–VI 将视觉观测和预积分惯性约束放在同一时窗，用 Schur 补吸收离窗变量形成先验。窗口内变量可重线性化，不代表离窗先验的线性化点也能更新。论文 §VI-E/F 还给出相机频率与 IMU 频率的状态输出；优化不妨碍另设高频前推。
- **闭环机制：** VINS-Mono §VII–VIII 把几何校验的重定位结果交给单独的 4 自由度位姿图，与局部滑窗分工。LIO-SAM §III–V 则利用局部关键帧匹配和因子图吸收激光里程计、IMU 预积分及可用的绝对量测和闭环。两者都不是只凭优化即可消除漂移。

```mermaid
flowchart LR
  U["IMU 测量"] --> F["递归传播和量测更新"]
  C["接触与运动学量测"] --> F
  U --> S["预积分与滑窗联合估计"]
  V["视觉或点云观测"] --> S
  F --> L["连续局部状态"]
  S --> L
  S --> G["验证过的约束与全局位姿图"]
  G --> N["地图系定位修正"]
```

## 工程实践

先确定每项消费者的参考系和状态时限；在目标硬件上分别记录传感器采样间隔、回调后状态年龄、输出抖动、图优化尾时延和丢帧。用同一传感器日志比较局部估计与闭环后的全局漂移，并检查低纹理、滑步、启动激励不足和长时间无回环时的退化。保证控制路径不会未经坐标系转换就接收地图跳变。

## 局限与风险

滤波器不必只保留单一位姿，滑窗也不等于全历史平滑。精度和实时性依赖传感器配置、时钟、标定、初值、模型与求解预算；论文实例没有证明面向一切系统的 1 kHz、厘米级精度或必须使用 GPU。

## 关联页面

- [状态估计](../concepts/state-estimation.md)
- [机器人状态估计与定位流程](../methods/robot-state-estimation-workflow.md)
- [全身控制](../concepts/whole-body-control.md)

## 参考来源

- [版本化一手全文核对归档](../../sources/papers/legged-filter-vs-local-factor-graph-primary-audit.md)

## 推荐继续阅读

先对照 Hartley 的可观测性分析，再读 VINS-Mono 的边缘化与惯性前推；最后读 LIO-SAM 的关键帧因子和实验边界。
