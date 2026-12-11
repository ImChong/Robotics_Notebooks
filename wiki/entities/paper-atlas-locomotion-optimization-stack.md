---
type: entity
tags: ["paper", "humanoid", "atlas", "mpc", "state-estimation", "boston-dynamics", "hmi-papers"]
status: complete
updated: 2026-12-12
venue: "Autonomous Robots · 2016"
doi: 10.1007/s10514-015-9479-3
original:
  - ../../sources/papers/kuindersma-atlas-locomotion-optimization-2016.md
summary: "Atlas Locomotion（HMI P005）：把足步/全身规划、状态估计与高频反馈控制放进同一条 Atlas 闭环，强调坐标系、频率与状态接口必须统一。"
related:
  - ./boston-dynamics.md
  - ../concepts/whole-body-control.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/lqr-ilqr.md
  - ../methods/inverse-dynamics-control.md
  - ../concepts/state-estimation.md
  - ../entities/humanoid-motion-intelligence.md
sources:
  - ../../sources/papers/kuindersma-atlas-locomotion-optimization-2016.md
  - ../../sources/papers/hmi_p005_atlas-locomotion-optimization-stack.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---
# Atlas 人形机器人运动优化栈 / Optimization-based Locomotion Planning, Estimation, and Control Design

## 一句话定义

这项研究把液压 Atlas 的足步规划、浮基状态估计和受动力学与接触约束的反馈控制接成闭环，同时给出了真机行走和不同条件下的仿真证据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| TV-LQR | Time-Varying Linear Quadratic Regulator | 从名义轨迹导出随时间变化的代价 |
| QP | Quadratic Program | 当前控制周期将代价与物理约束一起求解 |
| EKF | Extended Kalman Filter | 结合惯性和运动学更新浮基状态 |
| CoP | Center of Pressure | 足底压力中心，用于行走参考与结果观察 |
| GPF | Gaussian Particle Filter | 通过点云与先验地图对齐提供位置校正 |

## 为什么重要

同一个规划器即便能找到几何可行的足步，也无法消除估计漂移或保证力矩和摩擦可行。这篇论文把三个不同时间尺度上的问题分别处理，再展示它们如何通过参考轨迹和实时状态耦合。

## 核心原理

1. **规划（§3）：** 把非凸地形拆成凸的安全落脚区，再用混合整数约束选择每步所在区域及相邻脚可达性。常规走路由足步生成参考；预设接触序列的跑跳改用质心动力学与全身运动学的直接配点，不等价于求全套关节动力学。
2. **反馈（§4）：** 从降阶模型的名义轨迹推导时变 LQR 的代价，把它放入全身 QP，与浮基动力学、接触、摩擦和输入限制一起求解。它不是对闭式 LQR 输出逐项截断。下层液压关节环将参考转成阀命令。
3. **估计（§5）：** 用 IMU 和着地约束更新状态；与先验地图配准的低频 LiDAR 校正减小长期漂移。估计器留有历史以处理迟到的观测，实验中的主估计缓慢跟随接收了 LiDAR 校正的第二套估计。

```mermaid
flowchart LR
  M["地形与目标"] --> P["凸落脚区与混合整数足步规划"]
  P --> R["足步与名义行走参考"]
  B["预设接触的跑跳规划"] --> R
  R --> Q["降阶 LQR 代价与全身 QP"]
  S["IMU、关节反馈与足底接触"] --> E["浮基 EKF"]
  L["LiDAR 与先验地图"] --> E
  E --> Q
  Q --> C["关节参考与液压执行"]
  C --> S
```

## 工程实践

面向实机记录每个接口的坐标系、消息时标与更新周期；传感器的传输延迟不能被高频关节环抵消。表 2 的下肢关节滤波、位姿 EKF、LiDAR 链分别是 **1 kHz/0.16 ms、333 Hz/0.54 ms、40 Hz/18.4 ms**；这些是作者报告的分模块数字，不能相加成整机控制周期。论文 §4.6 的 **1 kHz** 另指实机关节环，不是整套非线性规划每毫秒求解一次。

### 源码运行时序图

[Drake 历史 MATLAB 快照](https://github.com/RobotLocomotion/drake/tree/d7f3c011d37d471d7b9293ecf2066c98d88b2a05/drake/examples/Atlas) 是作者所指工具箱中的一个公开仿真入口，不是论文真机全栈。默认示例按 Atlas URDF 建模后编译；仿真反馈连接模型与分离的计划求值/QP 控制，结尾播放并检查质心跟踪误差。本次只做静态核对。

```mermaid
sequenceDiagram
    participant A as runAtlasWalking.m
    participant B as Biped.runWalkingDemo
    participant P as 足步与 ZMP 规划
    participant S as simulateWalking
    participant Q as 计划求值与即时 QP
    A->>B: 编译模型并启动示例
    B->>P: 初始状态与双脚目标
    P-->>B: 先求足步，再生成行走参考
    B->>S: 参考与初始状态
    S->>Q: 构造反馈控制系统并仿真
    S-->>B: 轨迹与质心 RMS 误差
    B->>B: 回放并检查误差容限
```

## 实验评测与对比

| 验证对象 | 作者结果 | 口径 |
| --- | --- | --- |
| 真机定位（§6.1、图 9） | 六种场景合计 57 分钟、155 米；典型纯运动学漂移 1.2–1.5 cm/步 | 使用 BDI 行走控制器比较估计；操作时遮挡可使 LiDAR 校正稍差 |
| 真机动态步行（§6.2） | 0.40 m/s 对现有准静态控制器 0.03 m/s，步长约 70 cm | 同一代 Atlas 的比较，不是当代全平台速度纪录 |
| 真机六级砌块台阶（§6.3、图 12） | 启用 LiDAR 的估计走完；纯运动学估计在第四级后未走完 | 固定足步计划的两种估计方式；不表示自主识别全部台阶 |
| 跑步与跳跃（§6.4、图 13–15） | 例如 2 m/s 的跑步参考在带力矩限的 Atlas 模型中被稳定跟踪 | 仿真，不是真机跑跳测速 |

## 局限与风险

地形实验的区域种子可以由人选择，LiDAR 依赖可用先验地图和可见结构；高精度示例不能外推到任意楼梯或无图部署。规划用的简化动力学不能取代关节约束验证。历史 Drake 示例显示有公开算法与仿真代码，但不能把复现示例等同于复现当年的整机软硬件。

## 结论

这篇论文适合作为「足步参考 → 状态估计 → 全身 QP → 关节环」完整工程接口的实例。复现前先选择要隔离的证据：仿真跟踪、真机定位对照，还是固定足步计划的真机闭环。

## 关联页面

- [全身控制](../concepts/whole-body-control.md) · [状态估计](../concepts/state-estimation.md) · [人形行走](../tasks/humanoid-locomotion.md)
- [LQR 与 iLQR](../methods/lqr-ilqr.md) 提供名义轨迹代价的背景；[逆动力学控制](../methods/inverse-dynamics-control.md) 对照本文如何把模型、接触与输入约束放进即时 QP。
- [Boston Dynamics](./boston-dynamics.md) · [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)：策展编号 P005。

## 参考来源

- [原文与历史代码归档](../../sources/papers/kuindersma-atlas-locomotion-optimization-2016.md)
- [HMI P005 策展记录](../../sources/papers/hmi_p005_atlas-locomotion-optimization-stack.md)

## 推荐继续阅读

先看论文图 6 的三条信号路径，再看 §6.1 与 §6.3 为什么分别验证估计精度和闭环走台阶。
