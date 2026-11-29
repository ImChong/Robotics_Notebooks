---
type: entity
tags: [humanoid, visual-servoing, sim2real, ppo, mpc, independent-maintainer]
status: complete
updated: 2026-11-29
project_id: asimov-pingpong-balance
project: https://huggingface.co/cetiennec/asimov-pingpong-balance
code: https://huggingface.co/cetiennec/asimov-pingpong-balance
summary: "Asimov 1 用头部相机、臂与惯性测量以及延迟回放的卡尔曼滤波，在 50 Hz 下用 PPO 或 MPC 保持乒乓球在拍面上。作者公开真机日志、代码和检查点。"
original:
  - ../../sources/repos/asimov-pingpong-balance.md
  - ../../sources/datasets/asimov-pingpong-albert.md
sources:
  - ../../sources/repos/asimov-pingpong-balance.md
  - ../../sources/datasets/asimov-pingpong-albert.md
related:
  - ./asimov-v1.md
  - ./so101-pingpong-balance.md
  - ../methods/robot-state-estimation-workflow.md
  - ../methods/ppo.md
  - ../methods/model-predictive-control.md
  - ../methods/sim2real-transfer-workflow.md
---

# Asimov 1 Ping-Pong Ball Balancing · Asimov 1 人形机器人持拍平衡乒乓球

## 一句话定义

Asimov 1 通过头部相机看球，用关节状态和惯性量确定拍面，按采集时刻校正球状态并预测到当前，再以 50 Hz 控制右臂。任务是让已经放到拍面上的球不掉落，不是打球或走动中接球。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IMU | Inertial Measurement Unit | 提供姿态、角速度等，与关节状态一起恢复拍面几何 |
| KF | Kalman Filter | 用延迟的测量更新历史球状态，再推到当前 |
| PPO | Proximal Policy Optimization | 在仿真训练的控制策略 |
| MPC | Model Predictive Control | 用预测模型优化短时动作的替代控制器 |

## 为什么重要

视觉约 22 fps，而控制每 20 ms 算一次。作者记录约 105 ms 的相机观测年龄，超过五个控制周期；把旧观测直接当成当前值会混淆球的运动与观测链路的延迟。这个案例把视觉、状态估计、控制和 Sim2Real 标定放在同一套可读源码里。

## 核心原理

1. 检测线程找拍面区域内的白球，用已标定相机和历史臂/身体姿态恢复拍面坐标及测量协方差。
2. `ObsBuilder` 按关节、姿态更新拍面与重力分量。BallKF 在估计的拍摄时刻修正状态，回放保存的预测步骤到当前，再把位置和速度交给控制器；离群检测可被拒收。
3. PPO 在 MuJoCo 中采用先平衡、再加扰动的课程，建模实际手臂响应、相机期望延迟与掉帧。真机可选 PPO 或 MPC，产生五个右臂关节增量，再限幅并变成目标。卡片的约 105 ms 和快照默认 115 ms 是不同口径，并不是固定的传感器属性。

```mermaid
flowchart LR
  A["头部相机：检测球"] --> C["用历史机器人姿态投影到拍面"]
  B["关节及 IMU：估计拍面运动"] --> C
  B --> D["BallKF：历史状态预测"]
  C --> E["在观测采集时刻校正"]
  D --> E
  E --> F["重放预测到当前"]
  F --> G["PPO 或 MPC"]
  G --> H["五个右臂关节目标"]
  H --> B
```

## 源码运行时序图

下图对应 [固定版本的真机入口](https://huggingface.co/cetiennec/asimov-pingpong-balance/blob/699bf55980579c86d4f76ac6c32ed6f71e523c32/albert/run_policy.py)，只展开已经进入平衡状态的分支；仿真模式则在主循环内做按帧检测。

```mermaid
sequenceDiagram
  participant R as Menlo SDK 机器人
  participant D as run_policy 检测线程
  participant L as run_policy 控制循环
  participant K as common.ObsBuilder 与 estimator.BallKF
  participant P as PPO 或 MPC 控制器
  L->>R: get_state 并保存关节状态历史
  D->>R: camera.latest 取新图像
  D->>D: 用接收时刻减标定延迟，查历史姿态
  D->>D: detect_roi 和 ball_on_blade_cov
  D-->>L: 最新拍面球位置、协方差、估计采集时刻
  L->>K: tick 按当前拍面预测
  opt 有新检测
    L->>K: measure 在采集时刻更新并回放到当前
  end
  L->>K: build 当前观测
  K-->>L: 观测数组
  L->>P: policy(obs)
  P-->>L: 五维关节增量
  L->>R: 限幅后调用 trajectory
```

## 工程实践与验证

| 数据口径 | PPO v3：第 5 段 | MPC：第 0 段 |
|---|---:|---:|
| 真机试验窗口 | 60 秒 | 60 秒 |
| 累计平衡时长 | 57.20 秒 | 59.84 秒 |
| 最长连续段 | 56.26 秒 | 59.84 秒 |

以上用作者发布的 Parquet 日志重新计算：以 50 Hz 的 `balancing` 真值行数求累计，按最长连续真值段求单段。协议允许掉球后用手放回；这不是成功率。公开的另五段 PPO v3 加上上表一段，累计范围 **5.64–57.20 秒**，不支持从单次结果判断 PPO 和 MPC 孰优。作者另在匹配的 MuJoCo 条件比较了有支撑、站立及扰动；这些是独立仿真结果。

复现先用公开模拟器或日志验证估计和动作口径；如需拆分延迟，分别记录图像接收、检测完成、滤波更新和命令发送，再区分主机端时间与实际执行器响应。后者不能用发送调用的返回时间替代。

## 局限与风险

- 单台 Albert 的记录，姿态、相机与机械标定会影响结果；关节控制模式下未同时使用行走策略。
- 源码、PPO 检查点、校准文件、模型适配脚本和浏览器模拟器公开；Menlo 本体模型需单独获取。浏览器提供仿真 ONNX 策略，不等于复用了日志对应的每个真机检查点。
- 本次从公开数据复算时长，未重新运行模拟器或真机，也没有逐帧人工判断球是否在拍面。

## 关联页面

- [SO-101 同任务先例](./so101-pingpong-balance.md)：腕部相机、三帧位置与差分速度；不能将其仿真成功率与本页的真机累计秒数直接比较。
- [Asimov 本体](./asimov-v1.md) · [机器人状态估计](../methods/robot-state-estimation-workflow.md)
- [PPO](../methods/ppo.md) · [MPC](../methods/model-predictive-control.md) · [Sim2Real 工作流](../methods/sim2real-transfer-workflow.md)
- [Sim2Real 纵深路线：感知与视觉迁移](../../roadmap/depth-sim2real.md#stage-3-感知与视觉-sim2real)

## 参考来源

- [源码与模型归档](../../sources/repos/asimov-pingpong-balance.md)
- [真机数据与复算口径](../../sources/datasets/asimov-pingpong-albert.md)

## 推荐继续阅读

- [作者的 MPC 与仿真评测说明](https://huggingface.co/cetiennec/asimov-pingpong-balance/blob/699bf55980579c86d4f76ac6c32ed6f71e523c32/docs/mpc.md)
- [公开浏览器模拟器](https://huggingface.co/spaces/cetiennec/asimov-pingpong-balance)
