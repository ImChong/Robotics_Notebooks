---
type: entity
tags: [entity, hardware, autonomous-driving, racing, drift, ros, berkeley]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-car-racing.md
  - ../overview/racing-drift-rl-open-source-landscape.md
  - ./f1tenth-gym.md
  - ../methods/model-predictive-control.md
  - ../concepts/autonomous-drifting-control.md
  - ../concepts/sim2real.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/repos/barc.md
  - ../../sources/papers/rosolia_2018_lmpc_iterative_tasks.md
  - ../../sources/sites/barc_project_com.md
  - ../../sources/papers/racing_drift_rl_open_source_landscape.md
original:
  - ../../sources/papers/rosolia_2018_lmpc_iterative_tasks.md
  - ../../sources/repos/barc.md
summary: "加州大学伯克利 BARC：1/10 RC 自主赛车开源硬件与 ROS 全栈，面向漂移、换道、避障与云数据闭环教学研究。"
---

# Berkeley Autonomous Race Car（BARC）

**BARC**（Berkeley Autonomous Race Car）是 **UC Berkeley** 的 **1/10 尺度自主赛车** 开源研究与教学平台，涵盖机械/电气 CAD、ROS 控制、Arduino 执行层与 **Dator** 云数据记录。

## 一句话定义

> BARC 的价值不在单一 SOTA 漂移算法，而在 **可复制的极限驾驶实验台**：从 BOM 焊接到 ROS bag 上云，把车辆动力学与控制理论课程接到真实 RC 车上。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BARC | Berkeley Autonomous Race Car | 伯克利自主赛车项目 |
| ROS | Robot Operating System | 机器人中间件；BARC 控制栈核心 |
| ESC | Electronic Speed Controller | 电调；Arduino 下发油门 |
| MPC | Model Predictive Control | 伯克利 MPC 实验室相关控制研究 |

## 为什么重要

1. **全栈开源**：`workspace/` ROS 包 + `arduino/` 固件 + `CAD/` 加工文件 + `docs/` 车辆模型说明。
2. **极限机动目标**：官方定位包含 **漂移、换道、避障**，区别于仅循迹的入门小车。
3. **云数据维度**：Dator 服务标准化实验记录，利于班课与可重复研究。

## 核心原理

| 子系统 | 路径 | 作用 |
|--------|------|------|
| ROS 控制 | `workspace/src/barc/src/control/` | 含 `lateral_PID.py`、`pid.py`、`low_level.py` 及 LMPC 迭代控制接入 |
| 状态估计 | `workspace/src/barc/src/estimation/` | 含 `ekf_Dyn.py` / `ekf_Kin.py` 融合轮速编码器与 IMU |
| 嵌入式 | `arduino/` | ESC/舵机 + 编码器/超声 |
| 机械 | `CAD/` | 底盘与传感器支架 |
| 数据 | `Dator/` & `MATLAB/` | 云端实验记录与 ROS bag 轨迹后处理 |

- **LMPC 实验验证底座：** Rosolia & Borrelli（IEEE TAC 2018）即以 BARC 作为代表实验体系，在迭代多圈中构造样本安全集 \(SS^j\) 与凸包松弛终端价值 \(Q^j(x)\)，让小车贴近摩擦圆边界并保持递归可行性。
- **开源状态（2026-08-23 项目页核查）：** [barc-project.com](http://www.barc-project.com/) 指向 GitHub；仓库 **MIT 已开源**，硬件按 BOM 自建。

## 工程实践

- **动态 vs 运动学 EKF 切换检查：** 使用 `ekf_Dyn.py` 进行高速过弯或微漂移估计前，务必用编码器标定低速轮速脉冲系数；轮速打滑瞬间纯依靠后轮编码器推算纵速会明显高估真实车速，须与 IMU/视觉或动捕交叉校验。
- **作为 LMPC 与经典闭环实车试验台：** 先在 `workspace/` 用保守 `pid.py` + `lateral_PID.py` 安全跑通 1–2 圈构建初版可行历史轨迹集 \(SS^0\)，再切入迭代 LMPC 压缩单圈耗时（见 [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 3 & Stage 6）。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant ROS as ROS 控制节点
    participant Ard as Arduino
    participant ESC as 电调/舵机
    participant Enc as 编码器/超声
    participant Dator as Dator 云服务

    ROS->>Ard: 油门/转向指令
    Ard->>ESC: PWM 驱动
    Enc-->>Ard: 轮速/距离
    Ard-->>ROS: 传感器话题
    ROS->>Dator: 记录实验事件与 bag
```

onboard 启动见仓内 `scripts/`；算法开发从 `workspace/` catkin 包入手。

## 常见误区或局限

- **误区：BARC = 纯仿真** — 核心是 **真机**；仿真竞速见 [F1TENTH Gym](./f1tenth-gym.md)。
- **局限：** ROS1 世代栈，与 ROS 2 Humble 的 [autonomous_f1tenth](https://github.com/UoA-CARES/autonomous_f1tenth) 不直接互通。

## 关联页面

- [赛车漂移 RL 开源景观](../overview/racing-drift-rl-open-source-landscape.md)
- [F1TENTH Gym](./f1tenth-gym.md)
- [MPC](../methods/model-predictive-control.md)
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：对照上层 ROS 控制节点、传感器话题与底层 Arduino 电调舵机执行器之间的分层架构。

## 参考来源

- [sources/repos/barc.md](../../sources/repos/barc.md)
- [sources/sites/barc_project_com.md](../../sources/sites/barc_project_com.md)

## 推荐继续阅读

- [BARC GitHub Wiki](https://github.com/MPC-Berkeley/barc/wiki)
- [A Gentle Introduction to ROS](https://cse.sc.edu/~jokane/agitr/)
