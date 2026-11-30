---
type: entity
tags: [entity, simulator, f1tenth, autonomous-driving, racing, reinforcement-learning, upenn]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-car-racing.md
  - ../comparisons/grip-racing-vs-drifting-control.md
  - ../overview/racing-drift-rl-open-source-landscape.md
  - ./barc.md
  - ./xcar-rlgpu.md
  - ./paper-gt-sophy.md
  - ../methods/reinforcement-learning.md
  - ../concepts/sim2real.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/repos/f1tenth_gym.md
  - ../../sources/papers/f1tenth_pmlr_2020_okelly.md
  - ../../sources/papers/racing_drift_rl_open_source_landscape.md
original:
  - ../../sources/papers/f1tenth_pmlr_2020_okelly.md
  - ../../sources/repos/f1tenth_gym.md
summary: "F1TENTH 社区官方 Python Gym 环境：轻量 1/10 单车动力学仿真，是 Gym-Khana、LearningMPC 对照实验与大量赛车 RL 论文的默认后端之一。"
---

# F1TENTH Gym

**F1TENTH Gym** 是 [F1TENTH](https://f1tenth.org/) 自主竞速社区维护的 **Python Gymnasium 环境**，用简化但可调的单车动力学在 CPU 上快速迭代竞速与漂移策略。

## 一句话定义

> 若要把「1/10 赛车 RL」从 ROS/Gazebo 重栈里剥离出来快速试错，**f1tenth_gym** 是最常用的轻量仿真入口：`pip install -e .` 即可跑 waypoint follow，再交给 Gym-Khana 等封装做 SB3 训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| F1TENTH | — | 1/10 尺度自主竞速国际标准与赛事生态 |
| Gym | Gymnasium | Python RL 环境 API（原 OpenAI Gym 继任） |
| RL | Reinforcement Learning | 策略学习范式 |
| Ackermann | Ackermann steering geometry | 前轮转向几何，F1TENTH 底盘类型 |

## 为什么重要

1. **社区标准仿真器**：比完整 Gazebo/ROS 栈轻一个数量级，适合课程与算法迭代。
2. **下游生态多**：[Gym-Khana](https://github.com/TeoIlie/Gym-Khana)（SB3 漂移）、[LearningMPC](https://github.com/mlab-upenn/LearningMPC)（ROS 侧对照）都默认引用同一车辆族。
3. **与真机对齐路径清晰**：F1TENTH 硬件、NVIDIA 教程与奥克兰 CARES 栈（[autonomous_f1tenth](https://github.com/UoA-CARES/autonomous_f1tenth)）共享车型语义。

## 核心原理

- **动力学模型（`gym/f110_gym/envs/dynamic_models.py`）：** 采用经 Numba JIT 加速的 CommonRoad 单轨动态自行车模型（Single-Track），默认匹配真实 1/10 Traxxas 平台（`f110_env.py` 参数：车重 `3.74 kg`、前后轴距 `lf=0.15875 m, lr=0.17145 m`、默认附着 `mu=1.0489`），显式引入驱动切分速度 `v_switch = 7.319 m/s` 与转向角速度饱和限制。
- **双模式与多智能体对抗：** 原生支持 `num_agents >= 2` 的 2D LiDAR 光线投射追踪与车辆碰撞检测，兼容 Pure Python 无头 RL 训练和 ROS 软件在环（SIL）真机部署闭环。
- **TunerCar 系统辨识：** 原论文使用无导数进化算法 CMA-ES 拟合赛道摩擦与延时参数，最终将真实 F1TENTH 赛道单圈圈速与仿真差距压低至 **`0.61%`**。
- **安装与入口：** `pip install -e .` → `examples/waypoint_follow.py`；文档见 <https://f1tenth-gym.readthedocs.io>。

## 工程实践

- **多车超车博弈与非漂移/漂移对照的性价比最高基线：** 训练竞速抓地线追逐时先打开单轨动力学而非运动学默认设置，并在观测里直接拼接前车雷达障碍扇区或参考曲率特征；若用于 RL 策略微调，建议与 [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 3/6 配合加入转向伺服一阶滞后，再下发至真机 VESC 电调。
- **Sim2Real 辨识优先校四项参数：** 按 F1TENTH PMLR 论文验证经验，实车复现优先校准有效摩擦 \(\mu\)、前后侧偏刚度 `C_Sf/C_Sr`、传动效率（对应 `v_switch`）和 2D LiDAR 通信总延迟。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as 用户脚本
    participant Gym as f1tenth_gym.Env
    participant Dyn as 单车动力学模型
    participant Render as 渲染(可选)

    User->>Gym: reset()
    Gym->>Dyn: 初始化位姿/速度
    loop 控制周期
        User->>Gym: step(steering, throttle)
        Gym->>Dyn: 积分轮胎力/运动学
        Dyn-->>Gym: 新状态 + 奖励信号
        opt 渲染
            Gym->>Render: 更新画面
        end
        Gym-->>User: obs, reward, done, info
    end
```

典型复现路径：`pip install -e .` → `examples/waypoint_follow.py`；RL 训练见下游 Gym-Khana。

## 常见误区或局限

- **误区：f1tenth_gym = 完整 F1TENTH 软件栈** — 真机部署还需 ROS 驱动、感知与 [autonomous_f1tenth](https://github.com/UoA-CARES/autonomous_f1tenth) 或厂商栈。
- **局限：** README 记载 Windows Python 版本与 macOS OpenGL 渲染问题；高保真视觉漂移见 [CARLA](./carla.md) 系。

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 赛车交互环境用于策略采样时，需要固定车辆动力学、赛道和终止条件。
- [Model Predictive Control (MPC，模型预测控制)](../methods/model-predictive-control.md) — 与 LearningMPC 等控制实验对照时，分别核对预测模型、约束和滚动执行设置。

- [赛车漂移 RL 开源景观](../overview/racing-drift-rl-open-source-landscape.md)
- [BARC](./barc.md) — 另一 1/10 硬件研究平台
- [xcar-rlgpu](./xcar-rlgpu.md) — GPU 向量化漂移 RL 对照

## 参考来源

- [sources/repos/f1tenth_gym.md](../../sources/repos/f1tenth_gym.md)
- [赛车漂移 RL 开源景观](../../sources/papers/racing_drift_rl_open_source_landscape.md)

## 推荐继续阅读

- [F1TENTH 官网](https://f1tenth.org/)
- [Gym-Khana 文档](https://gym-khana.readthedocs.io)
