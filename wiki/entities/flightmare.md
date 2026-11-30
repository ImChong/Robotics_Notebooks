---

type: entity
tags: [repo, simulation, uav, unity, reinforcement-learning, rpg, agile-flight, eth]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-drone-racing.md
  - ./paper-swift-drone-racing.md
  - ../overview/multirotor-simulation-planning-control-stack.md
  - ./airsim.md
  - ./unity-engine.md
  - ./gym-pybullet-drones.md
  - ./paper-rl-vs-gc.md
  - ./ego-planner-swarm.md
  - ../../roadmap/depth-drone-racing.md
sources:
  - ../../sources/repos/flightmare.md
  - ../../sources/papers/flightmare_arxiv_2009_00563.md
original:
  - ../../sources/papers/flightmare_arxiv_2009_00563.md
summary: "Flightmare 是 UZH RPG 的灵活四旋翼仿真器：Unity 渲染与可配置动力学后端，面向敏捷飞行、感知与 RL 的高并行研究基线。"
---

# Flightmare

**Flightmare**（[uzh-rpg/flightmare](https://github.com/uzh-rpg/flightmare)）是苏黎世大学 **Robotics and Perception Group** 开源的 **四旋翼研究仿真器**，强调 **渲染与物理后端分离**、**多环境并行** 与敏捷机动实验（见 [CoRL 2020 论文归档](../../sources/papers/flightmare_arxiv_2009_00563.md) 与 [AI 竞速无人机纵深路线](../../roadmap/depth-drone-racing.md)）。

## 一句话定义

> 通过 ZeroMQ 把 C++/Eigen 高并行多旋翼物理后端与 Unity 高保真渲染前端彻底解耦（物理高达 200,000 Hz、图像渲染可达 230 Hz），让研究团队能在高速 RL 采样与逼真视觉敏捷飞行之间按需组合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| API | Application Programming Interface | 应用程序编程接口 |

## 为什么重要

- **RL / 感知论文常用基线**：比 [gym-pybullet-drones](./gym-pybullet-drones.md) 视觉更丰富，比 [AirSim](./airsim.md) 更偏研究迭代与批量化。
- 适合验证 **端到端策略、避障、敏捷机动** 在仿真中的样本效率。
- 与 [EGO-Planner Swarm](./ego-planner-swarm.md) 等规划器可在不同仿真器间做 **算法迁移** 对照。

## 核心原理

- **渲染客户端：** [Unity Engine](./unity-engine.md) 场景与传感器合成（RGB、精确深度、语义分割及 PLY 三维点云导出，最高约 **230 Hz**），按需以 `--render 1` 通过 ZeroMQ 连接，不影响纯动力学高并发训练。
- **物理后端（Flightlib）：** 基于 C++/Eigen/OpenMP 的向量化四旋翼动力学（含电机一阶响应与气动阻力），多环境聚合可达 **`200,000 Hz`** 级采样吞吐，暴露标准 Python/pybind11 Gym API 供 PPO 等强化学习与规划算法使用。

## 工程实践

- **纯动力学 RL 与视觉数据集两条通道分离运行：** 训练门框竞速外环或恢复机动策略时先关闭 Unity 渲染（仅用 `VecEnv` + 状态观测跑通上百万步）；需要生成门框分割训练集或视觉逃逸点云后再按需连入 Unity 后端。
- **真机迁移需补残差气动与延迟建模：** Flightlib 默认标称动力学适合入门；突破 15–20 m/s 敏捷机动前应在真机采集遥测日志并校准空气动力阻力和端到端图像延迟（参见 [Swift](./paper-swift-drone-racing.md) 路线）。
- **构建与环境管理：** 建议统一使用官方说明的 Ubuntu + conda + GCC 版本锁定的 ROS/pybind11 编译流，避免系统 Eigen/Python 头文件冲突。

## 常见误区或局限

- **误区：Flightmare 包含完整 PX4 栈** — 通常作为 **研究用仿真**；真机仍需独立飞控与标定。
- **局限：构建依赖** — Unity 客户端与后端版本需对齐。
- **局限：维护活跃度** — 选型时对比 AirSim fork（如 Colosseum）与团队内部脚本。

## 源码运行时序图

入口：`FLIGHTMARE_PATH=<仓库根> python3 flightrl/examples/run_drone_control.py --train 1`（需先编译生成 `flightgym` 模块；`--render 1` 打开 Unity 渲染开关，默认 `--train 1` 为训练 PPO）。

```mermaid
sequenceDiagram
    participant U as run_drone_control.py main
    participant CFG as flightlib/configs/vec_env.yaml
    participant W as FlightEnvVec vec_env_wrapper.py
    participant PPO as PPO2 rpg_baselines ppo2.py
    participant PY as pybind QuadrotorEnv_v1 pybind_wrapper.cpp
    participant VE as VecEnv vec_env.cpp
    participant QE as QuadrotorEnv quadrotor_env.cpp
    participant DYN as Quadrotor 动力学 run
    participant UB as UnityBridge unity_bridge.cpp

    U->>CFG: YAML 读取 FLIGHTMARE_PATH 下的 vec_env.yaml
    U->>U: --render 1 时设 env.render 为 yes
    U->>W: FlightEnvVec(QuadrotorEnv_v1(dump(cfg), False))
    W->>PY: QuadrotorEnv_v1(cfg 字符串, False)
    PY->>VE: 构造 VecEnv，创建 num_envs 个 QuadrotorEnv
    QE->>QE: 构造时加载 quadrotor_env 配置，updateParams 与 updateDynamics
    VE->>VE: setUnity(render)，为真则创建 UnityBridge 并 addObjectsToUnity
    U->>PPO: PPO2(env, MlpPolicy, n_steps=250, ...)，进入训练循环
    loop 每个 rollout 步
        PPO->>W: env.step(clipped_actions)
        W->>PY: wrapper.step(action, obs, reward, done, extra_info)
        PY->>VE: VecEnv::step 校验矩阵维度
        loop 每个环境 i（OpenMP 并行 parallel for）
            VE->>QE: perAgentStep(i) 调用 envs_[i]->step(act_i, obs_i)
            QE->>QE: 动作反归一化为 cmd_.thrusts，cmd_.t 加 sim_dt
            QE->>DYN: quadrotor_ptr_->run(cmd_, sim_dt) 积分动力学
            QE->>QE: getObs，计算位置 姿态 速度跟踪奖励与动作惩罚，加存活奖励 0.1
            VE->>QE: isTerminalState(terminal_reward) 得到 done
            alt done 为真
                VE->>QE: reset(obs_i)，并把终止奖励加到 reward
            end
        end
        opt unity_render_ 且 unity_ready_
            VE->>UB: getRender(0) 与 handleOutput()
        end
        VE-->>PY: obs reward done extra_info
        PY-->>W: 写回 numpy 缓冲
        W-->>PPO: obs rewards dones infos
    end
```

图依据：uzh-rpg/flightmare@d4218ae，实际读过 `README.md`（grep 运行相关说明）、`flightrl/examples/run_drone_control.py`（main / parser / 训练分支）、`flightrl/rpg_baselines/envs/vec_env_wrapper.py`（`FlightEnvVec` 的 step / connectUnity 定义）、`flightrl/rpg_baselines/ppo/ppo2.py`（第 495 行 `env.step` 调用处）、`flightlib/src/wrapper/pybind_wrapper.cpp`（绑定列表）、`flightlib/src/envs/vec_env.cpp`（setUnity / step / perAgentStep / connectUnity）、`flightlib/src/envs/quadrotor_env/quadrotor_env.cpp`（构造 / step / reward）、`flightlib/src/bridges/unity_bridge.cpp`（ZMQ 初始化与 connectUnity 入口）。`quadrotor_dynamics.cpp` 的积分细节与 Unity 端消息格式未展开，动力学一框只画到 `run` 调用。

## 参考来源

- [sources/repos/flightmare.md](../../sources/repos/flightmare.md)
- [uzh-rpg/flightmare](https://github.com/uzh-rpg/flightmare)
- 源码核对（2026-11-02）：uzh-rpg/flightmare@d4218ae，读过 README.md（grep 运行说明）、flightrl/examples/run_drone_control.py、flightrl/rpg_baselines/envs/vec_env_wrapper.py、flightrl/rpg_baselines/ppo/ppo2.py（grep）、flightlib/src/wrapper/pybind_wrapper.cpp、flightlib/src/envs/vec_env.cpp、flightlib/src/envs/quadrotor_env/quadrotor_env.cpp、flightlib/src/bridges/unity_bridge.cpp（grep）；时序图依据以上文件，未运行代码。

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 并行飞行环境为 RL 采样提供动力学与观测，渲染速度不等于训练收敛速度。
- [Trajectory Optimization（轨迹优化）](../methods/trajectory-optimization.md) — 敏捷飞行实验可沿参考轨迹设计与动力学约束理解规划层，再检查飞控跟踪误差。

- [多旋翼栈总览](../overview/multirotor-simulation-planning-control-stack.md)
- [AirSim](./airsim.md)
- [gym-pybullet-drones](./gym-pybullet-drones.md)
- [RL vs GC](./paper-rl-vs-gc.md) — 状态反馈跟踪上的 RL vs \(SE(3)\) 几何控制（非视觉）

## 推荐继续阅读

- Flightmare 论文与项目页（仓库 README）
