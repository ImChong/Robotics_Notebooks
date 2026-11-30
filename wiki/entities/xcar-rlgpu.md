---
type: entity
tags: [entity, autonomous-driving, drift, reinforcement-learning, gpu-simulation]
status: complete
updated: 2026-11-30
code: https://github.com/zhou-yh19/xcar-rlgpu
related:
  - ../tasks/autonomous-car-racing.md
  - ../concepts/autonomous-drifting-control.md
  - ../concepts/vehicle-tire-dynamics-friction-circle.md
  - ../overview/racing-drift-rl-open-source-landscape.md
  - ./f1tenth-gym.md
  - ./drift-drl.md
  - ../methods/reinforcement-learning.md
  - ../concepts/sim2real.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/repos/xcar_rlgpu.md
  - ../../sources/papers/racing_drift_rl_open_source_landscape.md
original:
  - ../../sources/repos/xcar_rlgpu.md
summary: "PyTorch GPU 向量化 IWD 车辆动力学 + rl_games：分钟级训练自主漂移策略，含域随机化、多轨迹漂移任务与部署导向分析工具。"
---

# xcar-rlgpu

**xcar-rlgpu** 是面向 **独立轮驱（IWD）自主漂移** 的 **GPU 加速强化学习** 框架：自研向量化环境与 **rl_games** 子模块，强调训练吞吐与 Sim2Real 域随机化。

## 一句话定义

> 若 [f1tenth_gym](./f1tenth-gym.md) 解决「轻量 CPU 仿真」，xcar-rlgpu 解决「**CUDA 上成千上万并行漂移环境**」——用 IWD 模型与系统域随机化换样本效率。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IWD | Individual Wheel Drive | 四轮独立扭矩/速度控制 |
| RL | Reinforcement Learning | 通过 rl_games（PPO 等）训练 |
| GPU | Graphics Processing Unit | 向量化仿真并行 |
| DR | Domain Randomization | 动力学/环境参数随机化 |

## 为什么重要

1. **训练速度：** README 宣称 GPU 并行将训练从小时级压到分钟级。
2. **IWD 动力学：** 比单输入转向+油门更贴近四驱漂移机动空间。
3. **任务族完整：** 圆环、变曲率、八字等轨迹 + 可视化分析工具链。

## 核心原理

- **GPU 向量化 4-IWD 联合滑移动力学（`IWDCarDynamics.py`）：** 在 PyTorch 张量里并行求解 5 维执行器控制输入 `u = [delta, omega_fr, omega_fl, omega_rr, omega_rl]`（前轮转向角 + 四个独立车轮角速度目标），轮胎力使用完整 **Pacejka 魔术公式 `(B, C, D, E)`** 与纵–横向联合滑移缩放，原生捕捉四轮差动扭矩分配与摩擦圆极限。
- **大规模并发训练栈（`run.py` + `rl_games`）：** 通过子模块 `rl_games`（Denys88 fork）调用 PPO，在单张消费级 GPU 上同时驱动数千个并发漂移轨迹样本，内建多轨迹家族（圆环、变曲率弯道、8 字交叉绕桩）与物理参数域随机化。
- **依赖与许可：** `conda env create -f environment.yml`（CUDA 11.8+ / PyTorch 2.0.1+）；MIT 已开源。

## 工程实践

- **把 `xcar-rlgpu` 用作高速漂移算法的消融加速器：** 如研究聚焦纯运动学/轮胎力控制与领域随机化（不需要三维相机图像），优先把奖励函数、课程阶段或 IWD 扭矩分配实验在 `xcar-rlgpu` 的几分钟迭代闭环里跑稳，再迁回 [CARLA](./carla.md) 或真车底盘（见 [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 4 & Stage 6）。
- **四轮独立轮速向真实单电机或后驱平台退化检查：** 实际 1/10 RC 或后驱竞速车往往无法四轮独立控速；如果真机不是 4-IWD 构型，务必在训练中强制绑定左右差速或固定前驱为零滑移，避免策略过度依赖不真实的四轮扭矩矢量化。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Runner as 训练入口
    participant RG as rl_games Runner
    participant Vec as 向量化漂移环境
    participant Dyn as IWD 动力学(GPU)
    participant Pol as PPO 策略

    Runner->>RG: 加载 yaml 配置
    RG->>Vec: 创建 N 并行 env
    loop 采样迭代
        Vec->>Dyn: batch 积分 IWD 状态
        Dyn-->>Vec: obs, reward, done
        Vec-->>RG: rollout buffer
        RG->>Pol: PPO 更新
    end
```

典型路径：`git submodule update --init` → `conda env create -f environment.yml` → README Training 节脚本。

## 常见误区或局限

- **误区：基于 CARLA / f1tenth_gym** — 为 **自研** 向量化动力学，不与上述 API 兼容。
- **局限：** 社区 star 较新；真机部署需自行验证 IWD 执行器接口。

## 关联页面

- [赛车漂移 RL 开源景观](../overview/racing-drift-rl-open-source-landscape.md)
- [F1TENTH Gym](./f1tenth-gym.md)
- [drift_drl](./drift-drl.md) — CARLA 系对照
- [PPO（Proximal Policy Optimization）](../methods/ppo.md)：通过内置的 rl_games 框架执行大规模并行 PPO 训练，在 GPU 上快速优化四轮独立驱动自主漂移策略。
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：在向量化漂移仿真中引入动力学与环境域随机化，并配套部署导向分析工具以支撑策略向真车迁移。

## 参考来源

- [sources/repos/xcar_rlgpu.md](../../sources/repos/xcar_rlgpu.md)
- [赛车漂移 RL 开源景观](../../sources/papers/racing_drift_rl_open_source_landscape.md)

## 推荐继续阅读

- [rl_games](https://github.com/Denys88/rl_games)
- [Gym-Khana](https://github.com/TeoIlie/Gym-Khana) — f1tenth_gym + SB3 轻量路线
