---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
project_id: agibot-x1-train
code: https://github.com/AgibotTech/agibot_x1_train
original:
  - ../../sources/repos/agibot_x1_train.md
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/agibot_x1_train.md
summary: "智元机器人 开源项目 agibot_x1_train（运动RL/技能训练）：并行 RL 运动训练框架（含仿真任务与策略导出链路）…"
institutions:
  - agibot
---

# agibot_x1_train（灵犀 X1 步态训练）

## 一句话定义

**agibot_x1_train** 是 [智元机器人](https://github.com/AgibotTech) 公开的 **运动RL/技能训练** 开源项目：并行 RL 运动训练框架（含仿真任务与策略导出链路）

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

调用端按任务名创建 X1 并行环境与 PPO 运行器。步进层在若干物理步内计算 PD 力矩，采集奖励、终止信号与后续观测；运行器累积轨迹后更新策略和状态估计器，按间隔保存训练检查点。

```mermaid
flowchart LR
    A[任务与配置] --> B[并行 Isaac Gym 环境]
    B --> C[策略 rollout]
    C --> D[PPO 与状态估计更新]
    D --> C
    D --> E[检查点]
    E --> F[JIT 或 ONNX 导出]
```

## 工程实践

- 保留任务名、Isaac Gym 版本、训练和控制配置，区分训练检查点与导出后的推理文件。
- 导出后先核对输入输出形状、关节映射及观测归一化，再用对应配置做 MuJoCo 回放；对接 [X1 部署运行时](cn-os-agibot-x1-infer.md) 时另查指令与真机接口。

## 局限与风险

固定版本核查仅覆盖训练和下游入口，未运行 Isaac Gym GPU 训练、MuJoCo 仿真或硬件。PD 执行节拍、仿真动作以及部署模型的输入面都不能仅凭文件名推定兼容。

## 源码运行时序图

入口：`python scripts/train.py --task=x1_dh_stand --run_name=<run_name> --headless`（README 写法；仓库内文件实际位于 `humanoid/scripts/train.py`，需 Isaac Gym Preview 4 与 `pip install -e .`）。

```mermaid
sequenceDiagram
    participant T as humanoid/scripts/train.py
    participant Reg as utils/task_registry.py (task_registry)
    participant Env as envs/x1/X1DHStandEnv (继承 base/LeggedRobot)
    participant Gym as Isaac Gym (gym.simulate)
    participant Run as algo/ppo/DHOnPolicyRunner
    participant PPO as algo/ppo/DHPPO + ActorCriticDH

    Note over Reg: import humanoid.envs 时执行 task_registry.register("x1_dh_stand", X1DHStandEnv, X1DHStandCfg, X1DHStandCfgPPO)
    T->>Reg: make_env(name=args.task, args)
    Reg->>Env: 构造 X1DHStandEnv(cfg, sim_params, headless)
    Env->>Gym: create_sim，创建并行环境
    T->>Reg: make_alg_runner(env, name, args)
    Reg->>Run: runner_class(env, all_cfg, log_dir)
    Run->>PPO: 构造 ActorCriticDH 与 DHPPO，init_storage
    Run->>Env: reset()
    T->>Run: learn(max_iterations)
    loop 每个 learning iteration
        loop num_steps_per_env 步
            Run->>PPO: act(obs, critic_obs)
            Run->>Env: step(actions)，use_ref_actions 时先加 ref_action
            loop control.decimation 次
                Env->>Env: _compute_torques(PD)
                Env->>Gym: set_dof_actuation_force_tensor，simulate
            end
            Env->>Env: post_physics_step：check_termination、compute_reward、reset_idx、compute_observations
            Env-->>Run: obs, privileged_obs, rewards, dones, infos
            Run->>PPO: process_env_step(rewards, dones, infos)
        end
        Run->>PPO: compute_returns(critic_obs)
        Run->>PPO: update()，PPO 裁剪代理损失 + 状态估计器 MSE
        Run->>Run: log 到 TensorBoard，按 save_interval 存 model_N.pt
    end
```

下游脚本（只读过入口与关键调用，未画细节）：`play.py` 加载检查点回放，`export_policy_dh.py` / `export_onnx_dh.py` 导出 JIT / ONNX，`sim2sim.py` 用 `torch.jit.load` 载入策略后在 MuJoCo（`mujoco.mj_step`，`pd_control`）里跑。

图依据：AgibotTech/agibot_x1_train@e6651b9，读过 README.md、humanoid/scripts/train.py、humanoid/envs/__init__.py、humanoid/utils/task_registry.py、humanoid/algo/ppo/dh_on_policy_runner.py、humanoid/algo/ppo/dh_ppo.py（update 片段）、humanoid/envs/base/legged_robot.py（step / post_physics_step）、humanoid/envs/x1/x1_dh_stand_env.py（step 与函数清单）、humanoid/scripts/sim2sim.py（函数清单）。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，了解基于奖励的策略训练。
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

## 参考来源

- [agibot_x1_train 源码归档](../../sources/repos/agibot_x1_train.md)（<https://github.com/AgibotTech/agibot_x1_train>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 源码核对（2026-11-02）：AgibotTech/agibot_x1_train@e6651b9，读过 README.md、humanoid/scripts/train.py、humanoid/envs/__init__.py、humanoid/utils/task_registry.py、humanoid/algo/ppo/dh_on_policy_runner.py、dh_ppo.py、humanoid/envs/base/legged_robot.py、humanoid/envs/x1/x1_dh_stand_env.py、humanoid/scripts/sim2sim.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [智元机器人 官方组织](https://github.com/AgibotTech)
