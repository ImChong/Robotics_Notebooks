---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: booster-train
code: https://github.com/BoosterRobotics/booster_train
original:
  - ../../sources/repos/booster_train.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/booster_train.md
summary: "加速进化 开源项目 booster_train（运动RL/技能训练）：并行 RL 运动训练框架（含仿真任务与策略导出链路）…"
institutions:
  - booster
---

# booster_train

## 一句话定义

**booster_train** 是 [加速进化](https://github.com/BoosterRobotics) 公开的 **运动RL/技能训练** 开源项目：并行 RL 运动训练框架（含仿真任务与策略导出链路）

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

先把参考动作变成 Isaac Lab 能读取的轨迹，再由 T2、T1 或 K1 的注册任务选择观测、奖励及执行器配置。训练和回放是不同入口；回放脚本负责导出模型，不是训练产物一生成就自动上线。

| 字段 | 内容 |
|------|------|
| 机构 | 加速进化 |
| 类别 | 运动RL/技能训练 |
| 官方组织 | https://github.com/BoosterRobotics |

## 工程实践

- 固定版本 README 标明 Isaac Lab 2.3.2 / Isaac Sim 5.1.0；先核对资产和 CSV 的关节顺序与采样率，再转换成含关节和刚体轨迹的 NPZ。
- 在训练与仿真回放之间固定关节映射、动作缩放和策略周期；训练时延随机化的物理步与策略更新步不可混用。README 的 T2 示例按 5 ms 物理步、4 倍降采样说明 50 Hz 策略和 0–40 ms 延时。

## 局限与风险

- 这不是固件，也不是已验收的真机策略。仿真执行器侧等效惯量与真机电机侧用量不同，不能直接搬用训练参数。

## 源码运行时序图

入口：先 `python scripts/csv_to_npz.py --headless --input_file=<CSV> --input_fps=<FPS> --output_file=<NPZ>` 生成动作 npz；再 `python scripts/rsl_rl/train.py --task=<TASK_NAME> --headless --device cuda:N` 训练；最后 `python scripts/rsl_rl/play.py --task=<TASK_NAME> --checkpoint=<CKPT>` 回放并导出。均需在装有 Isaac Lab 的 Python 中运行。

```mermaid
sequenceDiagram
    participant C2N as scripts/csv_to_npz.py
    participant TR as scripts/rsl_rl/train.py
    participant REG as booster_train.tasks（import_packages + gym.register）
    participant ENV as ManagerBasedRLEnv（FlatWoStateEstimationEnvCfg 等）
    participant MC as mdp/commands.py MotionCommand / MotionLoader
    participant RUN as rsl_rl OnPolicyRunner（RslRlVecEnvWrapper 包装）
    participant PL as scripts/rsl_rl/play.py

    C2N->>C2N: MotionLoader 读 CSV，插值到 output_fps，求速度
    C2N->>C2N: 在 Isaac Sim 中逐帧回放，记录 joint_pos/joint_vel/body_*，np.savez
    TR->>TR: AppLauncher 启动 Isaac Sim；import booster_train.tasks
    REG-->>TR: 各机器人 motion_tracking 包 gym.register(Booster-*-MotionTracking-*)
    TR->>TR: hydra_task_config 取 env_cfg 与 ppo_cfg:PPORunnerCfg
    TR->>ENV: gym.make(task, cfg=env_cfg)
    ENV->>MC: MotionCommandCfg(motion_file=*.npz) 加载参考动作
    TR->>RUN: OnPolicyRunner(env, agent_cfg)
    TR->>RUN: runner.learn(max_iterations)
    loop 每次迭代
        RUN->>ENV: step(actions)
        ENV->>MC: 观测含 motion 指令；奖励/终止项对比参考与机器人状态
        ENV-->>RUN: obs, reward, done
        RUN->>RUN: PPO 更新并写 logs/rsl_rl/...
    end
    PL->>RUN: runner.load(checkpoint)
    PL->>PL: export_policy_as_jit / export_policy_as_onnx 写入 exported/
    PL->>ENV: env.step(policy(obs)) 回放（headless 且不录屏时导出即退出）
```

图依据：BoosterRobotics/booster_train@83037fd，读过 `README.md`、`scripts/rsl_rl/{train,play}.py`、`scripts/csv_to_npz.py`、`source/booster_train/booster_train/tasks/__init__.py`、`tasks/manager_based/beyond_mimic/robots/t2/motion_tracking/{__init__,env_cfg,tracking_env_cfg}.py`、`tasks/manager_based/beyond_mimic/mdp/commands.py`。训练步内部的奖励、事件与课程细节（`mdp/rewards.py`、`events.py`、`terminations.py`、执行器 `assets/robots/actuator.py`）未逐行读，仅按 `OnPolicyRunner` 通用流程概括；T1/K1 任务注册文件未读，仅以 T2 为例。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，了解基于奖励的策略训练。
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

## 参考来源

- [booster_train 源码归档](../../sources/repos/booster_train.md)（<https://github.com/BoosterRobotics/booster_train>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：BoosterRobotics/booster_train@83037fd，读过 README.md、scripts/rsl_rl/{train,play}.py、scripts/csv_to_npz.py、source/booster_train/booster_train/tasks/__init__.py、tasks/manager_based/beyond_mimic/robots/t2/motion_tracking/{__init__,env_cfg,tracking_env_cfg}.py、tasks/manager_based/beyond_mimic/mdp/commands.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [加速进化 官方组织](https://github.com/BoosterRobotics)

## 一手源码核对（2026-12-12）

本页使用 [固定提交 `83037fde`](https://github.com/BoosterRobotics/booster_train/tree/83037fde138c49cd8d6459a4b592538e6e979ffb)；许可证为 Apache-2.0（附第三方许可说明）。代码与依赖范围详见归档，未运行。
