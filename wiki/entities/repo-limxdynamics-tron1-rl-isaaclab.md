---
type: entity
status: complete
project_id: repo-limxdynamics-tron1-rl-isaaclab
updated: '2026-12-10'
tags:
- repo
- github
summary: limxdynamics/tron1-rl-isaaclab 面向 TRON1 点足/平足/轮足双足形态，基于 IsaacLab 与内置 rsl_rl（含 MLP 速度编码器与非对称 Critic）提供平地与多地形 RL 训练及 ONNX/JIT 导出入口。
code: https://github.com/limxdynamics/tron1-rl-isaaclab
repository_owner: limxdynamics
original:
- ../../sources/repos/repo-limxdynamics-tron1-rl-isaaclab.md
sources:
- ../../sources/repos/repo-limxdynamics-tron1-rl-isaaclab.md
related:
- ../methods/whole-body-motion-tracking.md
- ../methods/robot-policy-learning.md
---

# tron1-rl-isaaclab 仓库详情 | limxdynamics/tron1-rl-isaaclab

## 一句话定义

`limxdynamics/tron1-rl-isaaclab` 是逐际动力（LimX Dynamics）TRON1 模块化双足机器人在 IsaacLab 下的强化学习训练扩展仓库，覆盖点足、平足与轮足三种可换足端构型，提供带历史观测速度编码器的 PPO 训练与策略导出流程。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PPO | Proximal Policy Optimization | 近端策略优化，仓库 `rsl_rl` 内置的核心强化学习训练算法 |
| MLP | Multi-Layer Perceptron | 多层感知机，用于基于历史观测估计基座线速度的 `MLP_Encoder` |
| USD | Universal Scene Description | 通用场景描述格式，仓库在 `assets/usd/` 下为三种足端构型提供仿真模型 |
| ONNX | Open Neural Network Exchange | 开放神经网络交换格式，`play.py` 将训练好的 `policy` 与 `encoder` 导出为 `.onnx` 供下游部署 |

## 为什么重要

`limxdynamics/tron1-rl-isaaclab` 展示了商业化可重构双足平台在单一训练框架内复用三类差异显著的末端动力学（点足无踝驱动、平足含踝关节、轮足含连续轮速控制）的工程范式。通过非对称 Actor-Critic 与独立的历史观测编码器，训练阶段利用仿真特权信息与真实线速度，部署阶段仅依赖本体历史观测与速度指令。

## 核心机制与资料入口

- **三形态任务与环境变量路由**：仓库通过环境变量 `ROBOT_TYPE`（可选 `PF_TRON1A`、`SF_TRON1A`、`WF_TRON1A`）加载对应 USD 资产并注册 Gymnasium 任务，如 `Isaac-Limx-PF-Blind-Flat-v0`（6 维关节位置动作）、`Isaac-Limx-SF-Blind-Flat-v0`（8 维关节位置动作）与 `Isaac-Limx-WF-Blind-Flat-v0`（6 维腿部关节位置 + 2 维轮速动作），以及各自的 `-Play-v0` 评估变体；物理步频 200 Hz、策略控制步频 50 Hz。
- **内置 `rsl_rl` v2.0.2 与历史速度编码器**：仓库未直接沿用上游无编码器版本，而是在 `rsl_rl/rsl_rl/modules/mlp_encoder.py` 扩展了 `MLP_Encoder`（`limx_rsl_rl_ppo_cfg.py` 中配置为 `obs_history_len=10`、`hidden_dims=[256, 128]`、`num_output_dim=3`、`output_detach=True`），利用 10 步本体观测历史估计 3 维基座线速度并与当前观测及指令拼接后输入 Actor（隐藏层 `[512, 256, 128]`），Critic 则额外接收地形高度、足端接触力、质量与惯量等仿真特权观测。
- **训练、推理与导出管线**：`scripts/rsl_rl/train.py` 负责解析环境与 PPO 配置并启动 `OnPolicyRunner.learn()`；`scripts/rsl_rl/play.py` 负责加载检查点回放，并在 `EXPORT_POLICY = True` 时调用 `export_policy_as_jit` 与 `export_mlp_as_onnx` 生成 TorchScript 及 `policy.onnx` / `encoder.onnx`。下游 MuJoCo 仿真与真机部署位于独立的 `tron1-mujoco-sim` 与 `tron1-rl-deploy-python` 仓库。

### 项目流程

```mermaid
flowchart LR
    Env["ROBOT_TYPE (PF/SF/WF_TRON1A)"] --> Reg["bipedal_locomotion 任务注册 + USD 资产"]
    Reg --> Train["scripts/rsl_rl/train.py (200Hz 仿真 / 50Hz 策略)"]
    Train --> Runner["OnPolicyRunner (MLP_Encoder + 非对称 PPO)"]
    Runner --> Ckpt["训练检查点 model_*.pt"]
    Ckpt --> Play["scripts/rsl_rl/play.py"]
    Play --> Export["JIT + ONNX 导出 (policy.onnx / encoder.onnx)"]
    Export --> Deploy["外部部署仓 (tron1-mujoco-sim / tron1-rl-deploy-python)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "train.py / play.py"
    participant Gym as "IsaacLab Gym Env (RslRlVecEnvWrapper)"
    participant Runner as "OnPolicyRunner (rsl_rl)"
    participant Enc as "MLP_Encoder (obsHistory=10)"
    participant AC as "ActorCritic & PPO"

    CLI->>Gym: "parse_env_cfg(task) & gym.make(task)"
    CLI->>Runner: "OnPolicyRunner(env, agent_cfg.to_dict())"
    alt "训练分支 (train.py)"
        Runner->>Gym: "env.reset() 与 get_observations()"
        loop "num_learning_iterations"
            Runner->>Enc: "编码 obsHistory -> 估计基座线速度"
            Runner->>AC: "Actor(est, obs, commands) 采样动作，Critic(特权观测) 估值"
            Runner->>Gym: "env.step(actions) 返回奖励与特权观测"
            Runner->>AC: "PPO.update() 更新 ActorCritic 与 MLP_Encoder"
        end
    else "推理与导出分支 (play.py)"
        CLI->>Runner: "ppo_runner.load(resume_path)"
        CLI->>Runner: "export_policy_as_jit 与 export_mlp_as_onnx(policy, encoder)"
        loop "simulation_app.is_running()"
            CLI->>Enc: "est = encoder(obs_history)"
            CLI->>AC: "actions = policy(cat(est, obs, commands))"
            CLI->>Gym: "env.step(actions)"
        end
    end
```

> 图依据：基于 `scripts/rsl_rl/train.py`、`scripts/rsl_rl/play.py` 及 `exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/agents/limx_rsl_rl_ppo_cfg.py` 的实际调用链整理。

## 工程实践

- 运行前须按目标构型显式设置 `export ROBOT_TYPE=PF_TRON1A`（或 `SF_TRON1A`、`WF_TRON1A`），并通过 `--task` 选择对应平地或地形任务名称。
- 仓库需在已安装 Isaac Sim / IsaacLab（文档标明对应 IsaacLab v1.4.0 及以下版本）的 Python 环境中以可编辑模式安装内置的 `rsl_rl` 与 `exts/bipedal_locomotion` 两个子包。
- `PF_TRON1AFlatPPORunnerCfg` 默认 `max_iterations=2000`（每 200 步保存），而 `SF_TRON1AFlatPPORunnerCfg` 与 `WF_TRON1AFlatPPORunnerCfg` 默认 `max_iterations=15000` 与 `10000`（每 500 步保存），切换构型时需关注训练轮数与检查点间隔差异。
- `play.py` 默认开启 `EXPORT_POLICY = True`，会在检查点同级 `exported/` 目录同时导出 JIT 与两份独立 ONNX（`policy` 与 `encoder`），与 `tron1-rl-deploy-python` 对接时须核对观测拼接顺序 `(est, obs, commands)`。

## 局限

本页面是在固定提交 `5a71c21c15b1` 下的静态源码与文档核对结果，未在本地实际启动 Isaac Sim、执行训练或验证导出模型的 Sim-to-Real 部署性能；此外，仓库根 `LICENCE` 与 README 声明 Apache-2.0 协议，但子包 `exts/bipedal_locomotion/setup.py` 标记 `MIT`、`rsl_rl/setup.py` 标记 `BSD-3`，二次商用或再分发前应单独做许可证合规审计。

## 关联页面

- [whole-body-motion-tracking](../methods/whole-body-motion-tracking.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/limxdynamics/tron1-rl-isaaclab)
- [核对的 README](https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/README.md)
- [train.py 入口源码](https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/scripts/rsl_rl/train.py)
- [play.py 推理与导出源码](https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/scripts/rsl_rl/play.py)
- [limx_rsl_rl_ppo_cfg.py 配置](https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/exts/bipedal_locomotion/bipedal_locomotion/tasks/locomotion/agents/limx_rsl_rl_ppo_cfg.py)
- [档案与版本信息](../../sources/repos/repo-limxdynamics-tron1-rl-isaaclab.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
