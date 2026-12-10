---
type: entity
status: complete
project_id: repo-yang-zj1026-legged-loco
updated: '2026-12-10'
tags:
- repo
- github
summary: yang-zj1026/legged-loco 的独立仓库级详情；基于 Isaac Lab 1.1.0 与扩展版 RSL-RL 开展 Go1/Go2/H1/G1 底层运动策略训练及 Matterport 视觉导航演示。
code: https://github.com/yang-zj1026/legged-loco
repository_owner: yang-zj1026
original:
- ../../sources/repos/repo-yang-zj1026-legged-loco.md
sources:
- ../../sources/repos/repo-yang-zj1026-legged-loco.md
related:
- ../methods/robot-policy-learning.md
- ../methods/policy-optimization.md
---

# legged-loco 仓库详情 | yang-zj1026/legged-loco

## 一句话定义

`yang-zj1026/legged-loco` 是面向 Isaac Lab 1.1.0 与定制 `rsl_rl` 的足式机器人底层运动策略训练与 Matterport 室内导航演示仓库，覆盖 Go1、Go2、H1 与 G1 等平台。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RL | Reinforcement Learning | 强化学习，通过 PPO 在并行仿真环境中训练底层运动策略 |
| MDP | Markov Decision Process | 马尔可夫决策过程，仓库在 `leggedloco/mdp` 下定义动作、指令、奖励与观测 |
| VLM | Vision-Language Model | 视觉语言模型，仓库在 `mdp/actions/` 提供面向导航的高层接口模块 |
| CNN | Convolutional Neural Network | 卷积神经网络，`cli_args.py` 中通过 `--use_cnn` 切换至 `ActorCriticDepthCNN` |

## 为什么重要

在 Isaac Lab 快速迭代阶段，多机器人（四足 Go1/Go2 与双足 H1/G1）的底层运动策略往往需要观测历史堆叠、深度视觉编码以及与室内三维场景（Matterport / VLN-CE）对接的高层速度指令接口。`legged-loco` 将 `omni.isaac.leggedloco` 扩展、带深度 CNN/历史策略的 `rsl_rl` 分支以及 Matterport 导航演示脚本打包在同一仓库中，是研究层次化足式导航与底层运动解耦的重要工程参考。

## 核心机制与资料入口

- **Isaac Lab 扩展结构（`isaaclab_exts/omni.isaac.leggedloco`）**：通过符号链接挂入定制版 `yang-zj1026/IsaacLab/source/extensions` 后安装。`config/` 下按 `g1`、`go1`、`go2`、`h1` 组织 `*_low_base_cfg.py` 与 `*_low_vision_cfg.py`；`leggedloco/mdp/` 实现了导航/VLM 动作（`navigation_actions.py`、`vlm_navigation_actions*.py`）、多层指令生成器（`goal`、`lowlevel`、`midlevel`、`path_follower`、`rl`、`robot_vel`）、课程与事件以及 `objnav_rewards.py`；`utils/wrappers.py` 提供 `RslRlVecEnvHistoryWrapper`。
- **定制 `rsl_rl`（v2.0.2）与网络路由（`scripts/cli_args.py`）**：仓库内嵌 `rsl_rl`，除标准 `OnPolicyRunner` 与 `ActorCritic` 外，还包含 `ActorCriticDepthCNN`、`ActorCriticHistory`、`ActorCriticRecurrent`、`DepthBackbone` 与 `OnPolicyRunnerHistory`。`cli_args.parse_rsl_rl_cfg` 根据 `--use_cnn` 与 `--use_rnn` 动态改写策略类名，并将 `args_cli.history_length` 写入 `rslrl_cfg.policy.history_length`。
- **训练与 Matterport 演示脚本（`scripts/`）**：`scripts/train.py` 启动 `AppLauncher` 并加载 Gym 任务，按 `history_length > 0` 选择包装器后实例化 `OnPolicyRunner`，导出 `env.yaml`/`agent.yaml` 并调用 `runner.learn(...)`；`scripts/demo_matterport.py` 加载 R2R VLN-CE 数据集与 Matterport `.usd` 场景，以 `Planner` 对专家路径执行 PID 跟踪生成机身速度与偏航角速率指令，再由已训练的 `OnPolicyRunner` 策略执行 20 Hz 闭环控制并采集图像与本体状态；`scripts/run_data_collection.py` 按 episode 循环调用子进程执行采集。

### 架构与训练流程

```mermaid
flowchart LR
  Ext["omni.isaac.leggedloco 扩展 (G1/Go1/Go2/H1 配置与 MDP)"] --> Gym["Gym Task (gym.make)"]
  CLI["scripts/train.py + cli_args.py (--use_cnn / --use_rnn / --history_length)"] --> Gym
  Gym --> Wrap["RslRlVecEnvWrapper / RslRlVecEnvHistoryWrapper"]
  Wrap --> Runner["定制 rsl_rl (OnPolicyRunner / ActorCriticDepthCNN)"]
  Runner --> Ckpt["logs/rsl_rl 检查点与 params YAML/PKL"]
  Ckpt --> Demo["scripts/demo_matterport.py (Planner + 预训练策略回放)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor User as "用户 (CLI)"
  participant Train as "scripts/train.py"
  participant App as "AppLauncher (Isaac Sim)"
  participant Cfg as "cli_args.parse_rsl_rl_cfg"
  participant Env as "Gym Env + HistoryWrapper"
  participant PPO as "rsl_rl.OnPolicyRunner"

  User->>Train: "python scripts/train.py --task=... --history_length=..."
  Train->>App: "AppLauncher(args_cli) 启动仿真器"
  Train->>Cfg: "parse_env_cfg() & parse_rsl_rl_cfg()"
  Cfg-->>Train: "返回 env_cfg 与覆盖后的 agent_cfg"
  Train->>Env: "gym.make() + RslRlVecEnvHistoryWrapper / RslRlVecEnvWrapper"
  Train->>PPO: "OnPolicyRunner(env, agent_cfg, log_dir)"
  Train->>PPO: "可选 runner.load(resume_path) 与 dump_yaml/dump_pickle"
  Train->>PPO: "runner.learn(num_learning_iterations)"
  Train->>App: "env.close() & simulation_app.close()"
```

图依据：基于提交 `87b0d3d18404e784abc0a62227bc41c940f29ecc` 的 [`scripts/train.py`](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/scripts/train.py) 与 [`scripts/cli_args.py`](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/scripts/cli_args.py) 源码通读。

## 工程实践

- **版本与分支耦合**：`README.md` 明确指出该代码库基于 Isaac Sim 4.1.0、PyTorch 2.2.2（cu121）与定制分支 `yang-zj1026/IsaacLab`（对应 Isaac Lab 1.1.0）测试，不保证兼容更新版本的 Isaac Lab。
- **参数名差异核对**：`README.md` 的训练示例写为 `--history_len=9`，但实际通读 `scripts/train.py` 与 `scripts/demo_matterport.py` 可见 `argparse` 定义的参数名为 `--history_length`；使用前建议先执行 `--help` 核对参数。
- **外部资产依赖与批处理脚本**：`demo_matterport.py` 与 `run_data_collection.py` 依赖本地 `ASSETS_DIR` 下的 `matterport_usd/<scene_id>/<scene_id>.usd` 与 `vln-ce/R2R_VLNCE_v1-3_preprocessed` 数据文件，且 `run_data_collection.py` 硬编码了默认 `--r2r_data_path` 并以 `subprocess.run(['python', 'collect_data_matterport.py', ...])` 调起采集脚本（该提交文件树中未见 `collect_data_matterport.py`）。

## 局限

- 本条目为针对提交 `87b0d3d1` 的静态源码与配置文件核对，未启动 Isaac Sim 4.1.0 / GPU 仿真实际运行训练或 Matterport 演示。
- 仓库内部分路径与脚本（如 `run_data_collection.py` 默认路径及对 `collect_data_matterport.py` 的调用）依赖原作者本地环境与未随该提交提供的外部资产。
- 仓库根目录采用 MIT 许可，内嵌 `rsl_rl` 目录声明 BSD-3-Clause 许可（ETH Zurich / NVIDIA）。

## 关联页面

- [robot-policy-learning](../methods/robot-policy-learning.md)
- [policy-optimization](../methods/policy-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/yang-zj1026/legged-loco)
- [核对的 README](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/README.md)
- [scripts/train.py](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/scripts/train.py)
- [scripts/cli_args.py](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/scripts/cli_args.py)
- [scripts/demo_matterport.py](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/scripts/demo_matterport.py)
- [档案与版本信息](../../sources/repos/repo-yang-zj1026-legged-loco.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
