---
type: entity
status: complete
project_id: repo-udacity-deep-reinforcement-learning
updated: '2026-12-10'
tags:
- repo
- github
summary: udacity/deep-reinforcement-learning 是 Udacity 深度强化学习纳米学位课程代码库，整合 PyTorch 算法教程（DQN/DDPG/REINFORCE）与内嵌 Unity ML-Agents v0.4.0（TF1 PPO/BC 训练器）。
code: https://github.com/udacity/deep-reinforcement-learning
repository_owner: udacity
original:
- ../../sources/repos/repo-udacity-deep-reinforcement-learning.md
sources:
- ../../sources/repos/repo-udacity-deep-reinforcement-learning.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# deep-reinforcement-learning 仓库详情 | udacity/deep-reinforcement-learning

## 一句话定义

`udacity/deep-reinforcement-learning` 是 Udacity 深度强化学习纳米学位（Nanodegree `nd893`）的配套开源仓库，包含从动态规划到连续控制的 PyTorch 教学 Notebook 与三个基于 Unity ML-Agents 的实践工程。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| DQN | Deep Q-Network | 深度 Q 网络，`dqn/solution/dqn_agent.py` 中实现的经验回放与软更新目标网络算法 |
| DDPG | Deep Deterministic Policy Gradient | 深度确定性策略梯度，`ddpg-pendulum/` 与 `ddpg-bipedal/` 的连续控制算法 |
| PPO | Proximal Policy Optimization | 近端策略优化，`python/unitytrainers/ppo/trainer.py` 在 Unity 环境中使用的基线训练器 |
| BC | Behavioral Cloning | 行为克隆，`python/unitytrainers/bc/trainer.py` 实现的模仿学习训练器 |

## 为什么重要

该仓库长期作为入门深度强化学习的标准参考脚手架之一：一方面提供了结构清晰的 PyTorch 算法参考实现（如双网络软更新 `Agent` 与 `ReplayBuffer`），另一方面保留了 `p1_navigation`（视觉/状态导航）、`p2_continuous-control`（机械臂 Reacher 连续控制）与 `p3_collab-compet`（多智能体协同/博弈）的 Unity 仿真环境接口规范。

## 核心机制与资料入口

- **PyTorch 算法教程与 OpenAI Gym 基准**：根目录按专题拆分为 `dynamic-programming/`、`monte-carlo/`、`temporal-difference/`、`discretization/`、`tile-coding/`、`dqn/`（`exercise` 与 `solution`）、`hill-climbing/`、`cross-entropy/`、`reinforce/`、`ddpg-pendulum/`、`ddpg-bipedal/`、`finance/` 与 `lab-taxi/`。以 `dqn/solution/dqn_agent.py` 为例，封装了含 `qnetwork_local`、`qnetwork_target`、`ReplayBuffer` 与软更新系数 `TAU=1e-3` 的离散动作学习闭环。
- **内嵌 Unity ML-Agents v0.4.0 训练栈（`python/`）**：`python/setup.py` 将 `unityagents`（v0.4.0）封装为 Python 包，通过 `communicator_objects`（gRPC / Protobuf）连接外部 Unity 可执行文件；`python/learn.py` 基于 `docopt` 解析 `--run-id`、`--train`、`--curriculum` 等参数并启动 `TrainerController`，按 `trainer_config.yaml` 为各个 Brain 实例化 `PPOTrainer`（含可选 `use_curiosity` 内在奖励与 LSTM 记忆状态）或 `BehavioralCloningTrainer`（基于 TensorFlow 1.x 会话）。
- **课程实战项目（`p1` / `p2` / `p3`）与速查手册**：`p1_navigation`、`p2_continuous-control` 与 `p3_collab-compet` 分别包含面向 Unity 环境（Banana / Reacher / Crawler / Tennis / Soccer）的 Notebook 起点；`cheatsheet/` 目录附带总结核心公式的 `cheatsheet.pdf` 与 LaTeX 源码。

### 仓库双线架构

```mermaid
flowchart LR
    Repo["udacity/deep-reinforcement-learning"] --> Tut["PyTorch 教程与 Gym 基准 (dqn / ddpg / reinforce / lab-taxi)"]
    Repo --> Unity["python/ (Unity ML-Agents v0.4.0 + TF1)"]
    Unity --> CLI["python/learn.py -> TrainerController"]
    CLI --> Trainers["PPOTrainer / BehavioralCloningTrainer (trainer_config.yaml)"]
    Trainers --> Projects["课程实战项目 (p1_navigation / p2_continuous-control / p3_collab-compet)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "python/learn.py"
    participant TC as "TrainerController (trainer_controller.py)"
    participant Env as "UnityEnvironment (gRPC / Protobuf)"
    participant Trainer as "PPOTrainer 或 BehavioralCloningTrainer"

    CLI->>TC: "解析参数并读取 trainer_config.yaml 初始化"
    TC->>Env: "启动并连接 Unity 仿真进程"
    TC->>Trainer: "_initialize_trainers() 创建 TF1 训练器"
    TC->>Env: "env.reset(train_mode=fast_simulation)"
    loop "step <= max_steps"
        TC->>Trainer: "take_action(curr_info)"
        TC->>Env: "env.step(vector_action, memory, text_action)"
        TC->>Trainer: "add_experiences() & process_experiences()"
        alt "is_ready_update()"
            TC->>Trainer: "update_model() 执行梯度更新"
        end
    end
    TC->>TC: "_save_model() 并 _export_graph() 导出 .bytes"
```

> 图依据：基于 `python/learn.py`、`python/unitytrainers/trainer_controller.py`、`python/unitytrainers/ppo/trainer.py` 及 `python/unitytrainers/bc/trainer.py` 整理。

## 工程实践

- `README.md` 明确面向 **Python 3.6 + PyTorch v0.4 + 旧版 `gym`（含 `Taxi-v2`、`BipedalWalker-v2`）+ Unity ML-Agents 0.4.0** 编写，在现代 Python 3.10+ 环境中直接运行极易遇到 `gym` 环境名变更、TensorFlow 1.x API 移除或 Protobuf 版本冲突。
- 三个核心课程项目 `p1`–`p3` 仅提供 Notebook 模板与配置，对应的 Unity 二进制环境文件（如 Banana、Reacher、Tennis）需按各子目录 README 单独下载放置。
- 许可证分属两套声明：根目录 `LICENSE` 为 **MIT**，`python/setup.py` 中内嵌的 `unityagents` 声明为 **Apache License 2.0**。

## 局限

本页面是在固定提交 `561eec3ae867` 下的静态源码与文档核对结果，未在 Python 3.6 旧环境中配置 Unity 仿真二进制或运行 `learn.py` 与各 `.ipynb` 示例；`README.md` 中标注为 `_Coming soon!_` 的 PPO Notebook 与 CarRacing DQN 目录在当前提交中仍未补齐。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/udacity/deep-reinforcement-learning)
- [核对的 README](https://github.com/udacity/deep-reinforcement-learning/blob/561eec3ae8678a23a4557f1a15414a9b076fdfff/README.md)
- [Unity ML-Agents 入口 learn.py](https://github.com/udacity/deep-reinforcement-learning/blob/561eec3ae8678a23a4557f1a15414a9b076fdfff/python/learn.py)
- [TrainerController 源码](https://github.com/udacity/deep-reinforcement-learning/blob/561eec3ae8678a23a4557f1a15414a9b076fdfff/python/unitytrainers/trainer_controller.py)
- [DQN 实现 dqn_agent.py](https://github.com/udacity/deep-reinforcement-learning/blob/561eec3ae8678a23a4557f1a15414a9b076fdfff/dqn/solution/dqn_agent.py)
- [档案与版本信息](../../sources/repos/repo-udacity-deep-reinforcement-learning.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
