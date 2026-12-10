---
type: entity
status: complete
project_id: repo-simoninithomas-deep-reinforcement-learning-course
updated: '2026-12-10'
tags:
- repo
- github
summary: simoninithomas/Deep_reinforcement_learning_Course 汇总经典深度强化学习课程的 TensorFlow 1.x 与 PyTorch 分章节代码实现，包含 Q-Learning、DQN/PER、REINFORCE、A2C、PPO 与 RND 探索示例。
code: https://github.com/simoninithomas/Deep_reinforcement_learning_Course
repository_owner: simoninithomas
original:
- ../../sources/repos/repo-simoninithomas-deep-reinforcement-learning-course.md
sources:
- ../../sources/repos/repo-simoninithomas-deep-reinforcement-learning-course.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# Deep_reinforcement_learning_Course 仓库详情 | simoninithomas/Deep_reinforcement_learning_Course

## 一句话定义

`simoninithomas/Deep_reinforcement_learning_Course` 是 Thomas Simonini 早期深度强化学习开源课程的配套代码与 Notebook 仓库，现 `README.md` 已引导学习者前往更新后的 Hugging Face Deep RL Course，仓内保留各经典算法分章节独立实现。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| DQN | Deep Q-Network | 深度 Q 网络，仓库 `Deep Q Learning/` 与 `Dueling Double DQN.../` 目录实现对象 |
| A2C | Advantage Actor-Critic | 同步优势演员-评论家算法，在 `A2C with Sonic the Hedgehog/` 中结合多进程环境训练 |
| PPO | Proximal Policy Optimization | 近端策略优化，同时用于 Sonic 游戏（TF1）与 Montezuma's Revenge（PyTorch） |
| RND | Random Network Distillation | 随机网络蒸馏，利用固定目标网络与预测网络的误差构造内在好奇心奖励 |

## 为什么重要

该仓库按教学进度把强化学习核心演进路线拆成可独立阅读的目录单元——从表格法到价值网络（DQN/Double/Dueling/PER），再到策略梯度（REINFORCE、A2C、PPO）与稀疏奖励探索（RND）。同时需要注意其与作者后续维护的 Hugging Face 新版课程在框架（旧版为 TF1 + OpenAI Baselines，新版转用 Stable-Baselines3 / CleanRL）上的代际边界。

## 核心机制与资料入口

- **分算法章节目录（无统一全局包入口）**：仓库各专题相互独立，主要包括 `Q learning/`（`FrozenLake` 与 `Taxi-v2`）、`Deep Q Learning/`（ViZDoom 与 Atari Space Invaders）、`Dueling Double DQN with PER and fixed-q targets/`（ViZDoom Deadly Corridor）、`Policy Gradients/`（CartPole 与 Doom REINFORCE）、`A2C with Sonic the Hedgehog/`、`PPO with Sonic the Hedgehog/`、`RND Montezuma's revenge PyTorch/` 及用于静态站点展示的 `docs/`。
- **TensorFlow 1.x + OpenAI Baselines Sonic 管线**：在 `A2C with Sonic the Hedgehog/` 与 `PPO with Sonic the Hedgehog/` 中，`agent.py` 创建 13 路并行的 `SubprocVecEnv([env.make_train_0..12])`，`sonic_env.py` 将 `gym-retro` 离散按键封装、96x96 灰度缩放、4 帧堆叠、奖励缩放与 `AllowBacktracking` 打包为环境，由 `model.py` 中的 `Runner` 计算 GAE 并执行 `Model.train()` 梯度更新。
- **PyTorch RND 好奇心探索（`RND Montezuma's revenge PyTorch/`）**：`train.py` 通过 `torch.multiprocessing.Pipe` 启动多路 `AtariEnvironment` / `MarioEnvironment` 进程，先随机采样初始化观测归一化统计量 `obs_rms`，再于主循环中分别计算外在奖励 `ext_adv` 与非回合截断的内在奖励 `int_adv`（经 `RewardForwardFilter` 与 `RunningMeanStd` 标准化），混合优势 `int_coef * int_adv + ext_coef * ext_adv` 送入 `RNDAgent.train_model()` 更新 PPO 与 RND 预测网络。

### 课程项目模块结构

```mermaid
flowchart LR
    Q["Q learning (FrozenLake / Taxi-v2)"] --> DQN["DQN & Dueling Double DQN + PER (ViZDoom / Atari)"]
    DQN --> PG["Policy Gradients (REINFORCE / CartPole / Doom)"]
    PG --> Sonic["A2C & PPO with Sonic (TF1 + SubprocVecEnv + gym-retro)"]
    Sonic --> RND["RND Montezuma's revenge PyTorch (Pipe + PPO + 内在奖励)"]
    RND -.->|"新版课程迁移"| HF["README 外链: Hugging Face Deep RL Course (SB3 / CleanRL)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "RND train.py / Sonic agent.py"
    participant Env as "Pipe Multi-Env / SubprocVecEnv"
    participant Agent as "RNDAgent 或 TF1 Model"
    participant RND as "RND Predictor & Target / GAE"

    Main->>Env: "启动多进程环境并初始化 obs_rms 统计"
    loop "全局训练步 / update 循环"
        Main->>Agent: "get_action(states) 或 step_model.step(obs)"
        Main->>Env: "发送动作并收集 rewards, dones, next_obs"
        Main->>RND: "计算 RND 内在奖励或 GAE 优势与回报目标"
        Main->>Agent: "train_model(...) 联合更新策略、价值与预测网络"
        Main->>Main: "定期保存 model.ckpt 或 .model/.pred/.target"
    end
```

> 图依据：基于 `RND Montezuma's revenge PyTorch/train.py`、`A2C with Sonic the Hedgehog/agent.py` 与 `model.py`、`sonic_env.py` 及 `PPO with Sonic the Hedgehog/agent.py` 整理。

## 工程实践

- 仓库内多数代码建于 2018–2019 年，重度依赖 `tensorflow` 1.x（`tf.Session`、`tf.placeholder`）、早期 `openai/baselines`、`gym-retro`（Sonic ROM 需用户按 Step 1 自备）和 `vizdoom`，在现代 Python 3.10+ / TF2 / Gymnasium 环境中无法直接无修改运行。
- 仓库内已附带部分预训练检查点与配置（如 `A2C with Sonic the Hedgehog/models/260/`、`RND Montezuma's revenge PyTorch/models/` 与 `config.conf`），且 `A2C`/`PPO` 目录各自包含独立副本的 `agent.py`、`model.py` 与 `sonic_env.py`。
- 若目的是按现代主流 RL 工具链学习，建议优先跟随 `README.md` 顶部的 Hugging Face Deep RL Course 链接；若查阅本仓代码，应先按单个子目录逐一核对旧版依赖。

## 局限

本页面是在固定提交 `f42f62d48375` 下的静态代码核对结果，未配置 TensorFlow 1.x、`gym-retro` 或 `vizdoom` 旧环境运行各目录的训练与评估脚本；且仓库根目录未包含 `LICENSE` 文件，复用其中代码或外部引用素材前需单独核实作者与第三方基准的授权说明。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/simoninithomas/Deep_reinforcement_learning_Course)
- [核对的 README](https://github.com/simoninithomas/Deep_reinforcement_learning_Course/blob/f42f62d483755b10403070454f224a55b24fb8b1/README.md)
- [RND PyTorch 训练源码](https://github.com/simoninithomas/Deep_reinforcement_learning_Course/blob/f42f62d483755b10403070454f224a55b24fb8b1/RND%20Montezuma's%20revenge%20PyTorch/train.py)
- [A2C Sonic model.py 源码](https://github.com/simoninithomas/Deep_reinforcement_learning_Course/blob/f42f62d483755b10403070454f224a55b24fb8b1/A2C%20with%20Sonic%20the%20Hedgehog/model.py)
- [档案与版本信息](../../sources/repos/repo-simoninithomas-deep-reinforcement-learning-course.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
