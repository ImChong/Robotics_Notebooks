---
type: entity
tags:
- software
- simulation
- mujoco
- reinforcement-learning
- benchmark
- deepmind
- paper
- awesome-sim2real
- longchao-sim2real
- awesome-world-action-models-rcl
- rcl-wam-catalog
status: complete
updated: 2026-12-10
original: ../../sources/papers/dm_control_suite.md
related:
- ../queries/embodied-eval-benchmark-selection-loop.md
- ./mujoco.md
- ./mujoco-mjx.md
- ./brax.md
- ../methods/reinforcement-learning.md
- ../tasks/locomotion.md
- ../queries/simulator-selection-guide.md
- ./gymnasium.md
- ../concepts/cartpole.md
- ../entities/awesome-sim2real.md
- ../overview/lc-awesome-sim2real-technology-map.md
- ../concepts/sim2real.md
- ../tasks/manipulation.md
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/generative-world-models.md
- ../methods/vla.md
sources:
- ../../sources/repos/dm_control.md
- ../../sources/papers/dm_control_suite.md
- ../../sources/papers/lc_awesome_sim2real_noarxiv_101_dm-control-software-and-tasks-for-contin.md
- ../../sources/papers/lc_awesome_sim2real_catalog.md
- ../../sources/repos/awesome-sim2real.md
- ../../sources/papers/rcl_awesome_wam_1801_00690_deepmind-control-suite.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
summary: dm_control 是 Google DeepMind 开源的 MuJoCo Python 栈：以 Control Suite 连续控制基准为核心，并提供查看器、MJCF 组合与 locomotion 等扩展，是学术 RL 与仿真实验的常用入口之一。
project_id: dm-control
venue: Software Impacts
arxiv: '1801.00690'
code: https://github.com/google-deepmind/dm_control
---

# dm_control（DeepMind Control Suite 与 MuJoCo Python 栈）

**dm_control** 指 GitHub 上的 [`google-deepmind/dm_control`](https://github.com/google-deepmind/dm_control) 软件包：在 **MuJoCo** 之上提供 Python 绑定、强化学习环境以及查看器与任务组合工具。其最广为人知的子集是论文 **DeepMind Control Suite**（[arXiv:1801.00690](https://arxiv.org/abs/1801.00690)）所描述的连续控制基准任务族与 RL API 设计。

## 一句话定义

面向 **连续控制** 研究与教学的、**约定统一**（观测分组、奖励尺度、评估回合长度）的 MuJoCo 基准环境集合，加上可扩展的仿真基础设施（`mjcf`、`composer`、`locomotion` 等）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| API | Application Programming Interface | 应用程序编程接口 |
| MDP | Markov Decision Process | 状态–动作–奖励–转移的标准序贯决策建模框架 |
| MJX | MuJoCo JAX | MuJoCo 的 JAX/XLA 后端，支持可微与批量仿真 |
| JAX | JAX | 支持自动微分与 XLA 编译的数值计算库 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |

| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- **可比基准**：奖励大多落在 \([0,1]\)，配合固定步数评估，学习曲线与跨任务汇总更直观，便于算法论文横向对比。
- **与 Gymnasium 生态并行**：论文明确在与 OpenAI Gym（现由 [Gymnasium](./gymnasium.md) 承接）连续控制域相近的定位上，强调观测语义分离与代码可维护性；许多工作仍同时报告 Gymnasium/MuJoCo 与 dm_control 结果。
- **方法论参考**：任务设计经过多智能体反复试练，以降低物理发散与「投机解」风险，对自建自定义环境具有工程借鉴意义。
- **栈完整**：除 `suite` 外，仓库还提供交互式 `viewer`、Python 侧 MJCF 编辑 `mjcf`、组件化环境 `composer` 与 `locomotion` 扩展（详见仓库 README）。

## 核心原理（读者心智模型）

| 组件 | 作用 |
|------|------|
| `dm_control.suite` | 论文主打的 Control Suite：多物理域 × 多任务，`suite.load(domain, task)` |
| `dm_control.mujoco` | MuJoCo Python 封装（`Physics`、命名索引、`reset_context` 等） |
| `dm_control.viewer` | 交互式可视化 |
| `dm_control.mjcf` / `composer` / `locomotion` | 程序化建模、可组合环境、步态/足球等扩展任务 |

**域（domain）与任务（task）**：同一刚体模型可对应不同 MDP（例如 cartpole 的 swingup 与 balance），便于在同一物理系统上比较不同控制难点。与 Gymnasium / Isaac Lab 的平衡版对照见 [Cartpole 问题](../concepts/cartpole.md)。

## 工程实践

- 标准控制基准通过 `from dm_control import suite; env = suite.load(domain, task)` 挂载并迭代 `TimeStep`；自定义机器人或复杂多主体环境可改用 `dm_control.mjcf` 与 `dm_control.composer`。
- 按官方 README 安装方式使用发布包（勿使用已弃用或冲突的 `-e` 安装写法），并结合 `env.physics.render()` 核对观测渲染。

## 局限与风险

- **不等价于「整个 MuJoCo」**：dm_control 是 **库与任务**；物理内核仍依赖 MuJoCo 本体与模型文件（MJCF）。
- **无限视界 vs 实现截断**：论文设定为无终端的无限视界目标，实现上仍用有限长度回合做训练与评估代理，读论文与看曲线时需区分「优化目标」与「实现截断」。
- **安装约束**：官方说明当前版本 **不支持** `pip install -e` 可编辑安装，否则可能与遗留绑定生成逻辑冲突（以仓库 README 为准）。
- **引用文献**：除 arXiv 2018 外，仓库 README 给出 **Software Impacts（2020）** 的软件论文条目用于 BibTeX 引用；二者分工为「任务与 API 设计」vs「软件与任务集合的持续描述」。

## 源码运行时序图

入口：`from dm_control import suite`，`env = suite.load('cartpole', 'balance')`，随后循环调用 `env.reset()` 与 `env.step(action)`（渲染 `env.physics.render()` 未画入图）。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户脚本
    participant SU as suite/__init__.py load
    participant CP as suite/cartpole.py balance
    participant PH as mujoco/engine.py Physics
    participant ENV as rl/control.py Environment
    participant TK as cartpole Balance 任务
    participant MJ as MuJoCo mj_step

    U->>SU: suite.load(domain, task, task_kwargs, environment_kwargs)
    SU->>SU: build_environment 在 _DOMAINS 中查找 domain.SUITE[task]
    SU->>CP: balance(time_limit, random, environment_kwargs)
    CP->>CP: get_model_and_assets 生成 MJCF 模型
    CP->>PH: Physics.from_xml_string(xml, assets)
    CP->>TK: Balance(swing_up, sparse, random)
    CP->>ENV: control.Environment(physics, task, time_limit)
    SU-->>U: 返回 env（visualize_reward 写入 task）
    U->>ENV: reset()
    ENV->>PH: physics.reset_context()
    ENV->>TK: initialize_episode(physics)，随机化 qpos 与 qvel
    ENV->>TK: get_observation(physics)
    ENV-->>U: TimeStep（FIRST）
    loop 每个控制步 env.step(action)
        U->>ENV: step(action)
        ENV->>TK: before_step(action, physics)
        ENV->>PH: physics.step(n_sub_steps)
        PH->>MJ: mj_step，或 mj_step2 加 mj_step1 同步状态
        ENV->>TK: after_step(physics)
        ENV->>TK: get_reward(physics)
        ENV->>TK: get_observation(physics)
        ENV-->>U: TimeStep（observation、reward、discount）
    end
```

图依据：google-deepmind/dm_control@f1f91e0，实际读过 dm_control/suite/__init__.py（load、build_environment 段）、dm_control/suite/cartpole.py（balance、get_model_and_assets、initialize_episode、get_observation、get_reward 段）、dm_control/rl/control.py（Environment.reset、step 段；physics.step 的声明行）、dm_control/mujoco/engine.py（step 相关 mj_step 段）。未读 Physics 基类中 step 的完整实现、get_termination 的触发条件，以及渲染路径；时序图中的 physics.step 与 mj_step 之间的桥接按调用名标注。

## 关联页面

- [MuJoCo（物理引擎）](./mujoco.md) — 底层动力学与接触求解
- [MuJoCo MJX](./mujoco-mjx.md) — JAX 批量 / 可微执行后端（与 MJCF 对齐）
- [Brax](./brax.md) — JAX RL 训练；README 引导与 Playground / MJX 组合
- [Gymnasium](./gymnasium.md) — 单智能体 RL 环境 API 标准；与 Control Suite 并行的另一条 MuJoCo 基准线
- [Cartpole 问题](../concepts/cartpole.md) — dm_control cartpole 的 swingup/balance 与 Gym / Isaac 平衡任务对照
- [Reinforcement Learning（方法总览）](../methods/reinforcement-learning.md) — 与连续控制基准的关系
- [Locomotion（任务）](../tasks/locomotion.md) — walker / humanoid 等域在任务层面的位置
- [仿真器选型指南（Query）](../queries/simulator-selection-guide.md) — 与 Isaac Lab、Genesis 等并列讨论时的上下文
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页可归入其 ③ 策略任务成功率评测层：MuJoCo Control Suite 连续控制 RL 基准

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [vla](../methods/vla.md)

## 推荐继续阅读

- 论文原文：[DeepMind Control Suite（arXiv:1801.00690）](https://arxiv.org/abs/1801.00690)
- 仓库与安装说明：[google-deepmind/dm_control](https://github.com/google-deepmind/dm_control)
- 入门 Colab：仓库 README 中的 `tutorial.ipynb` 徽章链接

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://www.sciencedirect.com/science/article/pii/S2665963820300099)

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)

## 参考来源

- [dm_control（仓库归档）](../../sources/repos/dm_control.md)
- [DeepMind Control Suite（论文摘录）](../../sources/papers/dm_control_suite.md)

- [`sources/papers/lc_awesome_sim2real_noarxiv_101_dm-control-software-and-tasks-for-contin.md`](../../sources/papers/lc_awesome_sim2real_noarxiv_101_dm-control-software-and-tasks-for-contin.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://www.sciencedirect.com/science/article/pii/S2665963820300099>

- [`sources/papers/rcl_awesome_wam_1801_00690_deepmind-control-suite.md`](../../sources/papers/rcl_awesome_wam_1801_00690_deepmind-control-suite.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/1801.00690>
- 源码核对（2026-11-02）：google-deepmind/dm_control@f1f91e0，读过 dm_control/suite/__init__.py、dm_control/suite/cartpole.py、dm_control/rl/control.py、dm_control/mujoco/engine.py；时序图依据以上文件，未运行代码。
