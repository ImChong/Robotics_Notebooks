---
type: entity
tags: [framework, simulation, humanoid, sim2real, nvidia, newton, mujoco, isaac-gym]
status: complete
updated: 2026-12-02
related:
  - ./amass.md
  - ./kimodo.md
  - ./mimickit.md
  - ../methods/imitation-learning.md
  - ../methods/smp.md
  - ../methods/amp-reward.md
  - ../methods/add.md
  - ../methods/deepmimic.md
  - ./xue-bin-peng.md
  - ./paper-gentrack.md
  - ./paper-bfm-17-maskedmimic.md
  - ./paper-loco-manip-161-097-harmon.md
original:
  - ../../sources/repos/protomotions.md
sources:
  - ../../sources/repos/protomotions.md
  - ../../sources/sites/maskedmimic-nvidia-par.md
summary: "ProtoMotions3 是 NVIDIA 开源的 GPU 加速人形仿真与学习框架，强调多后端、大规模动捕数据管线、模块化任务拼装与 ONNX 化 Sim2Real 部署。"
---

# ProtoMotions：大规模人形机器人仿真框架 | Scalable Humanoid Simulation and Learning

## 一句话定义

**ProtoMotions**（当前主线为 **ProtoMotions3**）是 NVIDIA Labs 维护的 **GPU 加速仿真 + 强化学习训练** 框架：面向 **动画角色** 与 **人形机器人** 的通用运动技能学习，并把「海量参考动作 → 并行物理 rollout → 可导出策略」收敛到同一套代码组织里。官方定位为跨 **动画 / 机器人 / RL** 社区的 **快速原型平台**，Apache-2.0 许可。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| ONNX | Open Neural Network Exchange | 跨框架神经网络模型交换格式 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| AMASS | Archive of Motion Capture as Surface Shapes | 大规模统一人体动捕数据集 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| SMPL | Skinned Multi-Person Linear Model | 常见人体参数化模型与重定向源 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| ADD | Adversarial Differential Discriminator | 差分判别、减少碎片化 reward 的 AMP 演进 |
| MDP | Markov Decision Process | 状态–动作–奖励–转移的标准序贯决策建模框架 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| SMP | Score-Matching Motion Prior | 可复用的 score-matching 运动先验模块 |

## 为什么重要？

- **规模与吞吐**：面向 AMASS、BONES-SEED 等 **万级～十万级 motion** 的数据形态设计，强调多 GPU 分片与大批量环境并行，适合作为「一条策略吃尽整个公开动作库」类研究的工程底座。
- **观测与部署对齐**：Sim2Sim / Sim2Real 叙事里反复强调 **只使用真机可得的观测**；部署路径导出 **单文件 ONNX（含观测计算）**，降低与机载中间件重复实现观测栈的风险。
- **多物理引擎**：在 Newton、Isaac 系、MuJoCo 等后端之间切换做对照，有助于发现 **引擎特有接触/积分差异** 带来的伪成功或伪失败。
- **与 MimicKit 互补**：算法族谱与论文级最小实现见 [MimicKit](./mimickit.md)；需要 **工业级数据管线、后端抽象与部署故事** 时再回到本框架。
- **GPC 训练底座**：[GPC](./paper-gpc-generative-pretrained-controllers.md)（SIGGRAPH 2026，arXiv:2606.29148）在 Isaac Gym 上基于本框架完成 **>600 h** FSQ 跟踪与 GPT 式生成式控制器训练（BONES 主实验 24×A100），是 **大规模离散运动 token 预训练** 的近期文献实例。
- **公开 checkpoint 后训练**：[GenTrack](./paper-gentrack.md)（AAAI 2027）把本框架的 AMP/PPO tracker 与 SONIC 并列，做 robot-native 生成器–跟踪器在线互训；ProtoMotions 支主要抬 Wild-G1 覆盖与 MPJPE，不是全面碾压。

## 核心机制：能力栈（从 README 与官方文档归纳）

| 方向 | 要点 |
|------|------|
| 数据 | AMASS 全量、PHUMA、BONES / SOMA 骨架、Kimodo 生成动作等；各数据集有独立 **getting_started** 准备文档。 |
| 重定向 | v3 默认 [**PyRoki**](./paper-notebook-pyroki.md) 优化式重定向（早期为 Mink）；目标是把 SMPL 系动作 **批量映射** 到指定机器人骨架。 |
| 训练 | 大规模 PPO 族训练循环 + 模块化 **Agent**（官方以 **ADD** 等为例展示「数十行级」接入新算法）。 |
| 仿真 | Newton、IsaacLab、IsaacGym、MuJoCo 等组合；Genesis 在 README 中标记为未充分测试，但提供接口层示例。 |
| 任务 | 以 **MDP 组件** 拼装控制逻辑、观测核、任务奖励与实验配置，避免单体式巨型 `Env` 类。 |
| 部署 | 以 **Unitree G1** 为主叙事，结合 **RoboJuDo** 与 ONNX 导出做端到端教程。 |

## 工程实践：从原始资料到可跑策略

下图概括官方文档反复出现的 **数据准备 → 并行学习 → 引擎侧验证 →（可选）真机** 路径；具体脚本与 YAML 以 [官方文档](https://protomotions.github.io/) 为准。

```mermaid
flowchart LR
  subgraph Data["数据与重定向"]
    D1["AMASS / BONES / Kimodo 等<br/>原始动作资产"]
    D2["PyRoki（或上游工具）<br/>批量 retarget"]
    D1 --> D2
    D2 --> D3["机器人可执行参考轨迹<br/>+ 元数据/划分"]
  end

  subgraph Train["仿真内学习"]
    T1["选择 robot / simulator<br/>与并行规模"]
    T2["Rollout：物理状态 +<br/>真机风格观测"]
    T3["PPO 族 + 任务/模仿<br/>奖励与（可选）判别器"]
    T1 --> T2 --> T3
    D3 --> T1
  end

  subgraph Verify["验证与迁移"]
    V1["Sim2Sim：切换 Newton /<br/>IsaacGym / MuJoCo"]
    V2["导出 ONNX<br/>（观测 baked-in）"]
    V3["机载栈 e.g. RoboJuDo<br/>加载策略"]
    T3 --> V1
    T3 --> V2 --> V3
  end
```

## 模块化任务拼装（官方 steering 示例的心智模型）

仓库用 **Control / Observation / Reward / Experiment** 四层表说明「新任务不必从单类继承开始写」；下图是抽象后的依赖关系，便于对照源码目录。

```mermaid
flowchart TD
  C["Control<br/>任务状态机 / 目标采样<br/>例: steering_control.py"]
  O["Observation<br/>张量化几何特征<br/>例: obs/steering.py"]
  R["Reward<br/>任务项加权<br/>例: rewards/task.py"]
  E["Experiment<br/>组装 MdpComponent<br/>例: experiments/.../mlp.py"]

  C --> E
  O --> E
  R --> E
  E --> L["并行 Env + Agent<br/>训练 / 评估循环"]
```

## 源码运行时序图

以下时序对照 `NVlabs/ProtoMotions`（`main` 分支）中 [protomotions/train_agent.py](https://github.com/NVlabs/ProtoMotions/blob/main/protomotions/train_agent.py)、[protomotions/launch/training.py](https://github.com/NVlabs/ProtoMotions/blob/main/protomotions/launch/training.py)、[protomotions/agents/base_agent/agent.py](https://github.com/NVlabs/ProtoMotions/blob/main/protomotions/agents/base_agent/agent.py)、[protomotions/envs/base_env/env.py](https://github.com/NVlabs/ProtoMotions/blob/main/protomotions/envs/base_env/env.py) 与 [deployment/export_to_onnx.py](https://github.com/NVlabs/ProtoMotions/blob/main/deployment/export_to_onnx.py)，展示从训练启动、环境 `STEP_PHASES` 推进到 ONNX 导出的运行时路径：

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "train_agent.py / launch/training.py"
  participant Agent as "BaseAgent / PPO (agent.py)"
  participant Env as "BaseEnv (env.py)"
  participant Sim as "Simulator 后端 (Newton/IsaacLab/IsaacGym/MuJoCo)"
  participant Export as "deployment/export_to_onnx.py"

  CLI->>CLI: "import_simulator_before_torch() 后调用 training.run()"
  CLI->>Env: "build_env_from_configs(configs, fabric.device)"
  CLI->>Agent: "AgentClass(config, env, fabric) -> setup() -> load() -> fit()"

  loop "每个训练 Epoch (BaseAgent.fit)"
    loop "Rollout 步 step in 0..num_steps"
      Agent->>Env: "env.reset(done_indices)"
      Agent->>Agent: "collect_rollout_step: model(obs_td) 写入 experience_buffer"
      Agent->>Env: "env.step(action)"
      Env->>Sim: "_action_stage.act() -> simulator.step(processed)"
      Env->>Sim: "_episode.tick() -> simulator.get_robot_state()"
      Env->>Env: "sensors.step() -> _state_history.push() -> _advance_owners"
      Env->>Env: "_publish() 上下文 -> _observations/_rewards/_terminations.compute"
      Env-->>Agent: "返回 (obs, rew_buf, reset_buf, terminate_buf, extras)"
      Agent->>Agent: "post_env_step_modifications -> record_rollout_step"
    end
    Agent->>Agent: "optimize_model() 更新策略并保存 last.ckpt"
  end

  Note over Agent,Export: "无仿真器导出阶段"
  Export->>Export: "读取 checkpoint + BakedAnchorFK -> 导出 unified_pipeline.onnx + .yaml"
```

> **源码映射说明**：训练入口先由 `protomotions/train_agent.py` 在导入 `torch` 前初始化物理后端，再移交 `protomotions/launch/training.py` 构建 `BaseEnv` 与 `Agent` 并启动 `agent.fit()`；环境每步严格按 `protomotions/envs/base_env/env.py` 中 `BaseEnv.step` 的阶段顺序推进；真机/仿真策略导出见 `deployment/export_to_onnx.py`。

## 与 MimicKit、Kimodo 的关系

- **[MimicKit](./mimickit.md)**：同一作者线的 **轻量** 研究框架，DeepMimic / AMP / ASE / ADD / SMP 等方法在统一 `run.py` 体系下对照实验更方便。
- **ProtoMotions3**：更强调 **多仿真器抽象、万级环境、数据准备与 ONNX 部署**；与 [Kimodo](./kimodo.md) 官方文档打通「文生动作 → 物理策略 → 真机」工作流。

## 关联页面

- [GPC（Generative Pretrained Controllers）](./paper-gpc-generative-pretrained-controllers.md) — 基于本框架的 FSQ + Transformer 生成式预训练（SIGGRAPH 2026）
- [GenTrack（论文实体）](./paper-gentrack.md) — 以本框架公开 tracker 为骨干之一的生成器–跟踪器后训练（未开源）
- [MimicKit](./mimickit.md)、[Kimodo](./kimodo.md)、[Xue Bin Peng](./xue-bin-peng.md)
- [模仿学习](../methods/imitation-learning.md)、[DeepMimic](../methods/deepmimic.md)、[ADD](../methods/add.md)、[AMP 奖励](../methods/amp-reward.md)、[SMP](../methods/smp.md)

## 局限与使用注意

- **引擎差异**：不同后端的接触、摩擦与求解器默认参数不一致时，**Sim2Sim 通过** 不等于 **Sim2Real 稳**；需要保留域随机化、延迟与传感器噪声等常规机器人侧校验。
- **Genesis 等后端**：README 明确部分后端为 **实验性 / 未充分测试**，接入成本与行为契约需自行评估。
- **算力与数据许可**：AMASS、BONES 等数据集各有 **下载与学术/商业许可**；大规模训练前应先核对合规与存储带宽。

## 继续阅读

- [MimicKit](./mimickit.md) — 运动模仿算法对照实验床
- [Kimodo](./kimodo.md) — 与 ProtoMotions 官方衔接的文生运动
- [模仿学习](../methods/imitation-learning.md) — 任务层概念索引
- [ADD](../methods/add.md) — README 用作「易扩展算法」示例的差分判别器路线

## 参考来源

- 本页知识编译自仓库侧原始摘录：[sources/repos/protomotions.md](../../sources/repos/protomotions.md)（含 GitHub README 与 [protomotions.github.io](https://protomotions.github.io/) 文档入口归纳）
- 上游仓库：[NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions)

## 推荐继续阅读

- [机器人论文阅读笔记：ProtoMotions3 Open-source Framework for Humanoid Simulation and Control](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/ProtoMotions3_Open-source_Framework_for_Humanoid_Simulation_and_Control/ProtoMotions3_Open-source_Framework_for_Humanoid_Simulation_and_Control.html)
