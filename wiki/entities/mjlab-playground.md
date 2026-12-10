---
type: entity
tags: [repo, mujoco, mjlab, reinforcement-learning, locomotion, unitree, booster]
status: complete
updated: 2026-12-10
original: ../../sources/repos/mjlab_playground.md
related:
  - ./mjlab.md
  - ./unitree-rl-mjlab.md
  - ./amp-mjlab.md
  - ./mujoco.md
  - ./freemocap.md
  - ../concepts/motion-retargeting.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/repos/mjlab_playground.md
summary: "mujocolab 维护的 mjlab 任务集合仓库：从 MuJoCo Playground 起步移植任务，提供 uv 驱动的并行训练与策略回放入口，首批覆盖 Go1 / Booster T1 等平地摔倒恢复（getup）示例。"
---

# mjlab_playground（mjlab 任务集合）

## 一句话定义

**mjlab_playground** 是构建在 [mjlab](./mjlab.md) 之上的足式机器人示例任务集合，移植自 MuJoCo Playground 的部分任务，提供由 `uv run train/play` 驱动的并行训练与策略回放闭环。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| API | Application Programming Interface | 应用程序编程接口 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |
| BC | Behavior Cloning | 将状态映射到动作的监督式模仿，易受分布偏移影响 |

## 为什么重要？

- **任务与框架解耦**：底层仍是 mjlab；本仓聚焦 **task id、奖励与课程式设计**，适合作为「在 mjlab 里新增一类技能」的模板。
- **与 Playground 对齐**：明确以 Playground 为上游参照，降低在 MuJoCo 生态内迁移任务的心智成本。
- **可脚本化入口**：`uv run train` / `uv run play` 与大批次并行环境（README 示例 `--num_envs 4096`）符合当前足式 RL 工程习惯。

## 流程总览

### 从动捕数据到 mjlab 系训练（概念管线）

下列流程表示 **常见研究组合**：动捕软件产出人体或环境坐标系下的运动估计，经几何/动力学处理后再进入仿真里的模仿学习或 RL；**mjlab_playground 仓库本身不内置 FreeMoCap 导入器**，图中虚线为工程上常接的模块。

```mermaid
flowchart LR
  subgraph capture["采集层"]
    A["多相机标定与录制<br/>例：FreeMoCap GUI"]
  end
  subgraph process["数据处理层"]
    B["三角化 / 滤波 / 骨架求解"]
    C["导出为通用格式<br/>BVH、TRC、NPZ 等"]
    D["可选：Motion Retargeting<br/>人形→目标机器人"]
  end
  subgraph sim["仿真训练层"]
    E["mjlab 环境<br/>参考轨迹或奖励 shaping"]
    F["mjlab_playground 任务<br/>train / play"]
  end
  A --> B --> C --> D --> E --> F
```

### 本仓库内的训练与回放闭环

```mermaid
flowchart TD
  S["uv sync<br/>锁定依赖"] --> T["uv run train TASK_ID<br/>并行环境 rollout"]
  T --> C["课程式惩罚收紧<br/>action rate / qvel / power"]
  C -->|"收敛或达到预算"| P["uv run play TASK_ID<br/>策略回放与检验"]
  P -->|"迭代改奖励/网络"| T
```

## 源码运行时序图

以下时序基于官方仓库 `mujocolab/mjlab_playground`（`main` 分支）中 `pyproject.toml`、`src/mjlab_playground/__init__.py`、`src/mjlab_playground/getup/config/go1/__init__.py`、`src/mjlab_playground/getup/config/go1/env_cfgs.py`、`src/mjlab_playground/getup/config/go1/rl_cfg.py`、`src/mjlab_playground/getup/getup_env_cfg.py`、`src/mjlab_playground/getup/mdp/`（`actions.py` / `events.py` / `rewards.py` / `terminations.py`）以及上游 `mujocolab/mjlab` 入口 `src/mjlab/scripts/train.py`、`src/mjlab/scripts/play.py`、`src/mjlab/envs/manager_based_rl_env.py` 核对整理：

```mermaid
sequenceDiagram
  autonumber
  participant CLI as uv run train / play (mjlab.scripts)
  participant Reg as mjlab_playground (__init__.py)
  participant Cfg as getup/config/go1 (env_cfgs / rl_cfg)
  participant Env as ManagerBasedRlEnv (mjlab)
  participant MDP as getup/mdp (actions/events/rewards/terminations)
  participant Runner as MjlabOnPolicyRunner (RSL-RL)

  CLI->>Reg: 通过 mjlab.tasks entry-point 自动导入 mjlab_playground
  Reg->>Cfg: register_mjlab_task("Mjlab-Getup-Flat-Unitree-Go1", ...)
  CLI->>Cfg: load_env_cfg / load_rl_cfg 组装 make_getup_env_cfg() 与 PPO 配置
  CLI->>Env: 创建 ManagerBasedRlEnv(cfg) 与 RslRlVecEnvWrapper
  CLI->>Runner: runner.learn(max_iterations=2000)
  loop 每个 PPO 迭代与环境步
    Runner->>Env: step(action)
    loop decimation=4 物理子步
      Env->>MDP: SettleRelativeJointPositionAction.apply_actions()
      Note over MDP: 若处于 settle_steps 且 settle_mask 为真则抑制动作
      Env->>Env: scene.write_data_to_sim() 与 sim.step() (MuJoCo Warp)
    end
    Env->>MDP: 计算 orientation/height/gated_posture 奖励与 energy_termination
    opt 环境终止或超时 (auto_reset)
      Env->>MDP: reset_fallen_or_standing() 随机跌倒或站立初始化并更新 settle_mask
    end
    Env-->>Runner: 返回观测、奖励与 done 信号
  end
  Note over CLI,Cfg: 策略回放时 uv run play 调用 load_env_cfg(task_id, play=True) 将 fall_probability 设为 1.0
```

关键复现入口：`uv run train Mjlab-Getup-Flat-Unitree-Go1 --num_envs 4096` 与 `uv run play Mjlab-Getup-Flat-Unitree-Go1`（脚本由依赖包 `mjlab` 提供，通过 `pyproject.toml` 的 `[project.entry-points."mjlab.tasks"]` 发现本仓注册的任务）。

## 公开任务摘记

| Task ID | 机器人 | 技能 |
|---------|--------|------|
| `Mjlab-Getup-Flat-Unitree-Go1` | Unitree Go1 | 平地摔倒恢复 |
| `Mjlab-Getup-Flat-Booster-T1` | Booster T1 | 平地摔倒恢复 |

README 给出了在 **NVIDIA 5090** 上的粗量级收敛时间（Go1 getup 约 2 分钟、T1 约 8 分钟）并强调 **继续训练** 时收紧动作变化率与功率相关惩罚以换更平滑策略；具体耗时随 GPU、环境数与随机种子变化，只宜作数量级参考。2026-11-09 复核上游 README：任务表与命令未变。

## 工程实践

- 训练与回放由 `mjlab.tasks` entry-point 自动注册，常用入口为 `uv run train Mjlab-Getup-Flat-Unitree-Go1 --num_envs 4096` 与 `uv run play Mjlab-Getup-Flat-Unitree-Go1`。
- 继续训练微调阶段可通过收紧 action rate、关节速度与功耗惩罚来平滑动作输出。

## 局限与风险

- 当前仓库主公开任务仍以 Go1 / Booster T1 两个平地 getup 任务为主，并非 Playground 全量任务镜像；官方给出的 RTX 5090 收敛时长仅作量级参考，非硬基准。

## 关联页面

- [mjlab](./mjlab.md) — 底层框架（Isaac Lab 风格 API + MuJoCo Warp）
- [MuJoCo](./mujoco.md) — 物理内核与 Playground 上游
- [unitree-rl-mjlab](./unitree-rl-mjlab.md) — Unitree 官方 mjlab 训练栈（与 playground 任务互补）
- [AMP_mjlab](./amp-mjlab.md) — G1 等机型上的 AMP 统一策略参考实现
- [Motion Retargeting](../concepts/motion-retargeting.md) — 动捕轨迹进入机器人任务前常见映射步骤
- [FreeMoCap](./freemocap.md) — 低成本开源动捕平台，可与本管线在数据侧衔接
- [模仿学习](../methods/imitation-learning.md) — 参考轨迹与 RL/BC 结合范式
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：了解该任务仓库基于大规模并行仿真进行策略训练的强化学习范式。

## 推荐继续阅读

- [MuJoCo Playground 站点](https://playground.mujoco.org/) — 任务设计与交互参考
- [mjlab 论文（arXiv:2601.22074）](https://arxiv.org/abs/2601.22074) — 框架动机与基准

## 参考来源

- [sources/repos/mjlab_playground.md](../../sources/repos/mjlab_playground.md)
- [mujocolab/mjlab_playground](https://github.com/mujocolab/mjlab_playground)
