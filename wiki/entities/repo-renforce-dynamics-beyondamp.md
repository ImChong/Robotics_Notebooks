---
type: entity
status: complete
project_id: repo-renforce-dynamics-beyondamp
updated: '2026-12-10'
tags:
- repo
- github
summary: Renforce-Dynamics/beyondAMP 是支持 IsaacLab 与 mjlab（MuJoCo-Warp）双后端的人形机器人 AMP 训练管线，解耦动作数据集、AMP 环境封装与 rsl_rl_amp 算法实现。
code: https://github.com/Renforce-Dynamics/beyondAMP
repository_owner: Renforce-Dynamics
original:
- ../../sources/repos/repo-renforce-dynamics-beyondamp.md
sources:
- ../../sources/repos/repo-renforce-dynamics-beyondamp.md
related:
- ../methods/whole-body-motion-tracking.md
- ../methods/robot-policy-learning.md
---

# beyondAMP 仓库详情 | Renforce-Dynamics/beyondAMP

## 一句话定义

`Renforce-Dynamics/beyondAMP` 是一个旨在以最小改动将对抗运动先验（AMP）接入任意 IsaacLab 或 `mjlab`（MuJoCo-Warp）人形机器人任务的统一训练框架。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| AMP | Adversarial Motion Priors | 对抗运动先验，通过判别器将参考动作风格奖励与任务奖励线性插值结合 |
| ASE | Adversarial Skill Embeddings | 对抗技能嵌入，对应 `rsl_rl_amp` 中包含的 `ASEPPO` 变体算法 |
| GAIL | Generative Adversarial Imitation Learning | 生成对抗模仿学习，对应 `rsl_rl_amp` 中提供的 `GAILPPO` 算法模块 |
| CLI | Command-Line Interface | 命令行入口，仓库将 IsaacLab 与 `mjlab` 入口分置 `factoryIsaac` 与 `factoryMjlab` |

## 为什么重要

在人形机器人运动控制研究中，IsaacLab（PhysX）常用于大规模并行训练，而基于 MuJoCo / MuJoCo-Warp 的 `mjlab` 便于高保真接触仿真与 sim-to-sim 验证。`beyondAMP` 将参考动作数据集、AMP 观测组与 `AMPEnvWrapper` 契约抽象为后端无关接口，使同一个 `AMPOnPolicyRunner` 可以在不依赖 IsaacLab 包的情况下直接驱动 `mjlab` 训练，显著降低跨引擎维护两套 AMP 代码的成本。

## 核心机制与资料入口

- **双仿真后端与解耦设计**：仓库在 `source/` 下拆分为核心共享包 `beyondAMP`（含 `MotionDataset`、`WeightedMotionDataset`、`isaaclab` 与 `mjlab` 各自的 `AMPEnvWrapper` 及 `obs_groups`）、算法包 `rsl_rl_amp`（含 `AMPOnPolicyRunner`、`AMPPPO`、`AMPPPOWeighted`、`ASEPPO`、`GAILPPO`、`AMPDiscriminator` 与 `ReplayBuffer`），以及两套独立任务包 `amp_tasks`（IsaacLab）与 `amp_tasks_mjlab`（包含 `Mjlab-AMP-Velocity-Flat-Unitree-G1` 等任务）。
- **后端无关 `AMPEnvWrapper` 契约（`amp_wrapper.py`）**：封装类向上层 `AMPOnPolicyRunner` 统一提供 `get_observations()`、`get_amp_observations()`、`dof_pos_limits` 与 `step(..., not_amp=False)` 接口，后者同步返回普通策略观测、特权观测、`reset_env_ids` 与重置前最后一帧 `terminal_amp_states`，保证判别器在回合截断或终止时能拿到正确状态转移对 `(amp_obs, next_amp_obs_with_term)`。
- **运动数据与判别器混合奖励**：`AMPOnPolicyRunner.learn()` 在每个 rollout 步调用 `discriminator.predict_amp_reward(amp_obs, next_amp_obs_with_term, task_rewards, normalizer=amp_normalizer)`，按 `amp_task_reward_lerp` 融合任务奖励与风格奖励后交给 `AMPPPO` 更新，并搭配 `scripts/factoryIsaac/train.py` 与 `scripts/factoryMjlab/train.py` 独立启动。

### 项目流程

```mermaid
flowchart LR
    Motion["参考动作集 (MotionDataset / WeightedMotionDataset)"] --> Backend{"仿真后端选择"}
    Backend -->|"IsaacLab (PhysX)"| Isaac["scripts/factoryIsaac/train.py + amp_tasks"]
    Backend -->|"mjlab (MuJoCo-Warp)"| Mj["scripts/factoryMjlab/train.py + amp_tasks_mjlab"]
    Isaac --> Wrap["beyondAMP.AMPEnvWrapper (统一 AMP 观测与终态契约)"]
    Mj --> Wrap
    Wrap --> Runner["rsl_rl_amp.AMPOnPolicyRunner (AMPPPO + AMPDiscriminator)"]
    Runner --> Ckpt["策略与判别器检查点 (附 sim2simlib 验证)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "factoryIsaac/train.py 或 factoryMjlab/train.py"
    participant Wrap as "AMPEnvWrapper (isaaclab / mjlab)"
    participant Runner as "AMPOnPolicyRunner"
    participant Disc as "AMPDiscriminator & Normalizer"
    participant Alg as "AMPPPO / AMPPPOWeighted"

    CLI->>Wrap: "实例化仿真环境并构建 MotionDataset"
    CLI->>Runner: "AMPOnPolicyRunner(env, train_cfg)"
    Runner->>Alg: "构建 ActorCritic, AMPDiscriminator 与 ReplayBuffer"
    loop "num_learning_iterations"
        loop "num_steps_per_env"
            Runner->>Alg: "act(obs, critic_obs, amp_obs)"
            Runner->>Wrap: "step(actions, not_amp=False)"
            Wrap-->>Runner: "obs, rewards, dones, reset_env_ids, terminal_amp_states"
            Runner->>Disc: "predict_amp_reward(amp_obs, next_amp_obs_with_term, rewards)"
            Runner->>Alg: "process_env_step(lerp_rewards, dones, infos, next_amp_obs_with_term)"
        end
        Runner->>Alg: "compute_returns() & update() 联合更新策略与判别器"
    end
```

> 图依据：基于 `scripts/factoryIsaac/train.py`、`scripts/factoryMjlab/train.py`、`source/beyondAMP/beyondAMP/isaaclab/rsl_rl/amp_wrapper.py` 及 `source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py` 整理。

## 工程实践

- 依赖栈随所选后端区分：`IsaacLab` 侧使用 `scripts/factoryIsaac/train.py`（支持 `argtool.py` 中的 YAML 覆写与 `--replicate` 配置加载）；`mjlab` 侧无需安装 IsaacLab，直接通过 `uv run` 或独立环境安装 `beyondAMP`、`rsl_rl_amp` 与 `amp_tasks_mjlab` 运行 `scripts/factoryMjlab/train.py`。
- 若接入自定义机器人，需确保环境同时暴露 `policy` 与 `amp` 两个观测组，并在 `AMPEnvWrapper` 中正确维护 `terminal_amp_states` 以避免回合重置步污染判别器转移样本。
- 仓库 `source/third_party/` 内附带了 `beyondMimic` 与 `sim2simlib` 子模块，用于参考动作源或跨引擎验证，部署前应核对关节顺序与力矩限制。

## 局限

本页面是在固定提交 `cee88cdc0958` 下的静态源码核对结果，未在本地实际运行 IsaacLab 或 `mjlab` 训练脚本，亦未实测文档声明的训练耗时与收敛指标；同时仓库根目录未提供顶层 `LICENSE` 文件（仅各子包 `setup.py` 标明 `BSD-3-Clause`），引用或再分发前应结合第三方子模块核查完整许可。

## 关联页面

- [whole-body-motion-tracking](../methods/whole-body-motion-tracking.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/Renforce-Dynamics/beyondAMP)
- [核对的 README](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/README.md)
- [factoryIsaac/train.py 源码](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/scripts/factoryIsaac/train.py)
- [factoryMjlab/train.py 源码](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/scripts/factoryMjlab/train.py)
- [amp_on_policy_runner.py 源码](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py)
- [档案与版本信息](../../sources/repos/repo-renforce-dynamics-beyondamp.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
