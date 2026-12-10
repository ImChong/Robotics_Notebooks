---
type: entity
status: complete
project_id: repo-project-instinct-instinctlab
updated: '2026-12-10'
tags:
- repo
- github
summary: project-instinct/InstinctLab 的独立仓库级详情；基于 Isaac Sim 5.1.0 与 Isaac Lab 2.3.2 的人形机器人全身强化学习仿真与训练环境扩展库。
code: https://github.com/project-instinct/InstinctLab
repository_owner: project-instinct
original:
- ../../sources/repos/repo-project-instinct-instinctlab.md
sources:
- ../../sources/repos/repo-project-instinct-instinctlab.md
related:
- ../methods/reinforcement-learning.md
- ../methods/policy-optimization.md
- ./project-instinct.md
---

# InstinctLab 仓库详情 | project-instinct/InstinctLab

## 一句话定义

`project-instinct/InstinctLab` 是 Project Instinct 生态中的仿真与学习环境仓库，基于 Isaac Sim 5.1.0 与 Isaac Lab 2.3.2 封装独立扩展包 `instinctlab`，面向人形与足式机器人的全身强化学习训练、动捕数据预处理及 ONNX 策略导出。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RL | Reinforcement Learning | 强化学习，本项目配合外置库 `instinct_rl` 训练人形全身控制策略 |
| ONNX | Open Neural Network Exchange | 开放神经网络交换格式，通过 `play.py --exportonnx` 导出以交付真机部署 |
| GMR | General Motion Retargeting | 通用动作重定向，`scripts/GMR_to_instinct.py` 用于转换其 `.pkl` 轨迹 |
| URDF | Unified Robot Description Format | 统一机器人描述格式，用于 `pytorch_kinematics` 计算机器人链正运动学变换 |

## 为什么重要

许多基于 Isaac Lab 的全身控制研究将任务代码直接塞入 Isaac Lab 主仓库内部，升级或跨项目复现极易冲突。`project-instinct/InstinctLab` 采用独立的 Omniverse/Isaac Lab 扩展仓库组织方式，将仿真环境（`InstinctLab`）、强化学习训练算法库（`instinct_rl`）与真机部署栈（`instinct_onboard`）解耦，并以时间戳实验目录承载配置、权重与导出模型，形成了从动捕数据过滤、并行仿真训练到实机迁移的工程闭环。

## 核心机制与资料入口

- **独立扩展包与环境注册（`source/instinctlab/` & `README.md`）**：核心代码作为独立包 `instinctlab` 安装在 Isaac Lab 环境之外，任务通过 `gym.register` 统一绑定入口 `instinctlab.envs:InstinctRlEnv` 及对应的 `env_cfg_entry_point` 与 `instinct_rl_cfg_entry_point`。
- **训练主入口（`scripts/instinct_rl/train.py` & `cli_args.py`）**：脚本首先解析命令行与 `--video` 参数并调用 `AppLauncher(args_cli)` 启动 Isaac Sim；随后通过 `@hydra_task_config(args_cli.task, "instinct_rl_cfg_entry_point")` 加载环境与运行器配置，支持单机及基于 `LOCAL_RANK` 的多 GPU `nccl` 分布式训练（含 `auto_affinity()` CPU 绑核）。创建 `gym.make` 环境后，若为 `DirectMARLEnv` 则转换为单智能体接口，经 `InstinctRlVecEnvWrapper` 包装并交由 `instinct_rl.runners.OnPolicyRunner` 执行 `runner.learn(...)`，同时把 `env.yaml`、`agent.yaml` 与 git 状态转存至带时间戳的 `logs/instinct_rl/` 目录。
- **动作数据管线（`scripts/GMR_to_instinct.py` & `scripts/amass_filter.py`）**：`GMR_to_instinct.py` 读取 GMR 生成的 `.pkl` 轨迹（29 DoF 关节顺序），借助 `pytorch_kinematics` 读取 URDF 将基座参考系由 `pelvis` 转换至目标连杆（默认 `torso_link`）并保存为 `_retargeted.npz`；`amass_filter.py` 则启动无头 `AppLauncher` 并结合 `HumanoidSmplRotationalIK` 过滤 AMASS 动作集。

### 项目流程

```mermaid
flowchart LR
  DATA["动捕轨迹准备<br/>(GMR_to_instinct.py / amass_filter.py)"] --> TASK["gym.register 任务配置<br/>(InstinctRlEnv + env_cfg)"]
  TASK --> TRAIN["scripts/instinct_rl/train.py<br/>AppLauncher + InstinctRlVecEnvWrapper"]
  TRAIN --> RUNNER["instinct_rl OnPolicyRunner<br/>单卡或多卡 NCCL 训练"]
  RUNNER --> EXPORT["play.py --exportonnx<br/>导出模型至时间戳日志目录"]
  EXPORT --> ONBOARD["移交外部 instinct_onboard 部署真机"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant User as "用户 CLI"
  participant Train as "scripts/instinct_rl/train.py"
  participant App as "Isaac Lab AppLauncher"
  participant Gym as "gym.make / InstinctRlVecEnvWrapper"
  participant Runner as "instinct_rl.runners.OnPolicyRunner"
  User->>Train: "传入 --task --num_envs --headless 等参数"
  Train->>App: "AppLauncher(args_cli) 启动仿真应用"
  Train->>Train: "@hydra_task_config 加载 env_cfg 与 agent_cfg"
  opt "LOCAL_RANK 存在 (分布式训练)"
    Train->>Train: "dist.init_process_group('nccl') 与 auto_affinity()"
  end
  Train->>Gym: "gym.make(task, cfg) 并封装 InstinctRlVecEnvWrapper"
  Train->>Runner: "OnPolicyRunner(env, agent_cfg.to_dict(), log_dir)"
  opt "agent_cfg.resume 为 True"
    Train->>Runner: "runner.load(resume_path)"
  end
  Train->>Runner: "runner.learn(num_learning_iterations)"
  Train->>App: "env.close() 与 simulation_app.close()"
```

*图依据：基于 `scripts/instinct_rl/train.py`、`scripts/instinct_rl/cli_args.py`、`scripts/GMR_to_instinct.py` 与 `README.md` 源码整理。*

## 工程实践

- **版本锁定**：`README.md` 明确要求 **Isaac Sim 5.1.0**、**Isaac Lab 2.3.2**（指定上游提交 `f73c331738`）、**Python 3.11**（`source/instinctlab/setup.py` 声明 `python_requires=">=3.11"`），且本仓库应克隆在 `IsaacLab` 目录**外部**并分别以可编辑模式安装 `instinct_rl` 与 `source/instinctlab`。
- **真机生态边界**：本仓库仅覆盖仿真环境与训练/预处理脚本，`instinct_rl` 与真机端 `instinct_onboard` 分别独立维护在同组织其他仓库中；新建任务若缺少各级子目录的 `__init__.py`，将导致 Gym 注册表无法发现任务。

## 局限

- 本页是对提交 `de6b92f0` 的静态源码与文档核对，未启动 Isaac Sim 5.1.0 执行强化学习训练、ONNX 导出或运动数据转换脚本。
- **许可冲突与商用限制**：`README.md`、`LICENSE` 与 `CONTRIBUTOR_AGREEMENT.md` 均明确声明全库受 **`CC BY-NC 4.0`**（禁止商业用途）与 IsaacLab 继承条款约束，且提交 PR 需转让版权给项目维护方；但 `source/instinctlab/setup.py` 元数据中仍写着 `license="MIT"`，切勿仅依据 `setup.py` 误判为可商用。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [policy-optimization](../methods/policy-optimization.md)
- [独立关联资料](project-instinct.md)

## 参考来源

- [上游 GitHub](https://github.com/project-instinct/InstinctLab)
- [核对的 README](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/README.md)
- [训练入口 scripts/instinct_rl/train.py](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/scripts/instinct_rl/train.py)
- [动作转换 scripts/GMR_to_instinct.py](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/scripts/GMR_to_instinct.py)
- [扩展安装配置 source/instinctlab/setup.py](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/source/instinctlab/setup.py)
- [档案与版本信息](../../sources/repos/repo-project-instinct-instinctlab.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
