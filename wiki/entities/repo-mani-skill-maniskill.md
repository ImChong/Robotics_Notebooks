---
type: entity
status: complete
project_id: repo-mani-skill-maniskill
updated: '2026-12-10'
tags:
- repo
- github
summary: mani-skill/ManiSkill 的独立仓库级详情；基于 SAPIEN 与 PhysX GPU 并行仿真的机器人操作技能训练、Real2Sim 评估与多模态基准框架（ManiSkill 3）。
code: https://github.com/mani-skill/ManiSkill
repository_owner: mani-skill
original:
- ../../sources/repos/repo-mani-skill-maniskill.md
sources:
- ../../sources/repos/repo-mani-skill-maniskill.md
related:
- ../methods/robot-simulation-integration.md
- ../methods/engineering-simulation-workflow.md
---

# ManiSkill 仓库详情 | mani-skill/ManiSkill

## 一句话定义

`mani-skill/ManiSkill`（ManiSkill 3）是基于 SAPIEN 与 PhysX 构建的开源 GPU 并行化机器人操作仿真器与基准框架，支持大规模并行视觉/状态仿真、异构场景批量生成以及强化学习/模仿学习/VLA 策略评测。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RGBD | Red Green Blue Depth | 彩色与深度图观测模态，ManiSkill 3 支持 GPU 并行渲染 RGBD 与分割掩码 |
| ACT | Action Chunking with Transformers | 仓库 `examples/baselines/act/` 内置的模仿学习动作分块基线算法 |
| TD-MPC2 | Temporal Difference Learning for Model Predictive Control v2 | 仓库基线内置的基于模型的强化学习与规划算法 |
| Real2Sim | Real-to-Simulation | 将真实场景重建为 GPU 并行仿真环境以批量加速评估真机策略的流程 |

## 为什么重要

操作技能学习与 VLA 策略评测往往受限于真机实验吞吐低、场景重置慢以及不同仿真器间接口碎片化。`mani-skill/ManiSkill`（RSS 2025 论文 *ManiSkill3* 官方仓库）将 GPU 并行 PhysX 物理步进、Vulkan 光栅化/光线追踪渲染（含异构并行场景与多种机器人本体如单臂、移动操作臂、人形与灵巧手）统一封装进标准 `gymnasium.Env` 接口，并自带 ACT、Diffusion Policy、RLPD、RFCL、TD-MPC2 等基线脚本，是具身操作领域的核心开源基准之一。

## 核心机制与资料入口

- **统一仿真基类（`mani_skill/envs/sapien_env.py`）**：核心类 `BaseEnv` 继承 `gymnasium.Env`，将底层 `ManiSkillScene`、传感器系统（`Camera` / `StereoDepthCameraConfig`）、智能体控制器（`BaseAgent` / `MultiAgent`）、批量随机数生成器（`BatchedRNG`，保障 CPU 与 GPU 同种子数据一致）和渲染后端调度抽象在统一配置下。用户可通过 `sim_backend`（`"auto"` / `"physx_cpu"` / `"physx_cuda"`）与 `render_backend`（`"gpu"` / `"cpu"` / `"none"`）灵活切换单环境 CPU 调试或千级并行 GPU 仿真。
- **示例与基线生态（`mani_skill/examples/` & `examples/baselines/`）**：`demo_random_action.py` 展示了通过 `tyro` 解析命令行参数、`gym.make` 创建任务、可选挂载 `RecordEpisode` 录制视频并循环执行 `env.step` 的标准最小用法；`examples/baselines/` 提供了 ACT（状态与 RGBD 版）、Diffusion Policy、RFCL、RLPD 与 TD-MPC2 等多套端到端训练与评测脚本，读取 `.h5` 演示轨迹并通过 `SummaryWriter` / W&B 记录指标。
- **资产与环境配置（`mani_skill/__init__.py` & `setup.py`）**：默认在 `~/.maniskill/`（可通过 `MS_ASSET_DIR` 覆盖）管理下载的场景与模型资产（借助 `huggingface_hub` 分发），核心运动规划与运动学依赖 `mplib==0.1.1`（Linux）和 `pytorch_kinematics==0.7.6`。

### 项目流程

```mermaid
flowchart LR
  CLI["任务脚本 / 基线训练<br/>(demo_random_action / baselines)"] --> MAKE["gym.make(env_id, sim_backend, obs_mode)"]
  MAKE --> ENV["BaseEnv (sapien_env.py)<br/>构建 ManiSkillScene 与 Agent"]
  ENV --> WRAP["可选封装 (RecordEpisode / VecEnv)"]
  WRAP --> LOOP["env.reset(seed) -> env.step(action)"]
  LOOP --> SIM["SAPIEN PhysX CPU/GPU 物理步进<br/>+ Vulkan 渲染观测"]
  SIM --> LOOP
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Caller as "demo_random_action.py / 训练脚本"
  participant Gym as "gymnasium.make"
  participant Env as "BaseEnv (sapien_env.py)"
  participant Wrap as "RecordEpisode"
  participant Sapien as "SAPIEN PhysX / Render"
  Caller->>Gym: "传入 env_id, obs_mode, num_envs, sim_backend"
  Gym->>Env: "实例化任务环境并配置传感器与控制器"
  opt "指定 --record_dir"
    Caller->>Wrap: "RecordEpisode(env, record_dir)"
  end
  Caller->>Env: "env.reset(seed, options={'reconfigure': True})"
  Env->>Sapien: "初始化物理子场景与 BatchedRNG"
  loop "回合执行"
    Caller->>Env: "env.step(action)"
    Env->>Sapien: "执行控制指令并步进 PhysX / 采集观测"
    Sapien-->>Env: "返回 obs, reward, terminated, truncated, info"
    Env-->>Caller: "返回批量张量或数组"
  end
  Caller->>Env: "env.close() 释放仿真资源"
```

*图依据：基于 `mani_skill/envs/sapien_env.py`、`mani_skill/examples/demo_random_action.py` 与 `examples/baselines/act/train.py` 源码整理。*

## 工程实践

- **系统与渲染兼容性**：`README.md` 明确列出了平台支持矩阵——仅 **Linux + NVIDIA GPU** 同时支持 CPU 仿真、GPU 并行仿真与 Vulkan 渲染；Windows 与 macOS 暂不支持 GPU 并行物理仿真；WSL 下不支持 GPU 仿真且默认不支持渲染。Linux 部署前需按官方文档配置 Vulkan 驱动并安装与系统匹配的 `torch`。
- **双轨许可注意**：代码与刚体环境本身采用 Apache-2.0（`LICENSE-3RD-PARTY` 含 PyTorch3D BSD 声明），但环境内包含的物体/场景资产采用 **`CC BY-NC 4.0`**（非商业使用）许可；商业用途需替换或另行授权资产。
- **版本回退**：若需使用旧版 ManiSkill2（`mani_skill==0.5.3`），需切换至 `v0.5.3` tag。

## 局限

- 本页是对提交 `62ff3a58` 的静态源码核对，未配置 Vulkan/SAPIEN 环境执行仿真步进、基准训练或 FPS 吞吐验证。
- 并非所有任务都适合 GPU 并行（`BaseEnv` 文档注释提醒：含大量移动物体的环境有时多核 CPU 并行反而比 GPU 更快，且 `physx_cpu` 后端强制 `num_envs == 1`）。

## 关联页面

- [robot-simulation-integration](../methods/robot-simulation-integration.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/mani-skill/ManiSkill)
- [核对的 README](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/README.md)
- [仿真环境基类 sapien_env.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py)
- [随机动作示例 demo_random_action.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/examples/demo_random_action.py)
- [构建配置 setup.py](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/setup.py)
- [档案与版本信息](../../sources/repos/repo-mani-skill-maniskill.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
