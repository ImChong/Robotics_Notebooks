---
type: entity
tags: [repo, whole-body-control, humanoid, privileged-training, lora, sonic, post-training, mjlab, usc, unitree-g1]
status: complete
updated: 2026-12-06
project_id: orcs
code: https://github.com/lok-i/orcs
original:
  - ../../sources/repos/lok_i_orcs.md
related:
  - ./paper-vibe.md
  - ./nvidia-sonic.md
  - ../concepts/privileged-training.md
  - ../concepts/whole-body-control.md
  - ./gr00t-wholebodycontrol.md
  - ../tasks/loco-manipulation.md
  - ./unitree-g1.md
sources:
  - ../../sources/repos/lok_i_orcs.md
summary: "ORCS v0.1.2：在冻结的 SONIC 或 SuperMimic 上做特权 LoRA 后训练，包含重定向与四个任务族；公开六份 checkpoint，不等于 ViBe 视觉后训练或可部署学生。"
---

# ORCS（Optimize, Retarget, Control Suite）

**ORCS**（[GitHub](https://github.com/lok-i/orcs)，[HF 权重](https://huggingface.co/lkrajan/orcs)）是南加州大学 Lokesh Krishna 等发布的特权人形控制工具链。用 mjlab 与 RSL-RL PPO，在冻结 SONIC 或 SuperMimic 后训练任务适配器；与 ViBe 论文的直接视觉后训练是相关但不同的路径。


## 一句话定义

**先训看得见的 oracle，再（计划）蒸馏给机载感知 student——ORCS 把「在 SONIC 或 SuperMimic 上 LoRA 后训练特权全身任务」做成可 `play` / `train` 的任务包与数据管线。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ORCS | Optimize, Retarget, Control Suite | 本工具包全称 |
| SONIC | Supersizing Motion Tracking… | 冻结运动跟踪基座（AdaptSonic 任务） |
| LoRA | Low-Rank Adaptation | 任务适配器；零初始化时应复现基座 |
| PPO | Proximal Policy Optimization | 默认 on-policy 训练算法 |
| UOLM | Uni-Object Loco-Manipulation | 全向物体移动操作任务族 |
| PerLoco | Perceptive Locomotion | 地形高度扫描条件感知 locomotion |
| SMPL | Skinned Multi-Person Linear Model | 人体运动重定向与 seed 状态来源 |

## 为什么重要

- **特权训练的可复现样板：** `docs/ethos.md` 把「全 sim 状态 oracle」与「机载 student」拆开；当前 release 覆盖 **oracle 阶段 + LoRA 适配**，比纯博客叙事更可核对。
- **SONIC 后训练入口：** 官方 [GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md) 侧重 SONIC 预训练与部署；ORCS 补 **任务级 adapter 后训练**（躲球、感知地形、物体 loco-manip）。
- **与 ViBe 分工：** ViBe 论文讲 **视觉后训练**；ORCS 已开源 **特权控制与重定向栈**，视觉模块与 oracle→student 蒸馏 **尚未随仓发布**。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 南加州大学（USC） |
| **代码** | [lok-i/orcs](https://github.com/lok-i/orcs) — **BSD-3-Clause** |
| **权重** | [lkrajan/orcs](https://huggingface.co/lkrajan/orcs) `v0.1.2`（含 SONIC 权重；**NVIDIA Open Model License**） |
| **仿真** | mjlab 1.4.0 + MuJoCo / MuJoCo Warp 3.8.1；Python **≥3.11** |
| **机器人** | Unitree G1 形态（任务资产与 SONIC 契约） |
| **开源边界** | **已开源** 代码 + 6 个 release checkpoint；ViBe 视觉与 student 蒸馏 **未发布** |

## 流程总览

```mermaid
flowchart TB
  subgraph base [冻结基座]
    S[冻结 SONIC 或 SuperMimic]
  end
  subgraph adapt [ORCS 后训练]
    L[零初始化 LoRA adapter]
    A[任务 augmentation<br/>物体/地形/球状态等]
    C[特权 critic<br/>全 sim 状态]
    P[PPO in mjlab]
  end
  subgraph tasks [任务族]
    D[Dodge 躲球]
    PL[PerLoco 感知地形]
    U[UOLM 物体 loco-manip]
  end
  subgraph data [数据管线]
    R[SMPL / GRAIL / OmniRetarget<br/>orcs-pseudo-retarget]
  end
  S --> L
  A --> P
  C --> P
  L --> P
  R --> tasks
  P --> tasks
  P --> BK[BicycleKick 仿真任务]
  tasks -.->|roadmap| ST[Student 蒸馏<br/>机载感知]
```

## 核心原理

### 1. Adapt, don't retrain

- 每个任务在构造时 按作者设计以零初始化 adapter 复现所选冻结基座（`play <task> --agent initial` 可验）。
- PPO 更新任务适配器而非基座；SONIC 和 SuperMimic 分别使用各自的观测/动作 profile，critic 仍训练。

### 2. 特权放在哪里

| 流 | 内容 | 部署时 |
|----|------|--------|
| Actor 输入 | proprio history + **任务 augmentation**（物体/地形/球） | augmentation 在真机需感知替代（roadmap） |
| Critic | **全仿真状态** | 不部署 |
| 参考 | future reference window（tokenizer） | 冻结 SONIC 契约 |

### 3. 任务一览

| 任务 ID | 场景 | 数据源 |
|---------|------|--------|
| `Orcs-Dodge-AdaptSonic` | 全身躲球 | 生成 nominal stand（**无外部运动集**） |
| `Orcs-PerLoco-*-AdaptSonic` | 地形高度扫描 locomotion | GRAIL / OmniRetarget |
| `Orcs-Uolm-AdaptSonic` | 物体 loco-manipulation | 重建人体-物体运动 |
| `Orcs-PerLoco-EgoHtr-AdaptSonic` | 地形动作 | EgoHTR → UMR 重定向 |
| `Orcs-BicycleKick-AdaptSuperMimic` | 仿真翻身踢球 | 需单独取得 BONES-SEED 参考片段 |
| `*-Smpl` 变体 | SMPL command space | `orcs-pseudo-retarget` seed |

缺数据时任务 **优雅跳过**：检查 `orcs.SKIP_REASON`。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor U as 开发者
    participant Setup as sync_deps.sh 与 sync_data.sh
    participant CLI as mjlab play 或 train
    participant Reg as orcs.registration
    participant Core as core/bases.py 与 core/rl.py
    participant HF as release.json 与 Hugging Face
    U->>Setup: 按任务准备依赖与参考运动
    U->>CLI: 选择任务与 agent 配置
    CLI->>Reg: 通过 mjlab.tasks 插件注册任务
    Reg->>Core: 按任务行选 profile 与适配器
    opt play 使用 release
        CLI->>HF: 核对版本和兼容性后取 checkpoint
    end
    CLI->>Core: rollout 或 PPO 训练
    Core-->>U: 仿真回放或保存 checkpoint
```

## 工程实践

- 固定 [代码提交](https://github.com/lok-i/orcs/tree/5e2fbab94fe59e96336470ea97ab769fbf2d080b) 与 [v0.1.2 权重修订](https://huggingface.co/lkrajan/orcs/tree/8d981569b20e09178d687faa8b2eed5d2a3fb96c)。当前 README 用 `sync_deps.sh` 与 `sync_data.sh`，不沿用历史安装命令。低依赖路径可选 `--no-smpl`，不保证全部任务可用。
- 选择不需要外部运动集的 `play Orcs-Dodge-AdaptSonic --agent release --viewer native` 作为上游仿真入口。有数据才能注册的任务，按 `orcs.registration.SKIP_REASON` 和任务文档排查。SuperMimic 有 robot-space 任务变体；`-Smpl` 变体仍用 SONIC。
- 同 rank 不等于同容量：作者文档的 r16 对照约为 SONIC 23 万、SuperMimic 12.4 万 LoRA 参数。在比较基座时还要固定场景、种子、奖励和探索噪声。
- 代码为 BSD-3-Clause；权重中含不同上游模型，SONIC、SuperMimic 和参考运动按各自许可证，不以代码许可证覆盖。仅静态核对源码入口/清单，未加载权重、训练或上机。

## 局限与风险

- **非端到端 ViBe：** 视觉后训练与 **oracle→student 蒸馏未发布**；勿把 ORCS 等同于论文全部能力。
- **特权依赖仿真：** 任务 augmentation 在真机需感知栈；当前 release 是 **sim oracle**。
- **依赖脆弱：** `mocke`/`rsl_rl` 可编辑 fork 与 mjlab 版本钉死；混装其他包易坏环境。
- **硬件验证：** README 要求仿真验证后再上真机；公开发布 ckpt 为 **特殊用途控制模型**。

## 关联页面

- [ViBe（论文实体）](./paper-vibe.md) — 研究出处与视觉后训练叙事
- [SONIC（规模化运动跟踪）](./nvidia-sonic.md) — 冻结基座
- [Privileged Training](../concepts/privileged-training.md) — 不对称 actor-critic
- [GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md) — 官方 SONIC 训练/部署
- [Whole-Body Control](../concepts/whole-body-control.md)
- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [Unitree G1](./unitree-g1.md)

- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行器接口。

## 参考来源

- [lok_i_orcs.md](../../sources/repos/lok_i_orcs.md)
- [GitHub lok-i/orcs](https://github.com/lok-i/orcs)
- [HF lkrajan/orcs](https://huggingface.co/lkrajan/orcs)

## 推荐继续阅读

- [ORCS ethos（设计哲学）](https://github.com/lok-i/orcs/blob/main/docs/ethos.md)
- [Perceptive locomotion 设置](https://github.com/lok-i/orcs/blob/5e2fbab94fe59e96336470ea97ab769fbf2d080b/docs/tasks/perloco.md)
- [ViBe arXiv:2609.09918](https://arxiv.org/abs/2609.09918)
