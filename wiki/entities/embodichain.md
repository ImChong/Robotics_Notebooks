---
type: entity
tags:
  - entity
  - framework
  - simulation
  - manipulation
  - gpu-simulation
  - imitation-learning
  - reinforcement-learning
  - lerobot
  - sim2real
  - dexforce
  - open-source
status: complete
updated: 2027-01-02
related:
  - ./paper-embodichain-technical-report.md
  - ./lerobot.md
  - ./isaac-lab-arena.md
  - ./isaac-lab.md
  - ./robocasa.md
  - ./paper-robosynchallenge.md
  - ./newton-physics.md
  - ./unilab.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
  - ../concepts/sim2real.md
  - ../queries/simulator-selection-guide.md
  - ../methods/robot-simulation-scene-generation.md
original:
  - ../../sources/repos/embodichain.md
  - ../../sources/videos/embodichain-gs-world-ball-demos.md
sources:
  - ../../sources/repos/embodichain.md
  - ../../sources/sites/embodichain.md
  - ../../sources/videos/embodichain-gs-world-ball-demos.md
summary: "EmbodiChain 是 DexForce 的 Alpha 开源端到端 GPU 具身智能平台：DexSim 引擎 + Gym 任务 + 数据管线 + IL/RL 训练 + LeRobot 互操作，RoboSynChallenge 等下游栈的仿真与训练底座。"
---

# EmbodiChain

**EmbodiChain** 是 **灵巧智能（DexForce）** 发布的 **端到端、GPU 加速、模块化** 具身智能平台（[GS-World 官方演示](https://dexforce.github.io/embodichain-site/en/demos/)，[GitHub](https://github.com/DexForce/EmbodiChain)，[文档](https://dexforce.github.io/EmbodiChain/main/index.html)，[产品页](https://dexforce.com/embodichain/index.html#/EmbodiChain)）。它在自研 **DexSim** 物理渲染引擎之上，统一仿真环境、示范数据采集、IL/RL 训练与策略评测，并与 **LeRobot** 数据集格式对接。

## 一句话定义

用 **DexSim GPU 仿真 + 官方/可扩展 Gym 任务 + 统一 CLI**，把「建场景 → 采数据 → 训策略 → 评策略」串成一条可复现流水线——当前为 **Alpha**，适合需要 DexForce 栈或 RoboSynChallenge 复现的研究者，而非追求成熟社区 benchmark 榜的单点选型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IL | Imitation Learning | 模仿学习；框架提供示范采集与 LeRobot 数据集预览 |
| RL | Reinforcement Learning | 强化学习；`embodichain train-rl` / `eval-policy` |
| GPU | Graphics Processing Unit | DexSim 批量仿真与光线追踪传感器依赖 NVIDIA GPU |
| Sim2Real | Simulation to Real | 文档与产品页强调的真机部署环节 |
| ONNX | Open Neural Network Exchange | 可选 `[policy-deploy]` extra 用 ONNX Runtime 跑策略 |
| Gym | Gymnasium | 标准环境接口；任务经 `@register_env` 注册 |

## 先说结论

- **选型：** 若你要跑 **[RoboSynChallenge](./paper-robosynchallenge.md)**、复现 DexForce 论文栈，或需要 **DexSim + LeRobot** 一体化 GPU 数据/训练闭环，EmbodiChain 是官方底座；若只要公开 kitchen/manipulation **leaderboard**，优先 [RoboCasa](./robocasa.md) / [Isaac Lab-Arena](./isaac-lab-arena.md)。
- **成熟度：** 固定旧版 v0.2.4、**Alpha**；2027-01-02 代码 VERSION 0.4.0；API 与 roadmap 仍快速迭代，**勿当生产栈**。
- **安装门槛：** 除 GitHub 源码外，须配置 **DexForce PyPI index** 安装 `dexsim_engine`；首推 Docker 镜像 `dexforce/embodichain:ubuntu22.04-cuda12.8`。
- **许可：** 框架 Apache-2.0；必需 DexSim runtime 专有（两种后端都依赖它），不是全栈开源。见下方最新核查。

## 为什么重要

- **闭环：** 单仓库覆盖 SimReady/Scene Engine 资产生成、Gym 任务、LeRobot 录制、RL 训练与策略评测，减少「仿真器 × 数据格式 × 训练框架」拼装成本。
- **GPU 吞吐：** 刚体/可变形物体、光线追踪传感器、批量 rollout，面向大规模数据生成与并行评测。
- **生态锚点：** [RoboSynChallenge](./paper-robosynchallenge.md) 的安装、21 套 HF 数据集与 PI0/Motus/ACT/DP 基线均建立在 EmbodiChain 之上。
- **可扩展任务：** `embodichain_tasks` 随主包安装；第三方可通过 `embodichain.tasks` entry point 或 [task template 仓](https://github.com/DexForce/embodichain_task_template) 扩展。

## 核心原理

### 分层模块

| 层 | 组件 | 职责 |
|----|------|------|
| 引擎 | **DexSim**（`dexsim_engine`） | GPU 物理、渲染、传感器；可选 Newton 后端（部分任务 YAML） |
| 实验室 | `embodichain.lab` | `run-task`、资产/场景预览、Viser 浏览器远程可视化 |
| 数据 | `data_pipeline` + `data` CLI | 资产下载、LeRobot  episode 校验 |
| 生成式仿真 | `gen_sim`（可选 `[gensim]`） | SimReady 管线、Scene Engine（图像→场景） |
| 学习 | `embodichain.learning` | `train-rl`、`eval-policy`；依赖 `lerobot>=0.4.4,<0.5` |
| 任务 | `embodichain_tasks` | manipulation / classic-control 等官方任务配置 |

### 流程总览

```mermaid
flowchart TB
  subgraph assets["资产与场景"]
    SR[SimReady / Scene Engine]
    DA[data CLI 下载]
  end
  subgraph sim["DexSim 仿真"]
    RE[run-task Gym 任务]
    VIS[Viser / Viewer 预览]
  end
  subgraph data["数据"]
    REC[专家示范 / rollout 录制]
    LR[LeRobot 数据集]
  end
  subgraph learn["学习"]
    TR[train-rl IL/RL]
    EV[eval-policy]
  end
  subgraph deploy["部署（可选）"]
    ONNX[policy-deploy ONNX]
    REAL[真机 IO]
  end
  SR --> RE
  DA --> RE
  RE --> VIS
  RE --> REC --> LR --> TR --> EV
  EV --> ONNX --> REAL
```

### 源码运行时序图

对应固定 c7a128a9 的 CLI 和任务预览路径；此图不串接训练、评测与真机执行。

```mermaid
sequenceDiagram
    participant U as 使用者
    participant C as embodichain.cli.main
    participant R as lab.scripts.run_task
    participant E as Gymnasium 仿真环境
    U->>C: run-task 配置 + preview
    C->>R: 解析子命令并延迟加载 cli
    R->>E: 创建任务环境
    R->>E: 预览传感器输出
    E-->>U: 已初始化的场景与传感器图像
```

最短核对路径是从固定 First Run 文档选择场景示例，或用 run-task 加载官方任务进行预览；采集、训练和评估是后续独立步骤。

## GS-World：可微神经物理的球类动作优化（2026-12-29）

[官方四项 Demo](https://dexforce.github.io/embodichain-site/en/demos/) 展示的并不是从零训练一个通用球类策略，而是**固定神经动力学模型（NDM）权重，对少量任务动作参数做梯度优化**；随后用仿真回放展示优化后的动作。

| 项目 / 本体 | 优化量 | 视频中可核实的结果（作者演示） |
|---|---|---|
| [投篮 / G1](https://dexforce.github.io/embodichain-site/media/home-v2/videos/gs-world/basketball-shot.full.webm) | 双手推球速度 | 初始篮筐高度误差 1.78 m；最终推球速度 5.88 m/s、模型预测出手速度 7.07 m/s，预测高度误差 <0.01 cm；仿真回放空心入网 |
| [颠球 / PiPER-X](https://dexforce.github.io/embodichain-site/media/home-v2/videos/gs-world/table-tennis-bounce.full.webm) | 拍面倾角与抬拍速度 | 目标弹跳高度 25 cm；首拍落点误差 114.9 → 0.016 mm；末帧记数 10/10 拍；未公布十拍逐项误差，不能把首拍精度当作每拍精度 |
| [弧线任意球 / H1](https://dexforce.github.io/embodichain-site/media/home-v2/videos/gs-world/football-free-kick.full.webm) | 助跑航向 −53.57° → −42.76°（+10.81°） | 球门线预测横向误差 372.5 → 0.19 cm，侧旋使球绕过人墙后入网；这是预测误差与仿真演示 |
| [台球借库 / PiPER-X](https://dexforce.github.io/embodichain-site/media/home-v2/videos/gs-world/billiards-bank-shot.full.webm) | 固定杆速 1.02 m/s，出杆角 26.50° → 25.64°（−0.86°） | 切球位置横向误差 14.98 → <0.001 mm，回放中母球经库边反弹击红球入袋 |

### 可微优化为何适合接触任务

[EmbodiChain 技术报告 v2](https://arxiv.org/abs/2612.18550v2) §3.1.4 描述 GS-World 可组合的运动、物理及渲染模块，§3.4.2–3.4.3 描述可微 rollout 与冻结动力学模型下的梯度更新。四段视频共同展示如下动作参数优化路径（**机制示意，不是已公开源码调用链**）。

```mermaid
flowchart LR
  A["待优化动作参数"] --> B["接触与控制"]
  B --> C["冻结 NDM 预测接触状态"]
  C --> D["球体轨迹 rollout"]
  D --> E["目标位置或高度误差"]
  E -->|"反向传播更新动作参数"| A
  A -->|"优化完成"| F["仿真回放验证"]
```

工程视角：令动作参数为 θ，冻结模型为 fφ，未来状态经 rollout 得到目标误差 L(θ)；计算 ∂L/∂θ 以修正速度、倾角或航向，不必对所有动作进行盲目采样。模型在接触切换、摩擦、旋转、反弹时的误差可能让梯度具有偏差；低预测误差不等于物理执行误差低。报告 §4.5.2 的独立案例（Franka 台球、双 Franka 抛布）区分预测与独立仿真回放，**与这里四段新 Demo 的机器人、设置和数值不同**，不可混用。

**开放与复现边界：** [神经动力学模型官方文档](https://dexforce.github.io/EmbodiChain/main/resources/models/neural_dynamics/index.html) 已公开若干模型家族及训练接口；技术报告 §3.1.4 将该 GS-World 组合中的 NDM 标为未发表。固定公开仓库 [7a142b0d](https://github.com/DexForce/EmbodiChain/tree/7a142b0dcd2aa0c4a5e81497048a3f52e291352f) 核查未定位到四球专用 NDM 权重、对应训练数据、任务配置和完整优化脚本，不能直接复现这些数值。四段视频均为仿真展示，不代表真实 G1/H1/PiPER-X 已做到相同精度；无跨种子统计、扰动测试或真机验证。本次核查未运行模型。

## 2027-01-02 物理能力与许可更新

已建立独立 [59页技术报告详解](./paper-embodichain-technical-report.md)，保留上方四球 Demo，区分报告案例与视频。公开 [固定源码 11b7f09a](https://github.com/DexForce/EmbodiChain/tree/11b7f09a2d4874332b0b9ed2f95235949ea8c9f6) 的 VERSION 0.4.0；pyproject 钉 DexSim 0.7.1rc1。官方新 [Licensing](https://dexforce.github.io/EmbodiChain/main/licensing.html) 说明 0.7.1 runtime 为专有，内部研发/商业内部生产、独立输出许可与再分发/对外提供仿真服务是不同情形，后两者原则上需事先书面授权，实际以对应 wheel 条款为准。

- [Physics](https://dexforce.github.io/EmbodiChain/main/overview/sim/sim_manager/physics/index.html) 与 [Newton Runtime Qualification](https://dexforce.github.io/EmbodiChain/main/overview/sim/sim_manager/physics/newton/runtime_qualification.html)：数值 Composed/CHA，多物理与可微刚体的支持矩阵不同；不能将所有物理场无条件混合或都可微。
- [官方 Sensor Backend Support](https://dexforce.github.io/EmbodiChain/main/overview/sim/sensors/backend_support.html)：接触几何不是接触力，必须检查原生量、有效标志、冲量对应时长。当前 native JointWrench 有非可微 CUDA MuJoCo Warp 等条件。
- 报告 256相机640×480 2842 vs1275帧/s 属静态批渲染；G1 rough完整PPO在PRO5000仅1.065×，A100约0.927×，故不能将图像吞吐当训练提速。详情见报告节点。

## 工程实践

**固定版本核对。** [c7a128a9](https://github.com/DexForce/EmbodiChain/tree/c7a128a92ae537359501c94ae0d6e873864b0ac0)：当前 embodichain CLI 调度到 lab.scripts.run_task 等入口；--preview 是已初始化场景预览，不代表完成操作评测。WebRTC 还依赖相应的 DexSim 构建与 NVENC。

| 项 | 说明 |
|----|------|
| **安装** | Linux + NVIDIA GPU + CUDA 12.x；DexForce index + 可选 Docker |
| **Python** | 3.10–3.12；`gensim` 需独立 3.11 环境（Blender `bpy`） |
| **CLI** | `run-task`、`list-task`、`train-rl`、`eval-policy`、`data`、`simready` 等 |
| **LeRobot** | 核心依赖；与 [LeRobot](./lerobot.md) 数据集/训练栈互操作 |
| **可选组件** | `[policy-deploy]` ONNX GPU；cuRobo V2 运动规划单独安装 |
| **源码运行时序图** | 见上节；适用于官方仓库可运行 CLI 入口 |

## 局限与风险

- **Alpha 阶段：** API、任务集与文档快速变化；生产部署风险高。
- **安装摩擦：** `dexsim_engine` 依赖 DexForce 私有 index，离线/防火墙环境可能失败。
- **平台：** 文档明确 **Linux x86_64 + NVIDIA**；无 macOS/纯 CPU 官方支持路径。
- **benchmark 生态：** 尚无 RoboCasa 级公开 leaderboard；跨栈 SR 数字不可直接与 MuJoCo/Isaac 榜混比。
- **Newton 后端：** 与 Default 均经 DexSim；Newton 的默认 solver 为 DexUni。复现须钉 backend、solver、device、scene、renderer 与版本。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，了解基于奖励的策略训练。

## 关联页面

- **[RoboSynChallenge](./paper-robosynchallenge.md)：** 下游挑战赛；合成 state-action 训练 + 真机评测，依赖本栈安装与 HF 数据。
- **[LeRobot](./lerobot.md)：** 数据格式与训练互操作；EmbodiChain 不是 EnvHub 替代品，而是 DexSim 侧完整栈。
- **[Isaac Lab-Arena](./isaac-lab-arena.md) / [RoboCasa](./robocasa.md)：** 同为 GPU/大规模 manipulation 评测方向；Arena 绑 Isaac Sim 专有组件，RoboCasa 绑 MuJoCo 厨房榜——分工不同。
- **[仿真器选型指南](../queries/simulator-selection-guide.md)：** locomotion 三选一（MuJoCo/Isaac/Genesis）之外，EmbodiChain 代表 **DexForce 一体化 embodied 流水线** 选项。

## 推荐继续阅读

- [EmbodiChain 安装指南](https://dexforce.github.io/EmbodiChain/main/quick_start/install.html)
- [官方任务 README](https://github.com/DexForce/EmbodiChain/blob/main/embodichain_tasks/README.md)
- [RoboSynChallenge 论文](https://arxiv.org/abs/2608.12416) — EmbodiChain 栈上的合成数据挑战赛

## 参考来源

- [EmbodiChain 仓库归档](../../sources/repos/embodichain.md)
- [EmbodiChain 官方文档与产品页](../../sources/sites/embodichain.md)
- [GS-World 四项球类官方视频归档](../../sources/videos/embodichain-gs-world-ball-demos.md)
