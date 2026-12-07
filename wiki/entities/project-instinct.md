---

type: entity
tags: [humanoid, rl, sim2real, perception, whole-body-control, research-program, shanghai-pil, tsinghua]
status: complete
date: 2026-05-12
updated: 2026-12-07
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ./paper-amp-survey-19-embrace-collisions.md
  - ./robot-motion-keyframe-editors.md
  - ./humanoid-robot.md
  - ../concepts/sim2real.md
  - ../concepts/whole-body-control.md
  - ../concepts/terrain-adaptation.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/repos/instinct-onboard.md
  - ../../sources/repos/instinct-rl.md
  - ../../sources/repos/instinctlab.md
  - ../../sources/sites/project_instinct.md
summary: "Project Instinct 是清华 IIIS 与上海期智等团队公开的人形「本能级全身控制」研究站群，站点把算法—仿真—数据—部署串成一条叙事，并分项目展示接触丰富 Shadowing、深度感知跑酷与野外徒步等方向。"
original:
  - ../../sources/repos/instinctlab.md
---

# Project Instinct

本页汇总 Project Instinct 公开站点与子课题主张；定量结论与实现细节以各论文 PDF 与代码仓库为准。

## 一句话定义

**Project Instinct**（[project-instinct.github.io](https://project-instinct.github.io/)）是面向 **人形全身动态控制** 的公开研究门户，把 **算法、仿真环境、数据与实机部署** 放在同一叙事下，并拆分多条子课题展示 **全身多接触 Shadowing**、**深度感知跑酷** 与 **可扩展野外徒步** 等能力。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |

## 为什么重要

- **问题覆盖面全**：同时触及 **接触丰富全身**（非仅限手脚）、**Sim2Real 人形 RL**、**外感受闭环里的全身跟踪** 与 **端到端深度策略**，是理解当前「高动态人形 + 感知 + 单策略多技能」论文群的方便入口。
- **工程闭环叙事清楚**：站点反复出现 **GPU 刚体仿真**、**机载深度**、**蒸馏 / 下游用例** 等关键词，便于和本库 [Sim2Real](../concepts/sim2real.md)、[Terrain Adaptation](../concepts/terrain-adaptation.md)、[Reinforcement Learning](../methods/reinforcement-learning.md) 对照阅读。
- **可追溯性强**：各子页给出 **会议或 arXiv 标识**，适合作为 curator 进一步精读论文时的 **一级索引**（正文仍以 PDF 为准）。
- **配套工具链**：同组织维护的浏览器侧 **NPZ 运动曲线编辑器**（Flask 后端解析/写回）已单独归档，见 [机器人关键帧与运动编辑工具](./robot-motion-keyframe-editors.md)。


## 开源工程栈（HMI 主表分列入口）

主表将下列三仓与本站群分列；**本库统一收敛到本页**，不另建重复实体：

| 仓库 | 角色 | 链接 |
|------|------|------|
| **InstinctLab** | Isaac Lab 环境/任务注册、实验目录、ONNX 导出 | <https://github.com/project-instinct/instinctlab> |
| **instinct_rl** | PPO / AMP / WASABI / MoE / VAE / DAgger 等训练组件 | <https://github.com/project-instinct/instinct_rl> |
| **instinct_onboard** | Ubuntu 22.04 + ROS 2 Humble，G1 板载 ONNX 推理与下发 | <https://github.com/project-instinct/instinct_onboard> |
| **Robot Motion Editor** | 重定向后、训练前的 NPZ/URDF 检查 | 见 [关键帧与运动编辑工具](./robot-motion-keyframe-editors.md) |

覆盖核对见 [HMI 开源项目主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)。

## 核心结构（据站点归纳）

| 子课题 | 公开主张（压缩） | 公开标识 |
|--------|------------------|----------|
| **Embrace Collisions** | 离散高层指令 + 实时低层全身控制；GPU 仿真里承受 **随机全身接触** 与 **大基座转动**，走向可部署接触无关动作 | CoRL 2025；arXiv:2502.01465 |
| **Deep Whole-Body Parkour** | 把 **外感受** 并入 **全身动作跟踪**，在起伏地形上做 **腾跃、翻滚** 等多接触动态技能；单策略跨动作与地形特征 | arXiv:2601.07701；官方子页链接 shadowing task 代码、运动参考与检查点 |
| **Hiking in the Wild** | **单阶段 RL**：原始深度 + 本体 → 关节动作；引入 **边沿检测 + 足端体积点** 与 **平坦块采样** 以兼顾安全与训练稳定性；强调 **无外部状态估计** 的野外徒步 | CoRL 2026；arXiv:2601.07718；官网链接训练/部署代码及数据模型 |

**代码状态（官网复核：2026-10-15）**：Deep Whole-body Parkour 子页已链接 [InstinctLab shadowing task](https://github.com/project-instinct/InstinctLab/blob/main/source/instinctlab/instinctlab/tasks/shadowing/README.md) 与 G1 29-DoF 运动参考/模型下载；Hiking 子页已标注 CoRL 2026，并链接 [InstinctLab parkour task](https://github.com/project-instinct/InstinctLab/blob/main/source/instinctlab/instinctlab/tasks/parkour/README.md) 及数据/模型下载。Embrace Collisions 子页目前仍将代码标为 **Coming Soon**。具体依赖、运行命令与许可应以各官方仓库为准。

## 流程总览

### 研究站群在工程上的分层（站点一级叙事）

```mermaid
flowchart TB
  subgraph Problem["问题域"]
    P1[全身动态平衡与多接触]
    P2[外感受闭环下的可通行性]
    P3[Sim 训练到实机部署]
  end
  subgraph Stack["站点宣称的一体化栈"]
    A[算法与策略表示]
    E[仿真环境与可并行刚体动力学]
    D[数据与课程/指令设计]
    X[机载感知与部署管线]
  end
  Problem --> Stack
  A --> E
  E --> D
  D --> X
  X -->|反馈真机表现| A
```

### 「Hiking in the Wild」式端到端感知徒步（页面摘要级）

```mermaid
flowchart LR
  subgraph Inputs["观测"]
    Depth[机载原始深度]
    Proprio[本体状态]
  end
  subgraph Safety["训练期机制（页面用语）"]
    TED[Terrain Edge Detection]
    FVP[Foot Volume Points]
    FPS[Flat Patch Sampling]
  end
  subgraph Learner["学习器"]
    RL[单阶段强化学习策略]
  end
  subgraph Robot["输出"]
    Tau[关节动作 / 力矩级指令链路由实现决定]
  end
  Depth --> RL
  Proprio --> RL
  TED --> RL
  FVP --> RL
  FPS --> RL
  RL --> Tau
```

### 「Embrace Collisions」式全身 Shadowing（页面摘要级）

```mermaid
flowchart TD
  Cmd[离散高层运动指令]
  Sim[GPU 加速刚体仿真中的接触-rich rollout]
  Pol[全身控制策略网络]
  Real[实机实时执行]
  Cmd --> Pol
  Sim -->|离线并行采样与奖励塑形| Pol
  Pol --> Real
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as train.py
  participant B as 任务配置
  participant C as Isaac Lab 环境
  participant D as Instinct-RL runner
  A->>B: 解析环境与 agent 配置
  A->>C: 创建任务并适配向量环境
  A->>D: 加载 runner 与历史检查点配置
  A->>D: 调用 learn
  D->>C: 执行 rollout 交互
```

以 InstinctLab 的训练入口为例，覆盖仿真学习链。

> 核对依据（2026-12-07）：[`project-instinct/InstinctLab@de6b92f0`](https://github.com/project-instinct/InstinctLab/tree/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057) 的 [`README.md`](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/README.md)、[`scripts/instinct_rl/train.py`](https://github.com/project-instinct/InstinctLab/blob/de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057/scripts/instinct_rl/train.py)。

## 常见误区或局限

- **项目页 ≠ 论文全文**：动画与标题突出 **能力展示**；奖励设计、观测归一化、域随机化细节必须以 **arXiv / proceedings PDF** 为准。
- **「开源代码」需单独核验**：Hiking 子页宣称开放训推代码，**许可证、硬件改动量与复现门槛** 以 GitHub 仓库 README 为准，本页不替官方承诺可复现性。
- **In Submission 状态会变化**：Deep Whole-Body Parkour 在抓取时标注为投稿中，后续录用信息需人工更新。

## 工程实践

先对齐 InstinctLab 与 Instinct-RL 所用的版本和配置，再从任务的仿真入口检查观测、动作和最终部署适配。

## 关联页面

- [Embrace Collisions（论文实体）](./paper-amp-survey-19-embrace-collisions.md) — 本项目对应论文（arXiv:2502.01465）在 AMP 专题中的深读页
- [机器人关键帧与运动编辑工具](./robot-motion-keyframe-editors.md) — 同源 `robot-motion-editor`（NPZ）与同类浏览器/MuJoCo 工具对照
- [人形机器人](./humanoid-robot.md)
- [Sim2Real](../concepts/sim2real.md)
- [Whole-Body Control](../concepts/whole-body-control.md)
- [Terrain Adaptation](../concepts/terrain-adaptation.md)
- [Reinforcement Learning](../methods/reinforcement-learning.md)
- [Locomotion](../tasks/locomotion.md)

## 参考来源

- [Project Instinct 原始资料（站群摘录）](../../sources/sites/project_instinct.md)

## 推荐继续阅读

- [机器人论文阅读笔记：Hiking in the Wild](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Hiking_in_the_Wild__A_Scalable_Perceptive_Parkour_Framework_for_Humanoids/Hiking_in_the_Wild__A_Scalable_Perceptive_Parkour_Framework_for_Humanoids.html)
- [机器人论文阅读笔记：Deep Whole-body Parkour](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Deep_Whole-body_Parkour/Deep_Whole-body_Parkour.html)
- [Project Instinct 主页](https://project-instinct.github.io/) — 总览与视频入口
- [Embrace Collisions（arXiv:2502.01465）](https://arxiv.org/abs/2502.01465) — 接触丰富全身 Shadowing 全文入口
- [Deep Whole-Body Parkour（arXiv:2601.07701）](https://arxiv.org/abs/2601.07701) — 感知 + 全身跟踪跑酷全文入口
- [Hiking in the Wild（arXiv:2601.07718）](https://arxiv.org/abs/2601.07718) — 可扩展深度徒步 RL 全文入口
