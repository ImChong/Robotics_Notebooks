---
type: entity
tags: [entity, simulator, manipulation, benchmark, sapien, generalization, ucsd]
status: complete
updated: 2026-12-10
original: ../../sources/papers/maniskill2_arxiv_2302_04659.md
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./sapien.md
  - ./paper-notebook-maniskill3-gpu-parallelized-robotics-simulation.md
  - ../methods/imitation-learning.md
  - ./paper-imitator-game.md
  - ../overview/sim-platforms-decade-technology-map.md
sources:
  - ../../sources/papers/maniskill2_arxiv_2302_04659.md
  - ../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md
summary: "2023 年基于 SAPIEN 的统一机械臂操作基准：跨类别/几何物体、多观测模态与一致评估协议，系统性考察操作技能泛化与模仿学习数据质量。"
---

# ManiSkill2

**ManiSkill2** 是 2023 年发布的 **通用可泛化操作技能（Generalizable Manipulation Skills）统一基准**，构建于 [SAPIEN](./sapien.md) 仿真器之上。

## 一句话定义

> ManiSkill2 把机械臂操作评测从「单一任务过拟合」推进到 **跨物体类别与几何的泛化考试**：大量多样化物体模型 + 统一观测/控制接口 + 高质量演示数据，成为 IL/RL 操作路线的标准对照台。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IL | Imitation Learning | 模仿学习 |
| RL | Reinforcement Learning | 强化学习 |
| RGB-D | RGB + Depth | 彩色与深度联合观测 |
| GPU | Graphics Processing Unit | 并行仿真算力 |

## 为什么重要

操作研究亟需 **可比的泛化指标**。ManiSkill2 的贡献：

1. **跨类别物体**：覆盖多几何、多语义类别，避免单一 mesh 过拟合。
2. **多观测模式**：点云、RGB-D 等，服务不同策略架构。
3. **演示 + 评测一体**：提供模仿学习数据，并在刚体/软体等子任务上维持 **一致 leaderboard**。
4. **后继演进**：社区已有 ManiSkill3 等 GPU 并行扩展（见 [paper-notebook-maniskill3](./paper-notebook-maniskill3-gpu-parallelized-robotics-simulation.md)），本节点锚定 **ManiSkill2 论文基准**。

## 核心原理与机制

- **SAPIEN 后端**：关节体交互与渲染。
- **任务套件**：抓取、放置、工具使用等多类操作 primitive。
- **数据接口**：标准化 trajectory 与评估脚本。

```mermaid
flowchart LR
    SAPIEN["SAPIEN 物理仿真与渲染后端"] --> Tasks["任务套件 (抓取 / 放置 / 工具使用 / 刚体与软体)"]
    Assets["跨类别与多几何物体模型"] --> Tasks
    Tasks --> Obs["多模态观测 (RGB-D / 点云)"]
    Tasks --> Demo["高质量演示数据 (Trajectory)"]
    Obs & Demo --> Eval["标准化评估脚本与统一 Leaderboard (IL / RL 泛化评测)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant S as SAPIEN 物理引擎与渲染器
    participant M as ManiSkill Gym Wrapper (v0.5.3)
    participant A as IL / RL 策略脚本
    S->>M: 初始化跨类别刚体/软体物体资产并渲染 RGB-D 或点云观测
    A->>M: 下发机械臂与夹爪控制动作并读取奖励、成功判定及回放示范轨迹
```
上述时序依据 `haosulab/ManiSkill2`（已迁移归档至 `haosulab/ManiSkill` `v0.5.3` 分支）与 ManiSkill2（arXiv:2302.04659）环境交互契约。

## 工程实践

- 依赖 [SAPIEN](./sapien.md) 物理仿真与渲染后端；跨类别刚体/软体任务可直接使用标准化轨迹数据集和评测协议运行 IL/RL 基准测试。

## 局限与风险：常见误区或局限

- **误区：ManiSkill2 = SAPIEN** — SAPIEN 是 **引擎**；ManiSkill2 是 **基准与任务层**。
- **局限：人形全身 loco-manip** — 见 [BEHAVIOR-1K](./behavior-1k.md)、[Isaac Lab](./isaac-lab.md) 等更厚栈。

## 关联页面

- [Manipulation](../tasks/manipulation.md) — 操作泛化需在统一物体、观测和成功协议下比较，示范质量与仿真环境变化应分开评估。

- [SAPIEN](./sapien.md)
- [十年仿真平台技术地图](../overview/sim-platforms-decade-technology-map.md)
- [模仿学习](../methods/imitation-learning.md)
- [Imitator Game](./paper-imitator-game.md) — 下游 ManiSkill3 仿真 + IG-10K 人视频模仿基准（MIT）
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页可归入其 ③ 策略任务成功率评测层：统一机械臂操作泛化基准

## 参考来源

- [maniskill2_arxiv_2302_04659](../../sources/papers/maniskill2_arxiv_2302_04659.md)
- [sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md](../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md)
- Gu et al., *ManiSkill2: A Unified Benchmark for Generalizable Manipulation Skills* — [arXiv](https://arxiv.org/abs/2302.04659)

## 推荐继续阅读

- [ManiSkill 官方站](https://maniskill.ai/)
- [SAPIEN](./sapien.md) — 底层仿真引擎
