---
type: entity
tags: [curated-list, sim2real, reinforcement-learning, domain-randomization, foundation-models, survey, arizona-state]
status: complete
updated: 2026-12-26
related:
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../overview/hub-sim2real.md
  - ../concepts/sim2real.md
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../comparisons/sim2real-approaches.md
  - ./paper-survey-sim2real-rl-foundation-models.md
  - ./awesome-real2sim2real.md
  - ./paper-pace-sim2real-legged-robots.md
sources:
  - ../../sources/repos/awesome-sim2real.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/papers/lc_awesome_sim2real_survey_2502_13187.md
original:
  - ../../sources/repos/awesome_sim2real_readme_reading_lc.md
summary: "LongchaoDa 维护的 AwesomeSim2Real：按 MDP 四要素与领域分类的 RL Sim2Real 论文策展库，配套 arXiv:2502.13187v3 综述；清单里的论文已拆成站内可点开的一页，并有按分组浏览的技术地图。"
---

# AwesomeSim2Real（LongchaoDa）

**AwesomeSim2Real**（GitHub：[LongchaoDa/AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real)）是配套综述 [A Survey of Sim-to-Real Methods in RL（2502.13187v3）](./paper-survey-sim2real-rl-foundation-models.md) 的 **持续维护** 论文列表：按 **State / Action / Transition / Reward** 与 simulators/benchmarks 组织 RL Sim2Real 文献。

## 一句话定义

**RL Sim2Real 策展索引** — 用 MDP 四要素 taxonomy 导航经典到基础模型增强的迁移论文，并覆盖机器人、交通、推荐等多域 simulators。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机/真实环境 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型增强 Sim2Real |
| GAT | Grounded Action Transformation | 仿真转移 grounding |

## 为什么重要

- **与综述一体：** 列表结构与 [2502.13187 综述](./paper-survey-sim2real-rl-foundation-models.md) 章节对齐，读 taxonomy 可直接跳到代表论文。
- **跨域广：** 除机器人外含交通、推荐等，避免 Sim2Real 知识仅绑死在 manipulation/loco。
- **可贡献更新：** README 欢迎 issue 补充新文。
- **与 sun254667 Real2Sim2Real 互补：** 后者偏 Real2Sim2Real 闭环与 3DGS；本列表偏 **RL + MDP 要素** 分类。

## 站内怎么读

- **技术地图：** [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- **清单目录：** [lc_awesome_sim2real_catalog.md](../../sources/papers/lc_awesome_sim2real_catalog.md)
- 清单里的论文若站内已有深读页，会直接指向那一页。

## 核心结构（怎么读）

| 区块 | 内容侧重 |
|------|----------|
| Surveys & Simulators | 历史综述 + 各域 Environment / Sim2Real Benchmark |
| Observation | DR、DA、传感器融合、Foundation Models |
| Action | 动作尺度、延迟、不确定性 |
| Transition | DR、GAT、LLM 增强转移 |
| Reward | Shaping、LLM 奖励设计 |

## 核心机制

清单按 MDP 四要素把"仿真与现实的差距"归到四处，各挂若干技法子组（据上游 README 目录）：

- **Observation（观测 gap）：** Domain Randomization、Domain Adaptation（如 GAN 像素级适配、RL-CycleGAN）、Sensor Fusion、Foundation Models。
- **Action（动作 gap）：** 动作空间尺度（含 shielding 等安全约束）、动作延迟（随机延迟 RL、状态增广）、动作不确定性（action-robust RL）。
- **Transition（动力学 gap）：** DR、Domain Adaptation、Grounding（Grounded Action Transformation 系列）、LLM 增强（Prompt to Transfer）。
- **Reward：** Reward Shaping、LLM 奖励设计。
- 另有 Surveys 与 Environments/Benchmarks 两大块，按机器人、交通、推荐系统、其他分域。

## 源码运行时序图

**不适用**。清单收录系统辨识、随机化、状态估计和策略迁移等工作。README 的代码链接通向各项目，仓内无统一 Sim2Real 训练或部署入口。

> 核对依据（2026-12-07，静态阅读）：[`LongchaoDa/AwesomeSim2Real@8bad5c35`](https://github.com/LongchaoDa/AwesomeSim2Real/tree/8bad5c35a21b424ed67ede97c1f605e814d340b7) 的 [`README.md`](https://github.com/LongchaoDa/AwesomeSim2Real/blob/8bad5c35a21b424ed67ede97c1f605e814d340b7/README.md)。

## 工程实践

- **按症状选组（推断）：** 视觉输入不一致先看 Observation/DR 与 DA；真机有通信或执行延迟看 Action/Delay；动力学参数偏差看 Transition/DR 与 GAT。
- **选仿真器/基准：** 从 Environments and Benchmarks 分域表挑（如 MuJoCo、PyBullet、robosuite、CARLA、SUMO、RecSim）。
- **视觉操作基准示例：** 选用 [RLBench](./rlbench.md) 时先固定小样本协议。原论文预留 10 个未见任务做元测试，归档核对的仓库 `FS*_V1` 协议每组用 5 个测试任务。[RLBench 论文与源码归档](../../sources/papers/lc_awesome_sim2real_1909_12271_rlbench-the-robot-learning-benchmark-lea.md)
- **归类需自行判断：** README 归类较宽松（同一论文可多处出现，个别条目与 Sim2Real 关系较远），引用前核对原文。

## 机制与架构图

```mermaid
flowchart TD
  Survey["Surveys & Environments/Benchmarks（机器人 / 交通 / 推荐分域，配套 2502.13187 综述）"] --> MDP["按 MDP 四要素拆解 Sim2Real Gap"]
  MDP --> Obs["Observation（DR / DA / 传感器融合 / Foundation Models）"]
  MDP --> Act["Action（动作尺度与 shielding / 随机延迟 / 动作鲁棒 RL）"]
  MDP --> Trans["Transition（DR / DA / GAT Grounding / LLM 增强转移）"]
  MDP --> Rew["Reward（Reward Shaping / LLM 奖励设计）"]
```

## 局限与使用注意

- **多为清单摘要：** 大部分条目只给清单坐标与原文入口；要深读建议直接从原文或已有深读页入手（如 [PACE](./paper-pace-sim2real-legged-robots.md)）。
- **非工程 Runbook：** 部署清单见 [Sim2Real Checklist](../queries/sim2real-checklist.md)。
- **仅通读 README：** 本页的原文通读指上游 README 全文（见 [通读归档](../../sources/repos/awesome_sim2real_readme_reading_lc.md)），清单所链的约 139 篇论文未逐篇打开。
- **开源逐条核：** GitHub badge 仅覆盖部分条目；复现前打开论文项目页。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，了解基于奖励的策略训练。
- [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) — 清单论文逐条可点开
- [Sim2Real RL 综述（2502.13187）](./paper-survey-sim2real-rl-foundation-models.md)
- [Sim2Real Hub](../overview/hub-sim2real.md) / [Sim2Real 概念](../concepts/sim2real.md)
- [Sim2Real 四条路线](../comparisons/sim2real-four-routes-identifiability.md)
- [Awesome-Real2Sim2Real](./awesome-real2sim2real.md) — Real2Sim2Real 闭环姊妹清单
- [robosuite 论文（2009.12293）](robosuite.md) — 清单收录的 MuJoCo 模块化仿真框架与基准；工具实体见 [robosuite](./robosuite.md)

## 参考来源

- [sources/repos/awesome-sim2real.md](../../sources/repos/awesome-sim2real.md)
- [lc_awesome_sim2real_catalog.md](../../sources/papers/lc_awesome_sim2real_catalog.md)
- [lc_awesome_sim2real_survey_2502_13187.md](../../sources/papers/lc_awesome_sim2real_survey_2502_13187.md)

## 推荐继续阅读

- [GitHub 仓库 README](https://github.com/LongchaoDa/AwesomeSim2Real)
- [综述 arXiv:2502.13187v3](https://arxiv.org/abs/2502.13187v3)
