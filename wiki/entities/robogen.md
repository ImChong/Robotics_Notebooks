---
arxiv: "2311.01455"

type: entity
tags: [entity, simulator, data-generation, llm, embodied-ai, procedural, stanford]
status: complete
updated: 2026-12-11
related:
  - ./sapien.md
  - ./genesis-sim.md
  - ../methods/imitation-learning.md
  - ../overview/sim-platforms-decade-technology-map.md
sources:
  - ../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md
original: ../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md
summary: "LLM 驱动的机器人任务与场景自动生成框架：程序化扩展仿真任务与训练数据，面向 VLA 等数据饥渴范式，减轻人工环境搭建成本。"
---

# RoboGen

**RoboGen** 是面向 **机器人学习数据扩展** 的 **自动生成框架**，利用大语言模型与仿真器联动 **程序化生成任务、场景与演示轨迹**。

## 一句话定义

> RoboGen 把「写环境、写任务」从纯人工劳动变成 **可规模化的生成流水线**：用 LLM 提出任务与物体配置，在仿真中自动实例化并采集数据，缓解 VLA/IL 对多样交互数据的饥渴。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LLM | Large Language Model | 大语言模型，用于任务/场景提案 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |
| IL | Imitation Learning | 模仿学习 |
| Sim | Simulation | 仿真环境 |

## 为什么重要

具身数据标注成本极高。RoboGen 代表 **生成式仿真数据** 支路：

1. **任务自动提案**：LLM 生成可操作任务描述与成功条件。
2. **场景实例化**：对接物理仿真后端布置物体与初始状态。
3. **与 VLA 数据飞轮对齐**：在 [ManiSkill2](./maniskill2.md)、[SAPIEN](./sapien.md) 等栈之上扩展 **组合多样性**，而非单一手工环境。

[十年仿真盘点](../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md) 将其与 CARLA、Genesis 等并列为 **近年各方向重要贡献**。

## 核心原理与结构/机制

- **LLM 规划层**：任务语言 → 结构化场景/技能规格。
- **仿真执行层**：调用仿真器运行并记录轨迹。
- **质量过滤**：失败重试与可行性检查（以论文实现为准）。

## 机制与架构图

```mermaid
flowchart LR
    L["LLM 规划层 (任务语言与场景/技能规格提案)"] --> S["仿真执行层 (SAPIEN 等后端实例化与轨迹运行)"]
    S --> F["质量过滤 (可行性检查与失败重试)"]
    F -->|"未通过"| L
    F -->|"通过"| D["多样化合成演示轨迹 (供 VLA / IL 训练)"]
```

## 工程实践

- **后端对接要点：** 实际复现时需依据任务类型选择对应仿真后端（如刚体/关节操作常用 [SAPIEN](./sapien.md) 或 [Genesis](./genesis-sim.md)），并确认关节驱动参数、相机位姿与物理步长配置。
- **自动筛选不可跳过：** 建议先跑小批量生成脚本验证成功率阈值与动作轨迹连续性，再放大规模采集演示数据用于下游训练。

### 源码运行时序图

对应官方仓库 [`Genesis-Embodied-AI/RoboGen@486612c`](https://github.com/Genesis-Embodied-AI/RoboGen/tree/486612c)（主生成调度 `run.py`、PyBullet 智能体基类 `manipulation/agent.py` 及并行训练 `RL/ray_learn.py`）。以下按核对源码展示任务自动生成到 RL 策略求解路径：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "run.py (--train --category)"
    participant LLM as "gpt_4/prompts (任务/场景/奖励函数生成)"
    participant Sim as "manipulation/agent.py (PyBullet 环境)"
    participant RL as "RL/ray_learn.py (Ray RLlib PPO/SAC)"

    CLI->>LLM: 依次调用 generate_task、yaml 场景布局、尺度/关节与奖励脚本生成
    LLM-->>CLI: 写入 generated_tasks_release 配置与奖励定义
    CLI->>Sim: 在 PyBullet 加载生成对象与 Franka/机械臂 Agent
    CLI->>RL: 启动 RLlib 并行训练或轨迹优化求解技能动作
    RL-->>CLI: 导出训练策略与 rollout GIF 验证结果
```

## 局限与风险：常见误区或局限

- **误区：RoboGen = 新物理引擎** — 它是 **数据生成框架**，依赖既有仿真后端。
- **局限：物理可行性** — 生成任务须经仿真验证；高保真日常活动评测见 [BEHAVIOR-1K](./behavior-1k.md)。

## 关联页面

- [视觉–语言–动作模型](../methods/vla.md) — 延伸阅读，理解视觉与语言条件化策略。
- [SAPIEN](./sapien.md)
- [Genesis](./genesis-sim.md)
- [模仿学习](../methods/imitation-learning.md)
- [十年仿真平台技术地图](../overview/sim-platforms-decade-technology-map.md)

## 参考来源

- [sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md](../../sources/blogs/wechat_shenlan_sim_platforms_top8_decade.md)
- Wang et al., *RoboGen: Towards Unleashing Infinite Data for Automated Robot Learning via Generative Simulation* — [arXiv](https://arxiv.org/abs/2311.01445)

## 推荐继续阅读

- [RoboGen 项目页](https://robogen-ai.github.io/)
- [机器人训练栈分层地图](../overview/robot-training-stack-layers-technology-map.md)

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2311.01455](https://arxiv.org/abs/2311.01455)。
- **项目或官方发布入口：** [官方代码或发布入口](https://github.com/Genesis-Embodied-AI/RoboGen)。
- **清单记录：** `survey_ax_2311_01455`；本次仅补充身份与链接，未重新通读或核验已有结论。
