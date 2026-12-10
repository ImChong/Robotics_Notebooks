---
type: entity
tags:
- physical-ai
- awesome-physical-ai
- eval
- paper
- awesome-world-action-models-rcl
- rcl-wam-catalog
status: complete
updated: 2026-10-06
code: https://github.com/thinklab-sjtu/bench2drive
summary: Closed-loop evaluation protocol for end-to-end driving policies.
related:
- ../entities/awesome-physical-ai-natnew.md
- ../overview/awesome-physical-ai-technology-map.md
- ../methods/vla.md
- ../concepts/sim2real.md
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/generative-world-models.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
sources:
- ../../sources/repos/pai_awesome_eval_104_bench2drive.md
- ../../sources/repos/awesome-physical-ai-union-catalog.md
- ../../sources/repos/awesome-physical-ai-natnew.md
- ../../sources/repos/awesome-physical-ai-aichr.md
- ../../sources/papers/rcl_awesome_wam_2406_03877_bench2drive-towards-multi-ability-benchm.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
project_id: 104-bench2drive
arxiv: '2406.03877'
venue: NeurIPS 2024 Datasets and Benchmarks Track
original: ../../sources/repos/pai_awesome_eval_104_bench2drive.md
---

# Bench2Drive

**Bench2Drive** 收录于 awesome-physical-ai（natnew）**第 104/384** 条，分组 **Evaluation Methodology**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Closed-loop evaluation protocol for end-to-end driving policies.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| RL | Reinforcement Learning | 评测统计口径常用于 RL |
| VLA | Vision-Language-Action | 通才策略评测对象 |

| WAM | World Action Model | 世界预测与动作生成耦合 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Closed-loop evaluation protocol for end-to-end driving policies.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 104/384 |
| 分组 | Evaluation Methodology |
| 来源清单 | natnew |
| 主链接 | <https://github.com/Thinklab-SJTU/Bench2Drive> |
| 代码/仓库 | <https://github.com/thinklab-sjtu/bench2drive> |

## 核心原理

Closed-loop evaluation protocol for end-to-end driving policies.

该条目在 Physical AI 清单中的角色是 **eval**，分组 **Evaluation Methodology**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/Thinklab-SJTU/Bench2Drive> |
| 代码/仓库 | <https://github.com/thinklab-sjtu/bench2drive> |
| 开源核查 | 已检出 `thinklab-sjtu/bench2drive @ 55831bf`，包含 CARLA 闭环评测脚本 `leaderboard/scripts/run_evaluation.sh` 与 `leaderboard_evaluator.py` |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

以下对齐 `thinklab-sjtu/bench2drive @ 55831bf` 中 `leaderboard/scripts/run_evaluation.sh` 启动 `leaderboard/leaderboard/leaderboard_evaluator.py` 的 CARLA 闭环评测链路：

```mermaid
sequenceDiagram
    autonumber
    participant SH as run_evaluation.sh
    participant Eval as leaderboard_evaluator.py
    participant SR as ScenarioRunner (CARLA)
    participant Agent as TEAM_AGENT (端到端驾驶策略)

    SH->>Eval: 配置 CARLA_ROOT / ROUTES / TEAM_AGENT 并启动评测
    Eval->>SR: 加载 220 条 Bench2Drive 路由与交通流场景
    loop 每个时间步与场景路线
        SR-->>Eval: 输出多视角相机传感器与状态观测
        Eval->>Agent: agent.run_step(input_data, timestamp)
        Agent-->>Eval: 返回转向/油门/刹车或规划轨迹控制
        Eval->>SR: 在 CARLA 中步进车辆动力学并记录碰撞/偏离
    end
    Eval-->>SH: 汇总多能力闭环驾驶得分写入 CHECKPOINT_ENDPOINT
```

## 机制与架构图

```mermaid
flowchart LR
    A["端到端驾驶策略 / 通才策略 (VLA)"] --> B["Bench2Drive 闭环评测协议 (NeurIPS 2024 / 104/384)"]
    B --> C["官方仓库 (github.com/Thinklab-SJTU/Bench2Drive)"]
    B --> D["闭环驾驶评测与能力统计"]
    D --> E["关联生态: Sim2Real / RCL World Action Models"]
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [vla](../methods/vla.md)
- [sim2real](../concepts/sim2real.md)
- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [locomotion](../tasks/locomotion.md)

## 参考来源

- [`sources/repos/pai_awesome_eval_104_bench2drive.md`](../../sources/repos/pai_awesome_eval_104_bench2drive.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/Thinklab-SJTU/Bench2Drive>

- [`sources/papers/rcl_awesome_wam_2406_03877_bench2drive-towards-multi-ability-benchm.md`](../../sources/papers/rcl_awesome_wam_2406_03877_bench2drive-towards-multi-ability-benchm.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://proceedings.neurips.cc/paper_files/paper/2024/hash/017761f94a1cd66d01c041aff85492c4-Abstract-Datasets_and_Benchmarks_Track.html>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/Thinklab-SJTU/Bench2Drive)

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/017761f94a1cd66d01c041aff85492c4-Abstract-Datasets_and_Benchmarks_Track.html)
