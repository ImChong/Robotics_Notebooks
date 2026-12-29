---
type: entity
project_id: manifold-phycoder
tags: [paper, embodied-ai, manifold]
status: complete
updated: 2026-12-29
arxiv: "2612.15470"
project: "https://manifoldai-research.github.io/phycoder/"
summary: "Phycoder 用有界物理回执和 SPARK 仿真强化学习，让视觉语言模型生成可执行的 6 自由度末端路点块；作者报告 LIBERO 平均 75.0%，真机公开材料为定性演示。"
original: ../../sources/papers/phycoder_arxiv_2612_15470.md
sources:
  - ../../sources/papers/phycoder_arxiv_2612_15470.md
  - ../../sources/sites/phycoder.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/grpo.md
  - ./paper-pear-robot-use-rl.md
---

# Phycoder：用高效强化学习训练原生机器人使用模型 / Phycoder: Physical Coding Model via Efficient Reinforcement Learning for Generalizable and Native Robot-Use

**团队：** 清华大学、Manifold AI、中关村学院、西安交通大学。**原文：** [arXiv:2612.15470v1](https://arxiv.org/abs/2612.15470v1)。

## 一句话定义

把机器人当前看到的画面和实际执行回执交给 VLM，让它写出下一段末端路点；训练用仿真任务是否完成的奖励，不需要示范轨迹。

## 英文缩写速查

| 缩写 | 英文 | 用途 |
|---|---|---|
| VLM | Vision-Language Model | 从图像与指令推理并输出路点 |
| IK | Inverse Kinematics | 将末端路点转换为可执行关节目标 |
| URDF | Unified Robot Description Format | 定义本体与基座坐标接口 |

## 为什么重要

PEAR 证明了原生机器人使用 RL 可行；Phycoder 将「本轮想多久」与「跨轮保留多少历史」拆开，避免每轮重新编码越来越长的视觉与思考记录。它保留本地 IK 和控制栈，并未让 VLM 直接输出关节力矩。

## 核心原理与方法

执行提示包括当前主/腕相机图像、本体状态、可选首帧和压缩回执；回执只记录已发生信息，不把期望位姿当作观测。SPARK 对同任务同初态的轨迹分组，处理分叉后的训练信号，平衡长思考与短动作输出，并通过有界前沿采样、按派发序排队、同初态成功回放减轻稀疏奖励和长任务被短任务挤占的问题。

```mermaid
flowchart LR
    A["RGB、本体状态、已执行回执"] --> B["VLM 推理与生成路点块"]
    B --> C["URDF 基座系 6DoF 路点"]
    C --> D["逆运动学与机器人控制器"]
    D --> E["测得位姿、夹爪、接触与新画面"]
    E --> A
    D --> F["训练：仿真终局二值奖励"]
    F --> G["同初态编组、分叉对齐、前沿采样和回放"]
    G --> B
```

## 工程实践

移植前固定基座坐标、单位、旋转约定、夹爪命令和路点可达范围；分别记录模型生成时间、IK 接受率及执行反馈。论文方法图不替代源码运行时序，静态项目页不能重跑训练或真机策略。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测

| 仿真评测（作者报告） | Phycoder | PEAR |
|---|---:|---:|
| LIBERO 平均 | 75.0% | 74.4% |
| Spatial / Object | 87.5% / 95.0% | 85.8% / 97.0% |
| Goal / Long | 70.0% / 47.5% | 61.4% / 53.2% |
| LIBERO-Pro | 62.4% | 62.1% |
| LIBERO-Plus | 72.5% | 62.2% |
| LIBERO-Plus 初始态扰动 | 80.0% | 37.9% |

主实验基于 Qwen3.8-27B Base 从首步联合训练全部 40 个任务，训练和评估初态不交叉。3.1k 对 33k 是按 BF16 吞吐归一的 H100 等效小时，不是硬件同配的墙钟时间；2.89 对 19.7 是报告的交互轮数，口径不同，不是延迟。附录热启动 81.35% 与主实验分开。

## 结论

最可迁移的设计是把控制输入限制在可验证观测和实际回执，并把 RL 的训练分组与长任务吞吐单独评估，而不是把结果归因于路点块或某一个采样组件。

## 与其他工作对比

- 与 [robot-agent-harness](../methods/robot-agent-harness.md)、[grpo](../methods/grpo.md)、[paper-pear-robot-use-rl](./paper-pear-robot-use-rl.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限与风险

从 Base 起训的定量结果来自仿真；真机井字棋、数独、滑块拼图为定性演示，未公布对应成功率或端到端时延。Object 与 Long 两套未超 PEAR。2026-12-29 复核：公开 [GitHub 仓库](https://github.com/manifoldai-research/phycoder) 仍只有网站及展示材料；论文所列 HF 模型接口匿名访问 401，未确认训练、推理代码与权重开放。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [GRPO](../methods/grpo.md)
- [PEAR / Robot-Use RL](./paper-pear-robot-use-rl.md)

## 参考来源

- [论文全文核对与版本归档](../../sources/papers/phycoder_arxiv_2612_15470.md)
- [官方项目页与公开范围核对](../../sources/sites/phycoder.md)

## 推荐继续阅读

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [GRPO](../methods/grpo.md)
- [PEAR / Robot-Use RL](./paper-pear-robot-use-rl.md)
