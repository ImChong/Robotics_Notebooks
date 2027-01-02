---
type: entity
title: "Embodied Studio：智能体构建机器人任务并闭环测评 / Agent-Driven Task Generation"
project_id: paper-embodied-studio
arxiv: "2612.33569"
project: https://ys-imtech.github.io/projects/EmbodiedStudio/
code: https://github.com/YS-IMTech/EmbodiedStudio
tags: [paper, robotics, agentic, simulation, evaluation, adobe, stanford]
status: complete
updated: 2027-01-02
summary: "从任务规范生成可执行仿真、独立审查并版本化，RoboCha-40 评估 10 个原生 Robot-Use Agent 配置。"
sources:
  - ../../sources/papers/embodied-studio-arxiv-2612-33569.md
original:
  - ../../sources/papers/embodied-studio-arxiv-2612-33569.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/manipulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
authors:
  - "Shuai Yang"
  - "Tianyu Wang"
  - "Jiuxiang Gu"
  - "Shaoteng Liu"
  - "Hanwen Jiang"
  - "Haodong Li"
  - "Xiangyan Liu"
  - "Tong Wu"
  - "Chongjian Ge"
---

# Embodied Studio：智能体构建机器人任务并闭环测评

[论文](https://arxiv.org/abs/2612.33569) · [项目主页](https://ys-imtech.github.io/projects/EmbodiedStudio/) · [GitHub（MIT）](https://github.com/YS-IMTech/EmbodiedStudio)

> 署名核对（2027-01-02）：[arXiv:2612.33569v1 作者元数据](https://arxiv.org/abs/2612.33569v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

Adobe Research 与 Stanford University 的 Shuai Yang 等提出 Embodied Studio，将用户任务规格转化为可运行、可修订版本的仿真评测，并以 RoboCha-40 衡量通用 RUA。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RUA | Robot-Use Agent | 通过工具控制机器人的智能体 |
| MLLM | Multimodal Large Language Model | 多模态模型 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| WAM | World Action Model | 世界动作模型 |

| 字段 | 内容 |
|---|---|
| 机构 | 奥多比研究院（Adobe Research）、斯坦福大学（Stanford University） |

## 为什么重要

固定 benchmark 被逐步饱和；将任务生成、独立验收、版本冻结与策略测评分离，可在同版本比较策略，同时创建更难变体，评分不由模型自报。

## 核心机制

task.yaml 允许文字、图、robot preset、规则与预算。作者 Agent 经 Blender/Isaac Sim 编写场景、交互、观察、reset、score 函数；Appearance Critic 核对外观结构，Task-Quality Critic 独立核对规格、评分、观察、物理、控制预算和可移植性。确认缺陷修复后打包保存；RoboCha-40 还有人工验收。Runtime 保存执行内容，Full 额外保存源资产、重建指令和任务规格；编辑成新版本，旧版保持冻结。

```mermaid
flowchart LR
  A["任务规格 + 参考图"] --> B["Authoring Agent 编写场景和规则"]
  B --> C["外观 / 任务质量独立 Critic"]
  C -->|缺陷| B
  C -->|通过| D["冻结版本任务包"]
  D --> E["RUA / 控制工具"]
  E --> F["Isaac Sim 更新物理"]
  F --> G["确定性 score / 终止"]
  F -->|新观测| E
```

## 源码运行时序图

固定提交的 CLI eval run 分发到 evaluation CLI，组织运行配置并启用已保存任务；runner 初始化场景、reset，eval_env 执行控制与奖励、结果记录。

```mermaid
sequenceDiagram
  autonumber
  participant C as CLI
  participant R as Evaluation Runner
  participant E as EvalEnv
  participant P as Policy adapter
  C->>R: load evaluation configuration
  R->>E: create env and reset
  loop decision
    E-->>P: RGB state previous action feedback
    P-->>E: robot tool targets or wait
    E->>E: step control / physics and reward manager
  end
  E-->>R: terminal score and success
  R-->>C: result and trace
```

## 评测与指标

四类各十任务：推理、动态、精度、协作；6/17/17 对应难度 L1/L2/L3。ARX X5 任务控制 25Hz、物理 250Hz；有 R1 Pro 的任务分别 30/120Hz。中央 RUA 单会话给每个机器人一条 motion/wait 指令，两者共享控制时钟而非各自累加预算；模型推理期间暂停物理，所以不构成真实实时延迟测试。

| 配置 | 40 任务成功率 | 平均分 | 协作成功率 |
|---|---:|---:|---:|
| GPT-6.3 Astra | 55.0% | 69.6 | 30% |
| Claude Fable 5.2 | 40.0% | 52.3 | 30% |
| GPT-6.2 Astra | 37.5% | 53.8 | 30% |

原文表 2；最高配置 22/40 成功，协作上限 3/10。25/30Hz 是控制间隔，不代表 MLLM 推理频率。π0.5/InternW0-Δ 在 29 个可兼容任务不微调均 0 成功，不能直接与 40 项 RUA 或针对该基准训练的动作模型比较。动态任务预先规定真实物体动作过程；冻结世界期间的 API 等待并不产生场景移动。表 4 随转台加速、记忆长度、拼图步数增大，多种模型表现分化。

## 与其他工作对比

RoboDojo 与 RoboTwin 面向既有可用资产与组件，RoboCha-40 用 Agent 生成任务机制及确定性评分；两种范式都必须独立验收物理机制而非以生成成功代替。

## 工程实践

评分函数从仿真真实状态/事件计算 0–100，100 为完整成功；不是 Critic 的主观评级。任务包 task.json/task.py/task.yml/score.py、env_cfg、layouts 集成到同一运行接口。记录 task version、预算、控制 Hz、wall time/仿真时间、每个模型调用和失败理由。源码公开且需 Linux GPU/Isaac Sim、Blender 和对应模型端点，未执行。当前硬件配置仅夹爪，本报告无真机验证。

## 局限与风险

原文仅支持夹爪类本体，未在物理真机验证；推理时暂停仿真并不验证墙钟实时性。

## 结论

可复用任务规格、审核、冻结版本与确定性评测，是平台 SDK 验收的有用参考；不可把仿真暂停期的成功当作实际动态物理延迟下的成功率。

## 关联页面

- [RUA](../concepts/robot-use-agent.md)
- [具身智能体 Benchmarking](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 对照从任务定义、成功判据到仿真评测复现的选型问题。
- [机器人操作](../tasks/manipulation.md)
- [Agentic Robotics 纵深 Stage 5](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文全文及源码归档](../../sources/papers/embodied-studio-arxiv-2612-33569.md)

## 推荐继续阅读

- [官方文档](https://ys-imtech.github.io/projects/EmbodiedStudio/)
