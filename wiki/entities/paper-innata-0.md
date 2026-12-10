---
type: entity
project_id: innata-0
tags: [paper, world-model, wam, robot-agent, tactile, baai]
status: complete
updated: 2026-12-10
arxiv: "2611.30254"
project: "https://baai-eai.github.io/innata-0/"
code: "https://github.com/baai-eai/innata-framework-inference"
summary: "以世界理解、未来预测和动作触觉三塔建模，配合管理任务记忆、监控和恢复的智能体。"
original: ../../sources/papers/innata-0-arxiv-2611-30254.md
sources:
  - ../../sources/papers/innata-0-arxiv-2611-30254.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/generative-world-models.md
---

# Innata-0：模型与智能体协同设计的原生具身世界系统 / A Native Embodied World System with Model-Agent Co-Design

## 一句话定义

Innata-0 用三塔世界动作模型理解观测、预测未来并产生动作或触觉，再由智能体跟踪长程任务，检测执行偏差并尝试恢复。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| WAM | World Action Model | 结合环境未来与机器人动作的模型 |
| ACWM | Action-Conditioned World Model | 给定动作预测视频变化 |
| SFT | Supervised Fine-Tuning | 为具体评测与机器人域做监督微调 |
| VAE | Variational Autoencoder | 视频潜变量编码和解码 |

## 为什么重要

预测的视频符合任务，并不代表机械臂已经抓住目标。模型和外层执行系统分工：模型提供多模态预测与行为，执行系统复查物理状态和任务进度，而不是把生成结果当真实状态。

## 核心原理与方法

1. 世界理解塔处理视觉与任务语义，世界预测塔生成未来视频，动作与触觉生成塔处理动作和触觉序列。域相关投影保留不同机器人动作格式，不意味着任意机型直接复用同一控制接口。
2. 预训练分阶段引入动作、机器人状态与触觉。用结构化任务条件及帧率/视角对齐，连接视频、动作和接触信息。
3. 智能体分别维护任务、物理状态和已验证的交互经验；检测进展或异常，必要时重新观察、调用工具、恢复或重试。报告中的完整执行层与公开离线推理入口要分开读。

```mermaid
flowchart LR
  I["指令与观测"] --> U["世界理解"]
  U --> V["未来视频预测"]
  U --> A["动作与触觉生成"]
  V --> A
  A --> E["执行与观测"]
  E --> M["任务及物理状态记忆"]
  M --> R["核验、恢复或下一步"]
  R --> U
```

## 工程实践

[推理源码](https://github.com/baai-eai/innata-framework-inference) 为 Apache-2.0，沿用 Cosmos Framework 命名空间；官网权重与代码分发。发布入口中，Understanding 输出文本，ACWM 输出 17 帧视频，RoboDojo WAM 为 16×Joint14，RoboCasa365 WAM 为 16×Control12；末两者不可互换。四个主模型卡标 Apache-2.0，OriginalCmd 卡的许可字段本次未核验到明确标签，独立使用前检查。以下时序来自仓库 smoke 脚本静态阅读，未运行模型或机器人。

```mermaid
sequenceDiagram
  participant U as 离线调用者
  participant S as Release smoke 验证脚本
  participant C as 检查点配置与 VAE
  participant I as Cosmos Inference CLI
  U->>S: 选择模式与本地检查点
  S->>C: 校验配置及所需 VAE
  S->>I: 提交模式对应的请求 JSON
  I-->>S: 产出文本、视频或动作文件
  S-->>U: 检查产物格式
```

### 源码运行时序图

官方仓库 `baai-eai/innata-framework-inference` 提供模型推理/评测/部署入口 `cosmos_framework/inference/robodojo_eval_gateway.py`、`cosmos_framework/inference/action_server.py` 与 `cosmos_framework/utils/env_parsers/inference_env_parser.py`（代码检出 `InferenceEnvParser, HardDiskBackend, FileClient`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cosmos_framework/inference/robodojo_eval_gateway
    participant SRV as cosmos_framework/inference/action_server.py
    participant MOD as cosmos_framework/utils/env_parsers/inference_env
    participant ROB as httpx
    CLI->>SRV: Start policy runner via create_gateway
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model InferenceEnvParser
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 实验与评测

| 协议 | 作者报告 | 边界 |
|---|---|---|
| WorldArena 2.0 Track 1（表 6） | EWM 67.63；作者同协议评估的 BWM 66.15、FlowWAM 65.86 | 视频预测复合分；轨迹准确度 62.81，低于 FlowWAM 的 64.06 |
| RoboCasa365（表 8） | WAM 60.2%，Agent+WAM 65.4%；未见组合由 32.4% 到 43.6% | 两种执行设置的仿真结果，不是纯 WAM 对其他模型全面领先的证据 |
| UniVTAC（表 10） | 八项任务等权平均 86.1%；HDMI 插接一项 50.0% | 触觉配置和所测任务的结果；不能代表所有接触任务 |
| 后续 OriginalCmd 发布（README） | Human300 原始指令微调，作者报告 1,576/2,500（63.04%） | 单独检查点与设置，不是报告的 65.4% Agent+WAM 结果 |

## 对比

与只提供观察到动作映射的 VLA 相比，这里显式区分未来预测、动作生成和外层核验。与仅预测视频的 ACWM 相比，WAM 模式还输出检查点专用动作块。

## 结论

模型预测质量、离线动作格式及实体任务的监控恢复应分别验收。优先从与自身机器人最接近的动作域开始评估，不直接把仿真成功率当成部署指标。

## 局限与风险

离线动作块不构成在线控制器。需要单独验证动作坐标、量纲、频率、接触状态与恢复机制；官方也指出跨机型、动态环境以及意外失败的真机评测仍不足。模型卡可下载不意味着发布了训练数据或完整智能体。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md)：任务分解、执行监控和恢复。
- [生成式世界模型](../methods/generative-world-models.md)：理解动作条件预测和策略输出的边界。

## 参考来源

- [技术报告与发布归档](../../sources/papers/innata-0-arxiv-2611-30254.md)

## 推荐继续阅读

- [官方项目](https://baai-eai.github.io/innata-0/) · [官方权重合集](https://huggingface.co/collections/BAAI/innata-0)
