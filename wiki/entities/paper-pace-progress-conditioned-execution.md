---
type: entity
project_id: pace-progress-conditioned-execution
arxiv: "2612.04051"
venue: NeurIPS 2026
project: https://pace-embodied-robotics.github.io/
code: https://github.com/Fei-Ni/PACE
tags: [paper, vla, manipulation, long-horizon, progress]
status: complete
updated: 2026-12-04
summary: "用预测终态锚定任务进度，把前向进度承诺直接送入动作解码器，并用实际进度差进行在线诊断。"
original:
  - ../../sources/papers/pace_progress_conditioning_arxiv_2612_04051.md
sources:
  - ../../sources/papers/pace_progress_conditioning_arxiv_2612_04051.md
  - ../../sources/repos/pace-progress-conditioned-execution.md
related:
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-robometer.md
---

# PACE：将任务进度内化为长程操作的动作条件 | PACE: Progress Actively-internalized Conditioning Execution for Long-horizon Manipulation

## 一句话定义

让 VLA 在每个动作段前预测任务终态和这一步有望推进多少，将预测作为动作条件，并在执行后监测实际推进是否兑现。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision–Language–Action | 视觉语言动作模型 |
| VLM | Vision–Language Model | 读取观察、指令和历史进度的骨干 |
| DiT | Diffusion Transformer | 生成动作段的流匹配解码器 |
| CUSUM | Cumulative Sum | 公开代码对未兑现进度承诺使用的累积和 |
| AUROC | Area Under the Receiver Operating Characteristic Curve | 跨阈值衡量故障诊断区分能力 |

## 为什么重要

只看当前画面不能可靠识别动作是否在推进。PACE 不把进度当作附加预测或外部奖励，而让进度影响同一个策略输出的动作。其审计只报告执行偏差，并未证明可以自动恢复。

## 核心机制与流程

```mermaid
flowchart LR
    A["演示首帧、当前帧、末帧"] --> B["冻结 DINOv2 表征与起点到终点投影"]
    B --> C["预训练终态锚及进度读出"]
    C --> D["输入观察、指令、上一段实际进度"]
    D --> E["预测锚、当前进度与下一段承诺"]
    E --> F["条件化 DiT 生成动作段"]
    F --> G["执行并测量实际推进"]
    G --> H["比较实际推进和先前承诺"]
    G --> D
```

- 第一阶段用约 26 万条多本体示范构造监督：末帧的冻结 DINOv2 特征是终态锚目标；中间帧沿起点到终态方向投影，目标裁到 0–1。推理不需要目标图，模型从观察与指令预测锚。
- 第二阶段把上一段的实际进度增量反馈进 VLM；终态锚、当前绝对进度和前向承诺映射成 token 加到动作 DiT。进度不是按时间线性累加，调整抓握时可能短暂倒退。
- 论文把承诺与实际之差用于监测，使用 3 段绝对残差均值和 0.04 门限；公开实现以单侧短缺 CUSUM 和停滞检查代替。不要套用同一告警阈值或横向混比误报率。

### 官方源码运行时序

```mermaid
sequenceDiagram
    participant C as 仿真评测客户端
    participant S as WebSocket 策略服务器
    participant P as PACE 策略与进度模块
    participant A as 在线审计
    C->>S: 送图像、指令、状态及回合步号
    S->>P: predict_action
    P->>P: 根据历史锚与当前帧计算实际增量
    P->>P: 读出当前进度及承诺并解码动作段
    P->>A: 提供承诺残差、进度和步号
    A-->>P: 返回短缺分、停滞计数与告警
    P-->>C: 返回动作和进度字段
    C->>C: 按配置执行动作并记录
```

## 实验与评测

| 口径 | 报告结果 | 边界 |
|---|---|---|
| 论文表 1，LIBERO 及 SimplerEnv | LIBERO 平均 98.7%，Long 98.0%；SimplerEnv WidowX 平均 75.0% | 仿真协议；同一 LIBERO 检查点评四套场景，附录描述每任务 50 次 |
| 论文表 2，真机 | 单臂 Franka Research 3 两项 86% / 78%，双臂 ARX Lift2S 两项 68% / 64%，均值 74% | 每项 60 条遥操作训练示范、评测每方法 50 回合；不是零样本 |
| 论文表 8，告警 | 人工标注的 LIBERO 与真机回放，轨迹 AUROC 0.92、动作段 AUROC 0.85 | 诊断不干预策略，非成功率 |
| 公开重训检查点 | 官方 README 报告 LIBERO 平均 98.6%（Long 96.2%） | 不是论文 98.7%（Long 98.0%）的同一检查点或本地复跑 |

## 与其他工作对比

表 7 在同一架构下，基础策略 94.0% / 45.0%、并行而不把进度回馈给动作头的版本 95.4% / 56.5%、完整 PACE 98.7% / 74.0%（LIBERO 平均 / 真机平均）。[Robometer](paper-robometer.md) 是独立轨迹评估器，PACE 比较的是自身承诺与实际进度；与仓库里 arXiv:2608.15026 的 [同名长程信用 PACE](paper-pace-phase-progress-vla.md) 不是同一篇。

## 工程实践

记录承诺、实际增量、段步号、累计短缺及停滞计数，区分“模型没有进展”和“模型兑现了暂时退回的调整”。本次固定提交的 CPU 审计单测 10 通过，1 个依赖 Torch 的投影测试跳过。核对了官方的 LIBERO 和 SimplerEnv 检查点文件清单，未下载权重、运行模拟器或连接真机。

## 局限与风险

单个终态锚不一定能表达分支任务、变化的目标或多个中间状态；监督来自特征投影，不等同物理安全或成功验收。失败告警不会触发自动恢复；不要将论文阈值、公开代码阈值和业务停机线当成同一个参数。

## 结论

PACE 的关键在于让进度进入动作生成，而非只让模型给自己打分；复用时应先确认策略、训练数据、检查点与审计器版本，分别报告任务成功与告警性能。

## 关联页面

- [视觉语言动作模型](../methods/vla.md) · [动作分块](../methods/action-chunking.md) · [双臂操作](../tasks/bimanual-manipulation.md)

## 参考来源

- [完整论文归档](../../sources/papers/pace_progress_conditioning_arxiv_2612_04051.md) · [公开实现与权重归档](../../sources/repos/pace-progress-conditioned-execution.md)

## 推荐继续阅读

- [项目演示](https://pace-embodied-robotics.github.io/) · [同名 PACE（VLA 长程信用）](paper-pace-phase-progress-vla.md)
