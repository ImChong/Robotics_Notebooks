---
type: entity
project_id: echo-roboworld
tags: [paper, robotics]
status: complete
updated: 2026-12-15
arxiv: "2612.18985"
summary: "把视频预测、双臂末端命令与数据出处成组保存，供机器人预训练与任务微调。"
project: https://waynejin0918.github.io/echo-roboworld-page/
code: https://github.com/WayneJin0918/Echo-RoboWorld
sources:
  - ../../sources/papers/echo-roboworld-arxiv-2612-18985.md
original:
  - ../../sources/papers/echo-roboworld-arxiv-2612-18985.md
related:
  - ../concepts/world-action-models.md
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
---

# Echo-RoboWorld：动作条件视频数据平台 | Action-Conditioned Video World Model as a Generalist Robotic Data Platform

## 一句话定义

把视频预测、双臂末端命令与数据出处成组保存，供机器人预训练与任务微调。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| EEF | End Effector | 末端执行器，提供动作约束 |

## 为什么重要

只看首帧和文字的基线缺少明确的双臂运动约束；作者另用运动导向指标检验指令跟随。

## 核心原理

把同步的双臂末端目标投影到相机视图，适配头摄视频先验。H-pack 保留完整视频、原命令和出处，但不赋予任务成功标签。

```mermaid
flowchart LR
  A["首帧和双臂末端目标"] --> B
  B["视角对齐与动作条件生成"] --> C
  C["封装带出处的 H-pack"] --> D
  D["预训练或微调策略"]
```

## 源码运行时序图

以下为公开入口的静态调用路径，不是运行记录。

```mermaid
sequenceDiagram
  participant E as 入口
  participant R as 处理器
  participant O as 输出
  E->>R: echo-infer 读取 YAML、首帧、提示和 EEF 数组
  R->>R: 推理接口加载模型并生成视频帧
  R-->>O: 输出预测 MP4
```

## 评测与证据

ERWBench 动作综合分 75.32，对照 DreamDojo 58.79；固定更新量的预训练中，10k 到 982k 窗使留出动作损失从 0.02561 降至 0.00781。RoboTwin 以生成视角替换 20% 时 clean Elo 增 52，更高比例损害 clean 成绩。

## 与其他工作对比

分开比较画质、指令跟随与实际策略表现，采用同起始帧的停止/反向动作检查可控性。

## 工程实践

使用固定训练步数和固定合成替换比例，记录每段视频的动作出处。

仓库公开 CLI 与 Python 推理接口；基础权重受研究访问限制，训练代码在 README 中仍标为待发布。本次未运行代码。

## 局限与风险

合成画面不是传感器测量，也不保证任务成功；下游试验结果不是实机收益。

## 结论

将合成数据按用途分开验收：预训练损失下降，不保证微调时加得越多越好。

## 关联页面

- [世界动作模型](../concepts/world-action-models.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/echo-roboworld-arxiv-2612-18985.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/html/2612.18985v1)
- [作者项目页](https://waynejin0918.github.io/echo-roboworld-page/)
- [代码快照](https://github.com/WayneJin0918/Echo-RoboWorld/tree/d38aab3e48becb0dc09e2994a85aebbe1914fb58)
- [作者权重入口（研究访问受限）](https://huggingface.co/Wayne-King/Echo-RoboWorld-Base)
