---
type: entity
project_id: worldaakit
tags: [tool, benchmark, evaluation, world-model, robotics, shanghai-innovation-institute]
status: complete
updated: 2026-12-11
code: https://github.com/MassLab-SII/WorldAAKit
summary: "按协议匹配世界模型与基准，保留逐样本评测证据。"
original: ../../sources/repos/worldaakit.md
sources:
  - ../../sources/repos/worldaakit.md
related:
  - ./paper-worldaa.md
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# WorldAAKit：世界模型协议化评测工具箱 | WorldAAKit: Protocol-Driven Evaluation Toolkit for World Models

## 一句话定义

MassLab-SII 的评测工具，按协议配对模型与基准，并保存逐样本预测、分数和版本信息。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CLI | Command-Line Interface | 命令行入口 |
| VLM | Vision-Language Model | 视觉语言模型 |
| WAM | World Action Model | 世界动作模型 |
| API | Application Programming Interface | 服务调用接口 |

## 为什么重要

用同一工具启动不等于采用相同任务标准。保留原生模拟器、判据和评审器，才有条件追踪分数或覆盖变化。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 上海创智学院 MassLab（MassLab-SII） |

## 核心原理

模型插件声明输出协议，基准插件声明可接受的输入。plan 检查配对与依赖；离线任务调用逐样本预测，闭环任务由基准推进仿真并反复请求动作。生成与评分可拆开，后者不必重新加载模型。

## 流程总览

```mermaid
flowchart LR
    A["选择模型和基准"] --> B["检查协议及依赖"]
    B --> C["读取案例"]
    C --> D["离线预测或闭环执行"]
    D --> E["原生评分"]
    E --> F["保存分数与逐样本证据"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as cli.main
    participant R as EvaluationRunner
    participant E as ExecutionEngine
    participant A as ArtifactStore
    C->>R: _runner 构造并调用 run
    R->>R: plan 匹配协议和阶段
    R->>E: 执行 cases 和 predict 或 rollout
    E-->>R: 返回执行阶段结果
    R->>A: 写入案例与预测
    R->>R: 汇总 result.json 与 scorecard.json
    R-->>C: 返回运行结果
```

## 工程实践

可以用 README 的 `worldaakit run --model mock --benchmark mock --output-dir outputs/quickstart` 检查工具入口和产物结构。RoboDojo、RoboTwin 2.0、LIBERO 等真实评测另需环境、数据、模型权重或服务。本次只核对静态源码，未运行 mock 或真实评测。

## 局限与风险

自产代码为 Apache-2.0，第三方数据、模型和打包材料分别看许可。自检结果不能当作论文榜单复现。

## 结论

工具用于减少接线与保存归因证据；评测分数的任务范围和覆盖口径见 [WorldAA 原论文](./paper-worldaa.md)。

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md) · [生成式世界模型](../methods/generative-world-models.md)
- [WorldAA](./paper-worldaa.md) · [世界动作模型](../concepts/world-action-models.md) · [具身基准选型](../queries/embodied-eval-benchmark-selection-loop.md)

- [纵深路线](../../roadmap/depth-embodied-eval.md)

## 参考来源

- [固定提交源码](../../sources/repos/worldaakit.md)

## 推荐继续阅读

- [官方仓库](https://github.com/MassLab-SII/WorldAAKit)
