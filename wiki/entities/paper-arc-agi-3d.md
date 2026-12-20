---
type: entity
project_id: paper-arc-agi-3d
arxiv: "2612.28817"
code: https://github.com/Tulirous/ARC-AGI-3D
status: complete
updated: 2026-12-20
tags: [robotics, embodied-agent-benchmarking, ai-benchmark-evaluation]
summary: "用同一个场景起点和验收谓词对照具体指令与抽象指令，再将高层动作和原生控制单独评估。"
original: ../../sources/papers/paper-arc-agi-3d.md
sources:
  - ../../sources/papers/paper-arc-agi-3d.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/ai-benchmark-evaluation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# ARC-AGI-3D：抽象目标下的三维具身执行评测 / ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments

## 一句话定义

用同一个场景起点和验收谓词对照具体指令与抽象指令，再将高层动作和原生控制单独评估。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| AGI | Artificial General Intelligence | 条目名称中的通用智能 |
| 3D | Three-Dimensional | 指承载仿真任务的三维环境 |
| API | Application Programming Interface | 代理向仿真提交技能或动作的调用接口 |

## 为什么重要

具体指令常隐含了解题路径，只看这类成绩容易高估代理从模糊目标推断规则的能力。并列两种控制接口，也能把任务推理和身体控制故障分开。

## 方法与核心原理

12 个场景、48 个独立任务各配两种指令。高层轨道用双视角、技能接口与仿真能量预算；原生轨道把低层物理执行单列，避免把接口差异归因为推理差异。

```mermaid
flowchart TD
  N0["匹配初始场景与验收条件"] --> N1
  N1["具体或抽象指令"] --> N2
  N2["高层技能或原生控制"] --> N3
  N3["独立记录成功与能耗"]
```

## 评测与对比

表中最佳高层代理为 44/96（45.8%），人的首试为 846/960（88.1%）；56/120 还包括额外的迁移试验，不应与 44/96 混用。

### 原文补充核对

附录 G 的 48/48 为固定种子、用特权状态规划、按 50 Hz 开环重放的仿真实例可行性结果。31/44 条刚体路线至少一次被物理稳定性检查拦下过早成功；原来四个洗衣任务虽通过任务检查，仍有 14/16 件织物网格翻转，修正后 0/16。附录 A.5 中，19 次成功处理突发事件的试验仍有 16 次没完成原任务。

## 结论

**用匹配的场景起点和验收条件，分别评估目标推理、技能调用与底层物理执行。**

1. 按具体与抽象指令分列成功率。比较高层代理时用同一批 96 个独立变体，将额外迁移试验单列，并标注人类首试的试验次数。
2. 把附录 G 的 48/48 记为固定起点和特权状态下的可行性回放。比较低层策略时，另报自主执行结果，并保留停止后的稳定性检查。
3. 分开记录突发事件处置和原任务完成。附录 A.5 的 19 次处置成功中，16 次仍未完成原任务。

## 工程实践

记录机器人轨道、种子和策略版本。本地公开套件与论文的 96 个独立变体采用不同的任务范围，汇报时分别注明。

## 源码运行时序图

下图静态核对了 README 的本地模型评测路径。安装包里的 `start.py` 对应仓库的启动脚本。[启动脚本](https://github.com/Tulirous/ARC-AGI-3D/blob/861461ad92267757aee440f98acb6379665ed3b7/scripts/start.py) · [评测 CLI](https://github.com/Tulirous/ARC-AGI-3D/blob/861461ad92267757aee440f98acb6379665ed3b7/src/arc_agi3d/cli.py)

```mermaid
sequenceDiagram
  participant Start as scripts/start.py
  participant Sim as 本地仿真网关
  participant CLI as arc_agi3d.cli
  participant Runner as arc_agi3d.runner
  Start->>Sim: 启动所选轨道的网关
  Sim-->>Start: 返回本地端口
  Start->>CLI: 带策略和端点启动 suite
  CLI->>Runner: 加载策略并调用 run_suite
  Runner->>Sim: 用 ArcClient 执行公开任务和指令条件
  Runner-->>CLI: 返回套件结果
  CLI-->>Start: 完成评测进程
  Start->>CLI: verify-suite 校验报告
```

## 局限

附录 G 的 48/48 是固定起点、读取特权状态的原生回放验证，不是自主低层策略成绩，更不是真机值。

## 关联页面

- [Embodied Agent Benchmarking](../methods/embodied-agent-benchmarking.md)
- [Ai Benchmark Evaluation](../methods/ai-benchmark-evaluation.md)
- 在评测体系中，抽象目标理解属于高层认知，稳定完成任务属于执行层。参见[具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)。

## 参考来源

- [原文与源码核对记录](../../sources/papers/paper-arc-agi-3d.md)
- [配置驱动的评测入口](https://github.com/Tulirous/ARC-AGI-3D/blob/861461ad92267757aee440f98acb6379665ed3b7/scripts/evaluate.py)（静态核对，未执行）

## 推荐继续阅读

- 对照表 2 的独立评测口径与附录 G 的原生回放协议。[作者原文 v1](https://arxiv.org/abs/2612.28817v1)
