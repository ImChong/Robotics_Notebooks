---
type: entity
project_id: nvidia-noca
code: https://github.com/NVIDIA/NOCA
tags: [nvidia, computer-use, llm-agents, sandbox, open-source]
status: complete
updated: 2026-12-20
summary: "NVIDIA NOCA 是开放的电脑操作智能体框架：模型提出计划，原生运行时审查状态变更和完成证据，OpenShell 隔离智能体与目标环境。"
original: ../../sources/repos/nvidia-noca.md
sources:
  - ../../sources/repos/nvidia-noca.md
related:
  - nvidia-openshell.md
  - cli-anything.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/ai-benchmark-evaluation.md
---

# NVIDIA 开放电脑操作智能体 / NVIDIA-Labs Open Computer Agent (NOCA)

## 一句话定义

NOCA 是 NVIDIA 开源的电脑操作框架，不是大模型。模型提出计划、工具动作和完成判断；运行时负责调度，目标控制器负责执行，二者不把模型文字当成已经发生的事实。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| NOCA | NVIDIA-Labs Open Computer Agent | 桌面、浏览器和终端的研究框架 |
| CLI | Command-Line Interface | 操作者管理任务和目标机的命令行入口 |
| VM | Virtual Machine | 可作为操作目标的虚拟机 |
| MCP | Model Context Protocol | 可选的外部工具连接方式 |

## 为什么重要

电脑操作不是只生成下一次点击。共享桌面可能已经变化，断连不代表操作没发生，截图也不一定能证明任务完成。NOCA 把这些问题当成运行时的职责，与[智能体工具接口](../methods/agent-tool-use-interface.md)和[编码智能体验证闭环](../methods/coding-agent-verification-loops.md)直接相关。

## 核心原理

- **操作者主机、智能体沙箱、目标会话分工。** 主机管理模型路由和主机侧凭证；OpenShell 隔离智能体进程；目标控制器操作目标账户能访问的桌面、浏览器、终端。原生、Codex、Lite 共用控制器，但后两者不能直接继承原生运行时的证据门禁、审批和中断恢复。
- **先记录计划与在途动作，再执行。** 原生运行时校验依赖并保存执行批次；对结果未知的写操作先检查目标状态，而不盲目重放。桌面动作对照旧观测检查目标是否变化；浏览器和终端没有同等的状态版本检查。
- **完成判断必须引用记录。** 评估模型为各要求引用观测，编排器检查引用来自有效的已完成步骤且没有悬而未决的影响。它检查证据是否合格，不判定证据在语义上是否真的证明要求。

```mermaid
flowchart LR
  U["操作者定义任务"] --> H["主机：配置模型路由和目标"]
  H --> S["OpenShell 沙箱：原生运行时"]
  S --> P["模型提出计划与动作"]
  P --> R["运行时校验并保存执行记录"]
  R --> T["目标控制器执行授权动作"]
  T --> E["保存观测并检查完成证据"]
  E -->|尚有要求未完成| P
```

### 源码运行时序图

按[固定提交的原生调度器](../../sources/repos/nvidia-noca.md)静态核对：`plan_activated` → `steps_started` → `_execute_batch` → `assess_task` / `completion_errors`。不是运行日志。

```mermaid
sequenceDiagram
    participant P as 规划模型
    participant O as 原生编排器
    participant D as 任务记录
    participant X as 步骤执行器
    participant A as 评估模型
    P-->>O: 提议计划和依赖
    O->>D: 启用已验证计划
    loop 还有可执行步骤
        O->>D: 保存开始执行的批次
        O->>X: 执行就绪步骤
        X-->>O: 返回结果和观测
    end
    O->>A: 按要求评估记录
    A-->>O: 返回结论和证据引用
    O->>O: 校验覆盖范围和证据资格
    O->>D: 条件满足才记为完成
```

## 实验与复现边界

白皮书 §9 和附录 G 是作者报告，不是本站复现。OSWorld 1.0：Claude Opus 5.5 完全成功 **317/360（88.1%）**，平均部分得分 **90.8%**。OSWorld 2.1：同名模型完全成功 **48/108（44.4%）**，平均部分得分 **83.0%**，两套任务和运行配置不同。WebArena-Verified **518/678（76.4%）**，未运行地图与维基的 134 项，不能直接与 812 项全量成绩比较。MyPCBench 与 WeaveBench 的同模型榜单对照也不是逐组件消融；不要把任务效果和隔离效果合成一个[评测](../methods/ai-benchmark-evaluation.md)数字。

官方展示 8 个独立虚拟机任务并行、根据录像用 SolveSpace 重建 CAD 零件、在 KiCad 修改心率监测板，都是单次演示。NOCA 不包含免费模型服务，角色所需的协议、图像或结构化输出能力与费用应按推理端点核对。

## 工程实践

- 将目标账号限制在任务所需范围；OpenShell 限的是智能体环境，不会自动把目标账户本来能访问的东西缩小到一句提示词的范围。

## 局限与风险

- 验收时把「操作成功」「产物正确」「影响未超出范围」分开记录。白皮书的隔离实验方法与能力榜单是两回事；报告未给出提示注入的普遍成功率或隔离保证。
- 对照 [NVIDIA OpenShell](nvidia-openshell.md)：它提供隔离底座；NOCA 另外提供目标会话控制与任务状态管理。对照 [CLI-Anything](cli-anything.md)：后者重点是为特定软件建立可直接调用的命令接口，不是同一个运行时。

## 关联页面

- [智能体工具接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源与推荐继续阅读

- [发布原文、白皮书与固定源码](../../sources/repos/nvidia-noca.md)
- [官方源码和演示](https://github.com/NVIDIA/NOCA)
