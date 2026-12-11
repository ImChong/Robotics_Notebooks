---
type: entity
project_id: microsoft-freehand
arxiv: "2612.02442"
project: https://microsoft.github.io/FreeHand/
code: https://github.com/microsoft/FreeHand
tags: [paper, microsoft, xjtu, zju, fudan, agentic, harness]
institutions: [microsoft, xjtu, zju, fudan]
status: complete
updated: 2026-12-11
summary: "Freehand 对比少预设与一方 Agent Harness：前沿模型在所测数字基准中更省成本且平均得分更高，低档模型在 Terminal-Bench 4 中仍受益于预设。"
original:
  - ../../sources/papers/freehand-arxiv-2612-02442.md
sources:
  - ../../sources/papers/freehand-arxiv-2612-02442.md
  - ../../sources/repos/microsoft-freehand.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/robot-agent-harness.md
---

# Freehand：把「苦涩教训」带到智能体执行框架 | Freehand: The Bitter Lesson Comes to Agent Harnesses

## 一句话定义

研究一个少预设的智能体框架：给模型通用工具、可管理的对话上下文和资源反馈，让它在观察到任务结果后决定下一步。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| CLI | Command-Line Interface | 本地命令行入口 |
| LLM | Large Language Model | 负责决定操作和保留哪些证据 |
| TB4 | Terminal-Bench 4 | 对比模型能力与框架选择的数字任务基准 |
| CI | Confidence Interval | 描述实验效应大小的不确定性 |

## 为什么重要

同一套预设会给模型提供帮助，也可能阻碍它根据反馈调整路径。比较框架时，应同时固定模型、任务条件与评测规则，而不是只比较工具数量或提示词长度。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 微软研究院、西安交通大学、浙江大学、复旦大学等 |
| 论文 | arXiv 2612.02442v1 |
| 公开实现 | MIT；版本固定为 ee2e106 |

## 核心原理

论文将预设分成行为指导、专用工具与上下文阈值管理。Freehand 在研究设置里用描述性提示、一个 Bash 工具、可编辑的对话记录和资源计量替代部分预设。与 [单一工具入口](../methods/agent-tool-use-interface.md) 相比，还要看工具超时选择、上下文管理和资源反馈；工具少本身不是充分解释。

```mermaid
flowchart LR
    Task["任务、现有上下文及用量"] --> Model["模型决策"]
    Model --> Exec["受宿主约束的本地工具执行"]
    Exec --> Obs["执行结果与退出状态"]
    Obs --> State["更新对话及资源计量"]
    State --> Model
    Model --> Final["结束并交给独立验收"]
```

## 源码运行时序图

按 [ee2e106](https://github.com/microsoft/FreeHand/tree/ee2e106f0b998cc4c8ed27fa0615e4aa757686af) 的命令行与 `runtime/agent.py` 静态核对。产品配置可与本文基准不同。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI 无界面入口
    participant Run as Agent.run_turn
    participant API as 模型服务
    participant Tool as 本地受控执行环境
    CLI->>Run: 启动任务
    loop 未完成且未达限制
        Run->>Run: 读取有效对话并检查预算
        Run->>API: 提交上下文与工具描述
        API-->>Run: 回复或工具请求及用量
        opt 有有效工具请求
            Run->>Tool: 调用本地执行入口
            Tool-->>Run: 返回结果与退出状态
        end
        Run->>Run: 载入有效编辑，记录用量和对话
    end
    Run-->>CLI: 返回状态与回复
```

## 实验与评测

| 设定 | 论文报告 | 边界 |
| --- | --- | --- |
| 前沿模型，五类数字基准、11 个设置 | 相对一方框架平均 +5.1 分、每任务平均成本低 49.2% | v1 附录 G 口径；不是当前服务价格 |
| Terminal-Bench 4，63 项任务、低档模型 | 一方框架领先 5.1–6.7 个百分点 | 五轮平均，不能推断所有模型或领域的拐点 |
| 并行锁步重跑 | 其他四个框架用时高 17–62% | 附录 H.2 的特定对照，不是物理执行延迟 |

## 结论

- 对前沿与较弱模型分开选框架，别把一个规模下的排序当通用规律。
- 用 [独立验收](../methods/coding-agent-verification-loops.md) 与成本、失败类型共同衡量，不把智能体自报完成当作证据。
- 研究减少的是工作流预设，不是权限边界。向机器人迁移时，仍需动作约束、故障停机和独立物理验证；论文没有做真机实验。

## 工程实践

默认本地运行的代码不自带沙箱或批准提示。README 指出须由宿主提供隔离；不要将减少提示词规则理解成扩大运行权限。本文未调用在线模型或启动本地命令型智能体。

## 局限与风险

公开代码含可选压缩等产品功能，实际启用情况应检查配置。分数优势来自选定模型、任务和计量规则；小基准的单项分差不一定显著。

## 与其他工作的对比

| 对比维度 | FreeHand（本文，arXiv:2612.02442） | 对照多步骤/工作流预设智能体框架（论文 4 个对照框架） | [机器人智能体执行框架](../methods/robot-agent-harness.md) |
|---|---|---|---|
| **核心取舍** | 极简通用执行循环（`Agent.run_turn`），减少手工工作流预设与提示规则 | 预设较重的规划/压缩/路由脚手架 | 面向物理机器人需附加动作边界、安全停机与物理校验 |
| **数字基准表现** | 前沿模型五类基准 11 设置相对一方框架平均 **+5.1 分**、每任务成本 **−49.2%**；并行重跑用时少（其他四个框架高 **17–62%**） | 在低档模型 Terminal-Bench 4（63 项任务）一方框架领先 5.1–6.7 个百分点 | 未在 FreeHand 论文中直接做真机实验 |
| **安全边界** | 代码不自带沙箱或批准提示，须由宿主提供隔离 | 依赖各自宿主/沙箱策略 | 物理执行安全不能靠精简提示词替代 |

## 关联页面

- [Agent 工具使用接口](../methods/agent-tool-use-interface.md) · [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)

## 参考来源

- [论文 v1 核对](../../sources/papers/freehand-arxiv-2612-02442.md) · [公开实现核对](../../sources/repos/microsoft-freehand.md)

## 推荐继续阅读

- [官方项目页](https://microsoft.github.io/FreeHand/)
