---
type: entity
repository_owner: google
project_id: google-agent-executor-ax
title_en: "Agent Executor (AX)"
code: https://github.com/google/ax
tags: [repo, llm-agents, developer-tools]
status: complete
updated: 2026-12-17
original: [../../sources/repos/google-agent-executor-ax.md]
sources: [../../sources/repos/google-agent-executor-ax.md]
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ../overview/google-ai-development-toolchain-map.md
summary: "把智能体任务当作可创建、暂停、恢复的声明式工作负载，在隔离运行环境中调度。"
---

# Agent Executor (AX)：声明式沙箱任务编排

## 一句话定义

把智能体任务当作可创建、暂停、恢复的声明式工作负载，在隔离运行环境中调度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AI | Artificial Intelligence | 这里指工具服务的编码辅助或模型工作流 |
| API | Application Programming Interface | 连接应用与模型、工具或服务的接口 |
| CLI | Command-Line Interface | 终端入口，与模型本身不同 |
| MCP | Model Context Protocol | 工具连接协议，不等于自动授权 |

## 为什么重要

它在“编排与部署”环节解决的具体交接是：任务规格进入AX 建立任务，最终交付读取任务状态。选型时先判断是否需要这一步，而不是一次装全套。

## 核心机制

[作者 README](https://github.com/google/ax/blob/f334d29fed443e32c99cc85ca35a554907f40c17/README.md)中的 Quick start 中任务规格与挂起/恢复示例 给出使用入口。已核实归属为 `google`，状态为公开仓库；代码许可证 **Apache-2.0**。

```mermaid
flowchart LR
  A["任务规格"] --> B["AX 建立任务"]
  B --> C["恢复并调度沙箱工作负载"]
  C --> D["读取任务状态"]
```


## 运行时序图

按[作者的公开入口说明](https://github.com/google/ax/blob/f334d29fed443e32c99cc85ca35a554907f40c17/README.md)绘制，记录文档展示的运行链路，不表示已安装或测试。

```mermaid
sequenceDiagram
  participant O as 用户或宿主
  participant E as 入口
  participant T as 工作模块
  O->>E: 任务规格
  E->>T: AX 建立任务
  T->>T: 恢复并调度沙箱工作负载
  T-->>O: 读取任务状态
```

## 工程实践

先在本地 sandbox 验证状态恢复与数据权限；声明式隔离不替代最小权限和预算限制。

## 局限与风险

文档说明不等于在当前机器上验证了全部能力。 本次没有安装、调用付费服务或独立验证输出。

## 关联页面

- [AI 开发工具链专题](../overview/google-ai-development-toolchain-map.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方资料归档](../../sources/repos/google-agent-executor-ax.md)

## 推荐继续阅读

- [官方 README](https://github.com/google/ax/blob/f334d29fed443e32c99cc85ca35a554907f40c17/README.md)
