---
type: entity
project_id: tencent-teamai-cli
code: https://github.com/Tencent/teamai-cli
repository_owner: Tencent
tags: [repo, agent-skills, team-collaboration, mcp]
status: complete
updated: 2026-12-16
original:
  - ../../sources/repos/tencent-teamai-cli.md
sources:
  - ../../sources/repos/tencent-teamai-cli.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/agent-tool-use-interface.md
summary: "腾讯 TeamAI CLI 通过 Git 管理团队的智能体技能、规则及工具配置，再按作用域同步到成员工作环境。"
---

# TeamAI CLI：用 Git 分发团队智能体资源 | Git-backed Team Agent Resource Management

## 一句话定义

TeamAI CLI 把技能、规则、智能体配置和 MCP 工具定义放进团队 Git 仓库，按成员与项目环境分发。它不是模型，也不替代各客户端的权限审批。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| CLI | Command-Line Interface | 管理资源与同步的命令行入口 |
| MCP | Model Context Protocol | 智能体接入外部工具的协议 |

## 为什么重要

团队若靠聊天复制提示词或安装说明，同名技能容易跑出不同版本。把资源纳入 Git 后，可以用同一套评审、版本记录与回滚流程管理，但仍须在每个客户端确认最终交付的能力。

## 核心机制

团队仓库管理资源，成员先配置接入，再由 CLI 按作用域拉取和交付。作者把产品分为执行、上下文和改进三层；后两层标为 beta，不应把其能力等同于已经稳定交付的技能同步。

```mermaid
flowchart LR
    A["团队 Git 仓库"] --> B["成员接入与作用域"]
    B --> C["按客户端分发技能、规则和工具配置"]
    C --> D["成员会话使用配置"]
    D --> E["团队评审并更新仓库"]
    E --> A
```

## 工程实践

机器人团队可先共享离线日志分析或文档检查技能，再按项目核对哪些成员能接收。团队仓库可能包含会触发执行的 hook、MCP 配置和 postPull 脚本，所以把改动视为代码变更来审查。不要把密钥或未授权的客户记录提交到共享仓库，也不要把配置可见误当成已授权发真机指令。

以下时序是核对过的 Git 路径，省略 HTTP 交付及未启用的分支。postPull 是团队声明后才可能触发的额外步骤。

```mermaid
sequenceDiagram
    participant H as 会话启动 hook
    participant P as pull
    participant S as pullForScope
    participant C as 客户端配置
    H->>P: 请求会话启动时同步
    P->>S: 按用户和项目作用域刷新并分发
    S-->>P: 返回本次交付结果
    P->>C: 在作用域同步之外协调 hook 与 MCP 配置
    opt 声明了 postPull 且满足触发条件
        P->>P: 核对路径并执行声明的脚本
    end
```

## 局限

不同客户端支持的技能、规则、hook、模型与统计能力不同，具体看官方支持矩阵。配置分发不保证任务输出一致，不能取代凭据管理、运行隔离或真机安全联锁。本次仅核对官方文档和固定源码，没有安装、执行或接入团队仓库。

## 关联页面

- [智能体技能封装](../methods/agent-skill-packaging.md)：先定义单个技能的文件和依赖，再决定如何协作分发。
- [智能体工具接口](../methods/agent-tool-use-interface.md)：持有工具配置不等于有权调用工具。

## 参考来源

- [腾讯官方仓库](https://github.com/Tencent/teamai-cli) · [产品概览](https://github.com/Tencent/teamai-cli/blob/3d834473128114ddfc77b2b2d3b3866f1a41417b/docs/product-overview.zh-CN.md) · [固定源码归档](../../sources/repos/tencent-teamai-cli.md)

## 推荐继续阅读

先查目标客户端的功能矩阵，再读团队接入和资源分发说明，最后核对 hook 与 postPull 的审查边界。
