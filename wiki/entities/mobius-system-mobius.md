---
type: entity
project_id: mobius-system-mobius
code: https://github.com/mobius-system/mobius
repository_owner: mobius-system
tags: [repo, agent-orchestration, research-automation]
status: complete
updated: 2026-12-16
original:
  - ../../sources/repos/mobius-system-mobius.md
sources:
  - ../../sources/repos/mobius-system-mobius.md
related:
  - ../concepts/coding-agent-orchestration-and-cognitive-oversight.md
  - ../methods/coding-agent-verification-loops.md
  - ./stablyai-orca.md
summary: "Mobius 是果壳智算的自托管多智能体工作台，以跨会话连接和科研黑板协调异构智能体，并可把自身源码作为改动对象。"
---

# Mobius：自托管多智能体协作工作台 | Self-Hosted Multi-Agent Workspace

## 一句话定义

Mobius 在同一个工作台中组织项目、会话、模型后端和算力节点；团队可以让不同角色的智能体共享科研进展，也能把 Mobius 自身的源码作为改造项目。它是应用层编排平台，不是新的模型、通用计算操作系统或机器人控制器。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| SSH | Secure Shell | 接入获授权的远程算力或工作站 |
| CLI | Command-Line Interface | 命令行入口；科研会话可通过相关工具读写黑板 |
| NDJSON | Newline-Delimited JSON | 黑板读取接口使用的逐行 JSON 格式 |

## 为什么重要

一个机器人复现实验通常同时需要读论文、跑仿真和分析曲线。让各角色保持独立会话，再用共同的记录同步完成条件和产物，比分配给一个不断切换上下文的会话更容易定位卡点；并行本身不保证更快或更正确。

## 核心机制

1. **临时连接**：官方说明区分只读引用和双向交流，适合临时补上下文。
2. **科研团队**：预设一个首席和若干助手，每个成员可配置模型、职责、技能和记忆范围。团队会话通过研究黑板交换状态和结果。
3. **自改项目**：初始化脚本可为管理员建立指向自身源码的项目。作者所称“自进化”包括改代码、界面和扩展，不代表会自动更新基础模型权重，也不证明每次修改都带来收益。

```mermaid
flowchart LR
    U["研究目标与验收条件"] --> C["首席会话拆分任务"]
    C --> A["不同角色及模型后端"]
    A --> B["研究黑板：结果与证据"]
    B --> C
    C --> R["汇总并独立复核"]
```

## 工程实践

可先用一个离线复现任务试点：首席冻结场景、检查点和种子；一个会话核对论文和配置，另一个在获授权的算力上生成回放与指标。黑板发布产物引用和 commit，而不是未验证的结论或凭据。将测试、发布和真机动作分开授权；有关配置边界可参照[编码智能体编排与认知监督](../concepts/coding-agent-orchestration-and-cognitive-oversight.md)和[编码智能体验证闭环](../methods/coding-agent-verification-loops.md)。

### 源码运行时序图

以下是科研黑板的普通写入与异步投递路径，不代表所有会话消息都走黑板。

```mermaid
sequenceDiagram
    participant A as 用户或科研会话
    participant R as 科研黑板路由
    participant B as 黑板服务
    participant D as 异步投递扫描
    participant E as 目标会话后端
    A->>R: 提交黑板记录
    R->>R: 校验权限和内容
    R->>B: appendBlackboardRecord
    B->>B: 追加 JSON 记录并请求扫描
    R-->>A: 返回写入结果
    D->>B: 读取记录并按合资格会话分批
    D->>E: 调用后端接口将提醒排入会话
    D->>B: 保存各会话投递结果
```

## 局限

黑板写入成功不等于已投递，投递也不等于接收方已做完任务。项目文档展示了多端与自动科研能力，本次只静态核对官方文档与源码，没有运行或测量复现成功率。公开源码采用限制商业用途的自定义许可，不应按 MIT 或 Apache-2.0 使用；接入公司生产环境前应核对许可和权限边界。

## 关联页面

- [Orca 多智能体工作区](./stablyai-orca.md)：更适合对照 Git worktree 与本地并行会话；Mobius 此页关注跨会话通信与科研黑板。
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：针对产物做测试，不把会话自述当作结果。

## 参考来源

- [官方仓库](https://github.com/mobius-system/mobius) · [官方文档](https://mobius-system.github.io/mobius/) · [许可与固定源码归档](../../sources/repos/mobius-system-mobius.md)。

## 推荐继续阅读

先看官方科研团队教程，再对照固定源码中的黑板路由和投递服务，确认需要观察的是写入、排队、执行还是验收。
