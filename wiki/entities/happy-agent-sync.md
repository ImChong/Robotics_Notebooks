---
type: entity
title: "Happy：编码代理会话跨设备同步"
status: complete
updated: 2026-12-01
project_id: happy-agent-sync
project: https://happy.engineering/
code: https://github.com/slopus/happy
tags: [coding-agent, agent-harness, mobile, encrypted-sync]
summary: "Happy 将宿主机上的编码代理会话同步到移动或桌面客户端；主仓的原 CLI、移动端与会话服务和另仓桌面运行时分工不同。"
sources:
  - ../../sources/repos/slopus-happy.md
original:
  - ../../sources/repos/slopus-happy.md
---

# Happy：编码代理会话跨设备同步

*Happy Engineering: Cross-device Coding Agent Sessions*

## 一句话定义

Happy 让机器本地运行的编码代理会话可在配对客户端继续查看、交互；会话内容的加密同步和桌面多模型协作是不同功能路径。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CLI | Command Line Interface | 原版 Claude Code / Codex 入口 |
| E2EE | End-to-End Encryption | 指端点之间的会话内容同步 |
| ACP | Agent Client Protocol | 官方多模型工作流列出的代理接入接口 |
| TUI | Terminal User Interface | 本地终端交互界面 |

## 为什么重要

固定开发宿主可保留代理与项目文件，移动端用于查看、接续和处理待确认操作。多人协作时，还要独立界定谁能读会话或改变代理任务，不能把远程可见当作仅只读。

## 核心原理

主仓含原 CLI、移动端及会话服务，桌面端与它使用的 Happy Agent 运行时在独立仓库。README 将跨模型会话和团队功能引向桌面端与 Happy Harness；原 CLI 的推荐入口只列 Claude Code 和 Codex。

```mermaid
flowchart LR
  host["开发宿主 · 项目与代理"] --> endpoint["原 CLI 会话客户端"]
  endpoint --> sync["会话服务 · 同步密文"]
  sync --> paired["配对客户端 · 解密与交互"]
  paired --> sync
  sync --> endpoint
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant T as happy codex
  participant R as runCodex
  participant A as ApiSessionClient
  participant S as 会话服务
  T->>T: 帐号与宿主初始化，确保 daemon 运行
  T->>R: 传入会话凭据并启动 Codex
  R->>S: 获取、创建或复连会话
  R->>A: 注册会话消息处理
  A->>S: 客户端封装并同步加密内容
  S-->>A: 推送会话更新
  A-->>R: 解密收到的有效用户消息
```

这是主仓原 CLI 的 Codex 路径，不包含另仓桌面运行时或可选语音。

## 工程实践

先用隔离的测试项目确认端点是谁、同事的会话权限和上线审批。远端客户端可接续软件开发，但机器访问、部署和真实机器动作仍应要求人工确认，不能让代理输出直接变成执行指令。

## 局限与风险

- 主仓根许可 MIT；其作用是包装与同步，上游模型帐号、订阅条款与用量仍独立。
- 隐私政策区分加密内容和未加密的会话标识、时间戳等元数据。应用使用分析可在设置中关闭；可选语音会将音频和会话上下文交给外部服务，不属于加密会话同步边界。
- 本次核读没有做登录、手机同步、多人权限或语音实测。

## 关联页面

- [编码代理验证闭环](../methods/coding-agent-verification-loops.md)
- [智能体工具接口](../methods/agent-tool-use-interface.md)
- [Orca](./stablyai-orca.md)

## 参考来源

- [官方仓库核读、隐私政策与源码入口](../../sources/repos/slopus-happy.md)

## 推荐继续阅读

- [Happy 官方文档](https://happy.engineering/welcome/)
