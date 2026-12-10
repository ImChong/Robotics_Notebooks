---
type: entity
project_id: obscura-browser
project: https://www.obscura.sh/
code: https://github.com/h4ckf0r0day/obscura
tags: [obscura-project, agent, developer-tools, browser, rust]
status: complete
updated: 2026-11-30
summary: "Obscura 是 Rust 实现的无头浏览器，为获准网页的 Agent 读取、DOM 测试和渲染提供 CLI、CDP、MCP 与库接口。"
original:
  - ../../sources/repos/obscura-browser.md
sources:
  - ../../sources/repos/obscura-browser.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
  - ./agent-reach.md
---
# Obscura: Headless Browser for AI Agents · Rust 无头浏览器

## 一句话定义

**Obscura** 是供 AI Agent 和自动化程序读取、测试与渲染获准网页的 Rust 无头浏览器，支持用 CDP 接入部分现有客户端，不需要启动 Chromium。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CDP | Chrome DevTools Protocol | 浏览器调试与自动化的 WebSocket 协议 |
| DOM | Document Object Model | 页面结构与脚本操作共享的对象树 |
| MCP | Model Context Protocol | Agent 可对接的工具接口 |
| CLI | Command-Line Interface | 适合脚本调用的本地入口 |
| CSS | Cascading Style Sheets | 原生布局与绘制所读的样式规则 |

## 为什么重要

[Agent 工具接口](../methods/agent-tool-use-interface.md) 与网页运行时是不同层。轻量页面读数、截图和回归可以尝试替换运行时；对于复杂三维查看器、操作台或认证流程，则要先用 [编码 Agent 验证闭环](../methods/coding-agent-verification-loops.md) 检查所需 API 和页面行为。

## 核心信息

| 条目 | 内容 |
|---|---|
| 机构 | 开源项目维护团队（Obscura Project） |
| 官方入口 | [仓库](https://github.com/h4ckf0r0day/obscura) · [官网](https://www.obscura.sh/) · [文档](https://docs.obscura.sh/) |
| 许可 | 取样仓库根 LICENSE 为 Apache-2.0；不延伸为托管服务条款 |
| 核对口径 | 主分支 `5ebbec7b` 静态核查；未对并发或启动性能独立实测 |

## 核心原理

- CDP 层处理连接、会话和域方法；页面层驱动导航与生命周期，网络层获取资源，DOM 层解析页面，JavaScript 层经 `deno_core` 接入 V8。共享协议不代表共用浏览器内核。
- 渲染层在共享 DOM 与计算样式上做布局、文字排版及 CPU 绘制；页面侧准备资源并负责捕获，CDP 映射到截图、录屏帧和 PDF。看见 DOM 不等于绘制结果与 Chromium 逐像素一致。
- MCP、CLI 和 Rust 库提供不同入口；托管的会话服务是另一交付范围。会话状态隔离不等于已经建立了操作系统或租户安全边界。

```mermaid
flowchart LR
    A["Agent / 自动化客户端"] --> I["CLI、CDP 或 MCP"]
    I --> B["页面导航与生命周期"]
    B --> N["网络与资源"]
    B --> D["DOM 与脚本运行时"]
    D --> R["原生布局和绘制"]
    R --> O["截图或 PDF"]
    D --> E["结构化页面内容"]
```

## 工程实践

核对 `obscura-cdp` 的 `server.rs`、`dispatch.rs`、`domains/page.rs` 与 `obscura-browser/src/page.rs`。用于自有或获准网页时，先用小样本夹具比较标题、文本、关键 DOM、截图和错误路径；涉及三维模型的任务另测 Web API 和渲染，不把浏览器协议握手视为全功能通过。

## 源码运行时序图

下图是公开源码中的正常导航链路，不代表编译运行结果：

```mermaid
sequenceDiagram
    participant C as CDP 客户端
    participant S as 会话与方法派发
    participant P as Page 生命周期
    participant N as 网络层
    participant J as DOM 与 V8
    C->>S: Page.navigate
    S->>P: 将请求交给当前页面
    P->>N: 获取获准的页面资源
    N-->>P: 返回内容
    P->>J: 解析 DOM 并执行页面脚本
    P-->>S: 导航与生命周期事件
    S-->>C: 返回响应与事件
```

## 局限与风险

- Playwright 的 `connectOverCDP` 不等于所有命令、浏览器接口和复杂页面都等价。部署前固定版本并验证必要接口，保留标准浏览器对照。
- 官网的启动时间和内存数字不能当作自己的并发容量。应按页面负载、进程与会话数量实测耗时分位、资源占用和失败率。
- 不把本地 CDP/MCP 端点裸露到公网。对不同任务隔离状态、凭证与网络权限，遵守站点授权和数据使用边界。

## 关联页面

- [Agent 工具接口](../methods/agent-tool-use-interface.md) · [编码 Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [Agent Reach](agent-reach.md)：多来源内容读取工具，不是同一浏览器引擎。

## 参考来源

- [Obscura 官方源码、体系和许可归档](../../sources/repos/obscura-browser.md)

## 推荐继续阅读

- [官方架构说明](https://github.com/h4ckf0r0day/obscura/blob/5ebbec7b25d6ec52fb3f2114b37d4ac6b061d876/docs/Architecture-overview.md)
