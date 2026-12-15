---
type: entity
project_id: redocly-redoc
project: https://redocly.com/docs/redoc
code: https://github.com/Redocly/redoc
repository_owner: Redocly
tags: [repo, openapi, api-documentation]
status: complete
updated: 2026-12-15
original:
  - ../../sources/repos/redocly-redoc.md
sources:
  - ../../sources/repos/redocly-redoc.md
related:
  - ../methods/robot-software-integration.md
  - ../methods/agent-tool-use-interface.md
summary: "Redoc CE 将 API 描述渲染成可检索的参考文档；在机器人系统中适用于上层 HTTP 接口说明，而非实时控制。"
---

# Redoc CE：从 API 规范生成参考文档 | API Reference Documentation from OpenAPI

## 一句话定义

Redoc Community Edition 将 OpenAPI 等接口描述渲染成可浏览的参考文档，默认三栏分别提供导航搜索、接口正文和请求响应示例。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| API | Application Programming Interface | 服务对接方调用的接口 |
| CE | Community Edition | 此处指 MIT 许可的社区版 |
| OAS | OpenAPI Specification | 描述 HTTP API 的合同 |

## 为什么重要

机器人任务服务经常存在文档和代码分离的问题。用同一份规范生成文档，可以把任务提交、查询、取消的参数、响应和错误示例集中起来；文档版本可随接口版本一起发布，但不会自动检测运行中的服务是否遵守合同。

## 核心原理

Redoc 可在网页加载规范，或作为 React 组件接收 URL 或描述对象。Redoc 3.x 的官方 README 同时列出 OpenAPI、AsyncAPI 和 GraphQL；不能据此假定旧版支持范围相同。在固定源码快照中，规范解析及可选打包后，再根据规范类型由适配器构建文档条目与数据，最后渲染。独立 HTML 交付也可用 Redocly CLI 的 `build-docs`，CLI 与渲染器是两个工具。

```mermaid
flowchart LR
    A["API 规范与示例"] --> B["解析及可选打包"]
    B --> C["适配为文档条目"]
    C --> D["导航、接口正文与示例"]
    D --> E["静态发布或嵌入应用"]
```

## 工程实践

- 在上层任务 API 上，把请求 ID、状态转移、取消语义、超时和错误响应写入规范，再分别用规范 lint 和接口契约测试检查。对外部署前检查示例与描述中没有凭证或内部地址。
- 文档和生成工具都锁版本；如果线上规范由多个文件组成，先验证引用可解析，再检验静态页是否正确显示鉴权、错误码和示例。对接 ROS 2 的 QoS 与实时控制时序仍要用独立文档和测试。
- **源码时序（静态核对）**：跟踪网页版 `init` 主路径，省略 SSR 与加载失败分支。

```mermaid
sequenceDiagram
    participant H as 页面或宿主组件
    participant R as RedocStandalone
    participant S as resolveSpec
    participant A as buildItems
    participant V as RedoclyApiDocsStandalone
    H->>R: standalone init 或 React 挂载
    R->>S: 解析 spec 或 specUrl
    S-->>R: 规范类型及解析结果
    R->>A: 按类型构建条目与数据
    A-->>R: items 和 store
    R->>V: 渲染参考文档
```

## 局限

能渲染规范不等于接口已通过测试，也不替代鉴权、访问控制、ROS 2 接口或安全联锁。只核查社区版官方文档与固定源码，未在此运行构建或浏览器测试。

## 关联页面

- [机器人软件集成](../methods/robot-software-integration.md)：说明任务服务与实时控制的职责边界。
- [智能体工具接口](../methods/agent-tool-use-interface.md)：工具参数说明和实际的执行授权是两回事。

## 参考来源

- [官方仓库](https://github.com/Redocly/redoc) · [Redoc CE 3.x 文档](https://redocly.com/docs/redoc) · [build-docs](https://redocly.com/docs/cli/commands/build-docs/) · [固定源码归档](../../sources/repos/redocly-redoc.md)

## 推荐继续阅读

先看官方文档的部署方式，再沿固定源码的 `standalone.tsx`、`RedocStandalone.tsx` 和 `adapters/build.ts` 查看输入规范如何变成页面。
