---
type: entity
project_id: humanoit
code: https://github.com/azakhary/humanoit
repository_owner: azakhary
status: complete
updated: 2026-12-20
tags: [repo, software, 3d, game-development]
summary: "在浏览器编辑角色形体、头发、衣物和动画，通过本地 MCP 把部分编辑操作交给代理。"
original:
  - ../../sources/repos/humanoit.md
sources:
  - ../../sources/repos/humanoit.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./metahuman.md
---

# Humanoit：带本地 MCP 的浏览器数字人编辑器 / Browser Character Editor with Local MCP

## 一句话定义

在浏览器编辑角色形体、头发、衣物和动画，通过本地 MCP 把部分编辑操作交给代理。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MCP | Model Context Protocol | 受限编辑工具的调用协议 |
| GLB | Binary glTF | 网格、骨骼或动画的二进制交换格式 |
| OBJ | Wavefront Object File | 导出的静态几何格式 |

## 为什么重要

适合制作浏览器演示或艺术角色，而不是 Epic MetaHuman 的开源实现，也不是机器人 URDF 或动力学资产生成器。

## 核心原理

浏览器编辑器负责网格、发束、纸样/缝合和姿态；可导出可编辑项目或 GLB/OBJ。MCP 客户端经本机 stdio 桥接与配对浏览器通信，编辑器按权限分派指令；默认只读检查，控制要授权，保存仍由用户决定。

```mermaid
flowchart LR
    A["角色参数与授权素材"] --> B["浏览器造型、绑定与预览"]
    B --> C["编辑项目或 GLB 输出"]
```

## 运行时序

根据公开实现和作者文档整理，未把静态核查当成运行验证。

```mermaid
sequenceDiagram
    actor U as MCP 客户端
    participant A as 本地桥接
    participant B as 浏览器编辑器
    U->>A: 发起已定义的工具调用
    A->>B: 把配对会话调用送给编辑器
    B-->>A: 按权限执行并返回结果
```

## 工程实践

先用许可明确的单个角色核对项目重开和 GLB 骨骼/动画，再启用 MCP 只读检查；编辑控制按项目和会话单独批准。

## 局限与风险

MIT 覆盖项目原始代码/文档与许可清单明确列出的贴图，不覆盖所有角色包和第三方素材。完整自托管体验可能还需要外部角色包；碰到私有资产和非商业素材，分别核对使用条件。未运行编辑器。

## 关联页面

- [智能体工具接口](../methods/agent-tool-use-interface.md)
- [动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)

## 参考来源

- [官方资料与核查记录](../../sources/repos/humanoit.md)

## 推荐继续阅读

- [浏览器和 MCP](https://github.com/azakhary/humanoit/blob/main/docs/browser-and-mcp.md)
