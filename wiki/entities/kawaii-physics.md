---
type: entity
project_id: kawaii-physics
code: https://github.com/pafuhana1213/KawaiiPhysics
repository_owner: pafuhana1213
status: complete
updated: 2026-12-20
tags: [repo, software, 3d, game-development]
summary: "在 Unreal AnimGraph 中给头发、衣物等骨骼加次级摆动；另有编辑器工具用于参数修改、巡视和测试。"
original:
  - ../../sources/repos/kawaii-physics.md
sources:
  - ../../sources/repos/kawaii-physics.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./unreal-engine-5.md
  - ./unreal-mcp.md
---

# Kawaii Physics：Unreal 骨骼次级动画与编辑器调参 / Unreal Secondary Bone Motion and Editor Tuning

## 一句话定义

在 Unreal AnimGraph 中给头发、衣物等骨骼加次级摆动；另有编辑器工具用于参数修改、巡视和测试。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| UE | Unreal Engine | 插件运行的游戏编辑器与引擎 |
| MCP | Model Context Protocol | 编辑器侧代理工具协议 |
| PIE | Play In Editor | 编辑器内运行和采样 |

## 为什么重要

把编辑器调参与发布后的动画运行分开。适用于视觉摆动，不是可用于机器人接触控制的布料或刚体动力学引擎。

## 核心原理

动画姿势与骨链进入 AnimGraph 节点，求解使用阻尼、刚度、限制、碰撞形状与外力，输出骨骼变换。工具集可经 Unreal MCP 读取或更改动画蓝图、应用预设，在 PIE 取样并检查运动；模型不参与游戏逐帧求解。

```mermaid
flowchart LR
    A["动画骨骼与环境条件"] --> B["AnimGraph 节点计算摆动和约束"]
    B --> C["输出各骨骼变换"]
```

## 运行时序

根据公开实现和作者文档整理，未把静态核查当成运行验证。

```mermaid
sequenceDiagram
    actor U as 动画制作者
    participant A as Unreal MCP 工具集
    participant B as UE 编辑器和 PIE
    U->>A: 选择目标节点并请求变更或诊断
    A->>B: 修改参数、编译或采样
    B-->>A: 返回节点设置和诊断记录
```

## 工程实践

先在单一骨链固定动作和机位，比对相同碰撞体和预设的改动前后结果；以 PIE 采样及视觉复核共同验收，不让助手的修改直接进入正式资产。

## 局限与风险

Unreal MCP 在 UE 5.8 起是实验功能，与 v1.22.1 对 UE 5.9 的插件支持不是一回事。工具的穿透采样覆盖所采骨骼和支持形状，不等于整个网格无穿透；未运行 UE 或验证特定项目的兼容性。

## 关联页面

- [智能体工具接口](../methods/agent-tool-use-interface.md)
- [动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)

## 参考来源

- [官方资料与核查记录](../../sources/repos/kawaii-physics.md)

## 推荐继续阅读

- [v1.22 公告与变更](https://github.com/pafuhana1213/KawaiiPhysics/discussions/377)
