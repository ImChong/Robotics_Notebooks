---
type: entity
project_id: physika
code: https://github.com/voyager-so/physika
repository_owner: voyager-so
status: complete
updated: 2026-12-20
tags: [repo, software, 3d, game-development]
summary: "把 Blender 刚体场景送给独立 Jolt 进程求解，再装回 Blender 动画和缓存。"
original:
  - ../../sources/repos/physika.md
sources:
  - ../../sources/repos/physika.md
related:
  - ../methods/engineering-simulation-workflow.md
  - ../methods/robot-simulation-scene-generation.md
  - ./blender.md
---

# Physika：面向 Blender 的 Jolt 刚体与破坏烘焙 / Jolt Rigid Body and Destruction Baking for Blender

## 一句话定义

把 Blender 刚体场景送给独立 Jolt 进程求解，再装回 Blender 动画和缓存。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| DCC | Digital Content Creation | 制作和编辑场景的工具类别 |
| PC2 | Point Cache 2 | 点位置动画缓存 |
| VDB | Volumetric Database | 体积数据缓存 |

## 为什么重要

把重场景的求解与 DCC 分开，方便离线烘焙刚体破坏。它解决的是视觉资产流水线的问题，不是机器人接触精度认证。

## 核心原理

导出场景为 VSIM；外部引擎以 Jolt 求解，插件将结果装回 Blender 刚体点缓存，碎屑和尘埃还可能使用独立 PC2/VDB 缓存。搬运工程时保留外部缓存目录。

```mermaid
flowchart LR
    A["Blender 刚体和破碎设置"] --> B["导出与 Jolt 离线求解"]
    B --> C["Blender 点缓存和可选碎屑/尘埃"]
```

## 运行时序

根据公开实现和作者文档整理，未把静态核查当成运行验证。

```mermaid
sequenceDiagram
    actor U as Blender 操作者
    participant A as 烘焙插件
    participant B as Physika 子进程
    U->>A: 发起 Bake
    A->>B: 导出输入并启动引擎
    B-->>A: 返回进度和结果路径
```

## 工程实践

先核对相同场景和缓存帧范围，再分别计导出、求解与导入；比较最终位姿与穿透情况，不用烘焙速度代替仿真质量。

## 局限与风险

作者八组完成配对的刚体烘焙快 2.4–21.9 倍；最大值是 145,408 块多米诺，约 134.3 秒（3 次中位数）对 2,943.9 秒（1 次），共享 EPYC Linux 环境，计导出、求解、安装缓存，不计打开/保存和渲染。近百万块的 Blender 时间是外推，不是完成的对照。未复跑。

## 关联页面

- [工程仿真工作流](../methods/engineering-simulation-workflow.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)

## 参考来源

- [官方资料与核查记录](../../sources/repos/physika.md)

## 推荐继续阅读

- [基准协议和结果](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md)
