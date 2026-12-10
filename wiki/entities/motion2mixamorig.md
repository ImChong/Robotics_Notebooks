---
type: entity
tags: [repo, motion-retargeting, human-motion, monocular-video, mixamo, blender, glb, gvhmr]
status: complete
updated: 2026-12-10
project_id: motion2mixamorig
code: https://github.com/MaxLiu22/Motion2MixamoRig
summary: "Motion2MixamoRig 将单人视频或照片中的动作恢复并重定向到 Mixamo 角色，提供 CLI、Blender 扩展与蒙皮 GLB 导出。"
related:
  - ./gvhmr.md
  - ./mixamo.md
  - ../concepts/motion-retargeting.md
  - ../concepts/motion-retargeting-pipeline.md
sources:
  - ../../sources/repos/motion2mixamorig.md
original: ../../sources/repos/motion2mixamorig.md
---

# Motion2MixamoRig

[Motion2MixamoRig](https://github.com/MaxLiu22/Motion2MixamoRig) 是一套开源“视频/照片→Mixamo动画”工具：给定单人全身视频或静态姿态图、Mixamo 角色文件及所需人体模型资产，运行人体动作恢复与重定向，导出蒙皮 .glb、骨架中间结果和预览视频。它把上游人体恢复和目标角色适配封装成可复用工程，不是一个新的动作估计模型。

## 一句话定义

> Motion2MixamoRig = 单人视频/照片 → 人体动作恢复 → Mixamo 骨架重定向 → 蒙皮 GLB 与预览导出。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CLI | Command-Line Interface | 命令行接口；项目提供 `m2mr` 命令 |
| GLB | GL Transmission Format Binary | 二进制 glTF 文件，可携带网格、材质与骨骼动画 |
| FBX | Filmbox | 常用于交换三维模型、骨架和动画的文件格式 |
| SMPL-X | Skinned Multi-Person Linear eXpressive | 项目人体模型资产之一；需遵循其单独许可 |
| GVHMR | Gravity-View Human Mesh Recovery | 项目依赖的人体动作恢复模型之一 |

## 为什么重要

将单目人体动作恢复（如 GVHMR/HaMeR）与 Mixamo 角色骨骼重定向封装为同一套 `m2mr` CLI 与 Blender 扩展管线，便于快速产出现成蒙皮 `.glb` 资产并在保留骨架缓存的前提下复用到多种角色。

## 核心原理：流程与接口

```mermaid
flowchart LR
  A[视频 / 照片] --> B[人体动作恢复]
  B --> C[骨架序列]
  C --> D[Mixamo 重定向]
  E[Mixamo 目标 FBX] --> D
  D --> F[GLB / 预览视频]
```

仓库提供 m2mr doctor、m2mr run 和 Blender 4.2+ 扩展。CLI 支持视频、静态图片、角色 rig 和 skeleton 复用参数；推理后可保留 skeleton，以便换角色时避免重复提取动作。项目 README 指出需要下载 GVHMR 等模型权重，故不应将整个流水线简化为“仅运行 GVHMR”。

## 工程实践与许可注意

首次运行需下载约 5 GB 权重；推理速度受硬件、视频长度和是否复用 skeleton 影响。用户需自行获取 Mixamo FBX 与 SMPL-X body model。仓库代码采用 Apache-2.0，但 SMPL-X 默认非商业许可及 Mixamo/上游权重各有独立条款；部署或分发前逐项确认。

## 源码运行时序图

依据 `MaxLiu22/Motion2MixamoRig` `motion2mixamorig/cli.py`（`m2mr doctor` / `m2mr run`）及 Blender 扩展 `operators/run_pipeline.py`，展示检查、人体提取、Mixamo 重定向到 `.glb` 导出的调用流。

```mermaid
sequenceDiagram
  autonumber
  participant User as "CLI (m2mr) / Blender 扩展面板"
  participant Check as "motion2mixamorig.checks"
  participant Ext as "get_extractor (默认 GVHMR ± HaMeR)"
  participant Retarget as "Mixamo 骨架重定向"
  participant Out as "GLB 与预览导出"
  User->>Check: 启动 m2mr run 前校验 SMPL-X/权重与 FBX Rig
  Check-->>User: 检查通过（或输出 [missing]/[invalid] + 失败报告）
  User->>Ext: 对单人视频/图像执行动作恢复并缓存骨架序列 (npz)
  Ext->>Retarget: 传入骨架旋转与 Mixamo 目标 FBX rig
  Retarget-->>Out: 烘焙蒙皮角色 mixamo_character.glb 与多视角预览视频
```

## 局限与风险

- 仅限单人全身镜头；多人遮挡、大幅视角切镜或缺失人体模型/权重（SMPL-X 与 GVHMR 等约 5 GB 外部资产）时无法运行，且 SMPL-X 与 Mixamo 素材各自带有非商用/平台授权限制。

## 参考来源

- [Motion2MixamoRig 官方仓库归档](../../sources/repos/motion2mixamorig.md)
- [Motion2MixamoRig 官方 GitHub 仓库](https://github.com/MaxLiu22/Motion2MixamoRig)
- [GVHMR 官方仓库](https://github.com/zju3dv/GVHMR)；[论文](https://arxiv.org/abs/2409.06662)

## 关联

- [GVHMR](./gvhmr.md)：人体运动恢复上游之一。
- [Motion Retargeting](../concepts/motion-retargeting.md) 与 [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md)：所属任务链。
- 来源：[仓库归档](../../sources/repos/motion2mixamorig.md)。
- [Robot Motion Retargeting Workflow · 机器人动作重定向流程](../methods/robot-motion-retargeting-workflow.md)：对照将单目视频恢复的人体骨架序列映射到异构目标骨骼结构并校验可行性的通用重定向流程。
- [GMR: 通用动作重定向](../methods/motion-retargeting-gmr.md)：了解面向异构机器人骨架的高效几何运动重定向算法与动画骨架适配的工程联系。

## 推荐继续阅读

- [Motion2MixamoRig 官方仓库](https://github.com/MaxLiu22/Motion2MixamoRig)
- [GVHMR 实体页](./gvhmr.md)
