---
type: entity
project_id: je-motion-lab
project: https://jemolab.com/
code: https://github.com/JEBbecke/mocap-web-viewer
tags: [motion-capture, visualization, biomechanics, data-processing, independent-maintainer]
status: complete
updated: 2026-12-10
summary: "JE Motion Lab 是在浏览器本地查看和编辑 C3D 与特定机构 H5 动捕记录的工具。"
related:
  - ./mocap-retarget.md
  - ./low-cost-mocap.md
sources:
  - ../../sources/repos/je-motion-lab.md
original: ../../sources/repos/je-motion-lab.md
---

# JE Motion Lab

## 一句话定义

JE Motion Lab（`JEBbecke/mocap-web-viewer`）是纯浏览器端本地运行的生物力学动作捕捉查看与编辑器，支持 C3D 与机构 H5 文件导入、3D 标记点检查、信号时间轴对比、裁剪与兼容导出。

**JE Motion Lab** 是面向生物力学研究的浏览器动捕查看和编辑工具，可同步检查三维 marker、时间轴和信号，并导出处理后的记录。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MoCap | Motion Capture | 动作捕捉 |
| GRF | Ground Reaction Force | 地面反作用力 |
| COP | Centre of Pressure | 压力中心 |
| HDF5 | Hierarchical Data Format 5 | 层级数据文件格式 |

## 为什么重要与核心原理：工作流程

```mermaid
flowchart TD
    A["本地 C3D / H5 文件"] --> B["Worker 选择导入器并解析"]
    B --> C["统一运动数据"]
    C --> D["三维场景与同步信号"]
    C --> E["事件、标签和裁剪"]
    E --> F["兼容性检查与文件导出"]
    D --> G["PNG / WebM 导出"]
```

浏览器中可播放、逐帧检查 marker 和力平台信号，编辑事件及标签、删除完整 marker 轨迹或裁剪试验，再导出 C3D 或机构 H5；跨格式转换会提示变化与遗漏。连接线是显示预设，并非推断出的解剖骨架。

## 工程实践与局限

- 仓库由 GitHub 用户 [JEBbecke](https://github.com/JEBbecke/mocap-web-viewer) 维护，机构归类为独立维护者。

- 文件和测量数据在浏览器本地处理；应用加载和成功导入会发送仅含事件类型的匿名统计，网络基础设施仍可见常规请求信息。
- H5 仅支持项目规定的当前机构 schema，并非任意 HDF5；部分 C3D Rotation 扩展只支持部分导入，旋转记录会被省略并提示。
- 采样率遵循源文件元数据，不自动修正或重采样；导出前应核对单位、时钟与兼容性提示。没有通用轨迹编辑、滤波或自动步态事件检测。
- 源码公开，但采用 **PolyForm Noncommercial 1.0.0**，商业使用需另行授权；统计后端不在仓库中。Releases 可下载源码包，v0.6.0 未见额外二进制附件。

## 源码运行时序图

依据 `JEBbecke/mocap-web-viewer` `README.md` 与 `scripts/reference-export.py`（以及 `src/workers/import.worker.ts`、`src/viewer/Viewer3D.tsx` 架构记录），展示浏览器零上传加载解析与三维同步回放路径。

```mermaid
sequenceDiagram
  autonumber
  participant User as "浏览器用户 (React App)"
  participant Worker as "import.worker.ts (Web Worker + h5wasm)"
  participant Viewer as "Viewer3D.tsx (Three.js) & uPlot"
  participant Export as "C3D/H5 导出器 & PNG/WebM"
  User->>Worker: 选择本地 C3D / H5 文件 (文件不上传服务器)
  Worker->>Worker: 依据格式解析标记点坐标、模拟信号与时间轴事件
  Worker-->>Viewer: 返回标准化 Trial 数据并自动适配相机
  User->>Viewer: 3D 查看、重命名标签、编辑事件或裁剪区间 (Undo/Redo)
  User->>Export: 执行格式兼容性检查后导出 C3D / H5 或录制图像/视频
```

## 关联页面

- [动捕到机器人动作重定向](./mocap-retarget.md) — 检查动捕数据后，仍需单独完成机器人映射。
- [Low Cost Mocap](./low-cost-mocap.md) — 动捕采集与定位系统，可与本工具的数据检查用途区分。
- [机器人学习数据管线 · Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)：在浏览器本地对 C3D 与特定机构 H5 动捕记录进行事件标注、裁剪与格式兼容性检查。
- [Robot Motion Retargeting Workflow · 机器人动作重定向流程](../methods/robot-motion-retargeting-workflow.md)：用于动作重定向前在三维场景中同步检查人类动捕 marker 轨迹与力平台信号。

## 参考来源

- [官方仓库归档](../../sources/repos/je-motion-lab.md)

## 推荐继续阅读

- [官方 README](https://github.com/JEBbecke/mocap-web-viewer)
- [在线应用](https://app.jemolab.com/)
