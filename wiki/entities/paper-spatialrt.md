---
type: entity
project_id: spatialrt
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-11
arxiv: "2612.14607"
project: https://spatialrt.com/
code: https://github.com/xkqin/SpatialRT
original:
  - ../../sources/papers/spatialrt.md
sources:
  - ../../sources/papers/spatialrt.md
  - ../../sources/repos/spatialrt.md
  - ../../sources/sites/spatialrt.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/robot-simulation-scene-generation.md
summary: "通过跨环境共享静态场景缓存，把物理步进与相机渲染拆开。"
---

# 解耦物理与相机渲染的具身仿真 / SpatialRT: Over 200× Acceleration for Photorealistic Embodied Simulation

## 一句话定义

通过跨环境共享静态场景缓存，把物理步进与相机渲染拆开。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| CUDA | Compute Unified Device Architecture | 这里用于在 GPU 上实现独立渲染 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 上海人工智能实验室、西北工业大学 |
| 作者或维护者 | Xukun Qin、Pingrui Zhang、Haotian Wang 等 |

通过跨环境共享静态场景缓存，把物理步进与相机渲染拆开。

## 核心原理

离线烘焙静态几何和照明到 Scene Capsule；仿真器推进动态状态，SplitSpace 从 GPU 缓存按深度合成静态场景与动态机器人、物体，生成相机观测。

```mermaid
flowchart LR
  S0["烘焙静态场景为共享缓存"] --> S1
  S1["物理端独立更新动态物体"] --> S2
  S2["CUDA 端按相机视角合成 RGBD"] --> S3
  S3["策略端消费观测"]
```

## 源码运行时序图

固定提交 [`db4454b0f`](https://github.com/xkqin/SpatialRT/tree/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a)，依据[源码入口](https://github.com/xkqin/SpatialRT/blob/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a/spatialrt/cli.py#L35-L82)静态追踪，未运行完整训练或评测。

```mermaid
sequenceDiagram
  participant C as spatialrt smoke-test
  participant B as Scene Capsule 烘焙
  participant S as SplitSpaceSensor
  participant G as CUDA 渲染
  C->>B: 构建演示场景的 RGB-D 探针和 ESDF
  C->>S: 注册动态网格并绑定相机位姿和连杆状态
  S->>G: 渲染调用在设备端构建相机
  opt 有动态几何
    G->>G: 投影和着色动态顶点并按瓦片分箱
  end
  G-->>S: 光栅化瓦片并返回 RGB-D
  S-->>C: 预热后同步计时并报告吞吐
```

## 评测与证据

论文附表 9 的两项 RTX 4090 测试条件不同：

| 场景 | 分辨率 | 并行环境 | 渲染 FPS |
|---|---|---:|---:|
| 静态加 ESDF | 80 × 80 | 65,535 | 1,007,072 |
| 带 11 个连杆的机器人 | 128 × 128 | 8,192 | 405,913 |

这是作者报告的渲染吞吐，不是物理步进频率或端到端训练速度。两行也不是只改变连杆数量的消融。

## 工程实践

[README](https://github.com/xkqin/SpatialRT/blob/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a/README.md) 将公开源码称为首版 v0.1.0，[版本文件](https://github.com/xkqin/SpatialRT/blob/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a/spatialrt/version.py) 也标记为 0.1.0；截至 2026-12-11，[GitHub Releases](https://github.com/xkqin/SpatialRT/releases) 未列正式发布，未核实同名 Git 标签。仓库代码为 [Apache-2.0](https://github.com/xkqin/SpatialRT/blob/db4454b0f568308ca4ecc3bc36ad6dcdfb256e5a/LICENSE)，不从代码许可推定外部资产许可。

官方源码提供 CUDA 核心、烘焙组件及适配器。先用 `smoke-test` 确认缓存和图像接口，再用相同物理步长、分辨率和相机数比较端到端训练。

## 局限与风险

共享缓存利好许多环境复用同一静态场景的条件，不等于任意场景、任意 GPU 或实际训练都能提速 200 倍。每步改变背景照明、连续软体和精细镜面光学也超出该缓存方案的主要适用范围。

## 关联页面

- [方法入口：robot-simulation-integration](../methods/robot-simulation-integration.md)
- [交叉阅读：robot-simulation-scene-generation](../methods/robot-simulation-scene-generation.md)

## 参考来源

- [论文原文归档](../../sources/papers/spatialrt.md)
- [官方发布材料](../../sources/repos/spatialrt.md)
- [官方项目入口](../../sources/sites/spatialrt.md)

## 推荐继续阅读

- [SpatialRT: Over 200× Acceleration for Photorealistic Embodied Simulation（arXiv HTML）](https://arxiv.org/html/2612.14607v1)
