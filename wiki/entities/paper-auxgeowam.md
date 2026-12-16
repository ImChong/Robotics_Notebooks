---
type: entity
project_id: auxgeowam
arxiv: "2612.21728"
tags: [paper, manipulation]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/auxgeowam-arxiv-2612-21728.md
sources:
  - ../../sources/papers/auxgeowam-arxiv-2612-21728.md
related:
  - ../concepts/world-action-models.md
  - ../tasks/manipulation.md
summary: "视频特征通过不对称注意力提供给几何支路，视频与动作流反向读不到几何 token。推理删除支路及专用投影，不新增深度或点图输入。仿真真值深度与真机两阶段采集协议分开。"
---

# 用辅助几何去噪训练世界动作模型 | AuxGeoWAM: Auxiliary Geometry Denoising for World Action Models

## 一句话定义

视频特征通过不对称注意力提供给几何支路，视频与动作流反向读不到几何 token。

## 英文缩写速查

- **DiT**（Diffusion Transformer）：去噪网络。

## 为什么重要

夹爪、目标物和落点间几厘米的偏差，可能在 RGB 外观上不明显。

## 核心机制

视频特征通过不对称注意力提供给几何支路，视频与动作流反向读不到几何 token。推理删除支路及专用投影，不新增深度或点图输入。仿真真值深度与真机两阶段采集协议分开。

```mermaid
flowchart LR
    A["真值深度与相机参数"] --> B
    B["当前和未来 XYZ 点图"] --> C
    C["独立 Geometry DiT 去噪"] --> D
    D["几何损失更新视觉特征"]
```

## 实验与评测

表 2：LIBERO 99.25%，RoboTwin 2.0 93.17%；相比同骨干 Fast-WAM-Joint 分别 +0.75、+2.57 个百分点。表 3 中 LIBERO-Plus 无再适配 +6.35 点；图 5 四个真机任务 60/80，对 π0.5 的 42/80。

## 与其他工作对比

与显式读取几何 token 的策略不同，几何在这里是训练监督而非部署观测。仿真点图的质量来自真值深度；附录 A.4 的估计深度误差不等于换任何估计器都会失败。

## 工程实践

复用原部署接口；用单独的姿态扰动与纹理扰动集检查几何监督是否有价值。

## 局限

数值来自原论文所测任务；未确认公开训练代码。

## 结论

视频特征通过不对称注意力提供给几何支路，视频与动作流反向读不到几何 token。

## 推荐继续阅读

复查§2.3–2.4、表 2–4、图 5 和附录 B。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [模仿学习：核对示范和执行条件](../methods/imitation-learning.md)

- [方法入口](../concepts/world-action-models.md)
- [应用与验证](../tasks/manipulation.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.21728v1)
- [核查归档](../../sources/papers/auxgeowam-arxiv-2612-21728.md)
