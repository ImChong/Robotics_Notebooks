---
type: entity
project_id: spotlight-wam
arxiv: "2612.22905"
project: https://gtk-lab-sw.github.io/SpotlightWAM/
tags: [paper, manipulation]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/spotlight-wam-arxiv-2612-22905.md
sources:
  - ../../sources/papers/spotlight-wam-arxiv-2612-22905.md
related:
  - ../concepts/world-action-models.md
  - ../tasks/manipulation.md
summary: "阶段目标可能由待移动物体切换到放置对象。距离图是输入也是训练预测目标；实际执行不必生成未来目标图，但仍要估计当前图，不能与 AuxGeoWAM 的纯训练分支混为一谈。"
---

# 用当前交互目标引导少样本操作 | Spotlight-WAM: Interaction Grounding for Few-Shot Robot Manipulation

## 一句话定义

阶段目标可能由待移动物体切换到放置对象。

## 英文缩写速查

- **SDF**（Signed Distance Field）：有符号距离图。

## 为什么重要

少示范时，瞄错物体和动作不准是两类失败，应分开诊断。

## 核心机制

阶段目标可能由待移动物体切换到放置对象。距离图是输入也是训练预测目标；实际执行不必生成未来目标图，但仍要估计当前图，不能与 AuxGeoWAM 的纯训练分支混为一谈。

```mermaid
flowchart LR
    A["任务与图像"] --> B
    B["选当前阶段目标"] --> C
    C["转为边界有符号距离图"] --> D
    D["与动作共同学习未来目标图"]
```

## 实验与评测

表 4：LIBERO 估计图 85.2%，真值图 88.0%，无引导 79.0%。§4.4 真机双臂的两阶段完全成功 33.3%→56.7%，阶段进度 51.7%→75.0%；特定留出颜色测试是另一个 10 次对照。

## 与其他工作对比

标出正确对象比只画二值掩码更有用，但标错对象仍会导致失败。作者指出 VLM 估计器增加执行延迟，一任务一示范也不表示只训练一个任务。

## 工程实践

按目标选错、目标切换延迟、像素掩码破损分别评测。

## 局限

官方仓库为预告，README 标注代码待发布；外部目标估计器增加运行开销。

## 结论

阶段目标可能由待移动物体切换到放置对象。

## 推荐继续阅读

复查§3.2–3.5、表 4–5、§4.4。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [模仿学习：核对示范和执行条件](../methods/imitation-learning.md)

- [方法入口](../concepts/world-action-models.md)
- [应用与验证](../tasks/manipulation.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.22905v1) · [作者项目页](https://gtk-lab-sw.github.io/SpotlightWAM/)
- [官方发布预告](https://github.com/GTK-LAB-SW/SpotlightWAM/tree/1a4a8a0122160ba10ba9198ca5fe15a03d4bcf3d)（仅说明及图片）
- [核查归档](../../sources/papers/spotlight-wam-arxiv-2612-22905.md)
