---
type: entity
project_id: polarization-3d-imaging-review
project: https://doi.org/10.3788/AI.2025.20007
tags: [paper, survey, polarization, 3d-reconstruction]
status: draft
updated: 2026-12-15
venue: "Advanced Imaging 3(3), 032003 (2026)"
summary: "偏振三维成像综述的 DOI 入口；题录已核对，正文暂未取得。"
original: ../../sources/papers/polarization-3d-imaging-doi-2025-20007.md
sources:
  - ../../sources/papers/polarization-3d-imaging-doi-2025-20007.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
---

# 偏振三维成像：原理、应用与挑战 | Polarization 3D imaging: principles, applications, and challenges

## 一句话定义

Qianqian Liu、Jongchan Park、Pingli Han 等发表于 *Advanced Imaging* 的偏振三维成像综述，DOI 为 10.3788/AI.2025.20007。

## 英文缩写速查

| 缩写 | 英文全称 | 读前提示 |
|---|---|---|
| AoLP | Angle of Linear Polarization | 线偏振方向，通常按 180° 周期解释 |
| DoLP | Degree of Linear Polarization | 线偏振成分所占比例，不直接等于深度 |

## 为什么重要

对有些表面，强度图不足以约束几何；偏振能补充反射和表面朝向的线索。下图只给出一般阅读框架，不归为论文验证结果。

## 核心原理（读前背景）

```mermaid
flowchart LR
  A["多偏振方向观测"] --> B["估计线偏振角与度"]
  B --> C["用反射假设推断候选法线"]
  C --> D["额外约束消歧与恢复几何"]
```

读原文时应区分偏振给出的法线线索与有尺度的深度测量。法线不自动产生无歧义且有绝对尺度的深度，还需要额外的几何约束或测量。

## 工程实践（读前核对）

若用偏振辅助机器人三维重建，先用已知几何区分法线角误差与米制深度误差；再单独改变材质和照明，检查消歧假设是否失效。这是通用验证建议，不是该综述的实验协议。

## 评测与对比（相关阅读，非本综述结论）

[Ge 等的单目偏振重建实验](https://www.mdpi.com/2076-3417/16/21/10851)把 180° 方位歧义作为独立问题。与基于图像视差的重建相比，这一路线比较的首先是法线方向和消歧准确性；两者的深度指标只有在尺度、真值和场景对齐后才可横比。本综述的具体对比表仍待全文核验。

## 局限与风险

本次只核实 DOI 登记、作者与卷期页码。期刊 HTML 未能取得，未核对文章方法分类、图表、实验或原文对应用的判断。不把上述领域背景归因于作者。

## 结论

现阶段保留可核对的题录和 DOI；取得正文前，不提炼作者的结论。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)

## 参考来源

- [期刊 DOI](https://doi.org/10.3788/AI.2025.20007)
- [题录与核查记录](../../sources/papers/polarization-3d-imaging-doi-2025-20007.md)

## 推荐继续阅读

取得正文后，优先核对偏振测量模型、消歧所需的假设以及不同材料和光照条件下的限制。
