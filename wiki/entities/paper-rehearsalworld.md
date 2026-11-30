---
type: entity
project_id: rehearsalworld
arxiv: "2611.34288"
tags: [paper, robotics, tongji, huawei, zju]
status: complete
updated: 2026-11-30
summary: "先获得满足物体结构、抓持记忆和接触约束的 3D 交互轨迹，再把其投影用作 2D 视频生成条件。"
original:
  - ../../sources/papers/rehearsalworld_arxiv_2611_34288.md
sources:
  - ../../sources/papers/rehearsalworld_arxiv_2611_34288.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ./paper-worldphy.md
  - ../../roadmap/depth-wam.md
---

# 先排演三维交互，再生成视频 / Rehearse in 3D, Render in 2D: Physically Consistent and Editable Robot World Models

## 一句话定义

先获得满足物体结构、抓持记忆和接触约束的 3D 交互轨迹，再把其投影用作 2D 视频生成条件。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB-D | Red Green Blue and Depth | 彩色与深度 |
| ICR | Interaction-Consistent Rehearsal | 交互一致排演 |
| RAVG | Rehearsal-Aligned Video Generation | 排演对齐视频生成 |
| FVD | Fréchet Video Distance | 视频分布距离 |

## 核心信息

- **作者／机构：** Guangyu Liu 等；同济大学、华为与浙江大学
- **提交／版本：** 11 月 25 日；[arXiv:2611.34288v1](https://arxiv.org/abs/2611.34288v1)
- **公开实现：** 未核实本文专用可运行实现。

## 为什么重要

自由点逐帧回归可生成视觉合理的运动，却不能保证部件、约束与抓持一致。

## 核心原理

1. 点流模型提议未来位移；依响应把对象点分组，对背景和不同运动结构分开处理。
2. 持续抓持记忆保留抓取时刻的相对关系，接触结构细化器再修正不一致。
3. 投影成时序条件微调视频生成器；把物性编辑与渲染视角编辑分离。

## 流程总览

```mermaid
flowchart LR
  A["RGB-D 与动作"] --> B
  B["3D 点流先验"] --> C
  C["组结构和抓持接触修正"] --> D
  D["时序投影"] --> E
  E["条件视频合成"]
```

## 源码运行时序图

不适用。未核实本文专用可运行实现。

## 实验与评测

在 1,200 段留出 DROID 序列上，相比 PointWorld，三类对象的夹爪相对偏移由 112.5/49.1/76.1 mm 降至 18.2/10.5/12.1 mm。匹配视频基线 PSNR 21.95→23.92 dB、FVD 215→149。两类指标都不直接衡量策略执行。

## 结论

先获得满足物体结构、抓持记忆和接触约束的 3D 交互轨迹，再把其投影用作 2D 视频生成条件。

- 记录抓取相对位移和接触保持，用重投影或视频指标作补充，不拿 PSNR 代替动力学验证。
- WorldPhy 从视频检测物理违规；RehearsalWorld 在三维排演阶段直接约束对象结构和接触关系。
- 主要测试抓取，不代表扳动、滑动等所有接触。材质编辑是定性展示，参数不是标定刚度；关节对象的轴和限位也没有由该层显式识别。

## 与其他工作对比

- [WorldPhy](paper-worldphy.md)：WorldPhy 从视频检测物理违规；RehearsalWorld 在三维排演阶段直接约束对象结构和接触关系。

## 工程实践

记录抓取相对位移和接触保持，用重投影或视频指标作补充，不拿 PSNR 代替动力学验证。

## 局限与风险

主要测试抓取，不代表扳动、滑动等所有接触。材质编辑是定性展示，参数不是标定刚度；关节对象的轴和限位也没有由该层显式识别。

## 关联页面

- [方法背景](../methods/generative-world-models.md)
- [相关任务](../tasks/manipulation.md)
- [学习路线 Stage 4](../../roadmap/depth-wam.md)

## 参考来源

- [原文核验与版本归档](../../sources/papers/rehearsalworld_arxiv_2611_34288.md)


## 推荐继续阅读

- [原文入口](https://arxiv.org/abs/2611.34288v1) · [PDF](https://arxiv.org/pdf/2611.34288v1) · [HTML](https://arxiv.org/html/2611.34288v1)
