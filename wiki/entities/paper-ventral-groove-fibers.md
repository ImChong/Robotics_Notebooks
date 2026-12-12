---
type: entity
project_id: ventral-groove-fibers
doi: "10.1126/sciadv.aeh5116"
venue: "Science Advances"
tags: [paper, soft-robotics, pneumatic, materials, nus]
status: complete
updated: 2026-10-29
related:
  - ../tasks/manipulation.md
  - paper-deimel-compliant-underactuated-robotic-hand.md
  - paper-hapmorph-pneumatic-haptic-render.md
sources:
  - ../../sources/papers/ventral_groove_fibers_aeh5116.md
summary: "仿生腹沟纤维将微沟槽展开与弹性膨胀结合，用低压气动形变支持柔顺抓取和响应式织物。"
original:
  - ../../sources/papers/last500-20261212-rank-672.md
---

# 仿生腹沟纤维：体积可编程气动驱动

## 一句话定义

仿生腹沟纤维通过微沟槽展开与弹性膨胀耦合，实现低压下可逆的截面积变化，用于气动抓取与响应式织物。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| NUS | National University of Singapore | 新加坡国立大学 |
| SUTD | Singapore University of Technology and Design | 新加坡科技设计大学 |
| kPa | kilopascal | 压力单位，千帕 |

## 为什么重要

腹沟纤维先展开微褶再弹性膨胀；图 5 在夹爪间距处于微褶展开范围时观察到近线性的气压与夹力关系，与普通弹性管形成对照。

## 核心原理

腹沟纤维先展开微褶再弹性膨胀；图 5 在夹爪间距处于微褶展开范围时观察到近线性的气压与夹力关系，与普通弹性管形成对照。

## 工程实践

气源和控制仍用外部元件；夹持示范是台架或模拟组织，不是临床可用性或穿戴安全认证。

## 局限与风险

气源和控制仍用外部元件；夹持示范是台架或模拟组织，不是临床可用性或穿戴安全认证。

## 核心信息

| 字段 | 内容 |
|------|------|
| 论文 | Bioinspired ventral-groove fibers for volume-programmable pneumatic actuation |
| 机构 | 新加坡国立大学；新加坡科技设计大学 |
| 来源 | Science Advances，2026-10-23；[DOI](https://doi.org/10.1126/sciadv.aeh5116) |
| 状态 | 已核对 Science Advances 公开全文；本页记录台架条件 |

## 机制概览

以下概念图仅依据论文摘要，**不是通读全文后的完整实验流程图**。

```mermaid
flowchart TD
  structure["腹沟微结构纤维"] --> inflate["低压充气"]
  inflate --> unfold["微沟槽展开"]
  inflate --> elastic["弹性膨胀"]
  unfold --> expansion["可逆截面积扩张"]
  elastic --> expansion
  expansion --> textile["响应式纺织品示范"]
  expansion --> grasp["柔顺抓取示范"]
```

## 摘要报告的结果

- 约 **0.8 kPa** 下实现约 **400 倍可逆面积扩张**；这是面积比，不是直径或长度比。
- 纤维直径从约 **100 μm 到厘米级**，长度可达数十米；漂浮服装示范使用 **20 米**纤维。
- 抓取示范包括抗干扰、高精度抓取，以及对神经样细丝和香灰锥的柔顺处理；摘要还报告开环操作。

## 与其他工作对比

- **对 [Deimel & Brock 顺应性欠驱动手](./paper-deimel-compliant-underactuated-robotic-hand.md)：** 后者以少量气动执行器配合机械耦合实现接触自适应抓取，是柔性气动手的经典路线；腹沟纤维把气动形变下沉到纤维材料结构，以微沟槽展开获得低压大面积扩张。
- **对 [HapMorph](./paper-hapmorph-pneumatic-haptic-render.md)：** HapMorph 用拮抗式织物气动执行器在可穿戴形态下渲染尺寸与刚度，面向触觉反馈；腹沟纤维的织物示范面向响应式服装与抓取，二者同属织物 / 纤维气动驱动，但目标与指标不同。
- 实测量仅对应论文的样品和夹具，不能据此给其他化学材质或任意尺度纤维排名。

## 结论

这项研究展示了以纤维结构形变实现低压气动驱动的潜力，但目前本页只依据摘要。

- 将面积扩张与直径扩张区分，避免误读 400 倍指标。
- 织物与抓取是不同示范，不能将单项指标直接推广到所有构型。
- 抓取控制精度、响应速度、寿命和负载等工程指标需结合全文确认。
- 摘要中的开环示范不能证明所有任务均无需反馈。

## 源码运行时序图

不适用：目前未核实到可运行的官方源码，不能据此判断是否开源。

## 参考来源

- [论文资料归档及摘要](../../sources/papers/ventral_groove_fibers_aeh5116.md)

## 关联页面

- [操作任务](../tasks/manipulation.md)
- [顺应性欠驱动机器人手](paper-deimel-compliant-underactuated-robotic-hand.md)
- [HapMorph 气动触觉框架](paper-hapmorph-pneumatic-haptic-render.md)

- [机器人操作系统与末端执行器](../methods/robotic-manipulation-systems.md)：对照相关方法与适用场景。

## 推荐继续阅读

- [Science Advances 论文原文](https://doi.org/10.1126/sciadv.aeh5116)


## 一手证据核对：Science Advances 完整正文、图 5、Discussion

腹沟纤维先展开微褶再弹性膨胀；图 5 在夹爪间距处于微褶展开范围时观察到近线性的气压与夹力关系，与普通弹性管形成对照。

气源和控制仍用外部元件；夹持示范是台架或模拟组织，不是临床可用性或穿戴安全认证。

- [原文核对归档](../../sources/papers/last500-20261212-rank-672.md)。
