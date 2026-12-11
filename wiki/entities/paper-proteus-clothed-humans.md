---
type: entity
project_id: proteus-clothed-humans
tags: [paper, dataset, 3d-reconstruction, synthetic-data]
status: complete
updated: 2026-12-10
arxiv: "2611.40830"
project: "https://vcai.mpi-inf.mpg.de/projects/proteus/"
summary: "Proteus 将约 15 万个合成穿衣人体资产统一到高分辨率 SMPL-X 模板，用于真实扫描的重建、点云分割与人体拟合。"
original: ../../sources/papers/proteus-arxiv-2611-40830.md
sources:
  - ../../sources/papers/proteus-arxiv-2611-40830.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./proteus-humanoids.md
institutions:
  - max-planck
  - google
---

# Proteus：规模化生成模板对齐的穿衣人体｜A Scalable Data Engine for Template-Aligned Clothed Humans

## 一句话定义

把纹理、服装语义和表面网格注册到带骨架的同一高分辨率人体模板，从合成数据同时监督人体重建、分割、配准与拟合。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| SMPL-X | SMPL eXpressive | 带身体、手部和面部的参数化人体模型 |
| SMPL-X-D | SMPL-X with Displacements | 在细分模板顶点上用位移表达穿衣表面 |
| CD | Chamfer Distance | 比较预测和目标表面几何 |
| mIoU | mean Intersection over Union | 比较分割类别的平均交并比 |

## 为什么重要

一般的生成网格拓扑各不相同。同一模板的顶点有稳定语义和骨架绑定，训练时可直接对齐对应点，也能用同一骨架对不同人体网格做蒙皮。

| 维度 | 公开证据 |
| --- | --- |
| 规模 | 正文约 150K；附录 E.1 的 Part 1 / Part 2 分别约 99K / 57K，用于不同下游实验 |
| 模态 | 文本、图像、纹理网格、3D 关节、表面语义和模板位移 |
| 许可证 | 未核实完整语料或权重下载，也未核实其整体授权条款 |
| 重定向就绪度 | 共享人体拓扑支持骨架动画；不是已适配机器人关节或动力学的动作数据 |

## 核心机制

结构化身份、服装与场景提示产生全身图，图像到 3D 模型生成纹理网格并抽取可见外表。用多视图分割回投 29 类语义，三角化 134 个关键点，先拟合参数化骨架，再在约 10K、41K、167K 顶点分辨率逐级优化表面。最后统一纹理 UV 与语义，过滤不合格样本。

## 流程总览

```mermaid
flowchart LR
  A[身份服装姿态提示] --> B[全身图和纹理三维网格]
  B --> C[多视图分割与三角化]
  C --> D[拟合 SMPL-X 身体]
  D --> E[由粗到细的非刚性配准]
  E --> F[转移纹理和语义并过滤]
  F --> G[训练下游任务]
```

## 工程实践

用来支持 [机器人动作重定向工作流](../methods/robot-motion-retargeting-workflow.md) 时，把它当作人体几何、语义或骨架拟合数据参考；仍需独立检查关节映射、接触、速度限制与执行可行性。评估时至少区分真实扫描配准误差、生成误差和下游模型误差。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

- 290 个真实扫描用于比较，不是合成数据规模。表 3 的单图穿衣重建，作者方法 F1@0.01 为 0.848，SIFU 为 0.813；作者方法使用从真实扫描拟合的身体参考，并从 16 个候选挑最低 CD，不等于单次、无外部人体拟合的 RGB 输入成绩。
- 表 5 零样本点云分割：CloSe-Di 上 mIoU 0.892、MGN 上 0.936，接近多视图 Sapiens2 对照的 0.891、0.937；4D-DRESS 上 0.877 低于对照 0.910。

## 与其他工作对比

与任意拓扑的 [视觉三维重建](../methods/visual-3d-reconstruction.md) 不同，Proteus 约束全部表面沿用可蒙皮模板，换来点对应和动画便利，但无法同时保证拓扑自由或多层衣物。不是同名的 [Proteus 跨人形运动跟踪](./proteus-humanoids.md)。

## 结论

有价值的是合成资产的统一拓扑带来的可复用监督，不能把在真实扫描上的若干胜项外推到所有指标、任意姿态或机器人控制。

## 局限与风险

单层表面难表示裙摆和敞开外套。用放松 A 姿生成，再用 AMASS 姿态做线性混合蒙皮，不模拟随姿态变化的布料褶皱，也不能验证服装碰撞。未核实公开生成引擎、全量资产或权重，因此没有源码运行图和本地运行结果。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)
- [同名 Proteus 跨人形运动跟踪](./proteus-humanoids.md)

## 参考来源

- [论文、作者项目页和版本归档](../../sources/papers/proteus-arxiv-2611-40830.md)

## 推荐继续阅读

- [作者交互演示](https://vcai.mpi-inf.mpg.de/projects/proteus/full/)可对照配准误差、点云估计和像素对应关系。
