---
type: entity
project_id: dejavenu
arxiv: "2612.06469"
project: https://ai4ce.github.io/DejaVenu/
status: complete
updated: 2026-12-10
summary: "把多次巡访的 RGB 观测积累成语义地点图，以地点和时间查询物体状态，并为局部导航策略挑选视觉子目标。"
related:
  - ../methods/robot-navigation-workflow.md
  - ../tasks/vision-language-navigation.md
sources:
  - ../../sources/papers/dejavenu.md
original: ../../sources/papers/dejavenu.md
---

# DejaVenu：变化环境中的无度量空间记忆｜Metric-Free Dynamic Spatial Memory for Mobile Robots in Changing Environments

## 一句话定义

把多次巡访的 RGB 观测积累成语义地点图，以地点和时间查询物体状态，并为局部导航策略挑选视觉子目标。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RGB | Red, Green, Blue | 彩色图像输入 |
| SPL | Success weighted by Path Length | 按路径效率加权的成功率 |

## 为什么重要

当物体移动或被移除时，系统可以更新对应地点的记忆，不必重建整张全局三维地图。

## 核心机制

1. 对巡访帧提取 DINOv2-SALAD 地点特征；匹配当前或历史地点，无法匹配则新增相邻地点。
2. 将 SAM 2.1 分割的候选物体裁剪送入 SigLIP，离开地点时按相似度归并到局部物体库，保留关键帧与时间戳。
3. 文本检索返回同类物体及最近巡访观测记录，区分未观测、存在和未再观测；图路径给局部策略提供关键帧子目标。

## 流程总览

```mermaid
flowchart LR
  A[RGB 巡访] --> B[匹配地点或增建节点]
  B --> C[累积物体特征和巡访记录]
  C --> D[查询物体状态]
  C --> E[图搜索生成视觉子目标]
  E --> F[局部导航]
```

## 评测与对比

DejaZoo 的 12 个实景分为 3 个验证场景和 9 个测试场景；论文表 1 报告 270 个状态查询上的 Macro-F1 为 74.06，对照 DepthAnything3 为 59.72。GOAT-Bench 同用 GPT-4o 时，两种记忆方法均为 69.1% 成功率；DejaVenu 的 SPL 为 49.5，对照 3D-Mem 为 48.9。YOR 和 Go2 的结果是包含示教巡访的小样本真机导航，不等于长期无人部署。

## 与其他工作对比

对比使用稠密几何的 3D-Mem，DejaVenu 把持久记忆压缩到地点特征与拓扑关系；两者在 GOAT 同样的下游导航框架中测试。

## 源码运行时序图

**不适用**：项目链接仓 `ai4ce/DejaVenu` 截至本次核查访问返回 Repository not found，尚无公开可执行源码。

## 工程实践

巡访前标记视野盲区；重访时要求有足够观测才将状态从存在更新为移除。先离线复核变更标注，再将地点图和本体局部避障分开验收。

## 局限与风险

未再看见可能来自遮挡、未入镜或漏检，不等于确认移除。无度量只指记忆层：GOAT-Bench 的下游 TSDF 仍用深度和位姿。作者项目页标注方法代码和数据为私有；网页点云来自可视化重建，不代表记忆运行依赖三维地图。

## 结论

此方法适合先找回目标物体的位置；验证物体是否真的被移走，还要检查可见性和传感器漏检。

## 关联页面

- [机器人导航工作流](../methods/robot-navigation-workflow.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)

## 参考来源

- [一手资料与核对记录](../../sources/papers/dejavenu.md)
- [论文 v1](https://arxiv.org/html/2612.06469v1) · [PDF](https://arxiv.org/pdf/2612.06469v1) · [NYU 作者项目与演示](https://ai4ce.github.io/DejaVenu/)

## 推荐继续阅读

论文 [附录 A 与 B](https://arxiv.org/html/2612.06469v1) 分别描述数据集和实现细节。
