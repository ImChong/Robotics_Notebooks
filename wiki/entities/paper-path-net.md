---
type: entity
project_id: path-net-2610-30605
arxiv: "2610.30605"
tags: [paper, navigation, teleoperation, traversability]
status: complete
updated: 2026-12-14
sources:
  - ../../sources/papers/path_net_arxiv_2610_30605.md
original:
  - ../../sources/papers/path_net_arxiv_2610_30605.md
related:
  - ../tasks/teleoperation.md
  - ../methods/robot-navigation-workflow.md
summary: "基于鸟瞰感知和历史车况生成多组地形代价与速度估计，再按操作者的风险偏好给出越野遥操作的路线和速度建议。"
---

# PATH-Net：考虑操作者偏好的越野遥操作 | Preference-Aware Traversability Estimation for Robotic Teleoperation in Off-Road Navigation

## 一句话定义

PATH-Net 给遥控员推荐越野路线和速度。“保守档”既降低建议速度，也更重视高代价地形，因此可能建议绕行，而不只是把同一条路走慢。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| BEV | Bird’s-Eye View | 在统一俯视网格融合视觉和地形几何 |
| IRL | Inverse Reinforcement Learning | 从操作示范反推地形通行代价 |
| pMHD | Positional Modified Hausdorff Distance | 推荐路线和操作者轨迹的距离 |
| NASA-TLX | NASA Task Load Index | 主观任务负担量表 |

## 为什么重要

地形是否能通过与操作者愿不愿意走这条路不是一回事。更陡的短路和更平缓的绕路可以同时可行，单一代价图会隐去这种偏好差异。

## 核心机制

共享网络融合视觉、地形几何与短时车况；多头用重采样的示范联合学习通行代价和速度。偏好用于抽样和推理聚合，不直接作为网络输入。推理按格点分别排序：保守设置取更靠近上尾的代价和较低的速度分位；两个量独立聚合，不保证仍是某个预测头成对给出的结果。

```mermaid
flowchart LR
  obs["视觉、地形几何与车辆历史"] --> feat["共享俯视特征"]
  feat --> heads["多个代价与速度候选"]
  heads --> agg["按风险偏好分别聚合"]
  pref["保守：更重视高代价，选择较低速度"] --> agg
  agg --> rec["向遥控员提供路线与速度建议"]
```

## 实验与评测

- 15 名操作者共采集 225 条实地遥操作轨迹；按人划分，测试集 3 名、45 条，每个偏好组只有一名测试者。
- 表 II：匹配偏好时，激进和保守的 pMHD 分别为 0.17 m 与 0.15 m。它描述推荐与示范的接近程度，不是避障安全率。
- 表 IV：同一批留出案例，激进到保守的平均建议速度由 1.07 降为 0.43 m/s，平均最小净空由 0.18 增为 0.62 m。两项均来自推荐轨迹，不是实车执行保证。
- 表 III：NASA-TLX 的主观预期负担均值从 34.7 到 22.2。信息条件固定顺序呈现，不能据此直接归因于建议或推断实操事故率变化。

## 与其他方法对比

论文将 HDIF 和 Velociraptor 改配后用于轨迹对齐比较。PATH-Net 的区别在于允许同一观测随偏好改变路线和速度，而不只评估固定地形代价；测试样本不足以估计人群级偏好效果。

## 工程实践与局限

分别记录建议路线、建议速度与实际执行；针对部署还应独立验证限速、障碍净空和人机接管。这里是越野遥操作辅助，不是自动安全接管；未核实对外发布的官方实现、权重或数据，未实跑。

## 结论

“保守”是路线风险与建议速度的共同取舍，不是安全认证。

## 关联页面

- [遥操作](../tasks/teleoperation.md)
- [机器人导航工作流](../methods/robot-navigation-workflow.md)

## 参考来源

- [论文归档与核对记录](../../sources/papers/path_net_arxiv_2610_30605.md)

## 推荐继续阅读

- [论文正文 §III-C 与 §V](https://arxiv.org/html/2610.30605v1)
