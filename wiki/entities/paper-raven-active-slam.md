---
type: entity
project_id: raven-active-slam-aerial
arxiv: "2610.37111"
tags: [paper, slam, navigation, aerial-robot, exploration, hkust]
status: complete
updated: 2026-12-10
related:
  - ./paper-sa-2606-19378-roboatlas-contextual-active-slam.md
  - ./paper-raven-rl-adaptive-visibility-graph-mpc.md
sources:
  - ../../sources/papers/raven_active_slam_arxiv_2610_37111.md
original:
  - ../../sources/papers/raven_active_slam_arxiv_2610_37111.md
summary: "RAVEN：面向无人机的主动 SLAM，通过 Pareto 路线选择和在线 Fisher 信息场权衡探索效率与定位精度。"
---

# RAVEN：定位不确定性下的无人机主动 SLAM 与快速视觉探索

## 一句话定义

**RAVEN**（[arXiv:2610.37111v1](https://arxiv.org/abs/2610.37111)）是面向未知环境四旋翼的统一主动 SLAM 系统：构建稀疏化位姿图与在线 Fisher 信息场（OFIF），通过 Pareto 前沿路线选择显式权衡探索时间与定位精度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SLAM | Simultaneous Localization and Mapping | 同时定位与建图 |
| ALC | Active Loop Closure | 主动回环 |
| CPG | Condensed Pose Graph | 稀疏化的位姿图 |
| OFIF | Online Fisher Information Field | 在线 Fisher 信息场 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差 |
| SRE | Shannon-Rényi Entropy | 香农-Rényi 熵，亦为同名基线方法 |
| VINS | Visual-Inertial Navigation System | 视觉惯性导航系统（此处为 VINS-Mono） |
| FIF | Fisher Information Field | Fisher 信息场（离线版本） |

## 为什么重要

在视觉纹理弱或漂移累积明显的未知环境中，纯探索规划器追求最快覆盖往往导致轨迹漂移失控，而传统主动 SLAM 常采取局部贪心回环，易造成往返振荡；RAVEN 把全局探索时间与回环定位信息放进同一双目标 Pareto 前沿规划链中。

**RAVEN: A Unified Active SLAM System for Rapid Autonomous Visual Exploration with Aerial Robots under Localization Uncertainty** 是香港科技大学提出的四旋翼主动 SLAM 框架：规划探索与主动回环，并在执行过程中考虑视觉定位信息。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 香港科技大学（The Hong Kong University of Science and Technology） |
| 论文 | [arXiv:2610.37111v1](https://arxiv.org/abs/2610.37111)；作者 Xinyi Chen、Yichen Zhang、Chenxing Jiang、Shaojie Shen |
| 原文核查 | 系统、主要方法及实验已核对；其余章节尚待逐节复核，当前为草稿 |
| 平台 | 自定义四旋翼，RealSense D435i、Intel i7-1260P，起飞重量 1.3 kg |

## 项目流程

```mermaid
flowchart TB
  sensing["图像、深度与 IMU"] --> slam["视觉惯性里程计与回环修正"]
  slam --> maps["体素地图、CPG 与 OFIF"]
  maps --> goals["边界与主动回环候选"]
  goals --> tours["覆盖路径与回环候选路线"]
  tours --> pareto["探索时间与定位信息评估\nPareto 前沿按 λ 选路线"]
  maps --> planner["感知约束的位置与偏航规划"]
  pareto --> planner
  planner --> flight["四旋翼执行并重新观测"]
  flight --> sensing
```

## 核心原理（核心机制）

1. **目标生成：** CPG 对高频位姿进行稀疏表示；通过特征共视聚类和 NetVLAD / Faiss 检索筛选有望成功回环的历史视点。覆盖规划先生成多条基础路线，再插入至多一个待执行的主动回环。
2. **双目标选择：** 探索代价是预估完成时间；定位效用用回环成功与失败两种虚拟位姿图的 D-opt 信息量，按预测成功概率加权。保留非支配路线，按 λ 在 Pareto 前沿选择；λ 接近 0 更重效率，接近 1 更重定位精度。
3. **执行规划：** OFIF 增量缓存视觉特征信息以支持常数时间查询；信息感知 A* 和 B 样条用于位置规划，偏航规划兼顾可观测性和平滑性。其信息场采用近似，不能等同真实定位精度保证。

## 工程实践

- 机载硬件实测配置为自定义 1.3 kg 四旋翼搭载 RealSense D435i 与 Intel i7-1260P，全栈 SLAM（VINS-Mono + 回环）、OFIF 构建及轨迹规划均在机载实时运行；用户可通过单一偏好参数 λ（0 偏覆盖速度，1 偏低 ATE）调节任务权衡。

## 局限与风险：实验与局限

- 仿真基准覆盖四个场景，每个方法每场景 10 次；例如 Warehouse 中 λ 为 0、0.5、1 时，平均探索时间分别为 89.2、107.4、136.2 秒，平均 ATE 为 0.36、0.17、0.09 米。结果依赖实验设置；SRE 和 REAL 由作者按论文重新实现。
- 三个真实场景中，规划、建图与定位均在机载运行。Flight Arena 用动捕真值算 ATE；走廊和停车场用手持激光点云计算地图最近邻距离（NND），不能将 NND 当作轨迹 ATE。每个参数分别运行 5 次和 3 次。
- 论文承诺后续发布源码，目前未找到官方可运行实现。回环成功概率使用高斯漂移及经验阈值建模，迁移到其他传感器和环境需重新验证。

## 与其他工作对比

- **实验内基线**：仿真对比 SRE、REAL、ExplORB、FALCON 四个探索规划器（§VIII-A2）。SRE 与 REAL 无官方实现，由作者按原文重新实现；ExplORB 与 FALCON 用其开源代码移植到 EPEE+ 仿真器。所有方法统一使用 VINS-Mono 及回环检测作为 SLAM 模块，每方法每场景 10 次（§VIII-A2、§VIII-B2）。
- **纯探索规划器 FALCON**：只优化探索效率并假设定位完美，探索时间最短但定位漂移明显更大（§VIII-B2、图 9）。以 Corridor 为例，FALCON 平均探索时间 74.8 s、ATE 0.43 m；RAVEN λ=0 为 88.8 s、0.29 m（表 III）。作者将 ATE 下降归于感知约束轨迹规划。
- **主动 SLAM 规划器**：SRE 以 Shannon-Rényi 熵自动权衡探索与利用；REAL 在当前位姿与历史位姿的轨迹测地距离足够远、欧氏距离足够近时触发回环；ExplORB 按含潜在回环边的虚拟位姿图 D-optimality 贪心选边界（§VIII-A2）。Corridor 中三者探索时间 153.6–177.3 s、ATE 0.17–0.24 m，RAVEN λ=0.5 为 109.8 s、0.13 m（表 III）；作者认为三者的往返振荡轨迹来自回环策略不够有效且缺少感知约束规划（§VIII-B2）。
- **决策方式**：多数主动 SLAM 在边界与回环候选中贪心选下一目标（§V-C）；RAVEN 先生成覆盖全局的路线候选，再用探索时间与定位效用两个目标构成 Pareto 前沿，通过 λ 显式表达用户偏好（§VI-C），而非像 SRE 那样隐式自动权衡（§I）。
- **信息场**：OFIF 受离线 Fisher 信息场（FIF，arXiv:2008.03324）启发；原工作面向已知环境离线建图，不适合未知环境探索，RAVEN 改为在线增量构建（§VII-A）。数字仅适用于 EPEE+ 仿真四场景、最大线速度 1.0 m/s 等表 II 设置，不能与其他论文的探索时间或 ATE 直接横比。

## 结论

RAVEN 的价值是把全局探索、回环机会和视觉感知质量放进同一规划链，并允许任务选择效率与精度的折中。

- 若更重快速覆盖，可从较低 λ 开始；若地图一致性更重要，可评估较高 λ 带来的额外时间。
- 同时报告探索时间和定位误差；不同场景的 ATE 与地图 NND 不应直接比较。
- 迁移前应检查视觉纹理、回环成功率和机载算力，并等待实现开放后复现。

## 源码运行时序图

不适用：论文称源码将发布，尚未找到官方可运行实现。

## 关联页面

- [机器人自主探索](../tasks/autonomous-exploration.md) — 主动回环与覆盖路线共同权衡探索时间和定位信息，需按相同环境比较任务完成效果。
- [A* 全局路径规划](../methods/a-star.md) — 信息感知 A* 承担位置规划，Fisher 信息场近似和后续 B 样条平滑应分别检查。

## 推荐继续阅读

- [arXiv:2610.37111v1 PDF](https://arxiv.org/pdf/2610.37111v1) — 目标生成、Pareto 前沿选型与 OFIF 推导细节

- [RoboAtlas：主动 SLAM](./paper-sa-2606-19378-roboatlas-contextual-active-slam.md)
- [同名 RAVEN：人形导航](./paper-raven-rl-adaptive-visibility-graph-mpc.md) — 不同项目。

## 参考来源

- [论文来源归档](../../sources/papers/raven_active_slam_arxiv_2610_37111.md)
- [论文 PDF v1](https://arxiv.org/pdf/2610.37111v1)
