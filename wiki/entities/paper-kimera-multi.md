---
type: entity
project_id: kimera-multi
tags: [paper, slam, multi-robot, mit, semantic-slam]
status: complete
updated: 2026-12-10
arxiv: "2106.14386"
venue: "IEEE Transactions on Robotics, 2022"
code: "https://github.com/MIT-SPARK/Kimera-Multi"
summary: "机器人各自进行视觉惯性估计和局部建图；重连时经鲁棒分布式位姿图优化对齐轨迹，再校正语义网格。"
original: ../../sources/papers/kimera-multi-arxiv-2106-14386.md
sources:
  - ../../sources/papers/kimera-multi-arxiv-2106-14386.md
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../methods/robot-state-estimation-workflow.md
  - ../methods/visual-3d-reconstruction.md
  - ./paper-d2slam.md
---

# Kimera-Multi：分布式多机器人度量语义 SLAM / Robust, Distributed, Dense Metric-Semantic SLAM for Multi-Robot Systems

## 一句话定义

机器人各自进行视觉惯性估计和局部建图；重连时经鲁棒分布式位姿图优化对齐轨迹，再校正语义网格。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SLAM | Simultaneous Localization and Mapping | 同时定位与建图 |
| VIO | Visual-Inertial Odometry | 视觉惯性里程计 |
| PGO | Pose Graph Optimization | 位姿图优化 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差 |

## 为什么重要

协作建图的关键不只是拼点云。假回环一旦进入优化，会把多台机器人和地图一起拉向错误位置。Kimera-Multi 将回环验证、轨迹估计与稠密语义地图校正分开。

## 核心原理与方法

各机器人从图像与 IMU 得到局部位姿、词袋与度量语义网格。可通信时先用词袋检索共同地点，再做关键点几何验证。鲁棒初始化后通过分布式渐进非凸优化（D-GNC）降低错误约束的权重；校正位姿再传给局部网格优化（LMO），通过形变修正网格，而不是只移动整张地图。

```mermaid
flowchart LR
  A["图像与 IMU"] --> B["单机器人 VIO 与局部网格"] --> C["检索与几何核验跨机回环"] --> D["D-GNC 校正轨迹"] --> E["LMO 形变校正语义网格"]
```

## 工程实践

官方仓库主要组织 ROS 启动、依赖清单和配置；时序图基于 Jackal 启动文件、示例及 README 的模块接线，不等于实测。仓库清单引用独立的 Kimera-Distributed、Kimera-Multi-LCD、DPGO 与 Kimera-PGMO。根目录未见 LICENSE，package.xml 标注 BSD；各子仓许可分开核对。示例单 ROS master 不等于论文的间歇联网部署。

```mermaid
sequenceDiagram
  participant B as 示例 bag 回放
  participant V as kimera_vio_ros
  participant D as kimera_distributed
  participant G as DPGO 后端
  B->>V: 回放图像与惯性输入
  V->>D: 提供前端估计与回环数据
  D->>D: 管理通信并整理位姿图
  D->>G: 提交分布式位姿图约束
```

### 源码运行时序图

官方仓库 `MIT-SPARK/Kimera-Multi` 提供可运行节点与启动入口，主入口为 `launch/kimera_vio_jackal.launch`、核心实现 `install/dependencies.sh`。

```mermaid
sequenceDiagram
    autonumber
    participant L as launch/kimera_vio_jackal.launch
    participant N1 as install/dependencies.sh
    participant N2 as EnvOrRuntime
    participant OUT as dependencies
    L->>N1: Load params and start node dependencies
    N1->>N2: Publish sensor stream and state via run
    N2->>OUT: Run online estimation / optimization and update map or control
    OUT-->>N1: Feedback refined state / visualization topic
```

## 实验与评测

表 I 的有真值 Medfield 仿真序列，D-GNC ATE 3.92 m，集中 GNC 3.88 m，PCM 12.5 m（2396 m 是全队总长度）。表 II 的 Vicon Room 2，协作传输 24.4 MB，对照集中上传全部关键点 83.9 MB；该节省不适用于所有数据。表 III 的模拟 Camp 合并语义网格标签精度 79.4%→95.2%，City 则为 76.1%→78.8%。实地 Medfield/Stata 无完整轨迹真值，论文另报起终点误差，不应与仿真 ATE 混用。

## 对比

相比 D²SLAM 优先区分近场相对位姿与远场一致性，Kimera-Multi 的特色是优化后修正本地稠密语义网格。两篇论文不共享实验协议，不能直接比较绝对精度。

## 结论

分别验收闭环后的轨迹误差、地图几何和语义标签；任一项都不能代替另外两项。

## 局限与风险

断联时继续本地估计，不等于仍有全局一致性；实际可合图取决于重叠观测、可靠的回环核验和通信恢复。强重复纹理可能产生错误候选。

## 关联页面

- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)：定位分布式度量语义网格建图与下游导航/任务消费边界。
- [机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)：区分本地估计与多机约束优化。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：对比轨迹校正与地图产物。
- [D²SLAM](./paper-d2slam.md)：同类协作定位与建图对照。

## 参考来源

- [原文与代码快照归档](../../sources/papers/kimera-multi-arxiv-2106-14386.md) · [MIT-SPARK/Kimera-Multi](https://github.com/MIT-SPARK/Kimera-Multi/tree/814bfe279b5e7b86be2650af49f122502b84b738)

## 推荐继续阅读

- [MIT SPARK 项目页](https://web.mit.edu/sparklab/2023/08/25/Kimera-Multi__Robust_Distributed_Dense_Metric-Semantic_SLAM_for_Multi-Robot-Systems.html) · [Campus 数据](https://github.com/MIT-SPARK/Kimera-Multi-Data)
