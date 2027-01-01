---
type: entity
project_id: dive-mapping
arxiv: "2612.41852"
project: https://github.com/zxyzhong/DIVE-Mapping
tags: [paper, lidar, slam, mapping, multi-session, point-cloud, bundle-adjustment, pose-graph, registration]
status: complete
updated: 2027-01-01
summary: "DIVE-Mapping 在粗对齐的多 session LiDAR 轨迹上用残差尺度和重叠联合度量及方向性信息，进行重叠区域发现、空间 BA 分裂、后 BA 全局 PGO。"
original: ../../sources/papers/dive-mapping-arxiv-2612-41852.md
sources:
  - ../../sources/papers/dive-mapping-arxiv-2612-41852.md
  - ../../sources/repos/dive-mapping.md
related:
  - ../methods/lidar-odometry-fusion.md
  - ../methods/robot-navigation-workflow.md
  - ./fast-lio.md
  - ./lio-sam.md
  - ./gtsam.md
  - ./paper-dcreg-degenerate-lidar-registration.md
  - ./paper-sa-2512-01850-register-any-point.md
  - ./lidar-localization-ros2.md
---

# DIVE-Mapping｜度量散度引导的大规模跨会话 LiDAR 建图

[论文 v1](https://arxiv.org/abs/2612.41852v1) · [官方项目仓（当前仅 README）](https://github.com/zxyzhong/DIVE-Mapping) · [作者主页](https://norwegiansmokedsalmon.github.io/)

## 一句话定义

在已有粗对齐的多次建图轨迹上，用同一个从点云获得的几何证据同时判断重叠区域内如何切分局部 BA、以及如何将这些局部精修结果作为后端全局图优化因子。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| LIO | LiDAR-Inertial Odometry | 局部激光惯性里程计 |
| BA | Bundle Adjustment | 联合精修多扫描位姿 |
| PGO | Pose Graph Optimization | 位姿图全局一致性 |
| EM | Expectation-Maximization | 截断残差混合分布迭代拟合 |
| RAP | Register Any Point | 先验多扫描粗配准 |
| GICP | Generalized Iterative Closest Point | 候选点云边验证 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差 |
| RC | Relative Coverage | 相对覆盖，依两待比方法关键帧并集 |

## 为什么重要

对仓库、园区、隧道等分次采集地图的移动机器人，仅令回环位姿残差很小仍可能出现重影、厚墙和重复平面，影响重定位。全地图 BA 又会随 session 和关键帧数量剧烈增长。DIVE 将空间重叠的局部高精度 BA 与误差全局传播分开，但用同一几何信息统一两阶段的权重。

## 核心原理

### 从局部贴合程度到六自由度信息

- 下采样后查询目标最近邻，保留距离≤1.5m 的对应，用截断 half-normal 与 Uniform 的混合 EM 拟合残差尺度 \(\sigma\) 与每对对应的 inlier responsibility \(\gamma_k\)。全部源点数为 \(N_{all}\)，有效支持为 \(N_{eff}=\sum\gamma_k\)，\(\pi_{global}=N_{eff}/N_{all}\)。
- Metric divergence \(D=\sigma/\sqrt{\pi_{global}}\)。例如局部 \(\sigma=0.03\) m、有效重叠25%，D=0.06m；全重叠而残差尺度0.06m也为0.06m。它不将少量贴合表面误认为整帧可靠。
- 固定对应关系，SE(3) 右扰动 rotation-first，用目标 PCA 法向投影 Jacobian \(j=n^TJ\)。信息矩阵 \(I=\sigma^{-2}\sum\gamma_k j_k^Tj_k=N_{all}G/D^2\)，\(G\) 表示归一化方向几何信息。这不是经独立统计校准的协方差。水平面可以高精度贴合但 yaw 与 XY 平移不可观（理想法向固定 z），不能给这三方向强约束。
- pre-BA 信息按参考长度10m 将旋转和平移量纲归一化；方向谱的有效秩 \(r_{eff}=\exp(-\sum a_m\log a_m)\)，边权 \(trace(\tilde\Omega)/6 \cdot (r_{eff}/6)^{0.5}\)，避免高单向信息被当作完整六自由度耦合。
- post-BA 重新评估在最终相对测量处的同一信息矩阵；筛 D≤0.75m 与有效支持≥5%，保留相对最大特征值 >0.001 的子空间，构建 rank-adaptive factor。如果几何约束失败，非里程计边删除，连续里程计仍由固定 covariance fallback 保持轨迹连通，不能据此保证漂移已消除。

### 系统框图

```mermaid
flowchart TD
    L["预处理：LIO、BTC、ICP、初始 PGO"] --> S["粗对齐 scans 与 odom"]
    S --> R["随轨迹长度扩大搜索 + RAP + GICP"]
    R --> V["已验证 overlap graph"]
    V --> D["Pre-BA：散度与方向性信息"]
    D --> N["弱边界 Ncut 切分"]
    N --> B["每区域独立平面 BA"]
    B --> E["合并 BA 关系和连续 odom"]
    S --> E
    E --> P["Post-BA：重算 D 与信息"]
    P --> G["门控及秩自适应 GTSAM PGO"]
    G --> M["全局一致轨迹和融合点云"]
```

### 论文算法时序图（源码尚未开放）

```mermaid
sequenceDiagram
    participant F as LIO preprocessing
    participant E as Region extraction
    participant R as RAP and GICP
    participant D as Divergence estimator
    participant B as Local BA
    participant P as Global PGO
    F->>E: coarsely aligned keyframes and odometry
    E->>R: adaptive spatial candidates
    R-->>E: registered valid pair poses
    E->>D: evaluate pre-BA information
    D-->>E: effective rank and coupling
    E->>B: weak-boundary partition
    B-->>P: refined pair transform
    F-->>P: remaining odometry edges
    P->>D: re-evaluate post-BA pair information
    D-->>P: support, divergence and eigenmodes
    P->>P: gate and solve global pose graph
    P-->>F: optimized trajectory and merged map
```

### 为什么不是固定 120 帧硬上限

搜索范围以累计里程增长（base2.5m、drift1%、max30m）；同 session 近20s不纳入空间候选。RAP+GICP 验证后按归一化 cut ≤0.06 的弱边界分片；20帧是最小保留量，120帧是触发递归搜索的阈值，而非强制切割。没有合适弱边时完整保留强连接分量，Library 实际最大199帧、TUHH 121帧。BA 目标最小化局部平面点集协方差的最小特征值并固定一个 pose；BA 子区之间不能直接覆盖旧轨迹，需要全局 PGO 消除边界跳变。

## 实验与对比结果

| 对照 | 论文结果 | 条件与限制 |
|---|---|---|
| 14 公共序列 ATE RMSE | 14/14 最低；相对 HBA 平均 −51.5% | 逐序列相对改善等权；全 session 同一 SE(3) 对齐 GT，×定义>50m |
| Voxel-SLAM / LEMON-Mapping | −48.9% / −53.3% | 仅共同有效 12/13 序列 |
| 异构 GEODE | Offroad 0.3183m；Tunneling Tunnel 0.7497m | VLP-16、OS1-64、Avia 三 LiDAR 参与 |
| KTH/Blenheim/Island | AWD、CD 均最低且三序列 COM 86.76/88.44/99.51% | AC/SCS 并非均最优；GT map 才可如此评估 |
| Dormitory map | overlap coverage70.66%，厚度0.106m | 自采序列则以自身最终姿态作 reference，100%自覆盖不列、非独立真值 |
| 重定位 | BEVPlace++ 72.5%、RING++ 91.1%、BTC 64.2% | query 11 帧从 target 移除；<1m成功；分母为至少一方法成功的 query 并集；失败按1m惩罚 |
| 五序列效率 | 1.3–6.0×、RAM −42.3–59.7% | 16 CPU线程，10次，RSS 100ms采；不计前处理，Dormitory 78.0 vs470.1s |
| Staging-Yard | 32,223 poses、6 flights；14.78 vs36.68GiB，115.2 vs265.9s | 真实自采点云离线处理，不是真机在线重定位或机器人任务成功率 |

统一参数用于五个公开数据集的14序列与三组自采多次无人机数据。LVIG 由单 session 人为切为约120m重叠的子 session；HBA/LAMM/LEMON 使用同 LIO 预处理，HBA 因只支持单轨迹有作者适配，其他全流程 SLAM baseline 原生前端可能不同。Table VI/VII 在4序列展示细分和方向信息必要性：Town只用标量 PGO 权重10.91m、完整1.056m；Library 整区 BA 1.984m，按信息分裂0.9495m。

## 结论

残差小、重叠广、方向独立三者决定一个配准边能否成为可靠几何约束。用 pre-BA 信息切分、post-BA 重估约束是相对稀疏回环 PGO 或固定分片的主要贡献；14 序列的几何精修收益与离线处理边界需同时保留。

## 工程实践

- 有多次室内/室外采集的机器人，可运营侧先检查每 session 时间同步、外参、运动畸变、粗关联与漂移。区段有明显连续的共同几何时才放入局部 BA；地图无重影、区域边界连续与在线定位率分开测。
- 独立核查复算 HBA 51.4943%、Voxel-SLAM 48.8591%、LEMON 53.2615%；图13 runtime/memory 区间对应原报告。NumPy 合成断言验证 D、信息矩阵等价、秩亏、Ncut 的数学性质，未运行作者算法。
- 若要部署：先在自己的 ROS bag 慢速离线测 LIO 与粗对齐，日志持续记录 overlap、有效责任支持、信息谱、BA区域 size、PGO fallback 与 map quality；同场景跨本体采集是研究可借鉴点，不把作者参数直接当通用配置。实时控制闭环另用既有实时定位器；要维护实时地图需额外并行化/增量方案。

## 局限与风险

- 官方仓在 2027-01-01 仅含 README/BibTeX，无 LICENSE 或可运行 C++ 实现；独立项目视频、自采数据未获得。因此时序图源自论文，非源码调用链。
- 密集 overlap 候选区域的 pairwise 注册与 divergence 评估仍可能二次增长；对粗对齐低 recall/极大 drift 敏感，长时结构变化是 future work。统一参数只在已测数据（五种雷达类别）成立，非任意传感器保证。
- D 对法向、点密度、最近邻和方向有依赖；门控后接受 D 分布只统计成功 pair，不能推导未匹配场景的通用概率校准。未见真机在线 deadline、地图更新耗时和独立复现。

## 关联页面

- [激光-里程计融合](../methods/lidar-odometry-fusion.md) · [FAST-LIO](./fast-lio.md) · [LIO-SAM](./lio-sam.md) · [GTSAM](./gtsam.md)
- [Register Any Point](./paper-sa-2512-01850-register-any-point.md)：预配准组件；[DCReg](./paper-dcreg-degenerate-lidar-registration.md)：单次点云配准的退化方向处理，与 DIVE 多 session 后端不同。
- [lidar_localization_ros2](./lidar-localization-ros2.md)：预构建点云地图的在线定位组件，非 DIVE 建图算法；[机器人导航工作流](../methods/robot-navigation-workflow.md)：离线地图经过验收后仍须接入在线定位、规划与控制。

## 参考来源

- [DIVE-Mapping v1 原文归档（18页）](../../sources/papers/dive-mapping-arxiv-2612-41852.md)
- [官方 GitHub 与开放状态](../../sources/repos/dive-mapping.md)

## 推荐继续阅读

- [Register Any Point](./paper-sa-2512-01850-register-any-point.md) · [GTSAM](./gtsam.md)
