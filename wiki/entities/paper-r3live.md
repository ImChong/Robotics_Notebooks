---
type: entity
project_id: r3live
tags: [paper, slam, lidar, visual-inertial, sensor-fusion, hku]
status: complete
updated: 2026-12-10
arxiv: "2109.07982"
code: "https://github.com/hku-mars/r3live"
summary: "R3LIVE（arXiv:2109.07982，HKU）：FAST-LIO 做 LIO 建几何，VIO 以地图点颜色为状态量做帧到地图光度更新并为点云上色，ESIKF 紧耦合；对比实验在两条序列上优于 LVI-SAM、VINS-Mono，与 R2LIVE、FAST-LIO2 接近。"
original: ../../sources/papers/r3live_arxiv_2109_07982.md
sources:
  - ../../sources/papers/r3live_arxiv_2109_07982.md
related:
  - ./fast-lio.md
  - ./paper-lvi-sam.md
  - ./lio-sam.md
  - ./lego-loam.md
  - ./point-lio-unilidar.md
  - ./vins-fusion.md
  - ./paper-rcl-2408-14035-fast-livo2-fast-direct-lidar-inertial-visual-odo.md
  - ../concepts/sensor-fusion.md
  - ../concepts/state-estimation.md
  - ../concepts/lidar-sensing.md
---

# R3LIVE（arXiv:2109.07982）

**R3LIVE**（*R3LIVE: A Robust, Real-time, RGB-colored, LiDAR-Inertial-Visual tightly-coupled state Estimation and mapping package*，Jiarong Lin、Fu Zhang，香港大学，[arXiv:2109.07982](https://arxiv.org/abs/2109.07982)）。arXiv 版标注投稿 RA-L，仓库 README 称已被 ICRA 2022 接收（未核对 IEEE 页面）。原文归档与核对范围见 [来源归档](../../sources/papers/r3live_arxiv_2109_07982.md)。

## 一句话定义

**LIO（沿用 FAST-LIO）负责几何，VIO 以「地图点自带的 RGB 颜色」为地图，最小化帧到地图光度误差并同时为点云上色，二者共用一个误差状态迭代卡尔曼滤波（ESIKF）状态。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LIO | LiDAR-Inertial Odometry | 激光-惯性里程计，本文用 FAST-LIO |
| VIO | Visual-Inertial Odometry | 视觉-惯性里程计，本文以光度误差实现 |
| ESIKF | Error-State Iterated Kalman Filter | 误差状态迭代卡尔曼滤波，论文称等价于高斯牛顿 |
| PnP | Perspective-n-Point | 由 3D 点与其像素位置求位姿的重投影误差 |
| RTK | Real-Time Kinematic | 差分 GPS 真值，用于实验 3 |
| RRE / RTE | Relative Rotation / Translation Error | 子序列相对旋转 / 平移误差（Table III） |

## 为什么重要

- 把「视觉」从稀疏特征点改成「直接用地图点颜色」，论文称无需特征检测提取，在无纹理环境更稳健（I 贡献 2）。
- 同时输出稠密 RGB 点云，并附网格重建与贴纹理工具，面向测绘与仿真（VII）。
- 是后续 LIVO 类工作（如 [FAST-LIVO2](./paper-rcl-2408-14035-fast-livo2-fast-direct-lidar-inertial-visual-odo.md)）常被引用的基线（本库多页将其列为对照，未逐页核对）。

## 核心原理

### 流程总览

```mermaid
flowchart LR
  L[LiDAR 扫描] --> LIO[LIO 子系统 FAST-LIO]
  I[IMU] --> LIO
  LIO --> G[全局地图 几何与体素]
  C[相机图像] --> F[帧到帧光流 加 PnP 更新]
  G --> F
  I --> F
  F --> M[帧到地图光度更新]
  M --> R[贝叶斯渲染点颜色]
  R --> G
  M --> O[位姿输出]
```

### 方法栈

- **状态（III-A）：** 29 维，含 IMU 位姿速度、零偏、重力、相机-IMU 外参与时间偏移、相机内参。
- **LIO（IV）：** IMU 反向传播去畸变，ESIKF 最小化点到面残差，收敛后追加点并标记体素激活。
- **VIO 第一步（V-A）：** Lucas-Kanade 光流跟踪上一帧中已有的地图点，最小化 PnP 重投影误差；含在线时间偏移项。
- **VIO 第二步（V-B）：** 残差为 `o = c_s - γ_s`（地图颜色减当前图像插值颜色），再做一次 ESIKF 更新。
- **渲染（V-C）：** 贝叶斯融合新旧颜色，方差含随时间增长的随机游走项。
- **跟踪点维护（V-D）：** 剔除误差过大或出图点，在 50 像素半径内无跟踪点处补点。

## 工程实践

- 硬件（VI-A）：DJI Manifold-2C（i7-8550U、8 GB）、FLIR Blackfly 全局快门相机、Livox AVIA，整机 2.09 kg；GNSS 拒止场景用 ArUco 板求漂移。
- 配置（Table III 注）：HiRes 为 1280x1024、点距 0.01 m；RT 为 320x256、点距 0.10 m。
- 耗时（Table IV）：机载机上 VIO 单帧最低 15.00 ms、最高 166.08 ms，LIO 39.56 ms；分辨率越高越慢。
- 许可：GPLv2，商用需联系作者（README，未核对源码）。

### 源码运行时序图

官方仓库 `hku-mars/r3live` 提供可运行节点与启动入口，主入口为 `r3live/launch/r3live_bag.launch`、核心实现 `r3live/launch/r3live_bag_ouster.launch` 与 `r3live/launch/r3live_reconstruct_mesh.launch`。

```mermaid
sequenceDiagram
    autonumber
    participant L as r3live/launch/r3live_bag.launch
    participant N1 as r3live/launch/r3live_bag_ouster.launch
    participant N2 as r3live/launch/r3live_reconstruct_mesh.launch
    participant OUT as r3live/r3live_LiDAR_front_end
    L->>N1: Load params and start node r3live/r3live_LiDAR_front_end
    N1->>N2: Publish sensor stream and state via run
    N2->>OUT: Run online estimation / optimization and update map or control
    OUT-->>N1: Feedback refined state / visualization topic
```

## 实验结果（论文 VI）

- **实验 1：** 激光退化加视觉无纹理的白墙通道，终点漂移 1.62 度、4.57 cm。
- **实验 2：** 四条 1.2 至 1.5 km 校园轨迹，不用回环，平移漂移 0.093 至 0.164 m（Table II）。
- **实验 3（Table III）：** 与 LVI-SAM（作者修改了其 LiDAR 前端）、R2LIVE、VINS-Mono、FAST-LIO2 比较。以序列 a、300 m 子序列为例，R3LIVE-HiRes RRE/RTE 为 0.21 度 / 0.17 %，R2LIVE 0.34 / 0.21，FAST-LIO2 0.21 / 0.20，LVI-SAM 0.43 / 2.40，VINS-Mono 0.59 / 2.31。

## 关于「最先进」的依据与范围（核对）

- **论文原话：** 摘要称较「现有同类方法」更稳健、更准确；VI-D 称轨迹与真值吻合「最好」。**全文不含 "state-of-the-art" 表述。**
- **依据范围：** 仅 VI-D 一处定量对比，两条海滨序列、单一场地与单一传感器套件（Livox AVIA 加全局快门相机）；基线为 LVI-SAM、R2LIVE、VINS-Mono、FAST-LIO2，未含 LIC-Fusion、DV-LOAM 等引言所提系统，也未在公开数据集上比较。
- **判断（非论文结论）：** 对 LVI-SAM、VINS-Mono 优势明显；对 R2LIVE、FAST-LIO2 优势很小且逐项互有胜负，例如序列 a 的 100 m RTE 为 FAST-LIO2 0.82 低于 R3LIVE-HiRes 1.02。因此「目前最先进」应限定为「2021 年论文所比基线、其自采两序列上的表现」，不宜外推为通用结论。
- **VI-A 的 Fig. 7/8 与 Table II** 只给出自身漂移，没有同场景对比，不构成「最先进」证据。

## 与综述文章说法的核对

综述原句（《激光雷达 SLAM 算法最新综述》）：「对视觉系统重构，使用光流法代替原本的特征点法进行帧间跟踪，通过最小化帧到地图的光度误差融合视觉数据，并为地图渲染 RGB 颜色。实验证明，R3LIVE 实现目前最先进的多传感器融合算法精度和鲁棒性。」

| 综述说法 | 核对结果 |
|----------|----------|
| 用光流法代替特征点法做帧间跟踪 | 大体成立但需精确化：光流跟踪的是「地图中已有的点」而非图像特征点，且光流只作第一步 PnP 更新（V-A） |
| 最小化帧到地图光度误差 | 成立（V-B） |
| 为地图渲染 RGB 颜色 | 成立（V-C） |
| 实验证明最先进的精度与鲁棒性 | 论文未用此措辞，证据窄，见上节 |
| 视觉重构自 R2LIVE | 成立；论文称基于 R2LIVE 且 R2LIVE 用稀疏视觉特征（I） |

## 与其他工作对比

| 工作 | 关注点 | 与本文的区别 |
|------|--------|--------------|
| [R2LIVE](./paper-r2live.md) | 同组前作：ESIKF 融合 LiDAR 点面残差与稀疏角点重投影，再用滑窗因子图精化视觉侧 | R3LIVE 去掉因子图与特征点，改为以地图点颜色为状态的帧到地图光度更新，并输出 RGB 点云；Table III 中两者精度接近 |
| [LVI-SAM](./paper-lvi-sam.md) | 因子图融合 VIS 与 LIS，双向辅助与回环 | R3LIVE 是滤波 + 直接法；Table III 中 LVI-SAM（作者改了 LiDAR 前端）300 m RTE 2.40%，R3LIVE-HiRes 0.17% |
| [R3LIVE++](./paper-r3live-plus-plus.md) | 同组后续：加入光度标定与曝光时间估计，地图存辐射度 | R3LIVE 直接存像素颜色，对曝光变化未建模；R3LIVE++ 在 NCLT 公开数据集上补了定量对比 |

## 结论

**R3LIVE 把视觉部分从稀疏特征点换成「地图点颜色 + 帧到地图光度误差」，在保持 LIO 精度的同时提升了激光退化场景的鲁棒性，并直接产出稠密 RGB 点云。**

1. 激光退化加白墙无纹理通道中终点漂移 1.62 度、4.57 cm；四条 1.2–1.5 km 校园轨迹无回环漂移 0.093–0.164 m（VI、Table II）。
2. 对 LVI-SAM、VINS-Mono 优势明显，对 R2LIVE、FAST-LIO2 只略好且逐项互有胜负（Table III）。
3. 高分辨率配置下 VIO 单帧耗时可达 166 ms，实时性取决于图像与点云分辨率（Table IV）。
4. 局限：定量对比只有自采两条序列、单一传感器套件，光照变化与 29 维在线标定的可观性未专门验证。

## 局限

- **论文自述：** 正文未设独立局限节；仅在 VI-E 指出 VIO 耗时受图像分辨率与点云分辨率影响显著。
- **核对者观察（未验证之处）：**
  - 对比范围窄（两序列、同场地）；LVI-SAM 经作者改造，公平性依赖该改造质量。
  - 光度残差依赖地图点颜色的一致性；论文用随机游走噪声项处理光照变化（V-C），但未做曝光变化或强光照变化的专门实验（读到范围内未见）。
  - 摘要所称 "versatile" 的应用（VII）为演示，无定量评估。
  - 单目一台相机的 29 维在线标定（含内参）在退化场景下的可观性，论文未讨论（推测）。
- **性质：** 本文为论文本体加开源系统，不是综述或数据集。

## 关联页面

- [里程计与激光雷达融合定位](../methods/lidar-odometry-fusion.md) — LIO 建立几何，VIO 用光度更新与贝叶斯颜色融合补充信息，需核对时间和外参状态。
- [机器人自主探索](../tasks/autonomous-exploration.md) — 彩色几何地图若接入探索，还需验证定位时延和碰撞几何，渲染细节不直接代表可通行性。

- [FAST-LIO](./fast-lio.md)：R3LIVE 的 LIO 子系统来源
- [LVI-SAM](./paper-lvi-sam.md)：论文中的对比基线之一
- [LIO-SAM](./lio-sam.md)、[LeGO-LOAM](./lego-loam.md)：因子图 / 特征点路线的对照
- [Point-LIO](./point-lio-unilidar.md)：同属 FAST-LIO 谱系的逐点方法
- [VINS-Fusion](./vins-fusion.md)：视觉惯性对照（论文基线为 VINS-Mono）
- [FAST-LIVO2](./paper-rcl-2408-14035-fast-livo2-fast-direct-lidar-inertial-visual-odo.md)：后续 LIVO 工作
- [传感器融合](../concepts/sensor-fusion.md)、[状态估计](../concepts/state-estimation.md)、[激光感知](../concepts/lidar-sensing.md)

## 参考来源

- [sources/papers/r3live_arxiv_2109_07982.md](../../sources/papers/r3live_arxiv_2109_07982.md)
- 论文：<https://arxiv.org/abs/2109.07982>；代码：<https://github.com/hku-mars/r3live>

## 继续阅读

- 论文 V-A 至 V-C 的推导（式 3 至 34）与 VI-D 的 Table III。
- 前作 R2LIVE（论文参考文献 [12]）与 FAST-LIO2（[22]）。
