---
type: entity
project_id: fast-livo-rs
tags: [paper, lidar, odometry, sensor-fusion, rolling-shutter]
status: complete
updated: 2026-12-10
arxiv: "2611.40722"
venue: "IEEE Robotics and Automation Letters"
project: "https://github.com/hku-mars/FAST-LIVO-RS"
summary: "在 FAST-LIVO2 的顺序融合框架内，用惯性测量自适应插入帧内位姿克隆，把光度残差和地图参考片都绑到对应图像行的曝光时刻。"
original: ../../sources/papers/fast-livo-rs_arxiv_2611_40722.md
sources:
  - ../../sources/papers/fast-livo-rs_arxiv_2611_40722.md
related:
  - ./paper-fast-livo.md
  - ./paper-rcl-2408-14035-fast-livo2-fast-direct-lidar-inertial-visual-odo.md
  - ./fast-lio.md
  - ../methods/lidar-odometry-fusion.md
  - ../methods/robot-state-estimation-workflow.md
---

# FAST-LIVO-RS：卷帘快门感知的激光雷达－惯性－视觉里程计（Rolling-Shutter Aware LiDAR-Inertial-Visual Odometry）

## 一句话定义

在同一个误差状态滤波器中先融合激光几何，再按图像行的曝光时间融合视觉，而不是把整张卷帘快门图像关联到一个相机位姿。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RS / GS | Rolling Shutter / Global Shutter | 卷帘快门逐行曝光，全局快门同时曝光 |
| IMU | Inertial Measurement Unit | 用陀螺仪和加速度计测量运动 |
| LIVO | LiDAR-Inertial-Visual Odometry | 激光雷达、惯性和相机融合估计运动 |
| ESIKF | Error-State Iterated Kalman Filter | 反复线性化误差状态并融合观测 |
| E2E / RMSE | End-to-End / Root Mean Square Error | 回返末端漂移与轨迹均方根误差 |
| PSNR / SSIM | Peak Signal-to-Noise Ratio / Structural Similarity Index Measure | 重建图像的像素与结构质量指标 |

## 为什么重要

当雷达在走廊或开阔场景里几何约束变弱时，滤波器更依赖相机。此时剧烈转动若仍按一个位姿解释整帧，既可能增大里程计漂移，也可能让定位误差相近的结果产生不同程度的着色拖影。

## 核心机制与方法

```mermaid
flowchart TD
    IMU["IMU 与相机读出标定"] --> PROP["传播基础状态，按运动变化增广克隆与协方差"]
    LIDAR["LiDAR 扫描"] --> GEO["去畸变并做点面顺序更新"]
    PROP --> GEO
    GEO --> ROW["固定点求投影行，再插值曝光时刻位姿"]
    IMG["当前 RS 图像和行一致参考片"] --> ROW
    ROW --> PHOTO["光度残差；雅可比分配给区间两端"]
    PHOTO --> JOINT["联合更新基础状态和活跃克隆"]
    JOINT -->|"外层未收敛"| ROW
    JOINT -->|"收敛后"| MAP["保存参考行几何和帧内轨迹，移除滤波器中的克隆"]
    MAP --> OUT["状态估计、点云着色、旋转去畸变与重建"]
```

- **如何给行定时（§IV-C，式 7–13）：** 用驱动时间、首行固定偏移和读出时长得到行曝光时间。读出首行固定插入克隆，基础状态在末行构成最后一个节点。运动变化较大时在读出区间内插更多点。Table I 的上限为 4 个克隆，最小间隔 5 ms。
- **如何保持紧耦合（§IV-C–E）：** 克隆名义位姿在传播时不动，但保留与基础状态的交叉协方差，因此只依赖末时刻位姿的雷达更新也能间接影响克隆。视觉更新时，从末行起迭代预测投影行，以该行所在区间的两端位姿插值。求雅可比时在一次外层迭代内固定行及区间，每个残差的位姿项只写入两个端点；旋转端点权重是相邻旋转较小时的一阶近似，并非精确 SLERP 导数。
- **如何保持地图一致（§IV-F–G）：** 参考片保留创建帧的节点轨迹和参考行位姿；查询、更新地图与点云着色共用逐行投影。输出的末行等效图依赖旋转单应，不能视为平移视差或镜头畸变的完整校正。

## 工程实践

- 复现实验应先固定相机分辨率、裁剪与帧率，再校验读出时间、首行偏移和各传感器时间戳。用低运动与大角速度片段分别检查轨迹和点云着色，不用单一回环末端误差代替全程真值。
- 若使用 GrandTour 做对照，沿用论文的四条序列与同一传感器组合；记录取帧、位姿对齐、失败判据和耗时统计口径。

### 源码运行时序图

**不适用**：官方入口 https://github.com/hku-mars/FAST-LIVO-RS 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 实验与评测

| 证据 | 读法 |
|---|---|
| 自采 9 条（Table II） | 6 条 Hesai JT128、3 条 Livox Avia；同款 RS 相机读出约 49.6 ms，PTP 硬同步。两条 JT 有动捕，使用轨迹 RMSE；其余七条用回返 E2E，不能混合平均。 |
| 剧烈抖动 AVIA-O2（Table II） | 完整方法 E2E 为 0.05 m；去掉自适应增广为 2.31 m，去掉行一致地图管理为 1.26 m，FAST-LIVO2 为 5.68 m。这个消融结果来自该序列。 |
| 外部数据（Table II） | GrandTour 四条序列中并非全部占优，例如 HEAP-1 的 RMSE 为 0.026 m，FAST-LIVO2 为 0.021 m。 |
| 每帧耗时（Table III） | 在文中 i7-10875H 条件下，JT 为 26.23 对 24.07 ms，Avia 为 24.73 对 22.43 ms（FAST-LIVO-RS 对 FAST-LIVO2）；不是整机控制链时延。 |
| 双相机重建（Table IV） | 固定 3DGUT，RS 图像降到 GS 分辨率。有效均值 PSNR / SSIM 依次为 RS 方法 + RS：26.80 / 0.832；FAST-LIVO2 + RS：25.07 / 0.802；FAST-LIVO2 + GS：27.32 / 0.830。大漂移的 JT-O1 在 FAST-LIVO2 + RS 下无有效重建，该列均值少一条。相机光心不同，不是纯渲染器的同视点对照。 |

## 结论

对采用逐行曝光相机的紧耦合里程计，按行建模能改善若干剧烈运动和弱几何场景的结果，但不能代替相机读出标定、时钟同步、独立轨迹真值或同协议验证。

## 局限、对比与复现边界

- [FAST-LIVO2](./paper-rcl-2408-14035-fast-livo2-fast-direct-lidar-inertial-visual-odo.md) 是顺序更新和直接法基线，本篇独立贡献是逐行时间几何；[FAST-LIO](./fast-lio.md) 是激光雷达与惯性融合路线，不是 RS 实现。
- 同步 RS/GS 的 Table IV 和 Table II 的输入协议不同，例如 Table II 的 JT-O1 FAST-LIVO2 E2E 为 704.59 m，而 Table IV 的降采样 RS 输入为 186.51 m，不能互换作为同一消融对照。
- 截至 2026-12-09，官方展示仓公开接收稿、图与演示。维护者 12 月 3 日宣布已处理首批代码申请，后续分批发邀请；这不是公开开源。AVIA+RS、JT+RS 自采数据与标定外参仍无公开下载。未申请源码或运行回放；流程图来自论文而非源码调用链。

## 关联页面

- [里程计与激光雷达融合定位](../methods/lidar-odometry-fusion.md)：点面约束、去畸变与多源时间对齐。
- [机器人状态估计工作流](../methods/robot-state-estimation-workflow.md)：区分传播、观测更新与部署验收。
- [FAST-LIVO](./paper-fast-livo.md)：同组直接 LIVO 路线的早期工作。

## 参考来源

- [v2 全文归档](../../sources/papers/fast-livo-rs_arxiv_2611_40722.md) · [arXiv PDF](https://arxiv.org/pdf/2611.40722v2) · [期刊 DOI](https://doi.org/10.1109/LRA.2026.3747596)
- [作者项目页](https://haodazhu.com/projects/fast-livo-rs/) · [MaRS Lab 官方展示](https://github.com/hku-mars/FAST-LIVO-RS) · [GrandTour 官方数据](https://grandtour.leggedrobotics.com/dataset)

## 推荐继续阅读

- [LiDAR SLAM 选型对比](../comparisons/lidar-slam-lio-vio-selection.md)：对照纯 LiDAR、LIO 和视觉融合路线。
- [GrandTour 采集与示例仓](https://github.com/leggedrobotics/grand_tour_dataset)：用于核对公开数据接口，不是 FAST-LIVO-RS 源码。
