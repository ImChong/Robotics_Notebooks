---
type: method
tags: [egocentric, hand-pose, 3d-vision, data-engine, manipulation, imitation-learning, vla, macrodata, wilor, hawor]
title: Macrodata Egocentric Hand-Action Pipeline
summary: "Macrodata Labs 工程博客给出的 RGB-only 开源配方：保守 WiLoR 检测 + 时序 HaWoR 手重建 + 窗口化 VGGT-Omega 度量相机轨迹与窄后处理，把 egocentric 视频变成世界系 21 关节度量手轨迹；HOT3D Action MPJPE 52.04 mm、81.23% 覆盖、15.53 FPS@H100。"
updated: 2026-12-29
status: complete
related:
  - ../entities/paper-hoi-world.md
  - ./wilor.md
  - ./egoscale.md
  - ./auto-labeling-pipelines.md
  - ./imitation-learning.md
  - ./vla.md
  - ../concepts/state-estimation.md
  - ../concepts/motion-retargeting.md
  - ../entities/paper-vidihand.md
  - ../entities/paper-hand-visibility-detector.md
  - ../entities/perceptron-egocentric.md
  - ../overview/ego-category-01-data-collection.md
  - ../overview/ego-category-02-human-to-robot.md
  - ../queries/dexterous-manipulation-data-pipeline.md
  - ../tasks/manipulation.md
  - ../entities/paper-agenticstar.md
sources:
  - ../../sources/blogs/macrodata_egocentric_video_3d_hand_actions.md
  - ../../sources/sites/macrodata-co.md
  - ../../sources/repos/hawor.md
  - ../../sources/repos/wilor.md
  - ../../sources/papers/hand_visibility_detector_arxiv_2608_11574.md
original:
  - ../../sources/blogs/macrodata_egocentric_video_3d_hand_actions.md
  - ../../sources/sites/macrodata-co.md
---

# Macrodata Egocentric Hand-Action Pipeline

**Macrodata Labs**（[博客 2026-08-06](https://macrodata.co/blog/turning-egocentric-video-into-3d-hand-actions)）公开了一套 **RGB-only** 开源组件配方：把第一人称操作视频重建为 **共享世界系中的度量双手轨迹**，作为机器人策略的 **动作监督中间表示**（co-embodiment），并在 **HOT3D** 上用轨迹级 **Action MPJPE** 做可复现选型。

## 一句话定义

在 **≥75% 直接覆盖** 与 **≥15 FPS@H100** 约束下，用 **保守 WiLoR 检测 + 时序 HaWoR MANO 重建 + 窗口化 VGGT-Omega（depth-derived Sim(3) 拼接）+ 投影一致的窄后处理**，把 monocular egocentric RGB 转为每手 **21 度量 3D 关节** 的 1 秒相机相对 action chunk；选定配方 **52.04 mm Action MPJPE / 81.23% / 15.53 FPS**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MPJPE | Mean Per-Joint Position Error | 关节位置平均欧氏误差；本文扩展为轨迹级 Action MPJPE |
| MANO | Hand Model with Articulated and Non-rigid deformations | 参数化手模型；HaWoR 预测形状/指姿后再解 21 关节 |
| RGB | Red-Green-Blue | 仅彩色单目视频；不用测量深度/LiDAR/立体/IMU |
| SLAM | Simultaneous Localization and Mapping | HaWoR 原用 DROID-SLAM；本文改为前馈 VGGT 窗 |
| Sim(3) | Similarity Transform in 3D | 旋转+平移+均匀尺度；用于对齐相邻 VGGT 窗 |
| VLA | Vision-Language-Action | 视觉-语言-动作策略；用 1 秒 action chunk 对齐训练接口 |
| FPS | Frames Per Second | 端到端吞吐；门槛 15 FPS on H100 |
| HOT3D | Hands in Objects in 3D | 光学标记真值的 Aria/Quest egocentric 基准 |

## 为什么重要

- **填「像素多、动作少」的缺口：** 遥操作给干净 state–action，但难扩到 \(10^7\)–\(10^8\) h 量级 egocentric 语料；要把人视频当监督，必须先恢复 **度量手运动** 并去掉 **头动混入手动**。
- **把开源栈放到同一工程标尺上：** 不只报单帧手姿态，而用 **Action MPJPE + 覆盖 + 吞吐** 同时卡质量与成本（30 FPS 视频对应 ≤2 H100·h / 视频小时、约 <$10/h）。
- **误差诊断可行动：** Shapley 归因显示剩余误差主要由 **相机系手（尤其腕深）** 贡献，而非相机轨迹——指导下一步该换检测/手模型还是几何模块。

## 核心原理

- **输入与输出：** 输入单目 egocentric RGB 视频（如有内参标定则利用，推理不使用实测深度、LiDAR、双目或 IMU）；输出固定共享世界系下每手 **21 个度量 3D 关节**（1 腕 + 20 指），并按起始帧 \(t\) 切片为 **1 秒未来 action chunk**（变回 \(t\) 时刻相机系以对齐 VLA 策略接口）。
- **世界系融合（解耦头动与手动）：** 先分别估计相机系手部关节 \(\mathbf p^C_{t,h,j}\)（时序 HaWoR 预测腕位姿、MANO 形状与指姿后经前向运动学解码）与度量相机外参 \((R^{C\to W}_t, \mathbf t^{C\to W}_t)\)，再统一映射到首帧定义的共享世界系：
  \[\mathbf p^W_{t,h,j} = R^{C\to W}_t \mathbf p^C_{t,h,j} + \mathbf t^{C\to W}_t\]
- **Action MPJPE 评测标尺：** 对每个合格起点–手对 \((t,h)\in\mathcal C\)，将预测与真值的未来 1 秒轨迹分别锚定到各自 \(t\) 时刻相机系，**不做 Procrustes 对齐或尺度归一化**，直接在可见未来帧 \(\mathcal V_{t,h}\) 与 21 关节上求平均欧氏距离（mm）：
  \[E_{\mathrm{action}} = \operatorname*{mean}_{(t,h)\in\mathcal C}\left[\operatorname*{mean}_{i\in\mathcal V_{t,h},\, j\in\{1,\ldots,21\}} \|\hat{\mathbf p}_{t,h,i,j} - \mathbf p_{t,h,i,j}\|_2\right]\]
  缺失帧先按分段线性插值 / 首尾边界外推填密后再算分，确保「只报简单帧」不会拉高覆盖外误差。
- **窗口化 VGGT-Omega 的 depth-derived \(\mathrm{Sim}(3)\) 拼接：** 顺序 SLAM（DROID-SLAM + Metric3D）占基线 **61.7%** 耗时；改用前馈 VGGT-Omega 以 **200 帧窗 / 40 帧重叠 / 416 px** 分窗推理。对相邻窗 \(A,B\) 的重叠帧，利用各自预测深度与内参反投影得到配对 3D 场景点，拟合均匀尺度相似变换 \(\mathrm{Sim}(3)\)（\(s,\mathbf R,\mathbf q\)）将 \(B\) 变换至 \(A\) 坐标系，并在重叠帧做线性融合。
- **保持 2D 投影不变的窄后处理：** (1) 对相机平移做 3 帧二项滤波 \(\tilde{\mathbf c}_t = (\mathbf c_{t-1} + 2\mathbf c_t + \mathbf c_{t+1})/4\)（旋转不变）；(2) 按 clip 均值骨长做 \(\pm 3.5\%\) 有界缩放，并沿原相机射线同步调整腕深以保持物理投影一致；(3) 沿原相机射线优化每条连续轨迹的腕深，平衡「贴近 HaWoR 原始预测（由归一化至 \([0.5, 1.5]\) 后取 8 次方的检测置信度加权）」与「世界系三帧二阶差分加速度惩罚（\(\lambda=0.2\)）」，不改变 2D 重投影与手指屈伸。

## 主要技术路线

| 模块 | 要点 |
|------|------|
| **动作目标** | 每手 **21 度量 3D 关节**（腕 + 20 指），机器人无关；夹爪/[Motion Retargeting](../concepts/motion-retargeting.md) 表示可后派生 |
| **世界系融合** | [状态估计](../concepts/state-estimation.md) 式拆分：相机系手 × 度量相机轨迹 → 共享世界系，避免头动混入手动 |
| **VLA 切片** | 从帧 \(t\) 取未来 **1 秒**，再变回 \(t\) 相机系；**Action MPJPE** 不做 Procrustes，保留尺度与相对运动误差 |
| **检测** | 保守 [WiLoR](./wilor.md)（conf ≥ 0.75；≤4 帧间隙 IoU ≥ 0.20） |
| **手重建** | 时序 HaWoR MANO（16 帧 / 8 重叠），显著优于逐帧 WiLoR/HaMeR |
| **世界几何** | 窗口化 VGGT-Omega（200/40/416px）+ depth-derived **Sim(3)** 拼接，替换 DROID-SLAM+Metric3D |
| **后处理** | 仅投影一致修正（相机平移滤波、骨长/腕深）；拒绝直接关节平滑 |

### 流程总览

```mermaid
flowchart TB
  VID[Egocentric RGB video]
  DET[WiLoR detect<br/>conf ≥ 0.75<br/>≤4-frame gap IoU≥0.20]
  HAND[HaWoR temporal MANO<br/>16-frame / 8-overlap]
  CAM[VGGT-Omega windows<br/>200 / 40 overlap / 416px]
  ALIGN["Depth-derived Sim(3)<br/>+ linear blend"]
  FUSE[World-space fusion<br/>R,t · p_cam]
  POST[Camera binomial filter<br/>bone-scale ±3.5%<br/>ray wrist-depth λ=0.2]
  OUT[Metric 21-joint<br/>hand-action trajectory]

  VID --> DET --> HAND
  VID --> CAM --> ALIGN
  HAND --> FUSE
  ALIGN --> FUSE --> POST --> OUT
```

### 选定开源配方（相对官方 HaWoR）

| 阶段 | HaWoR 原栈 | Macrodata 选定 |
|------|------------|----------------|
| 检测/跟踪 | WiLoR + BoT-SORT 类关联 | WiLoR + **保守短间隙**（0.75 / 4 帧 / IoU 0.20） |
| 相机系手 | 时序 HaWoR | **保留** HaWoR（显著优于逐帧 WiLoR/HaMeR） |
| 世界几何 | DROID-SLAM + Metric3D | **VGGT-Omega** 窗 + depth-derived **Sim(3)** |
| 缺口填充 | learned motion infiller | 导出保留显式缺失；评测用线性插值 |
| 后处理 | — | 相机平移轻滤波 + 骨长/腕深窄修正；**拒**关节平滑 |

## 源码运行时序图

**不适用**：本页主体是 Macrodata Labs 博客给出的「WiLoR 检测 + HaWoR 手重建 + 窗口化 VGGT-Omega 拼接 + 窄后处理」组合配方，而 Macrodata 自家端到端编排仓、专有检测器与权重均未开源（见 [sources/sites/macrodata-co.md](../../sources/sites/macrodata-co.md)），不存在可对照的官方入口。核对上游组件仓库：`ThunderVVV/HaWoR@66c7d41` 的入口是 `python demo.py --video_path ./example/video_0.mp4 --vis_mode world`，内部仍用 masked DROID-SLAM 做相机轨迹，`rolpotamias/WiLoR@fcb9113` 只是检测与单帧重建 `demo.py`；两仓（2026-12-07 核对，grep 全部 `.py` 与 `.md`）均无 VGGT-Omega 窗口化、depth-derived Sim(3) 拼接与投影一致后处理的实现，因此画任何「本页配方」的源码时序图都会臆造调用关系。各上游组件的运行入口见 [HaWoR 源码归档](../../sources/repos/hawor.md) 与 [WiLoR](./wilor.md)。

## 工程实践

### 端到端数字（10× HOT3D Aria episode）

| 系统 | Action MPJPE | Direct coverage | FPS@H100 |
|------|--------------|-----------------|----------|
| 官方 HaWoR（infiller off） | 59.12 mm | 87.11% | 3.34 |
| 初始无对齐 VGGT + HaWoR | 90.73 mm | 89.14% | 25.01 |
| **选定配方** | **52.04 mm** | **81.23%** | **15.53** |

相对 HaWoR：**误差约 −12%**，吞吐约 **4.6×**。

### 关键旋钮（博客消融摘要）

- **几何窗与拼接：** 30 帧重叠下，Camera-center `Sim(3)` 会崩到 125.46 mm，而 **depth-derived `Sim(3)`** + 线性融合降至 62.96 mm（`SE(3)` 为 66.78 mm；只保前窗为 66.92 mm）。扩大窗长/重叠（60→200 帧、30→40 重叠）并把输入桶调到 416 px 后，相机阶段降至 **55.60 mm**（仍 ≥15 FPS）。
- **检测阈值与短间隙：** 并非越严越好——阈值 0.80 覆盖掉至 70.87%（误差升至 57.69 mm），0.25 引入过多坏框（61.44 mm）；**0.75** 为拐点（53.75 mm / 78.71%）。同侧 ≤4 帧间隙内按线性插值框 IoU ≥ **0.20** 放行 0.10–0.75 提议，将覆盖拉回 **81.23%** 且误差略降至 53.7503 mm。
- **激进 tracker（ByteTrack / BoT-SORT / SAM2 / EdgeTAM）：** 覆盖虽可升至 83.7%–84.4%，但难帧进入 HaWoR 后 3D 误差反而退化至 54.35–54.61 mm，前沿不优于保守规则。
- **后处理（45 组消融）：** 直接对关节做均值/高斯平滑会把加速度误差降到 4.90 mm/frame²，却抬高 Action MPJPE（53.70 → 54.02–54.66 mm）；仅对 **不破坏 2D 投影** 的量（3 帧相机二项滤波 + clip 均值骨长 ±3.5% + 射线腕深 \(\lambda=0.2\)）做窄修正，Action MPJPE 降至 **52.07 mm**、加速度误差降至 **7.22 mm/frame²**。

### 开源与产品边界

| 层级 | 状态（2026-12-07 复核） |
|------|------------------------|
| 博客公开的组件配方 | **可按上游复现**（WiLoR / [HaWoR](../../sources/repos/hawor.md) / VGGT-Omega 等） |
| Macrodata 端到端编排仓 / 专有模型 | **确认未开源**；后续于 2026-11-10 推出闭源托管模型 **MacroHands**（Mono/Stereo），GitHub 组织仅公开通用框架 `refiner`，仍通过 [Contact](https://macrodata.co/contact) / 免费样例标注提供服务 |
| 评测数据 | [HOT3D](https://huggingface.co/datasets/projectaria/hot3d)（非 Macrodata 资产，10 段完整 Aria episode 共 19,350 帧 @30 Hz） |

详情见 [sources/sites/macrodata-co.md](../../sources/sites/macrodata-co.md)。

## 局限与风险

- **覆盖代价：** 选定配方直接覆盖 **81.23%**，低于原 HaWoR 的 87.11%——质量换「少报难帧」，且导出结果保留显式缺失，部署仍需下游策略或插值器处理缺失帧（博客评测显示 HaWoR / EgoInfinity 的 learned infiller 均未稳定优于线性插值）。
- **误差地板在手，不在相机：** 直接预测子集（总计 39.20 mm）上的 Shapley 归因显示，相机系手预测占 **32.35 mm**（腕平移 18.08 mm、掌/腕朝向 8.71 mm、指关节屈伸 3.58 mm、手尺度 1.98 mm），而相机轨迹仅占 **6.86 mm**；按坐标轴拆解，深度 z 轴贡献 **16.82 mm**（约 **43%**），高于 x（11.52 mm）与 y（10.86 mm）。
- **大头动与窗边界敏感：** 相机平移 >10 cm 时相机相关误差由 <2 cm 的 5.74 mm 跳升至 **25.09 mm**；旋转 >10° 时由 <2° 的 5.79 mm 升至 **16.50 mm**（跨 VGGT 窗边界本身仅 13.29 mm vs 12.42 mm）。
- **HOT3D ≠ 客户域：** 手套、腕部相机、非穿戴者手（或赤脚误检）等场景会使 WiLoR 失效；博客承认为此自研专有检测器。
- **非完整人→机闭环：** 重建轨迹可当 co-embodiment 监督；**本体 retarget / IK / 控制** 未评测。勿与 [EgoScale](./egoscale.md) 的「人数据预训练 VLA」或 [Perceptron Egocentric](../entities/perceptron-egocentric.md) 的「子任务语义分段」混为一谈。
- **复现风险：** 无官方 Macrodata 编排仓时，窗拼接与后处理细节需严格按博客消融复刻，否则易回到 ~90.73 mm 的断裂轨迹区。

## 关联页面

- [HOI-World](../entities/paper-hoi-world.md)：用首帧几何和视频联合生成显式手物对应，再恢复参数化运动。

- [Ego2Dex](../entities/paper-ego2dex.md)：以人手关键点和四类机器人手关节姿态共享32D潜空间，预训练世界动作策略后仍需适配目标手型和示范。

- [从第一视角人类数据学习通用灵巧世界动作模型](../entities/paper-dexwam.md)

- [State Estimation](../concepts/state-estimation.md) — 手/相机分轨估计与世界系融合的感知语境
- [Motion Retargeting](../concepts/motion-retargeting.md) — 21 关节度量轨迹到机器人手/夹爪的下游接口
- [WiLoR](./wilor.md) — 检测与逐帧重建基线；本配方只用其 **检测头** 并提高置信门槛
- [HaWoR 源码归档](../../sources/repos/hawor.md) — 时序 MANO / 原世界重建基线
- [EgoScale](./egoscale.md) — egocentric 腕–手监督规模化进 VLA 的另一条主线
- [ViDiHand](../entities/paper-vidihand.md) — video diffusion 先验、无 detector 的 egocentric 双手 4D 对照
- [MINT](../entities/paper-mint-ego-world-space-camera-hand-motion.md) — 单模型联合世界系相机+双手，摊销 WiLoR/HaWoR/SLAM 级联（已开源 Web Viewer）
- [Hand Visibility Detector](../entities/paper-hand-visibility-detector.md) — 单帧逐关节可见性，可作检测后的按点门控
- [Auto-labeling Pipelines](./auto-labeling-pipelines.md) — 语义/成功标签数据引擎；本页侧重 **几何动作轨迹**
- [Perceptron Egocentric](../entities/perceptron-egocentric.md) — Macrodata **WGO** 子任务标注对照生态
- [Ego 数据采集](../overview/ego-category-01-data-collection.md) / [人→机器人](../overview/ego-category-02-human-to-robot.md)
- [灵巧操作数据管线 Query](../queries/dexterous-manipulation-data-pipeline.md)
- [AgentSTAR](../entities/paper-agenticstar.md) — 同用 HOT3D，但任务是物体形状与 6-DoF 位姿重建，而非手轨迹

## 参考来源

- [macrodata_egocentric_video_3d_hand_actions.md](../../sources/blogs/macrodata_egocentric_video_3d_hand_actions.md) — 本页主编译来源
- [macrodata-co.md](../../sources/sites/macrodata-co.md) — 公司页与开源边界核查
- [hawor.md](../../sources/repos/hawor.md) — HaWoR 上游
- [wilor.md](../../sources/repos/wilor.md) — WiLoR 上游
- 官方博客：<https://macrodata.co/blog/turning-egocentric-video-into-3d-hand-actions>

## 推荐继续阅读

- HaWoR 项目页：<https://hawor-project.github.io/>
- HOT3D 数据集：<https://huggingface.co/datasets/projectaria/hot3d>
- WiLoR 项目页：<https://rolpotamias.github.io/WiLoR/>
