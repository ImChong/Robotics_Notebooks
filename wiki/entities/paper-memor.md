---
type: entity
project_id: memor
arxiv: "2612.38632"
project: https://facebookresearch.github.io/memor/
code: https://github.com/facebookresearch/memor
weights: https://huggingface.co/facebook/memor
tags: [paper, spatial-intelligence, reconstruction, memory, tracking, navigation, meta, cmu]
status: complete
updated: 2027-01-01
summary: "Memor 用位姿与几何预训练的共享场景 token，供独立解码头查询三维重建、动态跟踪、语言定位、导航及新视图。"
original:
  - ../../sources/papers/memor-arxiv-2612-38632.md
sources:
  - ../../sources/papers/memor-arxiv-2612-38632.md
  - ../../sources/repos/memor.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-navigation-workflow.md
  - ./paper-uspace.md
  - ./paper-vggt-visual-geometry-grounded-transformer.md
  - ./paper-horizonstream.md
  - ./paper-lingbot-map-v2.md
  - ./paper-abot-n1.md
  - ./paper-wildtrack3d.md
---

# Memor｜面向空间智能的共享可查询场景记忆

[论文](https://arxiv.org/abs/2612.38632) · [交互项目](https://facebookresearch.github.io/memor/) · [官方代码](https://github.com/facebookresearch/memor) · [模型（需申请）](https://huggingface.co/facebook/memor)

## 一句话定义

Meta 与 CMU 将多视图 RGB 编码为共享、可追加的几何记忆，在冻结同一 6B backbone 后分别训练任务解码器，用不同查询读取空间信息，而非为每项任务重编码场景。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| ATE | Absolute Trajectory Error | 轨迹误差，关注对齐口径 |
| BA | Bundle Adjustment | 光束法平差 |
| SfM | Structure from Motion | 从多视图恢复结构及运动 |
| APD | Average Percentage of Points within Distance Threshold | 3D 点跟踪阈值内比例 |
| MPPI | Model Predictive Path Integral | 采样式模型预测控制 |
| NVS | Novel View Synthesis | 新视图合成 |

## 为什么重要

机器人回头、绕障、寻找离开视野的物体，都依赖长期空间上下文；当前视图并不完整。Memor 把重建、动态跟踪、语言指代与轨迹的共同几何基础放在可查询记忆中，降低任务之间重复编码的需求，但不是完整机器人操作或安全控制策略。

## 核心机制

- **编码：** 每视图用 DINO 初始化图像编码器，交替帧内及跨视图注意力形成无序 scene memory。离线双向处理；在线滚动因果分块，历史只存最后层 token，每块读取旧记忆并追加，旧 token 不会被重写。八层全局注意力的历史 KV 相比记忆 token 存储约 16 倍，节省 KV 不等于固定记忆长度。
- **读取：** 各任务使用查询经四层交叉注意力解码，独立点/patch 查询与共同自注意力的集合查询分别适用稠密输出和结构化位姿/轨迹。几何头分离局部点图、绝对相机姿态与全场景尺度；后续重观测可以重新读取先前视角改善旧位姿，类似回环更新而非显式图优化。
- **训练：** 365M 以上独立图像约 8.32M 场景，训练含重复采样 3.62B 图像 / 2.4T token / 54.5K GB300 GPU 小时；从 8 视角扩到 1024、约 1M token。阶段 3 冻结图像 encoder 与 decoder，仅训练记忆 transformer 的 bidirectional/causal 两种模式（readout forcing）；后续恢复联合训练，最终冻结 backbone 训练任务 decoder。训练数据描述为聚合而非完整可下载训练集。
- **规划：** 记忆不自带物理时间；导航 decoder 还读带时间戳的近期视图特征、估计速度及目标，用 10 次流匹配 Euler 步生成 16 个 SE(3) 路点（每 0.5 秒，8 秒）。评测用真实里程计或仿真本体位姿的相对平移拟合尺度，MPPI 追踪；不是直接输出关节指令或地图规划器替代保证。

## 流程总览

```mermaid
flowchart TD
  A["RGB 多视图或视频"] --> B["图像编码器"]
  B --> C["记忆 transformer：离线双向 / 在线因果分块"]
  C --> M["共享 SceneMemory"]
  M --> D["几何查询：点图、尺度、位姿"]
  M --> T["像素和目标视图查询：4D 跟踪"]
  M --> G["文本和三维点查询：grounding"]
  M --> N["时间、速度、目标和噪声路点"]
  M --> V["论文中新视图解码器"]
  N --> P["生成候选 SE(3) 轨迹"]
  P --> Q["尺度校准与本地跟踪控制"]
  A --> R["后续新帧"]
  R --> C
```

## 源码运行时序图

依据固定公开版本的 `Memor.build_memory`、`SceneMemory.extend`、`navigate_scene` 和 `NavigationDecoder.decode`；未发布新视图头不置入运行链路。

```mermaid
sequenceDiagram
  participant App as Caller
  participant Model as Memor
  participant Mem as SceneMemory
  participant Geo as GeometryDecoder
  participant Nav as NavigationDecoder
  App->>Model: build_memory RGB views
  Model-->>App: shared SceneMemory
  App->>Mem: extend new images
  Mem->>Mem: validate resolution and append tokens
  Mem->>Mem: invalidate epoch decoder cache
  App->>Geo: decode_poses memory and selected history
  Geo-->>App: native up-to-scale c2w history
  App->>Nav: navigate_scene goal, time, optional odometry
  Nav->>Mem: read and project shared tokens
  Nav-->>App: sampled SE3 poses and medoid
```

## 实验与评测

均为作者报告；对齐条件与指标不能混用。

| 项目 | 关键结果 | 条件 |
|---|---|---|
| TDX 23 数据集，194,127 样本 | 6B 位姿 AUC 79.7，pointmap inliers 54.6% | 2–128 视图；AUC 平均 5/15/30 阈值，几何相似对齐 |
| 长上下文 | B1–B2 AUC 72.9；B3 67.2，COLMAP 67.7/66.5 | 27 数据集，最高 2048 视图；Memor 未用 BA；AUC@1 COLMAP 仍领先 |
| 在线 TDX | 只预测一次 AUC 71.0，32 视图分块重读旧帧 79.8 | 离线 79.7；不是实时闭环延迟或永久不漂移 |
| WorldTrack | 动点 APD 84.3%（OpenD4RT 77.3%），在线 83.2% | 64 帧、4 数据集，中位数尺度对齐；在线每 16 帧追加 |
| 语言定位 | ScanRefer Acc@0.25 58.6%、@0.5 38.0%；OVSS mIoU 52.9 | RGB 输入；3D 标签训练；3D 点在评测时对齐；相机 pose 输入另列非同条件 |
| PointBench | 室内 90.4%、室外 77.3%；ABot-N1-RL 95.4/92.9% | 240/225 仿真回合；MPPI tracker，尺度由仿真里程计修正 |
| TartanDrive 2.0 | 路径代价/目标进展 1.112，VAMOS 1.811 | 记录场景开环路径（低为好）；50/100/200m，非实车 |
| 新视图 | TDX-Static 像素回归 PSNR 22.86dB；latent flow DreamSim 0.077；Cam×Time 回归 25.21dB | 无真值输入相机；生成细节可能并不真实，新视图不等于预测未来动力学 |

机场 34 秒视频（205 帧）演示重建、三名行人跟踪、标牌定位及利用渲染视角串联六段回程规划，非实机控制。SMERF 房间演示使用障碍筛选与全局规划/回退机制；导航结果不能全部归因于神经解码器。

## 结论

共享记忆可把多任务感知与导航的底座统一，但证据尤其支持几何感知与局部规划，而非通用具身策略。实际部署宜将路线生成与地图一致性、碰撞约束、定位及实时控制分别验收。

## 工程实践

- 公布代码和核心模型/几何、跟踪、语言定位、导航头（v1.0 alpha）；模型 manual gated，FAIR 非商业研究许可；2027 Q1 MIT 是源码未来计划，非已许可。权重约 44.59 GB 总文件，并非 GPU 运行显存，6B FP16 理论权重约 12 GB（未含 decoder/缓存），8GB RTX3070 不适合直接部署。支持 W8A16 + KV-INT8 不保证能装下；建议先做精简场景与量化显存实测。
- 几何输出 OpenCV 坐标、c2w，默认第一视角锚定。接入 ROS 2 时以相机外参和尺度对齐 map/odom/base_link；时间戳严格递增，重读旧姿态可能改动规划坐标。用外部局部避障及独立急停。
- PointBench 10 Hz 是仿真时钟：H200 测 1455 warm plans，中位整周期 1.41 s、解码 161ms，模型每次重建记忆；不能当作 100ms 实时规划。长流记忆线性增，缓存淘汰不移除历史。
- 本次下载固定源码后独立运行静态 import 契约测试逻辑及 compile：54/54 通过；未跑 PyTorch 模型、GPU 或真机。

## 与其他工作对比

在 TDX 长上下文位姿评测中，Memor 和 COLMAP 的相对表现随误差阈值变化。宽松阈值的汇总结果有利于 Memor，较严格的 AUC@1 仍由 COLMAP 领先。动态点跟踪另在 WorldTrack 上与 OpenD4RT 对照，报告经过尺度对齐的 APD。

## 局限与风险

Oxford Spires 多数和 VBR 全部超论文记忆 token 预算；KITTI 长程 ATE 67m（LingBot-Map 28.5m、HorizonStream 17.8m）。跟踪快运动、长遮挡、语言方位判定可能失败；新视图隐藏区域可能幻觉。训练脚本、评测套件及新视图生成代码暂未发布。内部训练语料未完整公开。无操控/开放问答/动作条件物理预测验证。

## 关联页面

- [三维重建](../methods/visual-3d-reconstruction.md)、[机器人导航](../methods/robot-navigation-workflow.md)
- [Uspace](./paper-uspace.md)、[VGGT](./paper-vggt-visual-geometry-grounded-transformer.md)、[HorizonStream](./paper-horizonstream.md)、[LingBot-Map 2.0](./paper-lingbot-map-v2.md)
- [ABot-N1](./paper-abot-n1.md)、[WildTrack3D](./paper-wildtrack3d.md)

## 参考来源

- [原文及交互补充材料](../../sources/papers/memor-arxiv-2612-38632.md)
- [公开代码和权重登记](../../sources/repos/memor.md)

## 推荐继续阅读

- [在线记忆与缓存](https://facebookresearch.github.io/memor/supplement/online-memory.html)；[导航评测协议](https://facebookresearch.github.io/memor/supplement/robot-navigation.html)
