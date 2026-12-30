---
type: entity
project_id: gnm-prediction
project: https://google.github.io/GNM/prediction/index.html
code: https://github.com/google/GNM
code_scope: gnm/prediction
project_distinction: "GNM 仓库内独立发布的图像推理与拟合套件，有专用模型卡、权重和运行入口，不是 Head 几何模型的重复页面。"
institution: Google
tags: [facial-landmarks, face-model, 3d-reconstruction, open-source, google]
status: complete
updated: 2026-12-30
summary: "GNM Prediction 用 729 个二维关键点、单帧 GNM 参数回归和 JAX 跨帧拟合，从单目素材重建可驱动头部网格，并可导出 68 个 Android OpenXR 表情通道。"
original:
  - ../../sources/repos/gnm-prediction.md
sources:
  - ../../sources/repos/gnm-prediction.md
related:
  - ./mlx-gnm.md
  - ./gnm-head.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/wilor.md
  - ./mediapipe.md
---

# GNM Prediction：从单目影像到可驱动 3D 头模 / Monocular GNM Head Fitting

## 一句话定义

Google 在 2026-12-17 发布的本地图像推理与时序拟合套件，把照片或单目视频转换成 [GNM Head](./gnm-head.md) 的身份、表情和姿态参数，而非逐帧扫描真实内部解剖。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| GLR | GNM Landmark Regressor | 输出二维脸部和口腔关键点及不确定度 |
| GMR | GNM Mesh Regressor | 从裁剪图像估计网格参数初值 |
| ROI | Region of Interest | 单张人脸的输入框 |
| PnP | Perspective-n-Point | 通过对应的 2D/3D 点初始化刚体姿态 |

## 为什么重要

想做游戏角色驱动时，真正的接口是时序稳定的表情权重和头眼旋转，而不只是一个长得像人的静态网格。影像回归、几何先验和角色绑定可以独立验证。

## 核心原理

| 阶段 | 输入与输出 |
|---|---|
| GLR | 448×448 裁剪，729×2 的二维坐标及逐点不确定度；跟踪器更新 ROI。729 不是网格顶点数。 |
| GMR | 252×252 裁剪，可选相机内参；输出 253 维身份、383 维表情、4×3 轴角旋转和 3 维平移。单遍结果是拟合初值。 |
| JAX 拟合 | 用关键点重投影、参数先验、解剖和碰撞约束修正初值。视频共享一份身份，各帧有独立表情和姿态，并加时间平滑。 |
| OpenXR | 383 维表达映射到 Android 扩展 `XR_ANDROID_face_tracking` 的 68 个权重（63 面部 + 5 舌部）；模型卡说明 8 个 gaze 通道置零，眼睛和头部朝向另用关节旋转驱动。 |

```mermaid
flowchart LR
    A["照片或单目视频"] --> B["GLR：关键点和不确定度"]
    A --> C["GMR：相机空间参数初值"]
    B --> D["JAX 拟合：共享身份和时序约束"]
    C --> D
    D --> E["GNM 网格与头眼旋转"]
    D --> F["可选 OpenXR 表情映射"]
```

## 源码运行时序图

按 [fit_gnm_to_video.py 固定版本](https://github.com/google/GNM/blob/90ba15b0d4ab97c32414a363463f66e8e9215b18/gnm/prediction/examples/fit_gnm_to_video.py) 静态核对；这条 CLI 的默认产物是渲染覆盖视频，不自动导出游戏角色。

```mermaid
sequenceDiagram
    participant V as 视频脚本
    participant P as ProcessorPipeline
    participant J as FirstOrderFitter
    participant M as Mitsuba 可视化
    V->>V: 加载视频及 v4 模型
    V->>P: 处理视频帧
    P->>P: ROI 跟踪、GLR、相机初值、GMR、PnP
    P->>J: 优化观测和初始参数
    J-->>V: 返回逐帧参数与共享身份
    V->>M: 渲染叠加网格
    M-->>V: 写入输出视频
```

## 工程实践

先用官方合成样例检验 [视觉三维重建](../methods/visual-3d-reconstruction.md) 各阶段，不要把单帧回归或显示帧率误作完整拟合速度。GLR 两档权重约 33 MB 与 1.6 GB，GMR 约 1.9 GB；这是文件规模，不是 RAM/显存峰值。参考 [WiLoR](../methods/wilor.md) 的手部网格读法，将头部与手部的相机、坐标和时间戳分别校验；导给角色时核对通道名、眼骨和统一形状版本。

## 局限与风险

四框架指 Head 网格生成后端，不是整条感知栈原生支持四套；GLR/GMR 为 LiteRT/TFLite，完整拟合使用 JAX。缺失可见证据时，舌头及牙齿是模型约束下的估计，不能保证所有手机素材都准确，也不表示生物力学或医学测量。官方 Prediction 技术报告仍待发布。

## 关联页面

- [mlx-gnm](./mlx-gnm.md)：社区 Apple Silicon MLX 后端迁移；GLR 单模块 70.81× 原始 CPU 基线不等于完整拟合加速。

- [GNM Head](./gnm-head.md)：提供模型和解剖约束。
- [MediaPipe](./mediapipe.md)：不同的脸部标志点接口，不能靠点数直接对齐。

## 参考来源

- [官方发布、代码与核读范围](../../sources/repos/gnm-prediction.md)

## 推荐继续阅读

- [Google 的 Prediction 项目页](https://google.github.io/GNM/prediction/index.html)
