---
type: entity
project_id: mlx-gnm
code: https://github.com/vanch007/mlx-gnm
weights: https://huggingface.co/vanch007/GNM-MLX
institution: Vanch Ye
tags: [mlx, apple-silicon, facial-landmarks, 3d-reconstruction, inference, face-model]
status: complete
updated: 2026-12-30
summary: "Apple Silicon 的 GNM v4 社区 MLX 移植：同机 GLR ViT-Large 单模块前向比 LiteRT CPU 快 70.81×，但完整单目视频作者实测约 1.36fps；含头部几何与表情参数拟合、OpenXR 表情映射及扩展全身动捕。"
original:
  - ../../sources/repos/mlx-gnm.md
sources:
  - ../../sources/repos/mlx-gnm.md
related:
  - ./gnm-prediction.md
  - ./gnm-head.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/ai-model-serving-inference.md
---

# mlx-gnm：Apple Silicon 上的 GNM v4 推理与拟合

## 一句话定义

Vanch Ye 把 Google 的 GNM v4 单目头部回归、参数化网格、拟合与表情映射迁移到 Apple MLX / Metal，并扩展全身动捕；70.8× 指某个网络前向的 CPU/GPU 对照，不是整条重建链加速。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GNM | Generative aNthropometric Model | 参数化统计人体模型 |
| GLR | GNM Landmark Regressor | 预测 729 个二维人脸/口腔标志点及不确定度 |
| GMR | GNM Mesh Regressor | 给出头部网格参数初值 |
| ROI | Region of Interest | 人脸感兴趣区域 |
| RMSE | Root Mean Square Error | 此处为像素重投影均方根误差 |
| LBS | Linear Blend Skinning | 按关节与蒙皮权重生成姿态网格 |

## 为什么重要

这是设备专用后端的工程迁移例子：同一个感知模型把上游 TFLite 与 JAX 路径改成 MLX，保留输入输出参数契约，可用于 Mac 本地头像、社交机器人表情映射和数字人数据预处理。原始模型不需重新训练；面部网格和表情输出仍需与实际角色 rig、传输及控制器分别对齐。

## 核心机制与流程总览

```mermaid
flowchart LR
    A["RGB 图像与人脸 ROI"] --> B["GLR：729 个二维关键点"]
    A --> C["GMR：身份、表情和姿态初值"]
    D["GNM v4 统计形状权重"] --> E["GNMShapeMLX 与重投影"]
    C --> E
    B --> F["MLXFitter：参数优化"]
    E --> F
    F --> G["17,821 顶点的 3D 网格"]
    F --> H["OpenXR：68 个表情权重"]
```

| 模块 | 输入及输出 |
|---|---|
| GLR | 448×448 ROI；729×2 坐标、729×1 标准差 |
| GMR | 252×252 ROI、可选相机内参；253 维身份、383 维表情、4×3 轴角、3 维平移 |
| GNMShapeMLX + Fitter | 统计基、关节与线性蒙皮；重投影误差、参数先验和解剖损失，通过自动微分和 Adam 修正参数 |
| OpenXRMapperMLX | 383 维表情向量映射到 68 个 Android OpenXR 表情权重，眼睛与头部姿态需独立驱动 |

核心后端从 TFLite FlatBuffer 提取图结构和张量，运行固定签名的 MLX 执行图，支持编译、常量缓存、按最后使用释放中间量和批处理 vmap。当前 GLR/GMR 大档 GPU 默认选择性 FP16 混合精度，不能将旧 FP32 benchmark 自动视为当前默认性能。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 调用方
    participant P as GNMPipeline.run
    participant L as GLRMLX
    participant R as GMRMLX
    participant S as GNMShapeMLX
    participant F as MLXFitter.fit
    participant O as OpenXRMapperMLX
    U->>P: image, box_center, box_size, intrinsics
    P->>L: predict_from_box
    L-->>P: landmarks 与 sigmas
    P->>R: predict_from_box
    R-->>P: 初始 GNM 参数
    P->>S: 生成初始顶点
    P->>F: fit 参数及重投影观测
    loop 参数迭代
        F->>S: 形状前向
        S-->>F: 顶点
        F->>F: 梯度和 Adam 更新
    end
    F-->>P: 拟合参数
    P->>S: 计算最终网格
    P->>O: pca_to_openxr
    O-->>P: 68 blendshapes
    P-->>U: PipelineResult
```

按固定版本 [pipeline.py](https://github.com/vanch007/mlx-gnm/blob/4eb7f36581af62c88512540a3d0a4b1699ab6f9b/mlx_gnm/pipeline.py) 建图；本 API 仍要求调用者提供脸框，缺省相机按 50° FOV 推断、关键点权重默认全 1，不是任意图像无条件高精度重建。转换权重与官方 GNM Head NPZ 在初始化时已准备好。

## 实测口径和复算

作者公开 [结果 JSON](https://github.com/vanch007/mlx-gnm/blob/4eb7f36581af62c88512540a3d0a4b1699ab6f9b/benchmarks/results_m3max.json)：Apple M3 Max、128GB 统一内存、MLX 0.33.0；README 标 FP32。对同一个预裁剪的 golden 输入、预热后多次执行取中位数，ViT 的 CPU 是 3 次、GPU 是 10 次，比较同机 Metal GPU 与 LiteRT CPU，不是两个 GPU 的对照。

| 模块 | MLX GPU | CPU 参考 | 比值 |
|---|---:|---:|---:|
| GLR edge_xxs | 8.198 ms | 121.167 ms | 14.78× |
| GLR vit_large | 152.709 ms | 10813.609 ms | 70.81× |
| GMR vit_large | 46.556 ms | 2726.932 ms | 58.57× |
| OpenXR mapper | 0.749 ms | 0.0346 ms | 0.046×（GPU 较慢） |
| Shape 单批编译 | 0.835 ms | 1.810 ms（JAX CPU JIT） | 2.17× |

GLR ViT-Large 相对原参考结果平均像素差约 0.000108px； GMR 四组参数余弦相似度约 1，属于数值一致性验证。MLXFitter 单脸 400 步耗时 3.620s，RMSE 从 10.654 降至 1.697px；JAX golden 做了 2000 步、0.907px，不同预算且没有成对耗时，不能比较拟合器速度。

完整头部视频：240 帧 / 输入 24fps / 512×512，初始化 400 步而后跟踪 50 步，作者统计耗时 176.76s（1.358fps），峰值 MLX 分配 5079.1MiB≈4.96GiB，单帧中位数 716.31ms、fit 450.57ms。峰值 MLX 内存不等于整机进程 RAM；源 24fps 不等于处理 24fps。

## 工程实践

- 用 [GNM Prediction](./gnm-prediction.md) 官方权重与参数约定作原始对照。社区已发布 [转换产物](https://huggingface.co/vanch007/GNM-MLX)，可用 HF CLI 下载到 artifacts；还需 GNM v4 NPZ。按固定版本分别核对单阶段数值差、真实图像精度、端到端延迟分布。
- 官方源码公开，README 和 pyproject 声明 Apache-2.0；当前仓库未有根 LICENSE 文本、GitHub API license=null，另需核实模型与资产归属。HF 模型卡标 Apache-2.0 且非 gated。训练扫描数据、原始 golden、视频未随 Git 发布。
- 附加 GNM Body 动捕支路接 SAM 3D Body/MHR 与 GMR 表情，再通过跨拓扑顶点对应、64 控制关节和 24 twist helper、分阶段拟合/平滑，得到骨长、形状、姿态、表情等可编辑资产。README 报告 448 帧舞蹈片段的 Stage B 11.03fps，皮肤顶点相对 MHR 中位误差 9.11mm；两者都不是完整系统吞吐或相对独立动捕真值的误差。无需以 Body 实验推断 Head 的速度。

## 局限与风险

- 作者社区项目不是 Google 新发布的训练模型，也未取得独立真实 3D 标注精度与机器人闭环结果；GPU/CPU 比值不可迁移到不同硬件、精度、推理引擎和分辨率上。
- 人脸遮挡时内部解剖主要受模型先验约束；不要将像素重投影或输出数值一致性解释为度量 3D 精度、身份识别或医学测量。
- 本次核算公开结果及源码静态路径，不具备 Apple Silicon / Metal 环境，未运行原推理与拟合。工程上需另验 p95/p99、长序列内存与角色绑定、端到端可用率。

## 关联页面

- [GNM Prediction](./gnm-prediction.md)：Google 官方影像到头部参数管线。
- [GNM Head](./gnm-head.md)：形状模型与解剖约束。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：区分几何测量与可视外观。
- [AI 模型推理与服务](../methods/ai-model-serving-inference.md)：后端性能与完整执行链分开验收。

## 参考来源

- [社区代码、权重、Benchmark 及核读范围](../../sources/repos/mlx-gnm.md)

## 推荐继续阅读

- [mlx-gnm 固定版本](https://github.com/vanch007/mlx-gnm/tree/4eb7f36581af62c88512540a3d0a4b1699ab6f9b)
- [Google GNM Prediction 项目页](https://google.github.io/GNM/prediction/index.html)
