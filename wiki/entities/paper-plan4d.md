---
type: entity
project_id: plan4d
tags: [paper, world-model, planning]
status: complete
updated: 2026-12-10
arxiv: "2611.26516"
venue: "NeurIPS 2026"
project: "https://fogradio.github.io/plan4d-project/"
code: "https://github.com/AMAP-ML/plan4d"
summary: "从场景和文字动作预测 RGB 视频及随时间变化的深度、相机参数、点云与场景流。"
original: ../../sources/papers/plan4d-arxiv-2611-26516.md
sources:
  - ../../sources/papers/plan4d-arxiv-2611-26516.md
related:
  - ../methods/generative-world-models.md
  - ../methods/visual-3d-reconstruction.md
  - ./paper-moge-4d.md
---

# PLAN4D：可用于规划的生成式四维世界 / Generative Plannable 4D Worlds

## 一句话定义

从场景和文字动作预测 RGB 视频及随时间变化的深度、相机参数、点云与场景流。

## 英文缩写速查

| 缩写 | 全称 | 说明 |
|---|---|---|
| VAE | Variational Autoencoder | 视频潜变量编码和解码 |
| DA3 | Depth Anything 3 | 三维几何预测骨干 |
| DPT | Dense Prediction Transformer | 用于构成稠密场景流预测头 |

## 为什么重要

视频好看不意味着三维几何可测量。共享潜变量让外观和几何来自同一次预测，便于检查预测的位移和表面，而不是重新对生成视频逐帧估深。

## 核心原理与方法

先给 Depth Anything 3 添加 DPT 场景流头，再把视频 VAE 潜变量经可学习投影接入 DA3 中间层，以特征蒸馏和几何监督对齐。随后联合训练 LongCat-Video 生成器与几何预测路径，使同一时空潜变量可解码为外观、几何和运动。

```mermaid
flowchart LR
  I["场景与文字动作"] --> L["LongCat-Video 预测共享潜变量"]
  L --> V["视频 VAE 解码 RGB"]
  L --> G["拼接投影与 DA3 解码"]
  G --> O["深度、相机、点云及场景流"]
```

## 工程实践

源码 Apache-2.0。[官方权重](https://huggingface.co/GD-ML/plan4d) 两个文件同样标 Apache-2.0，分别为拼接解码器和 LongCat DiT 的 LoRA；不含基础 LongCat、文本编码器、VAE 和 DA3。按 README 核对：直接调用 infer_pipeline.sh 忽略 LoRA 会使用基础视频模型。源码时序按 shell 和 Python 入口静态核对，未执行 GPU 推理。

```mermaid
sequenceDiagram
  participant U as 调用方
  participant S as infer_pipeline.sh
  participant Y as DiffSynth 推理入口
  participant M as 视频与几何分支
  U->>S: 传入条件及显式 LoRA 与几何权重
  S->>Y: 选择单条或批量入口
  Y->>M: 生成共享潜变量并解码
  M-->>U: 视频和几何导出
```

### 源码运行时序图

官方仓库 `AMAP-ML/plan4d` 提供基准运行与评测脚本 `Depth-Anything-3/training/eval_scene_flow_head.py`、`scripts/infer_pipeline.sh` 与 `inference_stitched_decode.py`（检出入口符号 `sanitize_import_paths, parse_args`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as Depth-Anything-3/training/eval_scene_flow_head.p
    participant HARN as scripts/infer_pipeline.sh
    participant AGT as inference_stitched_decode.py
    participant MET as cv2
    RUN->>HARN: Load benchmark manifest and task suite via sanitize_import_paths
    HARN->>AGT: Dispatch task observation and query parse_args
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 实验与评测

表 3 的 Dynamic Replica 上，深度 AbsRel 为 0.0696，TesserAct 为 1.289，Gen3R 为 0.2018。并非每项领先：HoiGen 的 Chamfer-L1 为 0.3325，Gen3R 为 0.2286（越低越好）。这些是离线生成质量，不能换算成机器人任务成功率。

## 对比

这不是闭环机器人规划器，也没有真机任务成功率。与主要重建已观测运动的 [MoGe-4D](./paper-moge-4d.md) 不同，它生成条件未来；画出的接触与轨迹不构成可执行性保证。

## 结论

适合作为几何感知的未来预测中间层，而不是直接下发控制。

## 局限与风险

应把场景流视作预测，物理一致性、时间累积误差与临场闭环仍须分别验证。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [MoGe-4D](./paper-moge-4d.md)

## 参考来源

- [原文及源码归档](../../sources/papers/plan4d-arxiv-2611-26516.md)

## 推荐继续阅读

- [作者项目页](https://fogradio.github.io/plan4d-project/)
