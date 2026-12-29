---
type: entity
project_id: uspace
arxiv: "2612.41456"
project: "https://h-embodvis.github.io/Uspace/"
code: "https://github.com/H-EmbodVis/Uspace"
tags: [paper, mllm, spatial-reasoning, reconstruction, streaming]
status: complete
updated: 2026-12-29
summary: "Uspace 从共享因果多模态隐状态恢复流式几何并判断何时回答空间问题。"
original:
  - ../../sources/papers/uspace-arxiv-2612-41456.md
sources:
  - ../../sources/papers/uspace-arxiv-2612-41456.md
  - ../../sources/repos/uspace.md
  - ../../sources/sites/uspace.md
  - ../../sources/models/uspace.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
  - ./paper-vggt-visual-geometry-grounded-transformer.md
---

# Uspace：统一流式空间推理与在线3D重建

[论文](https://arxiv.org/abs/2612.41456) · [项目页](https://h-embodvis.github.io/Uspace/) · [源码](https://github.com/H-EmbodVis/Uspace) · [4B权重](https://huggingface.co/Catalan258/Uspace-4B) · [9B权重](https://huggingface.co/Catalan258/Uspace-9B)

## 一句话定义

用同一个因果视觉语言模型既恢复每帧深度、相机位姿和尺度，也回答空间问题并选择答复时机。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MLLM | Multimodal Large Language Model | 多模态大语言模型 |
| KV | Key-Value Cache | 历史注意力键值缓存 |
| DPT | Dense Prediction Transformer | 稠密输出头 |
| ATA | Answer Timing Accuracy | 作答时机评分 |
| ATE | Absolute Trajectory Error | 轨迹误差 |
| LoRA | Low-Rank Adaptation | 低秩参数适配 |

## 为什么重要

将几何监督和语言推理统一，让空间感知结果可见可测；相较外挂3D模型无需每帧执行两个骨干。适合研究机器人场景理解，不是低层控制器。

## 核心原理

- StreamLink 在ViT末尾插入4层历史注意，16像素patch级关联首帧锚点、滑窗8帧、全部历史相机token后再合并；残差零初始化。
- 同一Qwen3.5因果序列交替视觉token、相机query与对话。DPT输出稠密深度，相机头输出平移、四元数、FoV（9维），尺度头预测米制尺度；以首帧平均有效深度为尺度基准。主模型语言输出三状态Silence/Standby/Response。
- 一阶段训练36数据集/190.8K几何序列与995K语言样本；几何rank占比95→30%，几何深度、位姿、尺度、辅助位姿和语言损失联合，ViT与rank16 LoRA可训练。

## 流程总览

```mermaid
flowchart TD
 I["新 RGB 帧"] --> V["ViT 16像素 patch"]
 C["锚点 + 8帧窗口 + 相机历史"] --> S["StreamLink"]
 V --> S
 S --> M["patch合并与相机query"]
 M --> L["共享因果 Qwen3.5"]
 Q["当前问题"] --> L
 L --> D["深度和相机尺度"]
 L --> A["等待或回答"]
 D --> P["投影累计点云"]
```

## 实验结果与基线对比

| 评测条件 | Uspace-4B（作者报告） |
|---|---|
| Co3Dv2 10张随机顺序图 AUC@30 | 75.80 vs CUT3R 75.35 |
| KITTI视频深度 δ1 | 0.944 vs CUT3R 0.883 |
| VSI-Bench 32帧 | 74.2 vs Qwen3.5-4B 54.4 |
| OST / Stream3D | 65.9 / 67.5；ATA 96.1 |
| ScanNet 无尺度拟合 ATE | 0.077 m vs CUT3R 0.121 m |
| H100图模式 32/90/360帧 | 31/33/40 ms，11/11/14 GiB |

9B MindCube-Tiny 92.5 vs 4B 88.8，但VSI略低74.0。在线重建遇大视角差错显著，离线多视角模型整体几何仍可领先。

## 工程实践与代码执行时序

```mermaid
sequenceDiagram
 participant U as 调用方
 participant S as StreamSession
 participant E as 流式引擎
 participant F as FrameResult
 U->>S: ask 已选问题
 U->>S: add_frame image,t
 S->>E: observe 当前帧与待答问题
 E-->>S: geom,state,probs
 alt response
 S->>E: decode answer
 E-->>S: text
 else silence 或 standby
 S->>S: 保存状态
 end
 S-->>F: depth,c2w,K,state,answer
 F-->>U: 当前帧结果
```

输入PIL/uint8 RGB/路径以及秒时间戳；输出H×W米制z-depth、4×4 OpenCV c2w、3×3内参、回答状态、字符串，置信字段None。点云去飞点和体素采样只是后处理，不是尺度/位姿优化。官方图模式计时只包括无待答问题的模型操作；预处理、回答逐token和约300ms图捕获额外计。真实空间QA 1fps采样，不能解读为30Hz机器人反馈。

## 局限与风险

权重文件总量4B约10.59GB/9B20.66GB，4B H100实测峰值11–14GiB，非RTX3070 8GB可直接部署证据。训练索引/部分预处理缺失；公开代码及权重不意味着完整可重复。原始自测因torch缺失未运行；四个合成numpy几何断言通过，不代表网络推理。几何缓存随视频增长，跨大视角相对位姿仍易折叠；不是碰撞安全保证。原版代码Apache-2.0，部分第三方组件非商用。

## 结论

同一隐状态可同时产出语言和显式几何，并且几何监督可改善空间问答；评价部署须分别测量数据新鲜度、几何误差、推理时延和下游控制结果。

## 关联页面

- [视觉3D重建](../methods/visual-3d-reconstruction.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- [VGGT](paper-vggt-visual-geometry-grounded-transformer.md)

## 参考来源

- [论文通读](../../sources/papers/uspace-arxiv-2612-41456.md)
- [源码核对](../../sources/repos/uspace.md)
- [项目页](../../sources/sites/uspace.md)
- [权重](../../sources/models/uspace.md)

## 推荐继续阅读

- [原文附录的尺度、评测和失败分析](https://arxiv.org/html/2612.41456v1)
