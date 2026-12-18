---
type: entity
project_id: paper-deltasr
arxiv: "2612.07397"
project: https://taruntomar122.github.io/deltasr/
code: https://github.com/TarunTomar122/deltasr
tags: [paper, computer-vision, video, inference]
status: complete
updated: 2026-12-18
summary: "DeltaSR 是因果 4 倍视频超分，运行时用活动阈值选择哪些块复用上一帧输出，并单独报告事件运算量与 GPU 实测延迟。"
original: ../../sources/papers/deltasr-arxiv-2612-07397.md
sources:
  - ../../sources/papers/deltasr-arxiv-2612-07397.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/video-generation-workflow.md
---

# DeltaSR：按画面活动量调节的脉冲视频超分 | Spiking Video Upscaling with Online Alertness Tuning

## 一句话定义

从 320×180 在线生成 1280×720，不需要等未来帧；活动低的区域复用上一帧结果，运行时调整阈值可换取不同的画质和事件运算量。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
| --- | --- | --- |
| VSR | Video Super-Resolution | 恢复低分辨率序列的空间细节 |
| MAC | Multiply–Accumulate | 论文用来统计每帧事件算量的乘加单位 |
| PSNR | Peak Signal-to-Noise Ratio | 比较超分图像与参考帧，单位 dB |
| CRF | Constant Rate Factor | H.264 测试流的压缩质量设定 |

## 为什么重要

固定机位的背景往往比前景变化慢，为每帧全图重复计算不一定值得。超分复用的是模型的前一帧输出，不是把当前帧全部冻结；慢变化、高运动和相机位移会改变复用收益。

## 核心机制

```mermaid
flowchart LR
    A["低分辨率当前帧"] --> B["运动对齐与继承递归状态"]
    B --> C["用学习阈值决定量化变化是否传播"]
    D["运行时阈值 tau"] --> E["选择低分辨率 4×4 网格中哪些块复用"]
    C --> E
    E --> F["更新活跃块，其余保持可复用输出"]
    F --> G["生成 4 倍分辨率帧并留存状态"]
    G --> B
```

基版使用 SPyNet 光流，DeltaSR-C 可改用 H.264 解码运动向量，并通过适配器使用残差信息、块有效性和 I 帧信号。逐通道学习阈值与推理时可改的块级阈值不是同一个参数。

## 实验与评测

| 对照 | v1 作者报告 |
| --- | --- |
| 干净视频通话 | tau 从 1 调到 8：49.5→17.0 G 事件乘加/帧，亮度 PSNR 34.23→33.40 dB；不重训 |
| 五组固定机位 H.264，CRF 23 | 相对 CDA-VSR 的 78.7 G/帧，DeltaSR-C 使用 11%–33% 的事件算量；MEVA 40 段为 8.4 G/帧、27.62 dB，对照 27.40 dB |
| GPU 延迟 | 单张 RTX 2080 Ti，融合 FP16 与 CUDA Graphs 下模型平均 21.5–23.2 ms；论文普通 GPU 路径仍执行约 112 G/帧的稠密算量 |

## 与其他工作对比

CDA-VSR 是压缩感知对照，不是 RTX 2080 Ti 上同机端到端延迟对照。论文也观察到在部分高运动或极低计算预算情形下，稠密方法或整帧复用方案占优。

## 结论

“省 3–9 倍”指特定固定机位数据上的事件乘加口径，不是显卡省电倍数，也不是端到端提速倍数。

- 用相同视频和相同评测质量比较 tau。
- 分别记录模型计算、解码编码及整链路延迟。
- 不向移动相机或未测 GPU 外推固定机位结果。

## 工程实践

按[模型推理与服务](../methods/ai-model-serving-inference.md)把模型计时和系统计时拆开，再用[视频工作流](../methods/video-generation-workflow.md)检查输入尺寸、码率与编解码代价。发布版包含基版与压缩版权重。固定源码的 [upscale_video.py](https://github.com/TarunTomar122/deltasr/blob/5ce3695d6124115aee7884883388f7f715f578f9/scripts/upscale_video.py) 可在缺失解码先验时退回 SPyNet；未实跑。

### 源码运行时序

```mermaid
sequenceDiagram
    participant C as upscale_video.py
    participant D as 解码与逐帧读取
    participant M as V4 与状态计数
    participant E as FFmpeg 编码器
    C->>D: 读取输入规格与解码能力
    C->>M: 选择检查点、运动来源和 tau
    loop 输入帧
        D-->>C: RGB 帧与可选解码先验
        C->>M: 执行带递归状态的超分
        M-->>C: 图像与每帧事件账本
        C->>E: 写入 720p RGB 数据
    end
    E-->>C: 输出 MP4，按需保存统计
```

## 局限

论文没有把事件 MAC 节省验证为事件硬件上的功耗下降。使用 H.264 CRF 23 的主要对照不能覆盖任意编码器、码率或活动分布。

## 关联页面

- [推理服务](../methods/ai-model-serving-inference.md)：检查模型延迟、吞吐和端到端链路。

## 参考来源

- [原论文、项目页、源码与模型卡归档](../../sources/papers/deltasr-arxiv-2612-07397.md)。

## 继续阅读

- 先看[论文 §5–6](https://arxiv.org/pdf/2612.07397v1)的计数定义，再核对 [模型卡](https://huggingface.co/tarat122/deltasr) 的权重差异。
