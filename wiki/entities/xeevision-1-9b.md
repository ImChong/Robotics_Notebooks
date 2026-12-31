---
type: entity
project_id: xeevision-1-9b
project: https://huggingface.co/XeeAGI/XeeVision-1-9B
tags: [vision, multimodal, token-compression, video-understanding, perception, foundation-model]
status: complete
updated: 2026-12-31
summary: "XeeVision-1-9B 在编码前按空间细节及跨帧变化分配非均匀视觉 token，一套 ViT/LLM 处理多尺度视觉；官方模型卡和演示公开（英文最新20案例，中文仍24案例），权重、推理代码、报告待发布。"
original:
  - ../../sources/models/xeevision-1-9b.md
sources:
  - ../../sources/models/xeevision-1-9b.md
related:
  - ../methods/robot-visual-perception.md
  - ../methods/ai-model-compression.md
  - ./paper-drivesink.md
---

# XeeVision-1-9B：时空自适应稀疏视觉语言模型

## 一句话定义

根据图像的局部细节及视频跨帧变化，在视觉编码前决定哪里看得更细、何时更新，把视觉 token 预算集中到信息丰富区域；定位为视觉理解模型，不直接输出机器人控制动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 联合理解视觉与语言 |
| ViT | Vision Transformer | 对局部视觉 token 做编码 |
| TTFT | Time To First Token | 从输入准备至首输出 token 的时间 |
| KV | Key-Value cache | 注意力缓存 |
| FPS | Frames Per Second | 输入视频帧率，不是决策频率 |
| RoPE | Rotary Position Embedding | 保留位置关系 |

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 晰见科技（PrimeVision / XeeAGI） |
| 官方入口 | [HF 组织](https://huggingface.co/XeeAGI) · [XeeVision-1-9B](https://huggingface.co/XeeAGI/XeeVision-1-9B) |
| 底座 | Qwen3.5-9B，重置3×3空间 merger |
| 版本 | [747d36c451fa2e9ad0ecce6367ae376a08a99f75](https://huggingface.co/XeeAGI/XeeVision-1-9B/tree/747d36c451fa2e9ad0ecce6367ae376a08a99f75)，2026-12-31；历史评测固定 5cf5f584 |
| 开放 | **模型卡、演示媒体已公开，权重、推理代码、技术报告 coming soon** |
| 许可 | 模型卡 CC BY-NC 4.0；权重/代码许可尚待发布 |

## 为什么重要

机器人连续传感器数据存在冗余，但最有价值的信息可能是很小、很快或被遮挡的目标。仅缩小每帧或固定抽帧会损失细节和瞬时事件。自适应编码前取样可降低视觉序列预算，同时保留高时空分辨率区域；代价是采样器的召回、时间戳和计算开销也必须进入验收。

## 核心原理与流程

官方卡称空间按纹理/文字等细节分配细粗 tile，时间按跨帧变化选择更新，选区统一重采样到48×48像素，位置及尺度用原 patch中心坐标/坐标间距表示。27层 ViT hidden1152、patch16、3×3 merger、temporal patch2、连续2D RoPE；32层 hybrid attention LLM（24 Gated DeltaNet + 8 full attention，hidden4096，16Q/4KV），原生 context262144。作者称两尺度训练可四尺度零样本推理且标准 dense ops 可用，尚无可执行证据。

```mermaid
flowchart TD
  A["高分辨率图像或多帧视频"] --> B["空间细节与跨帧变化采样"]
  B --> C["细粗局部区域统一重采样为48×48 tile"]
  C --> D["保留原位置及尺度坐标"]
  D --> E["共享 ViT 和空间 merger"]
  E --> F["视觉 token 与文本上下文"]
  F --> G["Hybrid attention LLM"]
  G --> H["回答与视觉理解结果"]
```

## 源码运行时序图

**不适用**：截至 2026-12-31 固定 HF 文件列表未见推理代码、权重或模型配置，官方注明技术报告、权重和代码待发布。上图仅按已公开模型卡复述机制，未定位具体源码函数。

## 实验与评测

| 作者报告场景 | 稀疏 vs 稠密基线 | 视觉 token | GPU TTFT | 相位识别 |
|---|---|---|---|---|
| 4K 10场景 | 4K 4fps vs 720p 4fps | 14080→1345 | 746→109ms | 1/80→72/80 |
| 高帧率10场景 | 720p 24–30fps vs 4fps | 7841→1180 | 471→108ms | 16/77→71/77 |
| 高速近景4场景 | 60fps vs 4fps | 3947→563 | 310→81ms | 8/60→53/60 |

以上为 2026-12-30 固定 revision 的作者报告。2026-12-31 英文 README 与 DEMOS 删除60fps近景组，英文标题和总述仍称24场景，中文两个文件仍与旧版一致；表中60fps为历史/中文仍可核读的演示，不再出现在最新英文清单。作者未说明删减原因，不推断实验失效或撤回。单RTX PRO 6000，对照 Qwen3.5-9B；相位计数由官方全24场景列表独立求和，未运行模型。输入采样与模型改变，且场景为演示集，不能推断机器人泛化。官方12视频、6高分辨率图像 benchmark 曲线另以同 checkpoint 稀疏/稠密评测；单H200 BF16 128帧4K，预计算视觉输入之后到首 token 35.5→4.5s（4× token压缩7.9×骨干加速），不含视频采集及采样预处理的完整实时闭环。

## 与其他工作对比

[DriveSink](./paper-drivesink.md) 在 LLM 第4解码层之后压缩已编码视觉 token；XeeVision 把预算分配移到编码前，各自影响不同计算阶段。两者的模型、任务、token denominator 与基线不同，不直接比较加速倍率。

## 工程实践

建议将其作为机器人感知的候选慢层：记录相机采集时刻、稀疏采样耗时、视觉编码和 TTFT、完整生成耗时、观测年龄、被漏掉的小物体/快速接触；对比相同输入原始视频、模型、token 预算与执行时限，并分开评估动作成功率。在高频控制中使用独立本地感知/安全反馈，不用“60fps输入”替代 50Hz 有效决策。

## 局限与风险

官方模型卡未开放权重、推理代码、技术报告；HF 共67个文件条目、约285MB 存储属于说明和演示媒体，不是9B参数文件。未见组织数据集或 Space，不确认 Xeedive、Token Camera 等其它项目正式开源。高帧率演示属视觉理解，不是 60Hz 控制、真实机器人闭环或全套训练评测。卡的 CC BY-NC 许可不代表未来模型可复用或商用。

## 关联页面

- [机器人视觉感知流程](../methods/robot-visual-perception.md)
- 评估视觉 token 压缩用于机器人时，结合下游任务检查细节保留、计算开销和端到端时延。[机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)
- [DriveSink](./paper-drivesink.md) · [模型压缩](../methods/ai-model-compression.md)
- [模型架构纵深路线](../../roadmap/depth-model-architecture.md)

## 参考来源

- [官方模型卡及公开演示核读](../../sources/models/xeevision-1-9b.md)
- [官方固定模型卡](https://huggingface.co/XeeAGI/XeeVision-1-9B/blob/5cf5f5846199d22e442b568ce8cca1f485bd9161/README_CN.md)
- [官方24场景](https://huggingface.co/XeeAGI/XeeVision-1-9B/blob/5cf5f5846199d22e442b568ce8cca1f485bd9161/DEMOS_CN.md)

## 推荐继续阅读

- [模型卡与发布状态](https://huggingface.co/XeeAGI/XeeVision-1-9B)
