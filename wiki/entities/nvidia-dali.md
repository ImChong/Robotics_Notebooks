---
type: entity
title: "NVIDIA DALI: Accelerated Data Loading · 加速数据加载与预处理"
updated: 2026-12-10
status: complete
tags: [tooling, data-pipeline, nvidia]
project_id: nvidia-dali
project: https://docs.nvidia.com/deeplearning/dali/user-guide/docs/
code: https://github.com/NVIDIA/DALI
summary: "NVIDIA DALI 用 CPU、混合或 GPU 算子构建从编码样本到训练张量的管线；不替代数据契约。"
original:
  - ../../sources/sites/nvidia-dali-primary.md
sources:
  - ../../sources/sites/nvidia-dali-primary.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/robot-software-integration.md
  - ./webdataset.md
  - ./nvidia-nvdec.md
---

# NVIDIA DALI: Accelerated Data Loading · 加速数据加载与预处理

## 一句话定义

DALI 是 NVIDIA 的数据加载与预处理库。它可以把读取、解码、缩放、裁剪和归一化放进一条异步管线，具体算子运行在 CPU、GPU 或混合后端。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| DALI | Data Loading Library | 数据读取、解码和预处理 |
| FHWC | Frames, Height, Width, Channels | 视频帧张量轴序 |
| CPU / GPU | Central / Graphics Processing Unit | 算子的执行后端 |

## 为什么重要

官方 WebDataset 图像示例由 CPU 读取 `jpg` 和 `cls` 成员，混合后端解 JPEG，随后 GPU 缩放、裁剪并转换 HWC 到 CHW；`cls` 仍是独立组件。它不是视频硬解示例，也不表示任意 TAR 文件都直接进显存。

## 核心机制

```mermaid
flowchart LR
  A["TAR 分片和可选偏移索引"] --> B["CPU reader 按扩展名读编码字节"]
  B --> C["选择图像或视频解码算子"]
  C --> D["缩放、裁剪、归一化和轴序转换"]
  D --> E["模型输入批次"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant P as DALI 调度器
  participant R as WebdatasetLoader
  participant V as mixed 视频解码器
  participant G as GPU 预处理
  P->>R: 从指定分片读取 mp4 组件
  R-->>P: 返回编码字节
  P->>V: 提交内存中的完整视频样本
  V->>V: 解析帧并调用 CUDA 视频解码接口
  V-->>G: 传出 FHWC 帧序列
  G-->>P: 批量张量
```

## 工程实践

- 使用审阅的 v2.4.0 内存视频路径时，`fn.decoders.video(encoded, device='mixed')` 与按文件名调用 `fn.readers.video` 是两套入口。解码后再做视频张量的轴序、缩放和归一化，并核对观测与动作时间戳。
- `index_paths` 对应 TAR 组件的字节偏移；视频 `build_index` 对应帧和定位点，二者不能互换。缺组件默认可能返回空数据；严格训练集可先用 `missing_component_behavior='error'` 查缺。

## 局限与风险

GPU 路径需要匹配 DALI 版本、驱动、视频格式与设备能力。预取能重叠阶段，不消除对象请求、延迟尾部、显存、CPU 和拷贝开销。审阅的是官方示例与固定版本实现，未跑 GPU 速度对比。

## 关联页面

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)
- [机器人软件集成](../methods/robot-software-integration.md)
- [WebDataset](./webdataset.md)
- [NVIDIA NVDEC](./nvidia-nvdec.md)

## 参考来源

- [NVIDIA DALI 官方文档](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/)
- [官方 WebDataset JPEG 示例](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/examples/general/data_loading/webdataset_reader/pipeline_mode.html)
- [内存视频解码算子](https://docs.nvidia.com/deeplearning/dali/main-user-guide/docs/operations/nvidia.dali.fn.decoders.video.html)
- [v2.4.0 TAR 读取实现](https://github.com/NVIDIA/DALI/blob/3c14d036e5b911b192b8835f8008358c9b78b22a/dali/operators/reader/loader/webdataset_loader.cc#L313-L386)
- [v2.4.0 视频混合后端](https://github.com/NVIDIA/DALI/blob/3c14d036e5b911b192b8835f8008358c9b78b22a/dali/operators/video/decoder/video_decoder_mixed.cc)
- [CUDA 视频解码提交与映射](https://github.com/NVIDIA/DALI/blob/3c14d036e5b911b192b8835f8008358c9b78b22a/dali/operators/video/frames_decoder_gpu.cc#L440-L545)
- [一手资料核对记录](../../sources/sites/nvidia-dali-primary.md)

## 推荐继续阅读

- [训练数据管线](../methods/robot-learning-data-pipelines.md)：先固定样本、时间戳和动作语义，再定位存储与算子瓶颈。
- [NVIDIA Physical AI 工具链](../overview/nvidia-physical-ai-toolchain-technology-map.md)：区分数据生成、策展、训练与部署。
