---
type: entity
tags: [infrastructure, gpu-cloud, training, international, gcp, tpu, vertex-ai]
status: complete
updated: 2026-12-30
related:
  - ./google-colab.md
  - ./aws-ec2-gpu.md
  - ../comparisons/international-gpu-cloud-platforms.md
sources:
  - ../../sources/sites/google-cloud-gpu.md
summary: "Google Cloud 提供 Compute Engine GPU、Cloud TPU 和 Vertex AI 托管服务。机型选择取决于加速器、区域、配额以及训练或推理框架。"
original: ../../sources/sites/google-cloud-gpu.md
---

# Google Cloud GPU

**Google Cloud GPU** 涵盖 **Compute Engine GPU 虚拟机**与 **Vertex AI** 托管 ML 服务，是除 AWS 外最常用的 **超大规模云 GPU** 路径，并独家大规模出租 **Cloud TPU**。

## 一句话定义

数据在 **GCS**、团队用 **JAX/Vertex**，或需要 **TPU** 训 Transformer 时选 GCP；纯 PyTorch 单卡实验往往 [Colab](./google-colab.md) 或 neocloud 更省事。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GCP | Google Cloud Platform | 谷歌云平台 |
| GPU | Graphics Processing Unit | a2/a3/G2 等 VM 加速器 |
| TPU | Tensor Processing Unit | Google 专用 AI 芯片 |
| Vertex AI | Google Vertex AI | 托管训练/推理/流水线 |
| GCS | Google Cloud Storage | 对象存储 |
| CUD | Committed Use Discount | 长期使用折扣 |

## 为什么重要

- **GPU + TPU 双轨**：大模型训练可在 TPU pod 与 NVIDIA GPU 间选型。
- **托管与自管**：Vertex AI 支持托管训练和推理。需要控制显卡驱动、仿真镜像或多机网络时先核对 Compute Engine 选项。
- **与 Colab 同生态**：从 notebook 实验升级到 VM/Vertex 路径清晰。

## 核心结构 / 机制

| 路径 | 说明 |
|------|------|
| **GPU VM** | 示例包括 A2（A100）、A3（H100/H200，视子系列）、A4（B200）和 G2（L4）。 |
| **Cloud TPU** | 独立加速器。按 TPU 版本、切片与区域核对，例如 v5e、v5p 和 v6e。 |
| **Vertex AI** | Custom Training、Endpoints、Pipelines |
| **计费** | Compute Engine VM 按秒计量，最低一分钟。Spot 可被回收，存储与网络分别计费。 |

## 机制与架构图

```mermaid
flowchart LR
    Colab["Colab 轻量实验升级"] --> GCS["GCS 对象存储数据集"]
    GCS --> Compute["Compute Engine GPU VM (a2 A100 / a3 H100 / G2 L4)"]
    GCS --> TPU["Cloud TPU Pods (v5e / v5p / v6e + JAX/TF)"]
    Compute --> Vertex["Vertex AI 托管训练 / Endpoints / Pipelines"]
    TPU --> Vertex
```

## 核心机制

Google Cloud 提供 Compute Engine GPU、Cloud TPU 和 Vertex AI 托管服务。机型选择取决于加速器、区域、配额以及训练或推理框架。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区或局限

- **配额与容量**：机型在文档中的可用区仍需核库存和配额。比价时锁定 GPU 子型号、卡数、区域和数据传输，再估算单次训练成本。
- **TPU ≠ 通用**：自定义 CUDA 内核多的机器人仿真栈仍偏 GPU。
- **运维复杂度**：裸 VM 与 Vertex 托管能力差距大。

## 关联页面

- [国外 GPU 云平台选型](../comparisons/international-gpu-cloud-platforms.md)
- [Google Colab](./google-colab.md) — 轻量入口
- [AWS EC2 GPU](./aws-ec2-gpu.md) — 超大规模云对照
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：Vertex AI 与 L4/A100/H100 云端虚拟机常用于大模型及具身策略的托管训练与推理部署。
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：大规模并行强化学习与机器人控制策略训练常借助云端 GPU 与 TPU 算力加速。

## 推荐继续阅读

- [Cloud GPU 文档](https://cloud.google.com/compute/docs/gpus)
- [Vertex AI](https://cloud.google.com/vertex-ai)

## 参考来源

2026-12-30 复核。Compute Engine 加速器目录、可用区、计费和 Spot 文档，以及独立的 Cloud TPU 与 Vertex AI 文档已核对。

- [Google Cloud GPU 归档](../../sources/sites/google-cloud-gpu.md)
