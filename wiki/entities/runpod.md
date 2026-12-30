---
type: entity
tags: [infrastructure, gpu-cloud, training, international, docker, serverless]
status: complete
updated: 2026-12-30
related:
  - ./vast-ai.md
  - ./lambda-cloud.md
  - ./google-colab.md
  - ../comparisons/international-gpu-cloud-platforms.md
  - ./isaac-lab.md
sources:
  - ../../sources/sites/runpod.md
summary: "Runpod 提供交互式 GPU Pods、Serverless worker 和多节点 Instant Clusters。计算与存储按秒计量，数据保留取决于所用卷和 Pod 生命周期。"
original: ../../sources/sites/runpod.md
---

# RunPod

**RunPod**（[runpod.io](https://www.runpod.io/)）提供 GPU Pods、Serverless worker、多节点 Instant Clusters 和持久卷。交互训练使用 Pods，对间歇性推理可选自动扩缩的 Serverless。

## 一句话定义

在浏览器或 API 中秒级启动带 GPU 的 Docker Pod，按秒付费；要 SLA 选 Secure Cloud，要低价实验选 Community Cloud，突发推理可走 Serverless。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | Pod 核心资源 |
| SLA | Service Level Agreement | Secure Cloud 提供方承诺 |
| API | Application Programming Interface | REST/GraphQL 自动化 |
| RL | Reinforcement Learning | headless 训练常见场景 |
| SSH | Secure Shell | Pod 远程访问 |
| Docker | Docker Container | 实例隔离单元 |

## 为什么重要

- **卡型覆盖广**：消费级 RTX 至数据中心 H100/B200，适配从 mjlab 调试到多卡 PPO。
- **计算与存储分别计量**：平台按秒计，普通数据传输按账单文档免费。停止 Pod 后检查保留卷及其存储账单。
- **模板**：可选预配置模板或自备容器。需要 CUDA 扩展时核对镜像、驱动和目标卡型。

## 核心结构 / 机制

| 产品 | 用途 |
|------|------|
| **GPU Pods** | 交互式训练/开发，SSH + Jupyter |
| **Serverless** | 按请求扩缩的推理/worker |
| **Secure Cloud** | 数据中心托管规格。可用性承诺以所购服务条款为准。 |
| **Community Cloud** | 社区主机供给。按选择的主机和报价方式检查抢占条件。 |

## 机制与架构图

```mermaid
flowchart TD
    U["浏览器或 REST/GraphQL API + 200+ Docker 模板"] --> P["GPU Pods (交互开发 / RL Headless 训练, SSH + Jupyter)"]
    U --> S["Serverless GPU (按请求扩缩推理 Worker)"]
    P --> T1["Secure Cloud (数据中心级, 带 SLA)"]
    P --> T2["Community Cloud (低价, 可能被抢占)"]
    V["Network Volume 持久存储"] --> P
```

## 工程实践

- **训练输出**：容器盘随停止清理。`/workspace` 的 Volume disk 可跨停止和重启保留，删除 Pod 会一并清理。要跨 Pod 保留时使用独立 Network volume 或外部副本。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

### 源码运行时序图

**不适用**：RunPod 为商业云计算平台产品文档节点，无对应开源运行时源码仓库。

## 常见误区或局限

- **停机再启动**：原主机 GPU 可能已重新分配。需要继续使用同一数据卷时，核对 CPU 访问和新 Pod 的卷挂载选项。
- **≠ Omniverse 工作站**：图形仿真 GUI 需验证模板与显示转发。
- **多机任务**：Instant Clusters 是独立的多节点产品。启动前核对区域、GPU 数量和 GPU 间网络。

## 核心机制

Runpod 提供交互式 GPU Pods、Serverless worker 和多节点 Instant Clusters。计算与存储按秒计量，数据保留取决于所用卷和 Pod 生命周期。

## 关联页面

- [国外 GPU 云平台选型](../comparisons/international-gpu-cloud-platforms.md)
- [Vast.ai](./vast-ai.md) — 主机报价市场，数据与停机策略需单独比对
- [Lambda Cloud](./lambda-cloud.md) — 多机 IB 集群
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：RunPod 提供按秒计费的消费级至数据中心级 GPU 容器实例，常用于机器人强化学习的无头并行训练。
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：其 Serverless GPU 与预构建 Docker 模板支持按需扩缩，适合开展具身策略或视觉模型的远程推理部署。

## 推荐继续阅读

- [RunPod 文档](https://docs.runpod.io/)

## 参考来源

2026-12-30 复核。Pods、存储类型、账单与 Instant Clusters 官方说明已核对。

- [RunPod 官方资料](../../sources/sites/runpod.md)
