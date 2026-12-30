---
type: entity
tags: [infrastructure, gpu-cloud, training, international, multinode, infiniband]
status: complete
updated: 2026-12-30
related:
  - ./runpod.md
  - ./aws-ec2-gpu.md
  - ../comparisons/international-gpu-cloud-platforms.md
  - ./isaac-lab.md
sources:
  - ../../sources/sites/lambda-cloud.md
summary: "Lambda 提供按需 GPU 实例和预订式 1-Click Clusters。官方分别公布实例计费、存储和按 GPU 类型区分的 InfiniBand 集群规格。"
original: ../../sources/sites/lambda-cloud.md
---

# Lambda Cloud

**Lambda Cloud**（[lambda.com](https://lambda.com/)）提供按需 GPU 实例与 1-Click Clusters。预装 GPU 镜像，租用多节点集群时另选互连和调度配置。

## 一句话定义

要租 **8×H100 SXM + NVLink/InfiniBand** 做分布式预训练或大规模 RL scaling 时，Lambda 是 indie 团队最常考虑的国外平台之一。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | 云实例核心 |
| IB | InfiniBand | 多机训练低延迟网络 |
| NVLink | NVIDIA NVLink | 单机多卡高速互联 |
| RL | Reinforcement Learning | 大规模并行仿真训练 |
| SLA | Service Level Agreement | 预留实例更稳定 |
| CUDA | Compute Unified Device Architecture | Lambda Stack 预装 |

## 为什么重要

- **多节点拓扑**：1-Click Clusters 文档列 H100 和 B200 集群上限分别为 512 和 1,536 卡。实际规模随 GPU 类型与预约方案选择。
- **镜像选择**：按需可用 Lambda Stack 等基础镜像。1-Click Clusters 默认使用 GPU Base，依作业核对框架和驱动。
- **预订排期**：集群与按需实例分别报价。固定算力需求先核对 GPU 类型、起止日期和所需的互连。

## 核心结构 / 机制

| 层级 | 说明 |
|------|------|
| **On-Demand** | 支持单卡和多卡实例，报价目录列 B200、H100、A100 等机型。 |
| **1-Click Clusters** | 多机 H100/B200，IB 互联 |
| **Reservations** | 长期容量预订，缓解旺季缺卡 |
| **计费** | 按需按分钟计量，存储单列。1-Click Clusters 按预订账期计费。 |

## 机制与架构图

```mermaid
flowchart LR
    Mode["实例获取方式 (On-Demand / 1-Click Clusters / Reservations)"] --> Stack["Lambda Stack 预装环境 (CUDA / cuDNN / PyTorch / TensorFlow)"]
    Stack --> Net["按规格选单机 GPU 与多机 InfiniBand"]
    Net --> Workload["Headless 大规模 RL 并行仿真与 VLA 分布式预训练"]
```

## 核心机制

Lambda 提供按需 GPU 实例和预订式 1-Click Clusters。官方分别公布实例计费、存储和按 GPU 类型区分的 InfiniBand 集群规格。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区或局限

- **实例可用性**：选定 GPU、卡数和区域后核对实时库存。需要连续占用的大作业使用预订方案时，确认开始时间与保留周期。
- **费用核算**：区分单卡标价、整实例卡数、存储和集群账期，按具体工作量估算总价。
- **图形仿真**：仍以 headless 训练为主；Omniverse GUI 非其卖点。

## 关联页面

- [国外 GPU 云平台选型](../comparisons/international-gpu-cloud-platforms.md)
- [RunPod](./runpod.md) — 卡型更全、按秒灵活
- [AWS EC2 GPU](./aws-ec2-gpu.md) — 企业 AWS 栈内的多节点备选
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：提供多卡 SXM 与 InfiniBand 集群算力，支撑大规模并行强化学习与全身运动跟踪训练。
- [VLA（Vision-Language-Action）](../methods/vla.md)：多节点训练应记录互连、卡型和通信效率。

## 推荐继续阅读

- [Lambda Cloud 定价与机型](https://lambda.com/pricing)
- [Lambda 1-Click Clusters](https://docs.lambda.com/products/1-click-clusters/)

## 参考来源

2026-12-30 复核。Lambda 当前定价、集群规格和账单说明已核对。集群规模按 H100 和 B200 分别记录。

- [Lambda Cloud 官方资料](../../sources/sites/lambda-cloud.md)
