---
type: comparison
tags: [infrastructure, gpu-cloud, training, international, cost, selection]
status: complete
updated: 2026-12-30
related:
  - ../entities/runpod.md
  - ../entities/vast-ai.md
  - ../entities/lambda-cloud.md
  - ../entities/google-colab.md
  - ../entities/aws-ec2-gpu.md
  - ../entities/google-cloud-gpu.md
  - ../comparisons/china-gpu-cloud-platforms.md
  - ../entities/isaac-lab.md
  - ../queries/simulator-selection-guide.md
sources:
  - ../../sources/sites/runpod.md
  - ../../sources/sites/vast-ai.md
  - ../../sources/sites/lambda-cloud.md
  - ../../sources/sites/google-colab.md
  - ../../sources/sites/aws-ec2-gpu.md
  - ../../sources/sites/google-cloud-gpu.md
summary: "按任务时长、GPU 拓扑、数据位置与故障恢复要求，在 Runpod、Vast.ai、Lambda、Colab、AWS EC2 和 Google Cloud 之间选择训练环境。"
original: ../../sources/sites/runpod.md
---

# 国外 GPU 云平台选型（机器人学习与仿真）

无法使用国内平台或数据已在海外时，研究者常在 **neocloud**（RunPod / Vast / Lambda）与 **超大规模云**（AWS / GCP）之间选型。本页并列六个主流入口；国内平台见 [国内 GPU 云平台选型](china-gpu-cloud-platforms.md)。

## 一句话定义

按任务时长、GPU 拓扑、数据位置与故障恢复要求比较 Runpod、Vast.ai、Lambda、Colab、AWS EC2 和 Google Cloud 六种训练环境。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | 租用核心 |
| TPU | Tensor Processing Unit | GCP 专用加速器 |
| IB | InfiniBand | Lambda/AWS 多机训练网络 |
| SLA | Service Level Agreement | 生产级可用性承诺 |
| Spot | Preemptible/Spot Instance | 可中断低价算力 |
| RL | Reinforcement Learning | 高算力常见场景 |
| egress | Data Egress | 跨云传数费用陷阱 |

## 平台速览

| 平台 | 实体页 | 定位关键词 |
|------|--------|------------|
| **RunPod** | [runpod](../entities/runpod.md) | 按秒、Pods+Serverless、Secure/Community |
| **Vast.ai** | [vast-ai](../entities/vast-ai.md) | 主机报价市场，支持竞价可中断实例 |
| **Lambda Cloud** | [lambda-cloud](../entities/lambda-cloud.md) | 按需 GPU、预订式 InfiniBand 集群 |
| **Google Colab** | [google-colab](../entities/google-colab.md) | 浏览器 Notebook、教程/原型 |
| **AWS EC2 GPU** | [aws-ec2-gpu](../entities/aws-ec2-gpu.md) | EC2 P5 系列、EFA、与 AWS 数据栈集成 |
| **Google Cloud GPU** | [google-cloud-gpu](../entities/google-cloud-gpu.md) | GCS/Vertex、**TPU**、L4 推理 |

## 为什么重要

- 为国外 GPU 云平台选型研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心特性对比

| 维度 | RunPod | Vast.ai | Lambda | Colab | AWS EC2 | GCP |
|------|--------|---------|--------|-------|---------|-----|
| **形态** | GPU Pods / Serverless | 主机报价市场 | 按需实例 / 预订集群 | 托管 Notebook | EC2 VM | Compute Engine / Vertex AI |
| **计费** | 计算与存储按秒计 | 算力按秒、存储和带宽分项 | 按需按分钟、集群按预订 | 免费额度、订阅或 Compute Units | 所列支持的按需系统按秒，EBS / 网络另计 | Compute Engine 按秒、最低一分钟，存储 / 网络另计 |
| **弹性选项** | 选云档及报价方式 | 竞价 Interruptible | 短作业用按需 | 免费层资源动态分配 | EC2 Spot | Spot VM |
| **多机训练** | Instant Clusters | 核对具体主机与网络 | 1-Click Clusters 按卡型配置 | 以交互 Notebook 为主 | P5 系列可用 EFA | Accelerator-optimized VM / Cloud TPU |
| **环境** | 模板或自建容器 | Docker 模板 | Lambda Stack / GPU Base | 托管 Notebook 运行时 | AMI 与容器 | VM 镜像或 Vertex AI 托管环境 |
| **恢复检查** | 选独立卷及续跑 GPU | 存储保留与主机空闲容量 | 约定集群起止时间 | 会话、时长和硬件随配额 | Spot 中断与持久卷 | 可用区、配额与 Spot 回收 |

## 如何选型？

### 决策树

```mermaid
flowchart TD
  Q1{"阶段?"}
  Q1 -->|教程/验证/Colab 徽章| C[Google Colab]
  Q1 -->|正式训练| Q2{"规模?"}
  Q2 -->|单机 headless RL| Q3{"能否接受中断?"}
  Q3 -->|能按 checkpoint 恢复| V["Vast.ai Interruptible 等可中断实例"]
  Q3 -->|需长跑| R["核对 Runpod 等按需实例与存储"]
  Q2 -->|多节点分布式| L["Lambda 1-Click 等集群"]
  Q2 -->|数据已在 AWS 或 Google Cloud| H["EC2 P5 或 Compute Engine / TPU"]
```

### 场景对照

| 情况 | 推荐 |
|------|------|
| 跑本库 MuJoCo/Brax/TSIL Colab 教程 | [Google Colab](../entities/google-colab.md) |
| 个人 4090 级 PPO 数天训练 | [RunPod](../entities/runpod.md) Secure 或 [Vast.ai](../entities/vast-ai.md) |
| 超参 sweep、可中断 | [Vast.ai](../entities/vast-ai.md) |
| 8×H100 一周长跑 | 核对 [Lambda](../entities/lambda-cloud.md) 等平台的卡数、区域、库存、持久卷与连续租期 |
| S3 上 PB 级数据 + 合规 | [AWS EC2 GPU](../entities/aws-ec2-gpu.md) |
| GCS + JAX TPU 大模型 | [Google Cloud GPU](../entities/google-cloud-gpu.md) |
| 国内访问 / 支付 | [国内 GPU 云平台选型](china-gpu-cloud-platforms.md) |

## 机器人 RL 工程注意

1. **Isaac Lab / Omniverse**：先在目标镜像验证驱动、图形 API、渲染传感器和显示链路。只用 headless 也需按任务测试相机渲染。
2. **Checkpoint**：可中断实例和托管 Notebook 先测试恢复。将 `rsl_rl` 权重、配置和日志定期写到可独立保留的存储。
3. **Egress**：权重与数据集在 AWS 却用 RunPod 训练，传数费可能吞掉租卡节省。
4. **实验追踪**：与租卡平台正交，仍用 [TensorBoard](../entities/tensorboard.md) / [W&B](../entities/weights-and-biases.md)。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

- **报价口径**：比较相同卡型、地区、卡数与运行窗口，计入存储、流量和重跑时间。
- **Colab**：适合交互验证。付费激活 Compute Units 后仍需核对可用硬件与运行时限制。
- **数据位置**：跨云迁移前估算一次性搬运、出站和持续读取成本，并确认合规与权限。

## 核心机制

按任务时长、GPU 拓扑、数据位置与故障恢复要求，在 Runpod、Vast.ai、Lambda、Colab、AWS EC2 和 Google Cloud 之间选择训练环境。

## 关联页面

- [国内 GPU 云平台选型](china-gpu-cloud-platforms.md)
- [仿真器选型指南](../queries/simulator-selection-guide.md)
- [Isaac Lab](../entities/isaac-lab.md)

## 参考来源

2026-12-30 复核。六家平台的公开产品、计费、加速器和会话规则都已核对。表中保留计量单位与恢复条件，价格依同规格订单比较。

- [RunPod](../../sources/sites/runpod.md)
- [Vast.ai](../../sources/sites/vast-ai.md)
- [Lambda Cloud](../../sources/sites/lambda-cloud.md)
- [Google Colab](../../sources/sites/google-colab.md)
- [AWS EC2 GPU](../../sources/sites/aws-ec2-gpu.md)
- [Google Cloud GPU](../../sources/sites/google-cloud-gpu.md)

## 推荐继续阅读

- [runpod](../entities/runpod.md)
- [vast-ai](../entities/vast-ai.md)
