---
type: entity
tags: [infrastructure, gpu-cloud, training, china, bare-metal, nvlink]
status: complete
updated: 2026-12-30
related:
  - ./autodl.md
  - ./gpufree.md
  - ./matpool.md
  - ../comparisons/china-gpu-cloud-platforms.md
  - ./isaac-lab.md
sources:
  - ../../sources/sites/ai-galaxy.md
summary: "智星云是上海安诺其算力科技有限公司的 GPU 算力品牌。提供云主机、云容器和裸金属，另有工作站及服务器供应。"
original: ../../sources/sites/ai-galaxy.md
---

# 智星云（AI Galaxy）

**智星云**（[ai-galaxy.cn](https://ai-galaxy.cn/)）是上海安诺其算力科技有限公司运营的 GPU 算力品牌。算力市场提供云主机、云容器和裸金属入口。企业产品另列私有云、工作站和服务器供应。

## 一句话定义

除常规定价租 3090/4090/A100 外，还提供 **整机独占裸金属** 与 **8 卡 NVLink 容器**，适合从个人炼丹到 **自动驾驶仿真、分布式大模型** 的分档算力需求。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | 平台核心资源 |
| NVLink | NVIDIA NVLink | 多卡高速互联，云容器卖点 |
| HPC | High Performance Computing | 裸金属常见场景 |
| RL | Reinforcement Learning | 训练算力池适用 |
| SSH | Secure Shell | 远程访问 |
| SLA | Service Level Agreement | 企业级稳定性诉求 |
| IDC | Internet Data Center | 区域与合规 |

## 为什么重要

- **按负载选环境**：单卡验证先看云主机。需要多卡通信时核对目标云容器的互连拓扑。对设备隔离和驱动有明确要求时核对物理机交付条件。
- **高校与企业双客户**：官网强调高校用户与企业认证、1V1 服务。
- **机器人相关场景**：裸金属条目明确提及 **自动驾驶仿真** 与工业级模拟。

## 核心结构 / 机制

| 产品 | 适用场景 |
|------|----------|
| **云主机** | 常规定价 GPU VM，弹性扩缩 |
| **裸金属** | 企业页列物理机交付。确认所租规格的 CPU、GPU 和宿主机隔离方式。 |
| **云容器** | 按控制台选择卡型和卡数。多卡 NVLink 能力以所选机器为准。 |
| **硬件供应** | 企业产品页列 AI 工作站、服务器和专业卡。配置按具体交付方案核对。 |

官网展示参考价（随活动变动）：RTX 3090 ¥1.10/h、4090 ¥1.65/h、A100 80G ¥6.6/h。

## 机制与架构图

```mermaid
flowchart LR
  Req["算力任务需求（控制台下单与 SSH 远程访问）"] --> Tier1["轻量实验与弹性扩缩"]
  Req --> Tier2["自动驾驶仿真与重 HPC"]
  Req --> Tier3["分布式大模型训练"]
  Req --> Tier4["本地与云端协同开发"]
  Tier1 --> VM["云主机（GPU VM：3090 / 4090 / A100）"]
  Tier2 --> BM["裸金属（整机独占、近零虚拟化损耗）"]
  Tier3 --> Cont["NVLink 云容器（NVLink / NVSwitch 8 卡并行）"]
  Tier4 --> WS["AI 工作站（1-4 卡定制）"]
```

## 核心机制

智星云是上海安诺其算力科技有限公司的 GPU 算力品牌。提供云主机、云容器和裸金属，另有工作站及服务器供应。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区或局限

- **区分资源隔离方式**：企业页同时描述物理机交付和 KVM 上的 GPU 直通。预订前逐项核对宿主机、CPU 与 GPU 的独享范围。
- **实例可用性**：文档用 A100-SXM4-80GB 演示配置。看控制台的实时库存、卡数、预约条件和费用。
- **个人轻量实验可能过剩**：简单单卡 RL 不必默认上裸金属/NVLink。

## 关联页面

- [国内 GPU 云平台选型](../comparisons/china-gpu-cloud-platforms.md)
- [算力自由](./gpufree.md) — 具身仿真 RT 核心提示的另一国内平台
- [Isaac Lab](./isaac-lab.md) — headless 训练 vs GUI 仿真的算力需求
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：提供云主机、裸金属与多卡 NVLink 容器算力池，支撑大规模强化学习策略训练。
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：整机独占裸金属与高速互联集群可用于高负载自动驾驶或机器人物理仿真环境运行。

## 推荐继续阅读

- [智星云官网](https://ai-galaxy.cn/)

## 参考来源

2026-12-30 复核。官网公司介绍、企业产品页与 GPU 文档核对了运营主体、产品入口和隔离口径。

- [智星云官方站](../../sources/sites/ai-galaxy.md)
