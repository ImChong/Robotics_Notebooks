---
type: comparison
tags: [infrastructure, gpu-cloud, training, china, cost, selection]
status: complete
updated: 2026-10-01
related:
  - ../concepts/llm-inference-vram-estimation.md
  - ../entities/autodl.md
  - ../entities/gpufree.md
  - ../entities/matpool.md
  - ../entities/featurize.md
  - ../entities/gpushare.md
  - ../entities/ai-galaxy.md
  - ../comparisons/international-gpu-cloud-platforms.md
  - ../entities/isaac-lab.md
  - ../methods/reinforcement-learning.md
  - ../queries/simulator-selection-guide.md
sources:
  - ../../sources/sites/autodl.md
  - ../../sources/sites/gpufree.md
  - ../../sources/sites/matpool.md
  - ../../sources/sites/featurize.md
  - ../../sources/sites/gpushare.md
  - ../../sources/sites/ai-galaxy.md
summary: "国内 GPU 云租卡全景选型：AutoDL、算力自由、矩池云、Featurize、恒源云、智星云六平台并列对比；机器人 RL 须区分 headless 训练、图形仿真桌面链路与存储/OSS 路径差异。"
original: ../../sources/sites/autodl.md
---

# 国内 GPU 云平台选型（机器人学习与仿真）

本地工作站不足以支撑 [Isaac Lab](../entities/isaac-lab.md)、mjlab 或多卡 [PPO](../methods/reinforcement-learning.md) 时，国内研究者常租用 **GPU 容器云/算力市场**。本页并列六类主流平台；**国外平台**见 [国外 GPU 云平台选型](international-gpu-cloud-platforms.md)。

## 一句话定义

**国内 GPU 云平台选型**：国内 GPU 云租卡全景选型：AutoDL、算力自由、矩池云、Featurize、恒源云、智星云六平台并列对比；机器人 RL 须区分 headless 训练、图形仿真桌面链路与存储/OSS 路径差异。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | 租用核心 |
| RT | Ray Tracing | 图形仿真/Omniverse 显示依赖 |
| RL | Reinforcement Learning | 最主要高算力场景 |
| OSS | Object Storage Service | 恒源云个人数据空间 |
| SSH | Secure Shell | 远程开发入口 |
| NVLink | NVIDIA NVLink | 智星云多卡容器互联 |
| VRAM | Video Random Access Memory | 选卡首要约束之一 |

## 平台速览

| 平台 | 实体页 | 定位关键词 |
|------|--------|------------|
| **AutoDL** | [autodl](../entities/autodl.md) | 文档最全、社区镜像、炼丹会员 |
| **算力自由** | [gpufree](../entities/gpufree.md) | **产品重心是机器人仿真**；L40/L40S 48GB + 自研 GPU 加速容器桌面 |
| **矩池云** | [matpool](../entities/matpool.md) | 高校渗透、**按分钟**计费、大磁盘 |
| **Featurize** | [featurize](../entities/featurize.md) | 在线实验室、**超大免费磁盘**、PRO 6000 96GB |
| **恒源云** | [gpushare](../entities/gpushare.md) | **OSS 先传后开实例**、包周灵活 |
| **智星云** | [ai-galaxy](../entities/ai-galaxy.md) | 云主机 + **裸金属** + **NVLink 容器** |

## 为什么重要

- 为国内 GPU 云平台选型研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心特性对比

| 维度 | AutoDL | 算力自由 | 矩池云 | Featurize | 恒源云 | 智星云 |
|------|--------|----------|--------|-----------|--------|--------|
| **实例形态** | 容器实例 | 容器实例 | GPU 主机/功能岛 | 在线实验室实例 | GPU 云主机 | 云主机/裸金属/容器 |
| **计费粒度** | 运行中（按秒级叙述） | 运行中按秒 | **按分钟** | 按量/包月 | 按量/包周/包月/包年 | 时/日/月 |
| **文档风格** | 面向新手，覆盖最全 | 面向专业用户，选型结论直给 | 高校/行业向 | 在线实验室导向 | 运维流程为主 | 产品线说明为主 |
| **数据盘路径** | `/root/autodl-tmp` | `/root/gpufree-data` | 机型 150–800GB+ | 450GB–1.2TB 级 | `/hy-tmp`（共享） | 依产品 |
| **系统盘** | ~30GB `/` | ~30GB `/` | ~30GB 级 | 含在大磁盘中 | **~20GB** `/` | 依产品 |
| **跨实例存储** | `autodl-fs` | `gpufree-data/share` | 专有云方案 | 30GB 长效云盘 | **OSS 个人数据** | AI 模型库挂载 |
| **关机保留** | 15 天释放 | 15 天释放 | 依产品 | 依产品 | **10 天释放** | 依合同 |
| **仿真 GUI 方案** | GPU 文档偏训练 | **自研 GPU 加速容器桌面**（3.0 支持手柄） | 汽车仿真行业方案 | 需实测 | 未强调 | **裸金属→自动驾驶仿真** |
| **特色卡型** | 3090/4090/A100 全谱 | **L40/L40S 48G** | A100 80G 等 | **PRO 6000 96GB** | 3090/4090 等 | NVLink 8 卡池 |

## 如何选型？

### 按任务类型

```mermaid
flowchart TD
  Q1{"任务类型?"}
  Q1 -->|headless RL / 大规模 PPO| H["优先看显存与多卡\n3090/4090/L40/A100"]
  Q1 -->|Isaac/Omniverse GUI 仿真| G["必须 RT 核心 GPU\n+ 桌面/Vulkan 镜像"]
  Q1 -->|分布式大模型 / 8 卡 NVLink| N["智星云云容器\n或公有云集群"]
  Q1 -->|长期独占重仿真| B["智星云裸金属\n或本地工作站"]
  H --> Q2{"预算与磁盘?"}
  G --> PF["算力自由: 仿真为中心\n+ GPU 加速容器桌面\nAutoDL: 社区镜像多"]
  Q2 -->|要大本地盘少搬数据| F[Featurize / 矩池云]
  Q2 -->|要先传数再开卡| GP[恒源云 OSS]
  Q2 -->|要最全文档与镜像| AD[AutoDL]
```

### 场景对照表

| 你的情况 | 优先考虑 |
|----------|----------|
| 第一次租国内云卡、怕踩坑 | [AutoDL](../entities/autodl.md) |
| 具身仿真要开 Omniverse GUI | [算力自由](../entities/gpufree.md)（仿真为中心、GPU 加速容器桌面）+ 实测镜像 |
| 高校短实验、按分钟控费 | [矩池云](../entities/matpool.md) |
| 数据集/checkpoint 想放一块大盘 | [Featurize](../entities/featurize.md) |
| 大数据集、想关机传 OSS | [恒源云](../entities/gpushare.md) |
| 自动驾驶级仿真或 8 卡 NVLink | [智星云](../entities/ai-galaxy.md) 裸金属/云容器 |
| 48GB 显存、企业级 L40 系列 | [算力自由](../entities/gpufree.md) 或智星云 A40/A6000 |

## 机器人 RL 共同工程清单

无论选哪家，建议统一检查：

1. **显存**：parallel env 数 × 观测维度；人形 Isaac Lab 常 24GB 起，拉满考虑 48GB 或多卡。若同时跑 **LLM/VLA serving**（长上下文、多并发），先用 [LLM 推理显存估算](../concepts/llm-inference-vram-estimation.md) 算 **per_gpu**，再对照平台卡型表。
2. **图形 vs headless**：带 GUI 仿真 **不能** 默认租纯计算卡（A100/H100 等可能无显示能力）。
3. **容器套容器**：多数容器实例 **不能在里面再起容器**；复杂 Omniverse 部署需验证或裸金属。
4. **存储路径**：弄清系统盘/数据盘/OSS，避免 conda 与数据集挤爆 `/`。
5. **自动释放**：关机 10–15 天策略各异；长期闲置须释放或备份。
6. **实验追踪**：租卡只解决算力；曲线与 checkpoint 仍用 [TensorBoard](../entities/tensorboard.md) / [W&B](../entities/weights-and-biases.md)。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

- **「平台榜第一名 = 你的最优解」**：竞价/活动价、区域库存、镜像版本差异很大，应用小额试跑验证。
- **「关机就不花钱」**：扩展存储、部分预留实例仍计费。
- **「云替代本地工程机」**：上传环境、驱动与 Isaac 版本对齐仍消耗大量墙钟；云适合 **算力_burst**，不是零摩擦。
- **「某家平台有 RT 核心」**：RT Core 由 **NVIDIA 卡型**决定，不是平台特性；同款卡在哪家都有。真正拉开差距的是**图形栈能不能用起来**（驱动、Vulkan、远程桌面链路）。
- **「平台把技术叫 Docker」**：Docker 是容器工具链，规模化 GPU 云跑的是各家自研的**容器化平台**（调度、切分、镜像分发）；本页统一写「容器实例 / 容器化」。
- **「公共模型存储一定是加分项」**：不同卡型所需的二次量化模型往往不通用，公共盘里的权重常只适配特定场景；有平台（如[算力自由](../entities/gpufree.md)）明确选择不做公共模型库，把成本压到卡时价格上。
- **「文档给几颗星」不适合当选型依据**：各家文档受众不同（新手教学 vs 假定用户是专家的结论型文档），本页已把打分改为**风格描述**，实际以官方文档 + 小额试跑为准。
- **价格要现查**：本页不维护实时价格；卡时价、活动价与库存变动快（算力自由自述同规格比同类低 30%–60%，属**厂商说法**，未经本站独立比价）。

## 核心机制

国内 GPU 云租卡全景选型：AutoDL、算力自由、矩池云、Featurize、恒源云、智星云六平台并列对比；机器人 RL 须区分 headless 训练、图形仿真桌面链路与存储/OSS 路径差异。

## 关联页面

- 各平台实体：[AutoDL](../entities/autodl.md)、[算力自由](../entities/gpufree.md)、[矩池云](../entities/matpool.md)、[Featurize](../entities/featurize.md)、[恒源云](../entities/gpushare.md)、[智星云](../entities/ai-galaxy.md)
- [国外 GPU 云平台选型](international-gpu-cloud-platforms.md) — RunPod / Vast / Lambda / Colab / AWS / GCP
- [仿真器选型指南](../queries/simulator-selection-guide.md)
- [Isaac Lab](../entities/isaac-lab.md)

## 推荐继续阅读

- [AutoDL GPU 选型](https://www.autodl.com/docs/gpu/)
- [算力自由快速开始](https://www.gpufree.cn/docs/guide/quick_start.html)
- [恒源云快速开始](https://gpushare.com/docs/getting-started/quickstart/)

## 参考来源

- [AutoDL](../../sources/sites/autodl.md)
- [算力自由](../../sources/sites/gpufree.md)
- [矩池云](../../sources/sites/matpool.md)
- [Featurize](../../sources/sites/featurize.md)
- [恒源云](../../sources/sites/gpushare.md)
- [智星云](../../sources/sites/ai-galaxy.md)
