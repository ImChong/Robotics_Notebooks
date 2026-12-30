---
type: entity
tags: [infrastructure, gpu-cloud, training, china, oss]
status: complete
updated: 2026-12-30
related:
  - ./autodl.md
  - ./featurize.md
  - ./matpool.md
  - ../comparisons/china-gpu-cloud-platforms.md
  - ./isaac-lab.md
sources:
  - ../../sources/sites/gpushare.md
summary: "恒源云支持按量和预付费 GPU 实例。训练临时文件放 `/hy-tmp`，重要数据在停机前转存。中国站文档区分 24 小时清理本地数据与 10 天删除实例。"
original: ../../sources/sites/gpushare.md
---

# 恒源云（GPUShare）

**恒源云**（[gpushare.com](https://gpushare.com/)）是专注 AI 的 **共享 GPU 算力平台**，提供云市场租卡、官方深度学习镜像与自研 **OSS 个人数据空间**，目标是用较低成本完成云端训练。

## 一句话定义

先在不开实例的情况下用 `oss` CLI 把压缩包传到个人数据，再租 GPU 实例从 `/hy-tmp` 拉取数据训练——适合 **预算敏感、数据集较大** 的短期实验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | 云市场租用单元 |
| OSS | Object Storage Service | 恒源云个人数据空间（自研 CLI） |
| RL | Reinforcement Learning | 常见训练场景 |
| SSH | Secure Shell | 实例登录 |
| CLI | Command Line Interface | `oss` 上传下载工具 |
| IDE | Integrated Development Environment | JupyterLab 等 |

## 为什么重要

- **传数省运行费**：OSS 上传可在实例关机时进行，避免为传数据空跑 GPU 计费。
- **计费周期灵活**：包周适合 1–2 周冲刺实验；按量适合调试。
- **分开估算计算与存储**：按量实例按秒计算、每小时结算，预付费有天、周、月、年。云盘与共享存储按各自的规则计费。

## 核心结构 / 机制

### 存储

| 路径 | 说明 |
|------|------|
| `/` | 系统环境目录。大数据和训练输出使用约定的数据盘。 |
| `/hy-tmp` | 服务器上的训练临时目录，同机实例共享存储资源。迁移前先转存。 |

### 典型流程

```mermaid
flowchart LR
  OSS["本地 oss upload\n个人数据"]
  MKT["云市场创建实例"]
  DL["/hy-tmp\noss cp 下载"]
  TRAIN["训练 / shutdown"]
  OSS --> MKT --> DL --> TRAIN
```

- **镜像**：官方 TensorFlow / PyTorch / MXNet / Paddle 等
- **释放**：按量关机或包周包月到期超过 24 小时会清理 `/hy-tmp` 数据，超过 10 天会删除实例。
- **资源配比**：CPU、内存和数据盘配额以所选实例详情为准。

## 核心机制

恒源云支持按量和预付费 GPU 实例。训练临时文件放 `/hy-tmp`，重要数据在停机前转存。中国站文档区分 24 小时清理本地数据与 10 天删除实例。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区或局限

- **OSS 仅支持压缩包上传**：目录需先打包；大项目要规划分包策略。
- **`/hy-tmp` 生命周期**：关机前用 OSS 个人数据或外部存储备份。跨实例共享可先检查机型是否提供 `/hy-nas`。
- **系统盘很小**：勿把 conda 环境外的巨型数据堆在 `/`。

## 关联页面

- [国内 GPU 云平台选型](../comparisons/china-gpu-cloud-platforms.md)
- [AutoDL](./autodl.md) — 文档生态更成熟的主要竞品
- [Featurize](./featurize.md) — 大磁盘本地方案对照
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：为预算敏感的强化学习训练与短期云端实验提供按量及包周 GPU 算力。
- [机器人策略学习流程 · Robot Policy Learning](../methods/robot-policy-learning.md)：配合个人 OSS 数据空间支持大规模离线数据集上传与云端机器人策略训练。

## 推荐继续阅读

- [恒源云文档首页](https://gpushare.com/docs/)
- [快速开始](https://gpushare.com/docs/getting-started/quickstart/)

## 参考来源

2026-12-30 复核。中国站《产品价格》《数据存储》分别核对了计量、关机、到期、迁移和存储期限。

- [恒源云用户文档](../../sources/sites/gpushare.md)
