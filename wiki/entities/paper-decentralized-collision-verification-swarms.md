---
type: entity
project_id: decentralized-collision-verification-swarms
tags: [paper, quadruped, navigation]
status: complete
updated: 2026-12-10
arxiv: "2611.01081"
code: "https://github.com/unl-nimbus-lab/arl-swarm/tree/verifier_2025"
summary: "Decentralized Collision Verification Swarms（arXiv:2611.01081）：把可达性验证放到户外无人机集群，分析通信、时序和算力约束如何影响安全机制。"
original: ../../sources/papers/decentralized_collision_verification_swarms_arxiv_2611_01081.md
sources:
  - ../../sources/papers/decentralized_collision_verification_swarms_arxiv_2611_01081.md
  - ../../sources/repos/decentralized_collision_verification_swarms.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
related:
  - ../tasks/locomotion.md
  - ../tasks/vision-language-navigation.md
  - ../methods/reinforcement-learning.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
---

# Decentralized Collision Verification Swarms（arXiv:2611.01081）

**Decentralized Collision Verification Swarms**（*Robust Safety Assurance for Robotic Swarms Using Decentralized Collision Verification*，[arXiv:2611.01081](https://arxiv.org/abs/2611.01081)，[代码](https://github.com/unl-nimbus-lab/arl-swarm/tree/verifier_2025)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「四足与导航」组。

## 一句话定义

**把可达性验证放到户外无人机集群，分析通信、时序和算力约束如何影响安全机制。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Decentralized Collision Verification Swarms | Robust Safety Assurance for Robotic Swarms Using Decentralized Collision Verification | 本文方法 / 基准的简称 |

## 为什么重要

- 无人机集群的运行时碰撞验证。价值在于真实部署中的假设检验，而非只看数值仿真。
- 开源结论：**已开源**（步骤 2.5，2026-11-03）。仓库 unl-nimbus-lab/arl-swarm（分支 verifier_2025）经 git ls-remote 可达。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.01081](https://arxiv.org/abs/2611.01081) |
| **开源** | **已开源** |
| **要点** | 把可达性验证放到户外无人机集群，分析通信、时序和算力约束如何影响安全机制。 |
| **文内指标** | 公众号转述：价值在于真实部署中的假设检验，而非只看数值仿真。 |

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 实验与评测

- 公众号转述：价值在于真实部署中的假设检验，而非只看数值仿真。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**无人机集群的运行时碰撞验证：价值在于真实部署中的假设检验，而非只看数值仿真。**

1. 开源边界：**已开源** — 仓库 unl-nimbus-lab/arl-swarm（分支 verifier_2025）经 git ls-remote 可达。
2. 核心机制：把可达性验证放到户外无人机集群，分析通信、时序和算力约束如何影响安全机制。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。


## 源码运行时序图

以下为按仓库入口（`unl-nimbus-lab/arl-swarm/tree/verifier_2025`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as unl-nimbus-lab/arl-swarm/tree/verifier_2025
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Decentralized Collision Verification Swarms 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```
## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [locomotion](../tasks/locomotion.md)
- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)

## 参考来源

- [decentralized_collision_verification_swarms_arxiv_2611_01081.md](../../sources/papers/decentralized_collision_verification_swarms_arxiv_2611_01081.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2611.01081](https://arxiv.org/abs/2611.01081)
- [decentralized_collision_verification_swarms](../../sources/repos/decentralized_collision_verification_swarms.md)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.01081)
- [https://github.com/unl-nimbus-lab/arl-swarm/tree/verifier_2025](https://github.com/unl-nimbus-lab/arl-swarm/tree/verifier_2025)
