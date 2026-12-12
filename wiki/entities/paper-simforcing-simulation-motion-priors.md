---
type: entity
project_id: simforcing-simulation-motion-priors
tags:
  - paper
  - world-model
  - sim2real
  - distillation
  - video-prediction
status: complete
updated: 2026-12-12
arxiv: "2610.06598"
code: https://github.com/Wang-Xiaodong1899/SimForcing
related:
  - ../methods/generative-world-models.md
  - ../concepts/sim2real.md
  - ../concepts/world-action-models.md
  - ../overview/embodied-station-2026-10-13-34-papers-technology-map.md
original: ../../sources/papers/last500-20261212-598.md
sources:
  - ../../sources/papers/last500-20261212-598.md
  - ../../sources/papers/simforcing_simulation_motion_priors_arxiv_2610_06598.md
  - ../../sources/repos/simforcing_simulation_motion_priors.md
  - ../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md
summary: "SimForcing（arXiv:2610.06598）：对齐潜空间时间变化，把仿真运动先验传给真实域世界模型，并控制仿真条件引导强度。"
---

# SimForcing（arXiv:2610.06598）

**SimForcing**（*SimForcing: Distilling Simulation Motion Priors into Real-Domain Robot World Models*，[arXiv:2610.06598](https://arxiv.org/abs/2610.06598)，[代码](https://github.com/Wang-Xiaodong1899/SimForcing)）来自 [具身智能小站 2026-10-13 盘点](../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)，属「世界模型与仿真」组。

## 一句话定义

**对齐潜空间时间变化，把仿真运动先验传给真实域世界模型，并控制仿真条件引导强度。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 世界模型 |
| Sim2Real | Simulation to Real | 仿真到真实 |
| KD | Knowledge Distillation | 知识蒸馏 |

## 为什么重要

- 真实域视频模型缺运动先验，仿真可补。
- 开源结论：**已开源**（步骤 2.5，2026-10-14）。仓库可达。
- 同期同组工作见 [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.06598](https://arxiv.org/abs/2610.06598) |
| **开源** | **已开源** |
| **要点** | 区分视频预测质量与下游策略收益。 |
| **文内指标** | 以原文为准。 |

## 源码运行时序图

以下为按仓库入口（`Wang-Xiaodong1899/SimForcing`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as Wang-Xiaodong1899/SimForcing
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 SimForcing 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 以原文为准。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**仿真→真实世界模型的蒸馏应只传运动先验，不传外观。**

1. 开源边界：**已开源** — 仓库可达。
2. 核心机制：区分视频预测质量与下游策略收益。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [generative-world-models](../methods/generative-world-models.md)
- [sim2real](../concepts/sim2real.md)
- [world-action-models](../concepts/world-action-models.md)
- [embodied-station-2026-10-13-34-papers-technology-map](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)

- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：对照仿真与真实环境的迁移验证。

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-598.md)

- [simforcing_simulation_motion_priors_arxiv_2610_06598.md](../../sources/papers/simforcing_simulation_motion_priors_arxiv_2610_06598.md)
- [wechat_embodied_station_34_papers_mulligan_2026-10-13.md](../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)
- [arXiv:2610.06598](https://arxiv.org/abs/2610.06598)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.06598)
- [https://github.com/Wang-Xiaodong1899/SimForcing](https://github.com/Wang-Xiaodong1899/SimForcing)


## 原文边界核对

表 1 是 Bridge 验证集的动作条件视频预测，表 5 是 LIBERO 下游策略成功率，消融单列数据与损失项。

视频预测质量与策略成功率不可混用；未据此取得普遍真机复现。

## 工程实践

视频预测质量与策略成功率不可混用；未据此取得普遍真机复现。


## 局限与风险

视频预测质量与策略成功率不可混用；未据此取得普遍真机复现。
