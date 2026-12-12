---
type: entity
project_id: closed-loop-ocean-sampling
tags:
  - paper
  - world-model
  - control
status: complete
updated: 2026-12-12
arxiv: "2611.05776"
code: https://github.com/UMich-RobotExploration/closed-loop-sampling
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-185.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-185.md
  - ../../sources/papers/closed_loop_ocean_sampling_arxiv_2611_05776.md
  - ../../sources/repos/closed_loop_ocean_sampling.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "Closed-Loop Ocean Sampling（arXiv:2611.05776）：多台海洋机器人依据洋流挑选能到达、又有望降低预报不确定性的采样点。"
---

# Closed-Loop Ocean Sampling（arXiv:2611.05776）

**Closed-Loop Ocean Sampling**（*Closed-Loop Adaptive Sampling on a Generative Ocean Model*，[arXiv:2611.05776](https://arxiv.org/abs/2611.05776)，[代码](https://github.com/UMich-RobotExploration/closed-loop-sampling)）来自 [具身智能小站 2026-11-05 盘点](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)，属「世界模型与控制」组。

## 一句话定义

**多台海洋机器人依据洋流挑选能到达、又有望降低预报不确定性的采样点。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Closed-Loop Ocean Sampling | Closed-Loop Adaptive Sampling on a Generative Ocean Model | 本文方法 / 基准的简称 |

## 为什么重要

- 让海洋预报决定下一次去哪里采样。在模拟海况中，这种策略通常优于固定巡航。
- 开源结论：**已开源**（步骤 2.5，2026-11-05）。仓库可达（git ls-remote）。
- 同期同组工作见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.05776](https://arxiv.org/abs/2611.05776) |
| **开源** | **已开源** |
| **要点** | 多台海洋机器人依据洋流挑选能到达、又有望降低预报不确定性的采样点。 |
| **文内指标** | 公众号转述：模型最没把握的区域与实际误差最大的区域有时相距很远。 |

## 源码运行时序图

以下为按仓库入口（`UMich-RobotExploration/closed-loop-sampling`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as UMich-RobotExploration/closed-loop-sampling
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Closed-Loop Ocean Sampling 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号转述：模型最没把握的区域与实际误差最大的区域有时相距很远。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**让海洋预报决定下一次去哪里采样：模型最没把握的区域与实际误差最大的区域有时相距很远。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：多台海洋机器人依据洋流挑选能到达、又有望降低预报不确定性的采样点。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

对齐初始日期、观测数与预报时域，另报集合不确定性排序质量。

## 局限与风险

生成海洋模型上的闭环试验不是海上观测平台部署。

### 原文核对：证据与适用边界

表 I 汇总十个留出日期与三个配对种子，误差取最后八个周期；自编码重建参照不是同样的采集策略。

生成海洋模型上的闭环试验不是海上观测平台部署。

## 关联页面

- [world-action-models](../concepts/world-action-models.md)
- [generative-world-models](../methods/generative-world-models.md)
- [vla](../methods/vla.md)
- [embodied-station-2026-11-05-43-papers-technology-map](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-185.md)

- [closed_loop_ocean_sampling_arxiv_2611_05776.md](../../sources/papers/closed_loop_ocean_sampling_arxiv_2611_05776.md)
- [wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)
- [arXiv:2611.05776](https://arxiv.org/abs/2611.05776)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.05776)
- [https://github.com/UMich-RobotExploration/closed-loop-sampling](https://github.com/UMich-RobotExploration/closed-loop-sampling)
