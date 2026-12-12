---
type: entity
project_id: scalenav
tags:
  - paper
  - embodied-agent
  - navigation
status: complete
updated: 2026-12-12
arxiv: "2610.25690"
project: https://zju3dv.github.io/ScaleNav/
code: https://github.com/MachEmbodied/ScaleNav
related:
  - ../concepts/llm-robotics-control-interfaces.md
  - ../tasks/vision-language-navigation.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
original: ../../sources/papers/last500-20261212-574.md
sources:
  - ../../sources/papers/last500-20261212-574.md
  - ../../sources/papers/scalenav_arxiv_2610_25690.md
  - ../../sources/repos/scalenav.md
  - ../../sources/sites/scalenav.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
summary: "ScaleNav（arXiv:2610.25690）：ScaleNav先从第一视角视频学习目标导向的视觉变化，再用仿真动作对齐导航策略；有四足真机验证，但研究范围是初始画面可见目标的局部导航。"
---

# ScaleNav（arXiv:2610.25690）

**ScaleNav**（*ScaleNav: Scalable Internet Video Pretraining for Language-Conditioned Local Navigation*，[arXiv:2610.25690](https://arxiv.org/abs/2610.25690)，[项目页](https://zju3dv.github.io/ScaleNav/)，[代码](https://github.com/MachEmbodied/ScaleNav)）来自 [具身智能小站 2026-11-01 盘点](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)，属「具身智能体与导航」组。

## 一句话定义

**ScaleNav先从第一视角视频学习目标导向的视觉变化，再用仿真动作对齐导航策略；有四足真机验证，但研究范围是初始画面可见目标的局部导航。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ScaleNav | ScaleNav: Scalable Internet Video Pretraining for Language-Conditioned Local Navigation | 本文方法 / 基准的简称 |

## 为什么重要

- 从互联网视频学习局部导航。
- 开源结论：**已开源**（步骤 2.5，2026-11-01）。仓库可达（git ls-remote）。项目页 HTTP 200。
- 同期同组工作见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.25690](https://arxiv.org/abs/2610.25690) |
| **开源** | **已开源** |
| **要点** | ScaleNav先从第一视角视频学习目标导向的视觉变化，再用仿真动作对齐导航策略；有四足真机验证，但研究范围是初始画面可见目标的局部导航。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

以下为按仓库入口（`MachEmbodied/ScaleNav`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as MachEmbodied/ScaleNav
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 ScaleNav 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**从互联网视频学习局部导航：ScaleNav先从第一视角视频学习目标导向的视觉变化，再用仿真动作对齐导航策略；有四足真机验证，但研究范围是初始画面可见目标的局部导航。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。项目页 HTTP 200。
2. 核心机制：ScaleNav先从第一视角视频学习目标导向的视觉变化，再用仿真动作对齐导航策略；有四足真机验证，但研究范围是初始画面可见目标的局部导航。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [llm-robotics-control-interfaces](../concepts/llm-robotics-control-interfaces.md)
- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [manipulation](../tasks/manipulation.md)
- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [embodied-station-2026-11-01-56-papers-technology-map](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-574.md)

- [scalenav_arxiv_2610_25690.md](../../sources/papers/scalenav_arxiv_2610_25690.md)
- [wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)
- [arXiv:2610.25690](https://arxiv.org/abs/2610.25690)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.25690)
- [项目页](https://zju3dv.github.io/ScaleNav/)
- [https://github.com/MachEmbodied/ScaleNav](https://github.com/MachEmbodied/ScaleNav)


## 原文边界核对

论文区分单视角开放词汇目标与语言导航的指标，单视角 OVON 成功为 86.5%；表 2 独立报告互联网视频条件。

真机四足演示与仿真统计分开；互联网视频不自动提供带动作的机器人轨迹。

## 工程实践

真机四足演示与仿真统计分开；互联网视频不自动提供带动作的机器人轨迹。


## 局限与风险

真机四足演示与仿真统计分开；互联网视频不自动提供带动作的机器人轨迹。
