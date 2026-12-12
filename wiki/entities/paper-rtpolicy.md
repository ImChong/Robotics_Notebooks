---
type: entity
project_id: rtpolicy
tags:
  - paper
  - vla
  - policy-deployment
status: complete
updated: 2026-12-12
arxiv: "2610.41625"
project: https://d-robotics-ai-lab.github.io/RTPolicy.project
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
original: ../../sources/papers/last500-20261212-555.md
sources:
  - ../../sources/papers/last500-20261212-555.md
  - ../../sources/papers/rtpolicy_arxiv_2610_41625.md
  - ../../sources/sites/rtpolicy.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
summary: "RTPolicy（arXiv:2610.41625）：RTPolicy 用视角融合与视觉压缩减少动作生成成本，并在双臂异步执行中验证。"
---

# RTPolicy（arXiv:2610.41625）

**RTPolicy**（*RTPolicy: Real-Time (32.9 Hz) Multi-View Visuomotor Policy for Robotic Manipulation on Edge Devices*，[arXiv:2610.41625](https://arxiv.org/abs/2610.41625)，[项目页](https://d-robotics-ai-lab.github.io/RTPolicy.project)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「策略学习与部署」组。

## 一句话定义

**RTPolicy 用视角融合与视觉压缩减少动作生成成本，并在双臂异步执行中验证。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RTPolicy | RTPolicy: Real-Time (32.9 Hz) Multi-View Visuomotor Policy for Robotic Manipulation on Edge Devices | 本文方法 / 基准的简称 |

## 为什么重要

- 边缘设备上的多视角实时策略。推理速度与芯片、数值精度相关，不能把设备上的频率视为通用指标。
- 开源结论：**已开源**（步骤 2.5，2026-11-03）。公众号未给代码链接；项目页链接的 D-Robotics-AI-Lab/RTPolicy 经 git ls-remote 可达。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.41625](https://arxiv.org/abs/2610.41625) |
| **开源** | **已开源** |
| **要点** | RTPolicy 用视角融合与视觉压缩减少动作生成成本，并在双臂异步执行中验证。 |
| **文内指标** | 公众号转述：推理速度与芯片、数值精度相关，不能把设备上的频率视为通用指标。 |

### 方法流程图

```mermaid
flowchart LR
    A["多视角相机输入"] --> B["视角融合与视觉压缩"]
    B --> C["边缘端实时动作生成策略 (32.9 Hz 目标)"]
    C --> D["双臂异步执行"]
```

## 源码运行时序图

**不适用（已开源）** — 公众号未给代码链接；项目页链接的 D-Robotics-AI-Lab/RTPolicy 经 git ls-remote 可达。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号转述：推理速度与芯片、数值精度相关，不能把设备上的频率视为通用指标。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**边缘设备上的多视角实时策略：推理速度与芯片、数值精度相关，不能把设备上的频率视为通用指标。**

1. 开源边界：**已开源** — 公众号未给代码链接；项目页链接的 D-Robotics-AI-Lab/RTPolicy 经 git ls-remote 可达。
2. 核心机制：RTPolicy 用视角融合与视觉压缩减少动作生成成本，并在双臂异步执行中验证。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-555.md)

- [rtpolicy_arxiv_2610_41625.md](../../sources/papers/rtpolicy_arxiv_2610_41625.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2610.41625](https://arxiv.org/abs/2610.41625)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.41625)
- [项目页](https://d-robotics-ai-lab.github.io/RTPolicy.project)


## 原文边界核对

论文在 50 项基准报告平均 52.26%，真机实验另平均 72.0%；所列 32.9 Hz 为指定设备配置下的推理率。

不同组件与环境的平均值不要混合，推理率不同于传感到执行闭环速率。

## 工程实践

不同组件与环境的平均值不要混合，推理率不同于传感到执行闭环速率。


## 局限与风险

不同组件与环境的平均值不要混合，推理率不同于传感到执行闭环速率。
