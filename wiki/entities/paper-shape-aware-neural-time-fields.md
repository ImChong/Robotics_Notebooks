---
type: entity
project_id: shape-aware-neural-time-fields
tags:
  - paper
  - motion-planning
  - planning
status: complete
updated: 2026-12-12
arxiv: "2610.22762"
code: https://github.com/Ymz2006/Shape-NTFields
related:
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
original: ../../sources/papers/last500-20261212-594.md
sources:
  - ../../sources/papers/last500-20261212-594.md
  - ../../sources/papers/shape_aware_neural_time_fields_arxiv_2610_22762.md
  - ../../sources/repos/shape_aware_neural_time_fields.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
summary: "Shape-Aware Neural Time Fields（arXiv:2610.22762）：Shape-NTFields学习形状相关到达时间场，再结合采样规划穿过障碍；二维、三维和真实闭环推动验证重规划效率，训练仍按形状与环境配置进行。"
---

# Shape-Aware Neural Time Fields（arXiv:2610.22762）

**Shape-Aware Neural Time Fields**（*Shape-Aware Neural Time Fields for Rigid-Body Motion and Manipulation Planning*，[arXiv:2610.22762](https://arxiv.org/abs/2610.22762)，[代码](https://github.com/Ymz2006/Shape-NTFields)）来自 [具身智能小站 2026-11-01 盘点](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)，属「感知、规划与系统」组。

## 一句话定义

**Shape-NTFields学习形状相关到达时间场，再结合采样规划穿过障碍；二维、三维和真实闭环推动验证重规划效率，训练仍按形状与环境配置进行。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Shape-Aware Neural Time Fields | Shape-Aware Neural Time Fields for Rigid-Body Motion and Manipulation Planning | 本文方法 / 基准的简称 |

## 为什么重要

- 路径规划同时考虑平移与旋转难度。
- 开源结论：**已开源**（步骤 2.5，2026-11-01）。仓库可达（git ls-remote）。
- 同期同组工作见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.22762](https://arxiv.org/abs/2610.22762) |
| **开源** | **已开源** |
| **要点** | Shape-NTFields学习形状相关到达时间场，再结合采样规划穿过障碍；二维、三维和真实闭环推动验证重规划效率，训练仍按形状与环境配置进行。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

以下为按仓库入口（`Ymz2006/Shape-NTFields`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as Ymz2006/Shape-NTFields
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Shape-Aware Neural Time Fields 模型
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

**路径规划同时考虑平移与旋转难度：Shape-NTFields学习形状相关到达时间场，再结合采样规划穿过障碍；二维、三维和真实闭环推动验证重规划效率，训练仍按形状与环境配置进行。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：Shape-NTFields学习形状相关到达时间场，再结合采样规划穿过障碍；二维、三维和真实闭环推动验证重规划效率，训练仍按形状与环境配置进行。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [locomotion](../tasks/locomotion.md)
- [sim2real](../concepts/sim2real.md)
- [embodied-station-2026-11-01-56-papers-technology-map](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-594.md)

- [shape_aware_neural_time_fields_arxiv_2610_22762.md](../../sources/papers/shape_aware_neural_time_fields_arxiv_2610_22762.md)
- [wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)
- [arXiv:2610.22762](https://arxiv.org/abs/2610.22762)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.22762)
- [https://github.com/Ymz2006/Shape-NTFields](https://github.com/Ymz2006/Shape-NTFields)


## 原文边界核对

表 I、II 的任务成功定义为无碰撞到达指定目标，并单列规划耗时。

配置空间到达不等价完整真实操作成功，不在未知几何上引申为安全保证。

## 工程实践

配置空间到达不等价完整真实操作成功，不在未知几何上引申为安全保证。


## 局限与风险

配置空间到达不等价完整真实操作成功，不在未知几何上引申为安全保证。
