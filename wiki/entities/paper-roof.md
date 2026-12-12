---
type: entity
project_id: roof
tags:
  - paper
  - humanoid
  - dexterous
status: complete
updated: 2026-12-12
arxiv: "2610.42097"
project: https://lu-yidan.github.io/ROOF/
related:
  - ../tasks/locomotion.md
  - ../concepts/motion-retargeting.md
  - ../concepts/dexterous-kinematics.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
original: ../../sources/papers/last500-20261212-552.md
sources:
  - ../../sources/papers/last500-20261212-552.md
  - ../../sources/papers/roof_arxiv_2610_42097.md
  - ../../sources/sites/roof.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
summary: "ROOF（arXiv:2610.42097）：ROOF 学习头顶受限时的恢复动作，通过接触支撑和几何逃逸引导协调清障与起身。"
---

# ROOF（arXiv:2610.42097）

**ROOF**（*ROOF: Learning Humanoid Fall Recovery under Overhead Constraints*，[arXiv:2610.42097](https://arxiv.org/abs/2610.42097)，[项目页](https://lu-yidan.github.io/ROOF/)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「人形与灵巧控制」组。

## 一句话定义

**ROOF 学习头顶受限时的恢复动作，通过接触支撑和几何逃逸引导协调清障与起身。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ROOF | ROOF: Learning Humanoid Fall Recovery under Overhead Constraints | 本文方法 / 基准的简称 |

## 为什么重要

- 跌倒后，先腾出起身空间。真机实验覆盖多种障碍，说明仿真恢复率不能替代现场成功率。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-03）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.42097](https://arxiv.org/abs/2610.42097) |
| **开源** | **项目页未列 GitHub** |
| **要点** | ROOF 学习头顶受限时的恢复动作，通过接触支撑和几何逃逸引导协调清障与起身。 |
| **文内指标** | 公众号转述：真机实验覆盖多种障碍，说明仿真恢复率不能替代现场成功率。 |

### 方法流程图

```mermaid
flowchart LR
    A["跌倒状态与头顶受限环境"] --> B["接触支撑建模与几何逃逸引导"]
    B --> C["协调清障与起身恢复策略"]
    C --> D["受限空间人形安全起身"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号转述：真机实验覆盖多种障碍，说明仿真恢复率不能替代现场成功率。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**跌倒后，先腾出起身空间：真机实验覆盖多种障碍，说明仿真恢复率不能替代现场成功率。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：ROOF 学习头顶受限时的恢复动作，通过接触支撑和几何逃逸引导协调清障与起身。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [locomotion](../tasks/locomotion.md)
- [motion-retargeting](../concepts/motion-retargeting.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)

- [平衡恢复](../tasks/balance-recovery.md)：了解失稳后的平衡与恢复。

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-552.md)

- [roof_arxiv_2610_42097.md](../../sources/papers/roof_arxiv_2610_42097.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2610.42097](https://arxiv.org/abs/2610.42097)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.42097)
- [项目页](https://lu-yidan.github.io/ROOF/)


## 原文边界核对

表 I 按低、中、高净空初始状态并按训练阶段分配；方法明确处理上方空间限制而非一般无障碍起身。

能在作者设置的遮挡下恢复不代表任意顶部净空或真实障碍材质都安全。

## 工程实践

能在作者设置的遮挡下恢复不代表任意顶部净空或真实障碍材质都安全。


## 局限与风险

能在作者设置的遮挡下恢复不代表任意顶部净空或真实障碍材质都安全。
