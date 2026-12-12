---
type: entity
project_id: knowing-where-to-look
tags:
  - paper
  - world-model
  - memory
status: complete
updated: 2026-12-12
arxiv: "2611.00499"
project: https://skymanaditya1.github.io/objsearch-website/
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
sources:
  - ../../sources/papers/health-next500-375-knowing-where-to-look.md
  - ../../sources/papers/knowing_where_to_look_arxiv_2611_00499.md
  - ../../sources/sites/knowing-where-to-look.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
summary: "Knowing Where to Look（arXiv:2611.00499）：把视觉语言模型的物体位置判断与几何占据信息融合为三维信念场，驱动换视角、移动和开柜搜索。"
original: ../../sources/papers/health-next500-375-knowing-where-to-look.md
---

# Knowing Where to Look（arXiv:2611.00499）

**Knowing Where to Look**（*Knowing Where to Look: Interactive Object Search via Spatial-Semantic Fusion*，[arXiv:2611.00499](https://arxiv.org/abs/2611.00499)，[项目页](https://skymanaditya1.github.io/objsearch-website/)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「世界模型、记忆与交互」组。

## 一句话定义

**把视觉语言模型的物体位置判断与几何占据信息融合为三维信念场，驱动换视角、移动和开柜搜索。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Knowing Where to Look | Knowing Where to Look: Interactive Object Search via Spatial-Semantic Fusion | 本文方法 / 基准的简称 |

## 为什么重要

- 找东西要同时理解语义和遮挡。系统在双臂移动人形平台上验证。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-03）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.00499](https://arxiv.org/abs/2611.00499) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 把视觉语言模型的物体位置判断与几何占据信息融合为三维信念场，驱动换视角、移动和开柜搜索。 |
| **文内指标** | 公众号转述：系统在双臂移动人形平台上验证。 |

### 方法流程图

```mermaid
flowchart LR
    VLM["视觉语言模型 (物体位置语义判断)"] --> Fuse["空间-语义融合模块"]
    Geo["几何占据信息 (遮挡与三维空间)"] --> Fuse
    Fuse --> Belief["三维信念场 (3D Belief Field)"]
    Belief --> Act["交互式搜索动作 (换视角/移动/开柜搜索)"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号转述：系统在双臂移动人形平台上验证。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**找东西要同时理解语义和遮挡：系统在双臂移动人形平台上验证。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：把视觉语言模型的物体位置判断与几何占据信息融合为三维信念场，驱动换视角、移动和开柜搜索。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

同一动作预算下分开统计主动观察、交互、找对以及拿到目标四个事件；不能把一次图示当成全量平均。

## 局限与风险

§V-E 是特定轮式双臂平台的失败分析；如果底层交互技能失败或语义位置先验误导，信念更新不保证任务完成。

## 一手资料复核

§III 把占据射线与 VLM 语义先验合并成体素信念；§V 胶带示例里，系统先观察未知区域再开抽屉，几何基线则在预算内没找到。

§V-E 是特定轮式双臂平台的失败分析；如果底层交互技能失败或语义位置先验误导，信念更新不保证任务完成。

## 关联页面

- [world-action-models](../concepts/world-action-models.md)
- [generative-world-models](../methods/generative-world-models.md)
- [vla](../methods/vla.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-next500-375-knowing-where-to-look.md)

- [knowing_where_to_look_arxiv_2611_00499.md](../../sources/papers/knowing_where_to_look_arxiv_2611_00499.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2611.00499](https://arxiv.org/abs/2611.00499)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.00499)
- [项目页](https://skymanaditya1.github.io/objsearch-website/)
