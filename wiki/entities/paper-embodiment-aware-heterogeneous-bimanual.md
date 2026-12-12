---
type: entity
project_id: embodiment-aware-heterogeneous-bimanual
tags:
  - paper
  - manipulation
  - contact-rich
status: complete
updated: 2026-11-01
arxiv: "2610.23551"
project: https://sukhvansh2004.github.io/Bimanual-Manipulation/
related:
  - ../tasks/manipulation.md
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/tactile-sensing.md
  - ../tasks/bimanual-manipulation.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
sources:
  - ../../sources/papers/embodiment_aware_heterogeneous_bimanual_arxiv_2610_23551.md
  - ../../sources/sites/embodiment-aware-heterogeneous-bimanual.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
summary: "Embodiment-Aware Heterogeneous Bimanual（arXiv:2610.23551）：从单次人类示范给出的物体轨迹出发，联合规划双臂分工、抓取兼容和交接；真实异构末端实验验证互补性，但仍依赖物体模型与既定轨迹。"
original:
  - ../../sources/papers/last500-20261212-rank-254.md
---

# Embodiment-Aware Heterogeneous Bimanual（arXiv:2610.23551）

**Embodiment-Aware Heterogeneous Bimanual**（*Embodiment-Aware Planning for Heterogeneous Bimanual Manipulation*，[arXiv:2610.23551](https://arxiv.org/abs/2610.23551)，[项目页](https://sukhvansh2004.github.io/Bimanual-Manipulation/)）来自 [具身智能小站 2026-11-01 盘点](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)，属「灵巧、接触与精细操作」组。

## 一句话定义

**从单次人类示范给出的物体轨迹出发，联合规划双臂分工、抓取兼容和交接；真实异构末端实验验证互补性，但仍依赖物体模型与既定轨迹。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Embodiment-Aware Heterogeneous Bimanual | Embodiment-Aware Planning for Heterogeneous Bimanual Manipulation | 本文方法 / 基准的简称 |

## 工程实践

换臂成功不代表双臂都完成全程；需分开标注基座条件、持物和末端可达性。

## 局限与风险

换臂成功不代表双臂都完成全程；需分开标注基座条件、持物和末端可达性。

## 为什么重要

- 吸盘与平行夹爪，按任务阶段接力。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-01）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
    A["单次人类示范 RGB-D"] --> B["FoundationPose 6D 位姿跟踪 + 时间滤波"]
    B --> C["物体轨迹离散为 N 段 ξ_i"]
    M["已知物体 CAD mesh"] --> B
    M --> G["geometry-based 抓取生成器 SampleGrasps"]
    G --> H["DPP 熵子集选择：兼顾抓取质量与多样性"]
    H --> I["为每个候选抓取生成末端轨迹"]
    C --> I
    I --> J["可行性检查：抓取 / EAIK 解析逆解 / 碰撞自由运动规划"]
    J --> K["可行 arm-trajectory 状态 s_i = (r_i, τ_i)"]
    K --> L["段代价 C：平滑度 C1 + Yoshikawa 可操作度 C2"]
    K --> N["转移代价 Φ：交接 handover 代价 / 抓取对不兼容或同臂换轨迹为无穷"]
    L --> O["动态规划 Bellman 递推 V_i(s)"]
    N --> O
    O --> P["回溯前驱 π_i(s) 得全局最优臂分配序列"]
    P --> Q["双 Franka FR3 执行（吸盘 + 平行夹爪）"]
```

图依据：论文 §IV-A–E / Fig.2

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.23551](https://arxiv.org/abs/2610.23551) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 从单次人类示范给出的物体轨迹出发，联合规划双臂分工、抓取兼容和交接；真实异构末端实验验证互补性，但仍依赖物体模型与既定轨迹。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [动态评测、技能编译与环境潜变量适配：具身智能小站 11-01 期 56 篇阅读坐标](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**吸盘与平行夹爪，按任务阶段接力：从单次人类示范给出的物体轨迹出发，联合规划双臂分工、抓取兼容和交接；真实异构末端实验验证互补性，但仍依赖物体模型与既定轨迹。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：从单次人类示范给出的物体轨迹出发，联合规划双臂分工、抓取兼容和交接；真实异构末端实验验证互补性，但仍依赖物体模型与既定轨迹。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [tactile-sensing](../concepts/tactile-sensing.md)
- [bimanual-manipulation](../tasks/bimanual-manipulation.md)
- [embodied-station-2026-11-01-56-papers-technology-map](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)

## 参考来源

- [embodiment_aware_heterogeneous_bimanual_arxiv_2610_23551.md](../../sources/papers/embodiment_aware_heterogeneous_bimanual_arxiv_2610_23551.md)
- [wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)
- [arXiv:2610.23551](https://arxiv.org/abs/2610.23551)
- [arXiv PDF](https://arxiv.org/pdf/2610.23551)：已通读方法部分（实验与附录以略读为准）：摘要、§I–§V（问题建模、轨迹提取、抓取生成与 DPP、可行性与代价、交接转移、动态规划、beam search、实验设定）；实验结果表仅浏览

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.23551)
- [项目页](https://sukhvansh2004.github.io/Bimanual-Manipulation/)


## 一手证据核对：表 I–II、切换与操作度消融

表 I 的 520 次为仿真评测；任务完成与交接是不同指标，拿掉切换代价与操作度约束也属于独立对照。

换臂成功不代表双臂都完成全程；需分开标注基座条件、持物和末端可达性。

- [原文核对归档](../../sources/papers/last500-20261212-rank-254.md)。
