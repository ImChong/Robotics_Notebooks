---
type: entity
project_id: proactive-human-in-the-loop-correction
tags: [paper, benchmark, evaluation]
status: complete
updated: 2027-01-02
arxiv: "2611.05667"
project: "https://intuitive-robots.github.io/PHIL-page/"
summary: "Proactive Human-in-the-Loop Correction（arXiv:2611.05667）：操作者能在扩展现实设备里看见机器人下一步打算怎么动。"
original: ../../sources/papers/proactive_human_in_the_loop_correction_arxiv_2611_05667.md
sources:
  - ../../sources/papers/proactive_human_in_the_loop_correction_arxiv_2611_05667.md
  - ../../sources/sites/proactive-human-in-the-loop-correction.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
  - ../overview/hub-embodied-eval-benchmark.md
authors:
  - "Xinkai Jiang"
  - "Jing Jiang"
  - "Hongyi Zhou"
  - "Pankhuri Vanjani"
  - "Ahmad Baki"
  - "Jakub Suliga"
  - "Ge Li"
  - "Zhuoyue Li"
  - "Gerhard Neumann"
  - "Rudolf Lioutikov"
---

# Proactive Human-in-the-Loop Correction（arXiv:2611.05667）

**Proactive Human-in-the-Loop Correction**（*Correct Robots Before They Make Mistakes: Proactive Human-in-the-Loop Intervention via Preference Learning*，[arXiv:2611.05667](https://arxiv.org/abs/2611.05667)，[项目页](https://intuitive-robots.github.io/PHIL-page/)）来自 [具身智能小站 2026-11-05 盘点](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)，属「策略泛化与评测」组。

> 署名核对（2027-01-02）：[arXiv:2611.05667v1 作者元数据](https://arxiv.org/abs/2611.05667v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**操作者能在扩展现实设备里看见机器人下一步打算怎么动。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Proactive Human-in-the-Loop Correction | Correct Robots Before They Make Mistakes: Proactive Human-in-the-Loop Intervention via Preference Learning | 本文方法 / 基准的简称 |

## 为什么重要

- 看见机器人将要抓偏，提前接手。PHIL 把同一起点的原计划和人工纠正动作配成对，用于后续训练，并在四项真机任务中比较提前和事后接手。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-05）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.05667](https://arxiv.org/abs/2611.05667) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 操作者能在扩展现实设备里看见机器人下一步打算怎么动。 |
| **文内指标** | 公众号转述：PHIL 把同一起点的原计划和人工纠正动作配成对，用于后续训练，并在四项真机任务中比较提前和事后接手。 |

### 方法流程图

```mermaid
flowchart LR
    A["机器人策略生成原计划动作"] --> B["扩展现实 (XR) 设备实时可视化预览"]
    B --> C["操作者预判失误并提前接手纠正"]
    A --> D["同一起点原计划与纠正动作配对"]
    C --> D
    D --> E["偏好学习更新机器人策略"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 实验与评测

- 公众号转述：PHIL 把同一起点的原计划和人工纠正动作配成对，用于后续训练，并在四项真机任务中比较提前和事后接手。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**看见机器人将要抓偏，提前接手：PHIL 把同一起点的原计划和人工纠正动作配成对，用于后续训练，并在四项真机任务中比较提前和事后接手。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：操作者能在扩展现实设备里看见机器人下一步打算怎么动。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。


## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。
## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [embodied-station-2026-11-05-43-papers-technology-map](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)
- [具身评测基准选型闭环（知识链）](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [proactive_human_in_the_loop_correction_arxiv_2611_05667.md](../../sources/papers/proactive_human_in_the_loop_correction_arxiv_2611_05667.md)
- [wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)
- [arXiv:2611.05667](https://arxiv.org/abs/2611.05667)
- [proactive-human-in-the-loop-correction](../../sources/sites/proactive-human-in-the-loop-correction.md)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.05667)
- [项目页](https://intuitive-robots.github.io/PHIL-page/)
