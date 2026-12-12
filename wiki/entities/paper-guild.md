---
type: entity
project_id: guild
tags:
  - paper
  - dexterous
  - imitation-learning
status: complete
updated: 2026-11-05
arxiv: "2611.05368"
project: https://robin-lab.cs.utexas.edu/guild2026/
related:
  - ../methods/imitation-learning.md
  - ../concepts/dexterous-kinematics.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
sources:
  - ../../sources/papers/guild_arxiv_2611_05368.md
  - ../../sources/sites/guild.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "GUILD（arXiv:2611.05368）：让人反复演示同一类抓取，未必能帮机器人应付部署现场。"
original:
  - ../../sources/papers/next500-20261212-rank-250.md
---

# GUILD（arXiv:2611.05368）

**GUILD**（*GUILD: Guided Iterative Data Collection for Imitation Learning*，[arXiv:2611.05368](https://arxiv.org/abs/2611.05368)，[项目页](https://robin-lab.cs.utexas.edu/guild2026/)）来自 [具身智能小站 2026-11-05 盘点](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)，属「灵巧操作与示范学习」组。

## 一句话定义

**让人反复演示同一类抓取，未必能帮机器人应付部署现场。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GUILD | GUILD: Guided Iterative Data Collection for Imitation Learning | 本文方法 / 基准的简称 |

## 工程实践

最终聚合数据上的表现是指定任务参数空间与采集迭代下的结果；复测需锁定预算。

## 局限与风险

最终聚合数据上的表现是指定任务参数空间与采集迭代下的结果；复测需锁定预算。

## 为什么重要

- 下一条遥操作示范该采什么。GUILD 先请视觉语言模型提议场景，再估计每批示范对目标任务的贡献，据此决定下一轮该换什么物体、怎样摆放。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-05）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.05368](https://arxiv.org/abs/2611.05368) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 让人反复演示同一类抓取，未必能帮机器人应付部署现场。 |
| **文内指标** | 公众号转述：GUILD 先请视觉语言模型提议场景，再估计每批示范对目标任务的贡献，据此决定下一轮该换什么物体、怎样摆放。 |

### 方法流程图

```mermaid
flowchart LR
    A["视觉语言模型提议采集场景"] --> B["执行遥操作采集当前批次示范"]
    B --> C["估计各批示范对目标任务的贡献"]
    C --> D["决定下一轮物体更换与摆放布局"]
    D --> A
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号转述：GUILD 先请视觉语言模型提议场景，再估计每批示范对目标任务的贡献，据此决定下一轮该换什么物体、怎样摆放。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**下一条遥操作示范该采什么：GUILD 先请视觉语言模型提议场景，再估计每批示范对目标任务的贡献，据此决定下一轮该换什么物体、怎样摆放。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：让人反复演示同一类抓取，未必能帮机器人应付部署现场。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-05-43-papers-technology-map](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)

## 参考来源

- [guild_arxiv_2611_05368.md](../../sources/papers/guild_arxiv_2611_05368.md)
- [wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)
- [arXiv:2611.05368](https://arxiv.org/abs/2611.05368)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.05368)
- [项目页](https://robin-lab.cs.utexas.edu/guild2026/)


## 一手证据核对：表 1–3 与 §6

作者交替做任务提议、收集、策略诊断；用 VLM 的语义可取性引导候选，但之后还要靠数据评价决定是否再采。

最终聚合数据上的表现是指定任务参数空间与采集迭代下的结果；复测需锁定预算。

- [原文核对归档](../../sources/papers/next500-20261212-rank-250.md)。
