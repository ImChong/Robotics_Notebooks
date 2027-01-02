---
type: entity
project_id: feijoa
tags:
  - paper
  - mobile-manipulation
  - navigation
status: complete
updated: 2027-01-02
arxiv: "2611.04080"
project: https://williamshen-nz.github.io/feijoa/
related:
  - ../tasks/vision-language-navigation.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-221.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-221.md
  - ../../sources/papers/feijoa_arxiv_2611_04080.md
  - ../../sources/sites/feijoa.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "Feijoa（arXiv:2611.04080）：根据当前指令反复查询RGB-D场景，而非依赖固定语义表示；结合可达性检查与执行验证，在Spot真机上展示开放指令下的移动操作与失败恢复。"
authors:
  - "Aditya Agarwal"
  - "William Shen"
  - "Sahit Chintalapudi"
  - "Lucy Cai"
  - "Nishanth Kumar"
  - "Aidan Curtis"
  - "Travis Manderson"
  - "Tomás Lozano-Pérez"
  - "Leslie Pack Kaelbling"
---

# Feijoa（arXiv:2611.04080）

**Feijoa**（*Feijoa: Task-Driven Grounding and Execution for Mobile Manipulation*，[arXiv:2611.04080](https://arxiv.org/abs/2611.04080)，[项目页](https://williamshen-nz.github.io/feijoa/)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「移动操作与导航」组。

> 署名核对（2027-01-02）：[arXiv:2611.04080v1 作者元数据](https://arxiv.org/abs/2611.04080v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**根据当前指令反复查询RGB-D场景，而非依赖固定语义表示；结合可达性检查与执行验证，在Spot真机上展示开放指令下的移动操作与失败恢复。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Feijoa | Feijoa: Task-Driven Grounding and Execution for Mobile Manipulation | 本文方法 / 基准的简称 |

## 为什么重要

- 先理解任务，再寻找可执行目标。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-04）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.04080](https://arxiv.org/abs/2611.04080) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 根据当前指令反复查询RGB-D场景，而非依赖固定语义表示；结合可达性检查与执行验证，在Spot真机上展示开放指令下的移动操作与失败恢复。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

### 方法流程图

```mermaid
flowchart LR
    A["开放语言指令与 RGB-D 场景"] --> B["任务驱动反复查询场景接地目标"]
    B --> C["机器人可达性检查"]
    C --> D["Spot 真机执行与结果验证"]
    D -->|"失败时"| B
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**先理解任务，再寻找可执行目标：根据当前指令反复查询RGB-D场景，而非依赖固定语义表示；结合可达性检查与执行验证，在Spot真机上展示开放指令下的移动操作与失败恢复。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：根据当前指令反复查询RGB-D场景，而非依赖固定语义表示；结合可达性检查与执行验证，在Spot真机上展示开放指令下的移动操作与失败恢复。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

将语言检索、几何可达及完成后验证分开统计。

## 局限与风险

检索精确度不能替代整任务成功率。

### 原文核对：证据与适用边界

表 1 的 103 个问题覆盖四次扫描；查询时间不含预处理。Spot 真机 50 次试验另行报告。

检索精确度不能替代整任务成功率。

## 关联页面

- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [locomotion](../tasks/locomotion.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-221.md)

- [feijoa_arxiv_2611_04080.md](../../sources/papers/feijoa_arxiv_2611_04080.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.04080](https://arxiv.org/abs/2611.04080)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.04080)
- [项目页](https://williamshen-nz.github.io/feijoa/)
