---
type: entity
project_id: tactile-in-context-learning-agents
tags:
  - paper
  - tactile
  - manipulation
status: complete
updated: 2026-12-12
arxiv: "2610.27613"
project: https://no-518.github.io/tactile-eta/
code: https://github.com/No-518/Tactile-ETA
related:
  - ../methods/robotic-manipulation-systems.md
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-31-50-papers-technology-map.md
original: ../../sources/papers/tactile_in_context_learning_agents_arxiv_2610_27613.md
sources:
  - ../../sources/papers/tactile_in_context_learning_agents_arxiv_2610_27613.md
  - ../../sources/repos/tactile_in_context_learning_agents.md
  - ../../sources/sites/tactile-in-context-learning-agents.md
  - ../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md
summary: "Tactile In-Context Learning Agents（arXiv:2610.27613）：Tactile-ETA把动作与视觉、触觉片段对齐，作为冻结智能体的上下文经验；仿真和真机比较支持触觉信息增益，尚不是运动段内的高速触觉闭环。"
---

# Tactile In-Context Learning Agents（arXiv:2610.27613）

**Tactile In-Context Learning Agents**（*Embodied Task Agents Can Perform Fine Manipulation through Tactile In-Context Learning*，[arXiv:2610.27613](https://arxiv.org/abs/2610.27613)，[项目页](https://no-518.github.io/tactile-eta/)，[代码](https://github.com/No-518/Tactile-ETA)）来自 [具身智能小站 2026-10-31 盘点](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)，属「触觉与精细操作」组。

## 一句话定义

**Tactile-ETA把动作与视觉、触觉片段对齐，作为冻结智能体的上下文经验；仿真和真机比较支持触觉信息增益，尚不是运动段内的高速触觉闭环。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Tactile In-Context Learning Agents | Embodied Task Agents Can Perform Fine Manipulation through Tactile In-Context Learning | 本文方法 / 基准的简称 |

## 为什么重要

- 不调参数，也能读懂触觉示范。
- 开源结论：**已开源**（步骤 2.5，2026-10-31）。仓库可达（git ls-remote）。项目页 HTTP 200。
- 同期同组工作见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.27613](https://arxiv.org/abs/2610.27613) |
| **开源** | **已开源** |
| **要点** | Tactile-ETA把动作与视觉、触觉片段对齐，作为冻结智能体的上下文经验；仿真和真机比较支持触觉信息增益，尚不是运动段内的高速触觉闭环。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

固定 [`e7e5efbd`](https://github.com/No-518/Tactile-ETA/tree/e7e5efbd42d3be7532ff5eb940a3cb015c2f7818)，静态核对 README 的 `run.py` 入口与 `univtac_operation_mcp_server.py` 定义的 Pull Out Key 操作接口；未运行仿真、模型或真机。

```mermaid
sequenceDiagram
participant U as run.py 配置与示范包
  participant A as 冻结模型代理
  participant T as UniVTAC MCP 服务
  participant W as 模拟 worker
  U->>A: 传入任务与两条对齐示范
  loop 片段级决策
    A->>T: observe 或 execute_skill
    T->>W: 请求当前观测或一个受限技能
    W-->>T: 返回机器人状态与图像引用
    T-->>A: 校验后返回视觉、触觉及本体观测
  end
  A->>T: finish_episode
  T->>W: 结束并进行内部任务评估
```

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

表 1 每种条件每个任务 100 次仿真试验；固定当前观测和两个示范，仅将示范加上触觉，平均 15.75%→24.00%，Lift Can 单项由 3% 降至 2%。

- 横向索引见 [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**不调参数，也能读懂触觉示范：Tactile-ETA把动作与视觉、触觉片段对齐，作为冻结智能体的上下文经验；仿真和真机比较支持触觉信息增益，尚不是运动段内的高速触觉闭环。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。项目页 HTTP 200。
2. 核心机制：Tactile-ETA把动作与视觉、触觉片段对齐，作为冻结智能体的上下文经验；仿真和真机比较支持触觉信息增益，尚不是运动段内的高速触觉闭环。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

把当前触觉、示范中触觉及视觉动作示范拆成三个输入增量，使用相同示范轨迹、重置和任务接口，逐项报告。

## 局限与风险

研究只覆盖可用 API 和推理预算下的模型；策略在运动片段之间利用触觉，并未验证片段内的高速接触闭环。

## 关联页面

- [tactile-sensing](../concepts/tactile-sensing.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-10-31-50-papers-technology-map](../overview/embodied-station-2026-10-31-50-papers-technology-map.md)

- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：对照相关方法与适用场景。

## 参考来源

- [tactile_in_context_learning_agents_arxiv_2610_27613.md](../../sources/papers/tactile_in_context_learning_agents_arxiv_2610_27613.md)
- [wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md](../../sources/blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)
- [arXiv:2610.27613](https://arxiv.org/abs/2610.27613)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.27613)
- [项目页](https://no-518.github.io/tactile-eta/)
- [https://github.com/No-518/Tactile-ETA](https://github.com/No-518/Tactile-ETA)
