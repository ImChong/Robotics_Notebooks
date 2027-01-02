---
type: entity
tags:
  - paper
  - sim2real
  - evaluation
  - benchmark
status: complete
updated: 2027-01-02
venue: "RA-L 2020"
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/reinforcement-learning.md
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
sources:
  - ../../sources/papers/freedof_sim2real_38_kadian-sim2real-predictivity.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "系统研究仿真评测指标能否预测真机表现，为 benchmark 设计提供依据。"
original: ../../sources/papers/freedof_sim2real_38_kadian-sim2real-predictivity.md
arxiv: "1912.06321"
authors:
  - "Abhishek Kadian"
  - "Joanne Truong"
  - "Aaron Gokaslan"
  - "Alexander Clegg"
  - "Erik Wijmans"
  - "Stefan Lee"
  - "Manolis Savva"
  - "Sonia Chernova"
  - "Dhruv Batra"
---

# Sim2Real predictivity: does evaluation in simulation predict real-world performance?

**Sim2Real predictivity: does evaluation in simulation predict real-world performance?**（RA-L 2020）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[38/44]**，归类 **监控与评测**。

> 署名核对（2027-01-02）：[arXiv:1912.06321v2 作者元数据](https://arxiv.org/abs/1912.06321v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

系统研究仿真评测指标能否预测真机表现，为 benchmark 设计提供依据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机 |
| RA-L | Robotics and Automation Letters | IEEE 机器人快报 |
| Benchmark | Benchmark | 标准化评测套件 |

## 为什么重要

- 文内评测侧代表；呼应「离线指标与硬件表现脱钩」。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **监控与评测** 节点。
- 开源结论：**待核实**（步骤 2.5，2026-09-20）。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | RA-L 2020 |
| **文内章节** | 监控与评测 |
| **要点** | 跨 sim/real 任务对比相关性；提出 predictivity 概念。 |
| **开源** | **待核实** |

### 方法流程图

```mermaid
flowchart LR
    Pol["同一批待测策略"] --> SimEval["仿真环境评测 (获取仿真指标)"]
    Pol --> RealEval["真机平台评测 (获取实机指标)"]
    SimEval --> Corr["跨 Sim/Real 相关性统计分析 (Predictivity)"]
    RealEval --> Corr
    Corr --> Cal["校准 Benchmark 设计与真机外推预期"]
```


## 源码运行时序图

**不适用（待核实）** — 截至 2026-09-20 以项目页/论文 Code availability 为准；入库未核验可运行入口。


## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [38/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是「跨 sim/real 任务对比相关性；提出 predictivity 概念」，对应证据是同一批策略在 sim 与 real 上成绩的**相关性统计**，而非单个策略的成功率。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **监控与评测**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 相关性只对「某个仿真器 + 某个任务族」成立；换仿真器或换任务族必须重测，不能假设predictivity 可继承。 |
| **开源状态** | **待核实** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**仿真 leaderboard 高不等于部署可用；需读 predictivity 文献校准期望。**

1. 文内角色：监控与评测 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：跨 sim/real 任务对比相关性；提出 predictivity 概念。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [具身大模型评测基准选型闭环知识链](../queries/embodied-eval-benchmark-selection-loop.md) — 本文系统追问「仿真评测指标能否预测真机表现」，是该闭环第 ④ 层「sim↔real 评测 gap 校准：评测结论能否外推真机」的奠基性参考

- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：对照任务设置、接口与评估指标。
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：对照仿真与真实环境的迁移验证。

## 工程实践

对候选策略用相同地图、起终点与成功定义；分开测较强碰撞停止约束及滑墙近似对排序的影响，有条件时用独立场景验证调参效果。

## 局限与风险

结论限于该导航平台、候选策略和测试设置；即使排名稳定也不能拿仿真得分做真机绝对性能估计。

### 固定版本证据

配对 PointGoal 导航的 CODA 设置调优后，仿真与真机的成功率 SRCC 从 0.18 到 0.844，SPL 排序相关从 0.603 到 0.875；不是成功率本身上涨，也非全任务校准。

## 参考来源

- [freedof_sim2real_38_kadian-sim2real-predictivity.md](../../sources/papers/freedof_sim2real_38_kadian-sim2real-predictivity.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)

## 推荐继续阅读

- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
