---
type: entity
tags:
  - paper
  - residual-learning
  - sim2real
  - neural-augmented-simulation
status: complete
updated: 2026-10-06
venue: "CoRL 2018"
related:
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/freedof_sim2real_30_golemo-neural-augmented-robot-simulation.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "保留解析物理模型，用 RNN 学习残差修正不可建模的历史相关误差（回差、延迟等）。"
original:
  - ../../sources/papers/last500-20261212-rank-324.md
---

# Sim-to-real transfer with neural-augmented robot simulation

**Sim-to-real transfer with neural-augmented robot simulation**（CoRL 2018）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[30/44]**，归类 **残差学习**。

## 一句话定义

保留解析物理模型，用 RNN 学习残差修正不可建模的历史相关误差（回差、延迟等）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RNN | Recurrent Neural Network | 循环神经网络 |
| Sim2Real | Simulation to Real | 仿真到真机 |
| CoRL | Conference on Robot Learning | 机器人学习会议 |

## 工程实践

仅在所用设备、状态和动力学范围内验证；学习残差不自动保证未采样任务的模型正确。

## 局限与风险

仅在所用设备、状态和动力学范围内验证；学习残差不自动保证未采样任务的模型正确。

## 为什么重要

- 文内「替换 vs 叠加」分歧中的叠加/灰盒代表。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **残差学习** 节点。
- 开源结论：**待核实**（步骤 2.5，2026-09-20）。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | CoRL 2018 |
| **文内章节** | 残差学习 |
| **要点** | 物理仿真 + 神经网络残差项；循环结构表达时序误差。 |
| **开源** | **待核实** |

### 方法流程图

```mermaid
flowchart LR
    A["系统状态与历史动作序列"] --> B["解析物理仿真模型预测"]
    A --> C["RNN 学习历史相关残差 (回差/延迟)"]
    B --> D["叠加修正输出增强仿真状态"]
    C --> D
    D --> E["训练可迁移至真机的控制策略"]
```

## 源码运行时序图

**不适用（待核实）** — 截至 2026-09-20 以项目页/论文 Code availability 为准；入库未核验可运行入口。


## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [30/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是「物理仿真 + 神经网络残差项，循环结构表达时序误差」，对应证据是加残差项前后的真机轨迹预测误差，以及策略迁移成功率的对比。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **残差学习**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 残差网络在训练分布外会失效，属灰盒方法的固有边界；跨平台的误差数字不可直接搬用。 |
| **开源状态** | **待核实** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**灰盒组合保留可解释性，适合主误差可物理解释、剩余结构复杂的平台。**

1. 文内角色：残差学习 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：物理仿真 + 神经网络残差项；循环结构表达时序误差。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：该文在解析物理仿真中叠加 RNN 残差以补偿回差和延迟等不可建模时序误差，是缩小仿真与真机动力学差距的灰盒 Sim2Real 迁移路线。
- [Residual Policy Learning（残差策略学习）](../methods/residual-policy-learning.md)：该文保留物理先验模型并由神经网络学习残差修正项，与策略层在基础模型上叠加学习残差的思路在灰盒补偿结构上相呼应。

## 参考来源

- [freedof_sim2real_30_golemo-neural-augmented-robot-simulation.md](../../sources/papers/freedof_sim2real_30_golemo-neural-augmented-robot-simulation.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)

## 推荐继续阅读

- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)


## 一手证据核对：CoRL 原版正文、§方法及表 1

神经增强模拟器学习实机相对模拟过渡的残差；表 1 用 ErgoShield 轨迹差，与下游策略的任务完成是不同口径。

仅在所用设备、状态和动力学范围内验证；学习残差不自动保证未采样任务的模型正确。

- [原文核对归档](../../sources/papers/last500-20261212-rank-324.md)。
