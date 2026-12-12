---
type: entity
tags:
  - paper
  - differentiable-simulation
  - locomotion
  - sim2real
status: complete
updated: 2026-12-12
arxiv: "2404.02887"
related:
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/freedof_sim2real_41_schwarke-differentiable-simulation-locomotion-corl.md
sources:
  - ../../sources/papers/freedof_sim2real_41_schwarke-differentiable-simulation-locomotion-corl.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "可微接触模型突破腿足部署瓶颈，首个完全在可微仿真中训练并零样本上真机的腿足 locomotion。"
---

# Learning deployable locomotion control via differentiable simulation

**Learning deployable locomotion control via differentiable simulation**（[arXiv:2404.02887](https://arxiv.org/abs/2404.02887)）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[41/44]**，归类 **可微仿真**。

## 一句话定义

可微接触模型突破腿足部署瓶颈，首个完全在可微仿真中训练并零样本上真机的腿足 locomotion。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机 |
| CoRL | Conference on Robot Learning | 机器人学习会议 |
| Contact | Contact model | 接触动力学模型 |

## 为什么重要

- 文内可微仿真横切工具代表；腿足此前卡在接触梯度。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **可微仿真** 节点。
- 开源结论：**待核实**（步骤 2.5，2026-09-20）。

## 流程总览

```mermaid
flowchart TD
  subgraph SIM["可微刚体仿真（NVIDIA Warp，自动微分）"]
    A["广义坐标动力学<br/>Moreau 时间步进"] --> B["Gauss-Seidel 求解硬接触 NCP"]
    B --> C["解析平滑：冲量按 sigmoid(d, κ) 缩放<br/>得到可用的一阶梯度"]
  end
  ACT["PD 律执行器模型<br/>由真机执行器数据拟合"] --> A
  DR["域随机化"] --> A
  RW["可微奖励<br/>足端高度轨迹替代 feet air time"] --> SHAC
  C --> SHAC["SHAC 训练<br/>短视野 (h=12) 一阶梯度反向传播 + 值函数近似长期回报"]
  SHAC --> POL["速度跟踪策略<br/>ANYmal D"]
  POL -->|"零样本部署"| REAL["真实四足机器人"]
```

图依据：论文 §3.2–§3.4、§4（短视野长度 h=12 见 §4 Fig.5 讨论）。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | CoRL 2025 |
| **文内章节** | 可微仿真 |
| **要点** | 兼顾梯度信息量与物理保真的接触模型 + 端到端策略优化。 |
| **开源** | **待核实** |


## 源码运行时序图

**不适用（待核实）** — 截至 2026-09-20 以项目页/论文 Code availability 为准；入库未核验可运行入口。


## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [41/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是「兼顾梯度信息量与物理保真的接触模型 + 端到端策略优化」，对应证据是不同接触平滑化程度下**梯度质量与最终策略性能**的权衡曲线。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **可微仿真**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 与无梯度 RL 基线对比时须同时对齐样本预算与 wall-clock；只比样本数会高估可微仿真的收益。 |
| **开源状态** | **待核实** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**可微仿真可用于辨识或直接训策略，但非光滑接触梯度仍需谨慎。**

1. 文内角色：可微仿真 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：兼顾梯度信息量与物理保真的接触模型 + 端到端策略优化。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 局限与风险

表 1 硬接触评估中，软接触训练的策略回报 325±250、时长 1.58±1.15 s；平滑接触训练为 2255±99、9.73±0.25 s，是真机前的模型对照。

## 工程实践

作者将可微仿真训练策略转到 ANYmal D；SHAC 的样本利用率与更贵的单迭代时间要分别比较，简单 PD 驱动模型也不保证高精度机型迁移。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Locomotion](../tasks/locomotion.md)：该论文以足式机器人运动控制为目标任务，展示了完全在可微仿真中训练并零样本迁移到真机的可行性。
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：工作结合真机执行器拟合模型、域随机化与平滑接触可微仿真梯度，打通了从可微训练到实机部署的迁移流程。

## 参考来源

- [freedof_sim2real_41_schwarke-differentiable-simulation-locomotion-corl.md](../../sources/papers/freedof_sim2real_41_schwarke-differentiable-simulation-locomotion-corl.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)
- [arXiv PDF](https://arxiv.org/pdf/2404.02887)：已通读方法部分（实验与附录以略读为准）：§3 Method（3.1–3.4）、§4 Experimental Results、§5 Conclusion

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2404.02887)
- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
