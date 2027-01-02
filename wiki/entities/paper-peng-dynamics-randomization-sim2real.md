---
type: entity
tags:
  - paper
  - domain-randomization
  - sim2real
  - dynamics-randomization
status: complete
updated: 2027-01-02
arxiv: "1710.06537"
related:
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/freedof_sim2real_10_peng-dynamics-randomization-sim2real.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
original: ../../sources/papers/freedof_sim2real_10_peng-dynamics-randomization-sim2real.md
summary: "将域随机化从视觉扩展到质量、摩擦、时延等动力学参数，训练对参数分布鲁棒的策略。"
authors:
  - "Xue Bin Peng"
  - "Marcin Andrychowicz"
  - "Wojciech Zaremba"
  - "Pieter Abbeel"
institutions: [openai, berkeley]
---

# Sim-to-real transfer of robotic control with dynamics randomization

**Sim-to-real transfer of robotic control with dynamics randomization**（[arXiv:1710.06537](https://arxiv.org/abs/1710.06537)）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[10/44]**，归类 **域随机化**。

> 署名核对（2027-01-02）：[arXiv:1710.06537v3 作者元数据](https://arxiv.org/abs/1710.06537v3)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/1710.06537v3) 中明确匹配的已注册机构：OpenAI、UC Berkeley。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

将域随机化从视觉扩展到质量、摩擦、时延等动力学参数，训练对参数分布鲁棒的策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DR | Domain Randomization | 域随机化 |
| Sim2Real | Simulation to Real | 仿真到真机 |
| ICRA | International Conference on Robotics and Automation | 机器人旗舰会 |

## 为什么重要

- 文内 DR 打底第二篇；腿足与操作 Sim2Real 的共同引用起点。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **域随机化** 节点。
- 开源结论：**待核实**（步骤 2.5，2026-09-20）。

## 流程总览

```mermaid
flowchart TD
    S["每个 episode 开始：采样目标 g 与动力学参数 μ（质量、阻尼、摩擦、控制器增益、动作时间步、观测噪声等 95 个）"] --> ROLL["在 MuJoCo 仿真中用当前策略 rollout"]
    ROLL --> BUF["回放缓冲 M：存储 (τ, r, g, μ)"]
    BUF --> HER["以概率 k 用 HER 重放新目标并重算稀疏奖励"]
    HER --> RDPG["RDPG 更新"]
    RDPG --> POL["策略 π(s, z, g)：LSTM 记忆 z 由历史状态与动作推断动力学（不接收 μ）"]
    RDPG --> CRITIC["全知评论家 Q(s, a, y, g, μ)：训练时额外输入 μ"]
    POL --> ROLL
    POL --> DEPLOY["直接部署到真实 Fetch 机械臂做推冰球任务"]
```

图依据：论文 §IV 方法（A 任务、B 状态与动作、C 动力学随机化、D 自适应策略、E RDPG 与 Algorithm 1、F 网络结构）/ §III-B HER。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | ICRA 2018 |
| **文内章节** | 域随机化 |
| **要点** | 在仿真中对动力学参数采样，优化期望回报下的策略。 |
| **开源** | **待核实** |


## 源码运行时序图

**不适用（待核实）** — 截至 2026-09-20 以项目页/论文 Code availability 为准；入库未核验可运行入口。


## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [10/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是「在仿真中对动力学参数采样，优化期望回报下的策略」，对应证据是带 / 不带 DR 的真机迁移成功率对比，以及随机化范围的消融。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **域随机化**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 随机化范围是针对该机型标定出来的；范围数字不可跨平台搬用——范围过窄迁不过去，过宽则牺牲标称性能。 |
| **开源状态** | **待核实** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 工程实践

- **非对称 Actor-Critic 与记忆随机化范围校准**：按 `arXiv:1710.06537`，训练时可向 Critic 输入仿真特权物理参数 $\mu$ 加速拟合，而 Actor 仅保留历史观测/动作序列经 LSTM 隐式辨识环境动力学；动力学参数采样区间须贴近目标机型物理测算边界（过宽将显著损害标称精度）。

## 局限与风险

- **分布包络假设与保守策略退化**：当真实系统参数（如未建模柔性形变、非稳态摩擦或执行器非线性死区）超出仿真随机化区间，或采样范围设得过于宽泛时，零样本策略要么失效要么趋于过度保守；本条目为论文实体索引，源码可用性需以项目页公布为准。

## 结论

**理解 DR 保守性之前，先读此文建立「随机化参数空间」直觉。**

1. 文内角色：域随机化 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：在仿真中对动力学参数采样，优化期望回报下的策略。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)

- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：对照相关方法与适用场景。
- [机器人策略学习流程](../methods/robot-policy-learning.md)：对照相关方法与适用场景。

## 参考来源

- [freedof_sim2real_10_peng-dynamics-randomization-sim2real.md](../../sources/papers/freedof_sim2real_10_peng-dynamics-randomization-sim2real.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)
- [arXiv PDF](https://arxiv.org/pdf/1710.06537)：已通读方法部分（实验与附录以略读为准）：§II 相关工作、§III 背景（含 HER）、§IV 方法（A-F，含 Algorithm 1）

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/1710.06537)
- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
