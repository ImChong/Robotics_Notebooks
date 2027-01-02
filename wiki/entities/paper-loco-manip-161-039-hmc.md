---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, loco-manip-contact-survey, heterogeneous-control, impedance-control, force-position-control, teleoperation, imitation-learning, humanoid, ucsd]
status: complete
updated: 2027-01-02
project_id: hmc-heterogeneous-meta-control
arxiv: "2511.14756"
venue: "ICRA 2026 / RSS 2025 WCBM Spotlight"
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-02-upper-body-interface.md
  - ../overview/loco-manip-contact-category-04-post-contact-stability.md
  - ../concepts/hybrid-force-position-control.md
original: ../../sources/papers/hmc_arxiv_2511_14756.md
sources:
  - ../../sources/papers/hmc_arxiv_2511_14756.md
  - ../../sources/papers/loco_manip_161_survey_039_hmc.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md
summary: "HMC（Learning Heterogeneous Meta-Control for Contact-Rich Loco-Manipulation）把 position、impedance、hybrid force-position 三类控制 profile 在 torque space 连续混合；HMC-Policy 用 MoE routing 从大量位置数据和少量力感知示范中学习，G1 真机三项量化任务中，作者报告 93%、93%、87% 成功率，每个策略设置 15 次。"
authors:
  - "Lai Wei"
  - "Xuanbin Peng"
  - "Ri-Zhao Qiu"
  - "Tianshu Huang"
  - "Xuxin Cheng"
  - "Xiaolong Wang"
---

# HMC: Learning Heterogeneous Meta-Control for Contact-Rich Loco-Manipulation（接触丰富移动操作的异构元控制）

**HMC**（*Learning Heterogeneous Meta-Control for Contact-Rich Loco-Manipulation*）关注一个工程上很真实的问题：同一个人形任务里，free-space 需要精准位置控制，擦拭/插入需要柔顺，抽屉/门又需要力位混合。HMC 用 torque-space blending 和 mixture-of-experts policy 学习何时切换/混合这些控制模式。

> 署名核对（2027-01-02）：[arXiv:2511.14756v1 作者元数据](https://arxiv.org/abs/2511.14756v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

HMC 是一种异构元控制框架，用连续控制模式混合和专家路由，让人形机器人在接触丰富任务中自适应选择位置、阻抗和力位混合控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HMC | Heterogeneous Meta-Control | 异构元控制，本文核心方法 |
| MoE | Mixture of Experts | HMC-Policy 的专家路由结构 |
| ACT | Action Chunking Transformer | 对比 imitation policy 基线 |
| IK | Inverse Kinematics | 位置控制/遥操作中常见几何层 |
| WBC | Whole-Body Control | 多模式 torque blending 的身体控制背景 |
| C.S. | Cartesian Space | 策略专家的笛卡尔空间输出之一 |

## 为什么重要

- **控制模式单一会失败**：高刚度插入会抖动/过力；低刚度又不能对齐/发力。HMC 把模式选择作为策略输出的一部分。
- **遥操作和 policy 共用接口**：HMC-Controller 同时服务人类示范采集与自主策略部署，减少示范/执行接口不一致。
- **数据利用更现实**：大量 position-only demonstrations + 少量 fine-grained force-aware demonstrations，比全量高质量力控示范更可获得。
- **真机量化任务**：擦拭、双臂无夹具举瓶、插入把手并拉开磁吸抽屉。其余演示不纳入 Table II。

## 流程总览

```mermaid
flowchart TB
  demo1["large-scale position-only demos"] --> pre["pretrain shared transformer + position expert"]
  demo2["small force-aware multi-expert demos"] --> finetune["fine-tune all experts + router"]
  pre --> finetune
  finetune --> router["soft routing network"]
  router --> pos["position expert"]
  router --> imp["impedance expert"]
  router --> hybrid["hybrid force-position expert"]
  pos --> blend["torque-space blending"]
  imp --> blend
  hybrid --> blend
  blend --> robot["contact-rich humanoid tasks"]
```

## 核心原理（详细）

### 1. HMC-Controller

HMC-Controller 将 position、impedance、hybrid force-position controller 的 action 连续混合到 torque space。它不是硬切状态机，而是允许 stiffness/force profile 平滑变化；这对插入、擦拭、开门等任务尤其重要。

### 2. HMC-Policy

策略采用异构专家结构：先用大量位置示范训练 shared transformer trunk 和 position expert，获得强泛化的 free-space prior；再用较少力感知多专家数据微调所有参数，soft router 学习在不同接触阶段混合专家输出。

### 3. 为什么比 ACT(meta) 更合适

ACT (vanilla) 只用位置数据，ACT (meta) 则同时预测轨迹与控制模式，但使用硬路由。两者不是同一个对照。HMC 把控制 profile 本身显式纳入动作空间，降低模仿策略承担的物理补偿难度。

## 评测与结果

- **Table II，G1 真机：** 擦拭 / 双臂举瓶 / 开抽屉分别为 93% / 93% / 87%；ACT (meta) 为 47% / 67% / 47%。每个策略设置测试 15 次，百分比经四舍五入。
- **主对照：** Table I 在未见配置上报告举瓶 80%（硬路由 53%）；抽屉插入、拉动均为 67%（硬路由 53% 和 47%）。插入和拉动列不能相加，也不充当端到端成功率。
- **主结论：** 模式混合改善了这些特定配置的接触操作；不等于无条件稳定或通用力控制。
- **配方取向：** 强调「大量 position-only 示范预训练 + 少量 force-aware 多专家数据微调 + soft router」的组合价值。Fig. 5 展示一条抽屉轨迹中路由和右手刚度的变化，没有给通用稳定性保证。

## 源码运行时序图

**不适用**：官方项目页 <https://loco-hmc.github.io> 未列出训练/部署 GitHub；可访问的 `loco-hmc` GitHub 账户仅有项目页仓库。暂无官方可运行实现。

## 工程实践（含开源状态）

| 项 | 结论 |
|----|------|
| 项目页 | <https://loco-hmc.github.io> |
| 代码 | 未开放可运行训练/部署代码，仅见项目页仓库 |
| 控制接口 | position / impedance / hybrid force-position torque-space blending |
| 策略 | shared transformer trunk + multi-expert heads + soft router |
| 报告效果 | G1 真机成功率和分阶段消融见 Tables I–II |

## 结论

**HMC 的关键判断是：contact-rich 任务的难点不在动作序列本身，而在控制模式——所以它把 position / impedance / hybrid 力位这三种 profile 显式放进动作空间，用 torque-space 连续混合替代硬切状态机。**

- 真正起作用的是控制器与策略两侧同时改：controller 侧允许 stiffness/force profile 平滑变化，policy 侧用 soft router 在不同接触阶段混合专家输出，把物理补偿从「网络隐式承担」变成「显式建模」。
- 数据配方比结构更具现实意义：大量 position-only 示范预训练 shared trunk 与 position expert 拿到 free-space prior，再用少量 force-aware 多专家数据微调全部参数与 router。
- 同一套 HMC-Controller 同时服务人类示范采集与自主策略部署，减少示范接口与执行接口不一致——这是它比 ACT(meta) 类硬路由模仿更适配接触任务的另一层原因。
- 适用边界是低层力矩/阻抗可控的平台；高层任务分解不在本文范围，它回答「接触时怎么用力」，不回答「该做哪一步」。
- 复现风险明确：论文给出量化结果，项目未开放可运行代码，仍不能复核实现；与 [WT-UMI](./paper-loco-manip-07-wt-umi.md) 从触觉力监督与 admittance 执行侧切入是互补关系，不是替代。

## 与其他工作对比

对照本页 [核心原理](#核心原理详细) 中明确点名的基线与 [关联页面](#关联页面) 的相关工作，均为定性维度：

| 维度 | HMC | ACT(meta) 硬路由模仿 | [WT-UMI](./paper-loco-manip-07-wt-umi.md) |
|------|-----|---------------------------|-------------------------------------------|
| 控制模式 | position / impedance / hybrid 力位在 torque space **连续混合** | 离散 control profile | tactile admittance 柔顺执行 |
| 模式选择 | soft router **显式纳入动作空间** | 单头预测，硬切控制模式 | 力监督参考 + admittance 修正 |
| 数据配方 | 大量位置示范 + 少量力感知示范 | 单类示范 | 人类 / 遥操作触觉力数据 |
| 力信息角色 | 混合控制目标之一 | 无显式力项 | planner 预测力 + 执行参考 |
| 主要侧重 | **控制模式路由** | 动作 chunk 模仿 | 示范接口 + 力监督规划 |

核心差异在于 HMC 把 **控制 profile 本身** 显式纳入动作空间，降低模仿策略承担的物理补偿难度；这与 [WT-UMI](./paper-loco-manip-07-wt-umi.md) 从触觉力监督侧、admittance 执行侧切入接触丰富任务形成互补，而非替代。

## 局限与风险

- **需要力感知示范**：少量即可，但采集与标注 stiffness/profile 仍是工程成本。
- **控制器实现依赖硬件力矩接口**：不同人形的低层力矩/阻抗可控性会影响迁移。
- **未开放代码**：难以复现实验和 profile blending 细节。
- **高层任务规划不在本文核心**：HMC 解决接触控制模式，不自动解决任务分解。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [遥操作](../tasks/teleoperation.md)

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照机器人操作任务。
- [Loco-Manip 接触分类 04：接触后如何稳住](../overview/loco-manip-contact-category-04-post-contact-stability.md)
- [161 篇 · 02 上半身接口](../overview/loco-manip-161-category-02-upper-body-interface.md)
- [力位混合控制](../concepts/hybrid-force-position-control.md)
- [阻抗控制](../concepts/impedance-control.md)
- [WT-UMI](./paper-loco-manip-07-wt-umi.md)
- [FALCON](./paper-loco-manip-161-109-falcon.md)

## 参考来源

- [arXiv 原文归档](../../sources/papers/hmc_arxiv_2511_14756.md)

- [loco_manip_161_survey_039_hmc.md](../../sources/papers/loco_manip_161_survey_039_hmc.md)
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- [loco-manip-contact-category-04-post-contact-stability](../overview/loco-manip-contact-category-04-post-contact-stability.md)
- [wechat_embodied_ai_lab_loco_manip_contact_survey.md](../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md)
- 官方项目页：<https://loco-hmc.github.io>

## 推荐继续阅读

- [机器人论文阅读笔记：HMC](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/HMC__Learning_Heterogeneous_Meta-Control_for_Contact-Rich_Loco-Manipulation/HMC__Learning_Heterogeneous_Meta-Control_for_Contact-Rich_Loco-Manipulation.html)
- [HMC 项目页](https://loco-hmc.github.io)
- [Hybrid Force-Position Control](../concepts/hybrid-force-position-control.md)
- [Tactile Impedance Control](../methods/tactile-impedance-control.md)
