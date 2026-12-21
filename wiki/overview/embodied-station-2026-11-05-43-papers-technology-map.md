---
type: overview
tags: [overview, survey, embodied-ai, vla, world-model, benchmark, technology-map, wechat]
status: complete
updated: 2026-12-21
original:
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
related:
  - ../entities/paper-grasp.md
  - ../entities/paper-mesa.md
  - ../entities/paper-airoa-0.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
sources:
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
  - ../../sources/papers/grasp_arxiv_2611_05754.md
  - ../../sources/sites/reflexarc.md
  - ../../sources/papers/flomo_arxiv_2611_05062.md
summary: "具身智能小站 2026-11-05 盘点：GRASP 梯度引导采样的接触丰富物理重定向（深读）、MESA 分项泛化评测、AIRoA-0 手持夹爪示范，以及灵巧操作、策略评测、世界模型与控制、移动导航与人机交互等 43 篇；43/43 独立节点（新建 28 / 复用 15）。"
---

# 接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标

> **本页定位**：为 [具身智能小站 · 人能稳稳提起的罐子，换一双机器手怎么提？](https://mp.weixin.qq.com/s/VS8xbDtQbQTJM3f_WuB9Og)（2026-11-05）提供按研究方向组织的阅读坐标；43 篇全部有独立详情节点。

## 一句话定义

**这是一份对具身智能小站 2026-11-05 期 43 篇论文的主题导航与阅读优先级索引，不是 43 篇论文的系统综述或实验复现报告。**

**本期主线是把人手示范变成机器手真能执行的动作，并把泛化与评测拆开看：GRASP 在物理仿真里用梯度引导采样重定向手物接触，MESA 分项测摆位 / 物体 / 类别 / 子任务组合泛化，AIRoA-0 用手持夹爪采集长程双臂示范；其余覆盖世界模型与控制、移动导航与人机交互。深读 GRASP，跟进 MESA 与 AIRoA-0。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| WAM | World Action Model | 世界–动作联合模型 |
| VLM | Vision-Language Model | 视觉语言模型 |

## 为什么重要

- 公众号一次列出 43 篇（1 深读 + 2 跟进 + 40 扫读）、方向跨度大，需要横切面索引；每篇只保留一个判断，细节在各节点。
- 初始索引中的数字来自公众号转述；GRASP 与后续复核的 ARP、FloMo（v2）已有一手原文归档，具体核对范围见独立节点。开源结论按各节点注明的最近核查日期阅读。

## 流程总览

```mermaid
flowchart TB
  G0["灵巧操作与示范学习（13）"] --> GOAL
  G1["策略泛化与评测（13）"] --> GOAL
  G2["世界模型与控制（10）"] --> GOAL
  G3["移动导航与人机交互（7）"] --> GOAL
  GOAL[可部署具身系统]
```

## 工程实践

1. **按任务筛选：** 从下方四个主题分组找到目标问题，跳转独立论文节点阅读方法、实验证据和局限，避免把 43 条短摘要当成完整论证。
2. **核对实验数字：** 公众号给出的指标仅作为初筛线索；定量比较必须回到对应论文、实验设置和表格。GRASP、ARP、FloMo（[v2 原文核对](../../sources/papers/flomo_arxiv_2611_05062.md)，已核实 OOD 主比较每条件 10 次与去人视频消融每条件 5 次的样本量差异及 20D/14D 动作表示口径）已有独立全文通读归档；其余节点的阅读/复现程度分别以各自页面为准。ARP 的动态扰动收益与 RoboLab 综合能力须分开：原文 ARP-3B 在 RoboLab 报告 20.0%，π0.5-DROID 为 37.9%，且训练数据与视觉特征不同；真机任务进度也不等于完成率，详见[原文核对](../../sources/papers/asynchronous_robot_policies_arxiv_2611_05155.md)。
3. **检查复现入口：** 开源列为入库或最近核验时的状态，点击独立实体页核对代码、权重与训练入口。例：ReflexArc 可在官方页看交互演示，但作者仍标注 `Code Coming soon`，不能据此将其计为可复现开源实现。

## 分组索引

### 灵巧操作与示范学习（13 篇）

| 论文 | 节点 | 开源 |
|------|------|------|
| GRASP | [paper-grasp](../entities/paper-grasp.md) | 已开源 |
| AIRoA-0 | [paper-airoa-0](../entities/paper-airoa-0.md)（复用） | 已开源 |
| PyRUA-DataFarm | [paper-pyrua-datafarm](../entities/paper-pyrua-datafarm.md) | 已开源 |
| MABEL | [paper-mabel](../entities/paper-mabel.md)（复用） | 已开源 |
| Robot-Matched Soft Fingers for UMI | [paper-robot-matched-soft-fingers-for-umi](../entities/paper-robot-matched-soft-fingers-for-umi.md)（复用） | 已开源 |
| RoboTryOn | [paper-robotryon](../entities/paper-robotryon.md) | 已开源 |
| Human-to-Robot Transfer via VLA Bridging | [paper-human-to-robot-transfer-via-vla-bridging](../entities/paper-human-to-robot-transfer-via-vla-bridging.md)（复用） | 已开源 |
| DexHOT | [paper-dexhot](../entities/paper-dexhot.md) | 部分开源 |
| ReflexArc | [paper-reflexarc](../entities/paper-reflexarc.md)（复用） | 代码待发布（官网标注 Code Coming soon，2026-11-12 核查） |
| GUILD | [paper-guild](../entities/paper-guild.md) | 项目页未列 GitHub |
| ELA | [paper-ela](../entities/paper-ela.md) | 项目页未列 GitHub |
| Shape Servoing Tutorial Part II | [paper-shape-servoing-tutorial-part-ii](../entities/paper-shape-servoing-tutorial-part-ii.md)（复用） | 已开源 |
| DreamX | [paper-dreamx](../entities/paper-dreamx.md) | 待发布 |

### 策略泛化与评测（13 篇）

| 论文 | 节点 | 开源 |
|------|------|------|
| MESA | [paper-mesa](../entities/paper-mesa.md) | 已开源 |
| iMED | [paper-imed-multi-endoscope-dataset](../entities/paper-imed-multi-endoscope-dataset.md)（复用） | 已开源 |
| RoboScope Kit | [paper-roboscope-kit](../entities/paper-roboscope-kit.md)（复用） | 已开源 |
| FlowBench | [paper-flowbench](../entities/paper-flowbench.md)（复用） | 已开源 |
| PolicyIK | [paper-policyik](../entities/paper-policyik.md) | 已开源 |
| RACE | [paper-race](../entities/paper-race.md) | 待发布 |
| VagueBench | [paper-vaguebench](../entities/paper-vaguebench.md)（复用） | 已开源 |
| Proactive Human-in-the-Loop Correction | [paper-proactive-human-in-the-loop-correction](../entities/paper-proactive-human-in-the-loop-correction.md) | 项目页未列 GitHub |
| GSBR | [paper-gsbr](../entities/paper-gsbr.md) | 已开源 |
| Action-Token Supervision | [paper-action-token-supervision](../entities/paper-action-token-supervision.md) | 项目页未列 GitHub |
| Asynchronous Robot Policies | [paper-asynchronous-robot-policies](../entities/paper-asynchronous-robot-policies.md)（已有 v1 原文复核） | Code / Models 待发布（官方页 2026-11-16 核查） |
| CRONOS | [paper-cronos](../entities/paper-cronos.md) | 项目页未列 GitHub |
| CANDO | [paper-cando-residual-rl](../entities/paper-cando-residual-rl.md)（复用） | 已开源 |

### 世界模型与控制（10 篇）

| 论文 | 节点 | 开源 |
|------|------|------|
| Action-Conditioned Latent Foresight | [paper-action-conditioned-latent-foresight](../entities/paper-action-conditioned-latent-foresight.md) | 待发布 |
| FloMo | [paper-flomo](../entities/paper-flomo.md)（已有 v2 原文复核） | 已开源（代码 + HF 权重） |
| Hybrid Particle-Voxel Dynamics | [paper-hybrid-particle-voxel-dynamics](../entities/paper-hybrid-particle-voxel-dynamics.md)（复用） | 已开源 |
| HiLo-WAM | [paper-hilo-wam](../entities/paper-hilo-wam.md) | 已开源 |
| Future Representation Distillation | [paper-future-representation-distillation](../entities/paper-future-representation-distillation.md) | 待发布 |
| Closed-Loop Ocean Sampling | [paper-closed-loop-ocean-sampling](../entities/paper-closed-loop-ocean-sampling.md) | 已开源 |
| Barrier-State Safe Navigation | [paper-barrier-state-safe-navigation](../entities/paper-barrier-state-safe-navigation.md) | 已开源 |
| RAIPAL | [paper-raipal](../entities/paper-raipal.md) | 已开源 |
| PrimeSim | [paper-primesim](../entities/paper-primesim.md) | 部分开源 |
| Geometric Abstraction for Agentic Policies | [paper-geometric-abstraction-for-agentic-policies](../entities/paper-geometric-abstraction-for-agentic-policies.md) | 已开源 |

### 移动导航与人机交互（7 篇）

| 论文 | 节点 | 开源 |
|------|------|------|
| WayTrace | [paper-waytrace](../entities/paper-waytrace.md) | 待发布。2026-12-20 已核对项目页，未发现可运行代码或权重入口。 |
| Practical Causal Framework for Mobile Robots | [paper-practical-causal-framework-for-mobile-robots](../entities/paper-practical-causal-framework-for-mobile-robots.md)（复用） | 已开源 |
| FEIJOA | [paper-feijoa](../entities/paper-feijoa.md)（复用） | 已开源 |
| Expressive Swarm Perceptual Gaps | [paper-expressive-swarm-perceptual-gaps](../entities/paper-expressive-swarm-perceptual-gaps.md) | 部分开源 |
| OdorSpaces | [paper-odorspaces](../entities/paper-odorspaces.md) | 项目页未列 GitHub |
| For You, Not for Everyone | [paper-for-you-not-for-everyone](../entities/paper-for-you-not-for-everyone.md) | 已开源 |
| Just Between Us | [paper-just-between-us](../entities/paper-just-between-us.md)（复用） | 已开源 |

## 局限与风险

- **原文范围：** 已通读的 `original` 是 2026-11-05 微信汇总文章，覆盖它列出的 43 篇条目；**不是**逐篇通读 43 篇论文。只有对应独立节点及其原始论文归档才能证明单篇论文是否已通读。
- **二手指标：** 汇总中的模型性能、数据规模与成功率等多源数据不能直接横比；如需评测，应先确认任务、样本数、计量口径及仿真/真机协议。
- **开源信息的时效性：** 代码和权重可能在汇总发布后变化。本页只对明确复核的 ReflexArc 更新至 2026-11-12，其余开源列不代表今日逐项重新验证；以各实体页的最新核查记录为准。

## 关联页面

- [VLA](../methods/vla.md)
- [World Action Models](../concepts/world-action-models.md)

## 参考来源

- [ARP v1 原文核对归档](../../sources/papers/asynchronous_robot_policies_arxiv_2611_05155.md) — 动态扰动、RoboLab、真机任务进度与代码/权重开放边界
- [wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)
- [ReflexArc 官方项目页核查归档](../../sources/sites/reflexarc.md) — 2026-11-12 代码仍待发布
- [grasp_arxiv_2611_05754.md](../../sources/papers/grasp_arxiv_2611_05754.md) — GRASP 原文通读：OakInk2 Sharpa 双手 1,352 条示范，1,024 粒子成功率 92.8%、2,000 粒子 94.2%（成功率来自仿真；arXiv:2611.05754）
- [flomo_arxiv_2611_05062.md](../../sources/papers/flomo_arxiv_2611_05062.md) — FloMo（arXiv:2611.05062v2）全文核对：SpatialTrackerV2 3D 场景流 + Wan 2.2 5B DiT+LoRA、真机/RoboTwin 2.0 结果与样本/表示口径（2026-11-19）

## 推荐继续阅读

- [GRASP](../entities/paper-grasp.md)
- [MESA](../entities/paper-mesa.md)
