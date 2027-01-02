---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, sjtu]
status: complete
updated: 2027-01-02
arxiv: "2502.20390"
venue: "2025 · CVPR"
code: https://github.com/Sirui-Xu/InterMimic
summary: "从纯身体动作走向人-物交互与接触结果。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-02-goal-conditioned-learning.md
  - ./paper-lucid.md
  - ./paper-dreammimic.md
sources:
  - ../../sources/papers/bfm_awesome_intermimic_arxiv_2502_20390.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
  - ../../sources/papers/lucid_arxiv_2608_07746.md
original: ../../sources/papers/bfm_awesome_intermimic_arxiv_2502_20390.md
authors:
  - "Sirui Xu"
  - "Hung Yu Ling"
  - "Yu-Xiong Wang"
  - "Liang-Yan Gui"
---

# InterMimic

**InterMimic** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 15/41** 篇，归类为 **02 Goal-conditioned 学习**（2025 · CVPR）。

> 署名核对（2027-01-02）：[arXiv:2502.20390v2 作者元数据](https://arxiv.org/abs/2502.20390v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

从纯身体动作走向人-物交互与接触结果。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| HOI | Human–Object Interaction | 人–物交互与接触结果建模 |

## 为什么重要

- 从纯身体动作走向人-物交互与接触结果。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **02 Goal-conditioned 学习**（#15/41）。

## 流程总览

```mermaid
flowchart TD
    MOCAP["不完美的 HOI MoCap 数据<br/>OMOMO / BEHAVE / HODome / IMHD / HIMO"] --> SUB["按 subject 划分的小规模技能子集"]
    SUB --> TEA["阶段一：teacher policies π(T)<br/>每个 subject 一个，MLP，PPO 训练"]
    subgraph TRAIN["teacher 训练设计（§3.2）"]
        RW["奖励：embodiment-aware<br/>+ embodiment-agnostic（物体 / 接触跟踪）"]
        PSI["Physical State Initialization (PSI)<br/>初始化缓冲区 FIFO"]
        IET["Interaction Early Termination (IET)"]
        HID["Hand Interaction Discovery<br/>参考接触标记 + 手部 RoM 约束"]
    end
    TRAIN --> TEA
    TEA --> RET["统一到 canonical 人体模型<br/>(imitation as retargeting)"]
    TEA --> ROLL["teacher rollout：状态 s(T) 与动作 a(T)"]
    ROLL -->|"Reference Distillation<br/>精修后的 HOI 参考 → 学生 goal state 与奖励"| STU
    ROLL -->|"Policy Distillation<br/>动作 a(T)"| STU
    subgraph DIS["阶段二：Distillation with RL fine-tuning（Algorithm 1）"]
        STU["student policy π(S)<br/>Transformer，关键帧 K={1,2,4,16}"]
        SCH["DAgger 权重按 β 调度<br/>逐步过渡到 PPO"]
        SCH --> STU
    end
    STU --> OUT["单一策略覆盖大规模 HOI 技能"]
    OUT --> KIN["接入 kinematic generators<br/>text-to-HOI / 交互预测"]
    OUT --> G1["Unitree G1 + Inspire 手的 retargeting 演示<br/>(Fig.1 / 补充 §F)"]
```

图依据：论文 §3 Methodology（Overview、§3.1 Policy Representation、§3.2 Imitation as Perfecting、§3.3 Imitation with Distillation、§3.4 Architecture、Algorithm 1）与 §4 Implementation Details / Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 15/41 |
| 分组 | 02 Goal-conditioned 学习 |
| 出处 | 2025 · CVPR |
| 论文 | <https://arxiv.org/abs/2502.20390> |
- **代码/项目：** <https://github.com/Sirui-Xu/InterMimic>

## 核心机制（归纳）

### 1）策展导读要点

以 **goal / reference / command** 为条件训练全身跟踪或交互策略，扩展人形可执行动作库。

### 2）策展导读要点

数据侧常融合 MoCap、视频、遥操作与 HOI；控制侧强调 **抗扰、恢复与跨参考泛化**。

### 3）策展导读要点

在 BFM taxonomy 中回答「身体能覆盖多少目标条件技能」。

## 结论

**InterMimic 把 goal-conditioned 的条件对象从身体自身推到人–物交互与接触结果：衡量标准不再是姿态像不像，而是交互成不成立。**

- 机制仍属 **02 Goal-conditioned** 路线——以 goal / reference / command 为条件训练全身跟踪或交互策略；差异在数据侧融合 HOI、控制侧强调抗扰、恢复与跨参考泛化。
- 边界很实在：条件化跟踪不等于 unlimited skills，仍受**数据分布、接触建模与实机 Sim2Real** 三重约束。
- 在 BFM taxonomy 中它回答的是「身体能覆盖多少目标条件技能」；同类接触技能可与 [SkillMimic](./paper-notebook-skillmimic-learning-basketball-interaction-skill.md) 的篮球 HOI 模仿对照阅读。
- 本页为清单索引策展编译，量化 benchmark 与消融以原文 PDF 及 `Sirui-Xu/InterMimic` 为准。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. Goal-conditioned 跟踪不等于 unlimited skills：仍受数据分布、接触建模与实机 Sim2Real 约束。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant R as InterAct/OMOMO_retarget
    participant T as isaacgym/ 教师与学生 PPO 策略
    participant I as isaaclab/ 跨引擎推理入口
    R->>T: 将 OMOMO 人-物交互参考动作重定向至仿真人形与物体模板
    T->>T: 训练含完美状态的教师策略并蒸馏至部分观测学生策略
    T->>I: 导出策略权重并在 Isaac Lab 环境下完成迁移推理验证
```
上述时序依据 `Sirui-Xu/InterMimic` 官方仓库 `InterAct/OMOMO_retarget`、`isaacgym/` 与 `isaaclab/` 目录结构及说明。

## 与其他工作的对比

| 对比维度 | InterMimic（本文，#15/41） | 纯全身动作模仿（如 [PHC](./phc.md) / [MaskedMimic](./paper-bfm-17-maskedmimic.md)） | [TokenHSI #38](./paper-bfm-38-tokenhsi.md) / [UniHSI #41](./paper-bfm-41-unihsi.md) | [PhysHSI](./paper-amp-survey-15-physhsi.md) |
|---|---|---|---|---|
| **核心对象** | **人–物交互（HOI）与接触结果**，检验物体交互是否物理成立 | 聚焦无外部物体交互的身体运动跟踪/补全 | 用统一任务 token 或接触链组织人–场景交互 | 面向物理人形真机的搬箱/坐/躺/站起闭环 |
| **参考数据与接口** | `InterAct/OMOMO_retarget` 接入带物体接触的人–物交互数据，支持 Isaac Gym / Isaac Lab | AMASS 等纯身体 MoCap 序列 | 结构化任务 token 或 chain-of-contacts 提示 | 物体位姿进 AMP 判别器 + 混合 RSI |
| **评价侧重** | 物体位姿/接触结果与全身协调是否同时成立 | 身体关键点与姿态跟踪精度 | 多任务组合与长程交互链条完成度 | 物理真机端到端交互成功率与自然度 |

## 关联页面

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 篮球 HOI 技能模仿对照：[SkillMimic](./paper-notebook-skillmimic-learning-basketball-interaction-skill.md)
- 视觉学生蒸馏对照：[DreamMimic](./paper-dreammimic.md) — 以本页特权教师配方为蒸馏源；RSSM+PCG，代码未发布
- 原始 source：[bfm_awesome_intermimic_arxiv_2502_20390.md](../../sources/papers/bfm_awesome_intermimic_arxiv_2502_20390.md)
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — 参考人–物交互要求同时核对身体轨迹与接触结果。
- [Loco-Manipulation (移动操作)](../tasks/loco-manipulation.md) — 物体交互把问题从纯身体动作扩展到全身运动与操作的耦合。

## 参考来源

- [lucid_arxiv_2608_07746](../../sources/papers/lucid_arxiv_2608_07746.md)
- [bfm_awesome_intermimic_arxiv_2502_20390.md](../../sources/papers/bfm_awesome_intermimic_arxiv_2502_20390.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://arxiv.org/abs/2502.20390>
- [arXiv PDF](https://arxiv.org/pdf/2502.20390)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Methodology（3.1–3.4、Algorithm 1）、§4 的数据集 / 基线 / 实现细节

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
