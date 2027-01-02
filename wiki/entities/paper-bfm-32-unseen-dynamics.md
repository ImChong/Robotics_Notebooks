---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, meta]
status: complete
updated: 2027-01-02
arxiv: "2505.13150"
venue: "2025 · arXiv"
summary: "负载/地面/硬件参数变化下的零样本动力学适配。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-04-adaptation.md
  - ../concepts/sim2real.md
  - ../entities/paper-any2any-cross-embodiment-wbt.md
sources:
  - ../../sources/papers/bfm_awesome_unseen_dynamics_arxiv_2505_13150.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_unseen_dynamics_arxiv_2505_13150.md
authors:
  - "Maksim Bobrin"
  - "Ilya Zisman"
  - "Alexander Nikulin"
  - "Vladislav Kurenkov"
  - "Dmitry Dylov"
---

# Zero-Shot Adaptation of Behavioral Foundation Models to Unseen Dynamics

**Zero-Shot Adaptation of Behavioral Foundation Models to Unseen Dynamics** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 32/41** 篇，归类为 **04 Adaptation**（2025 · arXiv）。

> **同主题深读：** [paper-any2any-cross-embodiment-wbt](../entities/paper-any2any-cross-embodiment-wbt.md) — 同题材（跨动力学/跨具身适配）的另一篇论文深读页，两者并非同一工作；本页保留本文的 survey 坐标与交叉引用。

> 署名核对（2027-01-02）：[arXiv:2505.13150v2 作者元数据](https://arxiv.org/abs/2505.13150v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

负载/地面/硬件参数变化下的零样本动力学适配。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 负载/地面/硬件参数变化下的零样本动力学适配。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **04 Adaptation**（#32/41）。

## 流程总览

```mermaid
flowchart TD
    A["离线无奖励数据集 D_train（多种训练 context 的轨迹）"] --> B["随机 episode 的转移集合 (s, a, s')"]
    B --> C["置换不变 Transformer 编码器 f_dyn"]
    C --> D["动力学编码向量 h（隐 context 的 belief）"]
    C --> E["自监督预训练：h 服从 Gaussian 先验 + 投影头结合 (s, a) 预测 s'"]
    D --> F["Belief-FB (BFB)：拼接 [h; z_FB] 仅条件化 Forward 网络 F"]
    D --> G["Rotation-FB (RFB)：z_FB ~ vMF(μ=h, κ)，经 Householder 反射旋转到 h 方向"]
    G --> F
    H["Backward 网络 B（跨 context 共享，不条件化）"] --> I["后继测度近似 F(s,a,[h;z])ᵀ B(s')"]
    F --> I
    I --> J["FB 训练，DDPG 近似贪心策略 π_z"]
    K["测试：新 context 的短条无奖励轨迹"] --> C
    L["任务奖励 r_test"] --> M["z_test ≈ E[r_test · B]"]
    D --> N["零样本策略：π(s) = argmax_a F(s,a,[h; z_test])ᵀ z_test"]
    M --> N
    J --> N
```

图依据：论文 §2 BFM/FB 背景、§3.2 Belief State Modeling、§3.3 Structuring Directions in the Latent Space、Fig.4

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 32/41 |
| 分组 | 04 Adaptation |
| 出处 | 2025 · arXiv |
| 论文 | <https://arxiv.org/abs/2505.13150> |

## 核心机制（归纳）

### 1）策展导读要点

在预训练 BFM 上通过 **task token、动力学适配或少量示范** 快速迁移到新任务/新机体。

### 2）策展导读要点

核心问题是 **保留基座能力的同时** 以低成本吸收新约束，而非从零重训。

## 结论

**这篇处理的是基座落地之后的现实问题：负载、地面与硬件参数一变，能不能不重训就继续用——即零样本动力学适配。**

- 归位在 **04 Adaptation**（#32/41）：靠 task token、动力学适配或少量示范迁移，核心诉求是 **保留基座能力的同时低成本吸收新约束**，而非从零重训。
- 前提条件很硬：这类工作默认 **已有强预训练基座**，弱基座上加 adapter 收益有限——所以它检验的其实是基座质量。
- 与 [Any2Any](../entities/paper-any2any-cross-embodiment-wbt.md) 同题材但 **并非同一工作**：后者是本库对跨具身适配的深读页，本页只保留 survey 坐标，量化结论回原文。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. Fast adaptation 论文通常假设 **已有强预训练基座**；弱基座上 adapter 收益有限。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

| 对比维度 | Unseen Dynamics（本文，#32/41） | [Any2Any](./paper-any2any-cross-embodiment-wbt.md) | [Task Tokens #31](./paper-bfm-31-task-tokens.md) | [Joint Actuator Parameter Identification](../methods/joint-actuator-parameter-identification.md) |
|---|---|---|---|---|
| **适配对象** | **未见物理动力学**（负载、地面、硬件参数变化）下的零样本 BFM 适配 | 跨具身/跨机器人形态的全身跟踪高效后训练 | 固定基座上新增任务条件 token 适配 | 显式辨识关节电机/摩擦/反射惯量参数回写仿真 |
| **部署要求** | 无需在线重训或显式辨识出物理参数表 | 面向新本体形态迁移与对齐 | 面向同动力学下的新任务扩展 | 输出可解释物理参数供仿真器/控制器复用 |
| **定位边界** | BFM 专题 **04 Adaptation** 坐标；依赖已有强预训练基座 | 站内跨具身全身迁移独立深读实体 | 关注任务条件迁移而非动力学漂移 | 属系统辨识方法而非行为基础模型 |

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 零样本适应需在负载、地面或硬件变化下验证策略表现，不能只看原训练环境回报。
- [Joint Actuator Parameter Identification（关节执行器参数辨识）](../methods/joint-actuator-parameter-identification.md) — 与显式关节参数辨识对照，行为适应不要求输出可解释物理参数，二者验收指标不同。

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 原始 source：[bfm_awesome_unseen_dynamics_arxiv_2505_13150.md](../../sources/papers/bfm_awesome_unseen_dynamics_arxiv_2505_13150.md)

## 参考来源

- [bfm_awesome_unseen_dynamics_arxiv_2505_13150.md](../../sources/papers/bfm_awesome_unseen_dynamics_arxiv_2505_13150.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://arxiv.org/abs/2505.13150>
- [arXiv PDF](https://arxiv.org/pdf/2505.13150)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 BFM 背景、§3 Method（3.1-3.3）、§4 开头实验设定

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
