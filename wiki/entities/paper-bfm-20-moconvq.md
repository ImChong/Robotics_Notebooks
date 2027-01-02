---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, pku]
status: complete
updated: 2027-01-02
arxiv: "2310.10198"
venue: "2023 · TOG"
summary: "离散动作 token 便于规划器/语言模块组织连续轨迹。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-02-goal-conditioned-learning.md
sources:
  - ../../sources/papers/bfm_awesome_moconvq_tog_2023.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_moconvq_tog_2023.md
authors:
  - "Heyuan Yao"
  - "Zhenhua Song"
  - "Yuyang Zhou"
  - "Tenglong Ao"
  - "Baoquan Chen"
  - "Libin Liu"
---

# MoConVQ

**MoConVQ** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 20/41** 篇，归类为 **02 Goal-conditioned 学习**（2023 · TOG）。

> 署名核对（2027-01-02）：[arXiv:2310.10198v3 作者元数据](https://arxiv.org/abs/2310.10198v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

离散动作 token 便于规划器/语言模块组织连续轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 离散动作 token 便于规划器/语言模块组织连续轨迹。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **02 Goal-conditioned 学习**（#20/41）。

## 流程总览

```mermaid
flowchart TD
    M["动作片段 M（位姿序列）"] --> E["编码器 E：1D 卷积下采样 → 潜向量 V"]
    E --> RVQ["残差 VQ：VQ-VAE 码本 + 多层 RVQ 码本<br/>得到量化码 Z 与索引 I"]
    RVQ --> DEC
    subgraph DEC["解码器 D"]
        DC["1D 反卷积上采样 → 中间码 u(t)"] --> PI["控制策略 π(s(t), u(t)) → 动作 a(t)<br/>(MoE，输出 PD 目标关节角)"]
        PI --> SIM["物理仿真 Sim → 下一状态 s(t+1)"]
        SIM -->|"自回归"| PI
    end
    DEC --> REC["重建运动"]
    subgraph TRAIN["训练（仿真视为黑盒，不可微）"]
        WM["世界模型 W 近似 Sim<br/>(Lw：仿真序列 vs 世界模型序列)"]
        LOSS["更新 E、码本、π：重建 + commitment + VQ + 动作正则 Lreg<br/>(经 W 反传)"]
        WM <-->|"交替更新"| LOSS
    end
    subgraph APP["下游任务"]
        T1["通用跟踪控制：E → 量化 → D"]
        T2["交互控制：高层策略（如转向）输出潜码 → D"]
        T3["MoConGPT：Transformer 预测索引 p(Ik | I&lt;k) → D"]
        T4["LLM 上下文学习：文本-索引示例 → 生成索引序列 → D"]
    end
    REC -.-> TRAIN
    DEC --> APP
```

图依据：论文 §3.1–3.4（Fig.2）、§4.1–4.4（Fig.4）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 20/41 |
| 分组 | 02 Goal-conditioned 学习 |
| 出处 | 2023 · TOG |
| 论文 | <https://arxiv.org/pdf/2310.10198> |

## 核心机制（归纳）

### 1）策展导读要点

以 **goal / reference / command** 为条件训练全身跟踪或交互策略，扩展人形可执行动作库。

### 2）策展导读要点

数据侧常融合 MoCap、视频、遥操作与 HOI；控制侧强调 **抗扰、恢复与跨参考泛化**。

### 3）策展导读要点

在 BFM taxonomy 中回答「身体能覆盖多少目标条件技能」。

## 结论

**MoConVQ 的取舍是把连续全身运动量化成离散动作 token：上层规划器或语言模块因此能像组织符号一样组织连续物理轨迹。**

- 起作用的是 **接口形态的改变**——上层不必直接输出连续控制量，而是在离散动作词表上做检索与拼接。
- 分组共性仍在：以 **goal / reference / command** 为条件的全身跟踪，数据侧融合 MoCap、视频、遥操作与 HOI，控制侧看抗扰、恢复与跨参考泛化。
- 边界：token 化不等于 unlimited skills，可覆盖范围仍受 **数据分布、接触建模与实机 Sim2Real** 约束。
- 本页为 **#20/41 清单索引策展编译**（2023 · TOG），量化 benchmark 与消融以原文 PDF 为准。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. Goal-conditioned 跟踪不等于 unlimited skills：仍受数据分布、接触建模与实机 Sim2Real 约束。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

| 对比维度 | MoConVQ（本文，TOG 2023） | [CALM #19](./paper-bfm-19-calm.md)（连续潜技能） | [H-GAP #18](./paper-bfm-18-hgap.md)（分层规划） | [TokenHSI #38](./paper-bfm-38-tokenhsi.md) |
|---|---|---|---|---|
| **动作接口形式** | **VQ 离散动作 token**，上层规划器或语言模块可按符号词表组合轨迹 | 连续低维 latent skill 向量 | 先验模型 + 上层 generalist planner 规划 | 本体感知 token + 任务条件 token 自注意力 |
| **压缩与物理耦合** | 离线/联合将连续全身参考量化为离散码本并由物理控制器还原执行 | 连续潜空间编码与条件模仿 | 通过规划窗口与底层先验衔接 | 统一 Transformer 策略输出关节目标，FSM 切换长程任务 |
| **适用优势与边界** | 便于与离散规划器/语言序列对齐；受码本容量与物理 Sim2Real 约束 | 平滑连续插值，便于 HRL 连续输出 | 适合长程规划协同 | 面向多物体/地形人–场景交互技能组合 |

## 关联页面

- [Hierarchical Reinforcement Learning（分层强化学习，HRL）](../methods/hierarchical-reinforcement-learning.md) — 离散动作 token 可作为上层组织技能与下层连续执行之间的接口，需明确时间尺度。
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — token 表示仍需对应可执行参考运动，表示压缩与物理动作学习承担不同职责。

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 原始 source：[bfm_awesome_moconvq_tog_2023.md](../../sources/papers/bfm_awesome_moconvq_tog_2023.md)

## 参考来源

- [bfm_awesome_moconvq_tog_2023.md](../../sources/papers/bfm_awesome_moconvq_tog_2023.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://arxiv.org/pdf/2310.10198>
- [arXiv PDF](https://arxiv.org/pdf/2310.10198)：已通读方法部分（实验与附录以略读为准）：§3 离散运动表示（3.1–3.4）、§4 应用与任务（4.1–4.4）

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
