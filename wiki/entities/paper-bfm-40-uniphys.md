---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, cmu, eth]
status: complete
updated: 2027-01-02
arxiv: "2504.12540"
venue: "2024 · arXiv"
summary: "planner 与 controller 在扩散框架内协同；BFM 成熟后的分层边界问题。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-05-hierarchical-control.md
  - ./paper-nap-control.md
sources:
  - ../../sources/papers/bfm_awesome_uniphys_arxiv_2504_12540.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_uniphys_arxiv_2504_12540.md
authors:
  - "Yan Wu"
  - "Korrawe Karunratanakul"
  - "Zhengyi Luo"
  - "Siyu Tang"
---

# UniPhys

**UniPhys** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 40/41** 篇，归类为 **05 Hierarchical control**（2024 · arXiv）。

> 署名核对（2027-01-02）：[arXiv:2504.12540v1 作者元数据](https://arxiv.org/abs/2504.12540v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

planner 与 controller 在扩散框架内协同；BFM 成熟后的分层边界问题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- planner 与 controller 在扩散框架内协同；BFM 成熟后的分层边界问题。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **05 Hierarchical control**（#40/41）。

## 流程总览

```mermaid
flowchart TD
    subgraph DS["数据构建 §4.1"]
        A["AMASS 动作"] --> B["PULSE 跟踪策略跟踪<br/>保留成功序列的 (s_t, a_t, z_t)"]
        T["BABEL 帧级文本标注"] --> C["文本-状态-动作数据集<br/>4,875 条序列，约 15.7 小时"]
        B --> C
    end
    subgraph TR["训练 §4.2"]
        D["行为序列 x_t = (规范化状态 s_t, 32 维潜动作 z_t)"]
        D --> E["每帧独立随机噪声级别 (Diffusion Forcing)"]
        E --> F["因果 Transformer 解码器 + CLIP 文本嵌入<br/>预测干净行为序列"]
    end
    C --> D
    subgraph INF["推理: 引导去噪 + 滚动时域 §4.3"]
        G["历史 h 帧 + 待预测 H 帧噪声"] --> H["去噪矩阵逐行去噪<br/>稳定化技巧: 已去噪帧噪声指示 k 大于 0"]
        H --> I["文本 CFG 引导 + 任务损失梯度引导 (蒙特卡洛引导 MCG)"]
        I --> J["PULSE 解码器把 (s, z) 解码为动作 a"]
        J --> K["执行前 Ta 步 → 物理仿真 → 更新历史"]
        K --> G
    end
    F --> G
    TASK["任务: 文本控制 / 目标到达 / 速度控制 / 动态避障<br/>(不同 h, H, Ta 与去噪调度)"] -.->|"提供引导损失"| I
```

图依据：论文 §3–§4 / Fig.3、Alg.1、Table 1。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 40/41 |
| 分组 | 05 Hierarchical control |
| 出处 | 2024 · arXiv |
| 论文 | <https://arxiv.org/abs/2504.12540> |
- **代码/项目：** <https://wuyan01.github.io/uniphys-project/>

## 核心机制（归纳）

### 1）策展导读要点

语言、VLA、扩散或规划器作为上层，**调用** 已封装的底层全身能力（tracking / WBC / latent skill）。

### 2）策展导读要点

接口设计（命令空间、时序、安全层）决定上层智能能否稳定使用身体。

## 结论

**UniPhys 追问的是 BFM 成熟之后分层边界该划在哪里：让 planner 与 controller 在同一个扩散框架内协同，而不是硬切成两段。**

- 分组共性是上层（语言、VLA、扩散或规划器）**调用** 已封装的底层全身能力（tracking / WBC / latent skill）；本条目的取舍是把两层收进同一生成式框架。
- 真正决定上层智能能否稳定用好身体的是 **接口设计**：命令空间、时序与安全层。
- 边界与误区：瓶颈通常在 **底层跟踪鲁棒性**，不是上层 token 设计本身。
- 本页为 **#40/41 清单索引策展编译**（2024 · arXiv），附项目页链接；量化 benchmark、消融与实机指标以原文 PDF / 项目页为准。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 语言/VLA 调用身体时，瓶颈往往在 **底层跟踪鲁棒性**，而非上层 token 设计 alone。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作的对比

| 对比维度 | UniPhys（本文，arXiv:2504.12540） | [CloSD #39](./paper-bfm-39-closd.md) | [H-GAP #18](./paper-bfm-18-hgap.md) / [LeVerb #36](./paper-bfm-36-leverb.md) | [UniHSI #41](./paper-bfm-41-unihsi.md) |
|---|---|---|---|---|
| **分层边界设计** | 让 **planner 与 controller 在同一扩散框架内协同**，淡化两段硬切分 | 扩散模型作上层运动生成，物理仿真控制器作底层闭环校正 | 显式两层：上层规划器/语言模型下发子目标或潜指令，底层 BFM 执行 | 以上层 contact chain 提示驱动底层全身交互控制 |
| **控制生成机制** | 统一生成式扩散采样同时受任务与物理动力学约束 | 扩散轨迹与 RL 物理跟踪器交替闭环 | 上层与底层各自独立训练或冻结协同 | 按接触链序列推进物理交互阶段 |
| **共有瓶颈** | 在复杂接触下仍受底层物理跟踪与动力学一致性约束 | 同左 | 瓶颈常落在底层策略抗扰鲁棒性与接口频率匹配 | 受制于底层接触执行鲁棒性 |

## 关联页面

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 后续工作（同团队）：[NaP-Control](./paper-nap-control.md) — 在冻结 UniPhys 式扩散先验上用 RL 导航初始噪声，替代测试时梯度引导
- 同作者真机后续：[ADAPT（文本驱动人形）](./paper-adapt-text-driven-humanoid.md) — 把端到端扩散先验接到 G1 在线换 prompt（arXiv:2609.00677，未开源）
- 原始 source：[bfm_awesome_uniphys_arxiv_2504_12540.md](../../sources/papers/bfm_awesome_uniphys_arxiv_2504_12540.md)
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：UniPhys 用 PULSE 潜在跟踪器将扩散规划器生成的行为序列解码并跟踪执行，是分层人形全身动作跟踪架构的代表工作。
- [Diffusion-based Motion Generation (基于扩散模型的运动生成)](../methods/diffusion-motion-generation.md)：UniPhys 采用 Diffusion Forcing 联合生成状态与潜动作序列并以引导去噪执行闭环规划，属于基于扩散模型的运动生成路线。

## 参考来源

- [bfm_awesome_uniphys_arxiv_2504_12540.md](../../sources/papers/bfm_awesome_uniphys_arxiv_2504_12540.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://arxiv.org/abs/2504.12540>
- [arXiv PDF](https://arxiv.org/pdf/2504.12540)：已通读方法部分（实验与附录以略读为准）：§3 预备知识、§4 方法（含 Fig.3、Alg.1、Table 1）；§5 实验与附录略读

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
