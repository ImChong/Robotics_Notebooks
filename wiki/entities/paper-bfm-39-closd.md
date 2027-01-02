---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, meta]
status: complete
updated: 2027-01-02
arxiv: "2410.03441"
venue: "2024 · ICLR"
code: https://github.com/GuyTevet/CLoSD
summary: "扩散生成与仿真闭环校正；生成动作须经物理检验。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-05-hierarchical-control.md
sources:
  - ../../sources/papers/bfm_awesome_closd_arxiv_2410_03441.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_closd_arxiv_2410_03441.md
authors:
  - "Guy Tevet"
  - "Sigal Raab"
  - "Setareh Cohan"
  - "Daniele Reda"
  - "Zhengyi Luo"
  - "Xue Bin Peng"
  - "Amit H. Bermano"
  - "Michiel van de Panne"
---

# CloSD

**CloSD** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 39/41** 篇，归类为 **05 Hierarchical control**（2024 · ICLR）。

> 署名核对（2027-01-02）：[arXiv:2410.03441v1 作者元数据](https://arxiv.org/abs/2410.03441v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

扩散生成与仿真闭环校正；生成动作须经物理检验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 扩散生成与仿真闭环校正；生成动作须经物理检验。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **05 Hierarchical control**（#39/41）。

## 流程总览

```mermaid
flowchart LR
    IN["输入：文本提示 + 某个关节的目标位置（可在线更改）"] --> DIP
    PRE["前缀：最近 N_p 帧已实现运动 x_prefix"] --> DIP
    DIP["Diffusion Planner（DiP）：Transformer decoder，交叉注意力注入 DistilBERT 文本、扩散步与目标条件"] --> PLAN["运动计划 x_pred（N_g 帧，运动学）"]
    PLAN -->|"R2G 转换为 x_ref"| TRK["跟踪策略 π_PHC（单一 PHC 策略）"]
    TRK --> ACT["动作 a[n]：各自由度 PD 目标"]
    ACT --> SIM["物理仿真：人形 + 物体"]
    SIM --> XS["实际运动 x_sim"]
    XS -->|"末 N_p 帧经 G2R 转换"| PRE
    SIM --> DONE["任务完成信号"]
    DONE --> SM["状态机：切换下一个任务的文本与目标"]
    SM --> IN
```

图依据：论文 §4（4.1 DiP、4.2 通用跟踪策略、4.3 闭环、4.4 状态机）、Fig. 2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 39/41 |
| 分组 | 05 Hierarchical control |
| 出处 | 2024 · ICLR |
| 论文 | <https://arxiv.org/abs/2410.03441> |
- **代码/项目：** <https://github.com/GuyTevet/CLoSD>

## 核心机制（归纳）

### 1）策展导读要点

语言、VLA、扩散或规划器作为上层，**调用** 已封装的底层全身能力（tracking / WBC / latent skill）。

### 2）策展导读要点

接口设计（命令空间、时序、安全层）决定上层智能能否稳定使用身体。

## 结论

**CloSD 属于分层控制那一层：扩散负责生成动作、仿真负责闭环校正，生成与执行被绑成一个回路——生成动作必须过物理这一关才算数。**

- 机制定位是「上层调用身体」：语言、VLA、扩散或规划器作上层，**调用**已封装的底层全身能力（tracking / WBC / latent skill）。
- 真正决定成败的是接口而非上层模型：**命令空间、时序与安全层**的设计决定上层智能能否稳定使用身体。
- 瓶颈常在下面而不在上面——限制多来自**底层跟踪鲁棒性**，而非上层 token 设计本身。
- 本页为清单索引策展编译，量化 benchmark、消融与实机指标以 arXiv:2410.03441 原文及 `GuyTevet/CLoSD` 为准。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 语言/VLA 调用身体时，瓶颈往往在 **底层跟踪鲁棒性**，而非上层 token 设计 alone。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as closd/run.py
    participant D as 扩散动作规划器 (DiP)
    participant P as closd/learning/im_amp.py (IMAmpAgent)
    participant E as 物理仿真器 / amp_agent.py
    U->>D: 输入文本/目标约束闭环采样未来参考动作片段
    U->>P: 启动 IMAmpAgent.get_action 对齐当前状态与扩散参考
    P->>E: 输出全身跟踪动作推进物理仿真并回收下一帧状态
    E-->>D: 以新物理状态作为历史上下文触发下一轮重规划
```
上述时序依据 `GuyTevet/CLoSD` 仓库 `closd/run.py`、`closd/learning/im_amp.py` 与 `amp_agent.py`。

## 与其他工作的对比

| 对比维度 | CloSD（本文，arXiv:2410.03441） | [UniPhys #40](./paper-bfm-40-uniphys.md) | [TokenHSI #38](./paper-bfm-38-tokenhsi.md) | 开环运动学扩散生成 |
|---|---|---|---|---|
| **生成与物理耦合** | **扩散规划器 + 物理仿真闭环跟踪**（生成动作须经仿真物理校验并闭环校正） | 将 planner 与 controller 收进同一个扩散框架协同 | 单一 Transformer 策略 + AMP 判别器直接输出 PD 目标 | 仅在运动学空间生成参考，易穿模或动力学不可行 |
| **分层接口** | 上层扩散持续按当前物理状态重规划目标，底层 tracker 执行物理控制 | 模糊上层规划与底层控制的硬切分边界 | 任务 token 条件化，长程靠 FSM 调度 | 无物理状态反馈回路 |
| **瓶颈来源** | 闭环完成度仍强依赖底层物理跟踪器的抗扰鲁棒性 | 对扩散引导采样稳定性要求高 | 依赖多任务 token 覆盖与适配器质量 | 无法在仿真/真机中直接保证物理可行性 |

## 关联页面

- [Diffusion-based Motion Generation (基于扩散模型的运动生成)](../methods/diffusion-motion-generation.md) — 扩散模块产生上层动作参考，生成质量需要和物理执行效果分别评估。
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — 底层跟踪策略将参考转成闭环动作，仿真反馈用于检查参考是否可执行。

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 原始 source：[bfm_awesome_closd_arxiv_2410_03441.md](../../sources/papers/bfm_awesome_closd_arxiv_2410_03441.md)

## 参考来源

- [bfm_awesome_closd_arxiv_2410_03441.md](../../sources/papers/bfm_awesome_closd_arxiv_2410_03441.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://arxiv.org/abs/2410.03441>
- [arXiv PDF](https://arxiv.org/pdf/2410.03441)：已通读方法部分（实验与附录以略读为准）：§4 CLoSD（4.1 至 4.4）与 §5.1 实现细节

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
