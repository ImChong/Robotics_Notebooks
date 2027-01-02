---
type: entity
tags:
  - paper
  - navigation
  - objectnav
  - open-vocabulary
  - benchmark
status: complete
updated: 2027-01-02
arxiv: "2409.14296"
related:
  - ../tasks/zero-shot-object-navigation.md
  - ../tasks/vision-language-navigation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./light-origins.md
  - ../overview/lightorigins-3blogs-technology-map.md
  - ./paper-lightnav-0.md
  - ./light-react.md
  - ./paper-light-loco-parkour.md
original:
  - ../../sources/papers/hm3d_ovon_2024.md
sources:
  - ../../sources/papers/hm3d_ovon_2024.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "HM3D-OVON：HM3D 上开放词汇目标导航设定；LightNav-0 十项单目评测之一。"
authors:
  - "Naoki Yokoyama"
  - "Ram Ramrakhya"
  - "Abhishek Das"
  - "Dhruv Batra"
  - "Sehoon Ha"
institutions: [meta]
---

# HM3D-OVON

**HM3D-OVON**（A Dataset and Benchmark for Open-Vocabulary Object Goal Navigation）在 [Light Origins · LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航](https://www.lightorigins.com/blog/lightnav-0) 中被引用。

> 署名核对（2027-01-02）：[arXiv:2409.14296v1 作者元数据](https://arxiv.org/abs/2409.14296v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2409.14296v1) 中明确匹配的已注册机构：Meta。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**HM3D 上开放词汇目标导航设定；LightNav-0 十项单目评测之一。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| VLN | Vision-and-Language Navigation | 视觉-语言导航 |
| ER | Embodied Reasoning | 具身推理；LightNav 第一阶段中期训练 |
| RL | Reinforcement Learning | 强化学习 |
| R2S2R | Real-to-Sim-to-Real | 真场景→仿真合成→真机部署 |

## 为什么重要

- LightNav 跨任务泛化评测矩阵中的 ObjectNav 轴。
- 博客 ingest 独立节点（非重复 stub）；见 [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)。

## 流程总览

```mermaid
flowchart TB
    subgraph BM["基准构建（§III）"]
        A["HM3DSem 稠密物体标注<br/>181 个场景 · 379 个目标类别"] --> B["划分训练 145 / 评测 36 场景<br/>场景与目标实例互不重叠"]
        B --> C["评测拆分：VAL SEEN<br/>VAL SEEN SYNONYMS<br/>VAL UNSEEN"]
        S["SentenceBERT 余弦相似度<br/>区分同义类别与全新类别"] --> C
        B --> E["Episode 生成<br/>随机目标类别 + 随机起点<br/>最短路径 1–30m"]
    end
    subgraph BL["基线 OVON 策略（§IV，Fig.2）"]
        I["RGB 观测 It"] --> E1["冻结 SigLIP RGB 编码器"]
        G["目标类别 G（文本）"] --> E2["冻结 SigLIP text 编码器"]
        P["上一步动作 a(t-1)"] --> E3["Embedding 层"]
        E1 --> O["拼接为观测嵌入 ot"]
        E2 --> O
        E3 --> O
        O --> T["4 层 decoder-only Transformer<br/>输入过去 100 步观测"]
        T --> H["Action head：采样动作 at"]
        T -.->|RL 时| V["Critic head：价值估计"]
    end
    E --> TR["训练方式：BC / DAgger（frontier exploration 或最短路径专家）<br/>RL（PPO）/ BCRL / DAgRL"]
    TR --> T
```

图依据：论文 §III（基准构建）、§IV / Fig.2（基线策略）；训练方式取自 §IV。HM3D-OVON 本身是数据集 / 基准，上图为基准构建流程与论文设置的基线策略，并非其自提的单一方法。

## 核心信息

| 项 | 内容 |
|----|------|
| **类型** | paper |
| **出处** | 2024 |
| **开源** | **待核实** |
| **arXiv** | [2409.14296](https://arxiv.org/abs/2409.14296) |


## 源码运行时序图

**不适用**（截至入库日无官方可运行实现，或仅有博客/论文叙述）。

## 实验与评测

- **评测设定：** HM3D 场景上的 **开放词汇目标导航（OVON）**——目标类别在评测期可以是训练未见的自然语言名词，因此不能用闭集 ObjectNav 的类别表兜底。
- **主指标：** 导航类基准通用的 **SR（成功率）** 与 **SPL（按路径长度加权的成功率）**；SR 高而 SPL 低意味着「能找到但绕远」。
- **在 LightNav 中的位置：** 作为 [LightNav-0](./paper-lightnav-0.md) **十项单目评测之一** 被引用，用于验证零样本导航的开放词汇覆盖面。
- **数值口径：** 本页为博客 ingest 级摘要，**未复核逐项分数**；各方法的 SR/SPL **以 [原文](https://arxiv.org/abs/2409.14296) 为准**，勿用博客脚注回填。

## 与其他工作对比

| 维度 | HM3D-OVON（本页） | 闭集 ObjectNav 基准 | [INSIGHT-Bench](./insight-bench.md) |
|------|-------------------|---------------------|--------------------------------------|
| 目标指定方式 | **开放词汇** 自然语言 | 固定类别表 | LightNav 自建导航评测集 |
| 场景来源 | HM3D 真实扫描 | 多为同类扫描/合成场景 | Real2Sim2Real 合成 + 真扫 |
| 考什么 | 语义泛化 + 探索效率 | 探索效率为主 | LightNav 管线端到端导航能力 |
| 易骗人的地方 | 长尾类别上均值 SR 掩盖崩溃 | 类别表内过拟合 | 与训练场景分布重叠 |

- **与闭集基准不可直接比 SR：** 开放词汇设定的失败模式（同义词、细粒度类别、不存在的目标）在闭集表里根本不出现，两套 SR 不是同一个量。
- **在选型闭环里的位置：** 属 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) 的 **③ 策略任务成功率层**；仿真 SR 外推真机仍需该闭环 ④ 层的校准。

## 结论

**HM3D-OVON 在 Light Origins 三篇 Tech Blog 引用链中承担「LightNav 跨任务泛化评测矩阵中的 ObjectNav 轴。…」角色——部署前以 arXiv/项目页与开源状态为准。**

1. 开源：**待核实**；勿凭博客脚注臆断可复现性。
2. 与 [Light REACT](./light-react.md) / [LightNav-0](./paper-lightnav-0.md) / [Light-Loco-Parkour](./paper-light-loco-parkour.md) 按能力轴交叉阅读。
3. 定量指标以原文 PDF 为准；本页为博客 ingest 级摘要。

## 关联页面

- [亮源新创（Light Origins）](./light-origins.md)
- [lightorigins-3blogs-technology-map](../overview/lightorigins-3blogs-technology-map.md)
- [LightNav-0](./paper-lightnav-0.md)
- [Light REACT](./light-react.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页归其 ③ 策略任务成功率层：开放词汇 ObjectNav 的 SR/SPL，均值成功率会掩盖长尾类别失败

- [策略优化](../methods/policy-optimization.md)：了解策略训练目标。
- [PPO](../methods/ppo.md)：用于理解策略更新的背景。

## 工程实践

拆分 VAL SEEN、VAL SEEN SYNONYMS、VAL UNSEEN 且保持房间划分和停止规则；在同一划分内同时记录 SR 与 SPL，不把类别、语言和环境换成同一项变量。

## 局限与风险

表 III 的 DAgRL+OD 在全新类别集为 37.1% SR / 19.9% SPL，已见类别 SR 最高反而是 DAgRL 的 41.3%。这些是 Habitat 上的模拟导航结果，不是多机器人或真机数据。

## 参考来源

- [hm3d_ovon_2024.md](../../sources/papers/hm3d_ovon_2024.md)
- [lightorigins_lightnav_0_2026-09-01.md](../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md)
- [Tech Blog](https://www.lightorigins.com/blog/lightnav-0)
- [arXiv PDF](https://arxiv.org/pdf/2409.14296)：已通读方法部分（实验与附录以略读为准）：§III、§IV、Fig.2；结果 §V 仅略读

## 推荐继续阅读

- [Light Origins 官网](https://www.lightorigins.com/)
- [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)

- 核对（2026-11-02）：原 arXiv 编号 2409.01535 对应的是另一篇论文，已按 arXiv 官方记录（API 标题、作者、提交日期）更正为 2409.14296。
