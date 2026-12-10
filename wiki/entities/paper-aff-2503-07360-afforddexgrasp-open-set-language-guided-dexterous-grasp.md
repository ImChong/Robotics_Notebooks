---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-afforddexgrasp-open-set-language-guided-dexterous-grasp
arxiv: "2503.07360"
venue: "ICCV 2025"
project: https://isee-laboratory.github.io/AffordDexGrasp/
original:
  - ../../sources/papers/aff-2503-07360-afforddexgrasp_arxiv_2503_07360.md
summary: "AffordDexGrasp（ICCV 2025）：通过 MLLM 意图解析 + Affordance Flow Matching (AFM) + Grasp Flow Matching (GFM) 与非参数接触优化实现开集语言引导灵巧抓取；项目页标注 Code/Dataset Coming soon。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_afforddexgrasp-open-set-language-guided-dexterous-grasp.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
  - ../../sources/papers/aff-2503-07360-afforddexgrasp_arxiv_2503_07360.md
  - ../../sources/sites/aff-2503-07360-afforddexgrasp-project.md
---

# AffordDexGrasp

**AffordDexGrasp: Open-set Language-guided Dexterous Grasp with Generalizable-Instructive Affordance**（ICCV 2025）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

AffordDexGrasp: Open-set Language-guided Dexterous Grasp with Generalizable-Instructive Affordance——在清单中归入 **Action（Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action）**（清单未附方法摘要；论文方法流程见下方「流程总览」）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Affordance | Action possibility (Gibson) | 环境/物体对 agent 提供的可交互机会 |
| HOI | Human-Object Interaction | 人–物交互，常作 affordance 监督来源 |
| VLM | Vision-Language Model | 视觉–语言模型，用于 affordance 推理与接地 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 综述把 affordance 学习拆成感知、推理、引导动作三段（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），本条目是其中一段的代表文献之一。
- 可顺着 [技术地图](../overview/affordance-awesome-technology-map.md) 的同分组条目横向阅读同方向工作。

## 流程总览

```mermaid
flowchart TD
  IN["输入：场景点云 O + RGB 图像 I + 语言指令 C"] --> M["阶段 1：意图预理解<br/>MLLM (GPT-4o)，CoT + 视觉提示"]
  M --> CUE["关键线索：物体类别、意图、接触部位、抓取方向（离散为 6 个方向）"]
  CUE --> SENT["整理为一句话，如 use the mug from the left by contacting the handle"]
  SENT --> AFM["阶段 2：Affordance Flow Matching (AFM)<br/>PointNet++ 点云 + CLIP 语言 + MLP 方向/时间<br/>→ Perceiver IO → 速度场，由噪声迭代得到 affordance"]
  IN -->|"点云"| AFM
  AFM --> GFM["阶段 3：Grasp Flow Matching (GFM)<br/>以 MLLM 输出与 affordance 为条件生成灵巧手位姿 (r, t, q)"]
  SENT --> GFM
  GFM --> OPT["Affordance 引导的抓取优化（非参数测试时适配）<br/>affordance 接触/指尖损失 + 穿透/自穿透/关节限位损失"]
  OPT --> OUT["输出：与意图对齐的灵巧抓取位姿"]
  TRN["训练：AFM 与 GFM 先后独立训练"] -.-> AFM
  TRN -.-> GFM
```

图依据：论文 §3.1–3.2.4 / Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | ICCV 2025 |
| 方法名（清单标注） | AffordDexGrasp |
| 分组 1 | Action · Architecture: Hierarchical model；Affordance Usage: explicit；Action Subcategory: Hierarchical affordance-to-action |
| 论文 | <https://arxiv.org/abs/2503.07360> |

## 核心机制（归纳）

AffordDexGrasp 将开集语言引导灵巧抓取拆分为三阶段：先由 MLLM（GPT-4o）结合视觉提示解析物体类别、接触部位与 6 个离散接近方向；再通过 Affordance Flow Matching（PointNet++ + CLIP + Perceiver IO）预测可泛化的部位级 affordance；最后以 Grasp Flow Matching（GFM）生成灵巧手位姿 $(r, t, q)$ 并进行测试时无参数接触/穿透优化。

## 评测与指标

- **开集与闭集生成评测（Table 1 & Table 3）**：在语言指令与生成抓取匹配度（R-Precision）及分布相似度（FID）上显著优于将通用抓取网络直接拼接语言特征的基线。
- **Affordance 必要性消融（Table 2）**：移除中间可泛化指令 affordance 后模型无法迁移到未见物体类别；相比仅预测物体部件名或普通接触图，显式 AFM 阶段对跨类别泛化最为关键。

## 原文核对

通读 `arXiv:2503.07360v2` 正文 §1–§5、Table 1–3 与 Fig. 3–4。[原文归档](../../sources/papers/aff-2503-07360-afforddexgrasp_arxiv_2503_07360.md)

## 源码运行时序图

**待核对**。作者项目页当前以 `Code (Coming soon)` 与 `Dataset (Coming soon)` 标注代码与数据集，未定位到可公开访问的仓库或运行入口。

> 核对依据（2026-12-10）：<https://isee-laboratory.github.io/AffordDexGrasp/>、<https://arxiv.org/abs/2503.07360v2>。

## 工程实践

- 两阶段独立训练（AFM → GFM）使视觉点云部位识别与灵巧手关节生成解耦，便于分别替换为更强的点云/多模态先验。
- 测试时无参数优化需权衡指尖接触损失与手–物穿透、自穿透及关节限位惩罚系数，以防物理不可行姿态。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 相比直接由点云+语言端到端回归灵巧手动作的方法，中间显式部位 affordance 作为语义-几何桥梁降低了开集泛化难度。

## 结论

**AffordDexGrasp 验证了「MLLM 意图解析 + 流匹配部位 affordance + 流匹配灵巧手姿态 + 测试时物理约束优化」在开集语言引导灵巧抓取中的分层优势。**

- **中间可泛化 affordance 是开集泛化的决定因素**：Table 2 消融证实直接跨过 affordance 会导致未见类别大幅退化。
- **将抓取方向离散为 6 方向提示降低多模态歧义**：让 MLLM 先选定大方向与接触部位，再交由 Flow Matching 生成精细连续手形。
- **当前复现受限于代码待发布**：截至核对日项目页尚未放出仓库与数据集，只能按论文 §3 结构自行搭设。

## 局限与风险

1. 截至核对日（2026-12-10）官方代码与数据集均标注 Coming soon，尚无公开实现可验证训练超参。
2. 第一阶段依赖外部 MLLM（GPT-4o）做 CoT 与视觉提示预理解，端到端推理延迟与云端依赖需在真机闭环中额外评估。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [`sources/papers/affordance_awesome_afforddexgrasp-open-set-language-guided-dexterous-grasp.md`](../../sources/papers/affordance_awesome_afforddexgrasp-open-set-language-guided-dexterous-grasp.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2503.07360>
- [arXiv PDF](https://arxiv.org/pdf/2503.07360)：已通读方法部分（实验与附录以略读为准）：§3 Affordance Dexterous Grasp Framework（3.1 affordance 表示、3.2.1–3.2.4）

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2503.07360)
