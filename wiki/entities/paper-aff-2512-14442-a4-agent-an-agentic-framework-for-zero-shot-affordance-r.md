---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2027-01-02
project_id: aff-a4-agent-an-agentic-framework-for-zero-shot-affordance-r
arxiv: "2512.14442"
venue: "ECCV 2026"
code: https://github.com/EnVision-Research/A4-Agent
original:
  - ../../sources/papers/aff-2512-14442-a4-agent_arxiv_2512_14442.md
  - ../../sources/repos/envision-research-a4-agent.md
summary: "A4-Agent（ECCV 2026）：无训练零样本 affordance 推理代理，按 Dreamer（图像交互想象）→ Thinker（MLLM 语义对比）→ Spotter（Rex-Omni + SAM2 接地）解耦执行，ReasonAff 达 70.52 gIoU。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/affordance_awesome_a4-agent-an-agentic-framework-for-zero-shot-affordance-r.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
  - ../../sources/papers/aff-2512-14442-a4-agent_arxiv_2512_14442.md
  - ../../sources/repos/envision-research-a4-agent.md
authors:
  - "Zixin Zhang"
  - "Kanghao Chen"
  - "Hanqing Wang"
  - "Hongfei Zhang"
  - "Harold Haodong Chen"
  - "Chenfei Liao"
  - "Litao Guo"
  - "Ying-Cong Chen"
institutions: [hkust-gz, hkust, sjtu]
---

# A4-Agent

**A4-Agent: An Agentic Framework for Zero-Shot Affordance Reasoning**（ECCV 2026）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2512.14442v1 作者元数据](https://arxiv.org/abs/2512.14442v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2512.14442v1) 中明确匹配的已注册机构：HKUST(GZ)、HKUST、SJTU。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

A4-Agent: An Agentic Framework for Zero-Shot Affordance Reasoning——在清单中归入 **Reasoning（Reasoning Subcategory: Agentic Affordance Reasoning）**（清单未附方法摘要；方法流程见「流程总览」）。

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
    IN["输入：图像 I + 任务描述 T（如 open the refrigerator）"] --> DR["Dreamer：图像生成模块<br/>生成交互发生时的想象图（如手握把手、门被打开）"]
    DR --> TH["Thinker：视觉-语言大模型<br/>对比原图与想象图，输出可操作部件的文本描述 D"]
    IN --> TH
    TH --> RX["Spotter 第1步：Rex-Omni 开放词汇检测<br/>输出 bounding box B 与 关键点 P"]
    RX --> SAM["Spotter 第2步：SAM 以 B、P 为提示<br/>细化为像素级 mask M"]
    SAM --> OUT["输出 Aff = {(B, P, M)}"]
```

图依据：论文 §4（A4-Agent）/ Fig.3；§4.3 Dreamer、§4.4 Thinker、§4.5 Spotter。无训练（training-free）的智能体框架。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | ECCV 2026 |
| 方法名（清单标注） | A4-Agent |
| 分组 1 | Reasoning · Reasoning Subcategory: Agentic Affordance Reasoning |
| 论文 | <https://arxiv.org/abs/2512.14442> |

## 核心机制（归纳）

A4-Agent 将零样本 affordance 推理拆分为无须微调的三阶段代理协作：**Dreamer** 借助图像编辑扩散模型生成人/手与物体交互后的想象图；**Thinker**（MLLM）对比原图与想象图推理目标可操作部件描述；**Spotter** 通过开放词汇检测器 Rex-Omni 提取边界框与关键点并提示 SAM2 输出像素级掩码。

## 评测与指标

- **ReasonAff 零样本基准（Table 1）**：取得 **70.52 gIoU / 64.62 cIoU / 75.24 P50 / 55.22 P50-95**，无须任何训练即超越微调的 AffordanceLLM（48.49 gIoU）与 Affordance-R1（67.41 gIoU）。
- **RAGNet-3DOI 与 HANDAL（Table 2）**：在 3DOI 取得 **63.9 gIoU**，较 Vision-Reasoner 提升逾 24 点，并在 HANDAL-easy/hard 取得最优零样本表现。
- **UMD 数据集（Table 3）**：零样本超越同批微调基线 **15.53 gIoU**，验证「高层想象–语义推理与底层视觉基础模型解耦」的迁移优势。

## 原文核对

通读 `arXiv:2512.14442v1` 正文 §1–§5 与 Table 1–3。[原文归档](../../sources/papers/aff-2512-14442-a4-agent_arxiv_2512_14442.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor CLI as inference/agent.py
  participant D as Dreamer (QwenImageEditPlusPipeline)
  participant T as Thinker MLLM (generate_response)
  participant R as Spotter (RexOmniWrapper)
  participant S as SAM2ImagePredictor
  CLI->>D: 若启用 --use_dreamer，根据原图与指令生成交互想象图
  CLI->>T: 传入原图与想象图推理目标部件名称 (post_process)
  CLI->>R: spotter_detection() 分别执行 detection(box) 与 pointing(point)
  R-->>CLI: 返回 bboxes 与 points
  CLI->>S: spotter_segmentation() 以 box+point 提示预测多候选掩码
  S-->>CLI: 聚合最优 mask 并保存 mask.png
```

> 核对依据（2026-12-10）：[`EnVision-Research/A4-Agent@cb83d39f`](https://github.com/EnVision-Research/A4-Agent/tree/cb83d39f8dbe30896b2e42eb27debf724bf8a7f1) · [`inference/agent.py`](https://github.com/EnVision-Research/A4-Agent/blob/cb83d39f8dbe30896b2e42eb27debf724bf8a7f1/inference/agent.py)、[`demo/demo.py`](https://github.com/EnVision-Research/A4-Agent/blob/cb83d39f8dbe30896b2e42eb27debf724bf8a7f1/demo/demo.py)。

## 工程实践

- 运行前需在 `.env` 配置 MLLM API、图像编辑模型（Dreamer）与 Rex-Omni/SAM2 权重；若追求低延迟可关闭 `--use_dreamer` 退化为两段式推理。
- 输出目录按 `output/<dataset>/<model>/<sample>` 组织并支持 `--resume` 断点续跑。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 与微调单一端到端 VLM 的 AffordanceLLM / Affordance-R1 不同，A4-Agent 完全无须训练，通过模块化工具组合吸收通用基础模型升级红利；与后续 [A-Harness](./paper-aff-2605-00663-affordance-agent-harness-verification-gated-skill-orches.md) 相比，A4-Agent 采用固定三步流水线，尚无自适应验证门控重试机制。

## 结论

**A4-Agent 证明「交互视觉想象（Dreamer）+ 语义归因（Thinker）+ 基础检测分割（Spotter）」的无训练解耦管线，可在多项 affordance 基准上零样本击败有监督微调模型。**

- **推理与接地解耦避免训练退化**：把语义理解留给 MLLM、把像素边界留给 Rex-Omni + SAM2，直接省去高成本像素级微调。
- **反事实交互想象提升隐式指令定位**：在 ReasonAff 等需要功能联想的场景，Dreamer 生成的交互状态大幅降低了 Thinker 的指代歧义。
- **固定流水线延迟与失败传播需在后续架构中补齐**：多模型串行调用成本较高，且缺少中间验证门控（后续 A-Harness 即针对此痛点改进）。

## 局限与风险

1. 串行调用扩散编辑、MLLM、Rex-Omni 与 SAM2 导致单图推理时间与显存/API 成本显著高于单模型前向。
2. 固定三阶段无自适应回退机制：若 Dreamer 产生不合理交互幻觉或 Rex-Omni 漏检，误差会直接传入 SAM2。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/affordance_awesome_a4-agent-an-agentic-framework-for-zero-shot-affordance-r.md`](../../sources/papers/affordance_awesome_a4-agent-an-agentic-framework-for-zero-shot-affordance-r.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2512.14442>
- [arXiv PDF](https://arxiv.org/pdf/2512.14442)：已通读方法部分（实验与附录以略读为准）：§4.1 问题定义、§4.2 框架概览、§4.3 Dreamer、§4.5 Spotter；§4.4 Thinker 仅据框架概览与 Fig.3 图注

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2512.14442)

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2512.14442](https://arxiv.org/abs/2512.14442)。
- **项目或官方发布入口：** [官方代码或发布入口](https://github.com/EnVision-Research/A4-Agent)。
- **清单记录：** `survey_ax_2512_14442`；本次仅补充身份与链接，未重新通读或核验已有结论。
