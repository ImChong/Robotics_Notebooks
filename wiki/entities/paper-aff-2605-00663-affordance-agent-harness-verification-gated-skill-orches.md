---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2027-01-02
project_id: aff-affordance-agent-harness-verification-gated-skill-orches
arxiv: "2605.00663"
venue: "arXiv 2026"
code: https://github.com/tenplusgood/A-Harness
project: https://tenplusgood.github.io/a-harness-page/
original:
  - ../../sources/papers/aff-2605-00663-a-harness_arxiv_2605_00663.md
  - ../../sources/repos/tenplusgood-a-harness.md
summary: "A-Harness（arXiv:2605.00663）：以预算受限动态技能路由 + 三维验证门控（一致性/跨尺度稳定性/证据充分度）+ 双层检索记忆取代固定 affordance 流水线，ReasonAff 达 69.68 gIoU / 70.88 cIoU。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/affordance_awesome_affordance-agent-harness-verification-gated-skill-orches.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
  - ../../sources/papers/aff-2605-00663-a-harness_arxiv_2605_00663.md
  - ../../sources/repos/tenplusgood-a-harness.md
authors:
  - "Haojian Huang"
  - "Jiahao Shi"
  - "Yinchuan Li"
  - "Yingcong Chen"
institutions: [hkust-gz]
---

# A-Harness

**Affordance Agent Harness: Verification-Gated Skill Orchestration**（arXiv 2026）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2605.00663v2 作者元数据](https://arxiv.org/abs/2605.00663v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2605.00663v2) 中明确匹配的已注册机构：HKUST(GZ)。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Affordance Agent Harness: Verification-Gated Skill Orchestration——在清单中归入 **Reasoning（Reasoning Subcategory: Agentic Affordance Reasoning）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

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
    IN["观测 x + 可选指令 q + 预算 B（以 skill 调用次数计）"] --> RET["用 DINO-v3 + SigLIP 联合嵌入检索<br/>两层记忆 M_cs 与 M_tt 的 top-N 条目"]
    RET --> R["Router π_θ<br/>按收益/成本比选择 skill 与参数"]
    R --> SK["调用 skill：检测 / 分割 / 放大 / 网络搜索 / 交互想象"]
    SK --> ES["Evidence Store<br/>带来源（producer id）的证据记录"]
    ES --> V["Verifier：一致性 ω、跨尺度稳定性 ζ、证据充分度 μ<br/>聚合成 v_t"]
    V -->|"v_t ≥ δ 且 ω_t ≥ 下限"| FU["最终融合 Φ：<br/>检测 skill 定位关键点，SAM 2 以关键点为 prompt 出 mask"]
    V -->|未通过：诊断最大短板，给出补救动作| R
    V -->|预算耗尽| FU
    FU --> OUT["affordance 图 A"]
    OUT -->|仅当 v_t ≥ δ| WB["写回 M_tt（verifier 接受的 episode）"]
```

图依据：论文 §3.2 Overview / §3.3 Details of A-Harness（Eq.1–12）/ Algorithm 1 / Fig.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | arXiv 2026 |
| 方法名（清单标注） | A-Harness |
| 分组 1 | Reasoning · Reasoning Subcategory: Agentic Affordance Reasoning |
| 论文 | <https://arxiv.org/abs/2605.00663> |

## 核心机制（归纳）

A-Harness 将 affordance grounding 从固定流水线改造为「预算受限闭环技能编排运行时」：通过 DINO-v3 + SigLIP 检索双层记忆（常识库 $M_{cs}$ 与测试时记忆 $M_{tt}$），由路由器按收益/成本比按需调用检测、分割、放大、搜索或交互想象技能并写入带来源的 Evidence Store；提交前由 Verifier 评估一致性 $\omega$、跨尺度稳定性 $\zeta$ 与证据充分度 $\mu$，未过阈则诊断短板并触发针对性补救。

## 评测与指标

- **ReasonAff 与 UMD（Table 1）**：以 Claude-Opus-4.6 为决策核心在 ReasonAff 取得 **69.68 gIoU / 70.88 cIoU / 77.50 P50**（Claude-Sonnet-4.6 为 66.48 / 62.82 / 73.19，GPT-4o 为 60.53 / 54.91 / 66.73）；在 UMD 以 Qwen-3.5-397B 取得 **57.61 gIoU / 67.71 P50**。
- **消融实验（Table 2 & Table 3）**：关闭 Verifier 保留自适应路由会引起全面掉点，甚至逊于两技能基线；换用更强检测/分割骨干可进一步放大精度；常识记忆源的领域匹配度影响迁移效果（混合源可能引入检索噪声）。

## 原文核对

通读 `arXiv:2605.00663v2` 正文 §1–§5 与 Table 1–3。[原文归档](../../sources/papers/aff-2605-00663-a-harness_arxiv_2605_00663.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor Caller as agent.py (detect_affordance)
  participant Mem as MemoryManager (MCS / MTT)
  participant LLM as _call_llm_with_tools
  participant Skills as SkillRegistry (检测/SAM2/想象/搜索)
  participant Ver as 验证与来源可靠度检查
  Caller->>Mem: retrieve_common_sense_templates & get_relevant_memories
  Mem-->>Caller: 返回常识模板与历史示例上下文
  loop 技能预算与重试上限内
    Caller->>LLM: 发送图像、任务与已收集工具结果
    LLM-->>Caller: 返回下一步技能调用请求
    Caller->>Skills: 执行检测/分割/辅助技能并缓存至 _tool_results_storage
    Caller->>Ver: _evaluate_source_reliability & _build_detection_verification_message
    alt 验证未通过且未超 detection_max_retries
      Ver-->>LLM: 返回 _build_reflection_message 触发补救调用
    else 验证通过或达上限
      Caller-->>Caller: 输出最终 affordance 掩码并按需蒸馏写入经验池
    end
  end
```

> 核对依据（2026-12-10）：[`tenplusgood/A-Harness@37d2be14`](https://github.com/tenplusgood/A-Harness/tree/37d2be149940871c6358c6fe7e49397418779ca7) · [`agent.py`](https://github.com/tenplusgood/A-Harness/blob/37d2be149940871c6358c6fe7e49397418779ca7/agent.py)。

## 工程实践

- 通过 `detection_max_retries`（源码硬上限设为 3 次）与 `min_reliable_sources_before_detection` 控制工具调用预算与检测前证据充足度，避免无限反思死循环。
- 对比 [A4-Agent](./paper-aff-2512-14442-a4-agent-an-agentic-framework-for-zero-shot-affordance-r.md) 的固定三段式调用，A-Harness 在简单样本上节省工具调用，在难例上依赖 Verifier 拦截错误。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 相比固定流水线代理（如 A4-Agent），A-Harness 在精度–调用次数 Pareto 前沿上更优，但路由与验证阈值目前仍依赖启发式与预训练骨干能力。

## 结论

**A-Harness 证明了「按实例难度自适应路由技能 + 相对证据验证门控 + 失败诊断重试」能在更少平均调用次数下稳定超越固定 affordance 代理流水线。**

- **验证门控比单纯路由更重要**：Table 2 表明去掉 Verifier 会让错误在晚期融合放大，性能跌破简单两技能基线。
- **决策骨干选型存在任务偏好**：复杂推理（ReasonAff）受益于顶级推理模型，类别多样定位（UMD）则对视觉检测配合更敏感。
- **经验记忆需匹配目标分布**：低相关性常识模板可能注入检索噪声，空记忆库基线已具备较强鲁棒性。

## 局限与风险

1. 现有 affordance 数据集对长尾物体与罕见交互覆盖有限，尚未充分压力测试极端场景下的记忆与验证阈值。
2. 路由与验证策略尚未从大规模交互反馈中端到端学习，目前依赖预训练基础模型与人工约束重试上限（≤3）。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/affordance_awesome_affordance-agent-harness-verification-gated-skill-orches.md`](../../sources/papers/affordance_awesome_affordance-agent-harness-verification-gated-skill-orches.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2605.00663>
- [arXiv PDF](https://arxiv.org/pdf/2605.00663)：已通读方法部分（实验与附录以略读为准）：§3.1–§3.4、Algorithm 1

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2605.00663)

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2605.00663](https://arxiv.org/abs/2605.00663)。
- **项目或官方发布入口：** [项目页](https://tenplusgood.github.io/a-harness-page/)。
- **清单记录：** `survey_ax_2605_00663`；本次仅补充身份与链接，未重新通读或核验已有结论。
