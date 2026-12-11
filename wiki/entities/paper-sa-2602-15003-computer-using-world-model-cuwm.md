---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2602.17365"
venue: "arXiv 2026"
summary: "Predicts next UI state given current state and candidate actions."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2602_15003_computer-using-world-model-cuwm.md
sources:
  - ../../sources/papers/sun_awesome_wm_2602_15003_computer-using-world-model-cuwm.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Computer-Using World Model (CUWM)

**Computer-Using World Model (CUWM)** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 500/571** 篇，分组 **83 GUI / Computer-Use Agents**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Predicts next UI state given current state and candidate actions.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Predicts next UI state given current state and candidate actions.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
    subgraph TR["训练"]
        D["GUI-360 轨迹：转移元组 (s_t, a_t, s_t+1)"] --> AN["GPT-5 标注转移描述 Δ_GT"]
        AN --> SFT["SFT（LoRA）：<br/>阶段1 Qwen2.5-VL 学 Δ_GT；阶段2 Qwen-Image-Edit 学重建 s_t+1"]
        SFT --> RL["对文本转移模型做 GRPO 精调<br/>奖励 = LLM-as-a-Judge 分 - β·长度惩罚"]
    end
    subgraph WM["CUWM 两阶段世界模型"]
        IN["当前 UI 截图 s_t + 动作 a_t"] --> S1["阶段1 文本状态转移<br/>Qwen2.5-VL：Δ_t = f_text(s_t, a_t)"]
        S1 --> S2["阶段2 视觉状态实现<br/>Qwen-Image-Edit：ŝ_t+1 = f_image(s_t, Δ_t)"]
        IN --> S2
        S2 --> OUT["预测的下一屏 UI"]
    end
    RL -.-> WM
    subgraph TS["世界模型引导的测试时动作搜索"]
        AG["冻结的 Agent 提出候选动作"] --> SIM["CUWM 逐个模拟下一状态"]
        SIM --> PICK["Agent 依据预测结果选定一个动作"]
    end
    OUT -.-> SIM
```

图依据：论文 §3.1 / §3.2 / §3.3 / §3.4 与 Fig.2、Fig.4。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 500/571 |
| 分组 | 83 GUI / Computer-Use Agents |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2602.17365> |

## 核心机制（归纳）

### 策展导读要点

Predicts next UI state given current state and candidate actions.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2602.17365) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **83 GUI / Computer-Use Agents** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Computer-Using World Model (CUWM)」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **83 GUI / Computer-Use Agents**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2602.17365 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2602_15003_computer-using-world-model-cuwm.md`](../../sources/papers/sun_awesome_wm_2602_15003_computer-using-world-model-cuwm.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2602.17365>
- 编号核对（2026-11-02）：上游清单登记的 2602.15003 经 arXiv 官方记录核对为《Signatures of Dynes superconductivity in the THz response of ALD-grown NbN thin films》，与本页论文不符；已更正为 2602.17365《Computer-Using World Model》。
- [arXiv PDF](https://arxiv.org/pdf/2602.17365)：已通读方法部分（实验与附录以略读为准）：§3 方法（§3.1 两阶段架构、§3.2 监督训练、§3.3 结构感知 RL、§3.4 测试时动作搜索）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2602.17365)
