---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2412.09627"
venue: "arXiv 2024"
code: https://github.com/wzzheng/Doe
summary: "Closed-loop autonomous driving with large world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2412_09627_doe-1-closed-loop-autonomous-driving-wit.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2412_09627_doe-1-closed-loop-autonomous-driving-wit.md
authors:
  - "Wenzhao Zheng"
  - "Zetian Xia"
  - "Yuanhui Huang"
  - "Sicheng Zuo"
  - "Jie Zhou"
  - "Jiwen Lu"
---

# Doe-1

**Doe-1: Closed-Loop Autonomous Driving with Large World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 409/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2412.09627v1 作者元数据](https://arxiv.org/abs/2412.09627v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Closed-loop autonomous driving with large world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Closed-loop autonomous driving with large world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    DATA["驾驶数据重组为时序: 图像 o / 文本描述 d / 动作 a"] --> TOK
    subgraph TOK["三类 tokenizer -> 离散 token"]
        OT["观测: Lumina-mGPT 图像 tokenizer (1024 token, 码本 8192)"]
        DT["描述: Chameleon BPE 文本 tokenizer, 浮点数按 0.02 m 离散并用正弦位置编码"]
        AT["动作: (dx, dy, yaw) 序列, 位置编码 + 首尾锚点 token"]
    end
    TOK --> SEQ["拼接成 1D 序列: o_t, d_t, a_t, o_t+1, d_t+1, ..."]
    SEQ --> LM["Chameleon 式统一多模态自回归 Transformer (Lumina-mGPT 7B 初始化), next-token prediction"]
    LM --> DEC["解码 o_t+1 / d_t+1 / a_t+1"]
    DEC -.->|"闭环: 预测结果回填作为下一步上下文"| SEQ
    LM --> T1["提示: 观测 token -> 生成描述 / 回答问题 (VQA)"]
    LM --> T2["提示: 观测 + 动作 token -> 生成下一帧观测"]
    LM --> T3["提示: 观测 token -> 生成描述与动作 (运动规划)"]
```

图依据：论文 §3.1-§3.3 / Fig.4-6

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 409/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2412.09627> |
| 代码/项目 | <https://github.com/wzzheng/Doe> |

## 核心机制（归纳）

### 策展导读要点

Closed-loop autonomous driving with large world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2412.09627) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Doe-1」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **多模态 Token 微调与闭环自回归评测**：官方仓（`wzzheng/Doe @ 11ea5d9`）基于 Chameleon / Lumina-mGPT 统一离散架构，通过 `dataset/gen_data.py` 生成包含感知、预测与规划任务的 QA 数据，经 `model/xllmx/solvers/finetune/finetune.py` FSDP 微调后，由 `inference/eval.py` 调用 `FlexARInferenceSolver` 与 `PlanningMetric` 评测多任务规划与 L2 指标。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Prep as dataset/gen_data.py
    participant Train as model/xllmx/solvers/finetune/finetune.py
    participant Eval as inference/eval.py
    participant Model as FlexARInferenceSolver (Lumina-mGPT/Chameleon)
    participant Metric as planning_utils.PlanningMetric & metrics

    Note over Prep,Metric: 依据 wzzheng/Doe @ 11ea5d9
    Prep->>Train: 生成感知/未来预测/规划多模态 token 样本
    Train->>Model: 以 FSDP + FlexARItemProcessor 微调统一自回归 Transformer
    Eval->>Model: 按 configs/nusc.py 任务提示编码多视角前视帧并自回归采样输出
    Model-->>Eval: 解码边界框/文本描述/自车规划路径
    Eval->>Metric: eval_qa & calc_l2 计算 QA 指标与开环规划 L2/碰撞率
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2412_09627_doe-1-closed-loop-autonomous-driving-wit.md`](../../sources/papers/sun_awesome_wm_2412_09627_doe-1-closed-loop-autonomous-driving-wit.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2412.09627>
- [arXiv PDF](https://arxiv.org/pdf/2412.09627)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1-3.3）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2412.09627)
