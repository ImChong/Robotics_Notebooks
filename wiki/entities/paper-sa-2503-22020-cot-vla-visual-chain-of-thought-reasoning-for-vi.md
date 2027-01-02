---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2503.22020"
venue: "arXiv 2025"
summary: "Visual chain-of-thought reasoning for VLAs."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2503_22020_cot-vla-visual-chain-of-thought-reasonin.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/acot-vla.md
original:
  - ../../sources/papers/sun_awesome_wm_2503_22020_cot-vla-visual-chain-of-thought-reasonin.md
authors:
  - "Qingqing Zhao"
  - "Yao Lu"
  - "Moo Jin Kim"
  - "Zipeng Fu"
  - "Zhuoyang Zhang"
  - "Yecheng Wu"
  - "Zhaoshuo Li"
  - "Qianli Ma"
  - "Song Han"
  - "Chelsea Finn"
  - "Ankur Handa"
  - "Ming-Yu Liu"
  - "Donglai Xiang"
  - "Gordon Wetzstein"
  - "Tsung-Yi Lin"
institutions: [nvidia, stanford, mit]
---

# CoT-VLA

**CoT-VLA: Visual Chain-of-Thought Reasoning for Vision-Language-Action Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 189/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。下文补充作者原文的机制、实验和复现边界。

> 署名核对（2027-01-02）：[arXiv:2503.22020v1 作者元数据](https://arxiv.org/abs/2503.22020v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2503.22020v1) 中明确匹配的已注册机构：NVIDIA、Stanford University、MIT。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Visual chain-of-thought reasoning for VLAs.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Visual chain-of-thought reasoning for VLAs.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["当前观测图像 s_t + 语言指令 l"] --> VLM["VILA-U 7B 基座<br/>统一视觉塔（离散 token）+ 投影器 + LLM + depth transformer"]
    VLM --> SUB["第一阶段：视觉思维链<br/>因果注意力自回归生成 n 帧后的子目标图像 ŝ_t+n"]
    SUB --> ACT["第二阶段：动作生成<br/>全注意力并行解码 m 步动作 â_t…â_t+m<br/>每个动作 7 维、各 256 bin"]
    OBS --> ACT
    ACT --> EXE["在机器人上依次执行动作块"]
    EXE --> NOBS["读取新的机器人观测 s_obs"]
    NOBS -.->|"t ← t+m+1，闭环重复"| OBS
    D1["机器人演示 D_r（OpenX 子集）"] -->|"训练子目标图像 + 动作"| VLM
    D2["无动作视频 D_v（EPIC-KITCHENS、SSv2）"] -->|"仅训练子目标图像"| VLM
```

图依据：论文 §3.1–3.3 / Fig.2–3、Algorithm 1（test-time closed-loop control）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 189/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.22020> |
| 项目页 | <https://cot-vla.github.io/> |

## 核心机制（归纳）

### 策展导读要点

Visual chain-of-thought reasoning for VLAs.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 关键实验和局限见下文「原文复核」。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.22020) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

下文「原文复核」保留 CoT-VLA 的关键结果及其测试口径；完整实验表与补充材料以论文为准。

- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**不适用**。核对 CoT-VLA 原论文项目页，页面公开了方法演示。站内引用的 ACoT-VLA 对应另一篇动作思维链工作，不能据该实现绘制本论文时序。

> 核对依据（2026-12-07）：<https://cot-vla.github.io/>、<https://arxiv.org/abs/2503.22020>。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 不要将指定评测设置下的结论外推至未验证场景。

## 工程实践

评估模型时分别记录中间视觉预测和最终执行成功率，按论文给出的任务类别解读。

## 局限

预测画面的监督来自训练数据。中间视觉正确与动作执行成功需要分别验证。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 原文复核

- §3／算法 1：基于 7B VILA-U，由当前观测和指令先自回归生成子目标视觉 token，再全注意力解码短动作块，执行后重新观测。无动作标签视频参与预训练，不取代下游机器人示范。
- §4 表 1：LIBERO 四套件按 3 个种子、每个 500 回合比较；长程套件 69.0%。表 3 的两项 OOD 真机任务中，用演示的真实目标图替换生成图后均提升 40 个百分点，但每种条件每项仅 5 次。

详见[作者原文归档](../../sources/papers/sun_awesome_wm_2503_22020_cot-vla-visual-chain-of-thought-reasonin.md)。

## 参考来源

- [ACoT-VLA 源码归档](../../sources/repos/acot-vla.md)（<https://github.com/AgibotTech/ACoT-VLA>）

- [`sources/papers/sun_awesome_wm_2503_22020_cot-vla-visual-chain-of-thought-reasonin.md`](../../sources/papers/sun_awesome_wm_2503_22020_cot-vla-visual-chain-of-thought-reasonin.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2503.22020>
- [arXiv PDF](https://arxiv.org/pdf/2503.22020)：已通读方法部分（实验与附录以略读为准）：§3.1–3.3（含 Algorithm 1）、§4.1

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2503.22020)
