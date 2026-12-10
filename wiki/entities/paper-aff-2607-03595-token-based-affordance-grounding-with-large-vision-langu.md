---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-10
project_id: aff-token-based-affordance-grounding-with-large-vision-langu
arxiv: "2607.03595"
venue: "ECCV 2026"
summary: "ECCV 2026 的 affordance 论文，清单分组：Reasoning（Reasoning Subcategory: Language-Centric Affordance Reasoning）。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/affordance_awesome_token-based-affordance-grounding-with-large-vision-langu.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
original: ../../sources/papers/affordance_awesome_token-based-affordance-grounding-with-large-vision-langu.md
---

# TokAG

**Token-Based Affordance Grounding with Large Vision-Language Models**（ECCV 2026）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Token-Based Affordance Grounding with Large Vision-Language Models——在清单中归入 **Reasoning（Reasoning Subcategory: Language-Centric Affordance Reasoning）**（清单未附方法摘要；方法流程见下方「流程总览」）。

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
    IN["输入：第一视角图像 I + 目标物体 O + 动作 A"] --> PR["构造文本提示 P<br/>When people perform A with O, which part of the O is used for A ? Answer in one sentence."]
    PR --> LV["冻结 LVLM（视觉塔 + 语言层）<br/>零样本，不引入外部监督"]
    IN --> LV
    LV --> TK["生成输出 token 序列 t_1 ... t_N"]
    TK --> AA["注意力聚合：对每个 token 汇总<br/>所有层、所有头的 token-to-image 注意力图 M_ti"]
    IN --> CS["CLIPSeg 生成目标物体二值掩码 M_obj"]
    AA --> MK["物体区域约束：M_ti 与 M_obj 逐元素相乘"]
    CS --> MK
    MK --> SC["对掩码后注意力求和，得到每个 token 的得分 S_i"]
    SC --> SEL["选 argmax 得分的单个 token t*"]
    SEL --> UP["对 t* 的掩码注意力图双线性上采样<br/>得到最终亲和热图 H"]
```

图依据：论文 §3 与 §3.1、Fig. 2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | ECCV 2026 |
| 方法名（清单标注） | TokAG |
| 分组 1 | Reasoning · Reasoning Subcategory: Language-Centric Affordance Reasoning |
| 论文 | <https://arxiv.org/abs/2607.03595> |

## 核心机制（归纳）

清单只给出标题、出处与分类标签，**没有**方法摘要；方法模块与数据流见上方「流程总览」（依据论文方法部分）。实验请读 [原文](https://arxiv.org/abs/2607.03595)。

## 评测与指标

- 本页没有搬运原文的 benchmark 与实机指标；评测口径以 [原文](https://arxiv.org/abs/2607.03595) 为准。
- 综述本身不提供跨论文性能排名（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），不同设置下的数字不可直接比较。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 若站内另有这篇的深读页，以那一页为准。

## 结论

**本页只提供「TokAG」在 affordance 综述清单中的坐标与原文入口，不能替代原文。**

- 清单可确证的只有标题、出处与分类标签；方法流程见「流程总览」，实验结果未经本页核实。
- 开源状态清单未标注，入库时未打开项目页核查，复现前请自行确认。
- 要深读：从原文入手，再回综述实体页对照 perception → reasoning → action 的位置。

## 工程实践

- **官方代码与运行检查：** 官方实现位于 <https://github.com/DrFirstLee/tokAG>，已完成仓库目录、README 与核心入口脚本静态核对；使用前须自行准备对应数据集与预训练权重并确认各下游依赖许可。

### 源码运行时序图

依据 `DrFirstLee/tokAG` `config.py` 与 `main.py`，展示免训练框架下利用大视觉语言模型（2B/32B）视觉 Token 注意力完成 Affordance 区域定位的过程。

```mermaid
sequenceDiagram
  autonumber
  participant Entry as "main.py & config.py"
  participant Data as "AGD20K / HICO-IIF 测试集"
  participant LVLM as "Qwen-VL (2B / 32B) 免训练前向"
  participant Out as "result/ 输出目录"
  Entry->>Data: 读取 AGD20K / HICO_PATH 配置路径与 seen/unseen 图像
  Entry->>LVLM: 构造 Affordance 查询 Prompt 并提取底层 Token 归因热图
  LVLM-->>Out: 后处理归一化并写出分割图与 benchmark 指标
```

## 局限与风险：常见误区

1. 不要把分类标签当作论文结论；标签来自清单维护者的归类。
2. 不要把本页当作方法证明；它只是清单入口。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/affordance_awesome_token-based-affordance-grounding-with-large-vision-langu.md`](../../sources/papers/affordance_awesome_token-based-affordance-grounding-with-large-vision-langu.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/2607.03595>
- [arXiv PDF](https://arxiv.org/pdf/2607.03595)：已通读方法部分（实验与附录以略读为准）：§3 Method（3.1–3.2）、§4.1 实验设置

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/2607.03595)
