---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2605.06247"
code: "https://github.com/YuhuaJiang2002/CKT-WAM"
summary: "We propose \\textbf{CKT-WAM}, a parameter-efficient \\textbf{C}ontext \\textbf{K}nowledge \\textbf{T}ransfer framework that transfers teacher WAM's knowledge into a student WAM through a compact context in the text embedding"
original: ../../sources/papers/rcl_awesome_wam_2605_06247_ckt-wam-parameter-efficient-context-know.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2605_06247_ckt-wam-parameter-efficient-context-know.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Yuhua Jiang"
  - "Yijun Guo"
  - "Hongbing Yang"
  - "Guojun Lei"
  - "Nuo Chen"
  - "Yinuo Zhang"
  - "Shaoqiang Yan"
  - "Bo Lin"
  - "Feifei Gao"
  - "Biqing Qi"
institutions: [tsinghua, shanghai-ai-lab]
---

# CKT-WAM

**CKT-WAM: Parameter-Efficient Context Knowledge Transfer Between World Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 289/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2605.06247v2 作者元数据](https://arxiv.org/abs/2605.06247v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2605.06247v2 同版本原文署名区](https://arxiv.org/html/2605.06247v2)，核对论文标题；明确匹配的已注册机构：Tsinghua University、Shanghai AI Laboratory。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

We propose \textbf{CKT-WAM}, a parameter-efficient \textbf{C}ontext \textbf{K}nowledge \textbf{T}ransfer framework that transfers teacher WAM's knowledge into a student WAM through a compact context in the text embedding space, rather than output imitation or dense hidden-state matching. Experiments show that CKT-WA...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We propose \textbf{CKT-WAM}, a parameter-efficient \textbf{C}ontext \textbf{K}nowledge \textbf{T}ransfer framework that transfers teacher WAM's knowledge into a student WAM through a compact context in the text embedding space, rather than output imitation or dense hidden-state matching. Experiments show that CKT-WA...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["观测图像 token Ximg + 文本 token Xtext"] --> T["教师 WAM（冻结）：单次前向，时间步固定 t=0<br/>取中间层 ℓ* 隐状态 HT，不预测未来视频/动作"]
    T --> BA["共享 bottleneck adapter<br/>映射到学生特征空间得 Z"]
    BA --> LQ["LQCA 可学习 query 交叉注意力压缩<br/>得 Cg0（Kg 个 token）与 Cs0（Ks 个 token）"]
    LQ --> GA["始终开启的 generalized adapter → Cg"]
    LQ --> SA["M 个 specialized adapter，top-k 稀疏执行"]
    T --> RT["HT 平均池化 → router 得路由概率 p"]
    RT --> SA
    SA --> CS["按重归一化权重加权聚合 → Cs"]
    GA --> CA["拼接得到迁移上下文 CA = [Cg ; Cs]"]
    CS --> CA
    CA --> INJ["拼到学生文本嵌入后：[Et ; SEP ; CA]"]
    INJ --> ST["学生 WAM（冻结）：仅经 cross-attention 条件注入<br/>去噪预测未来视频与动作"]
    ST --> LOSS["损失：动作 + 视频扩散损失 + 负载均衡损失<br/>仅训练 CKT 模块"]
```

图依据：论文 §3.1 / Fig. 1（总览）、§3.2（教师侧单次隐状态提取）、§3.3（LQCA、generalized / specialized adapter、route-first 稀疏执行）、§3.4（学生侧文本上下文注入）、§3.5（训练目标）。

## 核心机制（归纳）

### 策展导读要点

We propose \textbf{CKT-WAM}, a parameter-efficient \textbf{C}ontext \textbf{K}nowledge \textbf{T}ransfer framework that transfers teacher WAM's knowledge into a student WAM through a compact context in the text embedding space, rather than output imitation or dense hidden-state matching. Experiments show that CKT-WA...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `YuhuaJiang2002/CKT-WAM` 提供模型推理/评测/部署入口 `ckt_wam/experiments/libero/run_libero_ckt_eval.py`、`ckt_wam/experiments/libero/run_libero_ckt_eval.sh` 与 `ckt_wam/scripts/train_ckt.py`（代码检出 `TrainConfig, build_ckt_pipeline`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as ckt_wam/experiments/libero/run_libero_ckt_eval.p
    participant SRV as ckt_wam/experiments/libero/run_libero_ckt_eval.s
    participant MOD as ckt_wam/scripts/train_ckt.py
    participant ROB as torch
    CLI->>SRV: Start policy runner via build_ckt_pipeline
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model TrainConfig
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 289/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2605.06247> |
| 代码/项目 | <https://github.com/YuhuaJiang2002/CKT-WAM> |
| 子类 / 象限 | 高效推理与实时控制 · 泛化与动作对齐 · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.06247) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CKT-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2605_06247_ckt-wam-parameter-efficient-context-know.md`](../../sources/papers/rcl_awesome_wam_2605_06247_ckt-wam-parameter-efficient-context-know.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2605.06247>
- [arXiv PDF](https://arxiv.org/pdf/2605.06247)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 方法（3.1–3.5）、§4 实验设置与 LIBERO-Plus 主结果表

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2605.06247)
