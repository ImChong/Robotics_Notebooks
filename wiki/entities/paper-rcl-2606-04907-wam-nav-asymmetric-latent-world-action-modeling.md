---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.04907"
summary: "To address these limitations, we propose WAM-Nav, a Latent World-Action Model for embodied visual navigation that jointly learns action generation and latent visual foresight, enabling more robust and foresighted navigat"
original: ../../sources/papers/rcl_awesome_wam_2606_04907_wam-nav-asymmetric-latent-world-action-m.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_04907_wam-nav-asymmetric-latent-world-action-m.md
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
  - "Ning Yang"
  - "Yan Huang"
  - "Kaiwen Peng"
  - "Ziheng He"
  - "Kai Wang"
  - "Cui Miao"
  - "Kailin Lyu"
  - "Guo Li"
  - "Xiaofeng Wang"
  - "Zheng Zhu"
  - "Jing Liu"
  - "Nianfeng Liu"
institutions: [nju, casia, ucas, fiveages, nudt, gigaai, tsinghua]
---

# WAM-Nav

**WAM-Nav: Asymmetric Latent World-Action Modeling for Unified Visual Navigation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 532/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.04907v2 作者元数据](https://arxiv.org/abs/2606.04907v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2606.04907v2 同版本原文署名区](https://arxiv.org/html/2606.04907v2)，核对论文标题；明确匹配的已注册机构：Nanjing University、Institute of Automation, Chinese Academy of Sciences、University of Chinese Academy of Sciences、FiveAges、National University of Defense Technology、GigaAI、Tsinghua University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

To address these limitations, we propose WAM-Nav, a Latent World-Action Model for embodied visual navigation that jointly learns action generation and latent visual foresight, enabling more robust and foresighted navigation decisions without compromising inference efficiency. To further encourage smooth and consiste...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- To address these limitations, we propose WAM-Nav, a Latent World-Action Model for embodied visual navigation that jointly learns action generation and latent visual foresight, enabling more robust and foresighted navigation decisions without compromising inference efficiency. To further encourage smooth and consiste...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    G["目标 g：Image-Goal / Point-Goal / No-Goal"] --> E["模态专用编码 Eφ：ViT（图像）/ 正弦位置编码（坐标）/ 掩码零状态（无目标）"]
    E --> GV["视觉语义查询 gV"]
    E --> GG["几何查询 gG"]
    O["历史 RGB 观测（滑动窗口 k 帧）"] --> D["DINO-v2 → 视觉记忆 V"]
    GV --> M["目标调制：逐 patch 相关性 α，Ṽ = V + α⊙V"]
    D --> M
    S["已执行位姿序列 → 相对位移与航向变化 (Δx, Δy, Δθ)"] --> K["因果 Transformer 编码 → H"]
    GG --> X["以 gG 对 H 做交叉注意力 → 运动学向量 o_kin"]
    K --> X
    X --> F["Transformer Decoder：o_kin 偏置可学习查询，查询 Ṽ → 条件上下文 C"]
    M --> F
    F --> DIT["共享 DiT 非对称联合去噪（flow matching，共享自注意力，adaLN 调制 τ）"]
    DIT --> A["长时域动作轨迹 A"]
    DIT --> Z["短时域潜空间视觉预见 Z（SD VAE 潜变量）"]
    A --> R["滚动时域控制：采样 16 条候选轨迹，执行首条"]
```

图依据：论文 §3 方法（§3.1–3.4，式 1–8）/ Fig.2。

## 核心机制（归纳）

### 策展导读要点

To address these limitations, we propose WAM-Nav, a Latent World-Action Model for embodied visual navigation that jointly learns action generation and latent visual foresight, enabling more robust and foresighted navigation decisions without compromising inference efficiency. To further encourage smooth and consiste...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 532/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2606.04907> |
| 子类 / 象限 | 导航 · 潜空间预测与JEPA · 联合视频动作建模 · Q1 · One Model × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.04907) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「WAM-Nav」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2606_04907_wam-nav-asymmetric-latent-world-action-m.md`](../../sources/papers/rcl_awesome_wam_2606_04907_wam-nav-asymmetric-latent-world-action-m.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.04907>
- [arXiv PDF](https://arxiv.org/pdf/2606.04907)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3.1–3.4 方法；§4 实验与附录仅略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.04907)
