---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2209.00588"
venue: "ICLR 2023"
summary: "RCL Awesome WAM 清单收录（Foundational work）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2209_00588_transformers-are-sample-efficient-world.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2209_00588_transformers-are-sample-efficient-world.md
authors:
  - "Vincent Micheli"
  - "Eloi Alonso"
  - "François Fleuret"
institutions: [university-of-geneva]
---

# Transformers are Sample-Efficient World Models

**Transformers are Sample-Efficient World Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 185/564** 篇，分组 **Foundational work**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2209.00588v2 作者元数据](https://arxiv.org/abs/2209.00588v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2209.00588v2) 中明确匹配的已注册机构：University of Geneva。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

RCL Awesome WAM 清单收录（Foundational work）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Foundational work）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  subgraph LOOP["训练循环 (Algorithm 1)"]
    CE["collect_experience<br/>当前策略在真实环境采集 → 回放数据 D"] --> UW["update_world_model<br/>训练 E, D 与 Transformer G"]
    UW --> UB["update_behavior<br/>在想象中训练策略 π 与价值 V"]
    UB --> CE
  end
  X["帧 x_t"] --> E["离散自编码器 E<br/>(CNN + 最近嵌入 → K 个 token)"]
  E --> Z["token z_t"]
  Z --> G["GPT 式 Transformer G<br/>(帧 token 与动作 token 交错)"]
  A["动作 a_t"] --> G
  G --> OUT["预测 下一帧 token ẑ_(t+1)、奖励 r̂_t、终止 d̂_t"]
  OUT --> DEC["CNN 解码器 D → x̂_(t+1)"]
  DEC --> PI["策略 π(a|x̂_≤t)"]
  PI -. "想象展开 H 步, 预测终止则停止" .-> A
```

图依据：论文 §2 Method（§2.1 图像到 token、§2.2 动力学建模、§2.3 想象中学习）/ Fig.1 与 Algorithm 1（附录 D）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 185/564 |
| 分组 | Foundational work |
| 出处 | ICLR 2023 |
| 论文 | <https://openreview.net/forum?id=vhFu1Acb0xb> |
| 子类 / 象限 | 经典WM与模型式RL · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Foundational work）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://openreview.net/forum?id=vhFu1Acb0xb) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Foundational work** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Transformers are Sample-Efficient World Models」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Foundational work**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **离散 World Model Token 规划：** 参考 IRIS 方法构建样本高效世界模型时，应结合 `arXiv:2209.00588` 原文核对 VQ-VAE 重建误差与想象 rollout 长度上限，避免在连续物理动力学长时程推演中积累漂移。

## 源码运行时序图

不适用：本页为 RCL Awesome World-Action Models 清单论文索引节点（清单未绑定可运行代码仓）；模型架构细节见 `arXiv:2209.00588` 原文。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2209_00588_transformers-are-sample-efficient-world.md`](../../sources/papers/rcl_awesome_wam_2209_00588_transformers-are-sample-efficient-world.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://openreview.net/forum?id=vhFu1Acb0xb>
- [arXiv PDF](https://arxiv.org/pdf/2209.00588)：已通读方法部分（实验与附录以略读为准）：§1 引言（略读）、§2.1–2.3、附录 D Algorithm 1；§3 实验仅略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://openreview.net/forum?id=vhFu1Acb0xb)
