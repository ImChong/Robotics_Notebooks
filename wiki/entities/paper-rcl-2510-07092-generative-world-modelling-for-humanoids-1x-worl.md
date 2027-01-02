---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2510.07092"
venue: "2025"
summary: "Team Revontuli uses two separate, state-conditioned predictors: a LoRA-adapted Wan video model for future RGB frames and a spatio-temporal Transformer for future discrete tokens. Both lead the reported challenge leaderbo"
original: ../../sources/papers/rcl_awesome_wam_2510_07092_generative-world-modelling-for-humanoids.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2510_07092_generative-world-modelling-for-humanoids.md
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
  - "Riccardo Mereu"
  - "Aidan Scannell"
  - "Yuxin Hou"
  - "Yi Zhao"
  - "Aditya Jitta"
  - "Antonio Dominguez"
  - "Luigi Acerbi"
  - "Amos Storkey"
  - "Paul Chang"
---

# Generative World Modelling for Humanoids

**Generative World Modelling for Humanoids: 1X World Model Challenge Technical Report** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 024/564** 篇，分组 **Benchmarks & simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2510.07092v1 作者元数据](https://arxiv.org/abs/2510.07092v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Team Revontuli uses two separate, state-conditioned predictors: a LoRA-adapted Wan video model for future RGB frames and a spatio-temporal Transformer for future discrete tokens. Both lead the reported challenge leaderboard, but their scores measure conditional prediction rather than executed humanoid control.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Team Revontuli uses two separate, state-conditioned predictors: a LoRA-adapted Wan video model for future RGB frames and a spatio-temporal Transformer for future discrete tokens. Both lead the reported challenge leaderboard, but their scores measure conditional prediction rather than executed humanoid control.
- 榜单成绩（依据 arXiv:2510.07092 摘要与 Table 1）：采样赛道公开榜 test PSNR 23.00 dB、第 1；压缩赛道 test Top-500 CE 6.64（摘要 6.6386）、第 1；两赛道均为 Team Revontuli 第 1 名。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph SA["采样赛道：预测 2 秒后的 512x512 帧"]
        S1["输入：前 17 帧 x0:16 与整段机器人状态 s0:76"] --> S2["Wan2.2-VAE 编码；固定多帧 latent 掩码，将 image-to-video 改为 video-to-video；文本提示为空字符串"]
        S1 --> S3["状态经正弦特征、MLP、1D 卷积时间压缩、MLP 得到调制量，经 adaLN-Zero 并入 flow matching 时间步调制"]
        S2 --> S4["Wan2.2 TI2V-5B（30 层 DiT），LoRA 秩 32 微调"]
        S3 --> S4
        S4 --> S5["多次采样取平均，在高运动区域形成模糊"]
        S5 --> S6["预测未来帧（评测：最后一帧的 PSNR）"]
    end
    subgraph CO["压缩赛道：预测未来离散 token"]
        C1["Cosmos 8x8x8 tokeniser 把视频压成 32x32 token 网格；上下文为 3 个网格加机器人状态"] --> C2["ST-Transformer（沿用 Genie）：空间注意力与因果时间注意力交替；状态经 MLP 与 1D 卷积加性嵌入"]
        C2 --> C3["训练：teacher forcing 交叉熵；推理：自回归贪心解码"]
        C3 --> C4["预测未来 3 个 token 网格"]
    end
```

图依据：论文 §2.1–§2.3 / Fig.2（采样赛道），§3.1–§3.3 / Fig.3（压缩赛道）。

## 核心机制（归纳）

### 策展导读要点

Team Revontuli uses two separate, state-conditioned predictors: a LoRA-adapted Wan video model for future RGB frames and a spatio-temporal Transformer for future discrete tokens. Both lead the reported challenge leaderboard, but their scores measure conditional prediction rather than executed humanoid control.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 024/564 |
| 分组 | Benchmarks & simulators |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2510.07092> |
| 子类 / 象限 | 神经世界模拟器 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.07092) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Benchmarks & simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Generative World Modelling for Humanoids」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Benchmarks & simulators**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2510_07092_generative-world-modelling-for-humanoids.md`](../../sources/papers/rcl_awesome_wam_2510_07092_generative-world-modelling-for-humanoids.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2510.07092>
- [arXiv PDF](https://arxiv.org/pdf/2510.07092)：已通读方法部分（实验与附录以略读为准）：§2.1–§2.3、§3.1–§3.3（含 Fig.2、Fig.3）；§2.4、§3.4 结果与 §4 结论仅略读
- 核对（2026-11-02）：对照 arXiv:2510.07092 摘要与 Table 1，「两者都领先榜单」成立（两赛道均第 1），已补具体成绩；未改其他表述。

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2510.07092)
