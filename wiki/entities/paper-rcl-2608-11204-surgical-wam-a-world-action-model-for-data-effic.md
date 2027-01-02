---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.11204"
summary: "To answer it, we introduce the Surgical World-Action Model (Surgical WAM), a unified generative model built on Cosmos Policy that jointly predicts future endoscopic observations and executable surgical robot action chunk"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_11204_surgical-wam-a-world-action-model-for-da.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2608_11204_surgical-wam-a-world-action-model-for-da.md
authors:
  - "Wenrui Bao"
  - "Tianyun Jiang"
  - "Zhiben Chen"
  - "Ser-Nam Lim"
  - "Peter D. Peng"
  - "Yuzhang Shang"
---

# Surgical WAM

**Surgical WAM: A World-Action Model for Data-Efficient Surgical Robot Learning** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 487/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.11204v1 作者元数据](https://arxiv.org/abs/2608.11204v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

To answer it, we introduce the Surgical World-Action Model (Surgical WAM), a unified generative model built on Cosmos Policy that jointly predicts future endoscopic observations and executable surgical robot action chunks.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- To answer it, we introduce the Surgical World-Action Model (Surgical WAM), a unified generative model built on Cosmos Policy that jointly predicts future endoscopic observations and executable surgical robot action chunks.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph ST1["Stage 1：无动作视频预训练"]
        V1["无动作手术视频<br/>（采用 He et al. 2026 的手术视频世界模型权重）"] --> L1["仅去噪未来视频 latent<br/>损失 L_pre，动作/状态槽不参与"]
        L1 --> W1["权重填入视觉与未来预测槽<br/>动作与状态槽重新初始化"]
    end
    subgraph ST2["Stage 2：带动作标注的联合微调（固定标注预算）"]
        D2["动作标注示教 (o, s, a, c)<br/>内窥镜图像、dVRK 本体状态、动作、任务嵌入"] --> SEQ["共享 latent 序列<br/>当前图像 / 机器人状态 / 未来预测 / 动作 槽"]
        SEQ --> DIT["Cosmos Policy 扩散 Transformer<br/>联合去噪未来预测与动作 token"]
        DIT --> L2["联合扩散去噪损失 L_ft"]
    end
    W1 -->|"初始化 θ0"| ST2
    subgraph DEP["部署：闭环 receding-horizon 控制"]
        OBS["当前内窥镜帧 + 机器人状态 + 任务文本"] --> SAMP["扩散采样：联合生成动作块 H_c 与未来预测槽"]
        SAMP --> EXE["仅执行前 H_e ≤ H_c 个动作<br/>未来预测输出丢弃"]
        EXE --> ENV["SurRoL 仿真 dVRK"]
        ENV -->|"重新观测并重规划"| OBS
    end
    ST2 --> DEP
```

图依据：论文 §3 Method（3.1 模型、3.2 两阶段训练、3.3 闭环执行）/ Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 487/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.11204> |
| 子类 / 象限 | 联合视频动作建模 · 泛化与动作对齐 · Q1 · One Model × 联合预测 |

## 核心机制（归纳）

### 策展导读要点

To answer it, we introduce the Surgical World-Action Model (Surgical WAM), a unified generative model built on Cosmos Policy that jointly predicts future endoscopic observations and executable surgical robot action chunks.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.11204) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Surgical WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **清单/论文落地检查**：复现基于 Cosmos Policy 联合预测内窥镜未来观测与手术器械动作块的管线前，需确认视频基座权重与手术域相机标定协议；本条未声明公开源码实现，工程迁移需参考上游 Cosmos Policy 推理接口。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2608.11204` 的论文实体节点，清单元数据与原文索引中未提供可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2608_11204_surgical-wam-a-world-action-model-for-da.md`](../../sources/papers/rcl_awesome_wam_2608_11204_surgical-wam-a-world-action-model-for-da.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.11204>
- [arXiv PDF](https://arxiv.org/pdf/2608.11204)：已通读方法部分（实验与附录以略读为准）：§3 Method（3.1-3.3）、§2.3 相关工作、§4.1 实验设定

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.11204)
