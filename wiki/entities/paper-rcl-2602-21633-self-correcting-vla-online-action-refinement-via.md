---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2602.21633"
venue: "2026"
summary: "SC-VLA adds progress and end-effector-change predictions to a GR00T N1.5-based flow policy, then freezes it and trains a SAC residual controller. Predicted motion supplies a directional reward whose influence decreases w"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2602_21633_self-correcting-vla-online-action-refine.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2602_21633_self-correcting-vla-online-action-refine.md
authors:
  - "Chenyv Liu"
  - "Wentao Tan"
  - "Lei Zhu"
  - "Fengling Li"
  - "Jingjing Li"
  - "Guoli Yang"
  - "Heng Tao Shen"
institutions: [tongji, uts, uestc]
---

# Self-Correcting VLA

**Self-Correcting VLA: Online Action Refinement via Sparse World Imagination** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 479/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2602.21633v1 作者元数据](https://arxiv.org/abs/2602.21633v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2602.21633v1) 中明确匹配的已注册机构：Tongji University、University of Technology Sydney、University of Electronic Science and Technology of China。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

SC-VLA adds progress and end-effector-change predictions to a GR00T N1.5-based flow policy, then freezes it and trains a SAC residual controller. Predicted motion supplies a directional reward whose influence decreases with predicted progress. Simulation supports both stages; physical ARX5 trials test only the predi...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- SC-VLA adds progress and end-effector-change predictions to a GR00T N1.5-based flow policy, then freezes it and trains a SAC residual controller. Predicted motion supplies a directional reward whose influence decreases with predicted progress. Simulation supports both stages; physical ARX5 trials test only the predi...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["阶段 I：Sparse World Imagination 基座策略"]
        A["多视角图像 + 语言指令"] --> B["SigLIP-2 编码 + Eagle-2 VLM<br/>取中间层 l 隐状态 o_mid"]
        B --> C["DiT 骨干<br/>query = 当前状态 + 进度 query + ΔState query + 动作 query"]
        C --> D["第 N 层：Action Head<br/>输出 base action"]
        C --> E["中间第 m 层特征<br/>Progress Head / ΔState Head"]
        E --> F["预测任务进度 p_t 与末端相对位姿变化 ΔS_t"]
    end
    subgraph S2["阶段 II：Online Action Refinement（基座冻结）"]
        G["残差观测 o_w = 状态, p_t, ΔS_t"] --> H["残差策略 π_res（MLP，SAC 训练）"]
        H --> I["最终动作 = base action + λ · 残差动作"]
        I --> J["环境 Env"]
        J --> K["环境稀疏奖励"]
        F --> L["方向引导奖励<br/>实际位移 vs 预测方向"]
        L --> M["动态权重 η(p_t)<br/>进度越高引导越弱"]
        M --> N["最终奖励 = η·引导奖励 + 环境奖励 - 时间惩罚"]
        K --> N
        N --> O["Replay Buffer → SAC 更新残差策略"]
    end
    D --> I
    F --> G
```

图依据：论文 §4.1–4.2 / Fig.2、Algorithm 1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 479/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2602.21633> |
| 子类 / 象限 | 潜空间预测与JEPA · 高效推理与实时控制 |

## 核心机制（归纳）

### 策展导读要点

SC-VLA adds progress and end-effector-change predictions to a GR00T N1.5-based flow policy, then freezes it and trains a SAC residual controller. Predicted motion supplies a directional reward whose influence decreases with predicted progress. Simulation supports both stages; physical ARX5 trials test only the predi...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2602.21633) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Self-Correcting VLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **在线稀疏世界想象修正：** 在推理期使用世界模型采样重排/纠正动作时，须结合 `arXiv:2602.21633` 评估前向稀疏滚动耗时，确保不突破控制频率周期预算。

## 源码运行时序图

不适用：本页为 RCL Awesome World-Action Models 清单论文索引节点（清单未绑定可运行代码仓）；方法详见 `arXiv:2602.21633` 原文。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2602_21633_self-correcting-vla-online-action-refine.md`](../../sources/papers/rcl_awesome_wam_2602_21633_self-correcting-vla-online-action-refine.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2602.21633>
- [arXiv PDF](https://arxiv.org/pdf/2602.21633)：已通读方法部分（实验与附录以略读为准）：§3 Preliminary、§4 Self-Correcting VLA（4.1、4.2）、§5 实验设定（5.1）；Fig.2

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2602.21633)
