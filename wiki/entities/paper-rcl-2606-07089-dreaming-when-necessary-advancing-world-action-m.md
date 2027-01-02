---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.07089"
summary: "Motivated by this observation, we propose \\textbf{AdaWAM}, a world action model with adaptive multimodal reasoning abilities. Experiments on both simulated and real-world embodied tasks show that AdaWAM substantially imp"
original: ../../sources/papers/rcl_awesome_wam_2606_07089_dreaming-when-necessary-advancing-world.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_07089_dreaming-when-necessary-advancing-world.md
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
  - "Yinzhou Tang"
  - "Jingbo Xu"
  - "Yu Shang"
  - "Zihao Song"
  - "Chen Gao"
  - "Wei Wu"
  - "Yong Li"
institutions: [tsinghua, manifold-ai]
---

# Dreaming when Necessary

**Dreaming when Necessary: Advancing World Action Models with Adaptive Multi-Modal Reasoning** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 317/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.07089v1 作者元数据](https://arxiv.org/abs/2606.07089v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2606.07089v1 同版本原文署名区](https://arxiv.org/html/2606.07089v1)，核对论文标题；明确匹配的已注册机构：Tsinghua University、Manifold AI。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

Motivated by this observation, we propose \textbf{AdaWAM}, a world action model with adaptive multimodal reasoning abilities. Experiments on both simulated and real-world embodied tasks show that AdaWAM substantially improves inference efficiency while outperforming state-of-the-art embodied policies.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Motivated by this observation, we propose \textbf{AdaWAM}, a world action model with adaptive multimodal reasoning abilities. Experiments on both simulated and real-world embodied tasks show that AdaWAM substantially improves inference efficiency while outperforming state-of-the-art embodied policies.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph TRAIN["训练阶段"]
        T1["演示轨迹：末端运动 / 夹爪状态等线索"] --> T2["候选子任务窗口 + 精细操作区间"]
        T2 --> T3["Qwen3-VL 8B 局部语义验证子任务完成帧"]
        T3 --> T4["逐帧子任务标签与推理模式标签"]
        T4 --> T5["阶段 1：联合训练 VideoDiT + ActionDiT + 动态路由器（flow matching + BCE）"]
        T5 --> T6["阶段 2：冻结骨干与路由器，仅微调文本推理模块（NLL）"]
    end
    subgraph INFER["推理阶段（每个 action chunk）"]
        I1["当前观测潜变量 z≤t + 全局指令 l + 当前子任务文本 c_t"] --> I2["动态路由器 → 预测 TR 与 VR 令牌"]
        I2 -->|"TR=1"| I3["文本推理模块（VLM）自回归更新子任务指令"]
        I2 -->|"TR=0"| I4["保留上一条子任务指令"]
        I3 --> I5{"VR 令牌"}
        I4 --> I5
        I5 -->|"VR=1"| I6["VideoDiT 生成未来视觉潜变量（物理预见）"]
        I5 -->|"VR=0"| I7["跳过视频生成以省延迟"]
        I6 --> I8["ActionDiT：以 z≤t、子任务指令、预见为条件，积分 flow 采样动作块"]
        I7 --> I8
    end
```

图依据：论文 §3.1 标注流水线 / Fig.2、§3.2 模型架构 / Fig.3、§3.3 训练、§3.4 推理（式 3–5）。

## 核心机制（归纳）

### 策展导读要点

Motivated by this observation, we propose \textbf{AdaWAM}, a world action model with adaptive multimodal reasoning abilities. Experiments on both simulated and real-world embodied tasks show that AdaWAM substantially improves inference efficiency while outperforming state-of-the-art embodied policies.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 317/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2606.07089> |
| 子类 / 象限 | 记忆与长时序 · 高效推理与实时控制 · 联合视频动作建模 · Q3 · Dual-system × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.07089) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Dreaming when Necessary」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2606_07089_dreaming-when-necessary-advancing-world.md`](../../sources/papers/rcl_awesome_wam_2606_07089_dreaming-when-necessary-advancing-world.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.07089>
- [arXiv PDF](https://arxiv.org/pdf/2606.07089)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3.1–3.4 方法；§4 实验仅略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.07089)
