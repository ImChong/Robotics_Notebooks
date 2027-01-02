---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.10363"
code: "https://github.com/Agentic-Intelligence-Lab/HiMem-WAM"
summary: "To address this, we present HiMem-WAM, a Hierarchical Memory-Gated WAM that integrates motion-centric latent actions, high-level skill latents, and boundary-triggered memory updates. Specifically, we develop a hierarchic"
original: ../../sources/papers/rcl_awesome_wam_2606_10363_himem-wam-hierarchical-memory-gated-worl.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_10363_himem-wam-hierarchical-memory-gated-worl.md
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
  - "Xiaoquan Sun"
  - "Ruijian Zhang"
  - "Chen Cao"
  - "Yihan Sun"
  - "Jiahui Chen"
  - "Zetian Xu"
  - "Bo Chen"
  - "Haijier Chen"
  - "Zhen Yang"
  - "Jiarun Zhu"
  - "Yijun Hong"
  - "JingZhe Xu"
  - "Jingrui Pang"
  - "Mingqi Yuan"
  - "Jiayu Chen"
---

# HiMem-WAM

**HiMem-WAM: Hierarchical Memory-Gated World Action Models for Robotic Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 240/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.10363v1 作者元数据](https://arxiv.org/abs/2606.10363v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

To address this, we present HiMem-WAM, a Hierarchical Memory-Gated WAM that integrates motion-centric latent actions, high-level skill latents, and boundary-triggered memory updates. Specifically, we develop a hierarchical latent action framework that jointly learns low-level motion and high-level skill latents, pro...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- To address this, we present HiMem-WAM, a Hierarchical Memory-Gated WAM that integrates motion-centric latent actions, high-level skill latents, and boundary-triggered memory updates. Specifically, we develop a hierarchical latent action framework that jointly learns low-level motion and high-level skill latents, pro...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["Stage I：低层潜动作 tokenizer"]
        A1["演示轨迹 / 无动作视频"] --> A2["DPFlow 多视角光流"]
        A2 --> A3["变分 tokenizer<br/>重建光流 + 弱对齐动作"]
        A3 --> A4["冻结，离线得到低层潜动作序列 Z^l"]
    end
    subgraph S2["Stage II：层次潜动作预训练"]
        A4 --> B1["动态分块：编码器 + 边界预测 + 段池化"]
        B1 --> B2["高层技能潜变量 Z^h 与技能边界"]
        B2 --> B3["预训练 planner 与 executor<br/>（无外部记忆）"]
    end
    subgraph S3["Stage III：记忆门控微调"]
        B3 --> C1["激活记忆模块<br/>在带动作演示上微调全策略"]
    end
    subgraph INF["推理（因果，无未来视频 / 光流生成）"]
        D1["RGB + 本体感觉 + 指令"] --> D2["状态编码 x_t"]
        D2 --> D3["读门：从记忆库 M_t 注意力检索"]
        D3 --> D4["Planner (Qwen3-VL-4B)<br/>预测技能 z^h 与边界分数"]
        D4 --> D5["Executor：展开为低层潜动作块"]
        D5 --> D6["Action decoder：动作块"]
        D4 --> D7{"写门 α_w > η ?"}
        D7 -- "是" --> D8["写入新记忆 token 到 M_t"]
        D8 -.-> D3
    end
    C1 -.-> INF
```

图依据：论文 §3 Method / Fig.1

## 核心机制（归纳）

### 策展导读要点

To address this, we present HiMem-WAM, a Hierarchical Memory-Gated WAM that integrates motion-centric latent actions, high-level skill latents, and boundary-triggered memory updates. Specifically, we develop a hierarchical latent action framework that jointly learns low-level motion and high-level skill latents, pro...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `Agentic-Intelligence-Lab/HiMem-WAM` 提供仿真训练与策略运行入口 `himem_wam/cli/infer_libero.py`、`himem_wam/evaluation/libero_runner.py` 与模块 `scripts/infer_libero.py`（检出类/函数 `LiberoEvalConfig, LiberoRunner, build_parser`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as himem_wam/cli/infer_libero.py
    participant ENV as himem_wam/evaluation/libero_runner.py
    participant POL as scripts/infer_libero.py
    participant SIM as torch
    CLI->>ENV: Parse args & initialize environment via build_parser
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via LiberoEvalConfig and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 240/564 |
| 分组 | VLA |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2606.10363> |
| 代码/项目 | <https://github.com/Agentic-Intelligence-Lab/HiMem-WAM> |
| 子类 / 象限 | 分层与双系统VLA · 潜动作预训练 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.10363) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「HiMem-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2606_10363_himem-wam-hierarchical-memory-gated-worl.md`](../../sources/papers/rcl_awesome_wam_2606_10363_himem-wam-hierarchical-memory-gated-worl.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.10363>
- [arXiv PDF](https://arxiv.org/pdf/2606.10363)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§3 Method（Eq.1-9、训练三阶段、推理）、§4 实验设定与结果略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.10363)
