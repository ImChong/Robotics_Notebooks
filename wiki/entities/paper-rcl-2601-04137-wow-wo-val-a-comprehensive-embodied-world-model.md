---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2601.04137"
venue: "2026"
summary: "WoW-World-Eval tests whether instruction-conditioned robot videos are visually convincing, task-correct, physically plausible and usable for action extraction. Its 609-sample benchmark combines automated metrics, human j"
original: ../../sources/papers/rcl_awesome_wam_2601_04137_wow-wo-val-a-comprehensive-embodied-worl.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2601_04137_wow-wo-val-a-comprehensive-embodied-worl.md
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
  - "Chun-Kai Fan"
  - "Xiaowei Chi"
  - "Xiaozhu Ju"
  - "Hao Li"
  - "Yong Bao"
  - "Yu-Kai Wang"
  - "Lizhang Chen"
  - "Zhiyuan Jiang"
  - "Kuangzhi Ge"
  - "Ying Li"
  - "Weishi Mi"
  - "Qingpo Wuwu"
  - "Peidong Jia"
  - "Yulin Luo"
  - "Kevin Zhang"
  - "Zhiyuan Qin"
  - "Yong Dai"
  - "Sirui Han"
  - "Yike Guo"
  - "Shanghang Zhang"
  - "Jian Tang"
institutions: [pku, x-humanoid, hkust]
---

# Wow, wo, val! A Comprehensive Embodied World Model Evaluation Turing Test

**Wow, wo, val! A Comprehensive Embodied World Model Evaluation Turing Test** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 062/564** 篇，分组 **Benchmarks & simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2601.04137v1 作者元数据](https://arxiv.org/abs/2601.04137v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2601.04137v1 同版本原文署名区](https://arxiv.org/html/2601.04137v1)，核对论文标题；明确匹配的已注册机构：Peking University、Beijing Innovation Center of Humanoid Robotics、Hong Kong University of Science and Technology。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

WoW-World-Eval tests whether instruction-conditioned robot videos are visually convincing, task-correct, physically plausible and usable for action extraction. Its 609-sample benchmark combines automated metrics, human judgments and a separate GC-IDM robot-execution test. Hailuo leads the reported aggregate video sc...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- WoW-World-Eval tests whether instruction-conditioned robot videos are visually convincing, task-correct, physically plausible and usable for action extraction. Its 609-sample benchmark combines automated metrics, human judgments and a separate GC-IDM robot-execution test. Hailuo leads the reported aggregate video sc...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph CUR["数据构建（半自动，Fig.2 左）"]
        direction TB
        SRC["开源机器人数据（RoboMIND、DROID）+ 自有轨迹 + AI 生成 OOD 样本"] --> GPT["GPT-4o 按五大能力维度打分：大规模过滤与粗分类"]
        GPT --> HUM["人工专家核验全部样本"]
        HUM --> ANN["标注员选初始帧并标注关键点"]
        ANN --> ENT["基准条目：指令 + 初始图 + GT 视频 + 关键点，共 609 条"]
    end
    ENT --> GEN["被评世界模型：图像 + 文本 → 视频（I2V）"]
    GEN --> M1["视觉保真：PSNR / SSIM / DINO / DreamSim / FVD"]
    GEN --> M2["指令对齐：GPT-4o 的 Caption / Sequence Match / Execution Quality 分"]
    GEN --> M3["物理一致：区域一致性、轨迹 MED/DTW/Fréchet、微调 Qwen-2.5-VL 打分"]
    GEN --> M4["规划：DAG 节点正确率 + 任务完成度"]
    M1 --> AGG["映射到 0-100 并按组加权平均得总分"]
    M2 --> AGG
    M3 --> AGG
    M4 --> AGG
    GEN -.->|"Interactive Execution：GC-IDM 把生成视频转成机器人动作"| EXE["真机执行检验"]
```

图依据：论文 §3.1–3.4 / Fig.2（本文为基准论文，此图为其自述的数据构建与评测流程，非模型架构）

## 核心机制（归纳）

### 策展导读要点

WoW-World-Eval tests whether instruction-conditioned robot videos are visually convincing, task-correct, physically plausible and usable for action extraction. Its 609-sample benchmark combines automated metrics, human judgments and a separate GC-IDM robot-execution test. Hailuo leads the reported aggregate video sc...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 062/564 |
| 分组 | Benchmarks & simulators |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2601.04137> |
| 子类 / 象限 | 世界模型评测基准 · 评测协议与诊断 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2601.04137) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Benchmarks & simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Wow, wo, val! A Comprehensive Embodied World Model Evaluation Turing Test」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2601_04137_wow-wo-val-a-comprehensive-embodied-worl.md`](../../sources/papers/rcl_awesome_wam_2601_04137_wow-wo-val-a-comprehensive-embodied-worl.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2601.04137>
- [arXiv PDF](https://arxiv.org/pdf/2601.04137)：已通读方法部分（实验与附录以略读为准）：§1、§3（五大评测维度、数据构建、评测指标、总分聚合）；§4 实验与附录略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2601.04137)
