---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm, awesome-world-action-models-rcl]
status: complete
updated: 2027-01-02
arxiv: "2403.06845"
venue: "arXiv 2024"
code: https://drivedreamer2.github.io/
summary: "LLM-enhanced world models for diverse driving video generation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/sun_awesome_wm_2403_06845_drivedreamer-2-llm-enhanced-world-models.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/rcl_awesome_wam_ref_eb71134f4ab2c037bb71_drivedreamer-2-llm-enhanced-world-models.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/sun_awesome_wm_2403_06845_drivedreamer-2-llm-enhanced-world-models.md
authors:
  - "Guosheng Zhao"
  - "Xiaofeng Wang"
  - "Zheng Zhu"
  - "Xinze Chen"
  - "Guan Huang"
  - "Xiaoyi Bao"
  - "Xingang Wang"
institutions: [casia]
---

# DriveDreamer-2

**DriveDreamer-2: LLM-Enhanced World Models for Diverse Driving Video Generation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 417/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2403.06845v2 作者元数据](https://arxiv.org/abs/2403.06845v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2403.06845v2) 中明确匹配的已注册机构：Institute of Automation, Chinese Academy of Sciences。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

LLM-enhanced world models for diverse driving video generation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- LLM-enhanced world models for diverse driving video generation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
    Q["用户文本提示"]
    LLM["微调 LLM (GPT-3.5) + 轨迹生成函数库, 输出 Python 脚本"]
    TRAJ["智能体轨迹数组"]
    MAP["HDMap 生成器 (扩散模型, 以 BEV 轨迹图为条件)"]
    HD["BEV HDMap (车道边界/分隔线/人行横道)"]
    BOX["3D 框: 由轨迹导出并投影到图像平面"]
    UNI["UniMVM: 多视角拼成统一图像, 通过掩码 m 统一生成设定"]
    ENC["编码器: HDMap, 3D 框, 图像帧 -> y_H, y_B, y_I"]
    VID["多视角驾驶视频生成 (DriveDreamer 框架)"]
    Q --> LLM
    LLM --> TRAJ
    TRAJ --> MAP
    MAP --> HD
    TRAJ --> BOX
    HD --> ENC
    BOX --> ENC
    UNI --> VID
    ENC --> VID
```

图依据：论文 §3.1 Customized Traffic Simulation, §3.2 UniMVM / Fig.2, Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 417/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2403.06845> |
| 代码/项目 | <https://drivedreamer2.github.io/> |

## 核心机制（归纳）

### 策展导读要点

LLM-enhanced world models for diverse driving video generation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2403.06845) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DriveDreamer-2」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **清单/论文落地检查**：依据 `arXiv:2403.06845`，DriveDreamer-2 先利用微调 LLM 将文本描述翻译为前景目标轨迹，再以 HDMap 生成与统一多视角扩散（UniMVM）合成自定义驾驶视频；`code` 字段仅指向项目主页 `https://drivedreamer2.github.io/`，工程落地需对照原论文与项目页发布状态核实代码可用性。

## 源码运行时序图

> 不适用：本条目 `code` 字段为项目展示页 `https://drivedreamer2.github.io/`，尚未在本地挂载并核验独立可运行官方代码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2403_06845_drivedreamer-2-llm-enhanced-world-models.md`](../../sources/papers/sun_awesome_wm_2403_06845_drivedreamer-2-llm-enhanced-world-models.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2403.06845>
- [`sources/papers/rcl_awesome_wam_ref_eb71134f4ab2c037bb71_drivedreamer-2-llm-enhanced-world-models.md`](../../sources/papers/rcl_awesome_wam_ref_eb71134f4ab2c037bb71_drivedreamer-2-llm-enhanced-world-models.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- [arXiv PDF](https://arxiv.org/pdf/2403.06845)：已通读方法部分（实验与附录以略读为准）：§3 DriveDreamer-2 (3.1, 3.2)

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2403.06845)
