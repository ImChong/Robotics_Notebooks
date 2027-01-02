---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2607.02501"
code: "https://github.com/SEU-PAISys/Embodied.cpp"
summary: "We present Embodied..cpp, a portable C++ inference runtime for embodied models. Overall, Embodied..cpp achieves 1.05x-2.70x inference speedups and 7\\%-77\\% lower VRAM relative to Python baselines, while maintaining near"
original: ../../sources/papers/rcl_awesome_wam_2607_02501_embodied-cpp-a-portable-inference-runtim.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2607_02501_embodied-cpp-a-portable-inference-runtim.md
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
  - "Ling Xu"
  - "Borui Li"
  - "Hao Wu"
  - "Chuyu Han"
  - "Xiangyu Li"
  - "Mohan Hua"
  - "Shiqi Jiang"
  - "Ting Cao"
  - "Chuanyou Li"
  - "Sheng Zhong"
  - "Shuai Wang"
---

# Embodied.cpp

**Embodied.cpp: A Portable Inference Runtime of Embodied AI Models on Heterogeneous Robots** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 204/564** 篇，分组 **Related resources**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.02501v3 作者元数据](https://arxiv.org/abs/2607.02501v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We present Embodied..cpp, a portable C++ inference runtime for embodied models. Overall, Embodied..cpp achieves 1.05x-2.70x inference speedups and 7\%-77\% lower VRAM relative to Python baselines, while maintaining near-baseline success for most configurations.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We present Embodied..cpp, a portable C++ inference runtime for embodied models. Overall, Embodied..cpp achieves 1.05x-2.70x inference speedups and 7\%-77\% lower VRAM relative to Python baselines, while maintaining near-baseline success for most configurations.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["传感器：相机 / 力 / 触觉 / IMU<br/>数据集：LIBERO / DROID / BridgeData / RT-X"] --> B["输入适配器 Input Adapters<br/>统一的类型化具身接口"]
    B --> C["序列构建器 Sequence Builders"]
    C --> D["骨干执行 Backbone Execution<br/>VLA / WAM / 未来变体共享的执行区"]
    D --> E["头插件 Head Plugins<br/>未来预测 / 动作专家 / 最终动作生成"]
    E --> F["部署适配器 Deployment Adapters<br/>（输出适配器，仿真 / 真机）"]
    F --> G["仿真器 / 真实机器人软件栈"]
    H["模块化多速率执行<br/>解耦调度与运行时状态"] -.-> D
    I["延迟优先 batch-1 异构硬件执行<br/>CPU / GPU / NPU 后端"] -.-> D
    J["具身 AI 内核仓库<br/>可复用算子与模型专用内核"] -.-> D
```

图依据：论文 §3.2 / Fig.2 与摘要（五层结构：input adapters / sequence builders / backbone execution / head plugins / deployment adapters）；层间顺序为按层名与 Fig.2 左到右的推断，论文正文对 sequence builders 无细述

## 核心机制（归纳）

### 策展导读要点

We present Embodied..cpp, a portable C++ inference runtime for embodied models. Overall, Embodied..cpp achieves 1.05x-2.70x inference speedups and 7\%-77\% lower VRAM relative to Python baselines, while maintaining near-baseline success for most configurations.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `SEU-PAISys/Embodied.cpp` 提供模型推理/评测/部署入口 `eval/run_robotwin_hy_vla_client.sh`、`eval/client/run_robolab_eval.py` 与 `eval/client/run_robotwin_eval.py`（代码检出 `shared_arguments, main`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as eval/run_robotwin_hy_vla_client.sh
    participant SRV as eval/client/run_robolab_eval.py
    participant MOD as eval/client/run_robotwin_eval.py
    participant ROB as numpy
    CLI->>SRV: Start policy runner via shared_arguments
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model main
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 204/564 |
| 分组 | Related resources |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2607.02501> |
| 代码/项目 | <https://github.com/SEU-PAISys/Embodied.cpp> |
| 子类 / 象限 | 综述与技术资源 · 训练优化与蒸馏 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.02501) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Related resources** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Embodied.cpp」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Related resources**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2607_02501_embodied-cpp-a-portable-inference-runtim.md`](../../sources/papers/rcl_awesome_wam_2607_02501_embodied-cpp-a-portable-inference-runtim.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.02501>
- [arXiv PDF](https://arxiv.org/pdf/2607.02501)：已通读方法部分（实验与附录以略读为准）：摘要、§3 项目概览（3.1–3.2，含 Fig.2）；其余章节未细读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.02501)
