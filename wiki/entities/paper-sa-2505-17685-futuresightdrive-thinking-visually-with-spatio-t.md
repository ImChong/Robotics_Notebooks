---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2505.17685"
venue: "arXiv 2025"
code: https://github.com/MIV-XJTU/FSDrive
summary: "Thinking visually with spatio-temporal CoT for autonomous driving."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2505_17685_futuresightdrive-thinking-visually-with.md
sources:
  - ../../sources/papers/sun_awesome_wm_2505_17685_futuresightdrive-thinking-visually-with.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# FutureSightDrive

**FutureSightDrive: Thinking Visually with Spatio-Temporal CoT for Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 432/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Thinking visually with spatio-temporal CoT for autonomous driving.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Thinking visually with spatio-temporal CoT for autonomous driving.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  I["环绕视角图像 + 任务指令（可选导航命令 / 自车状态）"] --> M["MLLM（词表扩展 VQ-VAE 图像 token，结构不改）"]
  M --> Q["时空 CoT：单帧统一预测未来<br/>红色车道线 + 3D 检测框（空间）+ 未来帧（时间）"]
  Q --> P["同一 MLLM 作逆动力学：结合当前观测与时空 CoT 逐点自回归输出轨迹 W_t"]
  subgraph S1["阶段 1：统一预训练"]
    U["VQA 理解任务"]
    G["未来帧生成：先车道线 Q_l，再 3D 框 Q_d，后未来帧 Q_f（渐进式由易到难）"]
  end
  subgraph S2["阶段 2：监督微调"]
    F["场景理解 + 轨迹规划联合训练（时空 CoT 作中间推理步骤）"]
  end
  S1 --> S2
  S2 -.-> M
```

图依据：论文 §3.2 / §3.3 / §3.4（Fig.2 FSDrive 总览）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 432/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2505.17685> |
| 代码/项目 | <https://github.com/MIV-XJTU/FSDrive> |

## 核心机制（归纳）

### 策展导读要点

Thinking visually with spatio-temporal CoT for autonomous driving.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.17685) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「FutureSightDrive」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`MIV-XJTU/FSDrive@7e95702`）：** 仓内含 193 个源码/配置条目，关键入口为 `LLaMA-Factory/examples/extras/fsdp_qlora/train.sh`, `LLaMA-Factory/scripts/api_example/test_image.py`, `LLaMA-Factory/scripts/api_example/test_toolcall.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `MIV-XJTU/FSDrive@7e95702`（193 个源码/配置条目；入口文件：`LLaMA-Factory/examples/extras/fsdp_qlora/train.sh`, `LLaMA-Factory/scripts/api_example/test_image.py`, `LLaMA-Factory/scripts/api_example/test_toolcall.py`, `LLaMA-Factory/setup.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "LLaMA-Factory/examples/extras/fsdp_qlora/train.sh"
    participant Runner as "LLaMA-Factory/scripts/api_example/test_image.py (main)"
    participant Repo as "MIV-XJTU/FSDrive Core"
    User->>Entry: 启动执行（bash git clone https://github.com/MIV-XJTU/FSDrive.git && cd FSD）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（LLaMA-Factory/scripts/api_example/test_image.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `MIV-XJTU/FSDrive`（commit `7e95702`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2505_17685_futuresightdrive-thinking-visually-with.md`](../../sources/papers/sun_awesome_wm_2505_17685_futuresightdrive-thinking-visually-with.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2505.17685>
- [arXiv PDF](https://arxiv.org/pdf/2505.17685)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Method（3.1–3.4）、§4 Experiments（略读）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2505.17685)
