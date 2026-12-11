---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2410.12822"
venue: "arXiv 2024"
code: https://github.com/microsoft/causica/tree/main/research_experiments/avid
summary: "Adapts video diffusion models to world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2410_12822_avid-adapting-video-diffusion-models-to.md
sources:
  - ../../sources/papers/sun_awesome_wm_2410_12822_avid-adapting-video-diffusion-models-to.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# AVID

**AVID: Adapting Video Diffusion Models to World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 154/571** 篇，分组 **51 General Interactive Frameworks**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Adapts video diffusion models to world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Adapts video diffusion models to world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D["动作标注视频数据集 D = {(x, a)}"] --> N["对视频 x 加噪得到 x_i（latent 模型则先 encoder 编码再加噪）"]
    N --> P["冻结的预训练 image-to-video 扩散模型 ε_pre（仅推理，不访问参数），输入 x_i、i、x_0"]
    P --> E1["噪声预测 ε_pre"]
    N --> U["adapter：3D UNet（3D 卷积 + 空间注意力 + 时间注意力）"]
    E1 --> U
    X0["初始图像 x_0 沿时间维重复 T 次"] --> U
    I["扩散步 i 的嵌入与逐帧动作 a 的嵌入，经 MLP 得到 scale / shift"] --> U
    U --> M["mask m（sigmoid，范围 0 到 1）"]
    U --> E2["adapter 噪声预测 ε_adapt"]
    E1 --> C["ε_final = ε_pre ⊙ m + ε_adapt ⊙ (1 − m)"]
    M --> C
    E2 --> C
    C --> L["标准去噪损失，仅更新 adapter 参数 θ_adapt"]
```

图依据：论文 §3.3 与 Fig.1、式 (5)–(6)。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 154/571 |
| 分组 | 51 General Interactive Frameworks |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2410.12822> |
| 代码/项目 | <https://github.com/microsoft/causica/tree/main/research_experiments/avid> |

## 核心机制（归纳）

### 策展导读要点

Adapts video diffusion models to world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2410.12822) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **51 General Interactive Frameworks** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AVID」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **51 General Interactive Frameworks**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`microsoft/causica@02837db`）：** 仓内含 317 个源码/配置条目，关键入口为 `research_experiments/avid/latent_diffusion/libs/dynamicrafter/lvdm/utils/eval.py`, `research_experiments/avid/latent_diffusion/libs/dynamicrafter/lvdm/utils/train.py`, `research_experiments/avid/latent_diffusion/libs/dynamicrafter/setup.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `microsoft/causica@02837db`（317 个源码/配置条目；入口文件：`research_experiments/avid/latent_diffusion/libs/dynamicrafter/lvdm/utils/eval.py`, `research_experiments/avid/latent_diffusion/libs/dynamicrafter/lvdm/utils/train.py`, `research_experiments/avid/latent_diffusion/libs/dynamicrafter/setup.py`, `research_experiments/avid/latent_diffusion/libs/octo/setup.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "research_experiments/avid/latent_diffusion/libs/dynamicrafter/lv"
    participant Runner as "research_experiments/avid/latent_diffusion/libs/dynamicrafter/lv"
    participant Repo as "microsoft/causica Core"
    User->>Entry: 启动执行（python research_experiments/avid/latent_diffusion/libs/dynamicrafter/lvdm/utils/train.py）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（research_experiments/avid/latent_diffusion/libs/dynamicrafter/lv）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `microsoft/causica`（commit `02837db`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2410_12822_avid-adapting-video-diffusion-models-to.md`](../../sources/papers/sun_awesome_wm_2410_12822_avid-adapting-video-diffusion-models-to.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2410.12822>
- [arXiv PDF](https://arxiv.org/pdf/2410.12822)：已通读方法部分（实验与附录以略读为准）：§3.1 问题设定、§3.2 朴素适配的局限、§3.3 AVID 适配器

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2410.12822)
