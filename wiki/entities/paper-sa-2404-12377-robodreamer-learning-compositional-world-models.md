---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2404.12377"
venue: "arXiv 2024"
code: https://github.com/rainbow979/robodreamer
summary: "Learns compositional world models for robot imagination."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2404_12377_robodreamer-learning-compositional-world.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2404_12377_robodreamer-learning-compositional-world.md
authors:
  - "Siyuan Zhou"
  - "Yilun Du"
  - "Jiaben Chen"
  - "Yandong Li"
  - "Dit-Yan Yeung"
  - "Chuang Gan"
---

# RoboDreamer

**RoboDreamer: Learning Compositional World Models for Robot Imagination** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 327/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2404.12377v1 作者元数据](https://arxiv.org/abs/2404.12377v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Learns compositional world models for robot imagination.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Learns compositional world models for robot imagination.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    L["语言指令，如 pick orange from bottom drawer and place on counter"] --> P["文本解析器：预训练 parser + 规则，拆为动词短语与介词短语"]
    P --> C["组件 l1 ... lN：动作 / 空间关系"]
    M["可选多模态条件：目标图像、目标草图"] --> D
    C --> D["组合扩散模型：每个组件各一路分数 ε_θ(τ_t, t | l_i)"]
    D --> AVG["分数合成（组件分数平均/加权）去噪"]
    AVG --> V["生成视频计划 τ = x1 ... xH"]
    V --> ID["逆动力学模型：相邻两帧 x_t、x_t+1 推断动作"]
    ID --> EX["依次执行动作"]
    EX -->|"闭环：定期重新生成视频计划"| L
```

图依据：论文 §2.1-§2.2、§3.1-§3.3 / Fig.2、Fig.3、Algorithm 1-2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 327/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2404.12377> |
| 代码/项目 | <https://github.com/rainbow979/robodreamer> |

## 核心机制（归纳）

### 策展导读要点

Learns compositional world models for robot imagination.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2404.12377) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「RoboDreamer」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **组合文本解析与 DDP 训练配置**：官方仓（`rainbow979/robodreamer @ 62aeebc`）通过 `train_rtx.py`（依赖 `LOCAL_RANK`/`WORLD_SIZE` 环境变量，默认 `--image_size 64 --H 8 --skip 8`）训练 `GoalGaussianDiffusion` 与 `Unet` 组合视频扩散模型；多模态组合条件解析需先用 `datasets_rtx.py` 对齐语言与边界框/分割等辅助条件。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Script as bash_slurm.sh / train_rtx.py
    participant Data as datasets_rtx.py & T5/CLIP TextEncoder
    participant Diff as goal_diffusion_rtx.py (GoalGaussianDiffusion + Trainer)
    participant Net as unet.py (Unet) & validation.py

    Note over Script,Net: 依据 rainbow979/robodreamer @ 62aeebc
    Script->>Data: init_config(save_id) 初始化 DDP 并读取 RT-X 视频帧与多条件标签
    Data-->>Diff: 传入语言拆分短语、BBox/掩码条件与目标帧序列
    Diff->>Net: 组合条件去噪预测未来机器人操作视频帧
    Net-->>Script: Trainer 周期性保存样本并通过 validation.py 检验框条件对齐
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2404_12377_robodreamer-learning-compositional-world.md`](../../sources/papers/sun_awesome_wm_2404_12377_robodreamer-learning-compositional-world.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2404.12377>
- [arXiv PDF](https://arxiv.org/pdf/2404.12377)：已通读方法部分（§2 背景、§3.1 Text Parser、§3.2 Compositional Generation、§3.3 多模态组合）与 Fig.2、Fig.3、Algorithm 1/2；实验与附录以略读为准

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2404.12377)
