---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2506.19850"
venue: "arXiv 2025"
code: https://robertwyq.github.io/univla.github
summary: "Unified vision-language-action model."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_19850_univla-unified-vision-language-action-mo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/baaivision-univla.md
original:
  - ../../sources/papers/sun_awesome_wm_2506_19850_univla-unified-vision-language-action-mo.md
authors:
  - "Yuqi Wang"
  - "Xinghang Li"
  - "Wenxuan Wang"
  - "Junbo Zhang"
  - "Yingyan Li"
  - "Yuntao Chen"
  - "Xinlong Wang"
  - "Zhaoxiang Zhang"
institutions: [casia, baai]
---

# UniVLA: Unified Vision-Language-Action Model（arXiv:2506.19850）

**UniVLA: Unified Vision-Language-Action Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 209/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2506.19850v1 作者元数据](https://arxiv.org/abs/2506.19850v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2506.19850v1) 中明确匹配的已注册机构：CASIA、BAAI。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Unified vision-language-action model.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Unified vision-language-action model.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    VL["VL 对齐的预训练检查点\n（Emu3 第一阶段权重初始化）"] --> PT
    subgraph PT["阶段1：后训练 World Model（无需动作）"]
        direction TB
        P1["机器人视频数据 622K"] --> P2["序列 Sv = 指令 + 视觉观测序列\n仅对视觉 token 计算损失"]
    end
    PT --> FT
    subgraph FT["阶段2：微调 Policy Learning"]
        direction TB
        F1["序列 Sa = 指令 + 视觉/动作交错序列\n仅对动作 token 计算损失"]
    end
    LAN["语言指令\n（Emu3 tokenizer）"] --> SEQ["统一离散多模态序列 L\n共享词表 + boi/eoi/boa/eoa 边界 token"]
    IMG["视觉观测\n（VQ tokenizer）"] --> SEQ
    ACT["动作序列\n（DCT 变换 + FAST tokenizer）"] --> SEQ
    SEQ --> TR["自回归 Transformer\n（Emu3 架构，next-token 交叉熵）"]
    TR --> PT
    TR --> FT
    FT --> OUT["输出动作 token → 解码为动作块"]
```

图依据：论文 §3.1–3.2 / Fig.2、§4.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 209/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.19850> |
| 代码/项目 | <https://robertwyq.github.io/univla.github> |

## 核心机制（归纳）

### 策展导读要点

Unified vision-language-action model.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.19850) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「UniVLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **62 Joint WAM & Unified VLA-World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 训练调用者
  participant S as train_video_1node.sh
  participant R as torchrun
  participant P as UniVLA 预训练入口
  U->>S: 选择单机视频预训练
  S->>R: 传入分布式环境与数据配置
  R->>P: 启动多进程训练
```

图覆盖 BAAI Unified Vision-Language-Action Model 的单机视频预训练启动脚本。

> 核对依据（2026-12-07）：[`baaivision/UniVLA@a91ee5f2`](https://github.com/baaivision/UniVLA/tree/a91ee5f269d7ad46d46635ee6481d2eb655b4af9) 的 [`scripts/pretrain/train_video_1node.sh`](https://github.com/baaivision/UniVLA/blob/a91ee5f269d7ad46d46635ee6481d2eb655b4af9/scripts/pretrain/train_video_1node.sh)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

主实验 LIBERO 平均 95.5%，Long 为 94.0%。Table 4 在统一数据口径下，动作预测后训练使 LIBERO 从 48.5% 降至 43.9%，语言条件视频世界模型则升至 94.2%。NAVSIM 仅前视输入得到 81.7 PDMS。

主文和附录给出不同的后训练步数描述，复现需明确所对应的配置。ALOHA 附录给出采集与数据处理，不能将仿真成功率当作真机指标。

## 工程实践

分别记录视频预训练和动作微调配置。复现时从本页 BAAI 仓库定位权重与入口。

## 局限

共享词元建模依赖视频数据与目标控制域的覆盖程度。换机型时需检查动作编码及监督。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/baaivision-univla.md)

- [`sources/papers/sun_awesome_wm_2506_19850_univla-unified-vision-language-action-mo.md`](../../sources/papers/sun_awesome_wm_2506_19850_univla-unified-vision-language-action-mo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.19850>
- [arXiv PDF](https://arxiv.org/pdf/2506.19850)：已通读方法部分（实验与附录以略读为准）：§3.1–3.2 方法（含 Fig.2、式 1–2）、§4.1–4.2 数据集与实现细节

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.19850)
