---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2606.08737"
venue: "arXiv 2026"
summary: "Unified Tactile-World Action Model jointly modeling actions, future visual observations, and tactile dynamics; contact-gated visuotactile fusion and contact-aware attention bias; improves action accuracy by 31.7%."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2606_08737_dream-tac-a-unified-tactile-world-action.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
original: ../../sources/papers/sun_awesome_touch_2606_08737_dream-tac-a-unified-tactile-world-action.md
authors:
  - "Yunfan Lou"
  - "Yifan Ye"
  - "Yankai Fu"
  - "Jun Cen"
  - "Xiaowei Chi"
  - "Yaoxu Lyu"
  - "Peidong Jia"
  - "Sirui Han"
  - "Zhihe Lu"
  - "Shanghang Zhang"
---

# Dream-Tac

**Dream-Tac: A Unified Tactile World Action Model for Contact-Rich Robot Manipulation** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 055/065** 篇，分组 **Tactile World Action Models WAM**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.08737v1 作者元数据](https://arxiv.org/abs/2606.08737v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Unified Tactile-World Action Model jointly modeling actions, future visual observations, and tactile dynamics; contact-gated visuotactile fusion and contact-aware attention bias; improves action accuracy by 31.7%.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Unified Tactile-World Action Model jointly modeling actions, future visual observations, and tactile dynamics; contact-gated visuotactile fusion and contact-aware attention bias; improves action accuracy by 31.7%.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    L["语言指令 l"] --> T5["预训练 T5 文本编码器"]
    O["当前视觉观测 o"] --> VAE["预训练视频 VAE 编码"]
    X["当前触觉图像 x（左 / 右）"] --> VAE
    S["机器人状态与 action chunk"] --> PAD["填充为 latent-frame tokens 注入"]
    VAE --> LAT["统一 latent 序列：视觉 + 触觉 + 状态 + 动作 token"]
    PAD --> LAT
    LAT --> DIT["N 个 DiT 块：联合去噪（含 Contact-Aware Self Attention）"]
    T5 -->|"cross-attention"| DIT
    X --> GATE["相邻帧触觉平均绝对差 → 取左右最大 → sigmoid 得 contact gate g_t"]
    GATE -->|"缩放 tactile 注意力 logit 偏置"| DIT
    DIT --> OUT1["未来视觉 v"]
    DIT --> OUT2["未来触觉 x"]
    DIT --> OUT3["动作 a（action chunk）"]
```

图依据：论文 §3.2 Dream-Tac Architecture、§3.3 Contact-Aware Self Attention、§3.4 / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 055/065 |
| 分组 | Tactile World Action Models WAM |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.08737> |

## 核心机制（归纳）

### 策展导读要点

Unified Tactile-World Action Model jointly modeling actions, future visual observations, and tactile dynamics; contact-gated visuotactile fusion and contact-aware attention bias; improves action accuracy by 31.7%.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.08737) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **Tactile World Action Models WAM** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Dream-Tac」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Tactile World Action Models WAM**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 官方仓基于 Cosmos-Policy 构建触觉世界动作模型，配置位于 `cosmos_policy/config/config_v2.py`（含 `franka_cut_banana` 等带触觉/无触觉消融配置），推理脚本入口在 `cosmos_policy/_src/predict2/action/inference/inference.py`。

## 源码运行时序图

以下时序基于 `LYFCLOUDFAN/Dream-Tac @ 14bab51` 的 `README.md`、`cosmos_policy/config/config_v2.py` 与 `cosmos_policy/_src/predict2/action/inference/inference.py` 整理：

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant Cfg as cosmos_policy/config/config_v2.py
    participant Train as cosmos_policy/_src/imaginaire/trainer.py
    participant Inf as cosmos_policy/_src/predict2/action/inference/inference.py
    participant Env as Franka/ALOHA/LIBERO 评测环境

    Dev->>Cfg: 选择带触觉模态或 no_tactile 消融配置
    Dev->>Train: 调用联合训练器预测未来视觉、未来触觉与动作块
    Dev->>Inf: 加载训练检查点执行开环/策略评估
    Env-->>Inf: 提供当前视觉观测、触觉信号与本体状态
    Inf-->>Env: 解码并输出后续多步控制动作
```

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_touch_2606_08737_dream-tac-a-unified-tactile-world-action.md`](../../sources/papers/sun_awesome_touch_2606_08737_dream-tac-a-unified-tactile-world-action.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2606.08737>
- [arXiv PDF](https://arxiv.org/pdf/2606.08737)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1 问题形式化、3.2 架构、3.3 CASA、3.4 训练目标、3.5 效率设计开头）；§4 实验略读

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2606.08737)
