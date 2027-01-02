---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2506.08009"
venue: "arXiv 2025"
code: https://github.com/guandeh17/Self-Forcing
summary: "Bridges the train-test gap in autoregressive video diffusion via self-forcing."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2506_08009_self-forcing-bridging-the-train-test-gap.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_08009_self-forcing-bridging-the-train-test-gap.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
authors:
  - "Xun Huang"
  - "Zhengqi Li"
  - "Guande He"
  - "Mingyuan Zhou"
  - "Eli Shechtman"
---

# Self-Forcing

**Self-Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 087/571** 篇，分组 **42 Visual / Video World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2506.08009v2 作者元数据](https://arxiv.org/abs/2506.08009v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Bridges the train-test gap in autoregressive video diffusion via self-forcing.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Bridges the train-test gap in autoregressive video diffusion via self-forcing.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph TR["Self Forcing 训练（Algorithm 1）"]
        INIT["初始化空 KV 缓存；每次迭代随机采样去噪步 s ∈ [1, T]"] --> FR["逐帧 i = 1…N：从噪声 x(tT) 开始，少步扩散模型 Gθ 迭代去噪<br/>条件为 KV 缓存中自己生成的前序帧"]
        FR --> GR["仅第 s 步保留梯度（梯度截断）；<br/>其余步 no-grad，注入更低噪声继续"]
        GR --> KV["得到干净帧 x̂0 → 计算其 KV 嵌入写入缓存（与前帧梯度断开）"]
        KV --> FR
        KV --> VID["整段自生成视频 x(1:N)"]
        VID --> LOSS["视频级（holistic）分布匹配损失：DMD / SiD / GAN<br/>对齐生成视频分布与真实视频分布 → 更新 θ"]
    end
    subgraph INFR["推理（Algorithm 2）：滚动 KV 缓存"]
        GEN["逐帧去噪生成"] --> CACHE["缓存满 L 帧时先弹出最旧 KV，再追加新帧 KV<br/>无需重算 KV，可无限延长，复杂度 O(TL)"]
        CACHE --> GEN
    end
    TR --> INFR
    NOTE["训练时限制注意力窗口：末块去噪时不看首块，<br/>模拟滚动缓存下首帧已被丢弃的情形（缓解闪烁）"] -.-> TR
```

图依据：论文 §3.2–3.4 / Fig.2(c)、Fig.3(c)、Algorithm 1–2；§3.1 为 TF/DF 背景。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 087/571 |
| 分组 | 42 Visual / Video World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.08009> |
| 代码/项目 | <https://github.com/guandeh17/Self-Forcing> |

## 核心机制（归纳）

### 策展导读要点

Bridges the train-test gap in autoregressive video diffusion via self-forcing.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.08009) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **42 Visual / Video World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Self-Forcing」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **42 Visual / Video World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`guandeh17/Self-Forcing@33593df`）：** 仓内含 66 个源码/配置条目，关键入口为 `demo.py`, `inference.py`, `scripts/generate_ode_pairs.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `guandeh17/Self-Forcing@33593df`（66 个源码/配置条目；入口文件：`demo.py`, `inference.py`, `scripts/generate_ode_pairs.py`, `setup.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "train.py"
    participant Runner as "demo.py (initialize_vae_decoder, tensor_to_base64_frame, frame_s"
    participant Repo as "guandeh17/Self-Forcing Core"
    User->>Entry: 启动执行（python setup.py develop）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（demo.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `guandeh17/Self-Forcing`（commit `33593df`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_08009_self-forcing-bridging-the-train-test-gap.md`](../../sources/papers/sun_awesome_wm_2506_08009_self-forcing-bridging-the-train-test-gap.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.08009>
- [arXiv PDF](https://arxiv.org/pdf/2506.08009)：已通读方法部分（实验与附录以略读为准）：§3.1–3.4 方法（含 Algorithm 1–2）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.08009)
