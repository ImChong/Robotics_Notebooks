---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2507.08800"
venue: "arXiv 2025"
code: https://github.com/yuntian-group/neural-os
summary: "Towards simulating operating systems via neural generative models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2507_08800_neural-os-towards-simulating-operating-s.md
sources:
  - ../../sources/papers/sun_awesome_wm_2507_08800_neural-os-towards-simulating-operating-s.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Neural-OS

**Neural-OS: Towards Simulating Operating Systems via Neural Generative Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 506/571** 篇，分组 **83 GUI / Computer-Use Agents**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Towards simulating operating systems via neural generative models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Towards simulating operating systems via neural generative models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph INF["推理：每个时间步 t"]
        A["用户输入 a_t：光标坐标、鼠标点击、键盘按键"] --> E["分别嵌入后拼接 embed(a_t)"]
        E --> LL["下层 LSTM<br/>输入还包含上一步上层输出 U(t-1)"]
        PF["上一帧潜变量 x(t-1)"] --> ATT["多头注意力<br/>以下层输出为 query，对上一帧做 attend"]
        LL --> ATT
        LL --> MG["残差合并：C_t = L_t + W_o c_t"]
        ATT --> MG
        MG --> UL["上层 LSTM → U_t（反馈给下一步下层 LSTM）"]
        A --> GM["光标位置高斯空间图 M_t"]
        LL --> RC["渲染上下文 R_t = concat(L_t, U_t, M_t)"]
        UL --> RC
        GM --> RC
        RC --> UN["扩散渲染器（UNet，潜空间）<br/>噪声潜变量与 R_t 拼接，预测干净帧"]
        UN --> DEC["自编码器解码为像素帧"]
    end
    subgraph TR["多阶段训练"]
        S1["1 RNN 预训练（MSE 预测潜帧）"] --> S2["2 联合训练 RNN + 渲染器（扩散损失）"]
        S2 --> S3["3 Scheduled Sampling<br/>以小概率把上一输入帧替换为模型生成帧"]
        S3 --> S4["4 上下文长度扩展"]
    end
```

图依据：论文 §2 生成式建模、§3 NeuralOS Architecture / Fig.2、§4 Multi-Stage Training / Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 506/571 |
| 分组 | 83 GUI / Computer-Use Agents |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2507.08800> |
| 代码/项目 | <https://github.com/yuntian-group/neural-os> |

## 核心机制（归纳）

### 策展导读要点

Towards simulating operating systems via neural generative models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2507.08800) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **83 GUI / Computer-Use Agents** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Neural-OS」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **83 GUI / Computer-Use Agents**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`yuntian-group/neural-os@59639b6`）：** 仓内含 221 个源码/配置条目，关键入口为 `autoencoder/main.py`, `autoencoder/main_kl.py`, `autoencoder/main_kl_512_384.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `yuntian-group/neural-os@59639b6`（221 个源码/配置条目；入口文件：`autoencoder/main.py`, `autoencoder/main_kl.py`, `autoencoder/main_kl_512_384.py`, `autoencoder/main_kl_512_384_mar10_keyboard.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "autoencoder/run_kl.sh"
    participant Runner as "autoencoder/main_kl.py (parse_args)"
    participant Repo as "yuntian-group/neural-os Core"
    User->>Entry: 启动执行（python synthetic_script.py）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（autoencoder/main_kl.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `yuntian-group/neural-os`（commit `59639b6`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2507_08800_neural-os-towards-simulating-operating-s.md`](../../sources/papers/sun_awesome_wm_2507_08800_neural-os-towards-simulating-operating-s.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2507.08800>
- [arXiv PDF](https://arxiv.org/pdf/2507.08800)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 OS 界面生成式建模、§3 架构、§4 多阶段训练、§5 数据收集（开头）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2507.08800)
