---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2601.04061"
venue: "2026"
code: https://github.com/LinShan-Bin/OpenCLAP
summary: "RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2601_04061_clap-contrastive-latent-action-pretraini.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/linshan-bin-openclap.md
  - ../../sources/papers/rcl-2601-04061-clap-contrastive-latent-action-pretraining-for-l_arxiv_2601_04061.md
original:
  - ../../sources/papers/rcl-2601-04061-clap-contrastive-latent-action-pretraining-for-l_arxiv_2601_04061.md
authors:
  - "Chubin Zhang"
  - "Jianan Wang"
  - "Zifeng Gao"
  - "Yue Su"
  - "Tianru Dai"
  - "Cai Zhou"
  - "Jiwen Lu"
  - "Yansong Tang"
---

# CLAP

**CLAP: Contrastive Latent Action Pretraining for Learning Vision-Language-Action Models from Human Videos** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 230/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2601.04061v2 作者元数据](https://arxiv.org/abs/2601.04061v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    ACT["机器人动作轨迹 a_t:t+H-1"] --> AV["Act-VAE（VQ-VAE）：编码、量化为动作 token 码本 C_act"]
    AV -->|"冻结 E_act 与 C_act"| VD
    subgraph VD["VD-VAE：跨模态动力学对齐"]
        direction TB
        TR["视频转移 o_t → o_t+H（机器人 + 人类视频）"] --> INV["冻结视觉骨干特征 + 逆动力学编码器"]
        INV --> ZA["动作相关潜变量 z_v,a：用 C_act 量化"]
        INV --> ZI["动作无关潜变量 z_v,i：用环境码本 C_env 量化，L1 稀疏"]
        ZA --> FWD["前向解码器重建 f_t+H"]
        ZI --> FWD
        ZA -->|"SigLIP 对比损失"| POS["正样本：机器人用 E_act(a)；人类视频用 EMA 教师伪标签"]
    end
    VD --> PSEUDO["人类视频伪动作 token ẑ_a"]
    ACT --> GT["机器人动作 token z_a"]
    PSEUDO --> NTP
    GT --> NTP
    NTP["CLAP-NTP：VLM 以 next-token prediction 输出 子任务 + 动作 token"] --> POST
    subgraph POST["后训练"]
        direction TB
        RF["CLAP-RF：DiT rectified-flow 动作头，经 KV cache cross-attention 读取 NTP 表征"]
        KM["Knowledge Matching：与冻结参考 NTP 做 KL 约束"]
        KM --> RF
    end
    POST --> OUT["连续动作 chunk（双臂 14 维）"]
```

图依据：论文 §III-B/C/D/E（Fig.3 CLAP 流程、Fig.4 Knowledge Matching、Algorithm 1–4）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 230/564 |
| 分组 | VLA |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2601.04061> |
| 代码/项目 | <https://github.com/LinShan-Bin/OpenCLAP> |
| 子类 / 象限 | 潜动作预训练 · 自回归VLA · 扩散与流匹配VLA · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2601.04061) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CLAP」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

表 III 各组 20 次，加入人类视频后陌生花束任务的选错目标从 8 次减到 0 次，仍有 9 次放置失败。表 VIII 的单 H100、单张 224×224 输入下，RF 和 NTP 延迟分别为 70.1 ms 与 382.0 ms。

[2601.04061v2 PDF](https://arxiv.org/pdf/2601.04061v2) 的§§III–VI，算法 2、4，表 I–III。ActVAE 先在机器人轨迹上学习有动作语义的词表，视觉动态编码再对比对齐人类视频；连续动作可经 rectified flow 的展布恢复。详见[原文归档](../../sources/papers/rcl-2601-04061-clap-contrastive-latent-action-pretraining-for-l_arxiv_2601_04061.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as run_stage1.sh
  participant T as clap.main_clap
  participant D as 数据批次
  participant M as DINO_CLAP
  U->>T: 按 YAML 启动 Lightning fit
  T->>D: 取机器人训练批
  D->>M: 预处理动作与视觉观测
  M->>T: 返回 training_step loss
  T->>M: 优化并保存权重
```

图对应 OpenCLAP 阶段一。后续阶段应载入前序训练的权重。

> 核对依据（2026-12-08）：[`LinShan-Bin/OpenCLAP@48830138`](https://github.com/LinShan-Bin/OpenCLAP/tree/48830138f1bf6435362f4dc30e80c99c409087f5) 的 [`clap/scripts/run_stage1.sh`](https://github.com/LinShan-Bin/OpenCLAP/blob/48830138f1bf6435362f4dc30e80c99c409087f5/clap/scripts/run_stage1.sh)、[`clap/model_clap.py`](https://github.com/LinShan-Bin/OpenCLAP/blob/48830138f1bf6435362f4dc30e80c99c409087f5/clap/model_clap.py)。

## 工程实践

比较自回归与连续动作版本时保留动作词表、阶段检查点和真实干扰设置。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/rcl-2601-04061-clap-contrastive-latent-action-pretraining-for-l_arxiv_2601_04061.md)
- [官方实现及版本](../../sources/repos/linshan-bin-openclap.md)
- [`sources/papers/rcl_awesome_wam_2601_04061_clap-contrastive-latent-action-pretraini.md`](../../sources/papers/rcl_awesome_wam_2601_04061_clap-contrastive-latent-action-pretraini.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2601.04061>
- [arXiv PDF](https://arxiv.org/pdf/2601.04061)：已通读方法部分（实验与附录以略读为准）：§I–§III（问题设定、Act-VAE、VD-VAE、CLAP-NTP、CLAP-RF 与 KM、后训练流程）；§IV 起的训练细节与实验略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2601.04061)
