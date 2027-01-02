---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.19531"
venue: "2026"
code: https://github.com/yuyangalin/ImageWAM
summary: "We propose ImageWAM, a simple WAM framework that repurposes pretrained image editing models for robot action prediction. ImageWAM outperforms standard VLA baselines and matching competitive WAMs without additional policy"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_19531_imagewam-do-world-action-models-really-n.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/yuyangalin-imagewam.md
  - ../../sources/papers/rcl-2606-19531-imagewam-do-world-action-models-really-need-vide_arxiv_2606_19531.md
original:
  - ../../sources/papers/rcl-2606-19531-imagewam-do-world-action-models-really-need-vide_arxiv_2606_19531.md
authors:
  - "Yuyang Zhang"
  - "Wenyao Zhang"
  - "Zekun Qi"
  - "He Zhang"
  - "Haitao Lin"
  - "Jingbo Zhang"
  - "Yao Mu"
  - "Xiaokang Yang"
  - "Wenjun Zeng"
  - "Xin Jin"
---

# ImageWAM

**ImageWAM: Do World Action Models Really Need Video Generation, or Just Image Editing?** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 388/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.19531v2 作者元数据](https://arxiv.org/abs/2606.19531v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We propose ImageWAM, a simple WAM framework that repurposes pretrained image editing models for robot action prediction. ImageWAM outperforms standard VLA baselines and matching competitive WAMs without additional policy pretraining across different simulator and real-world experiments.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We propose ImageWAM, a simple WAM framework that repurposes pretrained image editing models for robot action prediction. ImageWAM outperforms standard VLA baselines and matching competitive WAMs without additional policy pretraining across different simulator and real-world experiments.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  IN["当前观测 o_t + 任务指令 l"] --> LLM["冻结 LLM / VLM<br/>编码指令与视觉上下文"]
  IN --> VAE["冻结 VAE 编码器"]
  LLM --> EB["图像编辑骨干 (如 OmniGen2)<br/>扩散图像分支可训练"]
  VAE --> EB
  EB -->|"训练: 随机采样编辑去噪步 τ<br/>推理: 固定 τ* 只前向一步"| KV["逐层 KV cache C_edit<br/>(无需解码编辑图像)"]
  EB -.训练.-> IMG["预测终点未来帧 o_{t+H+1}<br/>图像损失 L_img"]
  KV -->|"联合注意力"| AE["Action Expert (可训练)<br/>以机器人状态 + 动作噪声去噪"]
  AE --> ACT["动作块 a_{t:t+H}<br/>流匹配损失 L_act"]
```

图依据：论文 §3.1–§3.4、Fig. 2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 388/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2606.19531> |
| 代码/项目 | <https://github.com/yuyangalin/ImageWAM> |
| 子类 / 象限 | 视觉规划与IDM · 高效推理与实时控制 · Q4 · Dual-system × IDM |

## 核心机制（归纳）

### 策展导读要点

We propose ImageWAM, a simple WAM framework that repurposes pretrained image editing models for robot action prediction. ImageWAM outperforms standard VLA baselines and matching competitive WAMs without additional policy pretraining across different simulator and real-world experiments.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.19531) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「ImageWAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

表 5 单卡 263 ms 应与同样只取单步缓存的 FastWAM 302 ms 一起比较。1081 ms 对应另一个显式视频基线。实机章节的试验总数和附录每任务次数表述不同，保留表 4 的逐任务比例。

[2606.19531v1 PDF](https://arxiv.org/pdf/2606.19531v1) 的§§3–4，LIBERO、RoboTwin 与实机结果。ImageWAM 用图像编辑预测任务相关未来状态，同时训练动作头。对照包含不同视觉骨干以及视频条件的 WAM。详见[原文归档](../../sources/papers/rcl-2606-19531-imagewam-do-world-action-models-really-need-vide_arxiv_2606_19531.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as FLUX.2 launcher
  participant D as 动作预处理
  participant T as 分布式训练
  participant E as LIBERO evaluator
  U->>D: 按数据配置准备动作相关输入
  U->>T: torchrun 启动指定模型配置
  T->>U: 保存检查点
  U->>E: 选择套件和对应检查点
  E->>E: 执行并记录 episode 结果
```

图覆盖公开的 FLUX.2 训练和 LIBERO 单环境验证。评估配置与检查点要来自相同模型分支。

> 核对依据（2026-12-08）：[`yuyangalin/ImageWAM@5d4a341e`](https://github.com/yuyangalin/ImageWAM/tree/5d4a341ed20a95cdb08f0293f3d44778b9a9e05a) 的 [`scripts/flux2/run_train_flux2_klein_imagewam.sh`](https://github.com/yuyangalin/ImageWAM/blob/5d4a341ed20a95cdb08f0293f3d44778b9a9e05a/scripts/flux2/run_train_flux2_klein_imagewam.sh)、[`experiments/libero/eval_libero_single.py`](https://github.com/yuyangalin/ImageWAM/blob/5d4a341ed20a95cdb08f0293f3d44778b9a9e05a/experiments/libero/eval_libero_single.py)。

## 工程实践

报告改动的预测时域和使用的模型族。仿真与实机不能仅按总成功率直接比较。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- [相关纵深路线](../../roadmap/depth-wam.md)
- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/rcl-2606-19531-imagewam-do-world-action-models-really-need-vide_arxiv_2606_19531.md)
- [官方实现及版本](../../sources/repos/yuyangalin-imagewam.md)
- [`sources/papers/rcl_awesome_wam_2606_19531_imagewam-do-world-action-models-really-n.md`](../../sources/papers/rcl_awesome_wam_2606_19531_imagewam-do-world-action-models-really-n.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.19531>
- [arXiv PDF](https://arxiv.org/pdf/2606.19531)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1–3.4）；§4 实验略读（设定与主结果）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.19531)
