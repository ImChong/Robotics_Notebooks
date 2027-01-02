---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2506.09113"
venue: "2025"
summary: "RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。"
original: ../../sources/papers/rcl_awesome_wam_2506_09113_seedance-1-0-exploring-the-boundaries-of.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2506_09113_seedance-1-0-exploring-the-boundaries-of.md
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
  - "Yu Gao"
  - "Haoyuan Guo"
  - "Tuyen Hoang"
  - "Weilin Huang"
  - "Lu Jiang"
  - "Fangyuan Kong"
  - "Huixia Li"
  - "Jiashi Li"
  - "Liang Li"
  - "Xiaojie Li"
  - "Xunsong Li"
  - "Yifu Li"
  - "Shanchuan Lin"
  - "Zhijie Lin"
  - "Jiawei Liu"
  - "Shu Liu"
  - "Xiaonan Nie"
  - "Zhiwu Qing"
  - "Yuxi Ren"
  - "Li Sun"
  - "Zhi Tian"
  - "Rui Wang"
  - "Sen Wang"
  - "Guoqiang Wei"
  - "Guohong Wu"
  - "Jie Wu"
  - "Ruiqi Xia"
  - "Fei Xiao"
  - "Xuefeng Xiao"
  - "Jiangqiao Yan"
  - "Ceyuan Yang"
  - "Jianchao Yang"
  - "Runkai Yang"
  - "Tao Yang"
  - "Yihang Yang"
  - "Zilyu Ye"
  - "Xuejiao Zeng"
  - "Yan Zeng"
  - "Heng Zhang"
  - "Yang Zhao"
  - "Xiaozheng Zheng"
  - "Peihao Zhu"
  - "Jiaxin Zou"
  - "Feilong Zuo"
---

# Seedance 1.0

**Seedance 1.0: Exploring the Boundaries of Video Generation Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 087/564** 篇，分组 **Components of WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2506.09113v2 作者元数据](https://arxiv.org/abs/2506.09113v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph DATA["数据（§3）"]
        RAW["多源原始视频 → 合规预筛"] --> CUR["多阶段清洗：时序切分、叠加物矫正、语义去重、质量与安全过滤、分布再平衡"]
        CUR --> CAP["视频稠密描述（captioning）"] --> ENC["VAE 编码 + 文本嵌入离线打包"]
    end
    ENC --> PT
    subgraph TRN["基座模型训练（§4）"]
        PT["预训练：flow matching；256px 图像 → 视频逐步提升分辨率/帧率；I2V 占比 20%"] --> CT["Continue Training：I2V 占比提至 40%，精选高美学/高动态数据"]
        CT --> SFT["SFT：人工精选数据，多个子集模型合并（model merging）"]
        SFT --> RLHF["RLHF：基础/运动/美学三类奖励模型，直接最大化奖励"]
    end
    subgraph ARCH["模型结构（§2）"]
        VAE["时间因果 VAE（压缩比 4×16×16, C=48）"] --> DIT["MMDiT 扩散 Transformer：解耦空间层/时间层，Multishot MM-RoPE"]
        LLM["LLM 文本编码器"] --> DIT
    end
    ARCH -.-> TRN
    subgraph INF["推理（§2.3, §2.4, §5）"]
        UP["用户提示 → Prompt Engineering（Qwen2.5-14B，SFT + DPO）改写为稠密描述"] --> BASE["基座 DiT 生成 480p 视频"]
        BASE --> REF["扩散精修器（Refiner）→ 720p / 1080p"]
        REF --> OUT["输出视频"]
    end
    RLHF --> BASE
    RLHF --> RRL["对精修器同样做 RLHF（以低分辨率 latent 为条件）"] --> REF
    DIST["加速：TSCD + RayFlow 分数蒸馏 + 对抗训练；瘦 VAE 解码器；量化/稀疏/并行"] -.-> INF
```

图依据：论文 §2.1–2.4（模型设计）、§3.1–3.2（数据，Fig.3）、§4.1–4.4（训练，Fig.5）、§5（推理优化）。

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 087/564 |
| 分组 | Components of WAMs |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2506.09113> |
| 子类 / 象限 | Video & world prediction backbones · 视频生成Backbone · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.09113) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Components of WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Seedance 1.0」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Components of WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2506_09113_seedance-1-0-exploring-the-boundaries-of.md`](../../sources/papers/rcl_awesome_wam_2506_09113_seedance-1-0-exploring-the-boundaries-of.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2506.09113>
- [arXiv PDF](https://arxiv.org/pdf/2506.09113)：已通读方法部分（实验与附录以略读为准）：§2 模型设计、§3.1 数据预处理（图 3）、§4 模型训练、§5 推理优化（§3.2–3.3 captioning 与工程基础设施、§6 训练基础设施、§7 评测仅略读）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2506.09113)
