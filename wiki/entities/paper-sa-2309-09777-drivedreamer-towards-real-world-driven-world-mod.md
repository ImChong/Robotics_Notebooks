---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm, awesome-world-action-models-rcl]
status: complete
updated: 2027-01-02
arxiv: "2309.09777"
venue: "arXiv 2023"
code: https://github.com/JeffWang987/DriveDreamer
summary: "Towards real-world-driven world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/sun_awesome_wm_2309_09777_drivedreamer-towards-real-world-driven-w.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/rcl_awesome_wam_ref_604316201f6ab37b2f9a_drivedreamer-towards-real-world-driven-w.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/sun_awesome_wm_2309_09777_drivedreamer-towards-real-world-driven-w.md
authors:
  - "Xiaofeng Wang"
  - "Zheng Zhu"
  - "Guan Huang"
  - "Xinze Chen"
  - "Jiagang Zhu"
  - "Jiwen Lu"
institutions: [tsinghua]
---

# DriveDreamer

**DriveDreamer: Towards Real-world-driven World Models for Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 419/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2309.09777v2 作者元数据](https://arxiv.org/abs/2309.09777v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2309.09777v2) 中明确匹配的已注册机构：Tsinghua University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Towards real-world-driven world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Towards real-world-driven world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["第一阶段: 训练 Auto-DM 理解结构化交通信息"]
        direction TB
        A1["Step 1: 单帧 HDMap + 3D box 条件<br/>单帧图像监督 (无 temporal attention)"] --> A2["Step 2: 多帧条件 + 视频监督<br/>加入 temporal attention"]
    end
    subgraph S2["第二阶段: 视频预测训练 (世界模型)"]
        direction TB
        I0["参考帧 I_0 + 初始 HDMap H_0 / 3D box B_0"] --> AF["ActionFormer<br/>自注意力 + 交叉注意力(驾驶动作) + GRU 迭代"]
        ACT["历史驾驶动作 A"] --> AF
        AF -->|"未来结构化条件 (特征级)"| DM["Auto-DM 扩散模型<br/>基于 Stable Diffusion v1.4"]
        TXT["文本提示 (天气/时间)"] --> DM
        DM --> VID["未来驾驶视频"]
        DM -->|"多尺度 UNet 特征"| AD["动作解码器"]
        ACT --> AD
        AD --> FA["未来驾驶动作"]
    end
    S1 -->|"预训练权重"| S2
```

图依据：论文 §3 概述 / Fig.2（两阶段训练）与 Fig.3、§3.1（Auto-DM Step 1/2）、§3.2 / Fig.5（ActionFormer）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 419/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2023 |
| 论文 | <https://arxiv.org/abs/2309.09777> |
| 代码/项目 | <https://github.com/JeffWang987/DriveDreamer> |

## 核心机制（归纳）

### 策展导读要点

Towards real-world-driven world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2309.09777) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DriveDreamer」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **两阶段配置与数据预处理**：官方仓（`JeffWang987/DriveDreamer @ da1ca92`）须先通过 `dreamer-datasets/dd_scripts/main.py` 将 nuScenes 转换为结构化数据集，再依次用 `dreamer-train/projects/launch.py` 运行阶段一单帧图像扩散（`drivedreamer-img_sd15_corners_hdmap_res448`）与阶段二 32 帧视频扩散（`drivedreamer-video_sd15_corners_hdmap_res448-f32`），并在视频配置中正确指定 `ckpt_2d`。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as dreamer-train/projects/launch.py
    participant ENV as ENV.init_paths & dreamer_train.launch_from_config
    participant Data as dreamer_datasets (nuscenes_converter / collators)
    participant Model as DriveDreamerTrainer / DriveDreamerTester (drivedreamer.py)

    Note over CLI,Model: 依据 JeffWang987/DriveDreamer @ da1ca92
    CLI->>ENV: 解析 --project_name DriveDreamer --config_name <img|video> --runners
    ENV->>Data: 加载 3D box / HDMap 条件与 nuScenes 时序切片
    Data-->>Model: 返回多视角图像与结构化交通条件张量
    Model->>Model: 阶段1 GroundingDownsampler/PositionNet + SD1.5 去噪，阶段2 时序视频扩散
    Model-->>CLI: DriveDreamerTester 导出可控驾驶视频与评测指标
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2309_09777_drivedreamer-towards-real-world-driven-w.md`](../../sources/papers/sun_awesome_wm_2309_09777_drivedreamer-towards-real-world-driven-w.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2309.09777>
- [`sources/papers/rcl_awesome_wam_ref_604316201f6ab37b2f9a_drivedreamer-towards-real-world-driven-w.md`](../../sources/papers/rcl_awesome_wam_ref_604316201f6ab37b2f9a_drivedreamer-towards-real-world-driven-w.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- [arXiv PDF](https://arxiv.org/pdf/2309.09777)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 DriveDreamer（3.1 第一阶段训练、3.2 第二阶段训练）、§4 实验设置；实验结果与附录略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2309.09777)
