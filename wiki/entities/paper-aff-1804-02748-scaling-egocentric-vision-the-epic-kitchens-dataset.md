---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2027-01-02
project_id: aff-scaling-egocentric-vision-the-epic-kitchens-dataset
arxiv: "1804.02748"
venue: "ECCV 2018"
code: https://github.com/epic-kitchens/epic-kitchens-download-scripts
project: https://epic-kitchens.github.io/
original:
  - ../../sources/papers/aff-1804-02748-epic-kitchens_arxiv_1804_02748.md
  - ../../sources/repos/epic-kitchens-download-scripts.md
summary: "ECCV 2018 大规模原生厨房第一视角数据集 EPIC-KITCHENS：32 名受试者 55 小时视频、39,596 动作片段与 454,255 物体框，划分 Seen(S1)/Unseen(S2) 评测基准。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
sources:
  - ../../sources/papers/affordance_awesome_scaling-egocentric-vision-the-epic-kitchens-dataset.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
  - ../../sources/papers/aff-1804-02748-epic-kitchens_arxiv_1804_02748.md
  - ../../sources/repos/epic-kitchens-download-scripts.md
authors:
  - "Dima Damen"
  - "Hazel Doughty"
  - "Giovanni Maria Farinella"
  - "Sanja Fidler"
  - "Antonino Furnari"
  - "Evangelos Kazakos"
  - "Davide Moltisanti"
  - "Jonathan Munro"
  - "Toby Perrett"
  - "Will Price"
  - "Michael Wray"
---

# EPIC-KITCHENS

**Scaling egocentric vision: The epic-kitchens dataset**（ECCV 2018）收录于 [Awesome-Affordance-Learning](https://github.com/hq-King/Awesome-Affordance-Learning)，属于具身 AI affordance 学习综述的配套论文清单。本页是 **清单索引**：给出它在综述分类里的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:1804.02748v2 作者元数据](https://arxiv.org/abs/1804.02748v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Scaling egocentric vision: The epic-kitchens dataset——在清单中归入 **Datasets / Benchmarks（Data Modality: video）**（清单未附方法摘要；方法流程见「流程总览」，贡献概括以原文为准）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Affordance | Action possibility (Gibson) | 环境/物体对 agent 提供的可交互机会 |
| HOI | Human-Object Interaction | 人–物交互，常作 affordance 监督来源 |
| VLM | Vision-Language Model | 视觉–语言模型，用于 affordance 推理与接地 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 综述把 affordance 学习拆成感知、推理、引导动作三段（见 [综述实体页](../entities/paper-affordance-learning-embodied-ai-survey.md)），本条目是其中一段的代表文献之一。
- 可顺着 [技术地图](../overview/affordance-awesome-technology-map.md) 的同分组条目横向阅读同方向工作。

## 流程总览

```mermaid
flowchart TD
  A["3.1 数据采集\n32 名参与者头戴 GoPro\n在自家厨房连续记录 3 天"] --> B["参与者事后观看自己的视频并口述旁白\n(英语或母语)"]
  B --> C["AMT 人工转写旁白\n+ YouTube 自动字幕对齐工具得到时间戳"]
  C --> D["3.2 动作片段标注\nAMT 每个 HIT 由 4 人标注起止时间\n按 IoU 一致性取最终片段"]
  C --> E["3.3 活动物体框标注\n对旁白名词在动作前后 2 秒内的帧\nAMT 3 人标注, 选一致性最高者"]
  C --> F["3.4 动词/名词归类\n取首个动词与名词, 人工/半自动聚类\n得到 125 个动词类与 331 个名词类"]
  D --> G["3.5 质量检查\n随机抽 300 个样本人工核对"]
  E --> G
  F --> G
```

图依据：论文 §3（Dataset Collection and Annotation，§3.1–3.5）；本图为数据集采集与标注流程，论文未提出识别模型

## 核心信息

| 字段 | 内容 |
|------|------|
| 出处 | ECCV 2018 |
| 方法名（清单标注） | EPIC-KITCHENS |
| 分组 1 | Datasets / Benchmarks · Data Modality: video |
| 论文 | <https://arxiv.org/abs/1804.02748> |

## 核心机制（归纳）

数据集采用「无剧本原生环境拍摄 + 参与者事后即时语音旁白 + AMT 四人一致性起止时间与物体框标注」四步管线，避免实验室摆拍偏差；通过词干归并得到 **125 个动词类与 331 个名词类**，共 **39,596** 个动作片段与 **454,255** 个物体边界框（55 小时 / 1,150 万帧）。

## 评测与指标

- **测试划分（Table 4）**：区分 **Seen Kitchens (S1)**（28 个已见厨房，8,069 动作片段）与 **Unseen Kitchens (S2)**（4 个完全未见受试者厨房，2,939 动作片段），用于检验跨环境泛化能力。
- **物体检测基线（Table 5）**：Faster R-CNN 在 `IoU > 0.5` 下的全类 mAP 在 S1 为 **35.41%**（高频类如 `tap` 73.04%、`pan` 70.63%，而 `few-shot` 类别仅 **20.72%**）。

## 原文核对

通读 `arXiv:1804.02748v2` 正文 §1–§5 与 Table 1–5。[原文归档](../../sources/papers/aff-1804-02748-epic-kitchens_arxiv_1804_02748.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor User as 用户 CLI
  participant DL as epic_downloader.py (EpicDownloader)
  participant CSV as data/splits & md5/errata CSV
  participant Mirror as data.bris.ac.uk 数据镜像
  User->>DL: 传入 --rgb-frames / --flow-frames / --videos 与 --output-path
  DL->>CSV: parse_splits()、load_md5()、load_errata()
  DL->>Mirror: 按 S1/S2 与 EPIC-55/100 清单下载 tar/mp4 分块
  DL->>DL: 逐文件计算 MD5 校验并输出本地 EPIC-KITCHENS 目录
```

> 核对依据（2026-12-10）：[`epic-kitchens/epic-kitchens-download-scripts@4f11fb2b`](https://github.com/epic-kitchens/epic-kitchens-download-scripts/tree/4f11fb2b579833f360c3c7bb917bf1e24a9787b5) · [`epic_downloader.py`](https://github.com/epic-kitchens/epic-kitchens-download-scripts/blob/4f11fb2b579833f360c3c7bb917bf1e24a9787b5/epic_downloader.py)。

## 工程实践

- 下载大规模视频/帧特征时优先使用 `epic_downloader.py` 的校验与勘误过滤选项，并区分 **EPIC-KITCHENS-55**（本页 `1804.02748`）与后续扩充的 **EPIC-KITCHENS-100**。
- 将该语料用于机器人第一视角预训练或 affordance 抽取时，应按 S1/S2 切分对齐跨场景评估口径。

## 与其他工作对比

- 本页不做与具体基线的数值对比；同分组横向对照见 [技术地图](../overview/affordance-awesome-technology-map.md)。
- 与后续扩展版 [EPIC-KITCHENS-100](./painode-089-epickitchens100.md)（100 小时）及 [Ego4D](./paper-ego4d.md) 构成第一视角视频预训练谱系。

## 结论

**EPIC-KITCHENS 用「原生厨房无剧本采集 + 参与者事后旁白」打破了小规模摆拍数据集的天花板，确立了第一视角人–物交互与 affordance 研究的 S1/S2 评测范式。**

- **划分 S1 与 S2 是检验环境泛化的核心设计**：同一模型在未见厨房（S2）往往显著掉点，不能只看 S1 指标。
- **长尾物体（few-shot）仍是主要瓶颈**：即便在 45 万框规模下，低频工具/食材检测（20.72 mAP）仍远落后高频类（38.81 mAP）。
- **下游机器人迁移需注意域差**：人类手部高速运动模糊与厨房第一视角遮挡较重，直接提取接触轨迹需配合相机运动补偿。

## 局限与风险

1. 标注基于受试者口述旁白对齐，存在时间边界模糊与部分无旁白动作漏标。
2. 数据集仅含人类日常操作视频，不包含机器人本体动作与力矩标签，用于策略学习需经重定向或自监督表征提取。

## 关联页面

- [Affordance 学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [manipulation.md](../tasks/manipulation.md)、[imitation-learning.md](../methods/imitation-learning.md)

## 参考来源

- [`sources/papers/affordance_awesome_scaling-egocentric-vision-the-epic-kitchens-dataset.md`](../../sources/papers/affordance_awesome_scaling-egocentric-vision-the-epic-kitchens-dataset.md) — 本条目策展摘录
- [`sources/papers/affordance_awesome_catalog.md`](../../sources/papers/affordance_awesome_catalog.md) — 列表总表
- [`sources/repos/awesome-affordance-learning.md`](../../sources/repos/awesome-affordance-learning.md)
- 论文：<https://arxiv.org/abs/1804.02748>
- [arXiv PDF](https://arxiv.org/pdf/1804.02748)：已通读方法部分（实验与附录以略读为准）：§3.1–3.5 数据采集与标注流程；§4 挑战任务与基线以略读为准

## 推荐继续阅读

- [Awesome-Affordance-Learning 仓库](https://github.com/hq-King/Awesome-Affordance-Learning)
- [原文](https://arxiv.org/abs/1804.02748)
