---
type: entity
project_id: imed-multi-endoscope-dataset
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2027-01-02
arxiv: "2611.04755"
project: https://imed-challenge.github.io/
code: https://github.com/surgical-vision/imed
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../overview/hub-embodied-eval-benchmark.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
sources:
  - ../../sources/papers/imed_multi_endoscope_dataset_arxiv_2611_04755.md
  - ../../sources/repos/imed_multi_endoscope_dataset.md
  - ../../sources/sites/imed-multi-endoscope-dataset.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "iMED（arXiv:2611.04755）：用同步双内镜数据评估跨视角几何泛化，避免把沿单一路径的图像插值当成三维理解；覆盖不同组织与运动条件，适合手术视觉评测。"
original:
  - ../../sources/papers/next500-20261212-rank-262.md
authors:
  - "Sierra Bonilla"
  - "Fengyi Jiang"
  - "Chinedu Nwoye"
  - "Jingpei Lu"
  - "Kailey Reardon"
  - "Humphrey W. Chow"
  - "Francisco Vasconcelos"
  - "Sophia Bano"
  - "Adam Schmidt"
  - "Omid Mohareri"
institutions: [ucl]
---

# iMED（arXiv:2611.04755）

**iMED**（*iMED: A Multi-Endoscope Dataset for Surgical 3D Perception*，[arXiv:2611.04755](https://arxiv.org/abs/2611.04755)，[项目页](https://imed-challenge.github.io/)，[代码](https://github.com/surgical-vision/imed)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「评测、数据与基准」组。

> 署名核对（2027-01-02）：[arXiv:2611.04755v1 作者元数据](https://arxiv.org/abs/2611.04755v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2611.04755v1 同版本原文署名区](https://arxiv.org/html/2611.04755v1)，核对论文标题；明确匹配的已注册机构：University College London。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

**用同步双内镜数据评估跨视角几何泛化，避免把沿单一路径的图像插值当成三维理解；覆盖不同组织与运动条件，适合手术视觉评测。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| iMED | iMED: A Multi-Endoscope Dataset for Surgical 3D Perception | 本文方法 / 基准的简称 |
| 3D | 3D | 三维 |

## 工程实践

离体视频中的镜头是手引导而非手术机器人自主执行；视觉基准不能当临床性能或安全证明。

## 局限与风险

离体视频中的镜头是手引导而非手术机器人自主执行；视觉基准不能当临床性能或安全证明。

## 为什么重要

- 用独立内镜视角检验手术三维感知。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-04）。项目页（挑战赛站点）HTTP 200，未见 GitHub 链接。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.04755](https://arxiv.org/abs/2611.04755) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 用同步双内镜数据评估跨视角几何泛化，避免把沿单一路径的图像插值当成三维理解；覆盖不同组织与运动条件，适合手术视觉评测。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

### 方法流程图

```mermaid
flowchart TD
  COND["多样化组织与运动条件"] --> CAPT["同步双内镜多视角采集"]
  CAPT --> DATA["iMED 手术三维感知数据集"]
  DATA --> SPLIT["独立内镜视角测试 (避免单路径图像插值)"]
  SPLIT --> EVAL["跨视角几何泛化能力评测"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页（挑战赛站点）HTTP 200，未见 GitHub 链接。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**用独立内镜视角检验手术三维感知：用同步双内镜数据评估跨视角几何泛化，避免把沿单一路径的图像插值当成三维理解；覆盖不同组织与运动条件，适合手术视觉评测。**

1. 开源边界：**项目页未列 GitHub** — 项目页（挑战赛站点）HTTP 200，未见 GitHub 链接。
2. 核心机制：用同步双内镜数据评估跨视角几何泛化，避免把沿单一路径的图像插值当成三维理解；覆盖不同组织与运动条件，适合手术视觉评测。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)
- [具身评测基准选型闭环（知识链）](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [imed_multi_endoscope_dataset_arxiv_2611_04755.md](../../sources/papers/imed_multi_endoscope_dataset_arxiv_2611_04755.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.04755](https://arxiv.org/abs/2611.04755)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.04755)
- [项目页](https://imed-challenge.github.io/)
- [https://github.com/surgical-vision/imed](https://github.com/surgical-vision/imed)


## 一手证据核对：表 2–5 与文末局限

论文分别记录标签的生成来源，跨内窥镜新视角合成以在设备 2 训练、设备 1 测试为一类划分；姿态估计与匹配结果另表报告。

离体视频中的镜头是手引导而非手术机器人自主执行；视觉基准不能当临床性能或安全证明。

- [原文核对归档](../../sources/papers/next500-20261212-rank-262.md)。
