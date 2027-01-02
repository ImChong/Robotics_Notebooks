---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2604.26694"
venue: "2026"
summary: "X-WAM adapts a pretrained video diffusion transformer to predict robot actions, future states and multi-view RGB-D observations together. A one-way depth branch adds geometric supervision, while asynchronous denoising re"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2604_26694_unified-4d-world-action-modeling-from-vi.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2604_26694_unified-4d-world-action-modeling-from-vi.md
authors:
  - "Jun Guo"
  - "Qiwei Li"
  - "Peiyan Li"
  - "Zilong Chen"
  - "Nan Sun"
  - "Yifei Su"
  - "Heyun Wang"
  - "Yuan Zhang"
  - "Xinghang Li"
  - "Huaping Liu"
institutions: [tsinghua, xiaomi-robotics, pku, casia]
---

# Unified 4D World Action Modeling from Video Priors with Asynchronous Denoising

**Unified 4D World Action Modeling from Video Priors with Asynchronous Denoising** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 506/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2604.26694v2 作者元数据](https://arxiv.org/abs/2604.26694v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2604.26694v2) 中明确匹配的已注册机构：Tsinghua University、Xiaomi Robotics、Peking University、CASIA。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

X-WAM adapts a pretrained video diffusion transformer to predict robot actions, future states and multi-view RGB-D observations together. A one-way depth branch adds geometric supervision, while asynchronous denoising releases actions before completing video generation. The paper reports strong simulated manipulatio...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- X-WAM adapts a pretrained video diffusion transformer to predict robot actions, future states and multi-view RGB-D observations together. A one-way depth branch adds geometric supervision, while asynchronous denoising releases actions before completing video generation. The paper reports strong simulated manipulatio...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
    IN["条件：语言指令、初始本体状态、多视角初始 RGB"] --> VAE["因果 VAE 编码 RGB；MLP 投影状态与动作"]
    VAE --> SEQ["统一去噪序列（RGB、状态、动作），双向全注意力，基于 Wan2.2-TI2V-5B DiT"]
    SEQ --> MAIN["主干 DiT blocks"]
    MAIN --> OUT["预测未来 RGB（H=8）、状态（H=8）、动作（K=32）"]
    SEQ --> DEP["深度分支：复制最后 M 个 block，单向 cross-attention 读取主干，回归逆深度"]
    DEP --> REC["多视角 RGB-D + 末端位姿推出腕部相机位姿，融合为 4D 重建"]
    OUT --> ANS["异步噪声采样 ANS：动作 Ta 步先去噪完成，视频继续到 TO 步"]
    ANS --> EXE["动作立即下发机器人执行"]
```

图依据：论文 §3.1-3.4 / Fig. 1、Fig. 2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 506/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2604.26694> |
| 子类 / 象限 | 联合视频动作建模 · 三维多视角建模 · Q1 · One Model × 联合预测 |

## 核心机制（归纳）

### 策展导读要点

X-WAM adapts a pretrained video diffusion transformer to predict robot actions, future states and multi-view RGB-D observations together. A one-way depth branch adds geometric supervision, while asynchronous denoising releases actions before completing video generation. The paper reports strong simulated manipulatio...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2604.26694) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Unified 4D World Action Modeling from Video Priors with Asynchronous Denoising」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **4D 异步去噪配置：** 融合几何点追踪/深度特征与异步动作预测头时，须结合 `arXiv:2604.26694` 原文核对时空对齐精度与异频采样步长。

## 源码运行时序图

不适用：本页为 RCL Awesome World-Action Models 清单论文索引节点（清单未绑定可运行代码仓）；方法细节以 `arXiv:2604.26694` 原文为准。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2604_26694_unified-4d-world-action-modeling-from-vi.md`](../../sources/papers/rcl_awesome_wam_2604_26694_unified-4d-world-action-modeling-from-vi.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2604.26694>
- [arXiv PDF](https://arxiv.org/pdf/2604.26694)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 方法（3.1-3.4）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2604.26694)
