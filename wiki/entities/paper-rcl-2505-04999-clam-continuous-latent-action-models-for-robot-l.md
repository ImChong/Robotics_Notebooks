---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2505.04999"
venue: "IEEE/RSJ International Conference on Intelligent Robots and Systems 2026 (arXiv"
summary: "CLAM learns continuous action codes from robot observation transitions, grounds them with limited action-labeled data, then imitates expert videos in that latent space. Deployment uses a policy and action decoder; future"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2505_04999_clam-continuous-latent-action-models-for.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/clamrobot-clam-code.md
original:
  - ../../sources/papers/rcl_awesome_wam_2505_04999_clam-continuous-latent-action-models-for.md
authors:
  - "Anthony Liang"
  - "Pavel Czempin"
  - "Matthew M. Hong"
  - "Yutai Zhou"
  - "Jingzhen Wang"
  - "Erdem Biyik"
  - "Stephen Tu"
---

# CLAM

**CLAM: Continuous Latent Action Models for Robot Learning from Unlabeled Demonstrations** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 197/564** 篇，分组 **Related resources**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2505.04999v2 作者元数据](https://arxiv.org/abs/2505.04999v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

CLAM learns continuous action codes from robot observation transitions, grounds them with limited action-labeled data, then imitates expert videos in that latent space. Deployment uses a policy and action decoder; future-observation prediction serves training. Its strongest evidence concerns action-label scarcity wi...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- CLAM learns continuous action codes from robot observation transitions, grounds them with limited action-labeled data, then imitates expert videos in that latent space. Deployment uses a policy and action decoder; future-observation prediction serves training. Its strongest evidence concerns action-label scarcity wi...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["无动作标签观测数据 D_unlabeled + 少量带标签数据 D_labeled"] --> B["阶段 1：训练 Latent Action Model"]
    B --> C["连续 latent IDM f_phi(z_t | o_t-H…o_t, o_t+1)"]
    C --> D["latent FDM g_psi 重建 o_t+1（L_recon：MSE）"]
    A --> E["latent action decoder p_omega(a_t | z_t)，用 D_labeled 联合训练（不依赖观测）"]
    C --> E
    D --> F["L_CLAM = L_recon + beta · L_action-decoder"]
    E --> F
    F --> G["阶段 2：用 IDM 给无标签专家演示标注 latent action"]
    G --> H["模仿学习训练 latent 策略 pi_theta(z_t | o_t)，MSE"]
    H --> I["推理：策略输出 z_t，action decoder 解码为环境动作 a_t"]
```

图依据：论文 §IV-A/B / Fig.1、Algorithm 2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 197/564 |
| 分组 | Related resources |
| 出处 | IEEE/RSJ International Conference on Intelligent Robots and Systems 2026 (arXiv journal reference) |
| 论文 | <https://arxiv.org/abs/2505.04999> |
| 子类 / 象限 | Latent-action & representation methods · 不适用 |

## 核心机制（归纳）

### 策展导读要点

CLAM learns continuous action codes from robot observation transitions, grounds them with limited action-labeled data, then imitates expert videos in that latent space. Deployment uses a policy and action decoder; future-observation prediction serves training. Its strongest evidence concerns action-label scarcity wi...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2505.04999) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Related resources** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CLAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Related resources**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 训练调用者
  participant M as clam main.py
  participant H as Hydra
  participant T as trainer_to_cls
  U->>M: 传入学习配置与环境名
  M->>H: 解析训练参数及覆盖项
  M->>T: 按配置选择训练器
  M->>T: 构造训练器并调用 train
```

图选用作者发布的 CLAM Hydra 训练入口。行为克隆和联合动作解码使用不同配置。

> 核对依据（2026-12-07）：[`clamrobot/clam_code@1b2a462f`](https://github.com/clamrobot/clam_code/tree/1b2a462f98fda880d689d7e018d9fa2f2f840f4f) 的 [`README.md`](https://github.com/clamrobot/clam_code/blob/1b2a462f98fda880d689d7e018d9fa2f2f840f4f/README.md)、[`clam/main.py`](https://github.com/clamrobot/clam_code/blob/1b2a462f98fda880d689d7e018d9fa2f2f840f4f/clam/main.py)。

## 常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 原文中的评测结果

论文 v2 把无标签视频、带动作标签的 play 数据、去除动作标签的专家示范分开。MetaWorld 消融由离散潜动作的 16% 到连续潜动作的 23%，再加联合动作解码训练达到 74%。实机 WidowX 的四个任务采用成功或部分成功的计分规则，和仿真任务成功率应分别解读。

## 工程实践

对齐帧步长及动作解码数据，分别记录无动作标签机器人视频和有动作标签的 play 数据所用的样本。

## 局限

论文实验在同一机器人具身内移除专家轨迹的动作标签。人类视频或跨具身迁移属于后续研究问题。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/clamrobot-clam-code.md)

- [`sources/papers/rcl_awesome_wam_2505_04999_clam-continuous-latent-action-models-for.md`](../../sources/papers/rcl_awesome_wam_2505_04999_clam-continuous-latent-action-models-for.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2505.04999>
- [arXiv PDF](https://arxiv.org/pdf/2505.04999)：已通读方法部分（实验与附录以略读为准）：§IV 方法（IV-A latent action 模型训练、IV-B latent 策略训练，含 Fig.1、Algorithm 2）；§V 实验设置与结果（略读）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2505.04999)
