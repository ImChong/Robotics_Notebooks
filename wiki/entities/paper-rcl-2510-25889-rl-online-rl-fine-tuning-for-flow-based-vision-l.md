---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2026-12-07
arxiv: "2510.25889"
venue: "2025"
summary: "RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2510_25889_rl-online-rl-fine-tuning-for-flow-based.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/rlinf.md
original:
  - ../../sources/papers/rcl_awesome_wam_2510_25889_rl-online-rl-fine-tuning-for-flow-based.md
---

# π_RL

**π_RL: Online RL Fine-tuning for Flow-based Vision-Language-Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 266/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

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
    A["预训练 VLM / VLA"] --> B["SFT：在目标任务示范上微调"]
    B --> C["在线 RL 微调 πRL（π0 / π0.5 等 flow-based VLA）"]
    C --> D["难点：ODE 去噪确定性且无法探索，动作对数似然难算"]
    D --> E["Flow-Noise：可学习噪声网络，单层 MDP，对整条去噪序列联合对数似然"]
    D --> F["Flow-SDE：ODE 转等价 SDE 注入噪声，两层 MDP（内层去噪、外层环境），混合 ODE-SDE 采样缩短视野"]
    E --> G["PPO + GAE，动作块（chunk）作为一个宏步"]
    F --> G
    H["Critic 放置：π0 接在 action expert，π0.5 接在 VLM"] --> G
    G --> I["更新后的 flow-based VLA 策略（Flow-Noise 的噪声网络微调后丢弃）"]
```

图依据：论文 §1 / Fig.1（Pretraining → SFT → RL 范式）、§4.1 Flow-Noise、§4.2 Flow-SDE、§4.3 Policy Optimization / Fig.2–4。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 266/564 |
| 分组 | VLA |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2510.25889> |
| 子类 / 象限 | VLA后训练与数据增强 · 扩散与流匹配VLA · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.25889) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「π_RL」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 实验调用者
  participant S as run_embodiment.sh
  participant P as 具身训练入口
  participant L as 日志文件
  U->>S: 提供配置名和运行环境
  S->>P: 构造并执行训练命令
  P->>L: 写出运行日志
```

图覆盖 RLinf 的具身实验启动器。启动器选择配置文件与日志路径，算法细节由 Python 配置分派。

> 核对依据（2026-12-07）：[`RLinf/RLinf@c554a1a7`](https://github.com/RLinf/RLinf/tree/c554a1a7e8616b5070a3133a5823ea1713d607d9) 的 [`examples/embodiment/run_embodiment.sh`](https://github.com/RLinf/RLinf/blob/c554a1a7e8616b5070a3133a5823ea1713d607d9/examples/embodiment/run_embodiment.sh)。

## 常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

LIBERO 中 π0.5 从少样本 SFT 的 77.1% 到 Flow-Noise 的 98.3%。CALVIN scene D 的 π0.5 Flow-SDE 五连任务为 87.0%，与 ABC→D 的 79.1% 分属不同协议。GR00T N1.5 用 Flow-SDE 从 52.5% 升到 89.9%。

新任务类别的 MetaWorld ML45 未见稳定泛化改善，ManiSkill 语义 OOD 也较难。附录 C.1 最后一段称单条示范，和同节方法列出的 40 条 π0.5 示范不一致。

## 工程实践

分别记录 rollout、回报估计与策略更新。比较在线样本效率时固定起始权重和评估种子。

## 局限

在线微调所见的是已配好的环境和奖励，跨机器人或控制频率时需要重校动作与观察。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/rlinf.md)

- [`sources/papers/rcl_awesome_wam_2510_25889_rl-online-rl-fine-tuning-for-flow-based.md`](../../sources/papers/rcl_awesome_wam_2510_25889_rl-online-rl-fine-tuning-for-flow-based.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2510.25889>
- [arXiv PDF](https://arxiv.org/pdf/2510.25889)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Preliminary、§4 Methodology（4.1–4.3）、§5.1 Setup；§5.2 以后实验与附录未细读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2510.25889)
