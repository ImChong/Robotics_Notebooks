---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2607.04265"
code: https://github.com/YeanRoot/HALO-WA
summary: "We propose HALO-WA, a hybrid-attention latent-guided online reinforcement learning (RL) framework for WA models, which leverages latent features and action priors from the WA generation process through a lightweight acto"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2607_04265_halo-wa-hybrid-attention-latent-guided-o.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2607_04265_halo-wa-hybrid-attention-latent-guided-o.md
authors:
  - "Angen Ye"
  - "Weijie Ke"
  - "Xiaofeng Wang"
  - "Xinze Chen"
  - "Chaojun Ni"
  - "Guosheng Zhao"
  - "Boyuan Wang"
  - "Zheng Zhu"
  - "Junjie Xie"
  - "Dapeng Zhang"
institutions: [casia, ucas, tsinghua]
---

# HALO-WA

**HALO-WA: Hybrid-Attention Latent-Guided Online Reinforcement Learning for World-Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 379/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2607.04265v2 作者元数据](https://arxiv.org/abs/2607.04265v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2607.04265v2) 中明确匹配的已注册机构：Institute of Automation, Chinese Academy of Sciences、University of Chinese Academy of Sciences、Tsinghua University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

We propose HALO-WA, a hybrid-attention latent-guided online reinforcement learning (RL) framework for WA models, which leverages latent features and action priors from the WA generation process through a lightweight actor-critic adapter to enable fast online adaptation to real deployment errors.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We propose HALO-WA, a hybrid-attention latent-guided online reinforcement learning (RL) framework for WA models, which leverages latent features and action priors from the WA generation process through a lightweight actor-critic adapter to enable fast online adaptation to real deployment errors.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["多视角观测 o、机器人状态 s_r、任务指令 p"] --> B["冻结的 WA 模型 π_WA<br/>输出参考动作块（长度 H）+ 视觉 / 动作生成过程的潜特征 Z"]
    B --> C["RL 状态 s = (机器人状态, 前 C 个参考动作, Z)"]
    C --> D["查询侧 token：状态与参考动作<br/>潜记忆 token：由 Z 编码"]
    D --> E["Actor：自注意力 → 交叉注意力<br/>（查询读潜记忆）→ 精修动作块 a"]
    D --> F["Critic：加入候选动作，自注意力 → 交叉注意力<br/>→ 双 Q 头（TD3）"]
    E --> G["机器人执行<br/>人工干预时人类动作覆盖 Actor 输出"]
    G --> H["实际执行动作 + 奖励 + 下一状态<br/>存入回放缓冲区"]
    H --> I["TD3 在线更新：块级 TD 目标训练 Critic<br/>Actor 最大化 Q + BC 正则（λ_BC）"]
    I --> E
    I --> F
```

图依据：论文 §3.1–§3.3（Fig.2、式 1–7）、附录 7.8

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 379/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2607.04265> |
| 代码/项目 | <https://github.com/YeanRoot/HALO-WA> |
| 子类 / 象限 | 策略后训练与WM-RL · 泛化与动作对齐 · 四象限外 |

## 核心机制（归纳）

### 策展导读要点

We propose HALO-WA, a hybrid-attention latent-guided online reinforcement learning (RL) framework for WA models, which leverages latent features and action priors from the WA generation process through a lightweight actor-critic adapter to enable fast online adaptation to real deployment errors.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2607.04265) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「HALO-WA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **RLinf 包装层与工件拉取（`YeanRoot/HALO-WA @ 6110081`）**：实际在线 RL 训练源码位于 `rlinf/` 子目录，经 `scripts/download_artifacts.sh` 拉取外部资产后，分别由 `scripts/run_hammer.sh`、`scripts/run_bell.sh` 调用 `train_embodied_agent_gigawa.py` 启动。

## 源码运行时序图

以下对齐 `YeanRoot/HALO-WA @ 6110081`（`README.md` 与 `rlinf/`）的模型拉取及在线强化学习微调入口：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as 开发者 shell
    participant DL as scripts/download_artifacts.sh
    participant Sh as scripts/run_hammer.sh / run_bell.sh
    participant Tr as train_embodied_agent_gigawa.py (rlinf/)

    CLI->>DL: 配置环境后下载基础模型与世界模型构件
    CLI->>Sh: 选择任务脚本 (支持 runner.resume_dir 断点续训)
    Sh->>Tr: 初始化混合注意力潜空间引导 RLinf 分布式训练循环
    Tr-->>Sh: 在线采集交互 rollout、更新动作策略并定期落盘检查点
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2607_04265_halo-wa-hybrid-attention-latent-guided-o.md`](../../sources/papers/rcl_awesome_wam_2607_04265_halo-wa-hybrid-attention-latent-guided-o.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.04265>
- [arXiv PDF](https://arxiv.org/pdf/2607.04265)：已通读方法部分（实验与附录以略读为准）：摘要、§3 方法（3.1–3.3）、附录 7.8 Actor-Critic Adapter 架构；其余章节未细读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.04265)
