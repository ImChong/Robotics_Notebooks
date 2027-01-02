---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.00793"
code: https://github.com/Autumn1337/DynamicWAM
summary: "We propose DynamicWAM, a compact WAM for dynamic object manipulation with dual-path motion conditioning. On DOMINO, DynamicWAM achieves a 38.2% success rate and a 53.2 manipulation score, outperforming all evaluated base"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_00793_dynamicwam-dual-path-motion-conditioning.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2608_00793_dynamicwam-dual-path-motion-conditioning.md
authors:
  - "Yunfan Lou"
  - "Hewen Gao"
  - "Xiyu Zhu"
  - "Zhuoran Qiao"
  - "Xuan Han"
  - "Yifan Yang"
  - "Yifan Ye"
  - "Boxian Yao"
  - "Zhibo Pang"
---

# DynamicWAM

**DynamicWAM: Dual-Path Motion Conditioning for World-Action Models in Dynamic Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 334/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.00793v2 作者元数据](https://arxiv.org/abs/2608.00793v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We propose DynamicWAM, a compact WAM for dynamic object manipulation with dual-path motion conditioning. On DOMINO, DynamicWAM achieves a 38.2% success rate and a 53.2 manipulation score, outperforming all evaluated baselines.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We propose DynamicWAM, a compact WAM for dynamic object manipulation with dual-path motion conditioning. On DOMINO, DynamicWAM achieves a 38.2% success rate and a 53.2 manipulation score, outperforming all evaluated baselines.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  OBS["历史帧（K=4 个区间）"] --> OF["Farnebäck 稠密光流<br/>前后向一致性检查，屏蔽不可靠流"]
  OF --> RF["渲染流图 R_k<br/>方向 → 色相，幅值 → 强度"]
  OF --> KD["12 维运动学描述子 m_k<br/>位移 / 速度 / 加速度 / 区间时长"]
  RF --> VAE["冻结视频 VAE<br/>与当前观测 O(t) 一并编码"]
  KD --> MLP["两层 MLP → 运动学 token e_1..e_K"]
  VAE --> JA["World-Action 骨干：层级联合注意力<br/>视频专家（Wan2.2-TI2V-5B 蒸馏）"]
  MLP --> AX["动作专家<br/>状态 · 带噪动作 · 运动学 token"]
  AX <--> JA
  JA --> OUT["动作 chunk A(t)（Ha=16）<br/>联合 flow matching 训练"]
```

图依据：论文 §3.1–3.3 / Fig.2–3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 334/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.00793> |
| 代码/项目 | <https://github.com/Autumn1337/DynamicWAM> |
| 子类 / 象限 | 高效推理与实时控制 · 联合视频动作建模 · 泛化与动作对齐 · Q3 · Dual-system × 联合预测 |

## 核心机制（归纳）

### 策展导读要点

We propose DynamicWAM, a compact WAM for dynamic object manipulation with dual-path motion conditioning. On DOMINO, DynamicWAM achieves a 38.2% success rate and a 53.2 manipulation score, outperforming all evaluated baselines.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.00793) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DynamicWAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **阶段化训练与配置注入**：官方仓库（`Autumn1337/DynamicWAM @ db91c4f`）通过 `scripts/train.py` 分发 `stage1_pca`、`stage1`、`stage2`、`stage3` 四阶段，未传 `--config` 时默认挂载 `configs/absolute_motion_v2.yaml`；数据准备需先执行 `scripts/precompute_language.py` 与 `scripts/precompute_motion.py`。
- **DOMINO Level 1 可断点评测**：`scripts/eval_domino.py` 调用 `run_domino_level1_suite.py`，内置多卡任务聚合校验（`valid_task_aggregate`）与同步部署流适配器（`deploy_policy_sync_flow.py`），适合长时间 35 任务套组恢复执行。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as scripts/precompute_*.py / train.py / eval_domino.py
    participant Prep as dynamicwam.training.data / prepare_stage1_pca
    participant Trainer as run_video_action_training
    participant Model as CompactWan / DistillHeads + VideoActionObjective
    participant Eval as run_domino_level1_suite & ciwam.adapters.domino

    Note over CLI,Eval: 依据 Autumn1337/DynamicWAM @ db91c4f（MIT）
    CLI->>Prep: 预处理（language / absolute motion / pack_dataset / stage1_pca）
    Prep-->>Trainer: 返回打包训练分片与 Stage-1 PCA 基
    CLI->>Trainer: train.py <stage1|stage2|stage3> --config absolute_motion_v2.yaml
    Trainer->>Model: 前向双路径运动条件化与蒸馏/联合视频动作损失
    Model-->>Trainer: 返回 checkpoint 供 stage1->stage2->stage3 递进
    CLI->>Eval: eval_domino.py 启动 35 任务 DOMINO Level 1 评测
    Eval->>Model: 通过 ciwam.wam.policy 与 deploy_policy_sync_flow 推理动作块
    Eval-->>CLI: 写入每任务 JSON 聚合结果
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2608_00793_dynamicwam-dual-path-motion-conditioning.md`](../../sources/papers/rcl_awesome_wam_2608_00793_dynamicwam-dual-path-motion-conditioning.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.00793>
- [arXiv PDF](https://arxiv.org/pdf/2608.00793)：已通读方法部分（实验与附录以略读为准）：3 Method（World-Action Backbone、Dual-Path Motion Conditioning、Joint Training Objective）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.00793)
