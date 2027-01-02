---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.04404"
code: https://github.com/hustvl/FasterWAM
summary: "Specifically, we propose SparseMoT to replace ubiquitous layer-wise fusion with selective video-action interaction at a compact subset of network stages, and Interval KV-Fusion to aggregate multi-depth future representat"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_04404_faster-wam-efficient-inference-time-futu.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2608_04404_faster-wam-efficient-inference-time-futu.md
authors:
  - "Weiheng Zhao"
  - "Haoyi Jiang"
  - "Xin Shi"
  - "Liu Liu"
  - "Fan Huang"
  - "Zhizhong Su"
  - "Wei Sui"
  - "Xinggang Wang"
---

# Faster-WAM

**Faster-WAM: Efficient Inference-Time Future Conditioning for Robust World Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 352/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.04404v1 作者元数据](https://arxiv.org/abs/2608.04404v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Specifically, we propose SparseMoT to replace ubiquitous layer-wise fusion with selective video-action interaction at a compact subset of network stages, and Interval KV-Fusion to aggregate multi-depth future representations without increasing attention complexity. Experiments demonstrate that Faster-WAM achieves a...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Specifically, we propose SparseMoT to replace ubiquitous layer-wise fusion with selective video-action interaction at a compact subset of network stages, and Interval KV-Fusion to aggregate multi-depth future representations without increasing attention complexity. Experiments demonstrate that Faster-WAM achieves a...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["当前观测 o_t（VAE 编码得干净锚点 z_t^0）+ 语言指令 l + 本体状态 s_t"] --> VE["视频专家（Wan2.2-5B 初始化）<br/>输入：高斯噪声 future slots + 干净当前帧锚点 + 语言"]
    VE -->|"仅一次视频前向（τ_v = 1）"| KV["各视频注意力块的 K/V 层级 C^v"]
    KV --> FUSE["Interval KV-Fusion<br/>每个交互区间内按 softmax 权重把多层 K/V 融合为一对"]
    FUSE --> CACHE["缓存：动作侧可复用的未来感知 K/V（固定）"]
    CACHE --> SMOT["SparseMoT：动作专家只在选定的 M 个阶段读取视频 K/V<br/>其余阶段仅做动作侧自注意力与前馈"]
    NOISE["高斯噪声动作"] --> SMOT
    ST["本体状态 s_t + 语言 l"] --> SMOT
    SMOT -->|"重复 N 个动作 flow 步，不更新、不解码未来视频"| ACT["动作 chunk A_t+1:t+H"]
    TRAIN["训练：视频 flow 与动作 flow 的时间独立采样，联合 flow matching 损失 L = λ_v·L_video + λ_a·L_action"] -.-> VE
    TRAIN -.-> SMOT
```

图依据：论文 Method（Problem Formulation、Faster-WAM：One-pass Future Conditioning、SparseMoT、Interval KV-Fusion、Joint Training、Efficient Inference）/ Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 352/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.04404> |
| 代码/项目 | <https://github.com/hustvl/FasterWAM> |
| 子类 / 象限 | 视觉规划与IDM · 高效推理与实时控制 · Q4 · Dual-system × IDM |

## 核心机制（归纳）

### 策展导读要点

Specifically, we propose SparseMoT to replace ubiquitous layer-wise fusion with selective video-action interaction at a compact subset of network stages, and Interval KV-Fusion to aggregate multi-depth future representations without increasing attention complexity. Experiments demonstrate that Faster-WAM achieves a...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.04404) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Faster-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **骨干裁剪与 Hydra 训练入口**：官方仓库（`hustvl/FasterWAM @ 658fce0`）需先运行 `scripts/preprocess_sparse_action_dit_backbone.py` 从 `Wan-AI/Wan2.2-TI2V-5B` 初始化 `SparseActionDiT` 权重，再由 `scripts/train.py` 读取 `configs/train.yaml` 并调用 `fasterwam.runtime.run_training`。
- **SparseMoT 层选择约束**：`FasterWAM.from_wan22_pretrained` 强制校验 `video_dit_config['action_conditioned'] == false`，并通过 `condition_layers` 与 `video_kv_fusion` 控制区间 KV 融合，推理/评测入口（如 `scripts/eval_fasterwam_libero.sh`）依赖 `experiments/libero/run_libero_manager.py` 与对应 `dataset_stats.json`。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Script as scripts/preprocess_*.py / train.py / eval_fasterwam_libero.sh
    participant Loader as load_wan22_ti2v_5b_components
    participant Runtime as fasterwam.runtime.run_training / Wan22Trainer
    participant Model as FasterWAM (SparseActionDiT + SparseMoT + Wan22)
    participant Eval as experiments/libero/run_libero_manager.py

    Note over Script,Eval: 依据 hustvl/FasterWAM @ 658fce0
    Script->>Loader: preprocess_sparse_action_dit_backbone.py 加载 Wan2.2-TI2V-5B
    Loader-->>Script: 导出裁剪后 SparseActionDiT 初始检查点
    Script->>Runtime: train.py (@hydra configs/train) 启动训练调度
    Runtime->>Model: FasterWAM.from_wan22_pretrained() 构建双流 SparseMoT 与 Interval KV-Fusion
    Model-->>Runtime: 计算 video + action 流匹配联合损失并保存 checkpoint
    Script->>Eval: configure_libero.py 后启动多卡 run_libero_manager.py
    Eval->>Model: 加载 CKPT_PATH 与 dataset_stats.json 执行闭环动作推演
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2608_04404_faster-wam-efficient-inference-time-futu.md`](../../sources/papers/rcl_awesome_wam_2608_04404_faster-wam-efficient-inference-time-futu.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.04404>
- [arXiv PDF](https://arxiv.org/pdf/2608.04404)：已通读方法部分（实验与附录以略读为准）：Introduction、Method（Problem Formulation 与 Faster-WAM 各小节）、Experiment 的 Implementation Details

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.04404)
