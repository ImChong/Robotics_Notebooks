---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.10040"
code: "https://github.com/jiajun613/Efficient-WAM"
summary: "We introduce Efficient-WAM, a World-Action Model that reduces the cost of future imagination while preserving its control benefit."
original: ../../sources/papers/rcl_awesome_wam_2606_10040_efficient-wam-a-1b-parameter-world-actio.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_10040_efficient-wam-a-1b-parameter-world-actio.md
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
  - "Jiajun Li"
  - "Tiecheng Guo"
  - "Yifan Ye"
  - "Rongyu Zhang"
  - "Xiaowei Chi"
  - "Qianpu Sun"
  - "Ying Li"
  - "Yunfan Lou"
  - "Jinqiao Wang"
  - "Zhihe Lu"
  - "Meng Guo"
  - "Shanghang Zhang"
institutions: [hku, pku, casia, nju]
---

# Efficient-WAM

**Efficient-WAM: A 1B-Parameter World-Action Model with Low-Cost Future Imagination** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 338/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.10040v3 作者元数据](https://arxiv.org/abs/2606.10040v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2606.10040v3 同版本原文署名区](https://arxiv.org/html/2606.10040v3)，核对论文标题；明确匹配的已注册机构：University of Hong Kong、Peking University、Institute of Automation, Chinese Academy of Sciences、Nanjing University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

We introduce Efficient-WAM, a World-Action Model that reduces the cost of future imagination while preserving its control benefit.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We introduce Efficient-WAM, a World-Action Model that reduces the cost of future imagination while preserving its control benefit.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph TR["训练三阶段"]
        T1["Stage 1 视频蒸馏：WAN-2.2-5B (30层) 冻结为 teacher<br/>切片 + 蒸馏出 12 层 0.8B 紧凑视频专家<br/>(hidden 与 motion 特征匹配 + 视频 flow matching)"]
        T2["Stage 2 动作训练：挂接动作专家<br/>冻结视频参数，L_joint"]
        T3["Stage 3 联合微调：解冻视频 Transformer<br/>与动作专家联合训练"]
        T1 --> T2 --> T3
    end
    subgraph INF["推理（每个动作块）"]
        I1["当前观测 → VAE 编码 → 当前 latent（固定条件）"]
        I2["语言指令 → 视频流 cross-attention"]
        I3["机器人状态 token + 噪声动作 → 动作流"]
        I4["未来 latent 由噪声初始化<br/>RT 版先把目标帧降采样到 192x160"]
        I1 & I2 & I4 --> M["MoT 联合双向注意力<br/>12 层视频专家 + 12 层动作专家"]
        I3 --> M
        M --> J["前 2 个去噪迭代：视频 + 动作联合更新<br/>并缓存每层视频 K/V"]
        J --> A["其余迭代：仅动作专家去噪<br/>复用缓存的视频 K/V"]
        A --> O["输出动作块（16 个动作）"]
    end
    T3 -.-> INF
```

图依据：论文 §3.2-§3.5 / Fig.2

## 核心机制（归纳）

### 策展导读要点

We introduce Efficient-WAM, a World-Action Model that reduces the cost of future imagination while preserving its control benefit.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `jiajun613/Efficient-WAM` 提供基准运行与评测脚本 `inference/robotwin/EfficientWAM/deploy_policy.py`、`inference/real/run_policy.py` 与 `inference/robotwin/EfficientWAM/eval.sh`（检出入口符号 `RealRuntimeConfig, EfficientWAMRealRunner, build_runner`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as inference/robotwin/EfficientWAM/deploy_policy.py
    participant HARN as inference/real/run_policy.py
    participant AGT as inference/robotwin/EfficientWAM/eval.sh
    participant MET as torch
    RUN->>HARN: Load benchmark manifest and task suite via build_runner
    HARN->>AGT: Dispatch task observation and query RealRuntimeConfig
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 338/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2606.10040> |
| 代码/项目 | <https://github.com/jiajun613/Efficient-WAM> |
| 子类 / 象限 | 视觉规划与IDM · 高效推理与实时控制 · Q4 · Dual-system × IDM |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.10040) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Efficient-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2606_10040_efficient-wam-a-1b-parameter-world-actio.md`](../../sources/papers/rcl_awesome_wam_2606_10040_efficient-wam-a-1b-parameter-world-actio.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.10040>
- [arXiv PDF](https://arxiv.org/pdf/2606.10040)：已通读方法部分（实验与附录以略读为准）：摘要、§3 Method（3.1-3.5）、§4.1 实验设定；§4 其余实验略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.10040)
