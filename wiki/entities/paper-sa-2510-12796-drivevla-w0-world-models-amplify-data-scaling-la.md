---
type: entity
project_id: driving-drivevla-w0
tags: [paper, curated-index, awesome-world-models, sun254667-wm, awesome-world-action-models-rcl]
status: complete
updated: 2027-01-02
arxiv: "2510.12796"
venue: "arXiv 2025"
code: https://github.com/BraveGroup/DriveVLA-W0
summary: "World models amplify data scaling laws in autonomous driving."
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
original:
  - ../../sources/papers/ad_top10_2026_drivevla-w0.md
sources:
  - ../../sources/papers/ad_top10_2026_drivevla-w0.md
  - ../../sources/repos/ad_top10_2026_drivevla-w0.md
  - ../../sources/blogs/wechat_shenlan_ai_autonomous_driving_top10_2026.md
  - ../../sources/papers/sun_awesome_wm_2510_12796_drivevla-w0-world-models-amplify-data-sc.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/rcl_awesome_wam_ref_3a25df8af09d3c9d3d7a_drivevla-w0-world-models-amplify-data-sc.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
authors:
  - "Yingyan Li"
  - "Shuyao Shang"
  - "Weisong Liu"
  - "Bing Zhan"
  - "Haochen Wang"
  - "Yuqi Wang"
  - "Yuntao Chen"
  - "Xiaoman Wang"
  - "Yasong An"
  - "Chufeng Tang"
  - "Lu Hou"
  - "Lue Fan"
  - "Zhaoxiang Zhang"
---

# DriveVLA-W0：借助世界建模扩展驾驶训练（World Modeling for Driving Data Scaling）

**DriveVLA-W0: World Models Amplify Data Scaling Law in Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 422/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2510.12796v2 作者元数据](https://arxiv.org/abs/2510.12796v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

World models amplify data scaling laws in autonomous driving.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- World models amplify data scaling laws in autonomous driving.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入：语言指令 L、前视图像 V、历史动作 A（FAST tokenizer 离散化），按 H 步交错成序列 S_t"] --> VLM["VLM 骨干（因果注意力）：VQ 版 Emu3 8B / ViT 版 Qwen2.5-VL 7B"]
    VLM --> F["末层隐状态拆为语言 / 视觉 / 动作特征 F_L, F_V, F_A"]
    F --> ACT["动作预测：交叉熵 L_Action，FAST 反 tokenize 成 waypoints"]
    F --> WM{"世界模型（稠密自监督，仅训练时）"}
    WM -->|"VQ 版"| AR["AR World Model：自回归预测当前图像的离散视觉 token，L_WM-AR"]
    WM -->|"ViT 版"| DF["Diffusion World Model：以 F_V, F_A 为条件去噪未来图像潜变量，L_WM-Diff"]
    ACT --> LOSS["联合损失：L_Action + α·L_WM-AR 或 β·L_WM-Diff"]
    AR --> LOSS
    DF --> LOSS
    VLM --> MOE["Action Expert（500M）与 VLA Expert 经 Joint Attention 融合（MoE），预填充 A_t-1 特征"]
    MOE --> DEC["三种动作解码：Query-based 回归 / 自回归 / Flow Matching"]
    DEC --> WP["实时输出 waypoints（推理时跳过世界模型）"]
```

图依据：论文 §3 Methodology（§3.1 VLA Baseline、§3.2 World Modeling、§3.3 Action Expert；Fig. 2、Fig. 3）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 422/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2510.12796> |
| 代码/项目 | <https://github.com/BraveGroup/DriveVLA-W0> |

## 核心机制（归纳）

### 策展导读要点

World models amplify data scaling laws in autonomous driving.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2510.12796) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DriveVLA-W0」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方代码、发布资产与固定版本核对](../../sources/repos/autonomous-driving-official-repo-refresh-2026-11-28.md)

- [`sources/papers/sun_awesome_wm_2510_12796_drivevla-w0-world-models-amplify-data-sc.md`](../../sources/papers/sun_awesome_wm_2510_12796_drivevla-w0-world-models-amplify-data-sc.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2510.12796>
- [`sources/papers/rcl_awesome_wam_ref_3a25df8af09d3c9d3d7a_drivevla-w0-world-models-amplify-data-sc.md`](../../sources/papers/rcl_awesome_wam_ref_3a25df8af09d3c9d3d7a_drivevla-w0-world-models-amplify-data-sc.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- [arXiv PDF](https://arxiv.org/pdf/2510.12796)：已通读方法部分（实验与附录以略读为准）：§1–2 引言与相关工作（略读）、§3 方法（3.1–3.3）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2510.12796)


## 2026-11-18 官方原文复核与复现边界

**训练时加入预测式视觉世界监督。** 历史图像、驾驶指令和动作进入VLA；训练期用 VQ/AR 的当前帧视觉 token 或 ViT/扩散的下一帧潜变量提供稠密监督；推理时动作专家生成waypoints。

- **原始指标：** 公开NAVSIM实验配置及模型权重；脚本名PDMS_87.2是具体配置名称。
- **开源边界：** 世界模型在训练期辅助学习，不能把视觉生成指标直接当成驾驶规划安全指标。
- **官方运行入口：** ```bash scripts/misc/download_emu3_pretrain.sh```、```bash inference/vla/infer_navsim_flow_matching_PDMS_87.2.sh```、```bash inference/vla/eval_navsim_metric_from_json.sh```。

### 复核流程图

```mermaid
flowchart LR
  Obs[当前及历史视觉动作] --> VLA[VLA主干]
  VLA --> Expert[动作专家]
  Expert --> Waypoints[规划航迹]
  VLA --> WM[世界模型训练监督]
  WM -.未来画面损失.-> VLA
```

## 源码运行时序图（源码入口核对）

```mermaid
sequenceDiagram
  autonumber
  actor Dev as 开发者
  participant Setup as scripts/misc/download_emu3_pretrain.sh
  participant Infer as inference/vla/infer_navsim_flow_matching_PDMS_87.2.sh
  participant Model as DriveVLA-W0 action expert
  participant Eval as inference/vla/eval_navsim_metric_from_json.sh
  Dev->>Setup: 下载Emu3基础权重
  Dev->>Infer: 设置NAVSIM数据与训练后检查点
  Infer->>Model: 图像/指令/历史动作条件
  Model-->>Infer: flow-matching轨迹
  Infer-->>Eval: 生成规划JSON
  Dev->>Eval: 运行官方评分脚本
  Eval-->>Dev: NAVSIM评测结果
```

本次核验是静态分析，不声称在GPU上执行。详见[论文核对](../../sources/papers/ad_top10_2026_drivevla-w0.md)和[代码入口](../../sources/repos/ad_top10_2026_drivevla-w0.md)。

## 工程实践

**官方发布复核（2026-11-28）：** 论文 §3.2 区分两种视觉监督：VQ/AR 根据过去观测和动作预测当前帧的离散视觉 token；ViT/扩散利用当前特征预测下一帧潜变量。驾驶推理通常绕过显式图像生成。公开 quick start 使用 Emu3 flow-matching 动作专家，脚本名的 87.2 与论文表中使用不同训练规模或变体的成绩不可互换。

官方运行入口及数据限制见上一节；需按实际硬件与数据版本配置。

## 局限与风险

世界模型在训练期辅助学习，不能把视觉生成指标直接当成驾驶规划安全指标。
