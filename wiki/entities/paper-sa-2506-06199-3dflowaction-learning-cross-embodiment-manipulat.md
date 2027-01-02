---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2506.06199"
venue: "arXiv 2025"
code: https://github.com/Hoyyyaard/3DFlowAction/
summary: "Learns cross-embodiment manipulation from 3D flow world model."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_06199_3dflowaction-learning-cross-embodiment-m.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2506_06199_3dflowaction-learning-cross-embodiment-m.md
authors:
  - "Hongyan Zhi"
  - "Peihao Chen"
  - "Siyuan Zhou"
  - "Yubo Dong"
  - "Quanxi Wu"
  - "Lei Han"
  - "Mingkui Tan"
---

# 3DFlowAction

**3DFlowAction: Learning Cross-Embodiment Manipulation from 3D Flow World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 275/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2506.06199v1 作者元数据](https://arxiv.org/abs/2506.06199v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Learns cross-embodiment manipulation from 3D flow world model.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Learns cross-embodiment manipulation from 3D flow world model.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph 训练["数据与流世界模型训练"]
        A["Grounding-SAM2 分割首帧夹爪 mask"] --> B["Co-tracker3 追踪非夹爪点, 取显著运动点定位运动物体"]
        B --> C["Co-tracker3 提取 2D 光流 + DepthAnythingV2 深度 → 3D 光流"]
        C --> D["ManiFlow-110k 数据集"]
        D --> W["预训练流世界模型: AnimateDiff 运动模块 + LoRA 的 SD U-Net"]
    end
    subgraph 推理["流引导的动作规划"]
        I["初始 RGB 观测 + 任务指令 + 初始点 F0"] --> G["流世界模型生成 3D flow"]
        G --> S["SVD 估计变换 T, 渲染物体目标状态"]
        S --> V{"GPT-4o 判断是否需要重新预测"}
        V -->|是| G
        V -->|否| P["GPT-4o 选抓取部位, AnyGrasp 生成候选抓取"]
        P --> Q["用 T 变换候选抓取, 以 IK 可达性筛选"]
        Q --> O["以 3D flow 为约束的优化求解末端 SE(3) 位姿序列"]
    end
    W --> G
```

图依据：论文 §3.1-3.2 / Fig.2、§4.1-4.3 / Fig.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 275/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.06199> |
| 代码/项目 | <https://github.com/Hoyyyaard/3DFlowAction/> |

## 核心机制（归纳）

### 策展导读要点

Learns cross-embodiment manipulation from 3D flow world model.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.06199) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「3DFlowAction」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **跨本体 3D 光流解耦为两级流水线**：官方仓（`Hoyyyaard/3DFlowAction @ b00c555`）基于 `im2flow2act` 体系将管线分为两段：先经 `scripts/data_script/data_pipeline.py` 与 `scripts/flow_generation/train_flow_generation.py` 学习无关本体的 3D 物体运动流预测，再以 `scripts/controll/train_flow_conditioned_diffusion_policy.py` 训练流条件扩散策略，最后通过 `scripts/controll/evaluate_flow_diffusion_policy.py` 执行推理与动作回放验证。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Prep as scripts/data_script/data_pipeline.py
    participant Flow as scripts/flow_generation/train_flow_generation.py & inference.py
    participant Pol as scripts/controll/train_flow_conditioned_diffusion_policy.py
    participant Eval as scripts/controll/evaluate_flow_diffusion_policy.py

    Note over Prep,Eval: 依据 Hoyyyaard/3DFlowAction @ b00c555
    Prep->>Flow: 提取 SAM 掩码与点追踪生成 3D 点流训练样本
    Flow->>Flow: 训练 3D 光流生成模型并在推理时输出预测点流轨迹
    Flow-->>Pol: 将 3D 点流与 xyz_scale 条件传入 FlowDiffusionPolicy
    Pol-->>Eval: 在仿真/真机任务闭环中解码动作块并评测成功率
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_06199_3dflowaction-learning-cross-embodiment-m.md`](../../sources/papers/sun_awesome_wm_2506_06199_3dflowaction-learning-cross-embodiment-m.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.06199>
- [arXiv PDF](https://arxiv.org/pdf/2506.06199)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Learning 3D Flow World Model（3.1-3.2）、§4 Flow-Guided Action Planning（4.1-4.3）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.06199)
