---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2604.07209"
venue: "arXiv 2026"
summary: "Translates user interactions into camera trajectories for high-precision camera-controlled generation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2604_07209_inspatio-world-a-real-time-4d-world-simu.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2604_07209_inspatio-world-a-real-time-4d-world-simu.md
---

# InSpatio-World

**InSpatio-World: A Real-Time 4D World Simulator via Spatiotemporal Autoregressive Modeling** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 097/571** 篇，分组 **43 3D & 4D World Models General Purpose**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Translates user interactions into camera trajectories for high-precision camera-controlled generation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Translates user interactions into camera trajectories for high-precision camera-controlled generation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph INF["推理: 时空自回归 (STAR), 按 chunk 生成"]
        R["参考视频"] --> ST["时空缓存 ST-Cache<br/>参考 latent 锚点 + 历史 latent 滑动窗口"]
        R --> FFR["前馈重建 FFR: 深度 + 相机内参"]
        U["用户交互指令"] --> P["6-DoF 相对位姿累积"]
        P --> W["重投影得到 warp 特征 + 有效像素 mask"]
        FFR --> W
        ST --> D["DiT 去噪生成第 i 个 block"]
        W --> D
        D --> O["输出视频 block, 进入历史缓存"]
    end
    subgraph TR["训练: JDMD 联合分布匹配蒸馏 (共享权重)"]
        V2V["V2V 重渲染任务<br/>合成数据微调教师 -> L_ctrl"] --> S["学生模型"]
        T2V["T2V 任务<br/>Wan T2V 教师 -> L_vis"] --> S
    end
    S -.-> D
```

图依据：论文 §3.1–§3.4 / Fig.2（STAR 框架与 JDMD 蒸馏）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 097/571 |
| 分组 | 43 3D & 4D World Models General Purpose |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2604.07209> |

## 核心机制（归纳）

### 策展导读要点

Translates user interactions into camera trajectories for high-precision camera-controlled generation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2604.07209) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **43 3D & 4D World Models General Purpose** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「InSpatio-World」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **43 3D & 4D World Models General Purpose**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 官方仓支持通过 `bash run_test_pipeline.sh --input_dir ... --traj_txt_path ./traj/x_y_circle_cycle.txt` 跑通单目视频深度估计（`depth/depth_predict_da3_cli.py`）与因果自回归 4D 场景生成（`inference_causal_test.py`）。

## 源码运行时序图

以下时序基于官方仓库 `inspatio/inspatio-world @ 2d15b7c` 中的 `run_example.sh`、`depth/depth_predict_da3_cli.py` 与 `inference_causal_test.py` 整理：

```mermaid
sequenceDiagram
    autonumber
    actor User as 用户
    participant SH as run_test_pipeline.sh / run_example.sh
    participant DA as depth/depth_predict_da3_cli.py
    participant Inf as inference_causal_test.py
    participant Pipe as pipeline/causal_inference.py

    User->>SH: 指定 --input_dir 与 --traj_txt_path (如 x_y_circle_cycle.txt)
    SH->>DA: Step 1-2 提取输入视频帧几何/深度先验
    SH->>Inf: 加载 OmegaConf 配置、safetensors 权重与相机轨迹关键帧
    Inf->>Pipe: 因果自回归执行时空点云记忆更新与新视角渲染
    Pipe-->>Inf: 生成沿目标轨迹连续视频帧
    Inf-->>User: write_video 保存输出至 ./output/
```

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2604_07209_inspatio-world-a-real-time-4d-world-simu.md`](../../sources/papers/sun_awesome_wm_2604_07209_inspatio-world-a-real-time-4d-world-simu.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2604.07209>
- [arXiv PDF](https://arxiv.org/pdf/2604.07209)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3（3.1 问题形式化、3.2 STAR 框架、3.3 JDMD、3.4 实现细节）、§4.1 实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2604.07209)
