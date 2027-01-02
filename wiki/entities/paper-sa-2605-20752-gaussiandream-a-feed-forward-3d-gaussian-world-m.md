---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2605.20752"
venue: "arXiv 2025"
summary: "Feed-forward 3D Gaussian world model for robotic manipulation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - ../entities/paper-gaussiandream-plusplus.md
sources:
  - ../../sources/papers/sun_awesome_wm_2605_20752_gaussiandream-a-feed-forward-3d-gaussian.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/gaussiandream.md
original:
  - ../../sources/papers/sun_awesome_wm_2605_20752_gaussiandream-a-feed-forward-3d-gaussian.md
authors:
  - "Zijian Zhang"
  - "Yuqing Jiang"
  - "Qian Cheng"
  - "Xiaofan Li"
  - "Si Liu"
  - "Ding Zhao"
  - "Ping Luo"
  - "Weitao Zhou"
  - "Haibao Yu"
institutions: [tuojing, ucas, casia, tsinghua, zju, cmu, hku]
---

# GaussianDream

**GaussianDream: A Feed-Forward 3D Gaussian World Model for Robotic Manipulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 301/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2605.20752v2 作者元数据](https://arxiv.org/abs/2605.20752v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2605.20752v2) 中明确匹配的已注册机构：Tuojing Intelligence、University of Chinese Academy of Sciences、Institute of Automation, Chinese Academy of Sciences、Tsinghua University、Zhejiang University、Carnegie Mellon University、University of Hong Kong。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Feed-forward 3D Gaussian world model for robotic manipulation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Feed-forward 3D Gaussian world model for robotic manipulation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
    OBS["时序多视角观测 o_{t-10}, o_{t-5}, o_t"] --> VGGT["VGGT 提取多尺度 3D 感知特征 → 池化为 32x32 时序 token"]
    VGGT --> TGE["Temporal Gaussian Evolution (TGE): 12 个注意力块<br/>可学习 GaussianDream 查询 Q_GD 与时序 token 交互"]
    TGE --> PREFIX["GaussianDream 前缀 token Z_GD"]
    subgraph AUX["仅训练期的辅助 Gaussian 监督"]
        direction TB
        REC["当前重建: 32x32 网格 → 解码为 256x256 稠密特征<br/>几何头/外观头 → 当前 3D Gaussian G_t"] --> RENDER["渲染 RGB 与深度监督"]
        PRED["未来预测: 动态头 + 视野嵌入 e_Δ 预测 Gaussian 中心位移<br/>得 G_{t+Δ} (Δ = 1..5)"] --> FLOW["深度/渲染/伪 3D 场景流损失"]
    end
    PREFIX --> REC
    PREFIX --> PRED
    PREFIX -->|"注入 PaliGemma 前缀上下文"| POL["基础策略 π: 图像 + 语言 + 状态 + Z_GD"]
    POL --> ACT["流匹配动作专家 → 动作 a_t"]
    NOTE["推理时丢弃全部渲染 / 深度 / 速度 / Gaussian 解码头, 只保留前缀"] -.-> PREFIX
```

图依据：论文 §3.1–3.4 / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 301/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2605.20752> |

## 核心机制（归纳）

### 策展导读要点

Feed-forward 3D Gaussian world model for robotic manipulation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.20752) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。续作 [GaussianDream++](./paper-gaussiandream-plusplus.md)（arXiv:2608.25659）是**另一篇**论文，已单独建深度节点，勿与本索引页合并。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GaussianDream」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 训练调用者
  participant T as scripts/train.py
  participant D as 数据批次
  participant J as JAX TrainState
  participant C as checkpoint
  U->>T: 输入训练配置
  T->>D: 构建训练数据迭代器
  T->>J: 加载初始权重并逐批更新
  T->>C: 写入训练快照
```

图选用 GaussianDream 仓库公开的训练脚本。配置决定数据源、初始权重和目标任务。

> 核对依据（2026-12-07）：[`TuojingAI/GaussianDream@63890cd8`](https://github.com/TuojingAI/GaussianDream/tree/63890cd8f9618d65a961744c9d91f5582f588e4b) 的 [`scripts/train.py`](https://github.com/TuojingAI/GaussianDream/blob/63890cd8f9618d65a961744c9d91f5582f588e4b/scripts/train.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

LIBERO、RoboCasa Human-50 与实机平均成功率分别为 98.4%、54.8% 和 50.0%。附录 Fig. 8 中删除辅助头的部署配置为每动作块 531 ms，保留时为 569 ms。

短程预测仅移动高斯中心，外观、尺度和旋转沿用当前模板。LIBERO 的平均 98.4% 略低于表内 LingBot-VA 的 98.5%，空间与目标子任务分别最优。

## 工程实践

用公开配置分段检查高斯场、视图监督和动作。在结果中保留数据与初始权重版本。

## 局限

遮挡、运动和接触场景需要分别核对渲染质量及控制可用的状态精度。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)
- 续作深度页：[GaussianDream++](./paper-gaussiandream-plusplus.md)（arXiv:2608.25659，独立节点）

## 参考来源

- [可核查的官方代码归档](../../sources/repos/gaussiandream.md)

- [`sources/papers/sun_awesome_wm_2605_20752_gaussiandream-a-feed-forward-3d-gaussian.md`](../../sources/papers/sun_awesome_wm_2605_20752_gaussiandream-a-feed-forward-3d-gaussian.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2605.20752>
- [arXiv PDF](https://arxiv.org/pdf/2605.20752)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1 概览、3.2 当前 Gaussian 重建、3.3 未来 Gaussian 预测、3.4 训练与推理）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2605.20752)
