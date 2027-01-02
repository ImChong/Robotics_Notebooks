---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm, awesome-world-action-models-rcl]
status: complete
updated: 2027-01-02
arxiv: "2506.23126"
venue: "arXiv 2025"
summary: "3D point cloud world model for multi-object, multi-material robotic manipulation."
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
sources:
  - ../../sources/papers/sun_awesome_wm_2506_23126_particleformer-a-3d-point-cloud-world-mo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/rcl_awesome_wam_ref_a4279cce45a54f73d7ba_particleformer-a-3d-point-cloud-world-mo.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original:
  - ../../sources/papers/sun_awesome_wm_2506_23126_particleformer-a-3d-point-cloud-world-mo.md
authors:
  - "Suning Huang"
  - "Qianzhong Chen"
  - "Xiaohan Zhang"
  - "Jiankai Sun"
  - "Mac Schwager"
institutions: [stanford, rai-institute]
---

# ParticleFormer

**ParticleFormer: A 3D Point Cloud World Model for Multi-Object, Multi-Material Robotic Manipulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 318/571** 篇，分组 **812 Manipulation**。下文补充作者原文的机制、实验和复现边界。

> 署名核对（2027-01-02）：[arXiv:2506.23126v4 作者元数据](https://arxiv.org/abs/2506.23126v4)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2506.23126v4) 中明确匹配的已注册机构：Stanford University、RAI Institute。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

3D point cloud world model for multi-object, multi-material robotic manipulation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- 3D point cloud world model for multi-object, multi-material robotic manipulation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    I["双目图像 Stereo_Images[t]"] --> R["FoundationStereo 重建稠密点云"]
    R --> G["GroundingDINO + Segment Anything\n分割被操作物体"]
    G --> X["物体粒子 x_obj\n末端执行器点 x_ee"]
    X --> C["拼接 位置 x / 材质 one-hot m / 运动 u\n经 f_proj 得粒子嵌入 z_t"]
    C --> T["动力学转移 f_dyn\nL=3 层多头自注意力 Transformer 编码器"]
    T --> D["共享解码器 f_pred\n预测各粒子位移 Δx"]
    D --> P["下一步粒子位置 x_t+1 = x_t + Δx"]
    P --> H["混合损失 α·Chamfer + (1-α)·Hausdorff\n对照下一帧双目重建的真值点云"]
    P --> M["MPPI 规划：采样动作序列并用世界模型 rollout\n按目标距离/碰撞等代价选最优"]
    M --> A["机器人动作"]
```

图依据：论文 §3.1–3.4 / Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 318/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.23126> |
| 项目页 | <https://suninghuang19.github.io/particleformer_page/> |

## 核心机制（归纳）

### 策展导读要点

3D point cloud world model for multi-object, multi-material robotic manipulation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 关键实验和局限见下文「原文复核」。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.23126) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

下文「原文复核」保留 ParticleFormer 的关键结果及其测试口径；完整实验表与补充材料以论文为准。

- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**不适用**。ParticleFormer 官方项目页公开论文、演示与结果，未提供相应训练或推理源码链接。

> 核对依据（2026-12-07）：<https://suninghuang19.github.io/particleformer_page/>、<https://arxiv.org/abs/2506.23126>。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 不要将指定评测设置下的结论外推至未验证场景。

## 工程实践

根据论文的粒子表示与评价任务记录输入点云、动作条件和时间跨度。

## 局限

粒子几何误差与闭环控制效果是不同评估维度。部署范围以论文中各材料及场景协议为准。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 原文复核

- §3：把场景采样成物体与工具粒子，经 Transformer 软交互预测位移，而非依赖固定离散图邻居；混合损失兼顾粒子对应和整体几何，预测可用于模型预测控制。
- §4 表 1：多材料仿真中的 Rope Maneuver，完整模型 MSE 0.0013，去混合损失 0.0037，GBND 0.0069；DINO-WM 不输出粒子对应，所以表中没有它的 MSE。混合损失不是每一项点云距离都最优，例如 Cloth Gathering 的 CD 为 0.096，去混合损失为 0.082。

详见[作者原文归档](../../sources/papers/sun_awesome_wm_2506_23126_particleformer-a-3d-point-cloud-world-mo.md)。

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_23126_particleformer-a-3d-point-cloud-world-mo.md`](../../sources/papers/sun_awesome_wm_2506_23126_particleformer-a-3d-point-cloud-world-mo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.23126>
- [`sources/papers/rcl_awesome_wam_ref_a4279cce45a54f73d7ba_particleformer-a-3d-point-cloud-world-mo.md`](../../sources/papers/rcl_awesome_wam_ref_a4279cce45a54f73d7ba_particleformer-a-3d-point-cloud-world-mo.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- [arXiv PDF](https://arxiv.org/pdf/2506.23126)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3.1–3.4 方法（含 Fig.2、式 1–6、训练与 MPPI 规划）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.23126)
