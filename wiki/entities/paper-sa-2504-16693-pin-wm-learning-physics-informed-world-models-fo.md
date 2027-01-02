---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2504.16693"
venue: "arXiv 2025"
summary: "Employs differentiable physics simulation to end‑to‑end identify 3D rigid‑body dynamics systems from a small number of visual interaction trajectories."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2504_16693_pin-wm-learning-physics-informed-world-m.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/xuadventurer-pin-wm.md
original:
  - ../../sources/papers/sun_awesome_wm_2504_16693_pin-wm-learning-physics-informed-world-m.md
authors:
  - "Wenxuan Li"
  - "Hang Zhao"
  - "Zhiyuan Yu"
  - "Yu Du"
  - "Qin Zou"
  - "Ruizhen Hu"
  - "Kai Xu"
institutions: [szu]
---

# PIN-WM

**PIN-WM: Learning Physics-Informed World Models for Non-Prehensile Manipulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 028/571** 篇，分组 **112 Differentiable Physics Engines & Neural Simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2504.16693v2 作者元数据](https://arxiv.org/abs/2504.16693v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2504.16693v2) 中明确匹配的已注册机构：Shenzhen University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Employs differentiable physics simulation to end‑to‑end identify 3D rigid‑body dynamics systems from a small number of visual interaction trajectories.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Employs differentiable physics simulation to end‑to‑end identify 3D rigid‑body dynamics systems from a small number of visual interaction trajectories.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["目标域：机器人腕部相机围绕物体采集多视角图像"] --> B["渲染对齐<br/>优化 2D Gaussian Splatting 参数 α，随后冻结"]
    B --> C["任务无关交互 a_t：源域与目标域施加相同动作"]
    C --> D["源域可微物理：LCP 刚体动力学 θ = 质量惯量、恢复系数、摩擦"]
    D --> E["可微渲染 I(g(x_t, a_t, θ), α*)"]
    E --> F["渲染损失 L_r 对比目标域观测"]
    F -->|梯度回传更新 θ| D
    F --> G["PIN-WM：识别出的物理与渲染参数"]
    G --> H["物理感知数字表亲 PADC<br/>在 α_sh, θ* 附近均匀扰动 δ = 0.1"]
    H --> I["PPO 在扰动世界模型群中学习视觉控制策略"]
    I --> J["零样本部署到真实目标域<br/>Push 与 Flip 任务"]
```

图依据：论文 §III-A 总体框架、§III-B 物理感知世界模型、§III-C 数字表亲 / Fig. 2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 028/571 |
| 分组 | 112 Differentiable Physics Engines & Neural Simulators |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2504.16693> |

## 核心机制（归纳）

### 策展导读要点

Employs differentiable physics simulation to end‑to‑end identify 3D rigid‑body dynamics systems from a small number of visual interaction trajectories.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2504.16693) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **112 Differentiable Physics Engines & Neural Simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「PIN-WM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **112 Differentiable Physics Engines & Neural Simulators**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 实验调用者
  participant I as 辨识脚本
  participant D as 视频数据
  participant S as 可微仿真
  participant R as Gaussian 渲染
  participant O as 优化器
  U->>I: 选择辨识配置
  I->>D: 载入交互序列
  I->>S: 创建场景后推进仿真状态
  I->>R: 从仿真状态和相机渲染预测
  R->>I: 返回预测图像
  I->>O: 根据渲染损失更新物理参数
```

图选用 PIN-WM 的物理参数辨识示例。2D Gaussian 预训练由另一个脚本启动。

> 核对依据（2026-12-07）：[`XuAdventurer/PIN-WM@99d3fde5`](https://github.com/XuAdventurer/PIN-WM/tree/99d3fde5d233aeffabfa287f94831cf7c7afee64) 的 [`scripts/identify_physical_parameters.py`](https://github.com/XuAdventurer/PIN-WM/blob/99d3fde5d233aeffabfa287f94831cf7c7afee64/scripts/identify_physical_parameters.py)、[`scripts/train_2dgs.py`](https://github.com/XuAdventurer/PIN-WM/blob/99d3fde5d233aeffabfa287f94831cf7c7afee64/scripts/train_2dgs.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 原文中的评测结果

Table III 的真机推移和翻转各以 20 次试验对照。加入物理感知数字近邻后，成功率分别由 65%、60% 提高到 75%、65%。原文报告机器人阴影可干扰渲染损失，当前模型以刚体和已知几何为前提。

## 工程实践

比较加物理约束前后的模型时，统一训练拆分和预测步长，同时报告约束残差与状态误差。

## 局限

已选动力学假设决定了约束适用范围。更换系统时需要验证约束及观测模型。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/xuadventurer-pin-wm.md)

- [`sources/papers/sun_awesome_wm_2504_16693_pin-wm-learning-physics-informed-world-m.md`](../../sources/papers/sun_awesome_wm_2504_16693_pin-wm-learning-physics-informed-world-m.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2504.16693>
- [arXiv PDF](https://arxiv.org/pdf/2504.16693)：已通读方法部分（实验与附录以略读为准）：§I 引言、§II 相关工作、§III 方法（A–C，含 Fig. 2）、§IV 评测设定；实验表格与附录略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2504.16693)
