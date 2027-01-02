---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2504.12908"
venue: "arXiv 2025"
summary: "High-performance simulation platform integrating IPC and ABD to model robots, tactile sensors, and objects; achieves 18-fold acceleration over real-time across thousands of parallel environments."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2504_17614_taccel-scaling-up-vision-based-tactile-r.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
  - ../../sources/repos/taccel-simulator.md
original:
  - ../../sources/papers/sun_awesome_touch_2504_17614_taccel-scaling-up-vision-based-tactile-r.md
authors:
  - "Yuyang Li"
  - "Wenxin Du"
  - "Chang Yu"
  - "Puhao Li"
  - "Zihang Zhao"
  - "Tengyu Liu"
  - "Chenfanfu Jiang"
  - "Yixin Zhu"
  - "Siyuan Huang"
---

# Taccel

**Taccel: Scaling Up Vision-based Tactile Robotics via High-performance GPU Simulation** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 052/065** 篇，分组 **Tactile Simulation & Sim2Real**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2504.12908v2 作者元数据](https://arxiv.org/abs/2504.12908v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

High-performance simulation platform integrating IPC and ABD to model robots, tactile sensors, and objects; achieves 18-fold acceleration over real-time across thousands of parallel environments.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- High-performance simulation platform integrating IPC and ABD to model robots, tactile sensors, and objects; achieves 18-fold acceleration over real-time across thousands of parallel environments.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["URDF 机器人 + 凝胶垫四面体网格 + 物体网格"] --> B["机器人与传感器建模<br/>连杆为仿射体 ABD · 凝胶垫为软体"]
    B --> C["统一 ABD-IPC 能量 E_IPC(y; x)<br/>增量势能 + 对数障碍 + 摩擦势能"]
    D["关节目标 → 连杆与凝胶表面运动学约束"] --> E["增广拉格朗日 E_IPC^AL"]
    C --> E
    E --> F["最小化能量，时间步进<br/>得下一步 y, x"]
    F --> G["凝胶垫涂层表面形变"]
    G --> H["高分辨率：深度图与法线 → 像素级 DNN 生成 RGB"]
    G --> I["低分辨率：标记点位置与 marker flow"]
    G --> J["3D 触觉：点云"]
    H --> K["应用：合成数据训练物体分类，直接测试真实样本"]
    J --> K
    I --> L["应用：Tac-Man 铰接物体操作"]
    F --> M["多环境 GPU 并行（NVIDIA Warp）"]
```

图依据：论文 §3 统一 IPC 仿真、§4 机器人与 VBTS 仿真、§6 应用。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 052/065 |
| 分组 | Tactile Simulation & Sim2Real |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2504.12908> |

## 核心机制（归纳）

### 策展导读要点

High-performance simulation platform integrating IPC and ABD to model robots, tactile sensors, and objects; achieves 18-fold acceleration over real-time across thousands of parallel environments.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2504.12908) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **Tactile Simulation & Sim2Real** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Taccel」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Tactile Simulation & Sim2Real**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 示例调用者
  participant P as peg.py
  participant T as Taccel 仿真器
  participant S as 触觉机械手
  U->>P: 启动插孔场景
  P->>T: 装配场景与仿真状态
  P->>S: 给定控制输入
  P->>T: 步进并推进接触
  T->>P: 提供可视化观测
```

图选用 Taccel 插孔示例。论文正式 arXiv 编号为 2504.12908。

> 核对依据（2026-12-07）：[`Taccel-Simulator/Taccel@cb23bc25`](https://github.com/Taccel-Simulator/Taccel/tree/cb23bc251b531ba6908a3788c2f91423cd543149) 的 [`README.md`](https://github.com/Taccel-Simulator/Taccel/blob/cb23bc251b531ba6908a3788c2f91423cd543149/README.md)、[`examples/peg.py`](https://github.com/Taccel-Simulator/Taccel/blob/cb23bc251b531ba6908a3788c2f91423cd543149/examples/peg.py)、[`taccel/taccel.py`](https://github.com/Taccel-Simulator/Taccel/blob/cb23bc251b531ba6908a3788c2f91423cd543149/taccel/taccel.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

H100 在双凝胶垫圆销场景的 4,096 并行环境达 915 FPS，17 片传感层的灵巧手在 256 环境为 12.67 FPS。十类机械零件以模拟数据训练时，模拟与真机分类准确率分别 86.50% 和 70.94%。

求解吞吐依赖凝胶网格、接触数量和场景。附录把 139 节点与 1,533 节点的单垫放在不同测试中，主文也列 PCG 线性求解为规模瓶颈。

## 工程实践

对比吞吐或接触精度时固定网格、材料与接触条件，并记录传感器模拟的输入。

## 局限

批量仿真速度不能代表触觉测量精度，新软体与剪切范围需要实测校准。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/taccel-simulator.md)

- [`sources/papers/sun_awesome_touch_2504_17614_taccel-scaling-up-vision-based-tactile-r.md`](../../sources/papers/sun_awesome_touch_2504_17614_taccel-scaling-up-vision-based-tactile-r.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2504.12908>
- [arXiv PDF](https://arxiv.org/pdf/2504.12908)：已通读方法部分（实验与附录以略读为准）：§3 统一 IPC 仿真、§4 机器人与 VBTS 仿真（4.1–4.3）、§6 应用（6.1–6.3）；§5 评测与附录略读
- 编号核对（2026-11-02）：上游清单登记的 2504.17614 经 arXiv 官方记录核对为《Bolt: Clothing Virtual Characters at Scale》，与本页论文不符；已更正为 2504.12908《Taccel: Scaling Up Vision-based Tactile Robotics via High-performance GPU Simulation》。

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2504.12908)
