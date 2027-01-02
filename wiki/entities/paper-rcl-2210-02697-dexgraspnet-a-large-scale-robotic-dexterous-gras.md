---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2210.02697"
venue: "ICRA 2023"
summary: "RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2210_02697_dexgraspnet-a-large-scale-robotic-dexter.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/pku-epic-dexgraspnet.md
  - ../../sources/papers/rcl-2210-02697-dexgraspnet-a-large-scale-robotic-dexterous-gras_arxiv_2210_02697.md
  - ../../sources/sites/rcl-2210-02697-dexgraspnet-a-large-scale-robotic-dexterous-gras-project.md
original:
  - ../../sources/papers/rcl-2210-02697-dexgraspnet-a-large-scale-robotic-dexterous-gras_arxiv_2210_02697.md
authors:
  - "Ruicheng Wang"
  - "Jialiang Zhang"
  - "Jiayi Chen"
  - "Yinzhen Xu"
  - "Puhao Li"
  - "Tengyu Liu"
  - "He Wang"
institutions: [pku, tsinghua]
---

# DexGraspNet

**DexGraspNet: A Large-Scale Robotic Dexterous Grasp Dataset for General Objects Based on Simulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 104/564** 篇，分组 **Datasets**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2210.02697v2 作者元数据](https://arxiv.org/abs/2210.02697v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2210.02697v2) 中明确匹配的已注册机构：Peking University、Tsinghua University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  OBJ["物体模型<br/>(ShapeNet / YCB 等, 归一化到单位球 + 5 档缩放)"] --> MESH["Remesh 成流形 + CoACD 凸分解碰撞网格"]
  MESH --> INIT["初始化手位姿<br/>(在膨胀凸包上采样 → 抖动平移/旋转/关节角)"]
  INIT --> OPT["能量优化 (梯度下降, 少于 6000 迭代)<br/>E_fc + E_dis + E_pen + E_spen + E_joints"]
  OPT --> G["抓取 g = (T, R, θ)"]
  G --> SIM["Isaac Gym 验证<br/>6 个重力方向下 100 步仍接触"]
  G --> PEN["穿透验证<br/>最大穿透深度 ≤ 0.1cm"]
  SIM --> KEEP["通过两项者写入 DexGraspNet"]
  PEN --> KEEP
  KEEP --> BM["基准: 在 DDG / GraspTTA 上训练并评测"]
```

图依据：论文 §III-A 物体准备、§III-B 抓取生成（初始化、反向穿透能量、能量项）、§III-C 抓取验证、§V 基准。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 104/564 |
| 分组 | Datasets |
| 出处 | ICRA 2023 |
| 论文 | <https://ieeexplore.ieee.org/document/10160982/> |
| 项目页 | <https://pku-epic.github.io/DexGraspNet/> |
| 子类 / 象限 | 灵巧手与抓取数据 · 合成数据与数据生成 · 三维物体资源 · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Datasets）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://ieeexplore.ieee.org/document/10160982/) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Datasets** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DexGraspNet」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Datasets**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

数据集过滤要求抓取通过全部六个重力方向且最大穿透不超过 1 mm。基线评估放宽为至少一个方向且穿透小于 5 mm，两个成功率不可直接相较。生成分布仍缺少精细抓取和功能性抓取。

[2210.02697v2 PDF](https://arxiv.org/pdf/2210.02697v2) 的§§III–VII，表 I–IV。快速可微力闭合目标用于合成，物理仿真再过滤抓取。作者区分 Q1、穿透、覆盖和成功，表 III 显示不同方法的多样性与稳定性取舍。详见[原文归档](../../sources/papers/rcl-2210-02697-dexgraspnet-a-large-scale-robotic-dexterous-gras_arxiv_2210_02697.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as grasp_generation/main.py
  participant H as 手模型和物体批次
  participant E as cal_energy
  participant A as Annealing
  U->>H: 初始化候选姿态和接触点
  U->>E: 计算力闭合距离穿透和关节惩罚
  E->>U: 返回能量
  U->>A: 按能量接受或回滚更新
  A->>H: 更新候选
  U->>U: 保存结果供物理验证
```

图覆盖候选抓取合成。Isaac Gym 物理验证是独立的后置步骤。

> 核对依据（2026-12-08）：[`PKU-EPIC/DexGraspNet@bd1b13d7`](https://github.com/PKU-EPIC/DexGraspNet/tree/bd1b13d7248729af117e1d46aaa6266b147a3c7b) 的 [`grasp_generation/README.md`](https://github.com/PKU-EPIC/DexGraspNet/blob/bd1b13d7248729af117e1d46aaa6266b147a3c7b/grasp_generation/README.md)、[`grasp_generation/main.py`](https://github.com/PKU-EPIC/DexGraspNet/blob/bd1b13d7248729af117e1d46aaa6266b147a3c7b/grasp_generation/main.py)、[`grasp_generation/utils/energy.py`](https://github.com/PKU-EPIC/DexGraspNet/blob/bd1b13d7248729af117e1d46aaa6266b147a3c7b/grasp_generation/utils/energy.py)、[`grasp_generation/utils/optimizer.py`](https://github.com/PKU-EPIC/DexGraspNet/blob/bd1b13d7248729af117e1d46aaa6266b147a3c7b/grasp_generation/utils/optimizer.py)。

## 工程实践

区分候选合成规模和经仿真筛选后的规模。换手型时调整碰撞、关节范围和接触参数。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/rcl-2210-02697-dexgraspnet-a-large-scale-robotic-dexterous-gras-project.md)
- [原文归档](../../sources/papers/rcl-2210-02697-dexgraspnet-a-large-scale-robotic-dexterous-gras_arxiv_2210_02697.md)
- [官方实现及版本](../../sources/repos/pku-epic-dexgraspnet.md)
- [`sources/papers/rcl_awesome_wam_2210_02697_dexgraspnet-a-large-scale-robotic-dexter.md`](../../sources/papers/rcl_awesome_wam_2210_02697_dexgraspnet-a-large-scale-robotic-dexter.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://ieeexplore.ieee.org/document/10160982/>
- [arXiv PDF](https://arxiv.org/pdf/2210.02697)：已通读方法部分（实验与附录以略读为准）：§III Dataset Generation Method（A–C）、§V-A 基准方法与 §V-B 指标；§IV、§VI 仅略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://ieeexplore.ieee.org/document/10160982/)
