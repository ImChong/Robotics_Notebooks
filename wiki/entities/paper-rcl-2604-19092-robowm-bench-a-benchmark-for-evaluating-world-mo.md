---
type: entity
tags:
- paper
- awesome-world-action-models-rcl
- rcl-wam-catalog
- world-models
- survey-curated
- embodied-wm-six-routes
status: complete
updated: 2027-01-02
arxiv: '2604.19092'
venue: '2026'
summary: RoboWM-Bench evaluates whether generated manipulation videos can be converted into robot actions that complete tasks in simulation. Separate human-hand retargeting and robot inverse-dynamics interfaces expose failures hi
related:
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/generative-world-models.md
- ../methods/vla.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
- ../overview/embodied-wm-six-routes-technology-map.md
- ../overview/embodied-wm-route-outlook.md
- ../concepts/world-action-models.md
sources:
- ../../sources/papers/rcl_awesome_wam_2604_19092_robowm-bench-a-benchmark-for-evaluating.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
- ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
- ../../sources/repos/fffstrong-robowm-bench.md
- ../../sources/papers/rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo_arxiv_2604_19092.md
- ../../sources/sites/rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo-project.md
project_id: rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo
original:
  - ../../sources/papers/rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo_arxiv_2604_19092.md
authors:
  - "Feng Jiang"
  - "Yang Chen"
  - "Kyle Xu"
  - "Yuchen Liu"
  - "Haifeng Wang"
  - "Zhenhao Shen"
  - "Jasper Lu"
  - "Shengze Huang"
  - "Yuanfei Wang"
  - "Chen Xie"
  - "Ruihai Wu"
institutions: [pku, tsinghua]
---

# RoboWM-Bench

**RoboWM-Bench: A Benchmark for Evaluating World Models in Robotic Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 052/564** 篇，分组 **Benchmarks & simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2604.19092v2 作者元数据](https://arxiv.org/abs/2604.19092v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2604.19092v2) 中明确匹配的已注册机构：Peking University、Tsinghua University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

RoboWM-Bench evaluates whether generated manipulation videos can be converted into robot actions that complete tasks in simulation. Separate human-hand retargeting and robot inverse-dynamics interfaces expose failures hidden by plausible imagery. Reliability tests support these interfaces on real demonstrations, but...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

| MPC | Model Predictive Control | 滚动时域优化选动作 |

## 为什么重要

- RoboWM-Bench evaluates whether generated manipulation videos can be converted into robot actions that complete tasks in simulation. Separate human-hand retargeting and robot inverse-dynamics interfaces expose failures hidden by plausible imagery. Reliability tests support these interfaces on real demonstrations, but...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 052/564 |
| 分组 | Benchmarks & simulators |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2604.19092> |
| 子类 / 象限 | 世界模型评测基准 · 机器人操作基准 · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RoboWM-Bench evaluates whether generated manipulation videos can be converted into robot actions that complete tasks in simulation. Separate human-hand retargeting and robot inverse-dynamics interfaces expose failures hidden by plausible imagery. Reliability tests support these interfaces on real demonstrations, but...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

### 方法流程图

```mermaid
flowchart TD
  VID["世界模型生成的机器人操作视频"] --> IFACE{"动作还原接口"}
  IFACE -->|"接口 1"| RET["人手重定向 (Human-Hand Retargeting)"]
  IFACE -->|"接口 2"| IDM["机器人逆动力学接口 (Robot IDM)"]
  RET --> ACT["转换后的机器人动作"]
  IDM --> ACT
  ACT --> EXEC["仿真 / 真机任务执行评测 (暴露画面逼真但不可执行的失败)"]
```

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2604.19092) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Benchmarks & simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「RoboWM-Bench」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Benchmarks & simulators**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

表 2 的真实视频回放中，人手重定向平均 97.1%，仿真预训练后再用真实轨迹适配的 IDM 为 95.7%，仅用真实轨迹为 71.4%。手部接触边界会影响回放结果，附录 F 对比后未使用估计深度。

[2604.19092v2 PDF](https://arxiv.org/pdf/2604.19092v2) 的§§3–4，表 1–2，实到仿一致性与执行附录。人手生成视频经重定向转换，机器人视频通过逆动力学估计动作，两条分支最终在重建仿真中统一做执行验证。详见[原文归档](../../sources/papers/rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo_arxiv_2604_19092.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as eval_franka.py
  participant D as 复放输入
  participant E as lehome 环境
  participant L as LeRobotDataset
  U->>D: 读取任务配置与动作
  D->>U: 返回待执行序列
  U->>E: 初始化然后逐步执行动作
  E->>U: 回传观察和执行状态
  U->>L: 启用记录时写入帧与 episode
```

图覆盖机器臂动作复放。人手轨迹重定向与执行评测的输入不同。

> 核对依据（2026-12-08）：[`fffstrong/RoboWM-Bench@0a8b0eab`](https://github.com/fffstrong/RoboWM-Bench/tree/0a8b0eab3ebfb7993f6ab895f12eac41dfefa1c1) 的 [`scripts/robot/replay_franka.py`](https://github.com/fffstrong/RoboWM-Bench/blob/0a8b0eab3ebfb7993f6ab895f12eac41dfefa1c1/scripts/robot/replay_franka.py)、[`scripts/robot/eval_franka.py`](https://github.com/fffstrong/RoboWM-Bench/blob/0a8b0eab3ebfb7993f6ab895f12eac41dfefa1c1/scripts/robot/eval_franka.py)。

## 工程实践

分别报告视频感知质量、动作提取误差与任务级成功率。真实与仿真结果的一致性有单独抽样核查。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 项目资源与工程补充

### 核心信息

| 项 | 内容 |
|----|------|
| **路线** | 趋势与判断 |
| **出处** | （策展文未给 arXiv；以原文为准） |
| **文内角色** | 把生成行为还原为机器人动作并在真机执行评测。 |

### 实验与评测

- **本页无量化数字**：六路线综述只给出该工作在 taxonomy 中的定位，未转述实验表格；成功率、消融与实机协议以 [综述原文](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) 指向的论文 / 项目页为准。
- **该路线该看的指标**：该判断本身能否被复现——即所提指标 / 数据是否真的改变了对策略优劣的排序。
- **综述的评价取向**：按文内判断「评价从画质转向行动效用」，读实验时先问预测是否改善了真实执行，再看画面观感（见 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)）。

## 关联页面

- [相关纵深路线](../../roadmap/depth-wam.md)
- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [趋势与判断 分类 hub](../overview/embodied-wm-route-outlook.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)

- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [vla](../methods/vla.md)
- [locomotion](../tasks/locomotion.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo-project.md)
- [原文归档](../../sources/papers/rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo_arxiv_2604_19092.md)
- [官方实现及版本](../../sources/repos/fffstrong-robowm-bench.md)
- [`sources/papers/rcl_awesome_wam_2604_19092_robowm-bench-a-benchmark-for-evaluating.md`](../../sources/papers/rcl_awesome_wam_2604_19092_robowm-bench-a-benchmark-for-evaluating.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2604.19092>

- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2604.19092)

- [具身世界模型六路线原文](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ)
