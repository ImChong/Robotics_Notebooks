---
type: entity
tags: [paper, perception, aerial, event-camera]
status: complete
updated: 2027-01-02
arxiv: "2609.11920"
code: https://github.com/grasp-lyrl/evperiscope
related:
  - ../methods/vla.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../overview/dexterous-wm-humanoid-14-papers-technology-map.md
  - ../overview/vla-tamp-planning-11-papers-technology-map.md
original:
  - ../../sources/papers/next-inbound-health-20261212-209.md
sources:
  - ../../sources/papers/next-inbound-health-20261212-209.md
  - ../../sources/papers/evperiscope_arxiv_2609_11920.md
  - ../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md
  - ../../sources/blogs/wechat_embodied_station_11_papers_vla_tamp_planning_2026-09-14.md
summary: "地面机器人事件相机追踪旋翼实现空地无标记相对定位；田野测试含 15 mph 风与夜间。"
authors:
  - "Dexter Ong"
  - "Vijay Kumar"
  - "Pratik Chaudhari"
---

# EVPeriscope（arXiv:2609.11920）

**EVPeriscope**（[EVPeriscope: Extended Perception across Aerial and Ground Vehicles with Event-based Propeller Tracking](https://arxiv.org/abs/2609.11920)）来自 [具身智能小站 14 篇盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md) 与 [11 篇 VLA/TAMP 盘点](../../sources/blogs/wechat_embodied_station_11_papers_vla_tamp_planning_2026-09-14.md)。地面机器人事件相机追踪旋翼实现空地无标记相对定位；田野测试含 15 mph 风与夜间。

> 署名核对（2027-01-02）：[arXiv:2609.11920v1 作者元数据](https://arxiv.org/abs/2609.11920v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**无人机作地面机器人「空中潜望镜」，用事件相机追踪旋翼高频信号扩展感知。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| WM | World Model | 预测未来观测或表征的动力学模型 |
| IL | Imitation Learning | 模仿学习 |
| RL | Reinforcement Learning | 强化学习 |
| DoF | Degrees of Freedom | 自由度 |

## 为什么重要

- 纳入本期 **灵巧手 / 世界模型 / 人形控制 / VLA** 主线之一。
- 开源状态：**已开源**（步骤 2.5 核查，2026-09-11）。
- 与 [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md) 中同类工作可横向对照。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.11920](https://arxiv.org/abs/2609.11920) |
| **项目页** | https://ongdexter.github.io/evperiscope |
| **代码/资源** | https://github.com/grasp-lyrl/evperiscope |
| **开源** | **已开源** |
| **文内指标** | 田野测试覆盖最高 15 mph 风速与夜间条件。 |


## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 用户/脚本
  participant R as 官方仓库入口
  participant M as 模型/规划器
  participant E as 仿真或真机环境
  U->>R: clone + 安装依赖
  U->>M: 加载配置/权重
  U->>E: rollout / 规划 / 控制
  M-->>E: 动作或轨迹
  E-->>U: 成功率/指标日志
```


## 实验与评测

| 项 | 文内口径 |
|----|----------|
| 要点 | 田野测试覆盖最高 15 mph 风速与夜间条件。 |

- **读法：** 本页为清单摘要，上表取自 [公众号盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md) 与项目页；具体对照方法、任务集与逐项指标以 **原文 PDF** 为准（[参考来源](#参考来源)）。

## 与其他工作对比

- **[AprilTag](./april-tag.md) 等 **有标记** 相对定位** — 需在目标上贴码、受光照与运动模糊限制；EVPeriscope 用事件相机直接追踪 **旋翼本身的高频信号**，无需额外标记。
- **普通 RGB 相机做空地相对定位** — 动态范围与运动模糊在夜间/强风下劣化；事件相机的高时间分辨率是文内田野测试（最高 15 mph 风速、夜间）成立的前提。
- **[微扫视启发事件相机（AMI-EV）](./paper-microsaccade-inspired-event-camera.md)** — 同为事件相机应用，但那条线改造 **传感器前端**（旋转楔形棱镜让静态场景产生事件）；EVPeriscope 不改传感器，改的是 **系统架构**——把无人机当地面机器人的「空中潜望镜」。
- **[CAP](./paper-cap-perception-blind-humanoid.md)** — 同样面对感知受限，但 CAP 在 **既有传感** 内做表征去噪与退化训练；EVPeriscope 选择 **增补外部视角** 扩展可观测性。
- **[机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)** — 该指南按「传感 → 表征 → 降级策略」分层；EVPeriscope 属 **传感层异构扩展**（事件相机 + 空地协同）一档。

- **读法：** 以上为知识库内 **路线级** 对照；与原文 baseline 的逐项定量比较与田野测试协议以 **原文 PDF** 为准（[参考来源](#参考来源)）。

## 结论

**EVPeriscope 适合作为本期「已开源」边界下的快速索引页，部署前请核对仓库/README 可运行性。**

1. 核心贡献：无人机作地面机器人「空中潜望镜」，用事件相机追踪旋翼高频信号扩展感知。
2. 开源结论：**已开源** — 以项目页实际链接为准（入库日 2026-09-11）。
3. 横向对照见 [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md)，避免与同 arXiv 重复造页。

## 工程实践

评估时把定位误差、光照条件和是否使用外部状态信息作为三个单独记录字段。

## 局限与风险

单一平台和夜间辅助观测不能证明通用弱光自主能力。

### 原文核对：证据与适用边界

表 1 报相对定位 RMSE，不是自动停靠成功率；夜间试验用 GPS 辅助状态估计，白天对照与夜间条件不可直接混用。

单一平台和夜间辅助观测不能证明通用弱光自主能力。

## 关联页面

- [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md)
- [11 篇 VLA/TAMP 技术地图](../overview/vla-tamp-planning-11-papers-technology-map.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)
- [Generative World Models](../methods/generative-world-models.md)
- [Manipulation](../tasks/manipulation.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 本页属该链路传感层的异构扩展（事件相机 + 空地协同）
- [微扫视启发事件相机（AMI-EV）](./paper-microsaccade-inspired-event-camera.md) — 事件相机传感器侧改造对照

## 参考来源

- [固定版原文核对](../../sources/papers/next-inbound-health-20261212-209.md)

- [evperiscope_arxiv_2609_11920.md](../../sources/papers/evperiscope_arxiv_2609_11920.md)
- [wechat 14篇盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)
- [wechat 11篇 VLA/TAMP 盘点](../../sources/blogs/wechat_embodied_station_11_papers_vla_tamp_planning_2026-09-14.md)
- [arXiv:2609.11920](https://arxiv.org/abs/2609.11920)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.11920)
- [项目页/资源](https://ongdexter.github.io/evperiscope)
- [代码/资源](https://github.com/grasp-lyrl/evperiscope)
