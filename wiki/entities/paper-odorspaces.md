---
type: entity
project_id: odorspaces
tags:
  - paper
  - navigation
  - human-robot-interaction
status: complete
updated: 2026-12-12
arxiv: "2611.05738"
related:
  - ../tasks/vision-language-navigation.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
sources:
  - ../../sources/papers/health-next500-445-odorspaces.md
  - ../../sources/papers/odorspaces_arxiv_2611_05738.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "OdorSpaces（arXiv:2611.05738）：泄漏的丙烷沿地面扩散，火源上方的气体则会上升。"
original: ../../sources/papers/health-next500-445-odorspaces.md
---

# OdorSpaces（arXiv:2611.05738）

**OdorSpaces**（*OdorSpaces: Visual-Olfactory Embodied Navigation in 3D Environments*，[arXiv:2611.05738](https://arxiv.org/abs/2611.05738)）来自 [具身智能小站 2026-11-05 盘点](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)，属「移动导航与人机交互」组。

## 一句话定义

**泄漏的丙烷沿地面扩散，火源上方的气体则会上升。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OdorSpaces | OdorSpaces: Visual-Olfactory Embodied Navigation in 3D Environments | 本文方法 / 基准的简称 |
| 3D | 3D | 三维 |

## 为什么重要

- 机器人怎样循着气味找漏点。OdorSpaces 把气体输运接入室内导航仿真，让机器人结合相机和沿途浓度读数寻源，并分别评估这两种情形。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-05）。公众号仅给论文链接，未见项目页或代码入口。
- 同期同组工作见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.05738](https://arxiv.org/abs/2611.05738) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 泄漏的丙烷沿地面扩散，火源上方的气体则会上升。 |
| **文内指标** | 公众号转述：OdorSpaces 把气体输运接入室内导航仿真，让机器人结合相机和沿途浓度读数寻源，并分别评估这两种情形。 |

### 方法流程图

```mermaid
flowchart LR
    A["3D 室内导航仿真与气体输运模型"] --> B["相机视觉观测"]
    A --> C["沿途气体浓度读数"]
    B --> D["视觉-嗅觉导航策略"]
    C --> D
    D --> E["3D 环境中气体泄漏源定位"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 公众号仅给论文链接，未见项目页或代码入口。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号转述：OdorSpaces 把气体输运接入室内导航仿真，让机器人结合相机和沿途浓度读数寻源，并分别评估这两种情形。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**机器人怎样循着气味找漏点：OdorSpaces 把气体输运接入室内导航仿真，让机器人结合相机和沿途浓度读数寻源，并分别评估这两种情形。**

1. 开源边界：**项目页未列 GitHub** — 公众号仅给论文链接，未见项目页或代码入口。
2. 核心机制：泄漏的丙烷沿地面扩散，火源上方的气体则会上升。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

将其当虚拟环境的多传感导航基准，只对照数据与指标，不用于现实污染源排查部署。

## 局限与风险

结果依赖模拟气味场和传感器假设，不能替代真实应急、消防或气体分析。

## 一手资料复核

表 1 和表 2 是不同的模拟环境告警源场景；分别报告 Replica 和 Matterport3D 的 SPL 与最终距离，不把两列平均为一个安全指标。

结果依赖模拟气味场和传感器假设，不能替代真实应急、消防或气体分析。

## 关联页面

- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [locomotion](../tasks/locomotion.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-05-43-papers-technology-map](../overview/embodied-station-2026-11-05-43-papers-technology-map.md)

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-next500-445-odorspaces.md)

- [odorspaces_arxiv_2611_05738.md](../../sources/papers/odorspaces_arxiv_2611_05738.md)
- [wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md](../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)
- [arXiv:2611.05738](https://arxiv.org/abs/2611.05738)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.05738)
