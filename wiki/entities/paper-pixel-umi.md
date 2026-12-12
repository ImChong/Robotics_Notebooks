---
type: entity
project_id: pixel-umi
tags:
  - paper
  - data-collection
  - cross-embodiment
status: complete
updated: 2026-11-04
arxiv: "2611.03647"
project: https://pixel-robot.com/pixel-umi
related:
  - ../concepts/embodied-data-collection-four-layers-taxonomy.md
  - ../tasks/teleoperation.md
  - ../methods/imitation-learning.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
sources:
  - ../../sources/papers/pixel_umi_arxiv_2611_03647.md
  - ../../sources/sites/pixel-umi.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
summary: "Pixel-UMI（arXiv:2611.03647）：把重建场景几何加入人体到机器人的全身重定向，再处理视角误差与动作时延；通过在线人工纠正补足接触信息，适合受限空间中的双臂任务。"
original:
  - ../../sources/papers/next500-20261212-rank-315.md
---

# Pixel-UMI（arXiv:2611.03647）

**Pixel-UMI**（*Pixel-UMI: Learning Environment-Aware Whole-Body Manipulation from Sensorized Human Demonstrations*，[arXiv:2611.03647](https://arxiv.org/abs/2611.03647)，[项目页](https://pixel-robot.com/pixel-umi)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「数据采集与跨形态迁移」组。

## 一句话定义

**把重建场景几何加入人体到机器人的全身重定向，再处理视角误差与动作时延；通过在线人工纠正补足接触信息，适合受限空间中的双臂任务。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Pixel-UMI | Pixel-UMI: Learning Environment-Aware Whole-Body Manipulation from Sensorized Human Demonstrations | 本文方法 / 基准的简称 |
| UMI | Universal Manipulation Interface | 手持通用操作采集接口 |

## 工程实践

示范设备的可达性与下游机器人本体限制必须分别核对；不能从采集质量推断通用部署。

## 局限与风险

示范设备的可达性与下游机器人本体限制必须分别核对；不能从采集质量推断通用部署。

## 为什么重要

- 让人类示范避开机器人的碰撞区。
- 开源结论：**待发布**（步骤 2.5，2026-11-04）。项目页 HTTP 200，标注 Open Sourced Soon!（curl 扫描）。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.03647](https://arxiv.org/abs/2611.03647) |
| **开源** | **待发布** |
| **要点** | 把重建场景几何加入人体到机器人的全身重定向，再处理视角误差与动作时延；通过在线人工纠正补足接触信息，适合受限空间中的双臂任务。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

### 方法流程图

```mermaid
flowchart LR
    A["传感器化人类示范"] --> C["环境感知全身重定向"]
    B["重建场景几何"] --> C
    C --> D["视角误差与动作时延处理"]
    D --> E["在线人工纠正 (补足接触信息)"]
    E --> F["受限空间双臂全身操作策略"]
```

## 源码运行时序图

**不适用（待发布）** — 项目页 HTTP 200，标注 Open Sourced Soon!（curl 扫描）。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**让人类示范避开机器人的碰撞区：把重建场景几何加入人体到机器人的全身重定向，再处理视角误差与动作时延；通过在线人工纠正补足接触信息，适合受限空间中的双臂任务。**

1. 开源边界：**待发布** — 项目页 HTTP 200，标注 Open Sourced Soon!（curl 扫描）。
2. 核心机制：把重建场景几何加入人体到机器人的全身重定向，再处理视角误差与动作时延；通过在线人工纠正补足接触信息，适合受限空间中的双臂任务。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [embodied-data-collection-four-layers-taxonomy](../concepts/embodied-data-collection-four-layers-taxonomy.md)
- [teleoperation](../tasks/teleoperation.md)
- [imitation-learning](../methods/imitation-learning.md)
- [teleoperation](../tasks/teleoperation.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)

## 参考来源

- [pixel_umi_arxiv_2611_03647.md](../../sources/papers/pixel_umi_arxiv_2611_03647.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.03647](https://arxiv.org/abs/2611.03647)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.03647)
- [项目页](https://pixel-robot.com/pixel-umi)


## 一手证据核对：传感示范设计、训练与机器人评测

Pixel-UMI 的人类示范采集提供机身与环境线索，再用于移动操作策略；采集端与机器人执行端是不同系统。

示范设备的可达性与下游机器人本体限制必须分别核对；不能从采集质量推断通用部署。

- [原文核对归档](../../sources/papers/next500-20261212-rank-315.md)。
