---
type: entity
project_id: recontact
tags:
  - paper
  - tactile
  - dexterous
status: complete
updated: 2027-01-02
arxiv: "2611.02968"
project: https://recontact-robot.github.io/
related:
  - ../methods/robotic-manipulation-systems.md
  - ../tasks/manipulation.md
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/dexterous-kinematics.md
  - ../concepts/motion-retargeting.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
original: ../../sources/papers/recontact_arxiv_2611_02968.md
sources:
  - ../../sources/papers/recontact_arxiv_2611_02968.md
  - ../../sources/sites/recontact.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
summary: "ReContact（arXiv:2611.02968）：从视频恢复物体中心的接触计划，再学习锚点、力向和滑移模式；用于遮挡下的换抓与支撑转移，仿真统计和G1真机展示需要分开理解。"
authors:
  - "Zhongkai Gu"
  - "Yang Liu"
  - "Wei Zhu"
  - "Mitsuhiro Hayashibe"
---

# ReContact（arXiv:2611.02968）

**ReContact**（*ReContact: Reconstruct and Retarget Human Contacts from Video for Contact-Rich Humanoid Manipulation*，[arXiv:2611.02968](https://arxiv.org/abs/2611.02968)，[项目页](https://recontact-robot.github.io/)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「触觉与灵巧操作」组。

> 署名核对（2027-01-02）：[arXiv:2611.02968v1 作者元数据](https://arxiv.org/abs/2611.02968v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**从视频恢复物体中心的接触计划，再学习锚点、力向和滑移模式；用于遮挡下的换抓与支撑转移，仿真统计和G1真机展示需要分开理解。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ReContact | ReContact: Reconstruct and Retarget Human Contacts from Video for Contact-Rich Humanoid Manipulation | 本文方法 / 基准的简称 |

## 为什么重要

- 人形换抓时，不能只模仿物体轨迹。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-04）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.02968](https://arxiv.org/abs/2611.02968) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 从视频恢复物体中心的接触计划，再学习锚点、力向和滑移模式；用于遮挡下的换抓与支撑转移，仿真统计和G1真机展示需要分开理解。 |
| **文内指标** | 以下判断以固定版本原文为准，协议与数字列于对比小节。 |

### 方法流程图

```mermaid
flowchart LR
    A["人类操作视频"] --> B["重建物体中心的接触计划"]
    B --> C["学习接触锚点、力向与滑移模式"]
    C --> D["重定向至人形控制器"]
    D --> E["遮挡下的换抓与支撑转移"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 以下判断以固定版本原文为准，协议与数字列于对比小节。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

表 II(a) 大腿支撑换抓的仿真完成度 89.0±8.6%、成功率 83.52±5.20%，两指标分开。Fig. 8–9 是实机技能与复合展示，不是相同分母的复验。

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**人形换抓时，不能只模仿物体轨迹：从视频恢复物体中心的接触计划，再学习锚点、力向和滑移模式；用于遮挡下的换抓与支撑转移，仿真统计和G1真机展示需要分开理解。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：从视频恢复物体中心的接触计划，再学习锚点、力向和滑移模式；用于遮挡下的换抓与支撑转移，仿真统计和G1真机展示需要分开理解。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

训练与验收应分开记录是否完成、锚点实现、物体轨迹和施力方向。实机 50 Hz，部分任务用标记定位，换抓序列使用初始化时锁存的名义物体位姿。

## 局限与风险

实机并未在所有过程中在线追踪物体；走路依赖既有控制器和预计算路线，不代表整套视觉语言导航或完全同协议零样本。

## 关联页面

- [tactile-sensing](../concepts/tactile-sensing.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [motion-retargeting](../concepts/motion-retargeting.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)
- [Robot Motion Retargeting Workflow · 机器人动作重定向流程](../methods/robot-motion-retargeting-workflow.md)：ReContact 从人类操作视频重建以物体为中心的接触计划并重定向至人形控制器，强调保留接触锚点与力向约束。
- [Manipulation](../tasks/manipulation.md)：通过学习接触锚点、施力方向与滑移模式，提升人形机器人在遮挡条件下完成换抓与支撑转移等操作任务的能力。

## 参考来源

- [recontact_arxiv_2611_02968.md](../../sources/papers/recontact_arxiv_2611_02968.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.02968](https://arxiv.org/abs/2611.02968)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.02968)
- [项目页](https://recontact-robot.github.io/)
