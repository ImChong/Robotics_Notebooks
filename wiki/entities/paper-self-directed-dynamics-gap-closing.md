---
type: entity
project_id: self-directed-dynamics-gap-closing
tags:
  - paper
  - tactile
  - dexterous
status: complete
updated: 2026-12-12
arxiv: "2611.02691"
project: https://cue-dynamics.github.io/
related:
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/dexterous-kinematics.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
original: ../../sources/papers/last500-20261212-586.md
sources:
  - ../../sources/papers/last500-20261212-586.md
  - ../../sources/papers/self_directed_dynamics_gap_closing_arxiv_2611_02691.md
  - ../../sources/sites/self-directed-dynamics-gap-closing.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
summary: "Self-Directed Dynamics Gap Closing（arXiv:2611.02691）：把视觉重建后的物理不确定性转成主动交互目标，由代理估计摩擦等参数；在台球设置下减少仿真预测误差，并展示真台球桌实验，尚非通用动力学保证。"
---

# Self-Directed Dynamics Gap Closing（arXiv:2611.02691）

**Self-Directed Dynamics Gap Closing**（*Closing the Dynamics Gap through Self-Directed Robotic Interaction*，[arXiv:2611.02691](https://arxiv.org/abs/2611.02691)，[项目页](https://cue-dynamics.github.io/)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「触觉与灵巧操作」组。

## 一句话定义

**把视觉重建后的物理不确定性转成主动交互目标，由代理估计摩擦等参数；在台球设置下减少仿真预测误差，并展示真台球桌实验，尚非通用动力学保证。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Self-Directed Dynamics Gap Closing | Closing the Dynamics Gap through Self-Directed Robotic Interaction | 本文方法 / 基准的简称 |

## 为什么重要

- 机器人自己交互，补上仿真的动力学。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-04）。项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.02691](https://arxiv.org/abs/2611.02691) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 把视觉重建后的物理不确定性转成主动交互目标，由代理估计摩擦等参数；在台球设置下减少仿真预测误差，并展示真台球桌实验，尚非通用动力学保证。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

### 方法流程图

```mermaid
flowchart LR
    A["视觉重建场景"] --> B["评估物理动力学不确定性"]
    B --> C["生成主动交互目标"]
    C --> D["机器人自主物理交互"]
    D --> E["代理估计摩擦等动力学参数"]
    E --> F["更新仿真模型以缩小预测误差"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**机器人自己交互，补上仿真的动力学：把视觉重建后的物理不确定性转成主动交互目标，由代理估计摩擦等参数；在台球设置下减少仿真预测误差，并展示真台球桌实验，尚非通用动力学保证。**

1. 开源边界：**项目页未列 GitHub** — 项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。
2. 核心机制：把视觉重建后的物理不确定性转成主动交互目标，由代理估计摩擦等参数；在台球设置下减少仿真预测误差，并展示真台球桌实验，尚非通用动力学保证。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [tactile-sensing](../concepts/tactile-sensing.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：该研究通过机器人主动物理交互辨识摩擦等未知动力学参数并更新仿真模型，缩小了视觉重建后的仿真预测与真实物理差距。
- [Manipulation](../tasks/manipulation.md)：论文以物体交互操作为载体，通过主动交互策略获取环境物理属性以提升接触后物体运动预测与操控精度。

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-586.md)

- [self_directed_dynamics_gap_closing_arxiv_2611_02691.md](../../sources/papers/self_directed_dynamics_gap_closing_arxiv_2611_02691.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.02691](https://arxiv.org/abs/2611.02691)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.02691)
- [项目页](https://cue-dynamics.github.io/)


## 原文边界核对

实验把机器人自行交互得到的数据用于缩小动力学差距，再以新的轨迹和接触条件评价模型。

减少预测误差是该交互与估计协议内的结果，并未覆盖任意工业设备或故障。

## 工程实践

减少预测误差是该交互与估计协议内的结果，并未覆盖任意工业设备或故障。


## 局限与风险

减少预测误差是该交互与估计协议内的结果，并未覆盖任意工业设备或故障。
