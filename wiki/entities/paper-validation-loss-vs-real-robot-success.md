---
type: entity
project_id: validation-loss-vs-real-robot-success
tags:
  - paper
  - vla
  - policy-deployment
status: complete
updated: 2026-12-12
arxiv: "2611.00283"
project: https://huggingface.co/datasets/fysical/greenball_pool_225_v1
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../overview/embodied-station-2026-11-03-49-papers-technology-map.md
sources:
  - ../../sources/papers/health-rank500-389-validation-loss-vs-real-robot-success.md
  - ../../sources/papers/validation_loss_vs_real_robot_success_arxiv_2611_00283.md
  - ../../sources/sites/validation-loss-vs-real-robot-success.md
  - ../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md
summary: "Validation Loss vs Real-Robot Success（arXiv:2611.00283）：在低成本机械臂上比较多类模仿策略的离线误差与闭环成功表现，揭示静止不动等失败无法由专家示范验证集充分暴露，提醒慎用损失跨模型排名。"
original: ../../sources/papers/health-rank500-389-validation-loss-vs-real-robot-success.md
---

# Validation Loss vs Real-Robot Success（arXiv:2611.00283）

**Validation Loss vs Real-Robot Success**（*Does Validation Loss Predict Real-Robot Success? Evidence from Four Imitation-Learning Policies on a Low-Cost Arm*，[arXiv:2611.00283](https://arxiv.org/abs/2611.00283)，[项目页](https://huggingface.co/datasets/fysical/greenball_pool_225_v1)）来自 [具身智能小站 2026-11-03 盘点](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)，属「策略学习与部署」组。

## 一句话定义

**在低成本机械臂上比较多类模仿策略的离线误差与闭环成功表现，揭示静止不动等失败无法由专家示范验证集充分暴露，提醒慎用损失跨模型排名。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Validation Loss vs Real-Robot Success | Does Validation Loss Predict Real-Robot Success? Evidence from Four Imitation-Learning Policies on a Low-Cost Arm | 本文方法 / 基准的简称 |

## 为什么重要

- 验证损失低，不等于真机成功。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-11-03）。公众号项目页入口为 Hugging Face 数据集页（HTTP 200），未见代码仓库。
- 同期同组工作见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.00283](https://arxiv.org/abs/2611.00283) |
| **开源** | **项目页未列 GitHub** |
| **要点** | 在低成本机械臂上比较多类模仿策略的离线误差与闭环成功表现，揭示静止不动等失败无法由专家示范验证集充分暴露，提醒慎用损失跨模型排名。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

### 方法流程图

```mermaid
flowchart LR
    A["专家示范数据集"] --> B["训练四类模仿学习策略"]
    B --> C["计算离线验证集损失"]
    B --> D["低成本机械臂真机闭环部署评测"]
    C --> E["对比离线误差与真机闭环成功率 (揭示静止不动等失败)"]
    D --> E
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 公众号项目页入口为 Hugging Face 数据集页（HTTP 200），未见代码仓库。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**验证损失低，不等于真机成功：在低成本机械臂上比较多类模仿策略的离线误差与闭环成功表现，揭示静止不动等失败无法由专家示范验证集充分暴露，提醒慎用损失跨模型排名。**

1. 开源边界：**项目页未列 GitHub** — 公众号项目页入口为 Hugging Face 数据集页（HTTP 200），未见代码仓库。
2. 核心机制：在低成本机械臂上比较多类模仿策略的离线误差与闭环成功表现，揭示静止不动等失败无法由专家示范验证集充分暴露，提醒慎用损失跨模型排名。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

比较验证损失时记录真实反复试验和各策略预测时域，不凭最低损失选部署权重。

## 局限与风险

仅一台 SO-101、一个抓放任务和一个实验室，不是普遍规律。

## 一手资料复核

§9说明大多数检查点只有10次真机试验，单个检查点离散不确定度约±15个百分点，且各策略动作预测时域为24到100步。

仅一台 SO-101、一个抓放任务和一个实验室，不是普遍规律。

## 关联页面

- [vla](../methods/vla.md)
- [imitation-learning](../methods/imitation-learning.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [embodied-station-2026-11-03-49-papers-technology-map](../overview/embodied-station-2026-11-03-49-papers-technology-map.md)

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-rank500-389-validation-loss-vs-real-robot-success.md)

- [validation_loss_vs_real_robot_success_arxiv_2611_00283.md](../../sources/papers/validation_loss_vs_real_robot_success_arxiv_2611_00283.md)
- [wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md](../../sources/blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)
- [arXiv:2611.00283](https://arxiv.org/abs/2611.00283)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.00283)
- [项目页](https://huggingface.co/datasets/fysical/greenball_pool_225_v1)
