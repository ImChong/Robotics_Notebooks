---
type: entity
tags:
  - paper
  - haptic
  - grasping
  - manipulation
status: complete
updated: 2026-12-12
arxiv: "2609.27695"
related:
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/papers/glotouch-haptic-grasping_arxiv_2609_27695.md
sources:
  - ../../sources/papers/glotouch-haptic-grasping_arxiv_2609_27695.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-09-21_25.md
summary: "GLoTouch（arXiv:2609.27695）：全局探针搜索+局部 visuotactile 与 3D 模型匹配；无外部视觉。"
---

# GLoTouch（arXiv:2609.27695）

**GLoTouch**（*GLoTouch: Global-to-Local Haptic Perception Using a Parallel Gripper for Object Search, Recognition, and Grasping Without External Vision*，[arXiv:2609.27695](https://arxiv.org/abs/2609.27695)）来自 [senlanke 具身运控lab 周更盘点](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-09-21_25.md)（2026-09-21–25）。

## 一句话定义

**全局探针搜索+局部 visuotactile 与 3D 模型匹配；无外部视觉。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |
| MPC | Model Predictive Control | 模型预测控制 |

## 为什么重要

- 平行夹爪触觉范围小，难同时搜索与识别。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["全局探针搜索"]
    N1["接触区域"]
    N2["局部 visuotactile 感知"]
    N3["物体 3D 模型"]
    N4["模型匹配"]
    N5["识别与抓取"]
    N0 --> N1
    N1 --> N2
    N2 --> N4
    N3 --> N4
    N4 --> N5
```

## 核心机制

平行夹爪先握球头被动探针，依靠力接触做容器覆盖搜索和粗轮廓/高度估计；归还探针后用双侧视触觉采集候选物在多个高度上的局部接触，根据给定的目标 STL 网格比较有限窗口形状与夹爪量。外部相机未参与决策，指尖内部成像仍是触觉信号来源。

## 源码运行时序图

**不适用**（截至 2026-09-28 未发布可运行官方代码或待核实）。

## 实验与评测

表 IV 在五对象开发集合的 60 组目标/相位样本上匹配 top-1 为 90.0%；完整五物体检索是仿真 84/100、真机 38/50。表 V 中苹果 10/10、火车 5/10；识别相近形状与夹持倾倒不是同一类错误。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见对应 [周更盘点](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-09-21_25.md) 映射表，勿跨任务直接比 SR |
| **开源状态** | **待发布** — 部署前以项目页/arXiv 为准 |

## 结论

**GLoTouch 把全局搜索与局部触觉识别拆成两阶段。**

1. 开源：**待发布**；勿凭公众号摘要臆断可复现性。
2. 指标须连同实验条件解读（仿真/真机、平台、成功阈值）。
3. 关注 arXiv 版本更新与代码发布。

## 工程实践

验证时保留场景基数、探针偏置、收集模式和夹爪宽度的标定；将首次接触、目标识别和夹持稳定分别记录，避免只用完整试验数掩盖失败环节。真机参数在试验前冻结，不按物体重调。

## 局限与风险

任务给定目标 STL 及已知场景对象个数，五种对象是打印模型；触探可能转动物体，局部接触近似的火车和卡车容易混淆。不是未知开放场景的无模型搜物。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)
- [world-action-models](../concepts/world-action-models.md)

## 参考来源

- [glotouch-haptic-grasping_arxiv_2609_27695.md](../../sources/papers/glotouch-haptic-grasping_arxiv_2609_27695.md)
- [wechat_senlanke_weekly_manipulation_2026-09-21_25.md](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-09-21_25.md)
- [arXiv:2609.27695](https://arxiv.org/abs/2609.27695)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.27695)
