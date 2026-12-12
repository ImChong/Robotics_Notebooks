---
type: entity
project_id: skeleton-guided-grasp-auto-labeling
tags:
  - paper
  - manipulation
  - dexterous
status: complete
updated: 2026-12-12
arxiv: "2610.38443"
code: https://github.com/Farbod82/SkelGGCNN
related:
  - ../tasks/manipulation.md
  - ../concepts/dexterous-kinematics.md
  - ../concepts/contact-rich-manipulation.md
  - ../overview/embodied-station-2026-10-30-28-papers-technology-map.md
original:
  - ../../sources/papers/skeleton_guided_grasp_auto_labeling_arxiv_2610_38443.md
sources:
  - ../../sources/papers/skeleton_guided_grasp_auto_labeling_arxiv_2610_38443.md
  - ../../sources/repos/skeleton_guided_grasp_auto_labeling.md
  - ../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md
summary: "Skeleton-Guided Grasp Auto-Labeling（arXiv:2610.38443）：通过直骨架产生两指抓取标签，训练轻量抓取网络，并扩展到点云上的六自由度标注。"
---

# Skeleton-Guided Grasp Auto-Labeling（arXiv:2610.38443）

**Skeleton-Guided Grasp Auto-Labeling**（*Skeleton-Guided Geometry-Aware Auto-Labeling for Robotic Grasping: From 4-DoF Learning to 6-DoF Execution*，[arXiv:2610.38443](https://arxiv.org/abs/2610.38443)，[代码](https://github.com/Farbod82/SkelGGCNN)）来自 [具身智能小站 2026-10-30 盘点](../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md)，属「灵巧操作与抓取」组。

## 一句话定义

**通过直骨架产生两指抓取标签，训练轻量抓取网络，并扩展到点云上的六自由度标注。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Skeleton-Guided Grasp Auto-Labeling | Skeleton-Guided Geometry-Aware Auto-Labeling for Robotic Grasping: From 4-DoF Learning to 6-DoF Execution | 本文方法 / 基准的简称 |

## 为什么重要

- 用几何骨架减少抓取标签的人力成本。数据集准确率、抓取精度与真机成功率衡量不同能力，阅读时需分别比较。
- 开源结论：**已开源**（步骤 2.5，2026-10-30）。仓库可达（git ls-remote）。
- 同期同组工作见 [进度奖励、接触监督与规划验证：具身智能小站 10-30 期 28 篇阅读坐标](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)。

## 核心机制

利用物体轮廓直骨架构造几何抓取关键点，通过对向边界及骨架热图提供中心修正，再训练轻量平面抓取估计器。准三维路径按高度切片产生候选，和可从三维体积直接估计任意接触的模型不是同一设定。

## 源码运行时序图

固定提交 [dd40f00e](https://github.com/Farbod82/SkelGGCNN/tree/dd40f00e814a2d81888b24c64d068eb6f34be67c) 的 `labeler.py`（二维数据制备），不是实机运行。

```mermaid
sequenceDiagram
  participant L as labeler.py
  participant D as DatasetBuilder2D
  participant K as KeypointGeneration
  L->>D: 用输入目录与参数初始化
  D->>D: 发现 RGB 深度与 mask，选择样本并校验形状
  loop 每个合格样本
    D->>K: 传入 mask 与可选梯度参数
    K-->>D: 返回直骨架候选
    D->>D: 保存对应图像与抓取标注
  end
  D-->>L: 汇出训练 CSV
```

## 实验与评测

表 7 的 Kinect GraspNet 比较中，准三维自动标注 Seen/Unseen/Novel 的 AP 是 38.22/33.76/18.33，EconomicGrasp 为 68.21/61.19/25.48；不应把平面推理速度或 Cornell 指标说成六自由度全面领先。

## 与其他工作对比

- 横向索引见 [进度奖励、接触监督与规划验证：具身智能小站 10-30 期 28 篇阅读坐标](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**用几何骨架减少抓取标签的人力成本：数据集准确率、抓取精度与真机成功率衡量不同能力，阅读时需分别比较。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：通过直骨架产生两指抓取标签，训练轻量抓取网络，并扩展到点云上的六自由度标注。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

部署要分别检查分割、深度噪声、抓取中心是否落在实体、颚宽和碰撞，再验证腕部在当前机械臂可达。建议把几何自动标签的覆盖率和执行成功分开记账。

## 局限与风险

堆叠、深度空洞、复杂外廓会让切片轮廓不准；准三维候选范围与被抽取的轮廓相关，不覆盖任意三维几何与夹持姿态。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [embodied-station-2026-10-30-28-papers-technology-map](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)

- [Grasp Pose Estimation](../methods/grasp-pose-estimation.md)：对照相关方法与适用场景。

## 参考来源

- [skeleton_guided_grasp_auto_labeling_arxiv_2610_38443.md](../../sources/papers/skeleton_guided_grasp_auto_labeling_arxiv_2610_38443.md)
- [wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md](../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md)
- [arXiv:2610.38443](https://arxiv.org/abs/2610.38443)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.38443)
- [https://github.com/Farbod82/SkelGGCNN](https://github.com/Farbod82/SkelGGCNN)
