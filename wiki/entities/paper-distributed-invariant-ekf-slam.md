---
type: entity
project_id: distributed-invariant-ekf-slam
tags:
  - paper
  - navigation
  - planning
status: complete
updated: 2026-12-12
arxiv: "2610.31221"
code: https://anonymous.4open.science/r/Joint-CI-for-Distributed-RI-EKF-SLAM-E14B/
related:
  - ../methods/lidar-odometry-fusion.md
  - ../tasks/vision-language-navigation.md
  - ../concepts/sim2real.md
  - ../overview/embodied-station-2026-10-29-58-papers-technology-map.md
original: ../../sources/papers/distributed_invariant_ekf_slam_arxiv_2610_31221.md
sources:
  - ../../sources/papers/distributed_invariant_ekf_slam_arxiv_2610_31221.md
  - ../../sources/repos/distributed_invariant_ekf_slam.md
  - ../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md
summary: "Distributed Invariant EKF SLAM（arXiv:2610.31221）：Joint-CI在接收机器人的误差坐标中构造位姿与公共特征联合估计，再做部分状态协方差交集；仿真及真实数据派生实验检验精度与不确定性一致性。"
---

# Distributed Invariant EKF SLAM（arXiv:2610.31221）

**Distributed Invariant EKF SLAM**（*Consistent Distributed Invariant EKF SLAM with Point and Object Features*，[arXiv:2610.31221](https://arxiv.org/abs/2610.31221)，[代码](https://anonymous.4open.science/r/Joint-CI-for-Distributed-RI-EKF-SLAM-E14B/)）来自 [具身智能小站 2026-10-29 盘点](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)，属「导航、规划与定位」组。

## 一句话定义

**Joint-CI在接收机器人的误差坐标中构造位姿与公共特征联合估计，再做部分状态协方差交集；仿真及真实数据派生实验检验精度与不确定性一致性。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Distributed Invariant EKF SLAM | Consistent Distributed Invariant EKF SLAM with Point and Object Features | 本文方法 / 基准的简称 |

## 为什么重要

- 多机器人共享地图时保留估计一致性。
- 开源结论：**项目页未列 GitHub**（步骤 2.5，2026-10-29）。公众号给出的是 anonymous.4open.science 匿名链接，无法核查为完整公开仓库。
- 同期同组工作见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.31221](https://arxiv.org/abs/2610.31221) |
| **开源** | **项目页未列 GitHub** |
| **要点** | Joint-CI在接收机器人的误差坐标中构造位姿与公共特征联合估计，再做部分状态协方差交集；仿真及真实数据派生实验检验精度与不确定性一致性。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 核心流程图

依据原论文方法部分整理，具体假设和评测条件请参阅原文。

```mermaid
flowchart TD
  A["各机器人本地 RI-EKF 后验"] --> B["邻居机器人后验"]
  C["机器人间相对观测"] --> D["构造接收机器人位姿与公共特征联合估计"]
  B --> D
  D --> E["协方差表达于接收机器人误差坐标"]
  E --> F["部分状态协方差交集融合"]
  A --> F
  F --> G["更新本地后验"]
  G --> H["评估精度与协方差一致性"]
```

## 源码运行时序图

**不适用（项目页未列 GitHub）** — 公众号给出的是 anonymous.4open.science 匿名链接，无法核查为完整公开仓库。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**多机器人共享地图时保留估计一致性：Joint-CI在接收机器人的误差坐标中构造位姿与公共特征联合估计，再做部分状态协方差交集；仿真及真实数据派生实验检验精度与不确定性一致性。**

1. 开源边界：**项目页未列 GitHub** — 公众号给出的是 anonymous.4open.science 匿名链接，无法核查为完整公开仓库。
2. 核心机制：Joint-CI在接收机器人的误差坐标中构造位姿与公共特征联合估计，再做部分状态协方差交集；仿真及真实数据派生实验检验精度与不确定性一致性。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

只发送公共特征子集可控消息随共同特征数的平方增长。评测同时记录 NEES 和覆盖率：小 RMSE 不代表协方差可信。

## 局限与风险

一致性分析是一阶且要求本地后验一致。YCB-Video 以同条记录的相机轨迹分三段，观测再加噪，不是三台移动机器人的在线数据实跑。

### 原文证据核对

表 I 普通点图的双机位置 RMSE 为 1.49/0.55 m（Joint-CI），对照 Pose-CI 为 1.55/0.67 m；每方向每事件消息 4,792 B 对 216 B。

## 关联页面

- [locomotion](../methods/lidar-odometry-fusion.md)
- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [sim2real](../concepts/sim2real.md)
- [embodied-station-2026-10-29-58-papers-technology-map](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)

## 参考来源

- [distributed_invariant_ekf_slam_arxiv_2610_31221.md](../../sources/papers/distributed_invariant_ekf_slam_arxiv_2610_31221.md)
- [wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)
- [arXiv:2610.31221](https://arxiv.org/abs/2610.31221)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.31221)
- [https://anonymous.4open.science/r/Joint-CI-for-Distributed-RI-EKF-SLAM-E14B/](https://anonymous.4open.science/r/Joint-CI-for-Distributed-RI-EKF-SLAM-E14B/)
