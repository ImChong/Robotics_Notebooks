---
type: entity
project_id: kld-sampling-fox-2001
venue: "NIPS 2001"
url: https://papers.neurips.cc/paper_files/paper/2001/file/c5b2cebf15b205503560c4e8e6d1ea78-Paper.pdf
tags: [paper, localization, navigation, particle-filter, uw]
status: complete
updated: 2026-12-29
summary: "以 KL 散度误差界和离散有效 bin 数决定每次粒子数，而非固定数量或仅依据观测权重。"
original:
  - ../../sources/papers/kld-sampling-fox-nips-2001.md
sources:
  - ../../sources/papers/kld-sampling-fox-nips-2001.md
related:
  - ../methods/lidar-odometry-fusion.md
  - ../methods/robot-state-estimation-workflow.md
  - ./nav2-amcl.md
---

# KLD-Sampling: Adaptive Particle Filters (NIPS 2001)

## 一句话定义

按粒子在状态空间占据的离散格数 $k$ 动态控制所需样本数，使离散多项分布估计的 KL 散度误差在指定置信水平和渐近条件下受限。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| KLD | Kullback–Leibler Divergence | 概率分布差异 |
| MLE | Maximum Likelihood Estimation | 极大似然估计 |
| SISR | Sequential Importance Sampling with Resampling | 序贯重要性采样及重采样 |
| PF | Particle Filter | 粒子滤波 |

## 为什么重要

粒子数量固定过小会丢失候选，过大则计算赶不上观测。相似走廊多峰分布与正确位置处的单峰分布可能拥有近似相同的平均观测似然，而复杂程度不同。KLD 以占据的 bin 数显式衡量分布支持范围。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 / 机构 | Dieter Fox；华盛顿大学（University of Washington） |
| 发表 | NIPS 2001，Advances in Neural Information Processing Systems 14，官方 8 页 PDF |
| 实验 | Pioneer，声呐与轮编码器，54 m × 18 m 办公环境；bin 0.5 m × 0.5 m × 10°，最大 100,000 粒子 |
| 源码 | 无经核实的原论文作者代码；Nav2 另有独立实现 |

## 核心原理

原文 Eq.6：$n=\chi^2_{k-1,1-\delta}/(2\epsilon)$。Wilson–Hilferty 正态近似（Eq.7）：

$n\approx\frac{k-1}{2\epsilon}\left(1-\frac{2}{9(k-1)}+z_{1-\delta}\sqrt{\frac{2}{9(k-1)}}\right)^3.$

其中 $\epsilon$ 为离散多项分布 MLE 与真实分布之间的 KL 误差要求，$z_{1-\delta}$ 是标准正态分位数而不是概率本身。推导依赖离散分布及渐近卡方统计；真实后验未知，实际用采样过程中出现的非空 bin 数估计支持数。每产生一个样本便检查 bin 占据，再重新计算停止阈值，最终归一化。Nav2 在重采样阶段据新集合 kd-tree 的叶子数动态计算，并有粒子数上下限，不能将理论界直接转换为位置误差界或无条件保证。

```mermaid
flowchart TD
  A["初始化空的输出集合和 bin 表"] --> B["抽取上一代粒子并运动采样"]
  B --> C["计算观测权重和占据 bin"]
  C --> D["按 k、epsilon、z 算所需样本数"]
  D --> E{"样本数足够？"}
  E -->|否| B
  E -->|是| F["权重归一化"]
```

## 评测与采样方法对比

近似后验实验忽略实时约束，200,000 粒子的参考后验并非数学真值。16 次全局定位、每次约 150 个时刻对比：KLD 约 3,000 粒子达到 KL <0.25，固定采样约 50,000，基于似然约 36,000，分别约为 6% 和 8.3%。实时实验考虑数据时间戳及计算引起的丢帧，三方法误差曲线呈 U 型：最低平均 44 cm（KLD）、79 cm（似然）、114 cm（固定）。参考位置来自激光测距定位，非独立测量真值。上述是作者早期声呐实验，不是 Nav2 的现代 2D 激光定位指标。

## 工程实践

量化跟踪精度时同时记录每次重采样的实际 N、bin 数、CPU/P95 延迟和未处理扫描数。要核对代码的 $z$ 参数语义，而不是盲目把 99% 写成 0.99；Nav2 Humble 1.1.18 默认值与实际分位数用法的区别见实现页。

## 源码运行时序图

不适用：本论文原始可运行实现未核实，算法流程图仅对应原文。Nav2 AMCL 独立代码调用链见实现节点。

## 局限与风险

离散 bin 尺寸、有限的最大粒子数、采样覆盖和模型错配都会影响实际结果。低 KL 误差并不意味着对真值位姿误差小；如果整个后验建模错误，采样更准确仍可能定位错误。

## 结论

KLD-Sampling 解决的是样本预算与后验复杂度之间的权衡，不是故障恢复或建图算法。

## 关联页面

- [里程计与激光融合](../methods/lidar-odometry-fusion.md)
- [状态估计流程](../methods/robot-state-estimation-workflow.md)
- [Nav2 AMCL Humble 实现](nav2-amcl.md)

## 参考来源

- [原文精读归档](../../sources/papers/kld-sampling-fox-nips-2001.md)

## 推荐继续阅读

- [官方 NIPS PDF](https://papers.neurips.cc/paper_files/paper/2001/file/c5b2cebf15b205503560c4e8e6d1ea78-Paper.pdf)
- [MCL 1999](paper-mcl-1999.md)
