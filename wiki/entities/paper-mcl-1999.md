---
type: entity
project_id: mcl-fox-1999
venue: "AAAI 1999"
url: https://www.cs.cmu.edu/~thrun/papers/fox.aaai99.pdf
tags: [paper, localization, navigation, particle-filter, cmu, bonn]
status: complete
updated: 2026-12-29
summary: "使用加权随机位姿样本表示地图定位后验，兼顾多峰全局定位、实时跟踪与丢失恢复。"
original:
  - ../../sources/papers/mcl-fox-aaai-1999.md
sources:
  - ../../sources/papers/mcl-fox-aaai-1999.md
related:
  - ../methods/lidar-odometry-fusion.md
  - ../methods/robot-state-estimation-workflow.md
  - ./nav2-amcl.md
---

# Monte Carlo Localization: Efficient Position Estimation for Mobile Robots (AAAI 1999)

## 一句话定义

在已知地图下以带权的 $(x,y,\theta)$ 粒子近似机器人位姿后验，而非维护完整栅格概率表或单个高斯分布。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCL | Monte Carlo Localization | 蒙特卡洛定位 |
| PF | Particle Filter | 粒子滤波 |
| SIR | Sampling Importance Resampling | 采样、重要性加权、重采样 |
| EKF | Extended Kalman Filter | 扩展卡尔曼滤波 |

## 为什么重要

相似走廊可产生多个离散位姿候选。单一均值可能落在错误的走廊中间；粒子可以暂时保留多个模式，待有区分度的观测再聚集。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Dieter Fox、Wolfram Burgard、Frank Dellaert、Sebastian Thrun |
| 机构 | 卡内基梅隆大学（Carnegie Mellon University）、波恩大学（University of Bonn） |
| 发表 | AAAI 1999；作者 CMU 原始 PDF，6 页 |
| 证据 | 实验为记录传感器数据、注明实时或非实时条件，非 Nav2 当前运行指标 |

## 核心原理

贝叶斯运动预测把之前后验和动作条件转移模型积分：
$\bar b_t(x)=\int p(x\mid u_t,x')b_{t-1}(x')dx'$。地图观测校正：$b_t(x)=\eta p(z_t\mid x,m)\bar b_t(x)$。每个样本在上一代粒子中依权重抽取，再用带噪里程计转移采样，最后用传感器似然加权及归一化。

原文自适应样本数以未归一化权重和达到阈值为停止规则；惊讶时权重较小，可能需要更多粒子。这里不是后来 NIPS 2001 的 KLD 采样。少量全图均匀样本用于追踪丢失后重新定位。有限样本近似无法保证真值始终被覆盖。

```mermaid
flowchart LR
  A["上一时刻加权粒子"] --> B["依权重重采样"]
  B --> C["带噪运动预测"]
  U["里程计动作"] --> C
  C --> D["根据观测地图似然赋权"]
  S["传感器与地图"] --> D
  D --> E["归一化并保存粒子"]
  E --> A
```

## 评测与栅格定位对比

RHINO 办公楼三图中约 1 m 后剩对称二义性，另走 2 m 后集中到真实位置。Fig. 6 中 MCL 在当时硬件的实时条件下 1,000–5,000 样本附近表现较好，等精度的栅格约需 4 cm 分辨率且不能实时；20 cm 网格内存约为 5,000 粒子的 10 倍。全局定位单扫描栅格最高 120 s，MCL 低于 3 s（特定实验）；已完成定位后栅格选择更新和 MCL 速度相当。Minerva 博物馆 700 m 顶视相机实验能重新恢复而非全程准确（部分时刻误差超过 1 m）。Fig.10 比较人工里程计注入：旋转 180±90°、平移 ±200 cm、概率 0.01 每米；自适应较固定粒子数在该极端条件更有利。

## 工程实践

评估时固定地图、数据与预算，分别采集局部跟踪误差、全局首次正确定位时间、重新定位成功率与错误接受率。不能只看粒子云收敛，因为错误模式也可能集中。

## 源码运行时序图

不适用：本论文原始可运行实现未核实，算法流程图仅对应原文。Nav2 AMCL 独立代码调用链见实现节点。

## 局限与风险

Markov 与地图/传感器模型假设仍在；有限样本若遗漏真值附近，定位可能失败。1999 年相对网格的速度不能映射为现代 CPU/GPU 的实时频率。论文无核实到的官方可运行源码；Nav2 是后续实现，不是作者原代码。

## 结论

MCL 将计算集中到概率质量所在之处，保留多个候选，提供适配机器人的贝叶斯滤波基础。KLD 自适应及恢复机制随后改进。

## 关联页面

- [里程计与激光融合](../methods/lidar-odometry-fusion.md)
- [状态估计流程](../methods/robot-state-estimation-workflow.md)
- [Nav2 AMCL Humble 实现](nav2-amcl.md)

## 参考来源

- [原文精读归档](../../sources/papers/mcl-fox-aaai-1999.md)

## 推荐继续阅读

- [原文 PDF](https://www.cs.cmu.edu/~thrun/papers/fox.aaai99.pdf)
- [KLD-Sampling](paper-kld-sampling-2001.md)
- [Robust MCL](paper-robust-mcl-2001.md)
