---
type: method
tags:
  - control
  - unsupervised-learning
  - clustering
  - fault-compensation
status: complete
updated: 2026-07-18
summary: "无标签工况聚类 + 补偿表切换，应对摩擦漂移与磨损。"
related:
  - ../overview/robot-control-paradigm-ml-driven-control.md
  - ./neural-network-compensation-control.md
original: ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
sources:
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
---


# Unsupervised Clustering Fault Compensation（无监督聚类故障补偿）

聚类故障补偿：对运行数据无监督聚类识别工况/磨损模式，切换预存补偿参数，实现被动自适应。

## 一句话定义

> 聚类故障补偿：对运行数据无监督聚类识别工况/磨损模式，切换预存补偿参数，实现被动自适应。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| K-means | K-means Clustering | 常用聚类 |
| Anomaly | Anomaly Regime | 异常工况簇 |
| Comp | Compensation Map | 簇对应补偿表 |

## 为什么重要

长期运行机器人 **摩擦漂移** 难以手工重标定时，聚类是轻量维护手段。

## 核心原理

原文第七类控制范式的代表算法四给出「运行数据聚类 → 识别工况变化 → 切换对应补偿参数」这一方法，没有规定聚类器、特征或补偿表的求解方式。下面是一种工程化实现，不是作者发布的算法或实验。

```mermaid
flowchart LR
  D["运行状态数据流 (tau, dq, e)"] --> C["无监督聚类 (K-means 等)<br/>划分摩擦/磨损工况簇 c"]
  C --> MAP["构建并匹配簇对应补偿表 delta_tau_c"]
  MAP -->|"在线最近簇切换"| CTRL["补偿经典控制器输出 -> 被动自适应"]
  CTRL --> D
```

## 工程实践

先按速度、载荷和运动方向核对训练与运行条件，再检查聚类能否区分工况与传感器异常。簇标签不是故障真值：对补偿表要另行辨识，并对在线切换设置滞回、最小驻留时间和限幅。未知工况退回已验证的基线控制器，不自动选最接近的簇。

## 主要技术路线

### 1. 工况聚类 + 补偿表

文内代表实现路径；详见 [关联概念/形式化](../concepts/system-identification.md)。

### 2. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

簇边界模糊时容易误切换。补偿前后应在匹配工况下分别检查跟踪误差、切换瞬态和控制输出；原文没有给真机结果、算法仓库或稳定性证明。

## 关联页面

- [system-identification](../concepts/system-identification.md)
- [Neural Network Compensation](./neural-network-compensation-control.md)
- [ML-driven Control Paradigm](../overview/robot-control-paradigm-ml-driven-control.md)

## 参考来源

- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>

