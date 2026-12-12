# FLoRe: Learning Force-Reactive Humanoid Loco-Manipulation（力反馈响应式人形移动操作学习）｜固定一手资料核对

- **类型：** papers
- **一手原文：** <https://arxiv.org/pdf/2610.35862v1>
- **核对范围：** 低层力位跟踪、§III–IV、表 I 的 sim-to-sim 与表 II 行为消融。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

表 I 在留出 ROOT-90 上，FLoRe 平均手端力误差 1.05 N，而 SONIC+admittance 为 7.89 N；与此同时全局 root 误差为 0.374 对 0.317 m，非所有轨迹指标都更好。

## 工程应用与适用边界

同一控制器评价位姿跟踪时保留误差分项；力阶跃单测，不将姿态跟踪误差当外力误差。

表 I 属 sim-to-sim，地面摩擦、部署传感器和真机外力不在此量化协议内。
