---
type: overview
tags: [humanoid, hardware, motor, gearbox, encoder, qdd, harmonic, category-hub]
status: complete
updated: 2026-12-12
original:
  - ../../sources/notes/node-health-inbound-2026-12-12-r27.md
summary: "Humanoid Hardware 101 · 02 传动与感知链 — 外转子伺服+有传感器换相、谐波/RV/行星减速器路线之争、双编码器与磁编绝对式；QDD 利 RL 扭矩透明。"
related:
  - ./humanoid-hardware-101-technology-map.md
  - ./humanoid-hardware-101-linear-transmission-bearings.md
  - ./humanoid-hardware-101-integrated-actuators.md
  - ../overview/motor-drive-firmware-bus-protocols.md
  - ../methods/amp-reward.md
  - ../concepts/humanoid-knee-harmonic-drive-limits.md
  - ../concepts/humanoid-mass-production-engineering.md
  - ../concepts/joint-torque-sensor-selection.md
  - ../concepts/joint-encoder-selection.md
sources:
  - ../../sources/blogs/wechat_human_five_humanoid_hardware_101.md
  - ../../sources/raw/wechat_humanoid_hardware_101_2026-06-01.md
  - ../../sources/blogs/wechat_zanehub_humanoid_leg_knee_why_not_harmonic.md
  - ../../sources/blogs/wechat_zanehub_humanoid_mass_production_experience.md
---

# Humanoid Hardware 101 · 02：传动与感知链

> **分类页**：**电机、减速器、编码器** 三章合并；关节「转什么、减多少、知在哪」的部件层，集成见 [04 集成执行器](./humanoid-hardware-101-integrated-actuators.md)。

## 一句话定义

从电机、减速器、编码器到输出侧扭矩测量，按机械传递和状态回读顺序理解人形机器人关节。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| QDD | Quasi-Direct Drive | 准直驱，低减速比、高背驱动性的作动方案 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 电机（核心结论）

- 机型与控制栈 FAQ：[电机基础概念](../concepts/electric-motor-fundamentals.md)（有刷/BLDC/PMSM、FOC、三环与选型）。
- 关节主流：**永磁无刷直流伺服**，**有传感器电子换相**、**外转子**、**径向磁通**、**钕永磁**。
- **伺服** = 编码器反馈的位置/速度/力矩闭环；步进几乎不用于人形关节。
- **灵巧手**：**空心杯**（无铁芯、低齿槽、散热差）。

## 减速器（核心结论）

| 类型 | 特点 | 人形典型部位 |
|------|------|--------------|
| **谐波** | 紧凑、低回程间隙、效率较低、难反向驱动 | 肩肘腕等精密关节；**膝/踝主冲击路径通常不优先**（见 [膝侧避开谐波判据](../concepts/humanoid-knee-harmonic-drive-limits.md)） |
| **摆线/RV** | 抗冲击、大接触面；纳博特斯克等主导 | 腰髋膝等大关节（旋转抗冲击备选） |
| **行星** | 可反向驱动、扭矩透明性较好 | QDD 路线 |

**行业争论：** 传统「微米精度 + 十年寿命」vs 整机厂把减速器当 **12–18 个月可换消耗件**；后者利好 **80% 性能、更快迭代** 的中国供应商（文内以利得传动等为例）。

**QDD vs 高减速比（RL 视角）：**

| 特性 | QDD（行星等） | 高减速比（谐波/RV） |
|------|---------------|---------------------|
| 扭矩透明 | 高，电流≈输出力矩 | 低，摩擦屏蔽外力 |
| 反向驱动 | 好 | 差 |
| RL 适配 | 动态探索、接触学习 | 高载精密、静态任务 |

关节载荷需区分 **径向 / 轴向 / 弯矩**；**交叉滚子轴承** 商品化减轻多轴承堆叠。

## 编码器（核心结论）

- **电机轴 + 关节输出端双编码器**：弥补间隙、柔性、打滑，缓解 sim2real 差距。
- 技术：**磁编** 成足式/人形默认（耐污、紧凑）；光学高分辨率但怕尘振。
- **绝对式** 关节必备（掉电知位、安全恢复）；增量式多用于转速监测。

## 力矩反馈（核心结论）

- **四路线：** 电流环估力（碰撞检测）、**双编码器差值**（零增厚估力矩）、**应变片物理传感**（力控主流，约占旋转执行器成本 ~30%）、SAW/磁弹性（台架/特殊场景）。
- **分层：** 关节单轴力矩传感参与实时控制环；**末端六维 F/T** 测交互力螺旋 — 协作臂常两者兼有，人形以关节级为主。
- **深度选型：** [关节力矩传感器选型](../concepts/joint-torque-sensor-selection.md)（Zane Hub，2026-09-24）；双编细节见 [关节编码器选型](../concepts/joint-encoder-selection.md)。

## 流程总览：架构与路线图

```mermaid
flowchart TD
    CHAIN["关节传动与感知链 (转什么 · 减多少 · 知在哪 · 测多大力)"] --> MOT["电机层: 外转子永磁无刷伺服 (有感换相) / 灵巧手空心杯"]
    CHAIN --> GEAR["减速与支承层 (交叉滚子轴承承三向载荷)"]
    CHAIN --> ENC["编码器层: 电机轴 + 输出端双绝对磁编 (缓 Sim2Real 差距)"]
    CHAIN --> TRQ["力矩反馈四路线"]
    GEAR --> G1["谐波: 紧凑零背隙 (肩肘腕)"]
    GEAR --> G2["摆线/RV: 抗冲击 (腰髋膝备选)"]
    GEAR --> G3["行星 QDD: 可反驱 · 扭矩透明 (利 RL 接触学习)"]
    TRQ --> T1["电流环估力"]
    TRQ --> T2["双编码器差值估力"]
    TRQ --> T3["应变片物理传感 (~30% 执行器成本)"]
    TRQ --> T4["SAW / 磁弹性 (台架与特殊场景)"]
```

## 关联页面

- [Humanoid Hardware 101 技术地图](./humanoid-hardware-101-technology-map.md)
- [直线传动与轴承](./humanoid-hardware-101-linear-transmission-bearings.md)
- [产业与成本地缘](./humanoid-hardware-101-supply-chain-economics.md)
- [电机驱动与总线协议](./motor-drive-firmware-bus-protocols.md)
- [膝/腿主承力链为何通常避开谐波](../concepts/humanoid-knee-harmonic-drive-limits.md)
- [人形量产工程能力](../concepts/humanoid-mass-production-engineering.md) — 谐波/丝杠/无框电机量产工艺与良率

## 为什么重要

执行器最容易被额定扭矩和减速比两个数字概括，但传动顺从、回差、测量位置和温升决定到达关节的量与控制器看到的量是否一致。

## 工程实践

记录编码器安装侧及零位基准，先比较静态加载和正反向回程，再用同一参考校验电流估计与输出侧测量；不要把空载测试外推到峰值负载。

## 局限

目录参数与样机经验不能外推到所有关节。比选需要同时约束峰值与持续扭矩、散热、负载谱和回驱性。

## 推荐继续阅读

[04 集成执行器](./humanoid-hardware-101-integrated-actuators.md) 将本页部件放回驱动与通信链。

## 参考来源

- [本轮原文核对](../../sources/notes/node-health-inbound-2026-12-12-r27.md)

- [wechat_human_five_humanoid_hardware_101.md](../../sources/blogs/wechat_human_five_humanoid_hardware_101.md)
- [wechat_humanoid_hardware_101_2026-06-01.md](../../sources/raw/wechat_humanoid_hardware_101_2026-06-01.md)
- [wechat_zanehub_humanoid_leg_knee_why_not_harmonic.md](../../sources/blogs/wechat_zanehub_humanoid_leg_knee_why_not_harmonic.md)
- [wechat_zanehub_humanoid_mass_production_experience.md](../../sources/blogs/wechat_zanehub_humanoid_mass_production_experience.md)
