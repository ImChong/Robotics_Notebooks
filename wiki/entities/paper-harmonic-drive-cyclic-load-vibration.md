---
type: entity
project_id: paper-harmonic-drive-cyclic-load-vibration
tags: [paper, actuator, nvh, vibration, test-bench]
status: complete
date: 2025-11-24
updated: 2026-12-21
doi: "10.3390/machines13121083"
venue: "Machines 13(12), 1083 (2025)"
summary: "华南理工大学研究用九自由度模型和四组减速器台架实验，解释输入轴偶数阶附近为何出现与输出轴频率有关的边带。"
original: ../../sources/papers/he_2025_harmonic_drive_vibration.md
sources:
  - ../../sources/papers/he_2025_harmonic_drive_vibration.md
related:
  - ../methods/robot-joint-nvh-testing.md
  - ../methods/actuator-network.md
  - ../concepts/motor-dynamometer.md
  - ../concepts/joint-module-self-development-workflow.md
  - ../queries/joint-module-engineer-motor-design-literacy.md
---

# 谐波减速器振动：周期负载、安装偏差与边带 | Unraveling the Vibration Mechanism in Robotic Harmonic Drive

## 一句话定义

Guolin He 等把波发生器、柔轮、刚轮归为三组等效体，再用周期加载的台架验证安装偏差、滚子接触、啮合刚度如何影响频谱。

## 英文缩写速查

| 缩写 | 全称 | 本文含义 |
|---|---|---|
| WG | Wave Generator | 输入端波发生器。 |
| FS | Flexspline | 柔轮。 |
| CS | Circular Spline | 刚轮；论文模型固定柔轮，由刚轮输出。 |
| FRF | Frequency Response Function | 用于对照装置共振带。 |

## 为什么重要

不应把普通齿轮「啮合线一定最强」的经验直接套到谐波减速器。此实验在 10 kHz 啮合频率附近几乎看不到明显分量，但输入轴阶次周围的边带很清楚。

## 方法与核心原理

把偏心在两侧啮合区引起的安装位移、周期载荷下的时变刚度和薄壁轴承滚子接触合成进刚度／阻尼网络。每个等效体有平面两向平移及轴向转动；频谱分析抓住输入频率的偶数阶族、与输出转频相关的边带间隔，再比较稳态实测的频谱而不是拟合绝对振幅。

```mermaid
flowchart LR
  A["周期载荷与安装偏差"] --> M["接触模型：柔轮、刚轮与滚子"]
  M --> J["九自由度等效动力学"]
  J --> S["仿真频谱与边带"]
  B["伺服驱动、摆臂配重、壳体加速度计"] --> E["实测频谱"]
  S --> C["对照阶次与边带"]
  E --> C
```

## 评测与对比

表 5 对照输入 3000／4000 rpm 及 101:1、51:1、121:1 配置。3000 rpm 时输入转频 50 Hz，改变传动比后，边带间隔约为 0.495／0.98／0.41 Hz；4000 rpm 的 101:1 配置约 0.66 Hz。§6.2 另测得台架 1008 Hz 自然频率，支持约 1 kHz 一带的放大与共振有关，但激励位置不等于工作载荷。

## 工程实践

按图 15 核对布置：恒速伺服、摆臂配重、壳体顶部垂向传感器、采样 51.2 kHz。论文 §6 的标称 100:1 与表 5 的 101:1 是不同口径；用实测输出轴转速或按相同固定端定义计算阶次，不从型号直接取 100。

## 结论

输入轴阶次定位激励族，输出轴转频帮助解释边带；若某个绝对频带被同时放大，再用独立频响复核结构传递路径。

## 局限

是垂向振动试验，不是空气声压、声功率或整关节噪声验收；不覆盖有背隙导致的间歇接触。原始时序依作者声明可索取，非公开下载；未复现。

## 关联页面

- [机器人旋转关节 NVH 台架测试](../methods/robot-joint-nvh-testing.md)：把文章的实验接口与整关节验收口径分开。
- [执行器网络](../methods/actuator-network.md)：台架同步数据可为执行器模型设计验证工况；声振峰本身不是力矩模型。
- [测功机](../concepts/motor-dynamometer.md)：设置可复核负载。
- [关节模组自研流程](../concepts/joint-module-self-development-workflow.md)：把安装、回差和力矩纹波纳入工况。
- [关节模组工程师的电机设计判断](../queries/joint-module-engineer-motor-design-literacy.md)：以一致边界比较供应商方案。
- 变载荷下的阶次谱可作为执行器建模的台架验收项。相关工况见[执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md)。

## 参考来源

- [期刊原文](https://doi.org/10.3390/machines13121083) · [原文核对记录](../../sources/papers/he_2025_harmonic_drive_vibration.md)。

## 推荐继续阅读

- 对照 §4.3、图 17–20 和图 22：分开读载频、调制间隔与共振峰。
