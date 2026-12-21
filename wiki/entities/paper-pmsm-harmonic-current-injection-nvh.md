---
type: entity
project_id: paper-pmsm-harmonic-current-injection-nvh
tags: [paper, actuator, nvh, vibration, test-bench]
status: complete
date: 2025-03-31
updated: 2026-12-21
doi: "10.1109/ACCESS.2025.3556334"
venue: "IEEE Access 13, 60245–60257 (2025)"
summary: "米兰理工大学用对拖试验测量相电流、壳体振动与近场声压，验证特定阶次降噪的电磁—结构—声学模型。"
original: ../../sources/papers/soresini_2025_pmsm_current_injection_nvh.md
sources:
  - ../../sources/papers/soresini_2025_pmsm_current_injection_nvh.md
related:
  - ../methods/robot-joint-nvh-testing.md
  - ../methods/actuator-network.md
  - ../concepts/motor-dynamometer.md
  - ../concepts/joint-module-self-development-workflow.md
  - ../queries/joint-module-engineer-motor-design-literacy.md
---

# PMSM 谐波电流注入降噪：电流到声振的台架验证 | Numerical Modeling of PMSM Noise Reduction by Harmonic Current Injection

## 一句话定义

Federico Soresini 等以 12 极、18 槽车用 PMSM 为例，实测注入电流改变同一目标电磁阶次的效果，并建立到外壳振动和近场声压的模型。

## 英文缩写速查

| 缩写 | 全称 | 本文含义 |
|---|---|---|
| PMSM | Permanent Magnet Synchronous Motor | 永磁同步电机。 |
| FFT | Fast Fourier Transform | 分析电磁力的时间及空间阶次。 |
| FEM | Finite Element Method | 从齿顶载荷求外壳响应与辐射声。 |
| SPL | Sound Pressure Level | 论文测的是靠近外壳的声压。 |

## 为什么重要

抑制一个声调要先说明它相对哪种转频：该机目标为 6 倍电频，6 对极下等于机械 36 阶，不是电机轴 6 阶。一个频率点变静也不代表其他频带、扭矩纹波或整机都改善。

## 方法与核心原理

在 q 轴注入 6 倍电频的电流，三相域对应 5 和 7 倍电频分量，连同基波实测值送入 Flux2D。齿面径向和切向载荷映射给 Abaqus，求外壳振动，再估计麦克风位置的声压。论文用实际测得的逆变器输出，不是已验证的逆变器数字孪生。

```mermaid
flowchart LR
  A["对拖台架：测实际三相电流"] --> B["角域阶次：基波及 5/7 倍电频"]
  B --> C["电磁模型：齿面径向与切向力"]
  C --> D["结构有限元：外壳振动"]
  D --> E["声学模型：50 mm 处声压"]
  F["壳体三轴加速度与近场麦克风"] --> G["分工况对比实验与模型"]
  E --> G
```

## 评测与对比

实验在最大连续扭矩下扫 0–4000 rpm，比较无注入与 36 个注入相位。图 5–6 特定工况的目标响应最大降幅为振动 29 dB、近场声压 27 dB(A)；§V 比对的是选取的 1500 和 2500 rpm 工况，声压降幅分别约 6 和 20 dB。两个转速最优相位不同。扭矩纹波减半是图 11 的 1500 rpm 电磁仿真，不是独立测得的整模块结果。

## 工程实践

图 2 采三相电流，用三轴加速度计量外壳，在加速度计前方、距电机表面 50 mm 放麦克风。关节台架可借用同步采集和阶次对照，不照搬此机的注入幅值、最佳相位或近场测距作为验收条件。

## 结论

论文把驱动实际电流、外壳响应和一处声压关联起来；适合追查电磁音调，不是给无框关节模组选通用降噪参数。

## 局限

单台架、单车用电机架构和目标阶次；近场声压用于模型关联，不是声功率、1 m 指定点验收值或关节 NVH 普遍提升。未复现。

## 关联页面

- [机器人旋转关节 NVH 台架测试](../methods/robot-joint-nvh-testing.md)：把文章的实验接口与整关节验收口径分开。
- [执行器网络](../methods/actuator-network.md)：台架同步数据可为执行器模型设计验证工况；声振峰本身不是力矩模型。
- [测功机](../concepts/motor-dynamometer.md)：设置可复核负载。
- [关节模组自研流程](../concepts/joint-module-self-development-workflow.md)：把安装、回差和力矩纹波纳入工况。
- [关节模组工程师的电机设计判断](../queries/joint-module-engineer-motor-design-literacy.md)：以一致边界比较供应商方案。
- 在电机驱动层同步记录注入电流、壳体振动和声压，以核对特定阶次的降噪效果。相关层级见[执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md)。

## 参考来源

- [期刊原文](https://doi.org/10.1109/ACCESS.2025.3556334) · [原文核对记录](../../sources/papers/soresini_2025_pmsm_current_injection_nvh.md)。

## 推荐继续阅读

- §III 图 2–6 看测量与工况矩阵，§V 图 14–16 看相位依转速变化。
