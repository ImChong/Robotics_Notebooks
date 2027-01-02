---
type: entity
project_id: freedof-cablesim
code: https://github.com/freedof/CableSim
tags: [simulation, marine-engineering, cable-dynamics, deformable-body, numerical-methods, cpp]
status: complete
updated: 2027-01-02
summary: "freedof CableSim 是 Apache-2.0 水下缆索动力学工程模拟器，支持四类单元、轴向 IMEX、有限范围的动态收放和海床接触；数值验证不等于实验验证。"
original:
  - ../../sources/repos/freedof-cablesim.md
sources:
  - ../../sources/repos/freedof-cablesim.md
related:
  - ../methods/engineering-simulation-workflow.md
  - ../methods/robot-simulation-integration.md
  - ./mujoco.md
---

# freedof CableSim｜水下缆索动力学求解器

[开源仓库](https://github.com/freedof/CableSim) · [固定版本选型指南](https://github.com/freedof/CableSim/blob/fa9f50761e0e9dd7974e4374354a048071f9c251/docs/element-selection-guide.md) · [数值验证](https://github.com/freedof/CableSim/blob/fa9f50761e0e9dd7974e4374354a048071f9c251/docs/testing.md)

## 一句话定义

使用 C++17 计算民用水下缆索的形态、张力和运动响应，通过可选单元及轴向隐显积分处理水阻、弯曲、拖点和受限的收放缆与海床接触，并由独立工作台管理工况与报告。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| DER | Discrete Elastic Rods | 离散弹性杆 |
| IMEX | Implicit-Explicit | 隐式与显式分裂积分 |
| EA | Young's Modulus × Area | 轴向刚度 |
| EI | Young's Modulus × Second Moment of Area | 弯曲刚度 |
| CSV | Comma-Separated Values | 时程与诊断输出 |

## 为什么重要

线缆是可形变对象，真实受力不仅与端点位置有关，还受材料、本构、局部弯曲、流体、接触、网格和初始条件影响；普通刚体物理模型不能直接代替专门的工程求解器。软件之间结果一致也不是物理实验验证。

## 核心机制

四种基础模型按需要预测的物理量选择：集中质量线和纯轴向 DER 没有抗弯内力；带弯曲 DER 由相邻直段计算曲率；二次曲线杆支持跨内形状与轴力分布。双线性抗压本构和质量离散是独立选项。IMEX 对主要轴向刚项作隐式处理、其他力项按实际实现装配；弯曲、海床接触等仍有各自的稳定性和精度约束。

```mermaid
flowchart TD
    A["几何、材料与工况"] --> B["单元与初态"]
    B --> C["边界、环境与内外力"]
    C --> D["数值积分"]
    D --> E["接触、拓扑及诊断"]
    E --> F["位置、张力和时程"]
    F --> G["对照与独立验证"]
    E --> C
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant S as DynamicsSolver
    participant T as LineTopology
    participant F as ForceAssembler
    participant I as TimeIntegrator
    participant D as Diagnostics
    S->>T: updateActiveSet
    S->>F: assemble current forces
    S->>I: step
    I-->>S: accepted step or failure
    S->>S: boundary and contact correction
    S->>T: finalizeTopology
    S->>D: updateDiagnostics
    Note over S,D: 失败恢复已接受状态并终止
```

## 工程实践

CLI 求解独立于浏览器/MySQL 工作台。工作台可通过 Docker Compose 管理项目、算例、计算任务、结果与报告；可选 AI 助手默认关闭，不是物理求解器的组成部分。工程评估时需分别比较支点反力、首段张力、单元间应变、整体缆形和局部接触。较高阶单元不自动意味着更广泛的已验证工况。可微、扭转及通用 Cosserat 杆不是这版已实现能力。

## 评测与结果

| 作者数值试验 | 结果 |
|---|---|
| 10 m 静水悬垂 | 直接起算采样峰值 17.5602 N；静力初始化 9.75 N 保持 |
| 10 m 横流，步长减半 | 采样峰值 19.8288→20.0947 N，末帧 11.9627→11.9628 N |
| 3 m 定长湿缆 MoorDyn-C 矩阵 | 53/54，另静力 6/6 |
| 24段、0.03125ms 触底 | CableSim 0.630255 N；MoorDyn-C 0.630727 N |
| 同时间步 12→24 段 | CableSim 0.885447→0.630255 N，变化约29% |

最后两行是前 250 ms 各自的逐步最大法向接触力，非同一个物理时刻。单网格的差约 0.000472 N 不能代表真实载荷误差。作者实际并非所有配置均通过；动态主矩阵有 3/18 组超过筛查阈值。已独立运行官方轴向力曲线 C++ 测试（四类检查全部通过），没有重算完整水下时程或做实物验证。

## 对比

与 [MuJoCo](./mujoco.md) 的一般机器人关节和接触求解不同，CableSim 是针对细长水下缆索的专用数值软件。MoorDyn-C 是作者的独立软件对照，证据仅对应相同参数与离散/输出条件。

## 结论

它适合作为学习专用求解器结构、材料本构与验证体系的公开实例。应将数值稳定性、离散收敛、跨软件对照和实物验证作为独立验收层级；目前不能将对照结果外推成已具备所有海床与动态收放工况的工程精度保证。

## 局限与风险

- 不含完整截面扭转和普适松缆保长/折叠解；二次杆正式湿缆入口条件窄。
- 弯曲收放并同时大范围贴床滑动未全面验证，给定平台运动不代表耦合船体动力学。
- 工作台的账号、模型服务、任务授权与数值模型需分别验收；本机只通过轴向材料 C++ 测试，完整 CTest、工作台与水池数据均未复现。
- 源码 Apache-2.0，第三方许可单独遵从，作者 NOTICE 仅 freedof。

## 关联页面

- [工程仿真建模与验证](../methods/engineering-simulation-workflow.md)
- [机器人仿真系统集成](../methods/robot-simulation-integration.md)
- [MuJoCo](./mujoco.md)

## 推荐继续阅读

- [离散单元与工况适用性](https://github.com/freedof/CableSim/blob/fa9f50761e0e9dd7974e4374354a048071f9c251/docs/element-selection-guide.md)
- [MoorDyn-C 对照范围与局限](https://github.com/freedof/CableSim/blob/fa9f50761e0e9dd7974e4374354a048071f9c251/tools/f14_moordyn/README.md)

## 参考来源

- [源码与技术文档归档](../../sources/repos/freedof-cablesim.md)
